"""Render a directed plan to a 1080p24 MP4 plus XML, OTIO, and Resolve manifest."""
import os
import subprocess
from pathlib import Path

from . import compositor, finishing, interpolate, limits, lyrics, motion_compositor, paths, sfx, transitions, upscale, velocity
from .edit import FPS, Shot, normalize_transform
from .looks import (LOOKS, base as looks_base, bounce_tail_filtergraph, reverse_prefix_filter,
                    shot_filter, shot_transform_spatial_filters, speed_is_active, speed_keyframes,
                    speed_source_seconds, speed_spec)
from .media import ffmpeg, ffmpeg_run
from src.resolve.xml import export
from src.resolve.otio import export as export_otio
from src.resolve.resolve_bridge import write_resolve_manifest

# Fixed lossless codec/timescale params so shot clips and xfade clusters concat cleanly via -c copy
# with ZERO generational loss before the single final libx264 CRF 16 slow animation encode.
_TIMESCALE = "12288"
_ENC_ARGS = (
    "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0",
    "-pix_fmt", "yuv420p", "-r", str(FPS), "-video_track_timescale", _TIMESCALE,
)
# Leak-free Matroska intermediate args for internal .aepseg segments (0.0 MB RuntimeBroker leak).
_INTER_ENC_ARGS = (
    "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0",
    "-pix_fmt", "yuv420p", "-r", str(FPS), "-f", paths.INTERMEDIATE_FMT,
)
_FINAL_ENC_ARGS = (
    "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-tune", "animation",
    "-pix_fmt", "yuv420p", "-r", str(FPS), "-video_track_timescale", _TIMESCALE,
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
)
_FINAL_ENC_ARGS_INTER = (
    "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-tune", "animation",
    "-pix_fmt", "yuv420p", "-r", str(FPS),
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
    "-f", paths.INTERMEDIATE_FMT,
)


def run(args, timeout=600):
    tool = ffmpeg()
    if not tool:
        raise ValueError("FFmpeg was not found. Put ffmpeg.exe in tools/ or on PATH.")
    ffmpeg_run([str(tool), "-nostdin", "-y", "-v", "error", *args],
               check=True, timeout=timeout)


def _is_spline_speed(speed):
    return isinstance(speed, dict) and speed.get("kind") == "spline"


def _apply_normalize_to_vf(vf, norm_filter):
    if not norm_filter:
        return vf
    marker = "setsar=1,fps=24"
    if marker in vf:
        return vf.replace(marker, f"{marker},{norm_filter}", 1)
    return f"{vf},{norm_filter}"


def _build_norm_map(tracks, look=None, plan=None):
    """Map shot index (or 1-based clip index) -> non-crushing relative smoothing filter.

    When ``plan`` is supplied, computes a rolling +-2 neighbor median luma per shot so
    each shot smoothly matches its immediate context (+-15 Y clamp) instead of pushing
    every clip toward an absolute dark gamut.
    """
    clip_stats = {}
    if tracks:
        for idx, track in enumerate(tracks, 1):
            if not isinstance(track, dict):
                continue
            clip_id = track.get("clip", idx)
            samples = track.get("samples")
            if not samples:
                continue
            stats = finishing.compute_clip_stats(samples)
            if stats:
                clip_stats[clip_id] = stats

    norm_map = {}
    if plan:
        shot_lumas = []
        for item in plan:
            cid = (item.get("excerpt") or {}).get("clip")
            st = clip_stats.get(cid)
            shot_lumas.append(st["mean_luma"] if st else None)
        n = len(plan)
        for i, item in enumerate(plan):
            cid = (item.get("excerpt") or {}).get("clip")
            st = clip_stats.get(cid)
            if not st:
                continue
            nbrs = [
                shot_lumas[j] for j in range(max(0, i - 2), min(n, i + 3))
                if shot_lumas[j] is not None
            ]
            if nbrs:
                nbrs_sorted = sorted(nbrs)
                mid = len(nbrs_sorted) // 2
                nbr_med = nbrs_sorted[mid] if len(nbrs_sorted) % 2 else 0.5 * (nbrs_sorted[mid - 1] + nbrs_sorted[mid])
            else:
                nbr_med = None
            filt = finishing.shot_normalize_filter(st, look=look, neighbor_luma=nbr_med)
            if filt:
                norm_map[("shot", i)] = filt
    for cid, st in clip_stats.items():
        filt = finishing.shot_normalize_filter(st, look=look)
        if filt:
            norm_map[cid] = filt
    return norm_map


def _make_shot(*args, composite=None, look=None, framing=None, interp=None,
               transform=None, transition_anchor_xy=None, **kwargs):
    try:
        return Shot(*args, composite=composite, look=look, framing=framing, interp=interp,
                    transform=transform, transition_anchor_xy=transition_anchor_xy, **kwargs)
    except TypeError:
        try:
            return Shot(*args, composite=composite, look=look, framing=framing, interp=interp,
                        transform=transform, **kwargs)
        except TypeError:
            try:
                return Shot(*args, composite=composite, look=look, framing=framing, interp=interp, **kwargs)
            except TypeError:
                return Shot(*args, **kwargs)


def _track_cuts_map(tracks):
    """Map 1-based clip index -> cached cut timestamps from handles card."""
    cuts_map = {}
    if not tracks:
        return cuts_map
    for idx, track in enumerate(tracks, 1):
        if not isinstance(track, dict):
            continue
        clip_id = track.get("clip", idx)
        card = track.get("card") or {}
        cuts = card.get("cuts")
        if cuts:
            cuts_map[clip_id] = tuple(cuts)
    return cuts_map


def _shot_source_window(clip, item, preroll=0, handle=0):
    """Compute exact (start, source_len, slot, lead, is_spline, active_speed, spd, source_body, visible)."""
    excerpt = item["excerpt"]
    slot = max(1, round((item["end"] - item["start"]) * FPS))
    slot_seconds = slot / FPS
    legal = max(1, round(float(excerpt.get("dur") or slot_seconds) * FPS))
    visible = min(slot, legal)
    lead = min(preroll, max(0, round(excerpt["start"] * FPS)))
    lead_seconds = lead / FPS
    start = max(0.0, excerpt["start"] - lead_seconds)
    available = clip.frames / clip.fps if clip.fps else 0

    raw_speed = item.get("speed")
    is_spline = _is_spline_speed(raw_speed)
    if is_spline:
        spd = dict(raw_speed)
        active_speed = spd
        needed_body = velocity.source_seconds(active_speed, slot_seconds)
        if available and start + lead_seconds + needed_body > available + 0.04:
            active_speed = None
            is_spline = False
            spd = speed_spec("normal")
    else:
        spd = speed_spec(raw_speed)
        active_speed = spd if speed_is_active(spd) else None
        if active_speed:
            needed_body = speed_source_seconds(active_speed, slot_seconds)
            if available and start + lead_seconds + needed_body > available + 0.04:
                active_speed = None
                spd = speed_spec("normal")

    if active_speed:
        source_body = (
            velocity.source_seconds(active_speed, slot_seconds)
            if is_spline
            else speed_source_seconds(active_speed, slot_seconds)
        )
        needed_no_handle = lead_seconds + source_body + 0.12
    else:
        source_body = visible / FPS
        needed_no_handle = (lead + visible) / FPS + 0.06
    source_len = needed_no_handle + (handle / FPS)

    tx = normalize_transform(item.get("transform"))
    if tx and tx.get("reverse"):
        source_len = min(2.5, source_len)

    if available and start + source_len > available:
        if start + needed_no_handle <= available:
            source_len = available - start
        else:
            start = max(0.0, available - needed_no_handle)
            source_len = needed_no_handle

    return start, source_len, slot, lead, is_spline, active_speed, spd, source_body, visible


def _crop_rect_of(item, clip=None, tracks=None):
    if isinstance(item, dict) and (item.get("crop_rect") or item.get("crop_box")):
        return item.get("crop_rect") or item.get("crop_box")
    if clip is not None:
        card = getattr(clip, "card", None)
        if isinstance(card, dict) and card.get("crop_rect"):
            return card.get("crop_rect")
    if tracks:
        try:
            idx = int((item.get("excerpt") or {}).get("clip") or 0) - 1
        except (TypeError, ValueError):
            idx = -1
        if 0 <= idx < len(tracks):
            track = tracks[idx] or {}
            card = track.get("card") or {}
            if card.get("crop_rect"):
                return card.get("crop_rect")
            if track.get("crop_rect"):
                return track.get("crop_rect")
    return None


def render_shot(clips, item, dest, preroll=0, handle=0, blur_in=None, blur_out=None,
                tint_in=False, tint_out=False, look="native", edge_in=None, edge_out=None,
                normalize=None, interp_proxy=None, crop_rect=None, tracks=None):
    excerpt = item["excerpt"]
    clip = clips[excerpt["clip"] - 1]
    start, source_len, slot, lead, is_spline, active_speed, spd, source_body, visible = (
        _shot_source_window(clip, item, preroll=preroll, handle=handle)
    )
    slot_seconds = slot / FPS
    lead_seconds = lead / FPS
    total = lead + slot + handle

    norm_filter = normalize if normalize is not None else (item.get("normalize") or "")
    # When backed by a Flowframes high-FPS proxy, disable FFmpeg frame-blending ghosting.
    use_proxy = bool(interp_proxy and interp_proxy.get("path"))
    filter_speed = active_speed
    tx = normalize_transform(item.get("transform"))
    crop_rect = crop_rect if crop_rect is not None else _crop_rect_of(item, clip, tracks)

    if use_proxy:
        input_path = interp_proxy["path"]
        input_start = max(0.0, start - float(interp_proxy.get("trim_start", 0.0)))
    else:
        input_path = clip.path
        input_start = start

    if tx and tx.get("bounce_tail_s") and slot >= 4:
        pre_parts = [looks_base(crop_rect), *shot_transform_spatial_filters(
            tx, slot_seconds=slot_seconds, preroll_frames=lead, fps=FPS,
        )]
        if norm_filter:
            pre_parts.append(norm_filter)
        base_str = looks_base(crop_rect)
        post_full = shot_filter(
            item.get("effect", "none"), total, blur_in, blur_out, tint_in, tint_out,
            correct=item.get("correct"), look=look,
            edge_in=edge_in, edge_out=edge_out, normalize="",
            slot_seconds=slot_seconds, preroll_frames=lead, crop_rect=crop_rect,
        )
        post_vf = ""
        if post_full.startswith(base_str + ","):
            post_vf = post_full[len(base_str) + 1:]
        elif post_full != base_str:
            post_vf = post_full
        graph = bounce_tail_filtergraph(
            ",".join(pre_parts), post_vf,
            slot_frames=slot, lead_frames=lead, handle_frames=handle,
            bounce_s=tx["bounce_tail_s"], fps=FPS,
        )
        run(["-ss", f"{input_start:.3f}", "-t", f"{min(2.5, source_len):.3f}", "-i", str(input_path), "-an",
             "-filter_complex", graph, "-map", "[outv]", "-frames:v", str(total),
             *(_INTER_ENC_ARGS if Path(dest).suffix.lower() == paths.INTERMEDIATE_EXT else _ENC_ARGS), str(dest)])
        return clip, slot, lead, spd, source_body

    src_fps_for_filter = float((interp_proxy.get("fps") if use_proxy else None) or getattr(clip, "fps", None) or FPS)
    try:
        vf = shot_filter(
            item.get("effect", "none"), total, blur_in, blur_out, tint_in, tint_out,
            correct=item.get("correct"), look=look,
            speed=filter_speed, slot_seconds=slot_seconds, lead_seconds=lead_seconds,
            edge_in=edge_in, edge_out=edge_out,
            normalize=norm_filter, slowmo_blend=not use_proxy, skip_setpts=is_spline,
            slot_frames=slot, preroll_frames=lead, transform=tx, crop_rect=crop_rect,
            source_fps=src_fps_for_filter,
        )
    except TypeError:
        vf = shot_filter(
            item.get("effect", "none"), total, blur_in, blur_out, tint_in, tint_out,
            correct=item.get("correct"), look=look,
            speed=None if is_spline else filter_speed, slot_seconds=slot_seconds, lead_seconds=lead_seconds,
            edge_in=edge_in, edge_out=edge_out,
        )
        vf = _apply_normalize_to_vf(vf, norm_filter)

    if is_spline and active_speed:
        pts = velocity.compile_setpts(active_speed, slot_seconds=slot_seconds, lead_seconds=lead_seconds)
        if pts:
            rev_prefix = reverse_prefix_filter(2.5)
            if tx and tx.get("reverse") and vf.startswith(rev_prefix + ","):
                vf = f"{rev_prefix},{pts},{vf[len(rev_prefix) + 1:]}"
            else:
                vf = f"{pts},{vf}"

    # BT.601 -> BT.709 matrix fix for untagged SD anime clips (<720p).
    matrix_filt = finishing.input_matrix_filter(getattr(clip, "height", 1080))
    if not vf.startswith(matrix_filt):
        vf = f"{matrix_filt},{vf}"

    # Unconditional safety tail clone so -frames:v total never starves on spline ramps or near-EOF clips.
    pad = max(0.5, (max(0, slot - visible) + handle) / FPS + 0.5)
    vf += f",tpad=stop_mode=clone:stop_duration={pad:.3f}"

    decode_len = min(2.5, source_len) if (tx and tx.get("reverse")) else source_len
    run(["-ss", f"{input_start:.3f}", "-t", f"{decode_len:.3f}", "-i", str(input_path), "-an",
         "-vf", vf, "-frames:v", str(total),
         *(_INTER_ENC_ARGS if Path(dest).suffix.lower() == paths.INTERMEDIATE_EXT else _ENC_ARGS), str(dest)])
    return clip, slot, lead, spd, source_body


def _shot_wh():
    return 1920, 1080


def _replace_encoded(src, dest_path, frames):
    """Re-encode src onto dest_path with exact frame count (in-place safe)."""
    dest_path = Path(dest_path)
    enc = _INTER_ENC_ARGS if dest_path.suffix.lower() == paths.INTERMEDIATE_EXT else _ENC_ARGS
    tmp = dest_path.with_name(dest_path.stem + f"._fx{dest_path.suffix}")
    run(["-i", str(src), "-an", "-frames:v", str(int(frames)), *enc, str(tmp)])
    tmp.replace(dest_path)
    return dest_path


def _apply_shot_cutout(item, shot_path, total_frames, matte_path, folder, index):
    """Optional behind-subject type or 2.5D parallax on a rendered hero shot."""
    if not matte_path:
        return
    width, height = _shot_wh()
    n = max(1, int(total_frames))
    ext = paths.INTERMEDIATE_EXT
    enc = _INTER_ENC_ARGS
    tmp = Path(folder) / f"_cutout_{index:03d}{ext}"
    behind = item.get("behind_subject_text") if isinstance(item.get("behind_subject_text"), dict) else None
    parallax = item.get("parallax_cutout") if isinstance(item.get("parallax_cutout"), dict) else None
    try:
        if behind and behind.get("text"):
            compositor.render_behind_subject_text(
                run, shot_path, shot_path, matte_path, tmp, behind.get("text"),
                enc, n, fps=FPS, width=width, height=height,
            )
        elif parallax:
            compositor.render_parallax_cutout(
                run, shot_path, shot_path, matte_path, tmp, enc, n,
                fps=FPS, width=width, height=height,
                bg_rate=float(parallax.get("bg_rate") or compositor.BG_PARALLAX_RATE),
                fg_rate=float(parallax.get("fg_rate") or compositor.FG_PARALLAX_RATE),
            )
        else:
            return
        tmp.replace(shot_path)
    except (OSError, ValueError, subprocess.SubprocessError):
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _apply_cutout_carries(plan, files, totals, folder):
    """Carry a keyed outgoing character over the head of the incoming shot."""
    for i, item in enumerate(plan):
        spec = item.get("cutout_carry_transition")
        if i < 1 or not isinstance(spec, dict):
            continue
        matte = spec.get("matte")
        if not matte or not Path(matte).is_file():
            continue
        overlap = max(2, round(float(spec.get("overlap_s") or 0.25) * FPS))
        n = min(overlap, int(totals[i]), int(totals[i - 1]))
        if n < 2:
            continue
        width, height = _shot_wh()
        ext = paths.INTERMEDIATE_EXT
        carry = Path(folder) / f"_carry_{i:03d}{ext}"
        rest = Path(folder) / f"_carry_rest_{i:03d}{ext}"
        merged = Path(folder) / f"_carry_merged_{i:03d}{ext}"
        try:
            compositor.render_cutout_carry_transition(
                run, files[i - 1], files[i], matte, carry, _INTER_ENC_ARGS, n,
                fps=FPS, width=width, height=height,
                out_start_frame=max(0, int(totals[i - 1]) - n),
                in_start_frame=0,
            )
            remain = int(totals[i]) - n
            if remain > 0:
                _trim_shot_slice(files[i], n, remain, rest)
                concat_list = Path(folder) / f"_carry_{i:03d}.txt"
                concat_list.write_text(
                    f"file '{_concat_quote(carry)}'\nfile '{_concat_quote(rest)}'\n",
                    encoding="utf-8",
                )
                run(["-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", "-f", paths.INTERMEDIATE_FMT, str(merged)])
                merged.replace(files[i])
                concat_list.unlink(missing_ok=True)
                rest.unlink(missing_ok=True)
            else:
                carry.replace(files[i])
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        finally:
            for path in (carry, rest, merged):
                if path.exists() and path != Path(files[i]):
                    path.unlink(missing_ok=True)


def _concat_quote(path):
    return str(Path(path).resolve()).replace("\\", "/").replace("'", "'\\''")


def _plan_cuts(plan, lengths, motion_compositor_enabled=False):
    """Plan linear O(N) cuts (hard cut, Phase 5 composite, P2 motion_bridge, or Phase 4 bridge).

    Returns ``(cuts, preroll, tail)`` satisfying:
      - ``take_left[k] + take_right[k] <= lengths[k]`` for every shot ``k``
      - ``cut["out_frames"] == cut["take_r"] + cut["take_l"]`` for every cut ``i``
    so the stitched timeline sums to exact ``sum(lengths)`` frames.
    """
    n = len(plan)
    preroll = [0] * n
    tail = [0] * n
    take_left = [0] * n
    take_right = [0] * n
    cuts = [{"kind": "cut", "name": "cut", "take_r": 0, "take_l": 0, "out_frames": 0}] * n
    if n <= 1:
        return cuts, preroll, tail

    for i in range(1, n):
        item = plan[i]
        avail_r = lengths[i - 1] - take_left[i - 1] - take_right[i - 1]
        avail_l = lengths[i] - take_left[i] - take_right[i]
        src_lead = max(0, round(float((item.get("excerpt") or {}).get("start", 0.0)) * FPS))

        # Priority 1: Phase 5 V2 multi-layer composite over a bounded overlap window.
        comp = item.get("composite")
        if comp and compositor.is_valid_composite(comp):
            norm = compositor.normalize_composite(comp)
            ov = max(2, round(norm["overlap_s"] * FPS))
            half_a = ov // 2
            actual_lead = min(half_a, src_lead)
            req_r = actual_lead
            req_l = ov - actual_lead
            if (lengths[i - 1] >= ov and lengths[i] >= ov
                    and avail_r >= req_r and avail_l >= req_l):
                cuts[i] = {
                    "kind": "composite",
                    "name": norm["kind"],
                    "spec": norm,
                    "take_r": req_r,
                    "take_l": req_l,
                    "out_frames": ov,
                }
                take_right[i - 1] += req_r
                take_left[i] += req_l
                tail[i - 1] = req_l
                preroll[i] = req_r
                continue

        # Priority 1.5: Phase P2 transform-choreography motion_bridge (exact butt accounting).
        mbridge = item.get("motion_bridge")
        if (motion_compositor_enabled and isinstance(mbridge, dict)
                and motion_compositor.is_available()):
            af = max(2, min(4, int(mbridge.get("a_frames") or 3)))
            bf = max(2, min(4, int(mbridge.get("b_frames") or 3)))
            if avail_r >= af and avail_l >= bf:
                cuts[i] = {
                    "kind": "motion_bridge",
                    "name": str(mbridge.get("kind") or "motion_carry"),
                    "spec": dict(mbridge),
                    "take_r": af,
                    "take_l": bf,
                    "out_frames": af + bf,
                }
                take_right[i - 1] += af
                take_left[i] += bf
                continue

        # Priority 2: Phase 4 localized optical/physics micro-bridge.
        tr_name = item.get("transition") or "cut"
        if transitions.is_bridge_transition(tr_name):
            mode, a_frames, b_frames, out_frames = transitions.split_frames(tr_name)
            if mode == "butt":
                if avail_r >= a_frames and avail_l >= b_frames:
                    cuts[i] = {
                        "kind": "butt",
                        "name": tr_name,
                        "anchor_xy": item.get("transition_anchor_xy"),
                        "peak_blur": item.get("transition_peak_blur"),
                        "take_r": a_frames,
                        "take_l": b_frames,
                        "out_frames": out_frames,
                    }
                    take_right[i - 1] += a_frames
                    take_left[i] += b_frames
                    continue
            else:
                half_a = out_frames // 2
                actual_lead = min(half_a, src_lead)
                req_r = actual_lead
                req_l = out_frames - actual_lead
                if avail_r >= req_r and avail_l >= req_l:
                    cuts[i] = {
                        "kind": "overlap",
                        "name": tr_name,
                        "anchor_xy": item.get("transition_anchor_xy"),
                        "peak_blur": item.get("transition_peak_blur"),
                        "take_r": req_r,
                        "take_l": req_l,
                        "out_frames": out_frames,
                    }
                    take_right[i - 1] += req_r
                    take_left[i] += req_l
                    tail[i - 1] = req_l
                    preroll[i] = req_r
                    continue

        # Priority 3: hard cut / match cut (zero re-encode).
        cuts[i] = {"kind": "cut", "name": tr_name if tr_name == "match" else "cut",
                   "take_r": 0, "take_l": 0, "out_frames": 0}

    return cuts, preroll, tail


def _slice_is_complete(start_frame, frame_count, total_frames):
    """True when the concat body is already the entire encoded shot file."""
    return int(start_frame) <= 0 and int(frame_count) == int(total_frames) and int(frame_count) > 0


def _trim_shot_slice(src_path, start_frame, frame_count, dest):
    """Trim a frame-exact contiguous body slice from a pre-rendered shot clip."""
    start = max(0, int(start_frame))
    count = int(frame_count)
    if count <= 0:
        raise ValueError(f"frame_count must be positive, got {count}")
    vf = f"trim=start_frame={start}:end_frame={start + count},setpts=PTS-STARTPTS"
    enc = _INTER_ENC_ARGS if Path(dest).suffix.lower() == paths.INTERMEDIATE_EXT else _ENC_ARGS
    run(["-i", str(src_path), "-an", "-vf", vf, "-frames:v", str(count), *enc, str(dest)])
    return Path(dest)


def _stitch_timeline(shot_files, cuts, lengths, leads, totals, folder):
    """Build exact frame-conserving concat segments for the O(N) linear pipeline.

    Hard-cut-to-hard-cut shots go straight into the concat list untouched (zero re-encode).
    Only shots adjacent to a bridge or composite are body-trimmed.
    Returns ``(segments, temps, frame_counts)``.
    """
    n = len(shot_files)
    if n == 0:
        raise ValueError("No shots to stitch.")

    take_left = [0] * n
    take_right = [0] * n
    for i in range(1, n):
        take_right[i - 1] += cuts[i]["take_r"]
        take_left[i] += cuts[i]["take_l"]

    # Pre-render all motion_bridge cuts inside ONE .venv worker process to avoid
    # Windows 11 Build 26300 RuntimeBroker 64 MB commit-block leaks from repeated spawns.
    mb_jobs = []
    for i in range(n - 1):
        cut = cuts[i + 1]
        if cut["kind"] != "motion_bridge":
            continue
        a_start = max(0, leads[i] + lengths[i] - cut["take_r"])
        b_start = leads[i + 1]
        bridge_path = folder / f"_mbridge_{i + 1:03d}{paths.INTERMEDIATE_EXT}"
        mb_jobs.append({
            "cut_idx": i + 1,
            "a_path": shot_files[i],
            "b_path": shot_files[i + 1],
            "a_start_frame": a_start,
            "b_start_frame": b_start,
            "a_frames": cut["take_r"],
            "b_frames": cut["take_l"],
            "bridge_spec": cut["spec"],
            "dest": bridge_path,
            "fps": FPS,
        })
    mb_status = {}
    if mb_jobs:
        try:
            mb_status = motion_compositor.render_motion_bridges_batch(mb_jobs)
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            mb_status = {str(Path(j["dest"]).resolve()): str(exc) for j in mb_jobs}

    segments = []
    temps = []
    frame_counts = []
    for i in range(n):
        body_start = leads[i] + take_left[i]
        body_frames = lengths[i] - take_left[i] - take_right[i]
        if body_frames > 0:
            if _slice_is_complete(body_start, body_frames, totals[i]):
                segments.append(Path(shot_files[i]))
            else:
                body_path = folder / f"_body_{i:03d}{paths.INTERMEDIATE_EXT}"
                _trim_shot_slice(shot_files[i], body_start, body_frames, body_path)
                segments.append(body_path)
                temps.append(body_path)
            frame_counts.append(body_frames)

        if i + 1 < n:
            cut = cuts[i + 1]
            kind = cut["kind"]
            if kind == "cut":
                continue
            out_frames = cut["out_frames"]
            a_start = max(0, leads[i] + lengths[i] - cut["take_r"])
            if kind in ("overlap", "composite"):
                b_start = max(0, leads[i + 1] - cut["take_r"])
            else:
                b_start = leads[i + 1]

            if kind == "composite":
                comp_path = folder / f"_comp_{i + 1:03d}{paths.INTERMEDIATE_EXT}"
                compositor.render_composite(
                    run,
                    shot_files[i],
                    shot_files[i + 1],
                    cut["spec"],
                    a_start_frame=a_start,
                    b_start_frame=b_start,
                    overlap_frames=out_frames,
                    dest=comp_path,
                    enc_args=_INTER_ENC_ARGS,
                    fps=FPS,
                )
                segments.append(comp_path)
                temps.append(comp_path)
                frame_counts.append(out_frames)
            elif kind == "motion_bridge":
                bridge_path = folder / f"_mbridge_{i + 1:03d}{paths.INTERMEDIATE_EXT}"
                err_msg = mb_status.get(str(bridge_path.resolve()), "missing")
                if err_msg or not bridge_path.is_file() or bridge_path.stat().st_size == 0:
                    fallback_tr = str(cut["spec"].get("fallback_transition") or "whip_left")
                    if not transitions.is_bridge_transition(fallback_tr):
                        fallback_tr = "whip_left"
                    transitions.render_bridge(
                        run,
                        shot_files[i],
                        shot_files[i + 1],
                        fallback_tr,
                        out_frames,
                        bridge_path,
                        _INTER_ENC_ARGS,
                        fps=FPS,
                        a_start_frame=a_start,
                        b_start_frame=b_start,
                    )
                segments.append(bridge_path)
                temps.append(bridge_path)
                frame_counts.append(out_frames)
            else:
                bridge_path = folder / f"_bridge_{i + 1:03d}{paths.INTERMEDIATE_EXT}"
                transitions.render_bridge(
                    run,
                    shot_files[i],
                    shot_files[i + 1],
                    cut["name"],
                    out_frames,
                    bridge_path,
                    _INTER_ENC_ARGS,
                    fps=FPS,
                    a_start_frame=a_start,
                    b_start_frame=b_start,
                    anchor_xy=cut.get("anchor_xy"),
                    peak_blur=cut.get("peak_blur"),
                )
                segments.append(bridge_path)
                temps.append(bridge_path)
                frame_counts.append(out_frames)

    return segments, temps, frame_counts


def _hollywood_slot_meta(item, idx, local_drops=()):
    """Build flow_presets.select_preset metadata dict from a render plan item."""
    if not isinstance(item, dict):
        return {}
    st = float(item.get("start") or 0.0)
    is_drop = bool(item.get("is_drop")) or any(abs(st - float(d)) <= 0.12 for d in (local_drops or ()))
    meta = {
        "idx": idx,
        "role": str(item.get("role") or ""),
        "action_class": str(item.get("action_class") or ""),
        "fb_mag": float(item.get("fb_mag") if item.get("fb_mag") is not None else item.get("motion", 0.014)),
        "orbit_dir": str(item.get("orbit_dir") or "R2L"),
        "is_drop": is_drop,
        "static_reframe_x": float(item.get("static_reframe_x") or 0.0),
        "static_reframe_y": float(item.get("static_reframe_y") or 0.0),
        "pose_aligned": bool(item.get("pose_aligned", False)),
        "manga_invert_first": bool(item.get("manga_invert_first", False)),
        "cross_dissolve_in_frames": int(item.get("cross_dissolve_in_frames") or 0),
    }
    if item.get("preset"):
        meta["preset"] = str(item["preset"])
    for key in ("bridge_out", "speed_graph", "shake", "breath"):
        if item.get(key):
            meta[key] = item[key]
    return meta


def _apply_hollywood_preset_to_shot(
    shot_path,
    expected_frames,
    preset_cfg,
    fp_mod,
    *,
    in_bridge=None,
    out_bridge=None,
    in_is_drop=False,
    w=1920,
    h=1080,
):
    """Opt-in post-process: strip letterbox + apply flow_presets to a rendered shot clip."""
    try:
        import cv2  # noqa: F401
        import numpy as np
    except ImportError:
        return  # Gracefully skip OpenCV/NumPy preset post-processing under pure-stdlib python -B -S.

    tool = ffmpeg()
    if not tool:
        raise ValueError("FFmpeg was not found. Put ffmpeg.exe in tools/ or on PATH.")
    raw = subprocess.check_output(
        [
            str(tool), "-nostdin", "-v", "error",
            "-i", str(shot_path), "-an",
            "-vf", f"scale={w}:{h},format=bgr24",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
        ],
        timeout=120,
    )
    fb = w * h * 3
    n = len(raw) // fb
    if n == 0:
        return
    src_frames = [
        np.frombuffer(raw, dtype=np.uint8, count=fb, offset=j * fb).reshape((h, w, 3)).copy()
        for j in range(n)
    ]
    src_frames, _ = fp_mod.auto_crop_letterbox(src_frames, w, h)
    n_out = max(1, int(expected_frames or n))
    out_frames = fp_mod.apply_slot_preset(
        src_frames,
        n_out,
        preset_cfg,
        in_bridge=in_bridge,
        out_bridge=out_bridge,
        in_is_drop=in_is_drop,
    )
    tmp = Path(shot_path).with_name(f"{Path(shot_path).stem}._hw{paths.INTERMEDIATE_EXT}")
    enc_args = _INTER_ENC_ARGS if str(shot_path).endswith(paths.INTERMEDIATE_EXT) else _ENC_ARGS
    cmd = [
        str(tool), "-nostdin", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
        *enc_args,
        str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for f in out_frames:
            proc.stdin.write(np.ascontiguousarray(f).tobytes())
        proc.stdin.close()
        err = proc.stderr.read() if proc.stderr else b""
        rc = proc.wait(timeout=180)
        if rc != 0:
            raise RuntimeError(f"Hollywood preset re-encode failed rc={rc}: {err.decode('utf-8', 'replace')[:400]}")
    finally:
        if proc.stderr:
            proc.stderr.close()
    tmp.replace(shot_path)


def render(dest, clips, plan, music, duration, title, look=None, keep_shots=False,
           framing="full", phrases=None, drops=None, climax=None,
           fx_intensity="balanced", tracks=None, start=0.0,
           interp_mode="off", interp_model="auto", interp_device="auto",
           interp_max_factor=2, interp_img_ext=interpolate.DEFAULT_IMG_EXT, interp_cache_dir=None,
           flowframes_base=None, interp_report=None, title_card=None,
           intro_s=0.75, outro_s=0.60, sfx_mode="auto", sfx_dir=None,
           risers=None, skip_interp_shots=None, enable_upscale=True, upscale_cache_dir=None,
           use_lut_3d=False, motion_compositor_enabled=False, bridged_transitions=True,
           sentence_graph=None, on_screen_lyrics=False, lyric_style="auto",
           lyric_density="drop_only", lyric_font="auto", lyric_composite="auto",
           sfx_variety=True, export_resolve_baked=True, hollywood_presets=True):
    limits.ensure_headroom(starting=True)
    dest = Path(dest)
    parts = dest / "shots"
    parts.mkdir(parents=True, exist_ok=True)
    for old in list(parts.glob("shot-*.mp4")) + list(parts.glob(f"shot-*{paths.INTERMEDIATE_EXT}")):
        old.unlink()
    for pattern in ("_body_*.mp4", "_bridge_*.mp4", "_comp_*.mp4", "_master_raw.mp4",
                    f"_body_*{paths.INTERMEDIATE_EXT}", f"_bridge_*{paths.INTERMEDIATE_EXT}",
                    f"_comp_*{paths.INTERMEDIATE_EXT}", f"_master_raw{paths.INTERMEDIATE_EXT}",
                    "_concat_linear.txt"):
        for old in parts.glob(pattern):
            old.unlink()

    target = round(duration * FPS)
    plan = [dict(item) for item in plan]
    lengths, cursor = [], 0
    for i, item in enumerate(plan):
        frames = max(1, round((item["end"] - item["start"]) * FPS))
        if i == len(plan) - 1:
            frames = max(1, target - cursor)
            item["end"] = item["start"] + frames / FPS
        lengths.append(frames)
        cursor += frames

    cuts, preroll, tail = _plan_cuts(
        plan, lengths, motion_compositor_enabled=bool(motion_compositor_enabled and bridged_transitions)
    )
    look = look or next((item.get("look") for item in plan if item.get("look")), "native")
    look_key = str(look or "native").strip().lower() or "native"
    norm_map = _build_norm_map(tracks, look=look_key, plan=plan)
    cuts_map = _track_cuts_map(tracks)

    # Optional Flowframes optical-flow interpolation for budgeted slow-mo/speed-ramp shots.
    mode_key = str(interp_mode or "off").strip().lower()
    if mode_key not in interpolate.INTERP_MODES:
        mode_key = "off"
    interp_candidates = {}
    interp_stats = {
        "enabled": False, "mode": mode_key, "engine": "rife-ncnn",
        "model": str(interp_model or "auto"), "max_factor": int(interp_max_factor or 2),
        "shots_interpolated": 0, "total_source_s": 0.0, "peak_temp_mb": 0.0,
        "proxy_total_mb": 0.0, "elapsed_s": 0.0, "shots": [], "fallbacks": [],
        "gpu_process_launches": {"upscale": 0, "rife": 0, "total": 0},
    }
    if mode_key in ("auto", "on"):
        caps = interpolate.capabilities(flowframes_base)
        if not caps["available"]:
            if mode_key == "on":
                raise ValueError(caps["reason"])
            interp_stats["fallbacks"].append(caps["reason"])
        else:
            interp_stats["enabled"] = True
            interp_candidates = interpolate.select_candidates(
                plan, clips, duration, max_factor=interp_max_factor
            )

    interp_dir = dest / "interp"
    upscale_dir = dest / "upscale"
    skip_set = {int(s) for s in (skip_interp_shots or ())}
    can_upscale = bool(enable_upscale and upscale.is_available())
    up_cache = Path(upscale_cache_dir) if upscale_cache_dir else (dest.parent / "_upscale_cache")
    framing_key = str(framing or "full").strip().lower() or "full"
    local_drops = finishing.window_drops(drops, start, duration) if drops else []
    hollywood_cfgs = None
    _hollywood_fp = None
    if hollywood_presets:
        from . import flow_presets as _hollywood_fp  # lazy import: keep render.py stdlib-safe

        hollywood_cfgs = []
        recent_presets = []
        for idx_p, item_p in enumerate(plan):
            nxt_p = plan[idx_p + 1] if idx_p + 1 < len(plan) else None
            meta_p = _hollywood_slot_meta(item_p, idx_p, local_drops)
            nxt_meta_p = _hollywood_slot_meta(nxt_p, idx_p + 1, local_drops) if nxt_p else None
            cfg_p = _hollywood_fp.select_preset(meta_p, next_slot_meta=nxt_meta_p, recent_presets=recent_presets)
            hollywood_cfgs.append(cfg_p)
            recent_presets.append(cfg_p["name"])
    intro_on = intro_s is not None and float(intro_s or 0.0) > 0.0
    outro_on = outro_s is not None and float(outro_s or 0.0) > 0.0
    use_adjustment = (
        (look_key in finishing.ADJUSTMENT_LOOKS and look_key != "native")
        or framing_key != "full"
        or bool(local_drops)
        or bool(title_card)
        or intro_on
        or outro_on
    )
    shot_look = "native" if use_adjustment else look_key

    files, xml_shots, leads, totals, cursor = [], [], [], [], 0
    temps = []
    silent = dest / f"picture{paths.INTERMEDIATE_EXT}"
    matte_index = compositor.load_matte_index(dest)
    if matte_index:
        lyric_pack = lyrics.load_lyrics_from_work(dest)
        compositor.apply_signature_set_pieces(plan, matte_index, lyrics=lyric_pack)
    final = dest / "edit.mp4"
    mixed_audio = None
    try:
        # Pre-batch all SD (<720p) Real-ESRGAN upscales into ONE Vulkan process launch
        # to avoid Windows 11 Build 26300 RuntimeBroker 64 MB commit-block leaks.
        upscale_results = {}
        if can_upscale:
            up_jobs = []
            for i, item in enumerate(plan):
                raw_clip = clips[item["excerpt"]["clip"] - 1]
                src_h = getattr(raw_clip, "height", None)
                if not src_h or int(src_h) >= 720:
                    continue
                win_start, win_len, _s, _l, _isp, _act, _spd, _sb, _vis = _shot_source_window(
                    raw_clip, item, preroll=preroll[i], handle=tail[i]
                )
                clip_s = raw_clip.frames / raw_clip.fps if raw_clip.fps else 0.0
                up_jobs.append({
                    "shot_idx": i,
                    "clip_path": raw_clip.path,
                    "clip_seconds": clip_s,
                    "src_start": win_start,
                    "src_dur": win_len,
                    "src_height": src_h,
                    "dest_mp4": upscale_dir / f"shot-{i:03d}{paths.INTERMEDIATE_EXT}",
                    "src_fps": raw_clip.fps or FPS,
                })
            if up_jobs:
                try:
                    upscale_results = upscale.upscale_batch(
                        up_jobs, cache_dir=up_cache, scratch_root=parts,
                    )
                    if any(not v.get("cached") for v in upscale_results.values()):
                        interp_stats["gpu_process_launches"]["upscale"] += 1
                except (ValueError, OSError, subprocess.SubprocessError):
                    upscale_results = {}

        # Pre-batch all eligible slow-mo shots into ONE rife-ncnn-vulkan launch!
        batched_interp_results = {}
        if interp_candidates:
            rife_jobs = []
            for i, item in enumerate(plan):
                cand = interp_candidates.get(i)
                if not cand or i in skip_set or float(cand.get("min_speed", 1.0)) >= 0.90:
                    continue
                raw_clip = clips[item["excerpt"]["clip"] - 1]
                win_start, win_len, _s, _l, _isp, _act, _spd, _sb, _vis = _shot_source_window(
                    raw_clip, item, preroll=preroll[i], handle=tail[i]
                )
                subspan = cand.get("subspan")
                if subspan and len(subspan) == 2:
                    rife_start, rife_dur = float(subspan[0]), float(subspan[1])
                else:
                    rife_start, rife_dur = win_start, win_len
                intra_cuts = tuple(cuts_map.get(item["excerpt"]["clip"], ())) + tuple(item.get("intra_impacts") or ())
                clip_s = raw_clip.frames / raw_clip.fps if raw_clip.fps else 0.0
                up_res = upscale_results.get(i)
                if up_res and up_res.get("path"):
                    up_clip = up_res["clip"]
                    up_s = up_clip.frames / up_clip.fps if up_clip.fps else win_len
                    up_rel_start = max(0.0, rife_start - win_start)
                    rife_jobs.append({
                        "shot_idx": i, "clip_path": up_res["path"], "clip_seconds": up_s,
                        "src_start": up_rel_start, "src_dur": min(rife_dur, max(0.05, up_s - up_rel_start)),
                        "dest_mp4": interp_dir / f"shot-{i:03d}-{cand['factor']}x{paths.INTERMEDIATE_EXT}",
                        "src_fps": raw_clip.fps or FPS, "factor": cand["factor"],
                        "max_factor": interp_max_factor,
                        "cut_times": tuple(float(t) - win_start for t in (item.get("intra_impacts") or ()) if float(t) >= win_start),
                        "src_height": up_clip.height,
                        "tta": (cand.get("reason") == "apex_slowmo"),
                        "source_id": (f"upscale:{up_res['cache_key']}" if up_res.get("cache_key") else None),
                    })
                else:
                    rife_jobs.append({
                        "shot_idx": i, "clip_path": raw_clip.path, "clip_seconds": clip_s,
                        "src_start": rife_start, "src_dur": rife_dur,
                        "dest_mp4": interp_dir / f"shot-{i:03d}-{cand['factor']}x{paths.INTERMEDIATE_EXT}",
                        "src_fps": raw_clip.fps or FPS, "factor": cand["factor"],
                        "max_factor": interp_max_factor,
                        "cut_times": intra_cuts,
                        "src_height": getattr(raw_clip, "height", None),
                        "tta": (cand.get("reason") == "apex_slowmo"),
                        "source_id": None,
                    })
            if rife_jobs:
                try:
                    batched_interp_results, rife_launches = interpolate.interpolate_batch(
                        rife_jobs, model=interp_model, device=interp_device,
                        img_ext=interp_img_ext, base_dir=flowframes_base,
                        cache_dir=interp_cache_dir, scratch_root=parts,
                    )
                    interp_stats["gpu_process_launches"]["rife"] += int(rife_launches)
                except ValueError as exc:
                    if mode_key == "on":
                        raise
                    interp_stats["fallbacks"].append(f"batch: {exc}")
                    batched_interp_results = {}
        interp_stats["gpu_process_launches"]["total"] = (
            interp_stats["gpu_process_launches"]["upscale"]
            + interp_stats["gpu_process_launches"]["rife"]
        )

        for i, item in enumerate(plan):
            shot = parts / f"shot-{i:03d}{paths.INTERMEDIATE_EXT}"
            norm_filter = item.get("normalize")
            if norm_filter is None:
                norm_filter = norm_map.get(("shot", i), norm_map.get(item["excerpt"]["clip"], ""))

            interp_proxy = None
            raw_clip = clips[item["excerpt"]["clip"] - 1]
            win_start, win_len, _s, _l, _isp, _act, _spd, _sb, _vis = _shot_source_window(
                raw_clip, item, preroll=preroll[i], handle=tail[i]
            )
            clip_s = raw_clip.frames / raw_clip.fps if raw_clip.fps else 0.0
            src_for_interp_path = raw_clip.path
            src_for_interp_start = win_start
            src_for_interp_dur = win_len
            src_for_interp_clip_s = clip_s
            src_for_interp_h = getattr(raw_clip, "height", None)

            # Use batched lazy 480p -> 1080p Real-ESRGAN upscale result BEFORE RIFE.
            up_res = upscale_results.get(i)
            if up_res and up_res.get("path"):
                src_for_interp_path = up_res["path"]
                src_for_interp_start = 0.0
                up_clip = up_res["clip"]
                src_for_interp_clip_s = up_clip.frames / up_clip.fps if up_clip.fps else win_len
                src_for_interp_dur = min(win_len, src_for_interp_clip_s)
                src_for_interp_h = up_clip.height
                item["upscaled"] = {"scale": up_res["scale"], "w": up_res["width"], "h": up_res["height"]}

            cand = interp_candidates.get(i)
            if cand and i not in skip_set and float(cand.get("min_speed", 1.0)) < 0.90:
                proxy_dest = interp_dir / f"shot-{i:03d}-{cand['factor']}x{paths.INTERMEDIATE_EXT}"
                try:
                    interp_proxy = batched_interp_results.get(i)
                    if interp_proxy is None:
                        interp_proxy = interpolate.interpolate_window(
                            clip_path=src_for_interp_path,
                            clip_seconds=src_for_interp_clip_s,
                            src_start=src_for_interp_start,
                            src_dur=src_for_interp_dur,
                            dest_mp4=proxy_dest,
                            src_fps=raw_clip.fps or FPS,
                            factor=cand["factor"],
                            max_factor=interp_max_factor,
                            model=interp_model,
                            device=interp_device,
                            img_ext=interp_img_ext,
                            cut_times=cuts_map.get(item["excerpt"]["clip"], ()) if src_for_interp_start == win_start else (),
                            base_dir=flowframes_base,
                            cache_dir=interp_cache_dir,
                            scratch_root=parts,
                            src_height=src_for_interp_h,
                            tta=(cand.get("reason") == "apex_slowmo"),
                            source_id=(f"upscale:{up_res['cache_key']}" if (up_res and up_res.get("cache_key")) else None),
                        )
                        if not interp_proxy.get("cached"):
                            interp_stats["gpu_process_launches"]["rife"] += 1
                            interp_stats["gpu_process_launches"]["total"] = (
                                interp_stats["gpu_process_launches"]["upscale"]
                                + interp_stats["gpu_process_launches"]["rife"]
                            )
                    interp_dur_s = max(0.0, float(interp_proxy["trim_end"]) - float(interp_proxy["trim_start"]))
                    if interp_proxy and src_for_interp_start == 0.0 and win_start > 0.0:
                        # Adjust both trim bounds back into parent clip coordinates for render_shot offset math.
                        interp_proxy["trim_start"] = win_start + float(interp_proxy.get("trim_start", 0.0))
                        interp_proxy["trim_end"] = win_start + float(interp_proxy.get("trim_end", 0.0))
                    if interp_proxy and "trim_end" in interp_proxy:
                        p_t0 = float(interp_proxy.get("trim_start", 0.0))
                        p_t1 = float(interp_proxy.get("trim_end", 0.0))
                        if p_t0 > win_start + 0.15 or p_t1 < win_start + win_len - 0.25:
                            interp_stats["fallbacks"].append(
                                f"shot {i}: partial subspan proxy [{p_t0:.2f}..{p_t1:.2f}] < window [{win_start:.2f}..{win_start + win_len:.2f}]; using full source"
                            )
                            interp_proxy = None
                    if interp_proxy is not None:
                        interp_stats["shots_interpolated"] += 1
                        interp_stats["total_source_s"] = round(
                            interp_stats["total_source_s"] + interp_dur_s, 3
                        )
                        interp_stats["peak_temp_mb"] = max(interp_stats["peak_temp_mb"], interp_proxy["peak_temp_mb"])
                        interp_stats["proxy_total_mb"] = round(
                            interp_stats["proxy_total_mb"] + interp_proxy["proxy_mb"], 2
                        )
                        interp_stats["elapsed_s"] = round(
                            interp_stats["elapsed_s"] + interp_proxy["elapsed_s"], 2
                        )
                        interp_stats["model"] = interp_proxy["model"]
                        interp_stats["shots"].append({
                            "shot": i, "factor": interp_proxy["factor"], "fps": interp_proxy["fps"],
                            "reason": cand["reason"], "min_speed": cand["min_speed"],
                            "proxy_mb": interp_proxy["proxy_mb"], "cached": interp_proxy["cached"],
                            "proxy": str(interp_proxy["path"]),
                            "cache_file": str(interp_proxy.get("cache_file") or ""),
                            "synthetic_indices": interp_proxy.get("synthetic_indices"),
                            "cut_or_flash_out_indices": interp_proxy.get("cut_or_flash_out_indices", []),
                        })
                        item["interp"] = {
                            "factor": interp_proxy["factor"], "fps": interp_proxy["fps"],
                            "model": interp_proxy["model"], "reason": cand["reason"],
                        }
                except ValueError as exc:
                    if mode_key == "on":
                        raise
                    interp_stats["fallbacks"].append(f"shot {i}: {exc}")
                    interp_proxy = None

            clip, frames, lead, spd, source_body = render_shot(
                clips, item, shot, preroll[i], tail[i],
                look=shot_look,
                normalize=norm_filter,
                interp_proxy=interp_proxy,
                tracks=tracks,
            )
            if hollywood_cfgs is not None and _hollywood_fp is not None:
                cfg_i = hollywood_cfgs[i]
                in_b = None
                out_b = None
                if cfg_i["name"] == _hollywood_fp.PRESET_FUSION_CARRY:
                    if i + 1 < len(hollywood_cfgs):
                        nxt_name = hollywood_cfgs[i + 1]["name"]
                        if nxt_name in (_hollywood_fp.PRESET_FUSION_CARRY, _hollywood_fp.PRESET_IMPACT_SHAKE):
                            out_b = cfg_i["bridge"]
                    if i > 0:
                        prev_c = hollywood_cfgs[i - 1]
                        if prev_c["name"] == _hollywood_fp.PRESET_FUSION_CARRY:
                            in_b = prev_c["bridge"]
                        elif prev_c["name"] == _hollywood_fp.PRESET_CINEMATIC_BREATH and bool(cfg_i.get("is_drop", False)):
                            in_b = cfg_i["bridge"]
                _apply_hollywood_preset_to_shot(
                    shot,
                    lead + frames + tail[i],
                    cfg_i,
                    _hollywood_fp,
                    in_bridge=in_b,
                    out_bridge=out_b,
                    in_is_drop=bool(cfg_i.get("is_drop", False)),
                )
            files.append(shot)
            leads.append(lead)
            totals.append(lead + frames + tail[i])
            if matte_index:
                _apply_shot_cutout(item, shot, totals[-1], matte_index.get(i), parts, i)

            # Prefer the compact trimmed interpolated proxy Clip for DaVinci Resolve XML
            # to keep Resolve RAM low and preserve smooth interpolated slow-mo.
            xml_clip = clip
            interp_meta = None
            if interp_proxy and interp_proxy.get("clip") is not None:
                p_clip = interp_proxy["clip"]
                xml_clip = p_clip
                local_in_s = max(0.0, float(item["excerpt"]["start"]) - float(interp_proxy["trim_start"]))
                source_in = min(max(0, p_clip.frames - 1), round(local_in_s * p_clip.fps))
                interp_meta = {
                    "factor": interp_proxy["factor"],
                    "fps": p_clip.fps,
                    "model": interp_proxy["model"],
                    "proxy": str(interp_proxy["path"]),
                }
            else:
                source_in = round(item["excerpt"]["start"] * clip.fps)

            tx = normalize_transform(item.get("transform"))
            spd_is_spline = _is_spline_speed(spd)
            spd_active = spd_is_spline or speed_is_active(spd)
            source_span = round(source_body * xml_clip.fps) if spd_active else round(frames * xml_clip.fps / FPS)
            source_out = min(xml_clip.frames, max(source_in + 1, source_in + source_span))
            effect_name = item.get("effect") or "none"
            xml_speed_preset = str(spd.get("preset", "normal"))
            if spd_is_spline:
                kfs = velocity.resolve_keyframes(spd, frames, source_in, xml_clip.fps, FPS)
            elif spd_active:
                kfs = speed_keyframes(spd, frames, source_in, xml_clip.fps, FPS)
            elif tx and tx.get("bounce_tail_s"):
                b_curve = velocity.bounce_tail_curve(
                    frames / FPS, source_body, bounce_s=tx["bounce_tail_s"], fps=FPS,
                )
                kfs = velocity.resolve_keyframes(b_curve, frames, source_in, xml_clip.fps, FPS)
                xml_speed_preset = "bounce_tail"
            else:
                kfs = ()
            executed = cuts[i] if i else {"kind": "cut", "out_frames": 0}
            executed_comp = None
            xml_transition = item["transition"] if i else "cut"
            xml_fade = executed.get("out_frames") or 0
            if executed.get("kind") == "composite":
                executed_comp = dict(executed.get("spec") or item.get("composite") or {})
                executed_comp["overlap_frames"] = int(executed.get("out_frames") or 0)
                executed_comp["take_r"] = int(executed.get("take_r") or 0)
                executed_comp["take_l"] = int(executed.get("take_l") or 0)
                xml_transition = "cut"
                xml_fade = 0
            elif item.get("composite"):
                xml_transition = item["transition"] if i else "cut"
            xml_shots.append(_make_shot(
                xml_clip, cursor, cursor + frames, source_in, source_out,
                effect_name in ("punch_in", "punch_out", "zoom_settle", "zoom_punch"),
                xml_transition,
                xml_fade,
                speed=float(spd.get("rate", 1.0)),
                speed_preset=xml_speed_preset,
                speed_keyframes=kfs,
                effect=effect_name,
                composite=executed_comp,
                look=look_key,
                framing=framing_key,
                interp=interp_meta,
                transform=tx,
                transition_anchor_xy=item.get("transition_anchor_xy"),
            ))
            cursor += frames

        if matte_index:
            _apply_cutout_carries(plan, files, totals, parts)
        segments, stitch_temps, _frame_counts = _stitch_timeline(
            files, cuts, lengths, leads, totals, parts
        )
        temps.extend(stitch_temps)

        if len(segments) == 1:
            raw_master = segments[0]
        else:
            raw_master = parts / f"_master_raw{paths.INTERMEDIATE_EXT}"
            concat_list = parts / "_concat_linear.txt"
            concat_list.write_text(
                "\n".join(f"file '{_concat_quote(seg)}'" for seg in segments) + "\n",
                encoding="utf-8",
            )
            temps.append(concat_list)
            temps.append(raw_master)
            run(["-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", "-f", paths.INTERMEDIATE_FMT, str(raw_master)])

        graph = finishing.build_adjustment_graph(
            look_key,
            duration,
            framing=framing_key,
            phrases=phrases,
            drops=local_drops,
            climax=climax,
            fx_intensity=fx_intensity,
            title=title_card,
            intro_s=intro_s,
            outro_s=outro_s,
            use_lut_3d=bool(use_lut_3d),
        )
        if graph == "[0:v]null[out]" and not use_adjustment:
            run(["-i", str(raw_master), "-vf", f"setpts=N/({FPS}*TB)", "-frames:v", str(target), *_FINAL_ENC_ARGS_INTER, str(silent)])
        else:
            finishing.apply_adjustment_pass(run, raw_master, silent, target, graph, _FINAL_ENC_ARGS_INTER, fps=FPS)

        if on_screen_lyrics and sentence_graph and sentence_graph.get("clauses"):
            from . import fonts as _fonts, kinetic_text as _ktext
            picked_font = _fonts.pick_font_for_vibe(lyric_font, look=look_key)
            mattes_dir_use = dest / "mattes"
            if (
                not (mattes_dir_use / "index.json").is_file()
                and (dest / "cuts.json").is_file()
                and getattr(_ktext, "VENV_PYTHON", None)
                and Path(_ktext.VENV_PYTHON).is_file()
            ):
                try:
                    import subprocess as _sp
                    import sys as _sys
                    _mattes_script = Path(__file__).resolve().parents[2] / "extract_mattes.py"
                    if _mattes_script.is_file():
                        _child_env = {
                            k: v for k, v in os.environ.items()
                            if k not in ("CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "HIP_VISIBLE_DEVICES")
                        }
                        _cmd = [
                            str(_ktext.VENV_PYTHON), str(_mattes_script), str(dest),
                            "--model", "isnet", "--limit", "5", "--child", "--json",
                        ]
                        _base_flags = getattr(_sp, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
                        _brk_flag = getattr(_sp, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000) if os.name == "nt" else 0
                        try:
                            _res = _sp.run(
                                _cmd, cwd=str(_mattes_script.parent), env=_child_env,
                                capture_output=True, text=True, timeout=180,
                                creationflags=_base_flags | _brk_flag,
                            )
                        except OSError:
                            _res = _sp.run(
                                _cmd, cwd=str(_mattes_script.parent), env=_child_env,
                                capture_output=True, text=True, timeout=180,
                                creationflags=_base_flags,
                            )
                        if _res.returncode != 0:
                            print(
                                f"[mattes] skipped ({_res.returncode}): {(_res.stderr or '')[-200:].strip()}",
                                file=_sys.stderr,
                            )
                except Exception as _exc:
                    import sys as _sys
                    print(f"[mattes] skipped (exc): {_exc}", file=_sys.stderr)
            text_silent = dest / f"picture_lyrics{paths.INTERMEDIATE_EXT}"
            try:
                kt_kwargs = {
                    "enabled": True, "lyric_style": lyric_style,
                    "lyric_density": lyric_density, "drops": local_drops, "climax": climax,
                    "font_path": picked_font.get("path") or None,
                    "font_choice": lyric_font,
                    "look": look_key,
                    "composite_mode": lyric_composite,
                    "cut_times": [
                        max(
                            0.0,
                            float(item.get("start") or 0.0)
                            - (
                                0.25 if str(item.get("transition") or "cut") == "slow_dissolve"
                                else (0.125 if str(item.get("transition") or "cut") == "dissolve" else 0.0)
                            ),
                        )
                        for idx_p, item in enumerate(plan)
                        if idx_p > 0
                    ],
                    "fps": FPS,
                }
                if (mattes_dir_use / "index.json").is_file():
                    kt_kwargs["mattes_dir"] = str(mattes_dir_use)
                if _ktext.apply_kinetic_lyrics(silent, text_silent, sentence_graph, **kt_kwargs) and text_silent.is_file() and text_silent.stat().st_size > 1024:
                    text_silent.replace(silent)
            finally:
                text_silent.unlink(missing_ok=True)

        sfx_key = sfx.normalize_sfx_mode(sfx_mode)
        custom_sfx_pack = (
            sfx_dir is not None
            and not (Path(sfx_dir) / "_bank" / "index.json").is_file()
        )
        if custom_sfx_pack:
            sfx_events = sfx.plan_sfx_events(
                plan, duration, drops=drops, risers=risers, phrases=phrases,
                sfx_mode=sfx_key, start=start, sfx_variety=bool(sfx_variety),
            )
            stems = sfx.render_audio_stems(sfx_events, dest, duration, sfx_dir=sfx_dir)
            eq_windows = sfx_events.get("eq_windows")
            music_dips = None
        else:
            stems = sfx.build_sfx_stems(
                plan, duration, dest, drops=drops, risers=risers, phrases=phrases,
                sfx_mode=sfx_key, sfx_dir=sfx_dir, start=start,
                sfx_variety=bool(sfx_variety),
            )
            eq_windows = stems.get("eq_windows")
            music_dips = stems.get("music_dips")
        mixed_audio = dest / "master_mix.wav"
        if sfx_key != "off" and stems.get("transitions") and stems.get("impacts"):
            try:
                sfx.mix_master_audio(
                    music, mixed_audio,
                    transitions=stems.get("transitions"),
                    impacts=stems.get("impacts"),
                    eq_windows=eq_windows,
                    sfx_mode=sfx_key,
                    duration=duration,
                    voicelines=stems.get("voicelines"),
                    music_dips=music_dips,
                )
            except TypeError:
                sfx.mix_master_audio(
                    music, mixed_audio,
                    transitions=stems.get("transitions"),
                    impacts=stems.get("impacts"),
                    eq_windows=eq_windows,
                    sfx_mode=sfx_key,
                    duration=duration,
                )
            mux_audio = mixed_audio
        else:
            mux_audio = music
            mixed_audio.unlink(missing_ok=True)
        run(["-i", str(silent), "-i", str(mux_audio), "-c:v", "copy", "-c:a", "aac",
             "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(final)])

        # Phase P4: export pre-look, text-free baked Resolve 18.6 Free shot clips before temp cleanup.
        # Prefer DNxHR HQ .mxf (4:2:2 grading headroom + no Explorer .mp4 thumbnailer leak);
        # fall back to Rec.709 8-bit H.264 .mp4 if FFmpeg rejects non-standard test dimensions.
        baked_shots = []
        if export_resolve_baked and files:
            rmedia = dest / "resolve_media"
            rmedia.mkdir(parents=True, exist_ok=True)
            for old_rm in list(rmedia.glob("shot_*.mxf")) + list(rmedia.glob("shot_*.mp4")):
                old_rm.unlink(missing_ok=True)
            is_pre_look = bool(shot_look == "native")
            for i, shot_file in enumerate(files):
                if not shot_file.is_file():
                    continue
                in_f = max(0, int(leads[i]))
                n_f = max(1, int(lengths[i]))
                out_f_excl = in_f + n_f
                mxf_out = rmedia / f"shot_{i:03d}.mxf"
                mp4_out = rmedia / f"shot_{i:03d}.mp4"
                baked_path = None
                codec_tag = None
                try:
                    run([
                        "-i", str(shot_file),
                        "-vf", f"trim=start_frame={in_f}:end_frame={out_f_excl},setpts=PTS-STARTPTS",
                        "-frames:v", str(n_f), "-an",
                        "-c:v", "dnxhd", "-profile:v", "dnxhr_hq",
                        "-pix_fmt", "yuv422p", "-r", str(FPS),
                        "-colorspace", "bt709", "-color_primaries", "bt709",
                        "-color_trc", "bt709", "-color_range", "tv",
                        "-f", "mxf", str(mxf_out),
                    ])
                    if mxf_out.is_file() and mxf_out.stat().st_size > 1024:
                        baked_path = mxf_out
                        codec_tag = "dnxhr_hq_mxf"
                except Exception:
                    mxf_out.unlink(missing_ok=True)
                if baked_path is None:
                    try:
                        run([
                            "-i", str(shot_file),
                            "-vf", f"trim=start_frame={in_f}:end_frame={out_f_excl},setpts=PTS-STARTPTS",
                            "-frames:v", str(n_f), "-an",
                            "-c:v", "libx264", "-preset", "fast", "-crf", "16",
                            "-pix_fmt", "yuv420p", "-r", str(FPS),
                            "-colorspace", "bt709", "-color_primaries", "bt709",
                            "-color_trc", "bt709", "-color_range", "tv",
                            "-movflags", "+faststart", str(mp4_out),
                        ])
                        if mp4_out.is_file() and mp4_out.stat().st_size > 1024:
                            baked_path = mp4_out
                            codec_tag = "h264_rec709_mp4"
                    except Exception:
                        continue
                if baked_path is None:
                    continue
                p_item = plan[i] if i < len(plan) else {}
                baked_shots.append({
                    "index": i,
                    "path": str(baked_path),
                    "codec": codec_tag,
                    "frames": n_f,
                    "graded": not is_pre_look,
                    "text_burned": False,
                    "transition": str(p_item.get("transition") or "cut") if i else "cut",
                    "effect": str(p_item.get("effect") or "none"),
                    "semantic_sfx": p_item.get("semantic_sfx"),
                })
    finally:
        silent.unlink(missing_ok=True)
        if mixed_audio is not None and mixed_audio != music:
            mixed_audio.unlink(missing_ok=True)
        if not keep_shots:
            for path in temps:
                path.unlink(missing_ok=True)
            for shot_file in files:
                shot_file.unlink(missing_ok=True)
            try:
                parts.rmdir()
            except OSError:
                pass

    if isinstance(interp_report, dict):
        interp_report.clear()
        interp_report.update(interp_stats)

    timeline = dest / "AnimeEditorPlus.xml"
    trans_stem = dest / "sfx_transitions.wav"
    impact_stem = dest / "sfx_impacts.wav"
    sfx_key = sfx.normalize_sfx_mode(sfx_mode)
    export_kwargs = {
        "look": look_key,
        "framing": framing_key,
        "phrases": phrases,
    }
    if sfx_key != "off" and trans_stem.is_file() and impact_stem.is_file():
        export_kwargs["sfx_transitions"] = trans_stem
        export_kwargs["sfx_impacts"] = impact_stem
    try:
        export(timeline, xml_shots, music, title, **export_kwargs)
    except TypeError:
        export(timeline, xml_shots, music, title)
    otio_path = dest / "AnimeEditorPlus.otio"
    otio_kwargs = dict(export_kwargs)
    otio_kwargs["drops"] = drops
    otio_kwargs["risers"] = risers
    try:
        export_otio(otio_path, xml_shots, music, title, **otio_kwargs)
    except Exception:
        otio_path = None
    fcpxml_path = None
    lut_cube = paths.ROOT.parent / "resolve_presets" / "luts" / f"{look_key}.cube"
    repo_lut_cube = Path(__file__).resolve().parents[2] / "resolve_presets" / "luts" / f"{look_key}.cube"
    lut_path = repo_lut_cube if repo_lut_cube.is_file() else (lut_cube if lut_cube.is_file() else None)
    resolve_titles = []
    if sentence_graph and sentence_graph.get("clauses"):
        try:
            from . import fonts as _fonts, kinetic_text as _ktext
            picked_font = _fonts.pick_font_for_vibe(lyric_font, look=look_key)
            font_family = picked_font.get("family") or "Georgia"
            sel = _ktext.select_clauses_for_density(
                sentence_graph, lyric_density=lyric_density, drops=local_drops, climax=climax,
            )
            req_comp = str(lyric_composite or "auto").strip().lower()
            comp_map = {
                "difference": "Difference",
                "exclusion": "Exclusion",
                "overlay": "Overlay",
                "soft_light": "SoftLight",
                "screen": "Screen",
            }
            for cl in sel:
                txt = str(cl.get("text") or " ".join(str(w.get("word") or "") for w in (cl.get("words") or ()))).strip()
                if not txt:
                    continue
                sf = max(0, int(round(float(cl.get("start") or 0.0) * FPS)))
                ef = max(sf + 12, int(round(float(cl.get("end") or (cl.get("start") or 0.0) + 1.5) * FPS)))
                n_words = len([w for w in (cl.get("words") or ()) if str(w.get("word") or "").strip()]) or len(txt.split())
                if req_comp in comp_map:
                    comp_label = comp_map[req_comp]
                else:
                    comp_label = "Difference" if n_words <= 3 else "SoftLight"
                resolve_titles.append({
                    "text": txt,
                    "start": round(float(cl.get("start") or 0.0), 3),
                    "end": round(float(cl.get("end") or 0.0), 3),
                    "start_frame": sf,
                    "duration_frames": ef - sf,
                    "template": "AEP Dracula Blended Text",
                    "font": font_family,
                    "composite_mode": comp_label,
                    "crop_slices": _ktext.compute_word_crop_slices(cl, fps=FPS),
                })
        except Exception:
            resolve_titles = []
    if baked_shots:
        try:
            from src.resolve.fcpxml import export_fcpxml
            fcpxml_out = dest / "AnimeEditorPlus.fcpxml"
            fcpxml_path = export_fcpxml(
                fcpxml_out, baked_shots, music, title,
                look=look_key, framing=framing_key, phrases=phrases,
                drops=local_drops, risers=risers,
                sfx_transitions=export_kwargs.get("sfx_transitions"),
                sfx_impacts=export_kwargs.get("sfx_impacts"),
                sfx_voicelines=(dest / "sfx_voicelines.wav") if (dest / "sfx_voicelines.wav").is_file() else None,
                titles=resolve_titles, fps=FPS,
            )
        except Exception:
            fcpxml_path = None
    try:
        write_resolve_manifest(
            dest, xml_shots, music, title,
            look=look_key, framing=framing_key, phrases=phrases,
            drops=drops, risers=risers,
            sfx_transitions=export_kwargs.get("sfx_transitions"),
            sfx_impacts=export_kwargs.get("sfx_impacts"),
            xml_path=timeline, otio_path=otio_path or (dest / "AnimeEditorPlus.otio"),
            fcpxml_path=fcpxml_path, baked_shots=baked_shots,
            lut_path=lut_path, titles=resolve_titles,
        )
    except Exception:
        pass
    return timeline, final, xml_shots
