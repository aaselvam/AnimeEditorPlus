"""Render a directed plan to a 1080p24 MP4 and an editable XML timeline."""
from pathlib import Path

from . import compositor, finishing, limits, transitions, velocity
from .edit import FPS, Shot
from .looks import (LOOKS, shot_filter, speed_is_active, speed_keyframes,
                    speed_source_seconds, speed_spec, transition_spec)
from .media import ffmpeg, ffmpeg_run
from src.resolve.xml import export

# Fixed codec/timescale params so shot clips and xfade clusters concat cleanly via -c copy.
_TIMESCALE = "12288"
_ENC_ARGS = (
    "-c:v", "libx264", "-preset", "fast", "-crf", "16",
    "-pix_fmt", "yuv420p", "-r", str(FPS), "-video_track_timescale", _TIMESCALE,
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


def _build_norm_map(tracks):
    """Map 1-based clip index -> gentle finishing pre-normalization filter."""
    norm_map = {}
    if not tracks:
        return norm_map
    for idx, track in enumerate(tracks, 1):
        if not isinstance(track, dict):
            continue
        clip_id = track.get("clip", idx)
        samples = track.get("samples")
        if not samples:
            continue
        stats = finishing.compute_clip_stats(samples)
        if stats:
            filt = finishing.shot_normalize_filter(stats)
            if filt:
                norm_map[clip_id] = filt
    return norm_map


def _make_shot(*args, composite=None, look=None, framing=None, **kwargs):
    try:
        return Shot(*args, composite=composite, look=look, framing=framing, **kwargs)
    except TypeError:
        return Shot(*args, **kwargs)


def render_shot(clips, item, dest, preroll=0, handle=0, blur_in=None, blur_out=None,
                tint_in=False, tint_out=False, look="native", edge_in=None, edge_out=None,
                normalize=None):
    excerpt = item["excerpt"]
    clip = clips[excerpt["clip"] - 1]
    slot = max(1, round((item["end"] - item["start"]) * FPS))
    slot_seconds = slot / FPS
    legal = max(1, round(float(excerpt.get("dur") or slot_seconds) * FPS))
    visible = min(slot, legal)
    lead = min(preroll, max(0, round(excerpt["start"] * FPS)))
    lead_seconds = lead / FPS
    total = lead + slot + handle
    start = max(0.0, excerpt["start"] - lead_seconds)
    available = clip.frames / clip.fps if clip.fps else 0

    raw_speed = item.get("speed")
    is_spline = _is_spline_speed(raw_speed)
    if is_spline:
        spd = dict(raw_speed)
        active_speed = spd
        needed_body = velocity.source_seconds(active_speed, slot_seconds)
        if available and start + lead_seconds + needed_body > available + 0.04:
            # Never overrun source media; fall back safely to 1.0x when headroom is short.
            active_speed = None
            is_spline = False
            spd = speed_spec("normal")
    else:
        spd = speed_spec(raw_speed)
        active_speed = spd if speed_is_active(spd) else None
        if active_speed:
            needed_body = speed_source_seconds(active_speed, slot_seconds)
            if available and start + lead_seconds + needed_body > available + 0.04:
                # Never overrun source media; fall back safely to 1.0x when headroom is short.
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

    if available and start + source_len > available:
        if start + needed_no_handle <= available:
            # Keep start anchored; tpad supplies any missing tail handle frames.
            source_len = available - start
        else:
            start = max(0.0, available - needed_no_handle)
            source_len = needed_no_handle

    norm_filter = normalize if normalize is not None else (item.get("normalize") or "")
    # Pass spline specs through so shot_filter can add minterpolate/tmix.
    # compile_setpts owns the actual remap; shot_filter must not emit a second setpts.
    filter_speed = active_speed
    try:
        vf = shot_filter(
            item.get("effect", "none"), total, blur_in, blur_out, tint_in, tint_out,
            correct=item.get("correct"), look=look,
            speed=filter_speed, slot_seconds=slot_seconds, lead_seconds=lead_seconds,
            edge_in=edge_in, edge_out=edge_out,
            normalize=norm_filter, skip_setpts=is_spline,
            slot_frames=slot, preroll_frames=lead,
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
            vf = f"{pts},{vf}"

    # Only pad with a cloned tail when the slot or outgoing transition handle needs extra frames.
    if (not active_speed and slot > visible) or handle > 0:
        pad = max(0.4, (max(0, slot - visible) + handle) / FPS + 0.5)
        vf += f",tpad=stop_mode=clone:stop_duration={pad:.3f}"
    run(["-ss", f"{start:.3f}", "-t", f"{source_len:.3f}", "-i", str(clip.path), "-an",
         "-vf", vf, "-frames:v", str(total), *_ENC_ARGS, str(dest)])
    return clip, slot, lead, spd, source_body


def handles(plan):
    """Split each overlap so the transition midpoint lands on the beat."""
    lengths = [max(1, round((item["end"] - item["start"]) * FPS)) for item in plan]
    preroll = [0] * len(plan)
    tail = [0] * len(plan)
    fade = [0] * len(plan)
    for i in range(1, len(plan)):
        preset = transition_spec(plan[i]["transition"])
        if not preset:
            continue
        want = round(preset["seconds"] * FPS)
        half = max(1, want // 2)
        source_lead = max(0, round(plan[i]["excerpt"]["start"] * FPS))
        can_center = source_lead >= half and lengths[i] > half + 1 and lengths[i - 1] > half + 1
        if can_center:
            tail[i - 1] = min(half, lengths[i - 1] - 2)
            preroll[i] = min(half, lengths[i] - 2, source_lead)
            fade[i] = preroll[i] + tail[i - 1]
        else:
            tail[i - 1] = max(0, min(want, lengths[i] - 2, lengths[i - 1]))
            fade[i] = tail[i - 1]
    return preroll, tail, fade


def overlap_offsets(lengths, preroll, tail, plan):
    """Place each overlap on the real stream, so fades do not eat the timeline."""
    spans = [preroll[i] + lengths[i] + tail[i] for i in range(len(lengths))]
    stream = spans[0]
    offsets = [None]
    for i in range(1, len(lengths)):
        overlap = preroll[i] + tail[i - 1] if transition_spec(plan[i]["transition"]) else 0
        if overlap and overlap < stream and overlap < spans[i]:
            offsets.append(stream - overlap)
            stream = stream + spans[i] - overlap
        else:
            offsets.append(None)
            stream += spans[i]
    return offsets, stream


def cluster_ranges(plan, offsets):
    """Group adjacent shots connected by an xfade; hard cuts stay standalone size-1 clusters."""
    if not plan:
        return []
    clusters = [[0]]
    for i in range(1, len(plan)):
        if transition_spec(plan[i]["transition"]) and offsets[i] is not None:
            clusters[-1].append(i)
        else:
            clusters.append([i])
    return clusters


def _concat_quote(path):
    return str(Path(path).resolve()).replace("\\", "/").replace("'", "'\\''")


def _join_cluster(cluster, parts, plan, spans, preroll, tail, folder, cluster_id):
    """Run xfade strictly inside one small transition cluster, never over the full timeline."""
    temps = []
    current = Path(parts[cluster[0]])
    built = spans[cluster[0]]
    for step_idx, shot_idx in enumerate(cluster[1:], 1):
        preset = transition_spec(plan[shot_idx]["transition"])
        overlap = preroll[shot_idx] + tail[shot_idx - 1]
        out = folder / f"_cluster{cluster_id:03d}_{step_idx:02d}.mp4"
        offset = max(0.0, (built - overlap) / FPS)
        graph = (
            f"[0:v]fps={FPS},settb=1/{FPS},format=yuv420p[a];"
            f"[1:v]fps={FPS},settb=1/{FPS},format=yuv420p[b];"
            f"[a][b]xfade=transition={preset['xfade']}:duration={overlap / FPS:.4f}:offset={offset:.4f}[out]"
        )
        run(["-i", str(current), "-i", str(parts[shot_idx]), "-filter_complex", graph,
             "-map", "[out]", *_ENC_ARGS, str(out)])
        if temps:
            temps[-1].unlink(missing_ok=True)
        temps.append(out)
        built = built + spans[shot_idx] - overlap
        current = out
    return current, temps


def join(parts, plan, lengths, preroll, tail, dest, target, look="native", already_graded=False):
    """Join hard-cut shots with -c copy concat and localize xfades to small clusters (O(N))."""
    if not parts:
        raise ValueError("No shots to join.")
    offsets, _stream = overlap_offsets(lengths, preroll, tail, plan)
    spans = [preroll[i] + lengths[i] + tail[i] for i in range(len(lengths))]
    clusters = cluster_ranges(plan, offsets)
    folder = Path(dest).parent
    segments = []
    temps = []
    try:
        for cluster_id, cluster in enumerate(clusters):
            if len(cluster) == 1:
                segments.append(Path(parts[cluster[0]]))
            else:
                merged, created = _join_cluster(cluster, parts, plan, spans, preroll, tail, folder, cluster_id)
                segments.append(merged)
                temps.extend(created)
        concat_list = folder / "_concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{_concat_quote(seg)}'" for seg in segments) + "\n",
            encoding="utf-8",
        )
        temps.append(concat_list)
        grade = "" if already_graded else (LOOKS.get(look) or "")
        if grade:
            joined = folder / "_joined.mp4"
            temps.append(joined)
            run(["-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(joined)])
            graph = f"[0:v]{grade},tpad=stop_mode=clone:stop_duration=2[out]"
            run(["-i", str(joined), "-filter_complex", graph, "-map", "[out]",
                 "-frames:v", str(target), *_ENC_ARGS, str(dest)])
        elif len(segments) == 1:
            run(["-i", str(segments[0]), "-c", "copy", "-t", f"{target / FPS:.6f}", str(dest)])
        else:
            run(["-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy",
                 "-t", f"{target / FPS:.6f}", str(dest)])
    finally:
        for path in temps:
            path.unlink(missing_ok=True)


def _plan_cuts(plan, lengths):
    """Plan linear O(N) cuts (hard cut, Phase 4 bridge, or Phase 5 composite) with zero drift.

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

        # Priority 2: Phase 4 localized optical/physics micro-bridge.
        tr_name = item.get("transition") or "cut"
        if transitions.is_bridge_transition(tr_name):
            mode, a_frames, b_frames, out_frames = transitions.split_frames(tr_name)
            if mode == "butt":
                if avail_r >= a_frames and avail_l >= b_frames:
                    cuts[i] = {
                        "kind": "butt",
                        "name": tr_name,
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
    run(["-i", str(src_path), "-an", "-vf", vf, "-frames:v", str(count), *_ENC_ARGS, str(dest)])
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
                body_path = folder / f"_body_{i:03d}.mp4"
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
                comp_path = folder / f"_comp_{i + 1:03d}.mp4"
                compositor.render_composite(
                    run,
                    shot_files[i],
                    shot_files[i + 1],
                    cut["spec"],
                    a_start_frame=a_start,
                    b_start_frame=b_start,
                    overlap_frames=out_frames,
                    dest=comp_path,
                    enc_args=_ENC_ARGS,
                    fps=FPS,
                )
                segments.append(comp_path)
                temps.append(comp_path)
                frame_counts.append(out_frames)
            else:
                bridge_path = folder / f"_bridge_{i + 1:03d}.mp4"
                transitions.render_bridge(
                    run,
                    shot_files[i],
                    shot_files[i + 1],
                    cut["name"],
                    out_frames,
                    bridge_path,
                    _ENC_ARGS,
                    fps=FPS,
                    a_start_frame=a_start,
                    b_start_frame=b_start,
                )
                segments.append(bridge_path)
                temps.append(bridge_path)
                frame_counts.append(out_frames)

    return segments, temps, frame_counts


def render(dest, clips, plan, music, duration, title, look=None, keep_shots=False,
           framing="full", phrases=None, drops=None, climax=None,
           fx_intensity="balanced", tracks=None, start=0.0):
    limits.ensure_headroom()
    dest = Path(dest)
    parts = dest / "shots"
    parts.mkdir(parents=True, exist_ok=True)
    for old in parts.glob("shot-*.mp4"):
        old.unlink()
    for pattern in ("_body_*.mp4", "_bridge_*.mp4", "_comp_*.mp4", "_master_raw.mp4", "_concat_linear.txt"):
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

    cuts, preroll, tail = _plan_cuts(plan, lengths)
    norm_map = _build_norm_map(tracks)
    look = look or next((item.get("look") for item in plan if item.get("look")), "native")
    look_key = str(look or "native").strip().lower() or "native"
    framing_key = str(framing or "full").strip().lower() or "full"
    local_drops = finishing.window_drops(drops, start, duration) if drops else []
    use_adjustment = (
        (look_key in finishing.ADJUSTMENT_LOOKS and look_key != "native")
        or framing_key != "full"
        or bool(local_drops)
    )
    shot_look = "native" if use_adjustment else look_key

    files, xml_shots, leads, totals, cursor = [], [], [], [], 0
    temps = []
    silent = dest / "picture.mp4"
    final = dest / "edit.mp4"
    try:
        for i, item in enumerate(plan):
            shot = parts / f"shot-{i:03d}.mp4"
            norm_filter = item.get("normalize")
            if norm_filter is None:
                norm_filter = norm_map.get(item["excerpt"]["clip"], "")
            clip, frames, lead, spd, source_body = render_shot(
                clips, item, shot, preroll[i], tail[i],
                look=shot_look,
                normalize=norm_filter,
            )
            files.append(shot)
            leads.append(lead)
            totals.append(lead + frames + tail[i])

            source_in = round(item["excerpt"]["start"] * clip.fps)
            spd_is_spline = _is_spline_speed(spd)
            spd_active = spd_is_spline or speed_is_active(spd)
            source_span = round(source_body * clip.fps) if spd_active else round(frames * clip.fps / FPS)
            source_out = min(clip.frames, max(source_in + 1, source_in + source_span))
            effect_name = item.get("effect") or "none"
            if spd_is_spline:
                kfs = velocity.resolve_keyframes(spd, frames, source_in, clip.fps, FPS)
            elif spd_active:
                kfs = speed_keyframes(spd, frames, source_in, clip.fps, FPS)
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
                clip, cursor, cursor + frames, source_in, source_out,
                effect_name in ("punch_in", "punch_out", "zoom_settle", "zoom_punch"),
                xml_transition,
                xml_fade,
                speed=float(spd.get("rate", 1.0)),
                speed_preset=str(spd.get("preset", "normal")),
                speed_keyframes=kfs,
                effect=effect_name,
                composite=executed_comp,
                look=look_key,
                framing=framing_key,
            ))
            cursor += frames

        segments, stitch_temps, _frame_counts = _stitch_timeline(
            files, cuts, lengths, leads, totals, parts
        )
        temps.extend(stitch_temps)

        if len(segments) == 1:
            raw_master = segments[0]
        else:
            raw_master = parts / "_master_raw.mp4"
            concat_list = parts / "_concat_linear.txt"
            concat_list.write_text(
                "\n".join(f"file '{_concat_quote(seg)}'" for seg in segments) + "\n",
                encoding="utf-8",
            )
            temps.append(concat_list)
            temps.append(raw_master)
            run(["-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(raw_master)])

        graph = finishing.build_adjustment_graph(
            look_key,
            duration,
            framing=framing_key,
            phrases=phrases,
            drops=local_drops,
            climax=climax,
            fx_intensity=fx_intensity,
        )
        if graph == "[0:v]null[out]" and not use_adjustment:
            run(["-i", str(raw_master), "-c", "copy", "-frames:v", str(target), str(silent)])
        else:
            finishing.apply_adjustment_pass(run, raw_master, silent, target, graph, _ENC_ARGS)

        run(["-i", str(silent), "-i", str(music), "-c:v", "copy", "-c:a", "aac",
             "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(final)])
    finally:
        silent.unlink(missing_ok=True)
        if not keep_shots:
            for path in temps:
                path.unlink(missing_ok=True)
            for shot_file in files:
                shot_file.unlink(missing_ok=True)
            try:
                parts.rmdir()
            except OSError:
                pass

    timeline = dest / "AnimeEditorPlus.xml"
    try:
        export(timeline, xml_shots, music, title, look=look_key, framing=framing_key, phrases=phrases)
    except TypeError:
        export(timeline, xml_shots, music, title)
    return timeline, final, xml_shots
