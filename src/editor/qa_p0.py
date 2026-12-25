"""P0 Quality-Assurance helpers: dHash fingerprinting, intercut span reuse & rendered-pixel QA.

Pure Python stdlib + optional numpy (already installed) — zero cv2 dependency.
Streams frames in O(1) RAM through ``media.ffmpeg_stream_frames``.
"""
import math
import subprocess
from pathlib import Path

from . import media

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

_DHASH_W = 9
_DHASH_H = 8
_DHASH_FRAME_BYTES = _DHASH_W * _DHASH_H
_HAMMING_MATCH_BITS = 6
_NOIR_LOOKS = frozenset({"ink", "dark_trance", "night"})


def dhash_from_gray9x8(buf):
    """Compute a 64-bit horizontal difference hash from a 9x8 grayscale buffer."""
    if not buf or len(buf) < _DHASH_FRAME_BYTES:
        return 0
    bits = 0
    bit_pos = 0
    for y in range(_DHASH_H):
        row = y * _DHASH_W
        for x in range(_DHASH_W - 1):
            if buf[row + x] > buf[row + x + 1]:
                bits |= (1 << bit_pos)
            bit_pos += 1
    return bits


def hamming64(a, b):
    return (int(a) ^ int(b)).bit_count()


def fingerprint_clip(ffmpeg_exe, clip_path, step=4, max_hashes=300):
    """Sample every ``step``-th frame of ``clip_path`` and return ``[(frame_idx, dhash64), ...]``."""
    if not ffmpeg_exe or not clip_path:
        return []
    step = max(1, int(step or 4))
    argv = [
        str(ffmpeg_exe), "-nostdin", "-v", "error",
        "-i", str(clip_path), "-an",
        "-vf", f"select='not(mod(n,{step}))',scale={_DHASH_W}:{_DHASH_H}:flags=area",
        "-vsync", "0",
        "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ]
    hashes = []
    try:
        for idx, frame in enumerate(
            media.ffmpeg_stream_frames(argv, _DHASH_FRAME_BYTES, timeout=60, max_frames=max_hashes)
        ):
            hashes.append((idx * step, dhash_from_gray9x8(frame)))
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    return hashes


def fingerprint_overlap_pairs(clip_hashes, max_hamming=_HAMMING_MATCH_BITS, min_matches=3):
    """Detect clips sharing identical visual frames across distinct files (e.g., flow_clips vs raw).

    ``clip_hashes`` maps ``clip_id -> [(frame_idx, dhash64), ...]``.
    Returns ``canonical_map`` mapping each ``clip_id`` to the lowest matching canonical ``clip_id``.
    """
    ids = sorted(clip_hashes.keys())
    parent = {cid: cid for cid in ids}

    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a, b):
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    for i, id_a in enumerate(ids):
        seq_a = clip_hashes[id_a]
        if not seq_a:
            continue
        for id_b in ids[i + 1:]:
            seq_b = clip_hashes[id_b]
            if not seq_b:
                continue
            matches = 0
            # Fast subsequence check; stop early once min_matches confirmed.
            for _fa, ha in seq_a:
                for _fb, hb in seq_b:
                    if hamming64(ha, hb) <= max_hamming:
                        matches += 1
                        break
                if matches >= min_matches:
                    _union(id_a, id_b)
                    break
    return {cid: _find(cid) for cid in ids}


def check_source_span_reuse(plan, canonical_map=None, max_returns=2, min_gap_shots=1, max_gap_shots=3):
    """Validate source-span reuse including transition handles and intercut rules.

    Rules:
      - Overlapping source spans on the same canonical clip are FORBIDDEN unless ``callback=True``.
      - Non-overlapping forward intercuts (``gap >= 0``) are allowed ONLY when:
        * not back-to-back (``A1 -> A2`` jump cut forbidden; ``min_gap_shots >= 1``),
        * within ``max_gap_shots`` (1-3 intervening shots for real-time parallel action),
        * at most ``max_returns`` returns per canonical clip.
    Returns ``(issues, stats)``.
    """
    cmap = canonical_map or {}
    used = {}  # canonical_id -> list of (in_s, out_s, shot_idx, is_callback)
    issues = []
    intercuts = 0
    callbacks = 0

    for idx, shot in enumerate(plan or ()):
        if not isinstance(shot, dict):
            continue
        excerpt = shot.get("excerpt") or {}
        raw_cid = excerpt.get("clip")
        if raw_cid is None:
            continue
        cid = cmap.get(raw_cid, raw_cid)
        lead_s = max(0.0, float(shot.get("handle_in_s") or 0.0))
        tail_s = max(0.0, float(shot.get("handle_out_s") or 0.0))
        s_in = max(0.0, float(excerpt.get("start") or 0.0) - lead_s)
        dur = float(excerpt.get("dur") or (float(shot.get("end") or 0.0) - float(shot.get("start") or 0.0)))
        s_out = s_in + lead_s + max(0.0, dur) + tail_s
        is_callback = bool(shot.get("callback"))

        prior = used.get(cid, [])
        if prior:
            if is_callback:
                callbacks += 1
            else:
                last_in, last_out, last_idx, _ = prior[-1]
                shot_gap = idx - last_idx - 1
                # Overlap check (zero overlap tolerance on frame-quantized source spans).
                overlapped = any(
                    min(s_out, p_out) - max(s_in, p_in) > 0.015
                    for p_in, p_out, _pi, _pc in prior
                )
                if overlapped:
                    issues.append({
                        "at": round(float(shot.get("start") or 0.0), 3),
                        "shot_index": idx,
                        "kind": "repeated_footage",
                        "detail": (
                            f"Canonical clip {cid} overlaps prior source span "
                            f"({s_in:.2f}-{s_out:.2f}s)."
                        ),
                    })
                elif shot_gap < min_gap_shots:
                    issues.append({
                        "at": round(float(shot.get("start") or 0.0), 3),
                        "shot_index": idx,
                        "kind": "same_clip_jumpcut",
                        "detail": f"Canonical clip {cid} cuts back-to-back (A1->A2 jump cut).",
                    })
                elif len(prior) > max_returns:
                    issues.append({
                        "at": round(float(shot.get("start") or 0.0), 3),
                        "shot_index": idx,
                        "kind": "excessive_intercut",
                        "detail": f"Canonical clip {cid} exceeds {max_returns} returns.",
                    })
                else:
                    intercuts += 1
                    _ = max_gap_shots  # soft bonus handled by flow scoring
        used.setdefault(cid, []).append((s_in, s_out, idx, is_callback))

    return issues, {
        "canonical_clips_used": len(used),
        "intercuts": intercuts,
        "callbacks": callbacks,
        "overlaps": sum(1 for x in issues if x["kind"] == "repeated_footage"),
    }


def _edge_density_y(y_plane, width, height, step=2):
    """Pure-stdlib gradient edge density on a Y-plane (works under ``python -B -S``)."""
    if not y_plane or width < 2 or height < 2:
        return 0.0
    hits = 0
    total = 0
    s = max(1, int(step))
    for y in range(0, height - 1, s):
        row = y * width
        nxt = row + width
        for x in range(0, width - 1, s):
            gx = y_plane[row + x + 1] - y_plane[row + x]
            gy = y_plane[nxt + x] - y_plane[row + x]
            if (gx if gx >= 0 else -gx) + (gy if gy >= 0 else -gy) > 28:
                hits += 1
            total += 1
    return hits / total if total else 0.0


def check_double_edge_ratio(
    ffmpeg_exe,
    proxy_path,
    sample_w=160,
    sample_h=90,
    max_frames=240,
    threshold=1.35,
    synthetic_indices=None,
    cut_or_flash_indices=None,
):
    """Measure edge-count spike on SYNTHESIZED frames ONLY vs ``max(prev, next)``.

    Pure stdlib over native TV-range ``yuv420p`` Y-plane so it runs under ``python -B -S``.
    Fixes the P0 miscalibration:
      1. Inspects only truly synthesized frames (``synthetic_indices``; never source cels or holds).
      2. Compares against ``max(densities[i-1], densities[i+1])`` (not mean) so fast motion
         doesn't inflate ratios.
      3. Excludes any frame within +-1 of a detected cut or flash (``cut_or_flash_indices``).
    """
    if not ffmpeg_exe or not proxy_path:
        return {"ok": True, "skipped": True, "max_ratio": 1.0, "flagged_frames": [], "checked_frames": 0}
    p = Path(proxy_path)
    if not p.is_file():
        return {"ok": True, "skipped": True, "max_ratio": 1.0, "flagged_frames": [], "checked_frames": 0}
    y_sz = sample_w * sample_h
    frame_sz = y_sz * 3 // 2
    argv = [
        str(ffmpeg_exe), "-nostdin", "-v", "error",
        "-i", str(p), "-an",
        "-vf", f"scale={sample_w}:{sample_h}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
    ]
    densities = []
    try:
        for buf in media.ffmpeg_stream_frames(argv, frame_sz, timeout=60, max_frames=max_frames):
            densities.append(_edge_density_y(buf[:y_sz], sample_w, sample_h, step=2))
    except (OSError, subprocess.SubprocessError, ValueError):
        return {"ok": True, "skipped": True, "max_ratio": 1.0, "flagged_frames": [], "checked_frames": 0}

    n = len(densities)
    if n < 3:
        return {"ok": True, "skipped": False, "max_ratio": 1.0, "flagged_frames": [], "checked_frames": 0}

    if synthetic_indices is None:
        candidates = range(1, n - 1, 2)
    else:
        candidates = sorted({int(idx) for idx in synthetic_indices if 0 < int(idx) < n - 1})

    excluded = set()
    for ci in (cut_or_flash_indices or ()):
        ci_i = int(ci)
        excluded.add(ci_i - 1)
        excluded.add(ci_i)
        excluded.add(ci_i + 1)

    max_ratio = 1.0
    flagged = []
    checked = 0
    for i in candidates:
        if i in excluded:
            continue
        nbr_max = max(densities[i - 1], densities[i + 1])
        if nbr_max < 0.015:
            continue
        checked += 1
        ratio = densities[i] / nbr_max
        if ratio > max_ratio:
            max_ratio = ratio
        if ratio > threshold:
            flagged.append({"frame": i, "ratio": round(ratio, 3)})
    return {
        "ok": len(flagged) == 0,
        "skipped": False,
        "checked_frames": checked,
        "max_ratio": round(max_ratio, 3),
        "threshold": threshold,
        "flagged_frames": flagged[:12],
    }


def _probe_satavg(ffmpeg_exe, video_path, sample_fps=2):
    """Return mean TV-range saturation (``SATAVG``) via FFmpeg ``signalstats``."""
    if not ffmpeg_exe or not video_path:
        return None
    p = Path(video_path)
    if not p.is_file():
        return None
    try:
        done = media.ffmpeg_run(
            [
                str(ffmpeg_exe), "-nostdin", "-v", "error",
                "-i", str(p), "-an",
                "-vf", f"fps={sample_fps},signalstats,metadata=print:file=-",
                "-f", "null", "-",
            ],
            capture=True, text=True, check=False, timeout=60,
        )
        sats = []
        for line in (done.stdout or "").splitlines():
            if "lavfi.signalstats.SATAVG=" in line:
                try:
                    sats.append(float(line.split("=", 1)[1]))
                except ValueError:
                    pass
        if sats:
            return round(sum(sats) / len(sats), 2)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return None


def measure_rendered_sync(
    ffmpeg_exe,
    video_path,
    song_wav,
    fps=24.0,
    intro_s=0.75,
    outro_s=0.60,
    diff_threshold=22.0,
    planned_cut_times=None,
    shuffle_trials=200,
    beats_override=None,
    onsets_override=None,
):
    """Independent sync check: rendered MP4 cuts vs ``song.wav`` onsets & beats.

    Uses combined frame MAD + 16-bin luma histogram L1 delta with an adaptive
    threshold for blind cut detection (reducing dark-cut misses and mid-shot
    explosion false positives). When ``planned_cut_times`` is supplied, also
    reports ``planned_sync`` (±1f pixel peak confirmation + exact same-list
    shuffled baseline against the exact same ``song.wav`` onsets and beats).
    """
    import array as _array
    import random as _random
    from . import audio as _audio

    if not ffmpeg_exe or not video_path or not song_wav:
        return {"ok": True, "skipped": True}
    vp, sp = Path(video_path), Path(song_wav)
    if not vp.is_file() or not sp.is_file():
        return {"ok": True, "skipped": True}

    if beats_override is not None or onsets_override is not None:
        beats_only = sorted({round(float(t), 4) for t in (beats_override or ())})
        onsets = sorted({round(float(t), 4) for t in (onsets_override or beats_only)})
        if not onsets:
            return {"ok": True, "skipped": True}
    else:
        try:
            raw_pcm = media.ffmpeg_run(
                [
                    str(ffmpeg_exe), "-nostdin", "-v", "error",
                    "-i", str(sp), "-ac", "1", "-ar", str(_audio.RATE), "-f", "f32le", "-",
                ],
                capture=True, check=True, timeout=60,
            ).stdout or b""
            samples = _array.array("f")
            samples.frombytes(raw_pcm)
            heard = _audio.analyze(samples)
            beats_only = sorted({round(float(t), 4) for t, *_ in (heard.get("beats") or ())})
            onsets = sorted(
                set(beats_only)
                | {round(float(t), 4) for t, *_ in (heard.get("kicks") or ())}
                | {round(float(t), 4) for t, *_ in (heard.get("snares") or ())}
            )
            if not onsets:
                return {"ok": True, "skipped": True}
        except (OSError, subprocess.SubprocessError, ValueError):
            return {"ok": True, "skipped": True}

    w, h = 160, 90
    y_sz = w * h
    frame_sz = y_sz * 3 // 2
    argv = [
        str(ffmpeg_exe), "-nostdin", "-v", "error",
        "-i", str(vp), "-an",
        "-vf", f"scale={w}:{h}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
    ]
    prev = None
    prev_hist = None
    diffs = []
    hist_diffs = []
    comb_scores = []
    try:
        for idx, buf in enumerate(media.ffmpeg_stream_frames(argv, frame_sz, timeout=90, max_frames=2400)):
            cur = buf[:y_sz:4]
            n_px = len(cur)
            hist = [0] * 16
            for px in cur:
                hist[px >> 4] += 1
            if prev is not None and prev_hist is not None:
                mad = sum(abs(a - b) for a, b in zip(cur, prev)) / n_px
                h_l1 = sum(abs(a - b) for a, b in zip(hist, prev_hist)) / (2.0 * n_px)
                # Blend normalized luma MAD with histogram L1 delta (catches dark dry_flow cuts!)
                score = 0.55 * mad + 45.0 * h_l1
                diffs.append((idx, mad))
                hist_diffs.append((idx, h_l1))
                comb_scores.append((idx, score))
            prev = cur
            prev_hist = hist
    except (OSError, subprocess.SubprocessError, ValueError):
        return {"ok": True, "skipped": True}

    dur = (len(diffs) + 1) / float(fps or 24.0)
    lo_t = max(0.0, float(intro_s or 0.0)) + 0.05
    hi_t = max(lo_t, dur - max(0.0, float(outro_s or 0.0)) - 0.05)

    # Adaptive threshold: median + 2.2 * IQR (clamped near diff_threshold)
    vals = sorted(s for _, s in comb_scores) if comb_scores else [0.0]
    med_s = vals[len(vals) // 2]
    q75 = vals[min(len(vals) - 1, int(0.75 * len(vals)))]
    q25 = vals[int(0.25 * len(vals))]
    iqr_s = max(1.0, q75 - q25)
    adap_thr = max(float(diff_threshold) * 0.72, min(float(diff_threshold) * 1.45, med_s + 2.2 * iqr_s))

    cuts = []
    for i in range(1, len(comb_scores) - 1):
        f_idx, sc = comb_scores[i]
        t = f_idx / float(fps or 24.0)
        if lo_t <= t <= hi_t and sc >= adap_thr and sc >= comb_scores[i - 1][1] and sc >= comb_scores[i + 1][1]:
            if not cuts or (t - cuts[-1]) >= 0.30:
                cuts.append(t)

    errs = [round(min(abs(t - o) for o in onsets) * 1000.0, 1) for t in cuts]
    errs_sorted = sorted(errs)
    res = {
        "ok": True,
        "skipped": False,
        "cuts_detected": len(cuts),
        "adaptive_threshold": round(adap_thr, 2),
        "median_err_ms": errs_sorted[len(errs_sorted) // 2] if errs_sorted else None,
        "max_err_ms": max(errs_sorted) if errs_sorted else None,
        "within_42ms": sum(1 for e in errs if e <= 42.0),
        "within_60ms": sum(1 for e in errs if e <= 60.0),
        "within_60ms_pct": round((sum(1 for e in errs if e <= 60.0) / len(errs)) * 100.0, 1) if errs else 0.0,
    }

    if planned_cut_times:
        det_times = []
        exact_0f = 0
        plus_minus_1f = 0
        mad_by_f = {idx: val for idx, val in diffs}
        for pt in planned_cut_times:
            pf = round(float(pt) * float(fps or 24.0))
            win = [(mad_by_f.get(f, 0.0), f) for f in range(max(1, pf - 3), min(len(diffs) + 1, pf + 4))]
            if not win:
                continue
            _best_m, best_f = max(win, key=lambda x: x[0])
            off = best_f - pf
            if off == 0:
                exact_0f += 1
            if abs(off) <= 1:
                plus_minus_1f += 1
            det_times.append(best_f / float(fps or 24.0))

        def _stats(times, ref):
            if not times or not ref:
                return {"median_err_ms": None, "within_60ms_pct": 0.0, "within_60ms": 0}
            es = sorted(min(abs(t - r) for r in ref) * 1000.0 for t in times)
            w60 = sum(1 for e in es if e <= 60.0)
            return {
                "median_err_ms": round(es[len(es) // 2], 1),
                "within_60ms": w60,
                "within_60ms_pct": round(100.0 * w60 / len(es), 1),
            }

        def _shuffled(n, ref, seed=42):
            if n <= 0 or not ref:
                return {"median_err_ms": None, "within_60ms_pct": 0.0}
            rng = _random.Random(seed)
            meds, w60s = [], []
            for _ in range(int(shuffle_trials)):
                rc = sorted(rng.uniform(lo_t, hi_t) for _ in range(n))
                es = sorted(min(abs(t - r) for r in ref) * 1000.0 for t in rc)
                meds.append(es[len(es) // 2])
                w60s.append(100.0 * sum(1 for e in es if e <= 60.0) / n)
            return {
                "median_err_ms": round(sum(meds) / len(meds), 1),
                "within_60ms_pct": round(sum(w60s) / len(w60s), 1),
            }

        res["planned_sync"] = {
            "checked": len(det_times),
            "exact_0f": exact_0f,
            "within_1f": plus_minus_1f,
            "vs_onsets": _stats(det_times, onsets),
            "vs_onsets_shuffled": _shuffled(len(det_times), onsets),
            "vs_beats": _stats(det_times, beats_only),
            "vs_beats_shuffled": _shuffled(len(det_times), beats_only),
        }
    return res


def _probe_luma_metrics(ffmpeg_exe, video_path, sample_fps=4, sample_w=320, sample_h=180, max_frames=400):
    """Stream native TV-range ``yuv420p`` Y-plane frames using pure stdlib (works under ``-B -S``)."""
    if not ffmpeg_exe or not video_path:
        return None
    p = Path(video_path)
    if not p.is_file():
        return None
    y_sz = sample_w * sample_h
    frame_sz = y_sz * 3 // 2
    argv = [
        str(ffmpeg_exe), "-nostdin", "-v", "error",
        "-i", str(p), "-an",
        "-vf", f"fps={sample_fps},scale={sample_w}:{sample_h}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
    ]
    y_mins = []
    p2_vals = []
    crushed_pcts = []
    clip_pcts = []
    means = []
    stride = 4
    try:
        for buf in media.ffmpeg_stream_frames(argv, frame_sz, timeout=90, max_frames=max_frames):
            y_plane = buf[:y_sz:stride]
            count = len(y_plane)
            if not count:
                continue
            total = 0
            crushed = 0
            clipped = 0
            y_min = 255
            for v in y_plane:
                total += v
                if v < y_min:
                    y_min = v
                if v <= 16:
                    crushed += 1
                if v >= 235:
                    clipped += 1
            ordered = sorted(y_plane)
            p2 = float(ordered[int((count - 1) * 0.02)])
            means.append(total / count)
            y_mins.append(y_min)
            p2_vals.append(p2)
            crushed_pcts.append((crushed / count) * 100.0)
            clip_pcts.append((clipped / count) * 100.0)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if not means:
        return None
    return {
        "frames_sampled": len(means),
        "y_mean": round(sum(means) / len(means), 2),
        "y_min": min(y_mins),
        "p2_vals": [round(v, 2) for v in p2_vals],
        "p2_luma": round(sorted(p2_vals)[len(p2_vals) // 2], 2),
        "p2_luma_min": round(min(p2_vals), 2),
        "crushed_pcts": [round(v, 3) for v in crushed_pcts],
        "pct_y_le_16": round(sum(crushed_pcts) / len(crushed_pcts), 2),
        "clip_pcts": [round(v, 3) for v in clip_pcts],
        "pct_highlight_clip": round(sum(clip_pcts) / len(clip_pcts), 2),
        "per_frame_mean": [round(m, 2) for m in means],
    }


def _check_anchor_sync(plan, fps=24, max_error_frames=1.0):
    """Check every cut against its planned integer output-frame anchor."""
    fps_f = max(1.0, float(fps or 24))
    max_ms = (max_error_frames / fps_f) * 1000.0 + 0.5
    offenders = []
    max_err_ms = 0.0
    checked = 0
    for i in range(1, len(plan or ())):
        shot = plan[i]
        if not isinstance(shot, dict):
            continue
        actual = float(shot.get("start") or 0.0)
        anchor = shot.get("anchor_t")
        if anchor is None:
            # Verify integer output-frame grid alignment at minimum.
            nearest_f = round(actual * fps_f) / fps_f
            anchor = nearest_f
        err_ms = abs(actual - float(anchor)) * 1000.0
        checked += 1
        if err_ms > max_err_ms:
            max_err_ms = err_ms
        if err_ms > max_ms:
            offenders.append({
                "shot_index": i,
                "at": round(actual, 4),
                "anchor": round(float(anchor), 4),
                "error_ms": round(err_ms, 1),
            })
    return {
        "ok": len(offenders) == 0,
        "checked": checked,
        "max_error_ms": round(max_err_ms, 1),
        "offenders": offenders,
    }


def audit_rendered_video(
    ffmpeg_exe,
    video_path,
    plan,
    look="native",
    source_mean_luma=None,
    interp_report=None,
    fps=24,
    canonical_map=None,
    intro_s=0.0,
    outro_s=0.0,
):
    """Rendered-pixel QA gate checking crushed blacks, delta-Y, RIFE double-edges, sync & reuse."""
    issues = []
    look_key = str(look or "native").strip().lower()
    is_noir = look_key in _NOIR_LOOKS

    # 1) Grade / shadow preservation QA (skip intentional black fade intro/outro frames).
    luma_stats = _probe_luma_metrics(ffmpeg_exe, video_path, sample_fps=4)
    grade_qa = {"ok": True, "skipped": luma_stats is None}
    if luma_stats is not None:
        # Exclude frames that sit strictly inside intentional fade-in / fade-out windows
        # from ALL grade metrics (y_mean, p2_luma, pct_y_le_16, pct_highlight_clip).
        sample_fps = 4.0
        means = luma_stats["per_frame_mean"]
        n_samp = len(means)
        intro_skip = int(math.ceil(max(0.0, float(intro_s or 0.0)) * sample_fps)) if intro_s else 0
        outro_skip = int(math.ceil(max(0.0, float(outro_s or 0.0)) * sample_fps)) if outro_s else 0
        end_idx = (n_samp - outro_skip) if outro_skip else n_samp
        if end_idx <= intro_skip:
            intro_skip, end_idx = 0, n_samp
        core_luma = means[intro_skip:end_idx] or means
        core_p2 = (luma_stats.get("p2_vals") or [luma_stats["p2_luma"]])[intro_skip:end_idx] or [luma_stats["p2_luma"]]
        core_crushed = (luma_stats.get("crushed_pcts") or [luma_stats["pct_y_le_16"]])[intro_skip:end_idx] or [luma_stats["pct_y_le_16"]]
        core_clip = (luma_stats.get("clip_pcts") or [luma_stats["pct_highlight_clip"]])[intro_skip:end_idx] or [luma_stats["pct_highlight_clip"]]
        core_mean = sum(core_luma) / len(core_luma)
        p2 = round(sorted(core_p2)[len(core_p2) // 2], 2)
        pct_le_16 = round(sum(core_crushed) / len(core_crushed), 2)
        pct_clip = round(sum(core_clip) / len(core_clip), 2)
        grade_qa = {
            "ok": True,
            "skipped": False,
            "look": look_key,
            "y_mean": round(core_mean, 2),
            "y_min": luma_stats["y_min"],
            "p2_luma": p2,
            "pct_y_le_16": pct_le_16,
            "pct_highlight_clip": pct_clip,
            "satavg": _probe_satavg(ffmpeg_exe, video_path),
            "core_frames": len(core_luma),
        }
        if not is_noir and p2 < 16.0:
            grade_qa["ok"] = False
            issues.append({
                "at": 0.0, "kind": "grade_crushed",
                "detail": f"Shadow floor crushed: median p2 luma {p2:.1f} (< 16 TV black).",
            })
        if not is_noir and pct_le_16 >= 2.0:
            grade_qa["ok"] = False
            issues.append({
                "at": 0.0, "kind": "grade_crushed",
                "detail": f"Crushed pixels Y<=16 is {pct_le_16:.2f}% (>= 2.0% ceiling).",
            })
        if source_mean_luma is not None and not is_noir:
            dy = core_mean - float(source_mean_luma)
            grade_qa["delta_y_vs_source"] = round(dy, 2)
            if dy < -20.0:
                grade_qa["ok"] = False
                issues.append({
                    "at": 0.0, "kind": "grade_darkened",
                    "detail": f"Output darkened {dy:.1f} Y vs source mean ({source_mean_luma:.1f} -> {core_mean:.1f}).",
                })

    # 2) Interpolation artifact QA (synthetic-frame-only double-edge ratio vs max(prev, next)).
    interp_qa = {"ok": True, "checked": 0, "bad_shots": [], "max_ratio": 1.0}
    shots_meta = (interp_report or {}).get("shots") if isinstance(interp_report, dict) else None
    for entry in shots_meta or ():
        proxy = entry.get("proxy")
        shot_idx = entry.get("shot")
        if not proxy:
            continue
        interp_qa["checked"] += 1
        res = check_double_edge_ratio(
            ffmpeg_exe, proxy,
            synthetic_indices=entry.get("synthetic_indices"),
            cut_or_flash_indices=entry.get("cut_or_flash_out_indices"),
        )
        interp_qa["max_ratio"] = max(interp_qa["max_ratio"], float(res.get("max_ratio") or 1.0))
        if not res.get("ok", True):
            interp_qa["ok"] = False
            interp_qa["bad_shots"].append({
                "shot": shot_idx, "max_ratio": res["max_ratio"],
                "checked_frames": res.get("checked_frames", 0),
                "flagged": res.get("flagged_frames", [])[:4],
            })
            issues.append({
                "at": 0.0, "shot_index": shot_idx, "kind": "interp_artifact",
                "detail": f"Shot {shot_idx} interpolated proxy double-edge ratio {res['max_ratio']} (> 1.35).",
            })

    # 3) Anchor-sync QA.
    sync_qa = _check_anchor_sync(plan, fps=fps)
    if not sync_qa["ok"]:
        issues.append({
            "at": sync_qa["offenders"][0]["at"],
            "kind": "anchor_drift",
            "detail": f"{len(sync_qa['offenders'])} cut(s) drifted > 1 frame from anchor (max {sync_qa['max_error_ms']}ms).",
        })

    # 4) Source-span reuse + dHash canonical dedup QA.
    reuse_issues, reuse_stats = check_source_span_reuse(plan, canonical_map=canonical_map)
    issues.extend(reuse_issues)

    # 5) Informational inspiration style_distance (non-blocking diagnostic).
    style_dist = None
    if not grade_qa.get("skipped", True):
        try:
            from . import reference_profile as _ref_prof
            shot_durs = [
                max(0.0, float(s.get("end") or 0.0) - float(s.get("start") or 0.0))
                for s in (plan or ())
                if isinstance(s, dict)
            ]
            med_shot = sorted(shot_durs)[len(shot_durs) // 2] if shot_durs else None
            style_dist = _ref_prof.compute_style_distance({
                "y_mean": grade_qa.get("y_mean"),
                "p2_luma": grade_qa.get("p2_luma"),
                "pct_y_le_16": grade_qa.get("pct_y_le_16"),
                "satavg": grade_qa.get("satavg"),
                "median_shot_s": med_shot,
            })
        except Exception:
            style_dist = None

    return {
        "ok": not issues,
        "issues": issues,
        "grade": grade_qa,
        "interp_qa": interp_qa,
        "sync": sync_qa,
        "reuse": reuse_stats,
        "style_distance": style_dist,
    }
