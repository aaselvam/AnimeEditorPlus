"""Find internal shots and a few matchable cut-handles without storing frames."""
import json
import subprocess
from pathlib import Path

from .eye import (W, H, action_motion, cosine, describe, downsample_luma_2x, downsample_rgb_2x,
                  edge_orientation_hist, fg_grid, foreground, held, held_luma, luma_bytes,
                  split_motion, subject_fill)
from .library import DEFAULT, lookup
from .media import ffmpeg_run, ffmpeg_stream_frames

MAX_SCAN_FRAMES = 3000  # 5 minutes at 10 fps hard cap per clip

HANDLES = 4
MOTION_SCHEMA = 10
SCAN_FPS = 10
PORTAL_KEYS = ("dk_in", "dk_all", "dk_bdr", "dk_cx", "dk_cy", "br_all")
_EMPTY_FG_GRID = [[0, 0, 0, 0] for _ in range(12)]
_EMPTY_EOH = [0.0] * 8
LIVE = {"chase", "slash", "clash", "impact", "camera", "effects"}
STILL = {"hold", "reaction", "dead"}
FAMILY = {
    "chase": "action", "slash": "action", "clash": "action", "camera": "action",
    "impact": "hit", "effects": "hit",
    "hold": "still", "reaction": "still", "dead": "dead",
}


def _round_look(look):
    return {key: round(look[key], 3) for key in ("y", "cx", "cy", "contrast")}


def _round_move(move):
    return {"dx": int(move.get("dx", 0)), "dy": int(move.get("dy", 0)),
            "mag": round(float(move.get("mag", 0)), 2),
            "sad": round(float(move.get("sad", 0)), 2)}


def _round_move_cam(move):
    return {"dx": int(move.get("dx", 0)), "dy": int(move.get("dy", 0)),
            "mag": round(float(move.get("mag", 0)), 2),
            "sad": round(float(move.get("sad", 0)), 2),
            "zoom": round(float(move.get("zoom", 0)), 3),
            "roll": round(float(move.get("roll", 0)), 3)}


def _largest_dark_blob(points, width, height):
    """Return the largest 4-connected interior dark component."""
    remaining = set(points)
    best = []
    while remaining:
        start = remaining.pop()
        stack = [start]
        blob = [start]
        while stack:
            x, y = stack.pop()
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if (nx, ny) in remaining:
                    remaining.remove((nx, ny))
                    stack.append((nx, ny))
                    blob.append((nx, ny))
        if len(blob) > len(best):
            best = blob
    if len(points) >= 8 and len(best) < 0.55 * len(points):
        return []
    return best


def _portal_metrics(cur_luma, width, height):
    """Compact dark/bright portal & border coverage metrics from a luma byte buffer."""
    total = width * height
    if not cur_luma or len(cur_luma) < total or total <= 0:
        return {"dk_in": 0.0, "dk_all": 0.0, "dk_bdr": 0.0, "dk_cx": 0.5, "dk_cy": 0.5, "br_all": 0.0}
    in_pad = 4 if width >= 48 and height >= 24 else max(1, min(2, width // 8, height // 8))
    bdr_pad = 2 if width >= 48 and height >= 24 else 1
    in_x1 = width - in_pad
    in_y1 = height - in_pad
    bdr_x1 = width - bdr_pad
    bdr_y1 = height - bdr_pad
    dk_all = br_all = 0
    dk_in = in_tot = 0
    dk_bdr = bdr_tot = 0
    interior_dark = []
    idx = 0
    for y in range(height):
        in_y = in_pad <= y < in_y1
        bdr_y = y < bdr_pad or y >= bdr_y1
        for x in range(width):
            v = cur_luma[idx]
            is_dk = v < 22
            if is_dk:
                dk_all += 1
            elif v > 215:
                br_all += 1
            if in_y and in_pad <= x < in_x1:
                in_tot += 1
                if is_dk:
                    interior_dark.append((x, y))
            if bdr_y or x < bdr_pad or x >= bdr_x1:
                bdr_tot += 1
                if is_dk:
                    dk_bdr += 1
            idx += 1
    blob = _largest_dark_blob(interior_dark, width, height)
    dk_in = len(blob)
    dk_in_frac = (dk_in / in_tot) if in_tot else 0.0
    if dk_in_frac >= 0.025 and dk_in > 0:
        dk_cx = (sum(x for x, _ in blob) / dk_in) / width
        dk_cy = (sum(y for _, y in blob) / dk_in) / height
    else:
        dk_cx = 0.5
        dk_cy = 0.5
        dk_in_frac = 0.0
    return {
        "dk_in": round(dk_in_frac, 3),
        "dk_all": round(dk_all / total, 3),
        "dk_bdr": round((dk_bdr / bdr_tot) if bdr_tot else 0.0, 3),
        "dk_cx": round(dk_cx, 3),
        "dk_cy": round(dk_cy, 3),
        "br_all": round(br_all / total, 3),
    }


SCALE_W, SCALE_H = 64, 36


def _analyze_frame(index, raw, large_raw, fps, state):
    """Incrementally analyze one frame, short-circuiting held cels and caching luma."""
    has_large = large_raw is not None
    if has_large:
        cur_luma = luma_bytes(large_raw)
        cur_small = downsample_luma_2x(cur_luma, SCALE_W, SCALE_H)
    else:
        cur_luma = luma_bytes(raw)
        cur_small = None

    unique_luma = state["unique_luma"]
    held_now = unique_luma is not None and held_luma(unique_luma, cur_luma)
    still = {"dx": 0, "dy": 0, "mag": 0}
    still_cam = {"dx": 0, "dy": 0, "mag": 0, "zoom": 0.0, "roll": 0.0}
    if held_now and state["unique_look"] is not None:
        look = dict(state["unique_look"])
        look["act_fill"] = 0.0
        look["act_cx"] = look.get("fg_cx", 0.5)
        look["act_cy"] = look.get("fg_cy", 0.5)
        move = {"dx": 0, "dy": 0, "mag": 0, "sad": 0}
        camera, subject, is_hold = dict(still_cam), dict(still), True
    else:
        # Avoid redundant 32x18 foreground/blob work when 64x36 immediately overrides it.
        look = describe(raw, include_fg=not has_large)
        look["fill"] = round(subject_fill(raw), 3)
        if has_large:
            found, fg_mask, fg_bg = foreground(large_raw, SCALE_W, SCALE_H, return_mask=True)
            if found:
                look.update(found)
            look["fg_grid"] = fg_grid(large_raw, mask=fg_mask, bg=fg_bg, width=SCALE_W, height=SCALE_H)
            look["eoh"] = edge_orientation_hist(cur_luma, mask=fg_mask, width=SCALE_W, height=SCALE_H)
            look.update(_portal_metrics(cur_luma, SCALE_W, SCALE_H))
        else:
            look["fg_grid"] = [list(c) for c in _EMPTY_FG_GRID]
            look["eoh"] = list(_EMPTY_EOH)
            look.update(_portal_metrics(cur_luma, W, H))
        if unique_luma is None:
            move = {"dx": 0, "dy": 0, "mag": 0, "sad": 0}
            camera, subject = dict(still_cam), dict(still)
        elif has_large:
            move, camera, subject = split_motion(
                None, None, search=6, width=SCALE_W, height=SCALE_H,
                prev_luma=unique_luma, curr_luma=cur_luma,
                prev_small=state["unique_small"], curr_small=cur_small,
            )
            subject, act_fill, act_cx, act_cy = action_motion(
                None, None, camera, SCALE_W, SCALE_H,
                prev_luma=unique_luma, curr_luma=cur_luma,
            )
            look["act_fill"] = round(act_fill, 3)
            look["act_cx"] = round(act_cx, 3)
            look["act_cy"] = round(act_cy, 3)
        else:
            move, camera, subject = split_motion(
                None, None, prev_luma=unique_luma, curr_luma=cur_luma,
            )
        state["unique_luma"] = cur_luma
        state["unique_small"] = cur_small
        state["unique_look"] = look
        is_hold = False
    look.setdefault("blob", 0.0)
    look.setdefault("act_fill", 0.0)
    look.setdefault("act_cx", look.get("fg_cx", 0.5))
    look.setdefault("act_cy", look.get("fg_cy", 0.5))
    look.setdefault("fg_grid", [list(c) for c in _EMPTY_FG_GRID])
    look.setdefault("eoh", list(_EMPTY_EOH))
    look.setdefault("dk_in", 0.0)
    look.setdefault("dk_all", 0.0)
    look.setdefault("dk_bdr", 0.0)
    look.setdefault("dk_cx", 0.5)
    look.setdefault("dk_cy", 0.5)
    look.setdefault("br_all", 0.0)
    return {
        "t": round(index / fps, 2), "look": look, "move": move,
        "camera": camera, "subject": subject, "hold": is_hold,
    }


def samples_from_raw(frames, fps=SCAN_FPS, large=None):
    """Motion is measured between unique cels. A held frame does not dilute the speed."""
    samples = []
    state = {"unique_luma": None, "unique_small": None, "unique_look": None}
    for index, raw in enumerate(frames):
        large_raw = large[index] if (large and index < len(large)) else None
        samples.append(_analyze_frame(index, raw, large_raw, fps, state))
    return samples


def decode_proxy(ffmpeg, path, fps=SCAN_FPS, width=W, height=H):
    """Decode a tiny RGB proxy stream. Frames stay in memory only for this scan."""
    frame_size = width * height * 3
    return list(ffmpeg_stream_frames(
        [str(ffmpeg), "-nostdin", "-v", "error", "-i", str(path),
         "-vf", f"fps={fps},scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        frame_size, timeout=180, max_frames=MAX_SCAN_FRAMES,
    ))


def scan_samples(ffmpeg, path, fps=SCAN_FPS):
    """Single-pass streamed 64x36 decode, deriving 32x18 in Python with O(1) RAM."""
    frame_size = SCALE_W * SCALE_H * 3
    samples = []
    state = {"unique_luma": None, "unique_small": None, "unique_look": None}
    stream = ffmpeg_stream_frames(
        [str(ffmpeg), "-nostdin", "-v", "error", "-i", str(path),
         "-vf", f"fps={fps},scale={SCALE_W}:{SCALE_H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        frame_size, timeout=180, max_frames=MAX_SCAN_FRAMES,
    )
    for index, large_raw in enumerate(stream):
        small_raw = downsample_rgb_2x(large_raw, SCALE_W, SCALE_H)
        samples.append(_analyze_frame(index, small_raw, large_raw, fps, state))
    return samples


def _window(samples, start, end):
    found = [item for item in samples if start <= item["t"] < end]
    return found or samples[:1]


def _avg(values, default=0.0):
    return sum(values) / len(values) if values else default


def _turns(samples):
    turns = 0
    prev = None
    for item in samples:
        dx, dy = item["move"]["dx"], item["move"]["dy"]
        if abs(dx) < 1 and abs(dy) < 1:
            continue
        sign = (1 if dx > 0 else -1 if dx < 0 else 0, 1 if dy > 0 else -1 if dy < 0 else 0)
        if prev and sign != prev:
            turns += 1
        prev = sign
    return turns


def dead_ranges(samples, seconds):
    """Fade, truly black/still gaps, and near-still tails are unusable as in or out points.

    Dark sakuga frames and 1-2 frame black impact flashes carry strong motion or contrast
    and must NOT be flagged as dead.
    """
    if not samples:
        return [{"t": 0.0, "end": round(seconds, 2)}]
    dead = []
    start = None
    for item in samples:
        look = item.get("look") or {}
        move = item.get("move") or {}
        y = float(look.get("y", 0))
        contrast = float(look.get("contrast", 0))
        mag = float(move.get("mag", 0))
        black = (y < 14 and contrast <= 14 and mag < 10) or (y < 6 and contrast <= 14 and mag < 16)
        if black:
            if start is None:
                start = item["t"]
        elif start is not None:
            end_t = item["t"]
            edge = start <= 0.12 or end_t >= seconds - 0.12
            if (edge and end_t - start >= 0.18) or end_t - start >= 0.35:
                dead.append({"t": round(start, 2), "end": round(end_t, 2)})
            start = None
    if start is not None and seconds - start >= 0.18:
        dead.append({"t": round(start, 2), "end": round(seconds, 2)})
    last_live = None
    for item in samples:
        if item["move"]["mag"] >= 40 and item["look"]["y"] >= 18:
            last_live = item["t"]
    if last_live is None:
        for item in samples:
            if item["move"]["mag"] >= 22 and item["look"]["y"] >= 18:
                last_live = item["t"]
    tail = samples[-1]
    tail_contrast = float((tail.get("look") or {}).get("contrast", 0))
    tail_mag = float((tail.get("move") or {}).get("mag", 0))
    fade = (tail["look"]["y"] < 22 and tail_mag < 16 and tail_contrast <= 22) or (
        len(samples) > 4 and tail["look"]["y"] + 12 < samples[-5]["look"]["y"] and tail["look"]["y"] < 36
        and tail_mag < 18)
    if fade:
        cut = seconds
        for item in reversed(samples):
            if (item["look"]["y"] < 32 or item["look"]["y"] + 8 < tail["look"]["y"] + 20) and item["move"]["mag"] < 22:
                cut = item["t"]
            elif item["look"]["y"] >= 40 or item["move"]["mag"] >= 24:
                break
        for item in reversed([sample for sample in samples if sample["t"] < cut]):
            if item["move"]["mag"] < 16:
                cut = item["t"]
            else:
                break
        if last_live is not None and seconds - last_live >= 0.8:
            after = [item["move"]["mag"] for item in samples if item["t"] > last_live]
            if _avg(after) < 18:
                cut = min(cut, last_live + 0.12)
        if seconds - cut >= 0.35:
            dead.append({"t": round(cut, 2), "end": round(seconds, 2)})
    merged = []
    for span in sorted(dead, key=lambda item: item["t"]):
        if merged and span["t"] <= merged[-1]["end"] + 0.08:
            merged[-1]["end"] = max(merged[-1]["end"], span["end"])
        else:
            merged.append(dict(span))
    return merged


def in_dead(dead, when, pad=0.04):
    return any(span["t"] - pad <= when < span["end"] + pad for span in dead or [])


def live_end(card, seconds):
    dead = card.get("dead") or []
    if dead and dead[-1]["end"] >= seconds - 0.08:
        return max(0.4, dead[-1]["t"])
    return seconds


def shot_cuts(samples, seconds):
    """Split on motion-compensated jumps. Swirl keeps residual low, so it stays one shot."""
    cuts = [0.0]
    if len(samples) < 3:
        return [0.0, round(seconds, 2)]
    residuals = [item["move"]["sad"] for item in samples[1:]] or [1]
    ordered = sorted(residuals)
    median = ordered[len(ordered) // 2] or 1
    for i in range(1, len(samples)):
        prev, cur = samples[i - 1], samples[i]
        residual = cur["move"]["sad"]
        mag = cur["move"]["mag"]
        jump = abs(cur["look"]["y"] - prev["look"]["y"])
        contrast_jump = abs(cur["look"]["contrast"] - prev["look"]["contrast"])
        explained = mag > 8 and residual < mag * 0.58
        hard = residual >= max(14, median * 2.3) and mag >= 16 and (jump >= 18 or contrast_jump >= 16)
        if prev.get("hold") or not hard or explained or cur["t"] - cuts[-1] < 0.4:
            continue
        recover = False
        if i + 1 < len(samples):
            nxt = samples[i + 1]
            recover = abs(nxt["look"]["y"] - prev["look"]["y"]) < max(10, jump * 0.45)
        if recover:
            continue
        cuts.append(cur["t"])
    cuts.append(round(seconds, 2))
    return _hold_splits(samples, cuts)


def _hold_splits(samples, cuts):
    """Break a long action span when the picture sits still, then starts moving again."""
    extra = list(cuts)
    for start, end in zip(cuts, cuts[1:]):
        window = _window(samples, start, end)
        quiet = None
        for item in window:
            still = item["move"]["mag"] < 16
            if still:
                if quiet is None:
                    quiet = item["t"]
            elif quiet is not None:
                if item["t"] - quiet >= 0.4 and quiet - start >= 0.3 and end - item["t"] >= 0.3:
                    extra.extend([quiet, item["t"]])
                quiet = None
        if quiet is not None and end - quiet >= 0.45 and quiet - start >= 0.3:
            extra.append(quiet)
    clean = []
    for when in sorted(extra):
        if not clean or when > clean[-1] + 0.28:
            clean.append(round(when, 2))
    if clean[-1] != round(cuts[-1], 2):
        clean.append(round(cuts[-1], 2))
    return clean


def _active(samples):
    live = [item for item in samples if not item.get("hold")]
    return live or list(samples)


def action_phases(samples):
    """Wind-up, impact, and follow-through. A rising swing is not an out-point."""
    live = _active(samples)
    if len(live) < 3:
        if not samples:
            return []
        start, end = samples[0], samples[-1]
        move = start.get("move") or {}
        return [{"phase": "hold", "t": start["t"], "end": end["t"], "mag": round(float(move.get("mag", 0)), 1),
                 "dx": int(move.get("dx", 0)), "dy": int(move.get("dy", 0)), "spike": False}]

    def mag(item):
        subject = item.get("subject") or {}
        move = item.get("move") or {}
        return max(float(subject.get("mag") or 0), float(move.get("mag") or 0))

    mags = [mag(item) for item in live]
    peak_i = max(range(len(mags)), key=lambda index: (mags[index], index))
    peak = mags[peak_i]
    early = sum(mags[:peak_i]) / peak_i if peak_i else peak
    phases = []
    if peak_i >= 2 and peak >= 12 and peak >= early * 1.3:
        opening = live[0].get("move") or {}
        phases.append({
            "phase": "windup", "t": live[0]["t"], "end": live[peak_i]["t"],
            "mag": round(early, 1), "dx": int(opening.get("dx", 0)), "dy": int(opening.get("dy", 0)),
            "spike": False,
        })
    after = mags[peak_i + 1:]
    dropped = not after or after[0] <= peak * 0.72
    spike = peak >= 18 and dropped and peak >= max(12, early * 1.35)
    follow = []
    for item, amount in zip(live[peak_i + 1:], after):
        if amount >= max(10, peak * 0.35):
            follow.append(item)
            continue
        break
    impact_end = follow[0]["t"] if follow else (live[peak_i + 1]["t"] if peak_i + 1 < len(live) else live[peak_i]["t"])
    center = live[peak_i].get("move") or {}
    if spike:
        phases.append({
            "phase": "impact", "t": live[peak_i]["t"], "end": impact_end,
            "mag": round(peak, 1), "dx": int(center.get("dx", 0)), "dy": int(center.get("dy", 0)),
            "spike": True,
        })
    if follow:
        last = follow[-1].get("move") or {}
        phases.append({
            "phase": "follow", "t": live[peak_i]["t"], "end": follow[-1]["t"],
            "mag": round(mag(follow[-1]), 1), "dx": int(last.get("dx", 0)), "dy": int(last.get("dy", 0)),
            "spike": False,
        })
    if not phases:
        move = live[0].get("move") or {}
        phases.append({
            "phase": "hold", "t": live[0]["t"], "end": live[-1]["t"],
            "mag": round(sum(mags) / len(mags), 1), "dx": int(move.get("dx", 0)), "dy": int(move.get("dy", 0)),
            "spike": False,
        })
    return phases


def classify_span(samples):
    samples = _active(samples)
    if not samples:
        return "hold", 0.0, 0, 0
    mags = [item["move"]["mag"] for item in samples]
    avg = _avg(mags)
    peak = max(mags) if mags else 0
    dx = _avg([item["move"]["dx"] for item in samples])
    dy = _avg([item["move"]["dy"] for item in samples])
    ys = [item["look"]["y"] for item in samples]
    contrast = _avg([item["look"]["contrast"] for item in samples])
    cx = _avg([item["look"]["cx"] for item in samples])
    cy = _avg([item["look"]["cy"] for item in samples])
    turns = _turns(samples)
    luma_jump = max(ys) - min(ys) if ys else 0
    centered = 0.32 <= cx <= 0.68 and 0.28 <= cy <= 0.72
    median = sorted(mags)[len(mags) // 2] if mags else 0
    if _avg(ys) < 15 and avg < 10 and contrast <= 14:
        technique = "dead"
    elif peak >= 36 and luma_jump >= 30 and peak >= max(avg * 2.4, 36):
        technique = "impact"
    elif (avg < 7 and peak < 14) or (median < 12 and avg < 14):
        technique = "hold" if contrast >= 12 else "reaction"
    elif luma_jump >= 36 and peak >= 28 and len(samples) <= 6:
        technique = "impact"
    elif avg >= 18 and turns >= 2 and centered:
        technique = "chase"
    elif peak >= 34 and luma_jump >= 28:
        technique = "effects" if contrast >= 36 else "clash"
    elif avg >= 12 and (abs(dx) >= 1.2 or abs(dy) >= 1.2) and turns <= 2:
        technique = "slash"
    elif abs(dx) >= 0.8 or abs(dy) >= 0.8:
        technique = "camera"
    elif peak >= 22:
        technique = "clash"
    else:
        technique = "hold" if avg < 8 else "slash"
    return technique, avg, dx, dy


def _handle(sample, role, technique):
    look, move = sample["look"], sample["move"]
    return {
        "t": round(sample["t"], 2),
        "role": role,
        "technique": technique,
        "dx": int(move["dx"]),
        "dy": int(move["dy"]),
        "mag": round(move["mag"], 1),
        "cx": round(look["cx"], 3),
        "cy": round(look["cy"], 3),
        "fg_cx": round(float(look.get("fg_cx", look["cx"])), 3),
        "fg_cy": round(float(look.get("fg_cy", look["cy"])), 3),
        "y": round(look["y"], 1),
    }


def span_handles(samples, technique, dead):
    live = [item for item in samples if not in_dead(dead, item["t"])]
    if not live:
        return []
    moving = [item for item in live if item["move"]["mag"] >= 10]
    enter = moving[0] if moving else live[0]
    peak = max(live, key=lambda item: item["move"]["mag"])
    impact = max(live, key=lambda item: item["look"]["y"] + item["move"]["mag"] * 0.35)
    exit_sample = live[-1]
    picked = [("enter", enter), ("peak", peak)]
    if impact["t"] not in {enter["t"], peak["t"]} and (
            technique in {"impact", "clash", "effects"} or impact["move"]["mag"] >= 22):
        picked.append(("impact", impact))
    if exit_sample["t"] not in {item[1]["t"] for item in picked}:
        picked.append(("exit", exit_sample))
    handles = []
    seen = set()
    for role, sample in picked:
        if sample["t"] in seen:
            continue
        seen.add(sample["t"])
        handles.append(_handle(sample, role, technique))
        if len(handles) >= 4:
            break
    return handles


def _dedup_cues(cues):
    """Keep the highest-scoring non-overlapping cue for each kind."""
    ordered = sorted(cues, key=lambda c: (-c["score"], c["t"]))
    kept = []
    for cue in ordered:
        overlap = False
        for prev in kept:
            if prev["kind"] == cue["kind"] and cue["t"] < prev["end"] - 0.05 and cue["end"] > prev["t"] + 0.05:
                overlap = True
                break
        if not overlap:
            kept.append(cue)
    return kept


def detect_portal_cues(samples, seconds):
    """Detect creative VFX portal, wipe, and negative-space overlay windows in clip samples."""
    seconds = float(seconds or 0.0)
    if not samples or len(samples) < 3:
        return []
    n = len(samples)
    looks = [item.get("look") or {} for item in samples]
    times = [float(item.get("t", 0.0)) for item in samples]
    has_dk = any("dk_in" in look for look in looks)
    has_br = any("br_all" in look for look in looks)
    raw_cues = []

    # 1. dark_portal: expanding interior dark cavity (mouth/pupil/doorway) framed by brighter border.
    if has_dk:
        dk_cands = []
        for i in range(n - 2):
            li = looks[i]
            d0 = float(li.get("dk_in", 0.0))
            if not (0.03 <= d0 <= 0.28):
                continue
            bdr0 = float(li.get("dk_bdr", 1.0))
            y0 = float(li.get("y", 0.0))
            if bdr0 >= 0.72 or y0 < 28.0:
                continue
            best_j = -1
            best_score = -1.0
            max_dk = d0
            for j in range(i + 1, n):
                dur = times[j] - times[i]
                if dur > 1.60:
                    break
                dj = float(looks[j].get("dk_in", 0.0))
                if dj > max_dk:
                    max_dk = dj
                if dur < 0.35 or dj < 0.12 or (dj - d0) < 0.08:
                    continue
                # Check centroid stability and monotonic growth across [i..j].
                cxs, cys = [], []
                steps = 0
                ok_steps = 0
                prev_d = d0
                for k in range(i, j + 1):
                    lk = looks[k]
                    dk_k = float(lk.get("dk_in", 0.0))
                    if dk_k >= 0.025:
                        cxs.append(float(lk.get("dk_cx", 0.5)))
                        cys.append(float(lk.get("dk_cy", 0.5)))
                    if k > i and not samples[k].get("hold"):
                        steps += 1
                        if dk_k >= prev_d - 0.02:
                            ok_steps += 1
                        prev_d = dk_k
                if not cxs:
                    continue
                cx_avg = sum(cxs) / len(cxs)
                cy_avg = sum(cys) / len(cys)
                drift = max(((cx - cx_avg) ** 2 + (cy - cy_avg) ** 2) ** 0.5 for cx, cy in zip(cxs, cys))
                if drift > 0.25:
                    continue
                mono = (ok_steps / steps) if steps else 1.0
                if mono < 0.60:
                    continue
                growth = dj - d0
                growth_s = min(1.0, max(0.0, (growth - 0.05) / 0.20))
                size_s = min(1.0, dj / 0.30)
                bdr_s = min(1.0, max(0.0, (0.75 - bdr0) / 0.40))
                stab_s = max(0.0, 1.0 - drift / 0.25)
                score = 0.35 * growth_s + 0.25 * size_s + 0.20 * mono + 0.10 * bdr_s + 0.10 * stab_s
                if score > best_score:
                    best_score = score
                    best_j = j
            if best_j >= 0:
                cxs = [float(looks[k].get("dk_cx", 0.5)) for k in range(i, best_j + 1)
                       if float(looks[k].get("dk_in", 0.0)) >= 0.025]
                cys = [float(looks[k].get("dk_cy", 0.5)) for k in range(i, best_j + 1)
                       if float(looks[k].get("dk_in", 0.0)) >= 0.025]
                anchor_x = round(sum(cxs) / len(cxs), 3) if cxs else 0.5
                anchor_y = round(sum(cys) / len(cys), 3) if cys else 0.5
                dk_cands.append({
                    "kind": "dark_portal",
                    "t": round(times[i], 2),
                    "end": round(min(seconds, times[best_j]) if seconds > 0 else times[best_j], 2),
                    "anchor_xy": [anchor_x, anchor_y],
                    "score": round(min(1.0, max(0.0, best_score)), 3),
                    "direction": None,
                })
        raw_cues.extend(_dedup_cues(dk_cands))

    # 2. bright_portal: expanding high-luma fire/explosion/energy blast.
    if has_br:
        br_cands = []
        for i in range(n - 2):
            b0 = float(looks[i].get("br_all", 0.0))
            if not (0.05 <= b0 <= 0.38):
                continue
            best_j = -1
            best_score = -1.0
            for j in range(i + 1, n):
                dur = times[j] - times[i]
                if dur > 1.60:
                    break
                bj = float(looks[j].get("br_all", 0.0))
                growth = bj - b0
                if dur < 0.35 or bj < 0.40 or growth < 0.20:
                    continue
                steps = ok_steps = 0
                prev_b = b0
                for k in range(i + 1, j + 1):
                    if not samples[k].get("hold"):
                        bk = float(looks[k].get("br_all", 0.0))
                        steps += 1
                        if bk >= prev_b - 0.03:
                            ok_steps += 1
                        prev_b = bk
                mono = (ok_steps / steps) if steps else 1.0
                if mono < 0.55:
                    continue
                score = 0.45 * min(1.0, growth / 0.45) + 0.30 * min(1.0, bj / 0.75) + 0.25 * mono
                if score > best_score:
                    best_score = score
                    best_j = j
            if best_j >= 0:
                lj = looks[best_j]
                br_cands.append({
                    "kind": "bright_portal",
                    "t": round(times[i], 2),
                    "end": round(min(seconds, times[best_j]) if seconds > 0 else times[best_j], 2),
                    "anchor_xy": [round(float(lj.get("cx", 0.5)), 3), round(float(lj.get("cy", 0.5)), 3)],
                    "score": round(min(1.0, max(0.0, best_score)), 3),
                    "direction": None,
                })
        raw_cues.extend(_dedup_cues(br_cands))

    # 3. silhouette_wipe: dark/foreground mass sweeping across frame center (0.25-0.70 s).
    def _mass_pos(look):
        fg_f = float(look.get("fg_fill", 0.0))
        if fg_f >= 0.10 and "fg_cx" in look and "fg_cy" in look:
            return float(look["fg_cx"]), float(look["fg_cy"])
        return float(look.get("cx", 0.5)), float(look.get("cy", 0.5))

    wipe_cands = []
    for i in range(n - 1):
        px0, py0 = _mass_pos(looks[i])
        for j in range(i + 1, n):
            dur = times[j] - times[i]
            if dur > 0.70:
                break
            if dur < 0.25:
                continue
            peak_dk = max(float(looks[k].get("dk_all", 0.0)) for k in range(i, j + 1))
            peak_fg = max(float(looks[k].get("fg_fill", 0.0)) for k in range(i, j + 1))
            if peak_dk < 0.18 and peak_fg < 0.30:
                continue
            px1, py1 = _mass_pos(looks[j])
            dx = px1 - px0
            dy = py1 - py0
            xs = [_mass_pos(looks[k])[0] for k in range(i, j + 1)]
            ys = [_mass_pos(looks[k])[1] for k in range(i, j + 1)]
            horiz = abs(dx) >= 0.35 and min(xs) < 0.5 < max(xs)
            vert = abs(dy) >= 0.35 and min(ys) < 0.5 < max(ys)
            if not horiz and not vert:
                continue
            if horiz and (not vert or abs(dx) >= abs(dy)):
                direction = "right" if dx > 0 else "left"
                disp = abs(dx)
            else:
                direction = "down" if dy > 0 else "up"
                disp = abs(dy)
            peak_mass = max(peak_dk, peak_fg)
            score = 0.55 * min(1.0, disp / 0.65) + 0.45 * min(1.0, peak_mass / 0.55)
            wipe_cands.append({
                "kind": "silhouette_wipe",
                "t": round(times[i], 2),
                "end": round(min(seconds, times[j]) if seconds > 0 else times[j], 2),
                "anchor_xy": [round(sum(xs) / len(xs), 3), round(sum(ys) / len(ys), 3)],
                "score": round(min(1.0, max(0.0, score)), 3),
                "direction": direction,
            })
    raw_cues.extend(_dedup_cues(wipe_cands))

    # 4. negative_space: >= 1.2 s clean dark/uniform backdrop with clear foreground subject.
    ns_cands = []
    run_start = None
    for idx in range(n + 1):
        match = False
        if idx < n:
            lk = looks[idx]
            dk_all = float(lk.get("dk_all", 0.0))
            y_val = float(lk.get("y", 0.0))
            contrast = float(lk.get("contrast", 0.0))
            fg_fill = float(lk.get("fg_fill", 0.0))
            bg_ok = dk_all >= 0.45 or (y_val < 55.0 and contrast >= 22.0)
            fg_ok = 0.06 <= fg_fill <= 0.48 and contrast >= 20.0
            match = bg_ok and fg_ok
        if match:
            if run_start is None:
                run_start = idx
        elif run_start is not None:
            end_idx = idx - 1
            dur = times[end_idx] - times[run_start]
            if dur >= 1.2:
                span = looks[run_start:end_idx + 1]
                mean_bg = _avg([max(float(lk.get("dk_all", 0.0)), 0.50 if float(lk.get("y", 0.0)) < 55.0 else 0.0) for lk in span])
                mean_c = _avg([float(lk.get("contrast", 0.0)) for lk in span])
                ax = _avg([float(lk.get("fg_cx", lk.get("cx", 0.5))) for lk in span], 0.5)
                ay = _avg([float(lk.get("fg_cy", lk.get("cy", 0.5))) for lk in span], 0.5)
                score = 0.45 * min(1.0, dur / 2.5) + 0.30 * min(1.0, mean_bg / 0.70) + 0.25 * min(1.0, mean_c / 45.0)
                ns_cands.append({
                    "kind": "negative_space",
                    "t": round(times[run_start], 2),
                    "end": round(min(seconds, times[end_idx]) if seconds > 0 else times[end_idx], 2),
                    "anchor_xy": [round(ax, 3), round(ay, 3)],
                    "score": round(min(1.0, max(0.0, score)), 3),
                    "direction": None,
                })
            run_start = None
    raw_cues.extend(_dedup_cues(ns_cands))

    raw_cues.sort(key=lambda c: (-c["score"], c["t"]))
    return raw_cues


def card_from_samples(samples, seconds):
    seconds = float(seconds or 0)
    if not samples:
        return {
            "seconds": round(seconds, 2), "technique": "hold", "energy": 0.0,
            "shots": [{"t": 0.0, "end": round(seconds, 2), "technique": "hold",
                       "energy": 0.0, "dx": 0, "dy": 0}],
            "handles": [], "dead": [{"t": 0.0, "end": round(seconds, 2)}],
            "portals": [],
        }
    dead = dead_ranges(samples, seconds)
    cuts = shot_cuts(samples, seconds)
    if dead:
        cuts = [when for when in cuts if when <= dead[-1]["t"] + 0.02 or when >= seconds - 0.02]
        if cuts[-1] < seconds:
            cuts.append(round(seconds, 2))
        if dead[-1]["t"] not in cuts and dead[-1]["end"] >= seconds - 0.08:
            cuts.append(round(dead[-1]["t"], 2))
            cuts = sorted(set(round(when, 2) for when in cuts))
    shots, handles = [], []
    weights = {}
    for start, end in zip(cuts, cuts[1:]):
        window = _window(samples, start, end)
        technique, energy, dx, dy = classify_span(window)
        if in_dead(dead, start) or (in_dead(dead, max(start, end - 0.05)) and end - start <= 0.5):
            technique = "dead"
        if shots and end - start < 0.28:
            shots[-1]["end"] = round(end, 2)
            continue
        phases = action_phases(window)
        shots.append({
            "t": round(start, 2), "end": round(end, 2), "technique": technique,
            "energy": round(energy, 1), "dx": round(dx, 2), "dy": round(dy, 2),
            "phases": phases,
        })
        weights[technique] = weights.get(technique, 0) + max(0.2, end - start) * (1 + energy / 20)
        handles.extend(span_handles(window, technique, dead))
    technique = max(weights, key=weights.get) if weights else "hold"
    chase_spans = [shot for shot in shots if shot["technique"] == "chase" and shot["end"] - shot["t"] >= 0.7]
    if chase_spans:
        technique = "chase"
    energy = _avg([shot["energy"] for shot in shots])
    slim = []
    seen = set()
    for handle in handles:
        key = (handle["t"], handle["role"])
        if key in seen or in_dead(dead, handle["t"]):
            continue
        seen.add(key)
        slim.append(handle)
    return {
        "seconds": round(seconds, 2),
        "technique": technique,
        "energy": round(energy, 1),
        "shots": shots,
        "handles": slim,
        "dead": dead,
        "portals": detect_portal_cues(samples, seconds),
    }


def card_from_track(track):
    samples = []
    for item in track.get("samples") or []:
        samples.append({
            "t": item["t"],
            "look": item["look"],
            "move": item.get("move") or {"dx": 0, "dy": 0, "mag": 0, "sad": 0},
        })
    return card_from_samples(samples, track.get("seconds") or 0)


def cache_path(clip_path):
    entry = lookup(clip_path)
    if not entry:
        return None
    return Path(DEFAULT) / entry["id"] / "handles.json"


def load_card(clip_path, allow_legacy=False):
    path = cache_path(clip_path)
    if not path or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    schema = data.get("schema")
    if schema != HANDLES and not (allow_legacy and schema == 3):
        return None
    if data.get("handles") is None:
        return None
    source = Path(clip_path)
    if source.is_file() and data.get("size") not in (None, source.stat().st_size):
        return None
    return data


def save_card(clip_path, card):
    path = cache_path(clip_path)
    if not path:
        return card
    source = Path(clip_path)
    stamp = source.stat()
    payload = {"schema": HANDLES, "size": stamp.st_size, "mtime": round(stamp.st_mtime, 3), **card}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def save_features(clip_path, samples):
    """Feature track for the planner. Raw frames are not kept."""
    entry = lookup(clip_path)
    if not entry or not samples:
        return
    folder = Path(DEFAULT) / entry["id"]
    folder.mkdir(parents=True, exist_ok=True)
    slim = []
    for item in samples:
        look = item.get("look") or {}
        slim_look = {key: round(float(look.get(key, 0)), 3) for key in (
            "y", "cx", "cy", "contrast", "r", "g", "b", "fill",
            "fg_cx", "fg_cy", "fg_fill", "bg_r", "bg_g", "bg_b",
            "act_fill", "act_cx", "act_cy", "blob",
            "dk_in", "dk_all", "dk_bdr", "dk_cx", "dk_cy", "br_all")}
        raw_grid = look.get("fg_grid")
        slim_look["fg_grid"] = (
            [[int(v) for v in cell[:4]] for cell in raw_grid]
            if isinstance(raw_grid, list) and len(raw_grid) == 12
            else [list(c) for c in _EMPTY_FG_GRID]
        )
        raw_eoh = look.get("eoh")
        slim_look["eoh"] = (
            [round(float(v), 3) for v in raw_eoh]
            if isinstance(raw_eoh, list) and len(raw_eoh) == 8
            else list(_EMPTY_EOH)
        )
        slim.append({
            "t": item["t"],
            "hold": bool(item.get("hold")),
            "look": slim_look,
            "move": _round_move(item.get("move") or {}),
            "camera": _round_move_cam(item.get("camera") or {}),
            "subject": _round_move(item.get("subject") or {}),
        })
    source = Path(clip_path)
    payload = {"schema": MOTION_SCHEMA, "size": source.stat().st_size, "samples": slim}
    (folder / "motion.json").write_text(json.dumps(payload), encoding="utf-8")


def load_features(clip_path, allow_legacy=False):
    """Return schema-10 motion samples (with blob+fg_grid), or schema-9 when allow_legacy=True."""
    entry = lookup(clip_path)
    if not entry:
        return None
    path = Path(DEFAULT) / entry["id"] / "motion.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    schema = data.get("schema")
    if schema != MOTION_SCHEMA and not (allow_legacy and schema == 9):
        return None
    source = Path(clip_path)
    try:
        if source.is_file() and data.get("size") not in (None, source.stat().st_size):
            return None
    except OSError:
        return None
    samples = data.get("samples") or []
    look = (samples[0].get("look") or {}) if samples else {}
    if schema == MOTION_SCHEMA:
        return samples if ("blob" in look and "fg_grid" in look) else None
    return samples if "blob" in look else None


def features_ready(clip_path):
    """Scale is part of the cut score, so an older motion cache has to be scanned again."""
    return load_features(clip_path) is not None


def scan_card(ffmpeg, clip, track=None):
    """Load or scan a clip's handle card once, returning (card, motion_samples)."""
    cached = load_card(clip.path)
    if cached:
        samples = load_features(clip.path)
        if samples is not None:
            return cached, samples
    card = None
    scanned = None
    if ffmpeg:
        try:
            scanned = scan_samples(ffmpeg, clip.path)
            card = card_from_samples(scanned, clip.frames / clip.fps)
        except (OSError, subprocess.SubprocessError, ValueError):
            card = None
    if card is None:
        legacy_card = load_card(clip.path, allow_legacy=True)
        legacy_samples = load_features(clip.path, allow_legacy=True)
        if legacy_card and legacy_samples is not None:
            return legacy_card, legacy_samples
    if card is None and track:
        card = card_from_track(track)
    if card is None:
        card = card_from_samples([], clip.frames / clip.fps)
        if not ffmpeg:
            return card, None
    save_card(clip.path, card)
    if scanned:
        save_features(clip.path, scanned)
    return card, scanned


def card_for(ffmpeg, clip, track=None):
    return scan_card(ffmpeg, clip, track)[0]


def attach_cards(ffmpeg, clips, tracks):
    cards = []
    for clip, track in zip(clips, tracks):
        card = card_for(ffmpeg, clip, track)
        track["card"] = card
        cards.append(card)
    return cards


def handle_near(card, when, roles=None):
    handles = [item for item in (card or {}).get("handles") or []
               if not roles or item.get("role") in roles]
    if not handles:
        return None
    return min(handles, key=lambda item: abs(item["t"] - when))


def live_handles(card, after=0.0, roles=None):
    dead = (card or {}).get("dead") or []
    found = []
    for item in (card or {}).get("handles") or []:
        if item["t"] + 0.02 < after:
            continue
        if in_dead(dead, item["t"]):
            continue
        if roles and item.get("role") not in roles:
            continue
        found.append(item)
    return found


def handle_score(left, right):
    """Lower is better. Mid-action handles that share technique and direction win."""
    if not left or not right:
        return 80.0
    family = 0 if FAMILY.get(left.get("technique")) == FAMILY.get(right.get("technique")) else 16
    if left.get("technique") == right.get("technique"):
        family -= 6
    if left.get("technique") in STILL or right.get("technique") in STILL:
        family += 18
    if left.get("technique") == "dead" or right.get("technique") == "dead":
        family += 40
    direction = 18 * (1 - cosine(left, right))
    energy = abs(left.get("mag", 0) - right.get("mag", 0)) * 0.35
    framing = 28 * (abs(left.get("cx", 0.5) - right.get("cx", 0.5))
                    + abs(left.get("cy", 0.5) - right.get("cy", 0.5)))
    color = abs(left.get("y", 0) - right.get("y", 0)) * 0.25
    action = 0
    if left.get("role") in {"peak", "exit", "impact"} and right.get("role") in {"enter", "peak", "impact"}:
        action -= 6
    if left.get("mag", 0) >= 18 and right.get("mag", 0) >= 18:
        action -= 4
    return family + direction + energy + framing + color + action


def best_handle_pair(left_card, right_card):
    outgoing = live_handles(left_card, roles={"peak", "exit", "impact"}) or live_handles(left_card)
    incoming = live_handles(right_card, roles={"enter", "peak", "impact"}) or live_handles(right_card)
    best = None
    for left in outgoing:
        for right in incoming:
            score = handle_score(left, right)
            if best is None or score < best[0]:
                best = (score, left, right)
    return best


def snap_in(card, when, seconds, need=0.4):
    """Snap a source in-point onto a live handle, never into a dead tail."""
    limit = live_end(card or {}, seconds)
    when = max(0.0, min(float(when or 0), max(0.0, limit - need)))
    handles = live_handles(card, after=0.0, roles={"enter", "peak", "impact"})
    usable = [item for item in handles if item["t"] <= limit - need]
    if not usable:
        return round(when, 2)
    moving = [item for item in usable if item.get("mag", 0) >= 10]
    pool = moving or usable
    chosen = min(pool, key=lambda item: abs(item["t"] - when))
    if when < 0.12:
        peaks = [item for item in pool if item.get("role") in {"peak", "impact"}
                 and item.get("technique") in {"chase", "slash", "clash", "impact", "effects"}]
        if peaks:
            return round(peaks[0]["t"], 2)
    if abs(chosen["t"] - when) <= 0.55 or when < 0.12:
        return round(chosen["t"], 2)
    return round(when, 2)


def entry_points(card, used, need, seconds):
    limit = live_end(card or {}, seconds)
    starts = []
    for handle in live_handles(card, after=used, roles={"enter", "peak", "impact"}):
        if handle["t"] + need <= limit + 0.02:
            starts.append(handle["t"])
    # Start early enough that the shot can end on an exit or peak, where the next clip joins.
    for handle in live_handles(card, roles={"exit", "peak", "impact"}):
        aligned = round(handle["t"] - need, 2)
        if aligned + 0.02 < used or aligned + need > limit + 0.02:
            continue
        if aligned not in starts:
            starts.append(aligned)
    if not starts and used + 0.35 <= limit:
        starts.append(round(used, 2))
    if not starts:
        live = [handle["t"] for handle in live_handles(card, after=used) if handle["t"] + 0.35 <= limit]
        if live:
            starts.append(live[0])
    # Keep a later peak if the first handle is a hold or a weak enter.
    peaks = [handle["t"] for handle in live_handles(card, after=used, roles={"peak", "impact"})
             if handle["t"] + need <= limit + 0.02]
    for peak in peaks[:2]:
        if peak not in starts:
            starts.append(peak)
    clean = []
    for start in starts:
        start = round(max(used, start), 2)
        if start not in clean and start + 0.35 <= limit:
            clean.append(start)
    peaks = [handle["t"] for handle in live_handles(card, after=used, roles={"peak", "impact"})
             if handle.get("technique") in {"chase", "slash", "clash", "impact", "effects"}]
    clean.sort(key=lambda start: (0 if any(abs(start - peak) < 0.06 for peak in peaks) else 1, start))
    return clean[:4]


def ride_limit(card, start, limit, seconds):
    """Keep a chase or slash alive through a weak beat, stopping at the shot exit or dead tail."""
    end = min(seconds, start + limit, live_end(card or {}, seconds))
    shots = (card or {}).get("shots") or []
    span = next((shot for shot in shots if shot["t"] <= start + 0.08 < shot["end"] + 0.02), None)
    if span and span.get("technique") in LIVE:
        end = min(end, span["end"], live_end(card or {}, seconds))
        return max(0.4, end - start)
    return max(0.35, min(limit, end - start, seconds - start))


def slim_card(card, limit=8):
    if not card:
        return {}
    chosen = [item for item in (card.get("handles") or [])
              if item.get("role") in {"enter", "peak", "impact"}]
    if len(chosen) > limit:
        step = (len(chosen) - 1) / max(1, limit - 1)
        chosen = [chosen[round(i * step)] for i in range(limit)]
    handles = []
    for item in chosen:
        handles.append({key: item[key] for key in
                        ("t", "role", "technique", "dx", "dy", "mag", "cx", "cy") if key in item})
    shots = card.get("shots") or []
    if len(shots) > 8:
        shots = shots[:4] + shots[-4:]
    return {
        "technique": card.get("technique", ""),
        "energy": card.get("energy", 0),
        "shots": [{key: shot[key] for key in ("t", "end", "technique", "energy") if key in shot}
                  for shot in shots],
        "handles": handles,
        "dead": card.get("dead") or [],
    }


def _travel_vec(sample):
    subject = sample.get("subject") or {}
    camera = sample.get("camera") or {}
    move = sample.get("move") or {}
    if float(subject.get("mag") or 0) >= max(float(camera.get("mag") or 0), 0.5):
        return subject
    if float(camera.get("mag") or 0) >= 0.5:
        return camera
    return move


def frame_salience(samples):
    """Score each sampled frame [0..1] for sakuga density, impact frames, and flowy action.

    Works directly on cached schema-9 motion.json samples (and minimal synthetic samples)
    without requiring a rescan. Bridges short anime 2s/3s cel holds while letting sustained
    stillness fall toward zero so dead-air fat can be trimmed cleanly.
    """
    n = len(samples)
    if not n:
        return []
    ys = [float((item.get("look") or {}).get("y", 0)) for item in samples]
    contrasts = [float((item.get("look") or {}).get("contrast", 0)) for item in samples]
    mags = [float((item.get("move") or {}).get("mag", 0)) for item in samples]
    holds = [bool(item.get("hold")) for item in samples]
    vecs = [_travel_vec(item) for item in samples]

    # Map each frame to nearest active (non-held) neighbors for directional flow & cel-hold bridging.
    prev_act = [-1] * n
    last = -1
    for i in range(n):
        prev_act[i] = last
        if not holds[i]:
            last = i
    next_act = [-1] * n
    nxt = -1
    for i in range(n - 1, -1, -1):
        next_act[i] = nxt
        if not holds[i]:
            nxt = i

    raw_scores = [0.0] * n
    impacts = [0.0] * n
    kinetics = [0.0] * n
    flows = [0.0] * n

    for i, item in enumerate(samples):
        if holds[i]:
            continue
        look = item.get("look") or {}
        subj = item.get("subject") or {}
        mag = mags[i]
        has_subj = "subject" in item and isinstance(item.get("subject"), dict)
        subj_mag = float(subj.get("mag") or 0) if has_subj else 0.0
        has_act = "act_fill" in look
        act_fill = float(look.get("act_fill") or 0) if has_act else 0.0

        # 1. Impact-frame / sakuga flash signature: sharp luma swing or contrast surge with motion.
        luma_spike = 0.0
        contrast_spike = 0.0
        if i > 0:
            luma_spike = max(luma_spike, abs(ys[i] - ys[i - 1]))
            contrast_spike = max(contrast_spike, abs(contrasts[i] - contrasts[i - 1]))
        if i + 1 < n:
            luma_spike = max(luma_spike, abs(ys[i + 1] - ys[i]))
            contrast_spike = max(contrast_spike, abs(contrasts[i + 1] - contrasts[i]))
        if mag >= 14:
            imp = max(0.0, (luma_spike - 16.0) / 64.0) * 0.65 + max(0.0, (contrast_spike - 12.0) / 36.0) * 0.35
            if mag >= 42 and (luma_spike >= 18.0 or contrasts[i] >= 40.0):
                imp = max(imp, min(1.0, (mag - 25.0) / 55.0) * 0.75)
            impact = min(1.0, imp)
        else:
            impact = 0.0

        # 2. Foreground kinetic energy (subject movement + active foreground coverage + frame energy).
        move_norm = min(1.0, mag / 55.0)
        if has_subj and has_act:
            subj_norm = min(1.0, subj_mag / 4.0)
            area_norm = min(1.0, act_fill / 0.35)
            kinetic = 0.45 * move_norm + 0.35 * subj_norm + 0.20 * area_norm
        elif has_subj:
            subj_norm = min(1.0, subj_mag / 4.0)
            kinetic = 0.60 * move_norm + 0.40 * subj_norm
        else:
            kinetic = move_norm

        # 3. Flowy directional momentum across active cels (or dynamic multi-turn sakuga swirl).
        flow_sig = 0.0
        if mag >= 14:
            coherence = 0.0
            pa, na = prev_act[i], next_act[i]
            if pa >= 0 and mags[pa] >= 10:
                coherence = max(coherence, cosine(vecs[pa], vecs[i]))
            if na >= 0 and mags[na] >= 10:
                coherence = max(coherence, cosine(vecs[i], vecs[na]))
            if coherence >= 0.25:
                flow_sig = min(1.0, (mag / 45.0) * (0.55 + 0.45 * coherence))
            elif mag >= 28 and (subj_mag >= 1.5 or not has_subj):
                flow_sig = min(1.0, (mag / 55.0) * 0.75)

        raw = 0.48 * kinetic + 0.28 * flow_sig + 0.24 * impact
        if impact >= 0.55 and mag >= 32:
            raw += 0.16
        raw_scores[i] = min(1.0, max(0.0, raw))
        impacts[i] = impact
        kinetics[i] = kinetic
        flows[i] = flow_sig

    # Bridge short anime cel holds (<= 0.35s on 2s/3s) without masking long dead-air pauses.
    for i in range(n):
        if not holds[i]:
            continue
        pa, na = prev_act[i], next_act[i]
        t_start = float(samples[pa]["t"]) if pa >= 0 else float(samples[0]["t"])
        t_end = float(samples[na]["t"]) if na >= 0 else float(samples[-1]["t"])
        gap = max(0.0, t_end - t_start)
        if gap <= 0.36:
            neighbor = max(raw_scores[pa] if pa >= 0 else 0.0, raw_scores[na] if na >= 0 else 0.0)
            raw_scores[i] = neighbor * 0.78
            flows[i] = max(flows[pa] if pa >= 0 else 0.0, flows[na] if na >= 0 else 0.0) * 0.70

    weights = (0.12, 0.20, 0.36, 0.20, 0.12)
    out = []
    for i, item in enumerate(samples):
        acc = 0.0
        wsum = 0.0
        for off, w in zip((-2, -1, 0, 1, 2), weights):
            j = i + off
            if 0 <= j < n:
                acc += raw_scores[j] * w
                wsum += w
        smooth = acc / wsum if wsum else raw_scores[i]
        score = max(smooth, raw_scores[i] * 0.85)
        out.append({
            "t": float(item["t"]),
            "score": round(score, 4),
            "raw": round(raw_scores[i], 4),
            "impact": round(impacts[i], 4),
            "kinetic": round(kinetics[i], 4),
            "flow": round(flows[i], 4),
            "mag": mags[i],
            "hold": holds[i],
        })
    return out


def is_rising_swing(samples, idx, lookahead=0.65):
    """True when frame idx is mid-rising-action immediately ahead of a stronger peak."""
    if not samples or idx < 0 or idx >= len(samples) - 1:
        return False
    t0 = float(samples[idx]["t"])
    cur_mag = float((samples[idx].get("move") or {}).get("mag", 0))
    if cur_mag < 12:
        return False
    prev_mag = float((samples[max(0, idx - 2)].get("move") or {}).get("mag", 0))
    if cur_mag + 2.0 < prev_mag:
        return False
    ahead_peak = cur_mag
    for j in range(idx + 1, len(samples)):
        dt = float(samples[j]["t"]) - t0
        if dt > lookahead:
            break
        m = float((samples[j].get("move") or {}).get("mag", 0))
        if m > ahead_peak:
            ahead_peak = m
    return ahead_peak >= max(cur_mag * 1.25, cur_mag + 10.0)


def _segment_tier(dur):
    if dur < 1.8:
        return "connector"
    if dur < 3.8:
        return "action"
    return "hero"


def _segment_iou(a_in, a_out, b_in, b_out):
    inter = max(0.0, min(a_out, b_out) - max(a_in, b_in))
    union = max(a_out, b_out) - min(a_in, b_in)
    return inter / union if union > 1e-6 else 0.0


def _score_window(sal, samples, start_idx, end_idx, floor):
    """Score interior highlight quality [0..1] for samples[start_idx..end_idx] inclusive."""
    chunk = sal[start_idx:end_idx + 1]
    if not chunk:
        return 0.0, 0.0, 0.0, 0.0
    scores = [item["score"] for item in chunk]
    mean_sal = sum(scores) / len(scores)
    ordered = sorted(scores)
    p90 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))]
    peak_imp = max(item["impact"] for item in chunk)
    active_ratio = sum(1 for item in chunk if item["score"] >= floor) / len(chunk)
    # Penalize long internal dead-air pockets inside a candidate window.
    max_quiet = 0.0
    quiet_start = None
    for item in chunk:
        if item["score"] < floor * 0.85:
            if quiet_start is None:
                quiet_start = item["t"]
            max_quiet = max(max_quiet, item["t"] - quiet_start)
        else:
            quiet_start = None
    quality = 0.42 * mean_sal + 0.26 * p90 + 0.20 * active_ratio + 0.12 * peak_imp
    if max_quiet >= 0.85:
        quality -= min(0.30, (max_quiet - 0.75) * 0.22)
    if chunk[0]["score"] < floor * 0.55 and len(chunk) > 4:
        quality -= 0.08
    if is_rising_swing(samples, end_idx):
        quality -= 0.12
    return round(min(1.0, max(0.0, quality)), 3), mean_sal, active_ratio, peak_imp


def highlight_segments(samples, seconds, card=None, max_segments=None):
    """Trim dead-air fat and surface buried sakuga, impact-frame, and flowy-action highlights.

    Returns top-K non-redundant segments across duration tiers ('connector', 'action', 'hero'),
    each carrying 'in', 'out', 'phase', 'technique', 'quality', and 'tier'.
    """
    seconds = float(seconds or 0)
    if not samples or seconds < 0.4:
        return []
    dead = dead_ranges(samples, seconds)
    limit = seconds
    if dead and dead[-1]["end"] >= seconds - 0.08:
        limit = max(0.4, dead[-1]["t"])

    sal = frame_salience(samples)
    times = [item["t"] for item in sal]
    n = len(sal)

    def idx_at(t):
        best = 0
        best_d = abs(times[0] - t)
        for idx in range(1, n):
            d = abs(times[idx] - t)
            if d < best_d:
                best, best_d = idx, d
            elif times[idx] > t:
                break
        return best

    def snap_past_rising(end_idx, max_idx):
        idx = min(end_idx, max_idx)
        steps = 0
        while idx < max_idx and steps < 8 and is_rising_swing(samples, idx):
            idx += 1
            steps += 1
        return idx

    all_scores = sorted(item["score"] for item in sal)
    max_score = all_scores[-1] if all_scores else 0.0
    p35 = all_scores[min(n - 1, int(n * 0.35))] if all_scores else 0.0
    floor = max(0.18, min(0.32, p35 + 0.04)) if max_score >= 0.42 else max(0.08, max_score * 0.45)

    # 1. Detect Active Action Islands (bridging short <= 0.45s anticipation pauses inside sakuga).
    islands = []
    cur_start = None
    last_active = None
    for i, item in enumerate(sal):
        t = item["t"]
        if t > limit + 0.02 or in_dead(dead, t):
            if cur_start is not None and last_active is not None:
                islands.append((cur_start, last_active))
            cur_start = last_active = None
            continue
        if item["score"] >= floor:
            if cur_start is None:
                cur_start = i
            last_active = i
        elif cur_start is not None and last_active is not None:
            if t - sal[last_active]["t"] > 0.45:
                islands.append((cur_start, last_active))
                cur_start = last_active = None
    if cur_start is not None and last_active is not None:
        islands.append((cur_start, last_active))

    # Merge adjacent islands separated by <= 0.45s of non-dead frames so continuous sakuga holds together.
    merged_islands = []
    for a, b in islands:
        if merged_islands:
            pa, pb = merged_islands[-1]
            gap_t = sal[a]["t"] - sal[pb]["t"]
            gap_dead = any(in_dead(dead, sal[k]["t"]) for k in range(pb, a + 1))
            if gap_t <= 0.45 and not gap_dead:
                merged_islands[-1] = (pa, b)
                continue
        merged_islands.append((a, b))

    raw_candidates = []

    def add_candidate(i_in, i_out, phase, technique="", allow_micro=False):
        i_in = max(0, min(i_in, n - 1))
        i_out = max(i_in, min(i_out, n - 1))
        t_in = times[i_in]
        # Advance end by one sample step (up to limit) so inclusive end covers the final live frame.
        step = (times[i_out + 1] - times[i_out]) if i_out + 1 < n else min(0.1, max(0.0, limit - times[i_out]))
        t_out = min(limit, seconds, times[i_out] + step)
        dur = t_out - t_in
        min_dur = 0.55 if allow_micro else 0.72
        if seconds < 1.0:
            min_dur = 0.35
        if dur < min_dur or dur > 6.85:
            return
        if in_dead(dead, t_in) or in_dead(dead, max(t_in, t_out - 0.05)):
            return
        # Never end a segment on a rising swing unless we are at the clip boundary.
        if i_out < n - 1 and is_rising_swing(samples, i_out):
            return
        quality, mean_sal, active_ratio, peak_imp = _score_window(sal, samples, i_in, i_out, floor)
        # Micro connectors (< 0.72s) are only allowed for genuine high-intensity impact bursts.
        if dur < 0.72 and seconds >= 1.0:
            peak_mag = max(item["mag"] for item in sal[i_in:i_out + 1])
            if peak_imp < 0.45 and peak_mag < 42.0:
                return
        # Hero ride-outs (>= 3.8s) must earn their length with sustained action throughout.
        if dur >= 3.8 and (mean_sal < 0.34 or active_ratio < 0.62):
            return
        if not technique:
            tech, _e, _dx, _dy = classify_span(samples[i_in:i_out + 1])
            technique = tech if tech != "dead" else "impact"
        if not phase:
            phase = "impact" if peak_imp >= 0.45 else ("follow" if mean_sal >= 0.38 else technique)
        peak_i = max(range(i_in, i_out + 1), key=lambda k: sal[k]["score"] + sal[k]["impact"] * 0.35)
        peak_off = round(max(0.0, times[peak_i] - t_in), 2)
        peak_str = round(min(1.0, sal[peak_i]["score"] * 0.65 + sal[peak_i]["impact"] * 0.35), 3)
        raw_candidates.append({
            "in": round(t_in, 2),
            "out": round(t_out, 2),
            "phase": phase,
            "technique": technique,
            "quality": quality,
            "tier": _segment_tier(dur),
            "peak_offset": peak_off,
            "peak_strength": peak_str,
        })

    shot_bounds = set()
    for shot in (card or {}).get("shots") or []:
        shot_bounds.add(idx_at(float(shot.get("t") or 0)))
        shot_bounds.add(idx_at(min(limit, float(shot.get("end") or 0))))

    def walk_onset(p_idx, lo_idx, min_back, max_back):
        """Walk backward from peak to a real action onset, local valley, or shot cut."""
        pt = times[p_idx]
        min_i = max(lo_idx, idx_at(pt - max_back))
        start_i = max(min_i, idx_at(pt - min_back))
        best_i = start_i
        best_val = sal[start_i]["score"]
        for k in range(start_i, min_i - 1, -1):
            if in_dead(dead, times[k]):
                return min(p_idx, k + 1)
            sc = sal[k]["score"]
            if k in shot_bounds and pt - times[k] >= min_back:
                return k
            if sc < best_val:
                best_val = sc
                best_i = k
            if sc < floor * 0.95 and pt - times[k] >= min_back:
                return min(p_idx, k + 1)
        return best_i

    def walk_settle(p_idx, hi_idx, min_fwd, max_fwd):
        """Walk forward from peak past follow-through to a natural settle valley or shot cut."""
        pt = times[p_idx]
        max_i = min(hi_idx, idx_at(pt + max_fwd))
        start_i = min(max_i, idx_at(pt + min_fwd))
        best_i = start_i
        best_val = sal[start_i]["score"]
        for k in range(start_i, max_i + 1):
            if in_dead(dead, times[k]):
                return max(p_idx, k - 1)
            if k in shot_bounds and times[k] - pt >= min_fwd and not is_rising_swing(samples, max(p_idx, k - 1)):
                return max(p_idx, k - 1)
            sc = sal[k]["score"]
            if sc < best_val:
                best_val = sc
                best_i = k
            if sc < floor * 0.95 and times[k] - pt >= min_fwd and not is_rising_swing(samples, k):
                return k
        return snap_past_rising(best_i, hi_idx)

    # 2. Extract multi-peak, duration-tiered highlights from every Active Action Island.
    for a, b in merged_islands:
        # Include up to 0.25s of clean motion onset before the island if non-dead and moving.
        lead = a
        while lead > 0 and times[a] - times[lead - 1] <= 0.25:
            if in_dead(dead, times[lead - 1]) or sal[lead - 1]["mag"] < 8:
                break
            lead -= 1
        # Extend tail past any rising swing and up to 0.2s of follow-through settle.
        tail = snap_past_rising(b, n - 1)
        island_dur = times[tail] - times[lead] + 0.1

        # Find all distinct local salience / impact peaks spaced >= 0.85s apart inside [lead..tail].
        peaks = []
        for i in range(lead, tail + 1):
            cur = sal[i]["score"] + sal[i]["impact"] * 0.25
            left_ok = i == lead or cur >= sal[i - 1]["score"] + sal[i - 1]["impact"] * 0.25
            right_ok = i == tail or cur >= sal[i + 1]["score"] + sal[i + 1]["impact"] * 0.25
            if left_ok and right_ok and sal[i]["score"] >= max(floor, 0.30):
                peaks.append((cur, i))
        peaks.sort(reverse=True)
        chosen_peaks = []
        for _val, p_idx in peaks:
            if all(abs(times[p_idx] - times[prev]) >= 0.85 for prev in chosen_peaks):
                chosen_peaks.append(p_idx)
            if len(chosen_peaks) >= 6:
                break

        # A. Short/medium islands: emit the clean trimmed island itself.
        if island_dur <= 3.85:
            if island_dur >= 0.65:
                peak_imp = max(sal[k]["impact"] for k in range(lead, tail + 1))
                phase = "impact" if peak_imp >= 0.45 else "follow"
                add_candidate(lead, tail, phase, allow_micro=(peak_imp >= 0.50))
        else:
            # B. Long continuous sakuga island (> 3.85s): emit an organic Hero Ride-Out (3.9..6.6s)
            # snapped to real onset & follow-through boundaries around the strongest sustained span.
            best_hero = None
            if island_dur <= 6.7:
                q, ms, ar, _pi = _score_window(sal, samples, lead, tail, floor)
                if ms >= 0.34 and ar >= 0.62:
                    best_hero = (q, lead, tail)
            else:
                for target_len in (6.4, 5.3, 4.2):
                    w_steps = max(4, int(round(target_len * SCAN_FPS)))
                    if tail - lead + 1 < w_steps:
                        continue
                    step_stride = max(1, w_steps // 10)
                    for s_i in range(lead, tail - w_steps + 2, step_stride):
                        raw_e = min(tail, s_i + w_steps - 1)
                        # Snap start/end gently (+/- 0.35s) to real valleys or shot cuts.
                        s_snap = walk_onset(min(raw_e, s_i + 3), max(lead, s_i - 3), 0.1, 0.45)
                        e_snap = walk_settle(max(s_snap, raw_e - 3), min(tail, raw_e + 4), 0.1, 0.55)
                        span_d = times[e_snap] - times[s_snap]
                        if span_d < 3.8 or span_d > 6.7:
                            continue
                        q, ms, ar, _pi = _score_window(sal, samples, s_snap, e_snap, floor)
                        if ms >= 0.34 and ar >= 0.62:
                            if best_hero is None or q > best_hero[0]:
                                best_hero = (q, s_snap, e_snap)
            if best_hero is not None:
                add_candidate(best_hero[1], best_hero[2], "follow")

        # C. Organic peak-anchored Action (1.8..3.6s) & Connector (0.75..1.75s) phrases.
        #    Avoid slicing a tiny single-action clip (< 3.6s total) into mid-windup fragments.
        if seconds >= 3.6 or island_dur > 3.5:
            for p_idx in chosen_peaks:
                p_imp = sal[p_idx]["impact"]
                p_mag = sal[p_idx]["mag"]
                # Organic connector phrase: onset valley before peak -> follow-through settle.
                c_in = walk_onset(p_idx, lead, 0.30, 0.90)
                c_out = walk_settle(p_idx, tail, 0.40, 1.05)
                add_candidate(c_in, c_out, "impact" if p_imp >= 0.42 else "follow",
                              allow_micro=(p_imp >= 0.50 or p_mag >= 45.0))
                # Tight micro-impact burst (0.6..1.1s) for explosive impact peaks.
                if p_imp >= 0.50 or p_mag >= 48.0:
                    m_in = walk_onset(p_idx, lead, 0.20, 0.45)
                    m_out = walk_settle(p_idx, tail, 0.25, 0.65)
                    add_candidate(m_in, m_out, "impact", allow_micro=True)
                # Organic flow action phrase (1.8..3.5s) riding windup -> peak -> follow-through.
                if island_dur >= 2.1:
                    a_in = walk_onset(p_idx, lead, 0.65, 1.45)
                    a_out = walk_settle(p_idx, tail, 0.95, 2.05)
                    add_candidate(a_in, a_out, "follow")

    # 3. Incorporate refined candidates from card shots (preserving phase structure & trimming bloated windups).
    for shot in (card or {}).get("shots") or []:
        start_t, end_t = float(shot.get("t") or 0), float(shot.get("end") or 0)
        if end_t - start_t < 0.35 or start_t >= limit:
            continue
        i_start = idx_at(start_t)
        i_end = idx_at(min(end_t, limit))
        # Trust sample-derived dead_ranges instead of stale card dead tags when motion is active.
        if shot.get("technique") == "dead":
            active_in_span = any(sal[k]["score"] >= max(floor, 0.35) for k in range(i_start, i_end + 1))
            if not active_in_span:
                continue
        phases = shot.get("phases") or []
        wind = next((item for item in phases if item.get("phase") == "windup"), None)
        impact = next((item for item in phases if item.get("phase") == "impact"), None)
        follow = next((item for item in phases if item.get("phase") == "follow"), None)
        inn_t = float(wind["t"] if wind else start_t)
        # Trim bloated low-salience windup fat (> 2.2s before peak) while preserving short/active windups!
        if wind and (float(wind["end"]) - inn_t) > 2.2:
            w_end = float(wind["end"])
            # Walk backward from peak to keep up to 1.2s of active windup, trimming dead-air lead-in.
            p_i = idx_at(w_end)
            trimmed_i = max(i_start, idx_at(w_end - 1.2))
            while trimmed_i > i_start and times[p_i] - times[trimmed_i - 1] <= 2.2 and sal[trimmed_i - 1]["score"] >= floor:
                trimmed_i -= 1
            inn_t = times[trimmed_i]
        i_in = idx_at(inn_t)
        outs = []
        if impact and impact.get("spike"):
            outs.append(("impact", float(impact.get("end") or impact.get("t") or inn_t)))
        if follow:
            outs.append(("follow", float(follow.get("end") or end_t)))
        if not outs:
            cap = min(end_t, limit, seconds)
            if cap - inn_t <= 4.5:
                outs.append((shot.get("technique") or "hold", cap))
            else:
                for length in (1.5, 2.8):
                    if inn_t + length < cap - 0.15:
                        outs.append(("hold", inn_t + length))
        tech = shot.get("technique") or ""
        if tech == "dead":
            tech = ""
        for phase, out_t in outs:
            out_t = min(float(out_t), limit, seconds)
            if out_t - inn_t > 6.8:
                continue
            i_out = idx_at(max(inn_t, out_t - 0.05))
            if phase in {"impact", "follow"}:
                # Preserve exact card impact/follow boundaries when valid.
                dur = out_t - inn_t
                min_card_dur = 0.55 if seconds >= 3.6 else 0.35
                if dur < min_card_dur or in_dead(dead, inn_t) or in_dead(dead, max(inn_t, out_t - 0.05)):
                    continue
                if dur < 0.72 and seconds >= 3.6:
                    peak_mag = max(sal[k]["mag"] for k in range(i_in, i_out + 1))
                    peak_imp = max(sal[k]["impact"] for k in range(i_in, i_out + 1))
                    if peak_imp < 0.45 and peak_mag < 42.0:
                        continue
                q, ms, ar, _pi = _score_window(sal, samples, i_in, i_out, floor)
                if dur >= 3.8 and (ms < 0.34 or ar < 0.62):
                    continue
                peak_i = max(range(i_in, i_out + 1), key=lambda k: sal[k]["score"] + sal[k]["impact"] * 0.35)
                raw_candidates.append({
                    "in": round(inn_t, 2),
                    "out": round(out_t, 2),
                    "phase": phase,
                    "technique": tech or "impact",
                    "quality": q,
                    "tier": _segment_tier(dur),
                    "peak_offset": round(max(0.0, times[peak_i] - inn_t), 2),
                    "peak_strength": round(min(1.0, sal[peak_i]["score"] * 0.65 + sal[peak_i]["impact"] * 0.35), 3),
                })
            else:
                add_candidate(i_in, i_out, phase, technique=tech)

    # 4. Fallback for uniformly calm / short clips so we always return usable trimmed segments.
    if not raw_candidates:
        usable = min(limit, seconds)
        if usable >= 0.4:
            cap_ends = [min(usable, 4.0)]
            if 1.8 < usable - 0.25:
                cap_ends.append(1.8)
            for end_t in cap_ends:
                if in_dead(dead, 0.0) or end_t < 0.35:
                    continue
                i_out = idx_at(max(0.0, end_t - 0.05))
                q, _, _, _ = _score_window(sal, samples, 0, i_out, floor)
                raw_candidates.append({
                    "in": 0.0,
                    "out": round(end_t, 2),
                    "phase": "move",
                    "technique": (card or {}).get("technique") or "",
                    "quality": q,
                    "tier": _segment_tier(end_t),
                })

    # 5. Deduplicate heavily overlapping segments within the same tier and prune to Top-K per clip!
    if max_segments is None:
        max_segments = min(12, max(4, int(round(seconds / 6.0)) + 3))
    raw_candidates.sort(key=lambda item: (
        -item["quality"],
        0 if item["phase"] in {"impact", "follow"} else 1,
        -(item["out"] - item["in"]),
        item["in"],
    ))

    deduped = []
    for cand in raw_candidates:
        duplicate = False
        for kept in deduped:
            if kept["tier"] == cand["tier"] and _segment_iou(kept["in"], kept["out"], cand["in"], cand["out"]) >= 0.70:
                duplicate = True
                break
            if abs(kept["in"] - cand["in"]) <= 0.15 and abs(kept["out"] - cand["out"]) <= 0.15:
                duplicate = True
                break
        if not duplicate:
            deduped.append(cand)

    if len(deduped) <= max_segments:
        return deduped

    # Balanced Top-K selection: guarantee best hero, action, and connector slots when earned!
    selected = []
    seen_keys = set()

    def take_from(tier_name, quota):
        count = 0
        for cand in deduped:
            if cand["tier"] != tier_name:
                continue
            key = (cand["in"], cand["out"])
            if key in seen_keys:
                continue
            selected.append(cand)
            seen_keys.add(key)
            count += 1
            if count >= quota or len(selected) >= max_segments:
                break

    take_from("hero", min(2, max(1, max_segments // 4)))
    take_from("action", max(2, max_segments // 2))
    take_from("connector", max(1, max_segments // 3))
    for cand in deduped:
        if len(selected) >= max_segments:
            break
        key = (cand["in"], cand["out"])
        if key not in seen_keys:
            selected.append(cand)
            seen_keys.add(key)

    selected.sort(key=lambda item: (-item["quality"], item["in"]))
    return selected


def _look_delta(a_look, b_look):
    """Compute multi-channel visual difference metrics between two sample look dicts."""
    a_look = a_look or {}
    b_look = b_look or {}
    dy = abs(float(b_look.get("y", 0.0)) - float(a_look.get("y", 0.0)))
    if all(k in a_look and k in b_look for k in ("r", "g", "b")):
        drgb = (abs(float(b_look["r"]) - float(a_look["r"]))
                + abs(float(b_look["g"]) - float(a_look["g"]))
                + abs(float(b_look["b"]) - float(a_look["b"])))
    else:
        drgb = 0.0
    if all(k in a_look and k in b_look for k in ("bg_r", "bg_g", "bg_b")):
        dbgrgb = (abs(float(b_look["bg_r"]) - float(a_look["bg_r"]))
                  + abs(float(b_look["bg_g"]) - float(a_look["bg_g"]))
                  + abs(float(b_look["bg_b"]) - float(a_look["bg_b"])))
    else:
        dbgrgb = 0.0
    dscale = 0.0
    if "blob" in a_look and "blob" in b_look:
        dscale = max(dscale, abs(float(b_look["blob"]) - float(a_look["blob"])))
    if "fg_fill" in a_look and "fg_fill" in b_look:
        dscale = max(dscale, abs(float(b_look["fg_fill"]) - float(a_look["fg_fill"])))
    dcent = 0.0
    if all(k in a_look and k in b_look for k in ("cx", "cy")):
        dcent = max(dcent, abs(float(b_look["cx"]) - float(a_look["cx"]))
                    + abs(float(b_look["cy"]) - float(a_look["cy"])))
    if all(k in a_look and k in b_look for k in ("fg_cx", "fg_cy")):
        dcent = max(dcent, abs(float(b_look["fg_cx"]) - float(a_look["fg_cx"]))
                    + abs(float(b_look["fg_cy"]) - float(a_look["fg_cy"])))
    return dy, drgb, dbgrgb, dscale, dcent


def visual_shot_cuts(samples, seconds):
    """Detect editorial shot cuts across action and calm footage, including after held cels.

    Compares each non-held frame against the last unique (non-held) sample and checks
    luma, RGB, background RGB, foreground scale/blob, and framing centroid jumps while
    filtering 1-frame flash recoveries and enforcing >= 0.45s minimum shot spacing.
    """
    seconds = max(0.0, float(seconds or 0.0))
    end_t = round(seconds, 2)
    if len(samples) < 3:
        return [0.0] if end_t <= 0.0 else [0.0, end_t]
    unique_sads = [float((item.get("move") or {}).get("sad", 0.0))
                   for item in samples[1:] if not item.get("hold")]
    positive_sads = sorted(s for s in unique_sads if s > 0.0)
    median_sad = positive_sads[len(positive_sads) // 2] if positive_sads else 1.0

    cuts = [0.0]
    last_unique = 0
    n = len(samples)
    for i in range(1, n):
        cur = samples[i]
        if cur.get("hold"):
            continue
        prev = samples[last_unique]
        move = cur.get("move") or {}
        residual = float(move.get("sad") or 0.0)
        mag = float(move.get("mag") or 0.0)
        t = float(cur.get("t") or 0.0)
        dy, drgb, dbgrgb, dscale, dcent = _look_delta(prev.get("look"), cur.get("look"))
        jump = (dy >= 16.0 or drgb >= 48.0 or dbgrgb >= 54.0 or dscale >= 0.16 or dcent >= 0.28)
        strong_visual = (drgb >= 96.0 or dbgrgb >= 96.0 or (dy >= 28.0 and (dscale >= 0.14 or dcent >= 0.24)))
        elevated = (
            strong_visual
            or residual >= max(12.0, median_sad * 1.9)
            or (mag >= 18.0 and residual >= max(8.0, median_sad * 1.3))
        )
        explained = (
            not strong_visual
            and mag > 8.0 and residual < mag * 0.45
            and dbgrgb < 54.0 and drgb < 48.0 and dscale < 0.20
        )
        if elevated and jump and not explained and t - cuts[-1] >= 0.45 and (end_t - t >= 0.05 or end_t <= 0.0):
            # Filter 1-frame flash recoveries where the next frame snaps back to prev's look.
            recover = False
            if i + 1 < n and not samples[i + 1].get("hold"):
                ny, nrgb, nbgrgb, nscale, ncent = _look_delta(prev.get("look"), samples[i + 1].get("look"))
                y_ok = dy < 16.0 or ny < max(10.0, dy * 0.45)
                rgb_ok = drgb < 48.0 or nrgb < max(24.0, drgb * 0.45)
                bg_ok = dbgrgb < 54.0 or nbgrgb < max(28.0, dbgrgb * 0.45)
                sc_ok = dscale < 0.16 or nscale < max(0.08, dscale * 0.45)
                ce_ok = dcent < 0.28 or ncent < max(0.14, dcent * 0.45)
                recover = y_ok and rgb_ok and bg_ok and sc_ok and ce_ok
            if not recover:
                cuts.append(round(t, 2))
        last_unique = i

    if end_t > cuts[-1]:
        cuts.append(end_t)
    return sorted(set(cuts))


def expressive_salience(samples):
    """Score each sample [0..1] for character/cinematic/emotional richness.

    Rewards close-up foreground scale, lighting clarity, and gentle intentional motion
    while suppressing dead dark-flat frames and retaining ~0.75 of scale+clarity on
    intimate cel holds.
    """
    n = len(samples)
    if not n:
        return []

    raw_scores = [0.0] * n
    scales = [0.0] * n
    clarities = [0.0] * n
    motions = [0.0] * n
    deads = [False] * n
    last_scale = 0.0
    last_clarity = 0.0
    has_last = False

    for i, item in enumerate(samples):
        look = item.get("look") or {}
        move = item.get("move") or {}
        cam = item.get("camera") or {}
        y = float(look.get("y", 0.0))
        contrast = float(look.get("contrast", 0.0))
        mag = float(move.get("mag", 0.0))
        cam_mag = float(cam.get("mag", 0.0))
        is_hold = bool(item.get("hold"))

        if y < 14.0 and contrast <= 14.0:
            deads[i] = True
            has_last = False
            continue

        if is_hold:
            if has_last:
                scales[i] = last_scale
                clarities[i] = last_clarity
                raw_scores[i] = 0.75 * (0.45 * last_scale + 0.35 * last_clarity)
            continue

        has_scale_key = any(k in look for k in ("blob", "fg_fill", "fill"))
        if has_scale_key:
            b_s = min(1.0, max(0.0, (float(look.get("blob", 0.0)) - 0.05) / 0.45)) if "blob" in look else 0.0
            f_s = min(1.0, max(0.0, (float(look.get("fg_fill", 0.0)) - 0.08) / 0.50)) if "fg_fill" in look else 0.0
            fl_s = min(1.0, max(0.0, (float(look.get("fill", 0.0)) - 0.12) / 0.55)) if "fill" in look else 0.0
            scale = max(b_s, f_s * 0.90, fl_s * 0.75)
        else:
            scale = 0.45 if contrast >= 18.0 else 0.15

        if contrast < 12.0:
            clarity = max(0.0, (contrast / 12.0) * 0.15)
        elif contrast < 18.0:
            clarity = 0.15 + ((contrast - 12.0) / 6.0) * 0.35
        else:
            clarity = min(1.0, 0.50 + ((contrast - 18.0) / 36.0) * 0.50)
        if y > 245.0 and contrast < 16.0:
            clarity *= 0.45
        elif 28.0 <= y <= 215.0 and contrast >= 18.0:
            clarity = min(1.0, clarity + 0.05)

        if mag < 1.0:
            motion = 0.25
        elif mag < 2.0:
            motion = 0.25 + (mag - 1.0) * 0.35
        elif mag <= 22.0:
            motion = 0.60 + 0.40 * min(1.0, (mag - 2.0) / 10.0)
        elif mag <= 45.0:
            motion = 1.0 - 0.35 * ((mag - 22.0) / 23.0)
        else:
            motion = max(0.25, 0.65 - (mag - 45.0) / 60.0)
        if 1.0 <= cam_mag <= 10.0:
            motion = max(motion, 0.65)

        scales[i] = scale
        clarities[i] = clarity
        motions[i] = motion
        raw_scores[i] = min(1.0, max(0.0, 0.45 * scale + 0.35 * clarity + 0.20 * motion))
        last_scale = scale
        last_clarity = clarity
        has_last = True

    # Mild 3-tap smoothing while keeping dead dark-flat frames strictly at 0.0.
    out = []
    kernel = (0.2, 0.6, 0.2)
    for i, item in enumerate(samples):
        if deads[i]:
            score = 0.0
        else:
            acc = 0.0
            wsum = 0.0
            for off, w in zip((-1, 0, 1), kernel):
                j = i + off
                if 0 <= j < n and not deads[j]:
                    acc += raw_scores[j] * w
                    wsum += w
            score = acc / wsum if wsum else raw_scores[i]
        out.append({
            "t": float(item["t"]),
            "score": round(min(1.0, max(0.0, score)), 4),
            "scale": round(scales[i], 4),
            "clarity": round(clarities[i], 4),
            "motion": round(motions[i], 4),
        })
    return out


def story_segments(samples, seconds, card=None, moments=None, max_segments=None, include_expressive=True):
    """Build a deduplicated sub-clip pool combining vision moments, visual shots, and highlights.

    Every returned segment carries kinetic and expressive quality scores plus moment metadata
    so director-guided planning can select intimate/calm scenes alongside action highlights.
    """
    seconds = float(seconds or 0.0)
    if not samples or seconds < 0.4:
        return []
    dead = dead_ranges(samples, seconds)
    limit = seconds
    if dead and dead[-1]["end"] >= seconds - 0.08:
        limit = max(0.4, dead[-1]["t"])

    kin_sal = frame_salience(samples)
    exp_sal = expressive_salience(samples)
    cuts = visual_shot_cuts(samples, seconds)
    times = [float(item["t"]) for item in samples]
    n = len(times)

    def idx_at(t):
        best = 0
        best_d = abs(times[0] - t)
        for idx in range(1, n):
            d = abs(times[idx] - t)
            if d < best_d:
                best, best_d = idx, d
            elif times[idx] > t:
                break
        return best

    def win_stats(t_in, t_out, prefer_exp=False):
        i_in = idx_at(t_in)
        i_out = max(i_in, idx_at(max(t_in, t_out - 0.05)))
        k_chunk = kin_sal[i_in:i_out + 1]
        e_chunk = exp_sal[i_in:i_out + 1]
        k_mean = _avg([x["score"] for x in k_chunk])
        e_mean = _avg([x["score"] for x in e_chunk])
        k_ordered = sorted(x["score"] for x in k_chunk)
        e_ordered = sorted(x["score"] for x in e_chunk)
        k_p90 = k_ordered[min(len(k_ordered) - 1, int(len(k_ordered) * 0.9))] if k_ordered else 0.0
        e_p90 = e_ordered[min(len(e_ordered) - 1, int(len(e_ordered) * 0.9))] if e_ordered else 0.0
        k_q = round(min(1.0, max(0.0, 0.60 * k_mean + 0.40 * k_p90)), 3)
        e_q = round(min(1.0, max(0.0, 0.65 * e_mean + 0.35 * e_p90)), 3)
        peak_i = max(
            range(i_in, i_out + 1),
            key=lambda k: exp_sal[k]["score"] if prefer_exp else (kin_sal[k]["score"] + kin_sal[k]["impact"] * 0.35),
        )
        peak_off = round(max(0.0, times[peak_i] - t_in), 2)
        if prefer_exp:
            peak_str = round(min(1.0, max(exp_sal[peak_i]["score"], kin_sal[peak_i]["score"])), 3)
        else:
            peak_str = round(min(1.0, kin_sal[peak_i]["score"] * 0.65 + kin_sal[peak_i]["impact"] * 0.35), 3)
        tech, _e, _dx, _dy = classify_span(samples[i_in:i_out + 1])
        if tech == "dead":
            tech = "hold"
        return k_q, e_q, e_mean, peak_off, peak_str, tech

    def snap_to_cut(t, radius=0.45):
        if not cuts:
            return t
        near = min(cuts, key=lambda c: abs(c - t))
        return near if abs(near - t) <= radius else t

    def trim_dead_bounds(t_in, t_out):
        t_in = max(0.0, min(t_in, limit))
        t_out = max(t_in, min(t_out, limit, seconds))
        for span in dead:
            if span["t"] <= t_in < span["end"]:
                t_in = min(limit, span["end"])
            if span["t"] < t_out <= span["end"]:
                t_out = max(t_in, span["t"])
        return t_in, t_out

    def _moment_meta(m):
        m = m or {}
        raw_apex = m.get("apex_t")
        apex_t = None
        if raw_apex is not None:
            try:
                apex_t = round(float(raw_apex), 2)
            except (TypeError, ValueError):
                apex_t = None
        raw_portal = m.get("portal_hint")
        portal_hint = raw_portal if isinstance(raw_portal, (dict, str)) else ""
        return {
            "moment_id": str(m.get("id") or ""),
            "action": str(m.get("action") or ""),
            "mood": str(m.get("mood") or ""),
            "tags": [str(x).strip().lower() for x in (m.get("tags") or []) if str(x).strip()],
            "importance": round(min(1.0, max(0.0, float(m.get("importance") or 0.0))), 3),
            "moment_role": str(m.get("role") or ""),
            "apex_t": apex_t,
            "motifs": [str(x).strip().lower() for x in (m.get("motifs") or []) if str(x).strip()],
            "camera_axis": str(m.get("camera_axis") or ""),
            "portal_hint": portal_hint,
        }

    def make_seg(t_in, t_out, source, phase="", technique="", kinetic_q=None,
                 peak_offset=None, peak_strength=None, moment=None):
        t_in = round(max(0.0, float(t_in)), 2)
        t_out = round(min(seconds, float(t_out)), 2)
        dur = t_out - t_in
        if dur < 0.35:
            return None
        prefer_exp = (source in {"moment", "visual_shot"})
        k_q, e_q, _e_mean, p_off, p_str, tech = win_stats(t_in, t_out, prefer_exp=prefer_exp)
        if kinetic_q is not None:
            k_q = round(min(1.0, max(0.0, float(kinetic_q))), 3)
        if peak_offset is None:
            peak_offset = p_off
        if peak_strength is None:
            peak_strength = p_str
        if not technique:
            technique = tech
        if not phase:
            if moment and moment.get("role") == "climax":
                phase = "climax"
            elif source == "moment":
                phase = "moment"
            elif source == "visual_shot":
                phase = "hold" if k_q < 0.25 else "follow"
            else:
                phase = "follow"
        return {
            "in": t_in,
            "out": t_out,
            "phase": phase,
            "technique": technique,
            "quality": k_q,
            "kinetic_quality": k_q,
            "expressive_quality": e_q,
            "tier": _segment_tier(dur),
            "peak_offset": round(float(peak_offset), 2),
            "peak_strength": round(float(peak_strength), 3),
            "source": source,
            **_moment_meta(moment),
        }

    # Normalize vision moments for extraction and cross-annotation.
    norm_moments = []
    for raw_m in moments or []:
        if not isinstance(raw_m, dict) or "t" not in raw_m:
            continue
        try:
            mt = float(raw_m["t"])
            me = float(raw_m.get("end", mt))
        except (TypeError, ValueError):
            continue
        mt = max(0.0, min(seconds, mt))
        me = max(mt, min(seconds, me))
        norm_moments.append({
            **raw_m,
            "t": mt,
            "end": me,
            "id": str(raw_m.get("id") or ""),
            "importance": float(raw_m.get("importance") or 0.0),
        })

    candidates = []

    # (a) Vision-anchored key moments.
    for m in norm_moments:
        mt, me = m["t"], m["end"]
        if me - mt < 0.75:
            center = 0.5 * (mt + me)
            half = 0.75
            mt = max(0.0, center - half)
            me = min(limit, mt + 2.0 * half)
            mt = max(0.0, me - 2.0 * half)
        sm = snap_to_cut(mt, 0.45)
        se = snap_to_cut(me, 0.45)
        if se - sm >= 0.65:
            mt, me = sm, se
        mt, me = trim_dead_bounds(mt, me)
        span = me - mt
        if span < 0.55 and seconds >= 1.0:
            continue
        if span <= 6.5:
            seg = make_seg(mt, me, "moment", moment=m)
            if seg:
                candidates.append(seg)
        else:
            # Long moment (> 6.5s): emit best 2.5-5.5s window(s) centered on peak max(exp, kin) salience.
            i_a = idx_at(mt)
            i_b = max(i_a, idx_at(max(mt, me - 0.05)))
            peaks = []
            for k in range(i_a, i_b + 1):
                val = max(exp_sal[k]["score"], kin_sal[k]["score"])
                left_ok = k == i_a or val >= max(exp_sal[k - 1]["score"], kin_sal[k - 1]["score"])
                right_ok = k == i_b or val >= max(exp_sal[k + 1]["score"], kin_sal[k + 1]["score"])
                if left_ok and right_ok:
                    peaks.append((val, k))
            peaks.sort(reverse=True)
            chosen = []
            for _val, k in peaks:
                if all(abs(times[k] - times[prev]) >= 2.6 for prev in chosen):
                    chosen.append(k)
                if len(chosen) >= 3:
                    break
            if not chosen:
                chosen = [max(range(i_a, i_b + 1), key=lambda k: max(exp_sal[k]["score"], kin_sal[k]["score"]))]
            target_len = min(5.5, max(2.8, span / max(1, len(chosen))))
            for k in chosen:
                center = times[k]
                wi = max(mt, center - 0.45 * target_len)
                we = min(me, wi + target_len)
                wi = max(mt, we - target_len)
                swi = snap_to_cut(wi, 0.35)
                swe = snap_to_cut(we, 0.35)
                if 2.5 <= swe - swi <= 6.5 and swi >= mt - 0.05 and swe <= me + 0.05:
                    wi, we = swi, swe
                wi, we = trim_dead_bounds(wi, we)
                if we - wi >= 0.75:
                    seg = make_seg(wi, we, "moment", moment=m)
                    if seg:
                        candidates.append(seg)

    # (b) Editorial visual-shot sub-clips from visual_shot_cuts.
    if include_expressive:
        for s_t, e_t in zip(cuts, cuts[1:]):
            s_t, e_t = trim_dead_bounds(s_t, e_t)
            dur = e_t - s_t
            if dur < 0.75:
                continue
            if dur <= 5.5:
                i_a = idx_at(s_t)
                i_b = max(i_a, idx_at(max(s_t, e_t - 0.05)))
                e_mean = _avg([exp_sal[k]["score"] for k in range(i_a, i_b + 1)])
                if e_mean >= 0.30:
                    seg = make_seg(s_t, e_t, "visual_shot")
                    if seg:
                        candidates.append(seg)
            else:
                if dur <= 6.5:
                    i_a = idx_at(s_t)
                    i_b = max(i_a, idx_at(max(s_t, e_t - 0.05)))
                    e_mean = _avg([exp_sal[k]["score"] for k in range(i_a, i_b + 1)])
                    if e_mean >= 0.30:
                        seg = make_seg(s_t, e_t, "visual_shot")
                        if seg:
                            candidates.append(seg)
                # Subdivide long uninterrupted shots into non-overlapping 2.4-4.2s sub-windows
                # snapped to local salience valleys so mid-shot beats (lean-in -> kiss) surface.
                parts = max(2, int(round(dur / 3.2)))
                while parts > 2 and dur / parts < 2.4:
                    parts -= 1
                while dur / parts > 4.2:
                    parts += 1
                splits = [s_t]
                for p in range(1, parts):
                    ideal = s_t + dur * (p / parts)
                    lo_t = max(splits[-1] + 2.4, ideal - 0.5)
                    hi_t = min(e_t - 2.4, ideal + 0.5)
                    if lo_t <= hi_t:
                        i_lo = idx_at(lo_t)
                        i_hi = max(i_lo, idx_at(hi_t))
                        valley_i = min(
                            range(i_lo, i_hi + 1),
                            key=lambda k: max(exp_sal[k]["score"], kin_sal[k]["score"]),
                        )
                        splits.append(times[valley_i])
                    elif splits[-1] + 2.4 <= e_t - 2.4:
                        splits.append(ideal)
                splits.append(e_t)
                for a, b in zip(splits, splits[1:]):
                    a, b = trim_dead_bounds(a, b)
                    if 0.75 <= b - a <= 6.5:
                        i_a = idx_at(a)
                        i_b = max(i_a, idx_at(max(a, b - 0.05)))
                        e_mean = _avg([exp_sal[k]["score"] for k in range(i_a, i_b + 1)])
                        if e_mean >= 0.30:
                            seg = make_seg(a, b, "visual_shot")
                            if seg:
                                candidates.append(seg)

    # (c) Kinetic highlights (exact back-compat with highlight_segments).
    for h in highlight_segments(samples, seconds, card=card):
        seg = make_seg(
            h["in"], h["out"], "highlight",
            phase=h.get("phase", ""),
            technique=h.get("technique", ""),
            kinetic_q=h.get("quality", 0.0),
            peak_offset=h.get("peak_offset"),
            peak_strength=h.get("peak_strength"),
        )
        if seg:
            # Annotate overlapping moment metadata (>= 40% of segment or moment).
            seg_dur = max(1e-6, seg["out"] - seg["in"])
            best_m = None
            best_key = (-1.0, -1.0)
            for m in norm_moments:
                m_dur = max(1e-6, m["end"] - m["t"])
                inter = max(0.0, min(seg["out"], m["end"]) - max(seg["in"], m["t"]))
                if inter / seg_dur >= 0.40 or inter / m_dur >= 0.40:
                    key = (m["importance"], inter)
                    if key > best_key:
                        best_key, best_m = key, m
            if best_m is not None:
                seg.update(_moment_meta(best_m))
            candidates.append(seg)

    # Annotate visual_shot segments with overlapping moment metadata as well.
    for seg in candidates:
        if seg["source"] != "visual_shot":
            continue
        seg_dur = max(1e-6, seg["out"] - seg["in"])
        best_m = None
        best_key = (-1.0, -1.0)
        for m in norm_moments:
            m_dur = max(1e-6, m["end"] - m["t"])
            inter = max(0.0, min(seg["out"], m["end"]) - max(seg["in"], m["t"]))
            if inter / seg_dur >= 0.40 or inter / m_dur >= 0.40:
                key = (m["importance"], inter)
                if key > best_key:
                    best_key, best_m = key, m
        if best_m is not None:
            seg.update(_moment_meta(best_m))

    # Deduplicate with IoU >= 0.65 (prefer moment-anchored and higher importance).
    candidates.sort(key=lambda item: (
        0 if item["source"] == "moment" else 1,
        -item["importance"],
        -max(item["kinetic_quality"], item["expressive_quality"]),
        abs((item["out"] - item["in"]) - 2.8),
        item["in"],
    ))
    deduped = []
    for cand in candidates:
        if any(_segment_iou(kept["in"], kept["out"], cand["in"], cand["out"]) >= 0.65 for kept in deduped):
            continue
        deduped.append(cand)

    if max_segments is None:
        max_segments = min(24, max(6, int(round(seconds / 4.0)) + 4))
    if len(deduped) <= max_segments:
        deduped.sort(key=lambda item: (-item["importance"], -max(item["kinetic_quality"], item["expressive_quality"]), item["in"]))
        return deduped

    # Always retain high-importance (>= 0.70) vision moments.
    must = [item for item in deduped if item["source"] == "moment" and item["importance"] >= 0.70]
    seen = {(item["in"], item["out"]) for item in must}
    selected = list(must)
    rest = [item for item in deduped if (item["in"], item["out"]) not in seen]
    for item in rest:
        if len(selected) >= max_segments:
            break
        selected.append(item)
    selected.sort(key=lambda item: (-item["importance"], -max(item["kinetic_quality"], item["expressive_quality"]), item["in"]))
    return selected

