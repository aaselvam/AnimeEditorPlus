"""Find internal shots and a few matchable cut-handles without storing frames."""
import json
import subprocess
from pathlib import Path

from .eye import (W, H, action_motion, cosine, describe, downsample_luma_2x, downsample_rgb_2x,
                  foreground, held, held_luma, luma_bytes, split_motion, subject_fill)
from .library import DEFAULT, lookup
from .media import ffmpeg_run, ffmpeg_stream_frames

MAX_SCAN_FRAMES = 3000  # 5 minutes at 10 fps hard cap per clip

HANDLES = 3
SCAN_FPS = 10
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
    if held_now and state["unique_look"] is not None:
        look = dict(state["unique_look"])
        look["act_fill"] = 0.0
        look["act_cx"] = look.get("fg_cx", 0.5)
        look["act_cy"] = look.get("fg_cy", 0.5)
        move = {"dx": 0, "dy": 0, "mag": 0, "sad": 0}
        camera, subject, is_hold = dict(still), dict(still), True
    else:
        # Avoid redundant 32x18 foreground/blob work when 64x36 immediately overrides it.
        look = describe(raw, include_fg=not has_large)
        look["fill"] = round(subject_fill(raw), 3)
        if has_large:
            found = foreground(large_raw, SCALE_W, SCALE_H)
            if found:
                look.update(found)
        if unique_luma is None:
            move = {"dx": 0, "dy": 0, "mag": 0, "sad": 0}
            camera, subject = dict(still), dict(still)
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
    """Fade, black, and a near-still tail are unusable as in or out points."""
    if not samples:
        return [{"t": 0.0, "end": round(seconds, 2)}]
    dead = []
    start = None
    for item in samples:
        black = item["look"]["y"] < 16
        if black:
            if start is None:
                start = item["t"]
        elif start is not None:
            dead.append({"t": round(start, 2), "end": round(item["t"], 2)})
            start = None
    if start is not None:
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
    fade = tail["look"]["y"] < 22 or (
        len(samples) > 4 and tail["look"]["y"] + 12 < samples[-5]["look"]["y"] and tail["look"]["y"] < 36)
    if fade:
        cut = seconds
        for item in reversed(samples):
            if item["look"]["y"] < 32 or item["look"]["y"] + 8 < tail["look"]["y"] + 20:
                cut = item["t"]
            elif item["look"]["y"] >= 40:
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
    if _avg(ys) < 16:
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


def card_from_samples(samples, seconds):
    seconds = float(seconds or 0)
    if not samples:
        return {
            "seconds": round(seconds, 2), "technique": "hold", "energy": 0.0,
            "shots": [{"t": 0.0, "end": round(seconds, 2), "technique": "hold",
                       "energy": 0.0, "dx": 0, "dy": 0}],
            "handles": [], "dead": [{"t": 0.0, "end": round(seconds, 2)}],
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


def load_card(clip_path):
    path = cache_path(clip_path)
    if not path or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("schema") != HANDLES or data.get("handles") is None:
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
        slim.append({
            "t": item["t"],
            "hold": bool(item.get("hold")),
            "look": {key: round(float(look.get(key, 0)), 3) for key in (
                "y", "cx", "cy", "contrast", "r", "g", "b", "fill",
                "fg_cx", "fg_cy", "fg_fill", "bg_r", "bg_g", "bg_b",
                "act_fill", "act_cx", "act_cy", "blob")},
            "move": _round_move(item.get("move") or {}),
            "camera": _round_move(item.get("camera") or {}),
            "subject": _round_move(item.get("subject") or {}),
        })
    source = Path(clip_path)
    payload = {"schema": 9, "size": source.stat().st_size, "samples": slim}
    (folder / "motion.json").write_text(json.dumps(payload), encoding="utf-8")


def load_features(clip_path):
    """Return schema-9 motion samples if current and containing blob scale data."""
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
    if data.get("schema") != 9:
        return None
    source = Path(clip_path)
    try:
        if source.is_file() and data.get("size") not in (None, source.stat().st_size):
            return None
    except OSError:
        return None
    samples = data.get("samples") or []
    look = (samples[0].get("look") or {}) if samples else {}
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
    if card is None and track:
        card = card_from_track(track)
    if card is None:
        card = card_from_samples([], clip.frames / clip.fps)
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
