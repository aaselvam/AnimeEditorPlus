"""Cut on the song, ride continuous action, and join shots that share motion and framing."""
import json
import re
from pathlib import Path

from . import audio as audio_mod, grok as grok_mod, limits, watch as watch_mod
from .audio import phrase_at, segment_phrases
from .embed import attach_embeddings, join_similarity, visual_cost
from .eye import W, H, cosine, describe, grab, join_score, motion, still
from .grok import api_key, see_clips
from .handles import handle_near, handle_score, live_end, scan_card
from .library import DEFAULT, lookup
from .looks import (STYLE_LOOK, XFADES, budget, fusion_name, scale_speed_preset,
                    speed_is_active, speed_source_seconds, speed_spec)
from .media import ffmpeg_stream_frames
from .watch import watch_clips


FRAME = W * H * 3


def load_motion(path):
    """Reuse cached motion features without requiring legacy motion.rgb for schemas 2-9."""
    entry = lookup(path)
    if not entry:
        return None
    folder = DEFAULT / entry["id"]
    meta, blob = folder / "motion.json", folder / "motion.rgb"
    if not meta.is_file():
        return None
    try:
        data = json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    try:
        size = Path(path).stat().st_size
    except OSError:
        return None
    if data.get("size") != size:
        return None
    if data.get("schema") in (2, 3, 4, 5, 6, 7, 8, 9) and data.get("samples"):
        return data["samples"]
    if data.get("schema") != 1 or not blob.is_file():
        return None
    try:
        raw = blob.read_bytes()
    except OSError:
        return None
    samples = []
    for index, item in enumerate(data.get("samples") or []):
        chunk = raw[index * FRAME:(index + 1) * FRAME]
        if len(chunk) < FRAME:
            return None
        samples.append({"t": item["t"], "look": item["look"], "move": item["move"], "raw": chunk})
    return samples or None


def save_motion(path, samples):
    entry = lookup(path)
    if not entry or not samples:
        return
    folder = DEFAULT / entry["id"]
    folder.mkdir(parents=True, exist_ok=True)
    slim = [{"t": item["t"], "look": item["look"], "move": item["move"]} for item in samples]
    payload = {"schema": 1, "size": Path(path).stat().st_size, "samples": slim}
    (folder / "motion.json").write_text(json.dumps(payload), encoding="utf-8")
    (folder / "motion.rgb").write_bytes(b"".join(item["raw"] for item in samples))


def sample_clip(ffmpeg, clip, index, probe, preloaded=None):
    seconds = clip.frames / clip.fps
    if preloaded:
        return {"clip": index, "seconds": seconds, "samples": preloaded, "path": clip.path}
    cached = load_motion(clip.path)
    if cached:
        return {"clip": index, "seconds": seconds, "samples": cached, "path": clip.path}
    step = 0.35
    max_frames = max(2, int(seconds / step) + 4)
    samples = []
    prev = None
    stream = ffmpeg_stream_frames(
        [str(ffmpeg), "-nostdin", "-v", "error", "-i", str(clip.path),
         "-vf", f"fps=1/{step:.2f},scale={W}:{H}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        FRAME, timeout=180, max_frames=max_frames,
    )
    for frame_index, raw in enumerate(stream):
        t = min(max(0.0, seconds - 0.05), frame_index * step)
        info = describe(raw)
        move = motion(prev, raw) if prev else {"dx": 0, "dy": 0, "mag": 0, "sad": 0}
        samples.append({"t": round(t, 2), "look": info, "move": move, "raw": raw})
        prev = raw
    if not samples:
        raw = grab(ffmpeg, clip.path, 0, probe)
        samples.append({"t": 0.0, "look": describe(raw), "move": {"dx": 0, "dy": 0, "mag": 0, "sad": 0}, "raw": raw})
    save_motion(clip.path, samples)
    return {"clip": index, "seconds": seconds, "samples": samples, "path": clip.path}


def at_time(track, when):
    return min(track["samples"], key=lambda item: abs(item["t"] - when))


def window(track, start, dur):
    head = at_time(track, start + 0.05)
    tail = at_time(track, start + max(0.08, dur - 0.08))
    enter_b = at_time(track, start + 0.18)
    exit_a = at_time(track, start + max(0.08, dur - 0.22))
    if head.get("raw") and enter_b.get("raw") and exit_a.get("raw") and tail.get("raw"):
        enter = motion(head["raw"], enter_b["raw"])
        exit_move = motion(exit_a["raw"], tail["raw"])
    else:
        enter = head.get("subject") or head.get("move") or {"dx": 0, "dy": 0, "mag": 0}
        exit_move = tail.get("subject") or tail.get("move") or {"dx": 0, "dy": 0, "mag": 0}
    return {
        "clip": track["clip"],
        "start": round(start, 2),
        "dur": round(dur, 2),
        "head": head["look"],
        "tail": tail["look"],
        "enter": enter,
        "exit": exit_move,
        "energy": (head["move"]["mag"] + tail["move"]["mag"]) / 2,
    }


def catalog(ffmpeg, clips, probe, preloaded=None):
    preloaded = preloaded or {}
    return [sample_clip(ffmpeg, clip, index, probe, preloaded.get(index))
            for index, clip in enumerate(clips, 1)]


def excerpt_join(prev, item, tracks):
    left = tracks[prev["clip"] - 1] if tracks else None
    right = tracks[item["clip"] - 1] if tracks else None
    out_t = prev["start"] + prev.get("dur", 0)
    in_t = item.get("start", 0)
    base = None
    if left and right and left.get("card") and right.get("card"):
        outgoing = handle_near(left["card"], out_t, {"peak", "exit", "impact"}) or handle_near(left["card"], out_t)
        incoming = handle_near(right["card"], in_t, {"enter", "peak", "impact"}) or handle_near(right["card"], in_t)
        # Only trust a handle when the cut actually lands on it. A distant handle is a different picture.
        if (outgoing and incoming and abs(outgoing["t"] - out_t) <= 0.45
                and abs(incoming["t"] - in_t) <= 0.45):
            base = handle_score(outgoing, incoming)
    if base is None:
        base = join_score(prev, item)
    return base + (visual_cost(left, right, out_t, in_t) if left and right else 0)


def phrase_marks(beats, start, duration, kicks=None, downbeats=None, drops=None):
    local = [(t - start, energy, accent) for t, energy, accent in beats if start <= t < start + duration]
    kick_times = [t - start for t, *_ in (kicks or []) if start <= t < start + duration]
    down_times = [t - start for t in (downbeats or []) if start <= t < start + duration]
    drop_hits = [(t - start, float(s)) for t, s in (drops or []) if start - 0.06 <= t <= start + duration + 0.06]
    marks = []
    for i, (t, energy, accent) in enumerate(local):
        kick = any(abs(t - hit) <= 0.04 for hit in kick_times)
        bar = any(abs(t - hit) <= 0.04 for hit in down_times) if down_times else i % 4 == 0
        loop = i % 8 == 0 or (bar and i % 8 < 4)
        drop = max((s for hit, s in drop_hits if abs(t - hit) <= 0.06), default=0.0)
        marks.append({"t": t, "energy": energy, "accent": accent, "bar": bar, "loop": loop, "kick": kick, "drop": drop})
    return marks


def unused_ready(tracks, used):
    return [track for track in tracks
            if used.get(track["clip"], 0.0) <= 0 and track["seconds"] >= 0.4]


COMBAT = {"fighting", "smears", "impact_frames", "explosions", "debris", "beams", "lightning", "sparks"}
COMBAT_WORDS = ("combat", "fight", "slash", "impact", "action", "clash", "chase")
NOTE_STOP = {
    "the", "and", "then", "have", "that", "with", "from", "into", "this", "your",
    "for", "are", "was", "but", "his", "her", "its", "out", "off", "use", "using",
    "beginning", "beats", "beat", "finish", "flow", "clip", "clips", "shot", "shots",
    "appear", "appears", "opening", "getting", "popping",
}


def note_terms(text):
    return [word for word in re.findall(r"[a-z0-9]+", (text or "").lower())
            if len(word) > 2 and word not in NOTE_STOP]


def term_hit(blob, term):
    return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", blob or "") is not None


def clip_text(track):
    card = track.get("card") or {}
    path = track.get("path")
    parts = [
        track.get("name") or "",
        track.get("about") or track.get("description") or "",
        track.get("cast") or "",
        card.get("technique") or "",
        " ".join(track.get("tags") or []),
        " ".join(track.get("distinctive") or []),
        Path(path).stem if path else "",
    ]
    return " ".join(parts).lower()


def direction_bias(track, note):
    """Pull filler shots toward the note. The scripted order is kept separately."""
    text = (note or "").lower()
    if not text.strip():
        return 0
    score = 0
    if any(word in text for word in COMBAT_WORDS):
        tags = set(track.get("tags") or []) | set(track.get("distinctive") or [])
        technique = (track.get("card") or {}).get("technique", "")
        if tags & COMBAT or technique in {"chase", "slash", "clash", "impact", "effects"}:
            score -= 22
        else:
            score += 16
    terms = note_terms(text)
    if not terms:
        return score
    hits = sum(1 for term in terms if term_hit(clip_text(track), term))
    if hits:
        return score - 28 * hits
    return score + 24


def merge_runs(plan, tracks):
    """Keep one continuous play of a clip. A join only happens when the source changes."""
    merged = []
    for shot in plan:
        if merged and shot["excerpt"]["clip"] == merged[-1]["excerpt"]["clip"]:
            prev = merged[-1]
            track = tracks[prev["excerpt"]["clip"] - 1]
            start = prev["excerpt"]["start"]
            play = min(track["seconds"] - start, shot["end"] - prev["start"])
            merged[-1] = dict(prev, excerpt=window(track, start, max(0.4, play)),
                              end=shot["end"], effect=prev["effect"])
        else:
            merged.append(shot)
    if merged:
        merged[0]["transition"] = "cut"
    return merged


FLOW_WHIP = {
    "left-to-right": "whip_right",
    "right-to-left": "whip_left",
    "upward": "whip_up",
    "downward": "whip_down",
}


def _move(excerpt, key):
    return excerpt.get(key) or {"dx": 0, "dy": 0, "mag": 0}


def picture_continues(left, right):
    """Same framing, motion, brightness, and background: the cut can stay hard and read as one shot."""
    tail, head = left.get("tail") or {}, right.get("head") or {}
    # Foreground position plus brightness/scene continuity so unrelated scenes are not trapped as hard cuts.
    tx = tail.get("fg_cx", tail.get("cx", 0.5))
    ty = tail.get("fg_cy", tail.get("cy", 0.5))
    hx = head.get("fg_cx", head.get("cx", 0.5))
    hy = head.get("fg_cy", head.get("cy", 0.5))
    gap = abs(tx - hx) + abs(ty - hy)
    if scale_jump(left, right) or gap > 0.28:
        return False
    if abs(float(tail.get("y", 0)) - float(head.get("y", 0))) > 24:
        return False
    if background_gap(left, right) >= 65:
        return False
    outgoing, incoming = _move(left, "exit"), _move(right, "enter")
    if outgoing.get("mag", 0) + incoming.get("mag", 0) < 8:
        return True
    return motion_continues(left, right)


def _scale(look):
    if "blob" in look:
        return float(look["blob"])
    if "act_fill" in look:
        return float(look["act_fill"])
    if "fg_fill" in look:
        return float(look["fg_fill"])
    if "fill" in look:
        return float(look["fill"])
    return None


def scale_jump(left, right):
    """A close-up into a distant figure, or the reverse, reads as a jump even when the sky matches."""
    tail, head = left.get("tail") or {}, right.get("head") or {}
    left_scale, right_scale = _scale(tail), _scale(head)
    if left_scale is not None and right_scale is not None:
        return abs(left_scale - right_scale) >= 0.18
    return abs(float(tail.get("contrast", 0)) - float(head.get("contrast", 0))) >= 22


def motion_stops(left, right):
    """A moving shot that lands on a held or still frame."""
    outgoing, incoming = _move(left, "exit"), _move(right, "enter")
    return outgoing.get("mag", 0) >= 12 and incoming.get("mag", 0) < 4


def background_gap(left, right):
    tail, head = left.get("tail") or {}, right.get("head") or {}
    return (
        abs(tail.get("bg_r", tail.get("r", 0)) - head.get("bg_r", head.get("r", 0)))
        + abs(tail.get("bg_g", tail.get("g", 0)) - head.get("bg_g", head.get("g", 0)))
        + abs(tail.get("bg_b", tail.get("b", 0)) - head.get("bg_b", head.get("b", 0)))
    )


def color_pull(left, right):
    """Nudge the incoming shot toward the previous background. Action choice ignores this."""
    tail, head = left.get("tail") or {}, right.get("head") or {}
    pull = {}
    for src, dst, key in (("bg_r", "r", "r"), ("bg_g", "g", "g"), ("bg_b", "b", "b")):
        delta = float(tail.get(src, tail.get(dst, 0))) - float(head.get(src, head.get(dst, 0)))
        pull[key] = round(max(-0.22, min(0.22, delta / 255 * 0.7)), 3)
    if max(abs(pull["r"]), abs(pull["g"]), abs(pull["b"])) < 0.03:
        return None
    return pull


def motion_continues(left, right):
    outgoing, incoming = _move(left, "exit"), _move(right, "enter")
    speed = outgoing.get("mag", 0) + incoming.get("mag", 0)
    if speed < 8:
        return False
    return cosine(outgoing, incoming) >= 0.45


def whip_name(left, right):
    outgoing, incoming = _move(left, "exit"), _move(right, "enter")
    dx = outgoing.get("dx", 0) + incoming.get("dx", 0)
    dy = outgoing.get("dy", 0) + incoming.get("dy", 0)
    if abs(dx) >= abs(dy):
        return "whip_left" if dx < 0 else "whip_right"
    return "whip_up" if dy < 0 else "whip_down"


def opposed_motion(left, right):
    outgoing, incoming = _move(left, "exit"), _move(right, "enter")
    ox, oy = outgoing.get("dx", 0), outgoing.get("dy", 0)
    ix, iy = incoming.get("dx", 0), incoming.get("dy", 0)
    return ((abs(ox) >= 2 and abs(ix) >= 2 and ox * ix < 0)
            or (abs(oy) >= 2 and abs(iy) >= 2 and oy * iy < 0))


def speed_whip(left, right):
    """Smear with shared motion. A body coming the other way still reads as speed if the blur opposes it."""
    outgoing, incoming = _move(left, "exit"), _move(right, "enter")
    ox, oy = outgoing.get("dx", 0), outgoing.get("dy", 0)
    ix, iy = incoming.get("dx", 0), incoming.get("dy", 0)
    if abs(ox) >= 2 and abs(ix) >= 2 and ox * ix < 0 and abs(ix) >= abs(iy):
        return "whip_right" if ix < 0 else "whip_left"
    if abs(oy) >= 2 and abs(iy) >= 2 and oy * iy < 0 and abs(iy) > abs(ix):
        return "whip_down" if iy < 0 else "whip_up"
    if abs(ox) + abs(oy) + abs(ix) + abs(iy) < 2:
        return None
    return whip_name(left, right)


def carried(flow, left, right):
    for step in flow or []:
        try:
            if int(step.get("from", 0)) == left.get("clip") and int(step.get("to", 0)) == right.get("clip"):
                return step.get("continue") or ""
        except (TypeError, ValueError):
            continue
    return ""


def asked_bridge(flow, left, right):
    """A bridge the editor named for this join, such as a logo flash or a speed smear."""
    for step in flow or []:
        try:
            if int(step.get("from", 0)) != left.get("clip") or int(step.get("to", 0)) != right.get("clip"):
                continue
        except (TypeError, ValueError):
            continue
        name = str(step.get("bridge") or "")
        if name in XFADES:
            return name
    return ""


def slide_name(left, right):
    outgoing, incoming = _move(left, "exit"), _move(right, "enter")
    dx = outgoing.get("dx", 0) + incoming.get("dx", 0)
    dy = outgoing.get("dy", 0) + incoming.get("dy", 0)
    if abs(dx) >= abs(dy):
        return "slide_left" if dx < 0 else "slide_right"
    return "slide_up" if dy < 0 else "slide_down"


def pick_join(style, left, right, mark, carry, hard, quiet, action=False, index=0):
    outgoing, incoming = _move(left, "exit"), _move(right, "enter")
    speed = outgoing.get("mag", 0) + incoming.get("mag", 0)
    moving = motion_continues(left, right) or (carry in FLOW_WHIP and speed >= 6)
    matched = picture_continues(left, right)
    kick = bool(mark.get("kick") or mark.get("accent", 0) >= 0.85 or carry == "impact")
    luma_jump = abs((left.get("tail") or {}).get("y", 0) - (right.get("head") or {}).get("y", 0))
    bg_gap = background_gap(left, right)
    opposed = opposed_motion(left, right)
    whip = FLOW_WHIP.get(carry) or speed_whip(left, right) or whip_name(left, right)
    slide = slide_name(left, right)
    spin = "spin_cw" if index % 2 == 0 else "spin_ccw"
    whip_zoom = "whip_zoom_in" if index % 2 == 0 else "whip_zoom_out"

    if style == "ink":
        if kick:
            if hard or mark.get("accent", 0) >= 0.88:
                return "impact"
            return ("flash", "exposure_flash", "glitch")[index % 3] if index > 1 else "flash"
        if matched:
            return "match"
        if speed >= 12 or action:
            return "fast_dissolve" if index % 2 == 0 else "glitch"
        return "cut"

    if style == "leak":
        if luma_jump >= 32 or carry == "impact" or (kick and luma_jump >= 18):
            return "leak"
        if matched:
            return "match"
        if kick:
            return "exposure_flash" if index % 2 == 0 else "dip_white"
        if moving or opposed:
            return whip
        if action or bg_gap >= 40:
            return "dissolve" if index % 2 == 0 else "blur_dissolve"
        return "cut"

    if style == "zoom":
        if matched and not kick:
            return "match"
        if kick or mark.get("bar") or carry == "impact":
            if index <= 1:
                return "zoom"
            return ("whip_zoom_in", "whip_zoom_out", "zoom", spin)[index % 4]
        if action or speed >= 10:
            return "fast_dissolve"
        return "cut"

    if style == "whip":
        if moving or opposed or speed >= 10:
            if index <= 1:
                return whip
            return (whip, slide, whip, spin)[index % 4]
        if matched:
            return "match"
        if kick:
            return "exposure_flash" if index % 2 else "flash"
        if speed >= 6 or action:
            return "blur_dissolve" if index % 2 == 0 else "fast_dissolve"
        return "cut"

    if style == "mix":
        # Spread the full quick, eased preset library across hits, motion, and scene shifts.
        if luma_jump >= 36:
            return "leak"
        if hard and kick:
            return "impact"
        if mark.get("bar"):
            return ("zoom", "whip_zoom_in", "whip_zoom_out", spin)[index % 4]
        if kick:
            return ("flash", "glitch", "exposure_flash", "rgb_split")[index % 4]
        if moving or action or opposed:
            if index <= 1:
                return whip
            return (whip, slide, "fast_dissolve", "blur_dissolve")[index % 4]
        if matched:
            return "match"
        if quiet or bg_gap >= 40:
            return "dissolve" if index % 2 == 0 else "fast_dissolve"
        return "cut"

    # Flow style: crisp hard match when visual continuity genuinely holds;
    # quick 4-6f cross dissolves, eased whips, slides, whip zooms, spins, flashes, and glitches elsewhere!
    if scale_jump(left, right) or motion_stops(left, right):
        return "dissolve"
    if matched:
        return "match"
    if moving or opposed:
        if index <= 1 or opposed:
            return whip
        if kick and index % 4 == 2:
            return whip_zoom
        if index % 4 == 3:
            return slide
        return whip
    if speed < 6 and not kick and not action and not quiet and mark.get("accent", 0) < 0.45:
        return "cut"
    if hard and kick:
        return "impact" if luma_jump >= 16 else "whip_zoom_in"
    if kick:
        if luma_jump >= 28:
            return "exposure_flash" if index % 2 == 0 else "leak"
        return ("whip_zoom_in", "glitch", "whip_zoom_out", "flash", spin, "rgb_split")[index % 6]
    if mark.get("bar") and (speed >= 8 or action):
        return ("dissolve", "whip_zoom_out", slide, "fast_dissolve")[index % 4]
    # Keep crisp hard cuts on roughly a third of low-contrast/short joins so dressed dissolves & whips pop.
    if not quiet and not kick and bg_gap < 55 and index % 3 == 0:
        return "cut"
    if quiet or action or speed >= 6 or bg_gap >= 40:
        return ("dissolve", "fast_dissolve", "blur_dissolve")[index % 3]
    return "cut"


ROMANTIC_PREFER = [
    "romantic", "kiss", "hug", "embrace", "intimate", "couple", "blush",
    "eye_contact", "smiling", "tender", "warm", "close_up", "love",
    "hand_holding", "holding_hands", "affection",
]
EMOTIONAL_PREFER = [
    "emotional", "tender", "warm", "close_up", "eye_contact", "smiling",
    "crying", "tears", "hug", "embrace", "romantic", "scenery", "calm",
    "gentle", "hopeful", "intimate",
]
CALM_PREFER = [
    "calm", "peaceful", "scenery", "warm", "gentle", "soft", "quiet",
    "smiling", "close_up", "sunset", "sky", "tender",
]
ACTION_PREFER = [
    "action", "fighting", "fight", "combat", "clash", "slash", "impact",
    "chase", "explosion", "speed", "sparks", "beams", "debris", "dynamic",
]
VIOLENCE_AVOID = [
    "shooting", "gun", "gunfire", "violence", "violent", "blood", "gore",
    "fighting", "fight", "combat", "explosion", "weapon", "kill", "murder",
    "slash", "war", "battle",
]
CLIMAX_STOP = {
    "a", "an", "the", "of", "on", "with", "at", "to", "in", "be", "is",
    "song", "music", "beat", "drop", "climax", "edit", "moment", "scene",
    "shot", "clip", "part", "peak", "very", "big", "sweet", "final", "end",
}
AVOID_STOP = {"any", "all", "the", "a", "an", "too", "much", "more", "shots", "clips", "scenes", "or", "and"}


def _is_emotional_brief(brief):
    if not brief:
        return False
    return brief.get("pacing") == "emotional" or brief.get("tone") in {"romantic", "calm"}


def _clip_matches_tag(tag, text, tokens):
    t = str(tag or "").strip().lower()
    if not t:
        return False
    spaced = t.replace("_", " ")
    if t in tokens or spaced in tokens:
        return True
    if (" " in spaced and spaced in text) or ("_" in t and t in text):
        return True
    if len(t) >= 4 and (t in text or spaced in text):
        return True
    return False


def _extract_explicit_avoids(text):
    avoids = []
    for match in re.finditer(r"\b(?:no|avoid|without)\s+([a-z0-9_ -]{2,36})", text):
        chunk = re.split(r"[,.;!?\n]|(?:\b(?:and|but|then|have|with|using|while|make|keep)\b)", match.group(1))[0]
        for word in re.findall(r"[a-z0-9_]+", chunk.lower()):
            if len(word) >= 2 and word not in AVOID_STOP:
                if word not in avoids:
                    avoids.append(word)
    return avoids


def _extract_climax_target(text):
    patterns = (
        r"\bclimax\b[^.,;!?\n]{0,40}?\bbe\s+(?:a |the |an )?([a-z0-9_ -]{2,40})",
        r"\bclimax\b[^.,;!?\n]{0,20}?\b(?:on|with|is)\s+(?:a |the |an )?([a-z0-9_ -]{2,40})",
        r"\bdrop\b[^.,;!?\n]{0,24}?\b(?:be|on|with)\s+(?:a |the |an )?([a-z0-9_ -]{2,40})",
        r"\b(?:end|finish)\s+(?:on|with)\s+(?:a |the |an )?([a-z0-9_ -]{2,40})",
    )
    for pat in patterns:
        m = re.search(pat, text)
        if not m:
            continue
        raw = re.split(r"[,.;!?\n]|(?:\b(?:and|then|but|with|that|while|for|no|avoid|without)\b)", m.group(1))[0]
        terms = [w for w in re.findall(r"[a-z0-9_]+", raw.lower()) if len(w) >= 3 and w not in CLIMAX_STOP]
        if terms:
            return " ".join(terms), terms
    return "", []


def _score_moment_entry(moment, track, prefer_tags, avoid_tags, climax_terms):
    parts = [
        moment.get("action") or "",
        moment.get("mood") or "",
        moment.get("role") or "",
        " ".join(moment.get("tags") or ()),
        track.get("about") or track.get("description") or "" if not moment.get("action") else "",
    ]
    text = " ".join(parts).lower()
    tokens = set()
    for word in re.findall(r"[a-z0-9_]+", text):
        tokens.add(word)
    for tag in moment.get("tags") or ():
        tl = str(tag).strip().lower()
        if tl:
            tokens.add(tl)
            tokens.add(tl.replace("_", " "))

    avoid_hits = [t for t in avoid_tags if _clip_matches_tag(t, text, tokens)]
    prefer_hits = [t for t in prefer_tags if _clip_matches_tag(t, text, tokens)]
    climax_hits = [t for t in climax_terms if _clip_matches_tag(t, text, tokens)]
    importance = float(moment.get("importance", 0.5) or 0.5)
    role = str(moment.get("role") or "").lower()

    fit = 0.0
    why_parts = []
    if prefer_hits:
        fit += min(0.85, 0.28 * len(prefer_hits) + 0.15 * importance)
        why_parts.append(f"matches {','.join(prefer_hits[:3])}")
    if climax_hits:
        fit = max(fit, 0.90)
        fit = min(1.0, fit + 0.10)
        why_parts.append(f"climax target {','.join(climax_hits[:2])}")
    if avoid_hits and not climax_hits:
        fit -= min(0.95, 0.65 + 0.15 * len(avoid_hits))
        why_parts.append(f"avoid {','.join(avoid_hits[:3])}")
    elif avoid_hits and climax_hits:
        why_parts.append(f"mixed ({','.join(avoid_hits[:2])})")

    fit = round(max(-1.0, min(1.0, fit)), 3)
    if climax_hits:
        out_role = "climax"
    elif fit <= -0.35:
        out_role = "avoid"
    elif role in {"opening", "establishing", "build", "climax", "afterglow"}:
        out_role = role
    elif fit >= 0.45:
        out_role = "body"
    else:
        out_role = "neutral"
    return {"fit": fit, "role": out_role, "why": "; ".join(why_parts) or "neutral"}, bool(climax_hits), bool(avoid_hits)


def _fallback_detect_climax(phrases, beats, start, duration, drops=None):
    dur = float(duration or 0.0)
    if phrases:
        drop_cands = [
            (idx, ph) for idx, ph in enumerate(phrases)
            if ph.get("is_drop") and 0.30 * dur <= float(ph.get("start", 0.0)) <= 0.90 * dur
        ]
        if drop_cands:
            idx, ph = max(
                drop_cands,
                key=lambda item: max(0.5, float(item[1].get("drop") or 0.7)) * (0.85 + 0.30 * (float(item[1].get("start", 0.0)) / max(1.0, dur))),
            )
            return {
                "start": float(ph["start"]),
                "end": float(ph["end"]),
                "peak_at": float(ph["start"]),
                "phrase_index": idx,
                "strength": round(max(0.5, float(ph.get("drop") or 0.7)), 3),
                "source": "drop",
            }
        mid_cands = [
            (idx, ph) for idx, ph in enumerate(phrases)
            if 0.35 * dur <= float(ph.get("start", 0.0)) <= 0.92 * dur
        ] or list(enumerate(phrases))
        idx, ph = max(mid_cands, key=lambda item: float(item[1].get("energy", 0.0)))
        return {
            "start": float(ph["start"]),
            "end": float(ph["end"]),
            "peak_at": float(ph.get("strongest_hit", ph["start"])),
            "phrase_index": idx,
            "strength": round(float(ph.get("energy", 0.5)), 3),
            "source": "energy_peak",
        }
    peak = round(dur * 0.6, 3)
    return {"start": peak, "end": round(dur, 3), "peak_at": peak, "phrase_index": 0, "strength": 0.5, "source": "energy_peak"}


def _detect_climax(phrases, beats, start, duration, drops=None):
    fn = getattr(audio_mod, "detect_climax", None)
    if fn is not None:
        return fn(phrases, beats, start, duration, drops=drops)
    return _fallback_detect_climax(phrases, beats, start, duration, drops=drops)


def _narrative_arcs(phrases, climax, duration):
    fn = getattr(audio_mod, "narrative_arcs", None)
    if fn is not None:
        return fn(phrases, climax, duration)
    if not phrases:
        dur = float(duration or 0.0)
        return [{
            "start": 0.0, "end": dur, "arc_role": "climax", "mode": "action",
            "energy": 0.5, "is_drop": False, "strongest_hit": round(dur * 0.6, 3), "phrase_index": 0,
        }]
    c_idx = int((climax or {}).get("phrase_index", len(phrases) // 2))
    arcs = []
    for idx, ph in enumerate(phrases):
        if idx == c_idx:
            role = "climax"
        elif idx == 0:
            role = "opening"
        elif idx < c_idx:
            role = "build"
        else:
            role = "afterglow"
        arcs.append({
            "start": float(ph.get("start", 0.0)),
            "end": float(ph.get("end", 0.0)),
            "arc_role": role,
            "mode": ph.get("mode", "action"),
            "energy": float(ph.get("energy", 0.0)),
            "is_drop": bool(ph.get("is_drop")),
            "strongest_hit": float(ph.get("strongest_hit", ph.get("start", 0.0))),
            "phrase_index": idx,
        })
    return arcs


def local_brief(note, tracks, phrases, climax):
    """Deterministic stdlib director brief mirroring grok.plan_brief schema."""
    text = (note or "").lower().strip()
    explicit_avoids = _extract_explicit_avoids(text)
    climax_query, climax_terms = _extract_climax_target(text)

    if any(w in text for w in ("roman", "love", "kiss", "couple", "sweet", "affection", "intimate", "tender", "date", "hug")):
        tone, pacing = "romantic", "emotional"
        prefer_tags = list(ROMANTIC_PREFER)
        avoid_tags = list(VIOLENCE_AVOID)
        allow_avoid_in_opening = True
        max_avoid_ratio = 0.15
    elif any(w in text for w in ("calm", "chill", "soft", "peaceful", "aesthetic", "lofi", "slow", "relax", "dreamy")):
        tone, pacing = "calm", "emotional"
        prefer_tags = list(CALM_PREFER)
        avoid_tags = list(VIOLENCE_AVOID)
        allow_avoid_in_opening = True
        max_avoid_ratio = 0.15
    elif any(w in text for w in ("emotion", "sad", "cry", "bittersweet", "melanchol", "heartfelt", "nostalg", "memory", "touching")):
        tone, pacing = "emotional", "emotional"
        prefer_tags = list(EMOTIONAL_PREFER)
        avoid_tags = list(VIOLENCE_AVOID)
        allow_avoid_in_opening = True
        max_avoid_ratio = 0.15
    elif any(w in text for w in ("hype", "fast", "crazy", "insane", "energy", "phonk", "go hard", "hard cut")):
        tone, pacing = "hype", "kinetic"
        prefer_tags = list(ACTION_PREFER)
        avoid_tags = []
        allow_avoid_in_opening = False
        max_avoid_ratio = 1.0
    elif any(w in text for w in ("action", "combat", "fight", "battle", "sakuga", "slash", "clash", "chase")):
        tone, pacing = "action", "kinetic"
        prefer_tags = list(ACTION_PREFER)
        avoid_tags = []
        allow_avoid_in_opening = False
        max_avoid_ratio = 1.0
    elif any(w in text for w in ("dramat", "epic", "tense", "suspense", "intense", "climax")):
        tone, pacing = "dramatic", "balanced"
        prefer_tags = list(note_terms(text)) or list(EMOTIONAL_PREFER[:8])
        avoid_tags = []
        allow_avoid_in_opening = False
        max_avoid_ratio = 0.30
    else:
        tone, pacing = "mixed", "balanced"
        prefer_tags = list(note_terms(text))
        avoid_tags = []
        allow_avoid_in_opening = False
        max_avoid_ratio = 0.30

    # If the prompt explicitly requests action/combat, don't auto-ban violence.
    if any(w in text for w in ("fight", "combat", "battle", "action", "gun", "shooting", "war")):
        avoid_tags = []

    for term in explicit_avoids:
        if term not in avoid_tags:
            avoid_tags.append(term)
    if explicit_avoids and max_avoid_ratio >= 1.0:
        max_avoid_ratio = 0.15
    # Ensure climax terms are always preferred.
    for ct in climax_terms:
        if ct not in prefer_tags:
            prefer_tags.insert(0, ct)

    # Score every logged moment across all tracks.
    moment_scores = {}
    climax_matches = []
    suspect_scores = []
    for track in tracks or []:
        cid = track.get("clip")
        moments = track.get("moments") or []
        best_clip_fit = -1.0
        has_avoid_only = bool(moments)
        for m in moments:
            if not isinstance(m, dict):
                continue
            mid = str(m.get("id") or "")
            if not mid:
                continue
            key = f"c{cid}:{mid}"
            scored, is_climax_hit, is_avoid = _score_moment_entry(
                m, track, prefer_tags, avoid_tags, climax_terms,
            )
            moment_scores[key] = scored
            if not is_avoid:
                has_avoid_only = False
            best_clip_fit = max(best_clip_fit, scored["fit"])
            if is_climax_hit and not is_avoid:
                imp = float(m.get("importance", 0.5) or 0.5)
                climax_matches.append((scored["fit"] + imp * 0.5, key, cid, m))
        # Candidate ranking for targeted moment refinement if climax anchor is missing.
        ctext = clip_text(track)
        c_avoid = any(t in ctext for t in avoid_tags) if avoid_tags else False
        c_pref = sum(1 for t in prefer_tags if t in ctext)
        rank_val = (0.0 if has_avoid_only else 1.0) + max(0.0, best_clip_fit) + c_pref * 0.25 - (0.6 if c_avoid else 0.0)
        suspect_scores.append((rank_val, cid))

    climax_matches.sort(key=lambda item: -item[0])
    must_include = [item[1] for item in climax_matches[:1]]

    # Build narrative acts from song structure.
    if phrases:
        duration = float(phrases[-1].get("end", 0.0))
    elif climax:
        duration = float(climax.get("end", 0.0))
    else:
        duration = 0.0
    arcs = _narrative_arcs(phrases, climax, duration)
    acts = []
    for arc in arcs:
        role = arc.get("arc_role", "build")
        if role == "opening":
            act = {
                "start": arc["start"],
                "end": arc["end"],
                "arc_role": "opening",
                "goal": "Establish characters and setting",
                "want_moods": ["calm", "neutral", "warm", "romantic", "tender", "tense"] if pacing == "emotional" else ["neutral", "intense", "dynamic"],
                "want_tags": ["establishing", "character", "scenery", "wide", "portrait", "couple"] + prefer_tags[:4],
                "allow_avoid": bool(allow_avoid_in_opening and avoid_tags),
                "prefer_moments": [],
                "must_include": [],
                "anchor_at": None,
            }
        elif role == "build":
            act = {
                "start": arc["start"],
                "end": arc["end"],
                "arc_role": "build",
                "goal": "Build tension and emotional connection" if pacing != "kinetic" else "Build energy and momentum",
                "want_moods": ["romantic", "tender", "warm", "intimate", "hopeful", "longing", "smiling"] if pacing == "emotional" else ["tense", "energetic", "determined"],
                "want_tags": prefer_tags[:10],
                "allow_avoid": False,
                "prefer_moments": [k for k, v in moment_scores.items() if v["fit"] >= 0.45 and k not in must_include][:6],
                "must_include": [],
                "anchor_at": None,
            }
        elif role == "climax":
            act = {
                "start": arc["start"],
                "end": arc["end"],
                "arc_role": "climax",
                "goal": f"Climax: {climax_query}" if climax_query else f"Peak {tone} climax",
                "want_moods": ["romantic", "intimate", "tender", "emotional", "warm", "joyful"] if pacing == "emotional" else ["intense", "epic", "explosive"],
                "want_tags": list(climax_terms) + prefer_tags[:8],
                "allow_avoid": False,
                "prefer_moments": [item[1] for item in climax_matches[:3]],
                "must_include": list(must_include),
                "anchor_at": (climax or {}).get("peak_at", arc["start"]),
            }
        else:
            act = {
                "start": arc["start"],
                "end": arc["end"],
                "arc_role": "afterglow",
                "goal": "Warm resolution and afterglow" if pacing != "kinetic" else "High-energy outro",
                "want_moods": ["warm", "calm", "smiling", "tender", "romantic", "peaceful"] if pacing == "emotional" else ["energetic", "triumphant"],
                "want_tags": prefer_tags[:8],
                "allow_avoid": False,
                "prefer_moments": [k for k, v in moment_scores.items() if v["fit"] >= 0.40 and k not in must_include][:4],
                "must_include": [],
                "anchor_at": None,
            }
        acts.append(act)

    missing_anchor = None
    if climax_terms and not must_include:
        suspect_scores.sort(key=lambda item: -item[0])
        suspect_clips = [cid for _, cid in suspect_scores[:2]]
        missing_anchor = {
            "query": climax_query,
            "terms": climax_terms,
            "anchor_at": (climax or {}).get("peak_at"),
            "suspect_clips": suspect_clips,
        }

    return {
        "source": "local",
        "tone": tone,
        "pacing": pacing,
        "prefer_tags": prefer_tags,
        "avoid_tags": avoid_tags,
        "allow_avoid_in_opening": allow_avoid_in_opening,
        "max_avoid_ratio": max_avoid_ratio,
        "climax": climax,
        "climax_query": climax_query,
        "climax_terms": climax_terms,
        "acts": acts,
        "moment_scores": moment_scores,
        "missing_anchor": missing_anchor,
    }


def _merge_brief(remote, local):
    """Validate and merge a model-generated brief onto local_brief defaults."""
    if not isinstance(remote, dict):
        return local
    merged = dict(local)
    for key in ("tone", "pacing"):
        if remote.get(key):
            merged[key] = str(remote[key]).strip().lower()
    for key in ("prefer_tags", "avoid_tags"):
        if isinstance(remote.get(key), list) and remote[key]:
            items = []
            for t in remote[key]:
                tl = str(t).strip().lower()
                if tl and tl not in items:
                    items.append(tl)
            merged[key] = items
    if "allow_avoid_in_opening" in remote:
        merged["allow_avoid_in_opening"] = bool(remote["allow_avoid_in_opening"])
    if remote.get("max_avoid_ratio") is not None:
        try:
            merged["max_avoid_ratio"] = max(0.0, min(1.0, float(remote["max_avoid_ratio"])))
        except (TypeError, ValueError):
            pass
    if isinstance(remote.get("acts"), list) and remote["acts"]:
        merged["acts"] = remote["acts"]
    if isinstance(remote.get("moment_scores"), dict) and remote["moment_scores"]:
        scores = dict(local.get("moment_scores") or {})
        scores.update(remote["moment_scores"])
        merged["moment_scores"] = scores
    if "missing_anchor" in remote:
        merged["missing_anchor"] = remote["missing_anchor"]
    merged["source"] = str(remote.get("source") or "grok")
    return merged


def _apply_refined_moments(brief, hits, tracks, note, climax):
    """Merge discovered refinement moments into tracks and anchor the best hit onto the climax act."""
    if not hits:
        return brief
    climax_terms = list(brief.get("climax_terms") or [])
    prefer_tags = list(brief.get("prefer_tags") or [])
    avoid_tags = list(brief.get("avoid_tags") or [])
    added_keys = []
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        try:
            cid = int(hit.get("clip", 0))
            moment = hit.get("moment")
            if not isinstance(moment, dict) or not (1 <= cid <= len(tracks)):
                continue
        except (TypeError, ValueError):
            continue
        track = tracks[cid - 1]
        existing = list(track.get("moments") or [])
        mid = str(moment.get("id") or f"ref_{len(existing) + 1}")
        moment = dict(moment, id=mid)
        if not any(str(m.get("id") or "") == mid for m in existing if isinstance(m, dict)):
            existing.append(moment)
            track["moments"] = existing
            track["story_source"] = "vision"
        key = f"c{cid}:{mid}"
        scored, _, _ = _score_moment_entry(moment, track, prefer_tags, avoid_tags, climax_terms)
        scored["fit"] = max(scored["fit"], 0.92)
        scored["role"] = "climax"
        brief.setdefault("moment_scores", {})[key] = scored
        added_keys.append((scored["fit"] + float(moment.get("importance", 0.9) or 0.9) * 0.5, key))

    if added_keys:
        added_keys.sort(key=lambda item: -item[0])
        best_key = added_keys[0][1]
        acts = list(brief.get("acts") or [])
        climax_act = next((a for a in acts if a.get("arc_role") == "climax"), None)
        if climax_act is None and acts:
            climax_act = acts[-1]
        if climax_act is not None:
            must = list(climax_act.get("must_include") or [])
            if best_key not in must:
                must.append(best_key)
            climax_act["must_include"] = must
            if climax_act.get("anchor_at") is None and climax:
                climax_act["anchor_at"] = climax.get("peak_at")
            pref = list(climax_act.get("prefer_moments") or [])
            if best_key not in pref:
                pref.insert(0, best_key)
            climax_act["prefer_moments"] = pref
        brief["missing_anchor"] = None
    return brief


def _summarize_brief(brief, climax=None):
    if not brief:
        return None
    return {
        "source": brief.get("source", "local"),
        "tone": brief.get("tone", ""),
        "pacing": brief.get("pacing", ""),
        "prefer_tags": list(brief.get("prefer_tags") or []),
        "avoid_tags": list(brief.get("avoid_tags") or []),
        "max_avoid_ratio": brief.get("max_avoid_ratio", 0.15),
        "climax": climax if climax is not None else brief.get("climax"),
        "missing_anchor": brief.get("missing_anchor"),
        "acts": [
            {
                "start": a.get("start"),
                "end": a.get("end"),
                "arc_role": a.get("arc_role", ""),
                "goal": a.get("goal", ""),
                "allow_avoid": bool(a.get("allow_avoid")),
                "must_include": list(a.get("must_include") or []),
                "anchor_at": a.get("anchor_at"),
            }
            for a in (brief.get("acts") or [])
        ],
    }


def _soften_transition(choice, index=0):
    """Map harsh drop/action transitions onto smooth cinematic equivalents for romantic/calm edits."""
    mapping = {
        "impact": "leak",
        "glitch": "dissolve",
        "rgb_split": "blur_dissolve",
        "whip_zoom_in": "fast_dissolve",
        "whip_zoom_out": "dissolve",
        "flash": "exposure_flash",
        "spin_cw": "blur_dissolve",
        "spin_ccw": "dissolve",
        "zoom": "fast_dissolve",
    }
    if choice in mapping:
        alts = ("leak", "dissolve", "blur_dissolve", "fast_dissolve", "exposure_flash", "dip_white")
        return mapping[choice] if index % 2 == 0 else alts[index % len(alts)]
    return choice


def accent_shots(plan, style, marks, brief=None):
    if not marks:
        return
    emotional = _is_emotional_brief(brief) and style == "flow"
    hardest = max(marks, key=lambda item: (item.get("accent", 0), item.get("energy", 0)))
    for i, shot in enumerate(plan):
        mark = min(marks, key=lambda item: abs(item["t"] - shot["start"]))
        near = abs(mark["t"] - shot["start"]) <= 0.08
        tr = shot.get("transition") or "cut"
        dur = float(shot.get("end", 0)) - float(shot.get("start", 0))
        energy = float((shot.get("excerpt") or {}).get("energy", 0))
        if emotional:
            if shot.get("anchor"):
                shot["effect"] = "slow_push"
            elif shot.get("effect") in {"impact_shake", "exposure_pop", "punch_in", "zoom_punch"}:
                shot["effect"] = "slow_push" if dur >= 1.5 else "zoom_settle"
            elif i and tr in {"dissolve", "fast_dissolve", "blur_dissolve", "leak"} and dur >= 1.4:
                shot["effect"] = "slow_push" if i % 2 == 0 else "zoom_settle"
            elif dur >= 2.6 and shot.get("effect", "none") == "none":
                shot["effect"] = "slow_push"
            continue
        if style == "zoom" and near and (mark.get("kick") or mark.get("accent", 0) >= 0.65 or mark.get("bar")):
            shot["effect"] = "punch_in" if i % 2 == 0 else "punch_out"
        elif style == "ink" and tr in {"flash", "impact", "exposure_flash"}:
            shot["effect"] = "punch_in"
        elif style == "flow" and near and mark is hardest and i:
            shot["effect"] = "punch_in"
        elif style == "leak" and tr == "leak":
            shot["effect"] = "contrast"
        elif style == "mix" and tr in {"zoom", "impact"}:
            shot["effect"] = "punch_in" if i % 2 == 0 else "punch_out"
        elif style == "mix" and tr == "leak":
            shot["effect"] = "contrast"
        elif i and tr in {"dissolve", "fast_dissolve", "blur_dissolve", "whip_zoom_out"} and dur >= 0.9 and (near or dur >= 1.5):
            # Quick 6-frame eased zoom-out settle on flow entry (1.22 -> 1.00).
            if i % 2 == 1:
                shot["effect"] = "zoom_settle"
        elif i and tr in {"impact", "glitch", "rgb_split", "whip_zoom_in"} and dur >= 0.7:
            shot["effect"] = "impact_shake" if i % 2 == 0 else "exposure_pop"
        elif i and tr.startswith("whip_") and near and mark.get("kick") and dur >= 0.9:
            shot["effect"] = "zoom_punch" if i % 2 == 0 else "zoom_settle"
        elif dur >= 3.0 and energy < 14 and shot.get("effect", "none") == "none":
            shot["effect"] = "slow_push"


def _source_headroom(shot, tracks):
    if not tracks:
        return None
    excerpt = shot.get("excerpt") or {}
    clip_idx = int(excerpt.get("clip") or 0) - 1
    if not (0 <= clip_idx < len(tracks)):
        return None
    track = tracks[clip_idx]
    seconds = float(track.get("seconds") or 0)
    limit = live_end(track.get("card") or {}, seconds) if track.get("card") else seconds
    return max(0.0, limit - float(excerpt.get("start") or 0))


def assign_speed(plan, tracks, marks, style="flow", phrases=None, brief=None):
    """Assign constant speed scaling and eased velocity ramps, honoring elastic beat-snapped rates."""
    if not plan:
        return
    emotional = _is_emotional_brief(brief) and style == "flow"
    if not tracks:
        for shot in plan:
            if shot.get("anchor") and emotional:
                shot["speed"] = speed_spec("normal")
                continue
            planned = float(shot.get("planned_speed") or 1.0)
            if emotional and planned > 1.05:
                shot["speed"] = speed_spec("normal")
            else:
                shot["speed"] = speed_spec(planned) if abs(planned - 1.0) >= 0.04 else speed_spec("normal")
        return
    target_cap = max(1, round(len(plan) * 0.55))
    applied = 0
    last_preset = ""
    for i, shot in enumerate(plan):
        slot = max(0.1, float(shot.get("end", 0)) - float(shot.get("start", 0)))
        headroom = _source_headroom(shot, tracks)
        if headroom is None or headroom <= 0.4:
            shot["speed"] = speed_spec("normal")
            continue
        # Anchored climax shots (e.g. a kiss) breathe gently at normal or slow_80.
        if shot.get("anchor"):
            slow_spec = speed_spec("slow_80")
            if slot >= 1.8 and speed_source_seconds(slow_spec, slot) + 0.08 <= headroom:
                shot["speed"] = slow_spec
                last_preset = slow_spec["preset"]
                applied += 1
            else:
                shot["speed"] = speed_spec("normal")
                last_preset = ""
            continue
        if emotional:
            planned = float(shot.get("planned_speed") or 1.0)
            if 0.78 <= planned <= 1.05 and abs(planned - 1.0) >= 0.04:
                spec = speed_spec(planned)
                if speed_source_seconds(spec, slot) + 0.08 <= headroom:
                    shot["speed"] = spec
                    last_preset = spec["preset"]
                    applied += 1
                    continue
            if slot >= 2.8 and applied < target_cap and last_preset != "slow_80":
                slow_spec = speed_spec("slow_80")
                if speed_source_seconds(slow_spec, slot) + 0.08 <= headroom:
                    shot["speed"] = slow_spec
                    last_preset = slow_spec["preset"]
                    applied += 1
                    continue
            shot["speed"] = speed_spec("normal")
            last_preset = ""
            continue
        tr = shot.get("transition") or "cut"
        next_tr = plan[i + 1].get("transition") if i + 1 < len(plan) else "cut"
        phase = str(shot.get("phase") or (shot.get("excerpt") or {}).get("phase") or "")
        energy = float((shot.get("excerpt") or {}).get("energy") or 0)
        ph = phrase_at(phrases, shot.get("start", 0)) if phrases else None
        phrase_mode = shot.get("phrase_mode") or (ph["mode"] if ph else "action")
        planned = float(shot.get("planned_speed") or 1.0)

        # 1. If flow.search elastically beat-snapped this shot, preserve its exact average rate
        #    while shaping the velocity curve to fit the musical phrase!
        if abs(planned - 1.0) >= 0.04:
            if (i == 0 or phrase_mode == "build") and planned >= 1.08 and slot >= 1.5:
                shaped = scale_speed_preset("ramp_out", planned)
            elif i == len(plan) - 1 or phrase_mode == "ride" or planned < 0.96:
                shaped = speed_spec(planned)
            elif phrase_mode == "flurry" and slot >= 1.1 and planned >= 1.08:
                shaped = scale_speed_preset("beat_burst", planned)
            elif (tr.startswith(("whip", "slide")) or tr in {"zoom", "spin_cw", "spin_ccw"}) and slot >= 1.6 and planned >= 1.05:
                shaped = scale_speed_preset("ramp_inout", planned)
            else:
                shaped = speed_spec(planned)
            if speed_source_seconds(shaped, slot) <= headroom + 0.04:
                shot["speed"] = shaped
                last_preset = shaped["preset"]
                applied += 1
                continue

        # 2. Otherwise assign phrase-aware speed scaling / ramping when clip headroom supports it.
        candidates = []
        if (i == 0 and slot >= 1.8) or (phrase_mode == "build" and slot >= 1.8):
            candidates = ["ramp_out", "fast_125"]
        elif i == len(plan) - 1 and slot >= 2.0:
            candidates = ["fast_140", "fast_125", "ramp_in"]
        elif phrase_mode == "breather" and slot >= 2.2:
            candidates = ["slow_80"]
        elif applied < target_cap:
            if phase == "impact" and slot >= 1.4:
                candidates = ["impact_slowmo", "ramp_in", "fast_125"]
            elif (tr.startswith("whip") or tr.startswith("slide") or tr in {"zoom", "spin_cw", "spin_ccw"}) and slot >= 1.2:
                candidates = ["ramp_inout", "ramp_in", "beat_burst", "fast_125"]
            elif next_tr in {"impact", "flash", "exposure_flash", "glitch", "whip_zoom_in"} and slot >= 1.1:
                candidates = ["ramp_out", "beat_burst", "fast_125"]
            elif tr in {"dissolve", "fast_dissolve", "blur_dissolve"} and slot >= 1.0:
                candidates = ["ramp_in", "fast_125", "beat_burst"]
            elif phrase_mode == "flurry" and 0.95 <= slot <= 2.2:
                candidates = ["beat_burst", "fast_125"]
            elif 0.95 <= slot <= 2.4 and (style in {"whip", "mix", "zoom"} or i % 2 == 1):
                candidates = ["beat_burst", "fast_125", "ramp_in"]
            elif slot >= 2.6 and energy >= 16:
                candidates = ["fast_140", "fast_125", "ramp_inout"]
            elif slot >= 3.0 and energy < 14:
                candidates = ["slow_80"]

        chosen = None
        for preset in candidates:
            if preset == last_preset and len(candidates) > 1:
                continue
            spec = speed_spec(preset)
            needed = speed_source_seconds(spec, slot)
            # Require small 0.08s safety buffer so retimed playback never starves or clones tail frames.
            if needed + 0.08 <= headroom:
                chosen = spec
                break
        if chosen and speed_is_active(chosen):
            shot["speed"] = chosen
            last_preset = chosen["preset"]
            applied += 1
        else:
            shot["speed"] = speed_spec("normal")
            last_preset = ""


def _label_presets(plan):
    for index, shot in enumerate(plan):
        left = plan[index - 1]["excerpt"] if index else None
        right = shot["excerpt"]
        shot["preset"] = fusion_name(shot.get("transition"))
        if left is None:
            why = "open"
        elif shot["transition"] == "dissolve" and left is not None and scale_jump(left, right):
            why = "dissolve, the shot scale jumps"
        elif shot["transition"] == "dissolve" and left is not None and motion_stops(left, right):
            why = "dissolve, the action stops on a held frame"
        elif shot["transition"] in {"cut", "match"}:
            continued = shot["transition"] == "match" or picture_continues(left, right)
            why = "hard cut, the picture continues" if continued else "hard cut, the motion does not support a transition"
        elif str(shot["transition"]).startswith("whip"):
            why = f"{shot['preset']} follows the motion"
        else:
            why = shot["preset"]
        spd = shot.get("speed")
        if spd and speed_is_active(spd):
            why = f"{why}; speed {spd['preset']} ({spd['rate']:.2f}x)"
        base = shot.get("reason") or "placed for the action"
        shot["reason"] = f"{base}; {why}" if why and why not in base else base


def _fallback_transition(choice, style, duration, counts, prev_tr, emotional=False):
    """When a preset hits its cap or repeats back-to-back, pick a complementary quick preset."""
    if emotional:
        for alt in ("dissolve", "blur_dissolve", "fast_dissolve", "leak", "exposure_flash", "dip_white"):
            if alt == prev_tr and not alt.endswith("dissolve"):
                continue
            cap = budget(alt, duration, style)
            if cap > 0 and counts.get(alt, 0) < cap:
                return alt
        return None
    alternatives = {
        "dissolve": ("fast_dissolve", "blur_dissolve"),
        "fast_dissolve": ("dissolve", "blur_dissolve"),
        "blur_dissolve": ("fast_dissolve", "dissolve"),
        "whip_left": ("slide_left", "blur_dissolve", "fast_dissolve"),
        "whip_right": ("slide_right", "blur_dissolve", "fast_dissolve"),
        "whip_up": ("slide_up", "fast_dissolve"),
        "whip_down": ("slide_down", "fast_dissolve"),
        "whip_zoom_in": ("whip_zoom_out", "zoom", "fast_dissolve"),
        "whip_zoom_out": ("whip_zoom_in", "dissolve"),
        "flash": ("exposure_flash", "impact", "glitch"),
        "exposure_flash": ("flash", "leak", "dip_white"),
        "impact": ("exposure_flash", "glitch", "whip_zoom_in"),
        "glitch": ("rgb_split", "exposure_flash", "fast_dissolve"),
        "rgb_split": ("glitch", "blur_dissolve", "fast_dissolve"),
        "spin_cw": ("spin_ccw", "whip_zoom_in", "fast_dissolve"),
        "spin_ccw": ("spin_cw", "whip_zoom_out", "fast_dissolve"),
        "slide_left": ("whip_left", "fast_dissolve"),
        "slide_right": ("whip_right", "fast_dissolve"),
        "slide_up": ("whip_up", "fast_dissolve"),
        "slide_down": ("whip_down", "fast_dissolve"),
        "zoom": ("whip_zoom_in", "whip_zoom_out", "fast_dissolve"),
        "leak": ("exposure_flash", "dissolve"),
    }
    for alt in alternatives.get(choice, ("fast_dissolve", "dissolve")):
        if alt == prev_tr and not alt.endswith("dissolve"):
            continue
        cap = budget(alt, duration, style)
        if cap > 0 and counts.get(alt, 0) < cap:
            return alt
    return None


def dress(plan, beats, start, duration, flow=None, kicks=None, downbeats=None, style="flow", tracks=None, drops=None, brief=None):
    """Keep true visual matches hard-cut; actively dress joins with quick eased presets and speed scaling."""
    if style not in STYLE_LOOK:
        style = "flow"
    emotional = _is_emotional_brief(brief) and style == "flow"
    look = STYLE_LOOK[style]
    for shot in plan:
        shot["look"] = look
    marks = phrase_marks(beats, start, duration, kicks, downbeats, drops)
    phrases = segment_phrases(beats, start, duration, kicks, downbeats, drops)
    multi_phrase = len(phrases) >= 2
    if plan and multi_phrase:
        ph0 = phrase_at(phrases, plan[0].get("start", 0))
        if ph0:
            plan[0].setdefault("phrase_mode", ph0["mode"])
    if len(plan) < 2 or not marks:
        assign_speed(plan, tracks, marks, style, phrases=phrases, brief=brief)
        _label_presets(plan)
        accent_shots(plan, style, marks, brief=brief)
        return plan
    peak = max(item.get("energy", 0) for item in marks) or 1
    hardest = max(marks, key=lambda item: (item.get("accent", 0), item.get("energy", 0)))
    counts, last_heavy, prev_tr, bridge_streak = {}, -3, "cut", 0
    for i in range(1, len(plan)):
        shot = plan[i]
        left, right = plan[i - 1]["excerpt"], shot["excerpt"]
        cur_ph = phrase_at(phrases, min(duration - 0.05, shot["start"] + 0.15)) if multi_phrase else None
        prev_ph = phrase_at(phrases, min(duration - 0.05, plan[i - 1]["start"] + 0.15)) if multi_phrase else None
        if cur_ph:
            shot["phrase_mode"] = cur_ph["mode"]
        on_boundary = bool(
            multi_phrase and cur_ph and prev_ph and cur_ph is not prev_ph
            and abs(shot["start"] - cur_ph["start"]) <= 0.14
        )
        if on_boundary:
            shot["phrase_boundary"] = True
        if left.get("clip") == right.get("clip"):
            shot["transition"] = "cut"
            prev_tr = "cut"
            bridge_streak = 0
            continue
        mark = min(marks, key=lambda item: abs(item["t"] - shot["start"]))
        near = abs(mark["t"] - shot["start"]) <= 0.08
        if not near:
            mark = dict(mark, accent=0, loop=False, kick=False, bar=False, drop=0.0)
        quiet = bool(mark.get("loop")) and mark.get("energy", 1) < 0.6 * peak
        action = False
        if tracks:
            live = {"chase", "slash", "clash", "impact", "effects", "camera"}
            try:
                left_card = (tracks[left["clip"] - 1].get("card") or {}).get("technique", "")
                right_card = (tracks[right["clip"] - 1].get("card") or {}).get("technique", "")
                action = left_card in live or right_card in live
            except (IndexError, KeyError, TypeError):
                action = False
        asked = asked_bridge(flow, left, right)
        local = pick_join(style, left, right, mark, carried(flow, left, right),
                          near and mark is hardest, quiet, action, index=i)
        # Phrase-aware transition cadence for multi-phrase edits (never overrides explicit director bridges
        # or true visual matches / scale-jump dissolves).
        if not asked and multi_phrase and style == "flow" and local not in {"match"}:
            if (on_boundary and (cur_ph.get("is_drop") or (prev_ph["mode"] == "build" and cur_ph["mode"] == "flurry"))) or float(mark.get("drop") or 0) >= 0.55:
                if emotional:
                    local = ("leak", "exposure_flash", "dissolve", "dip_white")[i % 4]
                else:
                    local = ("impact", "whip_zoom_in", "glitch", "exposure_flash")[i % 4]
            elif on_boundary and cur_ph["mode"] == "ride" and not (scale_jump(left, right) or motion_stops(left, right)):
                local = ("dissolve", "blur_dissolve" if emotional else "whip_zoom_out", "cut")[i % 3]
            elif cur_ph and cur_ph["mode"] == "flurry" and local == "cut" and (action or near):
                local = "fast_dissolve" if i % 2 == 0 else "dissolve"
        if not asked and emotional:
            if shot.get("anchor"):
                local = "leak" if i % 2 == 0 else "exposure_flash"
            else:
                local = _soften_transition(local, index=i)
        choice = asked or local
        shot["transition"] = "cut"
        if choice == "match":
            shot["transition"] = "match"
            prev_tr = "match"
            bridge_streak = 0
            continue
        if choice in {"cut", None}:
            prev_tr = "cut"
            bridge_streak = 0
            continue
        # Quick flow bridges (cross dissolves, whips, slides) can chain smoothly during flurries (up to 4)
        # or up to 3 in general before taking a crisp hard-cut breather so transitions keep contrast.
        flow_bridge = (
            str(choice).startswith(("whip_", "slide_"))
            or choice in {"dissolve", "fast_dissolve", "blur_dissolve"}
        )
        max_streak = 4 if (cur_ph and cur_ph["mode"] == "flurry") else 3
        if not asked and style == "flow" and flow_bridge and bridge_streak >= max_streak and not (scale_jump(left, right) or motion_stops(left, right)):
            prev_tr = "cut"
            bridge_streak = 0
            continue
        if not asked and not flow_bridge and i - last_heavy < 2:
            choice = _fallback_transition(choice, style, duration, counts, prev_tr, emotional=emotional) or "cut"
            if choice == "cut":
                prev_tr = "cut"
                bridge_streak = 0
                continue
        cap = budget(choice, duration, style)
        if asked:
            cap = max(cap, 2)
        if cap <= 0 or counts.get(choice, 0) >= cap or (not asked and choice == prev_tr and not choice.endswith("dissolve")):
            alt = None if asked else _fallback_transition(choice, style, duration, counts, prev_tr, emotional=emotional)
            if not alt:
                prev_tr = "cut"
                bridge_streak = 0
                continue
            choice = alt
        shot["transition"] = choice
        counts[choice] = counts.get(choice, 0) + 1
        prev_tr = choice
        if flow_bridge:
            bridge_streak += 1
        else:
            last_heavy = i
            bridge_streak = 0
    for index, shot in enumerate(plan):
        if not index:
            continue
        left, right = plan[index - 1]["excerpt"], shot["excerpt"]
        if background_gap(left, right) < 40:
            continue
        pull = color_pull(left, right)
        if pull:
            shot["correct"] = pull
            shot["reason"] = (shot.get("reason") or "") + "; color correction, background differs"
    assign_speed(plan, tracks, marks, style, phrases=phrases, brief=brief)
    _label_presets(plan)
    accent_shots(plan, style, marks, brief=brief)
    return plan


def review_joins(ffmpeg, clips, plan, work, tracks=None):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    notes = []
    for i, shot in enumerate(plan[:-1]):
        left = shot["excerpt"]
        right = plan[i + 1]["excerpt"]
        score = excerpt_join(left, right, tracks) if tracks else join_score(left, right)
        sim = join_similarity(left, right, tracks) if tracks else None
        tail = work / f"join-{i:02d}-out.jpg"
        head = work / f"join-{i:02d}-in.jpg"
        still(ffmpeg, clips[left["clip"] - 1].path, left["start"] + left["dur"] - 0.06, tail)
        still(ffmpeg, clips[right["clip"] - 1].path, right["start"] + 0.04, head)
        notes.append({
            "at": shot["end"],
            "from": left["clip"],
            "to": right["clip"],
            "in_from": round(left["start"] + left["dur"], 2),
            "in_to": round(right["start"], 2),
            "score": round(score, 1),
            "sim": None if sim is None else round(sim, 3),
            "out": str(tail),
            "in": str(head),
        })
    (work / "joins.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    return notes


def parse_plan(text):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("Model did not return JSON.")
    return json.loads(text[start:end + 1])


def settle(plan, tracks, beats, start, duration, kicks=None, downbeats=None, style="flow", note="",
          flow=None, drops=None, brief=None):
    """Keep beam out-points, clamp start/end, and dress joins."""
    plan = merge_runs(plan, tracks)
    if plan:
        plan[0]["start"] = 0.0
        plan[-1]["end"] = float(duration)
    plan = dress(plan, beats, duration=duration, start=start, flow=flow,
                 kicks=kicks, downbeats=downbeats, style=style, tracks=tracks, drops=drops, brief=brief)
    return merge_runs(plan, tracks)


def cut_record(plan, planner, director, phrases=None, brief=None, climax=None):
    cuts = []
    for shot in plan:
        excerpt = shot["excerpt"]
        spd = speed_spec(shot.get("speed"))
        cuts.append({
            "at": shot["start"],
            "until": shot["end"],
            "clip": excerpt.get("clip"),
            "in": excerpt.get("start"),
            "out": round(float(excerpt.get("start") or 0) + float(excerpt.get("dur") or 0), 2),
            "flow": shot.get("flow"),
            "beat": shot.get("beat", 0),
            "phase": excerpt.get("phase") or shot.get("phase") or "",
            "phrase_mode": shot.get("phrase_mode") or "action",
            "phrase_boundary": bool(shot.get("phrase_boundary")),
            "preset": shot.get("preset") or fusion_name(shot.get("transition")),
            "transition": shot.get("transition"),
            "effect": shot.get("effect") or "none",
            "speed": spd["preset"],
            "speed_rate": spd["rate"],
            "planned_speed": round(float(shot.get("planned_speed") or 1.0), 4),
            "moment_id": shot.get("moment_id") or "",
            "moment_action": shot.get("moment_action") or "",
            "mood": shot.get("mood") or "",
            "semantic_fit": shot.get("semantic_fit", 0.0),
            "anchor": bool(shot.get("anchor")),
            "reason": shot.get("reason") or "",
            "candidates": shot.get("candidates") or [],
        })
    rec = {"planner": planner, "director": director, "phrases": phrases or [], "cuts": cuts}
    if climax is not None:
        rec["climax"] = climax
    summary = _summarize_brief(brief, climax=climax)
    if summary is not None:
        rec["brief"] = summary
    return rec


def _sequence_sheets(ffmpeg, clips, sequences, work):
    """One contact sheet per candidate sequence, out-frame then in-frame."""
    from .watch import tile

    folder = Path(work) / "candidates"
    folder.mkdir(parents=True, exist_ok=True)
    images = []
    for index, sequence in enumerate(sequences[:3]):
        frames = []
        plan = sequence["plan"]
        for join in range(min(4, len(plan) - 1)):
            left, right = plan[join], plan[join + 1]
            out_t = left["excerpt"]["start"] + float(left["excerpt"].get("dur") or 0) - 0.04
            in_t = right["excerpt"]["start"] + 0.04
            out_path = folder / f"s{index}-j{join}-out.jpg"
            in_path = folder / f"s{index}-j{join}-in.jpg"
            try:
                still(ffmpeg, clips[left["excerpt"]["clip"] - 1].path, max(0, out_t), out_path)
                still(ffmpeg, clips[right["excerpt"]["clip"] - 1].path, max(0, in_t), in_path)
                frames.extend([out_path, in_path])
            except Exception:
                continue
        if not frames:
            continue
        try:
            sheet = tile(ffmpeg, frames[:8], folder / f"sequence-{index}.jpg")
            images.append(Path(sheet).read_bytes())
        except Exception:
            continue
    return images


def direct(ffmpeg, clips, beats, duration=60, start=0, work=None, kicks=None, downbeats=None, bpm=None,
           style="flow", note="", use_model=True, save_joins=False, drops=None):
    from . import flow as flow_mod
    from .flow import search as beam_search

    limits.ensure_headroom()
    work = Path(work or Path(clips[0].path).parent / "work")
    probe = work / "_probe.rgb"
    cards = []
    preloaded = {}
    for index, clip in enumerate(clips, 1):
        card, samples = scan_card(ffmpeg, clip)
        cards.append(card)
        if samples:
            preloaded[index] = samples
    tracks = catalog(ffmpeg, clips, probe, preloaded=preloaded)
    for track, card in zip(tracks, cards):
        track["card"] = card
    attach_embeddings(clips, tracks, load_vectors=bool(flow_mod.USE_CLIP))
    see = see_clips if use_model and api_key() else None
    stories = watch_clips(ffmpeg, clips, tracks, work / "watch", see)
    for story in stories:
        try:
            target = tracks[story["clip"] - 1]
            target["about"] = story.get("about") or target.get("about") or ""
            target["cast"] = story.get("cast") or ""
            target["moments"] = list(story.get("moments") or [])
            target["story_source"] = str(story.get("source") or "")
        except (IndexError, TypeError, KeyError):
            continue
    raw, usage = "", {}
    if style not in STYLE_LOOK:
        style = "flow"
    source, error = "beam", ""
    phrases = segment_phrases(beats, start, duration, kicks, downbeats, drops)
    climax = _detect_climax(phrases, beats, start, duration, drops=drops)
    brief = None
    if note:
        local = local_brief(note, tracks, phrases, climax)
        brief = local
        plan_brief_fn = getattr(grok_mod, "plan_brief", None)
        if use_model and api_key() and plan_brief_fn is not None:
            try:
                remote, b_usage, _b_raw = plan_brief_fn(note, tracks, phrases, climax, style=style)
                brief = _merge_brief(remote, local)
                if b_usage:
                    usage = b_usage
            except (ValueError, TypeError, OSError, KeyError) as exc:
                error = str(exc)
                brief = local
        # One targeted moment drill-down pass if a requested climax moment wasn't spotted yet.
        missing = (brief or {}).get("missing_anchor")
        refine_fn = getattr(watch_mod, "refine_moment_search", None)
        find_fn = getattr(grok_mod, "find_moment", None)
        if missing and use_model and api_key() and ffmpeg and refine_fn is not None and find_fn is not None:
            query = str(missing.get("query") or "")
            suspects = list(missing.get("suspect_clips") or [])
            if query:
                try:
                    hits = refine_fn(ffmpeg, clips, tracks, work / "watch", query, suspects, find_fn)
                    if hits:
                        brief = _apply_refined_moments(brief, hits, tracks, note, climax)
                except (ValueError, TypeError, OSError, KeyError) as exc:
                    error = error or str(exc)
    sequences = beam_search(tracks, beats, duration, start, kicks, downbeats, note, drops=drops, brief=brief)
    if not sequences:
        raise ValueError("Could not build a flow sequence from these clips.")
    chosen, why = 0, ""
    if use_model and api_key() and len(sequences) > 1:
        try:
            from .grok import pick_sequence
            images = _sequence_sheets(ffmpeg, clips, sequences, work)
            try:
                chosen, why, usage, raw = pick_sequence(sequences, note, style, images, brief=brief)
            except TypeError:
                chosen, why, usage, raw = pick_sequence(sequences, note, style, images)
            chosen = max(0, min(int(chosen), len(sequences) - 1))
            source = usage.get("model", "grok")
        except (ValueError, TypeError, OSError, KeyError) as exc:
            chosen, why = 0, ""
            source = "beam"
            error = str(exc)
    plan = sequences[chosen]["plan"]
    phrases = sequences[chosen].get("phrases") or phrases
    climax = sequences[chosen].get("climax") or climax
    if why:
        plan[0]["reason"] = f"{plan[0].get('reason', '')}; director sequence {chosen}: {why}".strip("; ")
    plan = settle(plan, tracks, beats, start, duration, kicks, downbeats, style, note, drops=drops, brief=brief)
    record = cut_record(plan, "beam", source, phrases=phrases, brief=brief, climax=climax)
    record.update({"style": style, "note": note, "start": start, "duration": duration, "error": error})
    work.mkdir(parents=True, exist_ok=True)
    (work / "cuts.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    joins = review_joins(ffmpeg, clips, plan, work / "joins", tracks) if save_joins else []
    brief_summary = _summarize_brief(brief, climax=climax)
    return plan, {"source": source, "error": error, "raw": raw[:4000], "usage": usage,
                  "excerpts": sum(len(track["samples"]) for track in tracks),
                  "pairs": [], "joins": joins, "arc": [], "flow": [], "phrases": phrases,
                  "climax": climax, "brief": brief_summary,
                  "style": style, "look": STYLE_LOOK.get(style, "ember"),
                  "embeddings": sum(1 for track in tracks if track.get("vectors")),
                  "stories": [{k: item.get(k) for k in ("clip", "about", "cast", "moments", "source")}
                              for item in stories],
                  "tracks": tracks, "planner": "beam", "cuts": record["cuts"]}
