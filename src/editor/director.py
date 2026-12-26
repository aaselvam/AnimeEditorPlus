"""Cut on the song, ride continuous action, and join shots that share motion and framing."""
import json
import re
import subprocess
from pathlib import Path

from . import audio as audio_mod, compositor as compositor_mod, grok as grok_mod, limits, velocity as velocity_mod, watch as watch_mod
from .audio import phrase_at, segment_phrases
from .embed import attach_embeddings, join_similarity
from .eye import W, H, cosine, describe, grab, motion, still
from .flow import match_cut_score, pair_cost
from .grok import api_key, see_clips
from .handles import live_end, scan_card
from .library import DEFAULT, lookup
from .looks import (STYLE_LOOK, TRANSITIONS, budget, fusion_name,
                    speed_is_active, speed_source_seconds, speed_spec)
from .media import ffmpeg_stream_frames
from .watch import watch_clips


FRAME = W * H * 3


def _limit_clip_pool(clips, duration):
    """Keep scan/watch bounded while preserving both high-motion and calm clips."""
    pool = list(clips or [])
    cap = min(32, max(16, int(round(float(duration or 15)))))
    if len(pool) <= cap:
        return pool
    ranked = sorted(pool, key=lambda clip: float(getattr(clip, "motion", 0) or 0), reverse=True)
    top_n = cap // 2
    rest = ranked[top_n:]
    need = cap - top_n
    if need <= 0 or not rest:
        return ranked[:cap]
    if len(rest) <= need:
        return ranked[:top_n] + rest
    step = (len(rest) - 1) / max(1, need - 1)
    sampled = [rest[int(round(i * step))] for i in range(need)]
    return ranked[:top_n] + sampled


def _executed_set_pieces(plan, phrases=None, climax=None):
    executed = []
    seen = set()
    for shot in plan or ():
        comp = shot.get("composite") if isinstance(shot, dict) else None
        if isinstance(comp, dict) and comp.get("kind"):
            kind = str(comp["kind"])
            if kind not in seen:
                executed.append({"kind": kind, "at_time": round(float(shot.get("start") or 0.0), 2)})
                seen.add(kind)
        if shot.get("anchor") and "apex_beat_lock" not in seen:
            executed.append({"kind": "apex_beat_lock", "at_time": round(float(shot.get("start") or 0.0), 2)})
            seen.add("apex_beat_lock")
        if str(shot.get("set_piece") or "") == "breath_before_drop" and "breath_before_drop" not in seen:
            executed.append({"kind": "breath_before_drop", "at_time": round(float(shot.get("start") or 0.0), 2)})
            seen.add("breath_before_drop")
    if phrases:
        for shot in plan or ():
            s0 = float(shot.get("start") or 0.0)
            s1 = float(shot.get("end") or s0)
            for ph in phrases:
                bw = ph.get("breath_window") if isinstance(ph, dict) else None
                if isinstance(bw, (list, tuple)) and len(bw) == 2 and bw[0] is not None and bw[1] is not None:
                    ov = min(s1, float(bw[1])) - max(s0, float(bw[0]))
                    if ov >= 0.20 and (s1 - s0) >= 0.35 and "breath_before_drop" not in seen:
                        executed.append({"kind": "breath_before_drop", "at_time": round(float(bw[0]), 2)})
                        seen.add("breath_before_drop")
    return executed


def load_motion(path):
    """Reuse cached motion features for schemas 2-11."""
    entry = lookup(path)
    if not entry:
        return None
    folder = DEFAULT / entry["id"]
    meta = folder / "motion.json"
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
    if data.get("schema") in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11) and data.get("samples"):
        return data["samples"]
    return None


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


def release_track_samples(tracks):
    """Drop motion sample arrays once planning, render, and judging are done."""
    for track in tracks or ():
        if isinstance(track, dict):
            track.pop("samples", None)
            track.pop("motion", None)


def phrase_marks(beats, start, duration, kicks=None, downbeats=None, drops=None, snares=None, risers=None):
    local = [(t - start, energy, accent) for t, energy, accent in beats if start <= t < start + duration]
    kick_times = [t - start for t, *_ in (kicks or []) if start <= t < start + duration]
    down_times = [t - start for t in (downbeats or []) if start <= t < start + duration]
    drop_hits = [(t - start, float(s)) for t, s in (drops or []) if start - 0.06 <= t <= start + duration + 0.06]
    snare_hits = []
    for item in snares or []:
        try:
            if isinstance(item, dict):
                st = float(item.get("t", 0.0)) - start
                ss = float(item.get("strength", 0.0))
            else:
                st = float(item[0]) - start
                ss = float(item[1]) if len(item) > 1 else 0.7
        except (TypeError, ValueError, IndexError):
            continue
        if -0.06 <= st <= duration + 0.06:
            snare_hits.append((st, ss))
    riser_wins = []
    for r in risers or []:
        if not isinstance(r, dict):
            continue
        try:
            r_s = float(r["start"]) - start if r.get("start") is not None else None
            r_d = float(r["drop"]) - start if r.get("drop") is not None else None
            r_bs = float(r["breath_start"]) - start if r.get("breath_start") is not None else None
            r_be = float(r["breath_end"]) - start if r.get("breath_end") is not None else None
        except (TypeError, ValueError):
            continue
        riser_wins.append((r_s, r_d, r_bs, r_be))
    marks = []
    for i, (t, energy, accent) in enumerate(local):
        kick = any(abs(t - hit) <= 0.04 for hit in kick_times)
        bar = any(abs(t - hit) <= 0.04 for hit in down_times) if down_times else i % 4 == 0
        loop = i % 8 == 0 or (bar and i % 8 < 4)
        drop = max((s for hit, s in drop_hits if abs(t - hit) <= 0.06), default=0.0)
        snare_strength = max((s for hit, s in snare_hits if abs(t - hit) <= 0.06), default=0.0)
        snare = snare_strength >= 0.45
        in_riser = any(
            r_s is not None and r_d is not None
            and (r_s - 0.05) <= t <= ((r_bs if r_bs is not None else r_d) + 0.05)
            for r_s, r_d, r_bs, _r_be in riser_wins
        )
        in_breath = any(
            r_bs is not None and r_be is not None and (r_bs - 0.05) <= t <= (r_be + 0.05)
            for _r_s, _r_d, r_bs, r_be in riser_wins
        )
        marks.append({
            "t": t, "energy": energy, "accent": accent, "bar": bar, "loop": loop,
            "kick": kick, "drop": drop,
            "snare": snare, "snare_strength": round(snare_strength, 3),
            "in_riser": in_riser, "in_breath": in_breath,
        })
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


def slide_name(left, right):
    outgoing, incoming = _move(left, "exit"), _move(right, "enter")
    dx = outgoing.get("dx", 0) + incoming.get("dx", 0)
    dy = outgoing.get("dy", 0) + incoming.get("dy", 0)
    if abs(dx) >= abs(dy):
        return "slide_left" if dx < 0 else "slide_right"
    return "slide_up" if dy < 0 else "slide_down"


def _pick_unused(candidates, recent):
    recent_set = set(recent or ())
    for cand in candidates:
        if cand in {"cut", "match", "dissolve"} or cand not in recent_set:
            return cand
    return candidates[0] if candidates else "cut"


def _camera_of(sample, excerpt):
    cam = (sample or {}).get("camera") if isinstance(sample, dict) else None
    if isinstance(cam, dict):
        return cam
    ex_cam = (excerpt or {}).get("camera")
    return ex_cam if isinstance(ex_cam, dict) else {}


def _is_soft_look_or_emotional(emotional, treatment):
    if emotional:
        return True
    if isinstance(treatment, dict):
        if treatment.get("look") == "dream_romance":
            return True
        if str(treatment.get("velocity_style") or "").lower() == "dramatic_slowmo":
            return True
    return False


def pick_join(style, left, right, mark, carry, hard, quiet, action=False, index=0,
              left_sample=None, right_sample=None, match_score=None,
              recent=None, treatment=None, emotional=False):
    outgoing, incoming = _move(left, "exit"), _move(right, "enter")
    speed = outgoing.get("mag", 0) + incoming.get("mag", 0)
    moving = motion_continues(left, right) or (carry in FLOW_WHIP and speed >= 6)
    matched = picture_continues(left, right)
    kick = bool(mark.get("kick") or mark.get("accent", 0) >= 0.85 or carry == "impact")
    snare = bool(mark.get("snare"))
    snare_strength = float(mark.get("snare_strength") or 0.0)
    drop_strength = float(mark.get("drop") or 0.0)
    luma_jump = abs((left.get("tail") or {}).get("y", 0) - (right.get("head") or {}).get("y", 0))
    bg_gap = background_gap(left, right)
    opposed = opposed_motion(left, right)
    whip = FLOW_WHIP.get(carry) or speed_whip(left, right) or whip_name(left, right)
    slide = slide_name(left, right)
    spin = "spin_cw" if index % 2 == 0 else "spin_ccw"

    if style == "ink":
        if kick:
            if hard or mark.get("accent", 0) >= 0.88:
                return "impact_frame_bw" if index % 2 == 0 else "impact"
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

    # Physics- and motif-driven Flow style: zero lazy index % N cycling.
    soft = _is_soft_look_or_emotional(emotional, treatment)
    look_name = str((treatment or {}).get("look") or "").lower()
    recent_set = set(recent or ())
    if mark.get("in_breath") and not soft:
        return "breath_blackout"
    out_cam = _camera_of(left_sample, left)
    in_cam = _camera_of(right_sample, right)
    try:
        oz, iz = float(out_cam.get("zoom") or 0.0), float(in_cam.get("zoom") or 0.0)
    except (TypeError, ValueError):
        oz = iz = 0.0
    try:
        or_, ir = float(out_cam.get("roll") or 0.0), float(in_cam.get("roll") or 0.0)
    except (TypeError, ValueError):
        or_ = ir = 0.0
    zoom_agree = abs(oz) >= 0.8 and abs(iz) >= 0.8 and (oz * iz > 0.0)
    roll_agree = abs(or_) >= 0.8 and abs(ir) >= 0.8 and (or_ * ir > 0.0)

    if scale_jump(left, right) or motion_stops(left, right):
        if (left_sample is not None or right_sample is not None) and not soft and speed >= 12 and "blur_dissolve" not in recent_set:
            return "blur_dissolve"
        return "dissolve"
    if match_score is not None and float(match_score) >= 0.72:
        return "match"
    if matched:
        return "match"
    if roll_agree:
        if soft:
            return _pick_unused(("blur_dissolve", "dissolve"), recent_set)
        primary = "spin_cw" if (or_ + ir) >= 0.0 else "spin_ccw"
        alt = "spin_ccw" if primary == "spin_cw" else "spin_cw"
        return _pick_unused((primary, alt, "blur_dissolve"), recent_set)
    if zoom_agree:
        if soft:
            return _pick_unused(("blur_dissolve", "fast_dissolve", "dissolve"), recent_set)
        if (oz + iz) > 0.0:
            return _pick_unused(("whip_zoom_in", "zoom_through", "fast_dissolve"), recent_set)
        return _pick_unused(("whip_zoom_out", "blur_dissolve", "dissolve"), recent_set)
    if moving or opposed:
        if opposed or whip not in recent_set:
            return whip
        if kick and not soft:
            return _pick_unused(("whip_zoom_in", "zoom_through", slide, "blur_dissolve"), recent_set)
        return _pick_unused((slide, "blur_dissolve", "fast_dissolve", whip), recent_set)
    if (hard and kick) or drop_strength >= 0.55:
        if soft:
            if look_name == "cyberpunk_neon":
                return _pick_unused(("neon_leak", "cam_shake_soft", "optical_flash", "dissolve"), recent_set)
            return _pick_unused(("cam_shake_soft", "warm_leak", "optical_flash", "dissolve"), recent_set)
        if luma_jump >= 24:
            if look_name == "cyberpunk_neon":
                return _pick_unused(("neon_leak", "optical_flash", "cam_shake_hard", "impact"), recent_set)
            return _pick_unused(("optical_flash", "warm_leak", "cam_shake_hard", "impact"), recent_set)
        return _pick_unused(
            ("fisheye_punch", "impact_frame_bw", "cam_shake_hard", "lens_zoom", "whip_zoom_in", "optical_flash"),
            recent_set,
        )
    if speed < 6 and not kick and not snare and not action and not quiet and mark.get("accent", 0) < 0.45:
        return "cut"
    if snare and snare_strength >= 0.50:
        if soft:
            if look_name == "cyberpunk_neon":
                return _pick_unused(("neon_leak", "cam_shake_soft", "blur_dissolve", "dissolve"), recent_set)
            return _pick_unused(("cam_shake_soft", "exposure_flash", "blur_dissolve", "dissolve"), recent_set)
        if luma_jump >= 28:
            if look_name == "cyberpunk_neon":
                return _pick_unused(("neon_leak", "optical_flash", "exposure_flash"), recent_set)
            return _pick_unused(("optical_flash", "exposure_flash", "warm_leak"), recent_set)
        return _pick_unused(
            ("impact_frame_bw", "cam_shake_hit", "whip_zoom_in", "rgb_split", "glitch_tear", "optical_flash"),
            recent_set,
        )
    if kick:
        if soft:
            if look_name == "cyberpunk_neon":
                return _pick_unused(("neon_leak", "warm_leak", "blur_dissolve", "dissolve"), recent_set)
            return _pick_unused(("cam_shake_soft", "exposure_flash", "warm_leak", "dissolve"), recent_set)
        if luma_jump >= 28:
            if look_name == "cyberpunk_neon":
                return _pick_unused(("neon_leak", "optical_flash", "exposure_flash"), recent_set)
            return _pick_unused(("optical_flash", "exposure_flash", "warm_leak"), recent_set)
        return _pick_unused(
            ("impact_frame_bw", "whip_zoom_in", "fisheye_punch", "cam_shake_hit", "rgb_split", "optical_flash"),
            recent_set,
        )
    if mark.get("bar") and (speed >= 8 or action):
        if soft:
            return _pick_unused(("blur_dissolve", "dissolve", "fast_dissolve"), recent_set)
        return _pick_unused(("whip_zoom_out", slide, "blur_dissolve", "fast_dissolve", "dissolve"), recent_set)
    if quiet or action or speed >= 6 or bg_gap >= 40:
        if bg_gap >= 55:
            return _pick_unused(("blur_dissolve", "dissolve", "fast_dissolve"), recent_set)
        if speed >= 10:
            return _pick_unused(("fast_dissolve", "blur_dissolve", "dissolve"), recent_set)
        return "dissolve"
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


_HIGH_SPECIFICITY_MOTIFS = frozenset({
    "eyes_closeup", "blade_arc", "flame_fire", "chains_ribbons", "hands_gesture", "grin_smile",
})
_PORTAL_CUE_TO_SET_PIECE = {
    "dark_portal": "luma_portal_dark",
    "bright_portal": "luma_portal_bright",
    "silhouette_wipe": "silhouette_wipe",
}
_V2_SET_PIECES = frozenset({
    "luma_portal_dark", "luma_portal_bright", "double_exposure", "double_exposure_bridge", "silhouette_wipe",
})
_ALLOWED_SET_PIECES = set(getattr(grok_mod, "SET_PIECE_KINDS", ())) | {
    "luma_portal_dark", "luma_portal_bright", "double_exposure", "double_exposure_bridge",
    "silhouette_wipe", "apex_beat_lock", "breath_before_drop", "motif_montage", "metaphor_insert",
}
_TREATMENT_LOOKS = set(getattr(grok_mod, "TREATMENT_LOOKS", ())) | {"native"}
_TREATMENT_FRAMINGS = set(getattr(grok_mod, "TREATMENT_FRAMINGS", ())) | {"auto", "full", "cinema_235", "dynamic"}
_TREATMENT_VELOCITIES = set(getattr(grok_mod, "TREATMENT_VELOCITY_STYLES", ())) | {
    "expressive_u_curve", "dramatic_slowmo", "kinetic_burst", "balanced",
}
_TREATMENT_RIGS = set(getattr(grok_mod, "TREATMENT_CAMERA_RIGS", ())) | {
    "handheld_drift", "beat_breathe", "locked",
}


def _treatment_duration(phrases, climax, duration=None):
    if duration is not None:
        try:
            d = float(duration)
            if d > 0:
                return d
        except (TypeError, ValueError):
            pass
    if phrases:
        try:
            return max(0.0, float(phrases[-1].get("end", 0.0)))
        except (TypeError, ValueError):
            pass
    if isinstance(climax, dict):
        try:
            return max(0.0, float(climax.get("end", 0.0)))
        except (TypeError, ValueError):
            pass
    return 0.0


def _valid_moment_index(tracks):
    out = {}
    for tr in tracks or ():
        if not isinstance(tr, dict):
            continue
        cid = tr.get("clip")
        for m in tr.get("moments") or ():
            if not isinstance(m, dict):
                continue
            mid = str(m.get("id") or "").strip()
            if mid:
                out[f"c{cid}:{mid}"] = (tr, m)
    return out


def _verified_portals(tracks, min_score=0.65):
    found = []
    for tr in tracks or ():
        if not isinstance(tr, dict):
            continue
        cid = tr.get("clip")
        portals = (tr.get("card") or {}).get("portals") or []
        for cue in portals:
            if not isinstance(cue, dict):
                continue
            try:
                score = float(cue.get("score") or 0.0)
            except (TypeError, ValueError):
                continue
            if score < min_score:
                continue
            kind = str(cue.get("kind") or "").strip().lower()
            if kind in {"dark_portal", "bright_portal", "silhouette_wipe", "negative_space"}:
                found.append((score, cid, tr, cue))
    found.sort(key=lambda item: (-item[0], str(item[1])))
    return found


def _has_matching_portal(tracks, piece_kind, moment_key=None, min_score=0.65):
    want = {
        "luma_portal_dark": "dark_portal",
        "luma_portal_bright": "bright_portal",
        "silhouette_wipe": "silhouette_wipe",
    }.get(piece_kind)
    if not want:
        return True
    target_cid = None
    if moment_key and moment_key.startswith("c") and ":" in moment_key:
        try:
            target_cid = int(moment_key[1:].split(":", 1)[0])
        except ValueError:
            target_cid = None
    for _score, cid, _tr, cue in _verified_portals(tracks, min_score=min_score):
        if cue.get("kind") != want:
            continue
        if target_cid is None or cid == target_cid:
            return True
    return False


def local_treatment(note, tracks, phrases, climax, style="flow", brief=None,
                    audio_info=None, look_override="auto", framing_override="auto"):
    """Deterministically invent a cohesive Creative Treatment grounded in real clip & audio data."""
    text = " ".join([
        str(note or ""),
        str((brief or {}).get("tone") or ""),
        str((brief or {}).get("pacing") or ""),
    ]).lower()
    emotional = _is_emotional_brief(brief)
    duration = _treatment_duration(phrases, climax)
    audio_info = audio_info or {}
    drops = list(audio_info.get("drops") or [])
    risers = list(audio_info.get("risers") or [])
    has_phrase_drop = any(bool(ph.get("is_drop")) for ph in (phrases or ()))

    # 1. Look selection
    lo = str(look_override or "auto").strip().lower()
    if lo and lo != "auto" and lo in _TREATMENT_LOOKS:
        chosen_look = lo
    elif any(w in text for w in ("cyberpunk", "neon", "edgerunner", "synthwave", "electric", "hologram", "sci-fi", "scifi", "magenta", "nightclub")):
        chosen_look = "cyberpunk_neon"
    elif emotional or any(w in text for w in ("roman", "love", "kiss", "dream", "dreamy", "calm", "soft", "gentle", "tender", "nostalg", "emotion")):
        chosen_look = "dream_romance"
    elif any(w in text for w in ("dark", "trance", "horror", "villain", "psycho", "blood", "crimson", "moody", "shadow", "grim", "intense", "menac")):
        chosen_look = "dark_trance"
    elif style == "ink" or any(w in text for w in ("monochrome", "black and white", "black-and-white", "manga", "noir", "grayscale", "ink")):
        chosen_look = "ink"
    elif any(w in text for w in ("action", "sakuga", "fire", "flame", "blade", "fight", "combat", "clash", "battle", "epic", "cinema", "halation", "amber")):
        chosen_look = "cinema_halation"
    else:
        chosen_look = STYLE_LOOK.get(style, "ember")

    # 2. Framing selection
    fo = str(framing_override or "auto").strip().lower()
    if fo and fo != "auto" and fo in _TREATMENT_FRAMINGS and fo != "auto":
        chosen_framing = fo
    elif duration < 10.0:
        chosen_framing = "full"
    elif chosen_look in {"cinema_halation", "dark_trance"} and style in {"flow", "whip", "mix"}:
        chosen_framing = "cinema_235"
    elif style in {"flow", "whip", "mix"} or (brief or {}).get("pacing") in {"emotional", "kinetic"}:
        chosen_framing = "dynamic"
    elif len(phrases or ()) >= 2 and (has_phrase_drop or drops):
        chosen_framing = "dynamic"
    else:
        chosen_framing = "full"

    # 3. Velocity style selection
    if emotional or chosen_look == "dream_romance":
        velocity_style = "dramatic_slowmo"
    elif style == "ink" or (brief or {}).get("tone") == "hype":
        velocity_style = "kinetic_burst"
    elif style in {"flow", "whip", "zoom", "mix"} or (brief or {}).get("pacing") == "kinetic":
        velocity_style = "expressive_u_curve"
    else:
        velocity_style = "balanced"

    # 4. Camera rig selection
    drop_count = max(len(drops), sum(1 for ph in (phrases or ()) if ph.get("is_drop")))
    if any(w in text for w in ("minimal", "minimalist", "static", "locked")):
        camera_rig = "locked"
    elif emotional:
        camera_rig = "handheld_drift"
    elif drop_count >= 3 or style in {"ink", "zoom", "whip", "mix"} or (brief or {}).get("pacing") == "kinetic":
        camera_rig = "beat_breathe"
    elif style == "flow":
        camera_rig = "handheld_drift"
    else:
        camera_rig = "locked"

    # 5. Strictly validated set pieces (up to 2 V2 composites per 30s).
    # Only include portal cues that actually appear cleanly in multi-phrase edits.
    max_v2 = max(1, round(2.0 * max(15.0, duration) / 30.0)) if duration >= 8.0 else 0
    set_pieces = []
    v2_count = 0
    used_portal_clips = set()
    portals = _verified_portals(tracks, min_score=0.65)
    for score, cid, _tr, cue in portals:
        if v2_count >= max_v2:
            break
        if cid in used_portal_clips:
            continue
        ck = str(cue.get("kind") or "")
        cue_t = float(cue.get("t") or 0.0)
        if ck in _PORTAL_CUE_TO_SET_PIECE:
            set_pieces.append({
                "kind": _PORTAL_CUE_TO_SET_PIECE[ck],
                "clip": cid,
                "at_time": round(cue_t, 2),
                "why": f"Verified {ck} cue (score {score:.2f}) on clip {cid}",
            })
            used_portal_clips.add(cid)
            v2_count += 1
        elif ck == "negative_space" and emotional:
            set_pieces.append({
                "kind": "double_exposure",
                "clip": cid,
                "at_time": round(cue_t, 2),
                "why": f"Verified negative_space cue (score {score:.2f}) on clip {cid} for emotional blend",
            })
            used_portal_clips.add(cid)
            v2_count += 1

    # apex_beat_lock whenever a brief climax anchor exists with apex_t or planned_apex
    valid_moments = _valid_moment_index(tracks)
    anchor_key = None
    for act in (brief or {}).get("acts") or ():
        for mk in act.get("must_include") or ():
            if mk in valid_moments:
                anchor_key = mk
                break
        if anchor_key:
            break
    if anchor_key:
        _tr, _m = valid_moments[anchor_key]
        if _m.get("apex_t") is not None or (climax or {}).get("peak_at") is not None:
            piece = {"kind": "apex_beat_lock", "moment_key": anchor_key, "why": "Lock climax apex onto target beat"}
            if isinstance(climax, dict) and climax.get("peak_at") is not None:
                piece["target_beat"] = round(float(climax["peak_at"]), 2)
            set_pieces.append(piece)

    # breath_before_drop whenever a real pre-drop breath window falls INSIDE the edit window
    # (prefer phrase["breath_window"], which is already guaranteed window-relative [0..duration]).
    breath_added = False
    for ph in phrases or ():
        bw = ph.get("breath_window") if isinstance(ph, dict) else None
        if isinstance(bw, (list, tuple)) and len(bw) == 2 and bw[0] is not None and bw[1] is not None:
            bs, be = float(bw[0]), float(bw[1])
            if 0.0 <= bs <= duration + 0.05:
                set_pieces.append({
                    "kind": "breath_before_drop",
                    "at_time": round(bs, 2),
                    "target_beat": round(float(ph.get("end") or be), 2),
                    "why": "Hold pre-drop breath window before phrase drop",
                })
                breath_added = True
                break
    if not breath_added:
        win_start = float(audio_info.get("start") or 0.0)
        for r in risers:
            if isinstance(r, dict) and r.get("breath_start") is not None and r.get("breath_end") is not None:
                bs = float(r["breath_start"]) - win_start
                be = float(r["breath_end"]) - win_start
                drop_t = float(r["drop"]) - win_start if r.get("drop") is not None else be
                if 0.0 <= bs <= duration + 0.05 and 0.0 <= drop_t <= duration + 0.15:
                    set_pieces.append({
                        "kind": "breath_before_drop",
                        "at_time": round(bs, 2),
                        "target_beat": round(drop_t, 2),
                        "why": "Hold pre-drop breath window before impact",
                    })
                    break

    # motif_montage when 2+ distinct clips share a high-specificity motif
    motif_clips = {}
    for tr in tracks or ():
        if not isinstance(tr, dict):
            continue
        cid = tr.get("clip")
        for m in tr.get("moments") or ():
            if not isinstance(m, dict):
                continue
            for mf in m.get("motifs") or ():
                mfl = str(mf or "").strip().lower()
                if mfl in _HIGH_SPECIFICITY_MOTIFS:
                    motif_clips.setdefault(mfl, set()).add(cid)
    shared_hi = sorted((len(cids), mf) for mf, cids in motif_clips.items() if len(cids) >= 2)
    if shared_hi:
        best_count, best_motif = shared_hi[-1]
        set_pieces.append({
            "kind": "motif_montage",
            "why": f"Match-cut montage across {best_count} clips sharing motif '{best_motif}'",
        })

    return {
        "source": "local",
        "look": chosen_look,
        "framing": chosen_framing,
        "velocity_style": velocity_style,
        "camera_rig": camera_rig,
        "set_pieces": set_pieces,
        "act_choreography": [],
    }


def _merge_treatment(remote, local, tracks, phrases, climax, duration,
                     look_override="auto", framing_override="auto"):
    """Validate remote treatment JSON against real clip data and merge onto local_treatment."""
    merged = dict(local or {
        "source": "local", "look": "ember", "framing": "dynamic",
        "velocity_style": "balanced", "camera_rig": "locked",
        "set_pieces": [], "act_choreography": [],
    })
    cleaned = None
    if isinstance(remote, dict):
        try:
            validator = getattr(grok_mod, "validate_treatment", None)
            cleaned = validator(remote) if validator is not None else None
        except (TypeError, ValueError, KeyError):
            cleaned = None

    if isinstance(cleaned, dict):
        merged["source"] = str(remote.get("source") or "grok")
        if cleaned.get("look") in _TREATMENT_LOOKS:
            merged["look"] = cleaned["look"]
        if cleaned.get("framing") in _TREATMENT_FRAMINGS:
            merged["framing"] = cleaned["framing"]
        if cleaned.get("velocity_style") in _TREATMENT_VELOCITIES:
            merged["velocity_style"] = cleaned["velocity_style"]
        if cleaned.get("camera_rig") in _TREATMENT_RIGS:
            merged["camera_rig"] = cleaned["camera_rig"]
        if isinstance(cleaned.get("act_choreography"), list):
            merged["act_choreography"] = list(cleaned["act_choreography"])

        # Validate set_pieces strictly against real moment keys and high-confidence portal cues.
        valid_moments = _valid_moment_index(tracks)
        eff_dur = _treatment_duration(phrases, climax, duration=duration)
        max_v2 = max(1, round(2.0 * max(15.0, eff_dur) / 30.0)) if eff_dur >= 8.0 else 0
        kept_pieces = []
        v2_count = 0
        seen_kinds = set()
        raw_pieces = list(cleaned.get("set_pieces") or [])
        # Also allow silhouette_wipe from raw remote JSON when backed by a real cue.
        if isinstance(remote.get("set_pieces"), list):
            for item in remote["set_pieces"]:
                if isinstance(item, dict) and str(item.get("kind") or "").strip().lower() == "silhouette_wipe":
                    raw_pieces.append({"kind": "silhouette_wipe", "at_time": item.get("at_time"), "why": str(item.get("why") or "")[:200]})
        for piece in raw_pieces:
            if not isinstance(piece, dict):
                continue
            kind = str(piece.get("kind") or "").strip().lower()
            if kind not in _ALLOWED_SET_PIECES:
                continue
            # Drop hallucinated moment keys!
            bad_ref = False
            for mk_field in ("moment_key", "from_moment", "to_moment"):
                mk_val = piece.get(mk_field)
                if mk_val and str(mk_val) not in valid_moments:
                    bad_ref = True
                    break
            if bad_ref:
                continue
            # Drop low-confidence or missing portals!
            if kind in {"luma_portal_dark", "luma_portal_bright", "silhouette_wipe"}:
                if not _has_matching_portal(tracks, kind, piece.get("moment_key"), min_score=0.65):
                    continue
            if kind in _V2_SET_PIECES:
                if v2_count >= max_v2:
                    continue
                v2_count += 1
            sig = (kind, piece.get("moment_key"), piece.get("at_time"))
            if sig in seen_kinds:
                continue
            seen_kinds.add(sig)
            kept_pieces.append(dict(piece, kind=kind))
        if kept_pieces:
            # Keep validated remote pieces, supplemented by any local non-V2 anchors not already present.
            have_kinds = {p["kind"] for p in kept_pieces}
            for lp in (local or {}).get("set_pieces") or ():
                lk = lp.get("kind")
                if lk in {"apex_beat_lock", "breath_before_drop", "motif_montage"} and lk not in have_kinds:
                    kept_pieces.append(lp)
                    have_kinds.add(lk)
            merged["set_pieces"] = kept_pieces

    # Always honor explicit user CLI overrides over model/local choices.
    lo = str(look_override or "auto").strip().lower()
    if lo and lo != "auto" and lo in _TREATMENT_LOOKS:
        merged["look"] = lo
    fo = str(framing_override or "auto").strip().lower()
    if fo and fo != "auto" and fo in _TREATMENT_FRAMINGS:
        merged["framing"] = fo
    return merged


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
        "optical_flash": "exposure_flash",
        "cam_shake_hard": "cam_shake_soft",
        "cam_shake_hit": "cam_shake_soft",
        "glitch": "dissolve",
        "glitch_tear": "dissolve",
        "rgb_split": "blur_dissolve",
        "whip_zoom_in": "fast_dissolve",
        "whip_zoom_out": "dissolve",
        "zoom_through": "blur_dissolve",
        "neon_leak": "warm_leak",
        "flash": "exposure_flash",
        "spin_cw": "blur_dissolve",
        "spin_ccw": "dissolve",
        "zoom": "fast_dissolve",
        "glow_match": "warm_leak",
        "fisheye_punch": "fast_dissolve",
        "lens_zoom": "blur_dissolve",
        "displace_warp": "blur_dissolve",
        "impact_frame_bw": "exposure_flash",
        "impact_invert": "exposure_flash",
        "breath_blackout": "dip_black",
    }
    if choice in mapping:
        alts = ("warm_leak", "dissolve", "blur_dissolve", "fast_dissolve", "exposure_flash", "cam_shake_soft")
        return mapping[choice] if index % 2 == 0 else alts[index % len(alts)]
    return choice


def _incoming_focus_xy(shot, tracks):
    excerpt = shot.get("excerpt") or {}
    head = excerpt.get("head") or {}
    fx = head.get("fg_cx")
    fy = head.get("fg_cy")
    if (fx is None or fy is None) and tracks:
        try:
            cid = int(excerpt.get("clip") or 0) - 1
            if 0 <= cid < len(tracks):
                sample = at_time(tracks[cid], float(excerpt.get("start") or 0.0) + 0.05)
                look = (sample or {}).get("look") or {}
                fx = look.get("fg_cx")
                fy = look.get("fg_cy")
        except (TypeError, ValueError, IndexError):
            fx = fy = None
    if fx is None or fy is None:
        return None
    try:
        fxf, fyf = float(fx), float(fy)
    except (TypeError, ValueError):
        return None
    if abs(fxf - 0.5) < 0.02 and abs(fyf - 0.5) < 0.02:
        return None
    return [round(max(0.25, min(0.75, fxf)), 3), round(max(0.25, min(0.75, fyf)), 3)]


def accent_shots(plan, style, marks, brief=None, tracks=None, treatment=None):
    if not marks:
        return
    emotional = _is_emotional_brief(brief) and style == "flow"
    rig = str((treatment or {}).get("camera_rig") or ("handheld_drift" if (emotional or style == "flow") else "locked")).lower()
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
            elif i and tr in {"dissolve", "fast_dissolve", "blur_dissolve", "leak", "warm_leak", "neon_leak", "cam_shake_soft"} and dur >= 1.4:
                shot["effect"] = "slow_push" if i % 2 == 0 else "zoom_settle"
            elif dur >= 1.5 and shot.get("effect", "none") == "none":
                shot["effect"] = "handheld_drift" if rig != "locked" else ("slow_push" if i % 2 == 0 else "slow_pull")
            if shot.get("effect") in {"slow_push", "slow_pull"}:
                fxy = _incoming_focus_xy(shot, tracks)
                if fxy:
                    shot["focus_xy"] = fxy
            continue
        is_drop_cut = near and float(mark.get("drop") or 0.0) >= 0.55
        if style == "zoom" and near and (mark.get("kick") or mark.get("accent", 0) >= 0.65 or mark.get("bar")):
            shot["effect"] = "punch_in" if i % 2 == 0 else "punch_out"
        elif style == "ink" and tr in {"flash", "impact", "exposure_flash", "optical_flash"}:
            shot["effect"] = "punch_in"
        elif style == "flow" and near and mark is hardest and i:
            shot["effect"] = "punch_in"
        elif style == "leak" and tr in {"leak", "warm_leak", "neon_leak"}:
            shot["effect"] = "contrast"
        elif style == "mix" and tr in {"zoom", "zoom_through", "impact"}:
            shot["effect"] = "punch_in" if i % 2 == 0 else "punch_out"
        elif style == "mix" and tr in {"leak", "warm_leak", "neon_leak"}:
            shot["effect"] = "contrast"
        elif is_drop_cut and i and not tr.startswith("cam_shake_") and shot.get("effect", "none") == "none":
            shot["effect"] = "impact_shake" if i % 2 == 0 else "exposure_pop"
        elif i and tr in {"dissolve", "fast_dissolve", "blur_dissolve", "whip_zoom_out"} and dur >= 0.9 and (near or dur >= 1.5):
            # Quick 6-frame eased zoom-out settle on flow entry (1.22 -> 1.00).
            if i % 2 == 1:
                shot["effect"] = "zoom_settle"
        elif i and tr in {"impact", "glitch", "glitch_tear", "rgb_split", "whip_zoom_in", "optical_flash"} and dur >= 0.7:
            shot["effect"] = "impact_shake" if i % 2 == 0 else "exposure_pop"
        elif i and tr.startswith("whip_") and near and mark.get("kick") and dur >= 0.9:
            shot["effect"] = "zoom_punch" if i % 2 == 0 else "zoom_settle"
        elif dur >= 2.4 and shot.get("effect", "none") == "none" and rig != "locked":
            inner_strong = sum(
                1 for m in marks
                if shot["start"] + 0.1 < m["t"] < shot["end"] - 0.1
                and (m.get("kick") or m.get("snare") or float(m.get("accent") or 0) >= 0.72)
            )
            if rig == "beat_breathe" and (energy >= 12 or inner_strong >= 2):
                shot["effect"] = "beat_breathe"
            elif energy >= 16 and inner_strong >= 3:
                shot["effect"] = "beat_breathe"
            elif energy < 14 and dur >= 3.0:
                shot["effect"] = "slow_push" if i % 2 == 0 else "slow_pull"
            else:
                shot["effect"] = "handheld_drift"
        elif dur >= 0.9 and shot.get("effect", "none") == "none" and rig != "locked":
            if is_drop_cut and i:
                shot["effect"] = "impact_shake"
            elif rig == "beat_breathe" and energy >= 10:
                shot["effect"] = "beat_breathe"
            elif i and tr in {"dissolve", "fast_dissolve", "blur_dissolve", "whip_zoom_out", "match"}:
                shot["effect"] = "zoom_settle"
            else:
                shot["effect"] = "handheld_drift"
        if shot.get("effect") in {"slow_push", "slow_pull"}:
            fxy = _incoming_focus_xy(shot, tracks)
            if fxy:
                shot["focus_xy"] = fxy


def _shot_inside_set_piece(shot, piece):
    """True when shot['start'] falls inside the set piece's [start, end] window."""
    if not isinstance(shot, dict) or not isinstance(piece, dict):
        return False
    start = piece.get("start")
    end = piece.get("end")
    if start is None:
        start = piece.get("at_time")
    if end is None:
        end = piece.get("target_beat")
    if start is None or end is None:
        return False
    try:
        t0 = float(shot.get("start") or 0.0)
        start_f = float(start)
        end_f = float(end)
    except (TypeError, ValueError):
        return False
    if end_f < start_f:
        start_f, end_f = end_f, start_f
    return start_f - 1e-6 <= t0 <= end_f + 1e-6


def _quantize_time(seconds, fps=24.0):
    return round(round(float(seconds) * float(fps)) / float(fps), 3)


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


def _shot_source_need(shot, slot):
    speed = shot.get("speed") or shot.get("velocity_curve")
    if speed:
        try:
            return float(speed_source_seconds(speed, slot))
        except (TypeError, ValueError, KeyError):
            pass
    excerpt = shot.get("excerpt") or {}
    try:
        return float(excerpt.get("dur") or slot)
    except (TypeError, ValueError):
        return float(slot)


def _refresh_planned_speed(shot):
    slot = max(0.05, float(shot.get("end") or 0.0) - float(shot.get("start") or 0.0))
    excerpt = shot.get("excerpt") or {}
    try:
        src = float(excerpt.get("dur") or slot)
    except (TypeError, ValueError):
        src = slot
    shot["planned_speed"] = round(src / slot, 4)


def _track_available_seconds(track):
    seconds = float((track or {}).get("seconds") or 0.0)
    card = (track or {}).get("card") if isinstance((track or {}).get("card"), dict) else None
    if card:
        try:
            return max(0.0, float(live_end(card, seconds)))
        except (TypeError, ValueError):
            return seconds
    return seconds


def _swap_shot_excerpt(shot, pick_tr, need):
    """Replace a shot's clip and clear stale clip-specific fields."""
    avail = _track_available_seconds(pick_tr)
    src_dur = min(float(need), max(0.4, avail if avail > 0.0 else float(need)))
    pick = window(pick_tr, 0.0, src_dur)
    shot["excerpt"] = pick
    card = pick_tr.get("card") if isinstance(pick_tr.get("card"), dict) else {}
    if card.get("crop_rect"):
        shot["crop_rect"] = list(card["crop_rect"])
    else:
        shot.pop("crop_rect", None)
    shot.pop("transform", None)
    shot.pop("composite", None)
    shot.pop("clip_sim", None)
    shot.pop("match_cut_score", None)
    slot = max(0.05, float(need))
    speed = shot.get("speed") or shot.get("velocity_curve")
    need_src = _shot_source_need(shot, slot) if speed else src_dur
    if src_dur + 0.04 < slot or (speed and need_src > avail + 0.04):
        rate = max(0.35, min(4.0, src_dur / slot))
        spec = {
            "kind": "constant",
            "rate": round(rate, 4),
            "preset": "normal" if abs(rate - 1.0) < 0.02 else f"scale_{round(rate * 100)}",
        }
        shot["speed"] = spec
        shot["velocity_curve"] = spec
        shot["planned_speed"] = round(rate, 4)
    else:
        _refresh_planned_speed(shot)
    return pick


def _solve_apex_curve_for_shot(shot, slot, headroom, emotional, interp_enabled=False):
    """Solve velocity.apex_lock_ramp for a shot carrying planned_apex, recording error ms."""
    pa = shot.get("planned_apex")
    if not isinstance(pa, dict):
        return None
    try:
        src_apex = float(pa["src_apex"])
        target_beat = pa.get("target_beat")
        if target_beat is not None:
            tl_apex = float(target_beat) - float(shot.get("start") or 0.0)
        else:
            tl_apex = float(pa.get("tl_apex", slot * 0.45))
    except (TypeError, ValueError, KeyError):
        return None
    margin = min(0.05, slot * 0.08)
    tl_apex = max(margin, min(slot - margin, tl_apex))
    raw_src = float((shot.get("excerpt") or {}).get("dur") or slot)
    if emotional:
        raw_src = min(raw_src, slot * 1.02)
    src_dur = min(raw_src, headroom)
    min_ok = slot * velocity_mod.DEFAULT_MIN_RATE
    if src_dur < min_ok:
        return None
    src_apex = max(0.02, min(max(0.03, src_dur - 0.02), src_apex))
    if interp_enabled:
        hold_speed = 0.48 if emotional else 0.55
    else:
        hold_speed = 0.58 if emotional else 0.65
    curve = velocity_mod.apex_lock_ramp(
        slot_dur=slot, src_dur=src_dur, src_apex=src_apex, tl_apex=tl_apex, hold_speed=hold_speed,
    )
    if velocity_mod.source_seconds(curve, slot) > headroom + 0.04:
        return None
    if emotional and float(curve.get("rate") or 1.0) > 1.05:
        return None
    src_err_ms = abs(velocity_mod.eval_src(curve, tl_apex) - src_apex) * 1000.0
    beat_err_ms = (
        abs((float(shot.get("start") or 0.0) + tl_apex) - float(target_beat)) * 1000.0
        if target_beat is not None else 0.0
    )
    return curve, round(src_err_ms + beat_err_ms, 1), round(tl_apex, 3)


def assign_speed(plan, tracks, marks, style="flow", phrases=None, brief=None, treatment=None,
                 interp_enabled=False):
    """Assign continuous C1 velocity splines, apex-lock ramps, and headroom-safe scaling."""
    if not plan:
        return
    emotional = _is_emotional_brief(brief) and style == "flow"
    vstyle = str((treatment or {}).get("velocity_style") or "").lower()
    if vstyle == "dramatic_slowmo":
        emotional = True
    elif vstyle in {"kinetic_burst", "expressive_u_curve"}:
        emotional = False
    if not tracks:
        for shot in plan:
            slot = max(0.1, float(shot.get("end", 0)) - float(shot.get("start", 0)))
            if shot.get("planned_apex"):
                solved = _solve_apex_curve_for_shot(shot, slot, max(slot * 1.5, float((shot.get("excerpt") or {}).get("dur") or slot)), emotional, interp_enabled=interp_enabled)
                if solved:
                    curve, err_ms, tl_apex = solved
                    shot["speed"] = curve
                    shot["velocity_curve"] = curve
                    shot["apex_error_ms"] = err_ms
                    shot["apex_tl"] = tl_apex
                    continue
            if shot.get("anchor") and emotional:
                shot["speed"] = speed_spec("normal")
                continue
            planned = float(shot.get("planned_speed") or 1.0)
            if emotional and planned > 1.05:
                shot["speed"] = speed_spec("normal")
            else:
                shot["speed"] = speed_spec(planned) if abs(planned - 1.0) >= 0.04 else speed_spec("normal")
        velocity_mod.couple_plan_velocity(plan)
        return

    target_cap = max(1, round(len(plan) * 0.75))
    applied = 0
    last_preset = ""
    for i, shot in enumerate(plan):
        slot = max(0.1, float(shot.get("end", 0)) - float(shot.get("start", 0)))
        headroom = _source_headroom(shot, tracks)
        if headroom is None or headroom <= 0.4:
            shot["speed"] = speed_spec("normal")
            continue

        # 1. Honor planned_apex FIRST (including emotional climax anchors like a kiss!).
        if shot.get("planned_apex"):
            solved = _solve_apex_curve_for_shot(shot, slot, headroom, emotional, interp_enabled=interp_enabled)
            if solved:
                curve, err_ms, tl_apex = solved
                shot["speed"] = curve
                shot["velocity_curve"] = curve
                shot["apex_error_ms"] = err_ms
                shot["apex_tl"] = tl_apex
                last_preset = curve["preset"]
                applied += 1
                continue

        # Anchored climax shots without planned_apex breathe gently at normal or slow_80.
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

        ph = phrase_at(phrases, shot.get("start", 0)) if phrases else None
        phrase_mode = shot.get("phrase_mode") or (ph["mode"] if ph else "action")
        planned = float(shot.get("planned_speed") or 1.0)
        inner_marks = [m for m in (marks or ()) if shot["start"] + 0.12 < m["t"] < shot["end"] - 0.12]
        has_riser = bool((ph or {}).get("has_riser")) or any(bool(m.get("in_riser")) for m in inner_marks)

        # 2. Emotional/romantic shots: smooth dramatic_slowmo_drop or gentle slow_80 / whip_u_curve.
        if emotional:
            if 0.78 <= planned <= 1.05 and abs(planned - 1.0) >= 0.04:
                spec = speed_spec(planned)
                if speed_source_seconds(spec, slot) + 0.08 <= headroom:
                    shot["speed"] = spec
                    last_preset = spec["preset"]
                    applied += 1
                    continue
            drop_marks = [m for m in inner_marks if float(m.get("drop") or 0.0) >= 0.45]
            if (drop_marks or ((ph or {}).get("is_drop") and slot >= 1.8)) and slot >= 1.4:
                drop_off = (drop_marks[0]["t"] - shot["start"]) if drop_marks else slot * 0.35
                target_avg = min(1.0, max(0.75, (headroom - 0.08) / slot))
                curve = velocity_mod.dramatic_slowmo_drop(slot, target_avg=target_avg, drop_offset=drop_off)
                if velocity_mod.source_seconds(curve, slot) <= headroom + 0.04:
                    shot["speed"] = curve
                    shot["velocity_curve"] = curve
                    last_preset = curve["preset"]
                    applied += 1
                    continue
            if slot >= 2.8 and applied < target_cap and last_preset != "slow_80":
                slow_spec = speed_spec("slow_80")
                if speed_source_seconds(slow_spec, slot) + 0.08 <= headroom:
                    shot["speed"] = slow_spec
                    last_preset = slow_spec["preset"]
                    applied += 1
                    continue
            if slot >= 1.8 and applied < target_cap:
                target_avg = min(1.0, max(0.78, (headroom - 0.08) / slot))
                curve = velocity_mod.whip_u_curve(slot, target_avg=target_avg, depth=0.28)
                if velocity_mod.source_seconds(curve, slot) <= headroom + 0.04:
                    shot["speed"] = curve
                    shot["velocity_curve"] = curve
                    last_preset = curve["preset"]
                    applied += 1
                    continue
            shot["speed"] = speed_spec("normal")
            last_preset = ""
            continue

        # 3. Preserve elastic beat-snapped average rate while shaping continuous velocity splines!
        if abs(planned - 1.0) >= 0.04:
            curve = None
            if phrase_mode in {"build", "riser"} and has_riser and slot >= 0.85:
                curve = velocity_mod.riser_accel(slot, target_avg=planned)
            elif phrase_mode == "ride" and slot >= 2.4 and inner_marks:
                offsets = [m["t"] - shot["start"] for m in inner_marks if m.get("kick") or float(m.get("accent") or 0) >= 0.65]
                if offsets:
                    curve = velocity_mod.beat_pulse_ramp(slot, target_avg=planned, beat_offsets=offsets)
            elif slot >= 0.65:
                curve = velocity_mod.whip_u_curve(slot, target_avg=planned, depth=0.40 if slot < 1.0 else 0.42)
            if curve is not None and velocity_mod.source_seconds(curve, slot) <= headroom + 0.04:
                shot["speed"] = curve
                shot["velocity_curve"] = curve
                last_preset = curve["preset"]
                applied += 1
                continue
            spec = speed_spec(planned)
            if speed_source_seconds(spec, slot) <= headroom + 0.04:
                shot["speed"] = spec
                last_preset = spec["preset"]
                applied += 1
                continue

        # 4. Standard opening/closing legacy anchors when no treatment override or riser is active.
        if treatment is None and not has_riser:
            if i == 0 and slot >= 1.8:
                spec = speed_spec("ramp_out")
                if speed_source_seconds(spec, slot) + 0.08 <= headroom:
                    shot["speed"] = spec
                    last_preset = spec["preset"]
                    applied += 1
                    continue
            if i == len(plan) - 1 and slot >= 2.0:
                spec = speed_spec("fast_140")
                if speed_source_seconds(spec, slot) + 0.08 <= headroom:
                    shot["speed"] = spec
                    last_preset = spec["preset"]
                    applied += 1
                    continue

        # 5. Phrase-aware continuous velocity engine for hero/action/riser/flow shots.
        curve = None
        if headroom >= slot:
            if phrase_mode in {"riser", "build"} and has_riser and slot >= 0.85 and headroom >= slot + 0.08:
                target_avg = min(1.25, max(1.0, (headroom - 0.08) / slot))
                curve = velocity_mod.riser_accel(slot, target_avg=target_avg)
            elif phrase_mode == "ride" and slot >= 2.4 and inner_marks and headroom >= slot + 0.08:
                offsets = [m["t"] - shot["start"] for m in inner_marks if m.get("kick") or float(m.get("accent") or 0) >= 0.65]
                if offsets:
                    target_avg = min(1.12, max(1.0, (headroom - 0.08) / slot))
                    curve = velocity_mod.beat_pulse_ramp(slot, target_avg=target_avg, beat_offsets=offsets)
            elif slot >= 0.65 and applied < target_cap and (style in {"flow", "whip", "mix", "zoom", "ink"}):
                curve = velocity_mod.whip_u_curve(slot, target_avg=1.0, depth=0.40 if slot < 1.0 else 0.42)

        if curve is not None and velocity_mod.source_seconds(curve, slot) <= headroom + 0.04:
            shot["speed"] = curve
            shot["velocity_curve"] = curve
            last_preset = curve["preset"]
            applied += 1
            continue

        # Safe fallback if headroom is tighter than any continuous curve.
        shot["speed"] = speed_spec("normal")
        last_preset = ""

    velocity_mod.couple_plan_velocity(plan)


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
        for alt in ("dissolve", "blur_dissolve", "fast_dissolve", "cam_shake_soft", "warm_leak", "exposure_flash", "dip_white"):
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
        "whip_zoom_in": ("zoom_through", "whip_zoom_out", "zoom", "fast_dissolve"),
        "whip_zoom_out": ("whip_zoom_in", "blur_dissolve", "dissolve"),
        "zoom_through": ("whip_zoom_in", "optical_flash", "fast_dissolve"),
        "cam_shake_hard": ("cam_shake_hit", "optical_flash", "whip_zoom_in"),
        "cam_shake_hit": ("cam_shake_hard", "whip_zoom_in", "rgb_split"),
        "cam_shake_soft": ("warm_leak", "blur_dissolve", "dissolve"),
        "optical_flash": ("exposure_flash", "warm_leak", "flash"),
        "glow_match": ("optical_flash", "warm_leak", "exposure_flash"),
        "warm_leak": ("optical_flash", "exposure_flash", "dissolve"),
        "neon_leak": ("optical_flash", "rgb_split", "blur_dissolve"),
        "flash": ("optical_flash", "exposure_flash", "impact", "glitch"),
        "exposure_flash": ("optical_flash", "flash", "warm_leak", "dip_white"),
        "impact": ("impact_frame_bw", "cam_shake_hard", "optical_flash", "exposure_flash", "glitch"),
        "fisheye_punch": ("lens_zoom", "whip_zoom_in", "cam_shake_hard", "optical_flash"),
        "lens_zoom": ("fisheye_punch", "whip_zoom_in", "zoom_through", "fast_dissolve"),
        "displace_warp": ("blur_dissolve", "whip_zoom_out", "fast_dissolve"),
        "impact_frame_bw": ("impact_invert", "impact", "cam_shake_hit", "optical_flash"),
        "impact_invert": ("impact_frame_bw", "rgb_split", "optical_flash"),
        "breath_blackout": ("dip_black", "cam_shake_soft", "dissolve"),
        "glitch": ("glitch_tear", "rgb_split", "exposure_flash", "fast_dissolve"),
        "glitch_tear": ("rgb_split", "glitch", "fast_dissolve"),
        "rgb_split": ("glitch_tear", "glitch", "blur_dissolve", "fast_dissolve"),
        "spin_cw": ("spin_ccw", "whip_zoom_in", "fast_dissolve"),
        "spin_ccw": ("spin_cw", "whip_zoom_out", "fast_dissolve"),
        "slide_left": ("whip_left", "fast_dissolve"),
        "slide_right": ("whip_right", "fast_dissolve"),
        "slide_up": ("whip_up", "fast_dissolve"),
        "slide_down": ("whip_down", "fast_dissolve"),
        "zoom": ("zoom_through", "whip_zoom_in", "whip_zoom_out", "fast_dissolve"),
        "leak": ("warm_leak", "exposure_flash", "dissolve"),
    }
    for alt in alternatives.get(choice, ("fast_dissolve", "dissolve")):
        if alt == prev_tr and not alt.endswith("dissolve"):
            continue
        cap = budget(alt, duration, style)
        if cap > 0 and counts.get(alt, 0) < cap:
            return alt
    return None


def _pick_composite_for_join(left_shot, right_shot, tracks, treatment, emotional):
    """Attach a Phase 5 V2 composite ONLY when backed by a verified portal/negative_space cue."""
    if not tracks:
        return None
    left_ex = left_shot.get("excerpt") or {}
    right_ex = right_shot.get("excerpt") or {}
    try:
        left_cid = int(left_ex.get("clip") or 0) - 1
        right_cid = int(right_ex.get("clip") or 0) - 1
    except (TypeError, ValueError):
        return None
    if not (0 <= left_cid < len(tracks) and 0 <= right_cid < len(tracks)):
        return None
    left_track = tracks[left_cid]
    left_slot = float(left_shot.get("end", 0.0)) - float(left_shot.get("start", 0.0))
    right_slot = float(right_shot.get("end", 0.0)) - float(right_shot.get("start", 0.0))
    if min(left_slot, right_slot) < 0.85:
        return None
    left_headroom = _source_headroom(left_shot, tracks)
    right_headroom = _source_headroom(right_shot, tracks)
    if left_headroom is None or right_headroom is None:
        return None
    if left_headroom < float(left_ex.get("dur") or 0.0) - 0.05:
        return None
    if right_headroom < float(right_ex.get("dur") or 0.0) - 0.05:
        return None
    out_t = float(left_ex.get("start") or 0.0) + float(left_ex.get("dur") or 0.0)
    portals = (left_track.get("card") or {}).get("portals") or []
    if not portals:
        return None
    treat_kinds = {
        str(sp.get("kind") or "").lower()
        for sp in ((treatment or {}).get("set_pieces") or ())
        if isinstance(sp, dict)
    }
    allow_double_exp = emotional or ("double_exposure" in treat_kinds) or ("double_exposure_bridge" in treat_kinds)
    prefer_dark = "luma_portal_dark" in treat_kinds
    prefer_bright = "luma_portal_bright" in treat_kinds
    prefer_wipe = "silhouette_wipe" in treat_kinds

    ov_max = min(0.95, 0.45 * min(left_slot, right_slot))
    best = None
    for cue in portals:
        if not isinstance(cue, dict):
            continue
        try:
            score = float(cue.get("score") or 0.0)
            c_start = float(cue.get("t") or 0.0)
            c_end = float(cue.get("end", c_start))
        except (TypeError, ValueError):
            continue
        if score < 0.65:
            continue
        if c_end < out_t - 1.2 or c_start > out_t + 0.3:
            continue
        ck = str(cue.get("kind") or "").strip().lower()
        spec = None
        if ck == "dark_portal" and ov_max >= 0.40:
            spec = {
                "kind": "luma_portal_dark",
                "overlap_s": round(max(0.40, ov_max), 3),
                "anchor_xy": list(cue.get("anchor_xy") or [0.5, 0.5]),
                "reason": f"verified dark_portal cue ({score:.2f})",
            }
        elif ck == "bright_portal" and ov_max >= 0.40:
            spec = {
                "kind": "luma_portal_bright",
                "overlap_s": round(max(0.40, ov_max), 3),
                "anchor_xy": list(cue.get("anchor_xy") or [0.5, 0.5]),
                "reason": f"verified bright_portal cue ({score:.2f})",
            }
        elif ck == "silhouette_wipe" and ov_max >= 0.25:
            spec = {
                "kind": "silhouette_wipe",
                "overlap_s": round(max(0.25, min(0.55, ov_max)), 3),
                "direction": str(cue.get("direction") or "right"),
                "anchor_xy": list(cue.get("anchor_xy") or [0.5, 0.5]),
                "reason": f"verified silhouette_wipe cue ({score:.2f})",
            }
        elif ck == "negative_space" and allow_double_exp and ov_max >= 0.40:
            spec = {
                "kind": "double_exposure",
                "overlap_s": round(max(0.40, min(0.90, ov_max)), 3),
                "anchor_xy": list(cue.get("anchor_xy") or [0.5, 0.5]),
                "reason": f"verified negative_space cue ({score:.2f})",
            }
        if spec is None:
            continue
        if compositor_mod.is_valid_composite(spec):
            norm = compositor_mod.normalize_composite(spec, max_overlap_s=ov_max)
            norm["score"] = round(score, 3)
            prio = (1 if ck in {"dark_portal", "bright_portal", "silhouette_wipe"} else 0, score)
            if prefer_dark and ck == "dark_portal":
                prio = (2, score)
            elif prefer_bright and ck == "bright_portal":
                prio = (2, score)
            elif prefer_wipe and ck == "silhouette_wipe":
                prio = (2, score)
            if best is None or prio > best[0]:
                best = (prio, norm)
    return best[1] if best else None


def _shot_link_unit(track, t_val):
    units = (track or {}).get("link_units") or ()
    best = None
    best_dist = 0.45
    for u in units:
        if not isinstance(u, dict):
            continue
        u_in = float(u.get("core_in", u.get("in", 0.0)))
        dist = abs(u_in - float(t_val))
        if dist <= best_dist:
            best_dist = dist
            best = u
    return best


def _extract_unit_motifs(shot, track, t_val):
    motifs = set(shot.get("shared_motifs") or ())
    unit = _shot_link_unit(track, t_val)
    if unit:
        for key in ("motifs",):
            for m in unit.get(key) or ():
                motifs.add(str(m))
        for sig_key in ("enter_sig", "exit_sig"):
            sig = unit.get(sig_key) or {}
            for m in sig.get("motifs") or ():
                motifs.add(str(m))
    return motifs


def _pick_fg_carry_composite(left_shot, right_shot, tracks, emotional, right_sample=None):
    """Attach fg_carry_wipe only when a high-contrast, non-edge-clipped subject enters (border_fg_ratio < 0.15)."""
    if emotional or not tracks:
        return None
    left_ex = left_shot.get("excerpt") or {}
    right_ex = right_shot.get("excerpt") or {}
    try:
        left_cid = int(left_ex.get("clip") or 0) - 1
        right_cid = int(right_ex.get("clip") or 0) - 1
    except (TypeError, ValueError):
        return None
    if not (0 <= left_cid < len(tracks) and 0 <= right_cid < len(tracks)):
        return None
    left_slot = float(left_shot.get("end", 0.0)) - float(left_shot.get("start", 0.0))
    right_slot = float(right_shot.get("end", 0.0)) - float(right_shot.get("start", 0.0))
    if min(left_slot, right_slot) < 0.55:
        return None
    left_headroom = _source_headroom(left_shot, tracks)
    right_headroom = _source_headroom(right_shot, tracks)
    if left_headroom is None or right_headroom is None:
        return None
    if left_headroom < float(left_ex.get("dur") or 0.0) - 0.05:
        return None
    if right_headroom < float(right_ex.get("dur") or 0.0) - 0.05:
        return None

    right_track = tracks[right_cid]
    in_t = float(right_ex.get("start") or 0.0)
    unit = _shot_link_unit(right_track, in_t)
    head = dict(right_ex.get("head") or {})
    rs_look = dict((right_sample or {}).get("look") or {})

    cand = {}
    if unit and isinstance(unit.get("enter_sig"), dict):
        cand = dict(unit["enter_sig"])
    elif rs_look:
        cand = dict(rs_look)
    elif head:
        cand = dict(head)

    if not compositor_mod.can_fg_carry_wipe(cand):
        return None

    contrast = cand.get("contrast")
    if contrast is None:
        contrast = rs_look.get("contrast", head.get("contrast"))
    try:
        contrast_f = float(contrast) if contrast is not None else 0.0
    except (TypeError, ValueError):
        contrast_f = 0.0
    if contrast_f < 32.0:
        return None

    fg_dict = cand.get("fg") if isinstance(cand.get("fg"), dict) else {}
    blob = fg_dict.get("blob", cand.get("blob", rs_look.get("blob", head.get("blob"))))
    if blob is not None:
        try:
            blob_f = float(blob)
            if blob_f < 0.08 or blob_f > 0.65:
                return None
        except (TypeError, ValueError):
            pass

    cx = fg_dict.get("cx", cand.get("cx", rs_look.get("cx", head.get("cx", 0.5))))
    cy = fg_dict.get("cy", cand.get("cy", rs_look.get("cy", head.get("cy", 0.5))))
    try:
        ax = max(0.18, min(0.82, float(cx)))
        ay = max(0.18, min(0.82, float(cy)))
    except (TypeError, ValueError):
        ax, ay = 0.5, 0.5

    ov_s = round(min(0.21, 0.35 * min(left_slot, right_slot)), 3)
    if ov_s < 0.12:
        return None
    spec = {
        "kind": "fg_carry_wipe",
        "overlap_s": ov_s,
        "anchor_xy": [round(ax, 3), round(ay, 3)],
        "reason": f"border-safe fg carryover (contrast={contrast_f:.0f})",
    }
    if not compositor_mod.is_valid_composite(spec):
        return None
    return compositor_mod.normalize_composite(spec, max_overlap_s=0.25)


def _pick_split_sync_composite(left_shot, right_shot, tracks, cur_ph, emotional,
                               left_sample=None, right_sample=None):
    """Schedule optional split_sync dual-momentum set-piece in kinetic flurry mode (max 1 per 30 s)."""
    if emotional or not tracks or not cur_ph or cur_ph.get("mode") != "flurry":
        return None
    left_ex = left_shot.get("excerpt") or {}
    right_ex = right_shot.get("excerpt") or {}
    try:
        left_cid = int(left_ex.get("clip") or 0) - 1
        right_cid = int(right_ex.get("clip") or 0) - 1
    except (TypeError, ValueError):
        return None
    if not (0 <= left_cid < len(tracks) and 0 <= right_cid < len(tracks)):
        return None
    left_slot = float(left_shot.get("end", 0.0)) - float(left_shot.get("start", 0.0))
    right_slot = float(right_shot.get("end", 0.0)) - float(right_shot.get("start", 0.0))
    if min(left_slot, right_slot) < 0.92:
        return None
    left_headroom = _source_headroom(left_shot, tracks)
    right_headroom = _source_headroom(right_shot, tracks)
    if left_headroom is None or right_headroom is None:
        return None
    if left_headroom < float(left_ex.get("dur") or 0.0) - 0.05:
        return None
    if right_headroom < float(right_ex.get("dur") or 0.0) - 0.05:
        return None

    out_mv = dict(left_ex.get("exit") or (left_sample or {}).get("move") or {})
    in_mv = dict(right_ex.get("enter") or (right_sample or {}).get("move") or {})
    out_mag = float(out_mv.get("mag") or 0.0)
    in_mag = float(in_mv.get("mag") or 0.0)
    dir_match = out_mag >= 6.0 and in_mag >= 6.0 and cosine(out_mv, in_mv) >= 0.65

    left_motifs = _extract_unit_motifs(left_shot, tracks[left_cid],
                                       float(left_ex.get("start") or 0.0) + float(left_ex.get("dur") or 0.0))
    right_motifs = _extract_unit_motifs(right_shot, tracks[right_cid], float(right_ex.get("start") or 0.0))
    shared = set(right_shot.get("shared_motifs") or ()) | (left_motifs & right_motifs)
    motif_match = bool(shared)

    if not (dir_match or motif_match):
        return None

    dx = float(out_mv.get("dx") or 0.0) + float(in_mv.get("dx") or 0.0)
    dy = float(out_mv.get("dy") or 0.0) + float(in_mv.get("dy") or 0.0)
    if dir_match and abs(dy) > abs(dx):
        direction = "down" if dy >= 0.0 else "up"
    elif dir_match:
        direction = "right" if dx >= 0.0 else "left"
    else:
        direction = "right"

    ov_s = round(max(0.50, min(0.85, 0.55 * min(left_slot, right_slot))), 3)
    reason = "dual-momentum flurry split" if dir_match else f"motif split ({sorted(shared)[0]})"
    spec = {
        "kind": "split_sync",
        "overlap_s": ov_s,
        "direction": direction,
        "anchor_xy": [0.5, 0.5],
        "reason": reason,
    }
    if not compositor_mod.is_valid_composite(spec):
        return None
    return compositor_mod.normalize_composite(spec, max_overlap_s=0.90)


def dress(plan, beats, start, duration, flow=None, kicks=None, downbeats=None, style="flow",
          tracks=None, drops=None, brief=None, snares=None, risers=None, treatment=None, cuts=None,
          interp_enabled=False, mattes=None, lyrics=None):
    """Keep true visual matches hard-cut; choreograph physics transitions, V2 composites, and continuous speed curves."""
    if style not in STYLE_LOOK:
        style = "flow"
    emotional = _is_emotional_brief(brief) and style == "flow"
    look = (treatment or {}).get("look") if isinstance(treatment, dict) and (treatment or {}).get("look") in _TREATMENT_LOOKS else STYLE_LOOK[style]
    for shot in plan:
        shot["look"] = look
    marks = phrase_marks(beats, start, duration, kicks, downbeats, drops, snares=snares, risers=risers)
    phrases = segment_phrases(beats, start, duration, kicks, downbeats, drops, risers=risers, snares=snares,
                              cuts=cuts)
    multi_phrase = len(phrases) >= 2
    if plan and multi_phrase:
        ph0 = phrase_at(phrases, plan[0].get("start", 0))
        if ph0:
            plan[0].setdefault("phrase_mode", ph0["mode"])
    if len(plan) < 2 or not marks:
        assign_speed(plan, tracks, marks, style, phrases=phrases, brief=brief, treatment=treatment,
                     interp_enabled=interp_enabled)
        _label_presets(plan)
        accent_shots(plan, style, marks, brief=brief, tracks=tracks, treatment=treatment)
        compositor_mod.apply_signature_set_pieces(plan, mattes, lyrics=lyrics, beats=beats)
        return plan
    peak = max(item.get("energy", 0) for item in marks) or 1
    hardest = max(marks, key=lambda item: (item.get("accent", 0), item.get("energy", 0)))
    counts, last_heavy, prev_tr, bridge_streak = {}, -3, "cut", 0
    recent_heavy = []
    # Phase 5 composite cap: <= 2 per 30s (<= 1 per 15s unless 2 distinct verified portals!).
    distinct_portal_clips = {
        cid for _sc, cid, _tr, cue in _verified_portals(tracks, min_score=0.65)
        if cue.get("kind") in {"dark_portal", "bright_portal", "silhouette_wipe"}
    }
    if duration >= 22.0:
        max_composites = max(2, int(round(2.0 * duration / 30.0)))
    elif duration >= 8.0:
        max_composites = 2 if len(distinct_portal_clips) >= 2 else 1
    else:
        max_composites = 0
    composites_used = 0
    last_composite_i = -3
    max_split_sync = max(1, int(duration // 30.0)) if duration >= 4.0 else 0
    split_sync_used = 0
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
            recent_heavy.append("cut")
            continue
        mark = min(marks, key=lambda item: abs(item["t"] - shot["start"]))
        near = abs(mark["t"] - shot["start"]) <= 0.08
        if not near:
            mark = dict(
                mark, accent=0, loop=False, kick=False, bar=False, drop=0.0,
                snare=False, snare_strength=0.0, in_riser=False, in_breath=False,
            )
        quiet = bool(mark.get("loop")) and mark.get("energy", 1) < 0.6 * peak
        action = False
        left_sample = right_sample = None
        if tracks:
            live = {"chase", "slash", "clash", "impact", "effects", "camera"}
            try:
                lt = tracks[left["clip"] - 1]
                rt = tracks[right["clip"] - 1]
                left_card = (lt.get("card") or {}).get("technique", "")
                right_card = (rt.get("card") or {}).get("technique", "")
                action = left_card in live or right_card in live
                left_sample = at_time(lt, float(left.get("start") or 0.0) + float(left.get("dur") or 0.0))
                right_sample = at_time(rt, float(right.get("start") or 0.0))
            except (IndexError, KeyError, TypeError, ValueError):
                action = False
        planned_tr = str(shot.get("planned_transition") or "").strip()
        has_planned = bool(planned_tr) and (style == "flow")
        is_drop_cut = bool(
            (on_boundary and (cur_ph.get("is_drop") or (prev_ph["mode"] == "build" and cur_ph["mode"] == "flurry")))
            or float(mark.get("drop") or 0) >= 0.45
        )
        if has_planned:
            if planned_tr in {"luma_portal_dark", "luma_portal_bright", "silhouette_wipe"}:
                if (tracks and composites_used < max_composites
                        and i - last_composite_i >= 2
                        and not (shot.get("anchor") and float(shot.get("semantic_fit") or 0.0) >= 0.90)):
                    comp = _pick_composite_for_join(plan[i - 1], shot, tracks, treatment, emotional)
                    if comp is not None:
                        shot["composite"] = comp
                        shot["transition"] = "dissolve"
                        prev_tr = "dissolve"
                        bridge_streak = 0
                        recent_heavy.append(comp["kind"])
                        composites_used += 1
                        last_composite_i = i
                        continue
                local = "optical_flash" if (planned_tr == "luma_portal_bright" and not emotional) else (
                    "dissolve" if emotional else "blur_dissolve"
                )
            elif planned_tr == "fg_carry_wipe":
                if (not emotional and tracks and composites_used < max_composites
                        and i - last_composite_i >= 2
                        and not (shot.get("anchor") and float(shot.get("semantic_fit") or 0.0) >= 0.90)):
                    comp = _pick_fg_carry_composite(plan[i - 1], shot, tracks, emotional, right_sample=right_sample)
                    if comp is not None:
                        shot["composite"] = comp
                        shot["transition"] = "dissolve"
                        prev_tr = "dissolve"
                        bridge_streak = 0
                        recent_heavy.append(comp["kind"])
                        composites_used += 1
                        last_composite_i = i
                        continue
                local = "fast_dissolve" if emotional else "cut"
            elif planned_tr == "split_sync":
                if (not emotional and tracks and composites_used < max_composites
                        and split_sync_used < max_split_sync
                        and i - last_composite_i >= 2
                        and not (shot.get("anchor") and float(shot.get("semantic_fit") or 0.0) >= 0.90)):
                    comp = _pick_split_sync_composite(
                        plan[i - 1], shot, tracks, cur_ph, emotional,
                        left_sample=left_sample, right_sample=right_sample,
                    )
                    if comp is not None:
                        shot["composite"] = comp
                        shot["transition"] = "dissolve"
                        prev_tr = "dissolve"
                        bridge_streak = 0
                        recent_heavy.append(comp["kind"])
                        composites_used += 1
                        split_sync_used += 1
                        last_composite_i = i
                        continue
                local = "fast_dissolve"
            elif planned_tr == "glow_match":
                local = "warm_leak" if emotional else "glow_match"
            elif planned_tr in TRANSITIONS:
                local = planned_tr
            else:
                local = pick_join(
                    style, left, right, mark, "",
                    near and mark is hardest, quiet, action, index=i,
                    left_sample=left_sample, right_sample=right_sample,
                    match_score=shot.get("match_cut_score"),
                    recent=recent_heavy[-3:], treatment=treatment, emotional=emotional,
                )
                has_planned = False
            if has_planned and emotional:
                if shot.get("anchor") and not is_drop_cut:
                    local = "warm_leak" if prev_tr != "warm_leak" else "exposure_flash"
                else:
                    local = _soften_transition(local, index=i)
            elif has_planned and (is_drop_cut or float(mark.get("snare_strength") or 0.0) >= 0.65) and local in {"cut", "match"}:
                look_name = str((treatment or {}).get("look") or "").lower()
                cands = ("fisheye_punch", "impact_frame_bw", "cam_shake_hard", "neon_leak", "optical_flash", "whip_zoom_in", "rgb_split") if look_name == "cyberpunk_neon" else ("fisheye_punch", "impact_frame_bw", "cam_shake_hard", "optical_flash", "whip_zoom_in", "neon_leak", "rgb_split")
                local = _pick_unused(cands, recent_heavy[-3:])
            if (
                has_planned and not emotional and style == "flow" and local == "match"
                and len(recent_heavy) >= 2 and recent_heavy[-1] == "match" and recent_heavy[-2] == "match"
            ):
                clip_sim = shot.get("clip_sim")
                montage = any(
                    str(sp.get("kind") or "") == "motif_montage"
                    and _shot_inside_set_piece(shot, sp)
                    for sp in ((treatment or {}).get("set_pieces") or ())
                    if isinstance(sp, dict)
                )
                verified_twin = False
                try:
                    verified_twin = clip_sim is not None and float(clip_sim) >= 0.78
                except (TypeError, ValueError):
                    verified_twin = False
                if not (montage and verified_twin and float(mark.get("snare_strength") or 0.0) >= 0.50):
                    dir_whip = speed_whip(left, right) or whip_name(left, right)
                    local = _pick_unused((dir_whip, "whip_zoom_in", "cam_shake_hard", "blur_dissolve"), recent_heavy[-3:])
        else:
            local = pick_join(
                style, left, right, mark, "",
                near and mark is hardest, quiet, action, index=i,
                left_sample=left_sample, right_sample=right_sample,
                match_score=shot.get("match_cut_score"),
                recent=recent_heavy[-3:], treatment=treatment, emotional=emotional,
            )
            # Phrase-aware drop/ride cadence for multi-phrase edits.
            # Butt-mode optical impacts (cam_shake_*, optical_flash, neon_leak) preserve exact 1:1
            # visual match timing while giving macro beat drops real visceral punch!
            if multi_phrase and style == "flow":
                look_name = str((treatment or {}).get("look") or "").lower()
                if is_drop_cut:
                    if emotional:
                        cands = ("cam_shake_soft", "neon_leak", "exposure_flash", "dissolve") if look_name == "cyberpunk_neon" else ("cam_shake_soft", "warm_leak", "exposure_flash", "dissolve")
                    else:
                        cands = ("fisheye_punch", "lens_zoom", "cam_shake_hard", "neon_leak", "optical_flash", "whip_zoom_in") if look_name == "cyberpunk_neon" else ("fisheye_punch", "impact_frame_bw", "cam_shake_hard", "optical_flash", "whip_zoom_in", "glitch_tear")
                    local = _pick_unused(cands, recent_heavy[-3:])
                elif (is_drop_cut or float(mark.get("snare_strength") or 0.0) >= 0.65) and local in {"match", "cut"}:
                    look_name = str((treatment or {}).get("look") or "").lower()
                    if emotional:
                        cands = ("cam_shake_soft", "neon_leak", "exposure_flash", "dissolve") if look_name == "cyberpunk_neon" else ("cam_shake_soft", "warm_leak", "exposure_flash", "dissolve")
                    else:
                        cands = ("fisheye_punch", "impact_frame_bw", "cam_shake_hard", "neon_leak", "optical_flash", "whip_zoom_in", "rgb_split") if look_name == "cyberpunk_neon" else ("fisheye_punch", "impact_frame_bw", "cam_shake_hard", "optical_flash", "whip_zoom_in", "neon_leak", "rgb_split")
                    local = _pick_unused(cands, recent_heavy[-3:])
                elif local == "match" and len(recent_heavy) >= 2 and recent_heavy[-1] == "match" and recent_heavy[-2] == "match":
                    # Keep flow cuts kinetic after 2 consecutive hard matches so edits stay varied and electric.
                    if emotional:
                        local = _pick_unused(("dissolve", "blur_dissolve", "fast_dissolve"), recent_heavy[-2:])
                    else:
                        dir_whip = speed_whip(left, right) or whip_name(left, right)
                        local = _pick_unused((dir_whip, "whip_zoom_in", "blur_dissolve", "fast_dissolve"), recent_heavy[-3:])
                elif local not in {"match"}:
                    if on_boundary and cur_ph["mode"] == "ride" and not (scale_jump(left, right) or motion_stops(left, right)):
                        cands = ("dissolve", "blur_dissolve") if emotional else ("whip_zoom_out", "blur_dissolve", "dissolve")
                        local = _pick_unused(cands, recent_heavy[-2:])
                    elif cur_ph and cur_ph["mode"] == "flurry" and local == "cut" and (action or near):
                        local = "fast_dissolve" if prev_tr != "fast_dissolve" else "dissolve"
            if emotional:
                if shot.get("anchor") and not is_drop_cut:
                    local = "warm_leak" if prev_tr != "warm_leak" else "exposure_flash"
                else:
                    local = _soften_transition(local, index=i)
        if (not emotional) and style == "flow" and mark.get("in_breath"):
            local = "breath_blackout"
        elif local == "breath_blackout" and not mark.get("in_breath"):
            local = "cut"
        elif (not emotional) and local in {"cut", "match"} and background_gap(left, right) >= 48 and float(mark.get("accent") or 0.0) >= 0.55:
            local = "displace_warp"
        choice = local
        shot["transition"] = "cut"
        # Try attaching a verified Phase 5 V2 composite on eligible non-match joins
        # (never swallow the climax anchor's main moment inside a long portal!).
        if (not (has_planned and not emotional)
                and tracks and composites_used < max_composites
                and i - last_composite_i >= 2 and choice != "match"
                and not (shot.get("anchor") and float(shot.get("semantic_fit") or 0.0) >= 0.90)):
            comp = _pick_composite_for_join(plan[i - 1], shot, tracks, treatment, emotional)
            if comp is None and not emotional and style == "flow":
                if split_sync_used < max_split_sync:
                    comp = _pick_split_sync_composite(
                        plan[i - 1], shot, tracks, cur_ph, emotional,
                        left_sample=left_sample, right_sample=right_sample,
                    )
                if comp is None and choice in {"cut", "dissolve", "fast_dissolve", "blur_dissolve"}:
                    comp = _pick_fg_carry_composite(
                        plan[i - 1], shot, tracks, emotional, right_sample=right_sample,
                    )
            if comp is not None:
                shot["composite"] = comp
                shot["transition"] = "dissolve"
                prev_tr = "dissolve"
                bridge_streak = 0
                recent_heavy.append(comp["kind"])
                composites_used += 1
                if comp["kind"] == "split_sync":
                    split_sync_used += 1
                last_composite_i = i
                continue
        if choice == "match":
            shot["transition"] = "match"
            prev_tr = "match"
            bridge_streak = 0
            recent_heavy.append("match")
            continue
        if choice in {"cut", None}:
            prev_tr = "cut"
            bridge_streak = 0
            recent_heavy.append("cut")
            continue
        flow_bridge = (
            str(choice).startswith(("whip_", "slide_"))
            or choice in {"dissolve", "fast_dissolve", "blur_dissolve"}
        )
        max_streak = 4 if (cur_ph and cur_ph["mode"] == "flurry") else 3
        if not (has_planned and not emotional):
            if style == "flow" and flow_bridge and bridge_streak >= max_streak and not (scale_jump(left, right) or motion_stops(left, right)):
                prev_tr = "cut"
                bridge_streak = 0
                recent_heavy.append("cut")
                continue
            if not flow_bridge and i - last_heavy < 2:
                choice = _fallback_transition(choice, style, duration, counts, prev_tr, emotional=emotional) or "cut"
                if choice == "cut":
                    prev_tr = "cut"
                    bridge_streak = 0
                    recent_heavy.append("cut")
                    continue
        cap = budget(choice, duration, style)
        if has_planned and not emotional:
            # Jointly planned flow transitions (directional whip chains, whip_zoom_in, spins, optical_flash)
            # are already budgeted during beam search; only enforce a generous safety ceiling.
            eff_cap = max(cap, 4 if (str(choice).startswith("whip_") or choice in {"spin_cw", "spin_ccw", "optical_flash", "glow_match"}) else 2)
            over_cap = (cap <= 0 and choice not in TRANSITIONS) or counts.get(choice, 0) >= eff_cap
        else:
            over_cap = cap <= 0 or counts.get(choice, 0) >= cap or (choice == prev_tr and not choice.endswith("dissolve"))
        if over_cap:
            alt = _fallback_transition(choice, style, duration, counts, prev_tr, emotional=emotional)
            if not alt:
                prev_tr = "cut"
                bridge_streak = 0
                recent_heavy.append("cut")
                continue
            choice = alt
        shot["transition"] = choice
        counts[choice] = counts.get(choice, 0) + 1
        prev_tr = choice
        recent_heavy.append(choice)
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
    assign_speed(plan, tracks, marks, style, phrases=phrases, brief=brief, treatment=treatment,
                 interp_enabled=interp_enabled)
    _label_presets(plan)
    accent_shots(plan, style, marks, brief=brief, tracks=tracks, treatment=treatment)
    compositor_mod.apply_signature_set_pieces(plan, mattes, lyrics=lyrics, beats=beats)
    return plan


def review_joins(ffmpeg, clips, plan, work, tracks=None):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    notes = []
    for i, shot in enumerate(plan[:-1]):
        left = shot["excerpt"]
        right = plan[i + 1]["excerpt"]
        out_t = float(left.get("start", 0.0)) + float(left.get("dur", 0.0))
        in_t = float(right.get("start", 0.0))
        if tracks and 0 <= left["clip"] - 1 < len(tracks) and 0 <= right["clip"] - 1 < len(tracks):
            left_track = tracks[left["clip"] - 1]
            right_track = tracks[right["clip"] - 1]
        else:
            left_track = {
                "clip": left["clip"],
                "samples": [{"t": out_t, "look": left.get("tail") or {}, "move": left.get("exit") or {}}],
            }
            right_track = {
                "clip": right["clip"],
                "samples": [{"t": in_t, "look": right.get("head") or {}, "move": right.get("enter") or {}}],
            }
        score = pair_cost(
            left_track, out_t, right_track, in_t,
            out_phase=str(left.get("phase") or ""),
            in_phase=str(right.get("phase") or ""),
            left_seg=left,
            right_seg=right,
        )
        m_score = match_cut_score(
            left_track, out_t, right_track, in_t,
            left_seg=left,
            right_seg=right,
        )
        sim = join_similarity(left, right, tracks) if tracks else None
        tail = work / f"join-{i:02d}-out.jpg"
        head = work / f"join-{i:02d}-in.jpg"
        still(ffmpeg, clips[left["clip"] - 1].path, left["start"] + left["dur"] - 0.06, tail)
        still(ffmpeg, clips[right["clip"] - 1].path, right["start"] + 0.04, head)
        notes.append({
            "at": shot["end"],
            "from": left["clip"],
            "to": right["clip"],
            "in_from": round(out_t, 2),
            "in_to": round(in_t, 2),
            "score": round(score, 1),
            "match_cut_score": round(m_score, 3),
            "sim": None if sim is None else round(sim, 3),
            "out": str(tail),
            "in": str(head),
        })
    (work / "joins.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    return notes


def _copy_plan(plan):
    cloned = []
    for shot in plan:
        s = dict(shot)
        if isinstance(shot.get("excerpt"), dict):
            s["excerpt"] = dict(shot["excerpt"])
        if isinstance(shot.get("speed"), dict):
            s["speed"] = dict(shot["speed"])
        if isinstance(shot.get("composite"), dict):
            s["composite"] = dict(shot["composite"])
        if isinstance(shot.get("planned_apex"), dict):
            s["planned_apex"] = dict(shot["planned_apex"])
        if isinstance(shot.get("transform"), dict):
            s["transform"] = dict(shot["transform"])
        if isinstance(shot.get("transition_anchor_xy"), (list, tuple)):
            s["transition_anchor_xy"] = list(shot["transition_anchor_xy"])
        cloned.append(s)
    return cloned


def _shot_join_features(shot, side, tracks_by_clip, use_clip=False):
    """Extract (unit_dict, feat_tuple, embed_source, shot_bounds, motifs) for a shot edge."""
    from . import flow as flow_mod

    excerpt = shot.get("excerpt") if isinstance(shot.get("excerpt"), dict) else {}
    cid = excerpt.get("clip", shot.get("clip"))
    track = tracks_by_clip.get(cid)
    s_in = float(excerpt.get("start") or 0.0)
    s_dur = float(excerpt.get("dur") or max(0.2, float(shot.get("end") or 0.0) - float(shot.get("start") or 0.0)))
    s_out = s_in + s_dur
    tx = shot.get("transform") if isinstance(shot.get("transform"), dict) else {}
    is_rev = bool(tx.get("reverse"))
    # Reversing a shot flips which source edge acts as head vs tail.
    eff_side = ("tail" if side == "head" else "head") if is_rev else side
    t_val = s_in if eff_side == "head" else s_out

    samples = track.get("samples") if isinstance(track, dict) else None
    if isinstance(samples, list) and samples:
        sample = min(samples, key=lambda item: abs(float(item.get("t") or 0.0) - t_val))
        feat = flow_mod._sample_feat(sample, track, t_val, None, use_clip)
    else:
        look = excerpt.get(eff_side) if isinstance(excerpt.get(eff_side), dict) else {}
        mv_key = "enter" if eff_side == "head" else "exit"
        mv = excerpt.get(mv_key) if isinstance(excerpt.get(mv_key), dict) else {}
        cam = look.get("camera") if isinstance(look.get("camera"), dict) else {}
        synth_sample = {"look": look, "move": mv, "camera": cam, "hold": bool(look.get("hold", False))}
        feat = flow_mod._sample_feat(synth_sample, track, t_val, None, False)

    if is_rev:
        feat = flow_mod._negate_feat_motion(feat)
    if tx.get("hflip"):
        h_vec = (
            flow_mod.nearest_fg_vector(track, t_val, slack=0.45, hflip=True)
            if (use_clip and track) else None
        )
        feat = flow_mod.transform_feat_hflip(feat, vec_hflip=h_vec)
    if tx.get("vflip"):
        feat = flow_mod.transform_feat_vflip(feat)

    mv, mag, blob, cx, cy, cam_feat, _hold, _vec, grid, eoh = feat
    cam_clean = {k: v for k, v in (cam_feat or {}).items() if not str(k).startswith("_")}
    sig = {
        "t": round(t_val, 3),
        "dx": float((mv or {}).get("dx") or 0.0),
        "dy": float((mv or {}).get("dy") or 0.0),
        "mag": float(mag or 0.0),
        "fg": {"cx": float(cx), "cy": float(cy), "blob": float(blob)},
        "camera": cam_clean,
        "fg_grid": grid,
        "eoh": eoh,
    }
    if isinstance(cam_feat, dict):
        if cam_feat.get("_y") is not None:
            sig["y"] = float(cam_feat["_y"])
        rgb = cam_feat.get("_rgb")
        if isinstance(rgb, (list, tuple)) and len(rgb) >= 3:
            sig["r"], sig["g"], sig["b"] = float(rgb[0]), float(rgb[1]), float(rgb[2])
    is_jitter = bool(shot.get("in_place_jitter") or excerpt.get("in_place_jitter"))
    atype = str(shot.get("action_type") or excerpt.get("action_type") or "")
    unit = {
        "clip": cid,
        "in": s_in,
        "out": s_out,
        "in_place_jitter": is_jitter,
        "action_type": atype or ("reaction_hold" if is_jitter else "melee_clash"),
        "can_hflip": bool(shot.get("can_hflip", True)),
        "can_reverse": bool(shot.get("can_reverse", (not is_jitter) and atype != "reaction_hold")),
        "enter_sig": sig if side == "head" else {},
        "exit_sig": sig if side == "tail" else {},
    }
    motifs = tuple(shot.get("motifs") or shot.get("shared_motifs") or ())
    return unit, feat, track, None, motifs


def _unit_to_feat(unit, side, track, use_clip=False):
    from . import flow as flow_mod

    sig = unit.get("enter_sig" if side == "head" else "exit_sig") or {}
    t_val = float(unit.get("in" if side == "head" else "out", sig.get("t", 0.0)))
    sb = unit.get("shot_bounds")
    sb_t = (float(sb[0]), float(sb[1])) if isinstance(sb, (list, tuple)) and len(sb) >= 2 else None
    return flow_mod._sig_to_feat(sig, track, shot_bounds=sb_t, use_clip=use_clip, t_override=t_val)


def _apply_join_update(shot, tx, tx_m, out_feat, in_feat, emotional=False):
    from . import flow as flow_mod

    shot["flow"] = round(float(tx_m["raw_cost"]), 1)
    shot["transform_lift"] = round(float(tx_m["transform_lift"]), 3)
    shot["match_cut_score"] = round(float(tx_m["match_score"]), 3)
    shot["stopped"] = bool(tx_m["stopped"])
    shot["scale_gap"] = round(float(tx_m["gap"]), 4)
    if tx_m.get("shared_motifs"):
        shot["shared_motifs"] = list(tx_m["shared_motifs"])
    planned_tr, _off, anchor_xy = flow_mod.plan_join_transition(
        tx_m.get("tx_out_feat", out_feat), tx_m.get("tx_in_feat", in_feat),
        transform=tx, match_score=tx_m["match_score"], gap=tx_m["gap"],
        phrase_mode=("emotional" if emotional else "action"),
        shared_motifs=tx_m.get("shared_motifs") or (),
    )
    shot["planned_transition"] = planned_tr
    shot["transition_anchor_xy"] = [round(float(anchor_xy[0]), 4), round(float(anchor_xy[1]), 4)]
    if not shot.get("anchor") and str(shot.get("transition") or "cut") in {"cut", "dissolve", "blur_dissolve"}:
        if planned_tr and planned_tr != "cut":
            shot["transition"] = planned_tr
            shot["preset"] = fusion_name(planned_tr)


def _repair_static_reaction_bloat(cand, idx, tracks, tracks_by_clip, brief, emotional,
                                  unit_cache, max_bounce_budget):
    from . import flow as flow_mod, handles as handles_mod, judge as judge_mod

    shot = cand[idx]
    if shot.get("anchor") or not tracks:
        return False
    slot = max(0.1, float(shot.get("end") or 0.0) - float(shot.get("start") or 0.0))
    if slot < 0.40:
        return False

    cur_cid = (shot.get("excerpt") or {}).get("clip", shot.get("clip"))
    prev_cid = (cand[idx - 1].get("excerpt") or {}).get("clip", cand[idx - 1].get("clip")) if idx > 0 else None
    next_cid = (cand[idx + 1].get("excerpt") or {}).get("clip", cand[idx + 1].get("clip")) if idx + 1 < len(cand) else None

    used_spans_other = []
    for j, other in enumerate(cand):
        if j == idx:
            continue
        ex = other.get("excerpt")
        if not isinstance(ex, dict):
            continue
        o_cid = ex.get("clip", other.get("clip"))
        o_in = float(ex.get("start") or 0.0)
        o_out = o_in + float(ex.get("dur") or (float(other.get("end") or 0.0) - float(other.get("start") or 0.0)))
        used_spans_other.append((o_cid, o_in, o_out))

    use_clip = flow_mod.USE_CLIP is not False
    left_unit, left_feat, left_tr, _lsb, left_motifs = (
        _shot_join_features(cand[idx - 1], "tail", tracks_by_clip, use_clip=use_clip)
        if idx > 0 else (None, None, None, None, ())
    )
    right_unit, right_feat, right_tr, _rsb, right_motifs = (
        _shot_join_features(cand[idx + 1], "head", tracks_by_clip, use_clip=use_clip)
        if idx + 1 < len(cand) else (None, None, None, None, ())
    )
    bounce_count = sum(
        1 for s in cand if isinstance(s.get("transform"), dict) and s["transform"].get("bounce_tail_s")
    )
    prev_has_bounce = idx > 0 and isinstance(cand[idx - 1].get("transform"), dict) and bool(cand[idx - 1]["transform"].get("bounce_tail_s"))
    blocked_in = ["reverse", "vflip"]
    if bounce_count >= max_bounce_budget or prev_has_bounce or (idx > 0 and cand[idx - 1].get("anchor")):
        blocked_in.append("bounce_tail")

    spd = shot.get("speed")
    cur_rate = 1.0
    if isinstance(spd, dict) and spd.get("rate") is not None:
        try:
            cur_rate = max(0.5, float(spd["rate"]))
        except (TypeError, ValueError):
            cur_rate = 1.0

    best = None
    for tr in tracks:
        if not isinstance(tr, dict):
            continue
        cid = tr.get("clip")
        samples = tr.get("samples")
        secs = float(tr.get("seconds") or 0.0)
        if cid is None or not isinstance(samples, list) or not samples or secs < 0.5:
            continue
        if cid == prev_cid or cid == next_cid:
            continue
        if brief is not None and judge_mod._track_is_avoid(tr, brief):
            continue

        if cid not in unit_cache:
            unit_cache[cid] = handles_mod.extract_link_units(
                samples, secs, card=tr.get("card"), moments=tr.get("moments"),
            )
        units = unit_cache[cid]
        tr_use_clip = bool(use_clip and tr.get("vectors"))
        for unit in units:
            if (unit.get("in_place_jitter")
                    or unit.get("action_type") == "reaction_hold"
                    or unit.get("static_reaction")
                    or unit.get("unreadable_dark")):
                continue
            coh = float(unit.get("coherent_travel") or 0.0)
            asal = float(unit.get("action_salience") or 0.0)
            if coh < 0.30 and asal < 0.45:
                continue

            u_in = float(unit.get("in") or 0.0)
            u_out = float(unit.get("out") or 0.0)
            u_dur = u_out - u_in
            sb = unit.get("shot_bounds") or [u_in, u_out]
            sb_out = min(secs, float(sb[1]))
            max_avail = sb_out - u_in
            if u_dur < min(slot * 0.68, 0.45) or max_avail < slot * 0.72:
                continue

            want_src = slot * cur_rate if 0.72 <= cur_rate <= 1.38 else slot
            src_dur = round(min(max_avail, max(slot * 0.72, min(max(u_dur, want_src), max(slot, want_src)))), 2)
            if src_dur > u_dur + 0.05 and max_avail >= slot:
                src_dur = round(min(max_avail, max(u_dur, slot)), 2)
            rate = src_dur / slot
            if rate < 0.68 or rate > 1.42 or u_in + src_dur > secs + 0.04:
                continue

            if any(o_cid == cid and judge_mod._spans_overlap(o_in, o_out, u_in, u_in + src_dur)
                   for o_cid, o_in, o_out in used_spans_other):
                continue

            u_motifs = tuple((unit.get("enter_sig") or {}).get("motifs") or ())
            sb_t = (float(sb[0]), float(sb[1])) if len(sb) >= 2 else None
            in_feat = _unit_to_feat(unit, "head", tr, use_clip=tr_use_clip)
            out_feat = _unit_to_feat(unit, "tail", tr, use_clip=tr_use_clip)

            in_tx, in_m = (None, None)
            in_cost = 0.0
            if idx > 0 and left_feat is not None:
                in_tx, in_m = flow_mod.best_transform_for_pair(
                    left_unit, unit, left_feat, in_feat,
                    out_motifs=left_motifs, in_motifs=u_motifs,
                    embed_source_right=(tr if tr_use_clip else None),
                    shot_bounds_right=sb_t, tracks=tracks_by_clip,
                    blocked_transforms=tuple(blocked_in),
                )
                in_cost = float(in_m["cost"])

            out_m = None
            out_cost = 0.0
            if idx + 1 < len(cand) and right_feat is not None:
                eff_unit_out = out_feat
                if isinstance(in_tx, dict) and in_tx.get("hflip"):
                    eff_unit_out = flow_mod.transform_feat_hflip(out_feat)
                _otx, out_m = flow_mod.best_transform_for_pair(
                    unit, right_unit, eff_unit_out, right_feat,
                    out_motifs=u_motifs, in_motifs=right_motifs,
                    embed_source_right=(right_tr if (use_clip and right_tr and right_tr.get("vectors")) else None),
                    tracks=tracks_by_clip,
                    blocked_transforms=("hflip", "reframe", "reverse", "bounce_tail", "vflip"),
                )
                out_cost = float(out_m["raw_cost"])

            act_bonus = 35.0 * coh + 25.0 * asal + (2.0 if cid == cur_cid else 0.0)
            score = (in_cost + out_cost) - act_bonus
            if best is None or score < best[0]:
                best = (score, tr, unit, u_in, src_dur, in_tx, in_m, out_m, in_feat, out_feat)

    if best is None:
        return False

    _score, best_tr, best_unit, best_in, best_src_dur, in_tx, in_m, out_m, in_feat, out_feat = best
    new_ex = window(best_tr, best_in, best_src_dur)
    new_ex["phase"] = best_unit.get("action_type") or "action"
    shot["excerpt"] = new_ex
    shot["phase"] = new_ex["phase"]
    shot["action_type"] = best_unit.get("action_type") or ""
    shot["in_place_jitter"] = False
    shot["coherent_travel"] = float(best_unit.get("coherent_travel") or 0.0)
    shot["framing_class"] = best_unit.get("framing_class") or ""
    shot["unreadable_dark"] = bool(best_unit.get("unreadable_dark", False))
    shot["static_reaction"] = bool(best_unit.get("static_reaction", False))
    shot["apex_t"] = best_unit.get("apex")
    shot["motifs"] = list((best_unit.get("enter_sig") or {}).get("motifs") or ())

    sb = best_unit.get("shot_bounds") or [best_in, best_in + best_src_dur]
    headroom = min(float(best_tr.get("seconds") or sb[1]), float(sb[1])) - best_in
    keep_ramp = (
        isinstance(spd, dict)
        and str(spd.get("kind") or "") in {"spline", "ramp"}
        and velocity_mod.source_seconds(spd, slot) <= headroom + 0.04
    )
    if keep_ramp:
        used_src = round(velocity_mod.source_seconds(spd, slot), 2)
        if abs(used_src - best_src_dur) > 0.04 and used_src >= 0.40:
            shot["excerpt"] = window(best_tr, best_in, used_src)
            shot["excerpt"]["phase"] = new_ex["phase"]
    else:
        rate = round(best_src_dur / slot, 4)
        shot["speed"] = {"kind": "constant", "rate": rate}
        shot["planned_speed"] = rate
        shot.pop("velocity_curve", None)

    if idx > 0 and in_m is not None:
        if isinstance(in_tx, dict) and "bounce_tail_s" in in_tx:
            prev_tx = dict(cand[idx - 1].get("transform") or {})
            prev_tx["bounce_tail_s"] = in_tx["bounce_tail_s"]
            cand[idx - 1]["transform"] = prev_tx
            shot["transform"] = None
        else:
            shot["transform"] = dict(in_tx) if isinstance(in_tx, dict) else None
        _apply_join_update(shot, in_tx, in_m, left_feat, in_feat, emotional=emotional)
    else:
        shot["transform"] = None
        shot["transform_lift"] = 0.0

    if idx + 1 < len(cand) and out_m is not None:
        _apply_join_update(cand[idx + 1], None, out_m, out_feat, right_feat, emotional=emotional)
    return True


def _repair_weak_join(cand, idx, tracks_by_clip, emotional, max_bounce_budget):
    from . import flow as flow_mod

    if not (1 <= idx < len(cand)):
        return False
    left_shot, right_shot = cand[idx - 1], cand[idx]
    if right_shot.get("anchor"):
        return False
    existing_tx = right_shot.get("transform")
    if isinstance(existing_tx, dict) and any(existing_tx.values()):
        return False

    use_clip = flow_mod.USE_CLIP is not False
    left_unit, out_feat, _ltr, _lsb, left_motifs = _shot_join_features(
        left_shot, "tail", tracks_by_clip, use_clip=use_clip,
    )
    right_unit, in_feat, right_tr, _rsb, right_motifs = _shot_join_features(
        right_shot, "head", tracks_by_clip, use_clip=use_clip,
    )

    bounce_count = sum(
        1 for s in cand if isinstance(s.get("transform"), dict) and s["transform"].get("bounce_tail_s")
    )
    left_slot = float(left_shot.get("end") or 0.0) - float(left_shot.get("start") or 0.0)
    left_tx = left_shot.get("transform") if isinstance(left_shot.get("transform"), dict) else {}
    blocked = ["reverse", "vflip"]
    if (bounce_count >= max_bounce_budget
            or left_shot.get("anchor")
            or left_tx.get("bounce_tail_s")
            or left_slot < 0.65):
        blocked.append("bounce_tail")

    tx, tx_m = flow_mod.best_transform_for_pair(
        left_unit, right_unit, out_feat, in_feat,
        out_phase=str((left_shot.get("excerpt") or {}).get("phase") or left_shot.get("phase") or ""),
        in_phase=str((right_shot.get("excerpt") or {}).get("phase") or right_shot.get("phase") or ""),
        use_clip=bool(use_clip and right_tr and right_tr.get("vectors")),
        out_motifs=left_motifs, in_motifs=right_motifs,
        embed_source_right=(right_tr if (use_clip and right_tr and right_tr.get("vectors")) else None),
        tracks=tracks_by_clip,
        allows_bounce=left_unit.get("can_reverse", True),
        blocked_transforms=tuple(blocked),
    )
    if tx is None or float(tx_m.get("transform_lift") or 0.0) < 6.0:
        return False

    is_bounce = isinstance(tx, dict) and ("bounce_tail_s" in tx)
    if is_bounce:
        prev_tx = dict(left_tx)
        prev_tx["bounce_tail_s"] = tx["bounce_tail_s"]
        left_shot["transform"] = prev_tx
    else:
        # Guard against breaking the outgoing join of right_shot when applying hflip/reframe.
        if idx + 1 < len(cand):
            nxt_shot = cand[idx + 1]
            _, r_out_base, _, _, r_motifs = _shot_join_features(right_shot, "tail", tracks_by_clip, use_clip=use_clip)
            _, nxt_in, _, _, nxt_motifs = _shot_join_features(nxt_shot, "head", tracks_by_clip, use_clip=use_clip)
            base_nxt_c, _, _, _, _ = flow_mod._pair_metrics(
                r_out_base, nxt_in, use_clip=False, out_motifs=r_motifs, in_motifs=nxt_motifs,
            )
            r_out_tx = flow_mod.transform_feat_hflip(r_out_base) if tx.get("hflip") else r_out_base
            tx_nxt_c, _, _, _, _ = flow_mod._pair_metrics(
                r_out_tx, nxt_in, use_clip=False, out_motifs=r_motifs, in_motifs=nxt_motifs,
            )
            if (tx_nxt_c - base_nxt_c) >= float(tx_m["transform_lift"]):
                return False
            if abs(tx_nxt_c - base_nxt_c) > 0.5:
                nxt_shot["flow"] = round(float(nxt_shot.get("flow") or tx_nxt_c) + (tx_nxt_c - base_nxt_c), 1)
        right_shot["transform"] = dict(tx)

    _apply_join_update(right_shot, tx, tx_m, out_feat, in_feat, emotional=emotional)
    return True


def polish_plan(plan, tracks, marks, phrases, brief=None, treatment=None, climax=None, max_iters=2):
    """Bounded pre-render critique & self-polish loop using judge.score_aesthetics.

    Strictly keeps polish ONLY when aesthetic total strictly improves without introducing
    any new inspect_plan issues. Never touches anchor=True shots for transition/velocity
    rewrites and never drops must_include anchors.
    """
    from . import judge as judge_mod

    clip_count = len(tracks) if tracks else len({(s.get("excerpt") or {}).get("clip") for s in (plan or ())})
    before = judge_mod.score_aesthetics(
        plan, tracks=tracks, marks=marks, phrases=phrases,
        brief=brief, treatment=treatment, climax=climax,
    )
    if (before["total"] >= 82
            and all(v >= 13 for v in before["subscores"].values())
            and not before["defects"]):
        return plan, before, before

    before_issues = len(judge_mod.inspect_plan(plan, clip_count, brief=brief))
    emotional = _is_emotional_brief(brief)
    tracks_by_clip = {
        tr["clip"]: tr for tr in (tracks or ()) if isinstance(tr, dict) and tr.get("clip") is not None
    }
    total_dur = max(1.0, float((plan[-1].get("end") or 0.0) - (plan[0].get("start") or 0.0))) if plan else 15.0
    max_bounce_budget = max(1, int(2.0 * total_dur / 30.0 + 1e-6)) if total_dur >= 12.0 else (1 if total_dur >= 6.0 else 0)
    unit_cache = {}
    best_plan = plan
    best_score = before
    cur_plan = _copy_plan(plan)
    cur_score = before

    for _ in range(max(0, int(max_iters))):
        defects = list(cur_score.get("defects") or [])
        if not defects:
            break
        cand = _copy_plan(cur_plan)
        changed = False
        used_trs = {str(s.get("transition") or "cut") for s in cand[1:]}
        for defect in defects:
            kind = defect.get("kind")
            idx = int(defect.get("shot_index", -1))
            if kind == "static_reaction_bloat" and not emotional and 0 <= idx < len(cand):
                if _repair_static_reaction_bloat(
                    cand, idx, tracks, tracks_by_clip, brief, emotional, unit_cache, max_bounce_budget,
                ):
                    changed = True
            elif kind == "weak_join" and 1 <= idx < len(cand):
                if _repair_weak_join(cand, idx, tracks_by_clip, emotional, max_bounce_budget):
                    changed = True
            elif kind == "repeated_transition" and 1 <= idx < len(cand):
                shot = cand[idx]
                if shot.get("anchor"):
                    continue
                cur_tr = str(shot.get("transition") or "cut")
                neighbors = {
                    str(cand[j].get("transition") or "cut")
                    for j in range(max(1, idx - 2), min(len(cand), idx + 3))
                    if j != idx
                }
                pool = (
                    ("cam_shake_soft", "warm_leak", "exposure_flash", "blur_dissolve", "dissolve")
                    if emotional else
                    ("whip_zoom_in", "whip_zoom_out", "optical_flash", "cam_shake_hit", "spin_cw", "spin_ccw", "rgb_split", "blur_dissolve", "fast_dissolve")
                )
                picked = None
                for alt in pool:
                    if alt != cur_tr and alt not in neighbors and alt not in used_trs:
                        picked = alt
                        break
                if picked is None:
                    for alt in pool:
                        if alt != cur_tr and alt not in neighbors:
                            picked = alt
                            break
                if picked:
                    shot["transition"] = picked
                    shot["preset"] = fusion_name(picked)
                    used_trs.add(picked)
                    changed = True
            elif kind == "missing_set_piece" and 1 <= idx < len(cand):
                if not cand[idx].get("composite"):
                    comp = _pick_composite_for_join(
                        cand[idx - 1], cand[idx], tracks, treatment, emotional,
                    )
                    if comp is not None:
                        cand[idx]["composite"] = comp
                        cand[idx]["transition"] = "dissolve"
                        changed = True
            elif kind == "flat_velocity":
                target_idx = idx if (0 <= idx < len(cand) and not cand[idx].get("anchor")) else -1
                if target_idx < 0:
                    cands = [
                        (float(s.get("end", 0)) - float(s.get("start", 0)), j)
                        for j, s in enumerate(cand)
                        if not s.get("anchor")
                        and str((s.get("speed") or {}).get("kind") or "constant") == "constant"
                    ]
                    if cands:
                        cands.sort(reverse=True)
                        target_idx = cands[0][1]
                if target_idx >= 0:
                    shot = cand[target_idx]
                    slot = max(0.1, float(shot.get("end", 0)) - float(shot.get("start", 0)))
                    headroom = _source_headroom(shot, tracks)
                    if headroom is not None and slot >= 0.9:
                        spd = shot.get("speed") or {}
                        cur_rate = float(spd.get("rate") or 1.0)
                        target_avg = min(cur_rate, max(0.75, (headroom - 0.04) / slot)) if cur_rate > 0 else 1.0
                        curve = velocity_mod.whip_u_curve(
                            slot, target_avg=target_avg, depth=0.28 if emotional else 0.42,
                        )
                        if velocity_mod.source_seconds(curve, slot) <= headroom + 0.04:
                            shot["speed"] = curve
                            shot["velocity_curve"] = curve
                            changed = True
            elif kind == "transition_monotony":
                kinetic_pool = (
                    "cam_shake_soft", "warm_leak", "exposure_flash", "blur_dissolve", "dissolve",
                ) if emotional else (
                    "cam_shake_hard", "whip_zoom_in", "optical_flash", "whip_left", "whip_right",
                    "spin_cw", "rgb_split", "neon_leak", "blur_dissolve",
                    "fisheye_punch", "displace_warp", "impact_frame_bw", "lens_zoom",
                )
                streak = 0
                prev = None
                for j in range(1, len(cand)):
                    shot = cand[j]
                    tr = str(shot.get("transition") or "cut")
                    if tr in {"", "cut", "match"} and not shot.get("composite"):
                        streak += 1
                    else:
                        streak = 0
                    if shot.get("anchor"):
                        prev = tr
                        continue
                    if streak >= 3 or (tr in {"", "cut", "match"} and (j % 2 == 0)):
                        picked = kinetic_pool[j % len(kinetic_pool)]
                        if picked == prev:
                            picked = kinetic_pool[(j + 1) % len(kinetic_pool)]
                        shot["transition"] = picked
                        shot["preset"] = fusion_name(picked)
                        used_trs.add(picked)
                        changed = True
                        streak = 0
                        prev = picked
                    else:
                        prev = tr
            elif kind == "excessive_clip_reuse":
                counts = {}
                for shot in cand:
                    cid = (shot.get("excerpt") or {}).get("clip")
                    counts[cid] = counts.get(cid, 0) + 1
                used_now = {cid for cid, n in counts.items() if n}
                unused = unused_ready(tracks, {cid: 1 for cid in used_now}) if tracks else []
                for j, shot in enumerate(cand):
                    if shot.get("anchor"):
                        continue
                    cid = (shot.get("excerpt") or {}).get("clip")
                    if counts.get(cid, 0) < 3:
                        continue
                    if not unused:
                        break
                    need = max(0.45, float(shot.get("end", 0)) - float(shot.get("start", 0)))
                    pick_tr = unused.pop(0)
                    pick = _swap_shot_excerpt(shot, pick_tr, need)
                    shot["transition"] = "cut" if j == 0 else shot.get("transition") or "cut"
                    counts[cid] = counts.get(cid, 1) - 1
                    counts[pick["clip"]] = counts.get(pick["clip"], 0) + 1
                    changed = True
            elif kind in {"rhythm_collapse", "off_beat_cut"} and marks:
                target_times = []
                for mark in marks:
                    try:
                        target_times.append(float(mark["t"]))
                    except (TypeError, ValueError, KeyError):
                        continue
                target_times.sort()
                if target_times and len(cand) >= 2:
                    for j in range(1, len(cand)):
                        if cand[j].get("anchor") or cand[j - 1].get("anchor"):
                            continue
                        cut_t = float(cand[j].get("start") or 0.0)
                        nearest = min(target_times, key=lambda t: abs(t - cut_t))
                        err = abs(nearest - cut_t)
                        prev_start = float(cand[j - 1].get("start") or 0.0)
                        next_end = float(cand[j].get("end") or nearest + 0.4)
                        prev_slot = max(0.05, cut_t - prev_start)
                        cur_slot = max(0.05, next_end - cut_t)
                        snap_limit = min(0.28, max(0.12, 0.45 * min(prev_slot, cur_slot)))
                        if err <= 0.001 or err > snap_limit:
                            continue
                        nearest = _quantize_time(nearest)
                        if nearest - prev_start < 0.40 or next_end - nearest < 0.40:
                            continue
                        prev_new_slot = nearest - prev_start
                        cur_new_slot = next_end - nearest
                        prev_need = _shot_source_need(cand[j - 1], prev_new_slot)
                        cur_need = _shot_source_need(cand[j], cur_new_slot)
                        prev_room = _source_headroom(cand[j - 1], tracks)
                        cur_room = _source_headroom(cand[j], tracks)
                        if prev_room is not None and prev_need > prev_room + 0.04:
                            continue
                        if cur_room is not None and cur_need > cur_room + 0.04:
                            continue
                        cand[j - 1]["end"] = nearest
                        cand[j]["start"] = nearest
                        _refresh_planned_speed(cand[j - 1])
                        _refresh_planned_speed(cand[j])
                        changed = True
            elif kind == "off_beat_apex" and 0 <= idx < len(cand):
                shot = cand[idx]
                if shot.get("anchor") and isinstance(climax, dict) and climax.get("peak_at") is not None:
                    slot = max(0.1, float(shot.get("end", 0)) - float(shot.get("start", 0)))
                    headroom = _source_headroom(shot, tracks)
                    pa = dict(shot.get("planned_apex") or {})
                    if not pa.get("src_apex") and shot.get("apex_t") is not None:
                        pa["src_apex"] = max(0.05, float(shot["apex_t"]) - float((shot.get("excerpt") or {}).get("start") or 0.0))
                    if pa.get("src_apex") is not None and headroom is not None:
                        pa["target_beat"] = float(climax["peak_at"])
                        shot["planned_apex"] = pa
                        solved = _solve_apex_curve_for_shot(shot, slot, headroom, emotional)
                        if solved:
                            curve, err_ms, tl_apex = solved
                            shot["speed"] = curve
                            shot["velocity_curve"] = curve
                            shot["apex_error_ms"] = err_ms
                            shot["apex_tl"] = tl_apex
                            changed = True
            if changed and len([d for d in defects if d.get("kind") == kind]) >= 1:
                # Apply up to 2 surgical fixes per pass.
                if kind == "off_beat_apex":
                    break
        if not changed:
            break
        after = judge_mod.score_aesthetics(
            cand, tracks=tracks, marks=marks, phrases=phrases,
            brief=brief, treatment=treatment, climax=climax,
        )
        after_issues = len(judge_mod.inspect_plan(cand, clip_count, brief=brief))
        if after["total"] > cur_score["total"] and after_issues <= before_issues:
            cur_plan = cand
            cur_score = after
            best_plan = cand
            best_score = after
        else:
            break
    return best_plan, before, best_score


def settle(plan, tracks, beats, start, duration, kicks=None, downbeats=None, style="flow", note="",
          flow=None, drops=None, brief=None, snares=None, risers=None, treatment=None, cuts=None,
          interp_enabled=False):
    """Keep beam out-points, clamp start/end, and dress joins."""
    plan = merge_runs(plan, tracks)
    if plan:
        plan[0]["start"] = 0.0
        plan[-1]["end"] = float(duration)
    plan = dress(
        plan, beats, duration=duration, start=start, flow=flow,
        kicks=kicks, downbeats=downbeats, style=style, tracks=tracks,
        drops=drops, brief=brief, snares=snares, risers=risers, treatment=treatment, cuts=cuts,
        interp_enabled=interp_enabled,
    )
    return merge_runs(plan, tracks)


def cut_record(plan, planner, director, phrases=None, brief=None, climax=None,
               treatment=None, score_before=None, score_after=None,
               look=None, framing=None, fx_intensity=None):
    cuts = []
    for shot in plan:
        excerpt = shot["excerpt"]
        spd = speed_spec(shot.get("speed"))
        comp = shot.get("composite") if isinstance(shot.get("composite"), dict) else None
        vc = shot.get("velocity_curve") if isinstance(shot.get("velocity_curve"), dict) else (
            shot.get("speed") if isinstance(shot.get("speed"), dict) and shot["speed"].get("kind") == "spline" else None
        )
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
            "planned_transition": shot.get("planned_transition"),
            "transition_anchor_xy": shot.get("transition_anchor_xy"),
            "effect": shot.get("effect") or "none",
            "focus_xy": shot.get("focus_xy"),
            "speed": spd["preset"],
            "speed_rate": spd["rate"],
            "planned_speed": round(float(shot.get("planned_speed") or 1.0), 4),
            "velocity_curve": vc,
            "apex_error_ms": shot.get("apex_error_ms"),
            "match_cut_score": shot.get("match_cut_score"),
            "shared_motifs": list(shot.get("shared_motifs") or ()),
            "composite": comp,
            "behind_subject_text": shot.get("behind_subject_text"),
            "parallax_cutout": shot.get("parallax_cutout"),
            "cutout_carry_transition": shot.get("cutout_carry_transition"),
            "transform": shot.get("transform"),
            "transform_lift": shot.get("transform_lift"),
            "action_type": shot.get("action_type") or "",
            "in_place_jitter": bool(shot.get("in_place_jitter", False)),
            "coherent_travel": shot.get("coherent_travel"),
            "framing_class": shot.get("framing_class") or "",
            "unreadable_dark": bool(shot.get("unreadable_dark", False)),
            "static_reaction": bool(shot.get("static_reaction", False)),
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
    if treatment is not None:
        rec["treatment"] = treatment
        rec["planned_set_pieces"] = list(treatment.get("set_pieces") or [])
        rec["set_pieces"] = _executed_set_pieces(plan, phrases=phrases, climax=climax)
    if look is not None:
        rec["adjustment_look"] = look
    if framing is not None:
        rec["framing"] = framing
    if fx_intensity is not None:
        rec["fx_intensity"] = fx_intensity
    if score_before is not None or score_after is not None:
        rec["aesthetic_scorecard"] = {"before": score_before, "after": score_after}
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
            left_clip = clips[left["excerpt"]["clip"] - 1]
            right_clip = clips[right["excerpt"]["clip"] - 1]
            left_end = left_clip.frames / left_clip.fps if left_clip.fps else 0
            out_t = left["excerpt"]["start"] + float(left["excerpt"].get("dur") or 0) - 0.04
            in_t = right["excerpt"]["start"] + 0.04
            if left_end:
                out_t = min(out_t, max(0.0, left_end - 0.05))
            out_path = folder / f"s{index}-j{join}-out.jpg"
            in_path = folder / f"s{index}-j{join}-in.jpg"
            try:
                still(ffmpeg, left_clip.path, max(0, out_t), out_path)
                still(ffmpeg, right_clip.path, max(0, in_t), in_path)
                if out_path.is_file() and in_path.is_file():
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
           style="flow", note="", use_model=True, save_joins=False, drops=None,
           snares=None, risers=None, sub_beats=None, look="auto", framing="auto", fx_intensity="balanced",
           cuts=None, interp_enabled=False, features=None, sentence_graph=None, clause_matches=None):
    from . import features as features_mod, finishing as finishing_mod, flow as flow_mod, flow_v2 as flow_v2_mod, paths as paths_mod
    from .flow import search as beam_search

    limits.ensure_headroom()
    work = Path(work or Path(clips[0].path).parent / "work")
    active_features = features_mod.normalize_features(features) if features is not None else None

    # --- Flow V3 hierarchical choreographer + dynamic 8 fps frame-stream hunter ---
    try:
        from . import choreographer as choreo_mod, flow_v3 as flow_v3_mod, judge as judge_mod, shot_schema as shot_schema_mod, velocity as velocity_mod
        v3_ready = bool(shot_schema_mod.is_available())
    except (ImportError, AttributeError, OSError):
        v3_ready = False
    if v3_ready:
        try:
            import zlib as _zlib
            shot_lib = shot_schema_mod.ShotLibraryV3.load()
            cooldown = dict(choreo_mod.load_recent_parent_counts(paths_mod.EDITS if hasattr(paths_mod, "EDITS") else work.parent, last_n=5) or {})
            try:
                _work_cd = choreo_mod.load_recent_parent_counts(work.parent, last_n=5) or {}
                for _k, _v in _work_cd.items():
                    cooldown[_k] = max(int(cooldown.get(_k, 0)), int(_v))
            except Exception:
                pass
            _v3_seed = _zlib.crc32(f"{work.name}:{float(start):.2f}:{float(duration):.2f}".encode("utf-8")) & 0x7FFFFFFF
            plan, v3_meta = flow_v3_mod.build_flow_v3_plan(
                shot_lib, beats, duration, start=start,
                kicks=kicks, downbeats=downbeats, drops=drops,
                snares=snares, risers=risers,
                sentence_graph=sentence_graph, clause_matches=clause_matches,
                style=style, note=note, seed=_v3_seed, recent_cooldown=cooldown, clips=clips,
            )
            # Apply regime-aware C1 velocity curves (never skipped on Flow V3!).
            def _t_of(ev):
                if isinstance(ev, (list, tuple)):
                    return float(ev[0])
                if isinstance(ev, dict):
                    return float(ev.get("t", ev.get("time", 0.0)))
                return float(ev)
            local_beats = sorted(_t_of(b) - float(start) for b in (beats or ()) if float(start) <= _t_of(b) <= float(start) + float(duration))
            local_snares = sorted(_t_of(s) - float(start) for s in (snares or ()) if float(start) <= _t_of(s) <= float(start) + float(duration))
            for item in plan:
                slot_dur = max(0.10, float(item.get("dur") or (item["end"] - item["start"])))
                src_dur = max(0.10, float(item.get("source_dur") or slot_dur))
                target_avg = max(0.42, min(2.80, src_dur / slot_dur))
                regime = str(item.get("regime") or "DROP_FLURRY")
                cadence = float(item.get("unique_cadence", 1.0))
                if regime == "DROP_FLURRY":
                    min_r = 0.34 if cadence >= 0.70 else 0.58
                    curve = velocity_mod.whip_u_curve(
                        slot_dur, target_avg=max(min_r, min(3.2, target_avg)),
                        depth=0.55 if cadence >= 0.70 else 0.32,
                        min_rate=min_r, max_rate=3.40,
                    )
                elif regime == "HERO_RIDEOUT":
                    impacts = list(item.get("intra_impacts") or ())
                    src_in = float(item.get("in") or 0.0)
                    if impacts:
                        src_apex = max(0.05, min(src_dur - 0.05, float(impacts[0]) - src_in))
                    else:
                        src_apex = 0.45 * src_dur
                    abs_mid = float(item["start"]) + 0.45 * slot_dur
                    anchor_pool = local_snares or local_beats
                    tl_candidates = [t - float(item["start"]) for t in anchor_pool if float(item["start"]) + 0.15 < t < float(item["end"]) - 0.15]
                    tl_apex = min(tl_candidates, key=lambda dt_t: abs(dt_t - (abs_mid - float(item["start"])))) if tl_candidates else 0.45 * slot_dur
                    curve = velocity_mod.apex_lock_ramp(
                        slot_dur, src_dur=src_dur, src_apex=src_apex, tl_apex=tl_apex,
                        hold_speed=0.45 if cadence >= 0.70 else 0.62,
                        min_rate=0.40 if cadence >= 0.70 else 0.58, max_rate=3.40,
                    )
                    item["planned_apex"] = round(tl_apex, 4)
                elif regime == "RISER_ACCEL":
                    curve = velocity_mod.riser_accel(slot_dur, target_avg=max(0.58, min(3.1, target_avg)), min_rate=0.55, max_rate=3.30)
                else:
                    # SETUP_TENSION / BREATH_GATE / MOTIF_CALLBACK
                    curve = velocity_mod.dramatic_slowmo_drop(
                        slot_dur, target_avg=max(0.78, min(1.15, target_avg)),
                        min_rate=0.68 if cadence < 0.70 else 0.48, max_rate=2.20,
                    )
                item["speed"] = curve
                item["velocity_curve"] = curve
                item["planned_speed"] = round(float(curve.get("rate", target_avg)), 4)
                # Attach compact 8 fps frame slice for intra-shot FoleyGraph event detection.
                try:
                    s_idx_raw = item.get("shot_idx")
                    if s_idx_raw is None and item.get("candidates"):
                        # Lookup shot by parent + in_t overlap when shot_idx absent
                        s_matches = [
                            s for s in shot_lib.shots
                            if str(s.get("parent_path") or "") == str(item.get("path") or "")
                            and float(s.get("in_t") or 0.0) <= float(item.get("in") or 0.0) + 0.25
                            and float(s.get("out_t") or 0.0) >= float(item.get("in") or 0.0)
                        ]
                        s_rec = s_matches[0] if s_matches else None
                    elif s_idx_raw is not None:
                        s_rec = shot_lib.shots[int(s_idx_raw)]
                    else:
                        s_rec = None
                    if s_rec is not None:
                        f_off = int(s_rec.get("frame_offset") or 0)
                        f_cnt = int(s_rec.get("frame_count") or 0)
                        b_in = float(s_rec.get("in_t") or 0.0)
                        r0 = max(0, int(round((float(item.get("in") or b_in) - b_in) * 8.0)))
                        r1 = min(f_cnt, max(r0 + 1, int(round((float(item.get("out") or b_in) - b_in) * 8.0))))
                        item["shot_frames"] = [
                            tuple(fr) for fr in shot_lib.frames[f_off + r0 : f_off + r1]
                        ]
                except Exception:
                    pass

            velocity_mod.couple_plan_velocity(plan, target=2.6)
            plan, judge_report = judge_mod.verify_join_strips(
                ffmpeg, clips, plan, work, max_joins=6, use_model=bool(use_model and api_key()),
            )
            phrases = segment_phrases(beats, start, duration, kicks, downbeats, drops, risers=risers, snares=snares, cuts=cuts)
            climax = _detect_climax(phrases, beats, start, duration, drops=drops)
            resolved_look = finishing_mod.resolve_look(look, style=style)
            resolved_framing = "full" if (not framing or framing == "auto") else framing
            work.mkdir(parents=True, exist_ok=True)
            (work / "cuts.json").write_text(json.dumps({
                "planner": "flow_v3",
                "style": style,
                "look": resolved_look,
                "framing": resolved_framing,
                "fx_intensity": fx_intensity,
                "features": active_features,
                "phrases": phrases,
                "blueprint": v3_meta.get("blueprint", []),
                "v3_meta": v3_meta,
                "judge_report": judge_report,
                "cuts": [{k: v for k, v in p.items() if k != "shot_frames"} for p in plan],
            }, indent=2), encoding="utf-8")
            return plan, {
                "source": "flow_v3", "error": "", "raw": "", "usage": {},
                "excerpts": v3_meta.get("pool_size", 0),
                "pairs": [], "joins": v3_meta.get("joins", []), "arc": [], "flow": [],
                "phrases": phrases, "climax": climax, "brief": None,
                "treatment": {"look": resolved_look, "framing": resolved_framing},
                "set_pieces": [],
                "adjustment_look": resolved_look,
                "framing": resolved_framing,
                "fx_intensity": fx_intensity,
                "aesthetic_scorecard": None,
                "style": style, "look": resolved_look,
                "embeddings": v3_meta.get("pool_size", 0),
                "stories": [],
                "tracks": [],
                "planner": "flow_v3",
                "features": active_features,
                "blueprint": v3_meta.get("blueprint", []),
                "v3_meta": v3_meta,
                "judge_report": judge_report,
                "cuts": plan,
            }
        except (ValueError, OSError, json.JSONDecodeError, KeyError, ImportError):
            # Clean fallback to flow_v2 / legacy beam search if shots_v3 cannot load or has no match.
            pass

    subclips_idx = paths_mod.LIBRARY / "subclips_index.json"
    if (active_features and active_features.get("flow_engine_v2")
            and subclips_idx.is_file() and not note):
        try:
            from . import reference_profile as ref_prof_mod
            ref_defaults = ref_prof_mod.recommended_director_defaults()
            plan, v2_meta = flow_v2_mod.build_flow_v2_plan(
                clips, beats, duration, start,
                subclips_index_path=subclips_idx,
                feedback_path=paths_mod.LIBRARY / "user_feedback.json",
                drops=drops, kicks=kicks, downbeats=downbeats,
                snares=snares, risers=risers,
                bridged_transitions=bool(active_features.get("bridged_transitions", True)),
                motion_compositor=bool(active_features.get("motion_compositor", True)),
                style=style,
                target_shot_s=max(0.95, float(ref_defaults.get("target_shot_s") or 1.15)),
                hero_breathing_shots=bool(active_features.get("hero_breathing_shots", True)),
                sentence_graph=(sentence_graph if active_features.get("lyric_beat_mapping", True) else None),
                clause_matches=clause_matches,
            )
            phrases = segment_phrases(beats, start, duration, kicks, downbeats, drops, risers=risers, snares=snares, cuts=cuts)
            climax = _detect_climax(phrases, beats, start, duration, drops=drops)
            resolved_look = finishing_mod.resolve_look(look, style=style)
            resolved_framing = "full" if (not framing or framing == "auto") else framing
            work.mkdir(parents=True, exist_ok=True)
            (work / "cuts.json").write_text(json.dumps({
                "planner": "flow_v2.2",
                "style": style,
                "look": resolved_look,
                "framing": resolved_framing,
                "fx_intensity": fx_intensity,
                "features": active_features,
                "meta": v2_meta,
                "cuts": plan,
            }, indent=2), encoding="utf-8")
            return plan, {
                "source": "flow_v2.2", "error": "", "raw": "", "usage": {},
                "excerpts": v2_meta.get("pool_size", 0),
                "pairs": [], "joins": v2_meta.get("joins", []), "arc": [], "flow": [],
                "phrases": phrases, "climax": climax, "brief": None,
                "treatment": {"look": resolved_look, "framing": resolved_framing},
                "set_pieces": [],
                "adjustment_look": resolved_look,
                "framing": resolved_framing,
                "fx_intensity": fx_intensity,
                "aesthetic_scorecard": None,
                "style": style, "look": resolved_look,
                "embeddings": v2_meta.get("pool_size", 0),
                "stories": [],
                "tracks": [],
                "planner": "flow_v2.2",
                "features": active_features,
                "flow_v2_meta": v2_meta,
                "cuts": plan,
            }
        except (ValueError, OSError, json.JSONDecodeError, KeyError):
            # Clean fallback to legacy clip-level beam search if pool doesn't overlap
            pass

    clips = _limit_clip_pool(clips, duration)
    probe = work / "_probe.rgb"
    cards = []
    preloaded = {}
    for index, clip in enumerate(clips, 1):
        card, samples = scan_card(ffmpeg, clip)
        cards.append(card)
        if samples:
            preloaded[index] = samples
    tracks = catalog(ffmpeg, clips, probe, preloaded=preloaded)
    preloaded.clear()
    for track, card in zip(tracks, cards):
        track["card"] = card
    cards.clear()
    attach_embeddings(clips, tracks, load_vectors=(flow_mod.USE_CLIP is not False))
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
    phrases = segment_phrases(beats, start, duration, kicks, downbeats, drops, risers=risers, snares=snares,
                              cuts=cuts)
    climax = _detect_climax(phrases, beats, start, duration, drops=drops)
    audio_info = {
        "start": start,
        "drops": list(drops or []),
        "snares": list(snares or []),
        "risers": list(risers or []),
        "sub_beats": list(sub_beats or []),
    }
    brief = None
    remote_treatment = None
    if note:
        local = local_brief(note, tracks, phrases, climax)
        brief = local
        plan_brief_fn = getattr(grok_mod, "plan_brief", None)
        if use_model and api_key() and plan_brief_fn is not None:
            try:
                remote, b_usage, _b_raw = plan_brief_fn(note, tracks, phrases, climax, style=style)
                remote_treatment = remote.get("treatment") if isinstance(remote, dict) else None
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
        # One pinpoint_apex pass for the climax anchor moment when available.
        pinpoint_fn = getattr(watch_mod, "pinpoint_apex", None)
        if use_model and api_key() and ffmpeg and pinpoint_fn is not None and find_fn is not None and brief:
            valid_moments = _valid_moment_index(tracks)
            anchor_key = None
            for act in brief.get("acts") or ():
                for mk in act.get("must_include") or ():
                    if mk in valid_moments:
                        anchor_key = mk
                        break
                if anchor_key:
                    break
            if anchor_key:
                a_track, a_moment = valid_moments[anchor_key]
                if not a_moment.get("apex_refined"):
                    try:
                        cid_idx = int(a_track["clip"]) - 1
                        if 0 <= cid_idx < len(clips):
                            pinpoint_fn(ffmpeg, clips[cid_idx], a_moment, work / "watch", find_fn)
                            a_moment["apex_refined"] = True
                    except (ValueError, TypeError, OSError, KeyError) as exc:
                        error = error or str(exc)
    local_tr = local_treatment(
        note, tracks, phrases, climax, style=style, brief=brief,
        audio_info=audio_info, look_override=look, framing_override=framing,
    )
    treatment = _merge_treatment(
        remote_treatment, local_tr, tracks, phrases, climax, duration,
        look_override=look, framing_override=framing,
    )
    sequences = beam_search(
        tracks, beats, duration, start, kicks, downbeats, note,
        drops=drops, brief=brief, snares=snares, risers=risers, sub_beats=sub_beats, cuts=cuts,
        interp_enabled=interp_enabled,
    )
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
    plan = settle(
        plan, tracks, beats, start, duration, kicks, downbeats, style, note,
        drops=drops, brief=brief, snares=snares, risers=risers, treatment=treatment, cuts=cuts,
        interp_enabled=interp_enabled,
    )
    marks = phrase_marks(beats, start, duration, kicks, downbeats, drops, snares=snares, risers=risers)
    plan, score_before, score_after = polish_plan(
        plan, tracks, marks, phrases, brief=brief, treatment=treatment, climax=climax, max_iters=2,
    )
    # P0: Quantize all cut boundaries onto exact integer output frames (24fps grid) so
    # transition overlap math can never drift cut timing by > 0.5 frame (~21ms).
    fps_grid = 24.0
    total_f = max(len(plan), round(duration * fps_grid))
    prev_f = 0
    for idx_s, shot in enumerate(plan):
        shot["start_frame"] = prev_f
        shot["start"] = prev_f / fps_grid
        shot["anchor_t"] = shot["start"]
        if idx_s == len(plan) - 1:
            end_f = total_f
        else:
            raw_end_f = round(float(shot["end"]) * fps_grid)
            min_end_f = prev_f + 1
            max_end_f = total_f - (len(plan) - 1 - idx_s)
            end_f = max(min_end_f, min(max_end_f, raw_end_f))
        shot["end_frame"] = end_f
        shot["end"] = end_f / fps_grid
        prev_f = end_f
    mattes = compositor_mod.load_matte_index(work)
    lyric_pack = None
    if mattes:
        from .lyrics import load_lyrics_from_work
        lyric_pack = load_lyrics_from_work(work)
        compositor_mod.apply_signature_set_pieces(plan, mattes, lyrics=lyric_pack, beats=beats)
    try:
        from . import judge as judge_mod
        join_audit = judge_mod.run_pre_render_join_audit(
            ffmpeg, clips, plan, work, enabled=bool(use_model),
        )
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        join_audit = {"skipped": True, "reason": "audit_error", "joins": []}
    resolved_look = treatment.get("look") or STYLE_LOOK.get(style, "ember")
    resolved_framing = treatment.get("framing") or "dynamic"
    record = cut_record(
        plan, "beam", source, phrases=phrases, brief=brief, climax=climax,
        treatment=treatment, score_before=score_before, score_after=score_after,
        look=resolved_look, framing=resolved_framing, fx_intensity=fx_intensity,
    )
    record.update({"style": style, "note": note, "start": start, "duration": duration, "error": error})
    if join_audit:
        record["join_audit"] = {
            "skipped": bool(join_audit.get("skipped")),
            "reason": join_audit.get("reason") or "",
            "sheet": join_audit.get("sheet") or "",
        }
    work.mkdir(parents=True, exist_ok=True)
    (work / "cuts.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    joins = review_joins(ffmpeg, clips, plan, work / "joins", tracks) if save_joins else []
    brief_summary = _summarize_brief(brief, climax=climax)
    return plan, {
        "source": source, "error": error, "raw": raw[:4000], "usage": usage,
        "excerpts": sum(len(track["samples"]) for track in tracks),
        "pairs": [], "joins": joins, "arc": [], "flow": [], "phrases": phrases,
        "climax": climax, "brief": brief_summary,
        "treatment": treatment,
        "set_pieces": _executed_set_pieces(plan, phrases=phrases, climax=climax),
        "adjustment_look": resolved_look,
        "framing": resolved_framing,
        "fx_intensity": fx_intensity,
        "aesthetic_scorecard": {"before": score_before, "after": score_after},
        "style": style, "look": resolved_look,
        "embeddings": sum(1 for track in tracks if track.get("vectors")),
        "stories": [{k: item.get(k) for k in ("clip", "about", "cast", "moments", "source")}
                    for item in stories],
        "tracks": tracks, "planner": "beam", "cuts": record["cuts"],
    }
