"""Look through each clip and cache a timed story of what happens on screen."""
import json
import math
import re
import subprocess
from pathlib import Path

from .library import DEFAULT, load, lookup, save
from .media import ffmpeg_run

STORY = 3

VALID_ROLES = {"establishing", "setup", "build", "climax", "payoff", "breather"}
MOTIF_VOCAB = (
    "eyes_closeup",
    "mouth_open",
    "hands_gesture",
    "blade_arc",
    "flame_fire",
    "chains_ribbons",
    "silhouette_moon",
    "grin_smile",
    "hair_whip",
    "hud_screen",
    "explosion_cloud",
    "falling_drop",
    "energy_beam",
    "portrait_face",
    "kiss_contact",
)
CAMERA_AXES = (
    "zoom_in",
    "zoom_out",
    "pan_left",
    "pan_right",
    "tilt_up",
    "tilt_down",
    "spin",
    "static",
)
PORTAL_HINTS = (
    "dark_cavity",
    "bright_blast",
    "foreground_wipe",
    "double_exposure_friendly",
    "none",
)
VALID_CAMERA_AXES = set(CAMERA_AXES)
VALID_PORTAL_HINTS = set(PORTAL_HINTS)
_TAG_CLEAN = re.compile(r"[^a-z0-9]+")


def _clamp(value, low, high):
    return max(low, min(high, value))


def _norm_tag(tag):
    text = _TAG_CLEAN.sub("_", str(tag or "").strip().lower()).strip("_")
    return text[:40]


def _norm_tags(raw_tags):
    if isinstance(raw_tags, str):
        items = re.split(r"[,;/]+", raw_tags)
    elif isinstance(raw_tags, (list, tuple, set)):
        items = raw_tags
    else:
        items = []
    seen = set()
    out = []
    for item in items:
        clean = _norm_tag(item)
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def _norm_role(role, default="build"):
    text = _norm_tag(role)
    return text if text in VALID_ROLES else default


def _norm_mood(mood, default="neutral"):
    text = _norm_tag(mood)
    return text or default


def _norm_motifs(raw_motifs, limit=6):
    return _norm_tags(raw_motifs)[:limit]


def _norm_camera_axis(value, default="static"):
    text = _norm_tag(value)
    return text if text in VALID_CAMERA_AXES else default


def _norm_portal_hint(value, default="none"):
    text = _norm_tag(value)
    return text if text in VALID_PORTAL_HINTS else default


def _norm_apex_t(raw_apex, t, end, fill_missing=False):
    lo = float(t)
    hi = max(lo, float(end))
    if raw_apex is not None:
        try:
            val = float(raw_apex)
            if math.isfinite(val):
                return round(_clamp(val, lo, hi), 2)
        except (TypeError, ValueError):
            pass
    if fill_missing:
        return round((lo + hi) * 0.5, 2)
    return None


def _norm_portal_kind(raw_kind):
    text = _norm_tag(raw_kind)
    if not text:
        return "none"
    if text in VALID_PORTAL_HINTS:
        return text
    if any(tok in text for tok in ("dark", "cavity", "mouth", "shadow", "void")):
        return "dark_cavity"
    if any(tok in text for tok in ("bright", "blast", "flash", "white", "bloom", "beam")):
        return "bright_blast"
    if any(tok in text for tok in ("wipe", "foreground", "silhouette", "occluder")):
        return "foreground_wipe"
    if any(tok in text for tok in ("double", "exposure", "soft", "negative")):
        return "double_exposure_friendly"
    return "none"


def _infer_camera_axis(window):
    zooms, rolls, dxs, dys = [], [], [], []
    for item in window or []:
        cam = item.get("camera")
        if not isinstance(cam, dict):
            continue
        z = cam.get("zoom")
        if isinstance(z, (int, float)) and not isinstance(z, bool) and math.isfinite(z):
            zooms.append(float(z))
        r = cam.get("roll")
        if isinstance(r, (int, float)) and not isinstance(r, bool) and math.isfinite(r):
            rolls.append(float(r))
        dx = cam.get("dx")
        if isinstance(dx, (int, float)) and not isinstance(dx, bool) and math.isfinite(dx):
            dxs.append(float(dx))
        dy = cam.get("dy")
        if isinstance(dy, (int, float)) and not isinstance(dy, bool) and math.isfinite(dy):
            dys.append(float(dy))
    if not (zooms or rolls or dxs or dys):
        return "static"
    mean_z = sum(zooms) / len(zooms) if zooms else 0.0
    mean_r = sum(rolls) / len(rolls) if rolls else 0.0
    mean_dx = sum(dxs) / len(dxs) if dxs else 0.0
    mean_dy = sum(dys) / len(dys) if dys else 0.0
    candidates = [
        (abs(mean_z) / 0.02, "zoom_in" if mean_z > 0 else "zoom_out"),
        (abs(mean_r) / 0.02, "spin"),
        (abs(mean_dx) / 1.5, "pan_right" if mean_dx > 0 else "pan_left"),
        (abs(mean_dy) / 1.5, "tilt_down" if mean_dy > 0 else "tilt_up"),
    ]
    strength, axis = max(candidates, key=lambda pair: pair[0])
    return axis if strength >= 1.0 else "static"


def _infer_portal_hint(track, start, end):
    portals = ((track or {}).get("card") or {}).get("portals") or []
    if not isinstance(portals, (list, tuple)):
        return "none"
    best_hint = "none"
    best_score = -1.0
    for p in portals:
        if not isinstance(p, dict):
            continue
        hint = _norm_portal_kind(p.get("hint") or p.get("kind") or p.get("type") or p.get("portal"))
        if hint == "none":
            continue
        pt = p.get("t", p.get("start"))
        pend = p.get("end", pt)
        if pt is not None:
            try:
                pt_f = float(pt)
                pend_f = float(pend if pend is not None else pt_f)
            except (TypeError, ValueError):
                continue
            if pend_f < start - 0.15 or pt_f > end + 0.15:
                continue
        try:
            score = float(p.get("score", p.get("strength", p.get("confidence", 0.5))) or 0.5)
        except (TypeError, ValueError):
            score = 0.5
        if score > best_score:
            best_score = score
            best_hint = hint
    return best_hint


def _verified_portal_score(track, start, end, hint, min_score=0.65):
    """Return the best overlapping portal score for `hint` when it clears min_score."""
    portals = ((track or {}).get("card") or {}).get("portals") or []
    if not isinstance(portals, (list, tuple)):
        return 0.0
    want = _norm_portal_kind(hint)
    best = 0.0
    for p in portals:
        if not isinstance(p, dict):
            continue
        kind = _norm_portal_kind(p.get("hint") or p.get("kind") or p.get("type") or p.get("portal"))
        if kind != want:
            continue
        pt = p.get("t", p.get("start"))
        pend = p.get("end", pt)
        if pt is not None:
            try:
                pt_f = float(pt)
                pend_f = float(pend if pend is not None else pt_f)
            except (TypeError, ValueError):
                continue
            if pend_f < start - 0.15 or pt_f > end + 0.15:
                continue
        try:
            score = float(p.get("score", p.get("strength", p.get("confidence", 0.5))) or 0.5)
        except (TypeError, ValueError):
            score = 0.5
        if score > best:
            best = score
    return best if best >= float(min_score) else 0.0


def _window_glow_and_diag_eoh(window):
    """Return (peak glow area, peak diagonal EOH mass) across a local window."""
    glow_peak = 0.0
    diag_peak = 0.0
    for item in window or []:
        look = item.get("look") or {}
        try:
            glow_peak = max(glow_peak, float(look.get("br_area") or look.get("br_all") or 0.0))
        except (TypeError, ValueError):
            pass
        eoh = look.get("eoh")
        if isinstance(eoh, (list, tuple)) and len(eoh) >= 8:
            try:
                # Bins 1/2 and 5/6 sit on the 45° / 135° diagonals of an 8-bin [0, pi) hist.
                diag = float(eoh[1]) + float(eoh[2]) + float(eoh[5]) + float(eoh[6])
            except (TypeError, ValueError):
                diag = 0.0
            diag_peak = max(diag_peak, diag)
    return glow_peak, diag_peak


def _infer_local_motifs(window, tags, mag, contrast, y_max, portal_hint,
                        track=None, start=0.0, end=0.0):
    """Emit only high-confidence structural motifs from verified local cues.

    Weak close-up / slash heuristics stay out of `motifs` so they cannot flood
    match-cut scoring. Vision remains the source of portrait_face / blade_arc.
    """
    motifs = []
    glow_peak, diag_peak = _window_glow_and_diag_eoh(window)
    verified_dark = _verified_portal_score(track, start, end, "dark_cavity")
    verified_blast = _verified_portal_score(track, start, end, "bright_blast")
    # energy_beam only when a real glow blob and a directional diagonal edge peak agree.
    if glow_peak >= 0.018 and diag_peak >= 0.42 and (mag >= 12.0 or y_max >= 170.0):
        motifs.append("energy_beam")
    if verified_dark > 0.0:
        motifs.append("mouth_open")
    if verified_blast > 0.0 and "energy_beam" not in motifs:
        motifs.append("explosion_cloud")
    return _norm_motifs(motifs)


def _infer_local_motif_hints(window, tags, mag, contrast, portal_hint):
    """Weak local heuristic hints. Never used as match-cut verification."""
    hints = []
    tagset = set(tags or [])
    if "close_up" in tagset and contrast >= 48.0 and mag < 10.0:
        hints.append("portrait_face")
    if mag >= 28.0 and contrast >= 52.0 and portal_hint not in {"dark_cavity", "bright_blast"}:
        hints.append("blade_arc")
    return _norm_motifs(hints)


def _grid_dims(count):
    if count <= 0:
        return (1, 1)
    if count <= 4:
        return (1, count)
    cols = 4
    rows = int(math.ceil(count / cols))
    return (rows, cols)


def _tile_label(pos_in_chunk, cols):
    row = pos_in_chunk // cols + 1
    col = pos_in_chunk % cols + 1
    return f"R{row}C{col}"


def _handles_helpers():
    """Lazy import of handles helpers so watch.py works independently of sibling edits."""
    try:
        from . import handles as _handles
    except Exception:
        return None, None, None, None
    return (
        getattr(_handles, "visual_shot_cuts", None),
        getattr(_handles, "expressive_salience", None),
        getattr(_handles, "frame_salience", None),
        getattr(_handles, "shot_cuts", None),
    )


def _fallback_cuts(samples, seconds):
    cuts = [0.0]
    if len(samples) < 2:
        return [0.0, round(float(seconds), 2)]
    for prev, item in zip(samples, samples[1:]):
        prev_look = prev.get("look") or {}
        cur_look = item.get("look") or {}
        move = item.get("move") or {}
        mag = float(move.get("mag") or 0)
        y_jump = abs(float(cur_look.get("y") or 0) - float(prev_look.get("y") or 0))
        c_jump = abs(float(cur_look.get("contrast") or 0) - float(prev_look.get("contrast") or 0))
        rgb_jump = (
            abs(float(cur_look.get("r") or 0) - float(prev_look.get("r") or 0))
            + abs(float(cur_look.get("g") or 0) - float(prev_look.get("g") or 0))
            + abs(float(cur_look.get("b") or 0) - float(prev_look.get("b") or 0))
        )
        t = float(item.get("t") or 0)
        if t - cuts[-1] >= 0.45 and (mag >= 18 or y_jump >= 24 or c_jump >= 18 or rgb_jump >= 48):
            cuts.append(round(t, 2))
    end = round(float(seconds), 2)
    if end > cuts[-1]:
        cuts.append(end)
    elif len(cuts) == 1:
        cuts.append(round(max(end, 0.2), 2))
    return cuts


def _fallback_expressive(samples):
    out = []
    for item in samples:
        look = item.get("look") or {}
        move = item.get("move") or {}
        blob = float(look.get("blob") or 0)
        fg_fill = float(look.get("fg_fill") or 0)
        contrast = float(look.get("contrast") or 0)
        mag = float(move.get("mag") or 0)
        hold = bool(item.get("hold"))
        if contrast < 10:
            score = 0.05
        else:
            subject = _clamp(max(blob * 1.8, fg_fill * 2.2), 0.0, 1.0)
            detail = _clamp((contrast - 10.0) / 40.0, 0.0, 1.0)
            motion = _clamp(1.0 - abs(mag - 10.0) / 28.0, 0.0, 1.0) if mag > 0 else 0.35
            score = 0.45 * subject + 0.35 * detail + 0.20 * motion
            if hold:
                score *= 0.8
        out.append({"t": float(item.get("t") or 0), "score": round(_clamp(score, 0.0, 1.0), 4)})
    return out


def _score_list(raw_scores, n):
    """Extract float scores [0..1] from either dicts or floats."""
    vals = []
    for i in range(n):
        if i >= len(raw_scores or []):
            vals.append(0.0)
            continue
        item = raw_scores[i]
        if isinstance(item, dict):
            vals.append(float(item.get("score", item.get("expressive", item.get("kinetic", 0.0))) or 0.0))
        else:
            try:
                vals.append(float(item or 0.0))
            except (TypeError, ValueError):
                vals.append(0.0)
    return vals


def _kinetic_list(raw_scores, samples):
    vals = []
    for i, item in enumerate(samples):
        if i < len(raw_scores or []):
            entry = raw_scores[i]
            if isinstance(entry, dict):
                vals.append(float(entry.get("score", entry.get("kinetic", 0.0)) or 0.0))
                continue
        mag = float((item.get("move") or {}).get("mag") or 0)
        vals.append(_clamp(mag / 40.0, 0.0, 1.0))
    return vals


def _salience_flags(raw_scores, n):
    jitters = [False] * n
    travels = [0.0] * n
    for i in range(min(n, len(raw_scores or []))):
        entry = raw_scores[i]
        if isinstance(entry, dict):
            jitters[i] = bool(entry.get("in_place_jitter", False))
            travels[i] = float(entry.get("coherent_travel") or 0.0)
    return jitters, travels


def times_for(seconds):
    if seconds <= 1.2:
        count = 3
    elif seconds <= 4:
        count = 5
    elif seconds <= 10:
        count = 6
    else:
        count = 8
    return [round(min(seconds - 0.05, max(0.04, seconds * (i + 0.5) / count)), 2) for i in range(count)]


def _format_frame_descriptors(raw_entries):
    """Assign 1-based idx and per-16-frame-chunk grid tile labels."""
    out = []
    total = len(raw_entries)
    for pos, entry in enumerate(raw_entries):
        chunk_start = (pos // 16) * 16
        chunk_len = min(16, total - chunk_start)
        _rows, cols = _grid_dims(chunk_len)
        out.append({
            "idx": pos + 1,
            "tile": _tile_label(pos - chunk_start, cols),
            "t": round(float(entry["t"]), 2),
            "shot_start": round(float(entry["shot_start"]), 2),
            "shot_end": round(float(entry["shot_end"]), 2),
        })
    return out


def moment_stamps(track, max_frames=48):
    """Select shot-representative timestamps across both action and calm/expressive scenes.

    Caps at <= 16 frames (1 sheet) for <= 35s, <= 32 frames (2 sheets) for <= 55s,
    and <= 48 frames (3 sheets) for > 55s clips.
    Returns descriptors with 1-based idx, per-sheet tile label ('R1C1'..), t, shot_start, shot_end.
    """
    seconds = float((track or {}).get("seconds") or 0.0)
    if seconds <= 0:
        return []
    tier_cap = 16 if seconds <= 35.0 else (32 if seconds <= 55.0 else 48)
    cap = max(1, min(int(max_frames), tier_cap))
    samples = (track or {}).get("samples") or []
    safe_hi = max(0.04, seconds - 0.05)

    if not samples:
        count = min(cap, 4 if seconds <= 3 else 8 if seconds <= 12 else 12 if seconds <= 25 else cap)
        raw = []
        for i in range(count):
            s = seconds * i / count
            e = seconds * (i + 1) / count
            t = _clamp(seconds * (i + 0.5) / count, 0.04, safe_hi)
            raw.append({"t": t, "shot_start": s, "shot_end": e, "score": 0.5})
        return _format_frame_descriptors(raw)

    vcuts_fn, expr_fn, sal_fn, scuts_fn = _handles_helpers()
    if vcuts_fn:
        cuts = vcuts_fn(samples, seconds)
    elif scuts_fn:
        cuts = scuts_fn(samples, seconds)
    else:
        cuts = _fallback_cuts(samples, seconds)

    cuts = sorted(set([0.0] + [round(_clamp(float(c), 0.0, seconds), 2) for c in cuts] + [round(seconds, 2)]))
    if len(cuts) < 2:
        cuts = [0.0, round(seconds, 2)]

    expr_raw = expr_fn(samples) if expr_fn else _fallback_expressive(samples)
    expr_scores = _score_list(expr_raw, len(samples))
    sal_raw = sal_fn(samples) if sal_fn else []
    kin_scores = _kinetic_list(sal_raw, samples)

    def _is_dead(idx):
        item = samples[idx]
        contrast = float((item.get("look") or {}).get("contrast") or 0)
        return contrast < 8.0 and float((item.get("move") or {}).get("mag") or 0) < 1.0

    def _best_in(indices, allow_dead=False, mode="max"):
        pool = [i for i in indices if allow_dead or not _is_dead(i)]
        if not pool:
            return None
        if mode == "kin":
            return max(pool, key=lambda i: (kin_scores[i], expr_scores[i]))
        if mode == "expr":
            return max(pool, key=lambda i: (expr_scores[i] - (0.08 if samples[i].get("hold") else 0.0), kin_scores[i]))
        return max(pool, key=lambda i: (
            max(kin_scores[i], expr_scores[i]),
            expr_scores[i] - (0.08 if samples[i].get("hold") else 0.0),
        ))

    candidates = []
    for shot_start, shot_end in zip(cuts, cuts[1:]):
        if shot_end - shot_start < 0.08:
            continue
        idxs = [i for i, item in enumerate(samples) if shot_start <= float(item.get("t") or 0) < shot_end]
        if not idxs:
            # Sample right near shot midpoint when no sample falls strictly inside.
            mid = _clamp((shot_start + shot_end) * 0.5, 0.04, safe_hi)
            candidates.append({
                "t": mid, "shot_start": shot_start, "shot_end": shot_end,
                "score": 0.25, "kin": 0.25, "expr": 0.25, "shot": True,
            })
            continue
        best = _best_in(idxs, allow_dead=False)
        if best is None:
            continue
        best_t = _clamp(float(samples[best].get("t") or shot_start), 0.04, safe_hi)
        best_score = max(kin_scores[best], expr_scores[best])
        candidates.append({
            "t": best_t, "shot_start": shot_start, "shot_end": shot_end,
            "score": best_score, "kin": kin_scores[best], "expr": expr_scores[best], "shot": True,
        })

        # Surface distinct expressive peak if separated from action peak on medium/long shots.
        span = shot_end - shot_start
        if span >= 3.2:
            alt = _best_in(idxs, allow_dead=False, mode="expr" if kin_scores[best] >= expr_scores[best] else "kin")
            if alt is not None:
                alt_t = _clamp(float(samples[alt].get("t") or shot_start), 0.04, safe_hi)
                if abs(alt_t - best_t) >= 0.9:
                    candidates.append({
                        "t": alt_t, "shot_start": shot_start, "shot_end": shot_end,
                        "score": max(kin_scores[alt], expr_scores[alt]) * 0.96,
                        "kin": kin_scores[alt], "expr": expr_scores[alt], "shot": False,
                    })

        # For continuous shots > 5.0s, add interior beat frames every ~3.0s so mid-shot shifts show up.
        if span > 5.0:
            n_beats = max(2, int(round(span / 3.0)))
            step = span / n_beats
            for b in range(n_beats):
                ws = shot_start + b * step
                we = shot_start + (b + 1) * step
                sub_idxs = [i for i in idxs if ws <= float(samples[i].get("t") or 0) < we]
                sub_best = _best_in(sub_idxs, allow_dead=False, mode="kin" if b % 2 == 0 else "expr")
                if sub_best is None:
                    continue
                sub_t = _clamp(float(samples[sub_best].get("t") or ws), 0.04, safe_hi)
                if abs(sub_t - best_t) < 0.9:
                    continue
                candidates.append({
                    "t": sub_t,
                    "shot_start": shot_start,
                    "shot_end": shot_end,
                    "score": max(kin_scores[sub_best], expr_scores[sub_best]) * 0.95,
                    "kin": kin_scores[sub_best],
                    "expr": expr_scores[sub_best],
                    "shot": False,
                })

    if not candidates:
        best = _best_in(list(range(len(samples))), allow_dead=True)
        mid = _clamp(float(samples[best].get("t") or seconds * 0.5), 0.04, safe_hi) if best is not None else seconds * 0.5
        candidates = [{"t": mid, "shot_start": 0.0, "shot_end": seconds, "score": 0.2, "kin": 0.2, "expr": 0.2, "shot": True}]

    # Deduplicate near-identical timestamps while keeping the higher-scoring entry.
    candidates.sort(key=lambda item: item["t"])
    deduped = []
    for item in candidates:
        if deduped and item["t"] - deduped[-1]["t"] < 0.20:
            if item["score"] > deduped[-1]["score"]:
                deduped[-1] = item
        else:
            deduped.append(item)

    if len(deduped) > cap:
        # Preserve timeline coverage: time-bucket across [0..seconds], alternating action & expressive peaks.
        chosen = []
        used_t = set()
        bucket_w = seconds / cap
        for b in range(cap):
            lo_t = b * bucket_w
            hi_t = (b + 1) * bucket_w
            bucket = [x for x in deduped if lo_t <= x["t"] < hi_t and x["t"] not in used_t]
            if not bucket:
                continue
            if seconds > 35.0:
                if b % 2 == 0:
                    best = max(bucket, key=lambda x: (x.get("kin", x["score"]), x["score"], 1 if x.get("shot") else 0))
                else:
                    best = max(bucket, key=lambda x: (x.get("expr", x["score"]), x["score"], 1 if x.get("shot") else 0))
            else:
                best = max(bucket, key=lambda x: (x["score"], 1 if x.get("shot") else 0))
            chosen.append(best)
            used_t.add(best["t"])
        if len(chosen) < cap:
            rest = sorted((x for x in deduped if x["t"] not in used_t), key=lambda x: -x["score"])
            for x in rest:
                if len(chosen) >= cap:
                    break
                chosen.append(x)
                used_t.add(x["t"])
        deduped = sorted(chosen, key=lambda x: x["t"])

    return _format_frame_descriptors(deduped)


def _infer_local_mood_tags(window, mag, contrast, blob, fg_fill, is_jitter=False, is_dynamic_cam=False):
    tags = []
    if is_jitter:
        tags.append("screaming_reaction")
    if is_dynamic_cam:
        tags.append("dynamic_camera")
    if blob >= 0.28 or fg_fill >= 0.30:
        tags.append("close_up")
    if mag >= 18 and not is_jitter:
        tags.append("fast_action")
    elif mag < 4:
        tags.append("still")
    if contrast >= 42:
        tags.append("high_contrast")
    if (mag >= 20 or is_dynamic_cam) and contrast >= 36:
        mood = "dramatic"
    elif mag >= 14 or is_dynamic_cam:
        mood = "energetic"
    elif blob >= 0.28 or fg_fill >= 0.30:
        mood = "intimate"
    else:
        mood = "calm"
    if not tags:
        tags.append("portrait" if mood == "intimate" else "scene")
    return mood, tags


def _subdivide_long_shots(cuts, samples, kin_scores, expr_scores, max_span=5.5):
    """Split long uninterrupted shots at salience valleys so no moment exceeds max_span."""
    times = [float(item.get("t") or 0.0) for item in samples]
    out_windows = []
    for start, end in zip(cuts, cuts[1:]):
        span = end - start
        if span <= max_span + 0.5:
            out_windows.append((start, end))
            continue
        parts = max(2, int(math.ceil(span / max_span)))
        splits = [start]
        for p in range(1, parts):
            ideal = start + span * (p / parts)
            lo_t = max(splits[-1] + 1.2, ideal - 0.6)
            hi_t = min(end - 1.2, ideal + 0.6)
            if lo_t <= hi_t:
                cands = [i for i, t in enumerate(times) if lo_t <= t <= hi_t]
                if cands:
                    valley_i = min(cands, key=lambda k: max(kin_scores[k], expr_scores[k]))
                    splits.append(round(times[valley_i], 2))
                    continue
            if splits[-1] + 1.2 <= end - 1.2:
                splits.append(round(ideal, 2))
        splits.append(end)
        for a, b in zip(splits, splits[1:]):
            if b - a >= 0.2:
                out_windows.append((a, b))
    return out_windows


def local_moments(track):
    samples = track.get("samples") or []
    seconds = float(track.get("seconds") or 0.0)
    if not samples:
        portal_hint = _infer_portal_hint(track, 0.0, seconds)
        motifs = _infer_local_motifs([], ["scene"], 0.0, 0.0, 0.0, portal_hint,
                                     track=track, start=0.0, end=seconds)
        return [{
            "id": "m1",
            "t": 0.0,
            "end": round(seconds, 2),
            "apex_t": round(seconds * 0.5, 2),
            "action": "single shot",
            "mood": "calm",
            "tags": ["scene"],
            "motifs": motifs,
            "local_motifs": [],
            "camera_axis": "static",
            "portal_hint": portal_hint,
            "role": "setup",
            "importance": 0.3,
            "intensity": 0.3,
        }]
    vcuts_fn, expr_fn, sal_fn, _scuts_fn = _handles_helpers()
    cuts = vcuts_fn(samples, seconds) if vcuts_fn else _fallback_cuts(samples, seconds)
    cuts = sorted(set([0.0] + [round(_clamp(float(c), 0.0, seconds), 2) for c in cuts] + [round(seconds, 2)]))
    if len(cuts) < 2:
        cuts = [0.0, round(seconds, 2)]

    expr_raw = expr_fn(samples) if expr_fn else _fallback_expressive(samples)
    expr_scores = _score_list(expr_raw, len(samples))
    sal_raw = sal_fn(samples) if sal_fn else []
    kin_scores = _kinetic_list(sal_raw, samples)
    jitters, travels = _salience_flags(sal_raw, len(samples))

    max_span = 5.5 if seconds > 25.0 else 6.5
    windows = _subdivide_long_shots(cuts, samples, kin_scores, expr_scores, max_span=max_span)

    scored_windows = []
    for start, end in windows:
        win_pairs = [(i, item) for i, item in enumerate(samples) if start <= float(item.get("t") or 0) < end]
        if not win_pairs:
            win_pairs = list(enumerate(samples))
        idxs = [i for i, _ in win_pairs]
        kin_mean = sum(kin_scores[i] for i in idxs) / len(idxs)
        kin_peak = max(kin_scores[i] for i in idxs)
        expr_mean = sum(expr_scores[i] for i in idxs) / len(idxs)
        expr_peak = max(expr_scores[i] for i in idxs)
        action_score = 0.55 * kin_mean + 0.45 * kin_peak
        expr_score = 0.55 * expr_mean + 0.45 * expr_peak
        sal_score = max(action_score, expr_score, kin_peak, expr_peak)
        scored_windows.append((start, end, win_pairs, action_score, expr_score, sal_score, kin_peak, expr_peak))

    target_cap = min(32, max(12, int(seconds / 2.2))) if seconds > 0 else 12
    if len(scored_windows) > target_cap and seconds > 0:
        bucket_w = seconds / target_cap
        buckets = {}
        for item in scored_windows:
            mid = 0.5 * (item[0] + item[1])
            b = min(target_cap - 1, max(0, int(mid / bucket_w)))
            buckets.setdefault(b, []).append(item)
        selected = [max(buckets[b], key=lambda w: (w[5], w[3])) for b in sorted(buckets)]
    else:
        selected = scored_windows

    moments = []
    for idx, (start, end, win_pairs, action_score, _expr_score, _sal_score, kin_peak, expr_peak) in enumerate(selected, 1):
        idxs = [i for i, _ in win_pairs]
        window = [item for _, item in win_pairs]
        mag = sum(float((item.get("move") or {}).get("mag") or 0) for item in window) / len(window)
        dx = sum(float((item.get("move") or {}).get("dx") or 0) for item in window)
        dy = sum(float((item.get("move") or {}).get("dy") or 0) for item in window)
        contrast = sum(float((item.get("look") or {}).get("contrast") or 0) for item in window) / len(window)
        blob = max(float((item.get("look") or {}).get("blob") or 0) for item in window)
        fg_fill = max(float((item.get("look") or {}).get("fg_fill") or 0) for item in window)
        y_max = max(float((item.get("look") or {}).get("y") or 0) for item in window)

        jitter_frac = sum(1 for i in idxs if jitters[i]) / len(idxs)
        coh_travel = sum(travels[i] for i in idxs) / len(idxs)
        is_jitter = jitter_frac >= 0.5
        is_coherent_action = (not is_jitter) and (coh_travel >= 0.45 or (kin_peak >= 0.55 and action_score >= 0.42))

        def _apex_score(pair):
            i, item = pair
            y_val = _clamp(float((item.get("look") or {}).get("y") or 0.0) / 255.0, 0.0, 1.0)
            mag_val = _clamp(float((item.get("move") or {}).get("mag") or 0.0) / 45.0, 0.0, 1.0)
            return 0.40 * expr_scores[i] + 0.30 * max(kin_scores[i], mag_val) + 0.30 * y_val

        _, apex_sample = max(win_pairs, key=_apex_score)
        t_out = round(start, 2)
        end_out = round(max(end, start + 0.2), 2)
        apex_t = _norm_apex_t(apex_sample.get("t"), t_out, end_out, fill_missing=True)

        if abs(dx) < 2 and abs(dy) < 2:
            way = "holding"
        elif abs(dx) >= abs(dy):
            way = "moving right" if dx > 0 else "moving left"
        else:
            way = "moving up" if dy < 0 else "moving down"

        camera_axis = _infer_camera_axis(window)
        is_dynamic_cam = (not is_jitter) and (camera_axis != "static" or coh_travel >= 0.45)
        if is_jitter:
            role = "build"
            intensity = round(_clamp(0.15 + 0.20 * action_score, 0.15, 0.35), 2)
            importance = round(_clamp(max(expr_peak * 0.55, intensity), 0.25, 0.55), 2)
        else:
            role = "payoff" if (mag >= 16 or is_coherent_action) else "build" if mag >= 8 else "setup"
            raw_int = max(action_score, 0.65 * kin_peak + 0.35 * coh_travel if coh_travel >= 0.35 else 0.0)
            intensity = round(_clamp(raw_int if sal_raw else mag / 24.0, 0.0, 1.0), 2)
            if is_coherent_action:
                importance = round(_clamp(max(expr_peak, 0.85 * intensity + 0.15 * coh_travel, 0.72), 0.0, 1.0), 2)
            else:
                importance = round(_clamp(max(expr_peak, intensity * 0.85), 0.0, 1.0), 2)

        mood, tags = _infer_local_mood_tags(
            window, mag, contrast, blob, fg_fill,
            is_jitter=is_jitter, is_dynamic_cam=is_dynamic_cam,
        )
        portal_hint = _infer_portal_hint(track, t_out, end_out)
        motifs = _infer_local_motifs(
            window, tags, mag, contrast, y_max, portal_hint,
            track=track, start=t_out, end=end_out,
        )
        local_hints = _infer_local_motif_hints(window, tags, mag, contrast, portal_hint)
        moments.append({
            "id": f"m{idx}",
            "t": t_out,
            "end": end_out,
            "apex_t": apex_t,
            "action": f"{role}, {way}",
            "mood": mood,
            "tags": tags,
            "motifs": motifs,
            "local_motifs": local_hints,
            "camera_axis": camera_axis,
            "portal_hint": portal_hint,
            "role": role,
            "importance": importance,
            "intensity": intensity,
        })
    return moments


def _normalize_moment(moment, idx, seconds, frame_map=None, id_prefix="m"):
    sec = max(0.0, float(seconds or 0.0))
    t = float(moment.get("t", 0.0) or 0.0)
    end = float(moment.get("end", t + 0.4) or (t + 0.4))

    if frame_map:
        from_idx = moment.get("from_idx")
        to_idx = moment.get("to_idx")
        try:
            fi = int(from_idx) if from_idx is not None else None
        except (TypeError, ValueError):
            fi = None
        try:
            ti = int(to_idx) if to_idx is not None else None
        except (TypeError, ValueError):
            ti = None
        if fi is not None and fi in frame_map:
            t = float(frame_map[fi]["shot_start"])
        if ti is not None and ti in frame_map:
            end = float(frame_map[ti]["shot_end"])
        elif fi is not None and fi in frame_map and end <= t:
            end = float(frame_map[fi]["shot_end"])

    if sec > 0:
        t = _clamp(t, 0.0, sec)
        end = _clamp(end, 0.0, sec)
        if end < t + 0.1:
            end = min(sec, t + 0.4)
        if end <= t and sec >= 0.1:
            t = max(0.0, sec - 0.2)
            end = sec
    else:
        t = max(0.0, t)
        end = max(t + 0.1, end)

    intensity = round(_clamp(float(moment.get("intensity", 0.5) if moment.get("intensity") is not None else 0.5), 0.0, 1.0), 2)
    imp_raw = moment.get("importance")
    importance = round(_clamp(float(imp_raw if imp_raw is not None else max(0.35, intensity)), 0.0, 1.0), 2)
    raw_id = str(moment.get("id") or "").strip()
    if raw_id and id_prefix == "keep":
        mid = raw_id
    else:
        mid = f"{id_prefix}{idx}"
    t_out = round(t, 2)
    end_out = round(end, 2)
    apex_t = _norm_apex_t(moment.get("apex_t"), t_out, end_out, fill_missing=True)
    return {
        "id": mid,
        "t": t_out,
        "end": end_out,
        "apex_t": apex_t,
        "action": str(moment.get("action", "") or "")[:200],
        "mood": _norm_mood(moment.get("mood"), "neutral"),
        "tags": _norm_tags(moment.get("tags")),
        "motifs": _norm_motifs(moment.get("motifs")),
        "local_motifs": _norm_motifs(moment.get("local_motifs")),
        "camera_axis": _norm_camera_axis(moment.get("camera_axis"), "static"),
        "portal_hint": _norm_portal_hint(moment.get("portal_hint"), "none"),
        "role": _norm_role(moment.get("role"), "build"),
        "importance": importance,
        "intensity": intensity,
    }


def _normalize_legacy_story(data):
    moments = []
    for i, item in enumerate(data.get("moments") or [], 1):
        if not isinstance(item, dict):
            continue
        try:
            t = float(item.get("t", 0.0) or 0.0)
            end = float(item.get("end", t + 0.4) or (t + 0.4))
            intensity = round(_clamp(float(item.get("intensity", 0.5) or 0.5), 0.0, 1.0), 2)
        except (TypeError, ValueError):
            continue
        imp_raw = item.get("importance")
        importance = round(_clamp(float(imp_raw if imp_raw is not None else max(0.35, intensity)), 0.0, 1.0), 2)
        t_out = round(t, 2)
        end_out = round(max(end, t + 0.1), 2)
        moments.append({
            "id": str(item.get("id") or f"m{i}"),
            "t": t_out,
            "end": end_out,
            "apex_t": _norm_apex_t(item.get("apex_t"), t_out, end_out),
            "action": str(item.get("action", "") or "")[:200],
            "mood": _norm_mood(item.get("mood"), "neutral"),
            "tags": _norm_tags(item.get("tags")),
            "motifs": _norm_motifs(item.get("motifs")),
            "local_motifs": _norm_motifs(item.get("local_motifs")),
            "camera_axis": _norm_camera_axis(item.get("camera_axis"), "static"),
            "portal_hint": _norm_portal_hint(item.get("portal_hint"), "none"),
            "role": _norm_role(item.get("role"), "build"),
            "importance": importance,
            "intensity": intensity,
        })
    if not moments:
        return None
    out = dict(data)
    out["moments"] = moments
    return out


def grab_jpeg(tool, source, when, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_run(
        [str(tool), "-nostdin", "-y", "-v", "error", "-ss", f"{max(0, when):.3f}",
         "-i", str(source), "-frames:v", "1", "-vf", "scale=320:180:force_original_aspect_ratio=decrease,"
         "pad=320:180:(ow-iw)/2:(oh-ih)/2", "-q:v", "4", str(dest)],
        check=True, timeout=30)
    return dest


def tile(tool, frames, dest):
    """Tile up to 16 frames in a clean grid (<=4 cols, up to 4 rows) with 2px white borders."""
    dest = Path(dest)
    frames = []
    for frame in frames or []:
        path = Path(frame)
        try:
            if path.is_file() and path.stat().st_size > 0:
                frames.append(path)
        except OSError:
            continue
    if not frames:
        raise ValueError("Cannot build a contact sheet with zero frames.")
    if len(frames) == 1:
        dest.write_bytes(Path(frames[0]).read_bytes())
        return dest
    n = len(frames)
    rows, cols = _grid_dims(n)
    args = [str(tool), "-nostdin", "-y", "-v", "error"]
    for frame in frames:
        args += ["-i", str(frame)]

    parts = [
        f"[{i}]scale=320:180:force_original_aspect_ratio=decrease,"
        f"pad=320:180:(ow-iw)/2:(oh-ih)/2,pad=324:184:2:2:color=white[t{i}]"
        for i in range(n)
    ]
    if rows == 1:
        parts.append("".join(f"[t{i}]" for i in range(n)) + f"hstack={n}")
    else:
        row_labels = []
        for r in range(rows):
            start = r * cols
            end = min(n, start + cols)
            count = end - start
            label = f"[r{r}]"
            if count == 1:
                parts.append(f"[t{start}]pad={324 * cols}:184:0:0:color=black{label}")
            else:
                chain = "".join(f"[t{i}]" for i in range(start, end)) + f"hstack={count}"
                if count < cols:
                    chain += f",pad={324 * cols}:184:0:0:color=black"
                parts.append(chain + label)
            row_labels.append(label)
        parts.append("".join(row_labels) + f"vstack={rows}")

    args += ["-filter_complex", ";".join(parts), "-q:v", "4", str(dest)]
    ffmpeg_run(args, check=True, timeout=30)
    return dest


def cache_path(clip_path):
    entry = lookup(clip_path)
    if not entry:
        return None
    return Path(DEFAULT) / entry["id"] / "story.json"


def load_story(clip_path, allow_legacy=False):
    path = cache_path(clip_path)
    if not path or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    schema = data.get("schema")
    if schema != STORY and not (allow_legacy and schema in (1, 2)):
        return None
    if not data.get("moments"):
        return None
    source = Path(clip_path)
    if source.is_file() and data.get("size") not in (None, source.stat().st_size):
        return None
    return _normalize_legacy_story(data)


def save_story(clip_path, story):
    path = cache_path(clip_path)
    if not path:
        return story
    source = Path(clip_path)
    stamp = source.stat()
    payload = {"schema": STORY, "size": stamp.st_size, "mtime": round(stamp.st_mtime, 3), **story}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    entry = lookup(clip_path)
    if entry and story.get("about"):
        entry["about"] = story["about"]
        entry["moments"] = story.get("moments", [])
        if story.get("about") and story["about"] not in entry.get("description", ""):
            entry["description"] = (story["about"] + " " + entry.get("description", "")).strip()
        try:
            catalog = load(DEFAULT)
            catalog.setdefault("clips", {})[entry["id"]] = {**catalog["clips"].get(entry["id"], {}), **{
                "about": entry.get("about", ""), "moments": entry.get("moments", []),
                "description": entry.get("description", ""),
            }}
            save(DEFAULT, catalog)
        except (OSError, json.JSONDecodeError, KeyError):
            pass
    return payload


def sheet_for(tool, clip, dest, stamps=None):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if stamps is None:
        stamps = times_for(clip.frames / clip.fps)
    else:
        stamps = list(stamps)
    times = [float(item["t"]) if isinstance(item, dict) else float(item) for item in stamps]
    frames = []
    for i, when in enumerate(times):
        frames.append(grab_jpeg(tool, clip.path, when, dest / f"f{i:02d}.jpg"))
    sheet = tile(tool, frames, dest / "sheet.jpg")
    for frame in frames:
        Path(frame).unlink(missing_ok=True)
    return sheet, stamps


def parse_watch(text):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        start, end = text.find("["), text.rfind("]")
        if start < 0 or end < 0:
            raise ValueError("Clip watch did not return JSON.")
        data = json.loads(text[start:end + 1])
        return data if isinstance(data, list) else data.get("clips", [])
    data = json.loads(text[start:end + 1])
    if isinstance(data, list):
        return data
    return data.get("clips") or data.get("stories") or []


def _dedupe_moments(moments):
    ordered = sorted(moments, key=lambda m: (m["t"], m["end"], -m["importance"]))
    out = []
    for item in ordered:
        if out:
            prev = out[-1]
            same_span = abs(prev["t"] - item["t"]) <= 0.15 and abs(prev["end"] - item["end"]) <= 0.15
            same_action = prev["action"].strip().lower() == item["action"].strip().lower() and prev["action"]
            if same_span and same_action:
                if item["importance"] > prev["importance"]:
                    out[-1] = item
                continue
        out.append(item)
    for i, item in enumerate(out, 1):
        item["id"] = f"m{i}"
    return out


def _needs_local_refresh(cached, seconds):
    """True when a cached non-vision story on a long clip is sparse or has a collapsed tail."""
    if not cached or cached.get("source") == "vision":
        return False
    moments = cached.get("moments") or []
    if not moments:
        return True
    tagged = 0
    for m in moments:
        names = set()
        raw = m.get("motifs") or []
        if isinstance(raw, (list, tuple, set, frozenset)):
            names.update(str(x).strip().lower() for x in raw if str(x).strip())
        if names & {"portrait_face", "blade_arc"}:
            tagged += 1
    if tagged / max(1, len(moments)) >= 0.60:
        return True
    if seconds > 25.0:
        if len(moments) < seconds / 6.0:
            return True
        for m in moments:
            try:
                if float(m.get("end", 0.0)) - float(m.get("t", 0.0)) > 12.0:
                    return True
            except (TypeError, ValueError):
                return True
    return False


def watch_clips(tool, clips, tracks, work, see=None):
    """Return a schema-3 story dict per clip. Vision is used when a caller is provided."""
    work = Path(work)
    stories = []
    sheet_jobs = []
    for index, (clip, track) in enumerate(zip(clips, tracks), 1):
        seconds = float(track.get("seconds") or (clip.frames / clip.fps if clip.fps else 0.0) or 0.0)
        cached = load_story(clip.path, allow_legacy=True)
        stale_local = _needs_local_refresh(cached, seconds)
        if cached and (cached.get("source") == "vision" or not see) and not stale_local:
            stories.append({"clip": index, **cached, "_cached": True})
            continue
        moments = local_moments(track) if (stale_local or not (cached or {}).get("moments")) else cached["moments"]
        local = {
            "about": (cached or {}).get("about", ""),
            "cast": (cached or {}).get("cast", ""),
            "moments": moments,
            "source": "local",
        }
        story_rec = {"clip": index, **local}
        stories.append(story_rec)

        if tool and see:
            descriptors = moment_stamps(track)
            chunks = [descriptors[off:off + 16] for off in range(0, len(descriptors), 16)][:3]
            parts = len(chunks)
            for part_idx, chunk in enumerate(chunks, 1):
                part_dir = work / (f"clip-{index:02d}" if parts == 1 else f"clip-{index:02d}-p{part_idx}")
                try:
                    sheet, _ = sheet_for(tool, clip, part_dir, chunk)
                except (OSError, subprocess.SubprocessError, ValueError):
                    sheet = None
                if sheet:
                    rows, cols = _grid_dims(len(chunk))
                    sheet_jobs.append({
                        "story_idx": len(stories) - 1,
                        "clip": index,
                        "seconds": round(float(track["seconds"]), 2),
                        "part": part_idx,
                        "parts": parts,
                        "grid": f"{rows}x{cols}",
                        "frames": chunk,
                        "sheet": str(sheet),
                    })

    if see and sheet_jobs:
        grouped = {}
        for offset in range(0, len(sheet_jobs), 5):
            batch = sheet_jobs[offset:offset + 5]
            images = [Path(job["sheet"]).read_bytes() for job in batch]
            labels = [{
                "clip": job["clip"],
                "seconds": job["seconds"],
                "part": job["part"],
                "parts": job["parts"],
                "grid": job["grid"],
                "frames": job["frames"],
            } for job in batch]
            try:
                raw = see(images, labels)
                parsed = parse_watch(raw)
            except (ValueError, OSError, TypeError, json.JSONDecodeError):
                parsed = []

            by_clip_part = {}
            by_clip = {}
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                try:
                    cnum = int(item.get("clip"))
                except (TypeError, ValueError):
                    continue
                try:
                    pnum = int(item.get("part")) if item.get("part") is not None else None
                except (TypeError, ValueError):
                    pnum = None
                if pnum is not None:
                    by_clip_part[(cnum, pnum)] = item
                by_clip.setdefault(cnum, []).append(item)

            for job in batch:
                cnum = job["clip"]
                found = by_clip_part.get((cnum, job["part"]))
                if found is None and cnum in by_clip:
                    if job["parts"] == 1 or len(by_clip[cnum]) == 1:
                        found = by_clip[cnum][0]
                if not found:
                    continue
                frame_map = {int(f["idx"]): f for f in job["frames"]}
                seconds = job["seconds"]
                parsed_moments = []
                for moment in found.get("moments") or []:
                    if not isinstance(moment, dict):
                        continue
                    try:
                        parsed_moments.append(_normalize_moment(moment, len(parsed_moments) + 1, seconds, frame_map))
                    except (TypeError, ValueError):
                        continue
                bucket = grouped.setdefault(job["story_idx"], {
                    "about_parts": [],
                    "cast_parts": [],
                    "moments": [],
                })
                about = str(found.get("about") or found.get("story") or "").strip()
                cast = str(found.get("cast") or "").strip()
                if about and about not in bucket["about_parts"]:
                    bucket["about_parts"].append(about)
                if cast and cast not in bucket["cast_parts"]:
                    bucket["cast_parts"].append(cast)
                bucket["moments"].extend(parsed_moments)

        for story_idx, bucket in grouped.items():
            merged_moments = _dedupe_moments(bucket["moments"]) if bucket["moments"] else stories[story_idx]["moments"]
            about = " ".join(bucket["about_parts"])[:360]
            cast = ", ".join(bucket["cast_parts"])[:160]
            story = {
                "about": about,
                "cast": cast,
                "moments": merged_moments,
                "source": "vision",
            }
            save_story(clips[stories[story_idx]["clip"] - 1].path, story)
            stories[story_idx].update(story)

    for i, story in enumerate(stories):
        was_cached = story.pop("_cached", False)
        if not was_cached and story.get("source") != "vision":
            save_story(clips[i].path, {k: story[k] for k in ("about", "cast", "moments", "source") if k in story})
        story.pop("sheet", None)
        story.pop("stamps", None)
        story.pop("schema", None)
        story.pop("size", None)
        story.pop("mtime", None)
    return stories


def _refine_stamps(track, count=16):
    """Build a fine-grained 16-frame timeline (~0.5-1.0s step) prioritizing expressive windows."""
    seconds = float((track or {}).get("seconds") or 0.0)
    if seconds <= 0:
        return []
    safe_hi = max(0.04, seconds - 0.05)
    samples = (track or {}).get("samples") or []

    def _uniform(start, end, n):
        step = (end - start) / n
        raw = []
        for i in range(n):
            ws = start + i * step
            we = start + (i + 1) * step
            raw.append({"t": _clamp(ws + step * 0.5, 0.04, safe_hi), "shot_start": ws, "shot_end": we})
        return _format_frame_descriptors(raw)

    if seconds <= 20.0 or not samples:
        return _uniform(0.0, seconds, count)

    _, expr_fn, _, _ = _handles_helpers()
    expr_raw = expr_fn(samples) if expr_fn else _fallback_expressive(samples)
    expr_scores = _score_list(expr_raw, len(samples))

    # Pick the best ~12s window (or two ~6s windows) by expressive/close-up density.
    best_win = None
    best_sum = -1.0
    win_len = min(seconds, 12.0)
    step = 2.0
    start = 0.0
    while start + win_len <= seconds + 0.01:
        end = min(seconds, start + win_len)
        idxs = [i for i, item in enumerate(samples) if start <= float(item.get("t") or 0) < end]
        if idxs:
            score = sum(expr_scores[i] for i in idxs) / len(idxs)
            # Small bonus if existing moment tags hint at close-up/intimacy in this window.
            for m in (track or {}).get("moments") or []:
                mt = float(m.get("t") or 0)
                mend = float(m.get("end") or mt)
                if mend >= start and mt <= end:
                    mtags = set(_norm_tags(m.get("tags")))
                    if mtags & {"close_up", "couple", "intimate", "romantic", "blush", "eye_contact", "hug", "embrace", "leaning_in", "kiss"}:
                        score += 0.25
            if score > best_sum:
                best_sum = score
                best_win = (start, end)
        start += step

    if not best_win:
        return _uniform(0.0, seconds, count)
    return _uniform(best_win[0], best_win[1], count)


def _parse_finder_hits(result):
    if isinstance(result, tuple) and result:
        first = result[0]
        if isinstance(first, list):
            return first
        if isinstance(first, str):
            result = first
        else:
            return []
    if isinstance(result, list):
        return result
    if isinstance(result, dict):
        return result.get("hits") or result.get("moments") or []
    if isinstance(result, str):
        start, end = result.find("{"), result.rfind("}")
        if start >= 0 and end >= start:
            try:
                data = json.loads(result[start:end + 1])
                return data.get("hits") or data.get("moments") or []
            except json.JSONDecodeError:
                return []
    return []


def _next_ref_id(moments):
    used = 0
    for item in moments or []:
        mid = str(item.get("id") or "")
        if mid.startswith("m_ref_"):
            try:
                used = max(used, int(mid[len("m_ref_"):]))
            except ValueError:
                pass
    return used + 1


def refine_moment_search(tool, clips, tracks, work, query, suspect_clips, finder):
    """Run one bounded targeted drill-down on at most 2 suspect clips to locate a key moment."""
    if not tool or not finder or not query or not clips or not tracks:
        return []
    valid_nums = []
    seen = set()
    for raw_num in suspect_clips or []:
        try:
            num = int(raw_num)
        except (TypeError, ValueError):
            continue
        if 1 <= num <= len(clips) and num <= len(tracks) and num not in seen:
            seen.add(num)
            valid_nums.append(num)
        if len(valid_nums) >= 2:
            break
    if not valid_nums:
        return []

    work = Path(work)
    images = []
    labels = []
    frame_maps = {}
    for num in valid_nums:
        clip = clips[num - 1]
        track = tracks[num - 1]
        descriptors = _refine_stamps(track, count=16)
        if not descriptors:
            continue
        try:
            sheet, _ = sheet_for(tool, clip, work / f"refine-{num:02d}", descriptors)
            images.append(Path(sheet).read_bytes())
        except (OSError, subprocess.SubprocessError, ValueError):
            continue
        rows, cols = _grid_dims(len(descriptors))
        labels.append({
            "clip": num,
            "seconds": round(float(track["seconds"]), 2),
            "grid": f"{rows}x{cols}",
            "frames": descriptors,
        })
        frame_maps[num] = {int(f["idx"]): f for f in descriptors}

    if not images:
        return []

    try:
        raw_result = finder(images, query, labels)
    except (ValueError, OSError, TypeError, json.JSONDecodeError):
        return []

    hits = _parse_finder_hits(raw_result)
    found = []
    touched = {}
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        try:
            cnum = int(hit.get("clip"))
        except (TypeError, ValueError):
            continue
        if cnum not in frame_maps:
            continue
        track = tracks[cnum - 1]
        moments = track.setdefault("moments", [])
        ref_n = _next_ref_id(moments)
        try:
            moment = _normalize_moment(
                hit,
                ref_n,
                track["seconds"],
                frame_map=frame_maps[cnum],
                id_prefix="m_ref_",
            )
        except (TypeError, ValueError):
            continue
        if not moment.get("action"):
            moment["action"] = str(query)[:180]
        moments.append(moment)
        touched[cnum] = True
        found.append({"clip": cnum, "moment": moment})

    for cnum in touched:
        clip = clips[cnum - 1]
        track = tracks[cnum - 1]
        cached = load_story(clip.path, allow_legacy=True) or {}
        story = {
            "about": cached.get("about") or track.get("about") or "",
            "cast": cached.get("cast") or track.get("cast") or "",
            "moments": track["moments"],
            "source": cached.get("source") or track.get("story_source") or "vision",
        }
        save_story(clip.path, story)

    return found


def pinpoint_apex(tool, clip, moment, work, find_fn):
    """Pinpoint the exact peak frame (apex_t) of a moment on a 0.15s-spaced sheet.

    Extracts up to 16 frames strictly over [max(0, t - 0.35), min(clip_sec, end + 0.35)]
    (capped to a ~2.4 s span), calls find_fn(images, query, labels), and updates/returns
    the refined apex_t rounded to 2 decimals and clamped to the clip.
    """
    if not isinstance(moment, dict):
        return None
    fallback = moment.get("apex_t")
    try:
        t0 = float(moment.get("t", 0.0) or 0.0)
        t1 = float(moment.get("end", t0) or t0)
        if t1 < t0:
            t0, t1 = t1, t0
    except (TypeError, ValueError):
        return fallback

    clip_sec = 0.0
    try:
        frames = float(getattr(clip, "frames", 0) or 0)
        fps = float(getattr(clip, "fps", 0) or 0)
        if frames > 0 and fps > 0:
            clip_sec = frames / fps
    except (TypeError, ValueError):
        clip_sec = 0.0

    if fallback is None:
        mid = (t0 + t1) * 0.5
        fallback = round(_clamp(mid, 0.0, clip_sec) if clip_sec > 0 else max(0.0, mid), 2)
    else:
        try:
            fb_val = float(fallback)
            if math.isfinite(fb_val):
                fallback = round(_clamp(fb_val, 0.0, clip_sec) if clip_sec > 0 else max(0.0, fb_val), 2)
            else:
                fallback = round(_clamp((t0 + t1) * 0.5, 0.0, clip_sec) if clip_sec > 0 else max(0.0, (t0 + t1) * 0.5), 2)
        except (TypeError, ValueError):
            fallback = round(_clamp((t0 + t1) * 0.5, 0.0, clip_sec) if clip_sec > 0 else max(0.0, (t0 + t1) * 0.5), 2)

    if not tool or not find_fn or not clip:
        return fallback

    try:
        win_start = max(0.0, t0 - 0.35)
        win_end = min(clip_sec, t1 + 0.35) if clip_sec > 0 else (t1 + 0.35)
        max_span = 2.4
        if win_end - win_start > max_span:
            center = _clamp(float(fallback), win_start, win_end)
            win_start = max(0.0, center - max_span * 0.5)
            win_end = win_start + max_span
            if clip_sec > 0 and win_end > clip_sec:
                win_end = clip_sec
                win_start = max(0.0, win_end - max_span)
        if win_end < win_start:
            return fallback

        step = 0.15
        safe_hi = max(0.0, clip_sec - 0.02) if clip_sec > 0 else win_end
        raw_entries = []
        cur = win_start
        while cur <= win_end + 1e-6 and len(raw_entries) < 16:
            ts = _clamp(cur, 0.0, safe_hi)
            raw_entries.append({
                "t": ts,
                "shot_start": max(win_start, ts - step * 0.5),
                "shot_end": min(win_end, ts + step * 0.5),
            })
            cur += step
        if not raw_entries:
            return fallback

        descriptors = _format_frame_descriptors(raw_entries)
        mid_slug = _norm_tag(moment.get("id") or "m") or "m"
        sheet, _ = sheet_for(tool, clip, Path(work) / f"apex-{mid_slug}", descriptors)
        images = [Path(sheet).read_bytes()]
        rows, cols = _grid_dims(len(descriptors))
        labels = [{
            "clip": 1,
            "seconds": round(clip_sec, 2) if clip_sec > 0 else round(win_end, 2),
            "grid": f"{rows}x{cols}",
            "frames": descriptors,
        }]
        action_text = str(moment.get("action") or "").strip()
        hints = _norm_tags(list(moment.get("motifs") or []) + list(moment.get("tags") or []))
        if action_text:
            query = f"Exact peak apex frame of: {action_text}"[:120]
        elif hints:
            query = f"Exact peak apex frame of: {', '.join(hints[:4])}"[:120]
        else:
            query = "Exact peak apex frame"

        raw_result = find_fn(images, query, labels)
        hits = _parse_finder_hits(raw_result)
        valid_hits = [h for h in hits if isinstance(h, dict)]
        if not valid_hits:
            return fallback

        def _hit_rank(h):
            try:
                imp = float(h.get("importance", 0.5) or 0.5)
            except (TypeError, ValueError):
                imp = 0.5
            has_apex = 1 if h.get("apex_t") is not None else 0
            return (has_apex, imp)

        best = max(valid_hits, key=_hit_rank)
        frame_map = {int(f["idx"]): f for f in descriptors}
        refined = None
        if best.get("apex_t") is not None:
            val = float(best["apex_t"])
            if math.isfinite(val):
                refined = val
        if refined is None:
            try:
                fi = int(best["from_idx"]) if best.get("from_idx") is not None else None
            except (TypeError, ValueError):
                fi = None
            try:
                ti = int(best["to_idx"]) if best.get("to_idx") is not None else None
            except (TypeError, ValueError):
                ti = None
            if fi is not None and fi in frame_map and ti is not None and ti in frame_map:
                refined = (float(frame_map[fi]["t"]) + float(frame_map[ti]["t"])) * 0.5
            elif fi is not None and fi in frame_map:
                refined = float(frame_map[fi]["t"])
            elif ti is not None and ti in frame_map:
                refined = float(frame_map[ti]["t"])
        if refined is None and best.get("t") is not None:
            ht = float(best["t"])
            hend = float(best.get("end", ht) or ht)
            if math.isfinite(ht) and math.isfinite(hend):
                refined = (ht + max(ht, hend)) * 0.5
        if refined is None or not math.isfinite(refined):
            return fallback

        refined = round(_clamp(refined, 0.0, clip_sec) if clip_sec > 0 else max(0.0, refined), 2)
        moment["apex_t"] = refined
        return refined
    except Exception:
        return fallback
