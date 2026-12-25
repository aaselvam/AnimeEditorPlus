"""Search shot sequences by how the touching frames move. The beat is a bonus."""
from bisect import bisect_left
import math

from . import handles as _handles
from .audio import phrase_at, section_cuts, segment_phrases
from .embed import cosine as vector_cosine, mine_visual_links, nearest_fg_vector, tag_jaccard
from .eye import cosine, eoh_cost, fg_grid_cost
from .handles import highlight_segments, in_dead, live_end
from .velocity import apex_lock_ramp, eval_src

FPS = 24
_EMPTY_SAMPLE = {
    "t": 0.0,
    "look": {"r": 0, "g": 0, "b": 0, "y": 0, "cx": 0.5, "cy": 0.5, "contrast": 0},
    "move": {"dx": 0, "dy": 0, "mag": 0},
}


def _nearest_sample(times, samples, when):
    """O(log N) lookup matching min(samples, key=abs(t - when)) tie-breaking."""
    if not samples:
        return dict(_EMPTY_SAMPLE, t=when)
    target = float(when)
    idx = bisect_left(times, target)
    if idx == 0:
        return samples[0]
    if idx >= len(times):
        return samples[-1]
    if abs(times[idx - 1] - target) <= abs(times[idx] - target):
        return samples[idx - 1]
    return samples[idx]


def frame_at(track, when):
    samples = (track or {}).get("samples") or []
    if not samples:
        return dict(_EMPTY_SAMPLE, t=when)
    times = track.get("_times")
    if times is not None and len(times) == len(samples):
        return _nearest_sample(times, samples, when)
    return min(samples, key=lambda item: abs(float(item.get("t", 0)) - float(when)))


def travel(sample):
    """The motion a cut should continue: the subject when it is moving, otherwise the camera."""
    sample = sample or {}
    subject = sample.get("subject") or {}
    camera = sample.get("camera") or {}
    move = sample.get("move") or {}
    if float(subject.get("mag") or 0) >= max(float(camera.get("mag") or 0), 0.5):
        base = subject
    elif float(camera.get("mag") or 0) >= 0.5:
        base = camera
    else:
        base = move
    return {
        "dx": base.get("dx", 0),
        "dy": base.get("dy", 0),
        "mag": base.get("mag", move.get("mag", 0)),
    }


def _normalize_segment(seg, default_source="highlight"):
    """Ensure every segment dict safely carries expressive and moment metadata defaults."""
    quality = float(seg.get("quality", 0.5) or 0.0)
    kinetic = float(seg.get("kinetic_quality", quality) or 0.0)
    expressive = float(seg.get("expressive_quality", kinetic) or 0.0)
    raw_imp = seg.get("importance")
    importance = float(raw_imp) if raw_imp is not None else 0.0
    tags = seg.get("tags")
    if isinstance(tags, (list, tuple, set, frozenset)):
        tags_list = [str(t).strip().lower() for t in tags if str(t).strip()]
    else:
        tags_list = []
    raw_apex = seg.get("apex_t")
    apex_t = None
    if raw_apex is not None and raw_apex != "":
        try:
            apex_t = round(float(raw_apex), 3)
        except (TypeError, ValueError):
            apex_t = None
    raw_motifs = seg.get("motifs")
    if isinstance(raw_motifs, (list, tuple, set, frozenset)):
        motifs_list = [str(m).strip().lower() for m in raw_motifs if str(m).strip()]
    else:
        motifs_list = []
    raw_portal = seg.get("portal_hint")
    portal_hint = raw_portal if isinstance(raw_portal, (dict, str)) else ""
    out = dict(seg)
    out.setdefault("quality", round(quality, 3))
    out["kinetic_quality"] = round(kinetic, 3)
    out["expressive_quality"] = round(expressive, 3)
    out["importance"] = round(importance, 3)
    out["tags"] = tags_list
    out["mood"] = str(seg.get("mood") or "").strip().lower()
    out["moment_id"] = str(seg.get("moment_id") or "")
    out["action"] = str(seg.get("action") or "")
    out["moment_role"] = str(seg.get("moment_role") or "")
    out["source"] = str(seg.get("source") or default_source)
    out["apex_t"] = apex_t
    out["motifs"] = motifs_list
    out["camera_axis"] = str(seg.get("camera_axis") or "")
    out["portal_hint"] = portal_hint
    return out


def _effective_quality(seg, pacing=None):
    """Blend kinetic, expressive, and moment importance quality by director pacing."""
    kinetic = float(seg.get("kinetic_quality", seg.get("quality", 0.5)) or 0.0)
    if not pacing or pacing == "kinetic":
        return kinetic
    expressive = float(seg.get("expressive_quality", kinetic) or 0.0)
    raw_imp = seg.get("importance")
    importance = float(raw_imp) if (raw_imp is not None and float(raw_imp) > 0.0) else expressive
    if pacing == "emotional":
        return 0.52 * expressive + 0.33 * importance + 0.15 * kinetic
    if pacing == "balanced":
        return 0.45 * max(kinetic, expressive) + 0.30 * importance + 0.25 * expressive
    return kinetic


def _span_overlaps(used_spans, clip_id, seg_in, out_t):
    """True if [seg_in, out_t] from clip_id overlaps an already-used interval significantly."""
    dur = out_t - seg_in
    for c, u_in, u_out in used_spans:
        if c != clip_id:
            continue
        if abs(seg_in - u_in) <= 0.15 and abs(out_t - u_out) <= 0.15:
            return True
        ov = min(out_t, u_out) - max(seg_in, u_in)
        if ov > 0.0:
            shorter = min(dur, u_out - u_in)
            if shorter > 0.0 and (ov / shorter) >= 0.25:
                return True
    return False


def _act_at(acts, when):
    """Return the brief narrative act covering timeline timestamp `when`."""
    if not acts:
        return None
    t = float(when)
    for act in acts:
        if float(act.get("start", 0.0)) - 1e-6 <= t < float(act.get("end", 0.0)) - 1e-6:
            return act
    return acts[-1] if t >= float(acts[-1].get("start", 0.0)) else acts[0]


def _seg_tokens(seg):
    parts = [
        seg.get("action") or "",
        seg.get("mood") or "",
        seg.get("technique") or "",
        seg.get("moment_role") or "",
        " ".join(seg.get("tags") or ()),
    ]
    text = " ".join(parts).lower()
    tokens = set()
    for chunk in text.replace("-", " ").replace("_", " ").split():
        cleaned = chunk.strip(".,;:!?()[]{}'\"")
        if cleaned:
            tokens.add(cleaned)
    for tag in seg.get("tags") or ():
        tl = str(tag).strip().lower()
        if tl:
            tokens.add(tl)
            tokens.add(tl.replace("_", " "))
    return text, tokens


def _tag_match(tag, text, tokens):
    t = str(tag or "").strip().lower()
    if not t:
        return False
    spaced = t.replace("_", " ")
    if t in tokens or spaced in tokens:
        return True
    if " " in spaced and spaced in text:
        return True
    if "_" in t and t in text:
        return True
    if len(t) >= 4 and (t in text or spaced in text):
        return True
    return False


def _semantic_eval(seg, clip_id, brief, act, state_t, play, avoid_time, duration,
                   used_anchors, reserved_anchors, track=None):
    """Evaluate semantic fit, avoid suppression, and climax anchor reservation for a segment.

    Returns (sem_cost, fit, is_avoid, is_anchor, anchor_key).
    """
    if not brief:
        return 0.0, 0.0, False, False, ""

    moment_id = seg.get("moment_id") or ""
    key = f"c{clip_id}:{moment_id}" if moment_id else ""
    moment_scores = brief.get("moment_scores") or {}
    prefer_tags = [str(t).strip().lower() for t in (brief.get("prefer_tags") or []) if str(t).strip()]
    avoid_tags = [str(t).strip().lower() for t in (brief.get("avoid_tags") or []) if str(t).strip()]
    want_moods = [str(m).strip().lower() for m in ((act or {}).get("want_moods") or []) if str(m).strip()]
    want_tags = [str(t).strip().lower() for t in ((act or {}).get("want_tags") or []) if str(t).strip()]
    climax_terms = [str(t).strip().lower() for t in (brief.get("climax_terms") or []) if str(t).strip()]

    text, tokens = _seg_tokens(seg)
    # Also incorporate track-level tags/about only when a segment has no specific moment metadata.
    if not moment_id and track is not None:
        clip_parts = [
            track.get("about") or track.get("description") or "",
            track.get("cast") or "",
            " ".join(track.get("tags") or ()),
            " ".join(track.get("distinctive") or ()),
        ]
        extra_text = " ".join(clip_parts).lower()
        text = f"{text} {extra_text}".strip()
        for t in list(track.get("tags") or ()) + list(track.get("distinctive") or ()):
            tl = str(t).strip().lower()
            if tl:
                tokens.add(tl)

    avoid_hit = any(_tag_match(t, text, tokens) for t in avoid_tags)
    prefer_hits = sum(1 for t in prefer_tags if _tag_match(t, text, tokens))
    act_tag_hits = sum(1 for t in want_tags if _tag_match(t, text, tokens))
    mood_str = (seg.get("mood") or "").strip().lower()
    mood_hit = bool(mood_str and any(mood_str == wm or wm in mood_str for wm in want_moods))

    score_entry = moment_scores.get(key) if key else None
    if isinstance(score_entry, dict) and "fit" in score_entry:
        fit = max(-1.0, min(1.0, float(score_entry.get("fit", 0.0))))
    elif isinstance(score_entry, (int, float)):
        fit = max(-1.0, min(1.0, float(score_entry)))
    else:
        raw_fit = 0.0
        if prefer_hits:
            raw_fit += min(0.85, 0.32 * prefer_hits)
        if act_tag_hits:
            raw_fit += min(0.35, 0.16 * act_tag_hits)
        if mood_hit:
            raw_fit += 0.25
        if avoid_hit:
            raw_fit -= 0.85
        cap = 1.0 if moment_id else 0.70
        fit = max(-1.0, min(cap, raw_fit))

    is_avoid = (fit <= -0.35) or (avoid_hit and fit < 0.50)

    # Detect climax / must_include anchor.
    must_include = list((act or {}).get("must_include") or [])
    anchor_key = ""
    is_anchor = False
    if key and key in must_include and key not in used_anchors:
        is_anchor = True
        anchor_key = key
    elif (
        act is not None
        and act.get("anchor_at") is not None
        and not must_include
        and climax_terms
        and any(_tag_match(ct, text, tokens) for ct in climax_terms)
        and not is_avoid
    ):
        cand_key = key or f"c{clip_id}:{round(float(seg.get('in', 0.0)), 1)}"
        if cand_key not in used_anchors:
            is_anchor = True
            anchor_key = cand_key

    sem_cost = 0.0
    if fit > 0.0:
        sem_cost -= fit * 28.0 * min(play, 4.0)
    elif fit < 0.0 and not is_avoid:
        sem_cost += abs(fit) * 14.0 * min(play, 3.0)

    if key and key in ((act or {}).get("prefer_moments") or ()):
        sem_cost -= 18.0
    if mood_hit:
        sem_cost -= 6.0
    if act_tag_hits:
        sem_cost -= min(10.0, 3.5 * act_tag_hits)

    # Strong violence / avoid suppression.
    if is_avoid:
        max_avoid = float(brief.get("max_avoid_ratio", 0.15))
        allow_avoid = bool((act or {}).get("allow_avoid", False))
        if (not allow_avoid) or ((avoid_time + play) / max(1.0, duration) > max_avoid + 0.02):
            sem_cost += 65.0 + 18.0 * play
        else:
            sem_cost += 6.0

    # Climax reservation: never burn a future act's required anchor early!
    reserved_start = reserved_anchors.get(key) if key else None
    if reserved_start is not None and state_t + play < reserved_start - 0.6:
        sem_cost += 95.0

    # Active climax anchor reward & proximity lock.
    if is_anchor:
        sem_cost -= 90.0
        anchor_at = (act or {}).get("anchor_at")
        if anchor_at is not None:
            anchor_t = float(anchor_at)
            if state_t <= anchor_t <= state_t + play:
                prox = max(0.0, 1.0 - abs(state_t - anchor_t) / 2.0)
                sem_cost -= 18.0 + 10.0 * prox
            else:
                dist = min(abs(state_t - anchor_t), abs(state_t + play - anchor_t))
                if dist <= 1.5:
                    sem_cost -= 28.0 * (1.0 - dist / 1.5)

    return sem_cost, fit, is_avoid, is_anchor, anchor_key


def _non_overlapping_span(segs):
    """Total duration covered by non-overlapping segments (merged interval union)."""
    intervals = sorted((float(s["in"]), float(s["out"])) for s in (segs or []) if float(s["out"]) > float(s["in"]))
    total = 0.0
    cur_in = cur_out = None
    for a, b in intervals:
        if cur_in is None:
            cur_in, cur_out = a, b
        elif a <= cur_out:
            cur_out = max(cur_out, b)
        else:
            total += cur_out - cur_in
            cur_in, cur_out = a, b
    if cur_in is not None:
        total += cur_out - cur_in
    return total


def segments_for(track, brief=None, expand=False):
    """Trim dead-air fat and surface buried sakuga, impact-frame, and story moments.

    When a director brief, vision moments, or expand=True are present (or kinetic highlights are
    sparse), uses handles.story_segments to include expressive and moment-anchored sub-clips.
    In unprompted local sakuga mode, preserves highlight_segments behavior.
    """
    card = track.get("card") or {}
    seconds = float(track.get("seconds") or 0)
    samples = track.get("samples") or []
    moments = track.get("moments") or []
    story_fn = getattr(_handles, "story_segments", None)
    if len(samples) >= 3 and seconds >= 0.4:
        has_vision = (
            track.get("story_source") == "vision"
            and any(m.get("id") for m in moments if isinstance(m, dict))
        )
        if story_fn is not None and (brief is not None or has_vision or expand):
            extracted = story_fn(
                samples, seconds, card=card, moments=moments, include_expressive=True,
            )
            if extracted:
                return [_normalize_segment(seg, default_source="story") for seg in extracted]
        extracted = highlight_segments(samples, seconds, card=card)
        if story_fn is not None and (
            not extracted
            or len(extracted) < 3
            or max(float(s.get("quality", 0.0) or 0.0) for s in extracted) < 0.35
        ):
            enriched = story_fn(
                samples, seconds, card=card, moments=moments, include_expressive=True,
            )
            if enriched:
                return [_normalize_segment(seg, default_source="story") for seg in enriched]
        if extracted:
            return [_normalize_segment(seg, default_source="highlight") for seg in extracted]

    limit = live_end(card, seconds) if card else seconds
    dead = card.get("dead") or []
    found = []
    for shot in card.get("shots") or []:
        if shot.get("technique") == "dead":
            continue
        start, end = float(shot.get("t") or 0), float(shot.get("end") or 0)
        if end - start < 0.3:
            continue
        phases = shot.get("phases") or []
        wind = next((item for item in phases if item.get("phase") == "windup"), None)
        impact = next((item for item in phases if item.get("phase") == "impact"), None)
        follow = next((item for item in phases if item.get("phase") == "follow"), None)
        inn = float(wind["t"] if wind else start)
        if in_dead(dead, inn):
            continue
        outs = []
        if impact and impact.get("spike"):
            outs.append(("impact", float(impact.get("end") or impact.get("t") or inn)))
        if follow:
            outs.append(("follow", float(follow.get("end") or end)))
        if not outs:
            cap = min(end, limit, seconds)
            outs.append((shot.get("technique") or "hold", min(cap, inn + 4.5)))
            # A hold can leave early. A moving swing cannot.
            if not wind and not impact:
                for length in (1.0, 2.0, 4.0):
                    if inn + 0.45 < inn + length < cap - 0.15:
                        outs.append(("hold", inn + length))
        seen = set()
        for phase, out in outs:
            out = min(float(out), limit, seconds)
            if out < inn + 0.35 or in_dead(dead, max(inn, out - 0.05)):
                continue
            key = (round(inn, 2), round(out, 2))
            if key in seen:
                continue
            seen.add(key)
            dur = out - inn
            tier = "connector" if dur < 1.8 else ("action" if dur < 3.8 else "hero")
            found.append(_normalize_segment({
                "in": round(inn, 2), "out": round(out, 2), "phase": phase,
                "technique": shot.get("technique") or "",
                "quality": 0.5, "tier": tier,
            }, default_source="card"))
    if found:
        return found
    if seconds < 0.4:
        return []
    ends = [min(seconds, 4.0)]
    for length in (2.0,):
        if 0.45 < length < seconds - 0.25 and length not in ends:
            ends.append(length)
    return [_normalize_segment({
        "in": 0.0, "out": round(min(end, seconds), 2), "phase": "move", "technique": "",
        "quality": 0.4, "tier": "connector" if end < 1.8 else ("action" if end < 3.8 else "hero"),
    }, default_source="fallback") for end in ends]


USE_CLIP = "auto"

_OUT_ROLES = frozenset({"peak", "exit", "impact"})
_IN_ROLES = frozenset({"enter", "peak", "impact"})
HIGH_SPECIFICITY_MOTIFS = frozenset({
    "eyes_closeup",
    "chains_ribbons",
    "blade_arc",
    "flame_fire",
    "grin_smile",
    "hands_gesture",
    "mouth_open",
    "silhouette_moon",
    "energy_beam",
})
VISION_MATCH_MOTIFS = frozenset({
    "eyes_closeup",
    "chains_ribbons",
    "grin_smile",
    "hands_gesture",
    "silhouette_moon",
})
GENERIC_LOCAL_MOTIFS = frozenset({"portrait_face", "blade_arc"})


def _clip_enabled(tracks=None):
    """Return True when CLIP embeddings should contribute to join scoring."""
    if isinstance(USE_CLIP, bool):
        return USE_CLIP
    if USE_CLIP == "auto":
        if not tracks:
            return False
        return any(bool((tr or {}).get("vectors")) for tr in tracks)
    return bool(USE_CLIP)


def _clip_enabled_pair(left_track, right_track):
    """Return True when CLIP embeddings should be scored for a specific pair."""
    if isinstance(USE_CLIP, bool):
        return USE_CLIP
    if USE_CLIP == "auto":
        return bool((left_track or {}).get("vectors")) and bool((right_track or {}).get("vectors"))
    return bool(USE_CLIP)


def _norm_motifs(seg):
    raw = (seg or {}).get("motifs")
    if isinstance(raw, (list, tuple, set, frozenset)):
        return frozenset(str(m).strip().lower() for m in raw if str(m).strip())
    return frozenset()


def _has_nonzero_eoh(eoh):
    return bool(eoh) and any(float(v) != 0.0 for v in eoh)


def clip_repeat_penalty(clip_count, pool_n, unused_fraction, duration=60.0):
    """Steep reuse cost used by search() and Phase 1 freshness tests."""
    clip_count = int(clip_count or 0)
    pool_n = int(pool_n or 0)
    unused_fraction = float(unused_fraction or 0.0)
    if clip_count <= 0:
        return 0.0
    repeat = 14.0 * clip_count
    if pool_n >= 12:
        if unused_fraction >= 0.25:
            repeat = max(repeat, 65.0 * clip_count)
        if clip_count >= 2 and pool_n >= 20:
            repeat = max(repeat, 140.0 * (clip_count - 1) * max(1.0, pool_n / 20.0))
    if duration <= 20.0 and pool_n >= 12:
        repeat = max(repeat, 55.0 * clip_count)
    return repeat


def _motif_bonus_and_shared(left_motifs, right_motifs, gap):
    if not left_motifs or not right_motifs:
        return 0.0, ()
    shared = tuple(sorted(left_motifs & right_motifs))
    if not shared or gap >= 0.22:
        return 0.0, shared
    hi_count = sum(1 for m in shared if m in HIGH_SPECIFICITY_MOTIFS)
    if hi_count >= 2:
        bonus = -18.0
    elif len(shared) >= 2 and hi_count == 1:
        bonus = -15.0
    else:
        bonus = -12.0
    return bonus, shared


def _extract_luma_rgb(feat, look_override=None):
    """Return (y_or_None, rgb_tuple_or_None) from optional look dict or feat[5] metadata."""
    if isinstance(look_override, dict):
        y = look_override.get("y")
        y_val = float(y) if y is not None else None
        if all(look_override.get(k) is not None for k in ("r", "g", "b")):
            rgb_val = (float(look_override["r"]), float(look_override["g"]), float(look_override["b"]))
        elif isinstance(look_override.get("rgb"), (list, tuple)) and len(look_override["rgb"]) >= 3:
            rgb_val = tuple(float(v) for v in look_override["rgb"][:3])
        else:
            rgb_val = None
        return y_val, rgb_val
    if isinstance(feat, (list, tuple)) and len(feat) > 5 and isinstance(feat[5], dict):
        cam = feat[5]
        y = cam.get("_y")
        y_val = float(y) if y is not None else None
        rgb = cam.get("_rgb")
        rgb_val = tuple(float(v) for v in rgb[:3]) if isinstance(rgb, (list, tuple)) and len(rgb) >= 3 else None
        return y_val, rgb_val
    return None, None


def _luma_rgb_diffs(out_feat, in_feat, out_look=None, in_look=None):
    """Return (luma_diff_or_None, rgb_diff_or_None) between outgoing and incoming features."""
    out_y, out_rgb = _extract_luma_rgb(out_feat, out_look)
    in_y, in_rgb = _extract_luma_rgb(in_feat, in_look)
    luma_diff = abs(out_y - in_y) if (out_y is not None and in_y is not None) else None
    if out_rgb is not None and in_rgb is not None:
        rgb_diff = (abs(out_rgb[0] - in_rgb[0]) + abs(out_rgb[1] - in_rgb[1]) + abs(out_rgb[2] - in_rgb[2])) / 3.0
    else:
        rgb_diff = None
    return luma_diff, rgb_diff


def _match_cut_score_from_feats(out_feat, in_feat, gap, shared_motifs, use_clip,
                                g_cost=None, e_cost=None, clip_sim=None,
                                out_look=None, in_look=None):
    out_mv, out_mag, _out_sc, out_cx, out_cy, out_cam, _out_hold, out_v, out_grid, out_eoh = out_feat
    in_mv, in_mag, _in_sc, in_cx, in_cy, in_cam, _in_hold, in_v, in_grid, in_eoh = in_feat

    scale_sim = max(0.0, min(1.0, 1.0 - gap / 0.35))
    frame_dist = abs(out_cx - in_cx) + abs(out_cy - in_cy)
    pos_sim = max(0.0, min(1.0, 1.0 - frame_dist / 0.60))
    geom_sim = 0.55 * scale_sim + 0.45 * pos_sim

    if out_mag < 3.0 and in_mag < 3.0:
        dir_sim = 0.55
    else:
        dir_sim = max(0.0, min(1.0, 0.5 * (cosine(out_mv, in_mv) + 1.0)))

    total_w = 0.25 + 0.15
    acc = 0.25 * geom_sim + 0.15 * dir_sim

    has_grid = bool(out_grid and in_grid)
    if has_grid:
        gc = g_cost if g_cost is not None else fg_grid_cost(out_grid, in_grid)
        g_sim = max(0.0, min(1.0, 1.0 - gc))
        total_w += 0.30
        acc += 0.30 * g_sim

    has_eoh = bool(out_eoh and in_eoh)
    if has_eoh:
        ec = e_cost if e_cost is not None else eoh_cost(out_eoh, in_eoh)
        e_sim = max(0.0, min(1.0, ((1.0 - ec) - 0.68) / 0.32))
        total_w += 0.15
        acc += 0.15 * e_sim

    has_clip = bool(use_clip and out_v and in_v)
    if has_clip:
        raw_sim = clip_sim if clip_sim is not None else vector_cosine(out_v, in_v)
        c_sim = max(0.0, min(1.0, (raw_sim - 0.20) / 0.70))
        total_w += 0.38
        acc += 0.38 * c_sim

    score = acc / total_w if total_w > 0.0 else 0.0

    # Camera zoom / roll alignment nudge.
    oz, iz = out_cam.get("zoom"), in_cam.get("zoom")
    if oz is not None and iz is not None and abs(float(oz)) >= 0.8 and abs(float(iz)) >= 0.8:
        score += 0.05 if float(oz) * float(iz) > 0 else -0.05
    or_, ir = out_cam.get("roll"), in_cam.get("roll")
    if or_ is not None and ir is not None and abs(float(or_)) >= 0.8 and abs(float(ir)) >= 0.8:
        score += 0.05 if float(or_) * float(ir) > 0 else -0.05

    shared = tuple(shared_motifs or ())
    vision_shared = tuple(m for m in shared if m in VISION_MATCH_MOTIFS)
    generic_shared = tuple(m for m in shared if m in GENERIC_LOCAL_MOTIFS)
    specific_shared = tuple(
        m for m in shared if m in HIGH_SPECIFICITY_MOTIFS and m not in GENERIC_LOCAL_MOTIFS
    )
    has_motif = bool(shared and gap < 0.22)
    if vision_shared and gap < 0.14:
        score += 0.16 if len(vision_shared) >= 2 else 0.12
    elif specific_shared and gap < 0.18:
        score += 0.08
    elif has_motif and not generic_shared:
        score += 0.04
    elif generic_shared:
        # Generic local heuristics never drive a match-cut score to saturation.
        score += 0.02
    elif not (has_grid or has_eoh or has_clip):
        # Unverified metadata-free joins stay below the rapid motif-montage gate unless moving tightly.
        score *= 0.82

    if gap >= 0.28:
        score *= 0.55

    luma_diff, rgb_diff = _luma_rgb_diffs(out_feat, in_feat, out_look=out_look, in_look=in_look)
    if luma_diff is not None:
        if luma_diff >= 85.0:
            score *= 0.35
        elif luma_diff >= 55.0:
            score *= 0.58
        elif luma_diff >= 35.0:
            score *= 0.80
    if rgb_diff is not None and rgb_diff >= 75.0:
        score *= 0.72

    raw_clip = None
    if has_clip:
        raw_clip = clip_sim if clip_sim is not None else vector_cosine(out_v, in_v)
    # Cap below 1.0 unless CLIP itself confirms a real visual twin.
    if raw_clip is None or raw_clip < 0.78:
        score = min(score, 0.92)
    if generic_shared and not vision_shared:
        score = min(score, 0.84)

    return round(max(0.0, min(1.0, score)), 3)


def scale_of(sample):
    look = (sample or {}).get("look") or {}
    if "blob" in look:
        return float(look["blob"])
    if "act_fill" in look:
        return float(look["act_fill"])
    if "fg_fill" in look:
        return float(look["fg_fill"])
    if "fill" in look:
        return float(look["fill"])
    if "fill" in (sample or {}):
        return float(sample["fill"])
    return min(1.0, float(look.get("contrast") or 0) / 70.0)


def scale_gap(left_track, out_t, right_track, in_t):
    return abs(scale_of(frame_at(left_track, out_t)) - scale_of(frame_at(right_track, in_t)))


def pair_cost(left_track, out_t, right_track, in_t, out_phase="", in_phase="", left_seg=None, right_seg=None):
    """Lower is better. Scored on the frames that actually touch."""
    out_s, in_s = frame_at(left_track, out_t), frame_at(right_track, in_t)
    use_clip = _clip_enabled_pair(left_track, right_track)
    out_feat = _sample_feat(out_s, left_track, out_t, _OUT_ROLES, use_clip)
    in_feat = _sample_feat(in_s, right_track, in_t, _IN_ROLES, use_clip)
    overlap = tag_jaccard(left_track, right_track)
    tag_cost = (1.0 - overlap) if overlap is not None else 0.0
    out_motifs = _norm_motifs(left_seg)
    in_motifs = _norm_motifs(right_seg)
    cost, _gap, _stopped, _match_score, _shared = _pair_metrics(
        out_feat, in_feat, out_phase, in_phase, tag_cost, use_clip,
        out_motifs=out_motifs, in_motifs=in_motifs,
    )
    return cost


def match_cut_score(left_track, out_t, right_track, in_t, left_seg=None, right_seg=None):
    """Return 0.0..1.0 summarizing how strongly this join reads as a match cut."""
    out_s, in_s = frame_at(left_track, out_t), frame_at(right_track, in_t)
    use_clip = _clip_enabled_pair(left_track, right_track)
    out_feat = _sample_feat(out_s, left_track, out_t, _OUT_ROLES, use_clip)
    in_feat = _sample_feat(in_s, right_track, in_t, _IN_ROLES, use_clip)
    gap = abs(out_feat[2] - in_feat[2])
    out_motifs = _norm_motifs(left_seg)
    in_motifs = _norm_motifs(right_seg)
    shared = tuple(sorted(out_motifs & in_motifs)) if (out_motifs and in_motifs) else ()
    return _match_cut_score_from_feats(out_feat, in_feat, gap, shared, use_clip)


def _pair_metrics(out_feat, in_feat, out_phase, in_phase, tag_cost, use_clip,
                  out_motifs=(), in_motifs=(), out_look=None, in_look=None):
    """Compute (flow_cost, gap, stopped, match_score, shared_motifs) from precomputed frame features."""
    out_mag, in_mag = out_feat[1], in_feat[1]
    if out_mag < 3 and in_mag < 3:
        direction = 0.0
    else:
        direction = 28 * (1 - cosine(out_feat[0], in_feat[0]))
    speed = abs(out_mag - in_mag) * 0.4
    framing = 22 * (abs(out_feat[3] - in_feat[3]) + abs(out_feat[4] - in_feat[4]))
    out_cam, in_cam = out_feat[5], in_feat[5]
    out_cmag = math.hypot(float(out_cam.get("dx", 0.0)), float(out_cam.get("dy", 0.0)))
    in_cmag = math.hypot(float(in_cam.get("dx", 0.0)), float(in_cam.get("dy", 0.0)))
    cam = 0.0 if (out_cmag < 0.5 and in_cmag < 0.5) else 20 * (1 - cosine(out_cam, in_cam))
    gap = abs(out_feat[2] - in_feat[2])
    # Relax scale penalty for dynamic orbits/projectiles, keep strong guard against static reaction jumps.
    scale_cost = 18 * gap + (30 if (gap >= 0.18 and (in_mag < 8 or out_mag < 8)) else 0)
    cost = direction + speed + framing + cam + scale_cost
    # A moving action that lands on a held frame stops dead. That is the flying shot into a close-up.
    stopped = out_mag >= 12 and (in_feat[6] or in_mag < 4)
    if stopped:
        cost += 22
    if gap < 0.18 and out_phase in {"impact", "follow", "clash"} and in_phase in {"impact", "follow", "clash", "effects"}:
        # The hit, then the debris. The background may change. The action finishes.
        cost -= 8
    g_cost = None
    if out_feat[8] and in_feat[8]:
        g_cost = fg_grid_cost(out_feat[8], in_feat[8])
        cost += 14.0 * g_cost
        if g_cost <= 0.22:
            cost -= 6.0
    e_cost = None
    if out_feat[9] and in_feat[9]:
        e_cost = eoh_cost(out_feat[9], in_feat[9])
        cost += 8.0 * e_cost
        if e_cost <= 0.20:
            cost -= 4.0
    oz, iz = out_cam.get("zoom"), in_cam.get("zoom")
    if oz is not None and iz is not None:
        oz_f, iz_f = float(oz), float(iz)
        if abs(oz_f) >= 0.8 and abs(iz_f) >= 0.8:
            cost += -5.0 if oz_f * iz_f > 0 else 6.0
    or_, ir = out_cam.get("roll"), in_cam.get("roll")
    if or_ is not None and ir is not None:
        or_f, ir_f = float(or_), float(ir)
        if abs(or_f) >= 0.8 and abs(ir_f) >= 0.8:
            cost += -5.0 if or_f * ir_f > 0 else 4.0
    m_bonus, shared_motifs = _motif_bonus_and_shared(out_motifs, in_motifs, gap)
    cost += m_bonus
    clip_sim = None
    if use_clip and out_feat[7] and in_feat[7]:
        clip_sim = vector_cosine(out_feat[7], in_feat[7])
        cost += 10.0 * (1.0 - clip_sim)
        if clip_sim >= 0.80:
            cost -= 8.0
    luma_diff, rgb_diff = _luma_rgb_diffs(out_feat, in_feat, out_look=out_look, in_look=in_look)
    if luma_diff is not None and luma_diff >= 45.0:
        cost += min(32.0, 10.0 + 0.35 * (luma_diff - 45.0))
    if rgb_diff is not None:
        cost += 10.0 * min(1.0, rgb_diff / 90.0)
    cost += tag_cost
    m_score = _match_cut_score_from_feats(
        out_feat, in_feat, gap, shared_motifs, use_clip,
        g_cost=g_cost, e_cost=e_cost, clip_sim=clip_sim,
        out_look=out_look, in_look=in_look,
    )
    # A clean join is a bonus, so the search will take it. A broken join stays expensive,
    # which is what keeps a long action from being chopped up to manufacture cuts.
    return cost - 16, gap, stopped, m_score, shared_motifs


def _sample_feat(sample, track, when, roles, use_clip):
    look = (sample or {}).get("look") or {}
    mv = travel(sample)
    # Enforce shot_bounds so CLIP lookups never leak across internal scene cuts!
    bounds = (sample or {}).get("shot_bounds")
    if bounds is None and isinstance(track, dict) and when is not None:
        cuts = sorted(float(c) for c in ((track.get("card") or {}).get("cuts") or ()))
        if cuts:
            lo = max((c for c in cuts if c <= float(when)), default=0.0)
            hi = min((c for c in cuts if c > float(when)), default=float(track.get("seconds") or 1e9))
            bounds = (lo, hi)
    vec = nearest_fg_vector(track, when, roles, shot_bounds=bounds) if use_clip else None
    raw_cam = (sample or {}).get("camera") or {}
    cam_feat = {"dx": raw_cam.get("dx", 0), "dy": raw_cam.get("dy", 0)}
    if "zoom" in raw_cam and raw_cam["zoom"] is not None:
        cam_feat["zoom"] = float(raw_cam["zoom"])
    if "roll" in raw_cam and raw_cam["roll"] is not None:
        cam_feat["roll"] = float(raw_cam["roll"])
    if "y" in look and look["y"] is not None:
        cam_feat["_y"] = float(look["y"])
    if all(k in look and look[k] is not None for k in ("r", "g", "b")):
        cam_feat["_rgb"] = (float(look["r"]), float(look["g"]), float(look["b"]))
    grid = look.get("fg_grid") or None
    raw_eoh = look.get("eoh")
    eoh = raw_eoh if _has_nonzero_eoh(raw_eoh) else None
    return (
        mv,
        float(mv.get("mag") or 0),
        scale_of(sample),
        look.get("act_cx", look.get("fg_cx", look.get("cx", 0.5))),
        look.get("act_cy", look.get("fg_cy", look.get("cy", 0.5))),
        cam_feat,
        bool((sample or {}).get("hold")),
        vec,
        grid,
        eoh,
    )


_VFLIP_ALLOW_TERMS = frozenset({
    "falling", "fall", "dive", "diving", "airborne", "abstract",
    "abstract_effects", "vertical_dive", "upside_down",
})
_NO_BOUNCE_TERMS = frozenset({
    "dialogue", "talking", "talking_head", "walking", "walk", "speech",
    "lip_sync", "screaming_reaction", "reaction",
})
_TRANSFORM_PRIORS = {
    "identity": 0.0,
    "hflip": 1.5,
    "reframe_base": 2.0,
    "reframe_scale_slope": 8.0,
    "reverse": 5.5,
    "bounce_tail": 4.5,
    "vflip": 6.5,
}


def _neg0(val):
    v = -float(val or 0.0)
    return 0.0 if v == 0.0 else v


def _mirror_coord(val):
    return round(1.0 - float(val), 6)


def _flip_fg_grid_h(grid):
    """Flip each 4-column row of a 4x3 fg_grid horizontally: [c3, c2, c1, c0]."""
    if not isinstance(grid, (list, tuple)):
        return grid
    if len(grid) == 12:
        out = []
        for r in range(3):
            row = grid[r * 4:(r + 1) * 4]
            out.extend([list(c) if isinstance(c, (list, tuple)) else c for c in reversed(row)])
        return out
    return [list(c) if isinstance(c, (list, tuple)) else c for c in reversed(grid)]


def _flip_fg_grid_v(grid):
    """Flip the 3 rows of a 4x3 fg_grid vertically: [row2, row1, row0]."""
    if not isinstance(grid, (list, tuple)):
        return grid
    if len(grid) == 12:
        out = []
        for r in (2, 1, 0):
            row = grid[r * 4:(r + 1) * 4]
            out.extend([list(c) if isinstance(c, (list, tuple)) else c for c in row])
        return out
    return [list(c) if isinstance(c, (list, tuple)) else c for c in reversed(grid)]


def _flip_eoh_mirror(eoh):
    """Mirror eye.py's 8-bin Sobel orientation histogram under horizontal or vertical reflection.

    In eye.py: angle = atan2(gy, gx) % pi, bin = int(angle * 8 / pi) % 8.
    Under either x -> -x or y -> -y, interior angles a in (0, pi) map to (pi - a),
    whose bin center (k + 0.5) * pi / 8 maps to (7 - k + 0.5) * pi / 8 (bin 7 - k).
    """
    if not isinstance(eoh, (list, tuple)):
        return eoh
    return list(reversed(eoh))


def _transform_cam_dict(cam, negate_dx=False, negate_dy=False, negate_zoom=False, negate_roll=False):
    out = dict(cam or {})
    if negate_dx and "dx" in out and out["dx"] is not None:
        out["dx"] = _neg0(out["dx"])
    if negate_dy and "dy" in out and out["dy"] is not None:
        out["dy"] = _neg0(out["dy"])
    if negate_zoom and "zoom" in out and out["zoom"] is not None:
        out["zoom"] = _neg0(out["zoom"])
    if negate_roll and "roll" in out and out["roll"] is not None:
        out["roll"] = _neg0(out["roll"])
    return out


def transform_feat_hflip(feat, vec_hflip=None):
    """O(1) horizontal-flip algebra on a feature tuple, signature dict, or sample dict."""
    if feat is None:
        return None
    if isinstance(feat, dict):
        out = dict(feat)
        if "dx" in out and out["dx"] is not None:
            out["dx"] = _neg0(out["dx"])
        for key in ("cx", "fg_cx", "act_cx", "br_cx"):
            if key in out and out[key] is not None:
                out[key] = _mirror_coord(out[key])
        if isinstance(out.get("fg_grid"), (list, tuple)):
            out["fg_grid"] = _flip_fg_grid_h(out["fg_grid"])
        if isinstance(out.get("eoh"), (list, tuple)):
            out["eoh"] = _flip_eoh_mirror(out["eoh"])
        if out.get("fg_vector_hflip") is not None:
            orig_vec = out.get("fg_vector")
            out["fg_vector"] = out["fg_vector_hflip"]
            if orig_vec is not None:
                out["fg_vector_hflip"] = orig_vec
        for cam_key in ("camera", "cam"):
            if isinstance(out.get(cam_key), dict):
                out[cam_key] = _transform_cam_dict(out[cam_key], negate_dx=True, negate_roll=True)
        if isinstance(out.get("fg"), dict):
            fg = dict(out["fg"])
            if "cx" in fg and fg["cx"] is not None:
                fg["cx"] = _mirror_coord(fg["cx"])
            out["fg"] = fg
        if isinstance(out.get("glow"), dict):
            gl = dict(out["glow"])
            if "br_cx" in gl and gl["br_cx"] is not None:
                gl["br_cx"] = _mirror_coord(gl["br_cx"])
            out["glow"] = gl
        for mv_key in ("move", "subject"):
            if isinstance(out.get(mv_key), dict):
                mv = dict(out[mv_key])
                if "dx" in mv and mv["dx"] is not None:
                    mv["dx"] = _neg0(mv["dx"])
                out[mv_key] = mv
        if isinstance(out.get("look"), dict):
            out["look"] = transform_feat_hflip(out["look"])
        return out

    mv, mag, scale, cx, cy, cam_feat, hold, vec, grid, eoh = feat
    mv_out = dict(mv or {})
    if "dx" in mv_out:
        mv_out["dx"] = _neg0(mv_out["dx"])
    cam_out = _transform_cam_dict(cam_feat, negate_dx=True, negate_roll=True)
    vec_out = vec_hflip if vec_hflip is not None else vec
    grid_out = _flip_fg_grid_h(grid) if grid is not None else None
    eoh_out = _flip_eoh_mirror(eoh) if eoh is not None else None
    return (mv_out, mag, scale, _mirror_coord(cx), cy, cam_out, hold, vec_out, grid_out, eoh_out)


def transform_feat_vflip(feat):
    """O(1) vertical-flip algebra on a feature tuple, signature dict, or sample dict."""
    if feat is None:
        return None
    if isinstance(feat, dict):
        out = dict(feat)
        if "dy" in out and out["dy"] is not None:
            out["dy"] = _neg0(out["dy"])
        for key in ("cy", "fg_cy", "act_cy", "br_cy"):
            if key in out and out[key] is not None:
                out[key] = _mirror_coord(out[key])
        if isinstance(out.get("fg_grid"), (list, tuple)):
            out["fg_grid"] = _flip_fg_grid_v(out["fg_grid"])
        if isinstance(out.get("eoh"), (list, tuple)):
            out["eoh"] = _flip_eoh_mirror(out["eoh"])
        for cam_key in ("camera", "cam"):
            if isinstance(out.get(cam_key), dict):
                out[cam_key] = _transform_cam_dict(out[cam_key], negate_dy=True, negate_roll=True)
        if isinstance(out.get("fg"), dict):
            fg = dict(out["fg"])
            if "cy" in fg and fg["cy"] is not None:
                fg["cy"] = _mirror_coord(fg["cy"])
            out["fg"] = fg
        if isinstance(out.get("glow"), dict):
            gl = dict(out["glow"])
            if "br_cy" in gl and gl["br_cy"] is not None:
                gl["br_cy"] = _mirror_coord(gl["br_cy"])
            out["glow"] = gl
        for mv_key in ("move", "subject"):
            if isinstance(out.get(mv_key), dict):
                mv = dict(out[mv_key])
                if "dy" in mv and mv["dy"] is not None:
                    mv["dy"] = _neg0(mv["dy"])
                out[mv_key] = mv
        if isinstance(out.get("look"), dict):
            out["look"] = transform_feat_vflip(out["look"])
        return out

    mv, mag, scale, cx, cy, cam_feat, hold, vec, grid, eoh = feat
    mv_out = dict(mv or {})
    if "dy" in mv_out:
        mv_out["dy"] = _neg0(mv_out["dy"])
    cam_out = _transform_cam_dict(cam_feat, negate_dy=True, negate_roll=True)
    grid_out = _flip_fg_grid_v(grid) if grid is not None else None
    eoh_out = _flip_eoh_mirror(eoh) if eoh is not None else None
    return (mv_out, mag, scale, cx, _mirror_coord(cy), cam_out, hold, vec, grid_out, eoh_out)


def _negate_sig_motion(sig):
    out = dict(sig or {})
    if "dx" in out and out["dx"] is not None:
        out["dx"] = _neg0(out["dx"])
    if "dy" in out and out["dy"] is not None:
        out["dy"] = _neg0(out["dy"])
    for cam_key in ("camera", "cam"):
        if isinstance(out.get(cam_key), dict):
            out[cam_key] = _transform_cam_dict(
                out[cam_key], negate_dx=True, negate_dy=True, negate_zoom=True, negate_roll=True,
            )
    for mv_key in ("move", "subject"):
        if isinstance(out.get(mv_key), dict):
            mv = dict(out[mv_key])
            if "dx" in mv and mv["dx"] is not None:
                mv["dx"] = _neg0(mv["dx"])
            if "dy" in mv and mv["dy"] is not None:
                mv["dy"] = _neg0(mv["dy"])
            out[mv_key] = mv
    return out


def _unit_duration(unit):
    if not isinstance(unit, dict):
        return 0.0
    if "in" in unit and "out" in unit:
        return max(0.0, float(unit["out"]) - float(unit["in"]))
    if "core_in" in unit and "core_out" in unit:
        return max(0.0, float(unit["core_out"]) - float(unit["core_in"]))
    return 0.0


def transform_unit_reverse(unit):
    """O(1) time-reversal transform on an eligible atomic action unit (can_reverse=True, <= 2.2 s)."""
    if not isinstance(unit, dict) or not unit.get("can_reverse"):
        return None
    dur = _unit_duration(unit)
    if dur > 2.2 + 1e-6:
        return None
    out = dict(unit)
    enter_sig = unit.get("enter_sig")
    exit_sig = unit.get("exit_sig")
    out["enter_sig"] = _negate_sig_motion(exit_sig) if isinstance(exit_sig, dict) else exit_sig
    out["exit_sig"] = _negate_sig_motion(enter_sig) if isinstance(enter_sig, dict) else enter_sig
    return out


def _as_feat_tuple(feat_or_sig):
    if isinstance(feat_or_sig, dict):
        return _sig_to_feat(feat_or_sig, use_clip=bool(feat_or_sig.get("fg_vector")))
    return feat_or_sig


def _warp_fg_grid_reframe(grid, scale, rx, ry):
    """Analytically resample a 4x3 fg_grid under zoom `scale` centered at `(rx, ry)`."""
    if not isinstance(grid, (list, tuple)) or len(grid) != 12:
        return grid
    out = []
    inv_s = 1.0 / max(1.0, float(scale))
    for row in range(3):
        oy = (row + 0.5) / 3.0
        sy = ry + (oy - 0.5) * inv_s
        s_row = min(2, max(0, int(sy * 3.0)))
        for col in range(4):
            ox = (col + 0.5) / 4.0
            sx = rx + (ox - 0.5) * inv_s
            s_col = min(3, max(0, int(sx * 4.0)))
            cell = grid[s_row * 4 + s_col]
            out.append(list(cell) if isinstance(cell, (list, tuple)) else cell)
    return out


def _extract_glow(feat_or_sig, glow_override=None):
    if isinstance(glow_override, dict):
        return glow_override
    if isinstance(feat_or_sig, dict):
        if isinstance(feat_or_sig.get("glow"), dict):
            return feat_or_sig["glow"]
        if "br_cx" in feat_or_sig or "br_area" in feat_or_sig:
            return feat_or_sig
    return None


def solve_reframe(out_feat, in_feat, match_score=None, out_motifs=(), in_motifs=(),
                  use_clip=True, out_glow=None, in_glow=None):
    """Analytically solve edge-safe (reframe_scale <= 1.38, reframe_x, reframe_y) to align Clip B onto Clip A.

    Returns ``(transform_dict, transformed_in_feat)`` when eligible, else ``None``.
    """
    if out_feat is None or in_feat is None:
        return None
    out_t = _as_feat_tuple(out_feat)
    in_t = _as_feat_tuple(in_feat)
    out_mv, _out_mag, out_sc, out_cx, out_cy, _out_cam, _out_h, out_v, out_grid, out_eoh = out_t
    in_mv, _in_mag, in_sc, in_cx, in_cy, _in_cam, _in_h, in_v, in_grid, in_eoh = in_t
    out_sc = float(out_sc or 0.0)
    in_sc = float(in_sc or 0.0)
    gap = abs(out_sc - in_sc)

    shared = tuple(sorted(set(out_motifs or ()) & set(in_motifs or ())))
    clip_flag = bool(use_clip and out_v and in_v)
    m_score = float(match_score) if match_score is not None else _match_cut_score_from_feats(
        out_t, in_t, gap, shared, clip_flag,
    )
    clip_sim = max(0.0, float(vector_cosine(out_v, in_v))) if clip_flag else 0.0
    grid_sim = max(0.0, 1.0 - fg_grid_cost(out_grid, in_grid)) if (out_grid and in_grid) else 0.0
    motif_sim = 1.0 if shared else 0.0

    og = _extract_glow(out_feat, out_glow)
    ig = _extract_glow(in_feat, in_glow)
    glow_match = False
    glow_sim = 0.0
    if og and ig and float(og.get("br_area", 0.0)) >= 0.004 and float(ig.get("br_area", 0.0)) >= 0.004:
        dh = abs(int(og.get("br_hue", 0)) - int(ig.get("br_hue", 0)))
        if dh > 6:
            dh = 12 - dh
        glow_sim = max(0.0, 1.0 - dh / 4.0)
        glow_match = dh <= 2

    if max(m_score, clip_sim, grid_sim, motif_sim, glow_sim) < 0.50:
        return None

    if glow_match:
        x_a = float(og.get("br_cx", out_cx))
        y_a = float(og.get("br_cy", out_cy))
        x_b = float(ig.get("br_cx", in_cx))
        y_b = float(ig.get("br_cy", in_cy))
    else:
        x_a, y_a = float(out_cx), float(out_cy)
        x_b, y_b = float(in_cx), float(in_cy)

    dx = abs(x_a - x_b)
    dy = abs(y_a - y_b)
    pos_dist = math.hypot(dx, dy)
    max_axis = max(dx, dy)
    pos_ok = (0.06 <= max_axis <= 0.24) or (0.06 <= pos_dist <= 0.24)
    scale_ok = (0.08 <= gap <= 0.25)
    if not (pos_ok or scale_ok) or max_axis > 0.30:
        return None

    s_x = 1.0
    if x_b > x_a + 1e-6 and x_b < 0.999:
        s_x = (1.0 - x_a) / (1.0 - x_b)
    elif x_b < x_a - 1e-6 and x_b > 0.001:
        s_x = x_a / x_b

    s_y = 1.0
    if y_b > y_a + 1e-6 and y_b < 0.999:
        s_y = (1.0 - y_a) / (1.0 - y_b)
    elif y_b < y_a - 1e-6 and y_b > 0.001:
        s_y = y_a / y_b

    s_sc = 1.0
    if scale_ok and out_sc > in_sc + 1e-4:
        s_sc = (out_sc / max(0.05, in_sc)) ** 0.5 if in_sc >= 0.04 else (1.0 + gap)

    req_s = max(s_x, s_y, s_sc)
    if req_s <= 1.005:
        return None
    s = round(min(1.38, max(1.0, req_s)), 3)
    if s <= 1.005:
        return None

    half = 0.5 / s
    raw_rx = x_b - (x_a - 0.5) / s
    raw_ry = y_b - (y_a - 0.5) / s
    lo_c = math.ceil(half * 10000.0) / 10000.0
    hi_c = math.floor((1.0 - half) * 10000.0) / 10000.0
    if lo_c > hi_c:
        lo_c = hi_c = 0.5
    rx = max(lo_c, min(hi_c, round(raw_rx, 4)))
    ry = max(lo_c, min(hi_c, round(raw_ry, 4)))

    tx = {
        "reframe_scale": s,
        "reframe_x": rx,
        "reframe_y": ry,
    }
    if glow_match:
        tx["reframe_target"] = "glow"

    new_cx = round(max(0.0, min(1.0, 0.5 + s * (float(in_cx) - rx))), 4)
    new_cy = round(max(0.0, min(1.0, 0.5 + s * (float(in_cy) - ry))), 4)
    new_sc = min(1.0, round(in_sc * (s * s), 4)) if in_sc > 0.0 else in_sc
    new_grid = _warp_fg_grid_reframe(in_grid, s, rx, ry) if in_grid is not None else None

    if isinstance(in_feat, dict):
        out_dict = dict(in_feat)
        if isinstance(out_dict.get("fg"), dict):
            fg = dict(out_dict["fg"])
            fg["cx"] = new_cx
            fg["cy"] = new_cy
            fg["blob"] = new_sc
            out_dict["fg"] = fg
        for k in ("cx", "fg_cx", "act_cx"):
            if k in out_dict:
                out_dict[k] = new_cx
        for k in ("cy", "fg_cy", "act_cy"):
            if k in out_dict:
                out_dict[k] = new_cy
        if isinstance(out_dict.get("glow"), dict):
            gl = dict(out_dict["glow"])
            gl["br_cx"] = round(max(0.0, min(1.0, 0.5 + s * (float(gl.get("br_cx", 0.5)) - rx))), 4)
            gl["br_cy"] = round(max(0.0, min(1.0, 0.5 + s * (float(gl.get("br_cy", 0.5)) - ry))), 4)
            out_dict["glow"] = gl
        if new_grid is not None:
            out_dict["fg_grid"] = new_grid
        return tx, out_dict

    new_feat = (
        dict(in_mv),
        in_t[1],
        new_sc,
        new_cx,
        new_cy,
        dict(_in_cam),
        _in_h,
        in_v,
        new_grid,
        in_eoh,
    )
    return tx, new_feat


def _unit_terms(unit):
    terms = set()
    if not isinstance(unit, dict):
        return terms
    for field in ("motifs", "tags"):
        for item in unit.get(field) or ():
            s = str(item).strip().lower()
            if s:
                terms.add(s)
    for sig_key in ("enter_sig", "exit_sig"):
        sig = unit.get(sig_key) or {}
        for item in sig.get("motifs") or ():
            s = str(item).strip().lower()
            if s:
                terms.add(s)
    for text_key in ("action", "moment_action"):
        val = str(unit.get(text_key) or "").lower()
        for tok in val.replace("-", " ").replace(",", " ").split():
            if tok:
                terms.add(tok)
    return terms


def _allows_bounce_tail(left_unit):
    if not isinstance(left_unit, dict):
        return False
    if left_unit.get("in_place_jitter") or left_unit.get("action_type") == "reaction_hold":
        return False
    terms = _unit_terms(left_unit)
    if terms & _NO_BOUNCE_TERMS:
        return False
    if left_unit.get("can_reverse") or left_unit.get("can_bounce"):
        return True
    if left_unit.get("can_reverse") is False:
        return left_unit.get("action_type") == "closeup_motif" and bool(terms & {"hands_gesture", "gesture", "hand"})
    return left_unit.get("action_type") in {
        "melee_clash", "closeup_motif", "projectile_orb", "sakuga_camera", "impact_burst",
    }


_VFLIP_BLOCK_TERMS = frozenset({
    "hud_screen", "text", "title", "logo", "credits", "subtitles", "subtitle", "ui", "caption",
})


def _vflip_eligible(unit):
    if not isinstance(unit, dict):
        return False
    if unit.get("in_place_jitter") or unit.get("action_type") == "reaction_hold":
        return False
    terms = _unit_terms(unit)
    if terms & _VFLIP_BLOCK_TERMS:
        return False
    if unit.get("allow_vflip") is True:
        return True
    if unit.get("action_type") == "abstract_effects":
        return True
    return bool(terms & _VFLIP_ALLOW_TERMS)


def eval_bounce_tail(left_unit, right_unit, tracks=None):
    """Evaluate reversing the final 0.25-0.42 s of left_unit when opposing right_unit's entry.

    Returns ``{"transform": {"bounce_tail_s": ...}, "out_sig": ..., "out_feat": ...}`` or ``None``.
    """
    if not _allows_bounce_tail(left_unit) or not isinstance(right_unit, dict):
        return None
    dur = _unit_duration(left_unit)
    if dur > 0.0 and dur < 0.50:
        return None

    exit_sig = left_unit.get("exit_sig") or {}
    enter_sig = right_unit.get("enter_sig") or {}
    out_mv = {"dx": float(exit_sig.get("dx", 0.0)), "dy": float(exit_sig.get("dy", 0.0)), "mag": float(exit_sig.get("mag", 0.0))}
    in_mv = {"dx": float(enter_sig.get("dx", 0.0)), "dy": float(enter_sig.get("dy", 0.0)), "mag": float(enter_sig.get("mag", 0.0))}

    if out_mv["mag"] < 1.0 and tracks is not None:
        cid = left_unit.get("clip")
        tr = tracks.get(cid) if isinstance(tracks, dict) else (
            next((t for t in tracks if isinstance(t, dict) and t.get("clip") == cid), None)
            if isinstance(tracks, (list, tuple)) else None
        )
        if tr:
            out_mv = travel(frame_at(tr, float(left_unit.get("out", 0.0))))

    out_mag = float(out_mv.get("mag") or 0.0)
    if out_mag < 14.0:
        return None
    if cosine(out_mv, in_mv) >= -0.35:
        return None

    max_tail = min(0.42, dur * 0.45) if dur > 0.0 else 0.42
    if max_tail < 0.25:
        return None
    bounce_s = round(max(0.25, min(max_tail, 0.35 if dur <= 0.0 else dur * 0.35)), 3)

    bounced_sig = _negate_sig_motion(exit_sig) if exit_sig else {
        "dx": _neg0(out_mv.get("dx", 0.0)),
        "dy": _neg0(out_mv.get("dy", 0.0)),
        "mag": out_mag,
    }
    bounced_feat = _sig_to_feat(bounced_sig, use_clip=False)
    return {
        "bounce_tail_s": bounce_s,
        "transform": {"bounce_tail_s": bounce_s},
        "out_sig": bounced_sig,
        "out_feat": bounced_feat,
    }


def _negate_feat_motion(feat):
    mv, mag, scale, cx, cy, cam_feat, hold, vec, grid, eoh = feat
    mv_out = dict(mv or {})
    mv_out["dx"] = _neg0(mv_out.get("dx", 0.0))
    mv_out["dy"] = _neg0(mv_out.get("dy", 0.0))
    cam_out = _transform_cam_dict(cam_feat, negate_dx=True, negate_dy=True, negate_zoom=True, negate_roll=True)
    return (mv_out, mag, scale, cx, cy, cam_out, hold, vec, grid, eoh)


def best_transform_for_pair(left_unit, right_unit, out_feat, in_feat, out_phase="", in_phase="",
                            tag_cost=0.0, use_clip=False, out_motifs=(), in_motifs=(),
                            embed_source_right=None, shot_bounds_right=None, tracks=None,
                            pre_hflip=None, pre_rev=None, pre_vflip=None,
                            allows_bounce=None, vflip_ok=None, use_pre=False,
                            blocked_transforms=()):
    """Evaluate identity, hflip, reframe, reverse, bounce_tail, and vflip; return (transform, metrics)."""
    left_unit = left_unit or {}
    right_unit = right_unit or {}
    blocked = set(blocked_transforms or ())
    if out_feat is None:
        out_feat = _sig_to_feat(left_unit.get("exit_sig"), use_clip=use_clip)
    else:
        out_feat = _as_feat_tuple(out_feat)
    if in_feat is None:
        in_feat = _sig_to_feat(right_unit.get("enter_sig"), embed_source_right, shot_bounds_right, use_clip)
    else:
        in_feat = _as_feat_tuple(in_feat)

    base_cost, base_gap, base_stopped, base_match, base_shared = _pair_metrics(
        out_feat, in_feat, out_phase, in_phase, tag_cost, use_clip,
        out_motifs=out_motifs, in_motifs=in_motifs,
    )
    best_tx = None
    best_eff = base_cost
    best_raw = base_cost
    best_prior = 0.0
    best_gap = base_gap
    best_stopped = base_stopped
    best_match = base_match
    best_shared = base_shared
    best_out_feat = out_feat
    best_in_feat = in_feat

    def _consider(tx, cand_out, cand_in, prior, cand_clip=use_clip):
        nonlocal best_tx, best_eff, best_raw, best_prior, best_gap, best_stopped, best_match, best_shared
        nonlocal best_out_feat, best_in_feat
        raw_c, g, st, m_sc, sh = _pair_metrics(
            cand_out, cand_in, out_phase, in_phase, tag_cost, cand_clip,
            out_motifs=out_motifs, in_motifs=in_motifs,
        )
        eff = raw_c + prior
        if (eff < best_eff - 1e-6) or (abs(eff - best_eff) <= 1e-6 and m_sc > best_match and tx is not None):
            best_tx = tx
            best_eff = eff
            best_raw = raw_c
            best_prior = prior
            best_gap = g
            best_stopped = st
            best_match = m_sc
            best_shared = sh
            best_out_feat = cand_out
            best_in_feat = cand_in

    can_hflip = right_unit.get("can_hflip", True) and ("hflip" not in blocked)
    if can_hflip:
        if pre_hflip is not None:
            in_hflip = pre_hflip
        else:
            hflip_vec = None
            if use_clip and embed_source_right is not None:
                t_in = float(right_unit.get("in", (right_unit.get("enter_sig") or {}).get("t", 0.0)))
                hflip_vec = nearest_fg_vector(
                    embed_source_right, t_in, slack=0.45, shot_bounds=shot_bounds_right, hflip=True,
                )
            in_hflip = transform_feat_hflip(in_feat, vec_hflip=hflip_vec)
        _consider({"hflip": True}, out_feat, in_hflip, _TRANSFORM_PRIORS["hflip"])

    dx_pos = abs(float(out_feat[3]) - float(in_feat[3]))
    dy_pos = abs(float(out_feat[4]) - float(in_feat[4]))
    if "reframe" not in blocked and (max(dx_pos, dy_pos) >= 0.04 or 0.08 <= base_gap <= 0.25) and max(dx_pos, dy_pos) <= 0.30:
        out_glow = (left_unit.get("exit_sig") or {}).get("glow")
        in_glow = (right_unit.get("enter_sig") or {}).get("glow")
        ref_res = solve_reframe(
            out_feat, in_feat, match_score=base_match, out_motifs=out_motifs, in_motifs=in_motifs,
            use_clip=use_clip, out_glow=out_glow, in_glow=in_glow,
        )
        if ref_res is not None:
            ref_tx, in_ref = ref_res
            ref_prior = _TRANSFORM_PRIORS["reframe_base"] + _TRANSFORM_PRIORS["reframe_scale_slope"] * (
                float(ref_tx["reframe_scale"]) - 1.0
            )
            _consider(ref_tx, out_feat, in_ref, ref_prior)

    if "reverse" not in blocked:
        if use_pre:
            rev_in = pre_rev
        else:
            rev_unit = transform_unit_reverse(right_unit)
            rev_in = None
            if rev_unit is not None and isinstance(rev_unit.get("enter_sig"), dict):
                t_rev = float(rev_unit["enter_sig"].get("t", right_unit.get("out", 0.0)))
                rev_in = _sig_to_feat(
                    rev_unit["enter_sig"], embed_source_right, shot_bounds_right, use_clip, t_override=t_rev,
                )
        if rev_in is not None:
            _consider({"reverse": True}, out_feat, rev_in, _TRANSFORM_PRIORS["reverse"])

    bounce_allowed = ("bounce_tail" not in blocked) and (
        _allows_bounce_tail(left_unit) if allows_bounce is None else bool(allows_bounce)
    )
    if bounce_allowed and float(out_feat[1]) >= 14.0 and cosine(out_feat[0], in_feat[0]) < -0.35:
        bounce_res = eval_bounce_tail(left_unit, right_unit, tracks=tracks)
        if bounce_res is not None:
            bounced_out = _negate_feat_motion(out_feat)
            _consider(bounce_res["transform"], bounced_out, in_feat, _TRANSFORM_PRIORS["bounce_tail"])

    vf_allowed = ("vflip" not in blocked) and (
        _vflip_eligible(right_unit) if vflip_ok is None else bool(vflip_ok)
    )
    if vf_allowed:
        in_vflip = pre_vflip if pre_vflip is not None else transform_feat_vflip(in_feat)
        _consider({"vflip": True}, out_feat, in_vflip, _TRANSFORM_PRIORS["vflip"])

    metrics = {
        "cost": round(best_eff, 3),
        "raw_cost": round(best_raw, 3),
        "base_cost": round(base_cost, 3),
        "prior": round(best_prior, 3),
        "transform_lift": round(max(0.0, base_cost - best_eff), 3),
        "gap": round(best_gap, 4),
        "stopped": bool(best_stopped),
        "match_score": round(best_match, 3),
        "shared_motifs": tuple(best_shared),
        "tx_out_feat": best_out_feat,
        "tx_in_feat": best_in_feat,
    }
    return best_tx, metrics


def _clamp01(val):
    return max(0.0, min(1.0, float(val)))


def _hue_dist_12(h_a, h_b):
    dh = abs(int(h_a) - int(h_b))
    return 12 - dh if dh > 6 else dh


_WHIPLASH_PAIRS = frozenset({
    ("vibrant_day", "dark_moody"),
    ("dark_moody", "vibrant_day"),
    ("warm_fire", "cool_cyan"),
    ("cool_cyan", "warm_fire"),
    ("vibrant_day", "monochrome"),
    ("monochrome", "vibrant_day"),
})
_CAUSE_PAIRS = {
    ("windup", "strike_slash"): -4.0,
    ("strike_slash", "impact_blast"): -4.5,
    ("windup", "impact_blast"): -3.0,
    ("airborne_rise", "airborne_fall"): -4.5,
    ("airborne_fall", "landing_crouch"): -4.5,
    ("airborne_rise", "landing_crouch"): -3.0,
    ("eye_reveal", "eye_reveal"): -5.0,
    ("eye_reveal", "grin_pose"): -6.0,
    ("grin_pose", "eye_reveal"): -5.0,
    ("chase_dash", "chase_dash"): -3.0,
    ("strike_slash", "strike_slash"): -2.0,
}
_CAUSE_TRIPLES = {
    ("windup", "strike_slash", "impact_blast"): -8.0,
    ("airborne_rise", "airborne_fall", "landing_crouch"): -9.0,
}


def _seg_key_class(seg):
    key = (seg or {}).get("key_class")
    if key:
        return str(key)
    sig = (seg or {}).get("enter_sig") or {}
    if sig.get("key_class"):
        return str(sig["key_class"])
    r = float((seg or {}).get("r", sig.get("r", 80.0)) or 80.0)
    g = float((seg or {}).get("g", sig.get("g", 90.0)) or 90.0)
    b = float((seg or {}).get("b", sig.get("b", 110.0)) or 110.0)
    from .eye import palette_from_mean_rgb
    return palette_from_mean_rgb(r, g, b)["key_class"]


def cluster_clip_palettes(tracks):
    """Count key_class labels across tracks / link units / samples."""
    counts = {}
    for track in tracks or []:
        units = track.get("link_units") or []
        labels = []
        for unit in units:
            if unit.get("key_class"):
                labels.append(str(unit["key_class"]))
        if not labels:
            for sample in track.get("samples") or []:
                look = sample.get("look") or {}
                if look.get("key_class"):
                    labels.append(str(look["key_class"]))
                elif "r" in look:
                    from .eye import palette_from_mean_rgb
                    labels.append(palette_from_mean_rgb(look.get("r", 0), look.get("g", 0), look.get("b", 0))["key_class"])
        if not labels:
            labels.append("cool_cyan")
        # One vote per clip using the majority label, plus raw unit votes.
        maj = {}
        for lab in labels:
            maj[lab] = maj.get(lab, 0) + 1
            counts[lab] = counts.get(lab, 0) + 1
        winner = max(maj, key=maj.get)
        counts[winner] = counts.get(winner, 0) + 1
    return counts


def assign_phrase_palette_affinity(phrases, palette_counts):
    """Assign each musical phrase a target key_class from the pool's actual clusters."""
    available = [k for k, n in sorted((palette_counts or {}).items(), key=lambda kv: (-kv[1], kv[0])) if n > 0]
    if not available:
        available = ["cool_cyan", "warm_fire", "dark_moody"]
    n = max(1, len(phrases or []))
    assigned = []
    openers = [k for k in ("dark_moody", "cool_cyan", "monochrome") if k in available] or available
    mids = [k for k in ("warm_fire", "vibrant_day") if k in available] or available
    climax = [k for k in ("warm_fire", "vibrant_day", "cool_cyan") if k in available] or available
    for i, phrase in enumerate(phrases or [{"start": 0.0, "end": 1.0}]):
        frac = i / max(1, n - 1) if n > 1 else 0.0
        is_drop = bool(phrase.get("is_drop")) or phrase.get("mode") in {"flurry", "ride"}
        if is_drop or frac >= 0.72:
            target = climax[i % len(climax)]
        elif frac >= 0.38:
            target = mids[i % len(mids)]
        else:
            target = openers[i % len(openers)]
        assigned.append({
            "start": float(phrase.get("start", 0.0)),
            "end": float(phrase.get("end", 0.0)),
            "target": target,
            "mode": phrase.get("mode"),
            "is_drop": bool(phrase.get("is_drop")),
        })
    return assigned


def _palette_chain_reward(run):
    run = int(run)
    if 3 <= run <= 5:
        return -(5.0 + (run - 3) * 2.0)  # -5, -7, -9
    if run == 2:
        return -2.0
    return 0.0


def palette_chain_increment(prev_run, next_run):
    """Incremental palette-chain cost when extending a same-key run.

    Shot 6+ returns 0.0 so the previous -9.0 reward is not unwound into a +9.0 cliff.
    """
    nxt = int(next_run)
    prev = int(prev_run)
    if nxt > 5:
        return 0.0
    return _palette_chain_reward(nxt) - _palette_chain_reward(prev)


def palette_join_cost(last_key, cur_key, chain_len, phrase_boundary=False, bridged=False,
                      target_affinity=None):
    """Whiplash penalty and 3-5 shot color-chain reward. Negative is a reward."""
    cost = 0.0
    last_key = str(last_key or "")
    cur_key = str(cur_key or "")
    if last_key and cur_key and last_key != cur_key:
        if (last_key, cur_key) in _WHIPLASH_PAIRS and not phrase_boundary and not bridged:
            cost += 14.0
        elif not phrase_boundary and not bridged:
            cost += 4.0
    if last_key and cur_key and last_key == cur_key:
        cost += _palette_chain_reward(int(chain_len) + 1)
    if target_affinity and cur_key == target_affinity:
        cost -= 3.0
    elif target_affinity and cur_key and cur_key != target_affinity and not bridged:
        cost += 1.5
    return cost


def cause_effect_chain_bonus(prev_roles, cur_role, phrase_mode=None, snare_montage=False):
    """Reward cause-and-effect / gravity / eye chains. Negative is a reward."""
    if not cur_role:
        return 0.0
    roles = [r for r in (prev_roles or ()) if r]
    bonus = 0.0
    if roles:
        pair = (roles[-1], cur_role)
        bonus += _CAUSE_PAIRS.get(pair, 0.0)
        if snare_montage and pair[0] in {"eye_reveal", "grin_pose"} and pair[1] in {"eye_reveal", "grin_pose"}:
            bonus -= 4.0  # pair already negative; extra toward -10 total with triple/snare
        if len(roles) >= 2:
            triple = (roles[-2], roles[-1], cur_role)
            bonus += _CAUSE_TRIPLES.get(triple, 0.0)
            if snare_montage and triple[0] == "eye_reveal" and triple[2] in {"eye_reveal", "grin_pose"}:
                bonus -= 2.0
    if snare_montage and cur_role in {"eye_reveal", "grin_pose"} and roles and roles[-1] in {"eye_reveal", "grin_pose"}:
        # Ensure the named -10.0 snare eye/grin reward is reachable.
        if bonus > -10.0:
            bonus = -10.0
    return bonus


def directional_momentum_bonus(chain_len, same_dir):
    """Reward sustained 3-4 shot directional momentum runs."""
    if not same_dir:
        return 0.0
    n = int(chain_len)
    if 3 <= n <= 4:
        return -6.0 - (n - 3) * 1.5
    if n == 2:
        return -2.5
    if n >= 5:
        return -3.0
    return 0.0


def join_directional_momentum(chain_dir, chain_len, in_dir, out_dir, pacing="action"):
    """Score directional continuation for a join.

    ``in_dir`` must already be post-transform, including hflip. Returns
    ``(momentum_cost, next_chain_len, next_chain_dir)`` where ``momentum_cost``
    is the negative reward from :func:`directional_momentum_bonus`.
    """
    next_chain_len = 1 if out_dir else 0
    next_chain_dir = out_dir or ""
    momentum = 0.0
    if pacing != "emotional" and chain_dir and in_dir == chain_dir:
        cand_len = int(chain_len) + 1
        momentum = directional_momentum_bonus(cand_len, True)
        if out_dir == chain_dir:
            next_chain_len = cand_len
    return momentum, next_chain_len, next_chain_dir


def plan_join_transition(out_feat, in_feat, transform=None, match_score=0.0, gap=0.0,
                         mark=None, phrase_mode="action", portals=None,
                         out_glow=None, in_glow=None, out_t=None, shared_motifs=()):
    """Jointly select the transition and target anchor_xy for a pair of transformed cut features.

    Returns ``(transition_name, cost_offset, anchor_xy)`` where ``cost_offset`` is added to
    the join's flow cost inside beam search (e.g. ``-14.0`` offsets a ``+20`` wide->CU jump for
    ``whip_zoom_in`` when ``gap >= 0.18``).
    """
    out_t_feat = _as_feat_tuple(out_feat)
    in_t_feat = _as_feat_tuple(in_feat)
    out_mv, out_mag, out_sc, out_cx, out_cy, out_cam, _out_hold, out_v, _og_grid, _oe = out_t_feat
    in_mv, in_mag, in_sc, in_cx, in_cy, in_cam, in_hold, in_v, _ig_grid, _ie = in_t_feat
    out_sc = float(out_sc or 0.0)
    in_sc = float(in_sc or 0.0)
    out_cx = float(out_cx if out_cx is not None else 0.5)
    out_cy = float(out_cy if out_cy is not None else 0.5)
    in_cx = float(in_cx if in_cx is not None else 0.5)
    in_cy = float(in_cy if in_cy is not None else 0.5)
    out_mag = float(out_mag or 0.0)
    in_mag = float(in_mag or 0.0)
    m_score = float(match_score or 0.0)
    gap_val = float(gap) if gap else abs(out_sc - in_sc)

    shared = tuple(shared_motifs or ())
    if not shared and isinstance(out_feat, dict) and isinstance(in_feat, dict):
        om = set(out_feat.get("motifs") or ())
        im = set(in_feat.get("motifs") or ())
        shared = tuple(sorted(om & im))
    vision_shared = tuple(m for m in shared if m in VISION_MATCH_MOTIFS)
    clip_sim = vector_cosine(out_v, in_v) if (out_v and in_v) else None

    og = _extract_glow(out_feat, out_glow)
    ig = _extract_glow(in_feat, in_glow)
    glow_strong = bool(
        og and ig
        and float(og.get("br_area", 0.0)) >= 0.005
        and float(ig.get("br_area", 0.0)) >= 0.005
    )
    glow_aligned = False
    glow_anchor = (0.5, 0.5)
    if glow_strong:
        og_cx = float(og.get("br_cx", out_cx))
        og_cy = float(og.get("br_cy", out_cy))
        ig_cx = float(ig.get("br_cx", in_cx))
        ig_cy = float(ig.get("br_cy", in_cy))
        if isinstance(transform, dict):
            if transform.get("hflip") and in_glow is not None and not isinstance(in_feat, dict):
                ig_cx = 1.0 - ig_cx
            if transform.get("vflip") and in_glow is not None and not isinstance(in_feat, dict):
                ig_cy = 1.0 - ig_cy
            if transform.get("reframe_scale"):
                s = float(transform["reframe_scale"])
                rx = float(transform.get("reframe_x", 0.5))
                ry = float(transform.get("reframe_y", 0.5))
                proj_x = _clamp01(0.5 + s * (ig_cx - rx))
                proj_y = _clamp01(0.5 + s * (ig_cy - ry))
                if (abs(og_cx - proj_x) + abs(og_cy - proj_y)) < (abs(og_cx - ig_cx) + abs(og_cy - ig_cy)):
                    ig_cx, ig_cy = proj_x, proj_y
        dh = _hue_dist_12(og.get("br_hue", 0), ig.get("br_hue", 0))
        gdist = abs(og_cx - ig_cx) + abs(og_cy - ig_cy)
        glow_aligned = (dh <= 2) and (gdist <= 0.30)
        glow_anchor = (
            round(_clamp01(0.5 * (og_cx + ig_cx)), 4),
            round(_clamp01(0.5 * (og_cy + ig_cy)), 4),
        )

    if isinstance(transform, dict) and transform.get("reframe_target") == "glow" and glow_strong:
        return "glow_match", -7.0, glow_anchor

    luma_diff, rgb_diff = _luma_rgb_diffs(out_t_feat, in_t_feat)
    luma_ok = (luma_diff is None or luma_diff < 45.0)
    g_cost = None
    e_cost = None
    out_grid = out_t_feat[8] if len(out_t_feat) > 8 else None
    in_grid = in_t_feat[8] if len(in_t_feat) > 8 else None
    out_eoh = out_t_feat[9] if len(out_t_feat) > 9 else None
    in_eoh = in_t_feat[9] if len(in_t_feat) > 9 else None
    if out_grid and in_grid:
        g_cost = fg_grid_cost(out_grid, in_grid)
    if out_eoh and in_eoh:
        e_cost = eoh_cost(out_eoh, in_eoh)
    frame_dist = abs(out_cx - in_cx) + abs(out_cy - in_cy)
    visual_converge = (
        g_cost is not None and e_cost is not None
        and g_cost <= 0.24 and e_cost <= 0.22
        and luma_diff is not None and luma_diff < 32.0
        and rgb_diff is not None and rgb_diff < 38.0
    )
    motif_converge = bool(vision_shared) and gap_val < 0.14 and frame_dist < 0.22
    match_verified = (
        (clip_sim is not None and clip_sim >= 0.78)
        or visual_converge
        or motif_converge
    )
    if m_score >= 0.80 and luma_ok and match_verified:
        anchor = (
            round(_clamp01(0.5 * (out_cx + in_cx)), 4),
            round(_clamp01(0.5 * (out_cy + in_cy)), 4),
        )
        # Cap the hard-match bonus so directional whips, zooms, spins, glow, and
        # verified portals can still win on joins that are not true visual twins.
        return "match", -8.0, anchor

    if glow_strong and glow_aligned:
        return "glow_match", -7.0, glow_anchor

    if portals:
        portal_map = {
            "dark_portal": "luma_portal_dark",
            "bright_portal": "luma_portal_bright",
            "silhouette_wipe": "silhouette_wipe",
        }
        best_portal = None
        for cue in portals:
            if not isinstance(cue, dict):
                continue
            try:
                sc = float(cue.get("score") or 0.0)
            except (TypeError, ValueError):
                continue
            if sc < 0.65:
                continue
            ck = str(cue.get("kind") or "").strip().lower()
            tr_name = portal_map.get(ck)
            if not tr_name:
                continue
            if out_t is not None and ("t" in cue or "end" in cue):
                try:
                    c_start = float(cue.get("t", out_t))
                    c_end = float(cue.get("end", c_start))
                except (TypeError, ValueError):
                    continue
                if c_end < float(out_t) - 1.2 or c_start > float(out_t) + 0.3:
                    continue
            if best_portal is None or sc > best_portal[0]:
                ax = cue.get("anchor_xy") or (0.5, 0.5)
                try:
                    ax_t = (round(_clamp01(ax[0]), 4), round(_clamp01(ax[1]), 4))
                except (TypeError, ValueError, IndexError):
                    ax_t = (0.5, 0.5)
                best_portal = (sc, tr_name, ax_t)
        if best_portal is not None:
            return best_portal[1], -6.0, best_portal[2]

    scale_diff = in_sc - out_sc
    if scale_diff >= 0.14 and 0.15 <= in_cx <= 0.85 and 0.15 <= in_cy <= 0.85 and in_sc >= 0.15:
        zi_off = -14.0 if gap_val >= 0.18 else -4.5
        return "whip_zoom_in", zi_off, (round(_clamp01(in_cx), 4), round(_clamp01(in_cy), 4))

    if (-scale_diff) >= 0.14 and 0.15 <= out_cx <= 0.85 and 0.15 <= out_cy <= 0.85 and out_sc >= 0.15:
        zo_off = -10.0 if gap_val >= 0.18 else -4.5
        return "whip_zoom_out", zo_off, (round(_clamp01(out_cx), 4), round(_clamp01(out_cy), 4))

    or_, ir = out_cam.get("roll"), in_cam.get("roll")
    if or_ is not None and ir is not None:
        try:
            or_f, ir_f = float(or_), float(ir)
        except (TypeError, ValueError):
            or_f = ir_f = 0.0
        if abs(or_f) >= 0.8 and abs(ir_f) >= 0.8 and or_f * ir_f > 0.0:
            return ("spin_cw" if (or_f + ir_f) >= 0.0 else "spin_ccw"), -4.5, (0.5, 0.5)

    ox, oy = float((out_mv or {}).get("dx") or 0.0), float((out_mv or {}).get("dy") or 0.0)
    ix, iy = float((in_mv or {}).get("dx") or 0.0), float((in_mv or {}).get("dy") or 0.0)
    stopped = out_mag >= 12.0 and (in_hold or in_mag < 4.0)
    if out_mag >= 8.0 and in_mag >= 8.0 and cosine(out_mv, in_mv) >= 0.35:
        dx, dy = ox + ix, oy + iy
        if abs(dx) >= abs(dy) and abs(dx) >= 1.5:
            return ("whip_left" if dx < 0 else "whip_right"), -4.5, (0.5, 0.5)
        if abs(dy) >= 1.5:
            return ("whip_up" if dy < 0 else "whip_down"), -4.5, (0.5, 0.5)
    elif out_mag >= 10.0 and in_mag >= 8.0 and (
        (abs(ox) >= 2.0 and abs(ix) >= 2.0 and ox * ix < 0.0)
        or (abs(oy) >= 2.0 and abs(iy) >= 2.0 and oy * iy < 0.0)
    ):
        if abs(ix) >= abs(iy) and abs(ox) >= 2.0 and ox * ix < 0.0:
            return ("whip_right" if ix < 0 else "whip_left"), -4.5, (0.5, 0.5)
        if abs(oy) >= 2.0 and oy * iy < 0.0:
            return ("whip_down" if iy < 0 else "whip_up"), -4.5, (0.5, 0.5)
    elif max(out_mag, in_mag) >= 12.0 and not stopped and (abs(ox + ix) + abs(oy + iy)) >= 4.0:
        dx, dy = ox + ix, oy + iy
        whip_dir = (
            ("whip_left" if dx < 0 else "whip_right")
            if abs(dx) >= abs(dy)
            else ("whip_up" if dy < 0 else "whip_down")
        )
        return whip_dir, -4.5, (0.5, 0.5)

    if isinstance(mark, dict) and mark.get("in_breath") and phrase_mode != "emotional":
        return "breath_blackout", -5.5, (0.5, 0.5)
    if isinstance(mark, dict) and float(mark.get("drop") or 0.0) >= 0.45:
        if phrase_mode == "emotional":
            return "cam_shake_soft", -4.0, (0.5, 0.5)
        drop_anchor = (round(_clamp01(in_cx), 4), round(_clamp01(in_cy), 4))
        if max(out_mag, in_mag) >= 16.0:
            return "fisheye_punch", -5.0, drop_anchor
        return "cam_shake_hard", -4.0, (0.5, 0.5)
    if max(out_mag, in_mag) >= 18.0 and gap_val >= 0.12 and phrase_mode != "emotional":
        return "displace_warp", -3.5, (
            round(_clamp01(0.5 * (out_cx + in_cx)), 4),
            round(_clamp01(0.5 * (out_cy + in_cy)), 4),
        )
    if gap_val >= 0.18 or stopped:
        return ("dissolve" if phrase_mode == "emotional" else "blur_dissolve"), 0.0, (0.5, 0.5)
    return "cut", 0.0, (0.5, 0.5)


def beat_bonus(when, marks, phase, mark_times=None):
    """A kick is worth more than a weak beat. Sustained motion barely notices either."""
    if not marks:
        return 0.0
    if mark_times is not None and len(mark_times) == len(marks):
        idx = bisect_left(mark_times, when)
        if idx == 0:
            mark = marks[0]
        elif idx >= len(mark_times):
            mark = marks[-1]
        elif abs(mark_times[idx - 1] - when) <= abs(mark_times[idx] - when):
            mark = marks[idx - 1]
        else:
            mark = marks[idx]
    else:
        mark = min(marks, key=lambda item: abs(item["t"] - when))
    dist = abs(mark["t"] - when)
    if dist > 0.12:
        return 0.0
    accent = float(mark.get("accent") or 0)
    if float(mark.get("drop") or 0) >= 0.45:
        weight = 8.5
    elif mark.get("kick"):
        weight = 6.0
    elif mark.get("bar") or accent >= 0.75:
        weight = 3.5
    else:
        weight = 1.2
    if phase in {"follow", "windup"}:
        weight *= 0.35
    return weight * (1 - dist / 0.12)


def _duration_cost(play, quality, phase, short_streak, phrase_mode=None, is_anchor=False,
                   pacing=None, match_score=0.0, snare_near=False,
                   link_quality=0.0, coherent_travel=0.5, in_place_jitter=False):
    """Regularize clip durations: preserve emotional pacing, calibrate kinetic cadence."""
    cost = 0.0
    if is_anchor:
        if play < 1.2:
            cost += 10.0 * (1.2 - play)
        return cost
    if pacing == "emotional":
        if 0.38 <= play <= 0.75 and match_score >= 0.72 and (phrase_mode == "flurry" or snare_near):
            return -4.0
        if play < 0.75:
            if quality >= 0.68 and phase == "impact":
                cost += 2.5 if phrase_mode == "flurry" else 4.0
            else:
                cost += 12.0 + (0.75 - play) * 20.0
        elif play < 1.15 and phrase_mode != "flurry":
            cost += 2.0
        streak_limit = 4 if phrase_mode == "flurry" else 2
        if play < 1.15 and short_streak >= streak_limit:
            cost += 7.0 * (short_streak - streak_limit + 1)
        return cost

    # Kinetic / flow cadence calibrated to inspiration/ edits.
    strong_link = (
        link_quality >= 0.55
        or match_score >= 0.55
        or (quality >= 0.62 and not in_place_jitter)
    )
    if 0.38 <= play <= 0.75 and match_score >= 0.72 and (phrase_mode == "flurry" or snare_near):
        return -4.0

    if phrase_mode == "flurry":
        if 0.50 <= play <= 1.35:
            if strong_link or snare_near:
                cost -= 3.5
            elif play < 0.72:
                cost += 3.0
        elif play < 0.50:
            cost += 10.0 + (0.50 - play) * 22.0
        elif play > 1.85:
            cost += (play - 1.85) * 7.5
    else:
        if 0.50 <= play < 0.75:
            if strong_link:
                cost += 0.0 if snare_near else 1.5
            else:
                cost += 9.0 + (0.75 - play) * 18.0
        elif play < 0.50:
            cost += 13.0 + (0.50 - play) * 24.0
        elif phrase_mode in (None, "action", "build") and 1.10 <= play <= 2.40 and not in_place_jitter:
            cost -= 2.5

    streak_limit = 6 if phrase_mode == "flurry" else 3
    if play < 0.90 and short_streak >= streak_limit:
        cost += 6.0 * (short_streak - streak_limit + 1)

    if in_place_jitter and play > 1.2:
        cost += (play - 1.2) * 14.0
    if play > 2.6 and (in_place_jitter or coherent_travel < 0.55):
        cost += (play - 2.6) * 8.0
    ride_cap = 4.6 if (phrase_mode == "ride" and coherent_travel >= 0.55 and not in_place_jitter) else 4.2
    if play > ride_cap:
        cost += (play - ride_cap) * 12.0
    return cost


def _phrase_pacing_cost(state_t, play, quality, phrase, has_heroes, snapped_boundary,
                        drop_times=(), match_score=0.0,
                        coherent_travel=0.5, in_place_jitter=False, link_quality=0.0, pacing=None):
    """Guide per-second duration balance from musical phrase mode with flow-first escape hatches."""
    if not phrase:
        return 0.0
    mode = phrase.get("mode")
    if pacing == "emotional" and mode in (None, "action"):
        return 0.0
    phrase_end = float(phrase["end"])
    phrase_remain = max(0.0, phrase_end - state_t)
    end_t = state_t + play
    cost = 0.0
    strong_link = link_quality >= 0.50 or quality >= 0.55 or match_score >= 0.60

    if mode == "flurry":
        if 0.50 <= play <= 1.35:
            cost -= (5.5 if strong_link else 4.0) * play
        elif 1.35 < play <= 1.85:
            cost -= 2.0 * play
        elif play > 1.85:
            cost += (play - 1.85) * 9.0
    elif mode in (None, "action"):
        if 1.10 <= play <= 2.40 and not in_place_jitter:
            cost -= 3.5 * play
        elif 0.55 <= play < 1.10 and strong_link:
            cost -= 2.2 * play
        elif play > 2.8 and (in_place_jitter or coherent_travel < 0.55):
            cost += (play - 2.8) * 7.5
    elif mode == "ride":
        can_ride = (coherent_travel >= 0.55) and (not in_place_jitter)
        if can_ride and has_heroes:
            if 2.4 <= play <= 4.2 and quality >= 0.45:
                cost -= 10.0 * play
            elif 4.2 < play <= 4.8 and quality >= 0.45:
                cost -= 6.0 * play
            elif 1.6 <= play < 2.4 and quality >= 0.45:
                cost -= 2.0 * play
            elif play > 4.8:
                cost += (play - 4.8) * 10.0
            elif play < 1.8 and phrase_remain >= 2.8:
                cost += 26.0
        elif can_ride and 2.2 <= play <= 4.2:
            cost -= 4.2 * play
        elif play > 4.6:
            cost += (play - 4.6) * 10.0
        elif (not can_ride) and play > 2.0:
            cost += (play - 2.0) * 11.0
        if has_heroes and (not can_ride) and play < 1.8 and phrase_remain >= 2.8:
            cost += 8.0
    elif mode == "build":
        if 1.10 <= play <= 2.40:
            cost -= 4.0 * play
        elif 2.40 < play <= 2.90 and coherent_travel >= 0.55 and not in_place_jitter:
            cost -= 1.8 * play
        elif play > 2.90:
            cost += (play - 2.90) * 6.5
        elif play < 0.80:
            cost += 6.0
    elif mode == "breather":
        if 1.6 <= play <= 3.6:
            cost -= 3.5 * play
        elif play < 1.0:
            cost += 6.5

    # Strongly reward landing cuts dead-on a musical phrase / drop boundary, and penalize
    # sleeping straight through a major beat drop without cutting on it.
    hit_drop = any(abs(end_t - dt) <= 0.10 for dt in drop_times)
    hit_end = abs(end_t - phrase_end) <= 0.10
    if hit_drop:
        cost -= 18.0
    elif snapped_boundary or hit_end:
        cost -= 8.0
    if any(state_t < dt - 0.35 and end_t > dt + 0.14 for dt in drop_times):
        cost += 22.0
    return cost


def _snare_near(when, snare_times, tol=0.14):
    if not snare_times:
        return False
    idx = bisect_left(snare_times, when)
    if idx < len(snare_times) and abs(snare_times[idx] - when) <= tol:
        return True
    if idx > 0 and abs(snare_times[idx - 1] - when) <= tol:
        return True
    return False


def _force_user_cut(state_t, play, src_dur, remain, duration, user_cuts, phrase_mode=None, min_rate=0.72):
    """Land the current shot on the next user-marked transition when the clip can reach it."""
    if not user_cuts:
        return play, src_dur, None, False
    min_play = 0.38 if phrase_mode == "flurry" else 0.40
    nxt = next((stamp for stamp in user_cuts if stamp > state_t + min_play - 1e-6), None)
    if nxt is None:
        return play, src_dur, None, False
    target_play = min(remain, nxt - state_t)
    if target_play < min_play:
        return play, src_dur, None, False
    end_t = state_t + play
    if abs(end_t - nxt) <= 0.08:
        return play, src_dur, None, True
    # Crossing the marker: shorten onto it.
    if end_t > nxt + 0.08:
        if src_dur + 0.02 >= target_play:
            return round(target_play, 4), round(min(src_dur, target_play), 4), 1.0, True
        rate = src_dur / max(0.05, target_play)
        if min_rate <= rate <= 1.38:
            return round(target_play, 4), src_dur, round(rate, 4), True
        return play, src_dur, None, False
    # Ending just shy of the marker: stretch onto it when the clip can cover the gap.
    if nxt - end_t <= 0.32 and target_play <= remain + 0.02:
        if src_dur + 0.05 >= target_play:
            return round(target_play, 4), round(min(src_dur, target_play), 4), 1.0, True
        rate = src_dur / max(0.05, target_play)
        if min_rate <= rate <= 1.0:
            return round(target_play, 4), src_dur, round(rate, 4), True
    return play, src_dur, None, False


def _crosses_user_cut(state_t, play, user_cuts):
    end_t = state_t + play
    return any(state_t + 0.12 < stamp < end_t - 0.12 for stamp in user_cuts or [])


def _build_snap_targets(marks, phrases, duration, snares=None, risers=None, sub_beats=None, cuts=None):
    """Collect musical cut targets (drops, phrase boundaries, breaths, snares, kicks, downbeats, 8ths)."""
    targets = []
    for stamp in cuts or []:
        t = float(stamp)
        if 0.4 < t <= duration + 0.02:
            targets.append((t, 18.0, True, "user"))
    drop_starts = {round(float(ph["start"]), 3) for ph in (phrases or []) if ph.get("is_drop")}
    for ph in phrases or []:
        end_t = float(ph["end"])
        if 0.5 < end_t <= duration + 0.02:
            is_next_drop = any(abs(end_t - ds) <= 0.08 for ds in drop_starts)
            targets.append((end_t, 14.5 if is_next_drop else 11.0, True, "drop" if is_next_drop else "phrase"))
    for r in risers or []:
        if not isinstance(r, dict):
            continue
        bs = r.get("breath_start")
        if bs is None:
            continue
        try:
            t = float(bs)
        except (TypeError, ValueError):
            continue
        if 0.4 < t <= duration + 0.02 and not any(abs(t - b[0]) <= 0.05 for b in targets):
            targets.append((t, 12.0, True, "breath"))
    for item in snares or []:
        try:
            if isinstance(item, dict):
                t = float(item.get("t", 0.0))
                strength = float(item.get("strength", 0.0))
            else:
                t = float(item[0])
                strength = float(item[1])
        except (TypeError, ValueError, IndexError):
            continue
        if strength < 0.50 or not (0.4 < t <= duration + 0.02):
            continue
        if any(abs(t - b[0]) <= 0.05 for b in targets):
            continue
        targets.append((t, 8.5 + 2.0 * min(1.0, strength), False, "snare"))
    for mark in marks or []:
        t = float(mark["t"])
        if t <= 0.4 or t > duration + 0.02:
            continue
        if any(abs(t - b[0]) <= 0.06 for b in targets):
            continue
        accent = float(mark.get("accent") or 0)
        drop_s = float(mark.get("drop") or 0)
        if drop_s >= 0.45:
            targets.append((t, 13.0 + drop_s * 1.5, True, "drop"))
        elif mark.get("kick") and accent >= 0.72:
            targets.append((t, 6.5 + accent * 2.0, False, "kick"))
        elif mark.get("bar") and accent >= 0.55:
            targets.append((t, 5.0 + accent, False, "bar"))
        elif mark.get("kick"):
            targets.append((t, 5.5 + accent * 1.5, False, "kick"))
        else:
            targets.append((t, 3.8 + accent, False, "beat"))
    for sb in sub_beats or []:
        if not isinstance(sb, dict) or sb.get("kind") != "eighth":
            continue
        try:
            t = float(sb.get("t", 0.0))
        except (TypeError, ValueError):
            continue
        if not (0.4 < t <= duration + 0.02):
            continue
        if any(abs(t - b[0]) <= 0.05 for b in targets):
            continue
        targets.append((t, 2.8, False, "eighth"))
    targets.sort(key=lambda item: item[0])
    return targets


def _elastic_snap(state_t, dur, remain, duration, targets, target_times, allow_elastic,
                  phrase_mode=None, min_elastic_speed=0.85):
    """Snap a segment's natural out-point to a nearby strong kick or phrase drop via gentle speed scaling.

    Returns (play, source_dur, planned_speed, snapped_boundary).
    source_dur is ALWAYS <= dur so the clip never overruns its natural visual handles.
    When Flowframes interpolation is enabled, ``min_elastic_speed`` can widen down to
    ``0.60`` for short clips (<= 2.5s) so they slow down cleanly to hit a beat.
    """
    min_play = 0.38 if phrase_mode == "flurry" else 0.40
    if dur > remain + 0.05:
        if remain < min_play:
            return None
        # If the natural segment fits the remaining timeline at <= 1.38x speed, compress cleanly
        # instead of chopping the follow-through!
        if allow_elastic and dur / remain <= 1.38:
            rate = round(dur / remain, 4)
            return remain, dur, rate, True
        return remain, remain, 1.0, abs((state_t + remain) - duration) <= 0.12

    min_snap_dur = 0.38 if phrase_mode == "flurry" else 0.65
    if not allow_elastic or not targets or dur < min_snap_dur:
        return dur, dur, 1.0, False

    natural_end = state_t + dur
    idx = bisect_left(target_times, natural_end)
    # Already within ~1.5 frames (0.06s) of a strong target -> keep crisp pure 1.0x!
    for check in (idx - 1, idx):
        if 0 <= check < len(targets) and abs(targets[check][0] - natural_end) <= 0.06:
            tkind = targets[check][3] if len(targets[check]) >= 4 else ""
            if tkind == "eighth" and phrase_mode != "flurry":
                continue
            return dur, dur, 1.0, targets[check][2]

    # In 'ride' phrases, avoid over-compressing hero shots onto intermediate kicks.
    max_speed = 1.25 if (phrase_mode == "ride" and dur >= 3.6) else 1.38
    # Only allow deep beat-matching slow-downs (< 0.85x) on short clips (<= 2.5s) to protect disk/VRAM caps.
    min_speed = max(0.55, min(0.85, float(min_elastic_speed)))
    if dur > 2.5:
        min_speed = max(min_speed, 0.85)
    floor_play = 0.38 if phrase_mode == "flurry" else 0.55
    lo_t = state_t + max(floor_play, dur / max_speed)
    hi_t = min(duration, state_t + dur / min_speed)
    if hi_t < lo_t:
        return dur, dur, 1.0, False

    i0 = bisect_left(target_times, lo_t)
    best = None
    for j in range(i0, len(targets)):
        entry_t = targets[j]
        t_cand, weight, is_bound = entry_t[0], entry_t[1], entry_t[2]
        tkind = entry_t[3] if len(entry_t) >= 4 else ""
        if t_cand > hi_t + 1e-6:
            break
        if tkind == "eighth" and phrase_mode != "flurry":
            continue
        play_cand = t_cand - state_t
        if play_cand < floor_play:
            continue
        speed_cand = dur / play_cand
        if not (min_speed <= speed_cand <= max_speed):
            continue
        # Retime onto beats/snares/kicks even for modest speed pulls so post-snap
        # cuts stay inside a 60 ms lock instead of drifting 80-250 ms off-grid.
        dev = abs(speed_cand - 1.0)
        dist_ms = abs((state_t + play_cand) - t_cand) * 1000.0
        if not is_bound and dev < 0.025 and dist_ms > 60.0:
            continue
        score = weight - dev * 12.0
        if dist_ms <= 60.0:
            score += 2.4
        if best is None or score > best[0]:
            best = (score, play_cand, round(speed_cand, 4), is_bound, tkind)

    if best is not None and (
        best[3]
        or best[0] >= 2.6
        or (phrase_mode == "flurry" and best[4] == "eighth" and best[0] >= 1.2)
        or abs((state_t + best[1]) - natural_end) <= 0.18
    ):
        play_out = round(best[1], 4)
        # Keep the snapped out-point on the chosen target; never leave a >60 ms miss
        # when a legal target was selected.
        return play_out, dur, best[2], best[3]
    # Last chance: if the natural end is within 60 ms of a strong target, keep 1.0x.
    for check in (idx - 1, idx, idx + 1):
        if 0 <= check < len(targets) and abs(targets[check][0] - natural_end) <= 0.06:
            tkind = targets[check][3] if len(targets[check]) >= 4 else ""
            if tkind == "eighth" and phrase_mode != "flurry":
                continue
            locked_play = round(targets[check][0] - state_t, 4)
            if locked_play >= floor_play:
                return locked_play, dur, round(dur / locked_play, 4) if locked_play else 1.0, targets[check][2]
    return dur, dur, 1.0, False


def excerpt_from(track, seg, source_dur):
    inn = float(seg["in"])
    sb = seg.get("shot_bounds")
    max_out = float(sb[1]) if (isinstance(sb, (list, tuple)) and len(sb) >= 2) else float(seg["out"])
    max_out = max(float(seg["out"]), min(float(track.get("seconds") or max_out), max_out))
    out = min(max_out, inn + source_dur)
    head = frame_at(track, inn + 0.04)
    tail = frame_at(track, max(inn, out - 0.04))
    enter, exit_move = travel(head), travel(tail)
    return {
        "clip": track["clip"],
        "start": round(inn, 2),
        "dur": round(max(0.35, out - inn), 3),
        "head": head.get("look") or {},
        "tail": tail.get("look") or {},
        "enter": enter,
        "exit": exit_move,
        "energy": round((float(enter.get("mag") or 0) + float(exit_move.get("mag") or 0)) / 2, 2),
        "phase": seg["phase"],
        "quality": round(float(seg.get("quality", 0.5)), 3),
        "tier": seg.get("tier") or ("connector" if source_dur < 1.8 else ("action" if source_dur < 3.8 else "hero")),
    }


def _lock_plan_to_beats(plan, duration, target_times, max_err=0.06):
    """Nudge internal cut points onto nearby beats/snares/kicks without changing total duration."""
    if not plan or not target_times:
        return plan
    target = max(1, int(round(float(duration) * FPS)))
    locked = [dict(shot) for shot in plan]
    locked[0]["start"] = 0.0
    for i in range(1, len(locked)):
        cut_t = float(locked[i].get("start") or 0.0)
        idx = bisect_left(target_times, cut_t)
        nearest = None
        nearest_d = max_err + 1.0
        for check in (idx - 1, idx):
            if 0 <= check < len(target_times):
                d = abs(float(target_times[check]) - cut_t)
                if d < nearest_d:
                    nearest_d = d
                    nearest = float(target_times[check])
        if nearest is None or nearest_d > max_err or nearest_d <= 1e-4:
            continue
        # Never nudge a climax apex anchor off its locked peak by moving either cut.
        if locked[i].get("anchor") or locked[i - 1].get("anchor"):
            continue
        prev_start = float(locked[i - 1].get("start") or 0.0)
        next_end = float(locked[i].get("end") or duration)
        if nearest - prev_start < 0.40 or next_end - nearest < 0.40:
            continue
        locked[i - 1]["end"] = round(nearest, 3)
        locked[i]["start"] = round(nearest, 3)
        prev_slot = max(0.05, locked[i - 1]["end"] - locked[i - 1]["start"])
        cur_slot = max(0.05, locked[i]["end"] - locked[i]["start"])
        prev_src = float((locked[i - 1].get("excerpt") or {}).get("dur") or prev_slot)
        cur_src = float((locked[i].get("excerpt") or {}).get("dur") or cur_slot)
        locked[i - 1]["planned_speed"] = round(prev_src / prev_slot, 4)
        locked[i]["planned_speed"] = round(cur_src / cur_slot, 4)
    # Re-quantize onto the frame grid while preserving locked cut times within 1 frame.
    cursor = 0
    for i, shot in enumerate(locked):
        want_end = target if i == len(locked) - 1 else min(target, max(cursor + 1, int(round(float(shot["end"]) * FPS))))
        shot["start"] = round(cursor / FPS, 3)
        shot["end"] = round(want_end / FPS, 3)
        cursor = want_end
    locked[0]["start"] = 0.0
    locked[-1]["end"] = round(target / FPS, 3)
    return locked


def _fit(plan, duration):
    if not plan:
        raise ValueError("Could not place any shots.")
    target = max(1, int(round(float(duration) * FPS)))
    cursor = 0
    kept = []
    for index, shot in enumerate(plan):
        planned_speed = float(shot.get("planned_speed") or 1.0)
        slot_sec = max(0.05, float(shot.get("end", 0)) - float(shot.get("start", 0)))
        room = target - cursor
        if room <= 0:
            break
        if (abs(planned_speed - 1.0) >= 0.02 or shot.get("phrase_boundary")
                or abs(slot_sec - float(shot["excerpt"]["dur"])) <= 0.04):
            # Lock directly to cumulative target frame so beat-snapped timestamps NEVER accumulate drift!
            want_end = min(target, max(cursor + 1, int(round(float(shot.get("end", 0)) * FPS))))
            legal = want_end - cursor
        else:
            legal = max(1, int(round(float(shot["excerpt"]["dur"]) * FPS)))
        last = index == len(plan) - 1 or legal >= room
        timeline = room if last else min(legal, room)
        if abs(planned_speed - 1.0) >= 0.02:
            source_sec = float(shot["excerpt"]["dur"])
            if not last and timeline < legal:
                source_sec = round(source_sec * (timeline / legal), 3)
            elif timeline > 0:
                new_rate = source_sec / (timeline / FPS)
                if 0.75 <= new_rate <= 1.50:
                    planned_speed = round(new_rate, 4)
                else:
                    planned_speed = 1.0
                    source_sec = round(min(source_sec, timeline / FPS), 3)
        else:
            source_sec = round(min(legal, room) / FPS, 3)
        nxt = dict(shot)
        nxt["excerpt"] = dict(shot["excerpt"], dur=round(max(0.35, source_sec), 3))
        nxt["planned_speed"] = planned_speed
        nxt["start"] = round(cursor / FPS, 3)
        nxt["end"] = round((cursor + timeline) / FPS, 3)
        if nxt.get("planned_apex"):
            pa = dict(nxt["planned_apex"])
            target_beat = pa.get("target_beat")
            if target_beat is not None:
                slot_len = nxt["end"] - nxt["start"]
                local_tl = float(target_beat) - nxt["start"]
                if 0.04 < local_tl < slot_len - 0.04:
                    pa["tl_apex"] = round(local_tl, 3)
            nxt["planned_apex"] = pa
        kept.append(nxt)
        cursor += timeline
        if cursor >= target:
            break
    if not kept:
        raise ValueError("Could not place any shots.")
    if cursor < target:
        kept[-1]["end"] = round(target / FPS, 3)
    kept[0]["start"] = 0.0
    kept[0]["transition"] = "cut"
    if "planned_transition" in kept[0]:
        kept[0]["planned_transition"] = "cut"
    kept[-1]["end"] = round(target / FPS, 3)
    return kept


def _nearest_mark(when, marks, mark_times):
    if not marks:
        return None
    if mark_times and len(mark_times) == len(marks):
        idx = bisect_left(mark_times, when)
        if idx == 0:
            cand = marks[0]
        elif idx >= len(mark_times):
            cand = marks[-1]
        elif abs(mark_times[idx - 1] - when) <= abs(mark_times[idx] - when):
            cand = marks[idx - 1]
        else:
            cand = marks[idx]
        return cand if abs(cand["t"] - when) <= 0.12 else None
    cand = min(marks, key=lambda item: abs(item["t"] - when))
    return cand if abs(cand["t"] - when) <= 0.12 else None


def _screen_travel_dir(feat):
    """Classify dominant screen travel direction / camera axis from a transformed feature."""
    if not feat:
        return ""
    mv, mag, _sc, _cx, _cy, cam = feat[0], float(feat[1] or 0.0), feat[2], feat[3], feat[4], feat[5]
    dx = float((mv or {}).get("dx") or 0.0)
    dy = float((mv or {}).get("dy") or 0.0)
    if mag >= 6.0 and (abs(dx) >= 1.0 or abs(dy) >= 1.0):
        if abs(dx) >= abs(dy):
            return "right" if dx > 0.0 else "left"
        return "down" if dy > 0.0 else "up"
    cam_dx = float((cam or {}).get("dx") or 0.0)
    cam_dy = float((cam or {}).get("dy") or 0.0)
    if abs(cam_dx) >= 1.2 or abs(cam_dy) >= 1.2:
        if abs(cam_dx) >= abs(cam_dy):
            return "right" if cam_dx > 0.0 else "left"
        return "down" if cam_dy > 0.0 else "up"
    cam_zoom = float((cam or {}).get("zoom") or 0.0)
    if abs(cam_zoom) >= 1.0:
        return "zoom_in" if cam_zoom > 0.0 else "zoom_out"
    return ""


def _action_diversity_cost(action_type, recent_action_types, match_score=0.0):
    """Encourage action-type alternation and penalize stacked reaction/close-up holds."""
    if not recent_action_types or not action_type:
        return 0.0
    cost = 0.0
    prev = recent_action_types[-1]
    hold_types = {"reaction_hold", "closeup_motif"}
    if action_type in hold_types:
        recent_holds = sum(1 for item in recent_action_types[-3:] if item in hold_types)
        if prev == action_type and match_score < 0.72:
            cost += 8.0
        if recent_holds >= 2 and match_score < 0.72:
            cost += 14.0 * (recent_holds - 1)
    elif action_type == prev:
        if match_score < 0.72:
            cost += 4.5
    else:
        if action_type in {"sakuga_camera", "projectile_orb", "melee_clash", "chase_run", "impact_burst"}:
            cost -= 2.5
    return cost


def _apply_tx_to_out_feat(tx, seg_in_feat, out_feat, out_glow=None):
    """Propagate clip-level transform (hflip/vflip/reverse) onto the shot's outgoing feature."""
    if not isinstance(tx, dict):
        return out_feat, out_glow
    feat = out_feat
    glow = dict(out_glow) if isinstance(out_glow, dict) else out_glow
    if tx.get("reverse") and seg_in_feat is not None:
        feat = _negate_feat_motion(seg_in_feat)
    if tx.get("hflip"):
        feat = transform_feat_hflip(feat)
        if isinstance(glow, dict):
            glow["br_cx"] = _mirror_coord(glow.get("br_cx", 0.5))
    if tx.get("vflip"):
        feat = transform_feat_vflip(feat)
        if isinstance(glow, dict):
            glow["br_cy"] = _mirror_coord(glow.get("br_cy", 0.5))
    return feat, glow


_ACTION_FRAMINGS = frozenset({"medium_action", "wide_sakuga", "impact_flash"})
_BRIDGE_TRANSITIONS = frozenset({
    "whip_zoom_out", "whip_zoom_in", "glow_match",
    "luma_portal_dark", "luma_portal_bright", "silhouette_wipe",
    "fisheye_punch", "lens_zoom", "displace_warp",
})
_LINK_TRANSITIONS = _BRIDGE_TRANSITIONS | frozenset({
    "whip_left", "whip_right", "whip_up", "whip_down", "spin_cw", "spin_ccw", "match",
    "impact_frame_bw", "impact_invert", "breath_blackout",
})


def _infer_composition_meta(seg, win=None):
    """Return (framing_class, unreadable_dark, static_reaction) preserving existing values."""
    if all(k in seg for k in ("framing_class", "unreadable_dark", "static_reaction")):
        return (
            str(seg["framing_class"] or "medium_action"),
            bool(seg["unreadable_dark"]),
            bool(seg["static_reaction"]),
        )
    jitter = bool(seg.get("in_place_jitter", False))
    coh = float(seg.get("coherent_travel", 0.5) or 0.0)
    asal = float(seg.get("action_salience", seg.get("quality", 0.5)) or 0.0)
    atype = str(seg.get("action_type") or "")
    dur = max(0.0, float(seg.get("out", 0.0)) - float(seg.get("in", 0.0)))
    if win:
        active = [c for c in win if not c.get("hold")] or win
        mean_blob = sum(float((c.get("look") or {}).get("blob", 0.0)) for c in active) / len(active)
        mean_fg_fill = sum(float((c.get("look") or {}).get("fg_fill", 0.0)) for c in active) / len(active)
        cam_travel = (
            abs(sum(float((c.get("camera") or {}).get("dx") or 0.0) for c in active) / len(active))
            + abs(sum(float((c.get("camera") or {}).get("dy") or 0.0) for c in active) / len(active))
            + abs(sum(float((c.get("camera") or {}).get("zoom") or 0.0) for c in active) / len(active))
            + abs(sum(float((c.get("camera") or {}).get("roll") or 0.0) for c in active) / len(active))
        )
        ys = [float((c.get("look") or {}).get("y", 80.0)) for c in active]
        mean_y = sum(ys) / len(ys)
        mean_contrast = sum(float((c.get("look") or {}).get("contrast", 45.0)) for c in active) / len(active)
        max_br_area = max((float((c.get("look") or {}).get("br_area", 0.0)) for c in active), default=0.0)
        mags = [float((c.get("move") or {}).get("mag", 0.0)) for c in active]
        mean_mag = sum(mags) / len(mags)
        max_mag = max(mags, default=0.0)
        luma_jump = max(ys) - min(ys)
        is_closeup = (
            (mean_blob >= 0.48 or mean_fg_fill >= 0.62)
            and cam_travel < 1.35
            and (coh < 0.45 or asal < 0.58)
        )
        if is_closeup:
            fc = "closeup_face"
        elif atype == "impact_burst" and luma_jump >= 24.0 and dur <= 1.25:
            fc = "impact_flash"
        elif mean_blob < 0.36 or cam_travel >= 1.65:
            fc = "wide_sakuga"
        else:
            fc = "medium_action"
        dark = bool(mean_y < 34.0 and mean_contrast < 42.0 and max_br_area < 0.018 and max_mag < 32.0)
        reaction = bool(
            jitter or (fc == "closeup_face" and cam_travel < 1.1 and (coh < 0.38 or mean_mag < 16.0) and atype != "impact_burst")
        )
    else:
        sig = seg.get("enter_sig") or {}
        fg = sig.get("fg") or {}
        blob = float(fg.get("blob", 0.0))
        cam = sig.get("camera") or {}
        cam_travel = (
            abs(float(cam.get("dx") or 0.0))
            + abs(float(cam.get("dy") or 0.0))
            + abs(float(cam.get("zoom") or 0.0))
            + abs(float(cam.get("roll") or 0.0))
        )
        is_closeup = (
            (blob >= 0.48 or atype in {"closeup_motif", "reaction_hold"})
            and cam_travel < 1.35
            and (coh < 0.45 or asal < 0.58)
        )
        if is_closeup:
            fc = "closeup_face"
        elif atype == "impact_burst" and dur <= 1.25:
            fc = "impact_flash"
        elif blob < 0.36 or cam_travel >= 1.65:
            fc = "wide_sakuga"
        else:
            fc = "medium_action"
        sig_y = sig.get("y")
        sig_contrast = sig.get("contrast")
        sig_mag = float(sig.get("mag", 20.0))
        dark = bool(
            sig_y is not None and sig_contrast is not None
            and float(sig_y) < 34.0 and float(sig_contrast) < 42.0 and sig_mag < 32.0
        )
        reaction = bool(
            jitter or atype == "reaction_hold"
            or (fc == "closeup_face" and cam_travel < 1.1 and (coh < 0.38 or sig_mag < 16.0))
        )
    return (
        str(seg.get("framing_class") or fc),
        bool(seg["unreadable_dark"]) if "unreadable_dark" in seg else dark,
        bool(seg["static_reaction"]) if "static_reaction" in seg else reaction,
    )


def _infer_seg_meta(seg, track_times, track_samples, seg_in, seg_out):
    """Backfill action_type, in_place_jitter, coherent_travel, composition, and transform flags."""
    has_core = bool(seg.get("enter_sig") and seg.get("action_type"))
    has_comp = all(k in seg for k in ("framing_class", "unreadable_dark", "static_reaction"))
    if has_core and has_comp:
        out = dict(seg)
        out.setdefault("key_class", _seg_key_class(out))
        out.setdefault("static_filler", bool(out.get("static_reaction")))
        out.setdefault("kinetic_role", out.get("kinetic_role"))
        out.setdefault("band_artifact_score", float(out.get("band_artifact_score") or 0.0))
        return out
    out = dict(seg)
    if track_samples and track_times:
        i_a = bisect_left(track_times, float(seg_in) - 0.05)
        i_b = bisect_left(track_times, float(seg_out) + 0.05)
        i_a = max(0, min(len(track_samples) - 1, i_a))
        i_b = max(i_a, min(len(track_samples) - 1, i_b))
        win = track_samples[i_a:i_b + 1]
    else:
        win = []
    if not has_core:
        if win:
            mags = [float(travel(s).get("mag") or 0.0) for s in win]
            move_mags = [float((s.get("move") or {}).get("mag") or 0.0) for s in win]
            subj_mags = [float((s.get("subject") or {}).get("mag") or 0.0) for s in win]
            cxs = [float((s.get("look") or {}).get("act_cx", (s.get("look") or {}).get("fg_cx", (s.get("look") or {}).get("cx", 0.5)))) for s in win]
            cys = [float((s.get("look") or {}).get("act_cy", (s.get("look") or {}).get("fg_cy", (s.get("look") or {}).get("cy", 0.5)))) for s in win]
            blobs = [float((s.get("look") or {}).get("blob", 0.0)) for s in win]
            cam_mags = [float((s.get("camera") or {}).get("mag") or 0.0) for s in win]
            disp = (max(cxs) - min(cxs)) + (max(cys) - min(cys)) if len(cxs) > 1 else 0.0
            avg_mag = sum(mags) / len(mags)
            avg_move = sum(move_mags) / len(move_mags)
            avg_subj = sum(subj_mags) / len(subj_mags)
            avg_blob = sum(blobs) / len(blobs)
            avg_cam = sum(cam_mags) / len(cam_mags)
            if "in_place_jitter" not in out:
                out["in_place_jitter"] = bool(avg_blob >= 0.55 and disp < 0.08 and avg_cam < 1.2 and max(avg_mag, avg_move) >= 18.0)
            if "coherent_travel" not in out:
                disp_sig = max(disp / 0.25, avg_subj / 4.2)
                coh = min(1.0, max(0.0, 0.45 * disp_sig + 0.30 * (avg_cam / 2.5) + 0.25 * (max(avg_mag, avg_move) / 30.0)))
                if out["in_place_jitter"]:
                    coh = min(coh, 0.30)
                out["coherent_travel"] = round(coh, 3)
            if not out.get("action_type"):
                phase = out.get("phase") or ""
                if phase == "impact":
                    out["action_type"] = "impact_burst"
                elif out["in_place_jitter"] or (avg_mag < 6.0 and avg_cam < 1.0):
                    out["action_type"] = "reaction_hold"
                elif avg_cam >= 1.8:
                    out["action_type"] = "sakuga_camera"
                elif avg_blob >= 0.42:
                    out["action_type"] = "closeup_motif"
                else:
                    out["action_type"] = "melee_clash"
        else:
            out.setdefault("coherent_travel", 0.5)
            out.setdefault("in_place_jitter", False)
            out.setdefault("action_type", "impact_burst" if out.get("phase") == "impact" else "melee_clash")
        out.setdefault("can_hflip", True)
        if "can_reverse" not in out:
            out["can_reverse"] = (
                not out.get("in_place_jitter")
                and out.get("action_type") in {"sakuga_camera", "projectile_orb", "impact_burst", "melee_clash"}
            )
    fc, dark, reaction = _infer_composition_meta(out, win=win)
    out.setdefault("framing_class", fc)
    out.setdefault("unreadable_dark", dark)
    out.setdefault("static_reaction", reaction)
    out.setdefault("key_class", _seg_key_class(out))
    out.setdefault("static_filler", bool(out.get("static_reaction")))
    out.setdefault("kinetic_role", out.get("kinetic_role"))
    out.setdefault("band_artifact_score", float(out.get("band_artifact_score") or 0.0))
    return out


def _unit_to_segment(unit, clip_id):
    """Convert an extract_link_units entry into a normalized segment dict."""
    u_in = round(float(unit.get("in", unit.get("core_in", 0.0))), 2)
    u_out = round(float(unit.get("out", unit.get("core_out", u_in + 0.5))), 2)
    dur = max(0.35, u_out - u_in)
    atype = str(unit.get("action_type") or "melee_clash")
    phase = {
        "impact_burst": "impact",
        "reaction_hold": "hold",
        "closeup_motif": "move",
    }.get(atype, "follow")
    tier = "connector" if dur < 1.8 else ("action" if dur < 3.8 else "hero")
    enter_sig = unit.get("enter_sig") or {}
    exit_sig = unit.get("exit_sig") or {}
    motifs = list(unit.get("motifs") or enter_sig.get("motifs") or exit_sig.get("motifs") or ())
    seg = _normalize_segment({
        "clip": clip_id,
        "in": u_in,
        "out": u_out,
        "phase": phase,
        "technique": atype,
        "quality": float(unit.get("quality", 0.5) or 0.5),
        "kinetic_quality": float(unit.get("action_salience", unit.get("quality", 0.5)) or 0.5),
        "expressive_quality": float(unit.get("expressive_salience", unit.get("quality", 0.5)) or 0.5),
        "tier": tier,
        "apex_t": unit.get("apex"),
        "motifs": motifs,
        "tags": list(unit.get("tags") or ()),
        "action": str(unit.get("action") or ""),
        "source": "link",
    }, default_source="link")
    for key in (
        "id", "enter_sig", "exit_sig", "action_type", "in_place_jitter",
        "coherent_travel", "can_hflip", "can_reverse", "allow_vflip",
        "in_window", "out_window", "shot_bounds",
        "framing_class", "unreadable_dark", "static_reaction",
        "key_class", "dom_hue_12", "dom_sat", "dom_val", "warmth",
        "band_artifact_score", "static_filler", "kinetic_role",
    ):
        if key in unit:
            seg[key] = unit[key]
    seg["clip"] = clip_id
    return seg


def _merge_track_candidates(track, base_segs, track_times, track_samples):
    """Merge story/highlight segments with full-timeline extract_link_units."""
    clip_id = track["clip"]
    samples = track.get("samples") or []
    seconds = float(track.get("seconds") or 0.0)
    card = track.get("card") or {}
    moments = track.get("moments") or []
    link_units = track.get("link_units")
    if link_units is None and len(samples) >= 3 and seconds >= 0.4:
        link_fn = getattr(_handles, "extract_link_units", None)
        if link_fn is not None:
            link_units = link_fn(samples, seconds, card=card, moments=moments)

    merged = []
    used_units = set()
    for seg in base_segs:
        s_in = float(seg.get("in", 0.0))
        s_out = float(seg.get("out", s_in))
        if (s_out - s_in) >= 1.0 and track_samples and track_times:
            s0 = _nearest_sample(track_times, track_samples, s_in)
            s1 = _nearest_sample(track_times, track_samples, s_in + 0.1)
            m0 = float((s0.get("move") or {}).get("mag") or 0.0)
            c0 = float((s0.get("look") or {}).get("contrast") or 0.0)
            m1 = float((s1.get("move") or {}).get("mag") or 0.0)
            if m0 < 4.0 and c0 <= 12.0 and m1 >= 15.0:
                s_in = round(s_in + 0.1, 2)
        enriched = dict(seg, clip=clip_id, **{"in": s_in})
        if link_units:
            best_idx = None
            best_diff = 0.55
            for idx, u in enumerate(link_units):
                u_in = float(u.get("in", u.get("core_in", 0.0)))
                u_out = float(u.get("out", u.get("core_out", u_in)))
                diff = abs(u_in - s_in) + abs(u_out - s_out)
                if diff <= best_diff:
                    best_diff = diff
                    best_idx = idx
            if best_idx is not None:
                u = link_units[best_idx]
                if best_diff <= 0.08:
                    used_units.add(best_idx)
                for key in (
                    "enter_sig", "exit_sig", "action_type", "in_place_jitter",
                    "coherent_travel", "can_hflip", "can_reverse", "allow_vflip",
                    "in_window", "out_window", "shot_bounds",
                    "framing_class", "unreadable_dark", "static_reaction",
                    "key_class", "dom_hue_12", "dom_sat", "dom_val", "warmth",
                    "band_artifact_score", "static_filler", "kinetic_role",
                ):
                    if key in u:
                        enriched[key] = u[key]
                if not enriched.get("motifs") and (u.get("enter_sig") or {}).get("motifs"):
                    enriched["motifs"] = list(u["enter_sig"]["motifs"])
        merged.append(_infer_seg_meta(enriched, track_times, track_samples, s_in, s_out))

    if link_units:
        extra = []
        for idx, u in enumerate(link_units):
            if idx in used_units:
                continue
            u_in = float(u.get("in", u.get("core_in", 0.0)))
            u_out = float(u.get("out", u.get("core_out", u_in)))
            if u_out - u_in < 0.45:
                continue
            # Avoid adding nearly identical boxes already in merged.
            if any(abs(float(m["in"]) - u_in) <= 0.05 and abs(float(m["out"]) - u_out) <= 0.05 for m in merged):
                continue
            extra.append(_unit_to_segment(u, clip_id))
        extra.sort(key=lambda s: (-float(s.get("quality", 0.0)), -float(s.get("coherent_travel", 0.0)), float(s["in"])))
        cap = max(12, 28 - len(merged))
        merged.extend(extra[:cap])
    return merged


def _kinetic_beat_trims(state_t, dur, remain, duration, phase, peak_offset, snap_targets, snap_target_times,
                        phrase_mode, seg_jitter, is_potential_anchor, pacing, coherent_travel=0.5,
                        max_src_dur=None):
    """Return up to 3 crisp beat-aligned durations within [max(0.55, min_dur), min(max_shot_end, remain)]."""
    if pacing == "emotional" or is_potential_anchor or seg_jitter or not snap_targets:
        return ()
    max_end = max(dur, float(max_src_dur)) if max_src_dur is not None else dur
    if phrase_mode == "ride" and dur >= 4.2 and coherent_travel >= 0.55 and remain >= 3.8:
        lo_t = state_t + 3.8
        hi_t = min(duration, state_t + min(4.2, max_end))
        i0 = bisect_left(snap_target_times, lo_t)
        for j in range(i0, len(snap_targets)):
            t_cand, _w, is_bound = snap_targets[j][0], snap_targets[j][1], snap_targets[j][2]
            if t_cand > hi_t + 1e-6:
                break
            if is_bound:
                pl = round(t_cand - state_t, 4)
                return ((pl, pl, 1.0, True),)
        return ()
    if dur < 1.60:
        min_cut = 0.55
        if phase == "impact" and dur >= 0.90:
            min_cut = max(0.55, min(dur - 0.12, float(peak_offset) + 0.08))
        max_cut = min(max_end, remain, max(1.65, dur + 0.55))
    else:
        min_cut = 0.62
        if phase == "impact":
            min_cut = max(min_cut, min(1.05, float(peak_offset) + 0.12))
        if phrase_mode in {"flurry", "action"}:
            max_cut = min(max_end, remain, max(1.35, dur + 0.45))
        else:
            max_cut = min(max_end, remain, dur + 0.45)
    if max_cut < min_cut + 0.02:
        return ()
    lo_t = state_t + min_cut
    hi_t = min(duration, state_t + max_cut)
    i0 = bisect_left(snap_target_times, lo_t)
    cands = []
    for j in range(i0, len(snap_targets)):
        entry_t = snap_targets[j]
        t_cand, weight, is_bound = entry_t[0], entry_t[1], entry_t[2]
        tkind = entry_t[3] if len(entry_t) >= 4 else ""
        if t_cand > hi_t + 1e-6:
            break
        if tkind == "eighth" and phrase_mode != "flurry":
            continue
        play_cand = round(t_cand - state_t, 4)
        if min_cut <= play_cand <= max_cut:
            # For long units in flurry/action, keep both crisp 0.72-1.25s trims and natural-length snaps.
            if dur >= 1.60 and phrase_mode in {"flurry", "action"} and 1.35 < play_cand < dur - 0.40:
                continue
            prox_bonus = 2.0 if 0.72 <= play_cand <= 1.25 else max(0.0, 2.0 - abs(play_cand - dur) * 3.0)
            score = weight + prox_bonus
            cands.append((score, play_cand, play_cand, 1.0, bool(is_bound)))
    if not cands:
        return ()
    cands.sort(key=lambda item: -item[0])
    chosen = []
    for _sc, pl, sd, sp, sb in cands:
        if all(abs(pl - prev[0]) >= 0.14 for prev in chosen):
            chosen.append((pl, sd, sp, sb))
        if len(chosen) >= 3:
            break
    return tuple(chosen)


def search(tracks, beats, duration, start, kicks=None, downbeats=None, note="", width=8, drops=None,
           brief=None, snares=None, risers=None, sub_beats=None, cuts=None, interp_enabled=False):
    """Beam search. A step keeps its action length, including across more than one beat."""
    from . import audio as audio_mod
    from .director import direction_bias, local_brief, phrase_marks

    marks = sorted(phrase_marks(beats, start, duration, kicks, downbeats, drops), key=lambda item: item["t"])
    mark_times = [item["t"] for item in marks]
    phrases = segment_phrases(
        beats, start, duration, kicks, downbeats, drops, risers=risers, snares=snares, cuts=cuts,
    )
    user_cuts = section_cuts(cuts, start, duration)
    local_snares = []
    for item in snares or []:
        try:
            if isinstance(item, dict):
                st, ss = float(item.get("t", 0.0)) - float(start), float(item.get("strength", 0.0))
            else:
                st, ss = float(item[0]) - float(start), float(item[1])
        except (TypeError, ValueError, IndexError):
            continue
        if -0.05 <= st <= duration + 0.05:
            local_snares.append((st, ss))
    strong_snare_times = sorted(st for st, ss in local_snares if ss >= 0.50)

    local_risers = []
    for r in risers or []:
        if not isinstance(r, dict):
            continue
        nr = dict(r)
        for key in ("start", "drop", "breath_start", "breath_end"):
            if nr.get(key) is not None:
                try:
                    nr[key] = float(nr[key]) - float(start)
                except (TypeError, ValueError):
                    nr[key] = None
        local_risers.append(nr)

    local_sub_beats = []
    for sb in sub_beats or []:
        if not isinstance(sb, dict):
            continue
        try:
            sbt = float(sb.get("t", 0.0)) - float(start)
        except (TypeError, ValueError):
            continue
        if -0.05 <= sbt <= duration + 0.05:
            local_sub_beats.append(dict(sb, t=sbt))

    detect_climax_fn = getattr(audio_mod, "detect_climax", None)
    if detect_climax_fn is not None:
        climax = detect_climax_fn(phrases, beats, start, duration, drops=drops)
    else:
        climax = None
    if note and brief is None:
        brief = local_brief(note, tracks, phrases, climax)
    elif brief is not None and climax is None:
        climax = brief.get("climax")

    acts = list((brief or {}).get("acts") or [])
    pacing = (brief or {}).get("pacing") if brief else None
    all_anchor_map = {}
    all_anchor_targets = {}
    for act in acts:
        act_start = float(act.get("start", 0.0))
        act_anchor_at = act.get("anchor_at")
        for ak in act.get("must_include") or []:
            if ak and ak not in all_anchor_map:
                all_anchor_map[ak] = act_start
                all_anchor_targets[ak] = float(act_anchor_at) if act_anchor_at is not None else None
    all_anchor_keys = frozenset(all_anchor_map.keys())
    if brief and all_anchor_keys:
        width = max(width, 10)
    max_steps = max(36, int(duration * 1.6))

    allow_elastic = len(phrases) >= 2 or bool(user_cuts)
    drop_boundaries = tuple(float(ph["start"]) for ph in phrases if ph.get("is_drop"))
    if user_cuts:
        drop_boundaries = tuple(sorted(set(drop_boundaries) | set(user_cuts)))
    snap_targets = (
        _build_snap_targets(
            marks, phrases, duration,
            snares=local_snares, risers=local_risers, sub_beats=local_sub_beats, cuts=user_cuts,
        )
        if (allow_elastic or marks or local_snares or phrases or user_cuts) else []
    )
    snap_target_times = [item[0] for item in snap_targets]
    raw_kick_times = []
    for k in kicks or []:
        try:
            kt = float(k[0] if isinstance(k, (list, tuple)) else k.get("t", 0.0)) - float(start)
        except (TypeError, ValueError, AttributeError, IndexError):
            continue
        if -0.05 <= kt <= duration + 0.05:
            raw_kick_times.append(kt)
    beat_snare_times = sorted(
        set(mark_times) | set(strong_snare_times) | set(raw_kick_times) | set(drop_boundaries) | set(user_cuts)
    )
    use_clip = _clip_enabled(tracks)
    visual_links = mine_visual_links(tracks, top_k=24, min_sim=0.80) if (tracks and use_clip) else []
    visual_pair_keys = set()
    visual_pair_sim = {}
    visual_clip_pair_keys = set()
    for link in visual_links:
        a = (link["clip_a"], round(float(link["in_a"]), 2))
        b = (link["clip_b"], round(float(link["in_b"]), 2))
        visual_pair_keys.add(frozenset((a, b)))
        visual_pair_sim[frozenset((a, b))] = float(link["sim"])
        # Clip-only keys still mark a mined pair, but search only grants a small bonus.
        visual_clip_pair_keys.add(frozenset((("clip", link["clip_a"]), ("clip", link["clip_b"]))))

    # Index sample timestamps once for O(log N) lookups without mutating caller tracks.
    track_times = {}
    track_samples = {}
    bias_by_clip = {}
    tags_by_clip = {}
    for track in tracks:
        clip_id = track["clip"]
        samples = track.get("samples") or []
        track_samples[clip_id] = samples
        track_times[clip_id] = [float(item.get("t", 0)) for item in samples]
        # When brief is active, semantic scoring supersedes flat clip keyword bias.
        bias_by_clip[clip_id] = (direction_bias(track, note) * 0.35 if (note and not brief) else 0.0)
        tags_by_clip[clip_id] = frozenset(track.get("distinctive") or ())

    tag_cost_cache = {}

    def _tag_cost(left_clip, right_clip):
        key = (left_clip, right_clip)
        cached = tag_cost_cache.get(key)
        if cached is not None:
            return cached
        a = tags_by_clip[left_clip]
        b = tags_by_clip[right_clip]
        if not a or not b:
            val = 0.0
        else:
            val = 1.0 - (len(a & b) / len(a | b))
        tag_cost_cache[key] = val
        tag_cost_cache[(right_clip, left_clip)] = val
        return val

    # Precompute immutable per-segment features and merged link units once.
    segs_by_clip = {track["clip"]: segments_for(track, brief=brief) for track in tracks}
    if not brief and sum(_non_overlapping_span(s) for s in segs_by_clip.values()) < duration * 1.15:
        segs_by_clip = {track["clip"]: segments_for(track, brief=brief, expand=True) for track in tracks}
    for track in tracks:
        cid = track["clip"]
        segs_by_clip[cid] = _merge_track_candidates(track, segs_by_clip[cid], track_times[cid], track_samples[cid])

    out_roles = _OUT_ROLES
    in_roles = _IN_ROLES
    tracks_by_clip = {tr["clip"]: tr for tr in tracks}
    catalog = []
    for track in tracks:
        clip_id = track["clip"]
        times = track_times[clip_id]
        samples = track_samples[clip_id]
        portals = list((track.get("card") or {}).get("portals") or ())
        for seg in segs_by_clip[clip_id]:
            dur = float(seg["out"]) - float(seg["in"])
            if dur < 0.35:
                continue
            seg_in = seg["in"]
            seg_out = float(seg_in) + dur
            in_sample = _nearest_sample(times, samples, seg_in)
            out_sample = _nearest_sample(times, samples, seg_out)
            in_feat = _sample_feat(in_sample, track, seg_in, in_roles, use_clip)
            out_feat = _sample_feat(out_sample, track, seg_out, out_roles, use_clip)
            in_glow = (seg.get("enter_sig") or {}).get("glow") or (in_sample.get("look") or {})
            out_glow = (seg.get("exit_sig") or {}).get("glow") or (out_sample.get("look") or {})
            black_penalty = 25.0 if (
                (in_sample.get("look") or {}).get("y", 80) < 16
                and (in_sample.get("look") or {}).get("contrast", 30) <= 14
                and float((in_sample.get("move") or {}).get("mag") or 0) < 12
            ) else 0.0
            quality = _effective_quality(seg, pacing=pacing)
            peak_offset = float(seg.get("peak_offset", dur * 0.5))
            peak_strength = float(seg.get("peak_strength", 0.0))
            seg_jitter = bool(seg.get("in_place_jitter", False))
            seg_coh = float(seg.get("coherent_travel", 0.5) or 0.0)
            seg_atype = str(seg.get("action_type") or "melee_clash")
            seg_framing, seg_dark, seg_reaction = _infer_composition_meta(seg)
            if brief:
                _, _, seg_avoid, _, _ = _semantic_eval(
                    seg, clip_id, brief, None, 0.0, dur, 0.0, duration,
                    frozenset(), {}, track=track,
                )
            else:
                seg_avoid = False
            shot_bounds = seg.get("shot_bounds")
            can_hflip = bool(seg.get("can_hflip", True))
            pre_hflip = transform_feat_hflip(
                in_feat,
                vec_hflip=(
                    nearest_fg_vector(track, seg_in, slack=0.45, shot_bounds=shot_bounds, hflip=True)
                    if (can_hflip and use_clip) else None
                ),
            ) if can_hflip else None
            rev_u = transform_unit_reverse(seg)
            pre_rev = (
                _sig_to_feat(
                    rev_u["enter_sig"], track if use_clip else None, shot_bounds, use_clip,
                    t_override=float(rev_u["enter_sig"].get("t", seg_out)),
                )
                if (rev_u is not None and isinstance(rev_u.get("enter_sig"), dict))
                else (_negate_feat_motion(out_feat) if seg.get("can_reverse") and dur <= 2.2 else None)
            )
            vflip_ok = _vflip_eligible(seg)
            pre_vflip = transform_feat_vflip(in_feat) if vflip_ok else None
            allows_bounce = _allows_bounce_tail(seg)
            catalog.append({
                "track": track,
                "clip": clip_id,
                "seg": seg,
                "dur": dur,
                "in": seg_in,
                "out": seg_out,
                "phase": seg["phase"],
                "in_feat": in_feat,
                "out_feat": out_feat,
                "in_glow": in_glow,
                "out_glow": out_glow,
                "black_penalty": black_penalty,
                "quality": quality,
                "peak_offset": peak_offset,
                "peak_strength": peak_strength,
                "avoid": seg_avoid,
                "jitter": seg_jitter,
                "coherent": seg_coh,
                "action_type": seg_atype,
                "framing_class": seg_framing,
                "unreadable_dark": seg_dark,
                "static_reaction": seg_reaction,
                "motifs": _norm_motifs(seg),
                "key_class": _seg_key_class(seg),
                "kinetic_role": seg.get("kinetic_role"),
                "static_filler": bool(seg.get("static_filler", seg.get("static_reaction", False))),
                "shot_bounds": shot_bounds,
                "pre_hflip": pre_hflip,
                "pre_rev": pre_rev,
                "pre_vflip": pre_vflip,
                "vflip_ok": vflip_ok,
                "allows_bounce": allows_bounce,
                "portals": portals,
            })

    if not catalog:
        raise ValueError("Could not place any shots.")

    palette_counts = cluster_clip_palettes(tracks)
    if not any(palette_counts.values()):
        palette_counts = cluster_clip_palettes([
            {"clip": e["clip"], "link_units": [e["seg"]], "samples": e["track"].get("samples")}
            for e in catalog
        ])
    phrase_affinities = assign_phrase_palette_affinity(phrases, palette_counts)

    def _affinity_at(when):
        for item in phrase_affinities:
            if item["start"] - 1e-6 <= when < item["end"] + 1e-6:
                return item["target"]
        return phrase_affinities[-1]["target"] if phrase_affinities else None

    all_clip_ids = frozenset(tr["clip"] for tr in tracks)
    if brief:
        non_avoid_clips = frozenset(entry["clip"] for entry in catalog if not entry["avoid"])
        eligible_clips = non_avoid_clips if non_avoid_clips else all_clip_ids
    else:
        eligible_clips = all_clip_ids

    has_coherent_pool = any((not entry["jitter"]) and entry["coherent"] >= 0.45 for entry in catalog)
    preferred_clips = frozenset(
        entry["clip"] for entry in catalog
        if entry["clip"] in eligible_clips
        and not entry["unreadable_dark"]
        and not entry["static_reaction"]
    )
    active_pool_clips = preferred_clips if (pacing != "emotional" and preferred_clips) else eligible_clips
    has_action_pool = has_coherent_pool or any(
        (not entry["static_reaction"]) and (not entry["unreadable_dark"])
        and entry["framing_class"] in _ACTION_FRAMINGS
        for entry in catalog
    )
    hero_clips = frozenset(
        entry["clip"] for entry in catalog
        if entry["dur"] >= 3.6 and entry["quality"] >= 0.45 and not entry["jitter"]
    )
    non_hero_clips = eligible_clips - hero_clips
    has_heroes = bool(hero_clips)
    has_upcoming_ride = any(ph["mode"] == "ride" for ph in phrases)
    tx_pair_cache = {}
    out_feat_cache = {}

    max_bounce_budget = max(1, int(2.0 * duration / 30.0 + 1e-6)) if duration >= 12.0 else (1 if duration >= 6.0 else 0)
    max_vflip_budget = max(1, int(1.0 * max(15.0, duration) / 30.0 + 1e-6))
    max_portal_budget = max(1, int(2.0 * duration / 30.0 + 1e-6)) if duration >= 15.0 else (1 if duration >= 8.0 else 0)
    est_total_shots = max(4, int(round(duration / 1.25)))

    def _get_out_feat(track, clip_id, out_t):
        key = (clip_id, out_t)
        cached = out_feat_cache.get(key)
        if cached is None:
            sample = _nearest_sample(track_times[clip_id], track_samples[clip_id], out_t)
            cached = _sample_feat(sample, track, out_t, out_roles, use_clip)
            out_feat_cache[key] = cached
        return cached

    beam = [{
        "cost": 0.0,
        "rank": 0.0,
        "t": 0.0,
        "short_streak": 0,
        "last": None,
        "used": frozenset(),
        "used_spans": (),
        "clip_counts": {},
        "clip_last_t": {},
        "recent_clips": (),
        "used_anchors": frozenset(),
        "used_moments": frozenset(),
        "avoid_time": 0.0,
        "rev_count": 0,
        "bounce_count": 0,
        "vflip_count": 0,
        "portal_count": 0,
        "chain_dir": "",
        "chain_len": 0,
        "last_framing": "",
        "framing_run_len": 0,
        "used_reaction_clips": frozenset(),
        "recent_action_types": (),
        "palette_chain": "",
        "palette_run": 0,
        "kinetic_roles": (),
        "shots": [],
    }]
    done = []
    for _ in range(max_steps):
        pool = []
        for state in beam:
            if state["t"] >= duration - 0.3:
                done.append(state)
                continue
            remain = duration - state["t"]
            used = state["used"]
            used_spans = state["used_spans"]
            clip_counts = state["clip_counts"]
            clip_last_t = state.get("clip_last_t") or {}
            recent_clips = state["recent_clips"]
            used_anchors = state["used_anchors"]
            used_moments = state["used_moments"]
            avoid_time = state["avoid_time"]
            rev_count = state["rev_count"]
            bounce_count = state["bounce_count"]
            vflip_count = state["vflip_count"]
            portal_count = state["portal_count"]
            chain_dir = state["chain_dir"]
            chain_len = state["chain_len"]
            last_framing = state["last_framing"]
            framing_run_len = state["framing_run_len"]
            used_reaction_clips = state["used_reaction_clips"]
            recent_action_types = state["recent_action_types"]
            palette_chain = state.get("palette_chain") or ""
            palette_run = int(state.get("palette_run") or 0)
            kinetic_roles = state.get("kinetic_roles") or ()
            has_unused = len(used & active_pool_clips) < len(active_pool_clips)
            last = state["last"]
            last_clip = last["clip"] if last else None
            last_in = last["in"] if last else 0.0
            last_out = last["out"] if last else None
            last_phase = last["phase"] if last else ""
            last_feat = last["out_feat"] if last else None
            last_motifs = last["motifs"] if last else ()
            last_unit = last["unit"] if last else None
            last_tx = last["tx"] if last else None
            last_portals = last["portals"] if last else ()
            last_out_glow = last["out_glow"] if last else None
            last_tx_key = (
                bool(last_tx.get("hflip")),
                bool(last_tx.get("vflip")),
                bool(last_tx.get("reverse")),
                round(last_in, 2) if last_tx.get("reverse") else 0.0,
            ) if isinstance(last_tx, dict) else (False, False, False, 0.0)
            state_t = state["t"]
            state_cost = state["cost"]
            state_rank = state["rank"]
            short_streak = state["short_streak"]
            cur_phrase = phrase_at(phrases, min(duration - 0.05, state_t + 0.15)) if allow_elastic else None
            phrase_mode = cur_phrase["mode"] if cur_phrase else None
            cur_act = _act_at(acts, min(duration - 0.05, state_t + 0.15)) if acts else None
            cur_must = frozenset((cur_act or {}).get("must_include") or ())
            reserved_anchors = {
                ak: ak_start for ak, ak_start in all_anchor_map.items()
                if ak not in used_anchors and ak not in cur_must
            }
            save_heroes = bool(
                allow_elastic and has_upcoming_ride and phrase_mode in {"flurry", "build"}
                and bool(non_hero_clips - used)
                and not brief
            )
            max_rev_allowed = int(max(len(state["shots"]) + 1, est_total_shots) * 0.25)
            # Determine if any non-overlapping eligible sub-clip remains for this state.
            has_non_overlap = False
            other_eligible_fresh = set()
            has_other_non_reaction = False
            for entry in catalog:
                ecid = entry["clip"]
                if ecid == last_clip:
                    continue
                if ecid not in eligible_clips:
                    continue
                if not entry["static_reaction"]:
                    has_other_non_reaction = True
                if not _span_overlaps(used_spans, ecid, entry["in"], entry["out"]):
                    has_non_overlap = True
                    other_eligible_fresh.add(ecid)
            step = []
            for entry in catalog:
                track = entry["track"]
                clip_id = entry["clip"]
                seg = entry["seg"]
                dur = entry["dur"]
                seg_in = entry["in"]
                seg_out = entry["out"]
                phase = entry["phase"]
                in_feat = entry["in_feat"]
                seg_out_feat = entry["out_feat"]
                in_glow = entry["in_glow"]
                out_glow = entry["out_glow"]
                black_penalty = entry["black_penalty"]
                quality = entry["quality"]
                peak_offset = entry["peak_offset"]
                peak_strength = entry["peak_strength"]
                seg_jitter = entry["jitter"]
                seg_coh = entry["coherent"]
                seg_atype = entry["action_type"]
                seg_framing = entry["framing_class"]
                seg_dark = entry["unreadable_dark"]
                seg_reaction = entry["static_reaction"]
                seg_motifs = entry["motifs"]
                seg_key_class = entry.get("key_class") or _seg_key_class(seg)
                seg_role = entry.get("kinetic_role")
                seg_filler = bool(entry.get("static_filler"))
                if not brief and has_unused and clip_id in used:
                    continue
                if last_clip is not None and clip_id == last_clip:
                    continue
                if (
                    len(active_pool_clips) >= 20
                    and clip_counts.get(clip_id, 0) >= 2
                    and clip_last_t.get(clip_id) is not None
                    and (state_t - float(clip_last_t.get(clip_id))) < 12.0
                ):
                    continue
                reaction_repeat_pen = 0.0
                if pacing != "emotional" and seg_reaction and (
                    clip_id in used_reaction_clips or clip_counts.get(clip_id, 0) > 0
                ):
                    if has_other_non_reaction:
                        continue
                    reaction_repeat_pen = 120.0
                # Quick pre-check whether this segment could be an active climax anchor
                # (including shots that start just before the climax act so their interior apex lands on anchor_at).
                seg_mid = seg.get("moment_id") or ""
                seg_key = f"c{clip_id}:{seg_mid}" if seg_mid else ""
                in_cur_must = bool(cur_must and seg_key in cur_must and seg_key not in used_anchors)
                raw_anchor_at = (
                    all_anchor_targets.get(seg_key)
                    if (seg_key and seg_key in all_anchor_targets and seg_key not in used_anchors)
                    else ((cur_act or {}).get("anchor_at") if in_cur_must else None)
                )
                anchor_target_t = float(raw_anchor_at) if raw_anchor_at is not None else None
                apex_in_reach = bool(
                    anchor_target_t is not None
                    and seg_key
                    and seg_key in all_anchor_targets
                    and seg_key not in used_anchors
                    and (state_t + 0.35 <= anchor_target_t <= state_t + dur + 0.85)
                )
                is_potential_anchor = in_cur_must or apex_in_reach
                snapped = _elastic_snap(
                    state_t, dur, remain, duration, snap_targets, snap_target_times,
                    allow_elastic and not (is_potential_anchor and pacing == "emotional" and not apex_in_reach),
                    phrase_mode=phrase_mode,
                    min_elastic_speed=0.60 if interp_enabled else 0.85,
                )
                if snapped is None:
                    continue

                shot_bounds = entry["shot_bounds"]
                track_secs = float(track.get("seconds") or (float(seg_in) + dur))
                if isinstance(shot_bounds, (list, tuple)) and len(shot_bounds) >= 2:
                    max_src_dur = min(track_secs - float(seg_in), max(dur, float(shot_bounds[1]) - float(seg_in)))
                else:
                    max_src_dur = dur

                snap_options = [(snapped, False)]
                for trim_cand in _kinetic_beat_trims(
                    state_t, dur, remain, duration, phase, peak_offset,
                    snap_targets, snap_target_times, phrase_mode, seg_jitter, is_potential_anchor, pacing,
                    coherent_travel=seg_coh, max_src_dur=max_src_dur,
                ):
                    if all(abs(trim_cand[0] - opt[0][0]) >= 0.04 for opt in snap_options):
                        snap_options.append((trim_cand, True))

                for snap_choice, is_beat_trim in snap_options:
                    play, src_dur, planned_speed, snapped_boundary = snap_choice
                    if user_cuts and not is_potential_anchor:
                        forced_play, forced_src, forced_speed, forced_hit = _force_user_cut(
                            state_t, play, src_dur, remain, duration, user_cuts, phrase_mode=phrase_mode,
                            min_rate=0.60 if interp_enabled else 0.72,
                        )
                        play, src_dur = forced_play, forced_src
                        if forced_speed is not None:
                            planned_speed = forced_speed
                        if forced_hit:
                            snapped_boundary = True
                    planned_apex = None
                    apex_bonus = 0.0
                    if is_potential_anchor:
                        max_anchor_speed = 1.05 if pacing == "emotional" else 1.35
                        if apex_in_reach:
                            raw_seg_apex = seg.get("apex_t")
                            if raw_seg_apex is not None and float(seg_in) < float(raw_seg_apex) < float(seg_out):
                                src_apex = float(raw_seg_apex) - float(seg_in)
                            else:
                                src_apex = dur * 0.45
                            tl_apex = anchor_target_t - state_t
                            min_need_play = min(remain, max(dur, tl_apex + 0.40))
                            if dur <= remain + 0.05 and (
                                planned_speed > max_anchor_speed
                                or tl_apex >= play - 0.25
                                or (pacing == "emotional" and planned_speed > 1.0)
                            ):
                                cand_play = min(min_need_play, dur / 0.65)
                                if cand_play >= 0.38:
                                    play = round(cand_play, 4)
                                    src_dur = dur
                                    planned_speed = round(max(0.65, min(max_anchor_speed, dur / play)), 4)
                                    snapped_boundary = abs((state_t + play) - duration) <= 0.12
                            src_apex = max(0.05, min(max(0.06, src_dur - 0.05), src_apex))
                            if 0.30 <= tl_apex <= play - 0.20 and 0.65 <= planned_speed <= 1.35:
                                curve = apex_lock_ramp(
                                    slot_dur=play,
                                    src_dur=src_dur,
                                    src_apex=src_apex,
                                    tl_apex=tl_apex,
                                    hold_speed=0.58,
                                )
                                apex_err = abs(eval_src(curve, tl_apex) - src_apex)
                                if apex_err <= 0.05:
                                    planned_apex = {
                                        "src_apex": round(src_apex, 3),
                                        "tl_apex": round(tl_apex, 3),
                                        "target_beat": round(anchor_target_t, 3),
                                    }
                                    warp_pen = min(1.0, abs(tl_apex - src_apex) / max(0.8, play))
                                    apex_bonus = 18.0 + 10.0 * (1.0 - warp_pen)
                        elif planned_speed > max_anchor_speed and dur <= remain + 0.05:
                            play = dur
                            src_dur = dur
                            planned_speed = 1.0
                            snapped_boundary = False
                    if src_dur < dur - 0.02:
                        shortest = min(dur * 0.65, dur - 0.25)
                        if (not is_beat_trim) and phase in {"follow", "impact"} and src_dur < shortest and remain > 1.2 and not is_potential_anchor:
                            continue
                        out_t = round(float(seg_in) + src_dur, 2)
                        out_feat = None
                    elif src_dur > dur + 0.02:
                        out_t = round(float(seg_in) + src_dur, 2)
                        out_feat = None
                    else:
                        out_t = seg_out
                        out_feat = seg_out_feat

                    overlaps = _span_overlaps(used_spans, clip_id, seg_in, out_t)
                    if overlaps and has_non_overlap:
                        continue
                    overlap_pen = 220.0 if overlaps else 0.0

                    join_mark = None
                    if last_feat is not None:
                        blocked = []
                        if rev_count >= max_rev_allowed or src_dur > 2.2:
                            blocked.append("reverse")
                        if bounce_count >= max_bounce_budget or (isinstance(last_tx, dict) and last_tx.get("bounce_tail_s")):
                            blocked.append("bounce_tail")
                        if vflip_count >= max_vflip_budget:
                            blocked.append("vflip")
                        blocked_key = tuple(blocked)
                        pkey = (
                            last_clip, round(float(last_out), 2), last_phase, last_motifs, last_tx_key,
                            clip_id, round(float(seg_in), 2), phase, seg_motifs, blocked_key,
                        )
                        cached_tx = tx_pair_cache.get(pkey)
                        if cached_tx is None:
                            if pacing == "emotional":
                                raw_c, g, st, m_sc, sh = _pair_metrics(
                                    last_feat, in_feat, last_phase, phase,
                                    _tag_cost(last_clip, clip_id), use_clip,
                                    out_motifs=last_motifs, in_motifs=seg_motifs,
                                )
                                cached_tx = (None, {
                                    "cost": round(raw_c, 3), "raw_cost": round(raw_c, 3), "base_cost": round(raw_c, 3),
                                    "prior": 0.0, "transform_lift": 0.0, "gap": round(g, 4),
                                    "stopped": bool(st), "match_score": round(m_sc, 3), "shared_motifs": tuple(sh),
                                    "tx_out_feat": last_feat, "tx_in_feat": in_feat,
                                })
                            else:
                                cached_tx = best_transform_for_pair(
                                    last_unit, seg, last_feat, in_feat, last_phase, phase,
                                    _tag_cost(last_clip, clip_id), use_clip,
                                    out_motifs=last_motifs, in_motifs=seg_motifs,
                                    embed_source_right=track if use_clip else None,
                                    shot_bounds_right=entry["shot_bounds"],
                                    tracks=tracks_by_clip,
                                    pre_hflip=entry["pre_hflip"],
                                    pre_rev=entry["pre_rev"],
                                    pre_vflip=entry["pre_vflip"],
                                    allows_bounce=last_unit.get("can_reverse", True) if last_unit else False,
                                    vflip_ok=entry["vflip_ok"],
                                    use_pre=True,
                                    blocked_transforms=blocked_key,
                                )
                            tx_pair_cache[pkey] = cached_tx
                        tx, tx_m = cached_tx
                        flow = tx_m["raw_cost"]
                        tx_prior = tx_m["prior"]
                        tx_lift = tx_m["transform_lift"]
                        gap = tx_m["gap"]
                        stopped = tx_m["stopped"]
                        match_score = tx_m["match_score"]
                        shared_motifs = tx_m["shared_motifs"]
                        eff_out_feat = tx_m["tx_out_feat"]
                        eff_in_feat = tx_m["tx_in_feat"]

                        allow_portals = (portal_count < max_portal_budget) and (pacing != "emotional")
                        join_mark = _nearest_mark(state_t, marks, mark_times)
                        planned_tr, tr_offset, anchor_xy = plan_join_transition(
                            eff_out_feat, eff_in_feat, transform=tx, match_score=match_score, gap=gap,
                            mark=join_mark, phrase_mode=("emotional" if pacing == "emotional" else (phrase_mode or "action")),
                            portals=(last_portals if allow_portals else None),
                            out_glow=last_out_glow, in_glow=in_glow, out_t=last_out,
                            shared_motifs=shared_motifs,
                        )
                        if pacing == "emotional" and planned_tr not in {"match", "cut"}:
                            tr_offset = 0.0
                        bonus = 0.0 if (gap >= 0.18 and planned_tr not in {"whip_zoom_in", "whip_zoom_out"}) or stopped else beat_bonus(state_t + play, marks, phase, mark_times)
                        link_quality = max(0.0, min(1.0, 0.55 + (-(flow + tx_prior + tr_offset)) / 45.0 + 0.25 * match_score))
                    else:
                        tx = None
                        tx_prior = 0.0
                        tx_lift = 0.0
                        flow = 0.0
                        gap = 0.0
                        stopped = False
                        match_score = 0.0
                        shared_motifs = ()
                        eff_out_feat = None
                        eff_in_feat = in_feat
                        planned_tr = "cut"
                        tr_offset = 0.0
                        anchor_xy = (0.5, 0.5)
                        bonus = beat_bonus(state_t + play, marks, phase, mark_times)
                        link_quality = min(1.0, max(0.0, quality))

                    clip_sim = None
                    if last_feat is not None and use_clip:
                        try:
                            out_t_feat = _as_feat_tuple(eff_out_feat) if eff_out_feat is not None else None
                            in_t_feat = _as_feat_tuple(eff_in_feat) if eff_in_feat is not None else None
                            if (
                                out_t_feat and in_t_feat
                                and len(out_t_feat) > 7 and len(in_t_feat) > 7
                                and out_t_feat[7] and in_t_feat[7]
                            ):
                                clip_sim = float(vector_cosine(out_t_feat[7], in_t_feat[7]))
                        except (TypeError, ValueError, IndexError):
                            clip_sim = None

                    step_reserved = (
                        {k: v for k, v in reserved_anchors.items() if k != seg_key}
                        if apex_in_reach
                        else reserved_anchors
                    )
                    sem_cost, sem_fit, is_avoid, is_anchor, anchor_key = _semantic_eval(
                        seg, clip_id, brief, cur_act, state_t, play, avoid_time, duration,
                        used_anchors, step_reserved, track=track,
                    )
                    if apex_in_reach and not is_anchor and seg_key:
                        is_anchor = True
                        anchor_key = seg_key
                        sem_cost -= 90.0
                        if state_t <= anchor_target_t <= state_t + play:
                            prox = max(0.0, 1.0 - abs(state_t - anchor_target_t) / 2.0)
                            sem_cost -= 18.0 + 10.0 * prox
                    if is_anchor and apex_bonus > 0.0:
                        sem_cost -= apex_bonus
                    if seg_key and seg_key in used_moments:
                        sem_cost += 95.0
                    if brief and any(c == clip_id and seg_in < u_in - 0.15 for c, u_in, _ in used_spans):
                        if any(c == clip_id and 0.15 < u_in - seg_in <= 6.0 for c, u_in, _ in used_spans):
                            sem_cost += 22.0
                    if brief and cur_act:
                        in_late_act = bool(cur_act.get("anchor_at") is not None) or (
                            acts and (cur_act is acts[-1] or (len(acts) >= 2 and cur_act is acts[-2]))
                        )
                        if in_late_act and sem_fit < 0.0:
                            sem_cost += 42.0
                        elif (
                            sem_fit < 0.0
                            and not bool(cur_act.get("allow_avoid", False))
                            and float(brief.get("max_avoid_ratio", 0.15)) <= 0.05
                        ):
                            sem_cost += 38.0
                        if state_t + play >= duration - 0.35 and cur_act is acts[-1]:
                            if sem_fit >= 0.70:
                                sem_cost -= 24.0
                            elif sem_fit < 0.35:
                                sem_cost += 24.0

                    internal_bonus = 0.0
                    if allow_elastic and play >= 2.6 and peak_strength >= 0.55 and 0.35 < peak_offset < src_dur - 0.35:
                        peak_tl = state_t + peak_offset / planned_speed
                        internal_bonus = beat_bonus(peak_tl, marks, "impact", mark_times) * 0.75

                    clip_count = clip_counts.get(clip_id, 0)
                    pool_n = len(active_pool_clips)
                    unused_fraction = (
                        1.0 - (len(used & active_pool_clips) / pool_n) if pool_n else 0.0
                    )
                    if brief:
                        repeat = 10.0 * clip_count
                        if (
                            len(recent_clips) >= 2
                            and clip_id == recent_clips[-2]
                            and len(other_eligible_fresh - {clip_id}) > 0
                        ):
                            repeat += 26.0
                    else:
                        if clip_count == 0:
                            repeat = 0.0
                        else:
                            repeat = 14.0 * clip_count
                            if clip_id in recent_clips:
                                repeat += 28.0
                    repeat = max(
                        repeat,
                        clip_repeat_penalty(clip_count, pool_n, unused_fraction, duration=duration),
                    )
                    if clip_count >= 2 and pool_n >= 20:
                        last_used_t = clip_last_t.get(clip_id)
                        if last_used_t is not None and (state_t - float(last_used_t)) < 12.0:
                            continue

                    raw_cost = state_cost + flow - bonus + bias_by_clip[clip_id] + repeat + black_penalty
                    if last_feat is not None:
                        cut_cost = max(-4.0, flow + tx_prior + tr_offset + 28.0)
                        if is_anchor and gap >= 0.18 and planned_tr not in {"whip_zoom_in", "whip_zoom_out"}:
                            cut_cost -= 20.0
                    else:
                        cut_cost = 0.0
                    offbeat_pen = 0.0
                    if pacing != "emotional" and planned_apex is None and (state_t + play) < duration - 0.15 and beat_snare_times:
                        end_t = state_t + play
                        b_idx = bisect_left(beat_snare_times, end_t)
                        min_dist = float("inf")
                        if b_idx < len(beat_snare_times):
                            min_dist = min(min_dist, abs(beat_snare_times[b_idx] - end_t))
                        if b_idx > 0:
                            min_dist = min(min_dist, abs(beat_snare_times[b_idx - 1] - end_t))
                        if min_dist > 0.15:
                            offbeat_pen = 32.0
                        elif min_dist > 0.085:
                            offbeat_pen = 22.0
                        elif min_dist > 0.060:
                            offbeat_pen = 14.0
                    snare_hit_near = _snare_near(state_t + play, strong_snare_times) or _snare_near(state_t, strong_snare_times)
                    dur_cost = _duration_cost(
                        play, quality, phase, short_streak,
                        phrase_mode=phrase_mode, is_anchor=is_anchor, pacing=pacing,
                        match_score=match_score, snare_near=snare_hit_near,
                        link_quality=link_quality, coherent_travel=seg_coh, in_place_jitter=seg_jitter,
                    )
                    phrase_cost = 0.0 if (is_anchor or pacing == "emotional") else _phrase_pacing_cost(
                        state_t, play, quality, cur_phrase, has_heroes, snapped_boundary,
                        drop_times=drop_boundaries, match_score=match_score,
                        coherent_travel=seg_coh, in_place_jitter=seg_jitter,
                        link_quality=link_quality, pacing=pacing,
                    )
                    if user_cuts and _crosses_user_cut(state_t, play, user_cuts):
                        phrase_cost += 36.0
                    elif user_cuts and any(abs((state_t + play) - stamp) <= 0.10 for stamp in user_cuts):
                        phrase_cost -= 16.0
                    hero_save_cost = 42.0 if (save_heroes and clip_id in hero_clips and play < 2.8) else 0.0
                    speed_reg = abs(planned_speed - 1.0) * 5.0

                    base_out_feat = out_feat if out_feat is not None else _get_out_feat(track, clip_id, out_t)
                    next_out_feat_tx, next_out_glow_tx = _apply_tx_to_out_feat(tx, in_feat, base_out_feat, out_glow)
                    # eff_in_feat already has tx (including hflip) applied.
                    in_dir = _screen_travel_dir(eff_in_feat)
                    out_dir = _screen_travel_dir(next_out_feat_tx)
                    momentum_bonus, next_chain_len, next_chain_dir = join_directional_momentum(
                        chain_dir, chain_len, in_dir, out_dir, pacing=pacing,
                    )
                    diversity_cost = 0.0
                    jitter_pen = 0.0
                    if pacing != "emotional":
                        diversity_cost = _action_diversity_cost(seg_atype, recent_action_types, match_score=match_score)
                        if seg_jitter and has_coherent_pool and not is_anchor:
                            jitter_pen = 14.0
                        eff_q = quality * (0.45 if seg_jitter else (0.85 + 0.30 * min(1.0, seg_coh)))
                        q_cap = 4.2 if (phrase_mode == "ride" and seg_coh >= 0.55 and not seg_jitter) else 2.6
                        link_q = link_quality if last_feat is not None else 0.0
                        quality_reward = (eff_q * 9.5 + link_q * 5.0) * min(play, q_cap)
                    else:
                        quality_reward = quality * 14.0 * play

                    next_framing_run_len = (framing_run_len + 1) if (last_framing == seg_framing) else 1
                    comp_cost = 0.0
                    join_luma_diff = (
                        _luma_rgb_diffs(eff_out_feat, eff_in_feat)[0]
                        if (last_feat is not None and eff_out_feat is not None) else None
                    )
                    if last_feat is not None:
                        if last_framing == "closeup_face" and seg_framing == "closeup_face":
                            if 2 <= next_framing_run_len <= 3 and (join_luma_diff is None or join_luma_diff < 45.0):
                                comp_cost -= 10.0
                        elif last_framing in _ACTION_FRAMINGS and seg_framing in _ACTION_FRAMINGS:
                            last_atype = (last_unit or {}).get("action_type") or ""
                            clean_motion = (
                                not stopped
                                and not seg_reaction
                                and seg_atype != "reaction_hold"
                                and last_atype != "reaction_hold"
                                and (
                                    planned_tr in _LINK_TRANSITIONS
                                    or (
                                        eff_out_feat is not None
                                        and float(eff_out_feat[1]) >= 8.0
                                        and float(eff_in_feat[1]) >= 8.0
                                        and (
                                            (flow <= 16.0 and gap < 0.22)
                                            or cosine(eff_out_feat[0], eff_in_feat[0]) >= 0.25
                                        )
                                    )
                                )
                            )
                            if clean_motion:
                                comp_cost -= 7.0
                        elif last_framing == "closeup_face" and seg_framing in {"medium_action", "wide_sakuga"}:
                            bridged = (
                                planned_tr in _BRIDGE_TRANSITIONS
                                or planned_tr.startswith("luma_portal_")
                                or (planned_tr == "match" and (join_luma_diff is None or join_luma_diff < 50.0))
                            )
                            if not bridged:
                                comp_cost += 20.0
                        elif (pacing != "emotional"
                              and last_framing in {"medium_action", "wide_sakuga"}
                              and seg_framing == "closeup_face"
                              and seg_reaction):
                            comp_cost += 22.0
                    if pacing != "emotional":
                        if seg_dark and planned_tr != "luma_portal_dark":
                            comp_cost += 36.0
                        if seg_reaction and has_action_pool and not is_anchor:
                            comp_cost += 24.0
                        elif (has_coherent_pool and not is_anchor
                              and quality < 0.22 and seg_coh < 0.15 and seg_atype == "reaction_hold"):
                            comp_cost += 25.0
                        comp_cost += reaction_repeat_pen

                    phrase_boundary = bool(
                        cur_phrase and abs(state_t - float(cur_phrase.get("start", -9))) <= 0.12
                    )
                    bridged = planned_tr in {
                        "optical_flash", "neon_leak", "flash", "luma_portal_dark",
                        "luma_portal_bright", "silhouette_wipe", "whip_zoom_in",
                    } or (isinstance(join_mark, dict) and join_mark.get("flash"))
                    pal_cost = 0.0
                    next_palette_run = 1
                    next_palette_chain = seg_key_class
                    if last_feat is not None:
                        last_key = palette_chain or _seg_key_class(last_unit or {})
                        if last_key and seg_key_class and last_key == seg_key_class:
                            next_palette_run = palette_run + 1
                        pal_cost = palette_join_cost(
                            last_key, seg_key_class, 0,
                            phrase_boundary=phrase_boundary, bridged=bridged,
                            target_affinity=_affinity_at(state_t),
                        )
                        if last_key and seg_key_class and last_key == seg_key_class:
                            # Incremental chain reward: 3-5 shot runs are not farmed,
                            # and shot 6 does not unwind the previous -9.0 into +9.0.
                            pal_cost += palette_chain_increment(palette_run, next_palette_run)
                    else:
                        pal_cost = palette_join_cost(
                            "", seg_key_class, 0, target_affinity=_affinity_at(state_t),
                        )
                    snare_montage = bool(
                        phrase_mode == "flurry"
                        or (_snare_near(state_t, strong_snare_times) and phrase_mode in {"flurry", "action", "build"})
                    )
                    cause_bonus = cause_effect_chain_bonus(
                        kinetic_roles, seg_role, phrase_mode=phrase_mode, snare_montage=snare_montage,
                    )
                    next_roles = (tuple(kinetic_roles) + ((seg_role,) if seg_role else ()))[-3:]
                    visual_bonus = 0.0
                    if last_clip is None and visual_links:
                        if any(clip_id in (link["clip_a"], link["clip_b"]) for link in visual_links):
                            visual_bonus = -8.0
                    elif last_clip is not None:
                        pair_units = frozenset((
                            (last_clip, round(float(last_in), 2)),
                            (clip_id, round(float(seg_in), 2)),
                        ))
                        pair_clips = frozenset((("clip", last_clip), ("clip", clip_id)))
                        if pair_units in visual_pair_keys:
                            sim = visual_pair_sim.get(pair_units, 0.84)
                            visual_bonus = -22.0 - 12.0 * max(0.0, sim - 0.80)
                        elif pair_clips in visual_clip_pair_keys:
                            visual_bonus = -4.0
                    filler_pen = 0.0
                    if (seg_filler or seg_reaction) and pacing != "emotional" and phrase_mode in {
                        "flurry", "action", "build", "ride", None,
                    }:
                        filler_pen = 26.0
                    if float(seg.get("band_artifact_score") or 0.0) >= 0.58:
                        filler_pen += 40.0

                    step_rank = (
                        cut_cost + dur_cost + phrase_cost + hero_save_cost + speed_reg
                        + diversity_cost + jitter_pen + offbeat_pen + comp_cost
                        + (0.35 * pal_cost) + filler_pen + cause_bonus + visual_bonus
                        + momentum_bonus - quality_reward - bonus * 1.5 - internal_bonus
                        + bias_by_clip[clip_id] + repeat + black_penalty + overlap_pen + sem_cost
                    )
                    total_rank = state_rank + step_rank
                    next_t = state_t + play
                    rate = total_rank / max(0.5, next_t)
                    step.append({
                        "cost": raw_cost, "rank": total_rank, "rate": rate, "flow": flow, "bonus": bonus,
                        "internal_bonus": internal_bonus,
                        "play": play, "src_dur": src_dur, "planned_speed": planned_speed,
                        "snapped_boundary": snapped_boundary, "phrase_mode": phrase_mode or "action",
                        "out": out_t, "quality": quality,
                        "out_feat": next_out_feat_tx, "out_glow": next_out_glow_tx,
                        "track": track, "seg": seg, "state": state,
                        "sem_fit": sem_fit, "is_avoid": is_avoid,
                        "is_anchor": is_anchor, "anchor_key": anchor_key,
                        "match_score": match_score, "shared_motifs": shared_motifs,
                        "clip_sim": clip_sim,
                        "seg_motifs": seg_motifs, "planned_apex": planned_apex,
                        "tx": tx, "tx_lift": tx_lift, "planned_tr": planned_tr,
                        "anchor_xy": [round(float(anchor_xy[0]), 4), round(float(anchor_xy[1]), 4)],
                        "action_type": seg_atype, "in_place_jitter": seg_jitter,
                        "coherent_travel": round(seg_coh, 3),
                        "framing_class": seg_framing,
                        "unreadable_dark": seg_dark,
                        "static_reaction": seg_reaction,
                        "next_framing_run_len": next_framing_run_len,
                        "chain_dir": next_chain_dir, "chain_len": next_chain_len,
                        "portals": entry["portals"],
                        "palette_chain": next_palette_chain,
                        "palette_run": next_palette_run,
                        "kinetic_roles": next_roles,
                    })
            step.sort(key=lambda item: (item["rate"], 0 if item["seg"]["phase"] == "follow" else 1, -item["play"]))
            top_five = step[:5]
            if brief:
                anchor_cands = [it for it in step[5:] if it["is_anchor"]]
                if anchor_cands and not any(it["is_anchor"] for it in top_five):
                    top_five = top_five + [anchor_cands[0]]
            for item in top_five:
                parent = item["state"]
                seg_item = item["seg"]
                excerpt = excerpt_from(item["track"], seg_item, item["src_dur"])
                tx = item["tx"]
                is_bounce_tx = isinstance(tx, dict) and ("bounce_tail_s" in tx)
                right_tx = None if is_bounce_tx else tx
                reason = (
                    f"{seg_item['phase']} {seg_item['in']:.2f}-{item['out']:.2f}s, "
                    f"quality {item['quality']:.2f}, flow {item['flow']:.1f}, beat bonus {item['bonus']:.1f}"
                )
                if item["phrase_mode"] != "action":
                    reason += f", phrase {item['phrase_mode']}"
                if abs(item["planned_speed"] - 1.0) >= 0.04:
                    reason += f", beat-synced {item['planned_speed']:.2f}x"
                if item["internal_bonus"] >= 1.5:
                    reason += ", internal peak on beat"
                if item["is_anchor"]:
                    reason += ", climax anchor"
                    if item["planned_apex"]:
                        reason += f" (apex locked @ {item['planned_apex']['target_beat']:.2f}s)"
                elif brief and abs(item["sem_fit"]) >= 0.15:
                    reason += f", fit {item['sem_fit']:+.2f}"
                if item["shared_motifs"]:
                    reason += f", motif {'/'.join(item['shared_motifs'][:2])}"
                if tx:
                    reason += f", tx {','.join(sorted(tx.keys()))}"
                if item["planned_tr"] not in {"cut", ""}:
                    reason += f", link {item['planned_tr']}"
                if item["bonus"] < 0.4 and item["play"] >= 0.8:
                    reason += "; held the action past a weak beat"
                candidates = []
                for other in top_five[:5]:
                    if other["flow"] > item["flow"] + 0.5:
                        why = "higher flow cost"
                    elif other["quality"] + 0.08 < item["quality"]:
                        why = "lower highlight salience"
                    elif other["bonus"] + 0.3 < item["bonus"]:
                        why = "weaker beat bonus"
                    elif other is item:
                        why = "chosen"
                    else:
                        why = "ranked lower"
                    candidates.append({
                        "clip": other["track"]["clip"],
                        "in": other["seg"]["in"],
                        "out": round(other["out"], 2),
                        "phase": other["seg"]["phase"],
                        "quality": round(other["quality"], 2),
                        "flow": round(other["flow"], 1),
                        "beat": round(other["bonus"], 2),
                        "reason": why,
                    })
                shot = {
                    "excerpt": excerpt,
                    "start": round(parent["t"], 3),
                    "end": round(parent["t"] + item["play"], 3),
                    "transition": "cut",
                    "planned_transition": item["planned_tr"],
                    "transition_anchor_xy": item["anchor_xy"],
                    "transform": dict(right_tx) if isinstance(right_tx, dict) else None,
                    "transform_lift": round(float(item["tx_lift"]), 3),
                    "action_type": item["action_type"],
                    "in_place_jitter": bool(item["in_place_jitter"]),
                    "coherent_travel": float(item["coherent_travel"]),
                    "framing_class": item["framing_class"],
                    "unreadable_dark": bool(item["unreadable_dark"]),
                    "static_reaction": bool(item["static_reaction"]),
                    "effect": "none",
                    "flow": round(item["flow"], 1),
                    "beat": round(item["bonus"], 2),
                    "phase": seg_item["phase"],
                    "quality": round(item["quality"], 3),
                    "tier": excerpt["tier"],
                    "planned_speed": item["planned_speed"],
                    "phrase_mode": item["phrase_mode"],
                    "phrase_boundary": bool(item["snapped_boundary"]),
                    "moment_id": seg_item.get("moment_id") or "",
                    "moment_action": seg_item.get("action") or "",
                    "mood": seg_item.get("mood") or "",
                    "semantic_fit": round(float(item["sem_fit"]), 3),
                    "anchor": bool(item["is_anchor"]),
                    "apex_t": seg_item.get("apex_t"),
                    "motifs": list(seg_item.get("motifs") or ()),
                    "camera_axis": str(seg_item.get("camera_axis") or ""),
                    "portal_hint": seg_item.get("portal_hint") if seg_item.get("portal_hint") is not None else "",
                    "match_cut_score": round(float(item["match_score"]), 3),
                    "shared_motifs": list(item["shared_motifs"]),
                    "clip_sim": (
                        round(float(item["clip_sim"]), 4)
                        if item.get("clip_sim") is not None else None
                    ),
                    "planned_apex": item["planned_apex"],
                    "reason": reason,
                    "candidates": candidates,
                }
                clip_id = item["track"]["clip"]
                next_out_feat = item["out_feat"]
                next_streak = (parent["short_streak"] + 1) if item["play"] < 1.15 else 0
                next_counts = dict(parent["clip_counts"])
                next_counts[clip_id] = next_counts.get(clip_id, 0) + 1
                next_last_t = dict(parent.get("clip_last_t") or {})
                next_last_t[clip_id] = round(float(parent["t"]), 3)
                next_recent = (parent["recent_clips"] + (clip_id,))[-2:]
                next_spans = parent["used_spans"] + ((clip_id, round(float(seg_item["in"]), 2), round(float(item["out"]), 2)),)
                next_anchors = parent["used_anchors"] | ({item["anchor_key"]} if item["anchor_key"] else set())
                seg_mid = seg_item.get("moment_id") or ""
                next_moments = parent["used_moments"] | ({f"c{clip_id}:{seg_mid}"} if seg_mid else set())
                next_avoid_time = parent["avoid_time"] + (item["play"] if item["is_avoid"] else 0.0)
                next_rev = parent["rev_count"] + (1 if isinstance(tx, dict) and tx.get("reverse") else 0)
                next_bounce = parent["bounce_count"] + (1 if is_bounce_tx else 0)
                next_vflip = parent["vflip_count"] + (1 if isinstance(tx, dict) and tx.get("vflip") else 0)
                next_portal = parent["portal_count"] + (
                    1 if item["planned_tr"] in {"luma_portal_dark", "luma_portal_bright", "silhouette_wipe"} else 0
                )
                next_atypes = (parent["recent_action_types"] + (item["action_type"],))[-3:]
                next_shots = list(parent["shots"])
                if is_bounce_tx and next_shots:
                    prev_shot = dict(next_shots[-1])
                    prev_tx = dict(prev_shot.get("transform") or {})
                    prev_tx["bounce_tail_s"] = tx["bounce_tail_s"]
                    prev_shot["transform"] = prev_tx
                    next_shots[-1] = prev_shot
                next_shots.append(shot)
                pool.append({
                    "cost": item["cost"],
                    "rank": item["rank"],
                    "rate": item["rate"],
                    "t": parent["t"] + item["play"],
                    "short_streak": next_streak,
                    "last": {
                        "clip": clip_id, "track": item["track"],
                        "in": seg_item["in"], "out": item["out"], "out_feat": next_out_feat,
                        "out_glow": item["out_glow"], "portals": item["portals"],
                        "unit": seg_item, "tx": right_tx,
                        "shot": shot, "phase": seg_item["phase"],
                        "motifs": item["seg_motifs"],
                    },
                    "used": parent["used"] | {clip_id},
                    "used_spans": next_spans,
                    "clip_counts": next_counts,
                    "clip_last_t": next_last_t,
                    "recent_clips": next_recent,
                    "used_anchors": next_anchors,
                    "used_moments": next_moments,
                    "avoid_time": next_avoid_time,
                    "rev_count": next_rev,
                    "bounce_count": next_bounce,
                    "vflip_count": next_vflip,
                    "portal_count": next_portal,
                    "chain_dir": item["chain_dir"],
                    "chain_len": item["chain_len"],
                    "last_framing": item["framing_class"],
                    "framing_run_len": item["next_framing_run_len"],
                    "used_reaction_clips": parent["used_reaction_clips"] | (
                        {clip_id} if item["static_reaction"] else frozenset()
                    ),
                    "recent_action_types": next_atypes,
                    "palette_chain": item.get("palette_chain") or "",
                    "palette_run": int(item.get("palette_run") or 0),
                    "kinetic_roles": item.get("kinetic_roles") or (),
                    "shots": next_shots,
                })
        if not pool:
            break
        pool.sort(key=lambda item: (item["rate"], -item["t"]))
        beam, seen = [], set()
        for item in pool:
            key = tuple(
                (shot["excerpt"]["clip"], round(shot["excerpt"]["start"], 1), round(shot["end"] - shot["start"], 1))
                for shot in item["shots"]
            )
            if key in seen:
                continue
            seen.add(key)
            beam.append(item)
            if len(beam) >= width:
                break
        if beam and min(item["t"] for item in beam) >= duration - 0.3:
            done.extend(beam)
            break
    done.extend(beam)

    def _final_rank(item):
        missing = len(all_anchor_keys - item["used_anchors"]) if all_anchor_keys else 0
        n_shots = max(1, len(item.get("shots") or ()))
        rev_over = max(0, int(item.get("rev_count", 0)) - int(n_shots * 0.25))
        return (
            item["rank"] / max(0.5, item["t"])
            + max(0.0, duration - item["t"]) * 8.0
            + missing * 120.0
            + rev_over * 180.0,
            -item["t"],
        )

    ranked = sorted(done, key=_final_rank)
    brief_summary = None
    if brief:
        brief_summary = {
            "source": brief.get("source", "local"),
            "tone": brief.get("tone", ""),
            "pacing": brief.get("pacing", ""),
            "prefer_tags": list(brief.get("prefer_tags") or []),
            "avoid_tags": list(brief.get("avoid_tags") or []),
            "max_avoid_ratio": brief.get("max_avoid_ratio", 0.15),
            "climax": climax,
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
                for a in acts
            ],
        }
    sequences, seen = [], set()
    for item in ranked:
        if not item["shots"]:
            continue
        plan = _fit(item["shots"], duration)
        plan = _lock_plan_to_beats(plan, duration, beat_snare_times, max_err=0.06)
        key = tuple(
            (shot["excerpt"]["clip"], round(shot["excerpt"]["start"], 1), round(shot["excerpt"]["dur"], 1))
            for shot in plan
        )
        if key in seen:
            continue
        seen.add(key)
        seq = {
            "plan": plan,
            "cost": round(item["rank"] / max(0.5, item["t"]), 2),
            "phrases": phrases,
            "climax": climax,
        }
        if brief_summary is not None:
            seq["brief"] = brief_summary
        sequences.append(seq)
        if len(sequences) >= 3:
            break
    if not sequences:
        raise ValueError("Could not place any shots.")
    return sequences


def beam_plan(tracks, beats, duration, start, kicks=None, downbeats=None, note="", drops=None,
              brief=None, snares=None, risers=None, sub_beats=None):
    return search(
        tracks, beats, duration, start, kicks, downbeats, note,
        drops=drops, brief=brief, snares=snares, risers=risers, sub_beats=sub_beats,
    )[0]["plan"]


def _norm_graph_units(units):
    """Normalize list or {clip_id: [unit, ...]} into [(unit_key, clip_id, unit_dict), ...]."""
    out = []
    if isinstance(units, dict):
        for clip_id, items in units.items():
            for idx, unit in enumerate(items or ()):
                if not isinstance(unit, dict):
                    continue
                cid = unit.get("clip", clip_id)
                uid = str(unit.get("id") or f"u{idx}")
                prefix = f"{cid}:"
                key = uid if (cid is not None and uid.startswith(prefix)) else (f"{cid}:{uid}" if cid is not None else uid)
                out.append((key, cid, unit))
    else:
        for idx, unit in enumerate(units or ()):
            if not isinstance(unit, dict):
                continue
            cid = unit.get("clip")
            uid = str(unit.get("id") or f"u{idx}")
            prefix = f"{cid}:"
            key = uid if (cid is not None and uid.startswith(prefix)) else (f"{cid}:{uid}" if cid is not None else uid)
            out.append((key, cid, unit))
    return out


def _sig_to_feat(sig, embed_source=None, shot_bounds=None, use_clip=False, t_override=None):
    """Convert an enter_sig/exit_sig dict into the 10-tuple feature format used by _pair_metrics."""
    sig = sig or {}
    mv = {"dx": float(sig.get("dx", 0.0)), "dy": float(sig.get("dy", 0.0)), "mag": float(sig.get("mag", 0.0))}
    mag = float(mv["mag"])
    fg = sig.get("fg") or {}
    scale = float(fg.get("blob", 0.0))
    cx = float(fg.get("cx", 0.5))
    cy = float(fg.get("cy", 0.5))
    raw_cam = sig.get("camera") or {}
    cam_feat = {"dx": float(raw_cam.get("dx", 0.0)), "dy": float(raw_cam.get("dy", 0.0))}
    if "zoom" in raw_cam and raw_cam["zoom"] is not None:
        cam_feat["zoom"] = float(raw_cam["zoom"])
    if "roll" in raw_cam and raw_cam["roll"] is not None:
        cam_feat["roll"] = float(raw_cam["roll"])
    if "y" in sig and sig["y"] is not None:
        cam_feat["_y"] = float(sig["y"])
    if all(k in sig and sig[k] is not None for k in ("r", "g", "b")):
        cam_feat["_rgb"] = (float(sig["r"]), float(sig["g"]), float(sig["b"]))
    grid = sig.get("fg_grid") or None
    raw_eoh = sig.get("eoh")
    eoh = raw_eoh if _has_nonzero_eoh(raw_eoh) else None
    t_val = float(sig.get("t", 0.0)) if t_override is None else float(t_override)
    vec = sig.get("fg_vector") or sig.get("vector")
    if not vec:
        vec = (
            nearest_fg_vector(embed_source, t_val, slack=0.45, shot_bounds=shot_bounds)
            if (use_clip and embed_source) else None
        )
    return (mv, mag, scale, cx, cy, cam_feat, False, vec, grid, eoh)


def _classify_link_kind(unit_a, unit_b, out_feat, in_feat, gap, match_score):
    """Classify the editorial link character between unit_a's exit and unit_b's entry."""
    luma_diff, _ = _luma_rgb_diffs(out_feat, in_feat)
    if match_score >= 0.72 and (luma_diff is None or luma_diff < 45.0):
        return "match"
    glow_a = (unit_a.get("exit_sig") or {}).get("glow") or {}
    glow_b = (unit_b.get("enter_sig") or {}).get("glow") or {}
    if float(glow_a.get("br_area", 0.0)) >= 0.005 and float(glow_b.get("br_area", 0.0)) >= 0.005:
        gdist = (
            abs(float(glow_a.get("br_cx", 0.5)) - float(glow_b.get("br_cx", 0.5)))
            + abs(float(glow_a.get("br_cy", 0.5)) - float(glow_b.get("br_cy", 0.5)))
        )
        dh = abs(int(glow_a.get("br_hue", 0)) - int(glow_b.get("br_hue", 0)))
        if dh > 6:
            dh = 12 - dh
        if gdist <= 0.30 and dh <= 2:
            return "glow_match"
    scale_diff = float(in_feat[2]) - float(out_feat[2])
    if scale_diff >= 0.14:
        return "zoom_in"
    if scale_diff <= -0.14:
        return "zoom_out"
    or_, ir = out_feat[5].get("roll"), in_feat[5].get("roll")
    if or_ is not None and ir is not None and abs(float(or_)) >= 0.8 and abs(float(ir)) >= 0.8 and float(or_) * float(ir) > 0:
        return "spin"
    if (unit_a.get("action_type") == "impact_burst" or unit_b.get("action_type") == "impact_burst") and gap < 0.22:
        return "impact"
    if float(out_feat[1]) >= 10.0 and float(in_feat[1]) >= 10.0 and cosine(out_feat[0], in_feat[0]) >= 0.35:
        return "whip"
    return "cut"


def _fast_screen_cost(out_feat, in_feat, out_motifs, in_motifs):
    """Cheap scalar Stage-1 join estimate (omitting 12-cell/8-bin/512-d inner loops)."""
    out_mv, out_mag, out_sc, out_cx, out_cy, out_cam, _oh, _ov, _og, _oe = out_feat
    in_mv, in_mag, in_sc, in_cx, in_cy, in_cam, _ih, _iv, _ig, _ie = in_feat
    direction = 0.0 if (out_mag < 3.0 and in_mag < 3.0) else 22.0 * (1.0 - cosine(out_mv, in_mv))
    speed = abs(out_mag - in_mag) * 0.4
    framing = 40.0 * (abs(out_cx - in_cx) + abs(out_cy - in_cy))
    cam = 4.0 * (1.0 - cosine(out_cam, in_cam))
    gap = abs(out_sc - in_sc)
    scale_cost = 48.0 * gap + (20.0 if gap >= 0.18 else 0.0)
    stopped = 22.0 if (out_mag >= 12.0 and in_mag < 4.0) else 0.0
    m_bonus = 0.0
    if out_motifs and in_motifs and gap < 0.22 and (out_motifs & in_motifs):
        m_bonus = -14.0
    return direction + speed + framing + cam + scale_cost + stopped + m_bonus


def _cos_xy(ax, ay, bx, by):
    denom = ((ax * ax + ay * ay) * (bx * bx + by * by)) ** 0.5
    if denom < 0.5:
        return 0.0
    return (ax * bx + ay * by) / denom


def _fast_screen_scalar(out_dx, out_dy, out_mag, out_sc, out_cx, out_cy, out_cdx, out_cdy,
                        in_dx, in_dy, in_mag, in_sc, in_cx, in_cy, in_cdx, in_cdy,
                        has_shared_motif):
    direction = 0.0 if (out_mag < 3.0 and in_mag < 3.0) else 22.0 * (1.0 - _cos_xy(out_dx, out_dy, in_dx, in_dy))
    speed = abs(out_mag - in_mag) * 0.4
    framing = 40.0 * (abs(out_cx - in_cx) + abs(out_cy - in_cy))
    cam = 4.0 * (1.0 - _cos_xy(out_cdx, out_cdy, in_cdx, in_cdy))
    gap = abs(out_sc - in_sc)
    scale_cost = 48.0 * gap + (20.0 if gap >= 0.18 else 0.0)
    stopped = 22.0 if (out_mag >= 12.0 and in_mag < 4.0) else 0.0
    m_bonus = -14.0 if (has_shared_motif and gap < 0.22) else 0.0
    return direction + speed + framing + cam + scale_cost + stopped + m_bonus


def _fast_screen_cost_tx(a, b):
    """Transform-aware Stage-1 scalar bound across identity, hflip, reverse, and bounce_tail."""
    out_f = a["exit_feat"]
    in_f = b["enter_feat"]
    shared_m = bool(a["motifs_out"] and b["motifs_in"] and (a["motifs_out"] & b["motifs_in"]))

    o_mv, o_mag, o_sc, o_cx, o_cy, o_cam = out_f[0], out_f[1], out_f[2], out_f[3], out_f[4], out_f[5]
    o_dx, o_dy = float(o_mv.get("dx", 0.0)), float(o_mv.get("dy", 0.0))
    o_cdx, o_cdy = float(o_cam.get("dx", 0.0)), float(o_cam.get("dy", 0.0))

    i_mv, i_mag, i_sc, i_cx, i_cy, i_cam = in_f[0], in_f[1], in_f[2], in_f[3], in_f[4], in_f[5]
    i_dx, i_dy = float(i_mv.get("dx", 0.0)), float(i_mv.get("dy", 0.0))
    i_cdx, i_cdy = float(i_cam.get("dx", 0.0)), float(i_cam.get("dy", 0.0))

    best = _fast_screen_scalar(
        o_dx, o_dy, o_mag, o_sc, o_cx, o_cy, o_cdx, o_cdy,
        i_dx, i_dy, i_mag, i_sc, i_cx, i_cy, i_cdx, i_cdy, shared_m,
    )

    if b["can_hflip"]:
        h_cost = _fast_screen_scalar(
            o_dx, o_dy, o_mag, o_sc, o_cx, o_cy, o_cdx, o_cdy,
            -i_dx, i_dy, i_mag, i_sc, 1.0 - float(i_cx), i_cy, -i_cdx, i_cdy, shared_m,
        ) + 1.5
        if h_cost < best:
            best = h_cost

    if b["rev_enter_feat"] is not None:
        rf = b["rev_enter_feat"]
        r_mv, r_mag, r_sc, r_cx, r_cy, r_cam = rf[0], rf[1], rf[2], rf[3], rf[4], rf[5]
        r_cost = _fast_screen_scalar(
            o_dx, o_dy, o_mag, o_sc, o_cx, o_cy, o_cdx, o_cdy,
            float(r_mv.get("dx", 0.0)), float(r_mv.get("dy", 0.0)), r_mag, r_sc, r_cx, r_cy,
            float(r_cam.get("dx", 0.0)), float(r_cam.get("dy", 0.0)), shared_m,
        ) + 5.5
        if r_cost < best:
            best = r_cost

    if o_mag >= 14.0 and a["allows_bounce"] and _cos_xy(o_dx, o_dy, i_dx, i_dy) < -0.35:
        b_cost = _fast_screen_scalar(
            -o_dx, -o_dy, o_mag, o_sc, o_cx, o_cy, -o_cdx, -o_cdy,
            i_dx, i_dy, i_mag, i_sc, i_cx, i_cy, i_cdx, i_cdy, shared_m,
        ) + 4.5
        if b_cost < best:
            best = b_cost
    return best


def build_link_graph(units, tracks=None, top_k=12, embed_by_clip=None):
    """Build a sparse Top-K outgoing link graph across atomic action units with boundary sliding.

    Returns ``graph[unit_a_key] -> list[dict]`` sorted by ascending ``cost`` (up to ``top_k``
    entries), each entry containing ``target``, ``cost``, ``link_kind``, ``match_score``,
    ``slide_out``, ``slide_in``, ``transform``, and ``transform_lift``.
    """
    norm_units = _norm_graph_units(units)
    if not norm_units:
        return {}
    top_k = max(1, int(top_k or 12))

    if isinstance(tracks, dict):
        tracks_by_clip = dict(tracks)
    elif isinstance(tracks, (list, tuple)):
        tracks_by_clip = {tr["clip"]: tr for tr in tracks if isinstance(tr, dict) and "clip" in tr}
    else:
        tracks_by_clip = {}

    track_samples = {}
    track_times = {}
    tags_by_clip = {}
    for cid, tr in tracks_by_clip.items():
        samples = tr.get("samples") or []
        track_samples[cid] = samples
        track_times[cid] = [float(s.get("t", 0.0)) for s in samples]
        tags_by_clip[cid] = frozenset(tr.get("distinctive") or ())

    embed_sources = {}
    if isinstance(embed_by_clip, dict):
        embed_sources.update(embed_by_clip)
    for cid, tr in tracks_by_clip.items():
        if cid not in embed_sources and tr.get("vectors"):
            embed_sources[cid] = tr
    use_clip = (USE_CLIP is not False) and any(bool(src) for src in embed_sources.values())

    tag_cost_cache = {}

    def _tag_cost(cid_a, cid_b):
        if cid_a is None or cid_b is None or cid_a == cid_b:
            return 0.0
        key = (cid_a, cid_b)
        cached = tag_cost_cache.get(key)
        if cached is not None:
            return cached
        a_tags = tags_by_clip.get(cid_a)
        b_tags = tags_by_clip.get(cid_b)
        val = (1.0 - (len(a_tags & b_tags) / len(a_tags | b_tags))) if (a_tags and b_tags) else 0.0
        tag_cost_cache[key] = val
        tag_cost_cache[(cid_b, cid_a)] = val
        return val

    def _fast_pair_eval(node_a, node_b, out_f, in_f, t_cost, is_baseline=False):
        tx, m = best_transform_for_pair(
            node_a["unit"], node_b["unit"], out_f, in_f,
            node_a["phase_out"], node_b["phase_in"], t_cost, use_clip,
            out_motifs=node_a["motifs_out"], in_motifs=node_b["motifs_in"],
            embed_source_right=embed_sources.get(node_b["clip"]),
            shot_bounds_right=node_b["shot_bounds"],
            tracks=tracks_by_clip,
            pre_hflip=node_b["enter_hflip"] if is_baseline else None,
            pre_rev=node_b["rev_enter_feat"],
            pre_vflip=node_b["enter_vflip"] if is_baseline else None,
            allows_bounce=node_a["allows_bounce"],
            vflip_ok=node_b["vflip_ok"],
            use_pre=True,
        )
        return m["cost"], m["match_score"], m["gap"], tx, m["transform_lift"]

    # Precompute immutable per-unit signatures and feature tuples once in O(N).
    pre = []
    distinct_clips = set()
    for u_key, cid, u in norm_units:
        if cid is not None:
            distinct_clips.add(cid)
        exit_sig = u.get("exit_sig") or {}
        enter_sig = u.get("enter_sig") or {}
        shot_bounds = u.get("shot_bounds")
        out_t = round(float(u.get("out", exit_sig.get("t", 0.0))), 2)
        in_t = round(float(u.get("in", enter_sig.get("t", 0.0))), 2)
        out_win = u.get("out_window") or [out_t, out_t]
        in_win = u.get("in_window") or [in_t, in_t]
        out_lo, out_hi = float(out_win[0]), float(out_win[1])
        in_lo, in_hi = float(in_win[0]), float(in_win[1])
        if shot_bounds and len(shot_bounds) >= 2:
            s0, s1 = float(shot_bounds[0]), float(shot_bounds[1])
            out_lo, out_hi = max(s0, out_lo), min(s1, out_hi)
            in_lo, in_hi = max(s0, in_lo), min(s1, in_hi)
        emb = embed_sources.get(cid)
        exit_feat = _sig_to_feat(exit_sig, emb, shot_bounds, use_clip, t_override=out_t)
        enter_feat = _sig_to_feat(enter_sig, emb, shot_bounds, use_clip, t_override=in_t)
        can_hflip = bool(u.get("can_hflip", True))
        hflip_vec = (
            nearest_fg_vector(emb, in_t, slack=0.45, shot_bounds=shot_bounds, hflip=True)
            if (can_hflip and use_clip and emb) else None
        )
        enter_hflip = transform_feat_hflip(enter_feat, vec_hflip=hflip_vec) if can_hflip else None
        rev_u = transform_unit_reverse(u)
        rev_enter_feat = (
            _sig_to_feat(
                rev_u["enter_sig"], emb, shot_bounds, use_clip,
                t_override=float(rev_u["enter_sig"].get("t", out_t)),
            )
            if (rev_u is not None and isinstance(rev_u.get("enter_sig"), dict)) else None
        )
        vflip_ok = _vflip_eligible(u)
        enter_vflip = transform_feat_vflip(enter_feat) if vflip_ok else None
        motifs_out = _norm_motifs(exit_sig) | _norm_motifs(u)
        motifs_in = _norm_motifs(enter_sig) | _norm_motifs(u)
        atype = u.get("action_type") or ""
        phase_out = "impact" if atype == "impact_burst" else "follow"
        phase_in = "impact" if atype == "impact_burst" else "enter"
        pre.append({
            "key": u_key,
            "clip": cid,
            "unit": u,
            "out_t": out_t,
            "in_t": in_t,
            "out_win": (out_lo, out_hi),
            "in_win": (in_lo, in_hi),
            "shot_bounds": shot_bounds,
            "exit_feat": exit_feat,
            "enter_feat": enter_feat,
            "can_hflip": can_hflip,
            "enter_hflip": enter_hflip,
            "rev_enter_feat": rev_enter_feat,
            "allows_bounce": _allows_bounce_tail(u),
            "vflip_ok": vflip_ok,
            "enter_vflip": enter_vflip,
            "glow_out": exit_sig.get("glow") if isinstance(exit_sig, dict) else None,
            "glow_in": enter_sig.get("glow") if isinstance(enter_sig, dict) else None,
            "motifs_out": motifs_out,
            "motifs_in": motifs_in,
            "phase_out": phase_out,
            "phase_in": phase_in,
        })

    multi_clip = len(distinct_clips) > 1
    screen_limit = max(top_k + 6, 18)
    promising_cost_threshold = 28.0
    refine_limit = min(top_k, 8)

    slide_feat_cache = {}

    def _feat_at(node, side, t_cand):
        cache_key = (node["key"], side, t_cand)
        cached = slide_feat_cache.get(cache_key)
        if cached is not None:
            return cached
        cid = node["clip"]
        emb = embed_sources.get(cid)
        samples = track_samples.get(cid)
        if samples:
            sample = _nearest_sample(track_times[cid], samples, t_cand)
            mv = travel(sample)
            look = sample.get("look") or {}
            raw_cam = sample.get("camera") or {}
            cam_feat = {"dx": float(raw_cam.get("dx", 0.0)), "dy": float(raw_cam.get("dy", 0.0))}
            if "zoom" in raw_cam and raw_cam["zoom"] is not None:
                cam_feat["zoom"] = float(raw_cam["zoom"])
            if "roll" in raw_cam and raw_cam["roll"] is not None:
                cam_feat["roll"] = float(raw_cam["roll"])
            if "y" in look and look["y"] is not None:
                cam_feat["_y"] = float(look["y"])
            if all(k in look and look[k] is not None for k in ("r", "g", "b")):
                cam_feat["_rgb"] = (float(look["r"]), float(look["g"]), float(look["b"]))
            grid = look.get("fg_grid") or None
            raw_eoh = look.get("eoh")
            eoh = raw_eoh if _has_nonzero_eoh(raw_eoh) else None
            vec = (
                nearest_fg_vector(emb, t_cand, slack=0.45, shot_bounds=node["shot_bounds"])
                if (use_clip and emb) else None
            )
            feat = (
                mv,
                float(mv.get("mag") or 0.0),
                scale_of(sample),
                float(look.get("act_cx", look.get("fg_cx", look.get("cx", 0.5)))),
                float(look.get("act_cy", look.get("fg_cy", look.get("cy", 0.5)))),
                cam_feat,
                bool(sample.get("hold")),
                vec,
                grid,
                eoh,
            )
        else:
            base = node["exit_feat"] if side == "out" else node["enter_feat"]
            vec = (
                nearest_fg_vector(emb, t_cand, slack=0.45, shot_bounds=node["shot_bounds"])
                if (use_clip and emb) else base[7]
            )
            feat = (base[0], base[1], base[2], base[3], base[4], base[5], base[6], vec, base[8], base[9])
        slide_feat_cache[cache_key] = feat
        return feat

    def _clamped_offsets(base_t, win):
        lo, hi = win
        if hi <= lo + 1e-6:
            return [round(base_t, 2)]
        vals = []
        for off in (-0.2, 0.0, 0.2):
            v = round(max(lo, min(hi, base_t + off)), 2)
            if v not in vals:
                vals.append(v)
        return vals

    graph = {}
    for a in pre:
        cid_a = a["clip"]
        key_a = a["key"]
        # Stage 1: fast transform-aware scalar screen across all eligible targets.
        screened = []
        for b in pre:
            cid_b = b["clip"]
            if multi_clip:
                if cid_a is not None and cid_a == cid_b:
                    continue
            elif key_a == b["key"]:
                continue
            s1 = _fast_screen_cost_tx(a, b)
            screened.append((s1, b))

        if len(screened) > screen_limit:
            screened.sort(key=lambda item: item[0])
            screened = screened[:screen_limit]

        # Stage 2: exact transform-aware evaluation at baseline boundaries.
        evaluated = []
        for _s1, b in screened:
            t_cost = _tag_cost(cid_a, b["clip"])
            cost0, match0, gap0, tx0, lift0 = _fast_pair_eval(
                a, b, a["exit_feat"], b["enter_feat"], t_cost, is_baseline=True,
            )
            evaluated.append((cost0, match0, gap0, tx0, lift0, t_cost, b))

        evaluated.sort(key=lambda item: (item[0], -item[1], item[6]["key"]))

        # Stage 3: boundary sliding refinement on promising candidates.
        out_cands = _clamped_offsets(a["out_t"], a["out_win"])
        can_slide_a = len(out_cands) > 1
        refined = []
        for idx, (cost0, match0, gap0, tx0, lift0, t_cost, b) in enumerate(evaluated):
            best_cost = cost0
            best_match = match0
            best_gap = gap0
            best_tx = tx0
            best_lift = lift0
            best_out_t = a["out_t"]
            best_in_t = b["in_t"]
            best_out_f = a["exit_feat"]
            best_in_f = b["enter_feat"]

            promising = (cost0 <= promising_cost_threshold or match0 >= 0.42)
            in_cands = _clamped_offsets(b["in_t"], b["in_win"])
            can_slide_b = len(in_cands) > 1
            has_slide_data = bool(track_samples.get(cid_a) or track_samples.get(b["clip"]) or use_clip)

            if idx < refine_limit and promising and has_slide_data and (can_slide_a or can_slide_b):
                # Test up to 3 out offsets against baseline in, then up to 3 in offsets against best out.
                for t_out_c in out_cands:
                    if t_out_c == a["out_t"]:
                        continue
                    f_out = _feat_at(a, "out", t_out_c)
                    c_val, m_val, g_val, tx_c, lift_c = _fast_pair_eval(
                        a, b, f_out, b["enter_feat"], t_cost, is_baseline=False,
                    )
                    if (c_val < best_cost - 1e-6) or (abs(c_val - best_cost) <= 1e-6 and m_val > best_match):
                        best_cost, best_match, best_gap = c_val, m_val, g_val
                        best_tx, best_lift = tx_c, lift_c
                        best_out_t, best_out_f = t_out_c, f_out

                for t_in_c in in_cands:
                    if t_in_c == b["in_t"] and best_out_t == a["out_t"]:
                        continue
                    f_in = _feat_at(b, "in", t_in_c)
                    c_val, m_val, g_val, tx_c, lift_c = _fast_pair_eval(
                        a, b, best_out_f, f_in, t_cost, is_baseline=False,
                    )
                    if (c_val < best_cost - 1e-6) or (abs(c_val - best_cost) <= 1e-6 and m_val > best_match):
                        best_cost, best_match, best_gap = c_val, m_val, g_val
                        best_tx, best_lift = tx_c, lift_c
                        best_in_t, best_in_f = t_in_c, f_in

            if isinstance(best_tx, dict) and best_tx.get("reframe_target") == "glow":
                kind = "glow_match"
            else:
                kind = _classify_link_kind(a["unit"], b["unit"], best_out_f, best_in_f, best_gap, best_match)
            refined.append({
                "target": b["key"],
                "cost": round(best_cost, 3),
                "link_kind": kind,
                "match_score": round(best_match, 3),
                "slide_out": round(best_out_t, 2),
                "slide_in": round(best_in_t, 2),
                "transform": best_tx,
                "transform_lift": round(best_lift, 3),
            })

        refined.sort(key=lambda item: (item["cost"], -item["match_score"], item["target"]))
        graph[key_a] = refined[:top_k]

    return graph

