"""Search shot sequences by how the touching frames move. The beat is a bonus."""
from bisect import bisect_left

from . import handles as _handles
from .audio import phrase_at, section_cuts, segment_phrases
from .embed import cosine as vector_cosine, nearest_fg_vector, tag_jaccard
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


def _match_cut_score_from_feats(out_feat, in_feat, gap, shared_motifs, use_clip):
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
        g_sim = max(0.0, min(1.0, 1.0 - fg_grid_cost(out_grid, in_grid)))
        total_w += 0.30
        acc += 0.30 * g_sim

    has_eoh = bool(out_eoh and in_eoh)
    if has_eoh:
        e_sim = max(0.0, min(1.0, 1.0 - eoh_cost(out_eoh, in_eoh)))
        total_w += 0.15
        acc += 0.15 * e_sim

    has_clip = bool(use_clip and out_v and in_v)
    if has_clip:
        raw_sim = vector_cosine(out_v, in_v)
        c_sim = max(0.0, min(1.0, (raw_sim - 0.20) / 0.70))
        total_w += 0.25
        acc += 0.25 * c_sim

    score = acc / total_w if total_w > 0.0 else 0.0

    # Camera zoom / roll alignment nudge.
    oz, iz = out_cam.get("zoom"), in_cam.get("zoom")
    if oz is not None and iz is not None and abs(float(oz)) >= 0.8 and abs(float(iz)) >= 0.8:
        score += 0.05 if float(oz) * float(iz) > 0 else -0.05
    or_, ir = out_cam.get("roll"), in_cam.get("roll")
    if or_ is not None and ir is not None and abs(float(or_)) >= 0.8 and abs(float(ir)) >= 0.8:
        score += 0.05 if float(or_) * float(ir) > 0 else -0.05

    has_motif = bool(shared_motifs and gap < 0.22)
    if has_motif:
        hi_count = sum(1 for m in shared_motifs if m in HIGH_SPECIFICITY_MOTIFS)
        if hi_count >= 2:
            score += 0.26
        elif hi_count >= 1:
            score += 0.20
        else:
            score += 0.14
    elif not (has_grid or has_eoh or has_clip):
        # Unverified metadata-free joins stay below the rapid motif-montage gate unless moving tightly.
        score *= 0.82

    if gap >= 0.28:
        score *= 0.55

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


def _pair_metrics(out_feat, in_feat, out_phase, in_phase, tag_cost, use_clip, out_motifs=(), in_motifs=()):
    """Compute (flow_cost, gap, stopped, match_score, shared_motifs) from precomputed frame features."""
    out_mag, in_mag = out_feat[1], in_feat[1]
    if out_mag < 3 and in_mag < 3:
        direction = 0.0
    else:
        direction = 22 * (1 - cosine(out_feat[0], in_feat[0]))
    speed = abs(out_mag - in_mag) * 0.4
    framing = 40 * (abs(out_feat[3] - in_feat[3]) + abs(out_feat[4] - in_feat[4]))
    out_cam, in_cam = out_feat[5], in_feat[5]
    cam = 4 * (1 - cosine(out_cam, in_cam))
    gap = abs(out_feat[2] - in_feat[2])
    scale_cost = 48 * gap + (20 if gap >= 0.18 else 0)
    cost = direction + speed + framing + cam + scale_cost
    # A moving action that lands on a held frame stops dead. That is the flying shot into a close-up.
    stopped = out_mag >= 12 and (in_feat[6] or in_mag < 4)
    if stopped:
        cost += 22
    if gap < 0.18 and out_phase in {"impact", "follow", "clash"} and in_phase in {"impact", "follow", "clash", "effects"}:
        # The hit, then the debris. The background may change. The action finishes.
        cost -= 8
    if out_feat[8] and in_feat[8]:
        g_cost = fg_grid_cost(out_feat[8], in_feat[8])
        cost += 14.0 * g_cost
        if g_cost <= 0.22:
            cost -= 6.0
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
    if use_clip and out_feat[7] and in_feat[7]:
        sim = vector_cosine(out_feat[7], in_feat[7])
        cost += 10.0 * (1.0 - sim)
        if sim >= 0.80:
            cost -= 8.0
    cost += tag_cost
    m_score = _match_cut_score_from_feats(out_feat, in_feat, gap, shared_motifs, use_clip)
    # A clean join is a bonus, so the search will take it. A broken join stays expensive,
    # which is what keeps a long action from being chopped up to manufacture cuts.
    return cost - 16, gap, stopped, m_score, shared_motifs


def _sample_feat(sample, track, when, roles, use_clip):
    look = (sample or {}).get("look") or {}
    mv = travel(sample)
    vec = nearest_fg_vector(track, when, roles) if use_clip else None
    raw_cam = (sample or {}).get("camera") or {}
    cam_feat = {"dx": raw_cam.get("dx", 0), "dy": raw_cam.get("dy", 0)}
    if "zoom" in raw_cam and raw_cam["zoom"] is not None:
        cam_feat["zoom"] = float(raw_cam["zoom"])
    if "roll" in raw_cam and raw_cam["roll"] is not None:
        cam_feat["roll"] = float(raw_cam["roll"])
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
                   pacing=None, match_score=0.0, snare_near=False):
    """Regularize clip durations: discourage choppy micro-cut runs and unearned long holds."""
    cost = 0.0
    if is_anchor:
        if play < 1.2:
            cost += 10.0 * (1.2 - play)
        return cost
    if 0.38 <= play <= 0.75 and match_score >= 0.72 and (phrase_mode == "flurry" or snare_near):
        # Rapid motif-montage mode: allow eye -> eye -> eye match cuts without micro-chop penalty.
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
    if play > 3.6 and quality < 0.48 and pacing != "emotional":
        cost += (play - 3.6) * 6.0
    return cost


def _phrase_pacing_cost(state_t, play, quality, phrase, has_heroes, snapped_boundary,
                        drop_times=(), match_score=0.0):
    """Guide per-second duration balance from musical phrase mode with flow-first escape hatches."""
    if not phrase or phrase.get("mode") in (None, "action"):
        return 0.0
    mode = phrase["mode"]
    phrase_end = float(phrase["end"])
    phrase_remain = max(0.0, phrase_end - state_t)
    end_t = state_t + play
    cost = 0.0
    if mode == "flurry":
        if 0.72 <= play <= 1.95:
            cost -= 4.5 * play
        elif 0.38 <= play < 0.72 and match_score >= 0.72:
            cost -= 3.5 * play
        elif 0.55 <= play < 0.72 and quality >= 0.65:
            cost -= 2.5 * play
        elif play > 2.5:
            cost += (play - 2.5) * 6.5
    elif mode == "ride":
        if has_heroes:
            if play >= 4.2 and quality >= 0.45:
                cost -= 5.8 * play
            elif play >= 3.5 and quality >= 0.45:
                cost -= 4.2 * play
            elif play >= 2.4 and quality >= 0.45:
                cost -= 1.2 * play
            elif play < 2.0 and phrase_remain >= 3.4:
                cost += 12.0
        elif play >= 2.2:
            cost -= 3.0 * play
    elif mode == "build":
        if 2.0 <= play <= 4.5:
            cost -= 4.2 * play
        elif play < 1.5:
            cost += 8.0
    elif mode == "breather":
        if 2.0 <= play <= 4.0:
            cost -= 3.5 * play
        elif play < 1.2:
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
        # Only retime for meaningful locks (phrase boundary or >= 7% intentional speed pull onto a hard kick).
        dev = abs(speed_cand - 1.0)
        if not is_bound and dev < 0.07:
            continue
        score = weight - dev * 16.0
        if best is None or score > best[0]:
            best = (score, play_cand, round(speed_cand, 4), is_bound, tkind)

    if best is not None and (
        best[3]
        or best[0] >= 3.2
        or (phrase_mode == "flurry" and best[4] == "eighth" and best[0] >= 1.2)
    ):
        return round(best[1], 4), dur, best[2], best[3]
    return dur, dur, 1.0, False


def excerpt_from(track, seg, source_dur):
    inn = float(seg["in"])
    out = min(float(seg["out"]), inn + source_dur)
    head = frame_at(track, inn + 0.04)
    tail = frame_at(track, max(inn, out - 0.04))
    enter, exit_move = travel(head), travel(tail)
    return {
        "clip": track["clip"],
        "start": round(inn, 2),
        "dur": round(max(0.35, out - inn), 2),
        "head": head.get("look") or {},
        "tail": tail.get("look") or {},
        "enter": enter,
        "exit": exit_move,
        "energy": round((float(enter.get("mag") or 0) + float(exit_move.get("mag") or 0)) / 2, 2),
        "phase": seg["phase"],
        "quality": round(float(seg.get("quality", 0.5)), 3),
        "tier": seg.get("tier") or ("connector" if source_dur < 1.8 else ("action" if source_dur < 3.8 else "hero")),
    }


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
        if abs(planned_speed - 1.0) >= 0.02 or shot.get("phrase_boundary"):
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
    kept[-1]["end"] = round(target / FPS, 3)
    return kept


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
        if allow_elastic else []
    )
    snap_target_times = [item[0] for item in snap_targets]
    use_clip = _clip_enabled(tracks)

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

    # Precompute immutable per-segment features once.
    segs_by_clip = {track["clip"]: segments_for(track, brief=brief) for track in tracks}
    if not brief and sum(_non_overlapping_span(s) for s in segs_by_clip.values()) < duration * 1.15:
        segs_by_clip = {track["clip"]: segments_for(track, brief=brief, expand=True) for track in tracks}

    out_roles = _OUT_ROLES
    in_roles = _IN_ROLES
    catalog = []
    for track in tracks:
        clip_id = track["clip"]
        times = track_times[clip_id]
        samples = track_samples[clip_id]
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
            black_penalty = 25.0 if (
                (in_sample.get("look") or {}).get("y", 80) < 16
                and (in_sample.get("look") or {}).get("contrast", 30) <= 14
                and float((in_sample.get("move") or {}).get("mag") or 0) < 12
            ) else 0.0
            quality = _effective_quality(seg, pacing=pacing)
            peak_offset = float(seg.get("peak_offset", dur * 0.5))
            peak_strength = float(seg.get("peak_strength", 0.0))
            if brief:
                _, _, seg_avoid, _, _ = _semantic_eval(
                    seg, clip_id, brief, None, 0.0, dur, 0.0, duration,
                    frozenset(), {}, track=track,
                )
            else:
                seg_avoid = False
            catalog.append((
                track, clip_id, seg, dur, seg_in, seg_out, seg["phase"],
                in_feat, out_feat, black_penalty, quality, peak_offset, peak_strength, seg_avoid,
            ))

    if not catalog:
        raise ValueError("Could not place any shots.")

    all_clip_ids = frozenset(tr["clip"] for tr in tracks)
    if brief:
        non_avoid_clips = frozenset(entry[1] for entry in catalog if not entry[13])
        eligible_clips = non_avoid_clips if non_avoid_clips else all_clip_ids
    else:
        eligible_clips = all_clip_ids

    hero_clips = frozenset(entry[1] for entry in catalog if entry[3] >= 3.6 and entry[10] >= 0.45)
    non_hero_clips = eligible_clips - hero_clips
    has_heroes = bool(hero_clips)
    has_upcoming_ride = any(ph["mode"] == "ride" for ph in phrases)
    pair_cache = {}
    out_feat_cache = {}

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
        "recent_clips": (),
        "used_anchors": frozenset(),
        "used_moments": frozenset(),
        "avoid_time": 0.0,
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
            recent_clips = state["recent_clips"]
            used_anchors = state["used_anchors"]
            used_moments = state["used_moments"]
            avoid_time = state["avoid_time"]
            has_unused = len(used & eligible_clips) < len(eligible_clips)
            last = state["last"]
            last_clip = last["clip"] if last else None
            last_out = last["out"] if last else None
            last_phase = last["phase"] if last else ""
            last_feat = last["out_feat"] if last else None
            last_motifs = last["motifs"] if last else ()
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
            # Determine if any non-overlapping eligible sub-clip remains for this state.
            has_non_overlap = False
            other_eligible_fresh = set()
            for entry in catalog:
                ecid = entry[1]
                if ecid == last_clip:
                    continue
                if ecid not in eligible_clips:
                    continue
                if not _span_overlaps(used_spans, ecid, entry[4], entry[5]):
                    has_non_overlap = True
                    other_eligible_fresh.add(ecid)
            step = []
            for entry in catalog:
                (track, clip_id, seg, dur, seg_in, seg_out, phase,
                 in_feat, seg_out_feat, black_penalty, quality, peak_offset, peak_strength, seg_avoid) = entry
                if not brief and has_unused and clip_id in used:
                    continue
                if last_clip is not None and clip_id == last_clip:
                    continue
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
                play, src_dur, planned_speed, snapped_boundary = snapped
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
                        # Prefer keeping the natural segment length (or gently stretching into slow-mo
                        # down to 0.65x if the beat sits just past dur) so the kiss is NEVER rushed.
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
                        # Do not speed-compress an anchored climax moment (e.g. a kiss).
                        play = dur
                        src_dur = dur
                        planned_speed = 1.0
                        snapped_boundary = False
                if src_dur < dur - 0.02:
                    shortest = min(dur * 0.65, dur - 0.25)
                    if phase in {"follow", "impact"} and src_dur < shortest and remain > 1.2 and not is_potential_anchor:
                        continue
                    out_t = float(seg_in) + src_dur
                    out_feat = None
                else:
                    out_t = seg_out
                    out_feat = seg_out_feat

                overlaps = _span_overlaps(used_spans, clip_id, seg_in, out_t)
                if overlaps and has_non_overlap:
                    continue
                overlap_pen = 220.0 if overlaps else 0.0

                seg_motifs = _norm_motifs(seg)
                if last_feat is not None:
                    pkey = (last_clip, last_out, last_phase, last_motifs, clip_id, seg_in, phase, seg_motifs)
                    cached = pair_cache.get(pkey)
                    if cached is None:
                        cached = _pair_metrics(
                            last_feat, in_feat, last_phase, phase,
                            _tag_cost(last_clip, clip_id), use_clip,
                            out_motifs=last_motifs, in_motifs=seg_motifs,
                        )
                        pair_cache[pkey] = cached
                    flow, gap, stopped, match_score, shared_motifs = cached
                    bonus = 0.0 if gap >= 0.18 or stopped else beat_bonus(state_t + play, marks, phase, mark_times)
                else:
                    flow = 0.0
                    gap = 0.0
                    stopped = False
                    match_score = 0.0
                    shared_motifs = ()
                    bonus = beat_bonus(state_t + play, marks, phase, mark_times)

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
                # Discourage slicing the exact same labeled moment into multiple repeated beats.
                if seg_key and seg_key in used_moments:
                    sem_cost += 95.0
                # Prefer chronological forward order when returning to a clip (no rewound kiss!).
                if brief and any(c == clip_id and seg_in < u_in - 0.15 for c, u_in, _ in used_spans):
                    # Apply strongly on same-scene neighborhoods (within 6s) so sequences flow forward.
                    if any(c == clip_id and 0.15 < u_in - seg_in <= 6.0 for c, u_in, _ in used_spans):
                        sem_cost += 22.0
                # Keep negative-fit moments (e.g. screaming/shock) out of climax & afterglow acts,
                # and reward landing the ending on a high-fit romantic/intimate/calm frame.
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
                        # Keep negative-fit / tense combat shots out of pure romantic/calm builds.
                        sem_cost += 38.0
                    if state_t + play >= duration - 0.35 and cur_act is acts[-1]:
                        if sem_fit >= 0.70:
                            sem_cost -= 24.0
                        elif sem_fit < 0.35:
                            sem_cost += 24.0

                # Internal impact alignment for longer ride/action shots.
                internal_bonus = 0.0
                if allow_elastic and play >= 2.6 and peak_strength >= 0.55 and 0.35 < peak_offset < src_dur - 0.35:
                    peak_tl = state_t + peak_offset / planned_speed
                    internal_bonus = beat_bonus(peak_tl, marks, "impact", mark_times) * 0.75

                clip_count = clip_counts.get(clip_id, 0)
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

                raw_cost = state_cost + flow - bonus + bias_by_clip[clip_id] + repeat + black_penalty
                # Soften incoming scale_gap jump penalty specifically on explicit climax anchor cuts
                # while keeping shot["flow"] equal to exact pair_cost!
                cut_cost = (flow + 18.0) if last_feat is not None else 0.0
                if is_anchor and last_feat is not None and gap >= 0.18:
                    cut_cost -= 20.0
                snare_hit_near = _snare_near(state_t + play, strong_snare_times) or _snare_near(state_t, strong_snare_times)
                dur_cost = _duration_cost(
                    play, quality, phase, short_streak,
                    phrase_mode=phrase_mode, is_anchor=is_anchor, pacing=pacing,
                    match_score=match_score, snare_near=snare_hit_near,
                )
                phrase_cost = 0.0 if (is_anchor or pacing == "emotional") else _phrase_pacing_cost(
                    state_t, play, quality, cur_phrase, has_heroes, snapped_boundary,
                    drop_times=drop_boundaries, match_score=match_score,
                )
                if user_cuts and _crosses_user_cut(state_t, play, user_cuts):
                    phrase_cost += 36.0
                elif user_cuts and any(abs((state_t + play) - stamp) <= 0.10 for stamp in user_cuts):
                    phrase_cost -= 16.0
                # Preserve rare hero clips during early flurries/builds when short connector clips remain unused.
                hero_save_cost = 18.0 if (save_heroes and clip_id in hero_clips and play < 2.8) else 0.0
                speed_reg = abs(planned_speed - 1.0) * 5.0
                quality_reward = quality * 14.0 * play
                step_rank = (
                    cut_cost + dur_cost + phrase_cost + hero_save_cost + speed_reg
                    - quality_reward - bonus * 1.5 - internal_bonus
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
                    "out_feat": out_feat, "track": track, "seg": seg, "state": state,
                    "sem_fit": sem_fit, "is_avoid": is_avoid,
                    "is_anchor": is_anchor, "anchor_key": anchor_key,
                    "match_score": match_score, "shared_motifs": shared_motifs,
                    "seg_motifs": seg_motifs, "planned_apex": planned_apex,
                })
            step.sort(key=lambda item: (item["rate"], 0 if item["seg"]["phase"] == "follow" else 1, -item["play"]))
            top_five = step[:5]
            if brief:
                # Guarantee the best active anchor candidate stays alive for beam expansion.
                anchor_cands = [it for it in step[5:] if it["is_anchor"]]
                if anchor_cands and not any(it["is_anchor"] for it in top_five):
                    top_five = top_five + [anchor_cands[0]]
            for item in top_five:
                parent = item["state"]
                seg_item = item["seg"]
                excerpt = excerpt_from(item["track"], seg_item, item["src_dur"])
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
                    "planned_apex": item["planned_apex"],
                    "reason": reason,
                    "candidates": candidates,
                }
                clip_id = item["track"]["clip"]
                next_out_feat = item["out_feat"]
                if next_out_feat is None:
                    next_out_feat = _get_out_feat(item["track"], clip_id, item["out"])
                next_streak = (parent["short_streak"] + 1) if item["play"] < 1.15 else 0
                next_counts = dict(parent["clip_counts"])
                next_counts[clip_id] = next_counts.get(clip_id, 0) + 1
                next_recent = (parent["recent_clips"] + (clip_id,))[-2:]
                next_spans = parent["used_spans"] + ((clip_id, round(float(seg_item["in"]), 2), round(float(item["out"]), 2)),)
                next_anchors = parent["used_anchors"] | ({item["anchor_key"]} if item["anchor_key"] else set())
                seg_mid = seg_item.get("moment_id") or ""
                next_moments = parent["used_moments"] | ({f"c{clip_id}:{seg_mid}"} if seg_mid else set())
                next_avoid_time = parent["avoid_time"] + (item["play"] if item["is_avoid"] else 0.0)
                pool.append({
                    "cost": item["cost"],
                    "rank": item["rank"],
                    "rate": item["rate"],
                    "t": parent["t"] + item["play"],
                    "short_streak": next_streak,
                    "last": {
                        "clip": clip_id, "track": item["track"],
                        "out": item["out"], "out_feat": next_out_feat,
                        "shot": shot, "phase": seg_item["phase"],
                        "motifs": item["seg_motifs"],
                    },
                    "used": parent["used"] | {clip_id},
                    "used_spans": next_spans,
                    "clip_counts": next_counts,
                    "recent_clips": next_recent,
                    "used_anchors": next_anchors,
                    "used_moments": next_moments,
                    "avoid_time": next_avoid_time,
                    "shots": parent["shots"] + [shot],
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
        return (
            item["rank"] / max(0.5, item["t"])
            + max(0.0, duration - item["t"]) * 8.0
            + missing * 120.0,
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
