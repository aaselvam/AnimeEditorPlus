"""Search shot sequences by how the touching frames move. The beat is a bonus."""
from bisect import bisect_left

from .audio import phrase_at, segment_phrases
from .embed import cosine as vector_cosine, nearest_vector, tag_jaccard
from .eye import cosine
from .handles import highlight_segments, in_dead, live_end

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


def segments_for(track):
    """Trim dead-air fat and surface buried sakuga, impact-frame, and flowy-action highlights.

    When motion samples are present, uses salience-driven highlight extraction (protecting dark
    impact frames and finding multiple peaks across long clips). Falls back cleanly to card
    phases when only a card or duration is available.
    """
    card = track.get("card") or {}
    seconds = float(track.get("seconds") or 0)
    samples = track.get("samples") or []
    if len(samples) >= 3 and seconds >= 0.4:
        extracted = highlight_segments(samples, seconds, card=card)
        if extracted:
            return extracted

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
            found.append({
                "in": round(inn, 2), "out": round(out, 2), "phase": phase,
                "technique": shot.get("technique") or "",
                "quality": 0.5, "tier": tier,
            })
    if found:
        return found
    if seconds < 0.4:
        return []
    ends = [min(seconds, 4.0)]
    for length in (2.0,):
        if 0.45 < length < seconds - 0.25 and length not in ends:
            ends.append(length)
    return [{
        "in": 0.0, "out": round(min(end, seconds), 2), "phase": "move", "technique": "",
        "quality": 0.4, "tier": "connector" if end < 1.8 else ("action" if end < 3.8 else "hero"),
    } for end in ends]


USE_CLIP = False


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


def pair_cost(left_track, out_t, right_track, in_t, out_phase="", in_phase=""):
    """Lower is better. Scored on the frames that actually touch."""
    out_s, in_s = frame_at(left_track, out_t), frame_at(right_track, in_t)
    outgoing, incoming = travel(out_s), travel(in_s)
    out_mag, in_mag = float(outgoing.get("mag") or 0), float(incoming.get("mag") or 0)
    # Two still frames have no direction to disagree about. A moving frame into a still one does.
    if out_mag < 3 and in_mag < 3:
        direction = 0.0
    else:
        direction = 22 * (1 - cosine(outgoing, incoming))
    speed = abs(out_mag - in_mag) * 0.4
    left, right = out_s.get("look") or {}, in_s.get("look") or {}
    # Foreground action position. The sky and the floor are allowed to change.
    framing = 40 * (
        abs(left.get("act_cx", left.get("fg_cx", left.get("cx", 0.5))) - right.get("act_cx", right.get("fg_cx", right.get("cx", 0.5))))
        + abs(left.get("act_cy", left.get("fg_cy", left.get("cy", 0.5))) - right.get("act_cy", right.get("fg_cy", right.get("cy", 0.5))))
    )
    cam = 4 * (1 - cosine(out_s.get("camera") or {"dx": 0, "dy": 0}, in_s.get("camera") or {"dx": 0, "dy": 0}))
    gap = abs(scale_of(out_s) - scale_of(in_s))
    scale_cost = 48 * gap + (20 if gap >= 0.18 else 0)
    cost = direction + speed + framing + cam + scale_cost
    # A moving action that lands on a held frame stops dead. That is the flying shot into a close-up.
    if out_mag >= 12 and (in_s.get("hold") or in_mag < 4):
        cost += 22
    if gap < 0.18 and out_phase in {"impact", "follow", "clash"} and in_phase in {"impact", "follow", "clash", "effects"}:
        # The hit, then the debris. The background may change. The action finishes.
        cost -= 8
    if USE_CLIP:
        out_v = nearest_vector(left_track, out_t, {"peak", "exit", "impact"})
        in_v = nearest_vector(right_track, in_t, {"enter", "peak", "impact"})
        if out_v and in_v:
            sim = vector_cosine(out_v, in_v)
            cost += 2 * (1 - sim)
    overlap = tag_jaccard(left_track, right_track)
    if overlap is not None:
        cost += 1 * (1 - overlap)
    # A clean join is a bonus, so the search will take it. A broken join stays expensive,
    # which is what keeps a long action from being chopped up to manufacture cuts.
    return cost - 16


def _pair_metrics(out_feat, in_feat, out_phase, in_phase, tag_cost, use_clip):
    """Compute (flow_cost, gap, stopped) once from precomputed frame features."""
    out_mag, in_mag = out_feat[1], in_feat[1]
    if out_mag < 3 and in_mag < 3:
        direction = 0.0
    else:
        direction = 22 * (1 - cosine(out_feat[0], in_feat[0]))
    speed = abs(out_mag - in_mag) * 0.4
    framing = 40 * (abs(out_feat[3] - in_feat[3]) + abs(out_feat[4] - in_feat[4]))
    cam = 4 * (1 - cosine(out_feat[5], in_feat[5]))
    gap = abs(out_feat[2] - in_feat[2])
    scale_cost = 48 * gap + (20 if gap >= 0.18 else 0)
    cost = direction + speed + framing + cam + scale_cost
    stopped = out_mag >= 12 and (in_feat[6] or in_mag < 4)
    if stopped:
        cost += 22
    if gap < 0.18 and out_phase in {"impact", "follow", "clash"} and in_phase in {"impact", "follow", "clash", "effects"}:
        cost -= 8
    if use_clip and out_feat[7] and in_feat[7]:
        cost += 2 * (1 - vector_cosine(out_feat[7], in_feat[7]))
    cost += tag_cost
    return cost - 16, gap, stopped


def _sample_feat(sample, track, when, roles, use_clip):
    look = sample.get("look") or {}
    mv = travel(sample)
    vec = nearest_vector(track, when, roles) if use_clip else None
    return (
        mv,
        float(mv.get("mag") or 0),
        scale_of(sample),
        look.get("act_cx", look.get("fg_cx", look.get("cx", 0.5))),
        look.get("act_cy", look.get("fg_cy", look.get("cy", 0.5))),
        sample.get("camera") or {"dx": 0, "dy": 0},
        bool(sample.get("hold")),
        vec,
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


def _duration_cost(play, quality, phase, short_streak, phrase_mode=None):
    """Regularize clip durations: discourage choppy micro-cut runs and unearned long holds."""
    cost = 0.0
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
    if play > 3.6 and quality < 0.48:
        cost += (play - 3.6) * 6.0
    return cost


def _phrase_pacing_cost(state_t, play, quality, phrase, has_heroes, snapped_boundary, drop_times=()):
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


def _build_snap_targets(marks, phrases, duration):
    """Collect high-priority musical cut targets (drops, phrase boundaries, strong kicks, downbeats)."""
    targets = []
    drop_starts = {round(float(ph["start"]), 3) for ph in (phrases or []) if ph.get("is_drop")}
    for ph in phrases or []:
        end_t = float(ph["end"])
        if 0.5 < end_t <= duration + 0.02:
            is_next_drop = any(abs(end_t - ds) <= 0.08 for ds in drop_starts)
            targets.append((end_t, 14.5 if is_next_drop else 11.0, True))
    for mark in marks or []:
        t = float(mark["t"])
        if t <= 0.4 or t > duration + 0.02:
            continue
        if any(abs(t - b[0]) <= 0.06 for b in targets):
            continue
        accent = float(mark.get("accent") or 0)
        drop_s = float(mark.get("drop") or 0)
        if drop_s >= 0.45:
            targets.append((t, 13.0 + drop_s * 1.5, True))
        elif mark.get("kick") and accent >= 0.72:
            targets.append((t, 6.5 + accent * 2.0, False))
        elif mark.get("bar") and accent >= 0.55:
            targets.append((t, 5.0 + accent, False))
    targets.sort(key=lambda item: item[0])
    return targets


def _elastic_snap(state_t, dur, remain, duration, targets, target_times, allow_elastic, phrase_mode=None):
    """Snap a segment's natural out-point to a nearby strong kick or phrase drop via gentle speed scaling.

    Returns (play, source_dur, planned_speed, snapped_boundary).
    source_dur is ALWAYS <= dur so the clip never overruns its natural visual handles.
    """
    if dur > remain + 0.05:
        if remain < 0.4:
            return None
        # If the natural segment fits the remaining timeline at <= 1.38x speed, compress cleanly
        # instead of chopping the follow-through!
        if allow_elastic and dur / remain <= 1.38:
            rate = round(dur / remain, 4)
            return remain, dur, rate, True
        return remain, remain, 1.0, abs((state_t + remain) - duration) <= 0.12

    if not allow_elastic or not targets or dur < 0.65:
        return dur, dur, 1.0, False

    natural_end = state_t + dur
    idx = bisect_left(target_times, natural_end)
    # Already within ~1.5 frames (0.06s) of a strong target -> keep crisp pure 1.0x!
    for check in (idx - 1, idx):
        if 0 <= check < len(targets) and abs(targets[check][0] - natural_end) <= 0.06:
            return dur, dur, 1.0, targets[check][2]

    # In 'ride' phrases, avoid over-compressing hero shots onto intermediate kicks.
    max_speed = 1.25 if (phrase_mode == "ride" and dur >= 3.6) else 1.38
    lo_t = state_t + max(0.55, dur / max_speed)
    hi_t = min(duration, state_t + dur / 0.85)
    if hi_t < lo_t:
        return dur, dur, 1.0, False

    i0 = bisect_left(target_times, lo_t)
    best = None
    for j in range(i0, len(targets)):
        t_cand, weight, is_bound = targets[j]
        if t_cand > hi_t + 1e-6:
            break
        play_cand = t_cand - state_t
        if play_cand < 0.55:
            continue
        speed_cand = dur / play_cand
        if not (0.85 <= speed_cand <= max_speed):
            continue
        # Only retime for meaningful locks (phrase boundary or >= 7% intentional speed pull onto a hard kick).
        dev = abs(speed_cand - 1.0)
        if not is_bound and dev < 0.07:
            continue
        score = weight - dev * 16.0
        if best is None or score > best[0]:
            best = (score, play_cand, round(speed_cand, 4), is_bound)

    if best is not None and (best[3] or best[0] >= 3.2):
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


def search(tracks, beats, duration, start, kicks=None, downbeats=None, note="", width=8, drops=None):
    """Beam search. A step keeps its action length, including across more than one beat."""
    from .director import direction_bias, phrase_marks

    marks = sorted(phrase_marks(beats, start, duration, kicks, downbeats, drops), key=lambda item: item["t"])
    mark_times = [item["t"] for item in marks]
    phrases = segment_phrases(beats, start, duration, kicks, downbeats, drops)
    allow_elastic = len(phrases) >= 2
    drop_boundaries = tuple(float(ph["start"]) for ph in phrases if ph.get("is_drop"))
    snap_targets = _build_snap_targets(marks, phrases, duration) if allow_elastic else []
    snap_target_times = [item[0] for item in snap_targets]
    use_clip = bool(USE_CLIP)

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
        bias_by_clip[clip_id] = direction_bias(track, note) * 0.35 if note else 0.0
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
    out_roles = {"peak", "exit", "impact"}
    in_roles = {"enter", "peak", "impact"}
    catalog = []
    for track in tracks:
        clip_id = track["clip"]
        times = track_times[clip_id]
        samples = track_samples[clip_id]
        for seg in segments_for(track):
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
            quality = float(seg.get("quality", 0.5))
            peak_offset = float(seg.get("peak_offset", dur * 0.5))
            peak_strength = float(seg.get("peak_strength", 0.0))
            catalog.append((
                track, clip_id, seg, dur, seg_in, seg_out, seg["phase"],
                in_feat, out_feat, black_penalty, quality, peak_offset, peak_strength,
            ))

    if not catalog:
        raise ValueError("Could not place any shots.")

    hero_clips = frozenset(entry[1] for entry in catalog if entry[3] >= 3.6 and entry[10] >= 0.45)
    non_hero_clips = frozenset(tr["clip"] for tr in tracks) - hero_clips
    has_heroes = bool(hero_clips)
    has_upcoming_ride = any(ph["mode"] == "ride" for ph in phrases)
    total_clips = len(tracks)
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

    beam = [{"cost": 0.0, "rank": 0.0, "t": 0.0, "short_streak": 0, "last": None, "used": frozenset(), "shots": []}]
    done = []
    for _ in range(32):
        pool = []
        for state in beam:
            if state["t"] >= duration - 0.3:
                done.append(state)
                continue
            remain = duration - state["t"]
            used = state["used"]
            has_unused = len(used) < total_clips
            last = state["last"]
            last_clip = last["clip"] if last else None
            last_out = last["out"] if last else None
            last_phase = last["phase"] if last else ""
            last_feat = last["out_feat"] if last else None
            state_t = state["t"]
            state_cost = state["cost"]
            state_rank = state["rank"]
            short_streak = state["short_streak"]
            cur_phrase = phrase_at(phrases, min(duration - 0.05, state_t + 0.15)) if allow_elastic else None
            phrase_mode = cur_phrase["mode"] if cur_phrase else None
            save_heroes = bool(
                allow_elastic and has_upcoming_ride and phrase_mode in {"flurry", "build"}
                and bool(non_hero_clips - used)
            )
            step = []
            for entry in catalog:
                (track, clip_id, seg, dur, seg_in, seg_out, phase,
                 in_feat, seg_out_feat, black_penalty, quality, peak_offset, peak_strength) = entry
                if has_unused and clip_id in used:
                    continue
                if last_clip is not None and clip_id == last_clip:
                    continue
                snapped = _elastic_snap(
                    state_t, dur, remain, duration, snap_targets, snap_target_times, allow_elastic,
                    phrase_mode=phrase_mode,
                )
                if snapped is None:
                    continue
                play, src_dur, planned_speed, snapped_boundary = snapped
                if src_dur < dur - 0.02:
                    shortest = min(dur * 0.65, dur - 0.25)
                    if phase in {"follow", "impact"} and src_dur < shortest and remain > 1.2:
                        continue
                    out_t = float(seg_in) + src_dur
                    out_feat = None
                else:
                    out_t = seg_out
                    out_feat = seg_out_feat
                if last_feat is not None:
                    pkey = (last_clip, last_out, last_phase, clip_id, seg_in, phase)
                    cached = pair_cache.get(pkey)
                    if cached is None:
                        cached = _pair_metrics(
                            last_feat, in_feat, last_phase, phase,
                            _tag_cost(last_clip, clip_id), use_clip,
                        )
                        pair_cache[pkey] = cached
                    flow, gap, stopped = cached
                    bonus = 0.0 if gap >= 0.18 or stopped else beat_bonus(state_t + play, marks, phase, mark_times)
                else:
                    flow = 0.0
                    bonus = beat_bonus(state_t + play, marks, phase, mark_times)
                # Internal impact alignment for longer ride/action shots: reward landing the internal
                # sakuga climax on a musical kick even without cutting!
                internal_bonus = 0.0
                if allow_elastic and play >= 2.6 and peak_strength >= 0.55 and 0.35 < peak_offset < src_dur - 0.35:
                    peak_tl = state_t + peak_offset / planned_speed
                    internal_bonus = beat_bonus(peak_tl, marks, "impact", mark_times) * 0.75
                repeat = 50 if clip_id in used else 0
                raw_cost = state_cost + flow - bonus + bias_by_clip[clip_id] + repeat + black_penalty
                # Neutralize the -16 per-cut shift in rank_cost so extra cuts do not earn free
                # negative score; reward sustained interior highlight quality and musical phrase pacing.
                cut_cost = (flow + 18.0) if last_feat is not None else 0.0
                dur_cost = _duration_cost(play, quality, phase, short_streak, phrase_mode=phrase_mode)
                phrase_cost = _phrase_pacing_cost(
                    state_t, play, quality, cur_phrase, has_heroes, snapped_boundary,
                    drop_times=drop_boundaries,
                )
                # Preserve rare hero clips during early flurries when short connector clips remain unused.
                hero_save_cost = 6.0 if (save_heroes and clip_id in hero_clips and play < 2.8) else 0.0
                speed_reg = abs(planned_speed - 1.0) * 5.0
                quality_reward = quality * 14.0 * play
                step_rank = (
                    cut_cost + dur_cost + phrase_cost + hero_save_cost + speed_reg
                    - quality_reward - bonus * 1.5 - internal_bonus
                    + bias_by_clip[clip_id] + repeat + black_penalty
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
                })
            step.sort(key=lambda item: (item["rate"], 0 if item["seg"]["phase"] == "follow" else 1, -item["play"]))
            top_five = step[:5]
            for item in top_five:
                parent = item["state"]
                excerpt = excerpt_from(item["track"], item["seg"], item["src_dur"])
                reason = (
                    f"{item['seg']['phase']} {item['seg']['in']:.2f}-{item['out']:.2f}s, "
                    f"quality {item['quality']:.2f}, flow {item['flow']:.1f}, beat bonus {item['bonus']:.1f}"
                )
                if item["phrase_mode"] != "action":
                    reason += f", phrase {item['phrase_mode']}"
                if abs(item["planned_speed"] - 1.0) >= 0.04:
                    reason += f", beat-synced {item['planned_speed']:.2f}x"
                if item["internal_bonus"] >= 1.5:
                    reason += ", internal peak on beat"
                if item["bonus"] < 0.4 and item["play"] >= 0.8:
                    reason += "; held the action past a weak beat"
                candidates = []
                for other in top_five:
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
                    "phase": item["seg"]["phase"],
                    "quality": round(item["quality"], 3),
                    "tier": excerpt["tier"],
                    "planned_speed": item["planned_speed"],
                    "phrase_mode": item["phrase_mode"],
                    "phrase_boundary": bool(item["snapped_boundary"]),
                    "reason": reason,
                    "candidates": candidates,
                }
                clip_id = item["track"]["clip"]
                next_out_feat = item["out_feat"]
                if next_out_feat is None:
                    next_out_feat = _get_out_feat(item["track"], clip_id, item["out"])
                next_streak = (parent["short_streak"] + 1) if item["play"] < 1.15 else 0
                pool.append({
                    "cost": item["cost"],
                    "rank": item["rank"],
                    "rate": item["rate"],
                    "t": parent["t"] + item["play"],
                    "short_streak": next_streak,
                    "last": {
                        "clip": clip_id, "track": item["track"],
                        "out": item["out"], "out_feat": next_out_feat,
                        "shot": shot, "phase": item["seg"]["phase"],
                    },
                    "used": parent["used"] | {clip_id},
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
    ranked = sorted(
        done,
        key=lambda item: (item["rank"] / max(0.5, item["t"]) + max(0.0, duration - item["t"]) * 8.0, -item["t"]),
    )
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
        sequences.append({"plan": plan, "cost": round(item["rank"] / max(0.5, item["t"]), 2), "phrases": phrases})
        if len(sequences) >= 3:
            break
    if not sequences:
        raise ValueError("Could not place any shots.")
    return sequences


def beam_plan(tracks, beats, duration, start, kicks=None, downbeats=None, note="", drops=None):
    return search(tracks, beats, duration, start, kicks, downbeats, note, drops=drops)[0]["plan"]
