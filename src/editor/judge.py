"""Watch the finished AMV, flag broken joins, and repair the plan."""
import json
import subprocess
from pathlib import Path

from .director import merge_runs, unused_ready, window
from .handles import entry_points
from .grok import api_key, judge_cut, read_json
from .looks import SPEED_PRESETS
from .velocity import edge_to_mid_ratio
from .watch import grab_jpeg, tile


_DISSOLVE_TRANSITIONS = frozenset({"dissolve", "fast_dissolve", "blur_dissolve"})
_CUT_TRANSITIONS = frozenset({"", "cut", "match"})
_SCALE_MASK_TRANSITIONS = frozenset({
    "dissolve", "fast_dissolve", "blur_dissolve",
    "whip_zoom_in", "whip_zoom_out", "zoom_through", "zoom",
    "fisheye_punch", "lens_zoom",
})
_LUMA_MASK_TRANSITIONS = frozenset({
    "dissolve", "fast_dissolve", "blur_dissolve",
    "flash", "exposure_flash", "optical_flash", "impact",
    "dip_white", "dip_black", "warm_leak", "neon_leak", "leak",
    "impact_frame_bw", "impact_invert", "breath_blackout",
})
_PHYSICS_TRANSITIONS = frozenset({
    "cam_shake_hard", "cam_shake_soft", "cam_shake_hit",
    "whip_left", "whip_right", "whip_up", "whip_down",
    "whip_zoom_in", "whip_zoom_out", "zoom_through", "zoom",
    "spin_cw", "spin_ccw",
    "optical_flash", "warm_leak", "neon_leak", "exposure_flash", "impact",
    "rgb_split", "glitch_tear", "glitch",
    "fisheye_punch", "lens_zoom", "displace_warp",
    "impact_frame_bw", "impact_invert", "breath_blackout",
})
_ACTIVE_RAMP_PRESETS = frozenset({
    "whip_u_curve", "apex_lock_ramp", "beat_pulse_ramp",
    "riser_accel", "dramatic_slowmo_drop",
    "ramp_out", "ramp_in", "ramp_inout", "impact_slowmo", "beat_burst",
})


def _spans_overlap(a_in, a_out, b_in, b_out):
    if abs(a_in - b_in) <= 0.15 and abs(a_out - b_out) <= 0.15:
        return True
    ov = min(a_out, b_out) - max(a_in, b_in)
    if ov > 0.0:
        shorter = min(a_out - a_in, b_out - b_in)
        if shorter > 0.0 and (ov / shorter) >= 0.25:
            return True
    return False


def _track_is_avoid(track, brief):
    if not brief:
        return False
    avoid_tags = [str(t).strip().lower() for t in (brief.get("avoid_tags") or []) if str(t).strip()]
    if not avoid_tags:
        return False
    moment_scores = brief.get("moment_scores") or {}
    cid = track.get("clip")
    moments = track.get("moments") or []
    if moments:
        has_safe = False
        for m in moments:
            if not isinstance(m, dict):
                continue
            mid = str(m.get("id") or "")
            key = f"c{cid}:{mid}" if mid else ""
            sc = moment_scores.get(key)
            fit = float(sc.get("fit", 0.0)) if isinstance(sc, dict) else 0.0
            m_text = " ".join([
                str(m.get("action") or ""),
                str(m.get("mood") or ""),
                " ".join(str(t) for t in (m.get("tags") or ())),
            ]).lower()
            m_avoid = (fit <= -0.35) or (any(t in m_text for t in avoid_tags) and fit < 0.50)
            if not m_avoid:
                has_safe = True
                break
        if not has_safe:
            return True
    parts = [
        str(track.get("about") or track.get("description") or ""),
        " ".join(str(t) for t in (track.get("tags") or ())),
        " ".join(str(t) for t in (track.get("distinctive") or ())),
    ]
    text = " ".join(parts).lower()
    return any(t in text for t in avoid_tags) and not moments


def inspect_plan(plan, clip_count, brief=None):
    issues = []
    seen = {}
    used_spans = {}
    for i, shot in enumerate(plan):
        excerpt = shot["excerpt"]
        clip = excerpt["clip"]
        s_in = float(excerpt.get("start") or 0.0)
        s_out = s_in + float(excerpt.get("dur") or (shot["end"] - shot["start"]))
        seen[clip] = seen.get(clip, 0) + 1
        for prev_in, prev_out in used_spans.get(clip, ()):
            if _spans_overlap(prev_in, prev_out, s_in, s_out):
                issues.append({
                    "at": shot["start"], "kind": "repeated_footage",
                    "detail": f"Clip {clip} repeats overlapping footage ({s_in:.2f}-{s_out:.2f}s).",
                })
                break
        used_spans.setdefault(clip, []).append((s_in, s_out))
        if i and plan[i - 1]["excerpt"]["clip"] == clip:
            issues.append({
                "at": shot["start"], "kind": "same_clip",
                "detail": f"Clip {clip} continues, but the timeline cuts or transitions inside it.",
            })
        if i and shot["transition"] not in ("cut", "match") and plan[i - 1]["excerpt"]["clip"] == clip:
            issues.append({
                "at": shot["start"], "kind": "false_transition",
                "detail": f"{shot['transition']} is applied without changing clips.",
            })
        if shot["end"] - shot["start"] < 0.4:
            issues.append({
                "at": shot["start"], "kind": "short_shot",
                "detail": "Shot is too short to read.",
            })
    if brief is None:
        reused = [clip for clip, count in seen.items() if count > 1]
        if reused and len(seen) < clip_count:
            issues.append({
                "at": 0, "kind": "reuse",
                "detail": f"Clips {reused} repeat while unused clips remain.",
            })
        else:
            # Non-overlapping forward intercuts are allowed once all clips are used;
            # only flag excessive returns (> 2 returns = > 3 total uses) per clip.
            over_used = [clip for clip, count in seen.items() if count > 3]
            if over_used:
                issues.append({
                    "at": 0, "kind": "reuse",
                    "detail": f"Clips {over_used} exceed max 2 intercut returns.",
                })
    return issues


def sample_times(plan, duration):
    times = [0.08]
    for shot in plan:
        times.append(max(0.04, shot["start"] + 0.04))
        mid = (shot["start"] + shot["end"]) / 2
        times.append(mid)
    times.append(max(0.04, duration - 0.20))
    clean = []
    for t in times:
        t = round(min(duration - 0.04, max(0.04, t)), 2)
        if not clean or t > clean[-1] + 0.12:
            clean.append(t)
    return clean[:16]


def contact_sheet(ffmpeg, video, times, work):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, when in enumerate(times):
        frames.append(grab_jpeg(ffmpeg, video, when, work / f"j{i:02d}.jpg"))
    sheet = tile(ffmpeg, frames[:8], work / "sheet.jpg")
    extra = None
    if len(frames) > 8:
        extra = tile(ffmpeg, frames[8:], work / "sheet-2.jpg")
    for frame in frames:
        Path(frame).unlink(missing_ok=True)
    images = [sheet.read_bytes()]
    if extra:
        images.append(extra.read_bytes())
    return images


def slim_plan(plan):
    return [{
        "at": shot["start"], "until": shot["end"],
        "clip": shot["excerpt"]["clip"], "in": shot["excerpt"]["start"],
        "transition": shot["transition"],
    } for shot in plan]


def replace_reuse(plan, tracks, brief=None):
    used = {}
    repaired = []
    for shot in plan:
        clip = shot["excerpt"]["clip"]
        if used.get(clip, 0) and unused_ready(tracks, used):
            need = max(0.45, shot["end"] - shot["start"])
            pick = None
            for track in unused_ready(tracks, used):
                if brief is not None and _track_is_avoid(track, brief):
                    continue
                starts = entry_points(track.get("card"), 0.0, need, track["seconds"]) if track.get("card") else [0.0]
                inn = starts[0] if starts else 0.0
                pick = window(track, inn, min(need, max(0.4, track["seconds"] - inn)))
                break
            if pick:
                shot = dict(shot, excerpt=pick, transition="cut")
                clip = pick["clip"]
        repaired.append(shot)
        used[clip] = shot["excerpt"]["start"] + shot["excerpt"]["dur"]
    return repaired


def repair(plan, tracks, duration, brief=None):
    plan = merge_runs(plan, tracks)
    plan = replace_reuse(plan, tracks, brief=brief)
    plan = merge_runs(plan, tracks)
    for i, shot in enumerate(plan):
        if i and plan[i - 1]["excerpt"]["clip"] == shot["excerpt"]["clip"]:
            shot["transition"] = "cut"
        if i == 0:
            shot["transition"] = "cut"
    if plan:
        plan[-1]["end"] = duration
    return plan


def _clamp(value, lo, hi):
    return lo if value < lo else (hi if value > hi else value)


def _is_emotional(brief, treatment):
    if isinstance(brief, dict):
        if brief.get("pacing") == "emotional" or brief.get("tone") in {"romantic", "calm"}:
            return True
    if isinstance(treatment, dict):
        if treatment.get("look") == "dream_romance":
            return True
        if str(treatment.get("velocity_style") or "").lower() in {"emotional", "gentle", "dream"}:
            return True
    return False


def _shot_start(shot):
    return float(shot.get("start") if shot.get("start") is not None else shot.get("at", 0.0))


def _shot_end(shot):
    if shot.get("end") is not None:
        return float(shot["end"])
    if shot.get("until") is not None:
        return float(shot["until"])
    return _shot_start(shot)


def _shot_dur(shot):
    return max(0.0, _shot_end(shot) - _shot_start(shot))


def _track_map(tracks):
    out = {}
    for tr in (tracks or ()):
        if isinstance(tr, dict) and tr.get("clip") is not None:
            out[tr["clip"]] = tr
    return out


def _sample_at(track, t_sec):
    if not isinstance(track, dict):
        return None
    samples = track.get("samples") or track.get("motion")
    if not isinstance(samples, list) or not samples:
        return None
    target = float(t_sec or 0.0)
    best = None
    best_d = float("inf")
    for s in samples:
        if not isinstance(s, dict):
            continue
        st = s.get("t")
        if st is None:
            continue
        d = abs(float(st) - target)
        if d < best_d:
            best_d = d
            best = s
    return best


def _look_from_shot_side(shot, side, tracks_by_clip):
    excerpt = shot.get("excerpt") if isinstance(shot.get("excerpt"), dict) else {}
    side_dict = excerpt.get(side) if isinstance(excerpt.get(side), dict) else None
    if side_dict:
        return side_dict
    top_side = shot.get(side)
    if isinstance(top_side, dict):
        return top_side
    cid = excerpt.get("clip", shot.get("clip"))
    track = tracks_by_clip.get(cid)
    if track is not None:
        s_in = float(excerpt.get("start") or 0.0)
        s_dur = float(excerpt.get("dur") or _shot_dur(shot))
        when = s_in if side == "head" else (s_in + s_dur)
        sample = _sample_at(track, when)
        if sample:
            look = sample.get("look")
            if isinstance(look, dict):
                return look
            return sample
    return {}


def _frame_luma(shot, side, tracks_by_clip):
    direct_key = f"{side}_luma"
    if shot.get(direct_key) is not None:
        try:
            return float(shot[direct_key])
        except (TypeError, ValueError):
            pass
    look = _look_from_shot_side(shot, side, tracks_by_clip)
    val = look.get("y")
    if val is not None:
        try:
            return float(val)
        except (TypeError, ValueError):
            return None
    return None


def _frame_scale(shot, side, tracks_by_clip):
    look = _look_from_shot_side(shot, side, tracks_by_clip)
    for key in ("blob", "act_fill", "fg_fill", "fill"):
        val = look.get(key)
        if val is not None:
            try:
                return float(val)
            except (TypeError, ValueError):
                continue
    return None


def _frame_motion_mag(shot, side, tracks_by_clip):
    excerpt = shot.get("excerpt") if isinstance(shot.get("excerpt"), dict) else {}
    mkey = "exit" if side == "tail" else "enter"
    mv = excerpt.get(mkey)
    if isinstance(mv, dict) and mv.get("mag") is not None:
        try:
            return float(mv["mag"])
        except (TypeError, ValueError):
            pass
    cid = excerpt.get("clip", shot.get("clip"))
    track = tracks_by_clip.get(cid)
    if track is not None:
        s_in = float(excerpt.get("start") or 0.0)
        s_dur = float(excerpt.get("dur") or _shot_dur(shot))
        sample = _sample_at(track, s_in if side == "head" else (s_in + s_dur))
        if isinstance(sample, dict):
            for k in ("travel", "motion", "camera"):
                sub = sample.get(k)
                if isinstance(sub, dict) and sub.get("mag") is not None:
                    try:
                        return float(sub["mag"])
                    except (TypeError, ValueError):
                        continue
    return None


def _segments_to_curve(segments, slot_dur):
    dur = max(0.05, float(slot_dur or 1.0))
    pts = [(0.0, 0.0)]
    prev_f = 0.0
    cum_s = 0.0
    for item in segments:
        try:
            frac = float(item[0])
            rate = max(0.10, float(item[1]))
        except (TypeError, ValueError, IndexError):
            continue
        if frac <= prev_f + 1e-6:
            continue
        dt = (frac - prev_f) * dur
        cum_s += dt * rate
        pts.append((frac * dur, cum_s))
        prev_f = frac
    if len(pts) < 2:
        return None
    return {"kind": "spline", "points": pts, "slot_dur": pts[-1][0], "src_dur": pts[-1][1]}


def _shot_edge_mid_ratio(shot):
    speed = shot.get("speed")
    if isinstance(speed, dict):
        kind = str(speed.get("kind") or "")
        pts = speed.get("points")
        if kind != "constant" and isinstance(pts, (list, tuple)) and len(pts) >= 2:
            try:
                ratio = float(edge_to_mid_ratio(speed))
                return ratio if ratio > 0 else 1.0
            except (ValueError, TypeError, ZeroDivisionError):
                pass
        segs = speed.get("segments")
        if kind != "constant" and isinstance(segs, (list, tuple)) and len(segs) > 1:
            curve = _segments_to_curve(segs, _shot_dur(shot))
            if curve is not None:
                try:
                    ratio = float(edge_to_mid_ratio(curve))
                    return ratio if ratio > 0 else 1.0
                except (ValueError, TypeError, ZeroDivisionError):
                    pass
        preset = str(speed.get("preset") or "")
        if preset in SPEED_PRESETS and SPEED_PRESETS[preset]["kind"] == "ramp":
            curve = _segments_to_curve(SPEED_PRESETS[preset]["segments"], _shot_dur(shot))
            if curve is not None:
                try:
                    ratio = float(edge_to_mid_ratio(curve))
                    return ratio if ratio > 0 else 1.0
                except (ValueError, TypeError, ZeroDivisionError):
                    pass
        return 1.0
    if isinstance(speed, str) and speed in SPEED_PRESETS and SPEED_PRESETS[speed]["kind"] == "ramp":
        curve = _segments_to_curve(SPEED_PRESETS[speed]["segments"], _shot_dur(shot))
        if curve is not None:
            try:
                ratio = float(edge_to_mid_ratio(curve))
                return ratio if ratio > 0 else 1.0
            except (ValueError, TypeError, ZeroDivisionError):
                pass
    return 1.0


def _is_active_speed(shot, em_ratio):
    speed = shot.get("speed")
    if isinstance(speed, dict):
        kind = str(speed.get("kind") or "")
        preset = str(speed.get("preset") or "")
        if kind in {"spline", "ramp"} or preset in _ACTIVE_RAMP_PRESETS:
            return True
        try:
            rate = float(speed.get("rate", 1.0))
        except (TypeError, ValueError):
            rate = 1.0
        if preset not in {"", "normal", "constant"} and abs(rate - 1.0) >= 0.05:
            return True
        return em_ratio >= 1.08
    if isinstance(speed, str):
        if speed in _ACTIVE_RAMP_PRESETS:
            return True
        if speed not in {"", "normal", "constant"}:
            return True
    elif isinstance(speed, (int, float)):
        return abs(float(speed) - 1.0) >= 0.05
    return em_ratio >= 1.08


def _has_speed_headroom_issue(shot, tracks_by_clip):
    if shot.get("stutter") or shot.get("headroom_error"):
        return True
    speed = shot.get("speed")
    if isinstance(speed, dict):
        try:
            if speed.get("min_rate") is not None and float(speed["min_rate"]) < 0.35:
                return True
            if speed.get("max_rate") is not None and float(speed["max_rate"]) > 3.60:
                return True
        except (TypeError, ValueError):
            pass
    excerpt = shot.get("excerpt") if isinstance(shot.get("excerpt"), dict) else {}
    cid = excerpt.get("clip", shot.get("clip"))
    track = tracks_by_clip.get(cid)
    if track is not None and track.get("seconds") is not None:
        clip_secs = float(track["seconds"])
        s_in = float(excerpt.get("start") or 0.0)
        if isinstance(speed, dict) and speed.get("src_dur") is not None:
            need = float(speed["src_dur"])
        else:
            need = float(excerpt.get("dur") or _shot_dur(shot))
        if s_in + need > clip_secs + 0.08:
            return True
    return False


def _extract_time(item):
    if isinstance(item, (int, float)):
        return float(item)
    if isinstance(item, (tuple, list)) and item and isinstance(item[0], (int, float)):
        return float(item[0])
    if isinstance(item, dict):
        for key in ("t", "at", "time"):
            val = item.get(key)
            if isinstance(val, (int, float)):
                return float(val)
    return None


def _extract_rhythm_targets(marks, phrases, climax):
    targets = []
    drops = []

    if isinstance(marks, dict):
        for key in ("beats", "snares", "kicks", "downbeats", "drops", "sub_beats", "marks"):
            for item in (marks.get(key) or ()):
                t = _extract_time(item)
                if t is not None:
                    targets.append(t)
                    if key == "drops" or (isinstance(item, dict) and (item.get("drop") or item.get("kind") == "drop")):
                        drops.append(t)
    elif isinstance(marks, (list, tuple)):
        for item in marks:
            t = _extract_time(item)
            if t is not None:
                targets.append(t)
                if isinstance(item, dict) and (item.get("drop") or item.get("kind") == "drop"):
                    drops.append(t)

    if isinstance(climax, dict) and isinstance(climax.get("peak_at"), (int, float)):
        pk = float(climax["peak_at"])
        targets.append(pk)
        drops.append(pk)

    if isinstance(phrases, (list, tuple)):
        for ph in phrases:
            if not isinstance(ph, dict):
                continue
            if ph.get("mode") in {"drop", "climax"} and isinstance(ph.get("start"), (int, float)):
                drops.append(float(ph["start"]))

    targets = sorted(set(round(t, 4) for t in targets))
    drops = sorted(set(round(t, 4) for t in drops))
    return targets, drops


def _shot_is_avoid(shot, tracks_by_clip, brief):
    if not brief:
        return False
    try:
        fit = float(shot.get("semantic_fit")) if shot.get("semantic_fit") is not None else 0.0
    except (TypeError, ValueError):
        fit = 0.0
    if fit <= -0.35:
        return True
    avoid_tags = [str(t).strip().lower() for t in (brief.get("avoid_tags") or []) if str(t).strip()]
    if avoid_tags:
        shot_text = " ".join([
            str(shot.get("moment_action") or ""),
            str(shot.get("mood") or ""),
            " ".join(str(t) for t in (shot.get("tags") or ())),
        ]).lower()
        if shot_text.strip() and any(t in shot_text for t in avoid_tags) and fit < 0.50:
            return True
    excerpt = shot.get("excerpt") if isinstance(shot.get("excerpt"), dict) else {}
    cid = excerpt.get("clip", shot.get("clip"))
    track = tracks_by_clip.get(cid)
    if track is not None and _track_is_avoid(track, brief):
        return True
    return False


def _detect_set_pieces(plan, phrases, climax, apex_error_ms):
    executed_kinds = set()
    count = 0

    for shot in plan:
        comp = shot.get("composite")
        if isinstance(comp, dict) and comp.get("kind"):
            kind = str(comp["kind"])
            executed_kinds.add(kind)
            count += 1

        sp_tag = str(shot.get("set_piece") or "").strip().lower()
        reason_l = str(shot.get("reason") or "").lower()
        if sp_tag == "metaphor_insert" or "metaphor" in reason_l:
            executed_kinds.add("metaphor_insert")
            count += 1

        # Breath-before-drop hold detection.
        if sp_tag == "breath_before_drop":
            executed_kinds.add("breath_before_drop")
            count += 1
        elif isinstance(phrases, (list, tuple)):
            s0, s1 = _shot_start(shot), _shot_end(shot)
            for ph in phrases:
                bw = ph.get("breath_window") if isinstance(ph, dict) else None
                if isinstance(bw, (list, tuple)) and len(bw) == 2 and bw[0] is not None and bw[1] is not None:
                    ov = min(s1, float(bw[1])) - max(s0, float(bw[0]))
                    if ov >= 0.20 and (s1 - s0) >= 0.35:
                        executed_kinds.add("breath_before_drop")
                        count += 1
                        break

        # Beat-locked climax anchor detection.
        if shot.get("anchor"):
            spd = shot.get("speed")
            is_apex_ramp = isinstance(spd, dict) and str(spd.get("preset") or "") == "apex_lock_ramp"
            has_apex = shot.get("apex_tl") is not None or (isinstance(spd, dict) and spd.get("apex_tl") is not None)
            if apex_error_ms is not None:
                locked = apex_error_ms <= 85.0
            else:
                locked = is_apex_ramp or has_apex
            if locked:
                executed_kinds.add("apex_beat_lock")
                count += 1

    # Rapid motif montage: >= 3 consecutive short shots sharing a motif (or tagged motif_montage).
    run_motif = ""
    run_durs = []
    motif_found = False
    for shot in plan:
        sp_tag = str(shot.get("set_piece") or "").strip().lower()
        if sp_tag == "motif_montage":
            motif_found = True
            break
        motifs = shot.get("motifs") or ()
        cur = str(shot.get("motif") or (motifs[0] if isinstance(motifs, (list, tuple)) and motifs else "")).strip().lower()
        if cur and cur == run_motif:
            run_durs.append(_shot_dur(shot))
        else:
            if len(run_durs) >= 3 and (sum(run_durs) / len(run_durs)) <= 0.85:
                motif_found = True
                break
            run_motif = cur
            run_durs = [_shot_dur(shot)] if cur else []
    if not motif_found and len(run_durs) >= 3 and (sum(run_durs) / len(run_durs)) <= 0.85:
        motif_found = True
    if motif_found:
        executed_kinds.add("motif_montage")
        count += 1

    return count, executed_kinds


def _is_intentional_link(name):
    s = str(name or "").strip().lower()
    if not s:
        return False
    return (
        s in {"match", "glow_match", "zoom_through", "silhouette_wipe"}
        or s.startswith("whip_")
        or s.startswith("spin_")
        or s.startswith("luma_portal_")
    )


def _active_transform_kinds(tx):
    if not isinstance(tx, dict):
        return ()
    kinds = []
    if tx.get("hflip"):
        kinds.append("hflip")
    if tx.get("reverse"):
        kinds.append("reverse")
    if tx.get("reframe") or (tx.get("reframe_scale") is not None and float(tx.get("reframe_scale") or 1.0) > 1.0 + 1e-4):
        kinds.append("reframe")
    if tx.get("bounce_tail") or (tx.get("bounce_tail_s") is not None and float(tx.get("bounce_tail_s") or 0.0) > 0.0):
        kinds.append("bounce_tail")
    if tx.get("vflip"):
        kinds.append("vflip")
    return tuple(kinds)


def _shot_is_jitter_face(shot):
    excerpt = shot.get("excerpt") if isinstance(shot.get("excerpt"), dict) else {}
    return (
        bool(shot.get("in_place_jitter") or excerpt.get("in_place_jitter"))
        or str(shot.get("action_type") or excerpt.get("action_type") or "") == "reaction_hold"
    )


def score_aesthetics(plan, tracks=None, marks=None, phrases=None, brief=None, treatment=None, climax=None):
    """Score a candidate edit plan across 5 aesthetic dimensions (0-20 each, total 0-100)."""
    plan = list(plan or ())
    if not plan:
        return {
            "total": 0,
            "subscores": {
                "rhythm_apex": 0,
                "foreground_flow": 0,
                "velocity_craft": 0,
                "creative_craft": 0,
                "narrative_unity": 0,
            },
            "metrics": {
                "cuts_within_60ms_pct": 0.0,
                "cuts_within_85ms_pct": 0.0,
                "apex_error_ms": None,
                "mean_flow_cost": 0.0,
                "match_cut_ratio": 0.0,
                "link_match_ratio": 0.0,
                "transform_lift": 0.0,
                "jitter_face_ratio": 0.0,
                "edge_mid_ratio": 1.0,
                "set_pieces_executed": 0,
                "transition_variety": 0.0,
                "avoid_ratio": 0.0,
                "inspect_issues": 0,
            },
            "defects": [],
        }

    n_shots = len(plan)
    n_joins = max(0, n_shots - 1)
    tracks_by_clip = _track_map(tracks)
    emotional = _is_emotional(brief, treatment)
    defects = []

    # ------------------------------------------------------------------
    # 1. Rhythm & Apex Precision (0..20)
    # ------------------------------------------------------------------
    targets, drops = _extract_rhythm_targets(marks, phrases, climax)
    cut_times = [_shot_start(plan[i]) for i in range(1, n_shots)]
    within_60 = 0
    within_85 = 0
    if targets and cut_times:
        for idx, ct in enumerate(cut_times, start=1):
            err_ms = min(abs(ct - t) for t in targets) * 1000.0
            if err_ms <= 60.0:
                within_60 += 1
            if err_ms <= 85.0:
                within_85 += 1
            if err_ms > 90.0:
                defects.append({
                    "kind": "off_beat_cut",
                    "shot_index": idx,
                    "at": round(ct, 3),
                    "severity": round(min(1.0, (err_ms - 90.0) / 180.0), 3),
                    "detail": f"Cut at {ct:.2f}s is {err_ms:.0f}ms off nearest beat/snare/kick.",
                })
        r60 = within_60 / len(cut_times)
        r85 = within_85 / len(cut_times)
        cuts_within_60ms_pct = round(r60 * 100.0, 1)
        cuts_within_85ms_pct = round(r85 * 100.0, 1)
        sync_pts = 13.0 * _clamp((0.75 * r60 + 0.25 * r85) / 0.75, 0.0, 1.0)
    else:
        cuts_within_60ms_pct = 0.0
        cuts_within_85ms_pct = 0.0
        sync_pts = 6.0

    # Apex accuracy across anchor / apex_tl shots.
    apex_error_ms = None
    apex_info = None
    peak_at = climax.get("peak_at") if isinstance(climax, dict) else None
    for idx, shot in enumerate(plan):
        err = None
        if shot.get("apex_error_ms") is not None:
            try:
                err = abs(float(shot["apex_error_ms"]))
            except (TypeError, ValueError):
                err = None
        else:
            spd = shot.get("speed")
            apex_tl = shot.get("apex_tl")
            if apex_tl is None and isinstance(spd, dict):
                apex_tl = spd.get("apex_tl")
            if peak_at is not None and apex_tl is not None:
                try:
                    err = abs((_shot_start(shot) + float(apex_tl)) - float(peak_at)) * 1000.0
                except (TypeError, ValueError):
                    err = None
        if err is not None:
            if apex_info is None or (shot.get("anchor") and not apex_info[2]) or (bool(shot.get("anchor")) == apex_info[2] and err > apex_info[0]):
                apex_info = (err, idx, bool(shot.get("anchor")), _shot_start(shot))

    if apex_info is not None:
        apex_error_ms = round(apex_info[0], 1)
        if apex_error_ms <= 42.0:
            apex_pts = 7.0
        elif apex_error_ms <= 120.0:
            apex_pts = 7.0 - 3.5 * ((apex_error_ms - 42.0) / 78.0)
        elif apex_error_ms <= 300.0:
            apex_pts = 3.5 * (1.0 - (apex_error_ms - 120.0) / 180.0)
        else:
            apex_pts = 0.0
        if apex_error_ms > 120.0:
            defects.append({
                "kind": "off_beat_apex",
                "shot_index": apex_info[1],
                "at": round(apex_info[3], 3),
                "severity": round(min(1.0, (apex_error_ms - 42.0) / 200.0), 3),
                "detail": f"Climax apex is {apex_error_ms:.0f}ms off target beat (<=42ms recommended).",
            })
    elif drops and cut_times:
        hit_scores = []
        for d in drops:
            min_ms = min(abs(ct - d) for ct in cut_times) * 1000.0
            if min_ms <= 60.0:
                hit_scores.append(1.0)
            elif min_ms <= 120.0:
                hit_scores.append(1.0 - 0.5 * ((min_ms - 60.0) / 60.0))
            else:
                hit_scores.append(0.0)
        apex_pts = 7.0 * (sum(hit_scores) / len(hit_scores))
    else:
        apex_pts = 4.5

    rhythm_apex = int(_clamp(round(sync_pts + apex_pts), 0, 20))
    if targets and cut_times and (rhythm_apex < 12 or cuts_within_85ms_pct < 55.0):
        defects.append({
            "kind": "rhythm_collapse",
            "shot_index": 1 if n_shots > 1 else 0,
            "at": round(cut_times[0], 3) if cut_times else 0.0,
            "severity": 0.92,
            "detail": (
                f"Rhythm collapsed (rhythm_apex={rhythm_apex}, "
                f"cuts_within_85ms_pct={cuts_within_85ms_pct})."
            ),
        })

    # ------------------------------------------------------------------
    # 2. Foreground & Motion Flow (0..20)
    # ------------------------------------------------------------------
    flow_vals = []
    match_count = 0
    link_match_count = 0
    scale_jumps = 0
    stopped_count = 0
    for i in range(1, n_shots):
        left, right = plan[i - 1], plan[i]
        tr = str(right.get("transition") or "cut")
        planned_tr = right.get("planned_transition")
        link_tr = str(planned_tr if planned_tr not in (None, "") else tr)
        has_comp = isinstance(right.get("composite"), dict) and bool(right["composite"].get("kind"))

        fv = right.get("flow")
        flow_num = None
        if fv is not None:
            try:
                flow_num = float(fv)
                flow_vals.append(flow_num)
            except (TypeError, ValueError):
                flow_num = None
        if flow_num is not None and flow_num > 18.0:
            defects.append({
                "kind": "weak_join",
                "shot_index": i,
                "at": round(_shot_start(right), 3),
                "severity": round(min(1.0, (flow_num - 18.0) / 30.0), 3),
                "detail": f"Weak flow join cost {flow_num:.1f} (> 18.0).",
            })

        mcs = right.get("match_cut_score")
        is_match = False
        if mcs is not None:
            try:
                is_match = float(mcs) >= 0.65
            except (TypeError, ValueError):
                is_match = False
        elif tr == "match":
            is_match = True
        elif flow_num is not None and flow_num <= 4.0:
            is_match = True
        if is_match:
            match_count += 1
        if is_match or _is_intentional_link(link_tr):
            link_match_count += 1

        gap = right.get("scale_gap")
        is_scale_jump = False
        if gap is not None:
            try:
                is_scale_jump = float(gap) >= 0.18
            except (TypeError, ValueError):
                is_scale_jump = False
        else:
            ls = _frame_scale(left, "tail", tracks_by_clip)
            rs = _frame_scale(right, "head", tracks_by_clip)
            if ls is not None and rs is not None:
                is_scale_jump = abs(ls - rs) >= 0.18
        if is_scale_jump:
            scale_jumps += 1
            if tr not in _SCALE_MASK_TRANSITIONS and not has_comp:
                defects.append({
                    "kind": "scale_jump",
                    "shot_index": i,
                    "at": round(_shot_start(right), 3),
                    "severity": 0.55,
                    "detail": "Unmasked scale jump across cut.",
                })

        if right.get("stopped") is True:
            stopped_count += 1
        elif right.get("stopped") is None:
            out_mag = _frame_motion_mag(left, "tail", tracks_by_clip)
            in_mag = _frame_motion_mag(right, "head", tracks_by_clip)
            if out_mag is not None and in_mag is not None and out_mag >= 12.0 and in_mag < 4.0:
                stopped_count += 1

    # Link & transform craft + kinetic jitter/reaction bloat check.
    tx_lifts = []
    total_dur = 0.0
    jitter_dur = 0.0
    jitter_shots = []
    for i, shot in enumerate(plan):
        dur_i = _shot_dur(shot)
        total_dur += dur_i
        if _shot_is_jitter_face(shot):
            jitter_dur += dur_i
            jitter_shots.append((bool(shot.get("anchor")), -dur_i, i))
        tx_kinds = _active_transform_kinds(shot.get("transform"))
        if tx_kinds:
            raw_lift = shot.get("transform_lift")
            try:
                lift_val = float(raw_lift) if raw_lift is not None else 0.0
            except (TypeError, ValueError):
                lift_val = 0.0
            if lift_val <= 0.0 and "bounce_tail" in tx_kinds and i + 1 < n_shots:
                nxt_lift = plan[i + 1].get("transform_lift")
                if nxt_lift is not None:
                    try:
                        lift_val = float(nxt_lift)
                    except (TypeError, ValueError):
                        lift_val = 0.0
            tx_lifts.append(max(0.0, lift_val))

    transform_lift = round((sum(tx_lifts) / len(tx_lifts)) if tx_lifts else 0.0, 3)
    jitter_face_ratio = round((jitter_dur / total_dur) if total_dur > 0.0 else 0.0, 3)
    jitter_pen = 0.0
    if not emotional and jitter_face_ratio > 0.15 and jitter_shots:
        jitter_pen = min(6.0, 1.0 + 10.0 * (jitter_face_ratio - 0.15))
        jitter_shots.sort()
        sev = round(_clamp((jitter_face_ratio - 0.15) / 0.35, 0.35, 1.0), 3)
        for _is_anc, _neg_d, j_idx in jitter_shots:
            defects.append({
                "kind": "static_reaction_bloat",
                "shot_index": j_idx,
                "at": round(_shot_start(plan[j_idx]), 3),
                "severity": sev,
                "detail": (
                    f"Kinetic edit spends {jitter_face_ratio * 100:.1f}% runtime on static/jitter reaction "
                    f"shot #{j_idx} (> 15.0%)."
                ),
            })

    mean_flow_cost = round((sum(flow_vals) / len(flow_vals)) if flow_vals else 10.0, 2)
    match_cut_ratio = round((match_count / n_joins) if n_joins else 0.0, 3)
    link_match_ratio = round((link_match_count / n_joins) if n_joins else 0.0, 3)
    scale_jump_rate = (scale_jumps / n_joins) if n_joins else 0.0
    stopped_rate = (stopped_count / n_joins) if n_joins else 0.0

    flow_pts = 10.0 * _clamp((28.0 - mean_flow_cost) / 28.0, 0.0, 1.0)
    match_pts = 6.0 * _clamp(max(match_cut_ratio, 0.85 * link_match_ratio) / 0.45, 0.0, 1.0)
    cont_pts = 4.0 * _clamp(1.0 - 2.0 * scale_jump_rate - 2.0 * stopped_rate, 0.0, 1.0)
    foreground_flow = int(_clamp(round(flow_pts + match_pts + cont_pts - jitter_pen), 0, 20))

    # ------------------------------------------------------------------
    # 3. Velocity Dynamism & Fluidity (0..20)
    # ------------------------------------------------------------------
    em_ratios = []
    active_count = 0
    active_presets = set()
    headroom_issues = 0
    durs = []
    worst_flat_idx = 0
    worst_flat_em = float("inf")

    for i, shot in enumerate(plan):
        durs.append(_shot_dur(shot))
        em = _shot_edge_mid_ratio(shot)
        em_ratios.append(em)
        active = _is_active_speed(shot, em)
        if active:
            active_count += 1
            spd = shot.get("speed")
            if isinstance(spd, dict):
                active_presets.add(str(spd.get("preset") or spd.get("kind") or "ramp"))
            elif isinstance(spd, str) and spd:
                active_presets.add(spd)
            else:
                active_presets.add("ramp")
        if em < worst_flat_em:
            worst_flat_em = em
            worst_flat_idx = i
        if _has_speed_headroom_issue(shot, tracks_by_clip):
            headroom_issues += 1

    edge_mid_ratio = round(sum(em_ratios) / len(em_ratios), 3)
    active_ratio = active_count / n_shots
    min_em = 1.05 if emotional else 1.12
    ideal_em = 1.12 if emotional else 1.25
    high_em = 1.60 if emotional else 1.75

    if edge_mid_ratio < 1.0:
        dyn_pts = 1.0
    elif edge_mid_ratio < min_em:
        base = 2.5 if emotional else 1.5
        span = max(0.01, min_em - 1.0)
        dyn_pts = base + (5.0 - base) * ((edge_mid_ratio - 1.0) / span)
    elif edge_mid_ratio < ideal_em:
        dyn_pts = 5.0 + 5.0 * ((edge_mid_ratio - min_em) / max(0.01, ideal_em - min_em))
    elif edge_mid_ratio <= high_em:
        dyn_pts = 10.0
    else:
        dyn_pts = max(6.0, 10.0 - 4.0 * ((edge_mid_ratio - high_em) / 0.6))

    cov_pts = 4.0 * _clamp(active_ratio / 0.60, 0.0, 1.0)
    dur_min = min(durs) if durs else 0.0
    dur_max = max(durs) if durs else 0.0
    dur_contrast = (dur_max / dur_min) if dur_min > 0.05 else 1.0
    if len(active_presets) >= 2 or (len(active_presets) >= 1 and dur_contrast >= 1.8):
        var_pts = 2.0
    elif len(active_presets) == 1:
        var_pts = 1.0
    else:
        var_pts = 0.0

    if dur_contrast >= 1.6:
        contrast_pts = 2.0
    elif dur_contrast >= 1.25:
        contrast_pts = 1.2
    else:
        contrast_pts = 0.5
    safe_pts = _clamp(2.0 - 1.0 * headroom_issues, 0.0, 2.0)

    if active_ratio < 0.35 or edge_mid_ratio < min_em:
        sev = max(0.35 - active_ratio, (min_em - edge_mid_ratio) * 2.0, 0.30)
        defects.append({
            "kind": "flat_velocity",
            "shot_index": worst_flat_idx,
            "at": round(_shot_start(plan[worst_flat_idx]), 3),
            "severity": round(_clamp(sev, 0.0, 1.0), 3),
            "detail": (
                f"Flat velocity: {active_ratio * 100:.0f}% curved shots and "
                f"edge/mid ratio {edge_mid_ratio:.2f} (target >= {min_em:.2f})."
            ),
        })

    velocity_craft = int(_clamp(round(dyn_pts + cov_pts + var_pts + contrast_pts + safe_pts), 0, 20))

    # ------------------------------------------------------------------
    # 4. Creative Craft & Transition Choreography (0..20)
    # ------------------------------------------------------------------
    set_pieces_executed, executed_kinds = _detect_set_pieces(plan, phrases, climax, apex_error_ms)
    if set_pieces_executed >= 3:
        sp_pts = 10.0
    elif set_pieces_executed == 2:
        sp_pts = 8.5
    elif set_pieces_executed == 1:
        sp_pts = 5.5
    else:
        sp_pts = 0.0

    if isinstance(treatment, dict):
        for sp in (treatment.get("set_pieces") or ()):
            if not isinstance(sp, dict):
                continue
            sp_kind = str(sp.get("kind") or "")
            if not sp_kind:
                continue
            matched = sp_kind in executed_kinds
            if not matched and sp_kind == "double_exposure_bridge":
                matched = "double_exposure" in executed_kinds
            if not matched:
                sp_at = float(sp.get("at_time") or 0.0)
                near_idx = 0
                if sp.get("at_time") is not None:
                    best_d = float("inf")
                    for idx, shot in enumerate(plan):
                        d = abs(_shot_start(shot) - sp_at)
                        if d < best_d:
                            best_d = d
                            near_idx = idx
                defects.append({
                    "kind": "missing_set_piece",
                    "shot_index": near_idx,
                    "at": round(sp_at, 3),
                    "severity": 0.65,
                    "detail": f"Planned set-piece '{sp_kind}' was not executed.",
                })

    non_cut_trs = []
    repeat_defects = 0
    aligned_joins = 0
    recent_tr = []
    for i in range(1, n_shots):
        shot = plan[i]
        tr = str(shot.get("transition") or "cut")
        has_comp = isinstance(shot.get("composite"), dict) and bool(shot["composite"].get("kind"))
        if tr not in {"", "cut"}:
            non_cut_trs.append(tr)
        is_repeat = False
        if tr not in _CUT_TRANSITIONS and tr not in _DISSOLVE_TRANSITIONS:
            gap_hit = 0
            if len(recent_tr) >= 1 and recent_tr[-1] == tr:
                gap_hit = 1
            elif len(recent_tr) >= 2 and recent_tr[-2] == tr:
                gap_hit = 2
            if gap_hit:
                is_repeat = True
                repeat_defects += 1
                defects.append({
                    "kind": "repeated_transition",
                    "shot_index": i,
                    "at": round(_shot_start(shot), 3),
                    "severity": 0.55 if gap_hit == 1 else 0.38,
                    "detail": f"Transition '{tr}' repeated within {gap_hit} join(s).",
                })
        recent_tr.append(tr)

        mcs = shot.get("match_cut_score")
        flow_v = shot.get("flow")
        is_good_match = (tr == "match") or (mcs is not None and float(mcs) >= 0.65) or (flow_v is not None and float(flow_v) <= 4.0)
        if has_comp or (tr in _PHYSICS_TRANSITIONS and not is_repeat) or (tr in _CUT_TRANSITIONS and is_good_match) or (tr in _DISSOLVE_TRANSITIONS and shot.get("scale_gap") is not None and float(shot["scale_gap"]) >= 0.18):
            aligned_joins += 1

    if non_cut_trs:
        transition_variety = round(len(set(non_cut_trs)) / len(non_cut_trs), 3)
        tr_var_pts = 6.0 * _clamp(transition_variety / 0.70, 0.0, 1.0)
    else:
        match_only = sum(1 for i in range(1, n_shots) if str(plan[i].get("transition") or "cut") == "match")
        transition_variety = round((match_only / n_joins) if n_joins else 0.0, 3)
        tr_var_pts = 3.5 if match_only else 1.5
    tr_var_pts = _clamp(tr_var_pts - 1.5 * repeat_defects, 0.0, 6.0)
    phys_pts = 4.0 * ((aligned_joins / n_joins) if n_joins else 0.0)
    creative_craft = int(_clamp(round(sp_pts + tr_var_pts + phys_pts), 0, 20))
    kinetic = not emotional
    # Flow V3 treats clean velocity-coupled dry hard cuts ("cut"/"match") and native impact portals
    # as the standard craft goal — only repetitive *synthetic* transitions trigger transition_monotony.
    effect_transitions = [
        str(plan[i].get("transition") or "cut")
        for i in range(1, n_shots)
        if str(plan[i].get("transition") or "cut") not in {"", "cut", "match", "impact"}
    ]
    if kinetic and n_joins >= 4 and len(effect_transitions) >= 4:
        from collections import Counter as _Counter
        most_common_tr, most_common_cnt = _Counter(effect_transitions).most_common(1)[0]
        if most_common_cnt >= 4 and (most_common_cnt / len(effect_transitions)) >= 0.75:
            defects.append({
                "kind": "transition_monotony",
                "shot_index": 1,
                "at": round(_shot_start(plan[1]), 3) if n_shots > 1 else 0.0,
                "severity": 0.88,
                "detail": (
                    f"Synthetic transition '{most_common_tr}' repeated {most_common_cnt}x "
                    f"out of {len(effect_transitions)} effect cuts."
                ),
            })

    # ------------------------------------------------------------------
    # 5. Narrative Unity & Visual Cohesion (0..20)
    # ------------------------------------------------------------------
    unique_clips = {
        (shot.get("excerpt") or {}).get("clip", shot.get("clip"))
        for shot in plan
    }
    clip_count = len(tracks) if tracks else len(unique_clips)
    reuse_counts = {}
    for shot in plan:
        cid = (shot.get("excerpt") or {}).get("clip", shot.get("clip"))
        reuse_counts[cid] = reuse_counts.get(cid, 0) + 1
    if clip_count >= 16:
        offenders = [(cid, n) for cid, n in reuse_counts.items() if n >= 3]
        if offenders:
            worst = max(offenders, key=lambda item: item[1])
            defects.append({
                "kind": "excessive_clip_reuse",
                "shot_index": next(
                    (i for i, shot in enumerate(plan)
                     if (shot.get("excerpt") or {}).get("clip", shot.get("clip")) == worst[0]),
                    0,
                ),
                "at": 0.0,
                "severity": 0.90,
                "detail": f"Clip {worst[0]} used {worst[1]}x with a {clip_count}-clip pool.",
            })
    # inspect_plan requires excerpt/start/end/transition keys; normalize minimally if missing.
    norm_plan = []
    for shot in plan:
        excerpt = shot.get("excerpt") if isinstance(shot.get("excerpt"), dict) else {}
        norm_plan.append({
            "start": _shot_start(shot),
            "end": _shot_end(shot),
            "transition": str(shot.get("transition") or "cut"),
            "excerpt": {
                "clip": excerpt.get("clip", shot.get("clip")),
                "start": float(excerpt.get("start") or 0.0),
                "dur": float(excerpt.get("dur") or _shot_dur(shot)),
            },
        })
    issues = inspect_plan(norm_plan, clip_count, brief=brief)
    inspect_issues = len(issues)

    avoid_hits = sum(1 for shot in plan if _shot_is_avoid(shot, tracks_by_clip, brief))
    avoid_ratio = round(avoid_hits / n_shots, 3)

    luma_jumps = []
    unmasked_luma_jumps = 0
    for i in range(1, n_shots):
        left, right = plan[i - 1], plan[i]
        ly = _frame_luma(left, "tail", tracks_by_clip)
        ry = _frame_luma(right, "head", tracks_by_clip)
        if ly is None or ry is None:
            continue
        jump = abs(ly - ry)
        luma_jumps.append(jump)
        tr = str(right.get("transition") or "cut")
        has_comp = isinstance(right.get("composite"), dict) and bool(right["composite"].get("kind"))
        if jump >= 70.0 and tr not in _LUMA_MASK_TRANSITIONS and not has_comp:
            unmasked_luma_jumps += 1
            defects.append({
                "kind": "luma_jump",
                "shot_index": i,
                "at": round(_shot_start(right), 3),
                "severity": round(min(1.0, (jump - 70.0) / 140.0), 3),
                "detail": f"Luma jump of {jump:.0f} ({ly:.0f} -> {ry:.0f}) across unmasked cut.",
            })

    insp_pts = _clamp(7.0 - 2.5 * inspect_issues, 0.0, 7.0)
    avoid_pts = 6.0 * _clamp(1.0 - avoid_ratio / 0.30, 0.0, 1.0)
    if brief:
        fits = []
        for shot in plan:
            if shot.get("semantic_fit") is not None:
                try:
                    fits.append(float(shot["semantic_fit"]))
                except (TypeError, ValueError):
                    pass
        must_inc = list(brief.get("must_include") or [])
        for act in brief.get("acts") or ():
            if isinstance(act, dict):
                must_inc.extend(act.get("must_include") or [])
        anchor_ok = (not must_inc) or any(shot.get("anchor") for shot in plan)
        mean_fit = (sum(fits) / len(fits)) if fits else 0.0
        brief_pts = (2.0 if anchor_ok else 0.5) + 2.0 * _clamp((mean_fit + 0.2) / 0.8, 0.0, 1.0)
    else:
        brief_pts = 3.5
    if luma_jumps:
        mean_lj = sum(luma_jumps) / len(luma_jumps)
        luma_pts = _clamp(3.0 * _clamp((95.0 - mean_lj) / 70.0, 0.0, 1.0) - 0.8 * unmasked_luma_jumps, 0.0, 3.0)
    else:
        luma_pts = 2.5

    narrative_unity = int(_clamp(round(insp_pts + avoid_pts + brief_pts + luma_pts), 0, 20))

    subscores = {
        "rhythm_apex": rhythm_apex,
        "foreground_flow": foreground_flow,
        "velocity_craft": velocity_craft,
        "creative_craft": creative_craft,
        "narrative_unity": narrative_unity,
    }
    total = int(sum(subscores.values()))
    defects.sort(key=lambda d: (-float(d["severity"]), float(d["at"]), int(d["shot_index"])))

    return {
        "total": total,
        "subscores": subscores,
        "metrics": {
            "cuts_within_60ms_pct": cuts_within_60ms_pct,
            "cuts_within_85ms_pct": cuts_within_85ms_pct,
            "apex_error_ms": apex_error_ms,
            "mean_flow_cost": mean_flow_cost,
            "match_cut_ratio": match_cut_ratio,
            "link_match_ratio": link_match_ratio,
            "transform_lift": transform_lift,
            "jitter_face_ratio": jitter_face_ratio,
            "edge_mid_ratio": edge_mid_ratio,
            "set_pieces_executed": set_pieces_executed,
            "transition_variety": transition_variety,
            "avoid_ratio": avoid_ratio,
            "inspect_issues": inspect_issues,
        },
        "defects": defects,
    }


def review(ffmpeg, video, plan, clips, tracks, duration, work, brief=None,
           marks=None, phrases=None, treatment=None, climax=None,
           look=None, interp_report=None, run_pixel_qa=True, canonical_map=None,
           intro_s=0.0, outro_s=0.0):
    from . import qa_p0
    issues = inspect_plan(plan, len(clips), brief=brief)
    aesthetic = score_aesthetics(
        plan, tracks=tracks, marks=marks, phrases=phrases,
        brief=brief, treatment=treatment, climax=climax,
    )
    pixel_qa = None
    if run_pixel_qa and ffmpeg and video and Path(video).is_file():
        src_lumas = []
        for tr in tracks or ():
            if isinstance(tr, dict) and tr.get("samples"):
                from . import finishing
                st = finishing.compute_clip_stats(tr["samples"])
                if st:
                    src_lumas.append(st["mean_luma"])
        src_mean = (sum(src_lumas) / len(src_lumas)) if src_lumas else None
        pixel_qa = qa_p0.audit_rendered_video(
            ffmpeg, video, plan,
            look=look or (treatment or {}).get("look") or "native",
            source_mean_luma=src_mean,
            interp_report=interp_report,
            fps=24,
            canonical_map=canonical_map,
            intro_s=intro_s,
            outro_s=outro_s,
        )
        for p_issue in pixel_qa.get("issues") or ():
            if p_issue.get("kind") == "repeated_footage" and any(x.get("kind") == "repeated_footage" and abs(float(x.get("at", -1)) - float(p_issue.get("at", -2))) < 0.1 for x in issues):
                continue
            issues.append(p_issue)
    critical_kinds = {"transition_monotony", "excessive_clip_reuse", "rhythm_collapse"}
    sync_ok = bool((pixel_qa or {}).get("sync", {}).get("ok"))
    critical = [
        d for d in (aesthetic.get("defects") or [])
        if d.get("kind") in critical_kinds
        and not (d.get("kind") == "rhythm_collapse" and sync_ok)
    ]
    verdict = {"ok": not issues and not critical, "issues": issues, "repair": bool(issues) or bool(critical),
               "source": "local", "raw": "",
               "aesthetic": {
                   "total": aesthetic["total"],
                   "subscores": aesthetic["subscores"],
                   "defect_count": len(aesthetic["defects"]),
                   "critical": [d.get("kind") for d in critical],
               }}
    if pixel_qa is not None:
        verdict["pixel_qa"] = pixel_qa
    if ffmpeg and Path(video).is_file() and api_key():
        try:
            images = contact_sheet(ffmpeg, video, sample_times(plan, duration), Path(work) / "judge")
            raw, usage = judge_cut(images, slim_plan(plan), issues)
            parsed = read_json(raw)
            if parsed is None:
                raise ValueError("Model did not return JSON.")
            verdict.update(ok=bool(parsed.get("ok")) and not issues and not critical,
                           issues=issues + list(parsed.get("issues") or []),
                           repair=bool(issues) or bool(critical) or bool(parsed.get("repair")),
                           source=usage.get("model", "grok"), raw=raw[:2000])
        except (ValueError, OSError, TypeError, json.JSONDecodeError):
            pass
    Path(work).mkdir(parents=True, exist_ok=True)
    (Path(work) / "judge.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    if verdict["repair"]:
        verdict["plan"] = repair(plan, tracks, duration, brief=brief)
    else:
        verdict["plan"] = plan
    return verdict


_IMPACT_TRANSITIONS = frozenset({
    "cam_shake_hard", "cam_shake_hit", "whip_zoom_in", "impact", "impact_frame_bw",
    "impact_invert", "optical_flash", "fisheye_punch", "breath_blackout",
})


def select_audit_joins(plan, limit=6):
    """Pick the weakest or highest-impact joins for a pre-render vision audit."""
    scored = []
    n = len(plan or [])
    for i in range(1, n):
        shot = plan[i] if isinstance(plan[i], dict) else {}
        try:
            mcs = float(shot.get("match_cut_score") if shot.get("match_cut_score") is not None else 0.45)
        except (TypeError, ValueError):
            mcs = 0.45
        try:
            flow = float(shot.get("flow") if shot.get("flow") is not None else 8.0)
        except (TypeError, ValueError):
            flow = 8.0
        tr = str(shot.get("transition") or "cut")
        weakness = (1.0 - max(0.0, min(1.0, mcs))) + min(1.0, max(0.0, flow) / 18.0)
        impact = 0.0
        if tr in _IMPACT_TRANSITIONS or tr in _PHYSICS_TRANSITIONS:
            impact += 0.45
        if str(shot.get("phrase_mode") or "") in {"drop", "climax"}:
            impact += 0.55
        if isinstance(shot.get("composite"), dict) and shot["composite"].get("kind"):
            impact += 0.25
        scored.append((weakness + impact, i))
    scored.sort(key=lambda item: (-item[0], item[1]))
    picked = [idx for _score, idx in scored[: max(0, int(limit))]]
    picked.sort()
    return picked


def _clip_for_shot(clips, shot):
    excerpt = shot.get("excerpt") if isinstance(shot.get("excerpt"), dict) else {}
    try:
        idx = int(excerpt.get("clip") or shot.get("clip") or 1) - 1
    except (TypeError, ValueError):
        idx = 0
    if not clips:
        return None
    idx = max(0, min(idx, len(clips) - 1))
    return clips[idx]


def _shot_out_time(shot):
    excerpt = shot.get("excerpt") if isinstance(shot.get("excerpt"), dict) else {}
    start = float(excerpt.get("start") or shot.get("in") or shot.get("start") or 0.0)
    dur = float(excerpt.get("dur") or 0.0)
    if dur <= 0.0:
        try:
            dur = max(0.04, float(shot.get("end") or shot.get("until") or 0.0) - float(shot.get("start") or shot.get("at") or 0.0))
        except (TypeError, ValueError):
            dur = 0.40
    return max(0.0, start + dur - 0.04)


def _shot_in_time(shot):
    excerpt = shot.get("excerpt") if isinstance(shot.get("excerpt"), dict) else {}
    return max(0.0, float(excerpt.get("start") or shot.get("in") or 0.0) + 0.04)


def _clip_duration_s(clip):
    try:
        fps = float(getattr(clip, "fps", 0.0) or 0.0)
        frames = int(getattr(clip, "frames", 0) or 0)
        return (frames / fps) if fps > 0 and frames > 0 else 0.0
    except (TypeError, ValueError):
        return 0.0


def _clamp_seek(when, clip):
    dur = _clip_duration_s(clip)
    t = max(0.0, float(when or 0.0))
    if dur > 0.0:
        t = min(t, max(0.0, dur - 0.12))
    return t


def _grab_png(ffmpeg, source, when, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    from .media import ffmpeg_run
    vf = "scale=320:180:force_original_aspect_ratio=decrease,pad=320:180:(ow-iw)/2:(oh-ih)/2"
    for seek in (max(0.0, float(when or 0.0)), 0.0):
        dest.unlink(missing_ok=True)
        ffmpeg_run(
            [str(ffmpeg), "-nostdin", "-y", "-v", "error", "-ss", f"{seek:.3f}",
             "-i", str(source), "-frames:v", "1", "-vf", vf, str(dest)],
            check=True, timeout=30,
        )
        if dest.is_file() and dest.stat().st_size > 0:
            return dest
    raise ValueError(f"Could not extract join-strip frame from {source} at {when:.3f}s.")


def build_join_strip_sheet(ffmpeg, clips, plan, dest, work=None, join_indices=None):
    """Write a compact 2-row PNG of ``frame_out | bridge_mid | frame_in`` triplets."""
    from .media import ffmpeg_run

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    folder = Path(work) if work else dest.parent / "_join_strip"
    folder.mkdir(parents=True, exist_ok=True)
    joins = list(join_indices) if join_indices is not None else select_audit_joins(plan, limit=6)
    tiles = []
    meta = []
    for join_i in joins:
        if join_i < 1 or join_i >= len(plan):
            continue
        left, right = plan[join_i - 1], plan[join_i]
        left_clip = _clip_for_shot(clips, left)
        right_clip = _clip_for_shot(clips, right)
        if left_clip is None or right_clip is None:
            continue
        t_out = _clamp_seek(_shot_out_time(left), left_clip)
        t_in = _clamp_seek(_shot_in_time(right), right_clip)
        t_mid_left = t_out
        out_png = folder / f"j{join_i:02d}-out.png"
        mid_png = folder / f"j{join_i:02d}-mid.png"
        in_png = folder / f"j{join_i:02d}-in.png"
        _grab_png(ffmpeg, left_clip.path, t_out, out_png)
        # Bridge mid: outgoing tail blended toward the incoming head by sampling both
        # and stacking is overkill; use the incoming head's first readable frame as
        # the join fulcrum when no bridge render exists yet (pre-render).
        _grab_png(ffmpeg, right_clip.path, max(0.0, t_in - 0.02), mid_png)
        _grab_png(ffmpeg, right_clip.path, t_in, in_png)
        tiles.extend([out_png, mid_png, in_png])
        meta.append({
            "join": join_i,
            "frame_out": str(out_png),
            "bridge_mid": str(mid_png),
            "frame_in": str(in_png),
            "t_out": round(t_out, 3),
            "t_in": round(t_in, 3),
            "transition": right.get("transition"),
        })
        _ = t_mid_left
    if not tiles:
        raise ValueError("No join frames available for the contact sheet.")

    # 2-row layout: split on 3-tile join boundaries so triplets stay intact.
    split = ((len(meta) + 1) // 2) * 3
    row1 = tiles[:split]
    row2 = tiles[split:]
    args = [str(ffmpeg), "-nostdin", "-y", "-v", "error"]
    for tile in row1 + row2:
        args += ["-i", str(tile)]
    parts = []
    n1, n2 = len(row1), len(row2)
    for i in range(n1 + n2):
        parts.append(
            f"[{i}]scale=320:180:force_original_aspect_ratio=decrease,"
            f"pad=320:180:(ow-iw)/2:(oh-ih)/2,pad=324:184:2:2:color=white[t{i}]"
        )
    if n1 == 1:
        parts.append("[t0]null[row1]")
    else:
        parts.append("".join(f"[t{i}]" for i in range(n1)) + f"hstack={n1}[row1]")
    if n2 == 0:
        parts.append("[row1]null[out]")
    else:
        if n2 == 1:
            parts.append(f"[t{n1}]null[row2]")
        else:
            parts.append("".join(f"[t{n1 + i}]" for i in range(n2)) + f"hstack={n2}[row2]")
        # Pad the shorter row so vstack widths match.
        if n1 != n2:
            if n1 > n2:
                parts.append(f"[row2]pad=iw+{(n1 - n2) * 324}:ih:0:0:color=white[row2p]")
                parts.append("[row1][row2p]vstack=2[out]")
            else:
                parts.append(f"[row1]pad=iw+{(n2 - n1) * 324}:ih:0:0:color=white[row1p]")
                parts.append("[row1p][row2]vstack=2[out]")
        else:
            parts.append("[row1][row2]vstack=2[out]")
    args += ["-filter_complex", ";".join(parts), "-map", "[out]", "-frames:v", "1", str(dest)]
    ffmpeg_run(args, check=True, timeout=60)
    return {"path": dest, "joins": meta, "tiles": len(tiles)}


def audit_joins_with_vision(sheet, joins=None, vision_fn=None, enabled=True):
    """Send the join-strip sheet to Grok Vision. Offline / disabled -> skipped."""
    empty = {"ok": True, "skipped": True, "reason": "offline", "joins": [], "repair": False}
    if not enabled:
        empty["reason"] = "disabled"
        return empty
    sheet_path = Path(sheet) if not isinstance(sheet, (bytes, bytearray)) else None
    image = None
    if isinstance(sheet, (bytes, bytearray)):
        image = bytes(sheet)
    elif sheet_path and sheet_path.is_file():
        image = sheet_path.read_bytes()
    if not image:
        empty["reason"] = "missing_sheet"
        return empty

    def _default_vision(png_bytes, join_meta):
        from .grok import api_key, read_json, run_prompt
        if not api_key():
            raise ValueError("offline")
        prompt = {
            "task": (
                "Return ONLY JSON: {ok:boolean, repair:boolean, joins:[{join:int, kind:string, "
                "detail:string, severity:number}]}"
            ),
            "rules": [
                "Do not edit files, run commands, or use tools. Reply with JSON only.",
                "The attached PNG is a 2-row join strip. Each join is three tiles: frame_out | bridge_mid | frame_in.",
                "Flag visual clash, lighting/palette whiplash, awkward framing, or a cut that does not read.",
                "Cinema letterbox bars are intentional.",
            ],
            "joins": join_meta or [],
        }
        raw, _usage = run_prompt(
            "You are an AMV join critic. Inspect the pre-render join strip.\n"
            + json.dumps(prompt, separators=(",", ":")),
            images=[png_bytes], name="AnimeEditor join audit",
        )
        return raw

    runner = vision_fn or _default_vision
    try:
        raw = runner(image, joins or [])
        parsed = None
        if isinstance(raw, dict):
            parsed = raw
            raw_text = json.dumps(raw)
        else:
            raw_text = str(raw or "")
            from .grok import read_json
            parsed = read_json(raw_text)
        if not isinstance(parsed, dict):
            empty["reason"] = "unparsed"
            empty["raw"] = str(raw)[:2000]
            return empty
        return {
            "ok": bool(parsed.get("ok", True)),
            "skipped": False,
            "reason": "",
            "repair": bool(parsed.get("repair")),
            "joins": list(parsed.get("joins") or []),
            "raw": (raw_text if not isinstance(raw, dict) else json.dumps(parsed))[:2000],
        }
    except (ValueError, OSError, TypeError, json.JSONDecodeError):
        return empty


def run_pre_render_join_audit(ffmpeg, clips, plan, work, enabled=True, vision_fn=None):
    """Build the join strip and optionally critique it before the final export."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    sheet = work / "join_strip.png"
    try:
        built = build_join_strip_sheet(ffmpeg, clips, plan, sheet, work=work / "join_strip")
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
        result = {"ok": True, "skipped": True, "reason": "sheet_failed", "error": str(exc)[:300], "joins": [], "sheet": ""}
        (work / "join_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    verdict = audit_joins_with_vision(
        sheet, joins=built.get("joins"), vision_fn=vision_fn, enabled=enabled,
    )
    verdict["sheet"] = str(sheet)
    verdict["selected"] = [item.get("join") for item in (built.get("joins") or [])]
    (work / "join_audit.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    return verdict


def _extract_tiny_rgb(ffmpeg, video_path, when_s, w=32, h=18):
    """Extract one tiny raw RGB24 frame via ``media.ffmpeg_run``; returns bytes or None."""
    from . import media
    if not ffmpeg or not video_path or not Path(video_path).is_file():
        return None
    argv = [
        str(ffmpeg), "-nostdin", "-v", "error",
        "-ss", f"{max(0.0, float(when_s)):.4f}",
        "-i", str(video_path), "-an",
        "-vf", f"scale={w}:{h},setsar=1",
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    try:
        done = media.ffmpeg_run(argv, check=False, timeout=20, capture=True)
        raw = done.stdout or b""
        if done.returncode == 0 and len(raw) >= w * h * 3:
            return raw[: w * h * 3]
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return None


def _rgb_luma_and_black_frac(rgb_bytes, w=32, h=18):
    """Return ``(mean_luma, black_bar_frac)`` from raw RGB24 bytes in pure stdlib."""
    if not rgb_bytes or len(rgb_bytes) < w * h * 3:
        return 128.0, 0.0
    total = 0.0
    row_lumas = []
    stride = w * 3
    for y in range(h):
        rs = 0.0
        base = y * stride
        for x in range(w):
            p = base + x * 3
            rs += 0.299 * rgb_bytes[p] + 0.587 * rgb_bytes[p + 1] + 0.114 * rgb_bytes[p + 2]
        rm = rs / w
        row_lumas.append(rm)
        total += rs
    mean_luma = total / (w * h)
    black_rows = sum(1 for v in row_lumas[:3] + row_lumas[-3:] if v < 12.0)
    return mean_luma, black_rows / 6.0


def _rgb_mad(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    step = max(1, len(a) // 384)
    total = 0
    cnt = 0
    for i in range(0, len(a), step):
        total += abs(a[i] - b[i])
        cnt += 1
    return total / max(1, cnt)


def verify_join_strips(ffmpeg, clips, plan, work, max_joins=6, use_model=False):
    """Inspect lowest-margin joins (3 exit frames A | 3 entry frames B) before 1080p encode.

    Detects extreme luma jumps, black letterbox leaks, and suspected internal cut leaks
    in pure stdlib from tiny RGB thumbnails, optionally writes a compact ``1280x720``
    strip sheet, and hot-swaps failing shots from ``shot["candidates"]`` when available.
    Gracefully returns ``(plan, {"skipped": True, ...})`` when FFmpeg or media are missing.
    """
    out_plan = [dict(item) for item in (plan or ())]
    if not out_plan or len(out_plan) < 2:
        return out_plan, {"skipped": True, "reason": "too_few_shots", "checked": 0, "swapped": 0}
    if not ffmpeg:
        return out_plan, {"skipped": True, "reason": "no_ffmpeg", "checked": 0, "swapped": 0}

    work_dir = Path(work) if work else Path(".")
    clip_list = list(clips or ())

    def _clip_path_for(item):
        p = item.get("path")
        if p and Path(p).is_file():
            return Path(p)
        ex = item.get("excerpt") or {}
        try:
            ci = int(ex.get("clip") or item.get("clip") or 0) - 1
        except (TypeError, ValueError):
            ci = -1
        if 0 <= ci < len(clip_list):
            cp = Path(getattr(clip_list[ci], "path", ""))
            if cp.is_file():
                return cp
        return None

    # Rank lowest-margin joins by flow_score (ascending).
    join_indices = list(range(1, len(out_plan)))
    join_indices.sort(key=lambda j: float(out_plan[j].get("flow_score", 100.0)))
    selected = join_indices[: max(1, int(max_joins))]

    checked = 0
    flagged = []
    swapped = 0
    sheet_tiles = []
    used_paths = {str(it.get("path") or "") for it in out_plan}

    for j in selected:
        prev_it = out_plan[j - 1]
        cur_it = out_plan[j]
        pa = _clip_path_for(prev_it)
        pb = _clip_path_for(cur_it)
        if pa is None or pb is None:
            continue
        checked += 1
        a_out = float(prev_it.get("out") if prev_it.get("out") is not None else ((prev_it.get("excerpt") or {}).get("start", 0.0) + (prev_it.get("excerpt") or {}).get("dur", 0.5)))
        b_in = float(cur_it.get("in") if cur_it.get("in") is not None else (cur_it.get("excerpt") or {}).get("start", 0.0))
        a_times = [max(0.0, a_out - dt) for dt in (0.125, 0.083, 0.042)]
        b_times = [max(0.0, b_in + dt) for dt in (0.0, 0.042, 0.083)]

        rgbs_a = [_extract_tiny_rgb(ffmpeg, pa, t) for t in a_times]
        rgbs_b = [_extract_tiny_rgb(ffmpeg, pb, t) for t in b_times]
        if not rgbs_a[-1] or not rgbs_b[0]:
            continue

        la, ba_black = _rgb_luma_and_black_frac(rgbs_a[-1])
        lb, bb_black = _rgb_luma_and_black_frac(rgbs_b[0])
        luma_jump = abs(la - lb)
        cut_leak_a = any(_rgb_mad(rgbs_a[k], rgbs_a[k + 1]) > 58.0 for k in range(len(rgbs_a) - 1) if rgbs_a[k] and rgbs_a[k + 1])
        cut_leak_b = any(_rgb_mad(rgbs_b[k], rgbs_b[k + 1]) > 58.0 for k in range(len(rgbs_b) - 1) if rgbs_b[k] and rgbs_b[k + 1])
        bad_reasons = []
        if luma_jump > 115.0 and str(cur_it.get("join_type") or "") != "impact_portal":
            bad_reasons.append(f"luma_jump={luma_jump:.1f}")
        if (ba_black >= 0.8 or bb_black >= 0.8) and not cur_it.get("crop_box"):
            bad_reasons.append("black_bars")
        if cut_leak_a or cut_leak_b:
            bad_reasons.append("internal_cut_leak")

        if bad_reasons:
            flagged.append({"join": j, "reasons": bad_reasons})
            cands = list(cur_it.get("candidates") or ())
            for alt in cands:
                alt_path = str(alt.get("path") or "")
                if not alt_path or alt_path in used_paths:
                    continue
                if not Path(alt_path).is_file():
                    continue
                alt_in = float(alt.get("in") or 0.0)
                alt_out = float(alt.get("out") or (alt_in + float(cur_it.get("source_dur") or 0.5)))
                cur_it = dict(cur_it)
                cur_it["path"] = alt_path
                cur_it["clip"] = alt.get("clip", cur_it.get("clip"))
                cur_it["in"] = alt_in
                cur_it["out"] = alt_out
                cur_it["source_dur"] = round(max(0.125, alt_out - alt_in), 4)
                cur_it["flow_score"] = alt.get("flow_score", cur_it.get("flow_score"))
                if alt.get("transform"):
                    cur_it["transform"] = dict(alt["transform"])
                ex = dict(cur_it.get("excerpt") or {})
                ex["clip"] = cur_it["clip"]
                ex["start"] = alt_in
                ex["dur"] = cur_it["source_dur"]
                cur_it["excerpt"] = ex
                cur_it["swapped_by_judge"] = True
                out_plan[j] = cur_it
                used_paths.add(alt_path)
                swapped += 1
                break

        sheet_tiles.append((pa, a_times, pb, b_times))

    sheet_path = ""
    if sheet_tiles:
        from . import media
        try:
            work_dir.mkdir(parents=True, exist_ok=True)
            dest_sheet = work_dir / "join_strips_v3.jpg"
            # Build compact 1280x720 strip sheet (3 exit A | 3 entry B per row)
            n_rows = len(sheet_tiles)
            tile_w = 1280 // 6
            tile_h = max(60, 720 // n_rows)
            args = [str(ffmpeg), "-nostdin", "-y", "-v", "error"]
            filters = []
            idx = 0
            row_labels = []
            for r_i, (pa, ta_list, pb, tb_list) in enumerate(sheet_tiles):
                r_inputs = []
                for t in ta_list:
                    args += ["-ss", f"{t:.3f}", "-i", str(pa)]
                    filters.append(f"[{idx}:v]scale={tile_w}:{tile_h}:force_original_aspect_ratio=increase,crop={tile_w}:{tile_h},setsar=1[t{idx}]")
                    r_inputs.append(f"[t{idx}]")
                    idx += 1
                for t in tb_list:
                    args += ["-ss", f"{t:.3f}", "-i", str(pb)]
                    filters.append(f"[{idx}:v]scale={tile_w}:{tile_h}:force_original_aspect_ratio=increase,crop={tile_w}:{tile_h},setsar=1[t{idx}]")
                    r_inputs.append(f"[t{idx}]")
                    idx += 1
                filters.append(f"{''.join(r_inputs)}hstack=inputs=6[r{r_i}]")
                row_labels.append(f"[r{r_i}]")
            if n_rows > 1:
                filters.append(f"{''.join(row_labels)}vstack=inputs={n_rows},scale=1280:720[out]")
            else:
                filters.append(f"{row_labels[0]}scale=1280:720[out]")
            args += ["-filter_complex", ";".join(filters), "-map", "[out]", "-frames:v", "1", str(dest_sheet)]
            done = media.ffmpeg_run(args, check=False, timeout=45, capture=True)
            if done.returncode == 0 and dest_sheet.is_file():
                sheet_path = str(dest_sheet)
        except (OSError, ValueError, subprocess.SubprocessError):
            sheet_path = ""

    report = {
        "skipped": checked == 0,
        "reason": "no_media_on_disk" if checked == 0 else "",
        "checked": checked,
        "flagged": flagged,
        "swapped": swapped,
        "sheet": sheet_path,
        "use_model": bool(use_model),
    }
    return out_plan, report


def audit_flow_momentum_v4(plan, shot_lib=None) -> dict:
    """Programmatic V4 flow-momentum quality gate checking static ratio & join modes."""
    _ = shot_lib
    items = list(plan or ())
    kinetic_regimes = {"RISER_ACCEL", "DROP_FLURRY", "HERO_RIDEOUT"}
    kinetic_shots = [it for it in items if str(it.get("regime") or "") in kinetic_regimes]
    static_kinetic = [
        it for it in kinetic_shots
        if float(it.get("kinetic_energy") if it.get("kinetic_energy") is not None else 0.5) < 0.22
    ]
    static_ratio = (len(static_kinetic) / float(len(kinetic_shots))) if kinetic_shots else 0.0
    mode_counts = {}
    tr_counts = {}
    for i, it in enumerate(items):
        if i == 0:
            continue
        m = str(it.get("flow_mode") or "unknown")
        mode_counts[m] = mode_counts.get(m, 0) + 1
        tr = str(it.get("transition") or "cut")
        tr_counts[tr] = tr_counts.get(tr, 0) + 1
    ok = static_ratio < 0.15
    return {
        "ok": ok,
        "kinetic_shots": len(kinetic_shots),
        "static_kinetic_shots": len(static_kinetic),
        "static_ratio": round(static_ratio, 4),
        "mode_counts": mode_counts,
        "transition_counts": tr_counts,
    }
