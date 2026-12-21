"""Cut on the song, ride continuous action, and join shots that share motion and framing."""
import json
from pathlib import Path

from .edit import FPS, cut_points
from .eye import cosine, describe, grab, join_score, motion, still
from .grok import brief
from .library import lookup
from .looks import LIMITS


def sample_clip(ffmpeg, clip, index, probe):
    seconds = clip.frames / clip.fps
    samples = []
    t = 0.08
    prev = None
    while t < seconds - 0.05:
        raw = grab(ffmpeg, clip.path, t, probe)
        info = describe(raw)
        move = motion(prev, raw) if prev else {"dx": 0, "dy": 0, "mag": 0, "sad": 0}
        samples.append({"t": round(t, 2), "look": info, "move": move, "raw": raw})
        prev = raw
        t += 0.35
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
    return {
        "clip": track["clip"],
        "start": round(start, 2),
        "dur": round(dur, 2),
        "head": head["look"],
        "tail": tail["look"],
        "enter": motion(head["raw"], enter_b["raw"]),
        "exit": motion(exit_a["raw"], tail["raw"]),
        "energy": (head["move"]["mag"] + tail["move"]["mag"]) / 2,
    }


def catalog(ffmpeg, clips, probe):
    return [sample_clip(ffmpeg, clip, index, probe) for index, clip in enumerate(clips, 1)]


def clip_cards(tracks):
    cards = []
    for track in tracks:
        mid = track["samples"][len(track["samples"]) // 2]
        cached = lookup(track["path"]) or {}
        enter = track["samples"][min(1, len(track["samples"]) - 1)]["move"]
        exit_move = track["samples"][-1]["move"]
        cards.append({
            "clip": track["clip"],
            "name": track["path"].stem[:60],
            "seconds": round(track["seconds"], 2),
            "shot": cached.get("shot", ""),
            "angle": cached.get("angle", ""),
            "side": cached.get("side", ""),
            "enter": cached.get("enter", ""),
            "exit": cached.get("exit", ""),
            "camera": cached.get("camera", ""),
            "impact": bool(cached.get("impact")),
            "dx": cached.get("dx", mid["move"]["dx"]),
            "dy": cached.get("dy", mid["move"]["dy"]),
            "motion": cached.get("motion", round(mid["move"]["mag"], 1)),
            "enter_dx": enter["dx"], "exit_dx": exit_move["dx"],
            "description": cached.get("description", ""),
        })
    return cards


def best_pairs(tracks, limit=12):
    pairs = []
    for left in tracks:
        outgoing = window(left, max(0, left["seconds"] - 0.7), min(0.7, left["seconds"]))
        ranked = []
        for right in tracks:
            if right["clip"] == left["clip"]:
                continue
            incoming = window(right, 0.0, min(0.7, right["seconds"]))
            ranked.append((join_score(outgoing, incoming), right["clip"]))
        if ranked:
            score, clip = min(ranked)
            pairs.append({"from": left["clip"], "to": clip, "score": round(score, 1)})
    pairs.sort(key=lambda item: item["score"])
    return pairs[:limit]


def phrase_marks(beats, start, duration):
    local = [(t - start, energy, accent) for t, energy, accent in beats if start <= t < start + duration]
    marks = []
    for i, (t, energy, accent) in enumerate(local):
        bar = i % 4 == 0
        loop = i % 8 == 0
        marks.append({"t": t, "energy": energy, "accent": accent, "bar": bar, "loop": loop})
    return marks


def candidates(tracks, used, need):
    found = []
    want = min(need, 1.6)
    for track in tracks:
        start = used.get(track["clip"], 0.0)
        remain = track["seconds"] - start
        if remain < 0.4:
            continue
        dur = min(need, remain)
        if dur < 0.4:
            continue
        found.append(window(track, start, dur))
        # Also consider a later entry point if the head does not match.
        if remain > want + 0.5:
            found.append(window(track, min(start + 0.4, track["seconds"] - dur), dur))
    return found


def choose(prev, tracks, used, need, prefer=None, upcoming=None):
    options = candidates(tracks, used, need)
    if not options:
        return None
    recent = getattr(choose, "recent", [])
    def score(item):
        flow = join_score(prev, item) if prev else -item["head"]["contrast"]
        if prev:
            flow += 14 * (1 - cosine(prev["exit"], item["enter"]))
        used_penalty = 14 if used.get(item["clip"], 0.0) > 0 else 0
        repeat = 22 if item["clip"] in recent[-3:] else 0
        if prefer and item["clip"] == prefer:
            order = -38
        elif upcoming and item["clip"] in upcoming:
            order = -14
        else:
            order = 12
        same = 10 if prev and item["clip"] == prev["clip"] else 0
        black = 45 if item["head"]["y"] < 22 or item["tail"]["y"] < 22 else 0
        return flow + used_penalty + repeat + order + same + black
    return min(options, key=score)


def ride(track, start, limit):
    samples = [item for item in track["samples"] if start <= item["t"] <= start + limit]
    if len(samples) < 2:
        return min(limit, track["seconds"] - start)
    moving = [item["move"]["mag"] for item in samples]
    hold = 0.35
    for mag in moving[1:]:
        if mag < 4.5 and hold > 0.8:
            break
        hold += 0.35
        if hold >= limit:
            break
    return min(limit, max(0.45, hold), track["seconds"] - start)


def plan_shots(tracks, beats, duration, start, prefer=None):
    points = cut_points(beats, start, duration)
    marks = phrase_marks(beats, start, duration)
    used = {}
    shots = []
    prev = None
    prefer_list = list(prefer or [])
    prefer_idx = 0
    for (frame, energy, punch), (end, _, _) in zip(points, points[1:]):
        when = frame / FPS
        need = (end - frame) / FPS
        mark = min(marks, key=lambda item: abs(item["t"] - when)) if marks else {"accent": 0, "bar": False, "loop": False}
        key_moment = punch or mark["accent"] >= 0.72 or mark["loop"]
        if prev and not key_moment:
            track = tracks[prev["clip"] - 1]
            remain = track["seconds"] - (prev["start"] + prev["dur"])
            extra = ride(track, prev["start"] + prev["dur"], min(need, remain)) if remain >= 0.3 else 0
            if extra >= 0.3 and prev["exit"]["mag"] >= 5:
                grow = min(extra, need)
                prev = dict(prev, dur=round(prev["dur"] + grow, 2),
                            **{k: window(track, prev["start"], prev["dur"] + grow)[k]
                               for k in ("tail", "exit", "energy")})
                shots[-1]["excerpt"] = prev
                shots[-1]["end"] = round(shots[-1]["start"] + prev["dur"], 2)
                used[prev["clip"]] = prev["start"] + prev["dur"]
                need = max(0.0, need - grow)
                if need < 0.35:
                    continue
        next_prefer = prefer_list[prefer_idx] if prefer_idx < len(prefer_list) else None
        upcoming = prefer_list[prefer_idx + 1:prefer_idx + 3] if prefer_idx < len(prefer_list) else None
        pick = choose(prev, tracks, used, max(0.45, need), next_prefer, upcoming)
        if not pick:
            used = {clip: 0.0 for clip in used}
            pick = choose(prev, tracks, used, max(0.45, need), next_prefer, upcoming)
        if not pick:
            break
        if next_prefer and pick["clip"] == next_prefer:
            prefer_idx += 1
        elif upcoming and pick["clip"] in upcoming:
            prefer_idx += upcoming.index(pick["clip"]) + 2
        transition = "cut" if not shots else ("match" if prev and join_score(prev, pick) < 28 else "cut")
        if mark["loop"] and shots:
            transition = "dissolve" if energy < 0.9 else "cut"
        effect = "none"
        if punch:
            effect = "punch_in" if len(shots) % 2 == 0 else "push"
        shots.append({
            "excerpt": pick,
            "start": round(when, 2),
            "end": round(when + min(need, pick["dur"]), 2),
            "transition": transition,
            "effect": effect,
        })
        used[pick["clip"]] = pick["start"] + pick["dur"]
        choose.recent = (getattr(choose, "recent", []) + [pick["clip"]])[-3:]
        prev = pick
    if not shots:
        raise ValueError("Could not place any shots.")
    # Close the timeline on the last usable shot.
    shots[-1]["end"] = duration
    cursor = 0.0
    clean = []
    for shot in shots:
        if shot["start"] > cursor + 0.05:
            shot = dict(shot, start=round(cursor, 2))
        shot = dict(shot, end=round(min(duration, max(shot["end"], shot["start"] + 0.4)), 2))
        if shot["end"] <= shot["start"]:
            continue
        clean.append(shot)
        cursor = shot["end"]
    if clean:
        clean[-1]["end"] = duration
        clean[0]["transition"] = "cut"
    time = 0.0
    timed = []
    for shot in clean:
        dur = max(0.4, shot["end"] - shot["start"])
        if time >= duration - 0.05:
            break
        end = duration if time + dur >= duration - 0.05 else round(time + dur, 2)
        excerpt = dict(shot["excerpt"], dur=round(min(shot["excerpt"]["dur"], end - time), 2))
        timed.append(dict(shot, excerpt=excerpt, start=round(time, 2), end=end))
        time = end
    if timed:
        timed[-1]["end"] = duration
        timed[0]["transition"] = "cut"
    merged = []
    for shot in timed:
        if merged and shot["excerpt"]["clip"] == merged[-1]["excerpt"]["clip"]:
            prev = merged[-1]
            start = prev["excerpt"]["start"]
            dur = shot["excerpt"]["start"] + shot["excerpt"]["dur"] - start
            track = tracks[prev["excerpt"]["clip"] - 1]
            excerpt = window(track, start, max(0.4, dur))
            merged[-1] = dict(prev, excerpt=excerpt, end=shot["end"])
        else:
            merged.append(shot)
    if merged:
        merged[-1]["end"] = duration
        merged[0]["transition"] = "cut"
        if len(merged) > 1 and merged[-1]["end"] - merged[-1]["start"] < 0.8:
            merged[-2]["end"] = duration
            merged.pop()
        for i, shot in enumerate(merged[:-1]):
            if shot["end"] - shot["start"] >= 1.15 or shot["excerpt"]["exit"]["mag"] < 5:
                continue
            track = tracks[shot["excerpt"]["clip"] - 1]
            remain = track["seconds"] - (shot["excerpt"]["start"] + shot["excerpt"]["dur"])
            grow = min(0.9, remain, merged[i + 1]["end"] - merged[i + 1]["start"] - 0.5)
            if grow < 0.3:
                continue
            shot["excerpt"] = window(track, shot["excerpt"]["start"], shot["excerpt"]["dur"] + grow)
            shot["end"] = round(shot["end"] + grow, 2)
            merged[i + 1]["start"] = shot["end"]
    return merged


def repair_plan(plan, tracks, duration):
    used = {}
    for shot in plan:
        used[shot["excerpt"]["clip"]] = shot["excerpt"]["start"] + shot["excerpt"]["dur"]
    for i in range(len(plan) - 1):
        left, right = plan[i]["excerpt"], plan[i + 1]["excerpt"]
        if join_score(left, right) < 42:
            continue
        need = max(0.45, plan[i + 1]["end"] - plan[i + 1]["start"])
        blocked = {track["clip"]: 0.0 for track in tracks}
        blocked[left["clip"]] = left["start"] + left["dur"]
        alt = choose(left, tracks, blocked, need)
        if alt and join_score(left, alt) + 6 < join_score(left, right):
            plan[i + 1]["excerpt"] = alt
            plan[i + 1]["transition"] = "match" if join_score(left, alt) < 28 else "cut"
            used[alt["clip"]] = alt["start"] + alt["dur"]
    if plan:
        plan[-1]["end"] = duration
    if len(plan) > 1 and plan[-1]["end"] - plan[-1]["start"] < 0.8:
        plan[-2]["end"] = duration
        plan.pop()
    return plan


def allowance(name, duration):
    return max(1, round(LIMITS.get(name, 1) * duration / 30))


FLOW_SWOOSH = {
    "left-to-right": "swoosh_right",
    "right-to-left": "swoosh_left",
    "upward": "swoosh_up",
    "downward": "swoosh_down",
}


def dress(plan, beats, start, duration, flow=None):
    """Swoosh with the action, flash the hardest hits, dissolve between phrases. Most joins stay cuts."""
    marks = phrase_marks(beats, start, duration)
    counts, last = {}, -3
    for i in range(1, len(plan)):
        shot = plan[i]
        if shot["transition"] == "match" or i - last < 2 or not marks:
            continue
        left, right = plan[i - 1]["excerpt"], shot["excerpt"]
        mark = min(marks, key=lambda item: abs(item["t"] - shot["start"]))
        if abs(mark["t"] - shot["start"]) > 0.15:
            mark = dict(mark, accent=0, loop=False)
        dx = left["exit"]["dx"] + right["enter"]["dx"]
        dy = left["exit"]["dy"] + right["enter"]["dy"]
        speed = left["exit"]["mag"] + right["enter"]["mag"]
        carry = next((step.get("continue") for step in (flow or [])
                      if int(step.get("from", 0)) == left["clip"]
                      and int(step.get("to", 0)) == right["clip"]), "")
        choice = "cut"
        if carry == "impact" or (mark["accent"] >= 0.9 and speed >= 10):
            choice = "flash"
        elif carry in FLOW_SWOOSH and speed >= 8:
            choice = FLOW_SWOOSH[carry]
        elif speed >= 12 and max(abs(dx), abs(dy)) >= 2:
            if abs(dx) >= abs(dy):
                choice = "swoosh_left" if dx < 0 else "swoosh_right"
            else:
                choice = "swoosh_up" if dy < 0 else "swoosh_down"
        elif mark["loop"]:
            choice = "dissolve" if mark["energy"] < 0.6 * max(m["energy"] for m in marks) else "blur_dissolve"
        if choice == "cut" or counts.get(choice, 0) >= allowance(choice, duration):
            continue
        shot["transition"] = choice
        counts[choice] = counts.get(choice, 0) + 1
        last = i
    return plan


def review_joins(ffmpeg, clips, plan, work):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    notes = []
    for i, shot in enumerate(plan[:-1]):
        left = shot["excerpt"]
        right = plan[i + 1]["excerpt"]
        score = join_score(left, right)
        tail = work / f"join-{i:02d}-out.jpg"
        head = work / f"join-{i:02d}-in.jpg"
        still(ffmpeg, clips[left["clip"] - 1].path, left["start"] + left["dur"] - 0.06, tail)
        still(ffmpeg, clips[right["clip"] - 1].path, right["start"] + 0.04, head)
        notes.append({
            "at": shot["end"],
            "from": left["clip"],
            "to": right["clip"],
            "score": round(score, 1),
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


def direct(ffmpeg, clips, beats, duration=60, start=0, work=None):
    work = Path(work or Path(clips[0].path).parent / "_work")
    probe = work / "_probe.rgb"
    tracks = catalog(ffmpeg, clips, probe)
    pairs = best_pairs(tracks)
    raw, usage = "", {}
    prefer = None
    arc = []
    try:
        raw, usage = brief(clip_cards(tracks), pairs, beats, duration, start)
        parsed = parse_plan(raw)
        arc = parsed.get("arc") or []
        order = [int(n) for n in parsed.get("order", [])]
        if not order and arc:
            order = [int(n) for step in arc for n in step.get("clips", [])]
        known = {track["clip"] for track in tracks}
        prefer = [n for n in order if n in known]
        flow = parsed.get("flow") or []
        source = usage.get("model", "grok")
        error = ""
    except Exception as exc:
        source = "fallback"
        error = str(exc)
        flow = []
    plan = dress(plan_shots(tracks, beats, duration, start, prefer), beats,
                 duration=duration, start=start, flow=flow)
    joins = review_joins(ffmpeg, clips, plan, work / "joins")
    return plan, {"source": source, "error": error, "raw": raw[:4000], "usage": usage,
                  "excerpts": sum(len(track["samples"]) for track in tracks),
                  "pairs": pairs[:8], "joins": joins, "arc": arc, "flow": flow}
