"""Watch the finished AMV, flag broken joins, and repair the plan."""
import json
from pathlib import Path

from .director import merge_runs, parse_plan, unused_ready, window
from .handles import entry_points
from .grok import api_key, judge_cut
from .watch import grab_jpeg, tile


def inspect_plan(plan, clip_count):
    issues = []
    seen = {}
    for i, shot in enumerate(plan):
        clip = shot["excerpt"]["clip"]
        seen[clip] = seen.get(clip, 0) + 1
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
    reused = [clip for clip, count in seen.items() if count > 1]
    if reused and len(seen) < clip_count:
        issues.append({
            "at": 0, "kind": "reuse",
            "detail": f"Clips {reused} repeat while unused clips remain.",
        })
    elif reused and clip_count >= max(4, len(plan) // 2):
        issues.append({
            "at": 0, "kind": "reuse",
            "detail": f"Clips {reused} repeat even though the library can cover the edit.",
        })
    return issues


def sample_times(plan, duration):
    times = [0.08]
    for shot in plan:
        times.append(max(0.04, shot["start"] + 0.04))
        mid = (shot["start"] + shot["end"]) / 2
        times.append(mid)
    times.append(max(0.04, duration - 0.08))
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


def replace_reuse(plan, tracks):
    used = {}
    repaired = []
    for shot in plan:
        clip = shot["excerpt"]["clip"]
        if used.get(clip, 0) and unused_ready(tracks, used):
            need = max(0.45, shot["end"] - shot["start"])
            pick = None
            for track in unused_ready(tracks, used):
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


def repair(plan, tracks, duration):
    plan = merge_runs(plan, tracks)
    plan = replace_reuse(plan, tracks)
    plan = merge_runs(plan, tracks)
    for i, shot in enumerate(plan):
        if i and plan[i - 1]["excerpt"]["clip"] == shot["excerpt"]["clip"]:
            shot["transition"] = "cut"
        if i == 0:
            shot["transition"] = "cut"
    if plan:
        plan[-1]["end"] = duration
    return plan


def review(ffmpeg, video, plan, clips, tracks, duration, work):
    issues = inspect_plan(plan, len(clips))
    verdict = {"ok": not issues, "issues": issues, "repair": bool(issues),
               "source": "local", "raw": ""}
    if ffmpeg and Path(video).is_file() and api_key():
        try:
            images = contact_sheet(ffmpeg, video, sample_times(plan, duration), Path(work) / "judge")
            raw, usage = judge_cut(images, slim_plan(plan), issues)
            parsed = parse_plan(raw)
            verdict.update(ok=bool(parsed.get("ok")) and not issues,
                           issues=issues + list(parsed.get("issues") or []),
                           repair=bool(issues) or bool(parsed.get("repair")),
                           source=usage.get("model", "grok"), raw=raw[:2000])
        except (ValueError, OSError, TypeError, json.JSONDecodeError):
            pass
    Path(work).mkdir(parents=True, exist_ok=True)
    (Path(work) / "judge.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    if verdict["repair"]:
        verdict["plan"] = repair(plan, tracks, duration)
    else:
        verdict["plan"] = plan
    return verdict
