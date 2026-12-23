"""Fixed 15-second Polaris / yutapon_cubes flow preview.

The start time is frozen so highlight detection cannot move the start.

    python -B -S preview_flow.py after
    python -B -S preview_flow.py scale
    python -B -S preview_flow.py noclip
    python -B -S preview_flow.py scaleb
"""
import json
import sys

from build_project import next_cut, resolve_clips, resolve_song, section
from src.editor import library, limits, media, paths
from src.editor.audio import analyze
from src.editor.director import direct, release_track_samples
from src.editor.embed import read_sidecar_tags
from src.editor.looks import STYLE_LOOK
from src.editor.render import render
import shutil

SONG = "Polaris (Instrumental).m4a"
POOL = "yutapon_cubes"
SECONDS = 15
# Measured once from the song. Do not replace this with audio.suggest at run time.
START = 28.22


def load_song(tool, song, work):
    from build_project import decode
    return decode(tool, song, work)


def main():
    which = (sys.argv[1] if len(sys.argv) > 1 else "after").lower()
    plans = {
        "after": ("FLOW_AFTER", START, True),
        "scale": ("FLOW_SCALE", START, True),
        "noclip": ("FLOW_NOCLIP", START, False),
        "scaleb": ("FLOW_SCALE_B", 72.0, True),
        "action": ("FLOW_ACTION", START, False),
        "actionb": ("FLOW_ACTION_B", 72.0, False),
        "actionc": ("FLOW_ACTION_C", 120.0, False),
    }
    if which not in plans:
        raise SystemExit("Use after, scale, noclip, scaleb, action, actionb, or actionc.")
    try:
        limits.arm()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(limits.banner(), flush=True)
    name, start_at, use_clip = plans[which]
    from src.editor import flow
    flow.USE_CLIP = use_clip
    tool = media.ffmpeg()
    if not tool:
        raise SystemExit("FFmpeg was not found.")
    song = resolve_song(SONG)
    clip_dir = resolve_clips(POOL)
    paths.EDITS.mkdir(parents=True, exist_ok=True)
    work = paths.WORK / name
    work.mkdir(parents=True, exist_ok=True)
    clips, skipped, seen = [], [], set()
    for path in sorted(clip_dir.iterdir()):
        if path.suffix.lower() not in media.VIDEO:
            continue
        if library.unfinished(read_sidecar_tags(path)):
            skipped.append(f"{path.name}: unfinished production material")
            continue
        mark = library.fingerprint(path)
        if mark in seen:
            skipped.append(f"{path.name}: same footage already in the pool")
            continue
        try:
            clips.append(library.take(path, True, paths.LIBRARY)[0])
            seen.add(mark)
        except ValueError as exc:
            skipped.append(f"{path.name}: {exc}")
    if not clips:
        raise SystemExit("No usable clips.\n" + "\n".join(skipped))
    samples = load_song(tool, song, work)
    heard = analyze(samples)
    music = section(tool, song, start_at, SECONDS, work)
    plan, report = direct(
        tool, clips, heard["beats"], SECONDS, start_at, work,
        heard.get("kicks"), heard.get("downbeats"), heard.get("bpm"),
        style="flow", note="", use_model=False, drops=heard.get("drops"),
        snares=heard.get("snares"), risers=heard.get("risers"),
        sub_beats=heard.get("sub_beats"),
    )
    look = report.get("adjustment_look") or STYLE_LOOK["flow"]
    try:
        _timeline, video, _shots = render(
            work, clips, plan, music, SECONDS, f"{name} • {SECONDS}s", look,
            framing=report.get("framing") or "full", phrases=report.get("phrases"),
            drops=heard.get("drops"), climax=report.get("climax"),
            tracks=report.get("tracks"), start=start_at,
        )
    finally:
        release_track_samples(report.get("tracks"))
    final = next_cut(paths.EDITS, name)
    shutil.copy2(video, final)
    cuts = json.loads((work / "cuts.json").read_text(encoding="utf-8"))
    print(json.dumps({
        "output": str(final),
        "cuts": str(work / "cuts.json"),
        "planner": report.get("planner"),
        "director": report.get("source"),
        "shots": len(plan),
        "start": start_at,
        "clip": use_clip,
        "skipped": skipped,
        "joins": [
            {"at": item.get("at"), "clip": item.get("clip"), "phase": item.get("phase"),
             "preset": item.get("preset"), "flow": item.get("flow"), "beat": item.get("beat"),
             "reason": item.get("reason")}
            for item in cuts.get("cuts") or []
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
