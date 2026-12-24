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


def summarize_preview(cuts, report=None, final=None, cuts_path=None, start_at=START,
                      use_clip=True, skipped=None):
    """Build the structured JSON summary for a preview_flow run."""
    report = report or {}
    cuts_list = cuts.get("cuts") or []
    tx_counts = {"hflip": 0, "reframe": 0, "reverse": 0, "bounce_tail": 0, "vflip": 0}
    planned_transitions = {}
    for item in cuts_list:
        tx = item.get("transform")
        if isinstance(tx, dict):
            if tx.get("hflip"):
                tx_counts["hflip"] += 1
            if tx.get("reframe") or (tx.get("reframe_scale") is not None and float(tx.get("reframe_scale") or 1.0) > 1.0 + 1e-4):
                tx_counts["reframe"] += 1
            if tx.get("reverse"):
                tx_counts["reverse"] += 1
            if tx.get("bounce_tail") or (tx.get("bounce_tail_s") is not None and float(tx.get("bounce_tail_s") or 0.0) > 0.0):
                tx_counts["bounce_tail"] += 1
            if tx.get("vflip"):
                tx_counts["vflip"] += 1
        pt = str(item.get("planned_transition") or "").strip()
        if pt:
            planned_transitions[pt] = planned_transitions.get(pt, 0) + 1

    scorecard = cuts.get("aesthetic_scorecard") or report.get("aesthetic_scorecard") or {}
    after_sc = scorecard.get("after") or scorecard.get("before") or {}
    metrics = after_sc.get("metrics") or {}
    return {
        "output": str(final) if final is not None else "",
        "cuts": str(cuts_path) if cuts_path is not None else "",
        "planner": report.get("planner") or cuts.get("planner"),
        "director": report.get("source") or cuts.get("director"),
        "shots": len(cuts_list),
        "start": start_at,
        "clip": use_clip,
        "aesthetic_total": after_sc.get("total"),
        "link_match_ratio": metrics.get("link_match_ratio"),
        "match_cut_ratio": metrics.get("match_cut_ratio"),
        "mean_flow_cost": metrics.get("mean_flow_cost"),
        "transform_lift": metrics.get("transform_lift"),
        "jitter_face_ratio": metrics.get("jitter_face_ratio"),
        "transform_counts": tx_counts,
        "planned_transitions": planned_transitions,
        "skipped": list(skipped or []),
        "joins": [
            {
                "at": item.get("at"),
                "until": item.get("until"),
                "clip": item.get("clip"),
                "in": item.get("in"),
                "out": item.get("out"),
                "phase": item.get("phase"),
                "action_type": item.get("action_type"),
                "in_place_jitter": item.get("in_place_jitter"),
                "preset": item.get("preset"),
                "transition": item.get("transition"),
                "planned_transition": item.get("planned_transition"),
                "transition_anchor_xy": item.get("transition_anchor_xy"),
                "transform": item.get("transform"),
                "transform_lift": item.get("transform_lift"),
                "match_cut_score": item.get("match_cut_score"),
                "flow": item.get("flow"),
                "beat": item.get("beat"),
                "reason": item.get("reason"),
            }
            for item in cuts_list
        ],
    }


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
    summary = summarize_preview(
        cuts, report=report, final=final, cuts_path=work / "cuts.json",
        start_at=start_at, use_clip=use_clip, skipped=skipped,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
