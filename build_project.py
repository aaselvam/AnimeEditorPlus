"""Build a versioned cut from a song and a footage folder.

python -B -S build_project.py "Polaris (Instrumental).m4a" swords --seconds 20 --low --name POLARIS_SWORDS

The song is read from Documents/animeeditorplus_projects/audio/.
Clips are read from footage/<name>/. Clips that already have a description and
embeddings are reused. Finished cuts are written to edits/.
"""
import argparse
import json
import shutil
from array import array
from pathlib import Path

from src.editor import finishing, interpolate, library, limits, media, paths
from src.editor.audio import RATE, analyze, suggest
from src.editor.director import direct, release_track_samples
from src.editor.judge import review
from src.editor.embed import read_sidecar_tags
from src.editor.looks import STYLE_LOOK, STYLES
from src.editor.render import render


def next_cut(folder, stem):
    version = 1
    while (folder / f"{stem}_{version}.mp4").exists():
        version += 1
    return folder / f"{stem}_{version}.mp4"


def resolve_song(name):
    path = Path(name)
    if path.is_file():
        return path
    found = paths.AUDIO / name
    if found.is_file():
        return found
    raise SystemExit(f"Put the song in {paths.AUDIO}")


def resolve_clips(name):
    path = Path(name)
    if path.is_dir():
        return path
    found = paths.FOOTAGE / name
    if found.is_dir():
        return found
    raise SystemExit(f"Put the clip folder in {paths.FOOTAGE}")


def song_stamp(song):
    info = song.stat()
    return {"name": song.name, "size": info.st_size, "mtime": round(info.st_mtime, 3)}


def decode(tool, song, work):
    raw = work / "song-12k.f32"
    stamp_path = work / "song-stamp.json"
    mark = song_stamp(song)
    current = {}
    if stamp_path.is_file():
        try:
            current = json.loads(stamp_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            current = {}
    if not raw.is_file() or current != mark:
        media.ffmpeg_run([str(tool), "-nostdin", "-y", "-v", "error", "-i", str(song), "-ac", "1",
                          "-ar", str(RATE), "-f", "f32le", str(raw)], check=True, timeout=300)
        stamp_path.write_text(json.dumps(mark), encoding="utf-8")
    samples = array("f")
    samples.frombytes(raw.read_bytes())
    return samples


def section(tool, song, start, seconds, work):
    dest = work / "song.wav"
    media.ffmpeg_run([str(tool), "-nostdin", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", str(seconds),
                      "-i", str(song), "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(dest)],
                     check=True, timeout=300)
    return dest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("song")
    parser.add_argument("clips")
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--start", type=float, help="Song start in seconds; defaults to the highlight.")
    parser.add_argument("--low", action="store_true", help="Allow new clips under 720p.")
    parser.add_argument("--style", default="flow", choices=STYLES,
                        help="flow, ink, leak, zoom, whip, or mix.")
    parser.add_argument("--look", default="auto", choices=("auto", *finishing.ADJUSTMENT_LOOKS),
                        help="Adjustment look grade (default: auto from mood/style).")
    parser.add_argument("--framing", default="auto", choices=("auto", "full", "cinema_235", "dynamic"),
                        help="Letterbox framing mode (default: auto).")
    parser.add_argument("--fx-intensity", default="balanced", choices=("subtle", "balanced", "bold"),
                        help="Finishing FX intensity (default: balanced).")
    parser.add_argument("--note", default="", help="The cut to make. Flow follows this, it does not replace it.")
    parser.add_argument("--name", default="edit")
    parser.add_argument("--no-director", action="store_true",
                        help="Skip the model and keep the ranked sequence.")
    parser.add_argument("--review-joins", action="store_true",
                        help="Write full-resolution outgoing/incoming join stills to work/<name>/joins/.")
    parser.add_argument("--interp", default="off", choices=interpolate.INTERP_MODES,
                        help="Flowframes RIFE slow-mo interpolation: off, auto, or on (default: off).")
    parser.add_argument("--interp-model", default="auto",
                        help="Flowframes RIFE-NCNN model name (default: auto -> rife-v3.1).")
    parser.add_argument("--interp-device", default="auto", choices=interpolate.INTERP_DEVICES,
                        help="Flowframes device: auto (Vulkan GPU -> CPU), gpu, or cpu.")
    parser.add_argument("--interp-max-factor", type=int, default=2, choices=(2, 4),
                        help="Maximum interpolation multiplier: 2 (48fps, default) or 4 (96fps, short clips only).")
    parser.add_argument("--hwaccel", default="auto", choices=("auto", "nvenc", "cpu"),
                        help="Video encoder hardware acceleration: auto, nvenc, or cpu (default: auto).")
    parser.add_argument("--sfx", default="auto", choices=("auto", "subtle", "bold", "off"),
                        help="SFX mix density: auto, subtle, bold, or off (default: auto).")
    args = parser.parse_args()
    tool = media.ffmpeg()
    if not tool:
        raise SystemExit("FFmpeg was not found.")
    hwaccel = ("nvenc" if limits.probe_nvenc(tool) else "cpu") if args.hwaccel == "auto" else args.hwaccel
    try:
        limits.arm(hwaccel=hwaccel)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(limits.banner(), flush=True)
    song = resolve_song(args.song)
    clip_dir = resolve_clips(args.clips)
    paths.EDITS.mkdir(parents=True, exist_ok=True)
    work = paths.WORK / args.name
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
            clips.append(library.take(path, args.low, paths.LIBRARY)[0])
            seen.add(mark)
        except ValueError as exc:
            skipped.append(f"{path.name}: {exc}")
    if not clips:
        raise SystemExit("No usable clips.\n" + "\n".join(skipped))
    samples = decode(tool, song, work)
    heard = analyze(samples)
    beats = heard["beats"]
    length = len(samples) / RATE
    start = args.start if args.start is not None else suggest(beats, length, args.seconds)
    interp_enabled = args.interp == "on" or (args.interp == "auto" and interpolate.is_available())
    plan, report = direct(tool, clips, beats, args.seconds, start, work,
                          heard.get("kicks"), heard.get("downbeats"), heard.get("bpm"),
                          style=args.style, note=args.note, use_model=not args.no_director,
                          save_joins=args.review_joins, drops=heard.get("drops"),
                          snares=heard.get("snares"), risers=heard.get("risers"),
                          sub_beats=heard.get("sub_beats"), look=args.look,
                          framing=args.framing, fx_intensity=args.fx_intensity,
                          interp_enabled=interp_enabled)
    resolved_look = report.get("adjustment_look") or finishing.resolve_look(
        args.look, style=args.style, brief=report.get("brief"), treatment=report.get("treatment"))
    resolved_framing = report.get("framing") or args.framing
    music = section(tool, song, start, args.seconds, work)
    interp_report = {}
    try:
        timeline, video, _ = render(work, clips, plan, music, args.seconds,
                                    f"{args.name} • {args.seconds}s", resolved_look,
                                    framing=resolved_framing, phrases=report.get("phrases"),
                                    drops=heard.get("drops"), climax=report.get("climax"),
                                    fx_intensity=args.fx_intensity, tracks=report.get("tracks"),
                                    start=start, interp_mode=args.interp,
                                    interp_model=args.interp_model, interp_device=args.interp_device,
                                    interp_max_factor=args.interp_max_factor,
                                    interp_cache_dir=paths.INTERP_CACHE,
                                    interp_report=interp_report,
                                    sfx_mode=args.sfx, risers=heard.get("risers"))
        review(tool, video, plan, clips, report.get("tracks") or [], args.seconds, work,
               brief=report.get("brief"), phrases=report.get("phrases"),
               treatment=report.get("treatment"), climax=report.get("climax"))
    finally:
        release_track_samples(report.get("tracks"))
    final = next_cut(paths.EDITS, args.name)
    shutil.copy2(video, final)
    sequence = []
    for item in plan:
        entry = {"at": item["start"], "in": item["excerpt"]["start"],
                 "clip": clips[item["excerpt"]["clip"] - 1].path.name[:60],
                 "transition": item["transition"], "effect": item["effect"],
                 "speed": (item.get("speed") or {}).get("preset", "normal")}
        if item.get("composite") is not None:
            entry["composite"] = item["composite"]
        if item.get("apex_error_ms") is not None:
            entry["apex_error_ms"] = item["apex_error_ms"]
        if item.get("interp") is not None:
            entry["interp"] = item["interp"]
        sequence.append(entry)
    notes = {
        "song": song.name, "start": start, "duration": args.seconds, "clips": len(clips),
        "style": args.style, "look": resolved_look, "adjustment_look": resolved_look,
        "framing": resolved_framing, "fx_intensity": args.fx_intensity,
        "sfx": args.sfx,
        "interp": interp_report,
        "note": args.note,
        "climax": report.get("climax"),
        "brief": report.get("brief"),
        "set_pieces": report.get("set_pieces") or [],
        "aesthetic_scorecard": report.get("aesthetic_scorecard"),
        "embeddings": report.get("embeddings", 0),
        "skipped": skipped, "shots": len(plan), "director": report["source"], "error": report["error"],
        "arc": report.get("arc", []),
        "sequence": sequence,
        "output": str(final), "xml": str(timeline),
    }
    (work / "edit-notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in notes.items() if k != "sequence"}, indent=2))
    for item in notes["sequence"]:
        extras = []
        if "composite" in item:
            comp = item["composite"]
            label = (comp.get("kind") or comp.get("type") or comp.get("name") or "composite") if isinstance(comp, dict) else str(comp)
            extras.append(f"comp={label}")
        if "apex_error_ms" in item:
            err = item["apex_error_ms"]
            extras.append(f"apex={err:+.1f}ms" if isinstance(err, (int, float)) else f"apex={err}ms")
        if isinstance(item.get("interp"), dict) and item["interp"].get("fps"):
            extras.append(f"interp={round(float(item['interp']['fps']))}fps")
        suffix = ("  " + " ".join(extras)) if extras else ""
        print(f"{item['at']:6.2f}s  in {item['in']:5.2f}  {item['transition']:<14} {item['effect']:<12} {item['speed']:<13} {item['clip']}{suffix}")


if __name__ == "__main__":
    main()
