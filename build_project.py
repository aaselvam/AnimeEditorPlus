"""Build a versioned cut from a project folder: a song file plus a folder of clips.

python -B -S build_project.py project2 "Polaris (Instrumental).m4a" sword_clips --seconds 20 --low --name POLARIS_SWORDS

Song and clips are read from Documents/animeeditorplus_projects/_source/<project>/.
Finished cuts are written to Documents/animeeditorplus_projects/<project>/.
"""
import argparse
import json
import shutil
import subprocess
from array import array
from pathlib import Path

from src.editor import library, media
from src.editor.audio import RATE, analyze, suggest
from src.editor.director import direct
from src.editor.render import render

ROOT = Path.home() / "Documents" / "animeeditorplus_projects"


def next_cut(folder, stem):
    version = 1
    while (folder / f"{stem}_{version}.mp4").exists():
        version += 1
    return folder / f"{stem}_{version}.mp4"


def decode(tool, song, work):
    raw = work / "song-12k.f32"
    if not raw.is_file():
        subprocess.run([str(tool), "-nostdin", "-y", "-v", "error", "-i", str(song), "-ac", "1",
                        "-ar", str(RATE), "-f", "f32le", str(raw)], check=True, timeout=300)
    samples = array("f")
    samples.frombytes(raw.read_bytes())
    return samples


def section(tool, song, start, seconds, work):
    dest = work / "song.wav"
    subprocess.run([str(tool), "-nostdin", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", str(seconds),
                    "-i", str(song), "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(dest)],
                   check=True, timeout=300)
    return dest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project")
    parser.add_argument("song")
    parser.add_argument("clips")
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--start", type=float, help="Song start in seconds; defaults to the highlight.")
    parser.add_argument("--low", action="store_true", help="Allow clips under 720p.")
    parser.add_argument("--name", default="edit")
    args = parser.parse_args()
    tool = media.ffmpeg()
    if not tool:
        raise SystemExit("FFmpeg was not found.")
    project = ROOT / args.project
    source = ROOT / "_source" / args.project
    work = ROOT / "_work" / args.project
    work.mkdir(parents=True, exist_ok=True)
    song = source / args.song
    clip_dir = source / args.clips
    if not song.is_file() or not clip_dir.is_dir():
        raise SystemExit(f"Put the song and clip folder in {source}")
    clips, skipped = [], []
    for path in sorted(clip_dir.iterdir()):
        if path.suffix.lower() not in media.VIDEO:
            continue
        try:
            clips.append(library.admit(path, args.low, ROOT / "_library")[0])
        except ValueError as exc:
            skipped.append(f"{path.name}: {exc}")
    if not clips:
        raise SystemExit("No usable clips.\n" + "\n".join(skipped))
    samples = decode(tool, song, work)
    beats = analyze(samples)["beats"]
    length = len(samples) / RATE
    start = args.start if args.start is not None else suggest(beats, length, args.seconds)
    plan, report = direct(tool, clips, beats, args.seconds, start, work)
    music = section(tool, song, start, args.seconds, work)
    timeline, video, _ = render(work, clips, plan, music, args.seconds, f"{args.name} • {args.seconds}s")
    final = next_cut(project, args.name)
    shutil.copy2(video, final)
    notes = {
        "song": args.song, "start": start, "duration": args.seconds, "clips": len(clips),
        "skipped": skipped, "shots": len(plan), "director": report["source"], "error": report["error"],
        "arc": report.get("arc", []),
        "sequence": [{"at": item["start"], "clip": clips[item["excerpt"]["clip"] - 1].path.name[:60],
                      "transition": item["transition"], "effect": item["effect"]} for item in plan],
        "output": str(final), "xml": str(timeline),
    }
    (work / "edit-notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in notes.items() if k != "sequence"}, indent=2))
    for item in notes["sequence"]:
        print(f"{item['at']:6.2f}s  {item['transition']:<13} {item['effect']:<9} {item['clip']}")


if __name__ == "__main__":
    main()
