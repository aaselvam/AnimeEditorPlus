"""Build the local AKIRA / FLCL project edit from downloaded clips."""
import json
import shutil
import wave
from array import array
from pathlib import Path

from src.editor.audio import RATE, analyze
from src.editor.director import direct
from src.editor.media import ffmpeg, inspect_mp4
from src.editor.render import render

ROOT = Path.home() / "Documents" / "animeeditorplus_projects"
PROJECT = ROOT / "project1"
SOURCE = ROOT / "_source" / "project1"
WORK = ROOT / "_work" / "project1"
START, DURATION = 15.0, 60


def next_cut():
    version = 1
    while (PROJECT / f"AKIRA_FLCL_{version}.mp4").exists():
        version += 1
    return PROJECT / f"AKIRA_FLCL_{version}.mp4"


def source_root():
    if (SOURCE / "flcl_clips").is_dir():
        return SOURCE
    return PROJECT


def load_clips():
    clips = [inspect_mp4(path) for path in sorted((source_root() / "flcl_clips").glob("*.mp4"))]
    if len(clips) != 15:
        raise SystemExit(f"Expected 15 clips, found {len(clips)}.")
    return clips


def song_beats():
    raw = WORK / "akira-12k.f32"
    if not raw.is_file():
        raw = PROJECT / "edit" / "akira-12k.f32"
    samples = array("f")
    samples.frombytes(raw.read_bytes())
    return analyze(samples)["beats"], len(samples) / RATE


def write_audio():
    src = WORK / "akira-48k.wav"
    if not src.is_file():
        src = PROJECT / "edit" / "akira-48k.wav"
    dest = WORK / "song.wav"
    with wave.open(str(src)) as incoming, wave.open(str(dest), "wb") as outgoing:
        rate = incoming.getframerate()
        incoming.setpos(round(START * rate))
        outgoing.setparams(incoming.getparams())
        outgoing.writeframes(incoming.readframes(DURATION * rate))
    return dest


def main():
    tool = ffmpeg()
    if not tool:
        raise SystemExit("FFmpeg was not found.")
    PROJECT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    clips = load_clips()
    beats, length = song_beats()
    if START + DURATION > length:
        raise SystemExit("Song is shorter than the chosen section.")
    plan, report = direct(tool, clips, beats, DURATION, START, WORK)
    music = write_audio()
    timeline, video, _ = render(WORK, clips, plan, music, DURATION, "AKIRA / FLCL flow cut")
    final = next_cut()
    shutil.copy2(video, final)
    notes = {
        "song": "AKIRA.m4a", "start": START, "duration": DURATION,
        "shots": len(plan), "director": report["source"], "error": report["error"],
        "effects": sorted({item["effect"] for item in plan}),
        "transitions": sorted({item["transition"] for item in plan}),
        "output": str(final), "xml": str(timeline),
        "joins": report.get("joins", []),
    }
    (WORK / "edit-notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    print(json.dumps({k: notes[k] for k in notes if k != "joins"}, indent=2))
    print("joins", len(notes["joins"]))


if __name__ == "__main__":
    main()
