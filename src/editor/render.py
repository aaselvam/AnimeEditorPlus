"""Render a directed plan to a 1080p24 MP4 and an editable XML timeline."""
import subprocess

from .edit import FPS, Shot
from .looks import XFADES, shot_filter
from .media import ffmpeg
from src.resolve.xml import export


def run(args, timeout=600):
    tool = ffmpeg()
    if not tool:
        raise ValueError("FFmpeg was not found. Put ffmpeg.exe in tools/ or on PATH.")
    subprocess.run([str(tool), "-nostdin", "-y", "-v", "error", *args],
                   check=True, timeout=timeout)


def render_shot(clips, item, dest, handle=0, blur_in=None, blur_out=None):
    excerpt = item["excerpt"]
    clip = clips[excerpt["clip"] - 1]
    frames = max(1, round((item["end"] - item["start"]) * FPS))
    total = frames + handle
    run(["-ss", f"{excerpt['start']:.3f}", "-i", str(clip.path), "-an",
         "-vf", shot_filter(item["effect"], total, blur_in, blur_out)
         + ",tpad=stop_mode=clone:stop_duration=2",
         "-frames:v", str(total), "-c:v", "libx264", "-crf", "16",
         "-pix_fmt", "yuv420p", str(dest)])
    return clip, frames


def handles(plan):
    """Frames each shot runs past its cut so the next transition can overlap it."""
    lengths = [max(1, round((item["end"] - item["start"]) * FPS)) for item in plan]
    out = [0] * len(plan)
    for i in range(1, len(plan)):
        preset = XFADES.get(plan[i]["transition"])
        if preset:
            out[i - 1] = max(0, min(round(preset[1] * FPS), lengths[i] - 2, lengths[i - 1]))
    return out


def join(parts, plan, lengths, extra, dest, target):
    args, graph = [], []
    for i, part in enumerate(parts):
        args += ["-i", str(part)]
        graph.append(f"[{i}:v]fps={FPS},settb=1/{FPS},format=yuv420p[s{i}]")
    current, elapsed = "[s0]", lengths[0]
    for i in range(1, len(parts)):
        preset = XFADES.get(plan[i]["transition"])
        label = f"[j{i}]"
        if preset and extra[i - 1]:
            graph.append(f"{current}[s{i}]xfade=transition={preset[0]}:duration={extra[i - 1] / FPS:.4f}"
                         f":offset={elapsed / FPS:.4f}{label}")
        else:
            graph.append(f"{current}[s{i}]concat=n=2:v=1:a=0,settb=1/{FPS}{label}")
        current, elapsed = label, elapsed + lengths[i]
    graph.append(f"{current}tpad=stop_mode=clone:stop_duration=2[out]")
    run([*args, "-filter_complex", ";".join(graph), "-map", "[out]",
         "-frames:v", str(target), "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(dest)])


def render(dest, clips, plan, music, duration, title):
    parts = dest / "shots"
    parts.mkdir(exist_ok=True)
    for old in parts.glob("shot-*.mp4"):
        old.unlink()
    target = duration * FPS
    plan = [dict(item) for item in plan]
    lengths, cursor = [], 0
    for i, item in enumerate(plan):
        frames = max(1, round((item["end"] - item["start"]) * FPS))
        if i == len(plan) - 1:
            frames = target - cursor
            item["end"] = item["start"] + frames / FPS
        lengths.append(frames)
        cursor += frames
    extra = handles(plan)
    files, xml_shots, cursor = [], [], 0
    for i, item in enumerate(plan):
        shot = parts / f"shot-{i:03d}.mp4"
        into = XFADES.get(item["transition"]) if i else None
        out = XFADES.get(plan[i + 1]["transition"]) if i + 1 < len(plan) and extra[i] else None
        clip, frames = render_shot(clips, item, shot, extra[i],
                                   into[2] if into and extra[i - 1] else None,
                                   out[2] if out else None)
        files.append(shot)
        source_in = round(item["excerpt"]["start"] * clip.fps)
        xml_shots.append(Shot(clip, cursor, cursor + frames, source_in,
                              min(clip.frames, source_in + round(frames * clip.fps / FPS)),
                              item["effect"] in ("punch_in", "punch_out"),
                              item["transition"] if i else "cut",
                              extra[i - 1] if i else 0))
        cursor += frames
    silent = dest / "picture.mp4"
    join(files, plan, lengths, extra, silent, target)
    final = dest / "edit.mp4"
    run(["-i", str(silent), "-i", str(music), "-c:v", "copy", "-c:a", "aac",
         "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(final)])
    silent.unlink(missing_ok=True)
    timeline = dest / "AnimeEditorPlus.xml"
    export(timeline, xml_shots, music, title)
    return timeline, final, xml_shots
