"""Inspect common MP4s without an install; use FFmpeg for conversion when it is available."""
import shutil
import subprocess
import zlib
from dataclasses import replace
from pathlib import Path

from .edit import Clip

TOOLS = Path(__file__).resolve().parents[2] / "tools"
FFMPEG = TOOLS / "ffmpeg.exe"
VIDEO = {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi"}
RATES = (24, 25, 30, 48, 50, 60, 24000 / 1001, 30000 / 1001, 60000 / 1001)


def ffmpeg():
    if FFMPEG.is_file():
        return FFMPEG
    found = shutil.which("ffmpeg")
    if found:
        return Path(found)
    local = Path.home() / "Documents" / "twitchdownloader" / "ffmpeg.exe"
    return local if local.is_file() else None


def converters():
    return bool(ffmpeg())


def can_render():
    return bool(ffmpeg())


def boxes(stream, start, end):
    """Yield top-level ISO BMFF boxes in a bounded region, skipping media data."""
    while start + 8 <= end:
        stream.seek(start)
        size = int.from_bytes(stream.read(4), "big")
        kind = stream.read(4)
        if size == 1:
            size = int.from_bytes(stream.read(8), "big")
        elif size == 0:
            size = end - start
        if start + size < stream.tell() or start + size > end:
            raise ValueError("Invalid MP4 structure.")
        yield kind, (stream.tell(), start + size)
        start += size


def inspect_mp4(path):
    with path.open("rb") as f:
        def box(region, key):
            for kind, bounds in boxes(f, *region):
                if kind == key:
                    return bounds
            raise ValueError("Missing MP4 metadata.")

        def field(region, offset, size=4):
            if region[0] + offset + size > region[1]:
                raise ValueError("Incomplete MP4 metadata.")
            f.seek(region[0] + offset)
            return f.read(size)

        def number(region, offset, size=4):
            return int.from_bytes(field(region, offset, size), "big")

        region = (0, path.stat().st_size)
        movie = box(region, b"moov")
        data_start, data_end = box(region, b"mdat")
        if data_end == data_start:
            raise ValueError("Missing video data.")
        for kind, track in boxes(f, *movie):
            if kind != b"trak":
                continue
            media = box(track, b"mdia")
            if field(box(media, b"hdlr"), 8) != b"vide":
                continue
            header = box(media, b"mdhd")
            scale = number(header, 20 if number(header, 0, 1) else 12)
            table = box(box(media, b"minf"), b"stbl")
            desc = box(table, b"stsd")
            if field(desc, 12) not in (b"avc1", b"avc3"):
                raise ValueError("Not an H.264 video.")
            width, height = number(desc, 40, 2), number(desc, 42, 2)
            timing = box(table, b"stts")
            entries = number(timing, 4)
            if not 1 <= entries <= 500000:
                raise ValueError("Unsupported frame timing.")
            frames = ticks = 0
            shortest, longest = 2**32, 0
            for i in range(entries):
                count, delta = number(timing, 8 + i * 8), number(timing, 12 + i * 8)
                frames += count
                ticks += count * delta
                shortest, longest = min(shortest, delta), max(longest, delta)
            if not ticks or not scale or longest - shortest > 1:
                raise ValueError("Variable frame rate.")
            fps = frames * scale / ticks
            rate = min(RATES, key=lambda value: abs(value - fps))
            if abs(rate - fps) > .005:
                raise ValueError("Nonstandard frame rate.")
            return Clip(path, width, height, frames, rate)
    raise ValueError("No video track found.")


def check_size(width, height, allow_low=False):
    if allow_low:
        if width < 320 or height < 240:
            raise ValueError(f"{width}×{height} is too small to use, even with low-res clips allowed.")
    elif width < 1280 or height < 720:
        raise ValueError(f"{width}×{height} is below the 1280×720 minimum. Turn on low-res clips to use it.")


def convert(source, dest, filters, extra=()):
    try:
        subprocess.run([str(ffmpeg()), "-nostdin", "-v", "error", "-n",
                        "-protocol_whitelist", "file", "-format_whitelist", "mov,matroska,webm,avi",
                        "-i", str(source), "-map", "0:v:0",
                        "-an", "-vf", filters, *extra, "-c:v", "libx264", "-crf", "16",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dest)],
                       check=True, capture_output=True, timeout=900)
    except (subprocess.SubprocessError, OSError) as exc:
        dest.unlink(missing_ok=True)
        raise ValueError("Video conversion failed. Try an H.264 MP4.") from exc


def prepare(path, cache=None, allow_low=False):
    """Use constant-rate H.264 MP4s in place; convert anything else to 24 fps at native size."""
    try:
        clip = inspect_mp4(path)
    except ValueError as exc:
        if not converters():
            raise ValueError(f"{exc} Use a constant-rate H.264 MP4 or add FFmpeg.") from exc
        folder = Path(cache) if cache else path.parent
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / f"{path.stem[:80]}-{zlib.crc32(str(path).encode()):08x}-24.mp4"
        if not dest.is_file():
            convert(path, dest, "fps=24,scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1")
        clip = inspect_mp4(dest)
    check_size(clip.width, clip.height, allow_low)
    if clip.frames / clip.fps < .35:
        raise ValueError("This clip is shorter than 0.35 seconds.")
    return clip


def bake(shot, dest):
    """Render only the accented shot for importers that ignore motion keyframes."""
    frames = shot.end - shot.start
    convert(shot.clip.path, dest,
            f"trim=start_frame={shot.source_in}:end_frame={shot.source_out},setpts=PTS-STARTPTS,"
            "zoompan=z='max(1,1.12-on*0.02)':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':"
            "d=1:s=1920x1080:fps=24", ("-frames:v", str(frames)))
    clip = inspect_mp4(dest)
    if clip.frames != frames:
        raise ValueError("Punch-in render length did not match the shot.")
    return replace(shot, clip=clip, source_in=0, source_out=frames, punch=False)
