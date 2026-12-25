"""Inspect common MP4s without an install; use FFmpeg for conversion when it is available."""
import json
import shutil
import subprocess
import threading
import time
import zlib
from dataclasses import replace
from pathlib import Path

from .edit import Clip
from . import limits

TOOLS = Path(__file__).resolve().parents[2] / "tools"
FFMPEG = TOOLS / "ffmpeg.exe"
VIDEO = {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi"}
RATES = (24, 25, 30, 48, 50, 60, 96, 120,
         24000 / 1001, 30000 / 1001, 48000 / 1001, 60000 / 1001, 96000 / 1001)


def ffmpeg():
    try:
        if FFMPEG.is_file():
            return FFMPEG
    except OSError:
        pass
    found = shutil.which("ffmpeg")
    if found:
        return Path(found)
    try:
        local = Path.home() / "Documents" / "twitchdownloader" / "ffmpeg.exe"
        return local if local.is_file() else None
    except OSError:
        return None


def converters():
    return bool(ffmpeg())


def can_render():
    return bool(ffmpeg())


def _read_capped(stream, cap):
    chunks, total = [], 0
    while True:
        block = stream.read(64 * 1024)
        if not block:
            break
        total += len(block)
        if total > cap:
            raise ValueError("FFmpeg output exceeded the memory cap.")
        chunks.append(block)
    return b"".join(chunks)


def _ffmpeg_exec(args, timeout=120, capture=False, text=False, max_capture=None):
    """Execute a prepared FFmpeg command inside the RAM, CPU, and GPU caps."""
    cap = limits.MAX_CAPTURE if max_capture is None else max_capture
    with limits.exclusive():
        proc = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.PIPE if capture else None,
        )
        limits.attach(proc.pid)
        stdout = stderr = None
        readers = []
        captured = {"stdout": b"", "stderr": b""}
        overflow = []

        def pull(name, stream):
            try:
                captured[name] = _read_capped(stream, cap)
            except Exception as exc:
                overflow.append(exc)
                proc.kill()

        try:
            if capture:
                readers = [
                    threading.Thread(target=pull, args=("stdout", proc.stdout), daemon=True),
                    threading.Thread(target=pull, args=("stderr", proc.stderr), daemon=True),
                ]
                for reader in readers:
                    reader.start()
            returncode = proc.wait(timeout=timeout)
            for reader in readers:
                reader.join()
            if overflow:
                raise overflow[0]
            if capture:
                stdout, stderr = captured["stdout"], captured["stderr"]
            else:
                stdout = stderr = None
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            for reader in readers:
                reader.join()
            raise
        except Exception:
            proc.kill()
            proc.wait()
            for reader in readers:
                reader.join()
            raise
        finally:
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
    if text:
        stdout = None if stdout is None else stdout.decode("utf-8", "replace")
        stderr = None if stderr is None else stderr.decode("utf-8", "replace")
    return subprocess.CompletedProcess(args, returncode, stdout, stderr)


def ffmpeg_run(argv, timeout=120, capture=False, check=True, text=False, max_capture=None):
    """Run FFmpeg inside the RAM, CPU, and GPU caps. Only one encode runs at a time."""
    args = limits.ffmpeg_args(argv)
    done = _ffmpeg_exec(args, timeout=timeout, capture=capture, text=text, max_capture=max_capture)
    if done.returncode and limits.hwaccel_mode() == "nvenc" and "h264_nvenc" in args:
        cpu_args = limits.ffmpeg_args(argv, hwaccel="cpu")
        if cpu_args != args:
            done = _ffmpeg_exec(cpu_args, timeout=timeout, capture=capture, text=text, max_capture=max_capture)
    if check and done.returncode:
        raise subprocess.CalledProcessError(done.returncode, done.args, done.stdout, done.stderr)
    return done


def ffmpeg_stream_frames(argv, frame_size, timeout=180, max_frames=None, check=True):
    """Stream fixed-size raw frames from FFmpeg stdout in O(1) memory under resource caps."""
    if frame_size <= 0:
        raise ValueError("frame_size must be positive.")
    args = limits.ffmpeg_args(argv)
    deadline = time.monotonic() + timeout if timeout else None
    err_cap = 1024 * 1024
    err_chunks = []
    overflow = []
    with limits.exclusive():
        proc = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        limits.attach(proc.pid)

        def drain_err():
            try:
                err_chunks.append(_read_capped(proc.stderr, err_cap))
            except Exception as exc:
                overflow.append(exc)
                proc.kill()

        reader = threading.Thread(target=drain_err, daemon=True)
        reader.start()
        count = 0
        completed = False
        try:
            while True:
                if deadline is not None and time.monotonic() > deadline:
                    raise subprocess.TimeoutExpired(args, timeout)
                if max_frames is not None and count >= max_frames:
                    completed = True
                    break
                buf = bytearray()
                while len(buf) < frame_size:
                    chunk = proc.stdout.read(frame_size - len(buf))
                    if not chunk:
                        break
                    buf.extend(chunk)
                if len(buf) < frame_size:
                    completed = True
                    break
                count += 1
                yield bytes(buf)
        finally:
            if not completed or proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                returncode = proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                returncode = proc.wait()
            reader.join(timeout=5)
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
        if overflow:
            raise overflow[0]
        if completed and check and returncode and (max_frames is None or count < max_frames):
            stderr = b"".join(err_chunks)
            raise subprocess.CalledProcessError(returncode, args, None, stderr)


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


def write_clip_sidecar(path, clip):
    """Persist pure-stdlib metadata beside non-MP4 intermediate video files (e.g. .aepseg)."""
    p = Path(path)
    sidecar = p.with_suffix(p.suffix + ".clip.json")
    try:
        sidecar.write_text(json.dumps({
            "width": int(clip.width),
            "height": int(clip.height),
            "frames": int(clip.frames),
            "fps": float(clip.fps),
        }), encoding="utf-8")
    except OSError:
        pass


def inspect_video(path):
    """Inspect MP4 via ISO BMFF boxes, or .aepseg/.nut intermediates via sidecar JSON."""
    p = Path(path)
    if p.suffix.lower() in (".mp4", ".m4v", ".mov"):
        return inspect_mp4(p)
    for sc in (p.with_suffix(p.suffix + ".clip.json"), p.with_suffix(".meta.json")):
        if sc.is_file():
            try:
                data = json.loads(sc.read_text(encoding="utf-8"))
                clip_info = data.get("clip") if isinstance(data.get("clip"), dict) else data
                w = int(clip_info["width"])
                h = int(clip_info["height"])
                frames = int(clip_info["frames"])
                fps = float(clip_info["fps"])
                if w > 0 and h > 0 and frames > 0 and fps > 0:
                    return Clip(p, w, h, frames, fps)
            except (OSError, ValueError, KeyError, TypeError):
                pass
    return inspect_mp4(p)


def check_size(width, height, allow_low=False):
    if allow_low:
        if width < 320 or height < 240:
            raise ValueError(f"{width}×{height} is too small to use, even with low-res clips allowed.")
    elif width < 1280 or height < 720:
        raise ValueError(f"{width}×{height} is below the 1280×720 minimum. Turn on low-res clips to use it.")


def convert(source, dest, filters, extra=()):
    try:
        ffmpeg_run([str(ffmpeg()), "-nostdin", "-v", "error", "-n",
                    "-protocol_whitelist", "file", "-format_whitelist", "mov,matroska,webm,avi",
                    "-i", str(source), "-map", "0:v:0",
                    "-an", "-vf", filters, *extra, "-c:v", "libx264", "-crf", "16",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dest)],
                   check=True, capture=True, timeout=900)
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
