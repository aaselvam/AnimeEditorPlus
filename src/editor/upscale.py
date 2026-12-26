"""Lazy bounded Real-ESRGAN (realesr-animevideov3) anime upscaling for selected <720p shots.

Pure Python standard library only (runs under ``python -B -S``).
Runs strictly on the tightly trimmed source window of selected SD shots BEFORE
slow-mo interpolation, inside ``limits.exclusive()`` + ``limits.attach()``.
"""
import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from . import limits, media, paths

DEFAULT_MODEL = "realesr-animevideov3"
DEFAULT_CACHE_MAX_BYTES = 2 * 1024 ** 3  # 2 GB bounded LRU cache
MAX_SOURCE_SECONDS = 6.5
MIN_FREE_DISK_BYTES = 1536 * 1024 ** 2
_STDERR_CAP = 64 * 1024


def pinned_dir():
    return Path(__file__).resolve().parents[2] / "tools" / "realesrgan-ncnn-vulkan"


def exe_path(base_dir=None):
    root = Path(base_dir) if base_dir else pinned_dir()
    return root / "realesrgan-ncnn-vulkan.exe"


def models_dir(base_dir=None):
    root = Path(base_dir) if base_dir else pinned_dir()
    return root / "models"


def capabilities(base_dir=None):
    root = Path(base_dir) if base_dir else pinned_dir()
    exe = exe_path(root)
    mdir = models_dir(root)
    if not exe.is_file():
        return {"available": False, "exe": str(exe), "models_dir": str(mdir),
                "reason": f"realesrgan-ncnn-vulkan.exe not found at {exe}."}
    if not (mdir / f"{DEFAULT_MODEL}-x2.bin").is_file():
        return {"available": False, "exe": str(exe), "models_dir": str(mdir),
                "reason": f"{DEFAULT_MODEL} weights not found under {mdir}."}
    return {"available": True, "exe": str(exe), "models_dir": str(mdir), "model": DEFAULT_MODEL, "reason": ""}


def is_available(base_dir=None):
    return bool(capabilities(base_dir)["available"])


def recommended_scale(src_height):
    """Pick minimal upscale factor bringing SD anime cleanly to >= 960p/1080p."""
    h = int(src_height or 0)
    if h <= 0 or h >= 720:
        return 1
    if h <= 360:
        return 3
    return 2


def cache_key(clip_path, trim_start, trim_end, scale, model=DEFAULT_MODEL):
    p = Path(clip_path)
    try:
        st = p.stat()
        sig = f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}"
    except OSError:
        sig = str(p)
    payload = f"{sig}|{round(trim_start, 3):.3f}|{round(trim_end, 3):.3f}|s{int(scale)}|{model}"
    return hashlib.sha256(payload.encode("utf-8", "replace")).hexdigest()[:20]


def enforce_cache_cap(cache_dir, max_bytes=DEFAULT_CACHE_MAX_BYTES, keep_paths=()):
    folder = Path(cache_dir)
    if not folder.is_dir():
        return 0
    keep = {str(Path(p).resolve()) for p in (keep_paths or ())}
    entries = []
    total = 0
    seen = set()
    for pat in ("*.mp4", f"*{paths.INTERMEDIATE_EXT}"):
        for item in folder.glob(pat):
            if item in seen:
                continue
            seen.add(item)
            try:
                st = item.stat()
            except OSError:
                continue
            total += st.st_size
            entries.append((st.st_mtime, st.st_size, item))
    if total <= max_bytes:
        return 0
    entries.sort(key=lambda row: row[0])
    removed = 0
    for _mtime, size, item in entries:
        if total <= max_bytes:
            break
        try:
            if str(item.resolve()) in keep:
                continue
            item.unlink(missing_ok=True)
            item.with_suffix(item.suffix + ".clip.json").unlink(missing_ok=True)
            total -= size
            removed += 1
        except OSError:
            continue
    return removed


def _run_realesrgan(exe, in_dir, out_dir, mdir, scale=2, model=DEFAULT_MODEL, gpu_id=0, timeout=180):
    argv = [
        str(exe),
        "-i", str(in_dir),
        "-o", str(out_dir),
        "-n", str(model),
        "-s", str(int(scale)),
        "-m", str(mdir),
        "-g", str(int(gpu_id)),
        "-f", "png",
    ]
    err_chunks = []

    def _drain(stream):
        total = 0
        try:
            while True:
                block = stream.read(16 * 1024)
                if not block:
                    break
                if total < _STDERR_CAP:
                    err_chunks.append(block[: max(0, _STDERR_CAP - total)])
                    total += len(block)
        except OSError:
            pass

    vk_env = dict(os.environ)
    vk_env["VK_LOADER_LAYERS_DISABLE"] = "~all~"
    with limits.exclusive():
        proc = subprocess.Popen(
            argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            env=vk_env,
        )
        limits.attach(proc.pid)
        reader = threading.Thread(target=_drain, args=(proc.stderr,), daemon=True)
        reader.start()
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            proc.kill()
            proc.wait()
            reader.join(timeout=3)
            raise ValueError(f"Real-ESRGAN timed out after {timeout}s.") from exc
        except Exception:
            proc.kill()
            proc.wait()
            reader.join(timeout=3)
            raise
        finally:
            if proc.stderr:
                proc.stderr.close()
        reader.join(timeout=3)
    if rc != 0:
        detail = b"".join(err_chunks).decode("utf-8", "replace").strip()
        raise ValueError(f"Real-ESRGAN failed (exit {rc}): {detail[-300:]}")


def upscale_window(
    clip_path,
    clip_seconds,
    src_start,
    src_dur,
    src_height,
    dest_mp4,
    src_fps=24.0,
    scale=None,
    model=DEFAULT_MODEL,
    gpu_id=0,
    cache_dir=None,
    cache_max_bytes=DEFAULT_CACHE_MAX_BYTES,
    base_dir=None,
    scratch_root=None,
):
    """Lazily upscale a trimmed SD window (<720p) to a lossless H.264 intermediate MP4."""
    t0 = time.perf_counter()
    caps = capabilities(base_dir)
    if not caps["available"]:
        raise ValueError(caps["reason"])
    ff = media.ffmpeg()
    if not ff:
        raise ValueError("FFmpeg not found.")

    eff_scale = int(scale) if scale is not None else recommended_scale(src_height)
    if eff_scale <= 1:
        return None

    clip_s = max(0.0, float(clip_seconds or 0.0))
    trim_start = max(0.0, float(src_start or 0.0))
    trim_end = min(clip_s, trim_start + min(MAX_SOURCE_SECONDS, max(0.1, float(src_dur or 0.1))))
    trim_dur = trim_end - trim_start
    if trim_dur <= 0.05:
        raise ValueError("Trimmed window too short to upscale.")

    dest = Path(dest_mp4)
    dest.parent.mkdir(parents=True, exist_ok=True)
    key = cache_key(clip_path, trim_start, trim_end, eff_scale, model=model)
    cached_path = Path(cache_dir) / f"{key}{paths.INTERMEDIATE_EXT}" if cache_dir else None
    if cached_path and cached_path.is_file() and cached_path.stat().st_size > 1024:
        try:
            c_clip = media.inspect_video(cached_path)
            if dest.resolve() != cached_path.resolve():
                if dest.suffix.lower() == cached_path.suffix.lower():
                    shutil.copy2(cached_path, dest)
                    media.write_clip_sidecar(dest, c_clip)
                else:
                    media.ffmpeg_run(
                        [
                            str(ff), "-nostdin", "-y", "-v", "error",
                            "-i", str(cached_path), "-c", "copy", *paths.intermediate_fmt_args(dest),
                            str(dest),
                        ],
                        check=True, timeout=60,
                    )
                    if dest.suffix.lower() not in (".mp4", ".m4v", ".mov"):
                        media.write_clip_sidecar(dest, c_clip)
            os.utime(cached_path, None)
            return {
                "path": dest, "clip": c_clip, "scale": eff_scale,
                "trim_start": round(trim_start, 6), "trim_end": round(trim_end, 6),
                "width": c_clip.width, "height": c_clip.height,
                "cached": True, "elapsed_s": round(time.perf_counter() - t0, 2),
                "model": model, "cache_key": key,
            }
        except (OSError, ValueError):
            cached_path.unlink(missing_ok=True)
            cached_path.with_suffix(cached_path.suffix + ".clip.json").unlink(missing_ok=True)

    work_parent = Path(scratch_root) if scratch_root else dest.parent
    work_parent.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(str(work_parent))
    if usage.free < MIN_FREE_DISK_BYTES:
        raise ValueError("Insufficient disk space for Real-ESRGAN upscale.")

    tmp_dir = Path(tempfile.mkdtemp(prefix="_esr_tmp_", dir=str(work_parent)))
    try:
        in_dir = tmp_dir / "in"
        out_dir = tmp_dir / "out"
        in_dir.mkdir()
        out_dir.mkdir()
        media.ffmpeg_run(
            [
                str(ff), "-nostdin", "-y", "-v", "error",
                "-ss", f"{trim_start:.6f}", "-t", f"{trim_dur:.6f}",
                "-i", str(clip_path), "-an",
                "-compression_level", "1",
                str(in_dir / "%08d.png"),
            ],
            check=True, timeout=90,
        )
        in_frames = sorted(in_dir.glob("*.png"))
        if not in_frames:
            raise ValueError("Real-ESRGAN extracted zero frames.")
        timeout = max(60, int(len(in_frames) * 3.0))
        _run_realesrgan(
            caps["exe"], in_dir, out_dir, caps["models_dir"],
            scale=eff_scale, model=model, gpu_id=gpu_id, timeout=timeout,
        )
        out_frames = sorted(out_dir.glob("*.png"))
        if not out_frames:
            raise ValueError("Real-ESRGAN produced zero output frames.")
        dest_fmt = paths.intermediate_fmt_args(dest)
        media.ffmpeg_run(
            [
                str(ff), "-nostdin", "-y", "-v", "error",
                "-framerate", f"{float(src_fps or 24.0):.6f}",
                "-i", str(out_dir / "%08d.png"),
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1",
                "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0",
                "-pix_fmt", "yuv420p", *dest_fmt,
                str(dest),
            ],
            check=True, timeout=120,
        )
        if dest.suffix.lower() in (".mp4", ".m4v", ".mov"):
            up_clip = media.inspect_mp4(dest)
        else:
            from .edit import Clip
            sample_h = 1080
            sample_w = 1920
            # Read exact output frame dimensions from PNG header (IHDR bytes 16..24) — pure stdlib!
            try:
                hdr = out_frames[0].read_bytes()[:24]
                if len(hdr) >= 24 and hdr[:8] == b"\x89PNG\r\n\x1a\n":
                    raw_w = int.from_bytes(hdr[16:20], "big")
                    raw_h = int.from_bytes(hdr[20:24], "big")
                    sample_w = (raw_w // 2) * 2
                    sample_h = (raw_h // 2) * 2
            except OSError:
                pass
            up_clip = Clip(dest, sample_w, sample_h, len(out_frames), float(src_fps or 24.0))
            media.write_clip_sidecar(dest, up_clip)
        if cached_path:
            cached_path.parent.mkdir(parents=True, exist_ok=True)
            if dest.resolve() != cached_path.resolve():
                if dest.suffix.lower() == cached_path.suffix.lower():
                    shutil.copy2(dest, cached_path)
                    media.write_clip_sidecar(cached_path, up_clip)
                else:
                    media.ffmpeg_run(
                        [
                            str(ff), "-nostdin", "-y", "-v", "error",
                            "-i", str(dest), "-c", "copy", *paths.intermediate_fmt_args(cached_path),
                            str(cached_path),
                        ],
                        check=True, timeout=60,
                    )
                    media.write_clip_sidecar(cached_path, up_clip)
            enforce_cache_cap(cached_path.parent, max_bytes=cache_max_bytes, keep_paths=(cached_path,))
        return {
            "path": dest, "clip": up_clip, "scale": eff_scale,
            "trim_start": round(trim_start, 6), "trim_end": round(trim_end, 6),
            "width": up_clip.width, "height": up_clip.height,
            "cached": False, "elapsed_s": round(time.perf_counter() - t0, 2),
            "model": model, "in_frames": len(in_frames), "out_frames": len(out_frames),
            "cache_key": key,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _store_upscale_cache(ff, dest, cached_path, up_clip, cache_max_bytes):
    if not cached_path:
        return
    cached_path.parent.mkdir(parents=True, exist_ok=True)
    if dest.resolve() != cached_path.resolve():
        if dest.suffix.lower() == cached_path.suffix.lower():
            shutil.copy2(dest, cached_path)
            media.write_clip_sidecar(cached_path, up_clip)
        else:
            media.ffmpeg_run(
                [
                    str(ff), "-nostdin", "-y", "-v", "error",
                    "-i", str(dest), "-c", "copy", *paths.intermediate_fmt_args(cached_path),
                    str(cached_path),
                ],
                check=True, timeout=60,
            )
            media.write_clip_sidecar(cached_path, up_clip)
    enforce_cache_cap(cached_path.parent, max_bytes=cache_max_bytes, keep_paths=(cached_path,))


def _png_clip_from_outputs(dest, out_frames, src_fps):
    from .edit import Clip
    sample_h, sample_w = 1080, 1920
    try:
        hdr = out_frames[0].read_bytes()[:24]
        if len(hdr) >= 24 and hdr[:8] == b"\x89PNG\r\n\x1a\n":
            raw_w = int.from_bytes(hdr[16:20], "big")
            raw_h = int.from_bytes(hdr[20:24], "big")
            sample_w = (raw_w // 2) * 2
            sample_h = (raw_h // 2) * 2
    except OSError:
        pass
    up_clip = Clip(dest, sample_w, sample_h, len(out_frames), float(src_fps or 24.0))
    media.write_clip_sidecar(dest, up_clip)
    return up_clip


def upscale_batch(
    jobs,
    model=DEFAULT_MODEL,
    gpu_id=0,
    cache_dir=None,
    cache_max_bytes=DEFAULT_CACHE_MAX_BYTES,
    base_dir=None,
    scratch_root=None,
):
    """Upscale multiple SD shot windows in ONE ``realesrgan-ncnn-vulkan`` launch per scale.

    Launching a single batched Vulkan process instead of 15-20 separate short-lived
    GPU processes avoids Windows 11 Build 26300 RuntimeBroker 64 MB commit-block leaks.
    Returns ``dict[shot_idx, result_dict]``.
    """
    results = {}
    if not jobs:
        return results
    caps = capabilities(base_dir)
    if not caps["available"]:
        raise ValueError(caps["reason"])
    ff = media.ffmpeg()
    if not ff:
        raise ValueError("FFmpeg not found.")

    groups = {}  # (eff_scale, model) -> list of prepared job dicts
    for job in jobs:
        idx = int(job["shot_idx"])
        eff_scale = int(job.get("scale") or recommended_scale(job.get("src_height")))
        if eff_scale <= 1:
            continue
        clip_path = Path(job["clip_path"])
        clip_s = max(0.0, float(job.get("clip_seconds") or 0.0))
        trim_start = max(0.0, float(job.get("src_start") or 0.0))
        trim_end = min(clip_s, trim_start + min(MAX_SOURCE_SECONDS, max(0.1, float(job.get("src_dur") or 0.1))))
        trim_dur = trim_end - trim_start
        if trim_dur <= 0.05:
            continue
        dest = Path(job["dest_mp4"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        src_fps = float(job.get("src_fps") or 24.0)
        key = cache_key(clip_path, trim_start, trim_end, eff_scale, model=model)
        cached_path = Path(cache_dir) / f"{key}{paths.INTERMEDIATE_EXT}" if cache_dir else None
        if cached_path and cached_path.is_file() and cached_path.stat().st_size > 1024:
            try:
                c_clip = media.inspect_video(cached_path)
                if dest.resolve() != cached_path.resolve():
                    if dest.suffix.lower() == cached_path.suffix.lower():
                        shutil.copy2(cached_path, dest)
                        media.write_clip_sidecar(dest, c_clip)
                    else:
                        media.ffmpeg_run(
                            [
                                str(ff), "-nostdin", "-y", "-v", "error",
                                "-i", str(cached_path), "-c", "copy", *paths.intermediate_fmt_args(dest),
                                str(dest),
                            ],
                            check=True, timeout=60,
                        )
                        if dest.suffix.lower() not in (".mp4", ".m4v", ".mov"):
                            media.write_clip_sidecar(dest, c_clip)
                os.utime(cached_path, None)
                results[idx] = {
                    "path": dest, "clip": c_clip, "scale": eff_scale,
                    "trim_start": round(trim_start, 6), "trim_end": round(trim_end, 6),
                    "width": c_clip.width, "height": c_clip.height,
                    "cached": True, "elapsed_s": 0.0, "model": model,
                    "cache_key": key,
                }
                continue
            except (OSError, ValueError):
                cached_path.unlink(missing_ok=True)
                cached_path.with_suffix(cached_path.suffix + ".clip.json").unlink(missing_ok=True)

        groups.setdefault((eff_scale, model), []).append({
            "shot_idx": idx,
            "prefix": f"s{idx:03d}_",
            "clip_path": clip_path,
            "trim_start": trim_start,
            "trim_end": trim_end,
            "trim_dur": trim_dur,
            "dest": dest,
            "src_fps": src_fps,
            "scale": eff_scale,
            "cached_path": cached_path,
            "cache_key": key,
        })

    if not groups:
        return results

    work_parent = Path(scratch_root) if scratch_root else next(iter(groups.values()))[0]["dest"].parent
    work_parent.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(str(work_parent))
    if usage.free < MIN_FREE_DISK_BYTES:
        raise ValueError("Insufficient disk space for batched Real-ESRGAN upscale.")

    for (eff_scale, grp_model), items in groups.items():
        t0 = time.perf_counter()
        tmp_dir = Path(tempfile.mkdtemp(prefix="_esr_batch_", dir=str(work_parent)))
        try:
            in_dir = tmp_dir / "in"
            out_dir = tmp_dir / "out"
            in_dir.mkdir()
            out_dir.mkdir()
            extracted = []
            total_in_frames = 0
            for it in items:
                pat = str(in_dir / f"{it['prefix']}%06d.png")
                try:
                    media.ffmpeg_run(
                        [
                            str(ff), "-nostdin", "-y", "-v", "error",
                            "-ss", f"{it['trim_start']:.6f}", "-t", f"{it['trim_dur']:.6f}",
                            "-i", str(it["clip_path"]), "-an",
                            "-compression_level", "1",
                            pat,
                        ],
                        check=True, timeout=90,
                    )
                    f_list = sorted(in_dir.glob(f"{it['prefix']}*.png"))
                    if f_list:
                        it["in_frames"] = len(f_list)
                        total_in_frames += len(f_list)
                        extracted.append(it)
                except (OSError, ValueError, subprocess.SubprocessError):
                    continue
            if not extracted or total_in_frames == 0:
                continue
            timeout = max(90, int(total_in_frames * 3.0))
            _run_realesrgan(
                caps["exe"], in_dir, out_dir, caps["models_dir"],
                scale=eff_scale, model=grp_model, gpu_id=gpu_id, timeout=timeout,
            )
            elapsed = round(time.perf_counter() - t0, 2)
            for it in extracted:
                out_frames = sorted(out_dir.glob(f"{it['prefix']}*.png"))
                if not out_frames:
                    continue
                dest = it["dest"]
                dest_fmt = paths.intermediate_fmt_args(dest)
                media.ffmpeg_run(
                    [
                        str(ff), "-nostdin", "-y", "-v", "error",
                        "-framerate", f"{it['src_fps']:.6f}",
                        "-i", str(out_dir / f"{it['prefix']}%06d.png"),
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1",
                        "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0",
                        "-pix_fmt", "yuv420p", *dest_fmt,
                        str(dest),
                    ],
                    check=True, timeout=120,
                )
                up_clip = (
                    media.inspect_mp4(dest)
                    if dest.suffix.lower() in (".mp4", ".m4v", ".mov")
                    else _png_clip_from_outputs(dest, out_frames, it["src_fps"])
                )
                _store_upscale_cache(ff, dest, it["cached_path"], up_clip, cache_max_bytes)
                results[it["shot_idx"]] = {
                    "path": dest, "clip": up_clip, "scale": eff_scale,
                    "trim_start": round(it["trim_start"], 6), "trim_end": round(it["trim_end"], 6),
                    "width": up_clip.width, "height": up_clip.height,
                    "cached": False, "elapsed_s": elapsed,
                    "model": grp_model, "in_frames": it["in_frames"], "out_frames": len(out_frames),
                    "batched": True, "cache_key": it["cache_key"],
                }
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return results
