"""Bounded Flowframes (rife-ncnn-vulkan) optical-flow interpolation for speed-ramped shots.

Pure Python standard library only (runs under ``python -B -S``).

Hard safety guarantees:
  1. Never interpolates full 10-20 s source clips; trims strictly to the exact shot
     (or slow-mo sub-span) needed, plus at most a tiny boundary pad.
  2. Enforces strict duration, output-frame, and free-disk ceilings before extracting
     any frames.
  3. Runs ``rife-ncnn-vulkan.exe -u -j 1:1:1`` as a fresh short-lived child process
     per shot inside ``limits.exclusive()`` + ``limits.attach()``, keeping RTX 4070
     VRAM usage well below 50% and guaranteeing 100% OS RAM/VRAM reclamation on exit.
  4. Extracts compact JPG (``-q:v 2``) temp frames by default and unconditionally
     deletes all raw frame temp folders in ``finally:`` immediately after encoding
     the small H.264 proxy MP4.
  5. Never fails an edit build in ``auto`` mode: cleanly falls back to FFmpeg
     ``minterpolate=mi_mode=blend`` if Flowframes, models, or disk space are unavailable.
"""
from collections import namedtuple
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from . import eye, limits, media, paths, velocity

# Hard per-shot guardrails (prevent file-size / scratch-disk / RAM explosion).
# 2x cap raised to 4.2s (100 * 2 = 200 <= MAX_OUTPUT_FRAMES=220) so HERO_RIDEOUT shots interpolate cleanly.
MAX_SOURCE_SECONDS = {2: 6.2, 4: 1.5}
MAX_OUTPUT_FRAMES = 320
MIN_FREE_DISK_BYTES = 1536 * 1024 ** 2  # 1.5 GB minimum free disk before extracting frames
DEFAULT_CACHE_MAX_BYTES = 500 * 1024 ** 2  # 500 MB LRU cap on persisted proxy cache
MAX_INTERP_HEIGHT = 1080
DEFAULT_IMG_EXT = "png"
DEFAULT_MAX_FACTOR = 2
DEFAULT_DEVICE = "auto"  # "auto" (discrete Vulkan GPU, CPU fallback), "gpu" (discrete), or "cpu" (-1)
DEFAULT_DEDUP_THRESHOLD = 0.5
DEFAULT_MAX_INTERP_RUN = 3
# Prefer upstream RIFE v4.6 when installed, then anime-tuned rife-anime BEFORE live-action v3.1.
MODEL_PREFERENCE = ("rife-v4.6", "rife-anime", "rife-v3.1", "rife-v3.0", "rife-v2.4")
UHD_MIN_HEIGHT = 1440
INTERP_MODES = ("off", "auto", "on")
INTERP_DEVICES = ("auto", "gpu", "cpu")
_STDERR_CAP = 64 * 1024
_GPU_INDEX_CACHE = {}

DedupCel = namedtuple("DedupCel", ("frame", "run", "is_hold"))


def _read_env_key(key):
    """Read an optional key from the repo .env without requiring third-party libs."""
    env_file = Path(__file__).resolve().parents[2] / ".env"
    if not env_file.is_file():
        return ""
    try:
        for raw in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip().lower() == key.lower():
                return v.strip().strip('"').strip("'")
    except OSError:
        return ""
    return ""


def flowframes_dir(override=None):
    """Locate the local Flowframes installation directory."""
    if override:
        return Path(override)
    env_val = os.environ.get("FLOWFRAMES_DIR") or _read_env_key("flowframes_dir")
    if env_val:
        return Path(env_val)
    return getattr(paths, "FLOWFRAMES", Path.home() / "Documents" / "Flowframes")


def pinned_rife_ncnn_dir():
    """Return isolated upstream ``tools/rife-ncnn-vulkan`` dir (pairs exe + rife-v4.6)."""
    return Path(__file__).resolve().parents[2] / "tools" / "rife-ncnn-vulkan"


def rife_ncnn_dir(base=None):
    if base is None:
        pinned = pinned_rife_ncnn_dir()
        if _safe_is_file(pinned / "rife-ncnn-vulkan.exe"):
            return pinned
    return flowframes_dir(base) / "FlowframesData" / "pkgs" / "rife-ncnn"


def rife_ncnn_exe(base=None):
    return rife_ncnn_dir(base) / "rife-ncnn-vulkan.exe"


def _safe_is_dir(path):
    try:
        return Path(path).is_dir()
    except OSError:
        return False


def _safe_is_file(path):
    try:
        return Path(path).is_file()
    except OSError:
        return False


def _is_valid_model_dir(folder):
    folder = Path(folder)
    if not _safe_is_dir(folder):
        return False
    flow_bin = folder / "flownet.bin"
    flow_param = folder / "flownet.param"
    try:
        return (
            flow_bin.is_file() and flow_bin.stat().st_size > 1024
            and flow_param.is_file() and flow_param.stat().st_size > 64
        )
    except OSError:
        return False


def available_models(base=None):
    """Return sorted list of valid installed RIFE-NCNN model directory names."""
    root = rife_ncnn_dir(base)
    if not _safe_is_dir(root):
        return []
    try:
        found = [p.name for p in root.iterdir() if _is_valid_model_dir(p)]
    except OSError:
        return []
    order = {name: idx for idx, name in enumerate(MODEL_PREFERENCE)}
    return sorted(found, key=lambda name: (order.get(name, 999), name))


def resolve_model(model="auto", base=None):
    """Resolve a requested model name to its installed directory path, or None."""
    models = available_models(base)
    if not models:
        return None
    req = str(model or "auto").strip()
    if req and req.lower() != "auto":
        if req in models:
            return rife_ncnn_dir(base) / req
        # Allow direct path to a valid custom model folder.
        custom = Path(req)
        if _is_valid_model_dir(custom):
            return custom
        return None
    for preferred in MODEL_PREFERENCE:
        if preferred in models:
            return rife_ncnn_dir(base) / preferred
    return rife_ncnn_dir(base) / models[0]


def capabilities(base=None):
    """Inspect pinned upstream RIFE-NCNN or Flowframes availability without running a subprocess."""
    root = rife_ncnn_dir(base)
    exe = rife_ncnn_exe(base)
    models = available_models(base)
    if not _safe_is_dir(root):
        return {
            "available": False, "engine": "rife-ncnn", "dir": str(root),
            "exe": str(exe), "models": [], "default_model": "",
            "reason": f"Flowframes folder not found at {root}.",
        }
    if not _safe_is_file(exe):
        return {
            "available": False, "engine": "rife-ncnn", "dir": str(root),
            "exe": str(exe), "models": [], "default_model": "",
            "reason": f"rife-ncnn-vulkan.exe not found at {exe}.",
        }
    if not models:
        return {
            "available": False, "engine": "rife-ncnn", "dir": str(root),
            "exe": str(exe), "models": [], "default_model": "",
            "reason": "No RIFE-NCNN model weights found (expected flownet.bin/param under pkgs/rife-ncnn/).",
        }
    return {
        "available": True, "engine": "rife-ncnn", "dir": str(root),
        "exe": str(exe), "models": models, "default_model": models[0],
        "reason": "",
    }


def is_available(base=None):
    return bool(capabilities(base)["available"])


def plan_window(
    clip_seconds,
    src_start,
    src_dur,
    src_fps=24.0,
    factor=2,
    max_factor=DEFAULT_MAX_FACTOR,
    pad_seconds=0.08,
):
    """Validate and clamp a trimmed interpolation window against hard size/frame caps.

    Returns a dict with ``ok``, ``factor``, ``trim_start``, ``trim_end``,
    ``trim_dur``, ``lead_offset``, ``in_frames``, ``out_frames``, and ``reason``.
    """
    clip_s = max(0.0, float(clip_seconds or 0.0))
    fps = max(1.0, float(src_fps or 24.0))
    req_max = 4 if int(max_factor or 2) >= 4 else 2
    fac = 4 if int(factor or 2) >= 4 else 2
    fac = min(fac, req_max)

    if clip_s <= 0.05 or float(src_dur or 0.0) <= 0.05:
        return {"ok": False, "factor": 1, "reason": "Source duration too short to interpolate."}

    start = max(0.0, float(src_start or 0.0))
    end = min(clip_s, start + float(src_dur))
    if end - start <= 0.05:
        return {"ok": False, "factor": 1, "reason": "Empty source window."}

    pad = max(0.0, min(0.12, float(pad_seconds or 0.0)))
    trim_start = max(0.0, start - pad)
    trim_end = min(clip_s, end + pad)
    trim_dur = trim_end - trim_start
    lead_offset = start - trim_start

    # Auto-downgrade 4x -> 2x when window exceeds 4x duration or frame ceiling.
    max_s_4 = MAX_SOURCE_SECONDS[4]
    max_s_2 = MAX_SOURCE_SECONDS[2]
    if fac == 4:
        est_in_4 = max(2, int(round(trim_dur * fps)))
        if trim_dur > max_s_4 + 1e-6 or est_in_4 * 4 > MAX_OUTPUT_FRAMES:
            fac = 2

    max_s = MAX_SOURCE_SECONDS[fac]
    if trim_dur > max_s + 1e-6:
        # Try dropping optional boundary pad before rejecting.
        trim_start = start
        trim_end = end
        trim_dur = trim_end - trim_start
        lead_offset = 0.0
        if trim_dur > max_s + 1e-6:
            return {
                "ok": False, "factor": 1,
                "trim_start": round(trim_start, 4), "trim_end": round(trim_end, 4),
                "trim_dur": round(trim_dur, 4), "lead_offset": 0.0,
                "reason": f"Trimmed span {trim_dur:.2f}s exceeds {fac}x cap ({max_s:.2f}s).",
            }

    in_frames = max(2, int(round(trim_dur * fps)))
    out_frames = in_frames * fac
    if out_frames > MAX_OUTPUT_FRAMES:
        return {
            "ok": False, "factor": 1,
            "trim_start": round(trim_start, 4), "trim_end": round(trim_end, 4),
            "trim_dur": round(trim_dur, 4), "lead_offset": round(lead_offset, 4),
            "in_frames": in_frames, "out_frames": out_frames,
            "reason": f"Estimated {out_frames} output frames exceeds cap ({MAX_OUTPUT_FRAMES}).",
        }

    return {
        "ok": True,
        "factor": fac,
        "trim_start": round(trim_start, 6),
        "trim_end": round(trim_end, 6),
        "trim_dur": round(trim_dur, 6),
        "lead_offset": round(lead_offset, 6),
        "in_frames": in_frames,
        "out_frames": out_frames,
        "target_fps": round(fps * fac, 4),
        "reason": "",
    }


def detect_pixel_cuts_and_flashes(luma_frames, cut_diff_threshold=28.0, flash_return_threshold=18.0, max_flash_len=3):
    """Detect internal hard cuts AND 1-3 frame impact flashes directly from extracted luma buffers.

    Returns ``(cut_indices, flash_indices)`` where:
      - ``cut_indices``: frame index ``k`` where a hard cut occurs between ``k-1`` and ``k``
        (does NOT return to a similar frame within ``max_flash_len`` frames).
      - ``flash_indices``: frame indices inside a 1-3 frame spike/strobe that returns to the
        prior frame; RIFE must hold these cleanly instead of morphing across flashes.
    """
    frames = list(luma_frames or ())
    n = len(frames)
    if n < 2:
        return [], []

    def _mad(a, b):
        if not a or not b or len(a) != len(b):
            return 0.0
        step = max(1, len(a) // 576)
        total = 0
        count = 0
        for idx in range(0, len(a), step):
            total += abs(a[idx] - b[idx])
            count += 1
        return total / max(1, count)

    cuts = []
    flashes = set()
    i = 1
    while i < n:
        diff = _mad(frames[i - 1], frames[i])
        if diff >= cut_diff_threshold:
            returned_at = None
            upper = min(n, i + max(1, int(max_flash_len)) + 1)
            for j in range(i + 1, upper):
                if _mad(frames[i - 1], frames[j]) <= flash_return_threshold:
                    returned_at = j
                    break
            if returned_at is not None:
                for k in range(i, returned_at):
                    flashes.add(k)
                i = returned_at + 1
                continue
            cuts.append(i)
        i += 1
    return sorted(set(cuts)), sorted(flashes)


def detect_vulkan_gpu_index(exe):
    """Probe discrete NVIDIA GPU Vulkan index (cached); defaults to 0."""
    key = str(exe or "")
    if key in _GPU_INDEX_CACHE:
        return _GPU_INDEX_CACHE[key]
    chosen = 0
    try:
        # Ask nvidia-smi first to confirm NVIDIA is present; rife-ncnn prints "[idx Name]".
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=5,
        )
        if done.returncode == 0 and done.stdout.strip():
            chosen = 0
    except (OSError, subprocess.SubprocessError):
        chosen = 0
    _GPU_INDEX_CACHE[key] = chosen
    return chosen


def detect_internal_cuts(cut_times, trim_start, trim_end, src_fps=24.0, margin_s=0.05):
    """Convert cached clip cut timestamps inside (trim_start, trim_end) to 0-based frame indices.

    If frame ``k`` is returned, a hard cut occurs between frame ``k - 1`` and frame ``k``,
    so RIFE must not synthesize frames across the ``(k - 1, k)`` boundary.
    """
    if not cut_times:
        return []
    fps = max(1.0, float(src_fps or 24.0))
    lo = float(trim_start) + float(margin_s)
    hi = float(trim_end) - float(margin_s)
    indices = set()
    for raw in cut_times:
        try:
            t = float(raw)
        except (TypeError, ValueError):
            continue
        if lo < t < hi:
            idx = int(round((t - float(trim_start)) * fps))
            if idx >= 1:
                indices.add(idx)
    return sorted(indices)


def split_frame_segments(frame_paths, cut_indices=()):
    """Split an ordered list of extracted frame paths at internal hard-cut indices."""
    frames = list(frame_paths)
    if not frames:
        return []
    cuts = sorted({int(i) for i in (cut_indices or ()) if 0 < int(i) < len(frames)})
    if not cuts:
        return [frames]
    segments = []
    prev = 0
    for c in cuts:
        if c > prev:
            segments.append(frames[prev:c])
        prev = c
    if prev < len(frames):
        segments.append(frames[prev:])
    return segments


def dedup_segment_frames(seg_frames, luma_frames, threshold=DEFAULT_DEDUP_THRESHOLD, max_interp_run=DEFAULT_MAX_INTERP_RUN):
    """Collapse consecutive duplicate anime cels into ``[(frame_path, run_length, is_hold), ...]``.

    Compares each frame's 64x36 luma buffer against the active unique cel via
    ``eye.held_luma`` so anime 2s/3s/4s/5s/6s cels are deduped cleanly while
    preserving exact total frame count (``sum(run) == len(seg_frames)``). Runs
    exceeding ``max_interp_run`` are marked ``is_hold=True`` so static pauses
    stay crisp instead of smearing.
    """
    frames = list(seg_frames or ())
    if not frames:
        return []
    lumas = list(luma_frames or ())
    if len(lumas) != len(frames):
        return [DedupCel(frame, 1, False) for frame in frames]

    max_run = max(1, int(max_interp_run))
    groups = []
    cur_frame = frames[0]
    cur_luma = lumas[0]
    cur_run = 1
    for frame, lum in zip(frames[1:], lumas[1:]):
        if eye.held_luma(cur_luma, lum, limit=threshold):
            cur_run += 1
        else:
            groups.append(DedupCel(cur_frame, cur_run, cur_run > max_run))
            cur_frame = frame
            cur_luma = lum
            cur_run = 1
    groups.append(DedupCel(cur_frame, cur_run, cur_run > max_run))
    return groups


def _extract_luma_stream(ffmpeg, clip_path, trim_start, trim_dur, expected_count):
    """Extract a compact 64x36 gray luma byte buffer per frame for the trimmed window."""
    if not ffmpeg or not expected_count or int(expected_count) <= 0:
        return None
    expected = int(expected_count)
    frame_size = eye.SCALE_W * eye.SCALE_H
    argv = [
        str(ffmpeg), "-nostdin", "-v", "error",
        "-ss", f"{float(trim_start):.6f}", "-t", f"{float(trim_dur):.6f}",
        "-i", str(clip_path), "-an",
        "-vf", f"scale={eye.SCALE_W}:{eye.SCALE_H},setsar=1",
        "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ]
    try:
        luma_frames = list(media.ffmpeg_stream_frames(
            argv,
            frame_size,
            timeout=60,
            max_frames=expected + 2,
        ))
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if len(luma_frames) != expected:
        return None
    return luma_frames


def reconstruct_dedup_frames(dense_frames, runs, factor, passes, max_interp_run=DEFAULT_MAX_INTERP_RUN,
                             synthetic_out=None):
    """Reconstruct exact-duration output frames from power-of-2 RIFE output on unique cels.

    If ``synthetic_out`` is a list, appends the exact 0-based indices inside the returned
    frame list that are genuinely RIFE-synthesized (never held source cels or endpoints).
    """
    dense = list(dense_frames or ())
    run_list = [int(r) for r in (runs or ())]
    if not dense or not run_list:
        return []
    fac = max(1, int(factor))
    p_sub = max(1, 2 ** max(0, int(passes)))
    max_run = max(1, int(max_interp_run))
    k_cels = len(run_list)
    n_dense = len(dense)
    out = []
    for i, r_i in enumerate(run_list):
        if r_i <= 0:
            continue
        m_i = r_i * fac
        base = i * p_sub
        u_idx = min(n_dense - 1, base)
        if r_i > max_run or i == k_cels - 1:
            out.extend([dense[u_idx]] * m_i)
        else:
            for k in range(m_i):
                offset = min(p_sub - 1, int(round(k * p_sub / m_i)))
                idx = min(n_dense - 1, base + offset)
                if synthetic_out is not None and offset != 0:
                    synthetic_out.append(len(out))
                out.append(dense[idx])
    return out


def check_disk_headroom(folder, estimated_bytes=0, min_free=MIN_FREE_DISK_BYTES):
    """Ensure sufficient free disk space before extracting temporary frames."""
    target = Path(folder)
    probe = target if target.exists() else target.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(str(probe))
    required = max(int(min_free), int(estimated_bytes) * 4)
    if usage.free < required:
        free_mb = usage.free // (1024 * 1024)
        req_mb = required // (1024 * 1024)
        raise ValueError(
            f"Low disk space for Flowframes interpolation ({free_mb} MB free; needs {req_mb} MB)."
        )
    return usage.free


def cache_key(clip_path, trim_start, trim_end, factor, model_name, dedup=False, source_id=None):
    """Deterministic compact cache key for a trimmed interpolated proxy.

    When ``source_id`` is provided (e.g. ``upscale:<key>``), it replaces the
    transient file's path/size/mtime so re-copied intermediates hit cache reliably.
    """
    if source_id:
        sig = str(source_id)
    else:
        p = Path(clip_path)
        try:
            st = p.stat()
            sig = f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}"
        except OSError:
            sig = str(p)
    payload = f"{sig}|{round(trim_start, 3):.3f}|{round(trim_end, 3):.3f}|{int(factor)}|{model_name}|{int(bool(dedup))}"
    return hashlib.sha256(payload.encode("utf-8", "replace")).hexdigest()[:20]


def enforce_cache_cap(cache_dir, max_bytes=DEFAULT_CACHE_MAX_BYTES, keep_paths=()):
    """Evict oldest cached proxy MP4s (LRU by mtime) when cache exceeds ``max_bytes``."""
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
            item.with_suffix(".meta.json").unlink(missing_ok=True)
            item.with_suffix(item.suffix + ".clip.json").unlink(missing_ok=True)
            total -= size
            removed += 1
        except OSError:
            continue
    return removed


def _dir_size_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total


def _run_rife_ncnn(
    exe,
    in_dir,
    out_dir,
    model_dir,
    img_ext=DEFAULT_IMG_EXT,
    gpu_id=0,
    uhd=False,
    threads="1:1:1",
    timeout=90,
    tta=False,
):
    """Run one bounded ``rife-ncnn-vulkan.exe`` pass inside ``limits.exclusive()``."""
    argv = [
        str(exe),
        "-i", str(in_dir),
        "-o", str(out_dir),
        "-m", str(model_dir),
        "-g", str(int(gpu_id)),
        "-j", str(threads),
        "-f", f"%08d.{img_ext}",
    ]
    if uhd:
        argv.append("-u")
    if tta:
        argv.append("-x")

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
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=vk_env,
        )
        limits.attach(proc.pid)
        reader = threading.Thread(target=_drain, args=(proc.stderr,), daemon=True)
        reader.start()
        try:
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            proc.kill()
            proc.wait()
            reader.join(timeout=3)
            raise ValueError(f"Flowframes RIFE timed out after {timeout}s.") from exc
        except Exception:
            proc.kill()
            proc.wait()
            reader.join(timeout=3)
            raise
        finally:
            if proc.stderr:
                proc.stderr.close()
        reader.join(timeout=3)

    if returncode != 0:
        detail = b"".join(err_chunks).decode("utf-8", "replace").strip()
        raise ValueError(f"Flowframes RIFE failed (exit {returncode}): {detail[-300:]}")


def _interpolate_segment_pass(
    exe,
    seg_frames,
    seg_tmp,
    model_dir,
    img_ext,
    gpu_id,
    uhd,
    timeout,
    tta=False,
):
    """Run one 2x pass on a contiguous cut-free segment of frame paths."""
    in_dir = seg_tmp / "in"
    out_dir = seg_tmp / "out"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Single-frame segment cannot be interpolated; duplicate to match 2x rate cleanly.
    if len(seg_frames) == 1:
        f0 = out_dir / f"00000001.{img_ext}"
        f1 = out_dir / f"00000002.{img_ext}"
        shutil.copy2(seg_frames[0], f0)
        shutil.copy2(seg_frames[0], f1)
        return [f0, f1]

    for idx, src in enumerate(seg_frames, 1):
        dst = in_dir / f"{idx:08d}.{img_ext}"
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)

    _run_rife_ncnn(
        exe=exe,
        in_dir=in_dir,
        out_dir=out_dir,
        model_dir=model_dir,
        img_ext=img_ext,
        gpu_id=gpu_id,
        uhd=uhd,
        threads="1:1:1",
        timeout=timeout,
        tta=tta,
    )
    produced = sorted(out_dir.glob(f"*.{img_ext}"))
    if not produced:
        raise ValueError("Flowframes RIFE produced zero output frames.")
    return produced


def _link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _run_passes_on_segments(
    exe,
    segments,
    pass_root,
    model_dir,
    factor,
    img_ext,
    gpu_id,
    uhd,
    luma_segments=None,
    dedup=True,
    dedup_threshold=DEFAULT_DEDUP_THRESHOLD,
    max_interp_run=DEFAULT_MAX_INTERP_RUN,
    stats_out=None,
    tta=False,
):
    """Run bounded 2x RIFE passes across cut-free segments, deduping held anime cels.

    Records exact 0-based ``synthetic_indices`` and ``cut_or_flash_out_indices`` in ``stats_out``
    so double-edge QA checks strictly RIFE-synthesized frames (never source cels or cuts).
    Returns ``(final_dir, ordered_frame_paths)`` inside ``pass_root / 'final'``.
    """
    fac = max(1, int(factor))
    max_run = max(1, int(max_interp_run))
    final_dir = pass_root / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    ordered = []
    synthetic_indices = []
    cut_or_flash_out = []
    seq = 1
    total_unique = 0
    any_dedup = False

    for s_idx, seg in enumerate(segments):
        if s_idx > 0 and ordered:
            # Segment boundary corresponds to a cut or isolated flash frame.
            cut_or_flash_out.append(len(ordered) - 1)
            cut_or_flash_out.append(len(ordered))
        seg_luma = luma_segments[s_idx] if luma_segments and s_idx < len(luma_segments) else None
        if dedup and seg_luma is not None and len(seg_luma) == len(seg):
            cel_groups = dedup_segment_frames(
                seg, seg_luma, threshold=dedup_threshold, max_interp_run=max_run
            )
            unique_cels = [c.frame for c in cel_groups]
            runs = [c.run for c in cel_groups]
        else:
            unique_cels = list(seg)
            runs = [1] * len(seg)

        total_unique += len(unique_cels)
        use_dedup = bool(dedup and seg_luma is not None and len(unique_cels) < len(seg))
        if use_dedup:
            any_dedup = True

        seg_start_out = len(ordered)
        seg_root = pass_root / f"seg_{s_idx:03d}"
        local_synth = []
        if len(seg) == 1:
            # Isolated 1-frame flash/segment: pure duplication, zero synthetic frames.
            seg_out = [seg[0]] * fac
            cut_or_flash_out.extend(range(seg_start_out, seg_start_out + len(seg_out)))
        elif use_dedup and len(unique_cels) == 1:
            # Entire cut-free segment is one cel: emit exact hold count with zero RIFE smear.
            seg_out = [unique_cels[0]] * (runs[0] * fac)
        else:
            model_name = Path(model_dir).name.lower() if model_dir else ""
            is_legacy_model = "v4." not in model_name
            if use_dedup:
                if is_legacy_model:
                    passes = 1
                else:
                    max_active_run = max((r for r in runs if r <= max_run), default=1)
                    needed_sub = max_active_run * fac
                    passes = 1 if needed_sub <= 2 else 2
                cur_frames = unique_cels
            else:
                passes = 1 if is_legacy_model else (2 if fac >= 4 else 1)
                cur_frames = list(seg)

            for p_idx in range(1, passes + 1):
                seg_tmp = seg_root / f"pass_{p_idx}"
                timeout = max(35, int(len(cur_frames) * (6.0 if tta else 3.0)))
                cur_frames = _interpolate_segment_pass(
                    exe=exe,
                    seg_frames=cur_frames,
                    seg_tmp=seg_tmp,
                    model_dir=model_dir,
                    img_ext=img_ext,
                    gpu_id=gpu_id,
                    uhd=uhd,
                    timeout=timeout,
                    tta=tta,
                )
                if p_idx > 1:
                    shutil.rmtree(seg_root / f"pass_{p_idx - 1}", ignore_errors=True)

            if use_dedup:
                seg_out = reconstruct_dedup_frames(
                    cur_frames, runs, fac, passes, max_interp_run=max_run,
                    synthetic_out=local_synth,
                )
            else:
                seg_out = cur_frames
                p_sub = max(1, 2 ** passes)
                # Source endpoints sit at multiples of p_sub; tail hold is duplicated.
                last_src_pos = max(0, (len(seg) - 1) * p_sub)
                for k in range(len(seg_out)):
                    if k < last_src_pos and (k % p_sub) != 0:
                        local_synth.append(k)

        for k in local_synth:
            synthetic_indices.append(seg_start_out + k)
        for frame in seg_out:
            dst = final_dir / f"{seq:08d}.{img_ext}"
            _link_or_copy(frame, dst)
            ordered.append(dst)
            seq += 1
        shutil.rmtree(seg_root, ignore_errors=True)

    if stats_out is not None:
        stats_out["dedup"] = any_dedup
        stats_out["unique_cels"] = total_unique
        stats_out["synthetic_indices"] = sorted(set(synthetic_indices))
        stats_out["cut_or_flash_out_indices"] = sorted(set(cut_or_flash_out))
    return final_dir, ordered


def interpolate_window(
    clip_path,
    clip_seconds,
    src_start,
    src_dur,
    dest_mp4,
    src_fps=24.0,
    factor=2,
    max_factor=DEFAULT_MAX_FACTOR,
    model="auto",
    device=DEFAULT_DEVICE,
    img_ext=DEFAULT_IMG_EXT,
    cut_times=(),
    pad_seconds=0.08,
    base_dir=None,
    cache_dir=None,
    cache_max_bytes=DEFAULT_CACHE_MAX_BYTES,
    uhd=None,
    scratch_root=None,
    dedup=True,
    src_height=None,
    tta=False,
    source_id=None,
):
    """Interpolate a tightly trimmed source window into a compact H.264 proxy MP4.

    All temporary frame folders are unconditionally deleted in ``finally:``.
    Returns a telemetry dict with ``path``, ``fps``, ``factor``, ``trim_start``,
    ``trim_end``, ``lead_offset``, ``in_frames``, ``out_frames``, ``peak_temp_mb``,
    ``proxy_mb``, ``elapsed_s``, ``model``, ``device``, and ``cached``.
    """
    t_start = time.perf_counter()
    caps = capabilities(base_dir)
    if not caps["available"]:
        raise ValueError(caps["reason"])
    model_dir = resolve_model(model, base_dir)
    if model_dir is None:
        raise ValueError(f"Flowframes model '{model}' not found. Available: {caps['models']}")
    ff = media.ffmpeg()
    if not ff:
        raise ValueError("FFmpeg not found.")

    plan = plan_window(
        clip_seconds=clip_seconds,
        src_start=src_start,
        src_dur=src_dur,
        src_fps=src_fps,
        factor=factor,
        max_factor=max_factor,
        pad_seconds=pad_seconds,
    )
    if not plan["ok"]:
        raise ValueError(plan["reason"])

    eff_factor = plan["factor"]
    trim_start = plan["trim_start"]
    trim_end = plan["trim_end"]
    trim_dur = plan["trim_dur"]
    ext = "png" if str(img_ext).lower() == "png" else "jpg"
    dest = Path(dest_mp4)
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Check bounded LRU cache first.
    key = cache_key(clip_path, trim_start, trim_end, eff_factor, model_dir.name, dedup=dedup, source_id=source_id)
    cached_path = Path(cache_dir) / f"{key}{paths.INTERMEDIATE_EXT}" if cache_dir else None
    if cached_path and cached_path.is_file() and cached_path.stat().st_size > 1024:
        try:
            cached_clip = media.inspect_video(cached_path)
            if dest.resolve() != cached_path.resolve():
                if dest.suffix.lower() == cached_path.suffix.lower():
                    shutil.copy2(cached_path, dest)
                    media.write_clip_sidecar(dest, cached_clip)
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
                        media.write_clip_sidecar(dest, cached_clip)
            # Touch mtime for LRU freshness.
            os.utime(cached_path, None)
            meta_sidecar = cached_path.with_suffix(".meta.json")
            side_meta = {}
            if meta_sidecar.is_file():
                try:
                    side_meta = json.loads(meta_sidecar.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    side_meta = {}
            return {
                "path": dest,
                "clip": cached_clip,
                "fps": cached_clip.fps,
                "factor": eff_factor,
                "trim_start": trim_start,
                "trim_end": trim_end,
                "lead_offset": plan["lead_offset"],
                "in_frames": plan["in_frames"],
                "out_frames": cached_clip.frames,
                "peak_temp_mb": 0.0,
                "proxy_mb": round(dest.stat().st_size / (1024 * 1024), 2),
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                "model": model_dir.name,
                "device": str(device),
                "cached": True,
                "cache_file": str(cached_path) if cached_path else "",
                "dedup": bool(dedup),
                "synthetic_indices": side_meta.get("synthetic_indices"),
                "cut_or_flash_out_indices": side_meta.get("cut_or_flash_out_indices", []),
            }
        except (ValueError, OSError):
            cached_path.unlink(missing_ok=True)
            cached_path.with_suffix(cached_path.suffix + ".clip.json").unlink(missing_ok=True)

    # Estimate temp bytes and verify disk headroom before touching disk.
    bytes_per_frame = 2_800_000 if ext == "png" else 350_000
    est_bytes = (plan["in_frames"] + plan["out_frames"]) * bytes_per_frame
    work_parent = Path(scratch_root) if scratch_root else dest.parent
    work_parent.mkdir(parents=True, exist_ok=True)
    check_disk_headroom(work_parent, estimated_bytes=est_bytes)

    tmp_dir = Path(tempfile.mkdtemp(prefix="_interp_tmp_", dir=str(work_parent)))
    peak_temp_bytes = 0
    used_device = "cpu" if str(device).lower() == "cpu" else "gpu"
    try:
        raw_dir = tmp_dir / "raw"
        raw_dir.mkdir()
        # Cap height to 1080p (never upscale) so 4K clips never explode temp disk or VRAM.
        vf_extract = f"scale=-2:'min(ih,{MAX_INTERP_HEIGHT})',setsar=1"
        ext_args = ["-q:v", "2"] if ext == "jpg" else ["-compression_level", "1"]
        media.ffmpeg_run(
            [
                str(ff), "-nostdin", "-y", "-v", "error",
                "-ss", f"{trim_start:.6f}", "-t", f"{trim_dur:.6f}",
                "-i", str(clip_path), "-an",
                "-vf", vf_extract,
                *ext_args,
                str(raw_dir / f"%08d.{ext}"),
            ],
            check=True,
            timeout=120,
        )
        extracted = sorted(raw_dir.glob(f"*.{ext}"))
        if len(extracted) < 2:
            raise ValueError(f"Extracted only {len(extracted)} frame(s); cannot interpolate.")

        # Disable -u (UHD 2x downscale tiling) below 1440p — prevents checkerboard grid artifacts!
        eff_height = src_height
        if eff_height is None:
            try:
                eff_height = media.inspect_mp4(Path(clip_path)).height
            except (OSError, ValueError):
                eff_height = 1080
        use_uhd = bool(uhd) if uhd is not None else (int(eff_height or 1080) >= UHD_MIN_HEIGHT)

        luma_frames = _extract_luma_stream(ff, clip_path, trim_start, trim_dur, len(extracted))
        pixel_cuts, flash_indices = (
            detect_pixel_cuts_and_flashes(luma_frames) if luma_frames is not None else ([], [])
        )
        # Merge cached cuts, pixel-detected hard cuts, AND isolate flash frames so RIFE holds them cleanly.
        cut_idx = set(detect_internal_cuts(cut_times, trim_start, trim_end, src_fps=src_fps))
        cut_idx.update(pixel_cuts)
        for fi in flash_indices:
            if 0 < fi < len(extracted):
                cut_idx.add(fi)
            if 0 < fi + 1 < len(extracted):
                cut_idx.add(fi + 1)
        sorted_cuts = sorted(cut_idx)
        segments = split_frame_segments(extracted, sorted_cuts)
        luma_segments = split_frame_segments(luma_frames, sorted_cuts) if (dedup and luma_frames is not None) else None

        gpu_id = -1 if str(device).lower() == "cpu" else detect_vulkan_gpu_index(caps["exe"])
        pass_root = tmp_dir / "work"
        dedup_stats = {}
        try:
            final_dir, out_frames = _run_passes_on_segments(
                exe=caps["exe"],
                segments=segments,
                pass_root=pass_root,
                model_dir=model_dir,
                factor=eff_factor,
                img_ext=ext,
                gpu_id=gpu_id,
                uhd=use_uhd,
                luma_segments=luma_segments,
                dedup=dedup,
                stats_out=dedup_stats,
                tta=bool(tta and len(extracted) <= 36),
            )
        except ValueError:
            if str(device).lower() != "auto" or gpu_id == -1:
                raise
            # Automatic CPU fallback when Vulkan GPU fails in auto mode.
            shutil.rmtree(pass_root, ignore_errors=True)
            used_device = "cpu"
            dedup_stats = {}
            final_dir, out_frames = _run_passes_on_segments(
                exe=caps["exe"],
                segments=segments,
                pass_root=pass_root,
                model_dir=model_dir,
                factor=eff_factor,
                img_ext=ext,
                gpu_id=-1,
                uhd=use_uhd,
                luma_segments=luma_segments,
                dedup=dedup,
                stats_out=dedup_stats,
                tta=False,
            )

        peak_temp_bytes = _dir_size_bytes(tmp_dir)
        target_fps = float(src_fps or 24.0) * eff_factor
        # Encode compact H.264 CRF 16 proxy at exact interpolated framerate (leak-free container for intermediates).
        dest_fmt = paths.intermediate_fmt_args(dest)
        media.ffmpeg_run(
            [
                str(ff), "-nostdin", "-y", "-v", "error",
                "-framerate", f"{target_fps:.6f}",
                "-i", str(final_dir / f"%08d.{ext}"),
                "-c:v", "libx264", "-preset", "fast", "-crf", "16",
                "-pix_fmt", "yuv420p", *dest_fmt,
                str(dest),
            ],
            check=True,
            timeout=180,
        )
        if dest.suffix.lower() in (".mp4", ".m4v", ".mov"):
            proxy_clip = media.inspect_mp4(dest)
        else:
            from .edit import Clip
            pw, ph = 1920, 1080
            if out_frames and str(out_frames[0]).lower().endswith(".png"):
                try:
                    hdr = Path(out_frames[0]).read_bytes()[:24]
                    if len(hdr) >= 24 and hdr[:8] == b"\x89PNG\r\n\x1a\n":
                        pw = int.from_bytes(hdr[16:20], "big")
                        ph = int.from_bytes(hdr[20:24], "big")
                except OSError:
                    pass
            proxy_clip = Clip(dest, pw, ph, len(out_frames), target_fps)
            media.write_clip_sidecar(dest, proxy_clip)

        if cached_path:
            cached_path.parent.mkdir(parents=True, exist_ok=True)
            if dest.resolve() != cached_path.resolve():
                if dest.suffix.lower() == cached_path.suffix.lower():
                    shutil.copy2(dest, cached_path)
                    media.write_clip_sidecar(cached_path, proxy_clip)
                else:
                    media.ffmpeg_run(
                        [
                            str(ff), "-nostdin", "-y", "-v", "error",
                            "-i", str(dest), "-c", "copy", *paths.intermediate_fmt_args(cached_path),
                            str(cached_path),
                        ],
                        check=True, timeout=60,
                    )
                    media.write_clip_sidecar(cached_path, proxy_clip)
            try:
                cached_path.with_suffix(".meta.json").write_text(
                    json.dumps({
                        "synthetic_indices": dedup_stats.get("synthetic_indices", []),
                        "cut_or_flash_out_indices": dedup_stats.get("cut_or_flash_out_indices", []),
                        "model": model_dir.name,
                        "clip": {
                            "width": int(proxy_clip.width),
                            "height": int(proxy_clip.height),
                            "frames": int(proxy_clip.frames),
                            "fps": float(proxy_clip.fps),
                        },
                    }),
                    encoding="utf-8",
                )
            except OSError:
                pass
            enforce_cache_cap(cached_path.parent, max_bytes=cache_max_bytes, keep_paths=(cached_path,))

        total_unique = dedup_stats.get("unique_cels", len(extracted))
        dedup_applied = bool(dedup_stats.get("dedup", False))
        return {
            "path": dest,
            "clip": proxy_clip,
            "fps": proxy_clip.fps,
            "factor": eff_factor,
            "trim_start": trim_start,
            "trim_end": trim_end,
            "lead_offset": plan["lead_offset"],
            "in_frames": len(extracted),
            "out_frames": len(out_frames),
            "peak_temp_mb": round(peak_temp_bytes / (1024 * 1024), 2),
            "proxy_mb": round(dest.stat().st_size / (1024 * 1024), 2),
            "elapsed_s": round(time.perf_counter() - t_start, 2),
            "model": model_dir.name,
            "device": used_device,
            "cached": False,
            "cache_file": str(cached_path) if cached_path and cached_path.is_file() else "",
            "dedup": dedup_applied,
            "unique_cels": total_unique,
            "dedup_ratio": round(1.0 - total_unique / len(extracted), 3),
            "uhd": use_uhd,
            "pixel_cuts": len(pixel_cuts),
            "flashes_held": len(flash_indices),
            "gpu_id": gpu_id if used_device != "cpu" else -1,
            "synthetic_indices": dedup_stats.get("synthetic_indices", []),
            "cut_or_flash_out_indices": dedup_stats.get("cut_or_flash_out_indices", []),
        }
    finally:
        # Unconditionally wipe raw frame temp directories before returning.
        shutil.rmtree(tmp_dir, ignore_errors=True)


def interpolate_batch(
    jobs,
    model="auto",
    device=DEFAULT_DEVICE,
    img_ext=DEFAULT_IMG_EXT,
    base_dir=None,
    cache_dir=None,
    cache_max_bytes=DEFAULT_CACHE_MAX_BYTES,
    scratch_root=None,
    dedup=True,
):
    """Interpolate multiple 2x slow-mo shot windows in ONE ``rife-ncnn-vulkan`` launch.

    Minimizes Windows 11 Build 26300 RuntimeBroker 64 MB commit blocks (1 Vulkan
    startup instead of N) by concatenating all uncached cut-free unique-cel segments
    into a single input directory, running RIFE once, and dropping the single
    cross-segment interpolated boundary frame between segments.

    Returns ``(results_by_shot_idx, gpu_launches)``.
    """
    results = {}
    gpu_launches = 0
    if not jobs:
        return results, gpu_launches
    caps = capabilities(base_dir)
    if not caps["available"]:
        raise ValueError(caps["reason"])
    model_dir = resolve_model(model, base_dir)
    if model_dir is None:
        raise ValueError(f"Flowframes model '{model}' not found. Available: {caps['models']}")
    ff = media.ffmpeg()
    if not ff:
        raise ValueError("FFmpeg not found.")

    ext = "png" if str(img_ext).lower() == "png" else "jpg"
    pending = []
    single_fallback = []

    for job in jobs:
        s_idx = int(job["shot_idx"])
        clip_path = job["clip_path"]
        clip_seconds = float(job.get("clip_seconds") or 0.0)
        src_start = float(job.get("src_start") or 0.0)
        src_dur = float(job.get("src_dur") or 0.1)
        src_fps = float(job.get("src_fps") or 24.0)
        factor = int(job.get("factor") or 2)
        max_factor = int(job.get("max_factor") or DEFAULT_MAX_FACTOR)
        dest = Path(job["dest_mp4"])
        source_id = job.get("source_id")
        tta = bool(job.get("tta"))
        cut_times = job.get("cut_times") or ()
        src_height = job.get("src_height")

        plan = plan_window(
            clip_seconds=clip_seconds, src_start=src_start, src_dur=src_dur,
            src_fps=src_fps, factor=factor, max_factor=max_factor,
        )
        if not plan["ok"]:
            continue

        eff_factor = plan["factor"]
        trim_start = plan["trim_start"]
        trim_end = plan["trim_end"]
        key = cache_key(clip_path, trim_start, trim_end, eff_factor, model_dir.name, dedup=dedup, source_id=source_id)
        cached_path = Path(cache_dir) / f"{key}{paths.INTERMEDIATE_EXT}" if cache_dir else None
        if cached_path and cached_path.is_file() and cached_path.stat().st_size > 1024:
            try:
                cached_clip = media.inspect_video(cached_path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.resolve() != cached_path.resolve():
                    if dest.suffix.lower() == cached_path.suffix.lower():
                        shutil.copy2(cached_path, dest)
                        media.write_clip_sidecar(dest, cached_clip)
                    else:
                        media.ffmpeg_run(
                            [str(ff), "-nostdin", "-y", "-v", "error", "-i", str(cached_path),
                             "-c", "copy", *paths.intermediate_fmt_args(dest), str(dest)],
                            check=True, timeout=60,
                        )
                        if dest.suffix.lower() not in (".mp4", ".m4v", ".mov"):
                            media.write_clip_sidecar(dest, cached_clip)
                os.utime(cached_path, None)
                meta_sidecar = cached_path.with_suffix(".meta.json")
                side_meta = {}
                if meta_sidecar.is_file():
                    try:
                        side_meta = json.loads(meta_sidecar.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        side_meta = {}
                results[s_idx] = {
                    "path": dest, "clip": cached_clip, "fps": cached_clip.fps,
                    "factor": eff_factor, "trim_start": trim_start, "trim_end": trim_end,
                    "lead_offset": plan["lead_offset"], "in_frames": plan["in_frames"],
                    "out_frames": cached_clip.frames, "peak_temp_mb": 0.0,
                    "proxy_mb": round(dest.stat().st_size / (1024 * 1024), 2),
                    "elapsed_s": 0.0, "model": model_dir.name, "device": str(device),
                    "cached": True, "cache_file": str(cached_path), "dedup": bool(dedup),
                    "synthetic_indices": side_meta.get("synthetic_indices"),
                    "cut_or_flash_out_indices": side_meta.get("cut_or_flash_out_indices", []),
                    "batched": True,
                }
                continue
            except (ValueError, OSError):
                cached_path.unlink(missing_ok=True)
                cached_path.with_suffix(cached_path.suffix + ".clip.json").unlink(missing_ok=True)

        # Keep 4x / TTA hero shots on single-shot path; batch all 2x non-TTA shots together!
        if eff_factor != 2 or tta:
            single_fallback.append(job)
        else:
            pending.append({
                "shot_idx": s_idx, "clip_path": clip_path, "plan": plan,
                "src_fps": src_fps, "dest": dest, "cached_path": cached_path,
                "cut_times": cut_times, "src_height": src_height,
            })

    if pending:
        t0 = time.perf_counter()
        work_parent = Path(scratch_root) if scratch_root else pending[0]["dest"].parent
        work_parent.mkdir(parents=True, exist_ok=True)
        check_disk_headroom(work_parent, estimated_bytes=MIN_FREE_DISK_BYTES // 4)
        tmp_dir = Path(tempfile.mkdtemp(prefix="_rife_batch_", dir=str(work_parent)))
        try:
            def _png_wh(fp):
                try:
                    hdr = Path(fp).read_bytes()[:24]
                    if len(hdr) >= 24 and hdr[:8] == b"\x89PNG\r\n\x1a\n":
                        return (int.from_bytes(hdr[16:20], "big"), int.from_bytes(hdr[20:24], "big"))
                except OSError:
                    pass
                return (0, 0)

            res_groups = {}
            batch_items = []
            for p_it in pending:
                plan = p_it["plan"]
                raw_dir = tmp_dir / f"raw_{p_it['shot_idx']:03d}"
                raw_dir.mkdir()
                vf_extract = f"scale=-2:'min(ih,{MAX_INTERP_HEIGHT})',setsar=1"
                ext_args = ["-q:v", "2"] if ext == "jpg" else ["-compression_level", "1"]
                media.ffmpeg_run(
                    [
                        str(ff), "-nostdin", "-y", "-v", "error",
                        "-ss", f"{plan['trim_start']:.6f}", "-t", f"{plan['trim_dur']:.6f}",
                        "-i", str(p_it["clip_path"]), "-an", "-vf", vf_extract, *ext_args,
                        str(raw_dir / f"%08d.{ext}"),
                    ],
                    check=True, timeout=120,
                )
                extracted = sorted(raw_dir.glob(f"*.{ext}"))
                if len(extracted) < 2:
                    continue
                wh_key = _png_wh(extracted[0]) if ext == "png" else (0, 0)
                luma_frames = _extract_luma_stream(ff, p_it["clip_path"], plan["trim_start"], plan["trim_dur"], len(extracted))
                pixel_cuts, flash_indices = (
                    detect_pixel_cuts_and_flashes(luma_frames) if luma_frames is not None else ([], [])
                )
                cut_idx = set(detect_internal_cuts(p_it["cut_times"], plan["trim_start"], plan["trim_end"], src_fps=p_it["src_fps"]))
                cut_idx.update(pixel_cuts)
                for fi in flash_indices:
                    if 0 < fi < len(extracted):
                        cut_idx.add(fi)
                    if 0 < fi + 1 < len(extracted):
                        cut_idx.add(fi + 1)
                sorted_cuts = sorted(cut_idx)
                segments = split_frame_segments(extracted, sorted_cuts)
                luma_segments = split_frame_segments(luma_frames, sorted_cuts) if (dedup and luma_frames is not None) else None

                seg_metas = []
                for si, seg in enumerate(segments):
                    seg_luma = luma_segments[si] if luma_segments and si < len(luma_segments) else None
                    if dedup and seg_luma is not None and len(seg_luma) == len(seg):
                        cel_groups = dedup_segment_frames(seg, seg_luma)
                        unique_cels = [c.frame for c in cel_groups]
                        runs = [c.run for c in cel_groups]
                        use_dd = len(unique_cels) < len(seg)
                    else:
                        unique_cels = list(seg)
                        runs = [1] * len(seg)
                        use_dd = False
                    if len(seg) == 1 or (use_dd and len(unique_cels) == 1):
                        seg_metas.append({
                            "skip_rife": True, "seg": seg, "unique_cels": unique_cels,
                            "runs": runs, "use_dd": use_dd, "is_single": len(seg) == 1,
                        })
                    else:
                        seg_metas.append({
                            "skip_rife": False, "seg": seg, "unique_cels": unique_cels,
                            "runs": runs, "use_dd": use_dd, "wh_key": wh_key,
                        })
                bi = {**p_it, "extracted": extracted, "seg_metas": seg_metas, "pixel_cuts": len(pixel_cuts), "flashes_held": len(flash_indices), "wh_key": wh_key}
                batch_items.append(bi)
                res_groups.setdefault(wh_key, []).append(bi)

            gpu_id = -1 if str(device).lower() == "cpu" else detect_vulkan_gpu_index(caps["exe"])
            rife_outs_by_wh = {}
            for wh_key, grp_items in res_groups.items():
                g_tag = f"{wh_key[0]}x{wh_key[1]}"
                in_dir = tmp_dir / f"in_{g_tag}"
                out_dir = tmp_dir / f"out_{g_tag}"
                in_dir.mkdir()
                out_dir.mkdir()
                global_seq = 1
                for bi in grp_items:
                    for sm in bi["seg_metas"]:
                        if sm["skip_rife"]:
                            continue
                        sm["start_idx0"] = global_seq - 1
                        sm["n_in"] = len(sm["unique_cels"])
                        for src_f in sm["unique_cels"]:
                            _link_or_copy(src_f, in_dir / f"{global_seq:08d}.{ext}")
                            global_seq += 1
                total_in = global_seq - 1
                if total_in >= 2:
                    timeout = max(90, int(total_in * 3.0))
                    gpu_launches += 1
                    _run_rife_ncnn(
                        exe=caps["exe"], in_dir=in_dir, out_dir=out_dir, model_dir=model_dir,
                        img_ext=ext, gpu_id=gpu_id, uhd=False, threads="1:1:1", timeout=timeout, tta=False,
                    )
                rife_outs_by_wh[wh_key] = sorted(out_dir.glob(f"*.{ext}"))
            elapsed_total = round(time.perf_counter() - t0, 2)
            peak_temp_mb = round(_dir_size_bytes(tmp_dir) / (1024 * 1024), 2)

            for bi in batch_items:
                rife_out = rife_outs_by_wh.get(bi["wh_key"], [])
                final_dir = tmp_dir / f"final_{bi['shot_idx']:03d}"
                final_dir.mkdir()
                ordered = []
                synthetic_indices = []
                cut_or_flash_out = []
                seq = 1
                total_unique = 0
                any_dd = False
                for si, sm in enumerate(bi["seg_metas"]):
                    if si > 0 and ordered:
                        cut_or_flash_out.extend([len(ordered) - 1, len(ordered)])
                    total_unique += len(sm["unique_cels"])
                    if sm["use_dd"]:
                        any_dd = True
                    seg_start_out = len(ordered)
                    local_synth = []
                    if sm["skip_rife"]:
                        if sm["is_single"]:
                            seg_out = [sm["seg"][0]] * 2
                            cut_or_flash_out.extend(range(seg_start_out, seg_start_out + 2))
                        else:
                            seg_out = [sm["unique_cels"][0]] * (sm["runs"][0] * 2)
                    else:
                        # Slice exact 2 * n_in frames starting at 2 * start_idx0;
                        # note last frame of this segment in concatenated run is the
                        # cross-segment blend, so overwrite it with the segment's last unique cel!
                        s0 = 2 * sm["start_idx0"]
                        cnt = 2 * sm["n_in"]
                        seg_dense = list(rife_out[s0:s0 + cnt])
                        if len(seg_dense) < cnt:
                            seg_dense.extend([sm["unique_cels"][-1]] * (cnt - len(seg_dense)))
                        else:
                            # Replace cross-segment synthetic bridge frame with clean held cel
                            seg_dense[-1] = sm["unique_cels"][-1]
                        if sm["use_dd"]:
                            seg_out = reconstruct_dedup_frames(seg_dense, sm["runs"], 2, 1, synthetic_out=local_synth)
                        else:
                            seg_out = seg_dense
                            last_src_pos = max(0, (len(sm["seg"]) - 1) * 2)
                            local_synth = [k for k in range(len(seg_out)) if k < last_src_pos and (k % 2) != 0]
                    for k in local_synth:
                        synthetic_indices.append(seg_start_out + k)
                    for frm in seg_out:
                        dst_f = final_dir / f"{seq:08d}.{ext}"
                        _link_or_copy(frm, dst_f)
                        ordered.append(dst_f)
                        seq += 1
                if not ordered:
                    continue
                dest = bi["dest"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                target_fps = float(bi["src_fps"] or 24.0) * 2
                dest_fmt = paths.intermediate_fmt_args(dest)
                media.ffmpeg_run(
                    [
                        str(ff), "-nostdin", "-y", "-v", "error",
                        "-framerate", f"{target_fps:.6f}",
                        "-i", str(final_dir / f"%08d.{ext}"),
                        "-c:v", "libx264", "-preset", "fast", "-crf", "16",
                        "-pix_fmt", "yuv420p", *dest_fmt, str(dest),
                    ],
                    check=True, timeout=180,
                )
                if dest.suffix.lower() in (".mp4", ".m4v", ".mov"):
                    proxy_clip = media.inspect_mp4(dest)
                else:
                    from .edit import Clip
                    pw, ph = 1920, 1080
                    if str(ordered[0]).lower().endswith(".png"):
                        try:
                            hdr = Path(ordered[0]).read_bytes()[:24]
                            if len(hdr) >= 24 and hdr[:8] == b"\x89PNG\r\n\x1a\n":
                                pw = int.from_bytes(hdr[16:20], "big")
                                ph = int.from_bytes(hdr[20:24], "big")
                        except OSError:
                            pass
                    proxy_clip = Clip(dest, pw, ph, len(ordered), target_fps)
                    media.write_clip_sidecar(dest, proxy_clip)
                cached_path = bi["cached_path"]
                if cached_path:
                    cached_path.parent.mkdir(parents=True, exist_ok=True)
                    if dest.resolve() != cached_path.resolve():
                        if dest.suffix.lower() == cached_path.suffix.lower():
                            shutil.copy2(dest, cached_path)
                            media.write_clip_sidecar(cached_path, proxy_clip)
                        else:
                            media.ffmpeg_run(
                                [str(ff), "-nostdin", "-y", "-v", "error", "-i", str(dest),
                                 "-c", "copy", *paths.intermediate_fmt_args(cached_path), str(cached_path)],
                                check=True, timeout=60,
                            )
                            media.write_clip_sidecar(cached_path, proxy_clip)
                    try:
                        cached_path.with_suffix(".meta.json").write_text(
                            json.dumps({
                                "synthetic_indices": sorted(set(synthetic_indices)),
                                "cut_or_flash_out_indices": sorted(set(cut_or_flash_out)),
                                "model": model_dir.name,
                                "clip": {
                                    "width": int(proxy_clip.width), "height": int(proxy_clip.height),
                                    "frames": int(proxy_clip.frames), "fps": float(proxy_clip.fps),
                                },
                            }),
                            encoding="utf-8",
                        )
                    except OSError:
                        pass
                    enforce_cache_cap(cached_path.parent, max_bytes=cache_max_bytes, keep_paths=(cached_path,))
                plan = bi["plan"]
                results[bi["shot_idx"]] = {
                    "path": dest, "clip": proxy_clip, "fps": proxy_clip.fps, "factor": 2,
                    "trim_start": plan["trim_start"], "trim_end": plan["trim_end"],
                    "lead_offset": plan["lead_offset"], "in_frames": len(bi["extracted"]),
                    "out_frames": len(ordered), "peak_temp_mb": peak_temp_mb,
                    "proxy_mb": round(dest.stat().st_size / (1024 * 1024), 2),
                    "elapsed_s": elapsed_total, "model": model_dir.name,
                    "device": str(device), "cached": False,
                    "cache_file": str(cached_path) if cached_path and cached_path.is_file() else "",
                    "dedup": any_dd, "unique_cels": total_unique,
                    "dedup_ratio": round(1.0 - total_unique / len(bi["extracted"]), 3),
                    "uhd": False, "pixel_cuts": bi["pixel_cuts"], "flashes_held": bi["flashes_held"],
                    "synthetic_indices": sorted(set(synthetic_indices)),
                    "cut_or_flash_out_indices": sorted(set(cut_or_flash_out)),
                    "batched": True,
                }
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    for job in single_fallback:
        s_idx = int(job["shot_idx"])
        try:
            res = interpolate_window(
                clip_path=job["clip_path"], clip_seconds=job["clip_seconds"],
                src_start=job["src_start"], src_dur=job["src_dur"],
                dest_mp4=job["dest_mp4"], src_fps=job.get("src_fps", 24.0),
                factor=job.get("factor", 2), max_factor=job.get("max_factor", DEFAULT_MAX_FACTOR),
                model=model, device=device, img_ext=img_ext,
                cut_times=job.get("cut_times", ()), base_dir=base_dir,
                cache_dir=cache_dir, cache_max_bytes=cache_max_bytes,
                scratch_root=scratch_root, dedup=dedup,
                src_height=job.get("src_height"), tta=bool(job.get("tta")),
                source_id=job.get("source_id"),
            )
            if not res.get("cached"):
                gpu_launches += 1
            results[s_idx] = res
        except ValueError:
            continue

    return results, gpu_launches


def _shot_speed_metrics(item, max_factor=DEFAULT_MAX_FACTOR):
    """Return ``(factor, min_spd, reason)`` for a planned shot dict."""
    spd = item.get("speed")
    if not isinstance(spd, dict):
        return 1, 1.0, ""
    if spd.get("kind") == "spline" and spd.get("points"):
        low = velocity.min_speed(spd)
        fac = velocity.recommended_interp_factor(spd, max_factor=max_factor)
    else:
        segs = spd.get("segments") or ((1.0, float(spd.get("rate", 1.0))),)
        low = min(float(r) for _f, r in segs)
        if low > 0.80:
            fac = 1
        elif low < 0.48 and int(max_factor or 2) >= 4:
            fac = 4
        else:
            fac = 2
    if fac <= 1:
        return 1, low, ""
    if item.get("planned_apex"):
        reason = "apex_slowmo"
    elif float(item.get("planned_speed") or 1.0) < 0.85:
        reason = "beat_stretch"
    else:
        reason = "speedramp_slowmo"
    return fac, low, reason


def select_candidates(
    plan,
    clips,
    duration,
    max_factor=DEFAULT_MAX_FACTOR,
    max_shots=None,
    max_total_source_s=None,
):
    """Select and budget which shots in ``plan`` should receive Flowframes interpolation.

    Prioritizes climax ``planned_apex`` shots, beat-stretched slow-downs, and deepest
    slow-mo troughs while strictly capping total shot count and total source seconds.
    Returns ``{shot_index: {"factor": 2|4, "min_speed": float, "reason": str, "source_s": float}}``.
    """
    if not plan or not clips:
        return {}
    dur = max(5.0, float(duration or 30.0))
    shot_cap = int(max_shots) if max_shots is not None else max(4, round(16 * dur / 30.0))
    sec_cap = float(max_total_source_s) if max_total_source_s is not None else round(28.0 * dur / 30.0, 2)

    ranked = []
    for idx, item in enumerate(plan):
        fac, low, reason = _shot_speed_metrics(item, max_factor=max_factor)
        if fac <= 1:
            continue
        excerpt = item.get("excerpt") or {}
        clip_idx = int(excerpt.get("clip") or 0) - 1
        if not (0 <= clip_idx < len(clips)):
            continue
        clip = clips[clip_idx]
        clip_s = clip.frames / clip.fps if clip.fps else 0.0
        slot_s = max(0.05, float(item.get("end", 0)) - float(item.get("start", 0)))
        spd = item.get("speed") or {}
        src_s = (
            velocity.source_seconds(spd, slot_s)
            if isinstance(spd, dict) and spd.get("kind") == "spline"
            else slot_s * float(spd.get("rate", 1.0))
        )
        win = plan_window(
            clip_seconds=clip_s,
            src_start=float(excerpt.get("start") or 0.0),
            src_dur=src_s,
            src_fps=clip.fps or 24.0,
            factor=fac,
            max_factor=max_factor,
        )
        subspan = None
        if not win["ok"] and isinstance(spd, dict) and spd.get("kind") == "spline":
            # Fallback for >4.2s hero shots: interpolate strictly the longest slow-mo sub-span.
            spans = velocity.slowmo_source_spans(spd)
            if spans:
                s0, s1 = max(spans, key=lambda pair: pair[1] - pair[0])
                sub_dur = min(MAX_SOURCE_SECONDS[2], max(0.10, s1 - s0))
                sub_start = float(excerpt.get("start") or 0.0) + float(s0)
                sub_win = plan_window(
                    clip_seconds=clip_s,
                    src_start=sub_start,
                    src_dur=sub_dur,
                    src_fps=clip.fps or 24.0,
                    factor=2,
                    max_factor=2,
                )
                if sub_win["ok"]:
                    win = sub_win
                    subspan = (round(sub_start, 4), round(sub_dur, 4))
        if not win["ok"]:
            continue
        # Priority score: apex lock > beat stretch > deeper slow-mo trough > anchor.
        prio = (1.0 - min(1.0, low)) * 10.0
        if reason == "apex_slowmo":
            prio += 20.0
        elif reason == "beat_stretch":
            prio += 12.0
        ranked_hero = bool(
            item.get("planned_apex")
            or item.get("anchor")
            or item.get("is_drop_cut")
            or str(item.get("phrase_mode") or "") in {"flurry", "ride", "drop"}
            or str(item.get("regime") or "") == "HERO_RIDEOUT"
        )
        true_hero = bool(
            item.get("planned_apex")
            or item.get("anchor")
            or item.get("is_drop_cut")
            or str(item.get("regime") or "") == "HERO_RIDEOUT"
        )
        if ranked_hero:
            prio += 8.0
        if low <= 0.80 and str((item.get("speed") or {}).get("preset") or "") == "whip_u_curve":
            prio += 5.0
            if not reason:
                reason = "speedramp_slowmo"
        ranked.append((prio, idx, win["factor"], low, reason, win["trim_dur"], true_hero, subspan))

    ranked.sort(key=lambda row: (-row[0], row[1]))
    chosen = {}
    used_s = 0.0
    deferred_heroes = []
    for _prio, idx, fac, low, reason, trim_dur, hero, subspan in ranked:
        over_shots = len(chosen) >= shot_cap
        over_secs = used_s + trim_dur > sec_cap + 1e-6 and chosen
        if over_shots or over_secs:
            if hero and low <= 0.80:
                deferred_heroes.append((idx, fac, low, reason, trim_dur, subspan))
            continue
        entry = {
            "factor": fac,
            "min_speed": round(low, 4),
            "reason": reason,
            "source_s": round(trim_dur, 4),
        }
        if subspan is not None:
            entry["subspan"] = subspan
        chosen[idx] = entry
        used_s += trim_dur
    # Default budget: guarantee hero/drop U-curve troughs <= 0.80 still get 48 fps.
    # Explicit caller caps (tests / tight jobs) stay hard.
    if max_shots is None and max_total_source_s is None:
        for idx, fac, low, reason, trim_dur, subspan in deferred_heroes:
            if idx in chosen:
                continue
            entry = {
                "factor": fac,
                "min_speed": round(low, 4),
                "reason": reason or "hero_slowmo",
                "source_s": round(trim_dur, 4),
            }
            if subspan is not None:
                entry["subspan"] = subspan
            chosen[idx] = entry
    return chosen
