"""Phase P2: Transform-choreography motion-carry compositor.

Dual-Python design:
  - Importing this module under pure-stdlib ``python -B -S`` works cleanly (zero
    top-level cv2/numpy imports).
  - When called with ``cv2``/``numpy`` available in-process, renders directly.
  - When called from system ``python -B -S``, delegates via JSON config to
    ``.venv\\Scripts\\python.exe -m src.editor.motion_compositor``.

Carries virtual camera pan / zoom / rotation across ``bridged`` cuts using
``cv2.warpAffine(..., INTER_CUBIC, BORDER_REFLECT_101)`` with 6-8 sub-step
temporal motion blur in pre-allocated ``float32`` / ``uint8`` buffers and
strict TV/BT.709 color-range locking to leak-free ``.aepseg`` intermediates.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from . import media, paths

VENV_PYTHON = Path(__file__).resolve().parents[2] / ".venv" / "Scripts" / "python.exe"
DEFAULT_SUBSTEPS = 7
DEFAULT_SHUTTER = 0.85


def _configure_cv2_env() -> None:
    os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")
    os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_MSMF", "0")


def _has_inproc_deps() -> bool:
    _configure_cv2_env()
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        return True
    except ImportError:
        return False


def is_available() -> bool:
    """True if cv2/numpy are available in-process or via the project CUDA .venv."""
    return _has_inproc_deps() or VENV_PYTHON.is_file()


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _decode_frames_bgr24(ffmpeg_exe, video_path, start_frame: int, count: int, fps: int, width: int, height: int):
    """Decode exactly ``count`` frames to BGR24 list with locked TV->full BT.709."""
    import numpy as np

    start_s = max(0.0, float(start_frame) / max(1.0, float(fps)))
    # Slight safety margin in -t, bounded by trim/frames:v
    dur_s = (count + 4) / max(1.0, float(fps))
    vf = (
        f"fps={fps},"
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1,"
        f"scale=in_range=tv:out_range=full:in_color_matrix=bt709:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=bgr24"
    )
    argv = [
        str(ffmpeg_exe), "-nostdin", "-v", "error",
        "-ss", f"{start_s:.4f}", "-t", f"{dur_s:.4f}",
        "-i", str(video_path), "-an",
        "-vf", vf,
        "-frames:v", str(count),
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    frame_bytes = width * height * 3
    done = subprocess.run(
        argv, capture_output=True, check=False, timeout=90,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
    )
    raw = done.stdout or b""
    got = len(raw) // frame_bytes
    frames = []
    for k in range(min(count, got)):
        arr = np.frombuffer(raw, dtype=np.uint8, count=frame_bytes, offset=k * frame_bytes)
        frames.append(arr.reshape((height, width, 3)).copy())
    if not frames:
        raise ValueError(f"Decoded 0 frames from {video_path} at frame {start_frame}")
    while len(frames) < count:
        frames.append(frames[-1].copy())
    return frames


def _build_affine(width: int, height: int, dx_frac: float, dy_frac: float, zoom: float, rot_deg: float):
    import cv2

    cx = width * 0.5
    cy = height * 0.5
    mat = cv2.getRotationMatrix2D((cx, cy), float(rot_deg), max(0.5, float(zoom)))
    mat[0, 2] += float(dx_frac) * width
    mat[1, 2] += float(dy_frac) * height
    return mat


def _cubic_bezier_ease(u: float, x1: float = 0.85, y1: float = 0.0, x2: float = 0.15, y2: float = 1.0) -> float:
    """Evaluate cubic-bezier(x1, y1, x2, y2) y(u) via fast Newton/bisection solve."""
    t_target = _clamp(u, 0.0, 1.0)
    if t_target <= 0.0:
        return 0.0
    if t_target >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    s = t_target
    for _ in range(10):
        inv = 1.0 - s
        bx = 3.0 * inv * inv * s * x1 + 3.0 * inv * s * s * x2 + s * s * s
        if abs(bx - t_target) < 1e-5:
            break
        if bx < t_target:
            lo = s
        else:
            hi = s
        s = 0.5 * (lo + hi)
    inv = 1.0 - s
    return _clamp(3.0 * inv * inv * s * y1 + 3.0 * inv * s * s * y2 + s * s * s, 0.0, 1.0)


def _sample_state(side: str, u: float, spec: dict) -> tuple[float, float, float, float]:
    """Return ``(dx_frac, dy_frac, zoom, rot_deg)`` at normalized position ``u`` in [0, 1].

    Uses ``cubic-bezier(0.85, 0, 0.15, 1)`` easing clamped to ``max_shift <= 0.18``
    so outgoing side A accelerates cleanly into the cut and incoming side B
    decelerates smoothly to zero residual offset.
    """
    u_c = _clamp(u, 0.0, 1.0)
    dx = _clamp(float(spec.get("dx") or 0.0), -0.18, 0.18)
    dy = _clamp(float(spec.get("dy") or 0.0), -0.18, 0.18)
    zoom_peak = _clamp(float(spec.get("zoom_peak") or 1.0), 0.82, 1.24)
    rot_deg = _clamp(float(spec.get("rot_deg") or 0.0), -18.0, 18.0)

    if side == "a":
        w = _cubic_bezier_ease(u_c, 0.85, 0.0, 0.15, 1.0)
        return (dx * w, dy * w, 1.0 + (zoom_peak - 1.0) * w, rot_deg * w)
    # Incoming B settles from (-dx, -dy, 1/zoom_peak, -rot_deg) to identity
    w = 1.0 - _cubic_bezier_ease(u_c, 0.85, 0.0, 0.15, 1.0)
    inv_z = 1.0 / max(0.5, zoom_peak)
    return (-dx * w, -dy * w, 1.0 + (inv_z - 1.0) * w, -rot_deg * w)


def _polar_motion_blur(img, dr_frac: float, d_rot_deg: float):
    """Apply smooth radial (zoom) and/or angular (roll) motion blur via ``cv2.warpPolar``.

    Replaces stepped multi-substep averaging on zoom/roll-dominant bridge frames.
    """
    import cv2
    import numpy as np

    h, w = img.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    max_r = math.hypot(cx, cy)
    k_rad = int(round(abs(dr_frac) * max_r * 0.55))
    if k_rad % 2 == 0:
        k_rad += 1
    k_rad = max(1, min(31, k_rad))
    k_ang = int(round(abs(d_rot_deg) * (h / 360.0) * 1.4))
    if k_ang % 2 == 0:
        k_ang += 1
    k_ang = max(1, min(31, k_ang))
    if k_rad <= 1 and k_ang <= 1:
        return img

    polar_w = max(64, int(round(max_r)))
    polar_h = max(64, h)
    polar = cv2.warpPolar(
        img, (polar_w, polar_h), (cx, cy), max_r,
        cv2.WARP_POLAR_LINEAR | cv2.INTER_LINEAR,
    )
    if k_rad > 1:
        kr = np.ones((1, k_rad), dtype=np.float32) / float(k_rad)
        polar = cv2.filter2D(polar, -1, kr, borderType=cv2.BORDER_REFLECT_101)
    if k_ang > 1:
        pad = k_ang // 2
        polar_wrap = cv2.copyMakeBorder(polar, pad, pad, 0, 0, cv2.BORDER_WRAP)
        ka = np.ones((k_ang, 1), dtype=np.float32) / float(k_ang)
        polar_wrap = cv2.filter2D(polar_wrap, -1, ka, borderType=cv2.BORDER_REFLECT_101)
        polar = polar_wrap[pad:-pad, :]
    out = cv2.warpPolar(
        polar, (w, h), (cx, cy), max_r,
        cv2.WARP_POLAR_LINEAR | cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
    )
    return out


DEFAULT_OVERSCAN_ZOOM = 1.08


def _directional_motion_kernel(vx_px: float, vy_px: float):
    """Build a normalized anti-aliased 1D line-segment blur kernel along (vx_px, vy_px)."""
    import cv2
    import numpy as np

    speed = math.hypot(vx_px, vy_px)
    k = int(round(speed * 0.75))
    if k % 2 == 0:
        k += 1
    k = max(3, min(55, k))
    kernel = np.zeros((k, k), dtype=np.float32)
    c = k // 2
    ux = vx_px / max(speed, 1e-6)
    uy = vy_px / max(speed, 1e-6)
    half = 0.5 * (k - 1)
    p0 = (int(round(c - ux * half)), int(round(c - uy * half)))
    p1 = (int(round(c + ux * half)), int(round(c + uy * half)))
    cv2.line(kernel, p0, p1, 1.0, thickness=1, lineType=cv2.LINE_AA)
    s = float(kernel.sum())
    if s <= 1e-6:
        kernel[c, c] = 1.0
    else:
        kernel /= s
    return kernel


def _render_bridge_inproc(
    a_path: Path | str,
    b_path: Path | str,
    a_start_frame: int,
    b_start_frame: int,
    a_frames: int,
    b_frames: int,
    bridge_spec: dict,
    dest: Path | str,
    fps: int = 24,
    width: int = 1920,
    height: int = 1080,
) -> Path:
    import cv2
    import numpy as np

    cv2.setNumThreads(2)
    ffmpeg_exe = media.ffmpeg()
    if not ffmpeg_exe:
        raise ValueError("FFmpeg not found for motion_compositor.")

    af = max(1, int(a_frames))
    bf = max(1, int(b_frames))
    out_frames = af + bf
    spec = dict(bridge_spec or {})
    dx_amp = _clamp(float(spec.get("dx") or 0.0), -0.18, 0.18)
    dy_amp = _clamp(float(spec.get("dy") or 0.0), -0.18, 0.18)
    zoom_peak = _clamp(float(spec.get("zoom_peak") or 1.0), 0.82, 1.24)
    rot_deg = _clamp(float(spec.get("rot_deg") or 0.0), -18.0, 18.0)
    shutter = _clamp(float(spec.get("shutter") or DEFAULT_SHUTTER), 0.0, 1.2)
    flash_gain = _clamp(float(spec.get("flash_gain") or 0.0), 0.0, 0.25) if spec.get("impact_flash") else 0.0
    is_identity = (
        abs(dx_amp) < 1e-4
        and abs(dy_amp) < 1e-4
        and abs(zoom_peak - 1.0) < 1e-4
        and abs(rot_deg) < 1e-4
        and flash_gain < 1e-4
    )
    trans_dominant = (abs(zoom_peak - 1.0) < 0.04 and abs(rot_deg) < 5.0)

    frames_a = _decode_frames_bgr24(ffmpeg_exe, a_path, a_start_frame, af, fps, width, height)
    frames_b = _decode_frames_bgr24(ffmpeg_exe, b_path, b_start_frame, bf, fps, width, height)

    dest_p = Path(dest)
    dest_p.parent.mkdir(parents=True, exist_ok=True)
    is_inter = dest_p.suffix.lower() == paths.INTERMEDIATE_EXT
    enc_cmd = [
        str(ffmpeg_exe), "-nostdin", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-an",
        "-vf", "scale=in_range=full:out_range=tv:in_color_matrix=bt709:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p",
        "-frames:v", str(out_frames),
        "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0",
        "-pix_fmt", "yuv420p", "-r", str(fps),
        "-colorspace", "bt709", "-color_primaries", "bt709",
        "-color_trc", "bt709", "-color_range", "tv",
    ]
    if is_inter:
        enc_cmd.extend(["-f", paths.INTERMEDIATE_FMT])
    else:
        enc_cmd.extend(["-video_track_timescale", "12288"])
    enc_cmd.append(str(dest_p))

    # Pre-allocated reusable buffers (flat RAM < 50 MB at 1080p)
    acc = np.zeros((height, width, 3), dtype=np.float32)
    warped = np.empty((height, width, 3), dtype=np.uint8)
    out_u8 = np.empty((height, width, 3), dtype=np.uint8)
    half_diag = math.hypot(width * 0.5, height * 0.5)

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    proc = subprocess.Popen(
        enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=creationflags,
    )
    try:
        assert proc.stdin is not None
        for side, buf_list, n_side in (("a", frames_a, af), ("b", frames_b, bf)):
            denom = max(1, n_side)
            for k in range(n_side):
                src = buf_list[k]
                if is_identity:
                    proc.stdin.write(src.tobytes())
                    continue
                u_center = (k + 0.5) / float(denom)
                u_prev = k / float(denom)
                u_next = (k + 1.0) / float(denom)
                dx_c, dy_c, z_c, r_c = _sample_state(side, u_center, spec)
                dx_p, dy_p, z_p, r_p = _sample_state(side, u_prev, spec)
                dx_n, dy_n, z_n, r_n = _sample_state(side, u_next, spec)
                # Instantaneous frame-to-frame displacement (0 blur when settled!).
                vx_px = (dx_n - dx_p) * shutter * width
                vy_px = (dy_n - dy_p) * shutter * height
                vel_px = math.hypot(vx_px, vy_px)

                if trans_dominant and vel_px >= 2.5:
                    mat_c = _build_affine(width, height, dx_c, dy_c, z_c * DEFAULT_OVERSCAN_ZOOM, r_c)
                    cv2.warpAffine(
                        src, mat_c, (width, height), dst=warped,
                        flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REFLECT_101,
                    )
                    kernel = _directional_motion_kernel(vx_px, vy_px)
                    cv2.filter2D(
                        warped, -1, kernel, dst=out_u8,
                        borderType=cv2.BORDER_REFLECT_101,
                    )
                    if side == "b" and k == 0 and flash_gain > 1e-4:
                        np.copyto(acc, out_u8, casting="unsafe")
                        acc *= (1.0 + flash_gain)
                        acc += (255.0 * flash_gain * 0.25)
                        np.clip(acc, 0.0, 255.0, out=acc)
                        np.copyto(out_u8, acc, casting="unsafe")
                    proc.stdin.write(out_u8.tobytes())
                    continue

                # Radial zoom / rotation path: 1.08x overscan + BORDER_REFLECT_101 + polar directional blur
                mat_c = _build_affine(width, height, dx_c, dy_c, z_c * DEFAULT_OVERSCAN_ZOOM, r_c)
                cv2.warpAffine(
                    src, mat_c, (width, height), dst=warped,
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                d_rot_deg = abs(r_n - r_p) * shutter
                d_zoom = abs(z_n - z_p) * shutter
                blurred = _polar_motion_blur(warped, d_zoom, d_rot_deg)
                if vel_px >= 2.5:
                    kernel = _directional_motion_kernel(vx_px, vy_px)
                    cv2.filter2D(
                        blurred, -1, kernel, dst=out_u8,
                        borderType=cv2.BORDER_REFLECT_101,
                    )
                else:
                    np.copyto(out_u8, blurred)
                if side == "b" and k == 0 and flash_gain > 1e-4:
                    np.copyto(acc, out_u8, casting="unsafe")
                    acc *= (1.0 + flash_gain)
                    acc += (255.0 * flash_gain * 0.25)
                    np.clip(acc, 0.0, 255.0, out=acc)
                    np.copyto(out_u8, acc, casting="unsafe")
                proc.stdin.write(out_u8.tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        rc = proc.wait(timeout=120)
        if rc != 0:
            raise ValueError(f"motion_compositor FFmpeg encode failed ({rc}): {stderr.strip()}")
    except Exception:
        if proc.poll() is None:
            proc.kill()
        raise
    return dest_p


def render_motion_bridge(
    run_fn,
    a_path,
    b_path,
    a_start_frame: int,
    b_start_frame: int,
    a_frames: int,
    b_frames: int,
    bridge_spec: dict,
    dest,
    enc_args=None,
    fps: int = 24,
    width: int = 1920,
    height: int = 1080,
) -> Path:
    """Render a zero-drift ``butt`` motion-carry bridge (in-process or via CUDA .venv)."""
    _ = run_fn, enc_args
    if _has_inproc_deps():
        return _render_bridge_inproc(
            a_path=a_path,
            b_path=b_path,
            a_start_frame=a_start_frame,
            b_start_frame=b_start_frame,
            a_frames=a_frames,
            b_frames=b_frames,
            bridge_spec=bridge_spec,
            dest=dest,
            fps=fps,
            width=width,
            height=height,
        )
    if not VENV_PYTHON.is_file():
        raise ValueError("Neither in-process cv2/numpy nor .venv Python is available.")
    cfg = {
        "a_path": str(Path(a_path).resolve()),
        "b_path": str(Path(b_path).resolve()),
        "a_start_frame": int(a_start_frame),
        "b_start_frame": int(b_start_frame),
        "a_frames": int(a_frames),
        "b_frames": int(b_frames),
        "bridge_spec": dict(bridge_spec or {}),
        "dest": str(Path(dest).resolve()),
        "fps": int(fps),
        "width": int(width),
        "height": int(height),
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(cfg, tmp)
        cfg_path = Path(tmp.name)
    try:
        repo_root = str(Path(__file__).resolve().parents[2])
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        proc = subprocess.run(
            [str(VENV_PYTHON), "-m", "src.editor.motion_compositor", "--config", str(cfg_path)],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=120,
            creationflags=creationflags,
        )
        if proc.returncode != 0:
            raise ValueError(
                f"motion_compositor worker failed ({proc.returncode}): "
                f"{(proc.stderr or proc.stdout or '').strip()[:400]}"
            )
    finally:
        cfg_path.unlink(missing_ok=True)
    dest_p = Path(dest)
    if not dest_p.is_file() or dest_p.stat().st_size == 0:
        raise ValueError(f"motion_compositor did not write {dest_p}")
    return dest_p


def render_motion_bridges_batch(jobs: list[dict]) -> dict[str, str]:
    """Render multiple motion-carry bridges inside ONE ``.venv`` worker process.

    Reduces process-launch churn (which leaks 64 MB commit blocks in Windows 11
    Build 26300 RuntimeBroker.exe). Returns ``{dest_str: "" | error_str}``.
    """
    status: dict[str, str] = {}
    if not jobs:
        return status
    norm_jobs = [
        {
            "a_path": str(Path(j["a_path"]).resolve()),
            "b_path": str(Path(j["b_path"]).resolve()),
            "a_start_frame": int(j["a_start_frame"]),
            "b_start_frame": int(j["b_start_frame"]),
            "a_frames": int(j["a_frames"]),
            "b_frames": int(j["b_frames"]),
            "bridge_spec": dict(j.get("bridge_spec") or {}),
            "dest": str(Path(j["dest"]).resolve()),
            "fps": int(j.get("fps", 24)),
            "width": int(j.get("width", 1920)),
            "height": int(j.get("height", 1080)),
        }
        for j in jobs
    ]
    if _has_inproc_deps():
        for cfg in norm_jobs:
            try:
                _render_bridge_inproc(**cfg)
                status[cfg["dest"]] = ""
            except Exception as exc:
                status[cfg["dest"]] = str(exc)[:300]
        return status
    if not VENV_PYTHON.is_file():
        raise ValueError("Neither in-process cv2/numpy nor .venv Python is available.")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump({"jobs": norm_jobs}, tmp)
        cfg_path = Path(tmp.name)
    try:
        repo_root = str(Path(__file__).resolve().parents[2])
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        env = dict(os.environ)
        env.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")
        env.setdefault("OPENCV_VIDEOIO_PRIORITY_MSMF", "0")
        proc = subprocess.run(
            [str(VENV_PYTHON), "-m", "src.editor.motion_compositor", "--batch-config", str(cfg_path)],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=max(120, 45 * len(norm_jobs)),
            creationflags=creationflags,
            env=env,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[:400]
            for cfg in norm_jobs:
                dp = Path(cfg["dest"])
                status[cfg["dest"]] = "" if (dp.is_file() and dp.stat().st_size > 0) else err
        else:
            try:
                parsed = json.loads((proc.stdout or "").strip().splitlines()[-1])
                if isinstance(parsed, dict):
                    status.update({str(k): str(v) for k, v in parsed.items()})
            except Exception:
                pass
            for cfg in norm_jobs:
                if cfg["dest"] not in status:
                    dp = Path(cfg["dest"])
                    status[cfg["dest"]] = "" if (dp.is_file() and dp.stat().st_size > 0) else "missing output"
    finally:
        cfg_path.unlink(missing_ok=True)
    return status


def _cli():
    _configure_cv2_env()
    parser = argparse.ArgumentParser(description="Run motion_compositor bridge(s) from JSON config.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config")
    group.add_argument("--batch-config")
    args = parser.parse_args()
    if args.batch_config:
        payload = json.loads(Path(args.batch_config).read_text(encoding="utf-8"))
        out_status = {}
        for cfg in payload.get("jobs") or ():
            try:
                _render_bridge_inproc(
                    a_path=cfg["a_path"],
                    b_path=cfg["b_path"],
                    a_start_frame=cfg["a_start_frame"],
                    b_start_frame=cfg["b_start_frame"],
                    a_frames=cfg["a_frames"],
                    b_frames=cfg["b_frames"],
                    bridge_spec=cfg["bridge_spec"],
                    dest=cfg["dest"],
                    fps=cfg.get("fps", 24),
                    width=cfg.get("width", 1920),
                    height=cfg.get("height", 1080),
                )
                out_status[str(cfg["dest"])] = ""
            except Exception as exc:
                out_status[str(cfg["dest"])] = str(exc)[:300]
        print(json.dumps(out_status))
        return
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out = _render_bridge_inproc(
        a_path=cfg["a_path"],
        b_path=cfg["b_path"],
        a_start_frame=cfg["a_start_frame"],
        b_start_frame=cfg["b_start_frame"],
        a_frames=cfg["a_frames"],
        b_frames=cfg["b_frames"],
        bridge_spec=cfg["bridge_spec"],
        dest=cfg["dest"],
        fps=cfg.get("fps", 24),
        width=cfg.get("width", 1920),
        height=cfg.get("height", 1080),
    )
    print(str(out))


if __name__ == "__main__":
    _cli()
