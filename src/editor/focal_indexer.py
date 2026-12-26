"""Flow V5 Eye-Magnet, Shape & Edge-Orientation Sidecar Indexer.

Lazy-imports cv2/numpy so this module stays safe in pure-stdlib environments.
Decodes each video once sequentially via FFmpeg at 8 fps (320x180 BGR24),
producing:
  - shots_v4_focal.bin (48 bytes/frame, FOCAL_STRUCT)
  - shots_v4_edge.bin  (16 bytes/frame, 4x4 Sobel orientation bin grid)
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

from . import media
from . import shot_schema as ss

FOCAL_W = 320
FOCAL_H = 180
_HYPOT_WH = math.hypot(FOCAL_W, FOCAL_H)
_PI = math.pi


def _mask_u64_to_map(mask_u64: int, h: int = FOCAL_H, w: int = FOCAL_W):
    import cv2
    import numpy as np

    grid = np.zeros((8, 8), dtype=np.float32)
    m = int(mask_u64) & 0xFFFFFFFFFFFFFFFF
    if m == 0:
        return np.zeros((h, w), dtype=np.float32)
    for r in range(8):
        row_b = (m >> (r * 8)) & 0xFF
        for c in range(8):
            if (row_b >> c) & 1:
                grid[r, c] = 1.0
    return cv2.resize(grid, (w, h), interpolation=cv2.INTER_LINEAR)


def _pack_mask_u64(binary_mask) -> int:
    import cv2
    import numpy as np

    small = cv2.resize(binary_mask.astype(np.float32), (8, 8), interpolation=cv2.INTER_AREA)
    m = 0
    for r in range(8):
        for c in range(8):
            if small[r, c] >= 0.25:
                m |= 1 << (r * 8 + c)
    return m


def _compute_edge_grid(gray_u8) -> tuple[bytes, float]:
    """Compute 4x4 spatial dominant Sobel orientation bin grid (0..7 in 22.5 deg steps, 255=flat)."""
    import cv2
    import numpy as np

    gx = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag_sq = mag * mag
    # Structure-tensor doubled angle gives undirected orientation in [0, pi)
    jxx = gx * gx
    jyy = gy * gy
    jxy = gx * gy

    h, w = gray_u8.shape[:2]
    ch = max(1, h // 4)
    cw = max(1, w // 4)
    out = bytearray(16)
    g_mean_mag = float(mag.mean())
    mag_thresh = max(10.0, g_mean_mag * 0.45)

    for r in range(4):
        y0, y1 = r * ch, (h if r == 3 else (r + 1) * ch)
        for c in range(4):
            x0, x1 = c * cw, (w if c == 3 else (c + 1) * cw)
            cell_mag = float(mag[y0:y1, x0:x1].mean())
            if cell_mag < mag_thresh:
                out[r * 4 + c] = 255
                continue
            sxx = float(jxx[y0:y1, x0:x1].sum())
            syy = float(jyy[y0:y1, x0:x1].sum())
            sxy = float(jxy[y0:y1, x0:x1].sum())
            denom = sxx + syy
            if denom < 1e-3:
                out[r * 4 + c] = 255
                continue
            aniso = math.hypot(sxx - syy, 2.0 * sxy) / denom
            if aniso < 0.12:
                out[r * 4 + c] = 255
                continue
            # Edge tangent angle is perpendicular to gradient normal
            grad_ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
            tan_ang = (grad_ang + 0.5 * _PI) % _PI
            bin_idx = int(round(tan_ang / (_PI / 8.0))) % 8
            out[r * 4 + c] = bin_idx

    # Global orientation anisotropy (smear detector: diagonal speed smears have very high aniso)
    g_sxx = float(jxx.sum())
    g_syy = float(jyy.sum())
    g_sxy = float(jxy.sum())
    g_aniso = math.hypot(g_sxx - g_syy, 2.0 * g_sxy) / max(g_sxx + g_syy, 1e-3)
    return bytes(out), g_aniso


def _robust_norm(arr, floor_p99: float = 1.0):
    import numpy as np

    p99 = float(np.percentile(arr, 99))
    scale = max(floor_p99, p99)
    return np.clip(arr / scale, 0.0, 1.0)


def extract_frame_focal(
    bgr_prev,
    bgr_cur,
    bgr_next,
    isnet_mask_u64: int = 0,
    prev_xy: tuple[float, float] | None = None,
    fallback_dx_dy: tuple[float, float] = (0.0, 0.0),
) -> tuple[tuple, bytes]:
    """Extract 17-element Flow V5 focal-object tuple + 16-byte 4x4 edge orientation grid."""
    import cv2
    import numpy as np

    cur = bgr_cur
    if cur.shape[1] != FOCAL_W or cur.shape[0] != FOCAL_H:
        cur = cv2.resize(cur, (FOCAL_W, FOCAL_H), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(cur, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)

    # Background Lab estimate from 12px border ring
    b = 12
    ring = np.concatenate(
        [
            lab[:b, :, :].reshape(-1, 3),
            lab[-b:, :, :].reshape(-1, 3),
            lab[b:-b, :b, :].reshape(-1, 3),
            lab[b:-b, -b:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_lab = np.median(ring, axis=0)
    bg_l = float(bg_lab[0])
    bg_dark_u8 = int(round(max(0.0, min(255.0, 255.0 - bg_l))))

    # Channel 1: CIELAB chromatic + bright-glow pop-out (orbs, red hats, crimson knives)
    dl = lab[:, :, 0] - bg_lab[0]
    da = lab[:, :, 1] - bg_lab[1]
    db = lab[:, :, 2] - bg_lab[2]
    s_pop_raw = np.sqrt(0.38 * dl * dl + 1.35 * da * da + 1.35 * db * db)
    s_pop = _robust_norm(s_pop_raw, floor_p99=22.0)

    # Channel 2: Smoothed Sobel edge salience (crisp silhouettes against flat sky/dark)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_raw = cv2.GaussianBlur(cv2.magnitude(gx, gy), (0, 0), sigmaX=2.2, sigmaY=2.2)
    s_edge = _robust_norm(edge_raw, floor_p99=45.0)

    # Channel 3: Bidirectional temporal motion salience
    has_mot = (bgr_prev is not None) or (bgr_next is not None)
    if has_mot:
        cur_f = cur.astype(np.float32)
        mot_sum = np.zeros((FOCAL_H, FOCAL_W), dtype=np.float32)
        cnt = 0.0
        for nb in (bgr_prev, bgr_next):
            if nb is None:
                continue
            nbf = nb
            if nbf.shape[1] != FOCAL_W or nbf.shape[0] != FOCAL_H:
                nbf = cv2.resize(nbf, (FOCAL_W, FOCAL_H), interpolation=cv2.INTER_AREA)
            mot_sum += np.abs(cur_f - nbf.astype(np.float32)).mean(axis=2)
            cnt += 1.0
        s_mot = _robust_norm(mot_sum / max(1.0, cnt), floor_p99=18.0)
    else:
        s_mot = None

    isnet_prior = _mask_u64_to_map(isnet_mask_u64) if isnet_mask_u64 else 0.0
    if s_mot is not None:
        sal = 0.48 * s_pop + 0.28 * s_edge + 0.24 * s_mot + 0.18 * isnet_prior
    else:
        sal = 0.60 * s_pop + 0.40 * s_edge + 0.18 * isnet_prior
    sal = np.clip(sal, 0.0, 1.35)

    # Compute 4x4 Sobel edge orientation grid + global anisotropy (smear check)
    edge_grid, g_aniso = _compute_edge_grid(gray)

    # Adaptive saliency threshold & connected component extraction
    thr = max(0.42, float(np.percentile(sal, 84)))
    bw = (sal >= thr).astype(np.uint8)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k_open)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
    total_sal_area = float(bw.sum())
    max_comp_area = 0.72 * float(FOCAL_H * FOCAL_W)

    best_lbl = -1
    best_score = -1.0
    for lbl in range(1, num_labels):
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if area < 20.0 or area > max_comp_area:
            continue
        comp_sal = float(sal[labels == lbl].mean())
        # Mild compactness/center tie-break without overpowering clear off-center orbs
        comp_score = area * (comp_sal ** 1.35)
        if comp_score > best_score:
            best_score = comp_score
            best_lbl = lbl

    if best_lbl < 0:
        # Degenerate flat/empty frame or full-frame wash (smear)
        mean_lab = lab.reshape(-1, 3).mean(axis=0)
        contrast_raw = float(np.linalg.norm(mean_lab - bg_lab))
        # Check if frame is a strong diagonal motion smear (Image 8!)
        flags = 0
        if g_aniso >= 0.52 and (s_mot is None or float(s_mot.mean()) >= 0.18):
            flags |= ss.FOCAL_IS_SMEAR
        # Dominant global edge tangent angle for smears
        g_sxx = float((gx * gx).sum())
        g_syy = float((gy * gy).sum())
        g_sxy = float((gx * gy).sum())
        g_ang = (0.5 * math.atan2(2.0 * g_sxy, g_sxx - g_syy) + 0.5 * _PI) % _PI
        focal_tup = (
            0.5, 0.5, 0.05, 0.0, float(min(1.0, g_aniso)), g_ang,
            float(fallback_dx_dy[0]), float(fallback_dx_dy[1]),
            int(round(max(0.0, min(255.0, mean_lab[0])))),
            int(round(max(0.0, min(255.0, mean_lab[1])))),
            int(round(max(0.0, min(255.0, mean_lab[2])))),
            int(round(max(0.0, min(255.0, contrast_raw * 2.2)))),
            0, bg_dark_u8, ss.SHAPE_DIFFUSE_CLUTTER, flags, 0,
        )
        return focal_tup, edge_grid

    comp_mask = (labels == best_lbl).astype(np.uint8)
    area_c = float(stats[best_lbl, cv2.CC_STAT_AREA])
    cx_px, cy_px = float(centroids[best_lbl, 0]), float(centroids[best_lbl, 1])
    eye_x = max(0.0, min(1.0, cx_px / float(FOCAL_W)))
    eye_y = max(0.0, min(1.0, cy_px / float(FOCAL_H)))
    eye_r = math.sqrt(area_c / _PI) / _HYPOT_WH

    # Smooth convex-hull circularity + solidity (immune to jagged pixel-threshold perimeters!)
    contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt_main = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(cnt_main)
        hull_area = max(area_c, float(cv2.contourArea(hull)))
        hull_perim = max(1.0, float(cv2.arcLength(hull, True)))
        eye_circ = min(1.0, (4.0 * _PI * hull_area) / (hull_perim * hull_perim))
        solidity = min(1.0, area_c / max(hull_area, 1.0))
    else:
        eye_circ = 0.0
        solidity = 0.0

    # Central moments -> elongation & principal orientation angle
    mom = cv2.moments(comp_mask, binaryImage=True)
    mu20 = float(mom["mu20"]) / max(area_c, 1.0)
    mu02 = float(mom["mu02"]) / max(area_c, 1.0)
    mu11 = float(mom["mu11"]) / max(area_c, 1.0)
    delta = math.sqrt(max(0.0, (mu20 - mu02) ** 2 + 4.0 * mu11 * mu11))
    lam1 = max(1e-6, 0.5 * (mu20 + mu02 + delta))
    lam2 = max(0.0, 0.5 * (mu20 + mu02 - delta))
    eye_elong = max(0.0, min(1.0, 1.0 - math.sqrt(lam2 / lam1)))
    eye_angle = (0.5 * math.atan2(2.0 * mu11, mu20 - mu02)) % _PI

    # Compactness rejects scattered leaves/petals/confetti (low area_c / total_sal_area)
    dominance = area_c / max(total_sal_area, 1.0)
    eye_compact_f = max(0.0, min(1.0, (dominance ** 0.72) * (0.45 + 0.55 * solidity)))
    eye_compact_u8 = int(round(255.0 * eye_compact_f))

    # Focal Lab color & pop-out contrast strictly on C* pixels vs non-C* pixels
    c_bool = comp_mask > 0
    fg_lab = lab[c_bool].mean(axis=0)
    bg_non_c = lab[~c_bool]
    if bg_non_c.size > 0:
        non_c_mean = bg_non_c.mean(axis=0)
    else:
        non_c_mean = bg_lab
    eye_contrast_raw = float(np.linalg.norm(fg_lab - non_c_mean))
    # Also boost contrast reading slightly when hue pop-out vs border ring is huge (red hat!)
    ring_contrast_raw = float(np.linalg.norm(fg_lab - bg_lab))
    contrast_u8 = int(round(max(0.0, min(255.0, max(eye_contrast_raw, ring_contrast_raw) * 2.0))))

    # Motion vector (blended when component centroid jumps across cuts/occlusion)
    if prev_xy is not None:
        dx = eye_x - prev_xy[0]
        dy = eye_y - prev_xy[1]
        if math.hypot(dx, dy) > 0.28:
            eye_dx, eye_dy = float(fallback_dx_dy[0]), float(fallback_dx_dy[1])
        else:
            eye_dx, eye_dy = dx * 8.0, dy * 8.0  # frame-width/sec at 8 fps
    else:
        eye_dx, eye_dy = float(fallback_dx_dy[0]), float(fallback_dx_dy[1])

    # Shape class taxonomy
    if eye_compact_u8 < 82 or area_c < 28.0:
        shape_class = ss.SHAPE_DIFFUSE_CLUTTER
    elif eye_circ >= 0.62 and eye_elong <= 0.42:
        shape_class = ss.SHAPE_ORB_CIRCLE
    elif eye_elong >= 0.52:
        shape_class = ss.SHAPE_SLASH_BLADE
    else:
        shape_class = ss.SHAPE_FIGURE_POSE

    flags = 0
    if g_aniso >= 0.55 and (s_mot is None or float(s_mot.mean()) >= 0.16):
        flags |= ss.FOCAL_IS_SMEAR
    if contrast_u8 >= 85:
        flags |= ss.FOCAL_HIGH_POPOUT
    if math.hypot(eye_x - 0.5, eye_y - 0.5) <= 0.16:
        flags |= ss.FOCAL_CENTERED

    eye_mask_u64 = _pack_mask_u64(comp_mask)

    focal_tup = (
        float(eye_x), float(eye_y), float(eye_r), float(eye_circ), float(eye_elong), float(eye_angle),
        float(eye_dx), float(eye_dy),
        int(round(max(0.0, min(255.0, fg_lab[0])))),
        int(round(max(0.0, min(255.0, fg_lab[1])))),
        int(round(max(0.0, min(255.0, fg_lab[2])))),
        contrast_u8,
        eye_compact_u8,
        bg_dark_u8,
        shape_class,
        flags,
        eye_mask_u64,
    )
    return focal_tup, edge_grid


def index_all_focal(shots_dir: Path | str | None = None, verbose: bool = True) -> dict[str, Any]:
    """Decode all indexed parent videos once at 8 fps and write shots_v4_focal.bin & shots_v4_edge.bin."""
    import numpy as np

    base = Path(shots_dir) if shots_dir is not None else ss.SHOTS_V3_DIR
    meta_path = base / "shots_v3_meta.json"
    frames_path = base / "shots_v3_frames.bin"
    ff = media.ffmpeg()
    if ff is None:
        raise RuntimeError("FFmpeg not found.")

    t0 = time.perf_counter()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    shots = list(meta.get("shots") or ())
    v3_frames = list(ss.FRAME_STRUCT.iter_unpack(frames_path.read_bytes()))
    n_total = len(v3_frames)

    focal_buf = bytearray(n_total * ss.FOCAL_SIZE)
    edge_buf = bytearray(n_total * ss.EDGE_SIZE)
    filled = bytearray(n_total)

    by_parent: dict[str, list[dict[str, Any]]] = {}
    for s in shots:
        by_parent.setdefault(str(s["parent_path"]), []).append(s)

    shape_counts = [0, 0, 0, 0]
    smear_count = 0
    errors = 0
    frame_bytes = FOCAL_W * FOCAL_H * 3

    parents = list(by_parent.items())
    for p_i, (pp, slist) in enumerate(parents, start=1):
        p_path = Path(pp)
        if not p_path.is_file():
            errors += 1
            if verbose:
                print(f"[MISSING] {pp}")
            continue
        cmd = [
            str(ff), "-nostdin", "-v", "error",
            "-i", str(p_path),
            "-vf", f"fps=8,scale={FOCAL_W}:{FOCAL_H}",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
        ]
        try:
            raw = subprocess.check_output(cmd, timeout=180)
        except (subprocess.SubprocessError, OSError) as exc:
            errors += 1
            if verbose:
                print(f"[ERR] {p_path.name}: {exc}")
            continue
        n_dec = len(raw) // frame_bytes
        if n_dec == 0:
            errors += 1
            continue
        arr = np.frombuffer(raw, dtype=np.uint8, count=n_dec * frame_bytes).reshape(n_dec, FOCAL_H, FOCAL_W, 3)

        for s in slist:
            f0 = int(s["frame_offset"])
            fc = int(s["frame_count"])
            in_t = float(s.get("in_t") or 0.0)
            src_start = int(round(in_t * 8.0))
            prev_xy = None
            for k in range(fc):
                g_idx = f0 + k
                if g_idx < 0 or g_idx >= n_total:
                    continue
                si = max(0, min(n_dec - 1, src_start + k))
                bgr_prev = arr[si - 1] if si > 0 and k > 0 else None
                bgr_cur = arr[si]
                bgr_next = arr[si + 1] if si + 1 < n_dec and k + 1 < fc else None
                v3_fr = v3_frames[g_idx]
                fb_dx = float(v3_fr[ss.F_BG_DX]) + float(v3_fr[ss.F_FG_DX])
                fb_dy = float(v3_fr[ss.F_BG_DY]) + float(v3_fr[ss.F_FG_DY])
                isnet_mask = int(v3_fr[ss.F_FG_MASK])
                ftup, egrid = extract_frame_focal(
                    bgr_prev, bgr_cur, bgr_next,
                    isnet_mask_u64=isnet_mask,
                    prev_xy=prev_xy,
                    fallback_dx_dy=(fb_dx, fb_dy),
                )
                prev_xy = (ftup[ss.F_EYE_X], ftup[ss.F_EYE_Y])
                ss.FOCAL_STRUCT.pack_into(focal_buf, g_idx * ss.FOCAL_SIZE, *ftup)
                edge_buf[g_idx * ss.EDGE_SIZE : (g_idx + 1) * ss.EDGE_SIZE] = egrid
                filled[g_idx] = 1
                shape_counts[ftup[ss.F_SHAPE_CLASS]] += 1
                if ftup[ss.F_FOCAL_FLAGS] & ss.FOCAL_IS_SMEAR:
                    smear_count += 1

        if verbose and (p_i % 25 == 0 or p_i == len(parents)):
            dt = time.perf_counter() - t0
            print(f"  [{p_i}/{len(parents)}] elapsed={dt:.1f}s errors={errors}", flush=True)

    # Atomic write
    focal_tmp = base / "shots_v4_focal.bin.tmp"
    edge_tmp = base / "shots_v4_edge.bin.tmp"
    focal_tmp.write_bytes(focal_buf)
    edge_tmp.write_bytes(edge_buf)
    focal_tmp.replace(base / "shots_v4_focal.bin")
    edge_tmp.replace(base / "shots_v4_edge.bin")

    elapsed = time.perf_counter() - t0
    n_filled = sum(filled)
    stats = {
        "frames_total": n_total,
        "frames_filled": n_filled,
        "videos": len(parents),
        "errors": errors,
        "elapsed_s": round(elapsed, 2),
        "smear_frames": smear_count,
        "shape_counts": {
            ss.SHAPE_CLASS_NAMES[i]: shape_counts[i] for i in range(4)
        },
    }
    if verbose:
        print(f"DONE focal index: {stats}")
    return stats
