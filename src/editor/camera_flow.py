"""Phase P1.7: RAFT-small camera-pattern classifier & pattern-change sub-clip segmenter.

Runs under CUDA venv (`.venv\\Scripts\\python.exe`); lazy-imports torch/torchvision/cv2/numpy
so importing constants or helpers from pure-stdlib code never crashes.

Sign conventions (image coords: x right, y down, origin at image center (cx, cy)):
  Flow (u, v) maps frame t pixel (x, y) -> frame t+1 pixel (x + u, y + v).
  4-DOF similarity model on centered coords (dx = x - cx, dy = y - cy):
      u = tx + s * dx - r * dy
      v = ty + r * dx + s * dy
  - s > 0 : radial EXPANSION from FOE  -> push_in (dolly/zoom in)
  - s < 0 : radial CONTRACTION to FOE  -> pull_out (dolly/zoom out)
  - r > 0 : pixels rotate CW on screen -> roll_cw
  - r < 0 : pixels rotate CCW          -> roll_ccw
  - tx < 0: background sweeps LEFT     -> pan_h_R (or orbit_L when center is anchored w/ parallax)
  - tx > 0: background sweeps RIGHT    -> pan_h_L (or orbit_R when center is anchored w/ parallax)
  - ty < 0: background sweeps UP       -> tilt_v_D
  - ty > 0: background sweeps DOWN     -> tilt_v_U
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

FLOW_W = 384
FLOW_H = 216
DEFAULT_FLOW_UPDATES = 6
DEFAULT_BATCH_SIZE = 8
DEDUP_MAD_THRESH = 2.0
HARD_CUT_MAD = 26.0
HARD_CUT_HSV = 0.30
FLASH_REVERT_HSV = 0.24

# Coarse taxonomy classes (Opus 5.5 #50 §1)
CAMERA_CLASSES = (
    "pan_h_L", "pan_h_R",
    "tilt_v_U", "tilt_v_D",
    "push_in", "pull_out",
    "roll_cw", "roll_ccw",
    "orbit_L", "orbit_R",
    "projectile", "tracking_chase",
    "static_acting", "chaos", "uncertain",
)

FLOW_POOL_CLASSES = frozenset({
    "pan_h_L", "pan_h_R",
    "tilt_v_U", "tilt_v_D",
    "push_in", "pull_out",
    "roll_cw", "roll_ccw",
    "orbit_L", "orbit_R",
    "projectile", "tracking_chase",
})

# Default classifier thresholds (tuned strictly via Gate 1 synthetic + Gate 2 LOFO).
DEFAULT_THRESHOLDS: dict[str, float] = {
    # Motion floor in normalized frame-widths/sec (or scale/rad per sec)
    "static_trans_fw": 0.14,     # |tx|,|ty| / (W * dt_s) below this ~= static border
    "static_scale_s": 0.22,      # |s| / dt_s below this ~= no zoom/dolly
    "static_rot_r": 0.20,        # |r| / dt_s below this ~= no roll
    "static_border_mag_fw": 0.18,
    # High-inlier rigid classes
    "pan_inlier_min": 0.70,
    "pan_dom_ratio": 1.60,       # |tx| vs |ty| dominance
    "zoom_inlier_min": 0.50,
    "zoom_dom_ratio": 1.05,      # |s|*half_diag vs |t|
    "zoom_foe_radius": 0.65,     # normalized distance from center inside central region
    "roll_inlier_min": 0.55,
    "roll_dom_ratio": 1.15,
    # Orbit: real 3D anime parallax sweep (may be angled/curved, not only horizontal)
    "orbit_min_b_mag_fw": 0.30,
    "orbit_min_tx_fw": 0.30,
    "orbit_anchor_max": 0.65,    # center_mag / border_mag
    "orbit_inlier_max": 0.65,    # 3D parallax lowers rigid border similarity inlier
    "orbit_resid_min_fw": 0.06,  # full-border median residual normalized by frame width
    # Tracking chase: high-inlier border stream + anchored subject
    "track_inlier_min": 0.62,
    "track_anchor_max": 0.65,
    "track_min_subj_area": 0.10,
    "track_max_subj_area": 0.52,
    # Projectile: small localized cohesive fast ROI against calmer background
    "proj_min_area": 0.004,
    "proj_max_area": 0.14,
    "proj_mag_ratio": 3.8,
    "proj_min_roi_fw": 0.70,
    "proj_min_coherence": 0.65,
    # Chaos: low border inlier with no anchored center and no dominant radial push/pull
    "chaos_inlier_max": 0.32,
    "chaos_min_mag_fw": 0.25,
    # Minimum confidence margin to avoid "uncertain"
    "min_confidence": 0.45,
    # Segmentation & sliding window
    "agg_window_s": 0.40,
    "median_window": 5,
    "min_segment_s": 0.55,
    "min_blip_s": 0.30,
    "boundary_erode_frames": 2,
}

_RAFT_MODEL = None
_RAFT_DEVICE = None
_GRID_CACHE: dict[tuple[int, int], Any] = {}


def _get_raft():
    """Lazily load singleton RAFT-small model on CUDA (or CPU fallback)."""
    global _RAFT_MODEL, _RAFT_DEVICE
    if _RAFT_MODEL is not None:
        return _RAFT_MODEL, _RAFT_DEVICE
    import torch
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = Raft_Small_Weights.DEFAULT
    model = raft_small(weights=weights, progress=False).to(device).eval()
    _RAFT_MODEL = model
    _RAFT_DEVICE = device
    return _RAFT_MODEL, _RAFT_DEVICE


def _get_grids(h: int, w: int):
    import numpy as np

    key = (int(h), int(w))
    hit = _GRID_CACHE.get(key)
    if hit is not None:
        return hit
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = w * 0.5
    cy = h * 0.5
    dx = xx - cx
    dy = yy - cy
    # Outer 20% border ring (top/bottom 20%, left/right 20%)
    yb = max(1, int(round(h * 0.20)))
    xb = max(1, int(round(w * 0.20)))
    border = np.zeros((h, w), dtype=bool)
    border[:yb, :] = True
    border[-yb:, :] = True
    border[:, :xb] = True
    border[:, -xb:] = True
    # Inner 60% center region
    center = ~border
    res = (dx, dy, border, center, cx, cy, float(math.hypot(cx, cy)))
    _GRID_CACHE[key] = res
    return res


def dir_8way(dx: float, dy: float) -> str:
    if abs(dx) < 1e-4 and abs(dy) < 1e-4:
        return "none"
    ang = math.degrees(math.atan2(dy, dx))  # y down: +90 is D, -90 is U, 0 is R
    sectors = ("E", "SE", "S", "SW", "W", "NW", "N", "NE")
    idx = int(((ang + 202.5) % 360.0) // 45.0)
    # ang=0 -> idx=4 (Wait: 0+202.5=202.5 // 45 = 4 -> offset correctly!)
    sectors = ("W", "NW", "N", "NE", "E", "SE", "S", "SW")
    return sectors[idx % 8]


def _ransac_similarity_weighted(dx_s, dy_s, u_s, v_s, weights, thresh_px, n_iters=96, seed=13):
    """Vectorized 2-point RANSAC for 4-DOF similarity:
        u = tx + s*dx - r*dy
        v = ty + r*dx + s*dy
    Returns (tx, ty, s, r, inlier_ratio, weighted_resid).
    """
    import numpy as np

    n = len(dx_s)
    if n < 6:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    wf = np.maximum(weights.astype(np.float64), 0.0)
    w_sum = float(np.sum(wf))
    if w_sum <= 1e-8:
        probs = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        probs = wf / w_sum
        probs /= float(np.sum(probs))

    rng = np.random.default_rng(seed)
    i1 = rng.choice(n, size=n_iters, replace=True, p=probs)
    i2 = rng.choice(n, size=n_iters, replace=True, p=probs)

    x1, y1, u1, v1 = dx_s[i1], dy_s[i1], u_s[i1], v_s[i1]
    x2, y2, u2, v2 = dx_s[i2], dy_s[i2], u_s[i2], v_s[i2]
    ddx = x2 - x1
    ddy = y2 - y1
    du = u2 - u1
    dv = v2 - v1
    denom = ddx * ddx + ddy * ddy
    valid = denom > 400.0  # require >= 20 px baseline for stable scale/rot estimate
    if not np.any(valid):
        # Pure translation fallback
        tx = float(np.median(u_s))
        ty = float(np.median(v_s))
        err = np.hypot(u_s - tx, v_s - ty)
        inl = err <= thresh_px
        inl_ratio = float(np.sum(weights[inl]) / max(1e-8, w_sum))
        resid = float(np.median(err[inl])) if np.any(inl) else float(np.median(err))
        return tx, ty, 0.0, 0.0, inl_ratio, resid

    x1, y1, u1, v1 = x1[valid], y1[valid], u1[valid], v1[valid]
    ddx, ddy, du, dv, denom = ddx[valid], ddy[valid], du[valid], dv[valid], denom[valid]

    # Exact closed-form 4-DOF similarity from 2 correspondences
    s_c = (du * ddx + dv * ddy) / denom
    r_c = (dv * ddx - du * ddy) / denom
    # Reject physically absurd single-frame scale/rot hypotheses
    keep = (np.abs(s_c) < 0.35) & (np.abs(r_c) < 0.35)
    if not np.any(keep):
        tx = float(np.median(u_s))
        ty = float(np.median(v_s))
        err = np.hypot(u_s - tx, v_s - ty)
        inl = err <= thresh_px
        return tx, ty, 0.0, 0.0, float(np.sum(weights[inl]) / max(1e-8, w_sum)), float(np.median(err))

    s_c, r_c = s_c[keep], r_c[keep]
    x1, y1, u1, v1 = x1[keep], y1[keep], u1[keep], v1[keep]
    tx_c = u1 - (s_c * x1 - r_c * y1)
    ty_c = v1 - (r_c * x1 + s_c * y1)

    # Vectorized scoring: (K, N)
    pred_u = tx_c[:, None] + s_c[:, None] * dx_s[None, :] - r_c[:, None] * dy_s[None, :]
    pred_v = ty_c[:, None] + r_c[:, None] * dx_s[None, :] + s_c[:, None] * dy_s[None, :]
    err = np.hypot(u_s[None, :] - pred_u, v_s[None, :] - pred_v)
    scores = (err <= thresh_px) @ probs
    best = int(np.argmax(scores))

    tx, ty, s, r = float(tx_c[best]), float(ty_c[best]), float(s_c[best]), float(r_c[best])
    best_err = err[best]
    inl = best_err <= thresh_px

    # Weighted least-squares refinement on inliers
    if int(np.sum(inl)) >= 8:
        ix, iy, iu, iv, iw = dx_s[inl], dy_s[inl], u_s[inl], v_s[inl], probs[inl]
        m = len(ix)
        # Design matrix A * [tx, ty, s, r]^T = b
        A = np.zeros((2 * m, 4), dtype=np.float64)
        b = np.zeros(2 * m, dtype=np.float64)
        sw = np.sqrt(iw)
        A[:m, 0] = sw
        A[:m, 2] = sw * ix
        A[:m, 3] = -sw * iy
        b[:m] = sw * iu
        A[m:, 1] = sw
        A[m:, 2] = sw * iy
        A[m:, 3] = sw * ix
        b[m:] = sw * iv
        try:
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
            tx, ty, s, r = float(sol[0]), float(sol[1]), float(sol[2]), float(sol[3])
            ref_u = tx + s * dx_s - r * dy_s
            ref_v = ty + r * dx_s + s * dy_s
            best_err = np.hypot(u_s - ref_u, v_s - ref_v)
            inl = best_err <= thresh_px
        except np.linalg.LinAlgError:
            pass

    inl_ratio = float(np.sum(probs[inl]))
    w_resid = float(np.sum(probs[inl] * best_err[inl]) / max(1e-8, float(np.sum(probs[inl])))) if np.any(inl) else float(np.median(best_err))
    return tx, ty, s, r, inl_ratio, w_resid


def extract_pair_features(flow_hw2, gray_prev, dt_s: float = 1.0 / 24.0) -> dict[str, Any]:
    """Compute geometric border-ring RANSAC, center-vs-border anchoring, and ROI features.

    Args:
        flow_hw2: float32 array (H, W, 2) with (u, v) in pixels.
        gray_prev: uint8 grayscale frame (H, W) for Sobel edge weighting.
        dt_s: elapsed time between the two unique frames in seconds.
    """
    import cv2
    import numpy as np

    h, w = flow_hw2.shape[:2]
    dt = max(1.0 / 60.0, float(dt_s))
    dx, dy, border_mask, center_mask, cx, cy, half_diag = _get_grids(h, w)

    u = flow_hw2[..., 0].astype(np.float32)
    v = flow_hw2[..., 1].astype(np.float32)
    mag = np.hypot(u, v)

    # Sobel edge-gradient weight so flat anime sky/wall fills don't dominate border RANSAC
    gx = cv2.Sobel(gray_prev, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_prev, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    # Small floor so pure gradients still participate without collapsing on smooth scenes
    edge_w = np.maximum(grad, 1.5)

    # Sample border ring at stride 3 for speed (~4,000 candidates -> top/strided ~600 samples)
    b_ys, b_xs = np.nonzero(border_mask)
    stride_b = max(1, len(b_xs) // 700)
    b_ys, b_xs = b_ys[::stride_b], b_xs[::stride_b]
    b_dx, b_dy = dx[b_ys, b_xs], dy[b_ys, b_xs]
    b_u, b_v = u[b_ys, b_xs], v[b_ys, b_xs]
    b_w = edge_w[b_ys, b_xs]
    b_mag_all = mag[border_mask]
    border_mag = float(np.median(b_mag_all))
    border_p75 = float(np.percentile(b_mag_all, 75))
    thresh_px = max(1.2, 0.14 * border_p75)

    tx, ty, s, r, b_inl, b_resid = _ransac_similarity_weighted(
        b_dx, b_dy, b_u, b_v, b_w, thresh_px=thresh_px, n_iters=96, seed=13
    )

    # Separate center fit for curl-sign match (rigid roll check) and anchoring
    c_ys, c_xs = np.nonzero(center_mask)
    stride_c = max(1, len(c_xs) // 550)
    c_ys, c_xs = c_ys[::stride_c], c_xs[::stride_c]
    c_mag_all = mag[center_mask]
    center_mag = float(np.median(c_mag_all))
    center_p75 = float(np.percentile(c_mag_all, 75))
    c_thresh = max(1.2, 0.14 * max(center_p75, border_p75))
    c_tx, c_ty, c_s, c_r, c_inl, _c_resid = _ransac_similarity_weighted(
        dx[c_ys, c_xs], dy[c_ys, c_xs], u[c_ys, c_xs], v[c_ys, c_xs],
        edge_w[c_ys, c_xs], thresh_px=c_thresh, n_iters=64, seed=29,
    )

    # FOE: point where u=0, v=0 under similarity (ignoring small r)
    foe_x, foe_y, foe_norm_r = 0.5, 0.5, 9.9
    if abs(s) > 1e-3:
        fx = cx - (tx * s + ty * r) / (s * s + r * r)
        fy = cy - (ty * s - tx * r) / (s * s + r * r)
        foe_x = float(fx / w)
        foe_y = float(fy / h)
        foe_norm_r = float(math.hypot(foe_x - 0.5, foe_y - 0.5) / 0.5)

    # Anchor ratio: center motion relative to border motion
    anchor_ratio = center_mag / max(border_mag, 0.35)
    # Also compute border residual ratio on full border sample
    pred_bu = tx + s * b_dx - r * b_dy
    pred_bv = ty + r * b_dx + s * b_dy
    b_err_med = float(np.median(np.hypot(b_u - pred_bu, b_v - pred_bv)))

    # Top-10% / localized motion ROI (for projectiles & tracking subjects)
    roi_floor = max(3.0 * max(border_mag, 0.35), 2.2)
    roi_mask = mag >= roi_floor
    roi_area = float(np.mean(roi_mask))
    roi_coherence = 0.0
    if roi_area >= 0.002:
        ry, rx = np.nonzero(roi_mask)
        ru_arr = u[ry, rx]
        rv_arr = v[ry, rx]
        rm_arr = mag[ry, rx]
        roi_u = float(np.median(ru_arr))
        roi_v = float(np.median(rv_arr))
        roi_mag = float(np.median(rm_arr))
        roi_cx = float(np.mean(rx) / w)
        roi_cy = float(np.mean(ry) / h)
        rm_sum = float(np.sum(rm_arr))
        if rm_sum > 1e-4:
            roi_coherence = float(math.hypot(float(np.sum(ru_arr)), float(np.sum(rv_arr))) / rm_sum)
    else:
        roi_u = roi_v = roi_mag = 0.0
        roi_cx = roi_cy = 0.5
    roi_mag_ratio = roi_mag / max(border_mag, 0.35)
    p90_flow_px = float(np.percentile(mag, 90))

    # Anchored calm subject area (pixels inside center moving noticeably slower than border)
    subj_area = 0.0
    if border_mag > 0.8:
        calm_mask = center_mask & (mag < 0.55 * border_mag)
        subj_area = float(np.mean(calm_mask))

    # Mean center flow vector & curl-sign match for roll
    center_flow_u = float(np.median(u[center_mask]))
    center_flow_v = float(np.median(v[center_mask]))
    centroid_drift = float(math.hypot(center_flow_u, center_flow_v) / (w * dt))
    curl_sign_match = bool((r * c_r) > 0.0 and abs(c_r) >= 0.35 * abs(r))

    # V2.1: Foreground action vector (top-20% fastest pixels in inner 60% center)
    # Captures opposing foreground motion (e.g. v4_1 1b) even when sky border agrees.
    cm_u = u[center_mask]
    cm_v = v[center_mask]
    cm_m = mag[center_mask]
    if cm_m.size >= 16:
        p80 = float(np.percentile(cm_m, 80))
        fg_sel = cm_m >= max(p80, 0.5)
        if np.any(fg_sel):
            fg_u_px = float(np.median(cm_u[fg_sel]))
            fg_v_px = float(np.median(cm_v[fg_sel]))
        else:
            fg_u_px = center_flow_u
            fg_v_px = center_flow_v
    else:
        fg_u_px = center_flow_u
        fg_v_px = center_flow_v

    # V2.1: Center-region radial divergence (for secondary `approach` tag, Opus #54)
    c_dx_all = dx[center_mask]
    c_dy_all = dy[center_mask]
    c_rlen = np.hypot(c_dx_all, c_dy_all) + 1e-4
    c_rad_proj = (cm_u * (c_dx_all / c_rlen) + cm_v * (c_dy_all / c_rlen)) / (cm_m + 1e-4)
    center_div = float(np.median(c_rad_proj)) if c_rad_proj.size >= 16 else 0.0

    # Normalized speeds (frame-widths per second; scale/rot per second)
    scale_w = w * dt
    fg_dx_fw = fg_u_px / scale_w
    fg_dy_fw = fg_v_px / scale_w
    fg_speed_fw = math.hypot(fg_dx_fw, fg_dy_fw)
    tx_fw = tx / scale_w
    ty_fw = ty / scale_w
    s_ps = s / dt
    r_ps = r / dt
    b_mag_fw = border_mag / scale_w
    c_mag_fw = center_mag / scale_w
    b_resid_fw = b_resid / scale_w
    b_err_med_fw = b_err_med / scale_w
    roi_mag_fw = roi_mag / scale_w
    roi_u_fw = roi_u / scale_w
    roi_v_fw = roi_v / scale_w

    # Linear-equivalent magnitudes at half-diagonal for comparing s/r vs tx/ty cleanly
    s_lin_fw = abs(s_ps) * (half_diag / w)
    r_lin_fw = abs(r_ps) * (half_diag / w)
    t_lin_fw = math.hypot(tx_fw, ty_fw)

    # Lateral stream uniformity: fraction of border pixels agreeing on horizontal flow sign
    if abs(tx) > 0.25:
        lat_sign_agree = float(np.mean((b_u * tx) > 0))
    else:
        lat_sign_agree = 0.0

    # Check whether border flow is primarily radial (for speedline/dolly push separation from orbit)
    b_rad_len = np.hypot(b_dx, b_dy) + 1e-4
    b_rx, b_ry = b_dx / b_rad_len, b_dy / b_rad_len
    b_rad_proj = (b_u * b_rx + b_v * b_ry) / (np.hypot(b_u, b_v) + 1e-4)
    radial_coherence = float(np.median(b_rad_proj))  # > +0.4 => outward push_in, < -0.4 => pull_out

    return {
        "dt_s": round(dt, 4),
        "tx": round(tx, 3),
        "ty": round(ty, 3),
        "s": round(s, 5),
        "r": round(r, 5),
        "tx_fw": round(tx_fw, 4),
        "ty_fw": round(ty_fw, 4),
        "s_ps": round(s_ps, 4),
        "r_ps": round(r_ps, 4),
        "s_lin_fw": round(s_lin_fw, 4),
        "r_lin_fw": round(r_lin_fw, 4),
        "t_lin_fw": round(t_lin_fw, 4),
        "border_inlier": round(b_inl, 4),
        "border_resid_fw": round(b_resid_fw, 4),
        "border_err_med_fw": round(b_err_med_fw, 4),
        "border_mag_px": round(border_mag, 3),
        "border_mag_fw": round(b_mag_fw, 4),
        "center_mag_px": round(center_mag, 3),
        "center_mag_fw": round(c_mag_fw, 4),
        "center_inlier": round(c_inl, 4),
        "c_r": round(c_r, 5),
        "curl_sign_match": curl_sign_match,
        "anchor_ratio": round(anchor_ratio, 4),
        "centroid_drift_fw": round(centroid_drift, 4),
        "subj_area": round(subj_area, 4),
        "foe_x": round(foe_x, 3),
        "foe_y": round(foe_y, 3),
        "foe_norm_r": round(foe_norm_r, 3),
        "radial_coherence": round(radial_coherence, 4),
        "lat_sign_agree": round(lat_sign_agree, 4),
        "roi_area": round(roi_area, 4),
        "roi_mag_ratio": round(roi_mag_ratio, 3),
        "roi_mag_fw": round(roi_mag_fw, 4),
        "roi_coherence": round(roi_coherence, 3),
        "roi_u_fw": round(roi_u_fw, 4),
        "roi_v_fw": round(roi_v_fw, 4),
        "roi_cx": round(roi_cx, 3),
        "roi_cy": round(roi_cy, 3),
        "fg_dx_fw": round(fg_dx_fw, 4),
        "fg_dy_fw": round(fg_dy_fw, 4),
        "fg_speed_fw": round(fg_speed_fw, 4),
        "center_div": round(center_div, 4),
        "approach": bool(center_div > 0.25 or (s / dt) > 0.12),
        "p90_flow_px": round(p90_flow_px, 3),
    }


def classify_pair(feat: dict[str, Any], th: dict[str, float] | None = None) -> dict[str, Any]:
    """Classify a single unique-pair feature dict into Opus #50 §1 coarse taxonomy.

    Returns dict with keys: pattern_class, confidence, direction_8way, norm_speed, screen_dx, screen_dy.
    """
    T = DEFAULT_THRESHOLDS if th is None else th
    tx_fw = float(feat["tx_fw"])
    ty_fw = float(feat["ty_fw"])
    s_ps = float(feat["s_ps"])
    r_ps = float(feat["r_ps"])
    s_lin = float(feat["s_lin_fw"])
    r_lin = float(feat["r_lin_fw"])
    t_lin = float(feat["t_lin_fw"])
    b_inl = float(feat["border_inlier"])
    b_mag_fw = float(feat["border_mag_fw"])
    c_mag_fw = float(feat["center_mag_fw"])
    b_resid_fw = float(feat["border_err_med_fw"])
    anchor = float(feat["anchor_ratio"])
    subj_area = float(feat["subj_area"])
    curl_match = bool(feat["curl_sign_match"])
    foe_r = float(feat["foe_norm_r"])
    rad_coh = float(feat["radial_coherence"])
    lat_agree = float(feat["lat_sign_agree"])
    roi_area = float(feat["roi_area"])
    roi_ratio = float(feat["roi_mag_ratio"])
    roi_fw = float(feat["roi_mag_fw"])
    roi_coh = float(feat.get("roi_coherence", 0.0))
    roi_u = float(feat["roi_u_fw"])
    roi_v = float(feat["roi_v_fw"])

    # 1. Static-first ordering (prevents flat-bg RANSAC hallucination & hair/spark projectile FPs!)
    if b_mag_fw < T["static_border_mag_fw"]:
        # Exception: unmistakable cohesive bright/fast projectile flying across a calm background
        if (
            T["proj_min_area"] <= roi_area < T["proj_max_area"]
            and roi_ratio >= T["proj_mag_ratio"]
            and roi_fw >= T["proj_min_roi_fw"]
            and roi_coh >= T["proj_min_coherence"]
        ):
            conf = min(0.98, 0.58 + 0.08 * min(5.0, roi_ratio - T["proj_mag_ratio"] + 1.0))
            return {
                "pattern_class": "projectile",
                "confidence": round(conf, 3),
                "direction_8way": dir_8way(roi_u, roi_v),
                "norm_speed": round(roi_fw, 4),
                "screen_dx": round(roi_u, 4),
                "screen_dy": round(roi_v, 4),
            }
        quietness = 1.0 - min(1.0, b_mag_fw / max(T["static_border_mag_fw"], 1e-4))
        conf = max(0.55, min(0.98, 0.65 + 0.30 * quietness))
        return {
            "pattern_class": "static_acting",
            "confidence": round(conf, 3),
            "direction_8way": "none",
            "norm_speed": round(max(b_mag_fw, c_mag_fw * 0.25), 4),
            "screen_dx": 0.0,
            "screen_dy": 0.0,
        }

    # 2. Moving-border projectile (rare: fast camera gently trailing a very fast localized projectile)
    if (
        T["proj_min_area"] <= roi_area < T["proj_max_area"]
        and roi_ratio >= max(4.2, T["proj_mag_ratio"])
        and roi_fw >= max(1.0, T["proj_min_roi_fw"])
        and roi_coh >= T["proj_min_coherence"]
        and b_mag_fw < 0.45
    ):
        conf = min(0.95, 0.55 + 0.08 * min(4.0, roi_ratio - 3.5))
        return {
            "pattern_class": "projectile",
            "confidence": round(conf, 3),
            "direction_8way": dir_8way(roi_u, roi_v),
            "norm_speed": round(roi_fw, 4),
            "screen_dx": round(roi_u, 4),
            "screen_dy": round(roi_v, 4),
        }

    # 3. Rigid in-plane roll (must match curl sign in center AND border!)
    if (
        b_inl >= T["roll_inlier_min"]
        and abs(r_ps) >= T["static_rot_r"]
        and r_lin >= T["roll_dom_ratio"] * max(t_lin, s_lin, 1e-4)
        and curl_match
    ):
        cls = "roll_cw" if r_ps > 0 else "roll_ccw"
        conf = min(0.98, 0.55 + 0.40 * b_inl)
        return {
            "pattern_class": cls,
            "confidence": round(conf, 3),
            "direction_8way": "none",
            "norm_speed": round(r_lin, 4),
            "screen_dx": 0.0,
            "screen_dy": 0.0,
        }

    # 4. Push-in / Pull-out (radial expansion s > 0 = push_in, contraction s < 0 = pull_out)
    zoom_clean = (
        b_inl >= T["zoom_inlier_min"]
        and abs(s_ps) >= T["static_scale_s"]
        and s_lin >= T["zoom_dom_ratio"] * max(t_lin, r_lin, 1e-4)
        and foe_r <= T["zoom_foe_radius"]
    )
    zoom_radial = (
        abs(rad_coh) >= 0.52
        and abs(s_ps) >= 0.30
        and ((s_ps > 0 and rad_coh > 0) or (s_ps < 0 and rad_coh < 0))
        and foe_r <= 0.80
        and s_lin >= 0.90 * max(t_lin, 1e-4)
    )
    if zoom_clean or zoom_radial:
        cls = "push_in" if s_ps > 0 else "pull_out"
        conf = min(0.98, 0.50 + 0.35 * max(b_inl, abs(rad_coh)))
        return {
            "pattern_class": cls,
            "confidence": round(conf, 3),
            "direction_8way": "none",
            "norm_speed": round(max(s_lin, b_mag_fw), 4),
            "screen_dx": round(tx_fw, 4),
            "screen_dy": round(ty_fw, 4),
        }

    # 5. Orbit (3D anime parallax sweep — may be angled/curved, NOT flat high-inlier pan, NOT radial push)
    orbit_speed_ok = (b_mag_fw >= T["orbit_min_b_mag_fw"]) or (t_lin >= 0.25)
    orbit_anchor_or_lat = (
        abs(tx_fw) >= 0.14
        and (
            (anchor <= T["orbit_anchor_max"])
            or (abs(tx_fw) >= T["orbit_min_tx_fw"] and lat_agree >= 0.58)
        )
    )
    if (
        orbit_speed_ok
        and abs(rad_coh) < 0.55
        and b_inl < T["orbit_inlier_max"]
        and b_resid_fw >= T["orbit_resid_min_fw"]
        and orbit_anchor_or_lat
    ):
        # tx_fw < 0: background sweeps LEFT (camera orbits left across subject)
        cls = "orbit_L" if tx_fw < 0 else "orbit_R"
        parallax_strength = max(0.0, T["orbit_inlier_max"] - b_inl) / max(T["orbit_inlier_max"], 0.1)
        resid_strength = min(1.0, b_resid_fw / 0.25)
        conf = min(0.96, 0.50 + 0.25 * parallax_strength + 0.20 * resid_strength)
        return {
            "pattern_class": cls,
            "confidence": round(conf, 3),
            "direction_8way": "W" if tx_fw < 0 else "E",
            "norm_speed": round(max(abs(tx_fw), b_mag_fw), 4),
            "screen_dx": round(tx_fw, 4),
            "screen_dy": round(ty_fw, 4),
        }

    # 6. Tracking chase: high-inlier border stream WITH anchored mid-size subject
    if (
        b_inl >= T["track_inlier_min"]
        and t_lin >= T["static_trans_fw"]
        and anchor <= T["track_anchor_max"]
        and T["track_min_subj_area"] <= subj_area <= T["track_max_subj_area"]
        and t_lin >= 1.15 * max(s_lin, r_lin, 1e-4)
    ):
        conf = min(0.95, 0.50 + 0.35 * b_inl)
        return {
            "pattern_class": "tracking_chase",
            "confidence": round(conf, 3),
            "direction_8way": dir_8way(tx_fw, ty_fw),
            "norm_speed": round(t_lin, 4),
            "screen_dx": round(tx_fw, 4),
            "screen_dy": round(ty_fw, 4),
        }

    # 7. Flat Pan / Tilt (high border inlier, translation dominant)
    if (
        b_inl >= T["pan_inlier_min"]
        and t_lin >= T["static_trans_fw"]
        and t_lin >= 1.25 * max(s_lin, r_lin, 1e-4)
    ):
        if abs(tx_fw) >= T["pan_dom_ratio"] * max(abs(ty_fw), 1e-4):
            # tx < 0 => background flows LEFT => camera pans RIGHT
            cls = "pan_h_R" if tx_fw < 0 else "pan_h_L"
            conf = min(0.98, 0.52 + 0.44 * b_inl)
            return {
                "pattern_class": cls,
                "confidence": round(conf, 3),
                "direction_8way": "W" if tx_fw < 0 else "E",
                "norm_speed": round(abs(tx_fw), 4),
                "screen_dx": round(tx_fw, 4),
                "screen_dy": round(ty_fw, 4),
            }
        if abs(ty_fw) >= T["pan_dom_ratio"] * max(abs(tx_fw), 1e-4):
            # ty < 0 => background flows UP => camera tilts DOWN
            cls = "tilt_v_D" if ty_fw < 0 else "tilt_v_U"
            conf = min(0.98, 0.52 + 0.44 * b_inl)
            return {
                "pattern_class": cls,
                "confidence": round(conf, 3),
                "direction_8way": "N" if ty_fw < 0 else "S",
                "norm_speed": round(abs(ty_fw), 4),
                "screen_dx": round(tx_fw, 4),
                "screen_dy": round(ty_fw, 4),
            }

    # 8. Chaos (explosions, speedlines, impact frames): low inlier & no anchored center
    if b_inl < T["chaos_inlier_max"] and b_mag_fw >= T["chaos_min_mag_fw"]:
        conf = min(0.92, 0.50 + 0.35 * (T["chaos_inlier_max"] - b_inl) / max(T["chaos_inlier_max"], 0.1))
        return {
            "pattern_class": "chaos",
            "confidence": round(conf, 3),
            "direction_8way": dir_8way(tx_fw, ty_fw),
            "norm_speed": round(max(b_mag_fw, c_mag_fw), 4),
            "screen_dx": round(tx_fw, 4),
            "screen_dy": round(ty_fw, 4),
        }

    return {
        "pattern_class": "uncertain",
        "confidence": round(max(0.10, min(0.42, 0.45 * b_inl)), 3),
        "direction_8way": dir_8way(tx_fw, ty_fw),
        "norm_speed": round(max(b_mag_fw, c_mag_fw), 4),
        "screen_dx": round(tx_fw, 4),
        "screen_dy": round(ty_fw, 4),
    }


def compute_raft_flows(bgr_prev_list, bgr_cur_list, num_flow_updates: int = DEFAULT_FLOW_UPDATES, batch_size: int = DEFAULT_BATCH_SIZE):
    """Run RAFT-small optical flow on batches of equal-sized BGR uint8 frame pairs."""
    import cv2
    import numpy as np
    import torch

    if not bgr_prev_list:
        return []
    model, device = _get_raft()
    out = []
    with torch.inference_mode():
        for i in range(0, len(bgr_prev_list), batch_size):
            bp = bgr_prev_list[i: i + batch_size]
            bc = bgr_cur_list[i: i + batch_size]
            t1 = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in bp], axis=0)
            t2 = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in bc], axis=0)
            x1 = (torch.from_numpy(t1).permute(0, 3, 1, 2).float() / 127.5 - 1.0).to(device)
            x2 = (torch.from_numpy(t2).permute(0, 3, 1, 2).float() / 127.5 - 1.0).to(device)
            flows = model(x1, x2, num_flow_updates=num_flow_updates)[-1]
            flows_np = flows.permute(0, 2, 3, 1).detach().cpu().numpy().astype(np.float32)
            for k in range(flows_np.shape[0]):
                out.append(flows_np[k])
    return out


def frame_color_features(bgr_frames) -> dict[str, Any]:
    """Compute CIELAB chroma tier, mean L, and 12-bin chroma-weighted hue histogram."""
    import cv2
    import numpy as np

    if not bgr_frames:
        return {"mean_L": 50.0, "chroma": 0.0, "chroma_tier": 0, "hue_hist": [0.0] * 12}
    Ls, Cs = [], []
    hue_hist = np.zeros(12, dtype=np.float64)
    for bgr in bgr_frames:
        sm = cv2.resize(bgr, (96, 54), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32)
        L = lab[..., 0] * (100.0 / 255.0)
        a = lab[..., 1] - 128.0
        b = lab[..., 2] - 128.0
        C = np.hypot(a, b)
        Ls.append(float(np.mean(L)))
        Cs.append(float(np.mean(C)))
        hue = (np.degrees(np.arctan2(b, a)) + 360.0) % 360.0
        bins = np.clip((hue / 30.0).astype(np.int32), 0, 11)
        np.add.at(hue_hist, bins, C)
    mean_L = float(np.mean(Ls))
    chroma = float(np.mean(Cs))
    if chroma < 15.0:
        tier = 0
    elif chroma <= 35.0:
        tier = 1
    else:
        tier = 2
    hs = float(np.sum(hue_hist))
    if hs > 1e-6:
        hue_hist /= hs
    return {
        "mean_L": round(mean_L, 2),
        "chroma": round(chroma, 2),
        "chroma_tier": tier,
        "hue_hist": [round(float(x), 4) for x in hue_hist],
    }


def median_mode_smooth(labels: list[str], window: int = 5) -> list[str]:
    """Temporal mode smoothing over a sliding odd window (ties keep center label)."""
    n = len(labels)
    if n <= 2 or window <= 1:
        return list(labels)
    half = window // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        counts: dict[str, int] = {}
        for lbl in labels[lo:hi]:
            counts[lbl] = counts.get(lbl, 0) + 1
        center = labels[i]
        best_lbl, best_cnt = center, counts[center]
        for lbl, cnt in counts.items():
            if cnt > best_cnt:
                best_lbl, best_cnt = lbl, cnt
        out.append(best_lbl)
    return out


def _speed_trend(speeds: list[float]) -> str:
    if len(speeds) < 2:
        return "steady"
    n = len(speeds)
    head = sum(speeds[: max(1, n // 3)]) / max(1, n // 3)
    tail = sum(speeds[n - max(1, n // 3):]) / max(1, n // 3)
    peak = max(speeds)
    if peak < 0.08:
        return "steady"
    if tail < 0.35 * peak and tail < 0.16:
        return "decel_to_rest"
    if head < 0.35 * peak and head < 0.16:
        return "start_from_rest"
    if tail > 1.35 * max(head, 0.05):
        return "accel"
    if head > 1.35 * max(tail, 0.05):
        return "decel"
    return "steady"


def _summarize_window(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "pattern_class": "uncertain",
            "confidence": 0.0,
            "direction_8way": "none",
            "norm_speed": 0.0,
            "speed_trend": "steady",
            "screen_dx": 0.0,
            "screen_dy": 0.0,
            "border_inlier": 0.0,
            "anchor_ratio": 1.0,
            "foe_xy": [0.5, 0.5],
            "roi_xy": [0.5, 0.5],
            "count": 0,
        }
    counts: dict[str, int] = {}
    for r in records:
        c = r["pattern_class"]
        counts[c] = counts.get(c, 0) + 1
    dom_cls = max(counts.items(), key=lambda kv: kv[1])[0]
    match = [r for r in records if r["pattern_class"] == dom_cls]
    speeds = [float(r["norm_speed"]) for r in records]
    avg_conf = sum(float(r["confidence"]) for r in match) / len(match)
    avg_dx = sum(float(r["screen_dx"]) for r in match) / len(match)
    avg_dy = sum(float(r["screen_dy"]) for r in match) / len(match)
    avg_inl = sum(float(r["border_inlier"]) for r in match) / len(match)
    avg_anc = sum(float(r["anchor_ratio"]) for r in match) / len(match)
    avg_fx = sum(float(r["foe_x"]) for r in match) / len(match)
    avg_fy = sum(float(r["foe_y"]) for r in match) / len(match)
    avg_rx = sum(float(r["roi_cx"]) for r in match) / len(match)
    avg_ry = sum(float(r["roi_cy"]) for r in match) / len(match)
    fg_dx = sum(float(r.get("fg_dx_fw", 0.0)) for r in match) / len(match)
    fg_dy = sum(float(r.get("fg_dy_fw", 0.0)) for r in match) / len(match)
    fg_spd = sum(float(r.get("fg_speed_fw", 0.0)) for r in match) / len(match)
    c_div = sum(float(r.get("center_div", 0.0)) for r in match) / len(match)
    approach_votes = sum(1 for r in match if r.get("approach"))
    approach_flag = (approach_votes * 2 >= len(match)) or (c_div > 0.25)
    d8 = dir_8way(avg_dx, avg_dy) if dom_cls in ("projectile", "tracking_chase", "pan_h_L", "pan_h_R", "tilt_v_U", "tilt_v_D", "orbit_L", "orbit_R") else "none"
    return {
        "pattern_class": dom_cls,
        "confidence": round(avg_conf, 3),
        "direction_8way": d8,
        "norm_speed": round(sum(speeds) / len(speeds), 4),
        "peak_speed": round(max(speeds), 4),
        "speed_trend": _speed_trend(speeds),
        "screen_dx": round(avg_dx, 4),
        "screen_dy": round(avg_dy, 4),
        "fg_dx": round(fg_dx, 4),
        "fg_dy": round(fg_dy, 4),
        "fg_speed": round(fg_spd, 4),
        "center_div": round(c_div, 4),
        "approach": bool(approach_flag),
        "border_inlier": round(avg_inl, 4),
        "anchor_ratio": round(avg_anc, 4),
        "foe_xy": [round(avg_fx, 3), round(avg_fy, 3)],
        "roi_xy": [round(avg_rx, 3), round(avg_ry, 3)],
        "count": len(records),
    }


def _detect_cuts_and_flashes(frames_bgr, fps: float):
    """Detect native-fps internal hard cuts and reversible flash spikes."""
    import cv2
    import numpy as np

    n = len(frames_bgr)
    if n < 2:
        return [], set()
    grays = []
    hists = []
    for bgr in frames_bgr:
        sm = cv2.resize(bgr, (128, 72), interpolation=cv2.INTER_AREA)
        grays.append(cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY))
        hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])
        cv2.normalize(h, h, alpha=1.0, norm_type=cv2.NORM_L1)
        hists.append(h)

    spikes = []
    for i in range(1, n):
        mad = float(np.mean(np.abs(grays[i].astype(np.float32) - grays[i - 1].astype(np.float32))))
        hd = float(np.sum(np.abs(hists[i] - hists[i - 1]))) / 2.0
        if mad >= HARD_CUT_MAD and hd >= HARD_CUT_HSV:
            spikes.append(i)

    hard_cuts = []
    flash_frames = set()
    for si in spikes:
        reverts = any(
            float(np.sum(np.abs(hists[si - 1] - hists[j]))) / 2.0 <= FLASH_REVERT_HSV
            for j in range(si + 1, min(n, si + 4))
        )
        if reverts:
            flash_frames.add(si)
        else:
            hard_cuts.append(si)
    return hard_cuts, flash_frames


def analyze_video_frames(
    video_path: str | Path,
    thresholds: dict[str, float] | None = None,
    max_frames: int = 0,
    num_flow_updates: int = DEFAULT_FLOW_UPDATES,
) -> dict[str, Any]:
    """Run full RAFT-small per-unique-pair analysis & pattern-change segmentation on a video file.

    Never embeds whole files — returns cut-free, pattern-homogeneous segments with
    entry/exit windows and CIELAB color-world stats.
    """
    import cv2
    import numpy as np

    T = DEFAULT_THRESHOLDS if thresholds is None else thresholds
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 24.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    frames = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            sm = cv2.resize(bgr, (FLOW_W, FLOW_H), interpolation=cv2.INTER_AREA)
            frames.append(sm)
            if max_frames > 0 and len(frames) >= max_frames:
                break
    finally:
        cap.release()

    n_frames = len(frames)
    duration = n_frames / fps
    if n_frames < 2:
        return {"path": str(video_path), "fps": fps, "width": src_w, "height": src_h,
                "duration": round(duration, 3), "shots": 0, "pairs": [], "segments": []}

    hard_cuts, flash_frames = _detect_cuts_and_flashes(frames, fps)
    cut_bounds = [0] + hard_cuts + [n_frames]
    erode = int(T["boundary_erode_frames"])

    prev_imgs, cur_imgs, prev_grays, pair_meta = [], [], [], []
    for s_idx in range(len(cut_bounds) - 1):
        f0 = cut_bounds[s_idx] + (erode if s_idx > 0 else 0)
        f1 = cut_bounds[s_idx + 1] - (erode if s_idx < len(cut_bounds) - 2 else 0)
        if f1 - f0 < 2:
            continue
        # Deduplicate anime cel holds (on-2s/on-3s) & skip flash frames
        unique_indices = []
        last_g = None
        for fi in range(f0, f1):
            if fi in flash_frames:
                continue
            g = cv2.cvtColor(frames[fi], cv2.COLOR_BGR2GRAY)
            if last_g is None:
                unique_indices.append((fi, g))
                last_g = g
            else:
                mad = float(np.mean(np.abs(g.astype(np.float32) - last_g.astype(np.float32))))
                if mad > DEDUP_MAD_THRESH:
                    unique_indices.append((fi, g))
                    last_g = g
        if len(unique_indices) < 2:
            # Shot is completely held/static -> record one synthetic static pair so it's tracked
            pair_meta.append({
                "shot_idx": s_idx, "f_prev": f0, "f_cur": f1 - 1,
                "t_prev": f0 / fps, "t_cur": (f1 - 1) / fps, "dt_s": (f1 - 1 - f0) / fps,
                "held_only": True,
            })
            continue
        for k in range(len(unique_indices) - 1):
            fi0, g0 = unique_indices[k]
            fi1, _g1 = unique_indices[k + 1]
            prev_imgs.append(frames[fi0])
            cur_imgs.append(frames[fi1])
            prev_grays.append(g0)
            pair_meta.append({
                "shot_idx": s_idx, "f_prev": fi0, "f_cur": fi1,
                "t_prev": fi0 / fps, "t_cur": fi1 / fps, "dt_s": max(1.0 / fps, (fi1 - fi0) / fps),
                "held_only": False,
            })

    # Batch-run RAFT-small strictly on real unique non-flash pairs
    flows = compute_raft_flows(prev_imgs, cur_imgs, num_flow_updates=num_flow_updates)
    flow_ptr = 0
    pair_records = []
    for meta in pair_meta:
        if meta["held_only"]:
            rec = {
                "shot_idx": meta["shot_idx"],
                "t_prev": round(meta["t_prev"], 3),
                "t_cur": round(meta["t_cur"], 3),
                "dt_s": round(meta["dt_s"], 4),
                "f_prev": meta["f_prev"],
                "f_cur": meta["f_cur"],
                "pattern_class": "static_acting",
                "confidence": 0.98,
                "direction_8way": "none",
                "norm_speed": 0.0,
                "screen_dx": 0.0,
                "screen_dy": 0.0,
                "border_inlier": 1.0,
                "anchor_ratio": 1.0,
                "foe_x": 0.5,
                "foe_y": 0.5,
                "roi_cx": 0.5,
                "roi_cy": 0.5,
                "s_ps": 0.0,
                "r_ps": 0.0,
                "tx_fw": 0.0,
                "ty_fw": 0.0,
                "border_mag_fw": 0.0,
                "center_mag_fw": 0.0,
                "radial_coherence": 0.0,
            }
            pair_records.append(rec)
            continue
        fl = flows[flow_ptr]
        g0 = prev_grays[flow_ptr]
        flow_ptr += 1
        feat = extract_pair_features(fl, g0, dt_s=meta["dt_s"])
        cls = classify_pair(feat, th=T)
        rec = dict(feat)
        rec.update(cls)
        rec["shot_idx"] = meta["shot_idx"]
        rec["t_prev"] = round(meta["t_prev"], 3)
        rec["t_cur"] = round(meta["t_cur"], 3)
        rec["f_prev"] = meta["f_prev"]
        rec["f_cur"] = meta["f_cur"]
        pair_records.append(rec)

    # Aggregate features over a 0.40s sliding window inside each hard-cut-free shot,
    # excluding isolated 1-frame residual H.264 cel holds inside active moving shots.
    segments = []
    by_shot: dict[int, list[dict[str, Any]]] = {}
    for rec in pair_records:
        by_shot.setdefault(rec["shot_idx"], []).append(rec)

    _AGG_KEYS = (
        "tx_fw", "ty_fw", "s_ps", "r_ps", "s_lin_fw", "r_lin_fw", "t_lin_fw",
        "border_inlier", "border_resid_fw", "border_err_med_fw",
        "border_mag_fw", "center_mag_fw", "anchor_ratio", "subj_area",
        "foe_norm_r", "radial_coherence", "lat_sign_agree",
        "roi_area", "roi_mag_ratio", "roi_mag_fw", "roi_coherence",
        "roi_u_fw", "roi_v_fw", "foe_x", "foe_y", "roi_cx", "roi_cy",
    )
    agg_half_s = 0.5 * float(T.get("agg_window_s", 0.40))
    med_w = int(T["median_window"])
    min_seg_s = float(T["min_segment_s"])

    for s_idx in sorted(by_shot):
        recs = by_shot[s_idx]
        if len(recs) == 1 and recs[0].get("border_mag_fw", 0.0) == 0.0 and recs[0].get("pattern_class") == "static_acting":
            recs[0]["smoothed_class"] = "static_acting"
            active_recs = recs
        else:
            has_motion = any(float(r.get("border_mag_fw", 0.0)) >= 0.25 for r in recs)
            # Mark residual low-flow pairs; keep contiguous static runs >= 0.35s
            is_hold = [
                bool(r.get("p90_flow_px", 9.9) < 0.70 and float(r.get("dt_s", 0.04)) <= 0.10)
                for r in recs
            ]
            keep_mask = [True] * len(recs)
            if has_motion:
                i = 0
                while i < len(recs):
                    if not is_hold[i]:
                        i += 1
                        continue
                    j = i
                    while j < len(recs) and is_hold[j]:
                        j += 1
                    run_dur = float(recs[j - 1]["t_cur"]) - float(recs[i]["t_prev"])
                    if run_dur < 0.35:
                        for k in range(i, j):
                            keep_mask[k] = False
                    i = j
            active_recs = [r for r, km in zip(recs, keep_mask) if km] or recs
            active_mids = [0.5 * (float(r["t_prev"]) + float(r["t_cur"])) for r in active_recs]

            # Re-classify each active pair using 0.40s sliding-window median features
            for idx, r in enumerate(active_recs):
                tm = active_mids[idx]
                if r.get("pattern_class") == "static_acting" and float(r.get("border_mag_fw", 0.0)) == 0.0 and len(active_recs) == 1:
                    continue
                win = [
                    active_recs[j] for j in range(len(active_recs))
                    if abs(active_mids[j] - tm) <= agg_half_s and active_recs[j].get("border_err_med_fw") is not None
                ]
                if len(win) >= 2:
                    agg = {}
                    for k in _AGG_KEYS:
                        vals = [float(x.get(k, 0.0)) for x in win]
                        agg[k] = float(np.median(vals))
                    # Majority vote for curl_sign_match
                    agg["curl_sign_match"] = sum(1 for x in win if x.get("curl_sign_match")) * 2 >= len(win)
                    cls = classify_pair(agg, th=T)
                    r["window_class"] = cls["pattern_class"]
                    r["window_confidence"] = cls["confidence"]
                    r["pattern_class"] = cls["pattern_class"]
                    r["confidence"] = cls["confidence"]
                    r["direction_8way"] = cls["direction_8way"]
                    r["norm_speed"] = cls["norm_speed"]
                    r["screen_dx"] = cls["screen_dx"]
                    r["screen_dy"] = cls["screen_dy"]

            raw_labels = [r["pattern_class"] for r in active_recs]
            sm_labels = median_mode_smooth(raw_labels, window=med_w)
            for r, sl in zip(active_recs, sm_labels):
                r["smoothed_class"] = sl
            # Propagate nearest smoothed class onto dropped isolated holds for pair-level continuity
            if len(active_recs) < len(recs):
                for idx, r in enumerate(recs):
                    if "smoothed_class" not in r:
                        tm = 0.5 * (float(r["t_prev"]) + float(r["t_cur"]))
                        best_j = min(range(len(active_recs)), key=lambda j: abs(active_mids[j] - tm))
                        r["smoothed_class"] = active_recs[best_j]["smoothed_class"]
                        r["dropped_hold"] = True

        # Group contiguous runs of smoothed_class across active_recs
        runs: list[list[dict[str, Any]]] = []
        for r in active_recs:
            if not runs or runs[-1][0]["smoothed_class"] != r["smoothed_class"]:
                runs.append([r])
            else:
                runs[-1].append(r)

        for run in runs:
            t0 = float(run[0]["t_prev"])
            t1 = float(run[-1]["t_cur"])
            dur = t1 - t0
            pcls = run[0]["smoothed_class"]
            if dur < min_seg_s and pcls != "static_acting":
                continue
            f0 = int(run[0]["f_prev"])
            f1 = int(run[-1]["f_cur"])
            # Entry window: first 0.45s; Exit window: last 0.45s
            entry_recs = [r for r in run if float(r["t_prev"]) <= t0 + 0.45] or run[:2]
            exit_recs = [r for r in run if float(r["t_cur"]) >= t1 - 0.45] or run[-2:]
            sample_idxs = np.linspace(f0, min(n_frames - 1, f1), num=min(5, max(1, f1 - f0 + 1))).astype(int)
            color = frame_color_features([frames[int(i)] for i in sample_idxs])
            is_flow_pool = pcls in FLOW_POOL_CLASSES and (dur >= min_seg_s)
            segments.append({
                "in_t": round(t0, 3),
                "out_t": round(t1, 3),
                "duration": round(dur, 3),
                "pattern_class": pcls,
                "is_flow_pool": is_flow_pool,
                "entry_window": _summarize_window(entry_recs),
                "exit_window": _summarize_window(exit_recs),
                "color": color,
                "pair_count": len(run),
            })

    return {
        "path": str(video_path),
        "fps": round(fps, 3),
        "width": src_w,
        "height": src_h,
        "duration": round(duration, 3),
        "shots": len(cut_bounds) - 1,
        "hard_cuts_s": [round(i / fps, 3) for i in hard_cuts],
        "flash_count": len(flash_frames),
        "unique_pairs": len(pair_records),
        "pairs": pair_records,
        "segments": segments,
    }


def segment_camera_pattern(
    video_path: str | Path,
    thresholds: dict[str, float] | None = None,
    num_flow_updates: int = DEFAULT_FLOW_UPDATES,
) -> list[dict[str, Any]]:
    """Convenience wrapper returning just the segmented sub-clips."""
    return analyze_video_frames(video_path, thresholds=thresholds, num_flow_updates=num_flow_updates)["segments"]
