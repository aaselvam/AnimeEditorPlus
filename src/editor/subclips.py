"""Phase P1.6: Flash-aware virtual flow sub-clip extractor (SCHEMA = 7).

Upgrades over SCHEMA=6.1:
  - Strict 24fps full-frame internal hard-cut detection (ContentDetector + AdaptiveDetector
    + per-frame MAD/HSV scan) so ZERO missed internal cuts survive inside any sub-clip!
  - Border-ring camera motion (``bg_cam``, ``bg_dx``, ``bg_dy``, ``bg_coherence``) separated
    from inner subject motion (``fg_act``) + ``camera_tier`` classification.
  - 12fps optical flow across clips for denser enter/exit edge windows (~5-6 samples/0.45s).
  - Hard camera-tier, semantic shot-role (zero-shot ViT-B-16), and opposite-zoom gates in
    ``dry_flow_score()``.
"""
import bisect
import hashlib
import math
from pathlib import Path

from . import qa_p0

SCHEMA = 8
CURATED_FOLDER_NAMES = frozenset({"flow_clips"})

try:
    import cv2
    import numpy as np
    cv2.setNumThreads(2)
except ImportError:  # pragma: no cover
    cv2 = None
    np = None

try:
    from scenedetect import open_video, SceneManager
    from scenedetect.detectors import AdaptiveDetector, ContentDetector
except ImportError:  # pragma: no cover
    open_video = SceneManager = AdaptiveDetector = ContentDetector = None

_GRID_CACHE = {}


def _radial_tangent_grids(h, w):
    key = (int(h), int(w))
    hit = _GRID_CACHE.get(key)
    if hit is not None:
        return hit
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = (xx - w * 0.5) / max(1.0, w * 0.5)
    cy = (yy - h * 0.5) / max(1.0, h * 0.5)
    rad = np.sqrt(cx * cx + cy * cy) + 1e-4
    rx, ry = cx / rad, cy / rad
    tx, ty = -ry, rx
    # Border-ring mask (top 20%, bottom 20%, left 15%, right 15%) measures TRUE camera movement.
    bmask = np.zeros((h, w), dtype=bool)
    yb = max(1, int(round(h * 0.20)))
    xb = max(1, int(round(w * 0.15)))
    bmask[:yb, :] = True
    bmask[-yb:, :] = True
    bmask[:, :xb] = True
    bmask[:, -xb:] = True
    cmask = ~bmask
    res = (xx, yy, rx, ry, tx, ty, bmask, cmask)
    _GRID_CACHE[key] = res
    return res


def _res_tier(height):
    h = int(height or 0)
    if h >= 1000:
        return "1080p"
    if h >= 700:
        return "720p"
    return "480p"


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _mean_eoh(gray_small):
    """8-bin edge orientation histogram on a small grayscale frame."""
    if np is None or gray_small.size == 0:
        return [0.0] * 8
    gx = cv2.Sobel(gray_small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_small, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + math.pi) / (2.0 * math.pi) * 8.0
    bins = np.clip(ang.astype(np.int32), 0, 7)
    hist = np.zeros(8, dtype=np.float32)
    mask = mag > 18.0
    if np.any(mask):
        np.add.at(hist, bins[mask], mag[mask])
        s = float(hist.sum())
        if s > 1e-6:
            hist /= s
    return [round(float(x), 4) for x in hist]


def _foreground_stats(gray, bgr):
    """Estimate foreground centroid/fill, CIELAB chroma, and luminous projectile saliency."""
    h, w = gray.shape
    bdr_y = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_med = float(np.median(bdr_y))
    diff = np.abs(gray.astype(np.float32) - bg_med)
    bright = np.maximum(0.0, gray.astype(np.float32) - max(bg_med + 45.0, 175.0))
    bright_mask = bright > 0.0
    bright_ratio = float(np.mean(bright_mask))
    fg_mask = diff > 28.0
    fg_fill = float(np.mean(fg_mask))
    use_mask = bright_mask if (0.002 <= bright_ratio <= 0.14) else fg_mask
    ys, xs = np.nonzero(use_mask)
    if len(xs) >= 8:
        cx = float(np.mean(xs)) / float(w)
        cy = float(np.mean(ys)) / float(h)
    else:
        cx, cy = 0.5, 0.5
    bdr_std = float(np.std(bdr_y))
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab_a = float(np.mean(lab[..., 1])) - 128.0
    lab_b = float(np.mean(lab[..., 2])) - 128.0
    return {
        "fg_cx": round(cx, 3),
        "fg_cy": round(cy, 3),
        "fg_fill": round(fg_fill, 3),
        "luma": round(float(gray.mean()), 2),
        "lab_a": round(lab_a, 2),
        "lab_b": round(lab_b, 2),
        "bright_ratio": round(bright_ratio, 4),
        "bdr_std": round(bdr_std, 2),
    }


def _lk_inlier_ratio(prev_gray, cur_gray):
    """Auxiliary sparse LK RANSAC inlier ratio strictly for 3D-parallax orbit detection."""
    pts0 = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=90, qualityLevel=0.02, minDistance=6, blockSize=5
    )
    if pts0 is None or len(pts0) < 10:
        return 1.0, 0.0, 0.0
    pts1, st, _err = cv2.calcOpticalFlowPyrLK(
        prev_gray, cur_gray, pts0, None,
        winSize=(15, 15), maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.05),
    )
    if pts1 is None or st is None:
        return 1.0, 0.0, 0.0
    good0 = pts0[st.ravel() == 1].reshape(-1, 2)
    good1 = pts1[st.ravel() == 1].reshape(-1, 2)
    if len(good0) < 10:
        return 1.0, 0.0, 0.0
    M, inliers = cv2.estimateAffinePartial2D(
        good0, good1, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=150
    )
    if M is None or inliers is None:
        return 0.5, 0.0, 0.0
    a, c = float(M[0, 0]), float(M[1, 0])
    scale = math.sqrt(max(1e-8, a * a + c * c))
    rot_deg = math.degrees(math.atan2(c, a))
    zoom_pct = (scale - 1.0) * 100.0
    inl_ratio = float(np.mean(inliers.ravel() == 1))
    if abs(zoom_pct) > 15.0 or abs(rot_deg) > 10.0:
        return round(inl_ratio, 3), 0.0, 0.0
    return round(inl_ratio, 3), round(zoom_pct, 2), round(rot_deg, 2)


def _normalize_for_flow(gray):
    """Contrast-stabilized grayscale frame so brightness pops don't hallucinate fake flow."""
    g = gray.astype(np.float32)
    std = float(np.std(g))
    if std < 3.0:
        return gray
    g = (g - float(np.mean(g))) * (42.0 / std) + 128.0
    return np.clip(g, 0.0, 255.0).astype(np.uint8)


def _zero_flow():
    return {
        "cam_dx": 0.0, "cam_dy": 0.0, "cam_zoom": 0.0, "cam_rot": 0.0,
        "flow_mag": 0.0, "coherence": 0.0,
        "bg_cam": 0.0, "fg_act": 0.0, "bg_dx": 0.0, "bg_dy": 0.0, "bg_coherence": 0.0,
        "act_dx": 0.0, "act_dy": 0.0, "act_mag": 0.0, "act_x": 0.5, "act_y": 0.5,
        "grid18": [0.0] * 18,
        "flow_hist8": [0.125] * 8,
        "inlier_ratio": 1.0,
        "lk_zoom": 0.0,
        "lk_rot": 0.0,
        "subj_dx": 0.0, "subj_dy": 0.0, "subj_mag": 0.0,
    }


def _dense_flow_sample(prev_gray, cur_gray):
    """Contrast-stabilized Dense Farneback optical flow separating border camera vs center subject."""
    h, w = cur_gray.shape
    p_norm = _normalize_for_flow(prev_gray)
    c_norm = _normalize_for_flow(cur_gray)
    fl = cv2.calcOpticalFlowFarneback(p_norm, c_norm, None, 0.5, 2, 11, 2, 5, 1.1, 0)
    fx = fl[..., 0]
    fy = fl[..., 1]
    mag = np.sqrt(fx * fx + fy * fy)
    xx, yy, rx, ry, tx, ty, bmask, cmask = _radial_tangent_grids(h, w)

    cam_dx = float(np.mean(fx))
    cam_dy = float(np.mean(fy))
    flow_mag = float(np.mean(mag))
    cam_zoom = float(np.mean(fx * rx + fy * ry))
    cam_rot = float(np.mean(fx * tx + fy * ty))
    coherence = math.hypot(cam_dx, cam_dy) / max(1e-4, flow_mag)

    # Border-ring TRUE camera motion vs center subject action.
    bg_mag_vals = mag[bmask]
    bg_cam = float(np.median(bg_mag_vals))
    bg_mean_mag = float(np.mean(bg_mag_vals))
    bg_dx = float(np.mean(fx[bmask]))
    bg_dy = float(np.mean(fy[bmask]))
    bg_coherence = math.hypot(bg_dx, bg_dy) / max(1e-4, bg_mean_mag)
    fg_act = float(np.percentile(mag[cmask], 85))

    thr = max(0.35, float(np.percentile(mag, 80)))
    top_m = mag >= thr
    if np.any(top_m):
        act_x = float(np.mean(xx[top_m]) / float(w))
        act_y = float(np.mean(yy[top_m]) / float(h))
        act_dx = float(np.mean(fx[top_m]))
        act_dy = float(np.mean(fy[top_m]))
        act_mag = float(np.mean(mag[top_m]))
    else:
        act_x, act_y, act_dx, act_dy, act_mag = 0.5, 0.5, 0.0, 0.0, 0.0

    rh, cw = max(1, h // 3), max(1, w // 3)
    gfx, gfy = [], []
    for r in range(3):
        y0, y1 = r * rh, (h if r == 2 else (r + 1) * rh)
        for c in range(3):
            x0, x1 = c * cw, (w if c == 2 else (c + 1) * cw)
            gfx.append(round(float(np.mean(fx[y0:y1, x0:x1])), 2))
            gfy.append(round(float(np.mean(fy[y0:y1, x0:x1])), 2))
    grid18 = gfx + gfy

    ang = (np.arctan2(fy, fx) + math.pi) / (2.0 * math.pi) * 8.0
    bins = np.clip(ang.astype(np.int32), 0, 7)
    hist8 = np.zeros(8, dtype=np.float32)
    np.add.at(hist8, bins, mag)
    hsum = float(hist8.sum())
    if hsum > 1e-4:
        hist8 /= hsum
    else:
        hist8[:] = 0.125

    inl_ratio, lk_zoom, lk_rot = _lk_inlier_ratio(prev_gray, cur_gray)
    return {
        "cam_dx": round(cam_dx, 2),
        "cam_dy": round(cam_dy, 2),
        "cam_zoom": round(_clamp(cam_zoom, -15.0, 15.0), 2),
        "cam_rot": round(_clamp(cam_rot, -15.0, 15.0), 2),
        "flow_mag": round(flow_mag, 2),
        "coherence": round(_clamp(coherence, 0.0, 1.0), 3),
        "bg_cam": round(bg_cam, 2),
        "fg_act": round(fg_act, 2),
        "bg_dx": round(bg_dx, 2),
        "bg_dy": round(bg_dy, 2),
        "bg_coherence": round(_clamp(bg_coherence, 0.0, 1.0), 3),
        "act_dx": round(act_dx, 2),
        "act_dy": round(act_dy, 2),
        "act_mag": round(act_mag, 2),
        "act_x": round(act_x, 3),
        "act_y": round(act_y, 3),
        "grid18": grid18,
        "flow_hist8": [round(float(v), 4) for v in hist8],
        "inlier_ratio": inl_ratio,
        "lk_zoom": lk_zoom,
        "lk_rot": lk_rot,
        "subj_dx": round(act_dx, 2),
        "subj_dy": round(act_dy, 2),
        "subj_mag": round(act_mag, 2),
    }


def _hist_dist(h1, h2):
    return float(np.sum(np.abs(h1 - h2))) / 2.0


def detect_flash_aware_cuts(video_path, fps, samples, extra_cut_candidates=None, max_flash_len=3):
    """Strict 24fps full-frame cut detection (ContentDetector + AdaptiveDetector + per-frame MAD/HSV).

    1-3 frame flashes that return to prior histogram are tagged as flashes; all other sharp
    transitions become hard cuts so ZERO missed internal cuts survive inside a sub-clip!
    """
    cut_times = set()
    flash_times = set()

    sd_cuts = []
    if open_video is not None and SceneManager is not None and AdaptiveDetector is not None:
        try:
            vid = open_video(str(video_path))
            sm = SceneManager()
            sm.add_detector(AdaptiveDetector(adaptive_threshold=2.4, min_scene_len=4))
            if ContentDetector is not None:
                sm.add_detector(ContentDetector(threshold=20.0, min_scene_len=4))
            sm.detect_scenes(vid, frame_skip=0, show_progress=False)
            for s_start, _s_end in sm.get_scene_list():
                t = float(s_start.seconds)
                if t > 0.20:
                    sd_cuts.append(t)
        except Exception:
            sd_cuts = []

    n = len(samples)
    hists = [s["_hist"] for s in samples]
    times = [s["t"] for s in samples]

    def _is_flash_at(idx):
        if idx <= 0 or idx >= n:
            return False
        upper = min(n, idx + max_flash_len + 1)
        for j in range(idx + 1, upper):
            if _hist_dist(hists[idx - 1], hists[j]) <= 0.24:
                return True
        return False

    for i in range(1, n):
        hd = _hist_dist(hists[i - 1], hists[i])
        md = float(samples[i]["_mad"])
        if hd >= 0.40 or md >= 40.0 or (md >= 24.0 and hd >= 0.28):
            if _is_flash_at(i):
                flash_times.add(round(times[i], 3))
            else:
                cut_times.add(round(times[i], 3))

    for tc in list(sd_cuts) + list(extra_cut_candidates or ()):
        best_i = min(range(n), key=lambda k: abs(times[k] - tc)) if n else -1
        if 0 < best_i < n:
            if _is_flash_at(best_i):
                flash_times.add(round(times[best_i], 3))
            else:
                cut_times.add(round(float(tc), 3))

    dedup_cuts = []
    for t in sorted(cut_times):
        if not dedup_cuts or (t - dedup_cuts[-1]) >= 0.20:
            dedup_cuts.append(round(t, 3))
    return dedup_cuts, sorted(flash_times)


def _aggregate_window(win_samples):
    """Aggregate a boundary/keyframe window into a robust, flash-aware flow vector."""
    if not win_samples:
        v = _zero_flow()
        v.update({"t": 0.0, "fg_cx": 0.5, "fg_cy": 0.5, "fg_fill": 0.0,
                  "luma": 0.0, "lab_a": 0.0, "lab_b": 0.0, "flash_frac": 0.0,
                  "eoh": [0.125] * 8})
        return v
    flash_frac = sum(1 for s in win_samples if s.get("is_flash")) / float(len(win_samples))
    valid = [s for s in win_samples if not s.get("is_flash")]
    use = valid if valid else win_samples
    moving = [s for s in use if float(s.get("flow_mag", 0.0)) >= 0.30 or float(s.get("act_mag", 0.0)) >= 0.7]
    flow_use = moving if moving else use

    def _avg(lst, key, default=0.0):
        return sum(float(x.get(key, default)) for x in lst) / float(len(lst))

    g_dim, h_dim = 18, 8
    grid18 = [0.0] * g_dim
    fhist = [0.0] * h_dim
    eoh = [0.0] * h_dim
    for s in flow_use:
        g = s.get("grid18") or []
        if len(g) == g_dim:
            for k in range(g_dim):
                grid18[k] += float(g[k])
        fh = s.get("flow_hist8") or []
        if len(fh) == h_dim:
            for k in range(h_dim):
                fhist[k] += float(fh[k])
    inv_f = 1.0 / float(len(flow_use))
    grid18 = [round(v * inv_f, 2) for v in grid18]
    fh_sum = sum(fhist)
    fhist = [round(v / fh_sum, 4) for v in fhist] if fh_sum > 1e-6 else [0.125] * h_dim

    for s in use:
        eh = s.get("eoh") or []
        if len(eh) == h_dim:
            for k in range(h_dim):
                eoh[k] += float(eh[k])
    eh_sum = sum(eoh)
    eoh = [round(v / eh_sum, 4) for v in eoh] if eh_sum > 1e-6 else [0.125] * h_dim

    cam_dx = _avg(flow_use, "cam_dx")
    cam_dy = _avg(flow_use, "cam_dy")
    flow_mag = _avg(flow_use, "flow_mag")
    coherence = math.hypot(cam_dx, cam_dy) / max(1e-4, flow_mag) if flow_mag > 0.05 else 0.0
    eff_coh = 0.55 * coherence + 0.45 * _avg(flow_use, "coherence")

    bg_dx = _avg(flow_use, "bg_dx")
    bg_dy = _avg(flow_use, "bg_dy")
    bg_cam = _avg(flow_use, "bg_cam")
    bg_coh = 0.55 * (math.hypot(bg_dx, bg_dy) / max(1e-4, bg_cam) if bg_cam > 0.05 else 0.0) + 0.45 * _avg(flow_use, "bg_coherence")

    act_dx = _avg(flow_use, "act_dx")
    act_dy = _avg(flow_use, "act_dy")
    act_mag = _avg(flow_use, "act_mag")
    mid_t = sum(float(s.get("t", 0.0)) for s in win_samples) / float(len(win_samples))

    return {
        "t": round(mid_t, 3),
        "cam_dx": round(cam_dx, 2),
        "cam_dy": round(cam_dy, 2),
        "cam_zoom": round(_avg(flow_use, "cam_zoom"), 2),
        "cam_rot": round(_avg(flow_use, "cam_rot"), 2),
        "flow_mag": round(flow_mag, 2),
        "coherence": round(_clamp(eff_coh, 0.0, 1.0), 3),
        "bg_cam": round(bg_cam, 2),
        "fg_act": round(_avg(flow_use, "fg_act"), 2),
        "bg_dx": round(bg_dx, 2),
        "bg_dy": round(bg_dy, 2),
        "bg_coherence": round(_clamp(bg_coh, 0.0, 1.0), 3),
        "act_dx": round(act_dx, 2),
        "act_dy": round(act_dy, 2),
        "act_mag": round(act_mag, 2),
        "act_x": round(_avg(flow_use, "act_x", 0.5), 3),
        "act_y": round(_avg(flow_use, "act_y", 0.5), 3),
        "subj_dx": round(act_dx, 2),
        "subj_dy": round(act_dy, 2),
        "subj_mag": round(act_mag, 2),
        "grid18": grid18,
        "flow_hist8": fhist,
        "fg_cx": round(_avg(use, "fg_cx", 0.5), 3),
        "fg_cy": round(_avg(use, "fg_cy", 0.5), 3),
        "fg_fill": round(_avg(use, "fg_fill", 0.0), 3),
        "luma": round(_avg(use, "luma", 0.0), 2),
        "lab_a": round(_avg(use, "lab_a", 0.0), 2),
        "lab_b": round(_avg(use, "lab_b", 0.0), 2),
        "flash_frac": round(flash_frac, 3),
        "eoh": eoh,
    }


def _build_keyframes(seg, step_s=0.25, win_s=0.45):
    if not seg:
        return []
    t0, t1 = float(seg[0]["t"]), float(seg[-1]["t"])
    kfs = []
    cur = t0
    while cur <= t1 + 1e-4:
        win = [s for s in seg if (cur - win_s * 0.5) <= s["t"] <= (cur + win_s * 0.5)]
        if win:
            v = _aggregate_window(win)
            v["t"] = round(min(t1, max(t0, cur)), 3)
            kfs.append(v)
        cur += step_s
    return kfs[:14]


def _classify_camera_tier(seg, clip_class):
    if clip_class == "projectile_track":
        return "projectile_sky"
    if not seg:
        return "locked_camera"
    n = len(seg)
    med_bg = sorted(float(s.get("bg_cam", 0.0)) for s in seg)[n // 2]
    if med_bg >= 1.15:
        return "moving_camera"
    if med_bg < 0.85:
        return "locked_camera"
    return "moderate_camera"


def score_sakuga_coolness(span_samples):
    """Score a sub-clip's raw dynamism & classify its kinematic role."""
    if not span_samples:
        return 0.0, "filler"
    n = len(span_samples)
    rot_vals = [abs(float(s.get("cam_rot", 0.0))) for s in span_samples]
    lk_rot_vals = [abs(float(s.get("lk_rot", 0.0))) for s in span_samples]
    zoom_vals = [abs(float(s.get("cam_zoom", 0.0))) for s in span_samples]
    flow_mags = [float(s.get("flow_mag", 0.0)) for s in span_samples]
    act_mags = [float(s.get("act_mag", s.get("subj_mag", 0.0))) for s in span_samples]
    cohs = [float(s.get("coherence", 0.0)) for s in span_samples]
    brights = [float(s.get("bright_ratio", 0.0)) for s in span_samples]
    fills = [float(s.get("fg_fill", 0.0)) for s in span_samples]
    lumas = [float(s.get("luma", 100.0)) for s in span_samples]
    cxs = [float(s.get("fg_cx", 0.5)) for s in span_samples]
    cys = [float(s.get("fg_cy", 0.5)) for s in span_samples]
    bdr_stds = [float(s.get("bdr_std", 25.0)) for s in span_samples]
    inliers = [float(s.get("inlier_ratio", 1.0)) for s in span_samples]
    flash_frac = sum(1 for s in span_samples if s.get("is_flash")) / float(n)

    med_rot = sorted(rot_vals)[n // 2]
    med_lk_rot = sorted(lk_rot_vals)[n // 2]
    med_zoom = sorted(zoom_vals)[n // 2]
    mean_flow = sum(flow_mags) / float(n)
    mean_act = sum(act_mags) / float(n)
    max_act = max(act_mags)
    mean_coh = sum(cohs) / float(n)
    mean_inlier = sum(inliers) / float(n)
    mean_bright = sum(brights) / float(n)
    mean_fill = sum(fills) / float(n)
    mean_luma = sum(lumas) / float(n)
    mean_bdr_std = sum(bdr_stds) / float(n)
    mean_mad = sum(float(s.get("_mad", 0.0)) for s in span_samples) / float(n)

    travel_sweep = math.hypot(max(cxs) - min(cxs), max(cys) - min(cys))
    net_disp = math.hypot(cxs[-1] - cxs[0], cys[-1] - cys[0])
    path_len = sum(math.hypot(cxs[i] - cxs[i - 1], cys[i] - cys[i - 1]) for i in range(1, n))
    dir_ratio = (net_disp / path_len) if path_len > 0.05 else 0.0
    act_std = math.sqrt(sum((x - mean_act) ** 2 for x in act_mags) / float(n))

    parallax = max(0.0, 1.0 - mean_inlier)
    is_3d_orbit = (
        (mean_inlier <= 0.35 and (mean_flow >= 1.8 or mean_mad >= 10.0) and flash_frac < 0.35)
        or ((med_rot >= 1.0 or med_lk_rot >= 1.2) and (mean_flow >= 1.5 or mean_mad >= 8.0) and flash_frac < 0.35)
    )
    is_projectile = (
        flash_frac < 0.25
        and mean_luma < 145.0
        and 0.002 <= mean_bright <= 0.10
        and travel_sweep >= 0.22
        and mean_bdr_std <= 32.0
        and (dir_ratio >= 0.45 or mean_fill <= 0.15)
    )
    dx_signs = [1 if float(s.get("cam_dx", 0.0)) > 0.5 else (-1 if float(s.get("cam_dx", 0.0)) < -0.5 else 0) for s in span_samples]
    nz_signs = [v for v in dx_signs if v != 0]
    sign_flips = sum(1 for a, b in zip(nz_signs, nz_signs[1:]) if a != b)
    osc_ratio = sign_flips / max(1, len(nz_signs) - 1) if len(nz_signs) >= 3 else 0.0
    is_flat_speedline = (mean_inlier >= 0.55 and med_rot < 0.8 and med_zoom < 0.8 and (osc_ratio >= 0.45 or (mean_fill >= 0.55 and mean_coh < 0.30)))
    is_impact_strobe = (flash_frac >= 0.30 and mean_coh < 0.25)

    cam_dyn = _clamp(
        med_rot * 2.4 + med_lk_rot * 1.4 + med_zoom * 2.0 + parallax * 6.5 + mean_flow * 0.65 + (1.8 if is_3d_orbit else 0.0),
        0.0, 12.0,
    )
    proj_dyn = (
        _clamp(6.0 + travel_sweep * 8.0 + dir_ratio * 2.0 + (1.2 if mean_bdr_std <= 18.0 else 0.0), 0.0, 12.0)
        if is_projectile
        else _clamp(travel_sweep * 7.5 + mean_act * 0.45, 0.0, 10.0)
    )
    kin_dyn = _clamp(
        mean_act * 0.55 + act_std * 0.70 + max_act * 0.14 + mean_coh * 3.0 + travel_sweep * 4.0,
        0.0, 12.0,
    )

    penalty = 0.0
    if is_impact_strobe:
        penalty += 4.2
    if is_flat_speedline:
        penalty += 2.8
    if mean_fill > 0.55 and travel_sweep < 0.18 and med_rot < 0.7 and not is_3d_orbit:
        penalty += 2.4
    if mean_flow < 0.55 and mean_act < 1.2 and not is_projectile and not is_3d_orbit:
        penalty += 2.6

    raw = 0.40 * cam_dyn + 0.30 * proj_dyn + 0.30 * kin_dyn + (2.0 if is_projectile else (1.8 if is_3d_orbit else 0.0)) - penalty
    coolness = round(max(0.1, raw), 3)

    if is_projectile:
        clip_class = "projectile_track"
    elif is_3d_orbit:
        clip_class = "camera_orbit"
    elif is_impact_strobe:
        clip_class = "impact_flash"
    elif mean_flow < 0.65 and mean_act < 1.4:
        clip_class = "expressive_hold" if mean_fill >= 0.25 else "filler"
    else:
        clip_class = "kinetic_flow"
    return coolness, clip_class


def normalize_coolness_percentiles(records, lo=0.5, hi=9.9):
    """Map raw coolness smoothly to library-wide percentiles (eliminating 10.0 saturation ties)."""
    if not records:
        return
    for r in records:
        if "raw_coolness" not in r:
            r["raw_coolness"] = float(r.get("sakuga_coolness", 0.0))
    vals = sorted(float(r["raw_coolness"]) for r in records)
    n = len(vals)
    if n == 1:
        records[0]["sakuga_coolness"] = round((lo + hi) * 0.5, 2)
        return
    for r in records:
        rv = float(r["raw_coolness"])
        pos = bisect.bisect_left(vals, rv) + 0.5 * (bisect.bisect_right(vals, rv) - bisect.bisect_left(vals, rv))
        pct = pos / float(n)
        r["sakuga_coolness"] = round(lo + pct * (hi - lo), 2)
        r["coolness_pct"] = round(pct * 100.0, 1)


def _split_regime_boundaries(samples, cuts, min_dur=1.0, max_dur=3.40):
    if not samples:
        return []
    total_dur = samples[-1]["t"]
    if total_dur < 0.85:
        return []
    bounds = sorted({0.0, *[c for c in cuts if 0.25 < c < total_dur - 0.25], total_dur})

    refined = [bounds[0]]
    for a, b in zip(bounds, bounds[1:]):
        shot = [s for s in samples if a <= s["t"] <= b]
        if (b - a) >= 2.4 and len(shot) >= 12:
            for i in range(4, len(shot) - 4):
                t = shot[i]["t"]
                if (t - refined[-1]) < min_dur or (b - t) < min_dur:
                    continue
                left = shot[max(0, i - 5):i]
                right = shot[i:min(len(shot), i + 5)]
                l_rot = sum(abs(x.get("lk_rot", x["cam_rot"])) for x in left) / len(left)
                r_rot = sum(abs(x.get("lk_rot", x["cam_rot"])) for x in right) / len(right)
                l_fill = sum(x["fg_fill"] for x in left) / len(left)
                r_fill = sum(x["fg_fill"] for x in right) / len(right)
                l_br = sum(x["bright_ratio"] for x in left) / len(left)
                r_br = sum(x["bright_ratio"] for x in right) / len(right)
                l_plx = sum(1.0 - x["inlier_ratio"] for x in left) / len(left)
                r_plx = sum(1.0 - x["inlier_ratio"] for x in right) / len(right)
                l_bg = sum(x.get("bg_cam", 0.0) for x in left) / len(left)
                r_bg = sum(x.get("bg_cam", 0.0) for x in right) / len(right)
                fill_jump = abs(r_fill - l_fill) >= 0.28
                rot_drop = abs(l_rot - r_rot) >= 1.1
                proj_end = (l_br >= 0.004 and r_br < 0.002 and fill_jump)
                plx_jump = abs(l_plx - r_plx) >= 0.28
                cam_shift = (l_bg >= 1.6 and r_bg < 0.7) or (r_bg >= 1.6 and l_bg < 0.7)
                if fill_jump or rot_drop or proj_end or plx_jump or cam_shift:
                    refined.append(round(t, 3))
        refined.append(round(b, 3))

    refined = sorted(set(refined))
    final = []
    for a, b in zip(refined, refined[1:]):
        dur = b - a
        if dur < 0.85:
            continue
        if dur <= max_dur:
            final.append((round(a, 3), round(b, 3)))
        else:
            parts = max(2, int(math.ceil(dur / 2.8)))
            step = dur / parts
            for k in range(parts):
                s0 = a + k * step
                s1 = min(b, a + (k + 1) * step)
                if s1 - s0 >= 0.85:
                    final.append((round(s0, 3), round(s1, 3)))
    return final


def extract_subclips_from_file(video_path, curated=False, sample_step_fps=12.0, work_w=160, work_h=90):
    """Stream one video file with 24fps full-frame cut check + 12fps dense Farneback flow."""
    if cv2 is None or np is None:
        raise RuntimeError("OpenCV + numpy required (run via .venv\\Scripts\\python.exe).")
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    extra_cuts = []
    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        if src_fps <= 1.0 or src_fps > 240.0:
            src_fps = 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        stride = max(1, int(round(src_fps / float(sample_step_fps))))

        samples = []
        prev_sample_gray = None
        prev_unique_gray = None
        prev_sample_luma = None
        prev_full_gray = None
        prev_full_hist = None
        frame_idx = 0
        max_frames = int(src_fps * 300)
        while frame_idx < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            small = cv2.resize(bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            t = frame_idx / src_fps

            # Lightweight FULL-24fps hard-cut scan on every single frame (no skipped internal cuts!).
            if prev_full_gray is not None:
                full_mad = float(np.mean(np.abs(gray.astype(np.float32) - prev_full_gray.astype(np.float32))))
                if full_mad >= 22.0:
                    hsv_f = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                    h_f = cv2.calcHist([hsv_f], [0, 1], None, [12, 8], [0, 180, 0, 256])
                    cv2.normalize(h_f, h_f, alpha=1.0, norm_type=cv2.NORM_L1)
                    if prev_full_hist is not None and _hist_dist(prev_full_hist, h_f) >= 0.28:
                        extra_cuts.append(round(t, 3))
                    prev_full_hist = h_f
                else:
                    prev_full_hist = None
            prev_full_gray = gray

            if frame_idx % stride == 0:
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])
                cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
                if prev_full_hist is None:
                    prev_full_hist = hist

                mad = float(np.mean(np.abs(gray.astype(np.float32) - prev_sample_gray.astype(np.float32)))) if prev_sample_gray is not None else 0.0
                fg = _foreground_stats(gray, small)
                cur_luma = float(fg["luma"])
                dluma = abs(cur_luma - prev_sample_luma) if prev_sample_luma is not None else 0.0
                is_flash = bool(cur_luma > 210.0 or dluma > 42.0)

                if prev_unique_gray is None:
                    kin = _zero_flow()
                    prev_unique_gray = gray
                elif mad <= 0.6 and samples:
                    kin = dict(samples[-1]["_kin"])
                else:
                    kin = _dense_flow_sample(prev_unique_gray, gray)
                    prev_unique_gray = gray

                if samples and not is_flash and 0.002 <= fg["bright_ratio"] <= 0.14 and fg["bdr_std"] <= 32.0:
                    prev_s = samples[-1]
                    cdx = (fg["fg_cx"] - prev_s["fg_cx"]) * float(work_w) * 0.5
                    cdy = (fg["fg_cy"] - prev_s["fg_cy"]) * float(work_h) * 0.5
                    cmag = math.hypot(cdx, cdy)
                    if cmag > float(kin.get("act_mag", 0.0)) and cmag >= 1.5:
                        kin = dict(
                            kin,
                            act_dx=round(cdx, 2), act_dy=round(cdy, 2), act_mag=round(cmag, 2),
                            act_x=fg["fg_cx"], act_y=fg["fg_cy"],
                            subj_dx=round(cdx, 2), subj_dy=round(cdy, 2), subj_mag=round(cmag, 2),
                        )

                eoh = _mean_eoh(gray)
                tiny = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
                dh = qa_p0.dhash_from_gray9x8(tiny.tobytes())
                samples.append({
                    "t": round(t, 3),
                    **kin,
                    **fg,
                    "is_flash": is_flash,
                    "eoh": eoh,
                    "dhash": dh,
                    "_hist": hist,
                    "_mad": mad,
                    "_kin": kin,
                })
                prev_sample_gray = gray
                prev_sample_luma = cur_luma
            frame_idx += 1
    finally:
        cap.release()

    if len(samples) < 3:
        return []

    cuts, flashes = detect_flash_aware_cuts(path, src_fps, samples, extra_cut_candidates=extra_cuts)
    spans = _split_regime_boundaries(samples, cuts)
    if not spans:
        dur = samples[-1]["t"]
        if dur >= 0.85:
            spans = [(0.0, round(dur, 3))]
        else:
            return []

    # Erode 2 frames inside every internal cut/regime boundary.
    total_dur = float(samples[-1]["t"])
    erode_s = 2.0 / max(1.0, float(src_fps))
    eroded_spans = []
    for s_in, s_out in spans:
        e_in = (s_in + erode_s) if s_in > 0.05 else s_in
        e_out = (s_out - erode_s) if s_out < (total_dur - 0.05) else s_out
        if (e_out - e_in) >= 0.85:
            eroded_spans.append((round(e_in, 3), round(e_out, 3)))
        elif (s_out - s_in) >= 0.85 and bool(curated or path.parent.name.lower() in CURATED_FOLDER_NAMES):
            eroded_spans.append((round(s_in, 3), round(s_out, 3)))
    spans = eroded_spans
    if not spans:
        return []

    folder_name = path.parent.name
    is_curated = bool(curated or folder_name.lower() in CURATED_FOLDER_NAMES)
    parent_sig = hashlib.sha1(str(path.resolve()).encode("utf-8", "replace")).hexdigest()[:12]
    records = []
    for idx, (s_in, s_out) in enumerate(spans):
        seg = [s for s in samples if s_in - 0.01 <= s["t"] <= s_out + 0.01]
        if len(seg) < 3:
            continue
        raw_cool, clip_class = score_sakuga_coolness(seg)
        camera_tier = _classify_camera_tier(seg, clip_class)
        med_bg_cam = round(sorted(float(s.get("bg_cam", 0.0)) for s in seg)[len(seg) // 2], 2)
        med_fg_act = round(sorted(float(s.get("fg_act", 0.0)) for s in seg)[len(seg) // 2], 2)

        # Denser 0.45s edge windows (5-6 samples at 12fps!).
        en_win = [s for s in seg if s["t"] <= s_in + 0.45] or seg[:4]
        ex_win = [s for s in seg if s["t"] >= s_out - 0.45] or seg[-4:]
        enter_vec = _aggregate_window(en_win)
        exit_vec = _aggregate_window(ex_win)
        enter_vec["t"] = round(s_in, 3)
        exit_vec["t"] = round(s_out, 3)

        apex_s = max(
            seg,
            key=lambda s: (
                (0.0 if s.get("is_flash") else 1.0)
                * (float(s.get("act_mag", 0.0)) + float(s.get("bg_cam", 0.0)) * 1.2
                   + abs(float(s.get("cam_rot", 0.0))) * 2.0 + abs(float(s.get("cam_zoom", 0.0))) * 1.5
                   + (2.0 if s["bright_ratio"] >= 0.003 else 0.0))
            ),
        )
        ap_win = [s for s in seg if abs(s["t"] - apex_s["t"]) <= 0.18] or [apex_s]
        apex_vec = _aggregate_window(ap_win)
        apex_vec["t"] = round(float(apex_s["t"]), 3)

        keyframes = _build_keyframes(seg, step_s=0.25, win_s=0.45)
        dh_list = [int(seg[0]["dhash"]), int(seg[len(seg) // 2]["dhash"]), int(seg[-1]["dhash"])]
        sub_id = f"{parent_sig}_{idx:03d}"
        dur = round(s_out - s_in, 3)
        records.append({
            "subclip_id": sub_id,
            "parent_id": parent_sig,
            "parent_path": str(path),
            "parent_name": path.name,
            "parent_folder": folder_name,
            "in_t": round(s_in, 3),
            "out_t": round(s_out, 3),
            "duration": dur,
            "micro": bool(dur < 1.0),
            "fps": round(src_fps, 3),
            "width": width,
            "height": height,
            "resolution_tier": _res_tier(height),
            "curated": is_curated,
            "clip_class": clip_class,
            "camera_tier": camera_tier,
            "med_bg_cam": med_bg_cam,
            "med_fg_act": med_fg_act,
            "raw_coolness": raw_cool,
            "sakuga_coolness": raw_cool,
            "apex_t": round(float(apex_s["t"]), 3),
            "enter_vec": enter_vec,
            "apex_vec": apex_vec,
            "exit_vec": exit_vec,
            "keyframes": keyframes,
            "flashes_in_span": [ft for ft in flashes if s_in <= ft <= s_out],
            "dhashes": dh_list,
            "canonical_id": sub_id,
        })
    return records


def deduplicate_subclips_dhash(records, max_hamming=6):
    ordered = sorted(
        records,
        key=lambda r: (not r.get("curated", False), r.get("resolution_tier") != "1080p", r["subclip_id"]),
    )
    canonical_hashes = []
    dup_count = 0
    for rec in ordered:
        rhs = rec.get("dhashes") or []
        matched = None
        for cid, chs in canonical_hashes:
            hits = sum(1 for h in rhs if any(qa_p0.hamming64(h, ch) <= max_hamming for ch in chs))
            if hits >= 2:
                matched = cid
                break
        if matched is not None:
            rec["canonical_id"] = matched
            dup_count += 1
        else:
            rec["canonical_id"] = rec["subclip_id"]
            canonical_hashes.append((rec["subclip_id"], rhs))
    return dup_count


def _cos2(ax, ay, bx, by, min_norm=0.25):
    na = math.hypot(ax, ay)
    nb = math.hypot(bx, by)
    if na < min_norm or nb < min_norm:
        return 0.0, False
    return (ax * bx + ay * by) / (na * nb), True


def _cos_vec(va, vb, min_norm=0.25):
    if not va or not vb or len(va) != len(vb):
        return 0.0, False
    dot = na = nb = 0.0
    for x, y in zip(va, vb):
        fx, fy = float(x), float(y)
        dot += fx * fy
        na += fx * fx
        nb += fy * fy
    na = math.sqrt(na)
    nb = math.sqrt(nb)
    if na < min_norm or nb < min_norm:
        return 0.0, False
    return dot / (na * nb), True


def _role_margin(role_scores):
    vals = sorted((float(v) for v in (role_scores or {}).values()), reverse=True)
    return (vals[0] - vals[1]) if len(vals) >= 2 else 0.0


def _check_semantic_role_gate(sub_a, sub_b, en):
    """Return True if semantic shot-role compatibility rejects the join."""
    ra = sub_a.get("role")
    rb = sub_b.get("role")
    if not ra and not rb:
        return False
    sb_scores = sub_b.get("role_scores") or {}
    margin_b = _role_margin(sb_scores)
    # Never cut action/projectile straight into kissing close-up!
    if rb == "romance_kiss" and ra in {"action_battle", "aerial_projectile"}:
        return True
    # Never cut action/projectile into locked-camera standing/walking idle shot!
    if rb == "calm_walk_stand" and sub_b.get("camera_tier") == "locked_camera" and ra in {"action_battle", "aerial_projectile"}:
        return True
    # Flying orb / aerial projectile requires strict projectile_track OR confident aerial_projectile moving shot.
    if ra == "aerial_projectile" or sub_a.get("clip_class") == "projectile_track":
        if sub_b.get("clip_class") == "projectile_track":
            return False
        b_bg = float(en.get("bg_cam", sub_b.get("med_bg_cam", 0.0)))
        is_moving = (b_bg >= 1.15 and sub_b.get("camera_tier") == "moving_camera")
        if not (rb == "aerial_projectile" and margin_b >= 0.025 and is_moving):
            return True
    return False


def dry_flow_score(sub_a, sub_b, clip_sim=None, fg_clip_sim=None, vec_a=None, vec_b=None):
    """Strict P1.6 DRY flow score (0..100) with camera-tier, shot-role, and zoom-direction gates."""
    ex = vec_a if vec_a is not None else (sub_a.get("exit_vec") or {})
    en = vec_b if vec_b is not None else (sub_b.get("enter_vec") or {})

    a_fmag = float(ex.get("flow_mag", 0.0))
    b_fmag = float(en.get("flow_mag", 0.0))
    a_amag = float(ex.get("act_mag", ex.get("subj_mag", 0.0)))
    b_amag = float(en.get("act_mag", en.get("subj_mag", 0.0)))
    a_zoom, b_zoom = float(ex.get("cam_zoom", 0.0)), float(en.get("cam_zoom", 0.0))
    a_rot, b_rot = float(ex.get("cam_rot", 0.0)), float(en.get("cam_rot", 0.0))
    a_coh = float(ex.get("coherence", 0.35))
    b_coh = float(en.get("coherence", 0.35))
    a_luma = float(ex.get("luma", 100.0))
    b_luma = float(en.get("luma", 100.0))
    a_ff = float(ex.get("flash_frac", 0.0))
    b_ff = float(en.get("flash_frac", 0.0))
    a_bg = ex.get("bg_cam")
    b_bg = en.get("bg_cam")
    tier_a = sub_a.get("camera_tier")
    tier_b = sub_b.get("camera_tier")

    # --- Hard Rejection Gates ---
    # 1) Camera-tier compatibility (never slam moving camera into locked-off character acting!).
    a_is_moving = (tier_a == "moving_camera") or (a_bg is not None and float(a_bg) >= 1.35)
    b_is_locked = (tier_b == "locked_camera") or (b_bg is not None and float(b_bg) < 0.90 and abs(b_zoom) < 0.30 and abs(b_rot) < 0.30)
    a_is_locked = (tier_a == "locked_camera") or (a_bg is not None and float(a_bg) < 0.90 and abs(a_zoom) < 0.30 and abs(a_rot) < 0.30)
    b_is_fast_moving = (tier_b == "moving_camera" and (b_bg is None or float(b_bg) >= 1.60)) or (b_bg is not None and float(b_bg) >= 1.60)
    if a_is_moving and b_is_locked:
        return 0.0
    if a_is_locked and b_is_fast_moving:
        return 0.0

    # 2) Zero-shot CLIP semantic shot-role compatibility.
    if _check_semantic_role_gate(sub_a, sub_b, en):
        return 0.0

    # 3) Dead-stop: moving shot slamming into a still frame.
    a_moving = (a_fmag >= 1.4 or a_amag >= 2.5 or abs(a_zoom) >= 0.45 or abs(a_rot) >= 0.45)
    b_still = (b_fmag < 0.75 and b_amag < 1.3 and abs(b_zoom) < 0.30 and abs(b_rot) < 0.30)
    if a_moving and b_still:
        return 0.0

    # 4) Flash / whiteout face mismatch.
    if (b_ff >= 0.30 and a_ff < 0.30) or (b_luma > 205.0 and a_luma < 145.0):
        return 0.0

    # 5) Static vibrating impact strobe entry.
    if b_coh < 0.16 and abs(b_zoom) < 0.35 and abs(b_rot) < 0.35 and b_amag < 2.5:
        return 0.0

    both_still = (a_fmag < 0.6 and a_amag < 1.2 and b_fmag < 0.6 and b_amag < 1.2)

    # --- Pillar 1: Optical-Flow Continuity (48 pts) ---
    act_cos, act_ok = _cos2(
        float(ex.get("act_dx", ex.get("subj_dx", 0.0))),
        float(ex.get("act_dy", ex.get("subj_dy", 0.0))),
        float(en.get("act_dx", en.get("subj_dx", 0.0))),
        float(en.get("act_dy", en.get("subj_dy", 0.0))),
        min_norm=0.4,
    )
    cam_cos, cam_ok = _cos2(
        float(ex.get("cam_dx", 0.0)), float(ex.get("cam_dy", 0.0)),
        float(en.get("cam_dx", 0.0)), float(en.get("cam_dy", 0.0)),
        min_norm=0.25,
    )
    grid_cos, grid_ok = _cos_vec(ex.get("grid18"), en.get("grid18"), min_norm=0.5)

    same_zoom = (a_zoom * b_zoom > 0.08) and (abs(a_zoom) >= 0.25 and abs(b_zoom) >= 0.25)
    same_rot = (a_rot * b_rot > 0.08) and (abs(a_rot) >= 0.25 and abs(b_rot) >= 0.25)
    opp_zoom = (a_zoom * b_zoom < -0.08) and (abs(a_zoom) >= 0.25 and abs(b_zoom) >= 0.25)
    opposite_penalty = 0.0
    if (act_ok or cam_ok) and not (same_zoom or same_rot):
        if act_cos < 0.10 and cam_cos < 0.10 and grid_cos < 0.05:
            opposite_penalty += 40.0
    if opp_zoom:
        opposite_penalty += 24.0  # Kills jarring zoom-in -> zoom-out vibe reversal!

    act_pts = (act_cos * 16.0 if act_cos >= 0.0 else act_cos * 18.0) if act_ok else 0.0
    cam_pts = (cam_cos * 10.0) if cam_ok else 0.0
    grid_pts = (grid_cos * 12.0 if grid_cos >= 0.0 else grid_cos * 8.0) if grid_ok else 0.0
    zr_pts = 0.0
    if same_zoom:
        zr_pts += 6.0
    if same_rot:
        zr_pts += 5.0
    elif a_rot * b_rot < -0.25:
        zr_pts -= 3.0

    coh_avg = 0.5 * (a_coh + b_coh)
    coh_mult = _clamp(0.70 + 0.55 * coh_avg, 0.70, 1.12)
    flow_pts = _clamp((act_pts + cam_pts + grid_pts + zr_pts) * coh_mult, -30.0, 48.0)

    # --- Pillar 2: Speed & Camera-Energy Handoff + Spatial Anchor (18 pts) ---
    va = max(a_fmag, a_amag * 0.5)
    vb = max(b_fmag, b_amag * 0.5)
    speed_pts = 6.0 * (min(va, vb) / max(va, vb)) if (va >= 0.4 and vb >= 0.4) else 0.0
    # Reward matching border-ring camera energy (e.g., Itano ships -> MHA ice ramp!).
    if a_bg is not None and b_bg is not None and (float(a_bg) >= 0.4 or float(b_bg) >= 0.4):
        bg_ratio = min(float(a_bg), float(b_bg)) / max(float(a_bg), float(b_bg), 0.1)
        speed_pts += 4.0 * bg_ratio
    else:
        speed_pts += 4.0 * (min(va, vb) / max(va, vb)) if (va >= 0.4 and vb >= 0.4) else 0.0

    ax_a = float(ex.get("act_x", ex.get("fg_cx", 0.5)))
    ay_a = float(ex.get("act_y", ex.get("fg_cy", 0.5)))
    ax_b = float(en.get("act_x", en.get("fg_cx", 0.5)))
    ay_b = float(en.get("act_y", en.get("fg_cy", 0.5)))
    adist = math.hypot(ax_a - ax_b, ay_a - ay_b)
    anchor_pts = 8.0 * _clamp(1.0 - adist / 0.55, 0.0, 1.0)
    cdx_a = float(ex.get("cam_dx", 0.0))
    if cdx_a > 0.6 and ax_a > 0.65 and ax_b < 0.35:
        anchor_pts = max(anchor_pts, 7.0)
    elif cdx_a < -0.6 and ax_a < 0.35 and ax_b > 0.65:
        anchor_pts = max(anchor_pts, 7.0)
    handoff_pts = _clamp(speed_pts + anchor_pts, 0.0, 18.0)

    # --- Pillar 3: Visual / Semantic Continuity via ViT-B-16 Global + FG CLIP (20 pts) ---
    if clip_sim is not None or fg_clip_sim is not None:
        g_sim = float(clip_sim) if clip_sim is not None else float(fg_clip_sim)
        f_sim = float(fg_clip_sim) if fg_clip_sim is not None else g_sim
        blended = 0.55 * g_sim + 0.45 * f_sim
        clip_pts = 20.0 * _clamp((blended - 0.42) / 0.42, 0.0, 1.0)
    else:
        eoh_a = ex.get("eoh") or []
        eoh_b = en.get("eoh") or []
        if len(eoh_a) == 8 and len(eoh_b) == 8:
            esim = sum(math.sqrt(max(0.0, float(x) * float(y))) for x, y in zip(eoh_a, eoh_b))
            clip_pts = 10.0 * _clamp((esim - 0.5) / 0.45, 0.0, 1.0)
        else:
            clip_pts = 4.0

    # --- Pillar 4: Tonal / Luma & Lab Chroma Continuity (14 pts) ---
    dluma = abs(a_luma - b_luma)
    luma_pts = 10.0 * _clamp(1.0 - max(0.0, dluma - 18.0) / 95.0, 0.0, 1.0)
    if dluma > 85.0:
        luma_pts -= 6.0
    dlab = math.hypot(
        float(ex.get("lab_a", 0.0)) - float(en.get("lab_a", 0.0)),
        float(ex.get("lab_b", 0.0)) - float(en.get("lab_b", 0.0)),
    )
    chroma_pts = 4.0 * _clamp(1.0 - dlab / 55.0, 0.0, 1.0)
    tone_pts = _clamp(luma_pts + chroma_pts, -6.0, 14.0)

    cool_tiebreak = 4.0 * _clamp(float(sub_b.get("sakuga_coolness", 5.0)) / 10.0, 0.0, 1.0)

    total = flow_pts + handoff_pts + clip_pts + tone_pts + cool_tiebreak - opposite_penalty
    if both_still:
        total = min(total, 15.0)
    return round(_clamp(total, 0.0, 100.0), 2)


def find_best_flow_join(sub_a, sub_b, clip_sim=None, fg_clip_sim=None, min_dur=1.0, allow_trim=True):
    """Slide (out_t, in_t) over candidate boundary keyframes to find the cleanest dry flow join."""
    a_in = float(sub_a.get("in_t", 0.0))
    a_out = float(sub_a.get("out_t", a_in + 1.0))
    b_in = float(sub_b.get("in_t", 0.0))
    b_out = float(sub_b.get("out_t", b_in + 1.0))
    a_dur = a_out - a_in
    b_dur = b_out - b_in

    if allow_trim:
        a_kfs = [k for k in (sub_a.get("keyframes") or []) if float(k["t"]) >= a_in + min(min_dur, a_dur * 0.65) and float(k["t"]) >= a_in + a_dur * 0.55]
        b_kfs = [k for k in (sub_b.get("keyframes") or []) if float(k["t"]) <= b_out - min(min_dur, b_dur * 0.65) and float(k["t"]) <= b_in + b_dur * 0.45]
    else:
        a_kfs = []
        b_kfs = []

    if not a_kfs:
        a_kfs = [dict(sub_a.get("exit_vec") or {}, t=a_out)]
    else:
        a_kfs.append(dict(sub_a.get("exit_vec") or {}, t=a_out))
    if not b_kfs:
        b_kfs = [dict(sub_b.get("enter_vec") or {}, t=b_in)]
    else:
        b_kfs.insert(0, dict(sub_b.get("enter_vec") or {}, t=b_in))

    best_score = -1.0
    best_pair = (a_out, b_in, a_kfs[-1], b_kfs[0])
    for va in a_kfs:
        for vb in b_kfs:
            sc = dry_flow_score(sub_a, sub_b, clip_sim=clip_sim, fg_clip_sim=fg_clip_sim, vec_a=va, vec_b=vb)
            if sc > best_score:
                best_score = sc
                best_pair = (float(va["t"]), float(vb["t"]), va, vb)

    out_t, in_t, va, vb = best_pair
    act_cos, _ = _cos2(va.get("act_dx", 0), va.get("act_dy", 0), vb.get("act_dx", 0), vb.get("act_dy", 0), 0.4)
    cam_cos, _ = _cos2(va.get("cam_dx", 0), va.get("cam_dy", 0), vb.get("cam_dx", 0), vb.get("cam_dy", 0), 0.25)
    grid_cos, _ = _cos_vec(va.get("grid18"), vb.get("grid18"), 0.5)
    diag = {
        "score": round(max(0.0, best_score), 2),
        "out_t": round(out_t, 3),
        "in_t": round(in_t, 3),
        "act_cos": round(act_cos, 3),
        "cam_cos": round(cam_cos, 3),
        "grid_cos": round(grid_cos, 3),
        "a_bg_cam": round(float(va.get("bg_cam", 0.0)), 2),
        "b_bg_cam": round(float(vb.get("bg_cam", 0.0)), 2),
        "a_zoom": round(float(va.get("cam_zoom", 0.0)), 2),
        "b_zoom": round(float(vb.get("cam_zoom", 0.0)), 2),
        "a_rot": round(float(va.get("cam_rot", 0.0)), 2),
        "b_rot": round(float(vb.get("cam_rot", 0.0)), 2),
        "dluma": round(abs(float(va.get("luma", 0.0)) - float(vb.get("luma", 0.0))), 1),
        "clip_sim": round(float(clip_sim), 3) if clip_sim is not None else None,
        "fg_clip_sim": round(float(fg_clip_sim), 3) if fg_clip_sim is not None else None,
    }
    return round(max(0.0, best_score), 2), round(out_t, 3), round(in_t, 3), diag


def _legacy_class_from_pattern(pattern_class):
    if pattern_class in ("orbit_L", "orbit_R", "roll_cw", "roll_ccw"):
        return "moving_camera"
    if pattern_class in ("pan_h_L", "pan_h_R", "tilt_v_U", "tilt_v_D", "push_in", "pull_out", "tracking_chase"):
        return "moving_camera"
    if pattern_class == "projectile":
        return "projectile"
    if pattern_class == "chaos":
        return "impact_flash"
    if pattern_class == "static_acting":
        return "expressive_hold"
    return "filler"


def _legacy_tier_from_pattern(pattern_class):
    if pattern_class in ("orbit_L", "orbit_R", "roll_cw", "roll_ccw"):
        return "orbit"
    if pattern_class in ("pan_h_L", "pan_h_R", "tilt_v_U", "tilt_v_D", "push_in", "pull_out", "tracking_chase", "projectile"):
        return "moving"
    return "static"


def _legacy_vec(win, t_val, color):
    return {
        "t": round(float(t_val), 3),
        "dx": float(win.get("screen_dx", 0.0)),
        "dy": float(win.get("screen_dy", 0.0)),
        "cam_dx": float(win.get("screen_dx", 0.0)),
        "cam_dy": float(win.get("screen_dy", 0.0)),
        "bg_cam": round(float(win.get("norm_speed", 0.0)) * 5.0, 3),
        "flow_mag": round(float(win.get("norm_speed", 0.0)) * 5.0, 3),
        "act_mag": round(float(win.get("norm_speed", 0.0)) * 5.0, 3),
        "coherence": round(float(win.get("border_inlier", 0.0)), 3),
        "fg_cx": float((win.get("roi_xy") or [0.5, 0.5])[0]),
        "fg_cy": float((win.get("roi_xy") or [0.5, 0.5])[1]),
        "luma": round(float((color or {}).get("mean_L", 50.0)) * 2.55, 1),
    }


def _boundary_figure_descriptor(bgr) -> dict:
    """Compute compact central-figure descriptor (cx, cy, area, 4x4 grid) from one BGR frame."""
    import cv2
    import numpy as np

    small = cv2.resize(bgr, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
    h, w = small.shape[:2]
    border = np.concatenate([
        small[:4, :, :].reshape(-1, 3),
        small[-4:, :, :].reshape(-1, 3),
        small[:, :5, :].reshape(-1, 3),
        small[:, -5:, :].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(border, axis=0)
    color_dist = np.linalg.norm(small - bg_med[None, None, :], axis=2)
    gray = 0.114 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.299 * small[:, :, 2]
    gx = np.abs(np.diff(gray, axis=1, append=gray[:, -1:]))
    gy = np.abs(np.diff(gray, axis=0, append=gray[-1:, :]))
    edge = gx + gy

    yy, xx = np.mgrid[0:h, 0:w]
    nx = (xx / float(w - 1)) - 0.5
    ny = (yy / float(h - 1)) - 0.5
    center_w = np.exp(-(nx * nx / 0.22 + ny * ny / 0.24))

    cd_n = color_dist / max(24.0, float(np.percentile(color_dist, 92)))
    ed_n = edge / max(18.0, float(np.percentile(edge, 92)))
    sal = np.clip(0.58 * cd_n + 0.42 * ed_n, 0.0, 2.0) * (0.45 + 0.55 * center_w)
    thr = max(0.50, float(np.percentile(sal, 72)))
    mask = (sal >= thr).astype(np.float32)
    msum = float(mask.sum())
    if msum < 1.0:
        return {"cx": 0.5, "cy": 0.5, "area": 0.0, "grid_4x4": [0.0] * 16}

    cx = float((mask * (xx / float(w - 1))).sum() / msum)
    cy = float((mask * (yy / float(h - 1))).sum() / msum)
    area = float(mask.mean())
    # Normalized 4x4 spatial silhouette vector
    grid = cv2.resize(mask, (4, 4), interpolation=cv2.INTER_AREA).ravel()
    norm = float(np.linalg.norm(grid)) + 1e-6
    grid_list = [round(float(v / norm), 4) for v in grid]
    return {"cx": round(cx, 3), "cy": round(cy, 3), "area": round(area, 3), "grid_4x4": grid_list}


def extract_subclips_v2(video_path, curated=False, min_flow_dur=0.70, folder_label=None):
    """Phase P1.7 (SCHEMA=8): RAFT-small pattern-change sub-clip extractor.

    Splits raw videos on native hard cuts AND smoothed camera-pattern changes.
    Emits flow-pool sub-clips ONLY for confident moving/projectile/orbit classes
    with duration >= min_flow_dur (static dialogue holds are kept strictly out
    of the flow pool via ``is_flow_pool=False``).
    Also captures exact first-frame (``entry_figure``) and last-frame (``exit_figure``)
    central-figure alignment descriptors for flow-cut matching.
    """
    from . import camera_flow

    vp = Path(video_path)
    analysis = camera_flow.analyze_video_frames(vp)
    fps = float(analysis.get("fps") or 24.0)
    w = int(analysis.get("width") or 0)
    h = int(analysis.get("height") or 0)
    parent_folder = folder_label or vp.parent.name
    stem_sig = hashlib.sha1(str(vp.resolve()).encode("utf-8", "replace")).hexdigest()[:10]
    recs = []
    cap = None
    try:
        import cv2
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            cap.release()
            cap = None
    except Exception:
        cap = None

    def _grab_fig(t_sec):
        if cap is None:
            return None
        try:
            fi = max(0, int(round(float(t_sec) * max(1.0, fps))))
            cap.set(1, fi)  # cv2.CAP_PROP_POS_FRAMES == 1
            ok, bgr = cap.read()
            if ok and bgr is not None:
                return _boundary_figure_descriptor(bgr)
        except Exception:
            return None
        return None

    try:
        for idx, seg in enumerate(analysis.get("segments") or []):
            in_t = float(seg["in_t"])
            out_t = float(seg["out_t"])
            dur = max(0.0, out_t - in_t)
            pcls = str(seg.get("pattern_class") or "uncertain")
            en = dict(seg.get("entry_window") or {})
            ex = dict(seg.get("exit_window") or {})
            col = dict(seg.get("color") or {})
            is_flow = bool(seg.get("is_flow_pool")) and dur >= float(min_flow_dur) and (
                float(en.get("confidence", 0.0)) >= 0.45 and float(ex.get("confidence", 0.0)) >= 0.45
            )
            # Skip ultra-short static slivers so index stays lean
            if not is_flow and dur < 0.75:
                continue
            apex_t = 0.5 * (in_t + out_t)
            sid = f"{stem_sig}_{idx:03d}"
            # Simple coolness proxy from pattern rarity & speed (normalized later)
            spd = 0.5 * (float(en.get("norm_speed", 0.0)) + float(ex.get("norm_speed", 0.0)))
            bonus = 3.0 if pcls.startswith("orbit_") else (2.5 if pcls == "projectile" else (1.5 if pcls in ("push_in", "pull_out", "roll_cw", "roll_ccw") else 0.5))
            if not is_flow:
                bonus = 0.0
            raw_cool = round(min(10.0, bonus + min(5.0, spd * 2.5)), 2)

            rec = {
                "schema": SCHEMA,
                "subclip_id": sid,
                "canonical_id": sid,
                "parent_path": str(vp),
                "parent_name": vp.name,
                "parent_folder": parent_folder,
                "width": w,
                "height": h,
                "res_tier": _res_tier(h),
                "fps": round(fps, 3),
                "curated": bool(curated),
                "in_t": round(in_t, 3),
                "out_t": round(out_t, 3),
                "apex_t": round(apex_t, 3),
                "duration": round(dur, 3),
                "pattern_class": pcls,
                "is_flow_pool": is_flow,
                "entry_window": en,
                "exit_window": ex,
                "color": col,
                "pair_count": int(seg.get("pair_count") or 0),
                # Legacy compatibility fields
                "clip_class": _legacy_class_from_pattern(pcls),
                "camera_tier": _legacy_tier_from_pattern(pcls),
                "med_bg_cam": round(spd * 5.0, 3),
                "sakuga_coolness": raw_cool,
                "enter_vec": _legacy_vec(en, in_t, col),
                "apex_vec": _legacy_vec(ex if float(ex.get("norm_speed", 0)) > float(en.get("norm_speed", 0)) else en, apex_t, col),
                "exit_vec": _legacy_vec(ex, out_t, col),
                "micro": dur < 1.0,
                "dhash": 0,
            }
            if is_flow:
                ef = _grab_fig(in_t)
                xf = _grab_fig(max(in_t, out_t - (1.0 / max(1.0, fps))))
                if ef is not None:
                    rec["entry_figure"] = ef
                if xf is not None:
                    rec["exit_figure"] = xf
            recs.append(rec)
    finally:
        if cap is not None:
            cap.release()
    return recs
