"""Flow V3 dynamic 8 fps frame-stream match-cut hunter & trajectory planner.

Pure Python standard library only (must remain importable under ``python -B -S``).

Uses the frozen ``shot_schema`` binary contract (gracefully falling back to
matching local constants so synthetic in-memory libraries work in unit tests).
"""
from __future__ import annotations

import math
from pathlib import Path

from . import choreographer

# Frozen shot_schema contract with pure-stdlib fallback for synthetic tests.
try:
    from . import shot_schema as _ss
    SAMPLE_FPS = float(_ss.SAMPLE_FPS)
    DT = float(_ss.DT)
    F_BG_DX = _ss.F_BG_DX
    F_BG_DY = _ss.F_BG_DY
    F_BG_ZOOM = _ss.F_BG_ZOOM
    F_BG_ROT = _ss.F_BG_ROT
    F_FG_DX = _ss.F_FG_DX
    F_FG_DY = _ss.F_FG_DY
    F_FG_SPEED = _ss.F_FG_SPEED
    F_FG_CX = _ss.F_FG_CX
    F_FG_CY = _ss.F_FG_CY
    F_FG_SCALE = _ss.F_FG_SCALE
    F_DOM_ANGLE = _ss.F_DOM_ANGLE
    F_LINE_ANISO = _ss.F_LINE_ANISO
    F_LUMA = _ss.F_LUMA
    F_LAB_A = _ss.F_LAB_A
    F_LAB_B = _ss.F_LAB_B
    F_SYMMETRY = _ss.F_SYMMETRY
    F_SAKUGA = _ss.F_SAKUGA
    F_IMPACT = _ss.F_IMPACT
    F_CADENCE = getattr(_ss, "F_UNIQUE_CADENCE", getattr(_ss, "F_CADENCE", 18))
    F_FLAGS = _ss.F_FLAGS
    F_FG_MASK = _ss.F_FG_MASK
    FLAG_IS_FLASH = _ss.FLAG_IS_FLASH
    FLAG_IS_HOLD = _ss.FLAG_IS_HOLD
    FLAG_IS_EMPTY_BG = _ss.FLAG_IS_EMPTY_BG
    FLAG_HAS_FACE_EYE = _ss.FLAG_HAS_FACE_EYE
    FLAG_CAN_VFLIP = _ss.FLAG_CAN_VFLIP
    _transform_frame_fn = _ss.transform_frame
    _mask_iou_u64_fn = _ss.mask_iou_u64
    _int8_cos_fn = _ss.int8_cos
    # Flow V5 additive eye-magnet focal/edge constants
    F_EYE_X = getattr(_ss, "F_EYE_X", 0)
    F_EYE_Y = getattr(_ss, "F_EYE_Y", 1)
    F_EYE_R = getattr(_ss, "F_EYE_R", 2)
    F_EYE_CIRC = getattr(_ss, "F_EYE_CIRC", 3)
    F_EYE_ELONG = getattr(_ss, "F_EYE_ELONG", 4)
    F_EYE_ANGLE = getattr(_ss, "F_EYE_ANGLE", 5)
    F_EYE_DX = getattr(_ss, "F_EYE_DX", 6)
    F_EYE_DY = getattr(_ss, "F_EYE_DY", 7)
    F_EYE_L = getattr(_ss, "F_EYE_L", 8)
    F_EYE_A = getattr(_ss, "F_EYE_A", 9)
    F_EYE_B = getattr(_ss, "F_EYE_B", 10)
    F_EYE_CONTRAST = getattr(_ss, "F_EYE_CONTRAST", 11)
    F_EYE_COMPACT = getattr(_ss, "F_EYE_COMPACT", 12)
    F_BG_DARK = getattr(_ss, "F_BG_DARK", 13)
    F_SHAPE_CLASS = getattr(_ss, "F_SHAPE_CLASS", 14)
    F_FOCAL_FLAGS = getattr(_ss, "F_FOCAL_FLAGS", 15)
    F_EYE_MASK = getattr(_ss, "F_EYE_MASK", 16)
    SHAPE_DIFFUSE_CLUTTER = getattr(_ss, "SHAPE_DIFFUSE_CLUTTER", 0)
    SHAPE_ORB_CIRCLE = getattr(_ss, "SHAPE_ORB_CIRCLE", 1)
    SHAPE_SLASH_BLADE = getattr(_ss, "SHAPE_SLASH_BLADE", 2)
    SHAPE_FIGURE_POSE = getattr(_ss, "SHAPE_FIGURE_POSE", 3)
    FOCAL_IS_SMEAR = getattr(_ss, "FOCAL_IS_SMEAR", 1 << 0)
    FOCAL_HIGH_POPOUT = getattr(_ss, "FOCAL_HIGH_POPOUT", 1 << 1)
    FOCAL_CENTERED = getattr(_ss, "FOCAL_CENTERED", 1 << 2)
    _transform_focal_fn = getattr(_ss, "transform_focal", None)
    _transform_edge_fn = getattr(_ss, "transform_edge_grid", None)
    _edge_sim_fn = getattr(_ss, "edge_grid_similarity", None)
except (ImportError, AttributeError):
    SAMPLE_FPS = 8.0
    DT = 0.125
    F_BG_DX, F_BG_DY, F_BG_ZOOM, F_BG_ROT = 0, 1, 2, 3
    F_FG_DX, F_FG_DY, F_FG_SPEED, F_FG_CX, F_FG_CY, F_FG_SCALE = 4, 5, 6, 7, 8, 9
    F_DOM_ANGLE, F_LINE_ANISO = 10, 11
    F_LUMA, F_LAB_A, F_LAB_B, F_SYMMETRY = 12, 13, 14, 15
    F_SAKUGA, F_IMPACT, F_CADENCE, F_FLAGS = 16, 17, 18, 19
    F_FG_MASK = 20
    FLAG_IS_FLASH = 1 << 0
    FLAG_IS_HOLD = 1 << 1
    FLAG_IS_EMPTY_BG = 1 << 2
    FLAG_HAS_FACE_EYE = 1 << 3
    FLAG_CAN_VFLIP = 1 << 4
    _transform_frame_fn = None
    _mask_iou_u64_fn = None
    _int8_cos_fn = None


_COMPASS = ("E", "SE", "S", "SW", "W", "NW", "N", "NE")
_COMPASS_NEIGHBORS = {
    "E": ("E", "NE", "SE", "orbit_E", "orbit_NE", "orbit_SE"),
    "SE": ("SE", "E", "S", "orbit_SE", "orbit_E", "orbit_S"),
    "S": ("S", "SE", "SW", "orbit_S", "orbit_SE", "orbit_SW"),
    "SW": ("SW", "S", "W", "orbit_SW", "orbit_S", "orbit_W"),
    "W": ("W", "SW", "NW", "orbit_W", "orbit_SW", "orbit_NW"),
    "NW": ("NW", "W", "N", "orbit_NW", "orbit_W", "orbit_N"),
    "N": ("N", "NW", "NE", "orbit_N", "orbit_NW", "orbit_NE"),
    "NE": ("NE", "N", "E", "orbit_NE", "orbit_N", "orbit_E"),
    "orbit_E": ("orbit_E", "orbit_NE", "orbit_SE", "E", "roll_cw", "roll_ccw"),
    "orbit_SE": ("orbit_SE", "orbit_E", "orbit_S", "SE", "roll_cw", "roll_ccw"),
    "orbit_S": ("orbit_S", "orbit_SE", "orbit_SW", "S", "roll_cw", "roll_ccw"),
    "orbit_SW": ("orbit_SW", "orbit_S", "orbit_W", "SW", "roll_cw", "roll_ccw"),
    "orbit_W": ("orbit_W", "orbit_SW", "orbit_NW", "W", "roll_cw", "roll_ccw"),
    "orbit_NW": ("orbit_NW", "orbit_W", "orbit_N", "NW", "roll_cw", "roll_ccw"),
    "orbit_N": ("orbit_N", "orbit_NW", "orbit_NE", "N", "roll_cw", "roll_ccw"),
    "orbit_NE": ("orbit_NE", "orbit_N", "orbit_E", "NE", "roll_cw", "roll_ccw"),
    "roll_cw": ("roll_cw", "orbit_E", "orbit_W", "push_in", "pull_out"),
    "roll_ccw": ("roll_ccw", "orbit_E", "orbit_W", "push_in", "pull_out"),
    "push_in": ("push_in", "roll_cw", "roll_ccw"),
    "pull_out": ("pull_out", "roll_cw", "roll_ccw"),
    "structural_hold": ("structural_hold", "push_in", "pull_out"),
}
_FLIP_PENALTY = {
    "identity": 0.0,
    "hflip": 1.5,
    "vflip": 5.5,
    "rot180": 5.5,
}
_ACTING_ONLY_TAGS = frozenset({"romance_intimate", "dramatic_acting"})
_KINETIC_TAGS = frozenset({"sword_slash", "energy_beam", "aerial_leap", "running_sprint", "impact", "sakuga_showcase"})
_KINETIC_REGIMES = frozenset({"RISER_ACCEL", "DROP_FLURRY", "HERO_RIDEOUT"})
_CALM_REGIMES = frozenset({"SETUP_TENSION", "BREATH_GATE", "MOTIF_CALLBACK"})
_FPS = 24


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _hflip_mask_u64(m: int) -> int:
    out = 0
    for r in range(8):
        row = (m >> (r * 8)) & 0xFF
        rev = 0
        for c in range(8):
            if (row >> c) & 1:
                rev |= 1 << (7 - c)
        out |= rev << (r * 8)
    return out


def _vflip_mask_u64(m: int) -> int:
    out = 0
    for r in range(8):
        row = (m >> (r * 8)) & 0xFF
        out |= row << ((7 - r) * 8)
    return out


def _transform_frame(frame: tuple, flip: str) -> tuple:
    if flip == "identity":
        return frame
    if _transform_frame_fn is not None:
        return _transform_frame_fn(frame, flip)
    f = list(frame)
    if flip in ("hflip", "rot180"):
        f[F_BG_DX] = -f[F_BG_DX]
        f[F_FG_DX] = -f[F_FG_DX]
        f[F_FG_CX] = 1.0 - f[F_FG_CX]
        f[F_DOM_ANGLE] = math.pi - f[F_DOM_ANGLE]
        f[F_BG_ROT] = -f[F_BG_ROT]
        f[F_FG_MASK] = _hflip_mask_u64(int(f[F_FG_MASK]))
    if flip in ("vflip", "rot180"):
        f[F_BG_DY] = -f[F_BG_DY]
        f[F_FG_DY] = -f[F_FG_DY]
        f[F_FG_CY] = 1.0 - f[F_FG_CY]
        f[F_DOM_ANGLE] = -f[F_DOM_ANGLE]
        f[F_BG_ROT] = -f[F_BG_ROT]
        f[F_FG_MASK] = _vflip_mask_u64(int(f[F_FG_MASK]))
    return tuple(f)


def _mask_iou(m1: int, m2: int) -> float:
    if _mask_iou_u64_fn is not None:
        return float(_mask_iou_u64_fn(m1, m2))
    inter = (m1 & m2).bit_count()
    union = (m1 | m2).bit_count()
    return (inter / union) if union > 0 else 0.0


def _int8_cos(b1, b2) -> float:
    if not b1 or not b2:
        return 0.0
    if _int8_cos_fn is not None and isinstance(b1, (bytes, bytearray)) and isinstance(b2, (bytes, bytearray)):
        return float(_int8_cos_fn(b1, b2))
    if len(b1) != len(b2):
        return 0.0
    dot = 0
    n1 = 0
    n2 = 0
    for x, y in zip(b1, b2):
        xi = x - 256 if (isinstance(b1, (bytes, bytearray)) and x >= 128) else x
        yi = y - 256 if (isinstance(b2, (bytes, bytearray)) and y >= 128) else y
        dot += xi * yi
        n1 += xi * xi
        n2 += yi * yi
    if n1 == 0 or n2 == 0:
        return 0.0
    return dot / math.sqrt(n1 * n2)


def screen_fg_vec(frame: tuple, prev_frame: tuple | None = None, next_frame: tuple | None = None) -> tuple[float, float, float]:
    """True screen-space foreground velocity ``(svx, svy, speed)``.

    ``shot_indexer`` stores ``bg_dx`` as screen-space background flow and ``fg_dx`` as
    residual foreground flow relative to background; adding them recovers the actual
    viewer-frame trajectory of characters and projectiles.
    """
    svx = float(frame[F_BG_DX]) + float(frame[F_FG_DX])
    svy = float(frame[F_BG_DY]) + float(frame[F_FG_DY])
    if prev_frame is not None and next_frame is not None and float(frame[F_FG_SCALE]) >= 0.015:
        cdx = (float(next_frame[F_FG_CX]) - float(prev_frame[F_FG_CX])) / (2.0 * DT)
        cdy = (float(next_frame[F_FG_CY]) - float(prev_frame[F_FG_CY])) / (2.0 * DT)
        if math.hypot(cdx, cdy) <= 4.0:
            svx = 0.5 * svx + 0.5 * cdx
            svy = 0.5 * svy + 0.5 * cdy
    return svx, svy, math.hypot(svx, svy)


def camera_vec(frame: tuple) -> tuple[float, float, float, float, float]:
    """Return ``(bg_dx, bg_dy, bg_pan, bg_zoom, bg_rot)``."""
    bx = float(frame[F_BG_DX])
    by = float(frame[F_BG_DY])
    return bx, by, math.hypot(bx, by), float(frame[F_BG_ZOOM]), float(frame[F_BG_ROT])


def kinetic_energy_of_frame(frame: tuple) -> float:
    """Scalar physical motion energy combining foreground residual, pan, zoom, and roll."""
    fg_s = float(frame[F_FG_SPEED])
    _bx, _by, bg_pan, bg_zoom, bg_rot = camera_vec(frame)
    return max(fg_s, 0.80 * bg_pan, 0.55 * abs(bg_zoom), 0.65 * abs(bg_rot))


def is_camera_orbit_window(shot_lib, f0: int, f1: int, g_idx: int, flip: str = "identity") -> bool:
    """True when window around ``g_idx`` exhibits sustained camera orbit pan/roll or whip smear."""
    i0 = max(f0, g_idx - 1)
    i1 = min(f1, g_idx + 3)
    if i1 <= i0:
        return False
    bxs, bys, pans, rots, scales, cxs, anisos = [], [], [], [], [], [], []
    for k in range(i0, i1):
        fr = _transform_frame(_frame_at(shot_lib, k), flip)
        bx, by, pan, _z, rot = camera_vec(fr)
        bxs.append(bx)
        bys.append(by)
        pans.append(pan)
        rots.append(abs(rot))
        scales.append(float(fr[F_FG_SCALE]))
        cxs.append(float(fr[F_FG_CX]))
        anisos.append(float(fr[F_LINE_ANISO]))
    n = float(len(pans))
    mean_pan = sum(pans) / n
    mean_rot = sum(rots) / n
    sum_pan = sum(pans)
    dir_cons = (math.hypot(sum(bxs), sum(bys)) / sum_pan) if sum_pan > 1e-4 else 0.0
    mean_scale = sum(scales) / n
    mean_cx = sum(cxs) / n
    mean_aniso = sum(anisos) / n
    anchored_subject = (0.018 <= mean_scale <= 0.68) and (abs(mean_cx - 0.5) <= 0.30)
    whip_smear = (mean_pan >= 0.85) and (mean_aniso >= 0.45)
    sustained_pan = (mean_pan >= 0.42) and (dir_cons >= 0.75)
    sustained_rot = mean_rot >= 0.28
    return bool((sustained_pan or sustained_rot) and (anchored_subject or whip_smear))


def _compass_dir(vx: float, vy: float) -> str:
    ang = math.atan2(vy, vx)
    return _COMPASS[int(round(ang / (math.pi / 4.0))) % 8]


def _active_vec(frame: tuple) -> tuple[float, float, float]:
    """Return consistent screen-space active vector ``(vx, vy, speed)``."""
    svx, svy, sv_spd = screen_fg_vec(frame)
    bx, by, bg_pan, _bz, _br = camera_vec(frame)
    fg_spd = float(frame[F_FG_SPEED])
    if fg_spd >= 0.16 or sv_spd >= max(0.18, 0.85 * bg_pan):
        return svx, svy, sv_spd
    return bx, by, bg_pan


def _buckets_for_frame(frame: tuple, is_orbit: bool = False) -> list[str]:
    """Multi-bucket calibrated spatial/kinetic recall avoiding zoom/hold bucket collapse."""
    svx, svy, sv_spd = screen_fg_vec(frame)
    fg_spd = float(frame[F_FG_SPEED])
    bx, by, bg_pan, bg_zoom, bg_rot = camera_vec(frame)
    out: list[str] = []
    if sv_spd >= 0.14 or fg_spd >= 0.12:
        out.append(_compass_dir(svx if sv_spd >= 0.08 else float(frame[F_FG_DX]), svy if sv_spd >= 0.08 else float(frame[F_FG_DY])))
    if bg_pan >= 0.35 or is_orbit:
        d = _compass_dir(bx, by) if bg_pan >= 0.08 else None
        if d is not None:
            out.append(f"orbit_{d}")
    if abs(bg_rot) >= 0.28:
        out.append("roll_cw" if bg_rot >= 0.0 else "roll_ccw")
    if bg_zoom >= 0.55:
        out.append("push_in")
    elif bg_zoom <= -0.55:
        out.append("pull_out")
    if not out and fg_spd < 0.10 and bg_pan < 0.18 and abs(bg_zoom) < 0.35:
        out.append("structural_hold")
    if not out:
        out.append(_compass_dir(svx if sv_spd >= bg_pan else bx, svy if sv_spd >= bg_pan else by))
    # Deduplicate preserving order, max 3 buckets
    dedup = []
    for k in out:
        if k not in dedup:
            dedup.append(k)
        if len(dedup) >= 3:
            break
    return dedup


def _bucket_for_frame(frame: tuple) -> str:
    return _buckets_for_frame(frame)[0]


def _corridor_distance(cx_a: float, cy_a: float, ux: float, uy: float, cx_b: float, cy_b: float) -> float:
    """Closest distance from ``(cx_b, cy_b)`` to Shot A's motion ray ``t in [-0.35, +0.20]``."""
    dx = cx_b - cx_a
    dy = cy_b - cy_a
    t_proj = _clamp(dx * ux + dy * uy, -0.35, 0.20)
    return math.hypot(dx - t_proj * ux, dy - t_proj * uy)


def _vec_angle_diff_deg(ax: float, ay: float, bx: float, by: float) -> float:
    ma = math.hypot(ax, ay)
    mb = math.hypot(bx, by)
    if ma < 1e-4 or mb < 1e-4:
        return 0.0
    c = _clamp((ax * bx + ay * by) / (ma * mb), -1.0, 1.0)
    return math.degrees(math.acos(c))


def _shot_parent(shot: dict) -> str:
    return str(shot.get("parent_name") or shot.get("parent") or shot.get("parent_path") or "")


def _shot_bounds(shot: dict, shot_lib) -> tuple[int, int]:
    if "frame_offset" in shot and "frame_count" in shot:
        f0 = int(shot.get("frame_offset") or 0)
        f1 = f0 + int(shot.get("frame_count") or 0)
    else:
        f0 = int(shot.get("frame_start") or 0)
        f1 = int(shot.get("frame_end") or f0)
    max_f = len(getattr(shot_lib, "frames", ()) or ())
    if max_f > 0:
        f1 = min(f1, max_f)
    return f0, f1


def _frame_at(shot_lib, idx: int) -> tuple:
    fn = getattr(shot_lib, "frame_at", None)
    if fn is not None:
        return fn(idx)
    return shot_lib.frames[idx]


def _emb_at(shot_lib, idx: int):
    fn = getattr(shot_lib, "emb_at", None)
    if fn is not None:
        return fn(idx)
    embs = getattr(shot_lib, "embs", None)
    if embs is not None and 0 <= idx < len(embs):
        return embs[idx]
    return None


def _focal_at(shot_lib, idx: int) -> tuple | None:
    fn = getattr(shot_lib, "focal_at", None)
    if fn is not None:
        return fn(idx)
    return None


def _edge_at(shot_lib, idx: int) -> bytes | None:
    fn = getattr(shot_lib, "edge_at", None)
    if fn is not None:
        return fn(idx)
    return None


def _transform_focal(ft: tuple | None, flip: str) -> tuple | None:
    if ft is None or flip == "identity":
        return ft
    if _transform_focal_fn is not None:
        return _transform_focal_fn(ft, flip)
    return ft


def _transform_edge(eg: bytes | None, flip: str) -> bytes | None:
    if eg is None or flip == "identity":
        return eg
    if _transform_edge_fn is not None:
        return _transform_edge_fn(eg, flip)
    return eg


def _edge_sim(e1: bytes | None, e2: bytes | None) -> float:
    if e1 is None or e2 is None or _edge_sim_fn is None:
        return 0.0
    return float(_edge_sim_fn(e1, e2))


def score_focal_transition(
    focal_a: tuple,
    focal_b: tuple,
    edge_a: bytes | None,
    edge_b: bytes | None,
    fa: tuple,
    fb: tuple,
    *,
    orbit_a: bool = False,
    orbit_b: bool = False,
    orbit_chain_len: int = 0,
    regime: str = "DROP_FLURRY",
    is_kinetic: bool = True,
    palette_change: bool = False,
    sv_a: tuple[float, float, float] | None = None,
    sv_b: tuple[float, float, float] | None = None,
) -> tuple[str, float, float, dict]:
    """Flow V5 Eye-Magnet continuity scorer across 5 human-editing match modes."""
    ex_a, ey_a, er_a = float(focal_a[F_EYE_X]), float(focal_a[F_EYE_Y]), max(0.015, float(focal_a[F_EYE_R]))
    ex_b, ey_b, er_b = float(focal_b[F_EYE_X]), float(focal_b[F_EYE_Y]), max(0.015, float(focal_b[F_EYE_R]))
    circ_a, circ_b = float(focal_a[F_EYE_CIRC]), float(focal_b[F_EYE_CIRC])
    ang_a, ang_b = float(focal_a[F_EYE_ANGLE]), float(focal_b[F_EYE_ANGLE])
    edx_a, edy_a = float(focal_a[F_EYE_DX]), float(focal_a[F_EYE_DY])
    edx_b, edy_b = float(focal_b[F_EYE_DX]), float(focal_b[F_EYE_DY])
    cmp_a, cmp_b = int(focal_a[F_EYE_COMPACT]), int(focal_b[F_EYE_COMPACT])
    ctr_a, ctr_b = int(focal_a[F_EYE_CONTRAST]), int(focal_b[F_EYE_CONTRAST])
    bgd_a, bgd_b = int(focal_a[F_BG_DARK]), int(focal_b[F_BG_DARK])
    shp_a, shp_b = int(focal_a[F_SHAPE_CLASS]), int(focal_b[F_SHAPE_CLASS])
    ffl_a, ffl_b = int(focal_a[F_FOCAL_FLAGS]), int(focal_b[F_FOCAL_FLAGS])
    smear_a = bool(ffl_a & FOCAL_IS_SMEAR)
    smear_b = bool(ffl_b & FOCAL_IS_SMEAR)

    eye_dist = math.hypot(ex_a - ex_b, ey_a - ey_b)
    eye_iou = _mask_iou(int(focal_a[F_EYE_MASK]), int(focal_b[F_EYE_MASK]))
    fg_iou = _mask_iou(int(fa[F_FG_MASK]), int(fb[F_FG_MASK]))
    edge_sim = _edge_sim(edge_a, edge_b)
    rad_ratio = max(er_a, er_b) / min(er_a, er_b)
    d_l = float(focal_a[F_EYE_L]) - float(focal_b[F_EYE_L])
    d_a = float(focal_a[F_EYE_A]) - float(focal_b[F_EYE_A])
    d_b = float(focal_a[F_EYE_B]) - float(focal_b[F_EYE_B])
    lab_d = math.sqrt(0.45 * d_l * d_l + 1.35 * d_a * d_a + 1.35 * d_b * d_b)
    s_focal_col = math.exp(-lab_d / 55.0)
    ax_diff = abs(ang_a - ang_b)
    ax_diff = min(ax_diff, math.pi - ax_diff)
    s_axis = 0.5 * (1.0 + math.cos(2.0 * ax_diff))

    # Hard Anti-BS Clutter Guard (kills golden wheel -> golden leaves!)
    clutter_pen = 0.0
    if shp_a == SHAPE_ORB_CIRCLE and shp_b == SHAPE_DIFFUSE_CLUTTER and not smear_b:
        clutter_pen = 38.0
    elif shp_b == SHAPE_ORB_CIRCLE and shp_a == SHAPE_DIFFUSE_CLUTTER and not smear_a:
        clutter_pen = 32.0
    elif cmp_a >= 115 and shp_b == SHAPE_DIFFUSE_CLUTTER and cmp_b < 90 and not smear_b:
        clutter_pen = 24.0
    elif cmp_b >= 115 and shp_a == SHAPE_DIFFUSE_CLUTTER and cmp_a < 90 and not smear_a:
        clutter_pen = 24.0

    # Mode 1: focal_object_morph (Yellow Orb -> Saturn Orb, Red Hat -> Red Orb!)
    m1_score = 0.0
    if cmp_a >= 95 and cmp_b >= 95 and (eye_dist <= 0.30 or eye_iou >= 0.14) and rad_ratio <= 2.8:
        same_orb = (shp_a == SHAPE_ORB_CIRCLE and shp_b == SHAPE_ORB_CIRCLE)
        round_morph = (
            circ_a >= 0.55 and circ_b >= 0.55 and abs(circ_a - circ_b) <= 0.24
            and shp_a != SHAPE_SLASH_BLADE and shp_b != SHAPE_SLASH_BLADE
        )
        if same_orb or round_morph:
            s_pos = max(0.0, 1.0 - eye_dist / 0.36)
            s_rad = math.exp(-abs(math.log(max(0.25, min(4.0, rad_ratio)))) * 0.9)
            s_shape = 1.0 if same_orb else max(0.35, 1.0 - abs(circ_a - circ_b) / 0.35)
            pop_bonus = 0.0
            if ctr_a >= 75 and ctr_b >= 75 and bgd_a >= 125 and bgd_b >= 125 and s_focal_col >= 0.42:
                pop_bonus = 8.0
            m1_score = 100.0 * (
                0.30 * s_pos + 0.18 * max(eye_iou, s_pos * 0.65) + 0.16 * s_rad
                + 0.18 * s_shape + 0.18 * s_focal_col
            ) + pop_bonus

    # Mode 2: pose_silhouette_match (Maka Scythe -> Lightning Ninja Sword!)
    m2_score = 0.0
    valid_pose_a = cmp_a >= 90 and shp_a in (SHAPE_FIGURE_POSE, SHAPE_SLASH_BLADE, SHAPE_ORB_CIRCLE)
    valid_pose_b = cmp_b >= 90 and shp_b in (SHAPE_FIGURE_POSE, SHAPE_SLASH_BLADE, SHAPE_ORB_CIRCLE)
    spatial_ov = max(fg_iou, eye_iou)
    if valid_pose_a and valid_pose_b and spatial_ov >= 0.16 and edge_sim >= 0.35 and eye_dist <= 0.36 and rad_ratio <= 2.6:
        s_pos = max(0.0, 1.0 - eye_dist / 0.42)
        s_rad = math.exp(-abs(math.log(max(0.25, min(4.0, rad_ratio)))) * 0.85)
        m2_score = 100.0 * (
            0.36 * edge_sim + 0.30 * spatial_ov + 0.18 * s_pos + 0.16 * s_rad
        )

    # Mode 3: trajectory_follow_through (Orb Impact -> Red Smear -> Blood Knife!)
    svax, svay, sv_spd_a = sv_a if sv_a is not None else screen_fg_vec(fa)
    svbx, svby, sv_spd_b = sv_b if sv_b is not None else screen_fg_vec(fb)
    espd_a = math.hypot(edx_a, edy_a)
    espd_b = math.hypot(edx_b, edy_b)
    vax, vay, vspd_a = (edx_a, edy_a, espd_a) if espd_a >= 0.12 else (svax, svay, sv_spd_a)
    vbx, vby, vspd_b = (edx_b, edy_b, espd_b) if espd_b >= 0.12 else (svbx, svby, sv_spd_b)
    traj_ang = _vec_angle_diff_deg(vax, vay, vbx, vby) if (vspd_a >= 0.10 and vspd_b >= 0.10) else 90.0
    m3_score = 0.0
    if (vspd_a >= 0.12 or smear_a) and (vspd_b >= 0.12 or smear_b):
        if smear_a or smear_b:
            s_dir = max(s_axis, _clamp(0.5 * (1.0 + math.cos(math.radians(traj_ang))), 0.0, 1.0))
            if s_dir >= 0.68 and (s_focal_col >= 0.35 or edge_sim >= 0.35):
                m3_score = 100.0 * (0.38 * s_dir + 0.28 * s_focal_col + 0.22 * max(edge_sim, 0.35) + 0.12 * s_axis)
        elif traj_ang <= 38.0:
            ux, uy = vax / max(vspd_a, 1e-4), vay / max(vspd_a, 1e-4)
            cdist = _corridor_distance(ex_a, ey_a, ux, uy, ex_b, ey_b)
            s_corr = max(0.0, 1.0 - cdist / 0.48)
            s_vel = _clamp(0.5 * (1.0 + math.cos(math.radians(traj_ang))), 0.0, 1.0)
            m3_score = 100.0 * (0.36 * s_vel + 0.24 * s_corr + 0.20 * s_focal_col + 0.20 * max(s_axis, edge_sim))

    # Mode 4: camera_orbit_smear
    bax, bay, bg_pan_a, _bza, bg_ra = camera_vec(fa)
    bbx, bby, bg_pan_b, _bzb, bg_rb = camera_vec(fb)
    m4_score = 0.0
    m4_ang = 180.0
    is_orb_a = orbit_a or bg_pan_a >= 0.42 or abs(bg_ra) >= 0.28
    is_orb_b = orbit_b or bg_pan_b >= 0.42 or abs(bg_rb) >= 0.28
    if is_orb_a and is_orb_b:
        pan_ok = bg_pan_a >= 0.25 and bg_pan_b >= 0.25
        rot_ok = abs(bg_ra) >= 0.22 and abs(bg_rb) >= 0.22 and (bg_ra * bg_rb > 0)
        if pan_ok or rot_ok:
            m4_ang = _vec_angle_diff_deg(bax, bay, bbx, bby) if pan_ok else 0.0
            if m4_ang <= 34.0:
                s_dir = _clamp(0.5 * (1.0 + math.cos(math.radians(m4_ang))), 0.0, 1.0)
                s_rot = 0.0
                if rot_ok:
                    rr = max(abs(bg_ra), 0.1) / max(abs(bg_rb), 0.1)
                    s_rot = math.exp(-abs(math.log(max(0.1, min(10.0, rr)))) * 0.9)
                chain_b = 4.0 if (0 <= orbit_chain_len < 3) else 0.0
                m4_score = 100.0 * (0.48 * max(s_dir, s_rot) + 0.24 * max(eye_iou, fg_iou, 0.2) + 0.16 * s_focal_col + 0.12 * edge_sim) + chain_b
                if (shp_a == SHAPE_DIFFUSE_CLUTTER and not smear_a) or (shp_b == SHAPE_DIFFUSE_CLUTTER and not smear_b):
                    m4_score -= 18.0

    # Mode 5: centered_radial_dissolve
    m5_score = 0.0
    ca_dist = math.hypot(ex_a - 0.5, ey_a - 0.5)
    cb_dist = math.hypot(ex_b - 0.5, ey_b - 0.5)
    if cmp_a >= 105 and cmp_b >= 105 and ca_dist <= 0.18 and cb_dist <= 0.18:
        bg_za, bg_zb = float(fa[F_BG_ZOOM]), float(fb[F_BG_ZOOM])
        if bg_za * bg_zb >= -0.05:
            s_cent = max(0.0, 1.0 - (ca_dist + cb_dist) / 0.36)
            s_sym = 0.5 * (float(fa[F_SYMMETRY]) + float(fb[F_SYMMETRY])) / 255.0
            m5_score = 100.0 * (0.38 * s_cent + 0.26 * max(s_sym, s_axis) + 0.20 * min(circ_a, circ_b) + 0.16 * s_focal_col)
            if is_kinetic and (vspd_a >= 0.45 or bg_pan_a >= 0.55):
                m5_score *= 0.85

    cands = [
        ("focal_object_morph", m1_score, 0.0),
        ("pose_silhouette_match", m2_score, math.degrees(ax_diff)),
        ("trajectory_follow_through", m3_score, traj_ang),
        ("camera_orbit_smear", m4_score, m4_ang),
        ("centered_radial_dissolve", m5_score, 0.0),
    ]
    best_mode, best_core, best_ang = max(cands, key=lambda r: r[1])

    if best_core < 1.0:
        if not is_kinetic:
            best_core = 100.0 * (0.28 * s_focal_col + 0.24 * max(fg_iou, eye_iou) + 0.22 * edge_sim)
            best_mode = "calm_dissolve"
        else:
            best_core = 100.0 * (0.22 * max(fg_iou, eye_iou) + 0.20 * edge_sim + 0.16 * s_focal_col)
            best_mode = "weak_flow"
        best_ang = traj_ang

    world_pen = 0.0
    if regime == "DROP_FLURRY" and palette_change and (best_mode not in ("focal_object_morph", "pose_silhouette_match") or best_core < 78.0):
        world_pen = 6.0

    best_core = max(0.0, best_core - clutter_pen - world_pen)
    extra = {
        "eye_dist": round(eye_dist, 3),
        "eye_iou": round(eye_iou, 3),
        "edge_sim": round(edge_sim, 3),
        "focal_lab_d": round(lab_d, 1),
        "shape_a": shp_a,
        "shape_b": shp_b,
        "clutter_pen": clutter_pen,
        "smear_cut": smear_a or smear_b,
    }
    return best_mode, best_core, best_ang, extra


def _is_white_paper_genga(shot: dict | None, fr: tuple | None = None) -> bool:
    """Filter raw uncolored white-paper pencil genga from normal/hero shots."""
    if shot:
        col = shot.get("color") or {}
        if float(col.get("mean_L", 0.0)) > 78.0 and float(col.get("chroma", 99.0)) < 14.0:
            return True
    if fr is not None:
        luma_pct = float(fr[F_LUMA]) / 2.55
        da = float(fr[F_LAB_A]) - 128.0
        db = float(fr[F_LAB_B]) - 128.0
        if luma_pct > 78.0 and math.hypot(da, db) < 14.0:
            return True
    return False


_WORLD_ADJACENT = {
    0: {0, 1, 3, 4},  # dark_mono <-> slate_cool, cold_blue, neon_night
    1: {1, 0, 3, 2},  # slate_cool <-> dark_mono, cold_blue, fire_warm
    2: {2, 1, 4, 5},  # fire_warm <-> slate_cool, neon_night, psychedelic
    3: {3, 0, 1, 4},  # cold_blue <-> dark_mono, slate_cool, neon_night
    4: {4, 0, 2, 3, 5},  # neon_night <-> most dark/vivid worlds
    5: {5, 2, 4},     # psychedelic <-> fire_warm, neon_night
}


def _build_bucket_index(shot_lib, shot_indices: list[int], stride: int = 4) -> tuple[dict[str, list[tuple]], list[tuple]]:
    buckets: dict[str, list[tuple]] = {}
    all_entries: list[tuple] = []
    for s_idx in shot_indices:
        shot = shot_lib.shots[s_idx]
        if _is_white_paper_genga(shot):
            continue
        f0, f1 = _shot_bounds(shot, shot_lib)
        if f1 - f0 < 2:
            continue
        has_text = bool(shot.get("has_text"))
        parent = _shot_parent(shot)
        is_act_only = _is_acting_only(shot)
        tags = frozenset(str(t) for t in (shot.get("action_tags") or ()))
        # Horizontal mirroring preserves gravity; hard-ban vflip/rot180 so characters/trees never flip upside-down.
        cand_flips = ("identity",) if has_text else ("identity", "hflip")
        # Scan every stride frames for fast coarse recall; pre-transform tuples once!
        for g_idx in range(f0, f1, max(1, stride)):
            fr = _frame_at(shot_lib, g_idx)
            flags = int(fr[F_FLAGS])
            if flags & FLAG_IS_EMPTY_BG:
                continue
            if _is_white_paper_genga(None, fr):
                continue
            orb_id = is_camera_orbit_window(shot_lib, f0, f1, g_idx, "identity")
            for fl in cand_flips:
                ft = _transform_frame(fr, fl)
                orb_fl = orb_id if fl == "identity" else is_camera_orbit_window(shot_lib, f0, f1, g_idx, fl)
                bkeys = _buckets_for_frame(ft, is_orbit=orb_fl)
                # (s_idx, g_idx, fl, ft, f1, parent, is_act_only, tags, is_orbit)
                entry = (s_idx, g_idx, fl, ft, f1, parent, is_act_only, tags, orb_fl)
                for bk in bkeys:
                    buckets.setdefault(bk, []).append(entry)
                if fl == "identity":
                    all_entries.append(entry)
    return buckets, all_entries


def _is_acting_only(shot: dict) -> bool:
    tags = {str(t) for t in (shot.get("action_tags") or ())}
    return bool(tags & _ACTING_ONLY_TAGS) and not bool(tags & _KINETIC_TAGS)


def _solve_micro_reframe(
    fa: tuple,
    fb: tuple,
    focal_a: tuple | None = None,
    focal_b: tuple | None = None,
) -> tuple[float, float, float]:
    """Analytical micro-reframe locking B's eye-magnet (or fg centroid) onto A's exit anchor."""
    if (
        focal_a is not None and focal_b is not None
        and int(focal_a[F_EYE_COMPACT]) >= 100 and int(focal_b[F_EYE_COMPACT]) >= 100
    ):
        ex_a, ey_a = float(focal_a[F_EYE_X]), float(focal_a[F_EYE_Y])
        ex_b, ey_b = float(focal_b[F_EYE_X]), float(focal_b[F_EYE_Y])
        ed = math.hypot(ex_a - ex_b, ey_a - ey_b)
        if ed <= 0.30:
            ra = max(0.03, float(focal_a[F_EYE_R]))
            rb = max(0.03, float(focal_b[F_EYE_R]))
            rf_scale = round(_clamp(math.sqrt(ra / rb), 1.0, 1.20), 4)
            if rf_scale <= 1.04 and ed >= 0.04:
                rf_scale = 1.08
            if rf_scale <= 1.001:
                return 1.0, 0.5, 0.5
            margin = (rf_scale - 1.0) / (2.0 * rf_scale)
            safe_margin = math.floor(margin * 10000.0) / 10000.0
            rf_x = round(_clamp(0.5 + (ex_b - ex_a), 0.5 - safe_margin, 0.5 + safe_margin), 4)
            rf_y = round(_clamp(0.5 + (ey_b - ey_a), 0.5 - safe_margin, 0.5 + safe_margin), 4)
            return rf_scale, rf_x, rf_y

    scale_a = max(0.04, float(fa[F_FG_SCALE]))
    scale_b = max(0.04, float(fb[F_FG_SCALE]))
    rf_scale = round(_clamp(math.sqrt(scale_a / scale_b), 1.0, 1.22), 4)
    if rf_scale <= 1.001:
        return 1.0, 0.5, 0.5
    margin = (rf_scale - 1.0) / (2.0 * rf_scale)
    safe_margin = math.floor(margin * 10000.0) / 10000.0
    dx_c = float(fb[F_FG_CX]) - float(fa[F_FG_CX])
    dy_c = float(fb[F_FG_CY]) - float(fa[F_FG_CY])
    rf_x = round(_clamp(0.5 + dx_c, 0.5 - safe_margin, 0.5 + safe_margin), 4)
    rf_y = round(_clamp(0.5 + dy_c, 0.5 - safe_margin, 0.5 + safe_margin), 4)
    return rf_scale, rf_x, rf_y


def _is_empty_or_low_presence(fr: tuple, shot: dict | None = None) -> bool:
    if int(fr[F_FLAGS]) & FLAG_IS_EMPTY_BG:
        return True
    if shot and float(shot.get("empty_scenery_prob") or 0.0) >= 0.12:
        return True
    if (
        float(fr[F_FG_SCALE]) < 0.012
        and float(fr[F_FG_SPEED]) < 0.22
        and int(fr[F_SAKUGA]) < 96
        and int(fr[F_IMPACT]) < 20
    ):
        return True
    return False


def score_transition_frames(
    fa: tuple,
    fb_raw: tuple,
    emb_a=None,
    emb_b=None,
    shot_b: dict | None = None,
    flip_b: str = "identity",
    regime: str = "DROP_FLURRY",
    preferred_tags=None,
    lyric_boost: float = 0.0,
    motif_bonus: float = 0.0,
    cooldown_penalty: float = 0.0,
    allow_low_cadence_fallback: bool = False,
    orbit_a: bool = False,
    orbit_b: bool = False,
    orbit_chain_len: int = 0,
    fa_sv: tuple[float, float, float] | None = None,
    fb_sv_raw: tuple[float, float, float] | None = None,
    allow_static_fallback: bool = False,
    focal_a: tuple | None = None,
    focal_b_raw: tuple | None = None,
    edge_a: bytes | None = None,
    edge_b_raw: bytes | None = None,
    palette_change: bool = False,
) -> dict:
    """Compute Flow V4 momentum score (0..100) across 4 human flow modes with strict hard vetoes.

    Zero color/DINO inflation in kinetic regimes: continuity comes strictly from
    screen-space subject trajectory, camera orbit/smear chains, centered radial
    match cuts, or directional wipes.
    """
    _ = emb_a, emb_b
    fb = _transform_frame(fb_raw, flip_b)
    flags_b = int(fb[F_FLAGS])
    shot_b = shot_b or {}
    is_kinetic = regime in _KINETIC_REGIMES

    # --- Hard Vetoes (STRICTLY 0.0, never coerced!) ---
    if flip_b in ("vflip", "rot180"):
        return {"score": 0.0, "vetoed": True, "veto_reason": "vflip_banned", "angle_diff": 0.0, "frame_b": fb, "best_mode": "none"}
    if flags_b & FLAG_IS_EMPTY_BG:
        return {"score": 0.0, "vetoed": True, "veto_reason": "empty_bg", "angle_diff": 180.0, "frame_b": fb, "best_mode": "none"}
    if _is_white_paper_genga(shot_b, fb):
        return {"score": 0.0, "vetoed": True, "veto_reason": "white_paper_genga", "angle_diff": 0.0, "frame_b": fb, "best_mode": "none"}
    if is_kinetic and _is_empty_or_low_presence(fb, shot_b):
        return {"score": 0.0, "vetoed": True, "veto_reason": "empty_low_presence", "angle_diff": 180.0, "frame_b": fb, "best_mode": "none"}
    if regime == "DROP_FLURRY" and _is_acting_only(shot_b):
        return {"score": 0.0, "vetoed": True, "veto_reason": "acting_in_flurry", "angle_diff": 0.0, "frame_b": fb, "best_mode": "none"}

    cadence = float(fb[F_CADENCE]) / 255.0 if fb[F_CADENCE] > 1 else float(shot_b.get("unique_cadence", fb[F_CADENCE]))
    if regime == "HERO_RIDEOUT" and not allow_low_cadence_fallback and cadence < 0.65:
        return {"score": 0.0, "vetoed": True, "veto_reason": "low_cadence_hero", "angle_diff": 0.0, "frame_b": fb, "best_mode": "none"}
    if regime == "MOTIF_CALLBACK" and not allow_low_cadence_fallback and cadence < 0.35:
        return {"score": 0.0, "vetoed": True, "veto_reason": "low_cadence_callback", "angle_diff": 0.0, "frame_b": fb, "best_mode": "none"}

    ke_b = kinetic_energy_of_frame(fb)
    if is_kinetic and not allow_static_fallback:
        if ke_b < 0.22:
            return {"score": 0.0, "vetoed": True, "veto_reason": "static_in_kinetic", "angle_diff": 0.0, "frame_b": fb, "best_mode": "none"}
        if not allow_low_cadence_fallback and cadence < 0.30:
            return {"score": 0.0, "vetoed": True, "veto_reason": "low_cadence_kinetic", "angle_diff": 0.0, "frame_b": fb, "best_mode": "none"}

    # --- Consistent Screen-Space Coordinate Vectors ---
    if fa_sv is not None:
        svax, svay, sv_spd_a = fa_sv
    else:
        svax, svay, sv_spd_a = screen_fg_vec(fa)
    if fb_sv_raw is not None:
        svbx_r, svby_r, sv_spd_b = fb_sv_raw
        svbx = -svbx_r if flip_b in ("hflip", "rot180") else svbx_r
        svby = -svby_r if flip_b in ("vflip", "rot180") else svby_r
    else:
        svbx, svby, sv_spd_b = screen_fg_vec(fb)

    bax, bay, bg_pan_a, bg_za, bg_ra = camera_vec(fa)
    bbx, bby, bg_pan_b, bg_zb, bg_rb = camera_vec(fb)

    # Opposite-axis hard veto in matching screen-space frame
    ax_act, ay_act, spd_a_act = (svax, svay, sv_spd_a) if sv_spd_a >= 0.18 else (bax, bay, bg_pan_a)
    bx_act, by_act, spd_b_act = (svbx, svby, sv_spd_b) if sv_spd_b >= 0.18 else (bbx, bby, bg_pan_b)
    act_angle_diff = _vec_angle_diff_deg(ax_act, ay_act, bx_act, by_act)
    if spd_a_act >= 0.35 and spd_b_act >= 0.35:
        cos_act = _clamp((ax_act * bx_act + ay_act * by_act) / (spd_a_act * spd_b_act), -1.0, 1.0)
        if cos_act < -0.50:
            return {"score": 0.0, "vetoed": True, "veto_reason": "opposite_axis", "angle_diff": round(act_angle_diff, 2), "frame_b": fb, "best_mode": "none"}

    # Shared structural cues
    iou = _mask_iou(int(fa[F_FG_MASK]), int(fb[F_FG_MASK]))
    aniso_min = _clamp(min(float(fa[F_LINE_ANISO]), float(fb[F_LINE_ANISO])), 0.0, 1.0)
    line_align = 0.5 * (1.0 + math.cos(2.0 * (float(fa[F_DOM_ANGLE]) - float(fb[F_DOM_ANGLE]))))
    s_sakuga = _clamp(float(fb[F_SAKUGA]) / 255.0, 0.0, 1.0)

    # --- Mode 1: subject_trajectory (screen-space velocity + trajectory corridor + pose/line) ---
    m1_score = 0.0
    m1_ang = act_angle_diff
    corridor_d = 1.0
    if sv_spd_a >= 0.18 and sv_spd_b >= 0.18:
        cos_sv = _clamp((svax * svbx + svay * svby) / (sv_spd_a * sv_spd_b), -1.0, 1.0)
        m1_ang = math.degrees(math.acos(cos_sv))
        s_vel = _clamp(0.5 * (cos_sv + 1.0), 0.0, 1.0)
        if m1_ang <= 38.0:
            s_vel = min(1.0, s_vel + 0.08)
        ux, uy = svax / sv_spd_a, svay / sv_spd_a
        corridor_d = _corridor_distance(float(fa[F_FG_CX]), float(fa[F_FG_CY]), ux, uy, float(fb[F_FG_CX]), float(fb[F_FG_CY]))
        s_corr = max(0.0, 1.0 - corridor_d / 0.50)
        ratio = max(sv_spd_a, 0.08) / max(sv_spd_b, 0.08)
        s_spd_m1 = math.exp(-abs(math.log(max(0.1, min(10.0, ratio)))) * 1.1)
        s_pose = 0.45 * iou + 0.30 * line_align + 0.25 * s_corr
        m1_score = 100.0 * (0.40 * s_vel + 0.24 * s_corr + 0.14 * s_spd_m1 + 0.14 * s_pose + 0.08 * s_sakuga)

    # --- Mode 2: camera_orbit (fast sweep/smear or sustained camera orbit/roll chains) ---
    m2_score = 0.0
    m2_ang = 180.0
    is_orb_a = orbit_a or bg_pan_a >= 0.42 or abs(bg_ra) >= 0.28
    is_orb_b = orbit_b or bg_pan_b >= 0.42 or abs(bg_rb) >= 0.28
    if is_orb_a and is_orb_b:
        pan_ok = bg_pan_a >= 0.25 and bg_pan_b >= 0.25
        rot_ok = abs(bg_ra) >= 0.22 and abs(bg_rb) >= 0.22 and (bg_ra * bg_rb > 0)
        if pan_ok or rot_ok:
            s_orb_dir = 0.0
            if pan_ok:
                m2_ang = _vec_angle_diff_deg(bax, bay, bbx, bby)
                s_orb_dir = _clamp(0.5 * (1.0 + math.cos(math.radians(m2_ang))), 0.0, 1.0)
            s_orb_rot = 0.0
            if rot_ok:
                rot_ratio = max(abs(bg_ra), 0.1) / max(abs(bg_rb), 0.1)
                s_orb_rot = math.exp(-abs(math.log(max(0.1, min(10.0, rot_ratio)))) * 0.9)
                if not pan_ok:
                    m2_ang = 0.0
            pan_ratio = max(bg_pan_a, 0.1) / max(bg_pan_b, 0.1) if pan_ok else 1.0
            s_orb_spd = math.exp(-abs(math.log(max(0.1, min(10.0, pan_ratio)))) * 1.0)
            chain_bonus = 4.0 if (0 <= orbit_chain_len < 3) else 0.0
            m2_score = 100.0 * (0.48 * max(s_orb_dir, s_orb_rot) + 0.22 * s_orb_spd + 0.15 * iou + 0.15 * s_sakuga) + chain_bonus
    elif bg_pan_a >= 0.65 and sv_spd_b >= 0.25:
        # Retinal pixel motion bridge: camera smear A -> moving subject B
        m2_ang = _vec_angle_diff_deg(bax, bay, svbx, svby)
        if m2_ang <= 38.0:
            s_ret = _clamp(0.5 * (1.0 + math.cos(math.radians(m2_ang))), 0.0, 1.0)
            m2_score = 100.0 * (0.50 * s_ret + 0.20 * (1.0 - min(1.0, abs(bg_pan_a - sv_spd_b) / 1.5)) + 0.15 * iou + 0.15 * s_sakuga)

    # --- Mode 3: centered_radial (centered rocket zoom-out -> centered sword dissolve-in) ---
    m3_score = 0.0
    m3_ang = 0.0
    ca_dist = math.hypot(float(fa[F_FG_CX]) - 0.5, float(fa[F_FG_CY]) - 0.5)
    cb_dist = math.hypot(float(fb[F_FG_CX]) - 0.5, float(fb[F_FG_CY]) - 0.5)
    sym_a = float(fa[F_SYMMETRY]) / 255.0
    sym_b = float(fb[F_SYMMETRY]) / 255.0
    dom_deg = math.degrees(math.acos(_clamp(2.0 * line_align - 1.0, -1.0, 1.0))) * 0.5
    if ca_dist <= 0.18 and cb_dist <= 0.18 and float(fb[F_FG_SCALE]) >= 0.05 and (bg_za * bg_zb >= -0.05):
        if (sym_a >= 0.50 and sym_b >= 0.50) or dom_deg <= 22.0:
            s_cent = max(0.0, 1.0 - (ca_dist + cb_dist) / 0.36)
            s_sym = 0.5 * (sym_a + sym_b)
            s_rad = 0.85 if (abs(bg_za) >= 0.08 or abs(bg_zb) >= 0.08) else 0.65
            m3_score = 100.0 * (0.38 * s_cent + 0.26 * max(s_sym, line_align) + 0.20 * s_rad + 0.16 * max(iou, 0.35))
            # Prefer centered_radial on slower / calm / motif cuts rather than peak flurry
            if is_kinetic and (sv_spd_a >= 0.45 or bg_pan_a >= 0.55):
                m3_score *= 0.82

    # --- Mode 4: directional_wipe (cape/cloak wipe or lightning-to-lightning sweep) ---
    m4_score = 0.0
    m4_ang = act_angle_diff
    high_cov = max(float(fa[F_FG_SCALE]), float(fb[F_FG_SCALE])) >= 0.45
    high_imp = max(int(fa[F_IMPACT]), int(fb[F_IMPACT])) >= 110
    if (high_cov or high_imp) and spd_a_act >= 0.15 and spd_b_act >= 0.15:
        m4_ang = _vec_angle_diff_deg(ax_act, ay_act, bx_act, by_act)
        if m4_ang <= 40.0:
            s_wipe_dir = _clamp(0.5 * (1.0 + math.cos(math.radians(m4_ang))), 0.0, 1.0)
            s_aniso = max(aniso_min, 0.35)
            m4_score = 100.0 * (0.48 * s_wipe_dir + 0.22 * s_aniso + 0.16 * (1.0 if high_imp else 0.65) + 0.14 * s_sakuga)

    # Pick strongest genuine physical flow mode (Flow V5 Eye-Magnet when focal sidecars exist!)
    focal_extra: dict = {}
    if focal_a is not None and focal_b_raw is not None:
        focal_b_t = _transform_focal(focal_b_raw, flip_b)
        edge_b_t = _transform_edge(edge_b_raw, flip_b)
        assert focal_b_t is not None
        best_mode, best_core, best_ang, focal_extra = score_focal_transition(
            focal_a, focal_b_t, edge_a, edge_b_t, fa, fb,
            orbit_a=orbit_a, orbit_b=orbit_b, orbit_chain_len=orbit_chain_len,
            regime=regime, is_kinetic=is_kinetic, palette_change=palette_change,
            sv_a=(svax, svay, sv_spd_a), sv_b=(svbx, svby, sv_spd_b),
        )
    else:
        mode_cands = [
            ("subject_trajectory", m1_score, m1_ang),
            ("camera_orbit", m2_score, m2_ang),
            ("centered_radial", m3_score, m3_ang),
            ("directional_wipe", m4_score, m4_ang),
        ]
        best_mode, best_core, best_ang = max(mode_cands, key=lambda r: r[1])

        if best_core < 1.0:
            if not is_kinetic:
                dl = abs(float(fa[F_LUMA]) - float(fb[F_LUMA])) / 255.0
                s_luma_calm = max(0.0, 1.0 - dl)
                best_core = 100.0 * (0.35 * iou + 0.30 * s_luma_calm + 0.20 * s_sakuga + 0.15 * max(0.0, 1.0 - math.hypot(float(fa[F_FG_CX]) - float(fb[F_FG_CX]), float(fa[F_FG_CY]) - float(fb[F_FG_CY]))))
                best_mode = "centered_radial" if (ca_dist <= 0.20 and cb_dist <= 0.20) else "calm_dissolve"
                best_ang = act_angle_diff
            else:
                best_core = 100.0 * (0.20 * iou + 0.15 * s_sakuga + 0.10 * min(1.0, ke_b))
                best_mode = "weak_flow"
                best_ang = act_angle_diff

    tags_b = {str(t) for t in (shot_b.get("action_tags") or ())}
    pref = {str(t) for t in (preferred_tags or ())}
    regime_bonus = 0.0
    if pref and (tags_b & pref):
        regime_bonus += 3.5
    if regime in ("SETUP_TENSION", "BREATH_GATE") and (flags_b & FLAG_HAS_FACE_EYE):
        regime_bonus += 2.5
    if regime in ("DROP_FLURRY", "HERO_RIDEOUT") and s_sakuga >= 0.65:
        regime_bonus += 2.5

    # Luminance-shock & scale-collapse guards (softened gently for matched high-popout focal morphs)
    dl_luma = abs(float(fa[F_LUMA]) - float(fb[F_LUMA])) / 255.0
    luma_pen = 0.0
    if dl_luma > 0.30:
        luma_pen = min(26.0, (dl_luma - 0.30) * 62.0)
        if best_mode in ("focal_object_morph", "pose_silhouette_match") and best_core >= 62.0:
            luma_pen *= 0.40

    sc_a = max(0.03, float(fa[F_FG_SCALE]))
    sc_b = max(0.03, float(fb[F_FG_SCALE]))
    scale_ratio = max(sc_a, sc_b) / min(sc_a, sc_b)
    scale_pen = 0.0
    if scale_ratio > 2.8:
        scale_pen = min(16.0, (scale_ratio - 2.8) * 5.0)

    # Penalize static close-up talking/screaming heads & dead holds in action/hero regimes
    scream_pen = 0.0
    if (
        regime in ("HERO_RIDEOUT", "DROP_FLURRY")
        and float(fb[F_FG_SCALE]) >= 0.55
        and float(fb[F_FG_SPEED]) < 0.28
        and bg_pan_b < 0.18
    ):
        scream_pen = 22.0
    elif regime == "HERO_RIDEOUT" and ke_b < 0.35 and int(fb[F_SAKUGA]) < 110:
        scream_pen = 16.0

    # Penalize near-black void or washed-out low-presence frames in kinetic/hero slots
    void_pen = 0.0
    if is_kinetic and (float(fb[F_LUMA]) < 16.0 or float(fb[F_FG_SCALE]) < 0.028):
        void_pen = 20.0

    flip_pen = _FLIP_PENALTY.get(flip_b, 5.5)
    raw_score = (
        best_core
        + regime_bonus
        + float(motif_bonus)
        + float(lyric_boost)
        - float(cooldown_penalty)
        - flip_pen
        - scream_pen
        - luma_pen
        - scale_pen
        - void_pen
    )
    score = round(_clamp(raw_score, 0.0, 100.0), 3)
    s_vec_out = round(_clamp(0.5 * (1.0 + math.cos(math.radians(min(180.0, best_ang)))), 0.0, 1.0), 3)
    ratio_out = max(spd_a_act, 0.08) / max(spd_b_act, 0.08)
    s_spd_out = round(math.exp(-abs(math.log(max(0.1, min(10.0, ratio_out)))) * 1.1), 3)
    return {
        "score": score,
        "vetoed": False,
        "veto_reason": "",
        "angle_diff": round(best_ang, 2),
        "frame_b": fb,
        "iou": round(iou, 3),
        "s_vec": s_vec_out,
        "s_spd": s_spd_out,
        "best_mode": best_mode,
        "is_orbit": bool(is_orb_b),
        "luma_diff": round(dl_luma, 3),
        "scale_ratio": round(scale_ratio, 2),
        "corridor_dist": round(corridor_d, 3),
        "focal_metrics": focal_extra,
    }


def _whip_for_frame(fa: tuple, best_mode: str = "") -> str:
    bx, by, bg_pan, z, rot = camera_vec(fa)
    if best_mode == "camera_orbit" and abs(rot) >= 0.32:
        return "spin_cw" if rot >= 0.0 else "spin_ccw"
    if z >= 0.55:
        return "whip_zoom_in"
    if z <= -0.55:
        return "whip_zoom_out"
    vx, vy, _spd = (bx, by, bg_pan) if (best_mode == "camera_orbit" and bg_pan >= 0.25) else screen_fg_vec(fa)
    if abs(vx) >= abs(vy):
        return "whip_right" if vx >= 0 else "whip_left"
    return "whip_down" if vy >= 0 else "whip_up"


def classify_join_v3(
    score: float,
    angle_diff: float,
    regime: str,
    on_drop: bool = False,
    on_snare: bool = False,
    palette_change: bool = False,
    exited_on_impact: bool = False,
    fa: tuple | None = None,
    shot_lib=None,
    consec_bridged: int = 0,
    bridged_count: int = 0,
    total_cuts: int = 1,
    has_impact_bridge: bool = False,
    best_mode: str = "",
    luma_diff: float = 0.0,
    impact_bw_count: int = 0,
    steps_since_impact_bw: int = 99,
    smear_cut: bool = False,
) -> dict:
    """Honest Flow V5 transition selector anchored to physical eye-magnet match modes."""
    _ = on_snare
    is_calm = regime in _CALM_REGIMES

    # 1. Manga B&W inverted cross-overlay (Maka scythe -> inverted A+B -> lightning sword!)
    can_impact_bw = (impact_bw_count < 4) and (steps_since_impact_bw >= 2)
    if (
        best_mode == "pose_silhouette_match"
        and score >= 68.0
        and not is_calm
        and can_impact_bw
    ):
        return {
            "join_type": "impact_portal",
            "transition": "impact_frame_bw",
            "micro_zoom_in": 1.0,
            "effect": "none",
            "impact_bridge": None,
        }
    if (
        best_mode == "trajectory_follow_through"
        and (exited_on_impact or smear_cut)
        and score >= 70.0
        and not is_calm
        and can_impact_bw
    ):
        return {
            "join_type": "impact_portal",
            "transition": "impact_frame_bw",
            "micro_zoom_in": 1.0,
            "effect": "none",
            "impact_bridge": None,
        }

    # 2. Focal-object morph & centered radial cross-dissolve (Yellow Orb->Saturn, Red Hat->Red Orb!)
    if best_mode in ("focal_object_morph", "centered_radial_dissolve", "centered_radial"):
        if is_calm or regime in ("SETUP_TENSION", "MOTIF_CALLBACK"):
            return {
                "join_type": "calm_cut",
                "transition": "slow_dissolve",
                "micro_zoom_in": 1.0,
                "effect": "none",
                "impact_bridge": None,
            }
        # In DROP_FLURRY / RISER_ACCEL avoid spamming dissolves back-to-back (stay punchy!)
        if consec_bridged == 0 and (luma_diff >= 0.14 or regime != "DROP_FLURRY" or (total_cuts > 0 and bridged_count < max(2, total_cuts // 3))):
            return {
                "join_type": "dry_flow",
                "transition": "dissolve",
                "micro_zoom_in": 1.0,
                "effect": "none",
                "impact_bridge": None,
            }
        if can_impact_bw and score >= 76.0:
            return {
                "join_type": "impact_portal",
                "transition": "impact_frame_bw",
                "micro_zoom_in": 1.0,
                "effect": "none",
                "impact_bridge": None,
            }
        return {
            "join_type": "dry_flow",
            "transition": "cut",
            "micro_zoom_in": 1.08,
            "effect": "zoom_settle",
            "impact_bridge": None,
        }

    # 3. Camera orbit/roll match
    if best_mode == "camera_orbit_smear" and fa is not None:
        _bx, _by, _bp, _bz, rot = camera_vec(fa)
        if abs(rot) >= 0.28 and score >= 64.0:
            return {
                "join_type": "bridged",
                "transition": "spin_cw" if rot >= 0.0 else "spin_ccw",
                "micro_zoom_in": 1.0,
                "effect": "none",
                "impact_bridge": None,
            }

    # 4. Calm / tension / breath / callback holds
    if is_calm and not on_drop:
        if regime in ("SETUP_TENSION", "MOTIF_CALLBACK") and (luma_diff >= 0.20 or palette_change or score < 76.0):
            tr = "slow_dissolve"
        elif luma_diff >= 0.34 or score < 64.0:
            tr = "slow_dissolve"
        elif palette_change or luma_diff >= 0.18 or score < 80.0:
            tr = "dissolve"
        elif score >= 80.0 and angle_diff <= 30.0:
            tr = "cut"
        else:
            tr = "dissolve"
        return {
            "join_type": "calm_cut",
            "transition": tr,
            "micro_zoom_in": 1.0,
            "effect": "none",
            "impact_bridge": None,
        }

    # 5. Impact portal on real drops / impact bridge
    bridges = list(getattr(shot_lib, "impact_bridges", ()) or ()) if shot_lib is not None else []
    if (on_drop and palette_change) or exited_on_impact or has_impact_bridge:
        bridge = bridges[int(total_cuts) % len(bridges)] if bridges else None
        return {
            "join_type": "impact_portal",
            "transition": "impact" if bridge is None else "cut",
            "micro_zoom_in": 1.14,
            "effect": "punch_in",
            "impact_bridge": dict(bridge) if isinstance(bridge, dict) else bridge,
        }

    # 6. Restricted directional whip blur ONLY on genuine aligned kinetic motion (<=18% of cuts!)
    max_bridged = max(1, int(math.floor(0.18 * max(1, total_cuts))))
    if (
        best_mode in ("trajectory_follow_through", "camera_orbit_smear", "subject_trajectory", "camera_orbit", "directional_wipe")
        and angle_diff <= 28.0
        and score >= 64.0
        and consec_bridged < 1
        and bridged_count < max_bridged
        and (palette_change or luma_diff >= 0.22 or score < 74.0)
    ):
        whip = _whip_for_frame(fa, best_mode=best_mode) if fa is not None else "whip_left"
        return {
            "join_type": "bridged",
            "transition": whip,
            "micro_zoom_in": 1.0,
            "effect": "none",
            "impact_bridge": None,
        }

    # 7. High-confidence kinetic dry hard cut
    if score >= 68.0 and luma_diff < 0.38 and best_mode not in ("weak_flow", "calm_dissolve"):
        return {
            "join_type": "dry_flow",
            "transition": "cut",
            "micro_zoom_in": 1.10,
            "effect": "zoom_settle",
            "impact_bridge": None,
        }

    # 8. Low-flow / high-luma-shock fallback: smooth dissolve rather than ugly splice or fake whip
    if score < 55.0 or luma_diff >= 0.38 or best_mode in ("weak_flow", "calm_dissolve"):
        return {
            "join_type": "calm_cut",
            "transition": "slow_dissolve" if (is_calm or luma_diff >= 0.44) else "dissolve",
            "micro_zoom_in": 1.0,
            "effect": "none",
            "impact_bridge": None,
        }

    return {
        "join_type": "dry_flow" if score >= 64.0 else "calm_cut",
        "transition": "cut" if score >= 64.0 else "dissolve",
        "micro_zoom_in": 1.06 if score >= 64.0 else 1.0,
        "effect": "zoom_settle" if score >= 64.0 else "none",
        "impact_bridge": None,
    }


def _fast_dpp_score(vec: list[float] | None, basis: list[list[float]], scale: float = 4.0) -> float:
    if not vec:
        return 0.0
    if not basis:
        return float(scale)
    # ||v_perp||^2 = 1 - sum((v . b)^2) for orthonormal basis vectors b
    proj2 = 0.0
    for b in basis:
        dot = sum(x * y for x, y in zip(vec, b))
        proj2 += dot * dot
    return float(scale) * math.sqrt(max(0.0, 1.0 - proj2))


def _extend_basis(basis: list[list[float]], vec: list[float] | None) -> list[list[float]]:
    if not vec:
        return basis
    u = list(vec)
    for b in basis:
        proj = sum(x * y for x, y in zip(u, b))
        u = [x - proj * y for x, y in zip(u, b)]
    n = math.sqrt(sum(x * x for x in u))
    if n <= 1e-6:
        return basis
    inv = 1.0 / n
    return [*basis, [x * inv for x in u]]


def _norm_emb_cached(shot_lib, idx: int, cache: dict[int, list[float] | None]) -> list[float] | None:
    if idx in cache:
        return cache[idx]
    raw = _emb_at(shot_lib, idx)
    if not raw:
        cache[idx] = None
        return None
    if isinstance(raw, (bytes, bytearray)):
        vals = [float(b - 256 if b >= 128 else b) for b in raw]
    else:
        vals = [float(x) for x in raw]
    n = math.sqrt(sum(x * x for x in vals))
    if n <= 1e-9:
        cache[idx] = None
        return None
    inv = 1.0 / n
    out = [x * inv for x in vals]
    cache[idx] = out
    return out


def _choose_dynamic_out(
    shot_lib,
    f0: int,
    f1: int,
    idx_in: int,
    min_frames: int,
    target_frames: int,
    fl: str,
    impact_set: set[int],
    is_kinetic: bool,
    is_orb_in: bool,
) -> tuple[int, float, float, bool]:
    """Select ``idx_out`` keeping interior arc coherent and exiting mid-motion or on impact."""
    lo_out = min(f1, idx_in + max(min_frames, int(round(target_frames * 0.75))))
    hi_out = min(f1, idx_in + max(min_frames + 1, int(round(target_frames * 1.45))))
    if hi_out <= lo_out:
        idx_out = min(f1, max(idx_in + min_frames, lo_out))
        f_last = _transform_frame(_frame_at(shot_lib, max(idx_in, idx_out - 1)), fl)
        ex_imp = (idx_out in impact_set) or ((idx_out - 1) in impact_set)
        return idx_out, 1.0, kinetic_energy_of_frame(f_last), ex_imp

    # Dominant direction from entry frame in consistent screen/camera space
    f_in_t = _transform_frame(_frame_at(shot_lib, idx_in), fl)
    if is_orb_in:
        ref_x, ref_y, _p, _z, _r = camera_vec(f_in_t)
    else:
        ref_x, ref_y, _s = screen_fg_vec(f_in_t)
    ref_m = math.hypot(ref_x, ref_y)

    # Precompute interior kinetic, presence & void penalties once up to hi_out
    best_out = min(f1, idx_in + target_frames)
    best_val = -1e9
    best_arc = 1.0
    best_exit_ke = 0.0
    coherent_hits = 0
    total_checked = 0
    ke_sum = 0.0
    empty_run = 0
    max_empty_run = 0
    black_run = 0
    max_black_run = 0
    frozen_run = 0
    max_frozen_run = 0
    for k in range(idx_in, hi_out):
        fk = _transform_frame(_frame_at(shot_lib, k), fl)
        ke_k = kinetic_energy_of_frame(fk)
        ke_sum += ke_k
        if float(fk[F_FG_SCALE]) < 0.025 and float(fk[F_FG_SPEED]) < 0.20:
            empty_run += 1
            if empty_run > max_empty_run:
                max_empty_run = empty_run
        else:
            empty_run = 0
        if float(fk[F_LUMA]) < 15.0:
            black_run += 1
            if black_run > max_black_run:
                max_black_run = black_run
        else:
            black_run = 0
        if (int(fk[F_FLAGS]) & FLAG_IS_HOLD) != 0 or (int(fk[F_CADENCE]) <= 45 and ke_k < 0.08):
            frozen_run += 1
            if frozen_run > max_frozen_run:
                max_frozen_run = frozen_run
        else:
            frozen_run = 0
        total_checked += 1
        if ref_m >= 0.14:
            kx, ky = (camera_vec(fk)[:2]) if is_orb_in else (screen_fg_vec(fk)[:2])
            km = math.hypot(kx, ky)
            if km >= 0.10 and ((kx * ref_x + ky * ref_y) / (km * ref_m)) >= math.cos(math.radians(65.0)):
                coherent_hits += 1
            elif km < 0.10 and not is_kinetic:
                coherent_hits += 1
        else:
            coherent_hits += 1

        cand_out = k + 1
        if cand_out < lo_out:
            continue
        arc_coh = coherent_hits / max(1.0, float(total_checked))
        avg_ke = ke_sum / max(1.0, float(total_checked))
        ex_imp = (cand_out in impact_set) or (k in impact_set)
        len_pen = abs(cand_out - (idx_in + target_frames)) * 0.45
        stall_pen = 6.0 if (is_kinetic and ke_k < 0.18) else 0.0
        void_pen = (14.0 if max_empty_run >= 2 else 0.0) + (12.0 if max_black_run >= 2 else 0.0)
        freeze_pen = 28.0 if max_frozen_run >= 3 else (10.0 if max_frozen_run == 2 else 0.0)
        dead_hold_pen = 10.0 if (is_kinetic and avg_ke < 0.26) else 0.0
        imp_bonus = 3.5 if ex_imp else 0.0
        val = 10.0 * arc_coh + min(6.0, ke_k * 4.5) + imp_bonus - len_pen - stall_pen - void_pen - freeze_pen - dead_hold_pen
        if val > best_val:
            best_val = val
            best_out = cand_out
            best_arc = arc_coh
            best_exit_ke = ke_k
    ex_imp_final = (best_out in impact_set) or ((best_out - 1) in impact_set)
    return best_out, best_arc, best_exit_ke, ex_imp_final


def _choose_dynamic_out_cands(
    shot_lib,
    f0: int,
    f1: int,
    idx_in: int,
    min_frames: int,
    target_frames: int,
    fl: str,
    impact_set: set[int],
    is_kinetic: bool,
    is_orb_in: bool,
    max_cands: int = 4,
) -> tuple[int, float, float, bool, list[int]]:
    """Return primary dynamic exit plus up to ``max_cands`` clean freeze/void-free exits for joint matching."""
    best_out, arc_coh, exit_ke, ex_imp = _choose_dynamic_out(
        shot_lib, f0, f1, idx_in, min_frames, target_frames,
        fl=fl, impact_set=impact_set, is_kinetic=is_kinetic, is_orb_in=is_orb_in,
    )
    if not getattr(shot_lib, "has_focal", False):
        return best_out, arc_coh, exit_ke, ex_imp, [best_out]
    lo_out = min(f1, idx_in + max(min_frames, int(round(target_frames * 0.75))))
    hi_out = min(f1, idx_in + max(min_frames + 1, int(round(target_frames * 1.45))))
    cands: list[tuple[float, int]] = [(1e9, best_out)]
    seen = {best_out}
    for cand_out in range(lo_out, hi_out + 1):
        if cand_out in seen or cand_out <= idx_in:
            continue
        fk = _transform_frame(_frame_at(shot_lib, cand_out - 1), fl)
        if (int(fk[F_FLAGS]) & (FLAG_IS_HOLD | FLAG_IS_EMPTY_BG)) != 0:
            continue
        ke_k = kinetic_energy_of_frame(fk)
        imp_b = 3.0 if (cand_out in impact_set or (cand_out - 1) in impact_set) else 0.0
        len_p = abs(cand_out - (idx_in + target_frames)) * 0.35
        cands.append((ke_k * 4.0 + imp_b - len_p, cand_out))
        seen.add(cand_out)
    cands.sort(key=lambda r: -r[0])
    return best_out, arc_coh, exit_ke, ex_imp, [idx for _sc, idx in cands[:max(1, max_cands)]]


def _find_candidates(
    shot_lib,
    buckets: dict[str, list[tuple]],
    all_entries: list[tuple],
    fa: tuple | None,
    emb_a,
    slot: dict,
    used_parents: set[str],
    recent_cooldown: dict[str, int],
    clip_map: dict[str, int],
    motif_pref_idx: int | None = None,
    seed: int = 0,
    step_idx: int = 0,
    tau: float = 0.0,
    dpp_basis: list[list[float]] | None = None,
    emb_cache: dict[int, list[float] | None] | None = None,
    allow_parent_reuse: bool = False,
    allow_low_cadence_fallback: bool = False,
    allow_static_fallback: bool = False,
    top_coarse: int = 24,
    orbit_a: bool = False,
    orbit_chain_len: int = 0,
    fa_sv: tuple[float, float, float] | None = None,
    focal_a: tuple | None = None,
    edge_a: bytes | None = None,
    prev_pal_world=None,
    a_exit_cands: list[tuple[int, tuple, tuple, tuple | None, bytes | None]] | None = None,
) -> list[dict]:
    """3-stage coarse-to-fine dynamic [t_in, t_out] candidate hunt (Flow V4 momentum-first)."""
    _ = emb_a
    dur_s = float(slot["dur"])
    min_frames = max(2, int(round(dur_s * SAMPLE_FPS * 0.72)))
    target_frames = max(min_frames, int(round(dur_s * SAMPLE_FPS)))
    regime = str(slot.get("regime") or "DROP_FLURRY")
    pref_tags = frozenset(str(t) for t in (slot.get("preferred_tags") or ()))
    is_kinetic = regime in _KINETIC_REGIMES
    is_flurry = (regime == "DROP_FLURRY")
    is_hero = (regime == "HERO_RIDEOUT")
    is_calm = (regime in _CALM_REGIMES)
    basis = dpp_basis or []
    ecache = emb_cache if emb_cache is not None else {}

    # Stage 1: Multi-bucket Coarse Recall (zero zoom/hold collapse, zero color inflation)
    if fa is not None:
        bkeys_a = _buckets_for_frame(fa, is_orbit=orbit_a)
        seen_entry = set()
        raw_pool = []
        for bk in bkeys_a:
            for nb in _COMPASS_NEIGHBORS.get(bk, (bk,)):
                for ent in buckets.get(nb, ()):
                    ekey = (ent[0], ent[1], ent[2])
                    if ekey not in seen_entry:
                        seen_entry.add(ekey)
                        raw_pool.append(ent)
        if len(raw_pool) < 16:
            for ent in all_entries:
                ekey = (ent[0], ent[1], ent[2])
                if ekey not in seen_entry:
                    seen_entry.add(ekey)
                    raw_pool.append(ent)
        if len(raw_pool) > 540:
            step = max(2, len(raw_pool) // 400)
            raw_pool = raw_pool[::step]
        svax, svay, sv_spd_a = fa_sv if fa_sv is not None else screen_fg_vec(fa)
        bax, bay, bg_pan_a, _bza, bg_ra = camera_vec(fa)
        fa_mask = int(fa[F_FG_MASK])
        fa_cx, fa_cy = float(fa[F_FG_CX]), float(fa[F_FG_CY])
        _hypot = math.hypot
    else:
        raw_pool = all_entries[::max(1, len(all_entries) // 400)] if len(all_entries) > 540 else all_entries
        svax = svay = sv_spd_a = bax = bay = bg_pan_a = bg_ra = 0.0
        fa_mask = 0
        fa_cx = fa_cy = 0.5
        _hypot = math.hypot

    best_coarse_by_parent: dict[str, tuple] = {}
    for entry in raw_pool:
        s_idx, g_idx, fl, fb_t, f1, parent, is_act_only, tags, is_orb_b = entry
        if not allow_parent_reuse and parent in used_parents:
            continue
        if (f1 - g_idx) < min_frames:
            continue
        if is_flurry and is_act_only:
            continue
        if is_kinetic and _is_empty_or_low_presence(fb_t, shot_lib.shots[s_idx]):
            continue
        cad_b = float(fb_t[F_CADENCE]) / 255.0
        if is_hero and not allow_low_cadence_fallback and cad_b < 0.65:
            continue
        if regime == "MOTIF_CALLBACK" and not allow_low_cadence_fallback and cad_b < 0.35:
            continue
        ke_b = kinetic_energy_of_frame(fb_t)
        if is_kinetic and not allow_static_fallback:
            if ke_b < 0.22:
                continue
            if not allow_low_cadence_fallback and cad_b < 0.30:
                continue
        if fa is None:
            cscore = 0.55 * (float(fb_t[F_SAKUGA]) / 2.55) + min(45.0, ke_b * 35.0) - _FLIP_PENALTY.get(fl, 5.5)
            if motif_pref_idx is not None and s_idx == motif_pref_idx:
                cscore += 25.0
        else:
            svbx = float(fb_t[F_BG_DX]) + float(fb_t[F_FG_DX])
            svby = float(fb_t[F_BG_DY]) + float(fb_t[F_FG_DY])
            sv_spd_b = _hypot(svbx, svby)
            bbx = float(fb_t[F_BG_DX])
            bby = float(fb_t[F_BG_DY])
            bg_pan_b = _hypot(bbx, bby)
            # Reject hard opposite-axis pairs early in consistent screen-space coords
            ax_a, ay_a, sp_a = (svax, svay, sv_spd_a) if sv_spd_a >= 0.18 else (bax, bay, bg_pan_a)
            bx_b, by_b, sp_b = (svbx, svby, sv_spd_b) if sv_spd_b >= 0.18 else (bbx, bby, bg_pan_b)
            s_dir = 0.0
            if sp_a >= 0.15 and sp_b >= 0.15:
                cos_ab = (ax_a * bx_b + ay_a * by_b) / (sp_a * sp_b)
                if sp_a >= 0.35 and sp_b >= 0.35 and cos_ab < -0.50:
                    continue
                s_dir = max(0.0, 0.5 * (cos_ab + 1.0))
            orb_bonus = 10.0 if ((orbit_a or bg_pan_a >= 0.42) and (is_orb_b or bg_pan_b >= 0.42) and orbit_chain_len < 3) else 0.0
            fm = int(fb_t[F_FG_MASK])
            u_m = (fa_mask | fm).bit_count()
            iou = ((fa_mask & fm).bit_count() / u_m) if u_m > 0 else 0.0
            s_cent = max(0.0, 1.0 - _hypot(fa_cx - float(fb_t[F_FG_CX]), fa_cy - float(fb_t[F_FG_CY])) / 0.70)
            s_sak = float(fb_t[F_SAKUGA]) / 255.0
            # Flow V5 coarse eye-magnet recall boost when focal sidecar is active
            focal_coarse_b = 0.0
            if focal_a is not None:
                fb_foc_raw = _focal_at(shot_lib, g_idx)
                if fb_foc_raw is not None:
                    fb_foc_t = _transform_focal(fb_foc_raw, fl)
                    assert fb_foc_t is not None
                    shp_a_c = int(focal_a[F_SHAPE_CLASS])
                    shp_b_c = int(fb_foc_t[F_SHAPE_CLASS])
                    cmp_b_c = int(fb_foc_t[F_EYE_COMPACT])
                    if shp_a_c == SHAPE_ORB_CIRCLE and shp_b_c == SHAPE_DIFFUSE_CLUTTER:
                        focal_coarse_b -= 32.0
                    elif shp_b_c == SHAPE_DIFFUSE_CLUTTER and cmp_b_c < 90 and not (int(fb_foc_t[F_FOCAL_FLAGS]) & FOCAL_IS_SMEAR):
                        focal_coarse_b -= 16.0
                    else:
                        ed_c = _hypot(float(focal_a[F_EYE_X]) - float(fb_foc_t[F_EYE_X]), float(focal_a[F_EYE_Y]) - float(fb_foc_t[F_EYE_Y]))
                        focal_coarse_b += max(0.0, (1.0 - ed_c / 0.40) * 18.0)
                        if shp_a_c == shp_b_c and shp_a_c != SHAPE_DIFFUSE_CLUTTER:
                            focal_coarse_b += 10.0
            cscore = (
                100.0 * (0.42 * s_dir + 0.22 * s_cent + 0.16 * iou + 0.10 * min(1.0, ke_b) + 0.10 * s_sak)
                + orb_bonus
                + focal_coarse_b
                + (3.5 if (pref_tags and (tags & pref_tags)) else 0.0)
                + (2.5 if (is_calm and (int(fb_t[F_FLAGS]) & FLAG_HAS_FACE_EYE)) else 0.0)
                + (25.0 if (motif_pref_idx is not None and s_idx == motif_pref_idx) else 0.0)
                - _FLIP_PENALTY.get(fl, 5.5)
            )
        prev = best_coarse_by_parent.get(parent)
        if prev is None or cscore > prev[0]:
            best_coarse_by_parent[parent] = (cscore, s_idx, g_idx, fl, is_orb_b)

    shortlist = sorted(best_coarse_by_parent.values(), key=lambda r: -r[0])[:max(4, min(top_coarse, 14))]

    # Stage 2: Fine 0.125s Joint (A.idx_out, B.idx_in) Boundary Search + Dynamic idx_out
    best_by_parent: dict[str, dict] = {}
    exit_pairs = a_exit_cands if a_exit_cands else ([(0, fa, fa_sv or screen_fg_vec(fa), focal_a, edge_a)] if fa is not None else [])
    for _cscore, s_idx, g_coarse, fl, _orb_c in shortlist:
        shot = shot_lib.shots[s_idx]
        parent = _shot_parent(shot)
        f0, f1 = _shot_bounds(shot, shot_lib)
        impact_set = {int(x) for x in (shot.get("impact_indices") or ())}
        cd_pen = float(recent_cooldown.get(parent, 0)) * 2.5
        motif_b = 6.0 if (motif_pref_idx is not None and s_idx == motif_pref_idx) else 0.0
        vec_coarse = _norm_emb_cached(shot_lib, g_coarse, ecache)
        dpp_b = _fast_dpp_score(vec_coarse, basis, scale=3.0) if vec_coarse is not None else 0.0
        cur_pal = shot.get("palette_world")
        pal_chg_ab = (prev_pal_world is not None and cur_pal is not None and prev_pal_world != cur_pal)

        best_fine = None
        for off in range(-3, 4):
            idx_in = g_coarse + off
            if idx_in < f0 or (f1 - idx_in) < min_frames:
                continue
            fr_raw = _frame_at(shot_lib, idx_in)
            if int(fr_raw[F_FLAGS]) & FLAG_IS_EMPTY_BG:
                continue
            prev_raw = _frame_at(shot_lib, idx_in - 1) if idx_in > f0 else None
            next_raw = _frame_at(shot_lib, idx_in + 1) if (idx_in + 1) < f1 else None
            fb_sv_raw = screen_fg_vec(fr_raw, prev_raw, next_raw)
            orb_b = is_camera_orbit_window(shot_lib, f0, f1, idx_in, fl)
            emb_b = _emb_at(shot_lib, idx_in)
            fb_foc_raw = _focal_at(shot_lib, idx_in)
            fb_edge_raw = _edge_at(shot_lib, idx_in)
            chosen_a_out = None
            chosen_fa = fa
            chosen_foc_a = focal_a
            f_metrics: dict = {}

            if fa is not None:
                best_pair_sc = None
                for a_out_idx, fa_c, sv_c, foc_a_c, edg_a_c in exit_pairs:
                    sc_try = score_transition_frames(
                        fa_c, fr_raw,
                        shot_b=shot, flip_b=fl, regime=regime,
                        preferred_tags=pref_tags,
                        motif_bonus=motif_b + dpp_b,
                        cooldown_penalty=cd_pen,
                        allow_low_cadence_fallback=allow_low_cadence_fallback,
                        orbit_a=orbit_a, orbit_b=orb_b, orbit_chain_len=orbit_chain_len,
                        fa_sv=sv_c, fb_sv_raw=fb_sv_raw,
                        allow_static_fallback=allow_static_fallback,
                        focal_a=foc_a_c, focal_b_raw=fb_foc_raw,
                        edge_a=edg_a_c, edge_b_raw=fb_edge_raw,
                        palette_change=pal_chg_ab,
                    )
                    if sc_try["vetoed"]:
                        continue
                    if best_pair_sc is None or sc_try["score"] > best_pair_sc["score"]:
                        best_pair_sc = sc_try
                        chosen_a_out = a_out_idx if a_out_idx > 0 else None
                        chosen_fa = fa_c
                        chosen_foc_a = foc_a_c
                if best_pair_sc is None:
                    continue
                sc = best_pair_sc
                base_sc = sc["score"]
                ang_diff = sc["angle_diff"]
                fb_t = sc["frame_b"]
                b_mode = sc.get("best_mode", "")
                luma_diff = float(sc.get("luma_diff", 0.0))
                f_metrics = dict(sc.get("focal_metrics") or {})
            else:
                fb_t = _transform_frame(fr_raw, fl)
                if is_flurry and _is_acting_only(shot):
                    continue
                cadence = float(fb_t[F_CADENCE]) / 255.0 if fb_t[F_CADENCE] > 1 else float(shot.get("unique_cadence", fb_t[F_CADENCE]))
                if is_hero and not allow_low_cadence_fallback and cadence < 0.65:
                    continue
                ke_init = kinetic_energy_of_frame(fb_t)
                if is_kinetic and not allow_static_fallback and ke_init < 0.22:
                    continue
                base_sc = _clamp(58.0 + 0.22 * (float(fb_t[F_SAKUGA]) / 2.55) + min(18.0, ke_init * 16.0) + motif_b + dpp_b - cd_pen - _FLIP_PENALTY.get(fl, 5.5), 0.0, 100.0)
                ang_diff = 0.0
                b_mode = "camera_orbit" if orb_b else "subject_trajectory"
                luma_diff = 0.0

            rel_pos = (idx_in - f0) / max(1, (f1 - f0))
            onset_bias = 1.6 if (0.15 <= rel_pos <= 0.45 and kinetic_energy_of_frame(fb_t) >= 0.30) else 0.0
            fine_rank = base_sc + onset_bias

            if best_fine is None or fine_rank > best_fine["rank"]:
                idx_out, arc_coh, exit_ke, exited_imp, exit_cand_ids = _choose_dynamic_out_cands(
                    shot_lib, f0, f1, idx_in, min_frames, target_frames,
                    fl=fl, impact_set=impact_set, is_kinetic=is_kinetic, is_orb_in=orb_b,
                )
                # Penalize dead/empty/black/frozen interior runs & subjectless hero intros!
                void_hits = 0
                black_hits = 0
                frozen_run = 0
                max_frozen_run = 0
                kes_int = []
                cad_sum = 0.0
                lead_vflip = 0
                n_int = max(1, idx_out - idx_in)
                for _pos, _ik in enumerate(range(idx_in, idx_out)):
                    _fk = _transform_frame(_frame_at(shot_lib, _ik), fl)
                    _ke_ik = kinetic_energy_of_frame(_fk)
                    kes_int.append(_ke_ik)
                    cad_sum += float(_fk[F_CADENCE]) / 255.0
                    _flg = int(_fk[F_FLAGS])
                    if _pos < 4 and (_flg & FLAG_CAN_VFLIP) != 0:
                        lead_vflip += 1
                    if float(_fk[F_FG_SCALE]) < 0.025 and float(_fk[F_FG_SPEED]) < 0.20:
                        void_hits += 1
                    if float(_fk[F_LUMA]) < 15.0:
                        black_hits += 1
                    if (_flg & FLAG_IS_HOLD) != 0 or (int(_fk[F_CADENCE]) <= 45 and _ke_ik < 0.08):
                        frozen_run += 1
                        if frozen_run > max_frozen_run:
                            max_frozen_run = frozen_run
                    else:
                        frozen_run = 0
                kes_int.sort()
                avg_ke_int = sum(kes_int) / float(n_int)
                med_ke_int = kes_int[len(kes_int) // 2] if kes_int else 0.0
                avg_cad_int = cad_sum / float(n_int)
                interior_pen = (
                    (18.0 if void_hits >= 2 else 0.0)
                    + (16.0 if black_hits >= 2 else 0.0)
                    + (32.0 if max_frozen_run >= 3 else 0.0)
                    + (22.0 if (dur_s >= 1.35 and med_ke_int < 0.14 and avg_cad_int < 0.45) else 0.0)
                    + (16.0 if (is_hero and n_int >= 4 and lead_vflip >= 4) else 0.0)
                    + (14.0 if (is_kinetic and avg_ke_int < 0.26) else 0.0)
                )
                if interior_pen > 0.0:
                    fine_rank -= interior_pen
                    base_sc = _clamp(base_sc - interior_pen * 0.5, 0.0, 100.0)
                out_idx_raw = max(idx_in, idx_out - 1)
                fr_out_raw = _frame_at(shot_lib, out_idx_raw)
                p_out_raw = _frame_at(shot_lib, out_idx_raw - 1) if out_idx_raw > f0 else None
                n_out_raw = _frame_at(shot_lib, out_idx_raw + 1) if (out_idx_raw + 1) < f1 else None
                out_sv_raw = screen_fg_vec(fr_out_raw, p_out_raw, n_out_raw)
                out_sv_t = (
                    -out_sv_raw[0] if fl in ("hflip", "rot180") else out_sv_raw[0],
                    -out_sv_raw[1] if fl in ("vflip", "rot180") else out_sv_raw[1],
                    out_sv_raw[2],
                )
                orb_out = is_camera_orbit_window(shot_lib, f0, f1, out_idx_raw, fl)
                fb_foc_t = _transform_focal(fb_foc_raw, fl) if fb_foc_raw is not None else None
                out_foc_t = _transform_focal(_focal_at(shot_lib, out_idx_raw), fl)
                out_edge_t = _transform_edge(_edge_at(shot_lib, out_idx_raw), fl)
                # Build joint exit tuple list for Shot B to optimize against Shot A's clean exits
                packed_exit_cands = []
                if getattr(shot_lib, "has_focal", False):
                    for ec_out in exit_cand_ids:
                        ec_raw_i = max(idx_in, ec_out - 1)
                        ec_fr = _transform_frame(_frame_at(shot_lib, ec_raw_i), fl)
                        ec_p = _frame_at(shot_lib, ec_raw_i - 1) if ec_raw_i > f0 else None
                        ec_n = _frame_at(shot_lib, ec_raw_i + 1) if (ec_raw_i + 1) < f1 else None
                        ec_sv_r = screen_fg_vec(_frame_at(shot_lib, ec_raw_i), ec_p, ec_n)
                        ec_sv_t = (
                            -ec_sv_r[0] if fl in ("hflip", "rot180") else ec_sv_r[0],
                            -ec_sv_r[1] if fl in ("vflip", "rot180") else ec_sv_r[1],
                            ec_sv_r[2],
                        )
                        ec_foc = _transform_focal(_focal_at(shot_lib, ec_raw_i), fl)
                        ec_edg = _transform_edge(_edge_at(shot_lib, ec_raw_i), fl)
                        packed_exit_cands.append((ec_out, ec_fr, ec_sv_t, ec_foc, ec_edg))
                rf_s, rf_x, rf_y = (
                    _solve_micro_reframe(chosen_fa, fb_t, focal_a=chosen_foc_a, focal_b=fb_foc_t)
                    if chosen_fa is not None else (1.0, 0.5, 0.5)
                )
                arc_adj = (arc_coh - 0.5) * 8.0 + (2.0 if (is_kinetic and exit_ke >= 0.25) else 0.0)
                best_fine = {
                    "rank": fine_rank + arc_adj,
                    "score": round(_clamp(base_sc, 0.0, 100.0), 3),
                    "angle_diff": round(ang_diff, 2),
                    "best_mode": b_mode,
                    "luma_diff": round(luma_diff, 3),
                    "shot_idx": s_idx,
                    "parent": parent,
                    "idx_in": idx_in,
                    "idx_out": idx_out,
                    "best_a_out": chosen_a_out,
                    "flip": fl,
                    "frame_in": fb_t,
                    "frame_out": _transform_frame(fr_out_raw, fl),
                    "sv_out": out_sv_t,
                    "focal_in": fb_foc_t,
                    "focal_out": out_foc_t,
                    "edge_out": out_edge_t,
                    "focal_metrics": f_metrics,
                    "exit_cands": packed_exit_cands,
                    "is_orbit_in": orb_b,
                    "is_orbit_out": orb_out,
                    "arc_coherence": round(arc_coh, 3),
                    "exit_ke": round(exit_ke, 3),
                    "cut_impact_u8": int(fb_t[F_IMPACT]),
                    "emb_in": emb_b,
                    "emb_out": _emb_at(shot_lib, out_idx_raw),
                    "vec_in": _norm_emb_cached(shot_lib, idx_in, ecache),
                    "exited_on_impact": exited_imp,
                    "reframe": (rf_s, rf_x, rf_y),
                }

        if best_fine is None:
            continue
        if tau > 0.0:
            best_fine["rank"] += choreographer.gumbel_noise(seed, f"{step_idx}:{s_idx}:{fl}", tau=tau)
        elif step_idx == 0 and seed != 0:
            # Tiny deterministic per-project seed tie-break on opening shot so distinct songs explore distinct openings
            best_fine["rank"] += choreographer.gumbel_noise(seed, f"open:{s_idx}:{fl}", tau=2.8)
        prev = best_by_parent.get(parent)
        if prev is None or best_fine["rank"] > prev["rank"]:
            best_by_parent[parent] = best_fine

    return sorted(best_by_parent.values(), key=lambda r: -r["rank"])


def _format_plan_item(
    cand: dict,
    slot: dict,
    shot_lib,
    clip_map: dict[str, int],
    join_info: dict,
    runner_ups: list[dict],
    step_idx: int,
) -> dict:
    shot = shot_lib.shots[cand["shot_idx"]]
    f0, _f1 = _shot_bounds(shot, shot_lib)
    rel_in_s = (cand["idx_in"] - f0) * DT
    rel_out_s = (cand["idx_out"] - f0) * DT
    base_in = float(shot.get("in_t") if shot.get("in_t") is not None else (shot.get("t_in") or 0.0))
    base_out = float(shot.get("out_t")) if shot.get("out_t") is not None else (base_in + max(DT, float(shot.get("duration") or (rel_out_s + 0.5))))
    src_in = base_in + rel_in_s
    src_out = min(base_out, base_in + rel_out_s)
    if src_out <= src_in + 0.05:
        src_out = max(src_in + DT, base_out)
    src_dur = max(DT, src_out - src_in)
    rf_s, rf_x, rf_y = cand["reframe"]
    fl = cand["flip"]
    parent_path = str(shot.get("parent_path") or shot.get("parent_name") or "")
    parent_name = str(shot.get("parent_name") or Path(parent_path).name)
    clip_idx = clip_map.get(parent_path) or clip_map.get(parent_name) or (cand["shot_idx"] + 1)
    sf = int(round(slot["t0"] * _FPS))
    ef = max(sf + 1, int(round(slot["t1"] * _FPS)))
    fb = cand["frame_in"]
    intra_imps = [
        round(base_in + (int(x) - f0) * DT, 3)
        for x in (shot.get("impact_indices") or ())
        if cand["idx_in"] <= int(x) < cand["idx_out"]
    ]
    cands_lite = []
    for r in runner_ups[:4]:
        rs = shot_lib.shots[r["shot_idx"]]
        rf0, _rf1 = _shot_bounds(rs, shot_lib)
        rb_in = float(rs.get("in_t") if rs.get("in_t") is not None else (rs.get("t_in") or 0.0))
        rb_out = float(rs.get("out_t")) if rs.get("out_t") is not None else (rb_in + max(DT, float(rs.get("duration") or 10.0)))
        r_in = rb_in + (r["idx_in"] - rf0) * DT
        r_out = min(rb_out, rb_in + (r["idx_out"] - rf0) * DT)
        cands_lite.append({
            "clip": clip_map.get(str(rs.get("parent_path") or ""), r["shot_idx"] + 1),
            "path": str(rs.get("parent_path") or rs.get("parent_name") or ""),
            "in": round(r_in, 3),
            "out": round(max(r_in + DT, r_out), 3),
            "flow_score": r["score"],
            "flip": r["flip"],
            "transform": {
                "hflip": r["flip"] in ("hflip", "rot180"),
                "vflip": r["flip"] in ("vflip", "rot180"),
                "reframe_scale": r["reframe"][0],
                "reframe_x": r["reframe"][1],
                "reframe_y": r["reframe"][2],
            },
        })
    crop_box = shot.get("crop_box")
    return {
        "slot_idx": int(step_idx),
        "start_frame": sf,
        "end_frame": ef,
        "start": slot["t0"],
        "end": slot["t1"],
        "at": slot["t0"],
        "until": slot["t1"],
        "dur": slot["dur"],
        "source_dur": round(src_dur, 4),
        "clip": clip_idx,
        "path": parent_path,
        "in": round(src_in, 4),
        "out": round(src_out, 4),
        "excerpt": {
            "clip": clip_idx,
            "start": round(src_in, 4),
            "dur": round(src_dur, 4),
            "phase": str(slot["regime"]),
            "parent": parent_name,
        },
        "regime": str(slot["regime"]),
        "target_speed_mode": str(slot.get("target_speed_mode") or "whip_u_curve"),
        "on_drop": bool(slot.get("on_drop")),
        "on_snare": bool(slot.get("on_snare")),
        "join_type": join_info["join_type"],
        "transition": join_info["transition"],
        "effect": join_info["effect"],
        "flow_score": cand["score"],
        "flow_mode": cand.get("best_mode", ""),
        "angle_diff": cand["angle_diff"],
        "is_orbit": bool(cand.get("is_orbit_in") or cand.get("is_orbit_out")),
        "exited_on_impact": bool(cand.get("exited_on_impact")),
        "cut_impact_u8": int(cand.get("cut_impact_u8") or 0),
        "kinetic_energy": round(kinetic_energy_of_frame(fb), 3),
        "exit_ke": cand.get("exit_ke", 0.0),
        "arc_coherence": cand.get("arc_coherence", 1.0),
        "transform": {
            "hflip": fl in ("hflip", "rot180"),
            "vflip": fl in ("vflip", "rot180"),
            "reframe_scale": rf_s,
            "reframe_x": rf_x,
            "reframe_y": rf_y,
        },
        "crop_box": crop_box,
        "crop_rect": crop_box,
        "action_tags": list(shot.get("action_tags") or ()),
        "intra_impacts": intra_imps,
        "impact_bridge": join_info.get("impact_bridge"),
        "unique_cadence": round(float(shot.get("unique_cadence", float(fb[F_CADENCE]) / 255.0)), 4),
        "has_audio": bool(shot.get("has_audio", False)),
        "palette_world": shot.get("palette_world"),
        "micro_zoom_in": join_info.get("micro_zoom_in", 1.0),
        "candidates": cands_lite,
        "focal_metrics": cand.get("focal_metrics") or {},
        "eye_in": [round(float(cand["focal_in"][F_EYE_X]), 3), round(float(cand["focal_in"][F_EYE_Y]), 3)] if cand.get("focal_in") else None,
        "eye_out": [round(float(cand["focal_out"][F_EYE_X]), 3), round(float(cand["focal_out"][F_EYE_Y]), 3)] if cand.get("focal_out") else None,
        "fg_motion_vec": [round(float(fb[F_BG_DX]) + float(fb[F_FG_DX]), 4), round(float(fb[F_BG_DY]) + float(fb[F_FG_DY]), 4)],
        "reason": f"flow_v5 {slot['regime']} {cand.get('best_mode', '')} {join_info['join_type']} ({cand['score']:.1f})",
    }


def _run_beam_trajectory(
    shot_lib,
    buckets,
    all_entries,
    blueprint: list[dict],
    recent_cooldown: dict[str, int],
    clip_map: dict[str, int],
    motif_map: dict[int, int],
    seed: int,
    tau: float,
    beam_width: int,
    emb_cache: dict[int, list[float] | None],
) -> tuple[float, list[dict], list[dict]]:
    # Beam state: (total_score, seq_cands, used_parents, dpp_basis, consec_bridged, bridged_count, joins, orbit_chain, impact_bw_cnt, last_impact_bw_step)
    beam = [(0.0, [], set(), [], 0, 0, [], 0, 0, -99)]
    for step_idx, slot in enumerate(blueprint):
        next_beam = []
        motif_pref = motif_map.get(step_idx)
        for total_sc, seq, used_p, dpp_basis, consec_b, cnt_b, joins, orb_chain, imp_bw_cnt, last_imp_step in beam:
            prev_cand = seq[-1] if seq else None
            fa = prev_cand["frame_out"] if prev_cand is not None else None
            emb_a = prev_cand["emb_out"] if prev_cand is not None else None
            orb_a = bool(prev_cand.get("is_orbit_out")) if prev_cand is not None else False
            fa_sv = prev_cand.get("sv_out") if prev_cand is not None else None
            focal_a = prev_cand.get("focal_out") if prev_cand is not None else None
            edge_a = prev_cand.get("edge_out") if prev_cand is not None else None
            a_exit_cands = prev_cand.get("exit_cands") if prev_cand is not None else None
            prev_pal = shot_lib.shots[prev_cand["shot_idx"]].get("palette_world") if prev_cand is not None else None
            cands = _find_candidates(
                shot_lib, buckets, all_entries, fa, emb_a, slot,
                used_parents=used_p, recent_cooldown=recent_cooldown,
                clip_map=clip_map, motif_pref_idx=motif_pref,
                seed=seed, step_idx=step_idx, tau=tau,
                dpp_basis=dpp_basis, emb_cache=emb_cache,
                allow_parent_reuse=False,
                allow_low_cadence_fallback=False,
                allow_static_fallback=False,
                orbit_a=orb_a, orbit_chain_len=orb_chain, fa_sv=fa_sv,
                focal_a=focal_a, edge_a=edge_a, prev_pal_world=prev_pal,
                a_exit_cands=a_exit_cands,
            )
            if not cands:
                cands = _find_candidates(
                    shot_lib, buckets, all_entries, fa, emb_a, slot,
                    used_parents=used_p, recent_cooldown=recent_cooldown,
                    clip_map=clip_map, motif_pref_idx=motif_pref,
                    seed=seed, step_idx=step_idx, tau=tau,
                    dpp_basis=dpp_basis, emb_cache=emb_cache,
                    allow_parent_reuse=True,
                    allow_low_cadence_fallback=True,
                    allow_static_fallback=False,
                    orbit_a=orb_a, orbit_chain_len=orb_chain, fa_sv=fa_sv,
                    focal_a=focal_a, edge_a=edge_a, prev_pal_world=prev_pal,
                    a_exit_cands=a_exit_cands,
                )
            if not cands:
                cands = _find_candidates(
                    shot_lib, buckets, all_entries, fa, emb_a, slot,
                    used_parents=used_p, recent_cooldown=recent_cooldown,
                    clip_map=clip_map, motif_pref_idx=motif_pref,
                    seed=seed, step_idx=step_idx, tau=tau,
                    dpp_basis=dpp_basis, emb_cache=emb_cache,
                    allow_parent_reuse=True,
                    allow_low_cadence_fallback=True,
                    allow_static_fallback=True,
                    orbit_a=orb_a, orbit_chain_len=orb_chain, fa_sv=fa_sv,
                    focal_a=focal_a, edge_a=edge_a, prev_pal_world=prev_pal,
                    a_exit_cands=a_exit_cands,
                )
            if not cands:
                continue
            for rank_i, cand in enumerate(cands[:max(2, min(4, beam_width))]):
                new_seq = list(seq)
                if step_idx > 0 and prev_cand is not None and cand.get("best_a_out"):
                    a_out_sel = int(cand["best_a_out"])
                    if a_out_sel != prev_cand["idx_out"] and a_out_sel > prev_cand["idx_in"]:
                        patched_prev = dict(prev_cand)
                        patched_prev["idx_out"] = a_out_sel
                        new_seq[-1] = patched_prev
                if step_idx == 0:
                    jt = {"join_type": "start", "transition": "cut", "micro_zoom_in": 1.0, "effect": "none", "impact_bridge": None}
                    nb_consec, nb_cnt = 0, 0
                    flurry_pen = 0.0
                    next_orb_chain = 1 if cand.get("is_orbit_out") else 0
                    nb_imp_cnt, nb_imp_step = 0, -99
                else:
                    prev_shot = shot_lib.shots[prev_cand["shot_idx"]]
                    cur_shot = shot_lib.shots[cand["shot_idx"]]
                    pal_chg = (
                        prev_shot.get("palette_world") is not None
                        and cur_shot.get("palette_world") is not None
                        and prev_shot.get("palette_world") != cur_shot.get("palette_world")
                    )
                    fm = cand.get("focal_metrics") or {}
                    jt = classify_join_v3(
                        score=cand["score"],
                        angle_diff=cand["angle_diff"],
                        regime=slot["regime"],
                        on_drop=slot["on_drop"],
                        on_snare=slot["on_snare"],
                        palette_change=pal_chg,
                        exited_on_impact=prev_cand["exited_on_impact"],
                        fa=fa,
                        shot_lib=shot_lib,
                        consec_bridged=consec_b,
                        bridged_count=cnt_b,
                        total_cuts=max(1, len(blueprint) - 1),
                        best_mode=cand.get("best_mode", ""),
                        luma_diff=float(cand.get("luma_diff", 0.0)),
                        impact_bw_count=imp_bw_cnt,
                        steps_since_impact_bw=step_idx - last_imp_step,
                        smear_cut=bool(fm.get("smear_cut")),
                    )
                    nb_consec = (consec_b + 1) if jt["join_type"] == "bridged" else 0
                    nb_cnt = cnt_b + (1 if jt["join_type"] == "bridged" else 0)
                    nb_imp_cnt = imp_bw_cnt + (1 if jt["transition"] == "impact_frame_bw" else 0)
                    nb_imp_step = step_idx if jt["transition"] == "impact_frame_bw" else last_imp_step
                    flurry_pen = 18.0 if (slot["regime"] == "DROP_FLURRY" and cand["score"] < 53.0) else 0.0
                    if cand.get("best_mode") in ("camera_orbit", "camera_orbit_smear") and cand.get("is_orbit_in"):
                        next_orb_chain = orb_chain + 1
                    else:
                        next_orb_chain = 1 if cand.get("is_orbit_out") else 0
                runner_ups = [c for j, c in enumerate(cands) if j != rank_i][:4]
                cand_with_ru = dict(cand, _runner_ups=runner_ups)
                new_used = set(used_p)
                new_used.add(cand["parent"])
                new_basis = _extend_basis(dpp_basis, cand.get("vec_in"))
                next_beam.append((
                    total_sc + cand["score"] - flurry_pen,
                    new_seq + [cand_with_ru],
                    new_used,
                    new_basis,
                    nb_consec,
                    nb_cnt,
                    joins + [jt],
                    next_orb_chain,
                    nb_imp_cnt,
                    nb_imp_step,
                ))
        if not next_beam:
            break
        next_beam.sort(key=lambda st: -st[0])
        beam = next_beam[:max(1, int(beam_width))]

    best = beam[0]
    return best[0], best[1], best[6]


def build_flow_v3_plan(
    shot_lib,
    beats,
    duration: float,
    start: float = 0.0,
    kicks=None,
    downbeats=None,
    drops=None,
    snares=None,
    risers=None,
    sentence_graph=None,
    clause_matches=None,
    style: str = "flow",
    note: str = "",
    seed: int = 0,
    recent_cooldown: dict[str, int] | None = None,
    beam_width: int = 8,
    n_trajectories: int = 3,
    clips=None,
) -> tuple[list[dict], dict]:
    """Build a globally coherent Flow V3 edit plan across ``n_trajectories`` Gumbel beams."""
    _ = clause_matches, note
    if not getattr(shot_lib, "shots", None):
        raise ValueError("ShotLibraryV3 has zero shots.")

    clip_map: dict[str, int] = {}
    if clips:
        for ci, clip in enumerate(clips, 1):
            p = Path(clip.path)
            clip_map[p.name] = ci
            try:
                clip_map[str(p.resolve())] = ci
            except OSError:
                clip_map[str(p)] = ci
        allowed_shots = [
            i for i, s in enumerate(shot_lib.shots)
            if str(s.get("parent_path") or "") in clip_map or str(s.get("parent_name") or "") in clip_map
        ]
        if not allowed_shots:
            raise ValueError("No ShotLibraryV3 shots match loaded clips.")
    else:
        allowed_shots = list(range(len(shot_lib.shots)))

    blueprint = choreographer.build_phrase_blueprint(
        duration=duration,
        start=start,
        beats=beats,
        kicks=kicks,
        downbeats=downbeats,
        drops=drops,
        snares=snares,
        risers=risers,
        sentence_graph=sentence_graph,
        style=style,
    )
    chains = choreographer.mine_motif_chains(shot_lib, max_chains=4)
    motif_map: dict[int, int] = {}
    if chains:
        flurry_slots = [s["slot_idx"] for s in blueprint if s["regime"] == "DROP_FLURRY"]
        for k, s_idx in enumerate(flurry_slots):
            if k < len(chains[0]["shots"]):
                motif_map[s_idx] = int(chains[0]["shots"][k]["shot_idx"])

    buckets, all_entries = _build_bucket_index(shot_lib, allowed_shots, stride=4)
    if not all_entries:
        raise ValueError("No valid non-empty ShotLibraryV3 frames available.")

    cooldown = dict(recent_cooldown or {})
    emb_cache: dict[int, list[float] | None] = {}
    best_sc = -1e18
    best_seq: list[dict] = []
    best_joins: list[dict] = []
    n_traj = max(1, int(n_trajectories))
    for t_idx in range(n_traj):
        tau = 0.0 if t_idx == 0 else 3.5
        sc, seq, joins = _run_beam_trajectory(
            shot_lib, buckets, all_entries, blueprint,
            recent_cooldown=cooldown, clip_map=clip_map,
            motif_map=motif_map, seed=seed + t_idx * 97,
            tau=tau, beam_width=beam_width, emb_cache=emb_cache,
        )
        if len(seq) > len(best_seq) or (len(seq) == len(best_seq) and sc > best_sc):
            best_sc, best_seq, best_joins = sc, seq, joins

    plan = []
    join_counts: dict[str, int] = {"start": 0, "dry_flow": 0, "impact_portal": 0, "bridged": 0, "calm_cut": 0}
    for i, cand in enumerate(best_seq):
        jt = best_joins[i]
        join_counts[jt["join_type"]] = join_counts.get(jt["join_type"], 0) + 1
        plan.append(_format_plan_item(
            cand=cand,
            slot=blueprint[i],
            shot_lib=shot_lib,
            clip_map=clip_map,
            join_info=jt,
            runner_ups=cand.get("_runner_ups") or [],
            step_idx=i,
        ))

    meta = {
        "planner": "flow_v3",
        "pool_size": len(allowed_shots),
        "beam_score": round(best_sc, 2),
        "n_trajectories": n_traj,
        "motif_chains_found": len(chains),
        "join_counts": join_counts,
        "blueprint": blueprint,
        "joins": [
            {
                "cut": i,
                "at_s": item["at"],
                "join_type": item["join_type"],
                "transition": item["transition"],
                "flow_score": item["flow_score"],
                "angle_diff": item["angle_diff"],
            }
            for i, item in enumerate(plan) if i > 0
        ],
    }
    return plan, meta
