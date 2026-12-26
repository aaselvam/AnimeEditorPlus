"""ShotGraph V3 binary & metadata schema (100% pure Python stdlib).

MUST remain importable under ``python -B -S`` with ZERO numpy/torch/cv2/PIL imports.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any, Iterable, Sequence

from . import paths

SHOTS_V3_SCHEMA = 1
SAMPLE_FPS = 8.0
DT = 0.125

# Exact 64-byte frame record layout:
#   12f (48B) + 4B (4B) + 4B (4B) + Q (8B) = 64 bytes exact.
FRAME_STRUCT = struct.Struct("<12f4B4BQ")
FRAME_SIZE = FRAME_STRUCT.size  # 64
assert FRAME_SIZE == 64

EMB_DIM = 64  # 64 signed int8 bytes exact

# Per-frame bit flags (stored in flags_u8)
FLAG_IS_FLASH = 1 << 0
FLAG_IS_HOLD = 1 << 1
FLAG_IS_EMPTY_BG = 1 << 2
FLAG_HAS_FACE_EYE = 1 << 3
FLAG_CAN_VFLIP = 1 << 4

# Storage paths
SHOTS_V3_DIR = paths.LIBRARY / "shots_v3"
META_PATH = SHOTS_V3_DIR / "shots_v3_meta.json"
FRAMES_PATH = SHOTS_V3_DIR / "shots_v3_frames.bin"
EMB_PATH = SHOTS_V3_DIR / "shots_v3_emb.bin"
PCA_PATH = SHOTS_V3_DIR / "shots_v3_pca.npz"
SIGLIP_SHOT_PATH = SHOTS_V3_DIR / "shots_v3_siglip.fp16.npy"
SIGLIP_IDS_PATH = SHOTS_V3_DIR / "shots_v3_siglip_ids.json"

# Flow V5 additive eye-magnet focal-object & 4x4 edge-orientation sidecars
FOCAL_PATH = SHOTS_V3_DIR / "shots_v4_focal.bin"
EDGE_PATH = SHOTS_V3_DIR / "shots_v4_edge.bin"
FOCAL_STRUCT = struct.Struct("<8f4B4BQ")
FOCAL_SIZE = FOCAL_STRUCT.size  # 48 bytes
assert FOCAL_SIZE == 48
EDGE_SIZE = 16  # 4x4 spatial Sobel orientation bins (0..7 in 22.5 deg steps, 255=flat)

# Focal tuple indices (17 elements)
F_EYE_X = 0
F_EYE_Y = 1
F_EYE_R = 2
F_EYE_CIRC = 3
F_EYE_ELONG = 4
F_EYE_ANGLE = 5
F_EYE_DX = 6
F_EYE_DY = 7
F_EYE_L = 8
F_EYE_A = 9
F_EYE_B = 10
F_EYE_CONTRAST = 11
F_EYE_COMPACT = 12
F_BG_DARK = 13
F_SHAPE_CLASS = 14
F_FOCAL_FLAGS = 15
F_EYE_MASK = 16

SHAPE_DIFFUSE_CLUTTER = 0
SHAPE_ORB_CIRCLE = 1
SHAPE_SLASH_BLADE = 2
SHAPE_FIGURE_POSE = 3
SHAPE_CLASS_NAMES = (
    "diffuse_clutter",
    "orb_circle",
    "slash_blade",
    "figure_pose",
)

FOCAL_IS_SMEAR = 1 << 0
FOCAL_HIGH_POPOUT = 1 << 1
FOCAL_CENTERED = 1 << 2

ACTION_TAG_LABELS = (
    "sword_slash",
    "punch_flurry",
    "energy_beam",
    "fire_explosion",
    "hand_seal",
    "eye_closeup",
    "aerial_leap",
    "running_sprint",
    "dramatic_acting",
    "romance_intimate",
    "empty_scenery",
)

PALETTE_WORLD_NAMES = (
    "neon_night",
    "fire_warm",
    "cold_blue",
    "pastel_day",
    "grey_mono",
    "psychedelic",
)

# Flat 21-tuple field indices matching FRAME_STRUCT unpack order:
# 12f: bg_dx, bg_dy, bg_zoom, bg_rot, fg_dx, fg_dy, fg_speed, fg_cx, fg_cy, fg_scale, dom_angle, line_aniso
# 4B:  luma_u8, lab_a_u8, lab_b_u8, symmetry_u8
# 4B:  sakuga_u8, impact_u8, unique_cadence_u8, flags_u8
# Q:   fg_mask_u64
F_BG_DX = 0
F_BG_DY = 1
F_BG_ZOOM = 2
F_BG_ROT = 3
F_FG_DX = 4
F_FG_DY = 5
F_FG_SPEED = 6
F_FG_CX = 7
F_FG_CY = 8
F_FG_SCALE = 9
F_DOM_ANGLE = 10
F_LINE_ANISO = 11
F_LUMA = 12
F_LAB_A = 13
F_LAB_B = 14
F_SYMMETRY = 15
F_SAKUGA = 16
F_IMPACT = 17
F_UNIQUE_CADENCE = 18
F_CADENCE = F_UNIQUE_CADENCE
F_FLAGS = 19
F_FG_MASK = 20

VALID_FLIPS = ("identity", "hflip", "vflip", "rot180")
_U64_MASK = 0xFFFFFFFFFFFFFFFF
_PI = math.pi

# 256-entry 8-bit reversal LUT for O(1) horizontal flip of each 8x8 mask row byte.
_REV8 = tuple(int(f"{i:08b}"[::-1], 2) for i in range(256))


def hflip_mask_u64(m: int) -> int:
    """Horizontally flip an 8x8 bitpacked mask (row r at shift r*8, col c at bit c)."""
    v = m & _U64_MASK
    rev = _REV8
    return (
        rev[v & 0xFF]
        | (rev[(v >> 8) & 0xFF] << 8)
        | (rev[(v >> 16) & 0xFF] << 16)
        | (rev[(v >> 24) & 0xFF] << 24)
        | (rev[(v >> 32) & 0xFF] << 32)
        | (rev[(v >> 40) & 0xFF] << 40)
        | (rev[(v >> 48) & 0xFF] << 48)
        | (rev[(v >> 56) & 0xFF] << 56)
    )


def vflip_mask_u64(m: int) -> int:
    """Vertically flip an 8x8 bitpacked mask (swap rows 0<->7, 1<->6, 2<->5, 3<->4)."""
    v = m & _U64_MASK
    return (
        ((v & 0x00000000000000FF) << 56)
        | ((v & 0x000000000000FF00) << 40)
        | ((v & 0x0000000000FF0000) << 24)
        | ((v & 0x00000000FF000000) << 8)
        | ((v & 0x000000FF00000000) >> 8)
        | ((v & 0x0000FF0000000000) >> 24)
        | ((v & 0x00FF000000000000) >> 40)
        | ((v & 0xFF00000000000000) >> 56)
    )


def rot180_mask_u64(m: int) -> int:
    """Rotate an 8x8 bitpacked mask by 180 degrees (hflip + vflip)."""
    return vflip_mask_u64(hflip_mask_u64(m))


def mask_iou_u64(m1: int, m2: int) -> float:
    """IoU between two 8x8 bitpacked foreground masks."""
    a = m1 & _U64_MASK
    b = m2 & _U64_MASK
    return (a & b).bit_count() / max(1, (a | b).bit_count())


def transform_frame(frame_tuple: tuple, flip: str) -> tuple:
    """Zero-copy geometric flip transform of a 21-element unpacked frame tuple.

    Supports ``"identity"``, ``"hflip"``, ``"vflip"``, and ``"rot180"``.
    """
    if flip == "identity":
        return frame_tuple
    if flip == "hflip":
        return (
            -frame_tuple[0],                # bg_dx
            frame_tuple[1],                 # bg_dy
            frame_tuple[2],                 # bg_zoom
            -frame_tuple[3],                # bg_rot
            -frame_tuple[4],                # fg_dx
            frame_tuple[5],                 # fg_dy
            frame_tuple[6],                 # fg_speed
            1.0 - frame_tuple[7],           # fg_cx
            frame_tuple[8],                 # fg_cy
            frame_tuple[9],                 # fg_scale
            (_PI - frame_tuple[10]) % _PI,  # dom_angle
            frame_tuple[11],                # line_aniso
            frame_tuple[12],                # luma_u8
            frame_tuple[13],                # lab_a_u8
            frame_tuple[14],                # lab_b_u8
            frame_tuple[15],                # symmetry_u8
            frame_tuple[16],                # sakuga_u8
            frame_tuple[17],                # impact_u8
            frame_tuple[18],                # unique_cadence_u8
            frame_tuple[19],                # flags_u8
            hflip_mask_u64(frame_tuple[20]),
        )
    if flip == "vflip":
        return (
            frame_tuple[0],                 # bg_dx
            -frame_tuple[1],                # bg_dy
            frame_tuple[2],                 # bg_zoom
            -frame_tuple[3],                # bg_rot
            frame_tuple[4],                 # fg_dx
            -frame_tuple[5],                # fg_dy
            frame_tuple[6],                 # fg_speed
            frame_tuple[7],                 # fg_cx
            1.0 - frame_tuple[8],           # fg_cy
            frame_tuple[9],                 # fg_scale
            (_PI - frame_tuple[10]) % _PI,  # dom_angle
            frame_tuple[11],                # line_aniso
            frame_tuple[12],                # luma_u8
            frame_tuple[13],                # lab_a_u8
            frame_tuple[14],                # lab_b_u8
            frame_tuple[15],                # symmetry_u8
            frame_tuple[16],                # sakuga_u8
            frame_tuple[17],                # impact_u8
            frame_tuple[18],                # unique_cadence_u8
            frame_tuple[19],                # flags_u8
            vflip_mask_u64(frame_tuple[20]),
        )
    if flip == "rot180":
        return (
            -frame_tuple[0],                # bg_dx
            -frame_tuple[1],                # bg_dy
            frame_tuple[2],                 # bg_zoom
            frame_tuple[3],                 # bg_rot (double negated)
            -frame_tuple[4],                # fg_dx
            -frame_tuple[5],                # fg_dy
            frame_tuple[6],                 # fg_speed
            1.0 - frame_tuple[7],           # fg_cx
            1.0 - frame_tuple[8],           # fg_cy
            frame_tuple[9],                 # fg_scale
            frame_tuple[10] % _PI,          # dom_angle (double mirrored)
            frame_tuple[11],                # line_aniso
            frame_tuple[12],                # luma_u8
            frame_tuple[13],                # lab_a_u8
            frame_tuple[14],                # lab_b_u8
            frame_tuple[15],                # symmetry_u8
            frame_tuple[16],                # sakuga_u8
            frame_tuple[17],                # impact_u8
            frame_tuple[18],                # unique_cadence_u8
            frame_tuple[19],                # flags_u8
            rot180_mask_u64(frame_tuple[20]),
        )
    raise ValueError(f"Unsupported flip mode: {flip!r} (expected one of {VALID_FLIPS})")


def int8_cos(b1: bytes | bytearray | memoryview, b2: bytes | bytearray | memoryview) -> float:
    """Cosine similarity between two signed int8 embedding byte buffers."""
    n = len(b1)
    if n == 0 or n != len(b2):
        return 0.0
    dot = 0
    n1 = 0
    n2 = 0
    for u, v in zip(b1, b2):
        a = u - 256 if u >= 128 else u
        b = v - 256 if v >= 128 else v
        dot += a * b
        n1 += a * a
        n2 += b * b
    if n1 == 0 or n2 == 0:
        return 0.0
    return dot / math.sqrt(n1 * n2)


def _clamp_u8(val: float) -> int:
    iv = int(round(val))
    if iv < 0:
        return 0
    if iv > 255:
        return 255
    return iv


def pack_frame(
    bg_dx: float,
    bg_dy: float,
    bg_zoom: float,
    bg_rot: float,
    fg_dx: float,
    fg_dy: float,
    fg_speed: float,
    fg_cx: float,
    fg_cy: float,
    fg_scale: float,
    dom_angle: float,
    line_aniso: float,
    luma_u8: int,
    lab_a_u8: int,
    lab_b_u8: int,
    symmetry_u8: int,
    sakuga_u8: int,
    impact_u8: int,
    unique_cadence_u8: int,
    flags_u8: int,
    fg_mask_u64: int,
) -> bytes:
    """Pack a single 64-byte frame record."""
    return FRAME_STRUCT.pack(
        float(bg_dx),
        float(bg_dy),
        float(bg_zoom),
        float(bg_rot),
        float(fg_dx),
        float(fg_dy),
        float(fg_speed),
        float(fg_cx),
        float(fg_cy),
        float(fg_scale),
        float(dom_angle) % _PI,
        float(line_aniso),
        _clamp_u8(luma_u8),
        _clamp_u8(lab_a_u8),
        _clamp_u8(lab_b_u8),
        _clamp_u8(symmetry_u8),
        _clamp_u8(sakuga_u8),
        _clamp_u8(impact_u8),
        _clamp_u8(unique_cadence_u8),
        _clamp_u8(flags_u8),
        int(fg_mask_u64) & _U64_MASK,
    )


def unpack_frame(buf: bytes | bytearray | memoryview, offset: int = 0) -> tuple:
    """Unpack a single 64-byte frame record into a 21-tuple."""
    return FRAME_STRUCT.unpack_from(buf, offset)


def pack_focal(
    eye_x: float,
    eye_y: float,
    eye_r: float,
    eye_circ: float,
    eye_elong: float,
    eye_angle: float,
    eye_dx: float,
    eye_dy: float,
    eye_l_u8: int,
    eye_a_u8: int,
    eye_b_u8: int,
    eye_contrast_u8: int,
    eye_compact_u8: int,
    bg_dark_u8: int,
    shape_class: int,
    focal_flags: int,
    eye_mask_u64: int,
) -> bytes:
    """Pack a single 48-byte Flow V5 focal-object record."""
    return FOCAL_STRUCT.pack(
        float(eye_x),
        float(eye_y),
        float(eye_r),
        float(eye_circ),
        float(eye_elong),
        float(eye_angle) % _PI,
        float(eye_dx),
        float(eye_dy),
        _clamp_u8(eye_l_u8),
        _clamp_u8(eye_a_u8),
        _clamp_u8(eye_b_u8),
        _clamp_u8(eye_contrast_u8),
        _clamp_u8(eye_compact_u8),
        _clamp_u8(bg_dark_u8),
        _clamp_u8(shape_class),
        _clamp_u8(focal_flags),
        int(eye_mask_u64) & _U64_MASK,
    )


def unpack_focal(buf: bytes | bytearray | memoryview, offset: int = 0) -> tuple:
    """Unpack a single 48-byte focal-object record into a 17-tuple."""
    return FOCAL_STRUCT.unpack_from(buf, offset)


def transform_focal(focal_tuple: tuple | None, flip: str) -> tuple | None:
    """Zero-copy geometric flip transform of a 17-element focal tuple."""
    if focal_tuple is None or flip == "identity":
        return focal_tuple
    if flip == "hflip":
        return (
            1.0 - focal_tuple[0],           # eye_x
            focal_tuple[1],                 # eye_y
            focal_tuple[2],                 # eye_r
            focal_tuple[3],                 # eye_circ
            focal_tuple[4],                 # eye_elong
            (_PI - focal_tuple[5]) % _PI,   # eye_angle
            -focal_tuple[6],                # eye_dx
            focal_tuple[7],                 # eye_dy
            focal_tuple[8],                 # eye_l
            focal_tuple[9],                 # eye_a
            focal_tuple[10],                # eye_b
            focal_tuple[11],                # eye_contrast
            focal_tuple[12],                # eye_compact
            focal_tuple[13],                # bg_dark
            focal_tuple[14],                # shape_class
            focal_tuple[15],                # focal_flags
            hflip_mask_u64(focal_tuple[16]),
        )
    if flip == "vflip":
        return (
            focal_tuple[0],
            1.0 - focal_tuple[1],
            focal_tuple[2],
            focal_tuple[3],
            focal_tuple[4],
            (_PI - focal_tuple[5]) % _PI,
            focal_tuple[6],
            -focal_tuple[7],
            focal_tuple[8],
            focal_tuple[9],
            focal_tuple[10],
            focal_tuple[11],
            focal_tuple[12],
            focal_tuple[13],
            focal_tuple[14],
            focal_tuple[15],
            vflip_mask_u64(focal_tuple[16]),
        )
    if flip == "rot180":
        return (
            1.0 - focal_tuple[0],
            1.0 - focal_tuple[1],
            focal_tuple[2],
            focal_tuple[3],
            focal_tuple[4],
            focal_tuple[5] % _PI,
            -focal_tuple[6],
            -focal_tuple[7],
            focal_tuple[8],
            focal_tuple[9],
            focal_tuple[10],
            focal_tuple[11],
            focal_tuple[12],
            focal_tuple[13],
            focal_tuple[14],
            focal_tuple[15],
            rot180_mask_u64(focal_tuple[16]),
        )
    raise ValueError(f"Unsupported flip mode: {flip!r}")


def transform_edge_grid(edge_bytes: bytes | None, flip: str) -> bytes | None:
    """Mirror a 16-byte 4x4 Sobel orientation bin grid (bins 0..7, 255=flat)."""
    if edge_bytes is None or len(edge_bytes) != EDGE_SIZE or flip == "identity":
        return edge_bytes
    out = bytearray(EDGE_SIZE)
    for r in range(4):
        for c in range(4):
            sr = (3 - r) if flip in ("vflip", "rot180") else r
            sc = (3 - c) if flip in ("hflip", "rot180") else c
            b = edge_bytes[sr * 4 + sc]
            if b < 8 and flip in ("hflip", "vflip"):
                b = (8 - b) % 8
            out[r * 4 + c] = b
    return bytes(out)


def edge_grid_similarity(e1: bytes | None, e2: bytes | None) -> float:
    """Pure-stdlib spatial Sobel orientation similarity in [0, 1] over shared active cells."""
    if e1 is None or e2 is None or len(e1) != EDGE_SIZE or len(e2) != EDGE_SIZE:
        return 0.0
    score_sum = 0.0
    shared = 0
    active1 = 0
    active2 = 0
    for b1, b2 in zip(e1, e2):
        ok1 = b1 < 8
        ok2 = b2 < 8
        if ok1:
            active1 += 1
        if ok2:
            active2 += 1
        if ok1 and ok2:
            shared += 1
            # Circular angular diff across 8 bins covering [0, pi)
            diff = abs(b1 - b2)
            diff = min(diff, 8 - diff)
            ang = diff * (_PI / 8.0)
            score_sum += 0.5 * (1.0 + math.cos(2.0 * ang))
    if shared == 0:
        return 0.0
    union = active1 + active2 - shared
    spatial_iou = shared / max(1.0, float(union))
    orient_agree = score_sum / float(shared)
    # Require both overlapping active cells AND aligned edge orientations
    return orient_agree * (0.45 + 0.55 * spatial_iou)


def is_available(dir_path: Path | str | None = None) -> bool:
    """Return True if all core ShotGraph V3 files exist in ``dir_path``."""
    base = Path(dir_path) if dir_path is not None else SHOTS_V3_DIR
    return (
        (base / "shots_v3_meta.json").is_file()
        and (base / "shots_v3_frames.bin").is_file()
        and (base / "shots_v3_emb.bin").is_file()
    )


def _norm_path_key(value: str | Path) -> str:
    s = str(value).replace("\\", "/").strip()
    return s.lower()


def _infer_pattern_class_from_shot(shot: dict[str, Any], frames: Sequence[tuple]) -> str:
    """Lightweight pattern label for virtual subclips_index.json browsing compatibility."""
    if shot.get("is_impact_bridge"):
        return "chaos"
    if not frames:
        return "static_acting"
    n = len(frames)
    tx = sum(f[F_BG_DX] for f in frames) / n
    ty = sum(f[F_BG_DY] for f in frames) / n
    sz = sum(f[F_BG_ZOOM] for f in frames) / n
    rt = sum(f[F_BG_ROT] for f in frames) / n
    if abs(rt) >= 0.22 and abs(rt) >= max(abs(sz), math.hypot(tx, ty)):
        return "roll_cw" if rt > 0 else "roll_ccw"
    if abs(sz) >= 0.22 and abs(sz) >= math.hypot(tx, ty):
        return "push_in" if sz > 0 else "pull_out"
    if math.hypot(tx, ty) >= 0.16:
        if abs(tx) >= 1.3 * abs(ty):
            return "pan_h_R" if tx < 0 else "pan_h_L"
        if abs(ty) >= 1.3 * abs(tx):
            return "tilt_v_D" if ty < 0 else "tilt_v_U"
        return "orbit_L" if tx < 0 else "orbit_R"
    fg_spd = sum(f[F_FG_SPEED] for f in frames) / n
    if fg_spd >= 0.35:
        return "tracking_chase"
    return "static_acting"


class ShotLibraryV3:
    """Fast pure-stdlib reader for ShotGraph V3 binary index files."""

    def __init__(
        self,
        meta: dict[str, Any],
        frames: list[tuple],
        embs: memoryview,
        dir_path: Path,
        focals: list[tuple] | None = None,
        edges: bytes | None = None,
    ) -> None:
        self._meta = meta
        self._shots: list[dict[str, Any]] = list(meta.get("shots") or ())
        self._impact_bridges: list[dict[str, Any]] = list(meta.get("impact_bridges") or ())
        self._frames = frames
        self._embs = embs
        self._dir_path = dir_path
        self._schema = int(meta.get("schema") or SHOTS_V3_SCHEMA)
        self._focals = focals
        self._edges = edges

    @classmethod
    def load(cls, dir_path: Path | str | None = None) -> "ShotLibraryV3":
        base = Path(dir_path) if dir_path is not None else SHOTS_V3_DIR
        meta_path = base / "shots_v3_meta.json"
        frames_path = base / "shots_v3_frames.bin"
        emb_path = base / "shots_v3_emb.bin"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        frames_raw = frames_path.read_bytes()
        frames = list(FRAME_STRUCT.iter_unpack(frames_raw))
        emb_raw = emb_path.read_bytes()
        if len(emb_raw) != len(frames) * EMB_DIM:
            raise ValueError(
                f"ShotLibraryV3 embedding size mismatch: {len(emb_raw)} != {len(frames) * EMB_DIM}"
            )
        focals = None
        edges = None
        focal_path = base / "shots_v4_focal.bin"
        edge_path = base / "shots_v4_edge.bin"
        if focal_path.is_file():
            f_raw = focal_path.read_bytes()
            if len(f_raw) == len(frames) * FOCAL_SIZE:
                focals = list(FOCAL_STRUCT.iter_unpack(f_raw))
        if edge_path.is_file():
            e_raw = edge_path.read_bytes()
            if len(e_raw) == len(frames) * EDGE_SIZE:
                edges = e_raw
        return cls(
            meta=meta, frames=frames, embs=memoryview(emb_raw),
            dir_path=base, focals=focals, edges=edges,
        )

    @property
    def has_focal(self) -> bool:
        return self._focals is not None and len(self._focals) == len(self._frames)

    def focal_at(self, global_idx: int) -> tuple | None:
        if self._focals is None or global_idx < 0 or global_idx >= len(self._focals):
            return None
        return self._focals[global_idx]

    def edge_at(self, global_idx: int) -> bytes | None:
        if self._edges is None or global_idx < 0:
            return None
        start = global_idx * EDGE_SIZE
        end = start + EDGE_SIZE
        if end > len(self._edges):
            return None
        return self._edges[start:end]

    @property
    def dir_path(self) -> Path:
        return self._dir_path

    @property
    def meta(self) -> dict[str, Any]:
        return self._meta

    @property
    def schema(self) -> int:
        return self._schema

    @property
    def shots(self) -> list[dict[str, Any]]:
        return self._shots

    @property
    def impact_bridges(self) -> list[dict[str, Any]]:
        return self._impact_bridges

    @property
    def frames(self) -> list[tuple]:
        return self._frames

    @property
    def embs(self) -> memoryview:
        return self._embs

    def frame_at(self, global_idx: int) -> tuple:
        return self._frames[global_idx]

    def emb_at(self, global_idx: int) -> bytes:
        start = global_idx * EMB_DIM
        return self._embs[start : start + EMB_DIM].tobytes()

    def shot_frames(self, shot: dict[str, Any]) -> list[tuple]:
        offset = int(shot.get("frame_offset") or 0)
        count = int(shot.get("frame_count") or 0)
        return self._frames[offset : offset + count]

    def shots_for_parents(self, allowed_paths_or_names: Iterable[str | Path]) -> list[dict[str, Any]]:
        allowed_norm = {_norm_path_key(x) for x in allowed_paths_or_names if x}
        allowed_names = {Path(str(x)).name.lower() for x in allowed_paths_or_names if x}
        out = []
        for s in self._shots:
            pp = _norm_path_key(s.get("parent_path") or "")
            pn = str(s.get("parent_name") or "").lower()
            pf = str(s.get("parent_folder") or "").replace("\\", "/").lower()
            if pp in allowed_norm or pn in allowed_names or pf in allowed_norm:
                out.append(s)
        return out

    def export_virtual_subclips_view(self) -> dict[str, Any]:
        """Return a ``subclips_index.json``-compatible dict (schema=8) for UI browsing."""
        subclips = []
        by_pat: dict[str, int] = {}
        world_names_raw = self._meta.get("palette_worlds") or {}
        if isinstance(world_names_raw, list):
            world_names = {str(i): str(n) for i, n in enumerate(world_names_raw)}
        else:
            world_names = {str(k): str(v) for k, v in world_names_raw.items()}
        for idx, s in enumerate(self._shots):
            fr = self.shot_frames(s)
            pat = _infer_pattern_class_from_shot(s, fr)
            by_pat[pat] = by_pat.get(pat, 0) + 1
            in_t = float(s.get("in_t") or 0.0)
            out_t = float(s.get("out_t") or in_t)
            dur = float(s.get("duration") or max(0.0, out_t - in_t))
            w_id = int(s.get("palette_world") or 0)
            w_name = str(s.get("palette_world_name") or world_names.get(str(w_id), PALETTE_WORLD_NAMES[w_id % len(PALETTE_WORLD_NAMES)]))
            empty_prob = float(s.get("empty_scenery_prob") or 0.0)
            is_empty = bool(s.get("is_empty_bg")) or (
                bool(fr) and sum(1 for f in fr if f[F_FLAGS] & FLAG_IS_EMPTY_BG) * 2 >= len(fr)
            )
            is_flow = (dur >= 0.40) and (not is_empty)
            h = int(s.get("height") or 0)
            res_tier = "1080p" if h >= 1000 else ("720p" if h >= 700 else "480p")
            luma_mean = (sum(f[F_LUMA] for f in fr) / len(fr) * (100.0 / 255.0)) if fr else 50.0
            sakuga = float(s.get("sakuga_score") or 0.0)
            subclips.append({
                "subclip_id": str(s.get("shot_id") or f"v3_{idx:05d}"),
                "schema": 8,
                "parent_path": str(s.get("parent_path") or ""),
                "parent_name": str(s.get("parent_name") or ""),
                "parent_folder": str(s.get("parent_folder") or ""),
                "width": int(s.get("width") or 0),
                "height": int(s.get("height") or 0),
                "fps": float(s.get("fps") or 24.0),
                "res_tier": res_tier,
                "in_t": round(in_t, 3),
                "out_t": round(out_t, 3),
                "duration": round(dur, 3),
                "apex_t": round(in_t + 0.5 * dur, 3),
                "pattern_class": pat,
                "is_flow_pool": is_flow,
                "is_impact_bridge": bool(s.get("is_impact_bridge")),
                "is_empty_bg": is_empty,
                "empty_scenery_prob": round(empty_prob, 3),
                "sakuga_coolness": round(sakuga, 3),
                "raw_coolness": round(sakuga, 3),
                "coolness_pct": round(sakuga * 100.0, 1),
                "action_tags": list(s.get("action_tags") or ()),
                "palette_world": w_id,
                "palette_world_name": w_name,
                "crop_box": s.get("crop_box"),
                "has_audio": bool(s.get("has_audio")),
                "has_text": bool(s.get("has_text")),
                "color": {"mean_L": round(luma_mean, 2)},
                "frame_offset": int(s.get("frame_offset") or 0),
                "frame_count": int(s.get("frame_count") or 0),
                "curated": str(s.get("parent_folder") or "").lower().startswith("flow_clips"),
                "is_dup": False,
                "source": "shots_v3",
            })
        flow_n = sum(1 for r in subclips if r["is_flow_pool"])
        return {
            "schema": 8,
            "source": "shots_v3",
            "shots_v3_schema": self._schema,
            "created_at": str(self._meta.get("created_at") or ""),
            "source_files": int(self._meta.get("source_files") or len({r["parent_path"] for r in subclips})),
            "subclip_count": len(subclips),
            "flow_pool_count": flow_n,
            "impact_bridge_count": len(self._impact_bridges),
            "pattern_classes_all": by_pat,
            "palette_worlds": world_names,
            "palette_world_adjacency": self._meta.get("palette_world_adjacency") or {},
            "subclips": subclips,
        }


__all__ = [
    "ACTION_TAG_LABELS",
    "DT",
    "EMB_DIM",
    "EMB_PATH",
    "FLAG_CAN_VFLIP",
    "FLAG_HAS_FACE_EYE",
    "FLAG_IS_EMPTY_BG",
    "FLAG_IS_FLASH",
    "FLAG_IS_HOLD",
    "FRAMES_PATH",
    "FRAME_SIZE",
    "FRAME_STRUCT",
    "F_BG_DX",
    "F_BG_DY",
    "F_BG_ROT",
    "F_BG_ZOOM",
    "F_DOM_ANGLE",
    "F_FG_CX",
    "F_FG_CY",
    "F_FG_DX",
    "F_FG_DY",
    "F_FG_MASK",
    "F_FG_SCALE",
    "F_FG_SPEED",
    "F_FLAGS",
    "F_IMPACT",
    "F_LAB_A",
    "F_LAB_B",
    "F_LINE_ANISO",
    "F_LUMA",
    "F_SAKUGA",
    "F_SYMMETRY",
    "F_UNIQUE_CADENCE",
    "META_PATH",
    "PALETTE_WORLD_NAMES",
    "PCA_PATH",
    "SAMPLE_FPS",
    "SHOTS_V3_DIR",
    "SHOTS_V3_SCHEMA",
    "SIGLIP_IDS_PATH",
    "SIGLIP_SHOT_PATH",
    "ShotLibraryV3",
    "VALID_FLIPS",
    "hflip_mask_u64",
    "int8_cos",
    "is_available",
    "mask_iou_u64",
    "pack_frame",
    "rot180_mask_u64",
    "transform_frame",
    "unpack_frame",
    "vflip_mask_u64",
]
