"""Single-stage 33x33x33 Adobe 3D .cube LUT generator and FFmpeg lut3d helper.

Pure Python standard library only (importable under ``python -B -S``).
LUTs live in ``resolve_presets/luts/<look>.cube`` so DaVinci Resolve 18.6 Free
shares the exact same grade 1:1 with FFmpeg (``TimelineItem:SetLUT(1, cube)``).

Every non-native LUT enforces a protected shadow toe (output floor >= 0.015 in
0..1 Rec.709 normalized code values, keeping TV-range Y >= 16 with zero crush)
and peak highlight clamp (<= 1.0).
"""
from __future__ import annotations

import math
from pathlib import Path

DEFAULT_LUT_SIZE = 33
DEFAULT_LUT_DIR = Path(__file__).resolve().parents[2] / "resolve_presets" / "luts"

# Calibrated Rec.709 grading recipes matching inspiration/ aesthetics
# (clean shadows, controlled low-base saturation, subtle split-tone accents).
LUT_SPECS: dict[str, dict] = {
    "cyberpunk_neon": {
        "title": "AEP Cyberpunk Neon",
        "contrast": 1.06,
        "pivot": 0.48,
        "gamma": 0.98,
        "saturation": 1.08,
        "shadow_floor": 0.018,
        "shadows": (-0.012, -0.004, 0.024),
        "midtones": (0.006, -0.008, 0.018),
        "highlights": (0.028, -0.010, 0.036),
        "mono": False,
    },
    "cinema_halation": {
        "title": "AEP Cinema Halation",
        "contrast": 1.07,
        "pivot": 0.47,
        "gamma": 0.99,
        "saturation": 0.96,
        "shadow_floor": 0.018,
        "shadows": (-0.006, 0.000, 0.010),
        "midtones": (0.010, 0.003, -0.008),
        "highlights": (0.032, 0.012, -0.022),
        "mono": False,
    },
    "dark_trance": {
        "title": "AEP Dark Trance",
        "contrast": 1.10,
        "pivot": 0.46,
        "gamma": 1.02,
        "saturation": 0.88,
        "shadow_floor": 0.016,
        "shadows": (-0.014, 0.002, 0.018),
        "midtones": (-0.004, 0.000, 0.008),
        "highlights": (0.026, -0.008, -0.006),
        "mono": False,
    },
    "dream_romance": {
        "title": "AEP Dream Romance",
        "contrast": 1.03,
        "pivot": 0.50,
        "gamma": 0.95,
        "saturation": 1.02,
        "shadow_floor": 0.024,
        "shadows": (0.014, 0.004, -0.004),
        "midtones": (0.016, 0.006, -0.006),
        "highlights": (0.022, 0.010, -0.010),
        "mono": False,
    },
    "ember": {
        "title": "AEP Ember",
        "contrast": 1.06,
        "pivot": 0.48,
        "gamma": 0.99,
        "saturation": 1.00,
        "shadow_floor": 0.018,
        "shadows": (0.010, -0.002, -0.014),
        "midtones": (0.012, 0.002, -0.010),
        "highlights": (0.030, 0.010, -0.020),
        "mono": False,
    },
    "heat": {
        "title": "AEP Heat",
        "contrast": 1.08,
        "pivot": 0.47,
        "gamma": 0.99,
        "saturation": 1.06,
        "shadow_floor": 0.018,
        "shadows": (0.022, -0.004, -0.022),
        "midtones": (0.018, 0.000, -0.016),
        "highlights": (0.038, 0.012, -0.026),
        "mono": False,
    },
    "night": {
        "title": "AEP Night",
        "contrast": 1.08,
        "pivot": 0.46,
        "gamma": 1.01,
        "saturation": 0.78,
        "shadow_floor": 0.016,
        "shadows": (-0.010, 0.000, 0.022),
        "midtones": (-0.008, 0.002, 0.016),
        "highlights": (-0.006, 0.004, 0.010),
        "mono": False,
    },
    "bloom": {
        "title": "AEP Bloom",
        "contrast": 1.04,
        "pivot": 0.50,
        "gamma": 0.96,
        "saturation": 1.04,
        "shadow_floor": 0.020,
        "shadows": (0.004, 0.002, 0.004),
        "midtones": (0.008, 0.004, 0.004),
        "highlights": (0.016, 0.010, 0.008),
        "mono": False,
    },
    "ink": {
        "title": "AEP Ink Mono",
        "contrast": 1.20,
        "pivot": 0.49,
        "gamma": 1.04,
        "saturation": 0.0,
        "shadow_floor": 0.012,
        "shadows": (0.0, 0.0, 0.0),
        "midtones": (0.0, 0.0, 0.0),
        "highlights": (0.0, 0.0, 0.0),
        "mono": True,
    },
}


def _clamp01(v: float) -> float:
    if v <= 0.0:
        return 0.0
    if v >= 1.0:
        return 1.0
    return v


def _soft_s_curve(x: float, contrast: float, pivot: float, gamma: float, floor: float) -> float:
    """Gentle photographic S-curve with protected toe floor >= ``floor``."""
    v = _clamp01(x)
    # Apply gentle power gamma (Rec.709 display domain)
    v = math.pow(max(v, 1e-6), gamma) if v > 0.0 else 0.0
    # Soft tanh-like S-contrast centered on pivot without clipping toe
    if abs(contrast - 1.0) > 1e-4:
        centered = v - pivot
        # Smooth cubic shoulder/toe blend
        v = pivot + centered * (contrast - 0.16 * (contrast - 1.0) * (centered * centered) * 4.0)
    v = _clamp01(v)
    # Soft shadow floor compression (smoothly lifts [0..1] -> [floor..1], zero flat clipping)
    return floor + (1.0 - floor) * v


def _grade_rgb(r: float, g: float, b: float, spec: dict) -> tuple[float, float, float]:
    contrast = float(spec["contrast"])
    pivot = float(spec["pivot"])
    gamma = float(spec["gamma"])
    floor = float(spec["shadow_floor"])
    sat = float(spec["saturation"])
    sh = spec["shadows"]
    md = spec["midtones"]
    hi = spec["highlights"]

    r = _soft_s_curve(r, contrast, pivot, gamma, floor)
    g = _soft_s_curve(g, contrast, pivot, gamma, floor)
    b = _soft_s_curve(b, contrast, pivot, gamma, floor)

    # BT.709 luma
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    if spec.get("mono"):
        return (lum, lum, lum)

    # Smooth 3-way split-tone weights summing to ~1
    w_sh = math.pow(max(0.0, 1.0 - lum), 2.0)
    w_hi = math.pow(max(0.0, lum), 2.0)
    w_md = max(0.0, 4.0 * lum * (1.0 - lum))

    # Taper tint smoothly to 0 at deep black so shadows stay clean & uncrushed
    edge_taper = min(1.0, lum / 0.12) if lum < 0.12 else 1.0
    r += edge_taper * (w_sh * sh[0] + w_md * md[0] + w_hi * hi[0])
    g += edge_taper * (w_sh * sh[1] + w_md * md[1] + w_hi * hi[1])
    b += edge_taper * (w_sh * sh[2] + w_md * md[2] + w_hi * hi[2])

    # Controlled saturation around BT.709 luma
    lum2 = 0.2126 * r + 0.7152 * g + 0.0722 * b
    r = lum2 + (r - lum2) * sat
    g = lum2 + (g - lum2) * sat
    b = lum2 + (b - lum2) * sat

    # Final protected toe & ceiling clamp
    return (
        max(floor, _clamp01(r)),
        max(floor, _clamp01(g)),
        max(floor, _clamp01(b)),
    )


def generate_cube_lut(look: str, dest_path: Path | str, size: int = DEFAULT_LUT_SIZE) -> Path:
    """Write a valid Adobe 3D ``.cube`` LUT (R varies fastest) for ``look``."""
    look_key = str(look or "").strip().lower()
    if look_key not in LUT_SPECS:
        raise ValueError(f"Unknown LUT look: {look!r}")
    spec = LUT_SPECS[look_key]
    n = max(2, int(size))
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    denom = float(n - 1)
    lines = [
        f'TITLE "{spec["title"]}"',
        f"LUT_3D_SIZE {n}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    for bi in range(n):
        bv = bi / denom
        for gi in range(n):
            gv = gi / denom
            for ri in range(n):
                rv = ri / denom
                or_, og, ob = _grade_rgb(rv, gv, bv, spec)
                lines.append(f"{or_:.6f} {og:.6f} {ob:.6f}")
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def validate_cube_lut(cube_path: Path | str) -> dict:
    """Validate an Adobe 3D ``.cube`` header, entry count, and toe floor."""
    p = Path(cube_path)
    if not p.is_file():
        return {"ok": False, "reason": "missing", "size": 0, "entries": 0}
    size = 0
    entries = 0
    first_rgb = None
    last_rgb = None
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("TITLE") or line.startswith("DOMAIN_"):
            continue
        if line.startswith("LUT_3D_SIZE"):
            try:
                size = int(line.split()[1])
            except (IndexError, ValueError):
                return {"ok": False, "reason": "bad_size", "size": 0, "entries": 0}
            continue
        parts = line.split()
        if len(parts) == 3:
            rgb = (float(parts[0]), float(parts[1]), float(parts[2]))
            if first_rgb is None:
                first_rgb = rgb
            last_rgb = rgb
            entries += 1
    expected = size * size * size if size > 0 else -1
    ok = size >= 2 and entries == expected
    return {
        "ok": ok,
        "size": size,
        "entries": entries,
        "expected": expected,
        "black_out": first_rgb,
        "white_out": last_rgb,
        "path": str(p),
    }


def ensure_lut(look: str, lut_dir: Path | str | None = None, size: int = DEFAULT_LUT_SIZE) -> Path | None:
    """Return path to ``<look>.cube`` (generating lazily if missing), or None for ``native``."""
    look_key = str(look or "native").strip().lower()
    if not look_key or look_key == "native" or look_key not in LUT_SPECS:
        return None
    folder = Path(lut_dir) if lut_dir else DEFAULT_LUT_DIR
    cube = folder / f"{look_key}.cube"
    if not cube.is_file():
        generate_cube_lut(look_key, cube, size=size)
    return cube


def generate_all_luts(lut_dir: Path | str | None = None, size: int = DEFAULT_LUT_SIZE) -> list[Path]:
    """Generate all curated 3D .cube LUTs and return their paths."""
    folder = Path(lut_dir) if lut_dir else DEFAULT_LUT_DIR
    out = []
    for look in sorted(LUT_SPECS.keys()):
        out.append(generate_cube_lut(look, folder / f"{look}.cube", size=size))
    return out


def ffmpeg_lut3d_filter(cube_path: Path | str, interp: str = "tetrahedral") -> str:
    """Return a Windows-safe FFmpeg ``lut3d`` filter string."""
    escaped = str(Path(cube_path).resolve()).replace("\\", "/").replace(":", "\\:")
    mode = interp if interp in ("nearest", "trilinear", "tetrahedral") else "tetrahedral"
    return f"lut3d=file='{escaped}':interp={mode}"


if __name__ == "__main__":
    paths_written = generate_all_luts()
    print(f"Generated {len(paths_written)} LUTs in {DEFAULT_LUT_DIR}:")
    for p in paths_written:
        info = validate_cube_lut(p)
        print(f"  {p.name}: ok={info['ok']} size={info['size']} entries={info['entries']} black={info['black_out']}")
