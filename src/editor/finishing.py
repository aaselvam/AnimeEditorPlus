"""Phase 6: Cohesive Adjustment Clip finishing layer and cinema polish.

Pure Python standard library only. Runs as:
  1. Stage A: gentle per-shot pre-normalization from cached motion.json stats.
  2. Stage B: multi-node Adjustment Clip look (curves S-curve, split-tone
     colorbalance, downscaled highlight halation/bloom, lineart unsharp, fine
     grain, subtle vignette).
  3. Stage C: beat-reactive micro-exposure drop pulse and static 2.35:1 or
     per-frame dynamic cinema letterbox bars.
  4. Single linear O(N) FFmpeg pass over the concatenated master video.
"""
from pathlib import Path

FRAMINGS = ("auto", "full", "cinema_235", "dynamic")
FX_INTENSITIES = ("subtle", "balanced", "bold")
INTENSITY_SCALES = {
    "subtle": 0.55,
    "balanced": 1.0,
    "bold": 1.38,
}

# Exact 2.35:1 bar height at 1080p (1920 x 816 active picture).
_BAR_235_1080 = 132
# Tighter 2.65:1 tension bars at 1080p (1920 x 724 active picture).
_BAR_265_1080 = 178

# Curated Adjustment Clip looks + upgraded legacy looks (preserving identities).
ADJUSTMENT_LOOKS = {
    "native": {
        "bloom_brightness": 0.0,
        "bloom_contrast": 1.0,
        "bloom_sigma": 0.0,
        "bloom_opacity": 0.0,
        "bloom_tint": (0.0, 0.0, 0.0),
        "curves_preset": "",
        "colorbalance": "",
        "contrast": 1.0,
        "saturation": 1.0,
        "gamma": 1.0,
        "brightness": 0.0,
        "sharpen": 0.0,
        "grain": 0,
        "vignette_angle": 0.0,
    },
    # --- New cinematic looks (calibrated: no crushed blacks, readable skies/shadows) ---
    "cyberpunk_neon": {
        "bloom_brightness": -0.48,
        "bloom_contrast": 2.15,
        "bloom_sigma": 22.0,
        "bloom_opacity": 0.34,
        "bloom_tint": (0.24, -0.06, 0.22),
        "curves_preset": "0/0.063 0.20/0.21 0.50/0.52 0.78/0.84 1/1",
        "colorbalance": "rs=-0.03:gs=-0.01:bs=0.06:rm=0.02:gm=-0.02:bm=0.05:rh=0.10:gh=-0.03:bh=0.12",
        "contrast": 1.06,
        "saturation": 1.14,
        "gamma": 1.02,
        "brightness": 0.0,
        "sharpen": 0.45,
        "grain": 3,
        "vignette_angle": 0.22,
    },
    "cinema_halation": {
        "bloom_brightness": -0.50,
        "bloom_contrast": 2.20,
        "bloom_sigma": 20.0,
        "bloom_opacity": 0.32,
        "bloom_tint": (0.26, 0.08, -0.14),
        "curves_preset": "0/0.063 0.25/0.25 0.50/0.52 0.75/0.80 1/1",
        "colorbalance": "rs=0.02:gs=-0.01:bs=-0.04:rm=0.03:gm=0.01:bm=-0.03:rh=0.10:gh=0.03:bh=-0.08",
        "contrast": 1.06,
        "saturation": 1.06,
        "gamma": 1.00,
        "brightness": 0.0,
        "sharpen": 0.38,
        "grain": 3,
        "vignette_angle": 0.24,
    },
    "dark_trance": {
        "bloom_brightness": -0.52,
        "bloom_contrast": 2.30,
        "bloom_sigma": 18.0,
        "bloom_opacity": 0.30,
        "bloom_tint": (0.22, -0.04, -0.03),
        "curves_preset": "0/0.063 0.22/0.20 0.50/0.49 0.76/0.82 1/1",
        "colorbalance": "rs=-0.04:gs=0.01:bs=0.05:rm=-0.01:gm=0.00:bm=0.02:rh=0.08:gh=-0.02:bh=-0.01",
        "contrast": 1.10,
        "saturation": 0.94,
        "gamma": 0.97,
        "brightness": 0.0,
        "sharpen": 0.45,
        "grain": 4,
        "vignette_angle": 0.28,
    },
    "dream_romance": {
        "bloom_brightness": -0.46,
        "bloom_contrast": 2.05,
        "bloom_sigma": 24.0,
        "bloom_opacity": 0.36,
        "bloom_tint": (0.20, 0.08, -0.04),
        "curves_preset": "0/0.063 0.25/0.28 0.50/0.54 0.75/0.80 1/0.99",
        "colorbalance": "rs=0.05:gs=0.01:bs=-0.02:rm=0.05:gm=0.02:bm=-0.02:rh=0.08:gh=0.04:bh=-0.03",
        "contrast": 1.04,
        "saturation": 1.08,
        "gamma": 1.04,
        "brightness": 0.01,
        "sharpen": 0.25,
        "grain": 2,
        "vignette_angle": 0.18,
    },
    # --- Upgraded legacy looks (exact identities preserved, non-crushing) ---
    "ember": {
        "bloom_brightness": -0.52,
        "bloom_contrast": 2.20,
        "bloom_sigma": 18.0,
        "bloom_opacity": 0.26,
        "bloom_tint": (0.22, 0.06, -0.12),
        "curves_preset": "0/0.063 0.25/0.25 0.50/0.52 0.75/0.80 1/1",
        "colorbalance": "rs=0.04:gs=-0.01:bs=-0.05:rm=0.03:bm=-0.03:rh=0.09:gh=0.03:bh=-0.06",
        "contrast": 1.06,
        "saturation": 1.06,
        "gamma": 1.00,
        "brightness": 0.0,
        "sharpen": 0.35,
        "grain": 3,
        "vignette_angle": 0.22,
    },
    "ink": {
        "bloom_brightness": -0.54,
        "bloom_contrast": 2.40,
        "bloom_sigma": 16.0,
        "bloom_opacity": 0.28,
        "bloom_tint": (0.0, 0.0, 0.0),
        "curves_preset": "0/0.063 0.28/0.22 0.50/0.52 0.72/0.86 1/1",
        "colorbalance": "",
        "contrast": 1.22,
        "saturation": 0.0,
        "gamma": 0.94,
        "brightness": 0.0,
        "sharpen": 0.55,
        "grain": 3,
        "vignette_angle": 0.28,
    },
    "heat": {
        "bloom_brightness": -0.48,
        "bloom_contrast": 2.15,
        "bloom_sigma": 20.0,
        "bloom_opacity": 0.32,
        "bloom_tint": (0.28, 0.07, -0.14),
        "curves_preset": "0/0.063 0.24/0.23 0.50/0.52 0.74/0.82 1/1",
        "colorbalance": "rs=0.09:gs=-0.02:bs=-0.08:rm=0.06:bm=-0.05:rh=0.14:gh=0.03:bh=-0.08",
        "contrast": 1.08,
        "saturation": 1.14,
        "gamma": 1.00,
        "brightness": 0.0,
        "sharpen": 0.38,
        "grain": 3,
        "vignette_angle": 0.22,
    },
    "night": {
        "bloom_brightness": -0.52,
        "bloom_contrast": 2.25,
        "bloom_sigma": 18.0,
        "bloom_opacity": 0.24,
        "bloom_tint": (-0.05, 0.02, 0.16),
        "curves_preset": "0/0.063 0.25/0.23 0.50/0.49 0.75/0.78 1/1",
        "colorbalance": "rs=-0.03:bs=0.06:rm=-0.02:bm=0.04:rh=-0.02:bh=0.02",
        "contrast": 1.10,
        "saturation": 0.80,
        "gamma": 0.96,
        "brightness": 0.0,
        "sharpen": 0.38,
        "grain": 3,
        "vignette_angle": 0.26,
    },
    "bloom": {
        "bloom_brightness": -0.44,
        "bloom_contrast": 2.00,
        "bloom_sigma": 24.0,
        "bloom_opacity": 0.36,
        "bloom_tint": (0.12, 0.08, 0.06),
        "curves_preset": "0/0.063 0.25/0.26 0.50/0.53 0.75/0.81 1/1",
        "colorbalance": "rh=0.04:gh=0.02:bh=0.02",
        "contrast": 1.05,
        "saturation": 1.10,
        "gamma": 1.03,
        "brightness": 0.01,
        "sharpen": 0.45,
        "grain": 2,
        "vignette_angle": 0.0,
    },
}

_STYLE_DEFAULT_LOOK = {
    "flow": "ember",
    "ink": "ink",
    "leak": "heat",
    "zoom": "night",
    "whip": "bloom",
    "mix": "ember",
}

_LOOK_KEYWORDS = (
    ("cyberpunk_neon", ("cyberpunk", "neon", "edgerunner", "synthwave", "electric", "hologram", "sci-fi", "scifi", "magenta", "nightclub")),
    ("dream_romance", ("romance", "romantic", "love", "kiss", "dream", "dreamy", "pastel", "sunset", "tender", "nostalg", "gentle", "soft")),
    ("dark_trance", ("trance", "horror", "villain", "psycho", "blood", "crimson", "moody", "shadow", "grim", "obsidian", "menac", "dark")),
    ("ink", ("monochrome", "black and white", "black-and-white", "manga", "noir", "grayscale", "ink")),
    ("cinema_halation", ("halation", "cinema", "cinematic", "amber", "golden", "fire", "flame", "blade", "epic", "battle", "war", "film")),
)

_TIGHT_ROLES = {"build", "breather", "tension", "intro", "riser", "quiet", "outro", "setup", "calm"}
_OPEN_ROLES = {"climax", "drop", "peak", "chorus", "payoff", "release"}
_ACTION_ROLES = {"flurry", "action", "burst", "drive", "rush", "montage"}


def _clamp(value, lo, hi):
    return lo if value < lo else (hi if value > hi else value)


def _as_float(value):
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num != num or num in (float("inf"), float("-inf")):
        return None
    return num


def _even(value):
    n = int(round(value))
    return n if n % 2 == 0 else n + 1


def _percentile(sorted_vals, pct):
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * pct
    lo = int(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def compute_clip_stats(samples):
    """Compute mean luma, contrast p50, and mean RGB from cached motion.json samples."""
    if not samples:
        return None
    lumas = []
    contrasts = []
    rs = []
    gs = []
    bs = []
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        src = sample.get("look") if isinstance(sample.get("look"), dict) else sample
        y = _as_float(src.get("y"))
        if y is None:
            continue
        lumas.append(_clamp(y, 0.0, 255.0))
        c = _as_float(src.get("contrast"))
        if c is not None and c >= 0.0:
            contrasts.append(c)
        r = _as_float(src.get("r"))
        g = _as_float(src.get("g"))
        b = _as_float(src.get("b"))
        if r is not None and g is not None and b is not None:
            rs.append(_clamp(r, 0.0, 255.0))
            gs.append(_clamp(g, 0.0, 255.0))
            bs.append(_clamp(b, 0.0, 255.0))
    if not lumas:
        return None
    mean_luma = sum(lumas) / len(lumas)
    lumas_sorted = sorted(lumas)
    contrasts_sorted = sorted(contrasts)
    contrast_p50 = _percentile(contrasts_sorted, 0.5) if contrasts_sorted else 0.0
    if rs:
        mean_r = sum(rs) / len(rs)
        mean_g = sum(gs) / len(gs)
        mean_b = sum(bs) / len(bs)
    else:
        mean_r = mean_g = mean_b = mean_luma
    return {
        "mean_luma": round(mean_luma, 2),
        "luma_p10": round(_percentile(lumas_sorted, 0.1), 2),
        "luma_p90": round(_percentile(lumas_sorted, 0.9), 2),
        "contrast_p50": round(contrast_p50, 2),
        "r": round(mean_r, 2),
        "g": round(mean_g, 2),
        "b": round(mean_b, 2),
        "mean_rgb": (round(mean_r, 2), round(mean_g, 2), round(mean_b, 2)),
        "sat": round(max(mean_r, mean_g, mean_b) - min(mean_r, mean_g, mean_b), 2),
        "count": len(lumas),
    }


_LOOK_GAMUT = {
    "native": {"luma": 112.0, "contrast": 48.0, "sat": 1.00, "black": 0.063, "white": 1.00, "gamma": 1.00},
    "ember": {"luma": 110.0, "contrast": 48.0, "sat": 1.04, "black": 0.063, "white": 1.00, "gamma": 1.00},
    "ink": {"luma": 106.0, "contrast": 54.0, "sat": 0.00, "black": 0.063, "white": 1.00, "gamma": 0.97},
    "heat": {"luma": 110.0, "contrast": 48.0, "sat": 1.08, "black": 0.063, "white": 1.00, "gamma": 1.00},
    "night": {"luma": 100.0, "contrast": 50.0, "sat": 0.85, "black": 0.063, "white": 1.00, "gamma": 0.98},
    "bloom": {"luma": 116.0, "contrast": 46.0, "sat": 1.06, "black": 0.063, "white": 1.00, "gamma": 1.02},
    "cyberpunk_neon": {"luma": 108.0, "contrast": 48.0, "sat": 1.10, "black": 0.063, "white": 1.00, "gamma": 1.00},
    "cinema_halation": {"luma": 110.0, "contrast": 48.0, "sat": 1.04, "black": 0.063, "white": 1.00, "gamma": 1.00},
    "dark_trance": {"luma": 102.0, "contrast": 50.0, "sat": 0.94, "black": 0.063, "white": 1.00, "gamma": 0.98},
    "dream_romance": {"luma": 118.0, "contrast": 44.0, "sat": 1.04, "black": 0.063, "white": 1.00, "gamma": 1.03},
}

# Explicit BT.601 -> BT.709 matrix helper for untagged SD anime clips (<720p).
TV_BT709_SCALE = "scale=in_range=tv:out_range=tv:in_color_matrix=bt709:out_color_matrix=bt709"
TV_BT601_TO_709_SCALE = "scale=in_range=tv:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709"


def input_matrix_filter(height, color_space=None):
    """Return explicit TV-range matrix conversion filter for SD (BT.601) vs HD (BT.709)."""
    cs = str(color_space or "").strip().lower()
    try:
        h = int(height or 0)
    except (TypeError, ValueError):
        h = 0
    if cs in {"bt470bg", "smpte170m", "bt601"} or (0 < h < 720 and cs != "bt709"):
        return TV_BT601_TO_709_SCALE
    return TV_BT709_SCALE


def shot_normalize_filter(stats, target_luma=112.0, target_contrast=48.0, look=None, neighbor_luma=None):
    """Gentle non-crushing shot normalizer using relative +-2 neighbor smoothing (+-15 Y clamp).

    Preserves the TV-range shadow toe (Y >= 16) and peak white (white_out=1.0) so Stage A
    never double-darkens or clips dark anime skies/silhouettes.
    """
    if not isinstance(stats, dict):
        return ""
    mean_luma = _as_float(stats.get("mean_luma"))
    if mean_luma is None:
        return ""
    gamut = _LOOK_GAMUT.get(str(look or "native").strip().lower(), _LOOK_GAMUT["native"])
    n_luma = _as_float(neighbor_luma)
    if n_luma is not None:
        # Relative temporal smoothing toward rolling +-2 neighbor median, strictly clamped to +-15 Y.
        delta_y = _clamp(n_luma - mean_luma, -15.0, 15.0)
        luma_err = delta_y / 255.0
        brightness = _clamp(luma_err * 0.50, -0.059, 0.059)
        gamma = _clamp(1.0 + luma_err * 0.65, 0.93, 1.07)
    else:
        tgt_luma = float(gamut["luma"] if look else target_luma)
        delta_y = _clamp(tgt_luma - mean_luma, -15.0, 15.0)
        luma_err = delta_y / 255.0
        brightness = _clamp(luma_err * 0.50, -0.059, 0.059)
        gamma = _clamp(1.0 + luma_err * 0.65, 0.93, 1.07)

    tgt_contrast = float(gamut["contrast"] if look else target_contrast)
    contrast_p50 = _as_float(stats.get("contrast_p50"))
    contrast = 1.0
    if contrast_p50 is not None and contrast_p50 > 0.0:
        ratio = tgt_contrast / max(8.0, contrast_p50)
        contrast = _clamp(1.0 + (ratio - 1.0) * 0.18, 0.92, 1.08)

    sat_now = _as_float(stats.get("sat"))
    sat = float(gamut["sat"]) if n_luma is None else 1.0
    if sat_now is not None and sat_now > 1.0 and n_luma is None:
        sat = _clamp(sat * (42.0 / max(18.0, sat_now)), 0.0 if sat <= 0.01 else 0.78, 1.18)

    parts = []
    # Protect TV-range black floor (Y >= 16) with zero black-crush clipping (no p10*0.55 input clip).
    luma_p90 = _as_float(stats.get("luma_p90"))
    white_in = 1.0
    if luma_p90 is not None and luma_p90 > 235.0:
        white_in = _clamp(luma_p90 / 255.0, 0.92, 1.0)
    black_out = float(gamut["black"])
    if white_in <= 0.985 or (n_luma is None and black_out >= 0.012):
        parts.append(
            "colorlevels="
            "rimin=0.000:gimin=0.000:bimin=0.000:"
            f"rimax={white_in:.3f}:gimax={white_in:.3f}:bimax={white_in:.3f}:"
            f"romin={black_out:.3f}:gomin={black_out:.3f}:bomin={black_out:.3f}:"
            "romax=1.000:gomax=1.000:bomax=1.000"
        )

    eq_items = []
    if abs(contrast - 1.0) >= 0.02:
        eq_items.append(f"contrast={contrast:.3f}")
    if abs(brightness) >= 0.008:
        eq_items.append(f"brightness={brightness:.3f}")
    if abs(gamma - 1.0) >= 0.015:
        eq_items.append(f"gamma={gamma:.3f}")
    if abs(sat - 1.0) >= 0.03:
        eq_items.append(f"saturation={sat:.3f}")
    if eq_items:
        parts.append("eq=" + ":".join(eq_items))

    rgb = stats.get("mean_rgb")
    if isinstance(rgb, (list, tuple)) and len(rgb) == 3:
        r, g, b = (_as_float(rgb[0]), _as_float(rgb[1]), _as_float(rgb[2]))
    else:
        r, g, b = (_as_float(stats.get("r")), _as_float(stats.get("g")), _as_float(stats.get("b")))
    if r is not None and g is not None and b is not None:
        avg = (r + g + b) / 3.0
        max_dev = max(abs(r - avg), abs(g - avg), abs(b - avg))
        if avg > 15.0 and max_dev > 16.0:
            rm = _clamp((avg - r) / 255.0 * 0.25, -0.06, 0.06)
            gm = _clamp((avg - g) / 255.0 * 0.25, -0.06, 0.06)
            bm = _clamp((avg - b) / 255.0 * 0.25, -0.06, 0.06)
            if max(abs(rm), abs(gm), abs(bm)) >= 0.018:
                parts.append(f"colorbalance=rm={rm:.3f}:gm={gm:.3f}:bm={bm:.3f}")

    return ",".join(parts)


def _phrase_bar_target(phrase, tight_bar, cinema_bar, mid_bar, action_bar):
    if not isinstance(phrase, dict):
        return mid_bar
    label = " ".join(
        str(phrase.get(k) or "").lower()
        for k in ("mode", "role", "kind", "label", "tag", "mood")
    )
    tokens = set(label.replace("-", " ").replace("_", " ").split())
    if tokens & _OPEN_ROLES or phrase.get("is_climax") or phrase.get("is_drop"):
        # Explosion drop snaps open to 16:9 (or cinema 2.35 if energy is only moderate).
        energy = _as_float(phrase.get("energy"))
        if energy is not None and energy < 0.72 and not phrase.get("is_drop"):
            return cinema_bar
        return 0
    if (
        tokens & _TIGHT_ROLES
        or phrase.get("has_riser")
        or "eye" in tokens
        or phrase.get("eye_match")
        or ("montage" in tokens and "eye" in label)
    ):
        return tight_bar
    if tokens & _ACTION_ROLES:
        return action_bar
    energy = _as_float(phrase.get("energy"))
    if energy is not None and 0.0 <= energy <= 1.0:
        if energy >= 0.78:
            return 0
        if energy >= 0.56:
            return cinema_bar
        if energy <= 0.38:
            return tight_bar
    return cinema_bar


def _piecewise_linear_expr(keyframes):
    """Build a comma-free FFmpeg piecewise-linear expression in `t` using abs()."""
    if not keyframes:
        return "0"
    if len(keyframes) == 1:
        return f"{int(keyframes[0][1])}"
    terms = [f"{keyframes[0][1]:.2f}"]
    for i in range(len(keyframes) - 1):
        t0, h0 = keyframes[i]
        t1, h1 = keyframes[i + 1]
        dh = h1 - h0
        dt = t1 - t0
        if abs(dh) < 0.01 or dt <= 0.001:
            continue
        two_dt = 2.0 * dt
        terms.append(
            f"({dh:+.2f})*((abs(t-{t0:.3f})-abs(t-{t1:.3f})+{dt:.3f})/{two_dt:.3f})"
        )
    return "+".join(terms) if len(terms) > 1 else f"{int(round(keyframes[0][1]))}"


def letterbox_bars_expr(framing, duration, phrases=None, climax=None, height=1080):
    """Return (bar_expr_or_int, bar_plan) for full, cinema_235, or dynamic framing.

    For `dynamic`, returns a comma-free per-frame FFmpeg height expression intended
    for `color=black + overlay=y=...:eval=frame` (FFmpeg 7.0.1 safe).
    """
    dur = max(0.5, float(duration or 0.0))
    h = max(2, int(height or 1080))
    mode = str(framing or "full").strip().lower()
    full_bar = _BAR_235_1080 if h == 1080 else _even(h * _BAR_235_1080 / 1080.0)

    if mode == "cinema_235":
        return full_bar, {
            "mode": "cinema_235",
            "bar_px": full_bar,
            "max_bar_px": full_bar,
            "min_bar_px": full_bar,
            "keyframes": [(0.0, full_bar), (round(dur, 3), full_bar)],
        }

    if mode != "dynamic":
        return 0, {
            "mode": "full",
            "bar_px": 0,
            "max_bar_px": 0,
            "min_bar_px": 0,
            "keyframes": [],
        }

    tight_bar = _BAR_265_1080 if h == 1080 else _even(h * _BAR_265_1080 / 1080.0)
    cinema_bar = full_bar
    mid_bar = cinema_bar
    action_bar = _even(h * 48.0 / 1080.0)
    ramp_s = min(0.55, max(0.18, dur * 0.06))

    segments = []
    if phrases:
        for ph in phrases:
            if not isinstance(ph, dict):
                continue
            s = _as_float(ph.get("start"))
            e = _as_float(ph.get("end"))
            if s is None or e is None or e <= s:
                continue
            s = _clamp(s, 0.0, dur)
            e = _clamp(e, 0.0, dur)
            if e <= s:
                continue
            target = _phrase_bar_target(ph, tight_bar, cinema_bar, mid_bar, action_bar)
            segments.append((s, e, target))
        segments.sort(key=lambda item: item[0])

    if not segments:
        # Classic dramatic tension -> climax opening -> closing frame arc.
        t_open_start = round(dur * 0.28, 3)
        t_open_end = round(dur * 0.78, 3)
        segments = [
            (0.0, t_open_start, tight_bar),
            (t_open_start, t_open_end, 0),
            (t_open_end, dur, cinema_bar),
        ]

    # Optionally carve out an explicit climax opening window.
    if isinstance(climax, dict):
        cs = _as_float(climax.get("start"))
        ce = _as_float(climax.get("end"))
        peak = _as_float(climax.get("peak_at"))
        if peak is not None and (cs is None or ce is None):
            cs = max(0.0, peak - 0.15)
            ce = min(dur, peak + max(1.5, dur * 0.25))
        if cs is not None and ce is not None and ce > cs:
            cs = _clamp(cs, 0.0, dur)
            ce = _clamp(ce, 0.0, dur)
            updated = []
            for s, e, target in segments:
                if e <= cs or s >= ce:
                    updated.append((s, e, target))
                    continue
                if s < cs:
                    updated.append((s, cs, target))
                if e > ce:
                    updated.append((ce, e, target))
            updated.append((cs, ce, 0))
            updated.sort(key=lambda item: item[0])
            segments = updated

    # Coalesce adjacent segments with identical bar heights.
    merged = []
    for s, e, target in segments:
        if merged and merged[-1][2] == target and abs(s - merged[-1][1]) < 0.08:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e), target)
        else:
            merged.append((s, e, target))

    # Cap total transitions so the filter expression stays compact.
    if len(merged) > 10:
        last = merged[-1]
        step = (len(merged) - 1) / 9.0
        picked = [merged[min(len(merged) - 1, int(round(i * step)))] for i in range(9)]
        if picked[-1] != last:
            picked.append(last)
        merged = picked

    keyframes = [(0.0, merged[0][2])]
    for i in range(1, len(merged)):
        prev_h = merged[i - 1][2]
        seg_s, seg_e, curr_h = merged[i]
        if curr_h == prev_h:
            continue
        r = min(ramp_s, max(0.15, (seg_e - seg_s) * 0.45))
        t_start = max(keyframes[-1][0] + 0.05, seg_s - r * 0.35)
        t_end = min(dur, max(t_start + 0.12, seg_s + r * 0.65))
        if t_start > keyframes[-1][0] + 0.02:
            keyframes.append((round(t_start, 3), prev_h))
        keyframes.append((round(t_end, 3), curr_h))
    if keyframes[-1][0] < dur:
        keyframes.append((round(dur, 3), keyframes[-1][1]))

    expr = _piecewise_linear_expr(keyframes)
    heights = [k[1] for k in keyframes]
    return expr, {
        "mode": "dynamic",
        "bar_px": max(heights),
        "max_bar_px": max(full_bar, tight_bar),
        "min_bar_px": min(heights),
        "tight_bar_px": tight_bar,
        "cinema_bar_px": cinema_bar,
        "keyframes": keyframes,
        "expr": expr,
    }


def window_drops(drops, start, duration):
    """Convert song-absolute drop times into the selected edit window."""
    start = float(start or 0.0)
    duration = float(duration or 0.0)
    local = []
    for entry in drops or ():
        if isinstance(entry, dict):
            t = _as_float(entry.get("t", entry.get("time")))
            strength = entry.get("strength", entry.get("score", 1.0))
        elif isinstance(entry, (list, tuple)) and entry:
            t = _as_float(entry[0])
            strength = entry[1] if len(entry) > 1 else 1.0
        else:
            t = _as_float(entry)
            strength = 1.0
        if t is None:
            continue
        rel = t - start
        if 0.0 <= rel < duration:
            local.append((round(rel, 3), strength))
    return local


def _normalize_drops(drops, duration, max_windows=12):
    if not drops:
        return []
    raw = []
    for entry in drops:
        if isinstance(entry, dict):
            t = _as_float(entry.get("t", entry.get("time")))
        elif isinstance(entry, (list, tuple)) and entry:
            t = _as_float(entry[0])
        else:
            t = _as_float(entry)
        if t is not None and 0.0 <= t < duration:
            raw.append(t)
    raw.sort()
    deduped = []
    for t in raw:
        if not deduped or (t - deduped[-1]) >= 0.25:
            deduped.append(round(t, 3))
        if len(deduped) >= max_windows:
            break
    return deduped


def _bloom_colorlevels_filter(brightness, contrast):
    """Map eq-style (brightness, contrast) to exact RGB colorlevels (no chroma leak)."""
    bc = max(0.5, float(contrast))
    bb = float(brightness)
    imin = _clamp(0.5 - (0.5 + bb) / bc, 0.0, 0.92)
    imax = _clamp(0.5 + (0.5 - bb) / bc, imin + 0.06, 1.0)
    return (
        f"colorlevels=rimin={imin:.3f}:gimin={imin:.3f}:bimin={imin:.3f}"
        f":rimax={imax:.3f}:gimax={imax:.3f}:bimax={imax:.3f}"
    )


def _tint_colorbalance(tint):
    if not tint or len(tint) != 3:
        return ""
    r, g, b = (_clamp(float(c), -1.0, 1.0) for c in tint)
    if max(abs(r), abs(g), abs(b)) < 0.01:
        return ""
    rm, gm, bm = (_clamp(c * 0.6, -1.0, 1.0) for c in (r, g, b))
    return (
        f",colorbalance=rm={rm:.3f}:gm={gm:.3f}:bm={bm:.3f}"
        f":rh={r:.3f}:gh={g:.3f}:bh={b:.3f}"
    )


def _append_bars_graph(main_label, bar_expr, bar_plan, width, height, fps, duration):
    """Append static drawbox or dynamic per-frame color+overlay letterbox bars."""
    if isinstance(bar_expr, int) and bar_expr > 0:
        b = min(bar_expr, height // 2 - 2)
        return (
            f"[{main_label}]"
            f"drawbox=x=0:y=0:w={width}:h={b}:color=black:t=fill,"
            f"drawbox=x=0:y={height - b}:w={width}:h={b}:color=black:t=fill"
            f"[out]"
        )
    if isinstance(bar_expr, str) and bar_expr:
        max_bar = max(2, int(bar_plan.get("max_bar_px") or _BAR_235_1080))
        dur_pad = max(1.0, float(duration) + 1.0)
        return (
            f"color=black:s={width}x{max_bar}:r={fps}:d={dur_pad:.3f},format=yuv420p[bar_t];"
            f"color=black:s={width}x{max_bar}:r={fps}:d={dur_pad:.3f},format=yuv420p[bar_b];"
            f"[{main_label}][bar_t]overlay=x=0:y='({bar_expr})-{max_bar}':eval=frame:shortest=1[with_t];"
            f"[with_t][bar_b]overlay=x=0:y='{height}-({bar_expr})':eval=frame:shortest=1,format=yuv420p[out]"
        )
    return f"[{main_label}]null[out]"


def build_adjustment_graph(
    look="cyberpunk_neon",
    duration=15.0,
    framing="full",
    phrases=None,
    drops=None,
    climax=None,
    fx_intensity="balanced",
    width=1920,
    height=1080,
    fps=24,
    title=None,
    intro_s=0.75,
    outro_s=0.60,
    use_lut_3d=False,
    lut_dir=None,
):
    """Build complete FFmpeg filter_complex string mapping [0:v] -> [out]."""
    w = max(64, _even(width))
    h = max(64, _even(height))
    rate = max(1, int(fps))
    dur = max(0.5, float(duration or 0.0))

    look_key = str(look or "native").strip().lower()
    if look_key not in ADJUSTMENT_LOOKS:
        look_key = "native"
    spec = ADJUSTMENT_LOOKS[look_key]

    intensity_key = str(fx_intensity or "balanced").strip().lower()
    scale_f = INTENSITY_SCALES.get(intensity_key, 1.0)

    bar_expr, bar_plan = letterbox_bars_expr(framing, dur, phrases=phrases, climax=climax, height=h)
    drop_times = _normalize_drops(drops, dur, max_windows=12)
    has_bars = (isinstance(bar_expr, int) and bar_expr > 0) or (isinstance(bar_expr, str) and bool(bar_expr))

    if look_key == "native" and not has_bars and not drop_times:
        return _wrap_intro_outro("[0:v]null[out]", dur, rate, title=title, intro_s=intro_s, outro_s=outro_s)

    segments = []
    if look_key == "native":
        chain = ["format=yuv420p"]
        if drop_times:
            pulse_b = _clamp(round(0.05 * scale_f, 3), 0.01, 0.08)
            expr = "+".join(f"between(t,{t:.3f},{t + 0.125:.3f})" for t in drop_times)
            chain.append(f"eq=brightness={pulse_b:.3f}:enable='{expr}'")
        if has_bars:
            segments.append(f"[0:v]{','.join(chain)}[graded]")
            segments.append(_append_bars_graph("graded", bar_expr, bar_plan, w, h, rate, dur))
        else:
            segments.append(f"[0:v]{','.join(chain)}[out]")
        return _wrap_intro_outro(";".join(segments), dur, rate, title=title, intro_s=intro_s, outro_s=outro_s)

    # Active Adjustment Clip look: single-stage 3D .cube LUT (when enabled) OR legacy eq+curves+colorbalance.
    cube_path = None
    if use_lut_3d and look_key != "native":
        from . import luts as _luts
        cube_path = _luts.ensure_lut(look_key, lut_dir=lut_dir)

    if cube_path is not None:
        from . import luts as _luts
        pre_filters = [
            TV_BT709_SCALE,
            "format=yuv420p",
            "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=full:flags=accurate_rnd+full_chroma_int",
            "format=gbrp",
            _luts.ffmpeg_lut3d_filter(cube_path),
            "scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=full:out_range=tv:flags=accurate_rnd+full_chroma_int",
            "format=yuv420p",
            TV_BT709_SCALE,
            "format=gbrp",
        ]
    else:
        pre_filters = [TV_BT709_SCALE, "format=yuv420p"]
        if look_key == "ink":
            # Keep true monochrome B&W BEFORE bloom so halation stays luminous white.
            pre_filters.append("hue=s=0")

        eq_parts = []
        if abs(spec["contrast"] - 1.0) >= 0.005:
            eq_parts.append(f"contrast={spec['contrast']:.3f}")
        if look_key != "ink" and abs(spec["saturation"] - 1.0) >= 0.005:
            eq_parts.append(f"saturation={spec['saturation']:.3f}")
        if abs(spec["gamma"] - 1.0) >= 0.005:
            eq_parts.append(f"gamma={spec['gamma']:.3f}")
        if abs(spec["brightness"]) >= 0.005:
            eq_parts.append(f"brightness={spec['brightness']:.3f}")
        if eq_parts:
            pre_filters.append("eq=" + ":".join(eq_parts))

        pre_filters.extend([TV_BT709_SCALE, "format=gbrp"])
        if spec["curves_preset"]:
            pre_filters.append(f"curves=all='{spec['curves_preset']}'")
        if spec["colorbalance"] and look_key != "ink":
            pre_filters.append(f"colorbalance={spec['colorbalance']}")

    opacity = _clamp(spec["bloom_opacity"] * scale_f, 0.0, 0.72)
    if opacity >= 0.01 and spec["bloom_sigma"] > 0.0:
        glow_w = max(64, (w // 2) // 2 * 2)
        glow_h = max(36, (h // 2) // 2 * 2)
        glow_sigma = max(1.0, round(spec["bloom_sigma"] * (glow_w / float(w)), 2))
        hi_levels = _bloom_colorlevels_filter(spec["bloom_brightness"], spec["bloom_contrast"])
        tint_cb = "" if look_key == "ink" else _tint_colorbalance(spec["bloom_tint"])
        segments.append(f"[0:v]{','.join(pre_filters)},split[main][hi]")
        segments.append(
            f"[hi]scale={glow_w}:{glow_h},{hi_levels},gblur=sigma={glow_sigma:.2f},"
            f"scale={w}:{h}{tint_cb}[glow]"
        )
        segments.append(f"[main][glow]blend=all_mode=screen:all_opacity={opacity:.3f}[blended]")
        post_in = "blended"
    else:
        segments.append(f"[0:v]{','.join(pre_filters)}[blended]")
        post_in = "blended"

    post_filters = [TV_BT709_SCALE, "format=yuv420p"]
    if spec["sharpen"] > 0.01:
        post_filters.append(f"unsharp=5:5:{spec['sharpen']:.2f}:5:5:0.0")
    if drop_times:
        pulse_b = _clamp(round(0.05 * scale_f, 3), 0.01, 0.08)
        expr = "+".join(f"between(t,{t:.3f},{t + 0.125:.3f})" for t in drop_times)
        post_filters.append(f"eq=brightness={pulse_b:.3f}:enable='{expr}'")
    grain_val = max(0, int(round(spec["grain"] * scale_f)))
    if grain_val > 0:
        post_filters.append(f"noise=alls={grain_val}:allf=t+u")
    if spec["vignette_angle"] > 0.0:
        post_filters.append(f"vignette=angle={spec['vignette_angle']:.3f}")

    if has_bars:
        segments.append(f"[{post_in}]{','.join(post_filters)}[graded]")
        segments.append(_append_bars_graph("graded", bar_expr, bar_plan, w, h, rate, dur))
    else:
        segments.append(f"[{post_in}]{','.join(post_filters)}[out]")
    return _wrap_intro_outro(";".join(segments), dur, rate, title=title, intro_s=intro_s, outro_s=outro_s)


def resolve_look(look, style="flow", brief=None, treatment=None):
    """Pick the best curated look when look is 'auto', '', or None."""
    raw = str(look or "").strip().lower()
    if raw and raw != "auto":
        return raw if raw in ADJUSTMENT_LOOKS else "native"

    if isinstance(treatment, dict):
        t_look = str(treatment.get("look") or "").strip().lower()
        if t_look in ADJUSTMENT_LOOKS:
            return t_look

    haystack = ""
    if isinstance(brief, str):
        haystack = brief.lower()
    elif isinstance(brief, dict):
        parts = []
        for key in ("note", "mood", "palette", "tone", "genre", "summary", "title", "style"):
            val = brief.get(key)
            if isinstance(val, str):
                parts.append(val)
        tags = brief.get("tags")
        if isinstance(tags, (list, tuple)):
            parts.extend(str(t) for t in tags)
        haystack = " ".join(parts).lower()

    if haystack:
        for candidate, keywords in _LOOK_KEYWORDS:
            if any(word in haystack for word in keywords):
                return candidate

    return _STYLE_DEFAULT_LOOK.get(str(style or "flow").strip().lower(), "ember")


def _title_fontfile():
    candidates = (
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\segoeui.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    )
    for path in candidates:
        try:
            if path.is_file():
                text = str(path).replace("\\", "/")
                return text.replace(":", "\\:")
        except OSError:
            continue
    return ""


def _escape_drawtext(text):
    raw = str(text or "").strip()
    if not raw:
        return ""
    cleaned = []
    for ch in raw[:48]:
        if ch in {"\\", ":", "'", "%"}:
            cleaned.append(" ")
        elif ch.isprintable():
            cleaned.append(ch)
    return "".join(cleaned).strip()


def _fade_seconds(value):
    """Return a positive fade duration, or 0.0 when fades are disabled."""
    if value is None:
        return 0.0
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return 0.0
    return seconds if seconds > 0.0 else 0.0


def _intro_outro_chain(duration, fps, title=None, intro_s=0.75, outro_s=0.60):
    dur = max(0.5, float(duration or 0.0))
    intro_raw = _fade_seconds(intro_s)
    outro_raw = _fade_seconds(outro_s)
    intro = _clamp(intro_raw, 0.50, 1.00) if intro_raw > 0.0 else 0.0
    outro = _clamp(outro_raw, 0.40, 0.80) if outro_raw > 0.0 else 0.0
    if (intro > 0.0 or outro > 0.0) and dur < intro + outro + 0.20:
        if intro > 0.0:
            intro = min(intro, max(0.20, dur * 0.18))
        if outro > 0.0:
            outro = min(outro, max(0.20, dur * 0.16))
    fade_out_st = max(0.0, dur - outro) if outro > 0.0 else dur
    parts = []
    if intro > 0.0:
        parts.append(f"fade=t=in:st=0:d={intro:.3f}:color=black")
    if outro > 0.0:
        parts.append(f"fade=t=out:st={fade_out_st:.3f}:d={outro:.3f}:color=black")
        parts.append(f"vignette=angle=0.72:enable='gte(t,{fade_out_st:.3f})'")
    label = _escape_drawtext(title)
    font = _title_fontfile()
    if label and font:
        title_window = intro if intro > 0.0 else min(0.75, max(0.20, dur * 0.18))
        parts.append(
            f"drawtext=fontfile='{font}':text='{label}':fontsize=42:fontcolor=white@0.92:"
            f"x=(w-text_w)/2:y=(h-text_h)/2:enable='lt(t,{title_window:.3f})'"
        )
    return ",".join(parts)


def _wrap_intro_outro(graph, duration, fps, title=None, intro_s=0.75, outro_s=0.60):
    text = str(graph or "").strip()
    if not text:
        text = "[0:v]null[out]"
    intro_on = intro_s is not None and _fade_seconds(intro_s) > 0.0
    outro_on = outro_s is not None and _fade_seconds(outro_s) > 0.0
    has_title = bool(_escape_drawtext(title))
    if not intro_on and not outro_on and not has_title:
        return text
    if text.endswith("[out]"):
        text = text[: -len("[out]")] + "[pre_out]"
    chain = _intro_outro_chain(duration, fps, title=title, intro_s=intro_s, outro_s=outro_s)
    if not chain:
        return text.replace("[pre_out]", "[out]") if text.endswith("[pre_out]") else text
    return text + f";[pre_out]{chain},format=yuv420p[out]"


def apply_adjustment_pass(run_fn, src_path, dest_path, target_frames, graph, enc_args, fps=24):
    """Execute the single linear Adjustment Clip finishing pass via run_fn.

    Normalizes concatenated intermediate timestamps (e.g. Matroska ``.aepseg``
    1 ms timebase) to exact rational CFR ``N / (fps * TB)`` so ``-r fps`` never
    injects duplicate frames at segment seams.
    """
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fps_i = max(1, int(fps or 24))
    g_str = str(graph or "[0:v]null[out]")
    if g_str == "[0:v]null[out]":
        g_str = f"[0:v]setpts=N/({fps_i}*TB)[out]"
    elif g_str.startswith("[0:v]") and "setpts=N/" not in g_str:
        g_str = f"[0:v]setpts=N/({fps_i}*TB)," + g_str[len("[0:v]"):]
    args = [
        "-i", str(src_path),
        "-an",
        "-filter_complex", g_str,
        "-map", "[out]",
    ]
    if target_frames and int(target_frames) > 0:
        args.extend(["-frames:v", str(int(target_frames))])
    args.extend(list(enc_args))
    if "-colorspace" not in enc_args:
        args.extend(["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"])
    args.append(str(dest))
    run_fn(args)
    return dest
