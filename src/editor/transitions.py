"""Real physics-based optical transitions engine (pure Python stdlib + FFmpeg 7.0.1).

Replaces stock ``xfade`` placeholders (no ``radial``, no ``pixelize``, no flat
``fade`` pretending to be a whip) with localized micro-bridge filter graphs:

- Mirrored-edge padding (motion tile) so whips, whip-zooms, spins, and damped
  camera shakes never reveal black borders on peak frames.
- Two exact, zero-drift timeline contracts reported by :func:`split_frames`:
  * ``"butt"``: Clip A contributes its last ``a_frames`` and Clip B contributes
    its first ``b_frames``; they are concatenated to ``a_frames + b_frames``
    with zero timeline overlap consumed.
  * ``"overlap"``: Clip A contributes ``overlap_frames`` and Clip B contributes
    ``overlap_frames``; they are cross-blended into exact ``overlap_frames``.
"""
import math

DEFAULT_FPS = 24
DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080


def _spec(frames, kind, mode, resolve, edge=None, fps=DEFAULT_FPS):
    return {
        "frames": int(frames),
        "seconds": round(frames / float(fps), 4),
        "kind": kind,
        "mode": mode,
        "resolve": resolve,
        "edge": edge,
        "uses_bridge": True,
    }


# Default durations calibrated at 24 fps per docs/creative-xfactor-plan.md Phase 4.
BRIDGE_SPECS = {
    # Camera shake transitions (butt-joined: anticipation tail + damped spring settle)
    "cam_shake_hard": _spec(10, "shake", "butt", "Cross Dissolve", "shake"),
    "cam_shake_soft": _spec(12, "shake", "butt", "Cross Dissolve", "shake"),
    "cam_shake_hit": _spec(8, "shake", "butt", "Cross Dissolve", "shake"),
    # Mirrored-edge exponential whip pans
    "whip_left": _spec(6, "whip", "overlap", "Cross Dissolve", None),
    "whip_right": _spec(6, "whip", "overlap", "Cross Dissolve", None),
    "whip_up": _spec(6, "whip", "overlap", "Cross Dissolve", None),
    "whip_down": _spec(6, "whip", "overlap", "Cross Dissolve", None),
    # Exponential whip zooms (mirror-tiled for zoom-out coverage)
    "whip_zoom_in": _spec(7, "whip_zoom", "overlap", "Cross Dissolve", None),
    "whip_zoom_out": _spec(7, "whip_zoom", "overlap", "Cross Dissolve", None),
    "zoom_through": _spec(7, "whip_zoom", "overlap", "Cross Dissolve", None),
    "zoom": _spec(7, "whip_zoom", "overlap", "Cross Dissolve", None),
    # True rotational whip spins (mirror-padded corners, zero black triangles)
    "spin_cw": _spec(7, "spin", "overlap", "Cross Dissolve", None),
    "spin_ccw": _spec(7, "spin", "overlap", "Cross Dissolve", None),
    # Optical halation flashes, glow matches & light leaks (RGB highlight extract + blur + screen)
    "optical_flash": _spec(6, "flash", "butt", "Additive Dissolve", "bright"),
    "glow_match": _spec(7, "glow_match", "overlap", "Additive Dissolve", "bright"),
    "warm_leak": _spec(6, "leak", "butt", "Additive Dissolve", "warm"),
    "neon_leak": _spec(6, "leak", "butt", "Additive Dissolve", "neon"),
    "flash": _spec(6, "flash", "butt", "Additive Dissolve", "bright"),
    "exposure_flash": _spec(6, "flash", "butt", "Additive Dissolve", "bright"),
    "impact": _spec(6, "flash", "butt", "Additive Dissolve", "bright"),
    "leak": _spec(6, "leak", "butt", "Additive Dissolve", "warm"),
    # Chromatic aberration / film-gate tear (no pixelize)
    "rgb_split": _spec(6, "glitch", "butt", "Cross Dissolve", "glitch"),
    "glitch_tear": _spec(6, "glitch", "butt", "Cross Dissolve", "glitch"),
    "glitch": _spec(6, "glitch", "butt", "Cross Dissolve", "glitch"),
    # Smooth dissolves, dips, slides & swooshes
    "dissolve": _spec(6, "dissolve", "overlap", "Cross Dissolve", None),
    "slow_dissolve": _spec(12, "dissolve", "overlap", "Cross Dissolve", None),
    "fast_dissolve": _spec(4, "dissolve", "overlap", "Cross Dissolve", None),
    "blur_dissolve": _spec(5, "dissolve", "overlap", "Cross Dissolve", None),
    "dip_black": _spec(5, "dip", "overlap", "Dip to Color Dissolve", None),
    "dip_white": _spec(4, "dip", "overlap", "Dip to Color Dissolve", None),
    "slide_left": _spec(5, "slide", "overlap", "Edge Wipe", None),
    "slide_right": _spec(5, "slide", "overlap", "Edge Wipe", None),
    "slide_up": _spec(5, "slide", "overlap", "Edge Wipe", None),
    "slide_down": _spec(5, "slide", "overlap", "Edge Wipe", None),
    "swoosh_left": _spec(5, "swoosh", "overlap", "Edge Wipe", None),
    "swoosh_right": _spec(5, "swoosh", "overlap", "Edge Wipe", None),
    "swoosh_up": _spec(5, "swoosh", "overlap", "Edge Wipe", None),
    "swoosh_down": _spec(5, "swoosh", "overlap", "Edge Wipe", None),
    # Phase 3 optical AMV primitives
    "fisheye_punch": _spec(6, "lens", "overlap", "Cross Dissolve", None),
    "lens_zoom": _spec(6, "lens", "overlap", "Cross Dissolve", None),
    "displace_warp": _spec(6, "displace", "overlap", "Cross Dissolve", None),
    "impact_frame_bw": _spec(3, "impact_frame", "overlap", "Cross Dissolve", "bright"),
    "impact_invert": _spec(2, "impact_frame", "butt", "Cross Dissolve", "bright"),
    "breath_blackout": _spec(4, "blackout", "butt", "Dip to Color Dissolve", None),
}

_NON_BRIDGE = frozenset((None, "", "cut", "match"))

# Physics parameters for damped camera-shake springs.
_SHAKE_PARAMS = {
    "cam_shake_hard": {
        "ax": 52.0, "ay": 32.0, "adeg": 3.2, "az": 0.08, "lam": 0.45,
        "ant_zoom": 0.06, "ant_dx": 14.0, "ant_dy": 8.0, "ant_blur": 10.0,
        "blur_steps": (20.0, 10.0, 4.0),
    },
    "cam_shake_soft": {
        "ax": 28.0, "ay": 18.0, "adeg": 1.6, "az": 0.045, "lam": 0.38,
        "ant_zoom": 0.035, "ant_dx": 7.0, "ant_dy": 4.0, "ant_blur": 6.0,
        "blur_steps": (10.0, 5.0),
    },
    "cam_shake_hit": {
        "ax": 64.0, "ay": 40.0, "adeg": 4.0, "az": 0.10, "lam": 0.58,
        "ant_zoom": 0.075, "ant_dx": 18.0, "ant_dy": 10.0, "ant_blur": 12.0,
        "blur_steps": (24.0, 12.0, 5.0),
    },
}


def _even(val):
    """Round up to the nearest even non-negative integer for yuv420p safety."""
    n = int(math.ceil(max(0.0, val)))
    return n + (n & 1)


def _even_floor(val):
    n = int(math.floor(max(2.0, val)))
    return n - (n & 1)


def _clamp_anchor(anchor_xy, lo=0.18, hi=0.82):
    """Clamp normalized (cx, cy) transition anchor safely inside [lo, hi]."""
    if isinstance(anchor_xy, (list, tuple)) and len(anchor_xy) == 2:
        try:
            cx = float(anchor_xy[0])
            cy = float(anchor_xy[1])
            if math.isfinite(cx) and math.isfinite(cy):
                return (max(lo, min(hi, cx)), max(lo, min(hi, cy)))
        except (TypeError, ValueError):
            pass
    return (0.5, 0.5)


def _clamp_lens_anchor(anchor_xy):
    """Keep lens punch anchors inside [0.15, 0.85] so off-center hits stay usable."""
    return _clamp_anchor(anchor_xy, lo=0.15, hi=0.85)


def is_bridge_transition(name):
    """Return True for all stylized physics/optical bridge transitions."""
    if not name or name in _NON_BRIDGE:
        return False
    spec = BRIDGE_SPECS.get(name)
    return bool(spec and spec["uses_bridge"])


def bridge_frames(name):
    """Return the default frame count (at 24 fps) for a transition name."""
    if not name or name in _NON_BRIDGE:
        return 0
    spec = BRIDGE_SPECS.get(name)
    if spec is None:
        raise ValueError(f"Unknown transition: {name!r}")
    return spec["frames"]


def split_frames(name, total_frames=None):
    """Return ``(mode, a_frames, b_frames, out_frames)`` for unambiguous accounting.

    - ``"butt"``: A yields tail ``a_frames``, B yields head ``b_frames``,
      output length is ``a_frames + b_frames`` (zero overlap consumed).
    - ``"overlap"``: A yields ``total`` tail frames, B yields ``total`` head
      frames, output length is ``total``.
    """
    spec = BRIDGE_SPECS.get(name)
    if spec is None:
        raise ValueError(f"Unknown transition: {name!r}")
    total = max(2, int(total_frames if total_frames is not None else spec["frames"]))
    mode = spec["mode"]
    if mode == "butt":
        if spec["kind"] == "shake":
            # Anticipation tail (2-3 frames) + damped spring settle (rest).
            target_a = 2 if total <= 8 else 3
            a_frames = max(1, min(target_a, total - 1))
            b_frames = total - a_frames
        else:
            a_frames = max(1, total // 2)
            b_frames = max(1, total - a_frames)
        return ("butt", a_frames, b_frames, a_frames + b_frames)
    return ("overlap", total, total, total)


def _rotation_half_bounds(width, height, deg):
    rad = math.radians(abs(deg))
    c = math.cos(rad)
    s = math.sin(rad)
    hw = width * 0.5
    hh = height * 0.5
    return hw * c + hh * s, hw * s + hh * c


def _shake_peak_disp(params):
    """Analytically bound damped-spring peaks over k >= 0 with safety margin."""
    # |sin(a) + 0.45*sin(b)| <= 1.45 and |cos(a) + 0.4*sin(b)| <= 1.40;
    # sample densely to tighten slightly while keeping explicit 1.05x headroom.
    lam = params["lam"]
    max_x = 0.0
    max_y = 0.0
    max_deg = 0.0
    for step in range(0, 1200):
        k = step * 0.01
        decay = math.exp(-lam * k)
        vx = abs(params["ax"] * decay * (math.sin(2.4 * k) + 0.45 * math.sin(5.1 * k + 0.7)))
        vy = abs(params["ay"] * decay * (math.cos(2.9 * k) + 0.4 * math.sin(6.3 * k)))
        vd = abs(params["adeg"] * decay * math.sin(3.1 * k))
        if vx > max_x:
            max_x = vx
        if vy > max_y:
            max_y = vy
        if vd > max_deg:
            max_deg = vd
    max_x = max(max_x, params["ant_dx"])
    max_y = max(max_y, params["ant_dy"])
    return max_x, max_y, max_deg


def overscan_bounds(name, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT):
    """Return overscan geometry guaranteeing zero black margins on peak frames.

    Keys: ``os_w``, ``os_h``, ``max_dx``, ``max_dy``, ``max_deg``.
    """
    spec = BRIDGE_SPECS.get(name)
    if spec is None:
        raise ValueError(f"Unknown transition: {name!r}")
    kind = spec["kind"]
    w = _even_floor(width)
    h = _even_floor(height)

    if kind == "shake":
        p = _SHAKE_PARAMS[name]
        sx = w / float(DEFAULT_WIDTH)
        sy = h / float(DEFAULT_HEIGHT)
        raw_dx, raw_dy, raw_deg = _shake_peak_disp(p)
        dx_safe = _even(raw_dx * sx * 1.12 + 4.0)
        dy_safe = _even(raw_dy * sy * 1.12 + 4.0)
        deg_safe = round(raw_deg * 1.10, 3)
        crop_w = w + 2 * dx_safe
        crop_h = h + 2 * dy_safe
        req_hw, req_hh = _rotation_half_bounds(crop_w, crop_h, deg_safe)
        pad_x = _even(max(dx_safe, req_hw - w * 0.5 + 8.0))
        pad_y = _even(max(dy_safe, req_hh - h * 0.5 + 8.0))
        return {
            "os_w": w + 2 * pad_x,
            "os_h": h + 2 * pad_y,
            "max_dx": dx_safe,
            "max_dy": dy_safe,
            "max_deg": deg_safe,
        }

    if kind == "whip":
        if name in ("whip_left", "whip_right"):
            max_dx = _even(w * 0.42)
            pad_x = min(w, _even(max_dx + 24.0))
            return {"os_w": w + 2 * pad_x, "os_h": h, "max_dx": max_dx, "max_dy": 0, "max_deg": 0.0}
        max_dy = _even(h * 0.42)
        pad_y = min(h, _even(max_dy + 24.0))
        return {"os_w": w, "os_h": h + 2 * pad_y, "max_dx": 0, "max_dy": max_dy, "max_deg": 0.0}

    if kind == "whip_zoom":
        if name == "zoom":
            # Pure zoom-in / settle >= 1.0 needs no mirror pad.
            return {"os_w": w, "os_h": h, "max_dx": 0, "max_dy": 0, "max_deg": 0.0}
        # Exact 16:9 mirror canvas (+30% each side -> 1.60x) so zoom 0.65 maps to zoompan z=1.04 >= 1.0.
        pad_x = _even(w * 0.30)
        pad_y = _even(h * 0.30)
        return {"os_w": w + 2 * pad_x, "os_h": h + 2 * pad_y, "max_dx": 0, "max_dy": 0, "max_deg": 0.0}

    if kind == "spin":
        max_deg = 35.0
        req_hw, req_hh = _rotation_half_bounds(w, h, max_deg)
        pad_x = min(w, _even(req_hw - w * 0.5 + 32.0))
        pad_y = min(h, _even(req_hh - h * 0.5 + 24.0))
        return {
            "os_w": w + 2 * pad_x,
            "os_h": h + 2 * pad_y,
            "max_dx": 0,
            "max_dy": 0,
            "max_deg": max_deg,
        }

    if kind == "glitch":
        # Horizontal film-gate tear jitter headroom + smear rgbashift.
        max_dx = _even(max(20.0, w * 0.012)) if name in ("glitch_tear", "glitch") else 0
        pad_x = _even(max_dx + 6.0) if max_dx else 0
        return {"os_w": w + 2 * pad_x, "os_h": h, "max_dx": max_dx, "max_dy": 0, "max_deg": 0.0}

    if kind == "lens":
        # Barrel/pincushion punch needs mirrored overscan so corners never go black.
        # Positive pincushion (lens_zoom) at anchors in [0.15, 0.85] needs extra pad.
        frac = 0.28 if name == "lens_zoom" else 0.18
        pad_x = _even(w * frac)
        pad_y = _even(h * frac)
        return {"os_w": w + 2 * pad_x, "os_h": h + 2 * pad_y, "max_dx": 0, "max_dy": 0, "max_deg": 0.0}

    if kind == "displace":
        pad_x = _even(max(32.0, w * 0.06))
        pad_y = _even(max(24.0, h * 0.06))
        return {
            "os_w": w + 2 * pad_x,
            "os_h": h + 2 * pad_y,
            "max_dx": pad_x,
            "max_dy": pad_y,
            "max_deg": 0.0,
        }

    if kind in ("slide", "swoosh"):
        # Subtle parallax drift on outgoing clip underneath incoming slide.
        if name.endswith(("left", "right")):
            max_dx = _even(w * 0.35)
            pad_x = min(w, _even(max_dx + 16.0))
            return {"os_w": w + 2 * pad_x, "os_h": h, "max_dx": max_dx, "max_dy": 0, "max_deg": 0.0}
        max_dy = _even(h * 0.35)
        pad_y = min(h, _even(max_dy + 16.0))
        return {"os_w": w, "os_h": h + 2 * pad_y, "max_dx": 0, "max_dy": max_dy, "max_deg": 0.0}

    return {"os_w": w, "os_h": h, "max_dx": 0, "max_dy": 0, "max_deg": 0.0}


def _norm_chain(input_lbl, out_lbl, frames, fps, width, height):
    return (
        f"[{input_lbl}]setpts=PTS-STARTPTS,fps={fps},settb=1/{fps},"
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1,trim=end_frame={frames},"
        f"setpts=PTS-STARTPTS,format=yuv420p[{out_lbl}]"
    )


def _mirror_pad_chains(in_lbl, out_lbl, pad_x, pad_y, width, height, tag):
    """Build exact reflected-edge (motion tile) padding without black borders."""
    px = min(width, _even(pad_x))
    py = min(height, _even(pad_y))
    if px == 0 and py == 0:
        return [f"[{in_lbl}]null[{out_lbl}]"]

    chains = []
    cur = in_lbl
    cur_w = width
    if px > 0:
        sl, sc, sr = f"{tag}_sl", f"{tag}_sc", f"{tag}_sr"
        left, right = f"{tag}_l", f"{tag}_r"
        row_out = out_lbl if py == 0 else f"{tag}_row"
        chains.append(f"[{cur}]split=3[{sl}][{sc}][{sr}]")
        chains.append(f"[{sl}]crop={px}:{height}:0:0,hflip[{left}]")
        chains.append(f"[{sr}]crop={px}:{height}:{width - px}:0,hflip[{right}]")
        chains.append(f"[{left}][{sc}][{right}]hstack=inputs=3[{row_out}]")
        cur = row_out
        cur_w = width + 2 * px

    if py > 0:
        rt, rc, rb = f"{tag}_rt", f"{tag}_rc", f"{tag}_rb"
        top, bot = f"{tag}_t", f"{tag}_b"
        chains.append(f"[{cur}]split=3[{rt}][{rc}][{rb}]")
        chains.append(f"[{rt}]crop={cur_w}:{py}:0:0,vflip[{top}]")
        chains.append(f"[{rb}]crop={cur_w}:{py}:0:{height - py},vflip[{bot}]")
        chains.append(f"[{top}][{rc}][{bot}]vstack=inputs=3[{out_lbl}]")
    return chains


def _peak_blur_sigma(peak_blur, default=32.0):
    """Clamp an optional kinetic peak-blur sigma, defaulting to the whip look."""
    if peak_blur is None:
        return float(default)
    try:
        value = float(peak_blur)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(value):
        return float(default)
    return max(8.0, min(32.0, value))


def _gblur_axis(axis, sigma, first, last):
    """Strictly 1-axis anisotropic blur. Orthogonal sigma stays at 0.5, never circular."""
    sig = max(0.50, float(sigma))
    if axis == "x":
        return f"gblur=sigma={sig:.2f}:sigmaV=0.50:enable='between(n,{first},{last})'"
    if axis == "y":
        return f"gblur=sigma=0.50:sigmaV={sig:.2f}:enable='between(n,{first},{last})'"
    return f"gblur=sigma={sig:.2f}:enable='between(n,{first},{last})'"


def _tmix_trail(total):
    """Micro-frame trail that preserves exact output frame count."""
    n = max(2, int(total))
    return (
        f"tpad=stop_mode=clone:stop=2,"
        f"tmix=frames=3:weights='1 2 1',"
        f"trim=end_frame={n},setpts=PTS-STARTPTS"
    )


def _radial_zoom_streak_chains(src_lbl, out_lbl, w, h, cx, cy, first, last, tag):
    """Blend 3 concentrically scaled copies [1.00, 1.04, 1.08] on peak cut frames."""
    z1_w = _even(w * 1.04)
    z1_h = _even(h * 1.04)
    z2_w = _even(w * 1.08)
    z2_h = _even(h * 1.08)
    x1 = max(0, int(round((z1_w - w) * cx)) & ~1)
    y1 = max(0, int(round((z1_h - h) * cy)) & ~1)
    x2 = max(0, int(round((z2_w - w) * cx)) & ~1)
    y2 = max(0, int(round((z2_h - h) * cy)) & ~1)
    x1 = min(x1, max(0, z1_w - w))
    y1 = min(y1, max(0, z1_h - h))
    x2 = min(x2, max(0, z2_w - w))
    y2 = min(y2, max(0, z2_h - h))
    return [
        f"[{src_lbl}]split=4[{tag}_base][{tag}_z0][{tag}_z1][{tag}_z2]",
        f"[{tag}_z1]scale={z1_w}:{z1_h},crop={w}:{h}:{x1}:{y1},setsar=1[{tag}_c1]",
        f"[{tag}_z2]scale={z2_w}:{z2_h},crop={w}:{h}:{x2}:{y2},setsar=1[{tag}_c2]",
        f"[{tag}_z0][{tag}_c1]blend=all_mode=average:all_opacity=0.55[{tag}_m1]",
        f"[{tag}_m1][{tag}_c2]blend=all_mode=average:all_opacity=0.40[{tag}_st]",
        (
            f"[{tag}_base][{tag}_st]overlay=x=0:y=0:eof_action=pass:shortest=1:format=auto:"
            f"enable='between(n,{first},{last})',format=yuv420p[{out_lbl}]"
        ),
    ]


def _build_shake(name, a_frames, b_frames, fps, w, h):
    p = _SHAKE_PARAMS[name]
    bounds = overscan_bounds(name, w, h)
    pad_x = (bounds["os_w"] - w) // 2
    pad_y = (bounds["os_h"] - h) // 2
    dx_safe = bounds["max_dx"]
    dy_safe = bounds["max_dy"]
    sx = w / float(DEFAULT_WIDTH)
    sy = h / float(DEFAULT_HEIGHT)

    # Outgoing anticipation tail (rising micro-zoom + kick + light blur on cut edge).
    ant_a = []
    ant_denom = max(1, a_frames - 1)
    if p["ant_dx"] > 0 or p["ant_dy"] > 0:
        ant_a.extend(_mirror_pad_chains("an", "a_mp", _even(p["ant_dx"] * sx + 4), _even(p["ant_dy"] * sy + 4), w, h, "ash"))
        apx = _even(p["ant_dx"] * sx + 4)
        apy = _even(p["ant_dy"] * sy + 4)
        adx = p["ant_dx"] * sx
        ady = p["ant_dy"] * sy
        ant_a.append(
            f"[a_mp]crop=w={w}:h={h}:"
            f"x='clip({apx}+{adx:.2f}*pow(min(1,n/{ant_denom}),2),0,{2 * apx})':"
            f"y='clip({apy}-{ady:.2f}*pow(min(1,n/{ant_denom}),2),0,{2 * apy})',"
            f"zoompan=z='1+{p['ant_zoom']:.4f}*pow(min(1,on/{ant_denom}),2)':"
            f"x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s={w}x{h}:fps={fps},"
            f"setsar=1,settb=1/{fps},setpts=PTS-STARTPTS,"
            f"{_gblur_axis('x', p['ant_blur'], max(0, a_frames - 1), max(0, a_frames - 1))},"
            f"format=yuv420p[a_fx]"
        )
    else:
        ant_a.append(f"[an]null[a_fx]")

    # Incoming damped multi-frequency spring settle (X/Y/roll/Z + decaying blur).
    ax = p["ax"] * sx
    ay = p["ay"] * sy
    arad = math.radians(p["adeg"])
    az = p["az"]
    lam = p["lam"]
    crop_w = w + 2 * dx_safe
    crop_h = h + 2 * dy_safe

    x_expr = f"clip({dx_safe}+{ax:.2f}*exp(-{lam:.3f}*n)*(sin(2.4*n)+0.45*sin(5.1*n+0.7)),0,{2 * dx_safe})"
    y_expr = f"clip({dy_safe}+{ay:.2f}*exp(-{lam:.3f}*n)*(cos(2.9*n)+0.4*sin(6.3*n)),0,{2 * dy_safe})"
    r_expr = f"{arad:.5f}*exp(-{lam:.3f}*n)*sin(3.1*n)"
    z_expr = f"1+{az:.4f}*exp(-{1.4 * lam:.3f}*on)"

    blur_parts = []
    for idx, sig in enumerate(p["blur_steps"]):
        if idx < b_frames:
            blur_parts.append(_gblur_axis("xy", sig, idx, idx))
    blur_str = ("," + ",".join(blur_parts)) if blur_parts else ""

    chains = [_norm_chain("0:v", "an", a_frames, fps, w, h),
              _norm_chain("1:v", "bn", b_frames, fps, w, h)]
    chains.extend(ant_a)
    chains.extend(_mirror_pad_chains("bn", "b_mp", pad_x, pad_y, w, h, "bsh"))
    chains.append(
        f"[b_mp]rotate=a='{r_expr}':ow={crop_w}:oh={crop_h}:c=black,"
        f"crop=w={w}:h={h}:x='{x_expr}':y='{y_expr}',"
        f"zoompan=z='{z_expr}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s={w}x{h}:fps={fps},"
        f"setsar=1,settb=1/{fps},setpts=PTS-STARTPTS"
        f"{blur_str},format=yuv420p[b_fx]"
    )
    chains.append("[a_fx][b_fx]concat=n=2:v=1:a=0,format=yuv420p[out]")
    return ";".join(chains)


def _build_whip(name, total, fps, w, h, peak_blur=None):
    bounds = overscan_bounds(name, w, h)
    pad_x = (bounds["os_w"] - w) // 2
    pad_y = (bounds["os_h"] - h) // 2
    half = max(1, total // 2)
    denom_a = max(1.0, half + 0.5)
    denom_b = max(1.0, total - half + 0.5)
    lead_b = max(0, half - 1)
    # 2-frame midpoint crossfade strictly symmetric around the cut.
    st_s = max(0.0, ((half - 1.0) if (total % 2 == 1) else (half - 1.5)) / float(fps))
    dur_s = max(1.0 / float(fps), 2.0 / float(fps))

    chains = [_norm_chain("0:v", "an", total, fps, w, h),
              _norm_chain("1:v", "bn", total, fps, w, h)]
    chains.extend(_mirror_pad_chains("an", "a_mp", pad_x, pad_y, w, h, "awh"))
    chains.extend(_mirror_pad_chains("bn", "b_mp", pad_x, pad_y, w, h, "bwh"))

    if name in ("whip_left", "whip_right"):
        sign = 1 if name == "whip_left" else -1
        shift = bounds["max_dx"]
        ax_expr = f"clip({pad_x}+{sign * shift}*pow(min(1,n/{denom_a:.2f}),2.2),0,{2 * pad_x})"
        bx_expr = f"clip({pad_x}-{sign * shift}*pow(max(0,1-max(0,n-{lead_b})/{denom_b:.2f}),2.2),0,{2 * pad_x})"
        ay_expr = "0"
        by_expr = "0"
        axis = "x"
    else:
        sign = 1 if name == "whip_up" else -1
        shift = bounds["max_dy"]
        ax_expr = "0"
        bx_expr = "0"
        ay_expr = f"clip({pad_y}+{sign * shift}*pow(min(1,n/{denom_a:.2f}),2.2),0,{2 * pad_y})"
        by_expr = f"clip({pad_y}-{sign * shift}*pow(max(0,1-max(0,n-{lead_b})/{denom_b:.2f}),2.2),0,{2 * pad_y})"
        axis = "y"

    # Stepped 1-axis anisotropic blur + micro-frame trail along the motion vector.
    peak_sig = _peak_blur_sigma(peak_blur, default=32.0)
    shoulder_sig = min(14.0, peak_sig)
    a_peak0 = max(0, half - 1)
    a_blur = [
        _gblur_axis(axis, shoulder_sig, max(0, half - 2), max(0, half - 2)),
        _gblur_axis(axis, peak_sig, a_peak0, total - 1),
        _tmix_trail(total),
    ]
    b_blur = [
        _gblur_axis(axis, peak_sig, 0, half),
        _tmix_trail(total),
        _gblur_axis(axis, shoulder_sig, min(total - 1, half + 1), min(total - 1, half + 1)),
    ]
    if total - 1 <= half + 1:
        b_blur = [_gblur_axis(axis, peak_sig, 0, half), _tmix_trail(total)]

    chains.append(f"[a_mp]crop=w={w}:h={h}:x='{ax_expr}':y='{ay_expr}',{','.join(a_blur)},format=yuv420p[a_fx]")
    chains.append(
        f"[b_mp]crop=w={w}:h={h}:x='{bx_expr}':y='{by_expr}',{','.join(b_blur)},"
        f"format=yuva420p,fade=t=in:st={st_s:.5f}:d={dur_s:.5f}:alpha=1[b_fx]"
    )
    chains.append("[a_fx][b_fx]overlay=x=0:y=0:eof_action=pass:shortest=1:format=auto,format=yuv420p[out]")
    return ";".join(chains)


def _build_whip_zoom(name, total, fps, w, h, anchor_xy=None):
    cx, cy = _clamp_anchor(anchor_xy)
    bounds = overscan_bounds(name, w, h)
    pad_x = (bounds["os_w"] - w) // 2
    pad_y = (bounds["os_h"] - h) // 2
    # Ratio between mirror canvas and output so effective z_eff = z_zp / base_scale.
    base_scale = bounds["os_w"] / float(w)
    half = max(1, total // 2)
    denom_a = max(1.0, half + 0.5)
    denom_b = max(1.0, total - half + 0.5)
    lead_b = max(0, half - 1)
    st_s = max(0.0, ((half - 1.0) if (total % 2 == 1) else (half - 1.5)) / float(fps))
    dur_s = max(1.0 / float(fps), 2.0 / float(fps))

    chains = [_norm_chain("0:v", "an", total, fps, w, h),
              _norm_chain("1:v", "bn", total, fps, w, h)]

    peak_a0 = max(0, half - 1)
    peak_a1 = total - 1
    peak_b0 = 0
    peak_b1 = min(total - 1, half + 1)
    use_radial = name in ("whip_zoom_in", "whip_zoom_out", "zoom_through")
    a_blur = [
        _gblur_axis("xy", 8.0, max(0, half - 2), max(0, half - 2)),
        _gblur_axis("xy", 16.0, peak_a0, peak_a1),
    ]
    b_blur = [
        _gblur_axis("xy", 16.0, peak_b0, half),
        _gblur_axis("xy", 8.0, min(total - 1, half + 1), min(total - 1, half + 1)),
    ]

    if name in ("whip_zoom_in", "zoom_through"):
        # A expo-zooms IN toward anchor (cx, cy) 1.00 -> 1.75; B plunges IN from (cx, cy) to center.
        ax_expr = f"clip(iw*{cx:.4f}*(1-1/zoom),0,iw-iw/zoom)"
        ay_expr = f"clip(ih*{cy:.4f}*(1-1/zoom),0,ih-ih/zoom)"
        chains.append(
            f"[an]zoompan=z='1+0.75*pow(min(1,on/{denom_a:.2f}),2.2)':"
            f"x='{ax_expr}':y='{ay_expr}':d=1:s={w}x{h}:fps={fps},"
            f"setsar=1,settb=1/{fps},setpts=PTS-STARTPTS,"
            f"{','.join(a_blur)},format=yuv420p[a_z]"
        )
        chains.extend(_mirror_pad_chains("bn", "b_mp", pad_x, pad_y, w, h, "bzm"))
        z_start = round(base_scale * 0.68, 4)
        z_delta = round(base_scale * 0.32, 4)
        decay_b = f"pow(max(0,1-max(0,on-{lead_b})/{denom_b:.2f}),2.4)"
        ox = cx - 0.5
        oy = cy - 0.5
        bx_expr = (
            f"clip(iw/2-iw/zoom/2+iw*{ox:.4f}*{decay_b},0,iw-iw/zoom)"
            if abs(ox) > 1e-4 else "clip(iw/2-iw/zoom/2,0,iw-iw/zoom)"
        )
        by_expr = (
            f"clip(ih/2-ih/zoom/2+ih*{oy:.4f}*{decay_b},0,ih-ih/zoom)"
            if abs(oy) > 1e-4 else "clip(ih/2-ih/zoom/2,0,ih-ih/zoom)"
        )
        chains.append(
            f"[b_mp]zoompan=z='{z_start}+{z_delta}*(1-{decay_b})':"
            f"x='{bx_expr}':y='{by_expr}':d=1:s={w}x{h}:fps={fps},"
            f"setsar=1,settb=1/{fps},setpts=PTS-STARTPTS,"
            f"{','.join(b_blur)},format=yuv420p[b_z]"
        )
    elif name == "whip_zoom_out":
        # A expo-zooms OUT 1.00 -> 0.65 (mirrored canvas); B pulls OUT 1.65 -> 1.00.
        chains.extend(_mirror_pad_chains("an", "a_mp", pad_x, pad_y, w, h, "azm"))
        z_a0 = round(base_scale * 1.00, 4)
        z_ad = round(base_scale * 0.35, 4)
        chains.append(
            f"[a_mp]zoompan=z='{z_a0}-{z_ad}*pow(min(1,on/{denom_a:.2f}),2.2)':"
            f"x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s={w}x{h}:fps={fps},"
            f"setsar=1,settb=1/{fps},setpts=PTS-STARTPTS,"
            f"{','.join(a_blur)},format=yuv420p[a_z]"
        )
        chains.append(
            f"[bn]zoompan=z='1+0.65*pow(max(0,1-max(0,on-{lead_b})/{denom_b:.2f}),2.4)':"
            f"x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s={w}x{h}:fps={fps},"
            f"setsar=1,settb=1/{fps},setpts=PTS-STARTPTS,"
            f"{','.join(b_blur)},format=yuv420p[b_z]"
        )
    else:
        # "zoom": punch zoom-in (1.0 -> 1.60) settling into 1.55 -> 1.00.
        chains.append(
            f"[an]zoompan=z='1+0.60*pow(min(1,on/{denom_a:.2f}),2.2)':"
            f"x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s={w}x{h}:fps={fps},"
            f"setsar=1,settb=1/{fps},setpts=PTS-STARTPTS,"
            f"{','.join(a_blur)},format=yuv420p[a_z]"
        )
        chains.append(
            f"[bn]zoompan=z='1+0.55*pow(max(0,1-max(0,on-{lead_b})/{denom_b:.2f}),2.4)':"
            f"x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s={w}x{h}:fps={fps},"
            f"setsar=1,settb=1/{fps},setpts=PTS-STARTPTS,"
            f"{','.join(b_blur)},format=yuv420p[b_z]"
        )

    if use_radial:
        chains.extend(_radial_zoom_streak_chains("a_z", "a_fx", w, h, cx, cy, peak_a0, peak_a1, "arz"))
        chains.extend(_radial_zoom_streak_chains("b_z", "b_st", w, h, cx, cy, peak_b0, peak_b1, "brz"))
        chains.append(
            f"[b_st]format=yuva420p,fade=t=in:st={st_s:.5f}:d={dur_s:.5f}:alpha=1[b_fx]"
        )
    else:
        chains.append("[a_z]null[a_fx]")
        chains.append(
            f"[b_z]format=yuva420p,fade=t=in:st={st_s:.5f}:d={dur_s:.5f}:alpha=1[b_fx]"
        )

    chains.append("[a_fx][b_fx]overlay=x=0:y=0:eof_action=pass:shortest=1:format=auto,format=yuv420p[out]")
    return ";".join(chains)


def _build_spin(name, total, fps, w, h):
    bounds = overscan_bounds(name, w, h)
    pad_x = (bounds["os_w"] - w) // 2
    pad_y = (bounds["os_h"] - h) // 2
    direction = 1.0 if name == "spin_cw" else -1.0
    max_rad = math.radians(bounds["max_deg"])
    half = max(1, total // 2)
    denom_a = max(1.0, half + 1.0)
    denom_b = max(1.0, total - half + 0.5)
    lead_b = max(0, half - 1)
    st_s = max(0.0, ((half - 1.0) if (total % 2 == 1) else (half - 1.5)) / float(fps))
    dur_s = max(1.0 / float(fps), 2.0 / float(fps))

    a_angle = f"{direction * max_rad:.5f}*pow(min(1,n/{denom_a:.2f}),2.2)"
    b_angle = f"{-direction * max_rad:.5f}*pow(max(0,1-max(0,n-{lead_b})/{denom_b:.2f}),2.2)"

    a_blur = [
        _gblur_axis("xy", 10.0, max(0, half - 2), max(0, half - 2)),
        _gblur_axis("xy", 22.0, max(0, half - 1), total - 1),
    ]
    b_blur = [
        _gblur_axis("xy", 22.0, 0, half),
        _gblur_axis("xy", 10.0, min(total - 1, half + 1), min(total - 1, half + 1)),
    ]

    chains = [_norm_chain("0:v", "an", total, fps, w, h),
              _norm_chain("1:v", "bn", total, fps, w, h)]
    chains.extend(_mirror_pad_chains("an", "a_mp", pad_x, pad_y, w, h, "asp"))
    chains.extend(_mirror_pad_chains("bn", "b_mp", pad_x, pad_y, w, h, "bsp"))
    chains.append(
        f"[a_mp]rotate=a='{a_angle}':ow={w}:oh={h}:c=black,"
        f"{','.join(a_blur)},format=yuv420p[a_fx]"
    )
    chains.append(
        f"[b_mp]rotate=a='{b_angle}':ow={w}:oh={h}:c=black,"
        f"{','.join(b_blur)},format=yuva420p,"
        f"fade=t=in:st={st_s:.5f}:d={dur_s:.5f}:alpha=1[b_fx]"
    )
    chains.append("[a_fx][b_fx]overlay=x=0:y=0:eof_action=pass:shortest=1:format=auto,format=yuv420p[out]")
    return ";".join(chains)


def _bloom_segment_chains(src_lbl, out_lbl, frames, fps, direction, variant):
    """Build RGB highlight-extract -> blur -> tint -> screen -> animated alpha ramp."""
    if variant == "warm":
        # Rich amber/gold film light leak with base lift so dark scenes still glow.
        levels = "colorlevels=rimin=0.18:gimin=0.18:bimin=0.18:rimax=0.92:gimax=0.92:bimax=0.92:romin=0.14:gomin=0.05:bomin=0.0"
        tint = ",colorbalance=rh=0.62:gh=0.22:bh=-0.34:rm=0.38:gm=0.10:bm=-0.22"
        sigma = 40.0
        post_eq = ",eq=brightness=0.12:contrast=1.08:saturation=1.22"
    elif variant == "neon":
        # Cyberpunk magenta-cyan leak with subtle lift.
        levels = "colorlevels=rimin=0.18:gimin=0.18:bimin=0.18:rimax=0.92:gimax=0.92:bimax=0.92:romin=0.11:gomin=0.02:bomin=0.14"
        tint = ",colorbalance=rh=0.52:gh=-0.18:bh=0.64:rm=0.30:gm=-0.08:bm=0.44"
        sigma = 38.0
        post_eq = ",eq=brightness=0.10:contrast=1.10:saturation=1.30"
    elif variant == "exposure":
        # Bright shutter/exposure flash pop with crisp halation halo.
        levels = "colorlevels=rimin=0.20:gimin=0.20:bimin=0.20:rimax=0.88:gimax=0.88:bimax=0.88:romin=0.26:gomin=0.25:bomin=0.23"
        tint = ",colorbalance=rh=0.20:gh=0.14:bh=0.06"
        sigma = 30.0
        post_eq = ",eq=brightness=0.24:contrast=1.14"
    else:
        # "optical": pure warm-neutral cinema halation bloom peaking on the cut.
        levels = "colorlevels=rimin=0.26:gimin=0.26:bimin=0.26:rimax=0.92:gimax=0.92:bimax=0.92:romin=0.16:gomin=0.14:bomin=0.11"
        tint = ",colorbalance=rh=0.32:gh=0.12:bh=-0.14"
        sigma = 32.0
        post_eq = ",eq=brightness=0.16:contrast=1.10"

    base_l = f"{src_lbl}_base"
    rgb_l = f"{src_lbl}_rgb"
    scr_l = f"{src_lbl}_scr"
    hi_l = f"{src_lbl}_hi"
    hig_l = f"{src_lbl}_hig"
    fx_l = f"{src_lbl}_fx"

    dur_s = max(1.0 / float(fps), max(1, frames - 1) / float(fps))
    fade_mode = "in" if direction == "in" else "out"

    return [
        f"[{src_lbl}]split=2[{base_l}][{rgb_l}]",
        f"[{rgb_l}]format=gbrp,split=2[{scr_l}][{hi_l}]",
        f"[{hi_l}]{levels},gblur=sigma={sigma:.1f}{tint}[{hig_l}]",
        f"[{scr_l}][{hig_l}]blend=all_mode=screen:all_opacity=0.95"
        f"{post_eq},format=yuva420p,fade=t={fade_mode}:st=0:d={dur_s:.5f}:alpha=1[{fx_l}]",
        f"[{base_l}][{fx_l}]overlay=x=0:y=0:eof_action=pass:shortest=1:format=auto,format=yuv420p[{out_lbl}]",
    ]


def _build_flash_or_leak(name, a_frames, b_frames, fps, w, h):
    if name in ("warm_leak", "leak"):
        variant = "warm"
    elif name == "neon_leak":
        variant = "neon"
    elif name in ("flash", "exposure_flash", "impact"):
        variant = "exposure"
    else:
        variant = "optical"

    chains = [_norm_chain("0:v", "an", a_frames, fps, w, h),
              _norm_chain("1:v", "bn", b_frames, fps, w, h)]
    chains.extend(_bloom_segment_chains("an", "a_fx", a_frames, fps, "in", variant))
    chains.extend(_bloom_segment_chains("bn", "b_fx", b_frames, fps, "out", variant))
    chains.append("[a_fx][b_fx]concat=n=2:v=1:a=0,format=yuv420p[out]")
    return ";".join(chains)


def _build_glitch(name, a_frames, b_frames, fps, w, h):
    tear = name in ("glitch_tear", "glitch")
    bounds = overscan_bounds(name, w, h)
    pad_x = (bounds["os_w"] - w) // 2
    shift_mag = bounds["max_dx"]

    a_parts = []
    if a_frames >= 2:
        a_parts.append(f"rgbashift=rh=-8:bh=8:rv=2:bv=-2:edge=smear:enable='eq(n,{a_frames - 2})'")
    a_parts.append(f"rgbashift=rh=-18:bh=18:rv=5:bv=-5:edge=smear:enable='eq(n,{a_frames - 1})'")
    a_parts.append(f"eq=contrast=1.22:saturation=1.18:enable='eq(n,{a_frames - 1})'")

    b_parts = [
        "rgbashift=rh=16:bh=-16:rv=-4:bv=4:edge=smear:enable='eq(n,0)'",
        "eq=contrast=1.20:saturation=1.16:enable='eq(n,0)'",
    ]
    if b_frames >= 2:
        b_parts.append("rgbashift=rh=-10:bh=10:rv=2:bv=-2:edge=smear:enable='eq(n,1)'")
    if b_frames >= 3:
        b_parts.append("rgbashift=rh=4:bh=-4:edge=smear:enable='eq(n,2)'")

    chains = [_norm_chain("0:v", "an", a_frames, fps, w, h),
              _norm_chain("1:v", "bn", b_frames, fps, w, h)]
    if tear and pad_x > 0:
        a_x = f"clip({pad_x}+if(eq(n,{a_frames - 1}),{shift_mag},if(eq(n,{a_frames - 2}),{-shift_mag // 2},0)),0,{2 * pad_x})"
        b_x = f"clip({pad_x}+if(eq(n,0),{-shift_mag},if(eq(n,1),{shift_mag // 2},if(eq(n,2),{-shift_mag // 4},0))),0,{2 * pad_x})"
        chains.extend(_mirror_pad_chains("an", "a_mp", pad_x, 0, w, h, "agl"))
        chains.extend(_mirror_pad_chains("bn", "b_mp", pad_x, 0, w, h, "bgl"))
        chains.append(f"[a_mp]crop=w={w}:h={h}:x='{a_x}':y=0,{','.join(a_parts)},format=yuv420p[a_fx]")
        chains.append(f"[b_mp]crop=w={w}:h={h}:x='{b_x}':y=0,{','.join(b_parts)},format=yuv420p[b_fx]")
    else:
        chains.append(f"[an]{','.join(a_parts)},format=yuv420p[a_fx]")
        chains.append(f"[bn]{','.join(b_parts)},format=yuv420p[b_fx]")
    chains.append("[a_fx][b_fx]concat=n=2:v=1:a=0,format=yuv420p[out]")
    return ";".join(chains)


def _build_dissolve(name, total, fps, w, h):
    dur_s = max(1.0 / float(fps), max(1, total - 1) / float(fps))
    chains = [_norm_chain("0:v", "an", total, fps, w, h),
              _norm_chain("1:v", "bn", total, fps, w, h)]
    if name == "blur_dissolve":
        half = max(1, total // 2)
        a_b = [_gblur_axis("x", 12.0, 0, max(0, half - 1)), _gblur_axis("x", 26.0, half, total - 1)]
        b_b = [_gblur_axis("x", 26.0, 0, max(0, half - 1)), _gblur_axis("x", 12.0, half, total - 1)]
        chains.append(f"[an]{','.join(a_b)},format=yuv420p[a_fx]")
        chains.append(f"[bn]{','.join(b_b)},format=yuva420p,fade=t=in:st=0:d={dur_s:.5f}:alpha=1[b_fx]")
    else:
        chains.append("[an]null[a_fx]")
        chains.append(f"[bn]format=yuva420p,fade=t=in:st=0:d={dur_s:.5f}:alpha=1[b_fx]")
    chains.append("[a_fx][b_fx]overlay=x=0:y=0:eof_action=pass:shortest=1:format=auto,format=yuv420p[out]")
    return ";".join(chains)


def _build_dip(name, total, fps, w, h):
    color = "white" if name == "dip_white" else "black"
    half_a = max(1, (total + 1) // 2)
    half_b = max(1, total - half_a)
    d_a = max(1.0 / float(fps), max(1.0, half_a - 0.35) / float(fps))
    d_b = max(1.0 / float(fps), max(1.0, half_b - 0.1) / float(fps))
    chains = [
        _norm_chain("0:v", "an", half_a, fps, w, h),
        f"[1:v]setpts=PTS-STARTPTS,fps={fps},settb=1/{fps},"
        f"scale={w}:{h}:force_original_aspect_ratio=increase,"
        f"crop={w}:{h},setsar=1,trim=start_frame=0:end_frame={half_b},"
        f"setpts=PTS-STARTPTS,format=yuv420p[bn]",
        f"[an]fade=t=out:st=0:d={d_a:.5f}:color={color},format=yuv420p[a_fx]",
        f"[bn]fade=t=in:st=0:d={d_b:.5f}:color={color},format=yuv420p[b_fx]",
        "[a_fx][b_fx]concat=n=2:v=1:a=0,format=yuv420p[out]",
    ]
    return ";".join(chains)


def _build_slide(name, total, fps, w, h):
    swoosh = name.startswith("swoosh_")
    direction = name.split("_", 1)[1]
    bounds = overscan_bounds(name, w, h)
    pad_x = (bounds["os_w"] - w) // 2
    pad_y = (bounds["os_h"] - h) // 2
    dur_s = max(1.0 / float(fps), max(1, total - 1) / float(fps))
    ease_exp = 4.0 if swoosh else 3.0
    p_expr = f"pow(max(0,1-min(1,t/{dur_s:.5f})),{ease_exp:.1f})"
    denom = max(1, total - 1)

    chains = [_norm_chain("0:v", "an", total, fps, w, h),
              _norm_chain("1:v", "bn", total, fps, w, h)]
    chains.extend(_mirror_pad_chains("an", "a_mp", pad_x, pad_y, w, h, "asl"))

    if direction in ("left", "right"):
        sign = 1 if direction == "left" else -1
        shift = bounds["max_dx"]
        ax_expr = f"clip({pad_x}+{sign * shift}*(1-pow(max(0,1-min(1,n/{denom})),{ease_exp:.1f})),0,{2 * pad_x})"
        ay_expr = "0"
        ox_expr = f"{sign}*{w}*{p_expr}"
        oy_expr = "0"
        axis = "x"
    else:
        sign = 1 if direction == "up" else -1
        shift = bounds["max_dy"]
        ax_expr = "0"
        ay_expr = f"clip({pad_y}+{sign * shift}*(1-pow(max(0,1-min(1,n/{denom})),{ease_exp:.1f})),0,{2 * pad_y})"
        ox_expr = "0"
        oy_expr = f"{sign}*{h}*{p_expr}"
        axis = "y"

    b_blur = f",{_gblur_axis(axis, 20.0, 0, max(0, total // 2))}" if swoosh else ""
    a_blur = f",{_gblur_axis(axis, 16.0, max(0, total // 2), total - 1)}" if swoosh else ""

    chains.append(f"[a_mp]crop=w={w}:h={h}:x='{ax_expr}':y='{ay_expr}'{a_blur},format=yuv420p[a_fx]")
    chains.append(f"[bn]null{b_blur},format=yuv420p[b_fx]" if b_blur else "[bn]format=yuv420p[b_fx]")
    chains.append(
        f"[a_fx][b_fx]overlay=x='{ox_expr}':y='{oy_expr}':eof_action=pass:shortest=1:format=auto,"
        f"format=yuv420p[out]"
    )
    return ";".join(chains)


def _build_glow_match(total, fps, w, h, anchor_xy=None):
    """Cross-blend Clip A + Clip B with exponential screen-blended localized highlight bloom at anchor_xy."""
    cx, cy = _clamp_anchor(anchor_xy)
    half = max(1, total // 2)
    denom_a = max(1.0, half + 0.5)
    denom_b = max(1.0, total - half + 0.5)
    lead_b = max(0, half - 1)
    st_s = max(0.0, ((half - 1.0) if (total % 2 == 1) else (half - 1.5)) / float(fps))
    dur_s = max(1.0 / float(fps), 2.0 / float(fps))

    cw = min(w, max(16, _even(w * 0.45)))
    ch = min(h, max(16, _even(h * 0.45)))
    crop_x = max(0, min(w - cw, int(round(cx * w - cw * 0.5)) & ~1))
    crop_y = max(0, min(h - ch, int(round(cy * h - ch * 0.5)) & ~1))

    mw = max(64, (w // 4) & ~1)
    mh = max(36, (h // 4) & ~1)
    peak_t = max(1.0 / float(fps), half / float(fps))
    tail_d = max(1.0 / float(fps), max(1, total - 1 - half) / float(fps))
    src_d = (total / float(fps)) + 0.5

    ax_expr = f"clip(iw*{cx:.4f}*(1-1/zoom),0,iw-iw/zoom)"
    ay_expr = f"clip(ih*{cy:.4f}*(1-1/zoom),0,ih-ih/zoom)"

    return ";".join([
        _norm_chain("0:v", "an", total, fps, w, h),
        _norm_chain("1:v", "bn", total, fps, w, h),
        (
            f"[an]zoompan=z='1+0.08*pow(min(1,on/{denom_a:.2f}),2.0)':"
            f"x='{ax_expr}':y='{ay_expr}':d=1:s={w}x{h}:fps={fps},"
            f"setsar=1,settb=1/{fps},setpts=PTS-STARTPTS,format=yuv420p[a_fx]"
        ),
        (
            f"[bn]zoompan=z='1+0.08*pow(max(0,1-max(0,on-{lead_b})/{denom_b:.2f}),2.0)':"
            f"x='{ax_expr}':y='{ay_expr}':d=1:s={w}x{h}:fps={fps},"
            f"setsar=1,settb=1/{fps},setpts=PTS-STARTPTS,"
            f"format=yuva420p,fade=t=in:st={st_s:.5f}:d={dur_s:.5f}:alpha=1[b_fx]"
        ),
        "[a_fx][b_fx]overlay=x=0:y=0:eof_action=pass:shortest=1:format=auto,format=yuv420p,split=2[ab_base][ab_src]",
        "[ab_src]format=gbrp,split=2[ab_scr][ab_hi]",
        (
            f"[ab_hi]crop={cw}:{ch}:{crop_x}:{crop_y},"
            "colorlevels=rimin=0.20:gimin=0.20:bimin=0.20:rimax=0.90:gimax=0.90:bimax=0.90:"
            "romin=0.16:gomin=0.14:bomin=0.11,"
            f"pad=w={w}:h={h}:x={crop_x}:y={crop_y}:color=black,"
            "gblur=sigma=36.0,colorbalance=rh=0.35:gh=0.16:bh=-0.08[bloom_hi]"
        ),
        "[ab_scr][bloom_hi]blend=all_mode=screen:all_opacity=0.95,eq=brightness=0.15:contrast=1.10,format=rgba[bloom_rgba]",
        (
            f"color=c=white:s={mw}x{mh}:r={fps}:d={src_d:.4f},"
            f"format=gbrp,settb=1/{fps},setpts=PTS-STARTPTS,"
            f"fade=t=in:st=0:d={peak_t:.5f}:color=black,"
            f"fade=t=out:st={peak_t:.5f}:d={tail_d:.5f}:color=black,"
            f"trim=end_frame={total},setpts=PTS-STARTPTS,split=2[env1][env2]"
        ),
        "[env1][env2]blend=all_mode=multiply:shortest=1,"
        f"scale={w}:{h}:flags=bilinear,format=gbrp,extractplanes=r,format=gray[bloom_alpha]",
        "[bloom_rgba][bloom_alpha]alphamerge,format=rgba[bloom_keyed]",
        "[ab_base]format=rgba[ab_base_rgba]",
        f"[ab_base_rgba][bloom_keyed]overlay=0:0:format=rgb:shortest=1,format=yuv420p,setsar=1,settb=1/{fps}[out]",
    ])


def _lens_k_expr(name, total, fps):
    """Peak barrel (fisheye) or pincushion (lens_zoom) on the cut, easing in/out."""
    peak = -0.28 if name == "fisheye_punch" else 0.22
    k2 = -0.08 if name == "fisheye_punch" else 0.06
    half = max(1, total // 2)
    # Hold peak across the 2-frame cut window.
    return peak, k2, half


def _build_lens(name, total, fps, w, h, anchor_xy=None):
    cx, cy = _clamp_lens_anchor(anchor_xy)
    bounds = overscan_bounds(name, w, h)
    pad_x = (bounds["os_w"] - w) // 2
    pad_y = (bounds["os_h"] - h) // 2
    peak, k2, half = _lens_k_expr(name, total, fps)
    os_w, os_h = bounds["os_w"], bounds["os_h"]
    cx_os = (pad_x + cx * w) / float(os_w)
    cy_os = (pad_y + cy * h) / float(os_h)
    st_s = max(0.0, ((half - 1.0) if (total % 2 == 1) else (half - 1.5)) / float(fps))
    dur_s = max(1.0 / float(fps), 2.0 / float(fps))
    # Punch hardest on the 3 peak cut frames; milder on the shoulders.
    a_k = (
        f"lenscorrection=cx={cx_os:.4f}:cy={cy_os:.4f}:k1={peak * 0.45:.3f}:k2={k2 * 0.45:.3f}:"
        f"i=bilinear:fc=black:enable='between(n,{max(0, half - 2)},{max(0, half - 2)})',"
        f"lenscorrection=cx={cx_os:.4f}:cy={cy_os:.4f}:k1={peak:.3f}:k2={k2:.3f}:"
        f"i=bilinear:fc=black:enable='between(n,{max(0, half - 1)},{total - 1})'"
    )
    b_k = (
        f"lenscorrection=cx={cx_os:.4f}:cy={cy_os:.4f}:k1={peak:.3f}:k2={k2:.3f}:"
        f"i=bilinear:fc=black:enable='between(n,0,{half})',"
        f"lenscorrection=cx={cx_os:.4f}:cy={cy_os:.4f}:k1={peak * 0.45:.3f}:k2={k2 * 0.45:.3f}:"
        f"i=bilinear:fc=black:enable='between(n,{min(total - 1, half + 1)},{min(total - 1, half + 1)})'"
    )
    zoom_a = ""
    zoom_b = ""
    if name == "lens_zoom":
        denom_a = max(1.0, half + 0.5)
        denom_b = max(1.0, total - half + 0.5)
        lead_b = max(0, half - 1)
        zoom_a = (
            f",zoompan=z='1+0.18*pow(min(1,on/{denom_a:.2f}),2.0)':"
            f"x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s={w}x{h}:fps={fps},"
            f"setsar=1,settb=1/{fps},setpts=PTS-STARTPTS"
        )
        zoom_b = (
            f",zoompan=z='1+0.18*pow(max(0,1-max(0,on-{lead_b})/{denom_b:.2f}),2.0)':"
            f"x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s={w}x{h}:fps={fps},"
            f"setsar=1,settb=1/{fps},setpts=PTS-STARTPTS"
        )

    chains = [_norm_chain("0:v", "an", total, fps, w, h),
              _norm_chain("1:v", "bn", total, fps, w, h)]
    chains.extend(_mirror_pad_chains("an", "a_mp", pad_x, pad_y, w, h, "aln"))
    chains.extend(_mirror_pad_chains("bn", "b_mp", pad_x, pad_y, w, h, "bln"))
    chains.append(
        f"[a_mp]{a_k},crop={w}:{h}:{pad_x}:{pad_y},setsar=1{zoom_a},format=yuv420p[a_fx]"
    )
    chains.append(
        f"[b_mp]{b_k},crop={w}:{h}:{pad_x}:{pad_y},setsar=1{zoom_b},"
        f"format=yuva420p,fade=t=in:st={st_s:.5f}:d={dur_s:.5f}:alpha=1[b_fx]"
    )
    chains.append("[a_fx][b_fx]overlay=x=0:y=0:eof_action=pass:shortest=1:format=auto,format=yuv420p[out]")
    return ";".join(chains)


def _build_displace(total, fps, w, h):
    bounds = overscan_bounds("displace_warp", w, h)
    pad_x = (bounds["os_w"] - w) // 2
    pad_y = (bounds["os_h"] - h) // 2
    os_w, os_h = bounds["os_w"], bounds["os_h"]
    half = max(1, total // 2)
    st_s = max(0.0, ((half - 1.0) if (total % 2 == 1) else (half - 1.5)) / float(fps))
    dur_s = max(1.0 / float(fps), 2.0 / float(fps))
    src_d = (total / float(fps)) + 0.25
    amp = 28.0

    chains = [_norm_chain("0:v", "an", total, fps, w, h),
              _norm_chain("1:v", "bn", total, fps, w, h)]
    chains.extend(_mirror_pad_chains("an", "a_mp", pad_x, pad_y, w, h, "adw"))
    chains.extend(_mirror_pad_chains("bn", "b_mp", pad_x, pad_y, w, h, "bdw"))
    chains.extend([
        (
            f"color=c=gray:s={os_w}x{os_h}:r={fps}:d={src_d:.4f},format=gray,"
            f"geq=lum='128+{amp:.1f}*sin(2*PI*Y/{os_h}*3.0+N*0.55)',"
            f"trim=end_frame={total},setpts=PTS-STARTPTS,split=2[a_xmap][b_xmap]"
        ),
        (
            f"color=c=gray:s={os_w}x{os_h}:r={fps}:d={src_d:.4f},format=gray,"
            f"geq=lum='128+{amp:.1f}*sin(2*PI*X/{os_w}*2.4+N*0.48)',"
            f"trim=end_frame={total},setpts=PTS-STARTPTS,split=2[a_ymap][b_ymap]"
        ),
    ])
    chains.append("[a_mp][a_xmap][a_ymap]displace=edge=mirror,format=yuv420p[a_wp]")
    chains.append("[b_mp][b_xmap][b_ymap]displace=edge=mirror,format=yuv420p[b_wp]")
    chains.append(f"[a_wp]crop={w}:{h}:{pad_x}:{pad_y},setsar=1,format=yuv420p[a_fx]")
    chains.append(
        f"[b_wp]crop={w}:{h}:{pad_x}:{pad_y},setsar=1,"
        f"format=yuva420p,fade=t=in:st={st_s:.5f}:d={dur_s:.5f}:alpha=1[b_fx]"
    )
    chains.append("[a_fx][b_fx]overlay=x=0:y=0:eof_action=pass:shortest=1:format=auto,format=yuv420p[out]")
    return ";".join(chains)


def _impact_vf(name):
    if name == "impact_invert":
        return (
            "lutrgb=r=negval:g=negval:b=negval,"
            "eq=contrast=1.55:brightness=0.02:saturation=1.10"
        )
    return (
        "hue=s=0,eq=contrast=1.92:brightness=0.03,"
        "lutrgb=r='if(gt(val,138),min(255,val*1.12),val*0.42)':"
        "g='if(gt(val,138),min(255,val*1.12),val*0.42)':"
        "b='if(gt(val,138),min(255,val*1.12),val*0.42)'"
    )


def _build_impact_frame(name, a_frames, b_frames, fps, w, h):
    if name == "impact_frame_bw" and a_frames == b_frames and a_frames >= 3:
        # 3-frame manga impact cross-overlay (Maka scythe -> inverted 50/50 A+B -> lightning sword):
        # f0 = B&W high-contrast A, f1 = 50/50 inverted B&W overlay of A & B, f2 = B&W high-contrast B.
        # Pure per-frame blend (zero trim/concat PTS drift!).
        bw_vf = _impact_vf(name)
        inv_vf = (
            "hue=s=0,"
            "lutrgb=r='max(12,negval)':g='max(12,negval)':b='max(12,negval)',"
            "eq=contrast=1.45:brightness=0.03"
        )
        mid_n = a_frames // 2
        chains = [
            _norm_chain("0:v", "an", a_frames, fps, w, h),
            _norm_chain("1:v", "bn", b_frames, fps, w, h),
            "[an]split=2[a_bw_s][a_inv_s]",
            "[bn]split=2[b_bw_s][b_inv_s]",
            f"[a_bw_s]{bw_vf},format=yuv420p[ab]",
            f"[b_bw_s]{bw_vf},format=yuv420p[bb]",
            f"[a_inv_s]{inv_vf},format=yuv420p[ai]",
            f"[b_inv_s]{inv_vf},format=yuv420p[bi]",
            f"[ab][bb]blend=all_expr='if(lt(N,{mid_n}),A,B)',format=yuv420p[bw_edge]",
            "[ai][bi]blend=all_expr='(A+B)/2',format=yuv420p[mid_ov]",
            f"[bw_edge][mid_ov]blend=all_expr='if(eq(N,{mid_n}),B,A)',format=yuv420p[out]",
        ]
        return ";".join(chains)
    vf = _impact_vf(name)
    chains = [
        _norm_chain("0:v", "an", a_frames, fps, w, h),
        _norm_chain("1:v", "bn", b_frames, fps, w, h),
        f"[an]{vf},format=yuv420p[a_fx]",
        f"[bn]{vf},format=yuv420p[b_fx]",
        "[a_fx][b_fx]concat=n=2:v=1:a=0,format=yuv420p[out]",
    ]
    return ";".join(chains)


def _build_breath_blackout(a_frames, b_frames, fps, w, h):
    # Consume both inputs so the graph contract stays valid, then paint pitch black.
    chains = [
        _norm_chain("0:v", "an", a_frames, fps, w, h),
        _norm_chain("1:v", "bn", b_frames, fps, w, h),
        "[an][bn]concat=n=2:v=1:a=0,"
        f"drawbox=x=0:y=0:w={w}:h={h}:color=black:t=fill,format=yuv420p[out]",
    ]
    return ";".join(chains)


def build_bridge_graph(name, overlap_frames=None, fps=DEFAULT_FPS,
                       width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT, anchor_xy=None,
                       peak_blur=None):
    """Build an FFmpeg ``filter_complex`` graph taking ``[0:v]`` and ``[1:v]`` to ``[out]``.

    Frame contract (see :func:`split_frames`):
    - ``"butt"`` transitions expect ``a_frames`` from ``[0:v]`` and ``b_frames``
      from ``[1:v]`` and output exact ``a_frames + b_frames`` frames.
    - ``"overlap"`` transitions expect ``out_frames`` from each input and
      output exact ``out_frames`` frames.
    """
    spec = BRIDGE_SPECS.get(name)
    if spec is None:
        raise ValueError(f"Unknown bridge transition: {name!r}")
    w = _even_floor(width)
    h = _even_floor(height)
    fps = int(fps)
    mode, a_frames, b_frames, out_frames = split_frames(name, overlap_frames)
    kind = spec["kind"]

    if kind == "shake":
        return _build_shake(name, a_frames, b_frames, fps, w, h)
    if kind == "whip":
        return _build_whip(name, out_frames, fps, w, h, peak_blur=peak_blur)
    if kind == "whip_zoom":
        return _build_whip_zoom(name, out_frames, fps, w, h, anchor_xy=anchor_xy)
    if kind == "glow_match":
        return _build_glow_match(out_frames, fps, w, h, anchor_xy=anchor_xy)
    if kind == "spin":
        return _build_spin(name, out_frames, fps, w, h)
    if kind in ("flash", "leak"):
        return _build_flash_or_leak(name, a_frames, b_frames, fps, w, h)
    if kind == "glitch":
        return _build_glitch(name, a_frames, b_frames, fps, w, h)
    if kind == "dissolve":
        return _build_dissolve(name, out_frames, fps, w, h)
    if kind == "dip":
        return _build_dip(name, out_frames, fps, w, h)
    if kind in ("slide", "swoosh"):
        return _build_slide(name, out_frames, fps, w, h)
    if kind == "lens":
        return _build_lens(name, out_frames, fps, w, h, anchor_xy=anchor_xy)
    if kind == "displace":
        return _build_displace(out_frames, fps, w, h)
    if kind == "impact_frame":
        return _build_impact_frame(name, a_frames, b_frames, fps, w, h)
    if kind == "blackout":
        return _build_breath_blackout(a_frames, b_frames, fps, w, h)
    raise ValueError(f"Unsupported transition kind {kind!r} for {name!r}")


bridge_filtergraph = build_bridge_graph


def render_bridge(run_fn, shot_a_path, shot_b_path, name, overlap_frames, dest, enc_args,
                  fps=DEFAULT_FPS, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT,
                  a_start_frame=None, b_start_frame=0, anchor_xy=None, peak_blur=None):
    """Render a tiny micro-bridge clip between ``shot_a_path`` and ``shot_b_path``.

    Pass explicit ``a_start_frame`` (and ``b_start_frame``) for guaranteed
    frame-exact slicing; if ``a_start_frame`` is ``None``, ``-sseof`` is used.
    Returns exact ``out_frames`` written to ``dest``.
    """
    mode, a_frames, b_frames, out_frames = split_frames(name, overlap_frames)
    graph = build_bridge_graph(
        name, out_frames, fps=fps, width=width, height=height, anchor_xy=anchor_xy,
        peak_blur=peak_blur,
    )

    if a_start_frame is None:
        in_a = ["-sseof", f"-{(a_frames + 0.05) / float(fps):.6f}", "-i", str(shot_a_path)]
    else:
        ss_a = 0.0 if a_start_frame <= 0 else max(0.0, (a_start_frame - 0.05) / float(fps))
        t_a = (a_frames + 1.0) / float(fps)
        in_a = ["-ss", f"{ss_a:.6f}", "-t", f"{t_a:.6f}", "-i", str(shot_a_path)]

    ss_b = 0.0 if b_start_frame <= 0 else max(0.0, (b_start_frame - 0.05) / float(fps))
    t_b = (b_frames + 1.0) / float(fps)
    in_b = ["-ss", f"{ss_b:.6f}", "-t", f"{t_b:.6f}", "-i", str(shot_b_path)]

    run_fn([
        *in_a, *in_b,
        "-filter_complex", graph,
        "-map", "[out]",
        "-an",
        "-frames:v", str(out_frames),
        *enc_args,
        str(dest),
    ])
    return out_frames
