"""Context-aware camera & flow presets for AnimeEditorPlus (Hollywood V7).

Pure-stdlib at import time: ZERO top-level cv2/numpy imports so planners,
directors, and unit tests run cleanly under ``python -B -S``.
All frame-processing functions lazy-import OpenCV/NumPy on demand and enforce
mathematically guaranteed Zero-OOB warping (never BORDER_REFLECT_101).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Public preset identifiers & hard guardrails
# ---------------------------------------------------------------------------

PRESET_FUSION_CARRY = "fusion_carry"
PRESET_SPEEDGRAPH_WHIP = "speedgraph_whip"
PRESET_IMPACT_SHAKE = "impact_shake"
PRESET_CINEMATIC_BREATH = "cinematic_breath"

VALID_PRESETS: tuple[str, ...] = (
    PRESET_FUSION_CARRY,
    PRESET_SPEEDGRAPH_WHIP,
    PRESET_IMPACT_SHAKE,
    PRESET_CINEMATIC_BREATH,
)

# Routing & safety limits
SPEEDGRAPH_MIN_FB_MAG = 0.011
IMPACT_SHAKE_COOLDOWN_SLOTS = 4
IMPACT_SHAKE_MAX_PER_EDIT = 2
STATIC_REFRAME_MAX = 0.06

# Fusion Carry parameters (V6.1 artifact-free proven bounds)
FUSION_TAIL_FRAMES = 6
FUSION_HEAD_FRAMES = 8
FUSION_BLUR_CUT_FRAMES = 2
FUSION_EASE_POWER = 3.0
FUSION_MAX_DX = 0.085
FUSION_MAX_DY = 0.035
FUSION_MAX_ROT_DEG = 6.0
FUSION_MAX_ZOOM = 1.14
FUSION_BASE_ZOOM_MID = 1.00
FUSION_BASE_ZOOM_CUT = 1.04
FUSION_BLUR_MAX_K = 23
FUSION_DARKNESS_DIP = 0.18
FUSION_SOFT_GLOW_NORMAL = 0.24
FUSION_SOFT_GLOW_DROP = 0.36

# SpeedGraph Whip parameters (HopeEdits crisp nearest-frame U-curve)
SPEEDGRAPH_DEFAULT_EDGE_MULT = 3.2
SPEEDGRAPH_MIN_EDGE_MULT = 3.0
SPEEDGRAPH_MAX_EDGE_MULT = 3.6
SPEEDGRAPH_DEFAULT_MID_MULT = 1.0
SPEEDGRAPH_DEFAULT_POWER = 2.6

# Impact Shake parameters (short damped trauma burst, zero constant wobble)
IMPACT_SHAKE_FRAMES = 7
IMPACT_SHAKE_DECAY = 0.45
IMPACT_SHAKE_MAX_DX = 0.035
IMPACT_SHAKE_MAX_ROT_DEG = 3.0

# Cinematic Breath parameters (rock-steady hero framing, gentle scale drift)
BREATH_SCALE_START = 1.00
BREATH_SCALE_END = 1.035
BREATH_CROSS_DISSOLVE_FRAMES = 4
BREATH_SOFT_GLOW_PEAK = 0.08


# Adaptive native_cos_sim attenuation (glide WITH already-matched camera cuts)
FUSION_COS_SIM_ATTEN_START = 0.45
FUSION_COS_SIM_ATTEN_FULL = 0.60
FUSION_COS_SIM_MIN_WARP_SCALE = 0.60


def compute_fusion_warp_scale(native_cos_sim: float | None) -> float:
    """Smoothly attenuate fusion_carry virtual dx/dy/rot when native cuts already align.

    Returns ``1.0`` when ``native_cos_sim`` is ``None`` or ``<= 0.45``, linearly
    ramps down to ``0.60`` (~40% reduction) at ``>= 0.60``, and preserves the
    full 2f+2f directional cut blur + Darkness->SoftGlow bridge.
    """
    if native_cos_sim is None:
        return 1.0
    cs = float(native_cos_sim)
    if cs <= FUSION_COS_SIM_ATTEN_START:
        return 1.0
    if cs >= FUSION_COS_SIM_ATTEN_FULL:
        return FUSION_COS_SIM_MIN_WARP_SCALE
    u = (cs - FUSION_COS_SIM_ATTEN_START) / (FUSION_COS_SIM_ATTEN_FULL - FUSION_COS_SIM_ATTEN_START)
    return 1.0 - (1.0 - FUSION_COS_SIM_MIN_WARP_SCALE) * u


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def clamp_static_reframe(dx_frac: float = 0.0, dy_frac: float = 0.0) -> tuple[float, float]:
    """Clamp static per-slot hero framing offset to safe bounds (±0.06)."""
    return (
        _clamp(dx_frac, -STATIC_REFRAME_MAX, STATIC_REFRAME_MAX),
        _clamp(dy_frac, -STATIC_REFRAME_MAX, STATIC_REFRAME_MAX),
    )


def _impact_shake_allowed(recent_presets: Sequence[str]) -> tuple[bool, str]:
    """Check both per-edit cap (<= 2) and cooldown (>= 4 slots) for impact_shake."""
    total_impacts = sum(1 for p in recent_presets if p == PRESET_IMPACT_SHAKE)
    if total_impacts >= IMPACT_SHAKE_MAX_PER_EDIT:
        return False, f"impact_shake cap reached ({total_impacts}/{IMPACT_SHAKE_MAX_PER_EDIT})"
    window = recent_presets[-IMPACT_SHAKE_COOLDOWN_SLOTS:] if IMPACT_SHAKE_COOLDOWN_SLOTS > 0 else ()
    if PRESET_IMPACT_SHAKE in window:
        return False, f"impact_shake cooldown active (need >= {IMPACT_SHAKE_COOLDOWN_SLOTS} slots)"
    return True, "ok"


def _infer_bridge_vector(
    slot_meta: Mapping[str, Any],
    next_slot_meta: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Build clamped fusion_carry bridge parameters from explicit overrides or flow metadata."""
    override = slot_meta.get("bridge_out") or slot_meta.get("bridge") or {}
    if override:
        dx = _clamp(override.get("dx", -0.075), -FUSION_MAX_DX, FUSION_MAX_DX)
        dy = _clamp(override.get("dy", 0.015), -FUSION_MAX_DY, FUSION_MAX_DY)
        rot_deg = _clamp(override.get("rot_deg", -5.0), -FUSION_MAX_ROT_DEG, FUSION_MAX_ROT_DEG)
        zoom_peak = _clamp(override.get("zoom_peak", 1.12), 1.0, FUSION_MAX_ZOOM)
        return {
            "dx": round(dx, 5),
            "dy": round(dy, 5),
            "rot_deg": round(rot_deg, 4),
            "zoom_peak": round(zoom_peak, 4),
        }

    fb_dx = float(slot_meta.get("fb_dx", -0.01))
    fb_dy = float(slot_meta.get("fb_dy", 0.0))
    fb_curl = float(slot_meta.get("fb_curl", 0.0))
    orbit_dir = str(slot_meta.get("orbit_dir", "R2L"))

    sign_x = -1.0 if (orbit_dir == "R2L" or fb_dx < 0.0) else 1.0
    if next_slot_meta is not None:
        next_dir = str(next_slot_meta.get("orbit_dir", orbit_dir))
        if next_dir in ("R2L", "L2R"):
            sign_x = -1.0 if next_dir == "R2L" else 1.0

    mag = max(0.008, float(slot_meta.get("fb_mag", 0.015)))
    strength = _clamp(0.75 + 10.0 * mag, 0.80, 1.00)
    dx = _clamp(sign_x * 0.080 * strength, -FUSION_MAX_DX, FUSION_MAX_DX)
    dy_sign = 1.0 if fb_dy >= 0.0 else -1.0
    dy = _clamp(dy_sign * min(0.025, abs(fb_dy) * 1.4 + 0.010), -FUSION_MAX_DY, FUSION_MAX_DY)
    rot_sign = -1.0 if (fb_curl < 0.0 or sign_x < 0.0) else 1.0
    rot_deg = _clamp(rot_sign * 3.5 * strength, -FUSION_MAX_ROT_DEG, FUSION_MAX_ROT_DEG)
    zoom_peak = _clamp(1.10 + 0.04 * (strength - 0.80) / 0.20, 1.0, FUSION_MAX_ZOOM)
    return {
        "dx": round(dx, 5),
        "dy": round(dy, 5),
        "rot_deg": round(rot_deg, 4),
        "zoom_peak": round(zoom_peak, 4),
    }


def _build_preset_config(
    name: str,
    slot_meta: Mapping[str, Any],
    next_slot_meta: Mapping[str, Any] | None,
    reason: str,
    rejected_preset: str | None = None,
) -> dict[str, Any]:
    rx, ry = clamp_static_reframe(
        float(slot_meta.get("static_reframe_x", 0.0)),
        float(slot_meta.get("static_reframe_y", 0.0)),
    )
    is_drop = bool(slot_meta.get("is_drop", False))
    pose_aligned = bool(slot_meta.get("pose_aligned", False))
    sg_in = slot_meta.get("speed_graph") or {}
    sh_in = slot_meta.get("shake") or {}
    br_in = slot_meta.get("breath") or {}

    cfg: dict[str, Any] = {
        "name": name,
        "preset": name,
        "reason": reason,
        "rejected_preset": rejected_preset,
        "static_reframe_x": round(rx, 5),
        "static_reframe_y": round(ry, 5),
        "is_drop": is_drop,
        "pose_aligned": pose_aligned,
        "manga_invert_first": False,
        "cross_dissolve_in_frames": 0,
        "speed_curve": {
            "edge_mult": 1.0,
            "mid_mult": 1.0,
            "power": SPEEDGRAPH_DEFAULT_POWER,
        },
        "bridge": None,
        "shake": None,
        "breath": None,
    }

    if name == PRESET_FUSION_CARRY:
        b = _infer_bridge_vector(slot_meta, next_slot_meta)
        raw_cs = slot_meta.get("native_cos_sim")
        if raw_cs is None:
            raw_cs = slot_meta.get("out_native_cos_sim")
        if raw_cs is None and next_slot_meta is not None:
            raw_cs = next_slot_meta.get("in_native_cos_sim")
        warp_scale = compute_fusion_warp_scale(float(raw_cs) if raw_cs is not None else None)
        cfg["bridge"] = {
            "tail_frames": FUSION_TAIL_FRAMES,
            "head_frames": FUSION_HEAD_FRAMES,
            "blur_cut_frames": FUSION_BLUR_CUT_FRAMES,
            "ease_power": FUSION_EASE_POWER,
            "dx": b["dx"],
            "dy": b["dy"],
            "rot_deg": b["rot_deg"],
            "zoom_peak": b["zoom_peak"],
            "warp_scale": round(warp_scale, 4),
            "native_cos_sim": round(float(raw_cs), 4) if raw_cs is not None else None,
            "max_k": FUSION_BLUR_MAX_K,
            "darkness_dip": FUSION_DARKNESS_DIP,
            "soft_glow_normal": FUSION_SOFT_GLOW_NORMAL,
            "soft_glow_drop": FUSION_SOFT_GLOW_DROP,
        }
        cfg["speed_curve"] = {
            "edge_mult": round(_clamp(sg_in.get("edge_mult", 2.5), 1.4, 3.0), 3),
            "mid_mult": round(_clamp(sg_in.get("mid_mult", 1.0), 0.85, 1.3), 3),
            "power": round(_clamp(sg_in.get("power", 2.4), 1.6, 3.4), 3),
        }
    elif name == PRESET_SPEEDGRAPH_WHIP:
        cfg["speed_curve"] = {
            "edge_mult": round(
                _clamp(
                    sg_in.get("edge_mult", SPEEDGRAPH_DEFAULT_EDGE_MULT),
                    SPEEDGRAPH_MIN_EDGE_MULT,
                    SPEEDGRAPH_MAX_EDGE_MULT,
                ),
                3,
            ),
            "mid_mult": round(_clamp(sg_in.get("mid_mult", SPEEDGRAPH_DEFAULT_MID_MULT), 0.85, 1.25), 3),
            "power": round(_clamp(sg_in.get("power", SPEEDGRAPH_DEFAULT_POWER), 2.0, 3.4), 3),
        }
    elif name == PRESET_IMPACT_SHAKE:
        wants_invert = bool(slot_meta.get("manga_invert_first", False))
        cfg["manga_invert_first"] = bool(wants_invert and pose_aligned)
        cfg["shake"] = {
            "frames": int(_clamp(sh_in.get("frames", IMPACT_SHAKE_FRAMES), 4, IMPACT_SHAKE_FRAMES)),
            "decay": round(_clamp(sh_in.get("decay", IMPACT_SHAKE_DECAY), 0.35, 0.75), 3),
            "max_dx": round(_clamp(sh_in.get("max_dx", IMPACT_SHAKE_MAX_DX), 0.005, IMPACT_SHAKE_MAX_DX), 5),
            "max_rot_deg": round(
                _clamp(sh_in.get("max_rot_deg", IMPACT_SHAKE_MAX_ROT_DEG), 0.3, IMPACT_SHAKE_MAX_ROT_DEG),
                3,
            ),
            "seed": int(slot_meta.get("idx", 0)),
        }
        cfg["speed_curve"] = {
            "edge_mult": round(_clamp(sg_in.get("edge_mult", 1.8), 1.0, 2.6), 3),
            "mid_mult": round(_clamp(sg_in.get("mid_mult", 1.0), 0.9, 1.2), 3),
            "power": round(_clamp(sg_in.get("power", 2.4), 1.6, 3.2), 3),
        }
    elif name == PRESET_CINEMATIC_BREATH:
        xdiss = int(slot_meta.get("cross_dissolve_in_frames", 0))
        cfg["cross_dissolve_in_frames"] = int(_clamp(xdiss, 0, BREATH_CROSS_DISSOLVE_FRAMES))
        cfg["breath"] = {
            "scale_start": round(_clamp(br_in.get("scale_start", BREATH_SCALE_START), 1.0, 1.02), 4),
            "scale_end": round(_clamp(br_in.get("scale_end", BREATH_SCALE_END), 1.0, 1.05), 4),
            "soft_glow_peak": round(_clamp(br_in.get("soft_glow_peak", BREATH_SOFT_GLOW_PEAK), 0.0, 0.22), 4),
        }
        cfg["speed_curve"] = {
            "edge_mult": 1.0,
            "mid_mult": 1.0,
            "power": 1.0,
        }

    return cfg


def select_preset(
    slot_meta: Mapping[str, Any],
    next_slot_meta: Mapping[str, Any] | None = None,
    recent_presets: Sequence[str] = (),
) -> dict[str, Any]:
    """Select the context-appropriate flow preset with hard safety gates.

    Enforces:
      - ``speedgraph_whip`` strictly gated to fast clips (``fb_mag >= 0.011``).
      - ``impact_shake`` strictly limited to ``explosion_impact`` / heavy hits,
        cooldown ``>= 4`` slots, and max ``2`` per edit.
      - ``cinematic_breath`` for slow / dramatic hero-hold beats.
      - ``fusion_carry`` for fast movement / orbital / non-match transitions.
    """
    action_class = str(slot_meta.get("action_class", "")).strip().lower()
    role = str(slot_meta.get("role", "")).strip().lower()
    fb_mag = float(slot_meta.get("fb_mag", 0.0))
    is_impact = action_class == "explosion_impact" or role == "impact" or bool(slot_meta.get("is_impact", False))
    is_hold = action_class == "dramatic_hero_hold" or role == "hold"
    is_strike = action_class == "fast_strike_smear" or bool(slot_meta.get("has_smear_exit", False))
    is_orbit = action_class == "fast_orbit"
    requested = str(slot_meta.get("preset") or slot_meta.get("requested_preset") or "").strip().lower()
    rejected: str | None = None

    # Honor explicit requests only when safety gates pass.
    if requested in VALID_PRESETS:
        if requested == PRESET_SPEEDGRAPH_WHIP:
            if fb_mag >= SPEEDGRAPH_MIN_FB_MAG:
                return _build_preset_config(
                    PRESET_SPEEDGRAPH_WHIP,
                    slot_meta,
                    next_slot_meta,
                    reason="explicit speedgraph_whip on fast clip",
                )
            rejected = PRESET_SPEEDGRAPH_WHIP
            fallback = PRESET_CINEMATIC_BREATH if (is_hold or fb_mag < 0.006) else PRESET_FUSION_CARRY
            return _build_preset_config(
                fallback,
                slot_meta,
                next_slot_meta,
                reason=f"refused speedgraph_whip: slow clip (fb_mag={fb_mag:.4f} < {SPEEDGRAPH_MIN_FB_MAG})",
                rejected_preset=rejected,
            )

        if requested == PRESET_IMPACT_SHAKE:
            allowed, gate_msg = _impact_shake_allowed(recent_presets)
            if is_impact and allowed:
                return _build_preset_config(
                    PRESET_IMPACT_SHAKE,
                    slot_meta,
                    next_slot_meta,
                    reason="explicit impact_shake on explosion/impact",
                )
            rejected = PRESET_IMPACT_SHAKE
            why = gate_msg if is_impact else f"not an explosion/impact slot (action_class={action_class!r})"
            fallback = PRESET_SPEEDGRAPH_WHIP if (is_strike and fb_mag >= SPEEDGRAPH_MIN_FB_MAG) else (
                PRESET_CINEMATIC_BREATH if is_hold else PRESET_FUSION_CARRY
            )
            return _build_preset_config(
                fallback,
                slot_meta,
                next_slot_meta,
                reason=f"refused impact_shake: {why}",
                rejected_preset=rejected,
            )

        return _build_preset_config(
            requested,
            slot_meta,
            next_slot_meta,
            reason=f"explicit {requested}",
        )

    # Automatic context-aware routing.
    if is_impact:
        allowed, gate_msg = _impact_shake_allowed(recent_presets)
        if allowed:
            return _build_preset_config(
                PRESET_IMPACT_SHAKE,
                slot_meta,
                next_slot_meta,
                reason="explosion_impact beat with cooldown & cap available",
            )
        fallback = PRESET_SPEEDGRAPH_WHIP if fb_mag >= SPEEDGRAPH_MIN_FB_MAG else PRESET_FUSION_CARRY
        return _build_preset_config(
            fallback,
            slot_meta,
            next_slot_meta,
            reason=f"impact_shake gated ({gate_msg}); routed to {fallback}",
            rejected_preset=PRESET_IMPACT_SHAKE,
        )

    if is_hold:
        return _build_preset_config(
            PRESET_CINEMATIC_BREATH,
            slot_meta,
            next_slot_meta,
            reason="dramatic_hero_hold / hold beat",
        )

    if fb_mag < SPEEDGRAPH_MIN_FB_MAG:
        fallback = PRESET_FUSION_CARRY if (is_orbit or role in ("flow", "drop") or fb_mag >= 0.006) else PRESET_CINEMATIC_BREATH
        return _build_preset_config(
            fallback,
            slot_meta,
            next_slot_meta,
            reason=f"slow clip (fb_mag={fb_mag:.4f} < {SPEEDGRAPH_MIN_FB_MAG}); speedgraph_whip disallowed",
        )

    if is_orbit:
        return _build_preset_config(
            PRESET_FUSION_CARRY,
            slot_meta,
            next_slot_meta,
            reason="fast_orbit continuous camera carry",
        )

    if is_strike or role == "burst":
        # Non-match orbit transition after repeated whips uses fusion_carry for smooth continuity.
        non_match = False
        if next_slot_meta is not None:
            cur_dir = str(slot_meta.get("orbit_dir", ""))
            nxt_dir = str(next_slot_meta.get("orbit_dir", ""))
            non_match = bool(cur_dir and nxt_dir and cur_dir != nxt_dir)
        if non_match and len(recent_presets) >= 2 and all(
            p == PRESET_SPEEDGRAPH_WHIP for p in recent_presets[-2:]
        ):
            return _build_preset_config(
                PRESET_FUSION_CARRY,
                slot_meta,
                next_slot_meta,
                reason="non-match after 2 consecutive whips; bridged with fusion_carry",
            )
        return _build_preset_config(
            PRESET_SPEEDGRAPH_WHIP,
            slot_meta,
            next_slot_meta,
            reason="fast strike/burst clip meets fb_mag gate",
        )

    return _build_preset_config(
        PRESET_FUSION_CARRY,
        slot_meta,
        next_slot_meta,
        reason="fast action default camera carry",
    )


# ---------------------------------------------------------------------------
# Pure-stdlib kinematic curves (testable without cv2/numpy)
# ---------------------------------------------------------------------------

# Long unbroken sakuga cut preservation (>= 2.0s at 24fps)
LONG_SAKUGA_MIN_FRAMES = 48
LONG_SAKUGA_WHIP_EDGE_FRAMES = 5


def build_speed_graph_speeds(
    n_out_frames: int,
    edge_mult: float = SPEEDGRAPH_DEFAULT_EDGE_MULT,
    mid_mult: float = SPEEDGRAPH_DEFAULT_MID_MULT,
    power: float = SPEEDGRAPH_DEFAULT_POWER,
    edge_frames: int | None = None,
) -> tuple[list[float], list[float]]:
    """HopeEdits-style U-shaped speed-graph curve: fast in -> crisp mid -> fast out.

    For long unbroken sakuga cuts (``n_out_frames >= 48``, i.e. ``>= 2.0s`` at 24fps),
    only the outer ``5`` edge frames whip while the entire interior plateau holds
    strictly at ``mid_mult`` (``1.0x`` untouched native animation).
    """
    n = max(1, int(n_out_frames))
    if n == 1:
        return [float(mid_mult)], [0.0]
    if abs(edge_mult - mid_mult) < 1e-6:
        sp = _clamp(mid_mult, 0.72, 4.8)
        return [sp] * n, [i * sp for i in range(n)]

    ef = edge_frames
    if ef is None and n >= LONG_SAKUGA_MIN_FRAMES:
        ef = LONG_SAKUGA_WHIP_EDGE_FRAMES

    speeds: list[float] = []
    if ef is not None and ef > 0 and n > 2 * ef:
        mid_s = _clamp(mid_mult, 0.72, 4.8)
        edge_s = _clamp(edge_mult, 0.72, 4.8)
        for i in range(n):
            dist = min(i, (n - 1) - i)
            if dist < ef:
                edge_w = ((ef - dist) / float(ef)) ** float(power)
                s = mid_s + (edge_s - mid_s) * edge_w
                speeds.append(_clamp(s, 0.72, 4.8))
            else:
                speeds.append(mid_s)
    else:
        for i in range(n):
            u = -1.0 + 2.0 * (i / float(n - 1))
            edge_w = abs(u) ** float(power)
            s = float(mid_mult) + (float(edge_mult) - float(mid_mult)) * edge_w
            speeds.append(_clamp(s, 0.72, 4.8))

    src_pos = [0.0]
    for i in range(1, n):
        src_pos.append(src_pos[-1] + 0.5 * (speeds[i - 1] + speeds[i]))
    return speeds, src_pos


def compute_damped_shake_offset(
    k: int,
    *,
    max_dx: float = IMPACT_SHAKE_MAX_DX,
    max_rot_deg: float = IMPACT_SHAKE_MAX_ROT_DEG,
    decay: float = IMPACT_SHAKE_DECAY,
    n_frames: int = IMPACT_SHAKE_FRAMES,
    seed: int = 0,
) -> dict[str, float]:
    """Short exponentially-damped impact trauma shake (strictly zero after n_frames).

    Frame ``k=0`` delivers the crisp initial shockwave; exponential decay
    ``exp(-decay * k)`` with a gentle final-frame taper guarantees ``|dx| < 0.002``
    by frame 7 (index 6) and strictly ``0.0`` for ``k >= n_frames``.
    """
    if k < 0 or k >= n_frames:
        return {"dx_frac": 0.0, "dy_frac": 0.0, "rot_deg": 0.0, "envelope": 0.0}

    max_dx = _clamp(max_dx, 0.0, IMPACT_SHAKE_MAX_DX)
    max_rot_deg = _clamp(max_rot_deg, 0.0, IMPACT_SHAKE_MAX_ROT_DEG)
    env = math.exp(-float(decay) * float(k))
    # Smooth end taper on final active frame so residual settles cleanly < 0.002 even at max_dx=0.035.
    if k == n_frames - 1:
        env *= 0.5

    phase = float(seed) * 1.6180339
    sx = math.cos(k * 2.35 + phase)
    sy = math.sin(k * 2.95 + phase * 0.7)
    sr = math.sin(k * 2.15 + phase + 0.4)

    return {
        "dx_frac": _clamp(max_dx * env * sx, -IMPACT_SHAKE_MAX_DX, IMPACT_SHAKE_MAX_DX),
        "dy_frac": _clamp(max_dx * 0.55 * env * sy, -0.020, 0.020),
        "rot_deg": _clamp(max_rot_deg * env * sr, -IMPACT_SHAKE_MAX_ROT_DEG, IMPACT_SHAKE_MAX_ROT_DEG),
        "envelope": env,
    }


def _required_oob_zoom(
    dx_frac: float,
    dy_frac: float,
    rot_deg: float,
    w: int,
    h: int,
    margin: float = 0.015,
) -> float:
    """Exact inverse-corner minimum zoom so 100% of output pixels stay strictly inside source."""
    adx = abs(float(dx_frac))
    ady = abs(float(dy_frac))
    rad = math.radians(abs(float(rot_deg)))
    c, s = math.cos(rad), math.sin(rad)
    aspect = float(w) / max(1.0, float(h))
    s_x = c * (1.0 + 2.0 * adx) + (1.0 / aspect) * s * (1.0 + 2.0 * ady) + margin
    s_y = aspect * s * (1.0 + 2.0 * adx) + c * (1.0 + 2.0 * ady) + margin
    return max(1.0, s_x, s_y)


def compute_frame_params(
    preset_cfg: Mapping[str, Any],
    k: int,
    n_frames: int,
    *,
    w: int = 1920,
    h: int = 1080,
    in_bridge: Mapping[str, Any] | None = None,
    out_bridge: Mapping[str, Any] | None = None,
    in_is_drop: bool = False,
) -> dict[str, Any]:
    """Compute per-frame transform, cut blur, exposure, and manga-invert flags."""
    name = str(preset_cfg.get("name") or preset_cfg.get("preset") or PRESET_FUSION_CARRY)
    base_dx = float(preset_cfg.get("static_reframe_x", 0.0))
    base_dy = float(preset_cfg.get("static_reframe_y", 0.0))
    base_dx, base_dy = clamp_static_reframe(base_dx, base_dy)

    dx_frac = base_dx
    dy_frac = base_dy
    rot_deg = 0.0
    zoom = 1.0
    vx_px = 0.0
    vy_px = 0.0
    shutter = 0.0
    darkness_dip = 0.0
    soft_glow = 0.0
    manga_invert = False

    if name == PRESET_FUSION_CARRY:
        head_f = FUSION_HEAD_FRAMES
        tail_f = FUSION_TAIL_FRAMES
        blur_f = FUSION_BLUR_CUT_FRAMES
        ease_p = FUSION_EASE_POWER

        if in_bridge is not None and k < head_f:
            u = k / float(max(1, head_f - 1))
            rem = (1.0 - u) ** ease_p
            b_dx = _clamp(in_bridge.get("dx", -0.075), -FUSION_MAX_DX, FUSION_MAX_DX)
            b_dy = _clamp(in_bridge.get("dy", 0.015), -FUSION_MAX_DY, FUSION_MAX_DY)
            b_rot = _clamp(in_bridge.get("rot_deg", -3.5), -FUSION_MAX_ROT_DEG, FUSION_MAX_ROT_DEG)
            w_scale = float(in_bridge.get("warp_scale", compute_fusion_warp_scale(in_bridge.get("native_cos_sim"))))
            w_scale = _clamp(w_scale, FUSION_COS_SIM_MIN_WARP_SCALE, 1.0)
            w_dx = b_dx * w_scale
            w_dy = b_dy * w_scale
            w_rot = b_rot * w_scale

            dx_frac += -w_dx * rem
            dy_frac += -w_dy * rem
            rot_deg += -w_rot * rem

            # Match outgoing zoom-in momentum across k=0..2 (ZERO zoom-out bounce!),
            # then smoothly cosine-settle back to 1.00 over k=3..head_f-1.
            dx0 = base_dx - w_dx
            dy0 = base_dy - w_dy
            z0 = _required_oob_zoom(dx0, dy0, -w_rot, w, h)
            z_peak = z0 * 1.02
            push_end = min(2, max(1, head_f - 2))
            if k <= push_end:
                zoom = z0 * (1.0 + 0.02 * (k / float(max(1, push_end))))
            else:
                t_settle = (k - push_end) / float(max(1, (head_f - 1) - push_end))
                smooth_t = 0.5 - 0.5 * math.cos(math.pi * t_settle)
                zoom = z_peak * (1.0 - smooth_t) + 1.00 * smooth_t

            if k < blur_f:
                fade = 1.0 - (k / float(blur_f))
                vx_px = b_dx * w * 0.42
                vy_px = b_dy * h * 0.42
                shutter = 0.85 * fade + 0.15

            peak_glow = FUSION_SOFT_GLOW_DROP if in_is_drop else FUSION_SOFT_GLOW_NORMAL
            soft_glow = peak_glow * ((1.0 - u) ** 2.4)

        tail_start = max(0, n_frames - tail_f)
        if out_bridge is not None and k >= tail_start:
            u = (k - tail_start) / float(max(1, tail_f - 1))
            w_in = u ** ease_p
            b_dx = _clamp(out_bridge.get("dx", -0.075), -FUSION_MAX_DX, FUSION_MAX_DX)
            b_dy = _clamp(out_bridge.get("dy", 0.015), -FUSION_MAX_DY, FUSION_MAX_DY)
            b_rot = _clamp(out_bridge.get("rot_deg", -5.0), -FUSION_MAX_ROT_DEG, FUSION_MAX_ROT_DEG)
            b_zoom = _clamp(out_bridge.get("zoom_peak", 1.12), 1.0, FUSION_MAX_ZOOM)
            w_scale = float(out_bridge.get("warp_scale", compute_fusion_warp_scale(out_bridge.get("native_cos_sim"))))
            w_scale = _clamp(w_scale, FUSION_COS_SIM_MIN_WARP_SCALE, 1.0)
            w_dx = b_dx * w_scale
            w_dy = b_dy * w_scale
            w_rot = b_rot * w_scale
            w_zoom = 1.0 + (b_zoom - 1.0) * w_scale

            base_zoom = FUSION_BASE_ZOOM_MID + (FUSION_BASE_ZOOM_CUT - FUSION_BASE_ZOOM_MID) * (u ** 1.6)
            dx_frac += w_dx * w_in
            dy_frac += w_dy * w_in
            rot_deg += w_rot * w_in
            zoom = max(zoom, base_zoom * math.exp(math.log(max(1.0, w_zoom)) * w_in))

            dist_from_end = (n_frames - 1) - k
            if dist_from_end < blur_f:
                fade = 1.0 - (dist_from_end / float(blur_f))
                vx_px = b_dx * w * 0.40
                vy_px = b_dy * h * 0.40
                shutter = 0.78 * fade + 0.12

            darkness_dip = FUSION_DARKNESS_DIP * (u ** 2.8)

    elif name == PRESET_SPEEDGRAPH_WHIP:
        # Clean hard cut + crisp nearest-frame U-curve; ZERO wobble, ZERO blur.
        pass

    elif name == PRESET_IMPACT_SHAKE:
        sh = preset_cfg.get("shake") or {}
        off = compute_damped_shake_offset(
            k,
            max_dx=float(sh.get("max_dx", IMPACT_SHAKE_MAX_DX)),
            max_rot_deg=float(sh.get("max_rot_deg", IMPACT_SHAKE_MAX_ROT_DEG)),
            decay=float(sh.get("decay", IMPACT_SHAKE_DECAY)),
            n_frames=int(sh.get("frames", IMPACT_SHAKE_FRAMES)),
            seed=int(sh.get("seed", 0)),
        )
        dx_frac += off["dx_frac"]
        dy_frac += off["dy_frac"]
        rot_deg += off["rot_deg"]
        if k == 0 and bool(preset_cfg.get("manga_invert_first", False)) and bool(preset_cfg.get("pose_aligned", False)):
            manga_invert = True
        elif k < 4:
            u = k / 3.0
            soft_glow = (0.34 if preset_cfg.get("is_drop") else 0.24) * ((1.0 - u) ** 2.0)

    elif name == PRESET_CINEMATIC_BREATH:
        br = preset_cfg.get("breath") or {}
        s0 = float(br.get("scale_start", BREATH_SCALE_START))
        s1 = float(br.get("scale_end", BREATH_SCALE_END))
        u = k / float(max(1, n_frames - 1))
        # Ultra-smooth cosine ease for calm establishing/hero holds.
        smooth_u = 0.5 - 0.5 * math.cos(math.pi * u)
        zoom = s0 + (s1 - s0) * smooth_u
        glow_peak = float(br.get("soft_glow_peak", BREATH_SOFT_GLOW_PEAK))
        if glow_peak > 0.0 and k < 6:
            soft_glow = glow_peak * ((1.0 - k / 5.0) ** 2.0)

    return {
        "dx_frac": dx_frac,
        "dy_frac": dy_frac,
        "rot_deg": rot_deg,
        "zoom": zoom,
        "vx_px": vx_px,
        "vy_px": vy_px,
        "shutter": shutter,
        "darkness_dip": darkness_dip,
        "soft_glow": soft_glow,
        "manga_invert": manga_invert,
    }


# ---------------------------------------------------------------------------
# Lazy OpenCV/NumPy frame processors (Zero-OOB, NEVER BORDER_REFLECT_101)
# ---------------------------------------------------------------------------

def auto_crop_letterbox(
    frames: Sequence[Any],
    w: int,
    h: int,
    *,
    mean_thresh: float = 10.0,
    p90_thresh: float = 18.0,
    min_bar_px: int = 16,
    safety_trim_px: int = 6,
) -> tuple[list[Any], dict[str, int] | None]:
    """Detect and strip baked-in top/bottom letterbox bars preserving exact w/h aspect ratio.

    Uses max-across-sampled-frames row statistics so genuinely dark scenes that
    move/brighten over time are never falsely cropped. Crops only when both edges
    have uniform bars >= ``min_bar_px`` (or either edge is pure flat black).
    """
    if not frames:
        return list(frames), None
    import cv2
    import numpy as np

    n = len(frames)
    idxs = sorted({int(round(i * (n - 1) / float(max(1, min(n, 12) - 1)))) for i in range(min(n, 12))})
    grays = np.stack([cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY) for i in idxs], axis=0)
    rm = grays.mean(axis=2).max(axis=0)
    rp90 = np.percentile(grays, 90, axis=2).max(axis=0)
    max_scan = h // 4

    top = 0
    while top < max_scan and rm[top] < mean_thresh and rp90[top] < p90_thresh:
        top += 1
    bot = 0
    while bot < max_scan and rm[h - 1 - bot] < mean_thresh and rp90[h - 1 - bot] < p90_thresh:
        bot += 1

    both_bars = top >= min_bar_px and bot >= min_bar_px
    pure_top = top >= min_bar_px and float(rm[0]) < 3.0
    pure_bot = bot >= min_bar_px and float(rm[h - 1]) < 3.0
    if not (both_bars or pure_top or pure_bot):
        return list(frames), None

    top_trim = min(max_scan, top + safety_trim_px) if top >= min_bar_px else 0
    bot_trim = min(max_scan, bot + safety_trim_px) if bot >= min_bar_px else 0
    y0 = top_trim
    y1 = h - bot_trim
    ch = y1 - y0
    if ch < h // 2:
        return list(frames), None

    target_aspect = float(w) / float(h)
    cw = min(w, max(16, int(round(ch * target_aspect))))
    x0 = (w - cw) // 2
    x1 = x0 + cw

    cropped = [
        cv2.resize(f[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_CUBIC)
        for f in frames
    ]
    info = {
        "top_detected": int(top),
        "bot_detected": int(bot),
        "top_trim": int(top_trim),
        "bot_trim": int(bot_trim),
        "crop_w": int(cw),
        "crop_h": int(ch),
    }
    return cropped, info


def safe_warp_affine(
    img: Any,
    dx_frac: float = 0.0,
    dy_frac: float = 0.0,
    rot_deg: float = 0.0,
    extra_zoom: float = 1.0,
) -> Any:
    """Mathematically guaranteed Zero-OOB affine warp (ZERO black borders or mirror seams)."""
    import cv2

    h, w = img.shape[:2]
    zoom = max(_required_oob_zoom(dx_frac, dy_frac, rot_deg, w, h), float(extra_zoom))
    cx, cy = w * 0.5, h * 0.5
    mat = cv2.getRotationMatrix2D((cx, cy), float(rot_deg), zoom)
    mat[0, 2] += float(dx_frac) * w
    mat[1, 2] += float(dy_frac) * h
    return cv2.warpAffine(
        img,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def apply_directional_blur(
    img: Any,
    vx_px: float,
    vy_px: float,
    max_k: int = FUSION_BLUR_MAX_K,
) -> Any:
    """Smooth continuous Gaussian-weighted 1D directional shutter blur (zero echo-stepping)."""
    import cv2
    import numpy as np

    speed = math.hypot(float(vx_px), float(vy_px))
    if speed < 1.8:
        return img
    k = int(round(speed * 0.55))
    if k % 2 == 0:
        k += 1
    k = max(3, min(int(max_k), k))
    if k % 2 == 0:
        k -= 1
    if k < 3:
        return img

    kernel = np.zeros((k, k), dtype=np.float32)
    c = k // 2
    ux = float(vx_px) / max(1e-6, speed)
    uy = float(vy_px) / max(1e-6, speed)
    sigma = max(1.0, k * 0.34)
    n_taps = k * 6 + 1
    for t in np.linspace(-c, c, n_taps):
        wgt = math.exp(-0.5 * (t / sigma) ** 2)
        fx = c + ux * t
        fy = c + uy * t
        ix0, iy0 = int(math.floor(fx)), int(math.floor(fy))
        tx, ty = fx - ix0, fy - iy0
        for dx, wx in ((0, 1.0 - tx), (1, tx)):
            for dy, wy in ((0, 1.0 - ty), (1, ty)):
                px, py = ix0 + dx, iy0 + dy
                if 0 <= px < k and 0 <= py < k:
                    kernel[py, px] += wgt * wx * wy
    ks = float(kernel.sum())
    if ks <= 1e-6:
        return img
    kernel /= ks
    return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REPLICATE)


def apply_soft_glow_flash(
    bgr: Any,
    intensity: float,
    warmth: tuple[float, float, float] = (0.95, 1.00, 1.08),
) -> Any:
    """Resolve Fusion SoftGlow-style highlight bloom + gentle exposure lift."""
    if intensity <= 0.005:
        return bgr
    import cv2
    import numpy as np

    f = bgr.astype(np.float32) * (1.0 / 255.0)
    luma = 0.114 * f[..., 0] + 0.587 * f[..., 1] + 0.299 * f[..., 2]
    hi = np.clip((luma - 0.35) / 0.65, 0.0, 1.0)[..., None] * f
    small = cv2.resize(hi, (max(16, f.shape[1] // 4), max(16, f.shape[0] // 4)), interpolation=cv2.INTER_AREA)
    bloom_s = cv2.GaussianBlur(small, (0, 0), sigmaX=12.0)
    bloom = cv2.resize(bloom_s, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_LINEAR)
    tint = np.array(warmth, dtype=np.float32)[None, None, :]
    out = f * (1.0 + 0.18 * float(intensity)) + bloom * (0.85 * float(intensity)) * tint
    return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)


def apply_darkness_dip(bgr: Any, dip_amount: float) -> Any:
    """HopeEdits ease-in pre-cut darkness dip (0..0.30)."""
    if dip_amount <= 0.005:
        return bgr
    import numpy as np

    scale = max(0.55, 1.0 - float(dip_amount))
    return np.clip(bgr.astype(np.float32) * scale, 0.0, 255.0).astype(np.uint8)


def manga_bw_invert(bgr: Any) -> Any:
    """Pure neutral (S=0) inverted B&W manga impact frame."""
    import cv2

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    inv = 255 - gray
    return cv2.merge([inv, inv, inv])


def sample_with_speed_graph(
    src_frames: Sequence[Any],
    src_pos: Sequence[float],
) -> list[Any]:
    """Sample crisp nearest integer source frames along src_pos (ZERO blend ghosting)."""
    n_src = len(src_frames)
    if n_src == 0:
        raise ValueError("src_frames cannot be empty")
    if n_src < 2:
        return [src_frames[0].copy() for _ in range(len(src_pos))]
    max_avail = float(n_src - 1.001)
    end_pos = float(src_pos[-1])
    if end_pos > max_avail and end_pos > 1e-6:
        scale = max_avail / end_pos
        pos = [float(p) * scale for p in src_pos]
    else:
        extra = max(0.0, max_avail - end_pos)
        pos = [float(p) + 0.5 * extra for p in src_pos]

    out = []
    for p in pos:
        idx = max(0, min(n_src - 1, int(round(p))))
        out.append(src_frames[idx].copy())
    return out


def blend_cross_dissolve(frame_a: Any, frame_b: Any, alpha: float) -> Any:
    """Blend outgoing tail frame_a into incoming frame_b by alpha in [0, 1]."""
    import cv2

    a = _clamp(alpha, 0.0, 1.0)
    return cv2.addWeighted(frame_a, 1.0 - a, frame_b, a, 0.0)


def apply_slot_preset(
    src_frames: Sequence[Any],
    n_out_frames: int,
    preset_cfg: Mapping[str, Any],
    *,
    in_bridge: Mapping[str, Any] | None = None,
    out_bridge: Mapping[str, Any] | None = None,
    in_is_drop: bool = False,
    prev_tail_frames: Sequence[Any] | None = None,
    cross_dissolve_frames: int = 0,
) -> list[Any]:
    """Apply speed-graph resampling, framing, cut blur, shake, glow & dissolve to one slot."""
    sc = preset_cfg.get("speed_curve") or {}
    edge_mult = float(sc.get("edge_mult", 1.0))
    mid_mult = float(sc.get("mid_mult", 1.0))
    power = float(sc.get("power", SPEEDGRAPH_DEFAULT_POWER))
    _, src_pos = build_speed_graph_speeds(
        n_out_frames,
        edge_mult=edge_mult,
        mid_mult=mid_mult,
        power=power,
    )
    # On long unbroken sakuga cuts, keep the middle plateau strictly 1.0x even when
    # source headroom is tight by dialing back edge whip instead of slowing the middle.
    if n_out_frames >= LONG_SAKUGA_MIN_FRAMES and len(src_frames) >= 2:
        max_avail = float(len(src_frames) - 1.001)
        if src_pos[-1] > max_avail and edge_mult > mid_mult:
            extra_budget = max(0.0, max_avail - (n_out_frames - 1) * mid_mult)
            unit_pos = build_speed_graph_speeds(n_out_frames, edge_mult=mid_mult + 1.0, mid_mult=mid_mult, power=power)[1]
            unit_extra = max(1e-6, unit_pos[-1] - (n_out_frames - 1) * mid_mult)
            eff_edge = min(edge_mult, mid_mult + extra_budget / unit_extra)
            _, src_pos = build_speed_graph_speeds(
                n_out_frames,
                edge_mult=max(mid_mult, eff_edge),
                mid_mult=mid_mult,
                power=power,
            )
    sampled = sample_with_speed_graph(src_frames, src_pos)
    h, w = sampled[0].shape[:2]

    max_k = FUSION_BLUR_MAX_K
    bridge_cfg = preset_cfg.get("bridge")
    if isinstance(bridge_cfg, Mapping):
        max_k = int(bridge_cfg.get("max_k", FUSION_BLUR_MAX_K))

    xdiss_n = min(
        int(cross_dissolve_frames),
        len(prev_tail_frames) if prev_tail_frames else 0,
        len(sampled),
    )

    out_frames: list[Any] = []
    for k, frame in enumerate(sampled):
        if xdiss_n > 0 and k < xdiss_n and prev_tail_frames is not None:
            alpha = (k + 1) / float(xdiss_n + 1)
            frame = blend_cross_dissolve(prev_tail_frames[k], frame, alpha)

        p = compute_frame_params(
            preset_cfg,
            k,
            n_out_frames,
            w=w,
            h=h,
            in_bridge=in_bridge,
            out_bridge=out_bridge,
            in_is_drop=in_is_drop,
        )

        if (
            abs(p["dx_frac"]) > 1e-4
            or abs(p["dy_frac"]) > 1e-4
            or abs(p["rot_deg"]) > 1e-4
            or abs(p["zoom"] - 1.0) > 1e-4
        ):
            out = safe_warp_affine(
                frame,
                dx_frac=p["dx_frac"],
                dy_frac=p["dy_frac"],
                rot_deg=p["rot_deg"],
                extra_zoom=p["zoom"],
            )
        else:
            out = frame.copy()

        if p["manga_invert"]:
            out = manga_bw_invert(out)

        if p["shutter"] > 0.0:
            out = apply_directional_blur(
                out,
                p["vx_px"] * p["shutter"],
                p["vy_px"] * p["shutter"],
                max_k=max_k,
            )
        if p["darkness_dip"] > 0.0:
            out = apply_darkness_dip(out, p["darkness_dip"])
        if p["soft_glow"] > 0.0:
            out = apply_soft_glow_flash(out, p["soft_glow"])
        out_frames.append(out)

    return out_frames
