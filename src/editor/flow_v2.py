"""Phase P2: Flow Engine V2.2 cut-compatibility grammar, L2 logistic scorer & join typing.

PURE PYTHON STANDARD LIBRARY ONLY (must remain importable under ``python -B -S``).
Upgrades V2.1 per Opus 5.5 #69:
  - Minimal well-supported hard vetoes only (no overfitting per-failure veto accretion)
  - Disables fg_dir_clash on radial/roll/approach fields
  - Restricts character_running hard veto to slow/locked B camera or aerial_projectile -> running
  - L2-regularized logistic regression scorer fitted on 40 labeled user joins (schema=5)
  - 3-tier join typing: ``dry_flow`` / ``bridged`` / ``impact_stop``
  - Pure-stdlib beam-search timeline builder over SCHEMA=8.1 ``flow_pool`` sub-clips
"""
from __future__ import annotations

import json
import math
from pathlib import Path

MIN_FLOW_SCORE = 62.5  # matches sign-constrained LOO-selected logistic threshold 0.625
DRY_FLOW_SCORE = 72.0  # high-confidence strong-class dry hard cut threshold
BRIDGE_MIN_SCORE = 40.0  # minimum score eligible for direction-matched bridging
MIN_CONFIDENCE = 0.45
SPEED_RATIO_MIN = 0.60
SPEED_RATIO_MAX = 1.70
MAX_LUMA_JUMP = 40.0
MAX_CHROMA_TIER_JUMP = 1  # >= 2 is hard fail (fixes v3_5 trippy -> grey smoke)
FOE_ROI_MATCH_DIST = 0.30

# Sign-constrained L2-regularized logistic regression weights fitted via
# scratch/fit_flow_weights.py (projected GD) on user_feedback.json schema=5
# (40 labeled joins: 11 pass, 29 fail; lam=0.1).
# Honest CV: LOO AUC=0.740, acc=80.0%, pass_recall=7/11 (7/7 in-pool v4+v5), fail_gate=25/29.
# Full fit:  AUC=0.749, acc=85.0%, pass_recall=7/11, fail_gate=27/29.
FLOW_V22_BIAS = 1.7938
FLOW_V22_THRESHOLD = 0.625
FLOW_V22_WEIGHTS: dict[str, float] = {
    "compat_mult": 0.0,
    "same_class": 0.0,
    "bg_angle_cos": 0.0,
    "fg_angle_cos": 1.2084,
    "speed_log_err": 1.7372,
    "hue_sim": 0.0,
    "luma_diff_norm": 2.4193,
    "same_world": 0.0,
    "role_mismatch": -2.5035,
}

_RADIAL_OR_ROLL = frozenset({"push_in", "pull_out", "roll_cw", "roll_ccw"})
_BLOCK_ROLES = frozenset({"romance_kiss", "character_acting", "calm_walk_stand"})

PALETTE_WORLD_NAMES = (
    "neon_night",
    "fire_warm",
    "cold_blue",
    "pastel_day",
    "grey_mono",
    "psychedelic",
)

# Map 8-way compass direction to unit vector (image coords: x right, y down)
_DIR_VEC = {
    "E": (1.0, 0.0),
    "SE": (0.7071, 0.7071),
    "S": (0.0, 1.0),
    "SW": (-0.7071, 0.7071),
    "W": (-1.0, 0.0),
    "NW": (-0.7071, -0.7071),
    "N": (0.0, -1.0),
    "NE": (0.7071, -0.7071),
}


def _angle_diff_deg(dx1: float, dy1: float, dx2: float, dy2: float) -> float:
    m1 = math.hypot(dx1, dy1)
    m2 = math.hypot(dx2, dy2)
    if m1 < 1e-4 or m2 < 1e-4:
        return 180.0
    cos_a = (dx1 * dx2 + dy1 * dy2) / (m1 * m2)
    cos_a = max(-1.0, min(1.0, cos_a))
    return math.degrees(math.acos(cos_a))


def _window_vec(win: dict) -> tuple[float, float]:
    """Return screen-space flow direction vector (dx, dy) for a window."""
    cls = str(win.get("pattern_class") or "uncertain")
    dx = float(win.get("screen_dx") or 0.0)
    dy = float(win.get("screen_dy") or 0.0)
    if math.hypot(dx, dy) >= 1e-3:
        return dx, dy
    d8 = str(win.get("direction_8way") or "none").upper()
    if d8 in _DIR_VEC:
        return _DIR_VEC[d8]
    # Exact canonical fallbacks matching camera_flow.py sign conventions
    if cls in ("pan_h_R", "orbit_L"):
        return (-1.0, 0.0)
    if cls in ("pan_h_L", "orbit_R"):
        return (1.0, 0.0)
    if cls == "tilt_v_D":
        return (0.0, -1.0)
    if cls == "tilt_v_U":
        return (0.0, 1.0)
    return (0.0, 0.0)


def _cosine_hist(h1, h2) -> float:
    if not h1 or not h2 or len(h1) != len(h2):
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(h1, h2))
    n1 = math.sqrt(sum(float(a) * float(a) for a in h1))
    n2 = math.sqrt(sum(float(b) * float(b) for b in h2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return dot / (n1 * n2)


def compatibility_check(a_exit: dict, b_entry: dict, on_strong_beat_with_flash: bool = False) -> tuple[float, str, str]:
    """Evaluate Opus #50 §2 cut-compatibility matrix.

    Returns ``(compat_multiplier, compat_kind, reason)``.
    ``compat_multiplier == 0.0`` means hard clash (rejected).
    """
    ac = str(a_exit.get("pattern_class") or "uncertain")
    bc = str(b_entry.get("pattern_class") or "uncertain")
    aconf = float(a_exit.get("confidence") or 0.0)
    bconf = float(b_entry.get("confidence") or 0.0)

    if ac == "uncertain" or bc == "uncertain":
        return 0.0, "hard_clash", f"uncertain class ({ac}->{bc})"
    if aconf < MIN_CONFIDENCE or bconf < MIN_CONFIDENCE:
        return 0.0, "hard_clash", f"low confidence ({aconf:.2f}/{bconf:.2f})"

    # Moving <-> static_acting is always a hard clash in dry flow
    if (ac == "static_acting") != (bc == "static_acting"):
        return 0.0, "hard_clash", f"moving/static mismatch ({ac}->{bc})"
    if ac == "static_acting" and bc == "static_acting":
        return 0.0, "hard_clash", "static_acting excluded from dry moving flow"

    # Chaos / impact stop only allowed on strong beat with flash
    if bc == "chaos" or ac == "chaos":
        if bc == "chaos" and on_strong_beat_with_flash:
            return 0.78, "bridge_impact_stop", f"{ac}->chaos (beat flash)"
        return 0.0, "hard_clash", f"chaos without beat flash ({ac}->{bc})"

    # Explicit hard clashes
    if {ac, bc} == {"push_in", "pull_out"}:
        return 0.0, "hard_clash", f"opposite zoom ({ac}->{bc})"
    if {ac, bc} == {"pan_h_L", "pan_h_R"}:
        return 0.0, "hard_clash", f"opposite pan ({ac}->{bc})"
    if {ac, bc} == {"tilt_v_U", "tilt_v_D"}:
        return 0.0, "hard_clash", f"opposite tilt ({ac}->{bc})"
    if {ac, bc} == {"orbit_L", "orbit_R"}:
        return 0.0, "hard_clash", f"opposite orbit ({ac}->{bc})"
    if {ac, bc} == {"roll_cw", "roll_ccw"}:
        return 0.0, "hard_clash", f"opposite roll ({ac}->{bc})"
    if (ac.startswith("pan_h") and bc.startswith("tilt_v")) or (ac.startswith("tilt_v") and bc.startswith("pan_h")):
        return 0.0, "hard_clash", f"orthogonal translation ({ac}->{bc})"
    if (ac.startswith("orbit_") and bc.startswith("tilt_v")) or (ac.startswith("tilt_v") and bc.startswith("orbit_")):
        if ac.startswith("orbit_") and bool(b_entry.get("approach")):
            return 0.84, "bridge_to_approach", f"{ac}->{bc}+approach"
        return 0.0, "hard_clash", f"orbit vs vertical tilt ({ac}->{bc})"

    va = _window_vec(a_exit)
    vb = _window_vec(b_entry)
    ang_diff = _angle_diff_deg(va[0], va[1], vb[0], vb[1])

    # Strong pass: exact same class + same direction
    if ac == bc:
        if ac in ("projectile", "tracking_chase"):
            if ang_diff <= 45.0:
                return 1.0, "strong_same_dir", f"{ac}->{bc} (ang={ang_diff:.0f}d)"
            if ang_diff > 120.0:
                return 0.0, "hard_clash", f"opposite {ac} dir (ang={ang_diff:.0f}d)"
            return 0.0, "hard_clash", f"misaligned {ac} dir (ang={ang_diff:.0f}d)"
        # V2.1: Also enforce 2D background vector alignment <= 50 deg on orbit/pan/tilt!
        if ac.startswith(("orbit_", "pan_h_", "tilt_v_")) and ang_diff > 50.0:
            return 0.0, "hard_clash", f"2D vector mismatch ({ac}->{bc} ang={ang_diff:.0f}d)"
        return 1.0, "strong_same_class", f"{ac}->{bc}"

    # Allowed bridges (#50 §2 + V2.1 approach bridge per #54)
    # 1. orbit -> push_in (user's Gojo suggestion!) or orbit/push_in -> secondary `approach`
    if ac.startswith("orbit_") and bc == "push_in":
        return 0.85, "bridge_orbit_to_push", f"{ac}->push_in"
    if (ac.startswith("orbit_") or ac == "push_in") and bool(b_entry.get("approach")):
        return 0.84, "bridge_to_approach", f"{ac}->{bc}+approach"
    # 2. pan/tilt/orbit(d) -> projectile/tracking(d) when screen-space directions align <= 45 deg
    if (ac.startswith("pan_h") or ac.startswith("tilt_v") or ac.startswith("orbit_")) and bc in ("projectile", "tracking_chase"):
        if ang_diff <= 45.0:
            return 0.84, "bridge_cam_to_subj", f"{ac}->{bc} (ang={ang_diff:.0f}d)"
        return 0.0, "hard_clash", f"direction mismatch ({ac}->{bc} ang={ang_diff:.0f}d)"
    # Also allow pan_h <-> orbit when screen-space background sweep direction matches!
    if (ac.startswith("pan_h") and bc.startswith("orbit_")) or (ac.startswith("orbit_") and bc.startswith("pan_h")):
        if ang_diff <= 45.0:
            return 0.82, "bridge_pan_orbit_same_sweep", f"{ac}->{bc}"
        return 0.0, "hard_clash", f"opposite sweep ({ac}->{bc})"
    # 3. tracking_chase -> pan/tilt/orbit when direction aligns
    if ac == "tracking_chase" and (bc.startswith("pan_h") or bc.startswith("tilt_v") or bc.startswith("orbit_")):
        if ang_diff <= 45.0:
            return 0.82, "bridge_track_to_cam", f"{ac}->{bc} (ang={ang_diff:.0f}d)"
        return 0.0, "hard_clash", f"direction mismatch ({ac}->{bc} ang={ang_diff:.0f}d)"
    # 4. projectile(d) -> push_in when B's FOE is near A's exit ROI
    if ac == "projectile" and bc == "push_in":
        roi = a_exit.get("roi_xy") or [0.5, 0.5]
        foe = b_entry.get("foe_xy") or [0.5, 0.5]
        dist = math.hypot(float(roi[0]) - float(foe[0]), float(roi[1]) - float(foe[1]))
        if dist <= FOE_ROI_MATCH_DIST:
            return 0.84, "bridge_proj_to_push", f"projectile->push_in (foe_dist={dist:.2f})"
        return 0.0, "hard_clash", f"projectile->push_in FOE miss ({dist:.2f})"
    # 5. pull_out -> pan/tilt (reveal into sweep)
    if ac == "pull_out" and (bc.startswith("pan_h") or bc.startswith("tilt_v")):
        return 0.78, "bridge_pull_to_sweep", f"pull_out->{bc}"
    # 6. roll -> orbit same handedness
    if (ac == "roll_cw" and bc == "orbit_R") or (ac == "roll_ccw" and bc == "orbit_L"):
        return 0.80, "bridge_roll_to_orbit", f"{ac}->{bc}"

    return 0.0, "hard_clash", f"disallowed transition ({ac}->{bc})"


def speed_phase_check(a_exit: dict, b_entry: dict) -> tuple[float, float, str]:
    """Validate normalized speed ratio [0.60, 1.70] and active velocity phase."""
    sa = float(a_exit.get("norm_speed") or 0.0)
    sb = float(b_entry.get("norm_speed") or 0.0)
    if sa < 0.05 or sb < 0.05:
        return 0.0, 0.0, f"near-zero speed ({sa:.2f}->{sb:.2f})"
    ratio = sb / max(sa, 1e-4)
    if ratio < SPEED_RATIO_MIN or ratio > SPEED_RATIO_MAX:
        return 0.0, round(ratio, 3), f"speed ratio out of bounds ({ratio:.2f})"
    atrend = str(a_exit.get("speed_trend") or "steady")
    btrend = str(b_entry.get("speed_trend") or "steady")
    if atrend == "decel_to_rest" and sb >= 0.25:
        return 0.0, round(ratio, 3), "A decelerating to rest into fast B"
    if btrend == "start_from_rest":
        return 0.0, round(ratio, 3), "B starting from rest"
    # Smooth speed-match bonus: 1.0 at ratio=1.0, ~0.80 at edges
    dist = abs(math.log(max(ratio, 1e-4)))
    mult = max(0.75, 1.0 - 0.35 * dist)
    return round(mult, 3), round(ratio, 3), "ok"


def color_world_check(
    color_a: dict,
    color_b: dict,
    world_a: int | None = None,
    world_b: int | None = None,
    adjacent_worlds: dict[int, list[int]] | None = None,
    has_flash: bool = False,
) -> tuple[float, str]:
    """CIELAB chroma-tier, luma-key, hue similarity, and palette-world coherence check."""
    if not color_a or not color_b:
        return 0.85, "no_color_meta"
    la = float(color_a.get("mean_L", 50.0))
    lb = float(color_b.get("mean_L", 50.0))
    ta = int(color_a.get("chroma_tier", 1))
    tb = int(color_b.get("chroma_tier", 1))

    if abs(ta - tb) >= 2:
        return 0.0, f"chroma tier jump {ta}->{tb}"
    if not has_flash and abs(la - lb) > MAX_LUMA_JUMP:
        return 0.0, f"luma jump {la:.1f}->{lb:.1f} (>{MAX_LUMA_JUMP:.0f})"
    if world_a is not None and world_b is not None and adjacent_worlds is not None:
        if world_a != world_b and world_b not in adjacent_worlds.get(world_a, []):
            return 0.0, f"incompatible palette worlds {world_a}->{world_b}"

    hue_sim = _cosine_hist(color_a.get("hue_hist"), color_b.get("hue_hist"))
    luma_pen = abs(la - lb) / MAX_LUMA_JUMP
    score = max(0.55, min(1.0, 0.70 + 0.30 * hue_sim - 0.15 * luma_pen))
    return round(score, 3), f"ok(hue={hue_sim:.2f},dL={abs(la-lb):.1f},tier={ta}->{tb})"


def _sigmoid(z: float) -> float:
    z_c = max(-30.0, min(30.0, float(z)))
    return 1.0 / (1.0 + math.exp(-z_c))


def extract_join_features(
    sub_a: dict,
    sub_b: dict,
    adjacent_worlds: dict[int, list[int]] | None = None,
) -> dict[str, float]:
    """Compute the 9-feature Flow V2.2 logistic regression vector (pure stdlib)."""
    ae = sub_a.get("exit_window") or {}
    be = sub_b.get("entry_window") or {}
    ac = str(ae.get("pattern_class") or "uncertain")
    bc = str(be.get("pattern_class") or "uncertain")
    role_a = str(sub_a.get("role") or "")
    role_b = str(sub_b.get("role") or "")
    ca = sub_a.get("color") or {}
    cb = sub_b.get("color") or {}

    compat, _kind, _reason = compatibility_check(ae, be)
    va = _window_vec(ae)
    vb = _window_vec(be)
    bg_ang = _angle_diff_deg(va[0], va[1], vb[0], vb[1])
    radial_or_roll = (ac in _RADIAL_OR_ROLL) or (bc in _RADIAL_OR_ROLL)
    if radial_or_roll:
        bg_cos = 1.0 if compat > 0.0 else 0.0
    elif math.hypot(*va) < 1e-3 or math.hypot(*vb) < 1e-3:
        bg_cos = 0.0
    else:
        bg_cos = math.cos(math.radians(bg_ang))

    # Opus #69: disable fg_dir_clash on radial/roll/approach fields
    fg_disabled = (
        radial_or_roll
        or bool(ae.get("approach"))
        or bool(be.get("approach"))
        or float(ae.get("fg_speed") or 0.0) < 0.45
        or float(be.get("fg_speed") or 0.0) < 0.45
    )
    if fg_disabled:
        fg_cos = 0.0
    else:
        fg_ang = _angle_diff_deg(
            float(ae.get("fg_dx") or 0.0), float(ae.get("fg_dy") or 0.0),
            float(be.get("fg_dx") or 0.0), float(be.get("fg_dy") or 0.0),
        )
        fg_cos = math.cos(math.radians(fg_ang))

    sa = float(ae.get("norm_speed") or 0.0)
    sb = float(be.get("norm_speed") or 0.0)
    spd_err = max(-1.5, -abs(math.log(max(sb, 1e-3) / max(sa, 1e-3)))) if (sa >= 0.05 and sb >= 0.05) else -1.5

    hue_sim = _cosine_hist(ca.get("hue_hist"), cb.get("hue_hist"))
    dL = abs(float(ca.get("mean_L", 50.0)) - float(cb.get("mean_L", 50.0)))
    luma_diff_norm = max(-2.0, -dL / MAX_LUMA_JUMP)

    wa, wb = sub_a.get("palette_world"), sub_b.get("palette_world")
    if wa is None or wb is None:
        same_world = 0.5
    elif int(wa) == int(wb):
        same_world = 1.0
    elif adjacent_worlds is not None and int(wb) in adjacent_worlds.get(int(wa), []):
        same_world = 0.5
    else:
        same_world = 0.0

    # Opus #69: restrict character_running mismatch to slow/locked B or aerial_projectile -> running
    b_slow = (sb < 0.75 or bc == "static_acting")
    a_fast_or_aerial = (role_a == "aerial_projectile" or sa >= 1.80)
    role_mismatch = 1.0 if (role_b == "character_running" and a_fast_or_aerial and (b_slow or role_a == "aerial_projectile")) else 0.0

    same_class = 1.0 if (ac == bc and ac != "uncertain") else 0.0
    return {
        "compat_mult": float(compat),
        "same_class": same_class,
        "bg_angle_cos": float(bg_cos),
        "fg_angle_cos": float(fg_cos),
        "speed_log_err": float(spd_err),
        "hue_sim": float(hue_sim),
        "luma_diff_norm": float(luma_diff_norm),
        "same_world": float(same_world),
        "role_mismatch": float(role_mismatch),
    }


def score_join_v2(
    sub_a: dict,
    sub_b: dict,
    adjacent_worlds: dict[int, list[int]] | None = None,
    on_strong_beat_with_flash: bool = False,
    min_score: float = MIN_FLOW_SCORE,
) -> dict:
    """Score a join A.exit -> B.entry using Flow Engine V2.2 rules + L2 logistic scorer.

    Hard vetoes are intentionally restricted to the minimal well-supported set (#69):
      - blocked non-action roles (romance_kiss, character_acting, calm_walk_stand)
      - uncertain / low confidence (< 0.45)
      - moving <-> static_acting (and static_acting -> static_acting)
      - opposite zoom (push_in <-> pull_out)
      - opposite bg direction (pan/tilt/orbit/roll opposites or directional bg_ang > 110 deg)
      - chroma_tier jump >= 2
      - extreme foreground opposition (> 135 deg, fg_speed >= 0.70) on pure pan/orbit only
      - aerial_projectile -> character_running OR fast A -> slow/locked character_running B
    """
    a_exit = sub_a.get("exit_window") or {}
    b_entry = sub_b.get("entry_window") or {}
    ac = str(a_exit.get("pattern_class") or "uncertain")
    bc = str(b_entry.get("pattern_class") or "uncertain")
    role_a = str(sub_a.get("role") or "")
    role_b = str(sub_b.get("role") or "")
    sa = float(a_exit.get("norm_speed") or 0.0)
    sb = float(b_entry.get("norm_speed") or 0.0)

    def _reject(kind: str, reason: str, color_reason: str = "skipped", spd_ratio: float = 0.0):
        return {
            "score": 0.0,
            "prob": 0.0,
            "passed": False,
            "compat_kind": kind,
            "reason": reason,
            "a_class": ac,
            "b_class": bc,
            "speed_ratio": spd_ratio,
            "color_reason": color_reason,
            "world_a": sub_a.get("palette_world"),
            "world_b": sub_b.get("palette_world"),
        }

    # 1. Blocked non-action roles
    if role_a in _BLOCK_ROLES or role_b in _BLOCK_ROLES:
        return _reject("role_clash", f"blocked role ({role_a}->{role_b})")

    # 2. Restricted character_running veto (Opus #69: tracking camera + running is VALID!)
    b_slow = (sb < 0.75 or bc == "static_acting")
    if role_b == "character_running" and (
        role_a == "aerial_projectile" or (sa >= 1.80 and b_slow)
    ):
        return _reject(
            "role_clash",
            f"aerial/fast ({role_a}, spd={sa:.2f}) -> slow/running ({role_b}, b_spd={sb:.2f})",
        )

    # 3. Extreme foreground opposition ONLY on pure pan/orbit (NEVER radial/roll/approach!)
    radial_or_roll = (ac in _RADIAL_OR_ROLL) or (bc in _RADIAL_OR_ROLL)
    fg_sa = float(a_exit.get("fg_speed") or 0.0)
    fg_sb = float(b_entry.get("fg_speed") or 0.0)
    if (
        not radial_or_roll
        and not bool(a_exit.get("approach"))
        and not bool(b_entry.get("approach"))
        and ac.startswith(("pan_h_", "orbit_"))
        and bc.startswith(("pan_h_", "orbit_"))
        and fg_sa >= 0.70
        and fg_sb >= 0.70
    ):
        fg_ang = _angle_diff_deg(
            float(a_exit.get("fg_dx") or 0.0), float(a_exit.get("fg_dy") or 0.0),
            float(b_entry.get("fg_dx") or 0.0), float(b_entry.get("fg_dy") or 0.0),
        )
        if fg_ang > 135.0:
            return _reject("fg_dir_clash", f"extreme foreground opposition ({fg_ang:.0f}d)")

    # 4. Compatibility matrix (keeps moving<->static, push<->pull, opposite classes, low-conf, chaos)
    compat, kind, c_reason = compatibility_check(
        a_exit, b_entry, on_strong_beat_with_flash=on_strong_beat_with_flash
    )
    if compat <= 0.0:
        return _reject(kind, c_reason)

    # 5. Speed ratio check (softened into logistic score unless near-zero/decel/start_from_rest)
    spd_mult, spd_ratio, s_reason = speed_phase_check(a_exit, b_entry)
    if spd_mult <= 0.0:
        return _reject("speed_clash", s_reason, spd_ratio=spd_ratio)

    # 6. Chroma-tier hard veto (>= 2) + soft luma/hue/world scoring
    ca = sub_a.get("color") or {}
    cb = sub_b.get("color") or {}
    if ca and cb:
        ta = int(ca.get("chroma_tier", 1))
        tb = int(cb.get("chroma_tier", 1))
        if abs(ta - tb) >= 2:
            return _reject("color_clash", f"chroma tier jump {ta}->{tb}", f"chroma tier jump {ta}->{tb}", spd_ratio)
        col_mult, col_reason = color_world_check(
            ca, cb, world_a=sub_a.get("palette_world"), world_b=sub_b.get("palette_world"),
            adjacent_worlds=adjacent_worlds, has_flash=on_strong_beat_with_flash,
        )
        if col_mult <= 0.0:
            return _reject("color_clash", col_reason, col_reason, spd_ratio)
    else:
        col_reason = "no_color_meta"

    feats = extract_join_features(sub_a, sub_b, adjacent_worlds=adjacent_worlds)
    z = FLOW_V22_BIAS + sum(FLOW_V22_WEIGHTS[k] * feats[k] for k in FLOW_V22_WEIGHTS)
    prob = _sigmoid(z)
    score = round(prob * 100.0, 2)
    fig = central_figure_alignment_score(sub_a, sub_b)
    return {
        "score": score,
        "prob": round(prob, 4),
        "passed": score >= min_score,
        "compat_kind": kind,
        "reason": f"{c_reason}; speed={spd_ratio:.2f}; {col_reason}; fig={fig['figure_score']:.2f}; p={prob:.3f}",
        "a_class": ac,
        "b_class": bc,
        "speed_ratio": spd_ratio,
        "color_reason": col_reason,
        "world_a": sub_a.get("palette_world"),
        "world_b": sub_b.get("palette_world"),
        "figure_alignment": fig,
        "features": {k: round(v, 4) for k, v in feats.items()},
    }


def central_figure_alignment_score(sub_a: dict, sub_b: dict) -> dict:
    """Compare last-frame central figure of A with first-frame central figure of B.

    Uses exact boundary ``exit_figure`` / ``entry_figure`` descriptors when present,
    falling back seamlessly to ``exit_window['roi_xy']`` / ``exit_vec`` and
    ``entry_window['roi_xy']`` / ``enter_vec`` so existing indexes benefit immediately.
    """
    fa = sub_a.get("exit_figure") if isinstance(sub_a.get("exit_figure"), dict) else None
    fb = sub_b.get("entry_figure") if isinstance(sub_b.get("entry_figure"), dict) else None
    a_win = sub_a.get("exit_window") or {}
    b_win = sub_b.get("entry_window") or {}
    a_vec = sub_a.get("exit_vec") or {}
    b_vec = sub_b.get("enter_vec") or {}

    if fa and fb:
        ax, ay = float(fa.get("cx", 0.5)), float(fa.get("cy", 0.5))
        bx, by = float(fb.get("cx", 0.5)), float(fb.get("cy", 0.5))
        area_a = max(0.01, float(fa.get("area", 0.25)))
        area_b = max(0.01, float(fb.get("area", 0.25)))
        grid_sim = _cosine_hist(fa.get("grid_4x4"), fb.get("grid_4x4"))
        source = "boundary_figure"
    else:
        a_roi = a_win.get("roi_xy") or [a_vec.get("fg_cx", 0.5), a_vec.get("fg_cy", 0.5)]
        b_roi = b_win.get("roi_xy") or [b_vec.get("fg_cx", 0.5), b_vec.get("fg_cy", 0.5)]
        ax, ay = float(a_roi[0]), float(a_roi[1])
        bx, by = float(b_roi[0]), float(b_roi[1])
        area_a = max(0.05, float(a_win.get("anchor_ratio") or 0.25))
        area_b = max(0.05, float(b_win.get("anchor_ratio") or 0.25))
        grid_sim = None
        source = "roi_fallback"

    center_dist = math.hypot(ax - bx, ay - by)
    pos_score = max(0.0, 1.0 - center_dist / 0.55)
    scale_ratio = min(area_a, area_b) / max(area_a, area_b)
    if grid_sim is not None:
        fig_score = 0.50 * pos_score + 0.20 * scale_ratio + 0.30 * max(0.0, grid_sim)
    else:
        fig_score = 0.72 * pos_score + 0.28 * scale_ratio
    fig_score = round(max(0.0, min(1.0, fig_score)), 3)
    return {
        "source": source,
        "center_dist": round(center_dist, 3),
        "scale_ratio": round(scale_ratio, 3),
        "grid_sim": round(grid_sim, 3) if grid_sim is not None else None,
        "figure_score": fig_score,
        "aligned": fig_score >= 0.58,
    }


def _direction_bridge_spec(a_exit: dict, b_entry: dict, a_frames: int = 3, b_frames: int = 3, impact_flash: bool = False) -> tuple[dict, str, str]:
    """Build direction-matched motion_compositor spec + FFmpeg fallback + SFX kind."""
    ac = str(a_exit.get("pattern_class") or "")
    bc = str(b_entry.get("pattern_class") or "")
    primary = ac if ac not in ("", "uncertain", "static_acting") else bc
    dx, dy, zoom, rot = 0.0, 0.0, 1.0, 0.0
    sfx_kind = "whoosh_zoom"
    fallback_tr = "whip_zoom_in"

    if primary == "orbit_L":
        dx, zoom, rot, sfx_kind, fallback_tr = -0.11, 1.04, -2.5, "whoosh_left", "whip_left"
    elif primary == "pan_h_R":
        dx, sfx_kind, fallback_tr = -0.11, "whoosh_left", "whip_left"
    elif primary == "orbit_R":
        dx, zoom, rot, sfx_kind, fallback_tr = 0.11, 1.04, 2.5, "whoosh_right", "whip_right"
    elif primary == "pan_h_L":
        dx, sfx_kind, fallback_tr = 0.11, "whoosh_right", "whip_right"
    elif primary == "tilt_v_U":
        dy, sfx_kind, fallback_tr = 0.10, "whoosh_up", "whip_up"
    elif primary == "tilt_v_D":
        dy, sfx_kind, fallback_tr = -0.10, "whoosh_down", "whip_down"
    elif primary == "push_in" or bool(b_entry.get("approach")):
        zoom, sfx_kind, fallback_tr = 1.14, "whoosh_zoom", "whip_zoom_in"
    elif primary == "pull_out":
        zoom, sfx_kind, fallback_tr = 0.90, "whoosh_zoom", "whip_zoom_out"
    elif primary == "roll_cw":
        rot, sfx_kind, fallback_tr = 9.0, "whoosh_right", "spin_cw"
    elif primary == "roll_ccw":
        rot, sfx_kind, fallback_tr = -9.0, "whoosh_left", "spin_ccw"
    else:
        vx, vy = _window_vec(a_exit)
        mag = math.hypot(vx, vy)
        if mag > 1e-3:
            ux, uy = vx / mag, vy / mag
            dx, dy = round(0.11 * ux, 3), round(0.10 * uy, 3)
            if abs(ux) >= abs(uy):
                sfx_kind = "whoosh_right" if ux > 0 else "whoosh_left"
                fallback_tr = "whip_right" if ux > 0 else "whip_left"
            else:
                sfx_kind = "whoosh_down" if uy > 0 else "whoosh_up"
                fallback_tr = "whip_down" if uy > 0 else "whip_up"
        else:
            zoom, sfx_kind, fallback_tr = 1.12, "whoosh_zoom", "whip_zoom_in"

    spec = {
        "kind": "motion_carry",
        "dx": dx,
        "dy": dy,
        "zoom_peak": zoom,
        "rot_deg": rot,
        "a_frames": int(a_frames),
        "b_frames": int(b_frames),
        "substeps": 7,
        "shutter": 0.85,
        "impact_flash": bool(impact_flash),
        "flash_gain": 0.16 if impact_flash else 0.0,
        "sfx_kind": sfx_kind,
        "fallback_transition": fallback_tr,
    }
    return spec, fallback_tr, sfx_kind


def classify_join_type(
    sub_a: dict,
    sub_b: dict,
    verdict: dict,
    on_strong_beat: bool = False,
    is_drop: bool = False,
    bridged_enabled: bool = True,
) -> dict:
    """Classify an edit join into ``dry_flow``, ``bridged``, or ``impact_stop`` (Opus #69)."""
    a_exit = sub_a.get("exit_window") or {}
    b_entry = sub_b.get("entry_window") or {}
    compat_kind = str((verdict or {}).get("compat_kind") or "")
    score = float((verdict or {}).get("score") or 0.0)
    passed = bool((verdict or {}).get("passed"))

    if is_drop or (on_strong_beat and compat_kind == "bridge_impact_stop"):
        tr = "optical_flash" if is_drop else "cam_shake_hit"
        return {
            "join_type": "impact_stop",
            "bridge_spec": None,
            "transition": tr,
            "sfx_kind": "impact_sub",
        }

    if not bridged_enabled:
        return {
            "join_type": "dry_flow",
            "bridge_spec": None,
            "transition": "cut",
            "sfx_kind": None,
        }

    fig_score = float(((verdict or {}).get("figure_alignment") or {}).get("figure_score") or 0.0)
    if passed and ((score >= DRY_FLOW_SCORE and compat_kind.startswith("strong_")) or (fig_score >= 0.72 and compat_kind != "hard_clash")):
        return {
            "join_type": "dry_flow",
            "bridge_spec": None,
            "transition": "cut",
            "sfx_kind": None,
        }

    if passed or score >= BRIDGE_MIN_SCORE:
        spec, fallback_tr, sfx_kind = _direction_bridge_spec(
            a_exit, b_entry, impact_flash=bool(on_strong_beat)
        )
        return {
            "join_type": "bridged",
            "bridge_spec": spec,
            "transition": fallback_tr,
            "sfx_kind": sfx_kind,
        }

    # Low-score join when forced to connect: bridge with subtle beat flash so it never feels broken.
    spec, fallback_tr, sfx_kind = _direction_bridge_spec(
        a_exit, b_entry, impact_flash=True
    )
    return {
        "join_type": "bridged",
        "bridge_spec": spec,
        "transition": fallback_tr,
        "sfx_kind": sfx_kind,
    }


def _load_rejected_spans(feedback_path: Path | None) -> list[dict]:
    if not feedback_path or not Path(feedback_path).is_file():
        return []
    try:
        fb = json.loads(Path(feedback_path).read_text(encoding="utf-8"))
        return list(fb.get("rejected_spans") or [])
    except (OSError, json.JSONDecodeError):
        return []


def _overlaps_rejected(sub: dict, rejected_spans: list[dict]) -> bool:
    pname = str(sub.get("parent_name") or "")
    s_in = float(sub.get("in_t") or 0.0)
    s_out = float(sub.get("out_t") or 0.0)
    for r in rejected_spans:
        if str(r.get("parent_name") or "") != pname:
            continue
        r_in = float(r.get("in_t") or 0.0)
        r_out = float(r.get("out_t") or 0.0)
        if min(s_out, r_out) - max(s_in, r_in) > 0.05:
            return True
    return False


def _merge_contiguous_hero_spans(pool: list[dict], max_gap_s: float = 0.35, max_dur_s: float = 4.2) -> list[dict]:
    """Create contiguous same-parent hero span candidates (2.0-4.2s) from adjacent pool cuts.

    Preserves the first cut's ``entry_window`` and the last cut's ``exit_window`` so
    continuous sakuga camera choreography can play out uninterrupted on hero slots.
    """
    by_parent: dict[str, list[dict]] = {}
    for s in pool:
        by_parent.setdefault(str(s.get("parent_name") or ""), []).append(s)

    hero_extras: list[dict] = []
    for _pname, items in by_parent.items():
        if len(items) < 2:
            continue
        ordered = sorted(items, key=lambda x: float(x.get("in_t") or 0.0))
        cur = [ordered[0]]
        groups = []
        for it in ordered[1:]:
            prev_out = float(cur[-1].get("out_t") or 0.0)
            gap = float(it.get("in_t") or 0.0) - prev_out
            span_dur = float(it.get("out_t") or 0.0) - float(cur[0].get("in_t") or 0.0)
            if -0.05 <= gap <= max_gap_s and span_dur <= max_dur_s:
                cur.append(it)
            else:
                groups.append(cur)
                cur = [it]
        groups.append(cur)
        for grp in groups:
            if len(grp) < 2:
                continue
            in_t = float(grp[0].get("in_t") or 0.0)
            out_t = float(grp[-1].get("out_t") or in_t)
            dur = out_t - in_t
            if dur < 1.85:
                continue
            merged = dict(grp[0])
            merged["subclip_id"] = f"{grp[0].get('subclip_id', '')}__hero{len(grp)}"
            merged["in_t"] = round(in_t, 3)
            merged["out_t"] = round(out_t, 3)
            merged["duration"] = round(dur, 3)
            merged["entry_window"] = dict(grp[0].get("entry_window") or {})
            merged["exit_window"] = dict(grp[-1].get("exit_window") or {})
            merged["coolness_pct"] = max(float(g.get("coolness_pct") or 0.0) for g in grp)
            merged["curated"] = any(bool(g.get("curated")) for g in grp)
            merged["hero_merged_count"] = len(grp)
            merged["hero_merged_ids"] = [g.get("subclip_id") for g in grp]
            hero_extras.append(merged)
    return hero_extras


def _load_clip_vitb16_vecs_stdlib(subclips_index_path: Path | str) -> dict[str, list[float]]:
    """Pure-stdlib loader for L2-normalized float16 CLIP ViT-B-16 vectors (if present)."""
    import ast
    import struct

    idx_p = Path(subclips_index_path)
    npy_p = idx_p.with_name("subclips_clip_vitb16.fp16.npy")
    meta_p = idx_p.with_name("subclips_embeddings_meta.json")
    if not (npy_p.is_file() and meta_p.is_file()):
        return {}
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        ids = meta.get("subclip_ids") or meta.get("ids") or []
        raw = npy_p.read_bytes()
        if raw[:6] != b"\x93NUMPY":
            return {}
        major = raw[6]
        if major == 1:
            hlen = struct.unpack("<H", raw[8:10])[0]
            hstart = 10
        else:
            hlen = struct.unpack("<I", raw[8:12])[0]
            hstart = 12
        hdr = ast.literal_eval(raw[hstart:hstart + hlen].decode("latin-1").strip())
        shape = hdr.get("shape") or ()
        if hdr.get("descr") not in ("<f2", "f2"):
            return {}
        if len(shape) == 2:
            rows, n_handles, dim = int(shape[0]), 1, int(shape[1])
        elif len(shape) == 3:
            rows, n_handles, dim = int(shape[0]), int(shape[1]), int(shape[2])
        else:
            return {}
        data_off = hstart + hlen
        expected_bytes = rows * n_handles * dim * 2
        if len(raw) - data_off < expected_bytes or len(ids) < rows:
            return {}
        out: dict[str, list[float]] = {}
        fmt = f"<{dim}e"
        row_stride = n_handles * dim * 2
        # Use middle/apex handle (index 1 for 3-handle [enter, apex, exit]) as visual motif vector
        h_idx = 1 if n_handles >= 3 else 0
        for r in range(rows):
            vals = struct.unpack_from(fmt, raw, data_off + r * row_stride + h_idx * dim * 2)
            norm = math.sqrt(sum(v * v for v in vals)) or 1.0
            out[str(ids[r])] = [v / norm for v in vals]
        return out
    except (OSError, ValueError, SyntaxError, struct.error, json.JSONDecodeError):
        return {}


def _cosine_vec(v1: list[float] | None, v2: list[float] | None) -> float:
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    return float(sum(a * b for a, b in zip(v1, v2)))


def _plan_beat_grid_frames(
    beats,
    duration: float,
    start: float,
    drops=None,
    downbeats=None,
    kicks=None,
    snares=None,
    fps: int = 24,
    target_shot_s: float = 1.25,
    hero_breathing_shots: bool = False,
    sentence_graph: dict | None = None,
) -> tuple[list[tuple[int, int, bool, bool]], list[int]]:
    """Quantize beat-locked shot slots onto exact integer 24fps output frames.

    Quantizes onto ``beats`` (and ``drops``) with a -0.015s perceptual lead before
    frame rounding so cuts land dead-center on onsets.
    When ``hero_breathing_shots=True``, weaves 2-3 longer hero showcase slots (2.0-3.8s)
    alongside tighter kinetic flow slots so impressive camera work can breathe.
    When ``sentence_graph`` is provided, prefers clause boundaries snapped to nearest beat.
    Returns ``(slots, drop_shot_indices)`` where each slot is
    ``(start_frame, end_frame, is_strong_beat, is_drop)``.
    """
    _ = kicks, snares
    lead_s = 0.015
    total_f = max(1, round(duration * fps))

    def _to_frames(seq):
        out = set()
        for item in (seq or ()):
            t = float(item[0] if isinstance(item, (list, tuple)) else item) - start - lead_s
            f = round(t * fps)
            if 0 < f < total_f:
                out.add(int(f))
        return out

    local_beats = sorted(_to_frames(beats))
    local_drops = sorted(_to_frames(drops))
    local_down = _to_frames(downbeats)

    # Optional clause boundaries: snap ONLY when a beat sits within +-2 frames (keeps tight beat lock)
    clause_frames: dict[int, str] = {}
    if isinstance(sentence_graph, dict):
        for cl in sentence_graph.get("clauses") or ():
            c_end = float(cl.get("end") or 0.0)
            mode = str(cl.get("mode") or "lyric_flow")
            cf = round((c_end - lead_s) * fps)
            if local_beats:
                nearest_b = min(local_beats, key=lambda bf: abs(bf - cf))
                if abs(nearest_b - cf) <= 2:
                    cf = nearest_b
                else:
                    continue
            if 0 < cf < total_f:
                clause_frames[int(cf)] = mode

    # Build a target hero breathing schedule (2-3 showcases across a 20-30s edit)
    hero_target_fracs = (0.20, 0.56) if duration < 24.0 else (0.16, 0.50, 0.80)
    if not hero_breathing_shots:
        hero_target_fracs = ()
    hero_used_fracs: set[int] = set()

    min_f = max(14, round(0.65 * fps))
    tgt_f = max(min_f + 4, round(target_shot_s * fps))
    max_f = max(tgt_f + 6, round(2.25 * fps))
    hero_min_f = round(2.00 * fps)
    hero_tgt_f = round(2.60 * fps)
    hero_max_f = round(3.75 * fps)

    boundaries = [0]
    drop_set = set(local_drops)
    slot_is_hero: list[bool] = []
    cur = 0
    while cur + min_f < total_f:
        rem = total_f - cur
        cur_frac = cur / float(total_f)

        # Decide whether this slot should be a hero breathing showcase (2.0-3.75s)
        want_hero = False
        if hero_breathing_shots and rem >= hero_min_f + min_f:
            for hi, hf in enumerate(hero_target_fracs):
                if hi in hero_used_fracs:
                    continue
                if abs(cur_frac - hf) <= 0.16 and (len(slot_is_hero) == 0 or not slot_is_hero[-1]):
                    want_hero = True
                    hero_used_fracs.add(hi)
                    break

        # Also honor lyric_hold clause mode if sentence_graph asks for a breathing hold
        if not want_hero and clause_frames:
            for cl in (sentence_graph or {}).get("clauses") or ():
                cs = float(cl.get("start") or 0.0)
                ce = float(cl.get("end") or cs)
                if str(cl.get("mode")) == "lyric_hold" and abs((cur / float(fps)) - cs) <= 0.45 and (ce - cs) >= 1.85 and rem >= hero_min_f:
                    want_hero = True
                    break

        if want_hero:
            lo_f, hi_f, target_step = hero_min_f, min(rem, hero_max_f), hero_tgt_f
            cand_drops = [f for f in local_drops if cur + lo_f <= f <= cur + hi_f]
            cand_clauses = [f for f in sorted(clause_frames) if cur + lo_f <= f <= cur + hi_f]
            cand_beats = [f for f in local_beats if cur + lo_f <= f <= cur + hi_f]
            if cand_drops:
                nxt = min(cand_drops, key=lambda f: abs(f - (cur + target_step)))
            elif cand_clauses:
                nxt = min(cand_clauses, key=lambda f: abs(f - (cur + target_step)))
            elif cand_beats:
                nxt = min(cand_beats, key=lambda f: abs(f - (cur + target_step)))
            else:
                nxt = min(total_f, cur + target_step)
            if total_f - nxt < min_f:
                slot_is_hero.append(True)
                break
            boundaries.append(int(nxt))
            slot_is_hero.append(True)
            cur = int(nxt)
            continue

        if rem <= max_f:
            slot_is_hero.append(False)
            break
        # Normal kinetic slot: prefer drop, then clause boundary (if close), then nearest beat
        cand_drops = [f for f in local_drops if cur + min_f <= f <= cur + max_f]
        cand_clauses = [f for f in sorted(clause_frames) if cur + min_f <= f <= cur + max_f and abs(f - (cur + tgt_f)) <= round(0.45 * fps)]
        if cand_drops:
            nxt = min(cand_drops, key=lambda f: abs(f - (cur + tgt_f)))
        elif cand_clauses:
            nxt = min(cand_clauses, key=lambda f: abs(f - (cur + tgt_f)))
        else:
            cand_beats = [f for f in local_beats if cur + min_f <= f <= cur + max_f]
            if cand_beats:
                nxt = min(cand_beats, key=lambda f: abs(f - (cur + tgt_f)))
            else:
                nxt = cur + tgt_f
        if total_f - nxt < min_f:
            slot_is_hero.append(False)
            break
        boundaries.append(int(nxt))
        slot_is_hero.append(False)
        cur = int(nxt)
    boundaries.append(total_f)

    slots = []
    drop_indices = []
    for i in range(len(boundaries) - 1):
        sf, ef = boundaries[i], boundaries[i + 1]
        is_drop = any(abs(sf - d) <= 2 for d in drop_set) and i > 0
        is_strong = is_drop or any(abs(sf - d) <= 2 for d in local_down)
        if is_drop:
            drop_indices.append(i)
        slots.append((sf, ef, is_strong, is_drop))
    return slots, drop_indices


def build_flow_v2_plan(
    clips: list,
    beats,
    duration: float,
    start: float,
    subclips_index_path: Path | str,
    feedback_path: Path | str | None = None,
    drops=None,
    kicks=None,
    downbeats=None,
    snares=None,
    risers=None,
    bridged_transitions: bool = True,
    motion_compositor: bool = True,
    style: str = "flow",
    target_shot_s: float = 1.25,
    beam_width: int = 12,
    fps: int = 24,
    hero_breathing_shots: bool = True,
    sentence_graph: dict | None = None,
    clip_embeddings: dict | None = None,
    clause_matches: dict | None = None,
) -> tuple[list[dict], dict]:
    """Build a Flow V2.2 beam-search edit plan directly from SCHEMA=8.1 ``flow_pool``.

    Supports contiguous same-parent hero breathing shots (2.0-3.8s), multi-clip visual
    cohesion via CLIP ViT-B-16 cosine similarity + palette worlds, and optional P3
    ``sentence_graph`` / SigLIP ``clause_matches`` alignment.
    Returns ``(plan, meta)``.
    """
    _ = kicks, snares, risers, style
    idx_data = json.loads(Path(subclips_index_path).read_text(encoding="utf-8"))
    adj = {int(k): [int(x) for x in v] for k, v in (idx_data.get("palette_world_adjacency") or {}).items()}
    world_names = {int(k): str(v) for k, v in (idx_data.get("palette_worlds") or {}).items()}
    rejected_spans = _load_rejected_spans(feedback_path)
    clip_vecs = clip_embeddings if clip_embeddings is not None else _load_clip_vitb16_vecs_stdlib(subclips_index_path)

    clip_by_name: dict[str, int] = {}
    clip_by_path: dict[str, int] = {}
    for ci, clip in enumerate(clips, 1):
        p = Path(clip.path)
        clip_by_name.setdefault(p.name, ci)
        try:
            clip_by_path[str(p.resolve())] = ci
        except OSError:
            pass

    pool = []
    for sub in idx_data.get("subclips") or ():
        if not sub.get("is_flow_pool"):
            continue
        if sub.get("is_dup"):
            continue
        if str(sub.get("role") or "") in _BLOCK_ROLES:
            continue
        if _overlaps_rejected(sub, rejected_spans):
            continue
        # Require usable parent clip present in caller's loaded clips list
        pname = str(sub.get("parent_name") or "")
        ppath = str(sub.get("parent_path") or "")
        ci = clip_by_path.get(ppath)
        if ci is None:
            ci = clip_by_name.get(pname)
        if ci is None:
            continue
        dur = float(sub.get("duration") or (float(sub.get("out_t") or 0.0) - float(sub.get("in_t") or 0.0)))
        if dur < 0.55:
            continue
        sub_copy = dict(sub)
        sub_copy["_clip_idx"] = ci
        pool.append(sub_copy)

    if hero_breathing_shots:
        pool.extend(_merge_contiguous_hero_spans(pool))

    if len(pool) < 2:
        raise ValueError(f"Flow V2.2 needs >= 2 usable flow_pool sub-clips matching loaded clips (found {len(pool)}).")

    slots, _drop_indices = _plan_beat_grid_frames(
        beats, duration, start, drops=drops, downbeats=downbeats,
        kicks=kicks, snares=snares, fps=fps, target_shot_s=target_shot_s,
        hero_breathing_shots=bool(hero_breathing_shots),
        sentence_graph=sentence_graph,
    )
    n_shots = len(slots)

    # Pre-index clause match scores (subclip_id -> max SigLIP relevance) by slot start/end time
    def _clause_bonus(sub: dict, sf: int, ef: int) -> float:
        if not clause_matches or not sentence_graph:
            return 0.0
        mid_t = 0.5 * (sf + ef) / float(fps)
        sid = str(sub.get("subclip_id") or "")
        best_b = 0.0
        for cl in sentence_graph.get("clauses") or ():
            cs, ce = float(cl.get("start") or 0.0), float(cl.get("end") or 0.0)
            if cs - 0.15 <= mid_t <= ce + 0.15:
                cid = str(cl.get("id"))
                cmap = clause_matches.get(cid) or clause_matches.get(cl.get("id")) or {}
                score = float(cmap.get(sid) or 0.0)
                if score > best_b:
                    best_b = score
        return min(18.0, best_b * 18.0)

    def _hero_bonus(sub: dict, need_dur: float) -> float:
        if not hero_breathing_shots or need_dur < 1.90:
            return 0.0
        sb_dur = float(sub.get("duration") or 0.0)
        if sb_dur < need_dur * 0.72:
            return -25.0
        cool = float(sub.get("coolness_pct") or 50.0)
        pcls = str(sub.get("pattern_class") or "")
        b = 0.0
        if cool >= 75.0:
            b += 14.0
        if sub.get("curated"):
            b += 8.0
        if pcls.startswith(("orbit_", "push_in", "tracking_chase", "projectile")):
            b += 10.0
        if sub.get("hero_merged_count"):
            b += 8.0
        if sb_dur >= need_dur * 0.90:
            b += 8.0
        return b

    # Precompute pair verdicts once for fast beam search
    def _canon(s: dict) -> str:
        return str(s.get("canonical_id") or s.get("dhash") or s.get("parent_name") or "")

    def _start_priority(s: dict) -> float:
        curated_b = 12.0 if s.get("curated") else 0.0
        cool = float(s.get("coolness_pct") or 50.0) * 0.15
        spd = float((s.get("exit_window") or {}).get("norm_speed") or 0.5)
        first_dur = (slots[0][1] - slots[0][0]) / float(fps)
        return curated_b + cool + min(8.0, spd * 3.0) + _hero_bonus(s, first_dur) + _clause_bonus(s, slots[0][0], slots[0][1])

    starts = sorted(range(len(pool)), key=lambda i: _start_priority(pool[i]), reverse=True)[:max(beam_width, 16)]
    beam = [(_start_priority(pool[i]), [i], {_canon(pool[i])}, {pool[i]["parent_name"]}, [pool[i].get("palette_world")]) for i in starts]

    verdict_cache: dict[tuple[int, int, bool], dict] = {}

    def _score_pair(ia: int, ib: int, is_drop: bool) -> dict:
        key = (ia, ib, bool(is_drop))
        hit = verdict_cache.get(key)
        if hit is None:
            hit = score_join_v2(pool[ia], pool[ib], adjacent_worlds=adj, on_strong_beat_with_flash=bool(is_drop))
            verdict_cache[key] = hit
        return hit

    for step_idx in range(1, n_shots):
        sf, ef, is_strong, is_drop = slots[step_idx]
        need_dur = (ef - sf) / float(fps)
        is_hero_slot = bool(hero_breathing_shots and need_dur >= 1.90)
        next_beam = []
        for total_sc, seq, used_can, used_par, worlds in beam:
            ia = seq[-1]
            sa = pool[ia]
            va = clip_vecs.get(str(sa.get("subclip_id") or ""))
            # Gather top candidates not reusing canonical clip or same parent
            cands = []
            for ib, sb in enumerate(pool):
                cb_id = _canon(sb)
                if cb_id in used_can:
                    continue
                if sb["parent_name"] in used_par:
                    continue
                sb_dur = float(sb.get("duration") or 0.0)
                min_ratio = 0.72 if is_hero_slot else 0.55
                if sb_dur < need_dur * min_ratio:
                    continue
                dur_fit = 0.0 if sb_dur >= need_dur * 0.72 else -28.0
                v = _score_pair(ia, ib, is_drop)
                sc = float(v["score"])
                if sc <= 0.0 and not is_drop:
                    if not bridged_transitions:
                        continue
                    sc = 18.0
                wb = sb.get("palette_world")
                # Encourage palette-world coherence across non-drop cuts (<= 2 worlds/section)
                w_bonus = 0.0
                if not is_drop and wb is not None and sa.get("palette_world") is not None:
                    if int(wb) == int(sa.get("palette_world")):
                        w_bonus = 10.0
                    elif int(wb) in adj.get(int(sa.get("palette_world")), []):
                        w_bonus = 3.0
                    else:
                        w_bonus = -28.0
                # Multi-clip visual motif cohesion (CLIP ViT-B-16 cosine against previous + window of last 2)
                coh_bonus = 0.0
                if va is not None:
                    vb = clip_vecs.get(str(sb.get("subclip_id") or ""))
                    if vb is not None:
                        coh_bonus += max(0.0, _cosine_vec(va, vb) - 0.35) * 14.0
                        if len(seq) >= 2:
                            vp = clip_vecs.get(str(pool[seq[-2]].get("subclip_id") or ""))
                            if vp is not None:
                                coh_bonus += max(0.0, _cosine_vec(vp, vb) - 0.40) * 6.0
                cur_bonus = 4.0 if sb.get("curated") else 0.0
                dry_bonus = 10.0 if (v["passed"] and v["score"] >= DRY_FLOW_SCORE and v["compat_kind"].startswith("strong_")) else 0.0
                fig_info = v.get("figure_alignment") or {}
                fig_bonus = (float(fig_info.get("figure_score", 0.5)) - 0.50) * 26.0
                h_bonus = _hero_bonus(sb, need_dur)
                c_bonus = _clause_bonus(sb, sf, ef)
                step_score = sc + dur_fit + w_bonus + coh_bonus + cur_bonus + dry_bonus + fig_bonus + h_bonus + c_bonus
                if is_drop and is_strong:
                    step_score += float(sb.get("coolness_pct") or 50.0) * 0.1
                cands.append((step_score, ib, sb, cb_id, wb))
            if not cands:
                # Relax duration floor once if pool runs tight (prefer longest matching parent-unique clips)
                for ib, sb in enumerate(pool):
                    cb_id = _canon(sb)
                    if cb_id in used_can or sb["parent_name"] in used_par:
                        continue
                    v = _score_pair(ia, ib, is_drop)
                    dur_pref = min(15.0, float(sb.get("duration") or 0.0) * 6.0)
                    cands.append((float(v["score"]) + dur_pref, ib, sb, cb_id, sb.get("palette_world")))
            cands.sort(key=lambda x: x[0], reverse=True)
            for step_score, ib, sb, cb_id, wb in cands[:6]:
                next_beam.append((
                    total_sc + step_score,
                    seq + [ib],
                    used_can | {cb_id},
                    used_par | {sb["parent_name"]},
                    worlds + [wb],
                ))
        if not next_beam:
            break
        # Deduplicate beams ending on same sub-clip
        next_beam.sort(key=lambda x: x[0], reverse=True)
        seen_end = set()
        pruned = []
        for entry in next_beam:
            end_key = (entry[1][-1], len(entry[1]))
            if end_key in seen_end:
                continue
            seen_end.add(end_key)
            pruned.append(entry)
            if len(pruned) >= beam_width:
                break
        beam = pruned

    best_score, best_seq, _uc, _up, _ws = beam[0]
    plan: list[dict] = []
    join_counts = {"dry_flow": 0, "bridged": 0, "impact_stop": 0}
    join_details = []
    last_bridge_tr = ""
    consecutive_whips = 0
    alt_transitions = ("glow_match", "zoom_through", "fisheye_punch", "displace_warp", "cam_shake_hit")
    alt_idx = 0

    def _pick_semantic_sfx(prev_s: dict, cur_s: dict, j_type: str) -> str | None:
        tags_text = " ".join(str(x).lower() for x in (cur_s.get("tags") or ()))
        prev_tags = " ".join(str(x).lower() for x in (prev_s.get("tags") or ()))
        role_text = f"{cur_s.get('role') or ''} {prev_s.get('role') or ''} {tags_text} {prev_tags}".lower()
        world_name = str(cur_s.get("palette_world_name") or "").lower()
        pcls = str(cur_s.get("pattern_class") or "").lower()
        if any(k in role_text for k in ("sword", "blade", "katana", "slash", "steel")):
            return "sword_clang"
        if any(k in role_text for k in ("punch", "fist", "kick", "strike", "hit", "brawl", "combat")):
            return "fist_impact"
        if "fire" in world_name or any(k in role_text for k in ("fire", "flame", "explosion", "blast", "spark")):
            return "fire_whoosh"
        if j_type == "bridged" and pcls.startswith(("orbit_", "push_in", "projectile")):
            return "energy_charge"
        if j_type == "impact_stop":
            return "fist_impact"
        return None

    for i, pool_idx in enumerate(best_seq):
        sf, ef, is_strong, is_drop = slots[i]
        shot_dur = (ef - sf) / float(fps)
        sub = pool[pool_idx]
        ci = int(sub["_clip_idx"])
        clip = clips[ci - 1]
        clip_total_s = (clip.frames / clip.fps) if clip.fps else 0.0
        sub_in = float(sub.get("in_t") or 0.0)
        sub_out = float(sub.get("out_t") or (sub_in + shot_dur))
        sub_dur = max(0.45, sub_out - sub_in)
        # Allow gentle slow-mo up to 1.45x (speed >= 0.69x) or trim naturally to shot_dur
        if sub_dur >= shot_dur:
            src_dur = shot_dur
            spd_rate = 1.0
            spd_dict = {"kind": "constant", "rate": 1.0, "preset": "normal"}
        else:
            src_dur = sub_dur
            if clip_total_s and sub_in + src_dur > clip_total_s:
                src_dur = max(0.35, clip_total_s - sub_in)
            spd_rate = round(max(0.55, min(1.0, src_dur / max(0.05, shot_dur))), 4)
            spd_dict = {"kind": "constant", "rate": spd_rate, "preset": "apex_slowmo" if spd_rate < 0.85 else "normal"}

        item: dict = {
            "start_frame": sf,
            "end_frame": ef,
            "start": sf / float(fps),
            "end": ef / float(fps),
            "anchor_t": sf / float(fps),
            "excerpt": {
                "clip": ci,
                "start": round(sub_in, 3),
                "dur": round(src_dur, 3),
                "phase": str(sub.get("pattern_class") or "action"),
            },
            "transition": "cut",
            "effect": "none",
            "speed": spd_dict,
            "planned_speed": spd_rate,
            "crop_rect": sub.get("crop_box"),
            "subclip_id": sub.get("subclip_id"),
            "pattern_class": sub.get("pattern_class"),
            "palette_world": sub.get("palette_world"),
            "palette_world_name": sub.get("palette_world_name") or world_names.get(int(sub["palette_world"]), "") if sub.get("palette_world") is not None else "",
            "is_hero_breathing": bool(hero_breathing_shots and shot_dur >= 1.90),
            "hero_merged_count": int(sub.get("hero_merged_count") or 1),
            "reason": f"flow_v2.2 {sub.get('pattern_class')} ({sub.get('palette_world_name', '')})",
        }

        if i > 0:
            prev_sub = pool[best_seq[i - 1]]
            verdict = _score_pair(best_seq[i - 1], pool_idx, is_drop)
            jt = classify_join_type(
                prev_sub, sub, verdict,
                on_strong_beat=is_strong, is_drop=is_drop,
                bridged_enabled=bridged_transitions,
            )
            join_counts[jt["join_type"]] += 1
            item["join_type"] = jt["join_type"]
            item["flow_v2"] = {
                "score": verdict["score"],
                "prob": verdict.get("prob"),
                "passed": verdict["passed"],
                "compat_kind": verdict["compat_kind"],
                "speed_ratio": verdict["speed_ratio"],
                "a_class": verdict["a_class"],
                "b_class": verdict["b_class"],
                "world_a": prev_sub.get("palette_world_name") or "",
                "world_b": sub.get("palette_world_name") or "",
                "reason": verdict["reason"],
            }
            sem_sfx = _pick_semantic_sfx(prev_sub, sub, jt["join_type"])
            if jt["join_type"] == "impact_stop":
                item["transition"] = jt["transition"]
                item["effect"] = "punch_in"
                if sem_sfx:
                    item["semantic_sfx"] = sem_sfx
                consecutive_whips = 0
            elif jt["join_type"] == "bridged":
                tr_name = jt["transition"]
                bspec = dict(jt["bridge_spec"]) if jt["bridge_spec"] else None
                is_whip_like = tr_name.startswith(("whip_", "slide_", "swoosh_"))
                # Never chain > 2 whip-like transitions in a row; mix dry cuts & non-whip accents.
                if is_whip_like and consecutive_whips >= 2:
                    consecutive_whips = 0
                    if float(verdict["score"]) >= 58.0:
                        item["transition"] = "cut"
                        item["join_type"] = "dry_flow"
                        join_counts["bridged"] = max(0, join_counts["bridged"] - 1)
                        join_counts["dry_flow"] += 1
                        if sem_sfx and is_strong:
                            item["semantic_sfx"] = sem_sfx
                        last_bridge_tr = ""
                    else:
                        tr_name = alt_transitions[alt_idx % len(alt_transitions)]
                        alt_idx += 1
                        item["transition"] = tr_name
                        item["semantic_sfx"] = sem_sfx or (
                            "sword_clang" if tr_name == "fisheye_punch"
                            else "energy_charge" if tr_name in ("glow_match", "displace_warp")
                            else "fist_impact"
                        )
                        last_bridge_tr = tr_name
                else:
                    # Avoid repeating the exact same bridged transition twice in a row (transition_monotony).
                    if bspec and tr_name == last_bridge_tr:
                        bspec["zoom_peak"] = 1.08
                        bspec["dx"] = round(float(bspec.get("dx") or 0.0) * 0.5, 3)
                        bspec["sfx_kind"] = "whoosh_zoom"
                        tr_name = "whip_zoom_in"
                        bspec["fallback_transition"] = tr_name
                        jt["sfx_kind"] = "whoosh_zoom"
                    last_bridge_tr = tr_name
                    if motion_compositor and bspec:
                        item["motion_bridge"] = bspec
                        item["transition"] = tr_name
                    else:
                        item["transition"] = tr_name
                    if sem_sfx and (alt_idx % 2 == 0 or tr_name not in ("whip_left", "whip_right")):
                        item["semantic_sfx"] = sem_sfx
                        alt_idx += 1
                    consecutive_whips = (consecutive_whips + 1) if tr_name.startswith(("whip_", "slide_", "swoosh_")) else 0
            else:
                item["transition"] = "cut"
                consecutive_whips = 0
                if sem_sfx and is_strong:
                    item["semantic_sfx"] = sem_sfx
            join_details.append({
                "cut": i,
                "at_s": round(sf / float(fps), 3),
                "from": f"{prev_sub['parent_name']}:{prev_sub['in_t']}",
                "to": f"{sub['parent_name']}:{sub['in_t']}",
                "join_type": jt["join_type"],
                "sfx_kind": jt["sfx_kind"],
                **item["flow_v2"],
            })
        else:
            item["join_type"] = "start"

        plan.append(item)

    hero_slots = sum(1 for item in plan if item.get("is_hero_breathing"))
    meta = {
        "planner": "flow_v2.2",
        "pool_size": len(pool),
        "beam_score": round(best_score, 2),
        "hero_breathing_count": hero_slots,
        "clip_cohesion_enabled": bool(clip_vecs),
        "join_counts": join_counts,
        "joins": join_details,
    }
    return plan, meta


def chain_worlds_ok(chain: list[dict], adjacent_worlds: dict[int, list[int]] | None = None) -> bool:
    """Dry-flow chain stays within 1 palette world + at most 1 adjacent world."""
    worlds = []
    for sub in chain:
        w = sub.get("palette_world")
        if w is not None and w not in worlds:
            worlds.append(int(w))
    if len(worlds) <= 1:
        return True
    if len(worlds) > 2:
        return False
    if adjacent_worlds is None:
        return True
    return worlds[1] in adjacent_worlds.get(worlds[0], [])


def cluster_palette_worlds_stdlib(subclips: list[dict], k: int = 6, iters: int = 18) -> tuple[dict[int, str], dict[int, list[int]]]:
    """Deterministic pure-stdlib k-means on CIELAB (L/100, C/60, 12-bin hue*0.5).

    Mutates each subclip dict to set ``palette_world`` (int) and ``palette_world_name`` (str).
    Returns ``(world_names, adjacent_worlds)``.
    """
    vecs = []
    for s in subclips:
        col = s.get("color") or {}
        l_n = float(col.get("mean_L", 50.0)) / 100.0
        c_n = min(1.5, float(col.get("chroma", 18.0)) / 60.0)
        hh = col.get("hue_hist") or [0.0] * 12
        vecs.append([l_n, c_n] + [0.5 * float(x) for x in hh])
    if not vecs:
        return {}, {}
    k = max(1, min(k, len(vecs)))
    dim = len(vecs[0])

    # Deterministic spread init (evenly spaced by sorted luma + chroma)
    order = sorted(range(len(vecs)), key=lambda i: (vecs[i][1], vecs[i][0]))
    centroids = [list(vecs[order[int(j * (len(order) - 1) / max(1, k - 1))]]) for j in range(k)]

    def _dist2(a, b):
        return sum((x - y) * (x - y) for x, y in zip(a, b))

    assigns = [0] * len(vecs)
    for _ in range(iters):
        changed = False
        for i, v in enumerate(vecs):
            best_c = min(range(k), key=lambda c: _dist2(v, centroids[c]))
            if best_c != assigns[i]:
                assigns[i] = best_c
                changed = True
        if not changed:
            break
        sums = [[0.0] * dim for _ in range(k)]
        cnts = [0] * k
        for i, v in enumerate(vecs):
            c = assigns[i]
            cnts[c] += 1
            for d in range(dim):
                sums[c][d] += v[d]
        for c in range(k):
            if cnts[c] > 0:
                centroids[c] = [sums[c][d] / cnts[c] for d in range(dim)]

    # Name each cluster distinctly from its centroid L/C/hue (no grey_mono / grey_mono_1 dupes!)
    names: dict[int, str] = {}
    used: set[str] = set()
    fallbacks = ("dark_mono", "slate_cool", "cold_blue", "fire_warm", "pastel_day", "psychedelic")
    for c in range(k):
        L = centroids[c][0] * 100.0
        C = centroids[c][1] * 60.0
        hh = centroids[c][2:]
        peak_bin = max(range(len(hh)), key=lambda b: hh[b]) if hh else 0
        if C < 16.0 and L < 36.0:
            base = "dark_mono"
        elif C < 16.0:
            base = "slate_cool"
        elif C > 34.0 and L < 48.0:
            base = "neon_night"
        elif C > 34.0:
            base = "psychedelic"
        elif L > 62.0:
            base = "pastel_day"
        elif peak_bin in (0, 1, 10, 11):
            base = "fire_warm"
        else:
            base = "cold_blue"
        if base in used:
            base = next((fb for fb in fallbacks if fb not in used), f"{base}_{c}")
        used.add(base)
        names[c] = base

    # Adjacency: each world is adjacent to its 2 nearest centroids (symmetric)
    adj: dict[int, list[int]] = {c: [] for c in range(k)}
    for c in range(k):
        others = sorted((j for j in range(k) if j != c), key=lambda j: _dist2(centroids[c], centroids[j]))
        for j in others[:2]:
            if j not in adj[c]:
                adj[c].append(j)
            if c not in adj[j]:
                adj[j].append(c)

    for s, c in zip(subclips, assigns):
        s["palette_world"] = int(c)
        s["palette_world_name"] = names[c]
    return names, adj
