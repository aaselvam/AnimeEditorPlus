"""Flow-edit looks, quick eased transitions, clip accents, and speed scaling presets.

Transitions are fast (2-6 frames at 24 fps) with smooth ease-in / ease-out curves
following standard AMV flow-editing grammar: quick cross dissolves, directional whips,
eased slides, whip zooms, rotational spins, flashes, glitches, and speed ramps.
"""

from . import velocity

# Clip-entry / accent effects evaluated at 24 fps with smooth cubic/quadratic easing.
EFFECTS = {
    "none": "",
    "punch_in": "zoompan=z='1+0.12*(1-pow(1-min(1,on/12),3))':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s=1920x1080:fps=24",
    "punch_out": "zoompan=z='1+0.12*pow(1-min(1,on/12),3)':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s=1920x1080:fps=24",
    "zoom_settle": "zoompan=z='1+0.22*pow(1-min(1,on/6),3)':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s=1920x1080:fps=24",
    "zoom_punch": "zoompan=z='1+0.14*(1-pow(1-min(1,on/6),3))':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s=1920x1080:fps=24",
    "impact_shake": (
        "zoompan=z='1.08-0.06*(1-pow(1-min(1,on/6),3))':"
        "x='iw/2-iw/zoom/2+iw*0.022*sin(on*2.3)*pow(1-min(1,on/6),2)':"
        "y='ih/2-ih/zoom/2+ih*0.018*cos(on*2.7)*pow(1-min(1,on/6),2)':d=1:s=1920x1080:fps=24"
    ),
    "exposure_pop": "eq=brightness=0.14:contrast=1.18:enable='between(n,0,1)',eq=brightness=0.05:contrast=1.07:enable='between(n,2,3)'",
    "slow_push": "zoompan=z='1+0.07*(1-pow(1-min(1,on/72),2))':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s=1920x1080:fps=24",
    "slow_pull": "zoompan=z='1.07-0.07*(1-pow(1-min(1,on/72),2))':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s=1920x1080:fps=24",
    "handheld_drift": (
        "zoompan=z='1.035':"
        "x='iw/2-iw/zoom/2+iw*0.006*sin(on*0.071)+iw*0.003*sin(on*0.173)':"
        "y='ih/2-ih/zoom/2+ih*0.005*cos(on*0.089)+ih*0.0025*cos(on*0.197)':d=1:s=1920x1080:fps=24"
    ),
    "beat_breathe": "zoompan=z='1.015+0.022*max(0,sin(on*0.5236))':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s=1920x1080:fps=24",
    "push": "zoompan=z='1.05':x='iw/2-iw/zoom/2+on*0.35':y='ih/2-ih/zoom/2':d=1:s=1920x1080:fps=24",
    "contrast": "eq=contrast=1.12:saturation=1.08",
}

# name: (FFmpeg xfade, seconds, directional blur axis or None, Resolve XML transition, edge treatment)
# All transitions stay snappy (0.08-0.25s, i.e. 2-6 frames at 24 fps).
# Resolve's FCP7 import only maps cross, additive, and dip dissolves plus basic wipes;
# real eased versions live in resolve_presets/Transitions/.
XFADES = {
    "dissolve": ("fade", 0.25, None, "Cross Dissolve", None),
    "fast_dissolve": ("fade", 0.17, None, "Cross Dissolve", None),
    "blur_dissolve": ("hblur", 0.20, "x", "Cross Dissolve", None),
    "flash": ("fadewhite", 0.08, None, "Additive Dissolve", None),
    "exposure_flash": ("fadewhite", 0.13, None, "Additive Dissolve", "bright"),
    "impact": ("fadewhite", 0.12, None, "Additive Dissolve", "bright"),
    "dip_black": ("fadeblack", 0.21, None, "Dip to Color Dissolve", None),
    "dip_white": ("fadewhite", 0.17, None, "Dip to Color Dissolve", None),
    "leak": ("fade", 0.17, None, "Additive Dissolve", "warm"),
    "whip_left": ("fade", 0.13, "x", "Cross Dissolve", None),
    "whip_right": ("fade", 0.13, "x", "Cross Dissolve", None),
    "whip_up": ("fade", 0.13, "y", "Cross Dissolve", None),
    "whip_down": ("fade", 0.13, "y", "Cross Dissolve", None),
    "whip_zoom_in": ("zoomin", 0.17, "x", "Cross Dissolve", None),
    "whip_zoom_out": ("fade", 0.17, "x", "Cross Dissolve", None),
    "slide_left": ("smoothleft", 0.17, "x", "Edge Wipe", None),
    "slide_right": ("smoothright", 0.17, "x", "Edge Wipe", None),
    "slide_up": ("smoothup", 0.17, "y", "Edge Wipe", None),
    "slide_down": ("smoothdown", 0.17, "y", "Edge Wipe", None),
    "spin_cw": ("radial", 0.17, "x", "Cross Dissolve", None),
    "spin_ccw": ("radial", 0.17, "x", "Cross Dissolve", None),
    "glitch": ("pixelize", 0.17, None, "Cross Dissolve", "glitch"),
    "rgb_split": ("hblur", 0.17, "x", "Cross Dissolve", "glitch"),
    "swoosh_left": ("slideleft", 0.21, "x", "Edge Wipe", None),
    "swoosh_right": ("slideright", 0.21, "x", "Edge Wipe", None),
    "swoosh_up": ("slideup", 0.21, "y", "Edge Wipe", None),
    "swoosh_down": ("slidedown", 0.21, "y", "Edge Wipe", None),
    "zoom": ("zoomin", 0.17, None, "Cross Dissolve", None),
    # Real physics-based bridge transitions (true durations live in transitions.BRIDGE_SPECS;
    # legacy XFADES fallback stays capped at <= 0.25s to satisfy existing catalog contract).
    "cam_shake_hard": ("fade", 0.25, None, "Cross Dissolve", None),
    "cam_shake_soft": ("fade", 0.25, None, "Cross Dissolve", None),
    "cam_shake_hit": ("fade", 0.25, None, "Cross Dissolve", None),
    "optical_flash": ("fadewhite", 0.25, None, "Additive Dissolve", "bright"),
    "warm_leak": ("fade", 0.25, None, "Additive Dissolve", "warm"),
    "neon_leak": ("fade", 0.25, None, "Additive Dissolve", "warm"),
    "glitch_tear": ("pixelize", 0.25, None, "Cross Dissolve", "glitch"),
    "zoom_through": ("zoomin", 0.25, None, "Cross Dissolve", None),
}
TRANSITIONS = ("cut", "match", *XFADES)

# Speed scaling & eased speed-ramp presets.
# Each preset defines:
#   kind: "constant" or "ramp"
#   segments: tuple of (timeline_fraction_end, speed_multiplier) spanning 0.0..1.0
#   easing: human-readable curve label for Resolve comments/metadata
SPEED_PRESETS = {
    "normal": {"kind": "constant", "segments": ((1.0, 1.0),), "easing": "linear"},
    "fast_125": {"kind": "constant", "segments": ((1.0, 1.25),), "easing": "constant"},
    "fast_140": {"kind": "constant", "segments": ((1.0, 1.40),), "easing": "constant"},
    "fast_165": {"kind": "constant", "segments": ((1.0, 1.65),), "easing": "constant"},
    "slow_80": {"kind": "constant", "segments": ((1.0, 0.80),), "easing": "constant"},
    # Accelerating ease-in ramp into the cut (modeled on 1.0x -> 1.5x -> 2.0x -> 3.0x lead-in).
    "ramp_out": {
        "kind": "ramp",
        "segments": ((0.52, 1.0), (0.75, 1.40), (0.88, 1.90), (1.0, 2.75)),
        "easing": "ease_in_expo",
    },
    # Fast entry decelerating smoothly into normal hero speed.
    "ramp_in": {
        "kind": "ramp",
        "segments": ((0.14, 2.40), (0.28, 1.65), (0.44, 1.20), (1.0, 1.0)),
        "easing": "ease_out_expo",
    },
    # Classic AMV velocity ease-in-out U-curve: fast entry -> smooth hero middle -> fast exit whip.
    "ramp_inout": {
        "kind": "ramp",
        "segments": ((0.14, 2.20), (0.26, 1.40), (0.74, 0.92), (0.86, 1.40), (1.0, 2.20)),
        "easing": "ease_in_out_cubic",
    },
    # Brisk windup into slow-motion impact peak, snapping back out on follow-through.
    "impact_slowmo": {
        "kind": "ramp",
        "segments": ((0.28, 1.55), (0.64, 0.72), (1.0, 1.30)),
        "easing": "ease_in_out_sine",
    },
    # Punchy energy burst for 1-2s transitional action shots.
    "beat_burst": {
        "kind": "ramp",
        "segments": ((0.24, 1.60), (0.74, 1.10), (1.0, 1.75)),
        "easing": "ease_in_out_quad",
    },
}

# Whole-timeline grades. The MP4 bakes these. The matching Fusion effects are the Resolve versions.
LOOKS = {
    "native": "",
    "ember": "colorbalance=rs=0.05:gs=-0.02:bs=-0.07:rm=0.04:bm=-0.04:rh=0.10:gh=0.03:bh=-0.07,eq=contrast=1.12:saturation=1.08:gamma=0.97",
    "ink": "hue=s=0,eq=contrast=1.36:brightness=-0.03:gamma=0.88,vignette=PI/4",
    "heat": "colorbalance=rs=0.12:gs=-0.03:bs=-0.10:rm=0.08:bm=-0.06:rh=0.18:gh=0.04:bh=-0.10,eq=contrast=1.18:saturation=1.24:gamma=0.95",
    "night": "colorbalance=rs=-0.04:bs=0.07:rm=-0.03:bm=0.05:rh=-0.02:bh=0.02,eq=contrast=1.22:saturation=0.74:gamma=0.90:brightness=-0.02,vignette=PI/5",
    "bloom": "eq=contrast=1.06:saturation=1.14:gamma=1.03:brightness=0.02,unsharp=7:7:0.7:7:7:0.0",
    # Fallback grades for new cinematic looks (full multi-node bloom graphs live in finishing.py).
    "cyberpunk_neon": "colorbalance=rs=-0.06:gs=-0.02:bs=0.08:rm=0.03:gm=-0.03:bm=0.07:rh=0.14:gh=-0.04:bh=0.16,eq=contrast=1.16:saturation=1.28:gamma=0.94:brightness=-0.02",
    "cinema_halation": "colorbalance=rs=0.03:gs=-0.01:bs=-0.06:rm=0.04:gm=0.01:bm=-0.04:rh=0.12:gh=0.04:bh=-0.10,eq=contrast=1.12:saturation=1.10:gamma=0.97",
    "dark_trance": "colorbalance=rs=-0.06:gs=0.02:bs=0.07:rm=-0.02:gm=0.00:bm=0.03:rh=0.10:gh=-0.03:bh=-0.02,eq=contrast=1.22:saturation=0.94:gamma=0.91:brightness=-0.03,vignette=PI/5",
    "dream_romance": "colorbalance=rs=0.05:gs=0.01:bs=-0.02:rm=0.05:gm=0.02:bm=-0.02:rh=0.08:gh=0.04:bh=-0.03,eq=contrast=1.04:saturation=1.08:gamma=1.05:brightness=0.02",
}
STYLE_LOOK = {"flow": "ember", "ink": "ink", "leak": "heat", "zoom": "night", "whip": "bloom",
              "mix": "ember"}
STYLES = tuple(STYLE_LOOK)
STYLE_NOTES = {
    "flow": "Keep true visual matches hard-cut, bridge flow shifts with quick 4-6f cross dissolves and eased whips, punctuate big kicks with whip zooms, spins, or flashes, and use speed ramps.",
    "ink": "Monochrome impact editing. Land hits on kicks with crisp flashes, impacts, glitches, and eased zoom punches.",
    "leak": "Bright impacts and color blow into the next shot with warm light leaks, exposure washes, and eased whips.",
    "zoom": "Hold faces and close-ups, then whip-zoom, settle, or punch through the hit with velocity ramps.",
    "whip": "Keep screen direction moving with directional whips, eased slides, spins, and fast velocity curves.",
    "mix": "Use the full preset library in one cut: quick dissolves, whips, slides, whip zooms, spins, flashes, glitches, and light leaks.",
}
STYLE_BUDGETS = {
    "flow": {
        "dissolve": 6, "fast_dissolve": 6, "blur_dissolve": 4,
        "whip_left": 5, "whip_right": 5, "whip_up": 3, "whip_down": 3,
        "slide_left": 3, "slide_right": 3, "slide_up": 2, "slide_down": 2,
        "whip_zoom_in": 3, "whip_zoom_out": 3, "zoom": 2, "zoom_through": 3,
        "spin_cw": 2, "spin_ccw": 2,
        "flash": 3, "exposure_flash": 2, "impact": 3, "optical_flash": 3,
        "cam_shake_hard": 2, "cam_shake_soft": 2, "cam_shake_hit": 3,
        "glitch": 2, "rgb_split": 2, "glitch_tear": 2,
        "leak": 2, "warm_leak": 2, "neon_leak": 2, "dip_black": 1, "dip_white": 1,
    },
    "ink": {
        "flash": 6, "exposure_flash": 4, "impact": 5, "optical_flash": 5,
        "cam_shake_hard": 3, "cam_shake_hit": 4,
        "glitch": 3, "rgb_split": 2, "glitch_tear": 3,
        "dip_black": 2, "dip_white": 2, "whip_zoom_in": 2, "zoom_through": 2,
        "dissolve": 2, "fast_dissolve": 2,
    },
    "leak": {
        "leak": 6, "warm_leak": 6, "neon_leak": 3, "exposure_flash": 4, "optical_flash": 4,
        "flash": 3, "dip_white": 2, "cam_shake_soft": 3, "zoom_through": 2,
        "dissolve": 4, "fast_dissolve": 3, "blur_dissolve": 3,
        "whip_left": 3, "whip_right": 3, "whip_up": 2, "whip_down": 2,
    },
    "zoom": {
        "zoom": 5, "zoom_through": 5, "whip_zoom_in": 5, "whip_zoom_out": 4, "spin_cw": 2, "spin_ccw": 2,
        "cam_shake_hard": 2, "cam_shake_soft": 2, "cam_shake_hit": 2,
        "flash": 2, "optical_flash": 2, "impact": 2, "dissolve": 3, "fast_dissolve": 2,
    },
    "whip": {
        "whip_left": 6, "whip_right": 6, "whip_up": 4, "whip_down": 4,
        "slide_left": 4, "slide_right": 4, "slide_up": 2, "slide_down": 2,
        "spin_cw": 3, "spin_ccw": 3, "blur_dissolve": 4, "fast_dissolve": 3,
        "cam_shake_hard": 2, "cam_shake_soft": 3, "cam_shake_hit": 2,
        "zoom_through": 3, "neon_leak": 2, "flash": 2, "optical_flash": 2,
    },
    "mix": {
        "dissolve": 3, "fast_dissolve": 3, "blur_dissolve": 2,
        "whip_left": 2, "whip_right": 2, "whip_up": 2, "whip_down": 2,
        "slide_left": 2, "slide_right": 2, "slide_up": 1, "slide_down": 1,
        "whip_zoom_in": 2, "whip_zoom_out": 2, "zoom": 2, "zoom_through": 2,
        "cam_shake_hard": 2, "cam_shake_soft": 2, "cam_shake_hit": 2,
        "spin_cw": 2, "spin_ccw": 2, "glitch": 2, "rgb_split": 2, "glitch_tear": 2,
        "flash": 2, "exposure_flash": 2, "optical_flash": 2, "impact": 2,
        "leak": 2, "warm_leak": 2, "neon_leak": 2, "dip_black": 1, "dip_white": 1,
    },
}
# Per 30 seconds.
LIMITS = {
    "dissolve": 6, "fast_dissolve": 6, "blur_dissolve": 4, "flash": 3, "exposure_flash": 2,
    "optical_flash": 3, "dip_black": 2, "dip_white": 2, "zoom": 3, "zoom_through": 3,
    "whip_zoom_in": 3, "whip_zoom_out": 3, "spin_cw": 2, "spin_ccw": 2,
    "glitch": 2, "rgb_split": 2, "glitch_tear": 2,
    "cam_shake_hard": 3, "cam_shake_soft": 3, "cam_shake_hit": 4,
    "impact": 3, "leak": 2, "warm_leak": 3, "neon_leak": 3,
    "whip_left": 5, "whip_right": 5, "whip_up": 3, "whip_down": 3,
    "slide_left": 3, "slide_right": 3, "slide_up": 2, "slide_down": 2,
    "swoosh_left": 2, "swoosh_right": 2, "swoosh_up": 1, "swoosh_down": 1,
    "punch_in": 4, "punch_out": 3, "zoom_settle": 5, "zoom_punch": 4,
    "impact_shake": 4, "exposure_pop": 4, "slow_push": 3, "slow_pull": 3,
    "handheld_drift": 6, "beat_breathe": 6, "push": 4, "contrast": 3,
}


FUSION = {
    "cut": "Hard Cut",
    "match": "Hard Cut",
    "dissolve": "AEP Smooth Dissolve",
    "fast_dissolve": "AEP Fast Dissolve",
    "blur_dissolve": "AEP Blur Dissolve",
    "whip_left": "AEP Whip Left",
    "whip_right": "AEP Whip Right",
    "whip_up": "AEP Whip Up",
    "whip_down": "AEP Whip Down",
    "whip_zoom_in": "AEP Whip Zoom In",
    "whip_zoom_out": "AEP Whip Zoom Out",
    "slide_left": "AEP Slide Left",
    "slide_right": "AEP Slide Right",
    "slide_up": "AEP Slide Up",
    "slide_down": "AEP Slide Down",
    "spin_cw": "AEP Spin CW",
    "spin_ccw": "AEP Spin CCW",
    "flash": "AEP Flash",
    "exposure_flash": "AEP Exposure Flash",
    "impact": "AEP Impact",
    "glitch": "AEP Glitch",
    "rgb_split": "AEP RGB Split",
    "zoom": "AEP Zoom Through",
    "leak": "AEP Light Leak",
    "dip_black": "AEP Dip Black",
    "dip_white": "AEP Dip White",
    "swoosh_left": "AEP Swoosh Left",
    "swoosh_right": "AEP Swoosh Right",
    "swoosh_up": "AEP Swoosh Up",
    "swoosh_down": "AEP Swoosh Down",
    "cam_shake_hard": "AEP Camera Shake Hard",
    "cam_shake_soft": "AEP Camera Shake Soft",
    "cam_shake_hit": "AEP Camera Shake Hit",
    "optical_flash": "AEP Optical Flash",
    "warm_leak": "AEP Warm Leak",
    "neon_leak": "AEP Neon Leak",
    "glitch_tear": "AEP Glitch Tear",
    "zoom_through": "AEP Zoom Through",
}


def fusion_name(transition):
    return FUSION.get(transition or "cut", "Hard Cut")


def budget(name, duration, style="flow"):
    cap = STYLE_BUDGETS.get(style, {}).get(name, 0)
    if cap <= 0:
        return 0
    return max(1, round(cap * duration / 30))


def transition_spec(name):
    item = XFADES.get(name)
    if not item:
        return None
    return {"xfade": item[0], "seconds": item[1], "axis": item[2], "resolve": item[3], "edge": item[4]}


def _is_spline_spec(spec):
    return isinstance(spec, dict) and spec.get("kind") == "spline" and bool(spec.get("points"))


def speed_spec(speed):
    """Normalize a speed preset name, float multiplier, or dict into a canonical speed spec."""
    if not speed:
        return {"preset": "normal", "kind": "constant", "rate": 1.0,
                "segments": ((1.0, 1.0),), "easing": "linear"}
    if isinstance(speed, (int, float)):
        rate = max(0.35, min(4.0, float(speed)))
        preset = "normal" if abs(rate - 1.0) < 0.01 else f"scale_{round(rate * 100)}"
        return {"preset": preset, "kind": "constant", "rate": round(rate, 4),
                "segments": ((1.0, round(rate, 4)),), "easing": "constant"}
    if isinstance(speed, str):
        info = SPEED_PRESETS.get(speed, SPEED_PRESETS["normal"])
        segs = tuple((float(f), float(r)) for f, r in info["segments"])
        avg = speed_average_rate({"segments": segs})
        return {"preset": speed if speed in SPEED_PRESETS else "normal",
                "kind": info["kind"], "rate": round(avg, 4),
                "segments": segs, "easing": info["easing"]}
    if isinstance(speed, dict):
        preset = str(speed.get("preset") or "normal")
        if speed.get("kind") == "spline" and speed.get("points"):
            pts = [(float(t), float(s)) for t, s in speed["points"]]
            slot_dur = float(speed.get("slot_dur", pts[-1][0]))
            src_dur = float(speed.get("src_dur", pts[-1][1]))
            min_rate = float(speed.get("min_rate", velocity.DEFAULT_MIN_RATE))
            max_rate = float(speed.get("max_rate", velocity.DEFAULT_MAX_RATE))
            if speed.get("segments"):
                segs = tuple((float(f), max(0.10, min(4.0, float(r)))) for f, r in speed["segments"])
            else:
                built = []
                denom = slot_dur if slot_dur > 1e-9 else max(1e-9, pts[-1][0])
                for i in range(1, len(pts)):
                    t0, s0 = pts[i - 1]
                    t1, s1 = pts[i]
                    dt = t1 - t0
                    seg_rate = (s1 - s0) / dt if dt > 1e-12 else 1.0
                    frac_end = 1.0 if i == len(pts) - 1 else (t1 / denom)
                    built.append((round(frac_end, 6), round(seg_rate, 6)))
                segs = tuple(built) if built else ((1.0, 1.0),)
            rate = float(speed.get("rate", src_dur / slot_dur if slot_dur > 0 else 1.0))
            easing = str(speed.get("easing") or "cubic_hermite")
            return {
                "preset": preset,
                "kind": "spline",
                "rate": round(rate, 6),
                "segments": segs,
                "easing": easing,
                "points": pts,
                "slot_dur": round(slot_dur, 6),
                "src_dur": round(src_dur, 6),
                "apex_tl": round(float(speed["apex_tl"]), 6) if speed.get("apex_tl") is not None else None,
                "apex_src": round(float(speed["apex_src"]), 6) if speed.get("apex_src") is not None else None,
                "min_rate": round(min_rate, 6),
                "max_rate": round(max_rate, 6),
            }
        if "segments" in speed and speed["segments"]:
            segs = tuple((float(f), max(0.35, min(4.0, float(r)))) for f, r in speed["segments"])
            kind = str(speed.get("kind") or ("ramp" if len(segs) > 1 else "constant"))
            easing = str(speed.get("easing") or ("ease_in_out" if kind == "ramp" else "constant"))
        elif preset in SPEED_PRESETS:
            info = SPEED_PRESETS[preset]
            segs = tuple((float(f), float(r)) for f, r in info["segments"])
            kind = info["kind"]
            easing = info["easing"]
        else:
            rate = max(0.35, min(4.0, float(speed.get("rate", 1.0))))
            segs = ((1.0, round(rate, 4)),)
            kind = "constant"
            easing = "constant"
        avg = speed_average_rate({"segments": segs})
        return {"preset": preset, "kind": kind, "rate": round(avg, 4),
                "segments": segs, "easing": easing}
    return speed_spec("normal")


def speed_average_rate(spec):
    """Exact integral average playback multiplier across [0.0..1.0]."""
    segs = spec.get("segments") or ((1.0, 1.0),)
    prev = 0.0
    total = 0.0
    for frac_end, rate in segs:
        dt = max(0.0, float(frac_end) - prev)
        total += dt * float(rate)
        prev = float(frac_end)
    if prev < 1.0:
        total += (1.0 - prev) * float(segs[-1][1])
    return total if total > 0 else 1.0


def speed_is_active(speed):
    spec = speed_spec(speed)
    if spec["kind"] in ("ramp", "spline"):
        return True
    return abs(spec["rate"] - 1.0) >= 0.02


def speed_source_seconds(speed, slot_seconds):
    """Exact source seconds consumed by playing slot_seconds under this speed spec."""
    spec = speed_spec(speed)
    if _is_spline_spec(spec):
        return velocity.source_seconds(spec, slot_seconds=slot_seconds)
    return max(0.0, float(slot_seconds) * speed_average_rate(spec))


def scale_speed_preset(preset_name, target_rate):
    """Shape a speed preset so its exact integral average rate equals target_rate.

    Preserves the preset's eased velocity curve shape (e.g. ramp_out or ramp_inout) while
    ensuring an elastically beat-snapped shot consumes the exact planned source duration.
    """
    target = max(0.55, min(3.0, float(target_rate)))
    if abs(target - 1.0) < 0.02 and preset_name == "normal":
        return speed_spec("normal")
    base_spec = speed_spec(preset_name)
    if base_spec["kind"] != "ramp" or len(base_spec["segments"]) <= 1:
        return speed_spec(target)
    base_avg = speed_average_rate(base_spec)
    if base_avg <= 1e-5:
        return speed_spec(target)
    scale = target / base_avg
    scaled = [(f, max(0.50, min(3.20, r * scale))) for f, r in base_spec["segments"]]
    # Re-verify exact average after clamping; fall back to clean constant speed if clamping distorted it.
    actual_avg = speed_average_rate({"segments": scaled})
    if abs(actual_avg - target) > 0.015:
        return speed_spec(target)
    # Fine-tune proportional adjustment so integral matches target to 4 decimal places.
    if actual_avg > 1e-5 and abs(actual_avg - target) > 1e-4:
        adj = target / actual_avg
        scaled = [(f, round(r * adj, 4)) for f, r in scaled]
    else:
        scaled = [(f, round(r, 4)) for f, r in scaled]
    return {
        "preset": f"{base_spec['preset']}_sync",
        "kind": "ramp",
        "rate": round(speed_average_rate({"segments": scaled}), 4),
        "segments": tuple(scaled),
        "easing": base_spec["easing"],
    }


def speed_keyframes(speed, slot_frames, source_in, clip_fps, timeline_fps=24):
    """Return ((tl_frame, src_frame), ...) breakpoints for Resolve FCP7 XML timeremap."""
    spec = speed_spec(speed)
    if not speed_is_active(spec):
        return ()
    if _is_spline_spec(spec):
        return velocity.resolve_keyframes(spec, slot_frames, source_in, clip_fps, timeline_fps=timeline_fps)
    slot_frames = max(1, int(round(slot_frames)))
    fps_ratio = float(clip_fps or timeline_fps) / float(timeline_fps)
    points = [(0, round(float(source_in), 3))]
    prev_f = 0.0
    src_cur = float(source_in)
    for frac_end, rate in spec["segments"]:
        frac_end = min(1.0, max(prev_f, float(frac_end)))
        dt_frames = (frac_end - prev_f) * slot_frames
        src_cur += dt_frames * float(rate) * fps_ratio
        tl_frame = round(frac_end * slot_frames)
        if tl_frame > points[-1][0]:
            points.append((tl_frame, round(src_cur, 3)))
        prev_f = frac_end
    if points[-1][0] < slot_frames:
        src_cur += (slot_frames - points[-1][0]) * float(spec["segments"][-1][1]) * fps_ratio
        points.append((slot_frames, round(src_cur, 3)))
    return tuple(points)


def speed_setpts_filter(speed, slot_seconds, lead_seconds=0.0):
    """Single-pass monotonic FFmpeg setpts expression for constant scaling or eased ramps."""
    spec = speed_spec(speed)
    if not speed_is_active(spec):
        return ""
    if _is_spline_spec(spec):
        return velocity.compile_setpts(spec, slot_seconds=slot_seconds, lead_seconds=lead_seconds)
    slot_seconds = max(0.05, float(slot_seconds))
    lead_seconds = max(0.0, float(lead_seconds))
    segs = spec["segments"]
    if len(segs) == 1 and lead_seconds <= 1e-4:
        rate = float(segs[0][1])
        return f"setpts=(PTS-STARTPTS)/{rate:.5f}"

    # Build continuous piecewise (src_start, src_end, tl_start, rate) pieces.
    pieces = []
    s_cur = 0.0
    t_cur = 0.0
    if lead_seconds > 1e-4:
        pieces.append((0.0, lead_seconds, 0.0, 1.0))
        s_cur = lead_seconds
        t_cur = lead_seconds
    prev_f = 0.0
    for frac_end, rate in segs:
        dt = max(0.0, (float(frac_end) - prev_f) * slot_seconds)
        if dt <= 1e-5:
            continue
        ds = dt * float(rate)
        pieces.append((s_cur, s_cur + ds, t_cur, float(rate)))
        s_cur += ds
        t_cur += dt
        prev_f = float(frac_end)
    if not pieces:
        return ""

    # Nest right-to-left: if(lt(X, s_end), t_start + (X - s_start)/rate, next_branch)
    # where X = (PTS-STARTPTS)*TB (zero-based source seconds).
    x = "(PTS-STARTPTS)*TB"
    last_s_end = pieces[-1][1]
    last_t_end = t_cur
    # Tail handle frames past slot end continue at 1.0x so centered xfade tails stay crisp.
    expr = f"{last_t_end:.5f}+({x}-{last_s_end:.5f})"
    for s_start, s_end, t_start, rate in reversed(pieces):
        branch = f"{t_start:.5f}+({x}-{s_start:.5f})/{rate:.5f}"
        expr = f"if(lt({x},{s_end:.5f}),{branch},{expr})"
    return f"setpts='({expr})/TB'"


def base():
    return "scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,setsar=1,fps=24"


def blur(axis, first, last, sigma):
    vertical = 0 if axis == "x" else sigma
    horizontal = sigma if axis == "x" else 0.01
    return f"gblur=sigma={horizontal}:sigmaV={vertical}:enable='between(n,{first},{last})'"


def warm(first, last):
    return (f"colorbalance=rh=0.45:gh=0.10:bh=-0.22:rm=0.18:gm=0.02:bm=-0.08:"
            f"enable='between(n,{first},{last})'")


def bright_wash(first, last):
    return f"eq=brightness=0.18:contrast=1.15:enable='between(n,{first},{last})'"


def glitch_shift(first, last):
    return f"rgbashift=rh=-10:bh=10:rv=3:bv=-3:enable='between(n,{first},{last})'"


def _edge_filter(edge, first, last):
    if edge == "warm":
        return warm(first, last)
    if edge == "bright":
        return bright_wash(first, last)
    if edge == "glitch":
        return glitch_shift(first, last)
    return ""


def _focus_zoompan(effect, focus_xy):
    if effect not in ("slow_push", "slow_pull") or not focus_xy:
        return EFFECTS.get(effect, "")
    try:
        fx_raw, fy_raw = focus_xy
        fx = max(0.25, min(0.75, float(fx_raw)))
        fy = max(0.25, min(0.75, float(fy_raw)))
    except (TypeError, ValueError):
        return EFFECTS.get(effect, "")
    if abs(fx - 0.5) < 1e-3 and abs(fy - 0.5) < 1e-3:
        return EFFECTS.get(effect, "")
    if effect == "slow_push":
        z_expr = "1+0.07*(1-pow(1-min(1,on/72),2))"
    else:
        z_expr = "1.07-0.07*(1-pow(1-min(1,on/72),2))"
    return (
        f"zoompan=z='{z_expr}':"
        f"x='clip(iw*{fx:.4f}-iw/zoom/2,0,iw-iw/zoom)':"
        f"y='clip(ih*{fy:.4f}-ih/zoom/2,0,ih-ih/zoom)':d=1:s=1920x1080:fps=24"
    )


def _merge_frame_ranges(ranges, cap=4):
    if not ranges:
        return []
    ordered = sorted((int(a), int(b)) for a, b in ranges if int(b) >= int(a))
    if not ordered:
        return []
    merged = [ordered[0]]
    for a, b in ordered[1:]:
        pa, pb = merged[-1]
        if a <= pb + 1:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged[:cap]


def shot_filter(effect, frames, blur_in=None, blur_out=None, tint_in=False, tint_out=False, blur_sigma=28,
                correct=None, look=None, speed=None, slot_seconds=None, lead_seconds=0.0,
                edge_in=None, edge_out=None, normalize=None, slowmo_blend=True, motion_blur=True,
                focus_xy=None, skip_setpts=False, slot_frames=None, preroll_frames=0):
    parts = []
    spd_spec = speed_spec(speed) if speed and speed_is_active(speed) else None
    need_slowmo_blend = False
    if spd_spec is not None:
        slot_s = float(slot_seconds) if slot_seconds else max(0.1, frames / 24.0)
        if not skip_setpts:
            pts = speed_setpts_filter(spd_spec, slot_s, lead_seconds=lead_seconds)
            if pts:
                parts.append(pts)
        if slowmo_blend:
            if _is_spline_spec(spd_spec):
                need_slowmo_blend = velocity.has_slowmo(spd_spec)
            elif spd_spec["kind"] == "constant" and spd_spec["rate"] < 0.82:
                need_slowmo_blend = True
        if need_slowmo_blend:
            parts.append("minterpolate=fps=24:mi_mode=blend")
    if need_slowmo_blend:
        parts.append("scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,setsar=1")
    else:
        parts.append(base())
    if normalize:
        parts.append(normalize)
    if motion_blur and spd_spec is not None and _is_spline_spec(spd_spec):
        span = int(slot_frames) if slot_frames else (int(frames) if frames else 0)
        if span > 0:
            lead = max(0, int(preroll_frames or 0))
            fast_ranges = _merge_frame_ranges(
                [(a + lead, b + lead) for a, b in velocity.fast_frame_ranges(spd_spec, span, fps=24)],
                cap=4,
            )
            if fast_ranges:
                enable_expr = "+".join(f"between(n,{a},{b})" for a, b in fast_ranges)
                parts.append(f"tmix=frames=3:weights='1 2 1':enable='{enable_expr}'")
    if correct:
        parts.append(
            "colorbalance=rs={r}:gs={g}:bs={b}:rm={r}:gm={g}:bm={b}".format(
                r=correct.get("r", 0), g=correct.get("g", 0), b=correct.get("b", 0))
        )
    if effect and effect != "none" and effect in EFFECTS:
        parts.append(_focus_zoompan(effect, focus_xy) if focus_xy else EFFECTS[effect])
    if blur_in:
        parts += [blur(blur_in, 0, 2, blur_sigma), blur(blur_in, 3, 5, max(6, blur_sigma // 3))]
    if blur_out:
        parts += [blur(blur_out, max(0, frames - 6), max(0, frames - 4), max(6, blur_sigma // 3)),
                  blur(blur_out, max(0, frames - 3), frames, blur_sigma)]
    in_kind = edge_in or ("warm" if tint_in else None)
    out_kind = edge_out or ("warm" if tint_out else None)
    if in_kind:
        ef = _edge_filter(in_kind, 0, 3)
        if ef:
            parts.append(ef)
    if out_kind:
        ef = _edge_filter(out_kind, max(0, frames - 4), frames)
        if ef:
            parts.append(ef)
    grade = LOOKS.get(look) if look else ""
    if grade:
        parts.append(grade)
    return ",".join(parts)

