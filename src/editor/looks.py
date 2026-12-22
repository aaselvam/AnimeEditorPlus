"""Flow-edit looks and two-clip transitions.

The inspiration cuts are hard joins that continue a shape or a direction, with a
short directional smear, a one-beat white or color flash, or a zoom through the
hit. One grade covers the whole piece. Slides stay available for Resolve, and
they are not the default.
"""

EFFECTS = {
    "none": "",
    "punch_in": "zoompan=z='min(1.10,1+on*0.004)':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s=1920x1080:fps=24",
    "punch_out": "zoompan=z='max(1,1.10-on*0.004)':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s=1920x1080:fps=24",
    "push": "zoompan=z='1.04':x='iw/2-iw/zoom/2+on*0.35':y='ih/2-ih/zoom/2':d=1:s=1920x1080:fps=24",
    "contrast": "eq=contrast=1.12:saturation=1.08",
}

# name: (FFmpeg xfade, seconds, directional blur axis or None, Resolve XML transition, edge treatment)
# Resolve's FCP7 import only maps cross, additive, and dip dissolves plus basic wipes.
XFADES = {
    "dissolve": ("fade", 0.28, None, "Cross Dissolve", None),
    "blur_dissolve": ("hblur", 0.20, None, "Cross Dissolve", None),
    "flash": ("fadewhite", 0.08, None, "Additive Dissolve", None),
    "impact": ("fadewhite", 0.10, None, "Additive Dissolve", None),
    "dip_black": ("fadeblack", 0.22, None, "Dip to Color Dissolve", None),
    "leak": ("fade", 0.16, None, "Additive Dissolve", "warm"),
    "whip_left": ("fade", 0.12, "x", "Cross Dissolve", None),
    "whip_right": ("fade", 0.12, "x", "Cross Dissolve", None),
    "whip_up": ("fade", 0.12, "y", "Cross Dissolve", None),
    "whip_down": ("fade", 0.12, "y", "Cross Dissolve", None),
    "swoosh_left": ("slideleft", 0.21, "x", "Edge Wipe", None),
    "swoosh_right": ("slideright", 0.21, "x", "Edge Wipe", None),
    "swoosh_up": ("slideup", 0.21, "y", "Edge Wipe", None),
    "swoosh_down": ("slidedown", 0.21, "y", "Edge Wipe", None),
    "zoom": ("zoomin", 0.16, None, "Cross Dissolve", None),
}
TRANSITIONS = ("cut", "match", *XFADES)

# Whole-timeline grades. The MP4 bakes these. The matching Fusion effects are the Resolve versions.
LOOKS = {
    "native": "",
    "ember": "colorbalance=rs=0.05:gs=-0.02:bs=-0.07:rm=0.04:bm=-0.04:rh=0.10:gh=0.03:bh=-0.07,eq=contrast=1.12:saturation=1.08:gamma=0.97",
    "ink": "hue=s=0,eq=contrast=1.36:brightness=-0.03:gamma=0.88,vignette=PI/4",
    "heat": "colorbalance=rs=0.12:gs=-0.03:bs=-0.10:rm=0.08:bm=-0.06:rh=0.18:gh=0.04:bh=-0.10,eq=contrast=1.18:saturation=1.24:gamma=0.95",
    "night": "colorbalance=rs=-0.04:bs=0.07:rm=-0.03:bm=0.05:rh=-0.02:bh=0.02,eq=contrast=1.22:saturation=0.74:gamma=0.90:brightness=-0.02,vignette=PI/5",
    "bloom": "eq=contrast=1.06:saturation=1.14:gamma=1.03:brightness=0.02,unsharp=7:7:0.7:7:7:0.0",
}
STYLE_LOOK = {"flow": "ember", "ink": "ink", "leak": "heat", "zoom": "night", "whip": "bloom",
              "mix": "ember"}
STYLES = tuple(STYLE_LOOK)
STYLE_NOTES = {
    "flow": "Hard-cut when a shape continues. When it does not, a directional blur creates the speed, even into a body coming the other way.",
    "ink": "Monochrome impact editing. Land hits on kicks and let the flash be the transition.",
    "leak": "Bright impacts and color should blow into the next shot, like a light leak.",
    "zoom": "Hold faces and close-ups, then punch or zoom through the hit.",
    "whip": "Keep screen direction moving. Cut faster once the action starts and smear the join.",
    "mix": "Use every technique in one cut: hard matches, whips, white flashes, light leaks, and zooms. Spread them out so each one reads.",
}
STYLE_BUDGETS = {
    "flow": {"whip_left": 4, "whip_right": 4, "whip_up": 2, "whip_down": 2,
             "flash": 3, "impact": 2, "dissolve": 4, "zoom": 1, "blur_dissolve": 3},
    "ink": {"flash": 5, "impact": 3, "dip_black": 1},
    "leak": {"leak": 5, "flash": 2, "whip_left": 2, "whip_right": 2, "whip_up": 1, "whip_down": 1},
    "zoom": {"zoom": 4, "flash": 2, "dissolve": 1, "impact": 1},
    "whip": {"whip_left": 5, "whip_right": 5, "whip_up": 3, "whip_down": 3,
             "blur_dissolve": 2, "flash": 2},
    "mix": {"whip_left": 1, "whip_right": 1, "whip_up": 1, "whip_down": 1,
            "flash": 1, "impact": 1, "leak": 1, "zoom": 1, "dissolve": 1},
}
# Per 30 seconds. Hard cuts stay the default when no styled budget applies.
LIMITS = {"dissolve": 2, "blur_dissolve": 2, "flash": 2, "dip_black": 1, "zoom": 1,
          "impact": 1, "leak": 1,
          "whip_left": 2, "whip_right": 2, "whip_up": 1, "whip_down": 1,
          "swoosh_left": 2, "swoosh_right": 2, "swoosh_up": 1, "swoosh_down": 1,
          "punch_in": 3, "punch_out": 2, "push": 4, "contrast": 3}


FUSION = {
    "cut": "Hard Cut",
    "match": "Hard Cut",
    "whip_left": "AEP Whip",
    "whip_right": "AEP Whip",
    "whip_up": "AEP Whip",
    "whip_down": "AEP Whip",
    "flash": "AEP Flash",
    "impact": "AEP Impact",
    "zoom": "AEP Zoom Through",
    "leak": "AEP Light Leak",
    "swoosh_left": "AEP Swoosh",
    "swoosh_right": "AEP Swoosh",
    "swoosh_up": "AEP Swoosh",
    "swoosh_down": "AEP Swoosh",
    "blur_dissolve": "Hard Cut",
    "dissolve": "Cross Dissolve",
    "dip_black": "Dip to Color",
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


def base():
    return "scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,setsar=1,fps=24"


def blur(axis, first, last, sigma):
    vertical = 0 if axis == "x" else sigma
    horizontal = sigma if axis == "x" else 0.01
    return f"gblur=sigma={horizontal}:sigmaV={vertical}:enable='between(n,{first},{last})'"


def warm(first, last):
    return (f"colorbalance=rh=0.45:gh=0.10:bh=-0.22:rm=0.18:gm=0.02:bm=-0.08:"
            f"enable='between(n,{first},{last})'")


def shot_filter(effect, frames, blur_in=None, blur_out=None, tint_in=False, tint_out=False, blur_sigma=28,
                correct=None, look=None):
    parts = [base()]
    if correct:
        parts.append(
            "colorbalance=rs={r}:gs={g}:bs={b}:rm={r}:gm={g}:bm={b}".format(
                r=correct.get("r", 0), g=correct.get("g", 0), b=correct.get("b", 0))
        )
    if effect and effect != "none":
        parts.append(EFFECTS[effect])
    if blur_in:
        parts += [blur(blur_in, 0, 2, blur_sigma), blur(blur_in, 3, 5, max(6, blur_sigma // 3))]
    if blur_out:
        parts += [blur(blur_out, frames - 6, frames - 4, max(6, blur_sigma // 3)),
                  blur(blur_out, frames - 3, frames, blur_sigma)]
    if tint_in:
        parts.append(warm(0, 4))
    if tint_out:
        parts.append(warm(max(0, frames - 5), frames))
    grade = LOOKS.get(look) if look else ""
    if grade:
        parts.append(grade)
    return ",".join(parts)
