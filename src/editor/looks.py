"""Subtle AMV looks and two-clip transition presets. Flow comes from the cut; effects stay rare."""

EFFECTS = {
    "none": "",
    "punch_in": "zoompan=z='min(1.06,1+on*0.0025)':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s=1920x1080:fps=24",
    "punch_out": "zoompan=z='max(1,1.06-on*0.0025)':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s=1920x1080:fps=24",
    "push": "zoompan=z='1.03':x='iw/2-iw/zoom/2+on*0.25':y='ih/2-ih/zoom/2':d=1:s=1920x1080:fps=24",
    "contrast": "eq=contrast=1.08:saturation=1.05",
}

# name: (FFmpeg xfade transition, seconds, directional blur axis or None,
#        Resolve transition written to the XML). Resolve's FCP7 import only maps
# Cross/Additive/Dip to Color dissolves and the basic wipes and irises, so
# blur and swoosh joins fall back to the nearest importable transition.
XFADES = {
    "dissolve": ("fade", 0.33, None, "Cross Dissolve"),
    "blur_dissolve": ("hblur", 0.29, None, "Cross Dissolve"),
    "flash": ("fadewhite", 0.17, None, "Additive Dissolve"),
    "dip_black": ("fadeblack", 0.25, None, "Dip to Color Dissolve"),
    "swoosh_left": ("slideleft", 0.21, "x", "Edge Wipe"),
    "swoosh_right": ("slideright", 0.21, "x", "Edge Wipe"),
    "swoosh_up": ("slideup", 0.21, "y", "Edge Wipe"),
    "swoosh_down": ("slidedown", 0.21, "y", "Edge Wipe"),
    "zoom": ("zoomin", 0.25, None, "Cross Dissolve"),
}
TRANSITIONS = ("cut", "match", *XFADES)
# Per 30 seconds of edit; hard cuts stay the default.
LIMITS = {"dissolve": 2, "blur_dissolve": 2, "flash": 2, "dip_black": 1, "zoom": 1,
          "swoosh_left": 2, "swoosh_right": 2, "swoosh_up": 1, "swoosh_down": 1,
          "punch_in": 3, "punch_out": 2, "push": 4, "contrast": 3}


def base():
    return "scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,setsar=1,fps=24"


def blur(axis, first, last, sigma):
    vertical = 0 if axis == "x" else sigma
    horizontal = sigma if axis == "x" else 0.01
    return f"gblur=sigma={horizontal}:sigmaV={vertical}:enable='between(n,{first},{last})'"


def shot_filter(effect, frames, blur_in=None, blur_out=None):
    parts = [base()]
    if effect and effect != "none":
        parts.append(EFFECTS[effect])
    if blur_in:
        parts += [blur(blur_in, 0, 2, 18), blur(blur_in, 3, 5, 6)]
    if blur_out:
        parts += [blur(blur_out, frames - 6, frames - 4, 6), blur(blur_out, frames - 3, frames, 18)]
    return ",".join(parts)
