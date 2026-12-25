"""Eased Fusion templates for the DaVinci Resolve 18.6 Edit page.

Transitions land in Effects > Fusion Transitions. Grades and clip accents land in Effects.
All transition and clip-accent curves use Fusion AnimCurves (LUTLookup with Easing In/Out)
so animations ease smoothly and scale dynamically to any transition duration.

python -B -S -m src.resolve.presets          writes resolve_presets/
python -B -S -m src.resolve.presets install  also copies them into Resolve's user template folder
python -B -S -m src.resolve.presets package  writes a double-clickable AnimeEditorPlus.drfx bundle
"""
import os
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "resolve_presets"
DEFAULT = Path(os.environ.get("APPDATA", "")) / "Blackmagic Design" / "DaVinci Resolve" / "Support" / \
    "Fusion" / "Templates"


def templates():
    """Resolve's Fusion template root, overridable with resolve_templates= in .env."""
    env = ROOT / ".env"
    if env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("resolve_templates="):
                return Path(line.split("=", 1)[1].strip().strip("\"'"))
    return DEFAULT


# name: (outgoing end point, incoming start point, blur angle). Points are Fusion's 0..1 frame space.
SWOOSHES = {
    "Left": ((-0.5, 0.5), (1.5, 0.5), 0),
    "Right": ((1.5, 0.5), (-0.5, 0.5), 0),
    "Up": ((0.5, 1.5), (0.5, -0.5), 90),
    "Down": ((0.5, -0.5), (0.5, 1.5), 90),
}
SLIDES = {
    "Left": ((-0.5, 0.5), (1.5, 0.5), 0),
    "Right": ((1.5, 0.5), (-0.5, 0.5), 0),
    "Up": ((0.5, 1.5), (0.5, -0.5), 90),
    "Down": ((0.5, -0.5), (0.5, 1.5), 90),
}
# A whip smears in place. The nudge is a fraction of the frame, not a full slide.
WHIPS = {
    "Left": ((0.38, 0.5), (0.62, 0.5), 0),
    "Right": ((0.62, 0.5), (0.38, 0.5), 0),
    "Up": ((0.5, 0.64), (0.5, 0.36), 90),
    "Down": ((0.5, 0.36), (0.5, 0.64), 90),
}
SPINS = {
    "CW": (-32.0, 32.0),
    "CCW": (32.0, -32.0),
}
GRADES = {
    "Ember": (0.12, 1.08, 1.02, 0.96, 0.0, 1.08, 1.0, 0.90),
    "Ink": (0.34, 0.0, 1.08, 0.88, -0.03, 0.96, 0.98, 1.05),
    "Heat": (0.16, 1.25, 1.04, 0.94, 0.0, 1.18, 0.96, 0.82),
    "Night": (0.22, 0.70, 0.98, 0.90, -0.02, 0.90, 0.96, 1.10),
    "Bloom": (0.06, 1.12, 1.08, 1.04, 0.015, 1.04, 1.02, 0.98),
}


def num(value):
    return f"{float(value):.4f}".rstrip("0").rstrip(".") or "0"


def eased_lut(name, scale, offset, ease_in="Expo", ease_out="Expo", source="Duration"):
    """Fusion AnimCurves (LUTLookup) with mathematical EaseIn/EaseOut curve."""
    return (
        f'\t\t\t\t{name} = LUTLookup {{ Inputs = {{ '
        f'Source = Input {{ Value = FuID {{ "{source}" }}, }}, '
        f'Curve = Input {{ Value = FuID {{ "Easing" }}, }}, '
        f'EaseIn = Input {{ Value = FuID {{ "{ease_in}" }}, }}, '
        f'EaseOut = Input {{ Value = FuID {{ "{ease_out}" }}, }}, '
        f'Scale = Input {{ Value = {num(scale)}, }}, '
        f'Offset = Input {{ Value = {num(offset)}, }}, }}, }},'
    )


def path(name, start, end, ease_in="Expo", ease_out="Expo"):
    """XYPath whose X/Y animate 0..1 over the transition with smooth easing."""
    lines = [f'\t\t\t\t{name} = XYPath {{ ShowKeyPoints = false, DrawMode = "ModifyOnly", Inputs = {{']
    for axis, a, b in (("X", start[0], end[0]), ("Y", start[1], end[1])):
        if a == b:
            lines.append(f"\t\t\t\t\t{axis} = Input {{ Value = {num(a)}, }},")
        else:
            lines.append(f'\t\t\t\t\t{axis} = Input {{ SourceOp = "{name}{axis}", Source = "Value", }},')
    lines.append("\t\t\t\t}, },")
    for axis, a, b in (("X", start[0], end[0]), ("Y", start[1], end[1])):
        if a != b:
            lines.append(eased_lut(f"{name}{axis}", b - a, a, ease_in, ease_out))
    return "\n".join(lines)


def macro(name, output, receiver, tools, second=None, extra_inputs=None):
    inputs = [f'\t\t\t\tMainInput1 = InstanceInput {{ SourceOp = "{receiver}", Source = "Input", }},']
    if second:
        inputs.append(f'\t\t\t\tMainInput2 = InstanceInput {{ SourceOp = "{second}", Source = "Input", }},')
    for extra in extra_inputs or ():
        inputs.append(extra)
    block = "\n".join(inputs)
    return f"""{{
	Tools = ordered() {{
		{name} = GroupOperator {{
			Inputs = ordered() {{
{block}
			}},
			Outputs = {{ MainOutput1 = InstanceOutput {{ SourceOp = "{output}", Source = "Output", }} }},
			ViewInfo = GroupInfo {{ Pos = {{ 0, 0 }} }},
			Tools = ordered() {{
{tools}
			}},
		}}
	}},
	ActiveTool = "{name}"
}}
"""


def progress(ease_in="Sine", ease_out="Sine"):
    return eased_lut("Progress", 1, 0, ease_in, ease_out)


def mover(name, start, end, size=1.0, angle=None, ease_in="Expo", ease_out="Expo", edges="Mirror", pivot=None):
    size_line = f"Size = Input {{ Value = {num(size)}, }}," if isinstance(size, (int, float)) else \
        f'Size = Input {{ SourceOp = "{size}", Source = "Value", }},'
    angle_line = ""
    if angle is not None:
        angle_line = f' Angle = Input {{ SourceOp = "{angle}", Source = "Value", }},' if isinstance(angle, str) else \
            f" Angle = Input {{ Value = {num(angle)}, }},"
    pivot_line = f" Pivot = Input {{ Value = {{ {num(pivot[0])}, {num(pivot[1])} }}, }}," if pivot else ""
    edge_line = f' Edges = Input {{ Value = 3, }},' if edges == "Mirror" else ""
    return (
        f'\t\t\t\t{name} = Transform {{ Inputs = {{ Center = Input {{ SourceOp = "{name}Path", Source = "Value", }}, '
        f'{size_line}{angle_line}{pivot_line}{edge_line} }}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},\n'
        + path(f"{name}Path", start, end, ease_in, ease_out)
    )


def dir_blur(name, source, angle, amount):
    return f"""\t\t\t\t{name} = DirectionalBlur {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "{source}", Source = "Output", }},
\t\t\t\t\tAngle = Input {{ Value = {angle}, }},
\t\t\t\t\tLength = Input {{ Value = 0, Expression = "{amount}*sin(pi*Progress.Value)", }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 110, 0 }} }}, }},"""


def dissolve(name, background, foreground):
    return f"""\t\t\t\t{name} = Dissolve {{ Inputs = {{
\t\t\t\t\tBackground = Input {{ SourceOp = "{background}", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "{foreground}", Source = "Output", }},
\t\t\t\t\tMix = Input {{ SourceOp = "Progress", Source = "Value", }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 220, 20 }} }}, }},"""


def solid(name, red, green, blue):
    return f"""\t\t\t\t{name} = Background {{ Inputs = {{
\t\t\t\t\tUseFrameFormatSettings = Input {{ Value = 1, }},
\t\t\t\t\tTopLeftRed = Input {{ Value = {red}, }},
\t\t\t\t\tTopLeftGreen = Input {{ Value = {green}, }},
\t\t\t\t\tTopLeftBlue = Input {{ Value = {blue}, }},
\t\t\t\t\tTopLeftAlpha = Input {{ Value = 1, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 220, 80 }} }}, }},"""


def overlay(name, background, foreground, mode, amount):
    mode_line = "" if mode == "Normal" else f'\t\t\t\t\tApplyMode = Input {{ Value = FuID {{ "{mode}" }}, }},\n'
    return f"""\t\t\t\t{name} = Merge {{ Inputs = {{
\t\t\t\t\tBackground = Input {{ SourceOp = "{background}", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "{foreground}", Source = "Output", }},
{mode_line}\t\t\t\t\tBlend = Input {{ Value = 0, Expression = "{amount}*sin(pi*Progress.Value)", }},
\t\t\t\t\tPerformDepthMerge = Input {{ Value = 0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 330, 20 }} }}, }},"""


def smooth_dissolve(name="AEP_SmoothDissolve", ease="Sine"):
    tools = "\n".join([
        progress(ease, ease),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), 1.0, ease_in=ease, ease_out=ease),
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), 1.0, ease_in=ease, ease_out=ease),
        dissolve("Mix", "Outgoing", "Incoming"),
    ])
    return macro(name, "Mix", "Outgoing", tools, "Incoming")


def blur_dissolve():
    tools = "\n".join([
        progress("Sine", "Sine"),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), 1.04, ease_in="Sine", ease_out="Sine"),
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), 1.04, ease_in="Sine", ease_out="Sine"),
        dir_blur("OutgoingBlur", "Outgoing", 0, 0.14),
        dir_blur("IncomingBlur", "Incoming", 0, 0.14),
        dissolve("Mix", "OutgoingBlur", "IncomingBlur"),
    ])
    return macro("AEP_BlurDissolve", "Mix", "Outgoing", tools, "Incoming")


def swoosh(direction):
    out_end, in_start, angle = SWOOSHES[direction]
    tool = f"AEP_Swoosh{direction}"
    axis = "X" if angle == 0 else "Y"
    progress_expr = f"abs(OutgoingMove.Center.{axis}-0.5)"
    return f"""{{
	Tools = ordered() {{
		{tool} = GroupOperator {{
			Inputs = ordered() {{
				MainInput1 = InstanceInput {{ SourceOp = "OutgoingMove", Source = "Input", }},
				MainInput2 = InstanceInput {{ SourceOp = "IncomingMove", Source = "Input", }},
			}},
			Outputs = {{ MainOutput1 = InstanceOutput {{ SourceOp = "SwooshBlur", Source = "Output", }} }},
			ViewInfo = GroupInfo {{ Pos = {{ 0, 0 }} }},
			Tools = ordered() {{
				OutgoingMove = Transform {{ Inputs = {{ Center = Input {{ SourceOp = "OutgoingPath", Source = "Value", }}, }}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},
{path("OutgoingPath", (0.5, 0.5), out_end, "Cubic", "Cubic")}
				IncomingMove = Transform {{ Inputs = {{ Center = Input {{ SourceOp = "IncomingPath", Source = "Value", }}, }}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 50 }} }}, }},
{path("IncomingPath", in_start, (0.5, 0.5), "Cubic", "Cubic")}
				SwooshMerge = Merge {{ Inputs = {{
					Background = Input {{ SourceOp = "OutgoingMove", Source = "Output", }},
					Foreground = Input {{ SourceOp = "IncomingMove", Source = "Output", }},
					PerformDepthMerge = Input {{ Value = 0, }},
				}}, ViewInfo = OperatorInfo {{ Pos = {{ 110, 25 }} }}, }},
				SwooshBlur = DirectionalBlur {{ Inputs = {{
					Input = Input {{ SourceOp = "SwooshMerge", Source = "Output", }},
					Angle = Input {{ Value = {angle}, }},
					Length = Input {{ Value = 0, Expression = "0.14*sin(pi*{progress_expr})", }},
				}}, ViewInfo = OperatorInfo {{ Pos = {{ 220, 25 }} }}, }},
			}},
		}}
	}},
	ActiveTool = "{tool}"
}}
"""


def slide(direction):
    """Snappy Cubic ease-in-out slide push with mirrored edges and peak directional blur."""
    out_end, in_start, angle = SLIDES[direction]
    tool = f"AEP_Slide{direction}"
    tools = "\n".join([
        progress("Cubic", "Cubic"),
        mover("Outgoing", (0.5, 0.5), out_end, 1.0, ease_in="Cubic", ease_out="Cubic"),
        mover("Incoming", in_start, (0.5, 0.5), 1.0, ease_in="Cubic", ease_out="Cubic"),
        f"""\t\t\t\tSlideMerge = Merge {{ Inputs = {{
\t\t\t\t\tBackground = Input {{ SourceOp = "Outgoing", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "Incoming", Source = "Output", }},
\t\t\t\t\tPerformDepthMerge = Input {{ Value = 0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 110, 20 }} }}, }},""",
        dir_blur("SlideBlur", "SlideMerge", angle, 0.18),
    ])
    return macro(tool, "SlideBlur", "Outgoing", tools, "Incoming")


def whip(direction):
    out_end, in_start, angle = WHIPS[direction]
    tool = f"AEP_Whip{direction}"
    tools = "\n".join([
        progress("Expo", "Expo"),
        mover("Outgoing", (0.5, 0.5), out_end, 1.10, ease_in="Expo", ease_out="Expo"),
        mover("Incoming", in_start, (0.5, 0.5), 1.10, ease_in="Expo", ease_out="Expo"),
        dir_blur("OutgoingBlur", "Outgoing", angle, 0.26),
        dir_blur("IncomingBlur", "Incoming", angle, 0.26),
        dissolve("Mix", "OutgoingBlur", "IncomingBlur"),
    ])
    return macro(tool, "Mix", "Outgoing", tools, "Incoming")


def whip_zoom(direction="In"):
    """Expo ease-in-out whip zoom with anchor Pivot controls (In punches toward anchor; Out pulls back)."""
    if direction == "In":
        out_scale, out_off = 0.55, 1.0
        in_scale, in_off = -0.35, 1.35
    else:
        out_scale, out_off = -0.30, 1.0
        in_scale, in_off = -0.25, 1.25
    tool = f"AEP_WhipZoom{direction}"
    tools = "\n".join([
        progress("Expo", "Expo"),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), "OutSize", ease_in="Expo", ease_out="Expo", pivot=(0.5, 0.5)),
        eased_lut("OutSize", out_scale, out_off, "Expo", "Expo"),
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), "InSize", ease_in="Expo", ease_out="Expo", pivot=(0.5, 0.5)),
        eased_lut("InSize", in_scale, in_off, "Expo", "Expo"),
        dir_blur("OutgoingBlur", "Outgoing", 0, 0.16),
        dir_blur("IncomingBlur", "Incoming", 0, 0.16),
        dissolve("Mix", "OutgoingBlur", "IncomingBlur"),
    ])
    extras = (
        '\t\t\t\tAnchorPivot = InstanceInput { SourceOp = "Outgoing", Source = "Pivot", Name = "Anchor Pivot", DefaultX = 0.5, DefaultY = 0.5, },',
        '\t\t\t\tIncomingPivot = InstanceInput { SourceOp = "Incoming", Source = "Pivot", Name = "Incoming Pivot", DefaultX = 0.5, DefaultY = 0.5, },',
    )
    return macro(tool, "Mix", "Outgoing", tools, "Incoming", extra_inputs=extras)


def glow_match(name="AEP_GlowMatch"):
    """Anchor-targeted exponential screen-blended localized highlight bloom transition."""
    tools = "\n".join([
        progress("Expo", "Expo"),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), "OutSize", ease_in="Expo", ease_out="Expo", pivot=(0.5, 0.5)),
        eased_lut("OutSize", 0.08, 1.0, "Expo", "Expo"),
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), "InSize", ease_in="Expo", ease_out="Expo", pivot=(0.5, 0.5)),
        eased_lut("InSize", -0.08, 1.08, "Expo", "Expo"),
        dissolve("Mix", "Outgoing", "Incoming"),
        f"""\t\t\t\tGlowRegion = EllipseMask {{ Inputs = {{
\t\t\t\t\tFilter = Input {{ Value = FuID {{ "Fast Gaussian" }}, }},
\t\t\t\t\tSoftEdge = Input {{ Value = 0.18, }},
\t\t\t\t\tWidth = Input {{ Value = 0.45, }},
\t\t\t\t\tHeight = Input {{ Value = 0.45, }},
\t\t\t\t\tCenter = Input {{ Value = {{ 0.5, 0.5 }}, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 220, 90 }} }}, }},""",
        f"""\t\t\t\tGlowBloom = SoftGlow {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "Mix", Source = "Output", }},
\t\t\t\t\tEffectMask = Input {{ SourceOp = "GlowRegion", Source = "Mask", }},
\t\t\t\t\tThreshold = Input {{ Value = 0.36, }},
\t\t\t\t\tGain = Input {{ Value = 0, Expression = "2.4*(sin(pi*Progress.Value)*sin(pi*Progress.Value))", }},
\t\t\t\t\tXGlowSize = Input {{ Value = 34, }},
\t\t\t\t\tRedScale = Input {{ Value = 1.16, }},
\t\t\t\t\tGreenScale = Input {{ Value = 1.04, }},
\t\t\t\t\tBlueScale = Input {{ Value = 0.90, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 330, 20 }} }}, }},""",
        f"""\t\t\t\tGlowMerge = Merge {{ Inputs = {{
\t\t\t\t\tBackground = Input {{ SourceOp = "Mix", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "GlowBloom", Source = "Output", }},
\t\t\t\t\tApplyMode = Input {{ Value = FuID {{ "Screen" }}, }},
\t\t\t\t\tBlend = Input {{ Value = 0, Expression = "0.95*(sin(pi*Progress.Value)*sin(pi*Progress.Value))", }},
\t\t\t\t\tPerformDepthMerge = Input {{ Value = 0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 440, 20 }} }}, }},""",
    ])
    extras = (
        '\t\t\t\tAnchorCenter = InstanceInput { SourceOp = "GlowRegion", Source = "Center", Name = "Anchor Center", DefaultX = 0.5, DefaultY = 0.5, },',
    )
    return macro(name, "GlowMerge", "Outgoing", tools, "Incoming", extra_inputs=extras)


def spin(direction="CW"):
    """Expo ease-in-out rotational whip transition with mirrored edge protection."""
    out_end_ang, in_start_ang = SPINS[direction]
    tool = f"AEP_Spin{direction}"
    tools = "\n".join([
        progress("Expo", "Expo"),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), 1.18, angle="OutAngle", ease_in="Expo", ease_out="Expo"),
        eased_lut("OutAngle", out_end_ang, 0.0, "Expo", "Expo"),
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), 1.18, angle="InAngle", ease_in="Expo", ease_out="Expo"),
        eased_lut("InAngle", -in_start_ang, in_start_ang, "Expo", "Expo"),
        dir_blur("OutgoingBlur", "Outgoing", 45, 0.18),
        dir_blur("IncomingBlur", "Incoming", 45, 0.18),
        dissolve("Mix", "OutgoingBlur", "IncomingBlur"),
    ])
    return macro(tool, "Mix", "Outgoing", tools, "Incoming")


def flash():
    tools = "\n".join([
        progress("Expo", "Expo"),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), 1.0, ease_in="Expo", ease_out="Expo"),
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), 1.0, ease_in="Expo", ease_out="Expo"),
        dissolve("Mix", "Outgoing", "Incoming"),
        solid("White", 1, 1, 1),
        overlay("Flash", "Mix", "White", "Normal", 1),
    ])
    return macro("AEP_Flash", "Flash", "Outgoing", tools, "Incoming")


def exposure_flash():
    tools = "\n".join([
        progress("Expo", "Cubic"),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), 1.04, ease_in="Expo", ease_out="Cubic"),
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), 1.04, ease_in="Expo", ease_out="Cubic"),
        dissolve("Mix", "Outgoing", "Incoming"),
        f"""\t\t\t\tExposure = BrightnessContrast {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "Mix", Source = "Output", }},
\t\t\t\t\tGain = Input {{ Value = 1, Expression = "1+2.2*sin(pi*Progress.Value)", }},
\t\t\t\t\tGamma = Input {{ Value = 1, Expression = "1+0.45*sin(pi*Progress.Value)", }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 330, 20 }} }}, }},""",
    ])
    return macro("AEP_ExposureFlash", "Exposure", "Outgoing", tools, "Incoming")


def dip_color(name, r, g, b):
    tools = "\n".join([
        progress("Quad", "Quad"),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), 1.0, ease_in="Quad", ease_out="Quad"),
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), 1.0, ease_in="Quad", ease_out="Quad"),
        dissolve("Mix", "Outgoing", "Incoming"),
        solid("DipMatte", r, g, b),
        overlay("Dip", "Mix", "DipMatte", "Normal", 1.0),
    ])
    return macro(name, "Dip", "Outgoing", tools, "Incoming")


def glitch(name="AEP_Glitch", rgb_shift=0.018, jitter=0.025):
    """Fast RGB chromatic split & horizontal jitter glitch transition."""
    tools = "\n".join([
        progress("Expo", "Expo"),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), 1.06, ease_in="Expo", ease_out="Expo"),
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), 1.06, ease_in="Expo", ease_out="Expo"),
        dissolve("Mix", "Outgoing", "Incoming"),
        f"""\t\t\t\tGlitchJitter = Transform {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "Mix", Source = "Output", }},
\t\t\t\t\tCenter = Input {{ Value = {{ 0.5, 0.5 }}, Expression = "Point(0.5 + {jitter}*sin(pi*Progress.Value)*sin(time*19), 0.5 + {jitter*0.4:.4f}*sin(pi*Progress.Value)*cos(time*13))", }},
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 260, 20 }} }}, }},""",
        f"""\t\t\t\tRedShift = Transform {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "GlitchJitter", Source = "Output", }},
\t\t\t\t\tCenter = Input {{ Value = {{ 0.5, 0.5 }}, Expression = "Point(0.5 - {rgb_shift}*sin(pi*Progress.Value), 0.5)", }},
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 340, -10 }} }}, }},""",
        f"""\t\t\t\tBlueShift = Transform {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "GlitchJitter", Source = "Output", }},
\t\t\t\t\tCenter = Input {{ Value = {{ 0.5, 0.5 }}, Expression = "Point(0.5 + {rgb_shift}*sin(pi*Progress.Value), 0.5)", }},
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 340, 50 }} }}, }},""",
        f"""\t\t\t\tSplitRG = ChannelBoolean {{ Inputs = {{
\t\t\t\t\tBackground = Input {{ SourceOp = "GlitchJitter", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "RedShift", Source = "Output", }},
\t\t\t\t\tToRed = Input {{ Value = 5, }},
\t\t\t\t\tToGreen = Input {{ Value = 1, }},
\t\t\t\t\tToBlue = Input {{ Value = 2, }},
\t\t\t\t\tToAlpha = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 430, 10 }} }}, }},""",
        f"""\t\t\t\tSplitRGB = ChannelBoolean {{ Inputs = {{
\t\t\t\t\tBackground = Input {{ SourceOp = "SplitRG", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "BlueShift", Source = "Output", }},
\t\t\t\t\tToRed = Input {{ Value = 0, }},
\t\t\t\t\tToGreen = Input {{ Value = 1, }},
\t\t\t\t\tToBlue = Input {{ Value = 7, }},
\t\t\t\t\tToAlpha = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 520, 20 }} }}, }},""",
    ])
    return macro(name, "SplitRGB", "Outgoing", tools, "Incoming")


def light_leak():
    tools = "\n".join([
        progress("Sine", "Sine"),
        mover("Outgoing", (0.5, 0.5), (0.52, 0.5), 1.04, ease_in="Sine", ease_out="Sine"),
        mover("Incoming", (0.48, 0.5), (0.5, 0.5), 1.04, ease_in="Sine", ease_out="Sine"),
        dissolve("Mix", "Outgoing", "Incoming"),
        solid("Leak", 1, 0.42, 0.12),
        overlay("LeakMerge", "Mix", "Leak", "Screen", 0.9),
    ])
    return macro("AEP_LightLeak", "LeakMerge", "Outgoing", tools, "Incoming")


def zoom_through():
    tools = "\n".join([
        progress("Expo", "Expo"),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), "OutSize", ease_in="Expo", ease_out="Expo"),
        eased_lut("OutSize", 0.45, 1.0, "Expo", "Expo"),
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), "InSize", ease_in="Expo", ease_out="Expo"),
        eased_lut("InSize", -0.5, 1.5, "Expo", "Expo"),
        dir_blur("OutgoingBlur", "Outgoing", 0, 0.14),
        dir_blur("IncomingBlur", "Incoming", 0, 0.14),
        dissolve("Mix", "OutgoingBlur", "IncomingBlur"),
    ])
    return macro("AEP_ZoomThrough", "Mix", "Outgoing", tools, "Incoming")


def impact():
    tools = "\n".join([
        progress("Expo", "Expo"),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), "OutSize", ease_in="Expo", ease_out="Expo"),
        eased_lut("OutSize", 0.28, 1.0, "Expo", "Expo"),
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), "InSize", ease_in="Expo", ease_out="Expo"),
        eased_lut("InSize", -0.22, 1.22, "Expo", "Expo"),
        dissolve("Mix", "Outgoing", "Incoming"),
        solid("White", 1, 1, 1),
        overlay("Hit", "Mix", "White", "Screen", 0.85),
    ])
    return macro("AEP_Impact", "Hit", "Outgoing", tools, "Incoming")


def grade(name, contrast, saturation, gain, gamma, lift, red, green, blue):
    tool = f"AEP_{name}"
    tools = f"""\t\t\t\tGrade = BrightnessContrast {{ Inputs = {{
\t\t\t\t\tContrast = Input {{ Value = {contrast}, }},
\t\t\t\t\tSaturation = Input {{ Value = {saturation}, }},
\t\t\t\t\tGain = Input {{ Value = {gain}, }},
\t\t\t\t\tGamma = Input {{ Value = {gamma}, }},
\t\t\t\t\tLift = Input {{ Value = {lift}, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},
\t\t\t\tTint = ColorGain {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "Grade", Source = "Output", }},
\t\t\t\t\tGainRed = Input {{ Value = {red}, }},
\t\t\t\t\tGainGreen = Input {{ Value = {green}, }},
\t\t\t\t\tGainBlue = Input {{ Value = {blue}, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 120, 0 }} }}, }},"""
    return macro(tool, "Tint", "Grade", tools)


def zoom_settle_effect():
    """Quick 6-frame cubic ease-out clip entry zoom settle (1.22 -> 1.00)."""
    tools = "\n".join([
        eased_lut("SettleCurve", -0.22, 1.22, "Cubic", "Cubic", source="Duration"),
        f"""\t\t\t\tSettle = Transform {{ Inputs = {{
\t\t\t\t\tSize = Input {{ Value = 1, Expression = "1 + 0.22 * math.max(0, 1 - time / 6)^3", }},
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},""",
    ])
    return macro("AEP_ZoomSettle", "Settle", "Settle", tools)


def impact_shake_effect():
    """Damped 6-frame impact micro-shake on clip entry with mirrored edge protection."""
    tools = f"""\t\t\t\tShake = Transform {{ Inputs = {{
\t\t\t\t\tSize = Input {{ Value = 1.08, Expression = "1.08 - 0.06 * (1 - math.max(0, 1 - time / 6)^3)", }},
\t\t\t\t\tCenter = Input {{ Value = {{ 0.5, 0.5 }}, Expression = "Point(0.5 + 0.022*math.sin(time*2.3)*math.max(0, 1 - time / 6)^2, 0.5 + 0.018*math.cos(time*2.7)*math.max(0, 1 - time / 6)^2)", }},
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},"""
    return macro("AEP_ImpactShake", "Shake", "Shake", tools)


def exposure_pop_effect():
    """Quick 4-frame eased brightness/contrast pop on clip entry."""
    tools = f"""\t\t\t\tPop = BrightnessContrast {{ Inputs = {{
\t\t\t\t\tGain = Input {{ Value = 1, Expression = "1 + 0.55 * math.max(0, 1 - time / 4)^2", }},
\t\t\t\t\tContrast = Input {{ Value = 0, Expression = "0.18 * math.max(0, 1 - time / 4)^2", }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},"""
    return macro("AEP_ExposurePop", "Pop", "Pop", tools)


# --- Phase 4: Physics-based transitions & organic camera rig ---

def camera_shake(name, ax=0.027, ay=0.030, angle=3.2, zoom=0.08, lam=0.45, blur=0.14):
    """Damped multi-frequency spring camera-shake transition with mirrored edges."""
    tools = "\n".join([
        progress("Expo", "Expo"),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), 1.06, ease_in="Expo", ease_out="Expo"),
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), 1.06, ease_in="Expo", ease_out="Expo"),
        dissolve("Mix", "Outgoing", "Incoming"),
        f"""\t\t\t\tShakeMove = Transform {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "Mix", Source = "Output", }},
\t\t\t\t\tCenter = Input {{ Value = {{ 0.5, 0.5 }}, Expression = "Point(0.5 + {ax}*exp(-{lam}*Progress.Value*10)*(sin(2.4*Progress.Value*10)+0.45*sin(5.1*Progress.Value*10+0.7)), 0.5 + {ay}*exp(-{lam}*Progress.Value*10)*(cos(2.9*Progress.Value*10)+0.4*sin(6.3*Progress.Value*10)))", }},
\t\t\t\t\tAngle = Input {{ Value = 0, Expression = "{angle}*exp(-{lam}*Progress.Value*10)*sin(3.1*Progress.Value*10)", }},
\t\t\t\t\tSize = Input {{ Value = 1, Expression = "1 + {zoom}*exp(-{round(lam * 1.4, 3)}*Progress.Value*10)", }},
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 320, 20 }} }}, }},""",
        dir_blur("ShakeBlur", "ShakeMove", 0, blur),
    ])
    return macro(name, "ShakeBlur", "Outgoing", tools, "Incoming")


def optical_flash(name="AEP_OpticalFlash", gain=2.2, glow_size=26.0, red=1.08, green=1.0, blue=0.92):
    """Peak highlight halation/SoftGlow optical flash transition."""
    tools = "\n".join([
        progress("Expo", "Cubic"),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), 1.04, ease_in="Expo", ease_out="Cubic"),
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), 1.04, ease_in="Expo", ease_out="Cubic"),
        dissolve("Mix", "Outgoing", "Incoming"),
        f"""\t\t\t\tHaloGlow = SoftGlow {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "Mix", Source = "Output", }},
\t\t\t\t\tThreshold = Input {{ Value = 0.45, }},
\t\t\t\t\tGain = Input {{ Value = 0, Expression = "{gain}*sin(pi*Progress.Value)", }},
\t\t\t\t\tXGlowSize = Input {{ Value = {glow_size}, }},
\t\t\t\t\tRedScale = Input {{ Value = {red}, }},
\t\t\t\t\tGreenScale = Input {{ Value = {green}, }},
\t\t\t\t\tBlueScale = Input {{ Value = {blue}, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 330, 20 }} }}, }},""",
        f"""\t\t\t\tFlashGain = BrightnessContrast {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "HaloGlow", Source = "Output", }},
\t\t\t\t\tGain = Input {{ Value = 1, Expression = "1+0.65*sin(pi*Progress.Value)", }},
\t\t\t\t\tGamma = Input {{ Value = 1, Expression = "1+0.25*sin(pi*Progress.Value)", }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 430, 20 }} }}, }},""",
    ])
    return macro(name, "FlashGain", "Outgoing", tools, "Incoming")


def tinted_leak(name, r, g, b, glow_size=28.0, opacity=0.88):
    """Tinted optical light leak transition with SoftGlow halation & Screen blend."""
    tools = "\n".join([
        progress("Sine", "Sine"),
        mover("Outgoing", (0.5, 0.5), (0.52, 0.5), 1.04, ease_in="Sine", ease_out="Sine"),
        mover("Incoming", (0.48, 0.5), (0.5, 0.5), 1.04, ease_in="Sine", ease_out="Sine"),
        dissolve("Mix", "Outgoing", "Incoming"),
        f"""\t\t\t\tLeakGlow = SoftGlow {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "Mix", Source = "Output", }},
\t\t\t\t\tThreshold = Input {{ Value = 0.5, }},
\t\t\t\t\tGain = Input {{ Value = 0, Expression = "1.35*sin(pi*Progress.Value)", }},
\t\t\t\t\tXGlowSize = Input {{ Value = {glow_size}, }},
\t\t\t\t\tRedScale = Input {{ Value = {num(max(0.6, r + 0.25))}, }},
\t\t\t\t\tGreenScale = Input {{ Value = {num(max(0.6, g + 0.25))}, }},
\t\t\t\t\tBlueScale = Input {{ Value = {num(max(0.6, b + 0.25))}, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 310, 20 }} }}, }},""",
        solid("LeakMatte", r, g, b),
        overlay("LeakMerge", "LeakGlow", "LeakMatte", "Screen", opacity),
    ])
    return macro(name, "LeakMerge", "Outgoing", tools, "Incoming")


def glitch_tear(name="AEP_GlitchTear", rgb_shift=0.022, jitter=0.032):
    """Aggressive film-gate horizontal tear glitch with mirrored edges & RGB split."""
    tools = "\n".join([
        progress("Expo", "Expo"),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), 1.06, ease_in="Expo", ease_out="Expo"),
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), 1.06, ease_in="Expo", ease_out="Expo"),
        dissolve("Mix", "Outgoing", "Incoming"),
        f"""\t\t\t\tTearJitter = Transform {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "Mix", Source = "Output", }},
\t\t\t\t\tCenter = Input {{ Value = {{ 0.5, 0.5 }}, Expression = "Point(0.5 + {jitter}*sin(pi*Progress.Value)*sin(time*27), 0.5 + {jitter*0.35:.4f}*sin(pi*Progress.Value)*cos(time*17))", }},
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 260, 20 }} }}, }},""",
        f"""\t\t\t\tRedShift = Transform {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "TearJitter", Source = "Output", }},
\t\t\t\t\tCenter = Input {{ Value = {{ 0.5, 0.5 }}, Expression = "Point(0.5 - {rgb_shift}*sin(pi*Progress.Value), 0.5)", }},
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 340, -10 }} }}, }},""",
        f"""\t\t\t\tBlueShift = Transform {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "TearJitter", Source = "Output", }},
\t\t\t\t\tCenter = Input {{ Value = {{ 0.5, 0.5 }}, Expression = "Point(0.5 + {rgb_shift}*sin(pi*Progress.Value), 0.5)", }},
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 340, 50 }} }}, }},""",
        f"""\t\t\t\tSplitRG = ChannelBoolean {{ Inputs = {{
\t\t\t\t\tBackground = Input {{ SourceOp = "TearJitter", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "RedShift", Source = "Output", }},
\t\t\t\t\tToRed = Input {{ Value = 5, }},
\t\t\t\t\tToGreen = Input {{ Value = 1, }},
\t\t\t\t\tToBlue = Input {{ Value = 2, }},
\t\t\t\t\tToAlpha = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 430, 10 }} }}, }},""",
        f"""\t\t\t\tSplitRGB = ChannelBoolean {{ Inputs = {{
\t\t\t\t\tBackground = Input {{ SourceOp = "SplitRG", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "BlueShift", Source = "Output", }},
\t\t\t\t\tToRed = Input {{ Value = 0, }},
\t\t\t\t\tToGreen = Input {{ Value = 1, }},
\t\t\t\t\tToBlue = Input {{ Value = 7, }},
\t\t\t\t\tToAlpha = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 520, 20 }} }}, }},""",
        f"""\t\t\t\tTearSnap = BrightnessContrast {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "SplitRGB", Source = "Output", }},
\t\t\t\t\tContrast = Input {{ Value = 0, Expression = "0.22*sin(pi*Progress.Value)", }},
\t\t\t\t\tSaturation = Input {{ Value = 1, Expression = "1+0.18*sin(pi*Progress.Value)", }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 610, 20 }} }}, }},""",
    ])
    return macro(name, "TearSnap", "Outgoing", tools, "Incoming")


def handheld_drift_effect():
    """Gentle organic low-frequency handheld camera drift with mirrored edges."""
    tools = f"""\t\t\t\tDrift = Transform {{ Inputs = {{
\t\t\t\t\tSize = Input {{ Value = 1.03, }},
\t\t\t\t\tCenter = Input {{ Value = {{ 0.5, 0.5 }}, Expression = "Point(0.5 + 0.006*math.sin(time*0.17) + 0.0025*math.sin(time*0.41), 0.5 + 0.005*math.cos(time*0.23) + 0.002*math.sin(time*0.37))", }},
\t\t\t\t\tAngle = Input {{ Value = 0, Expression = "0.35*math.sin(time*0.19)", }},
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},"""
    return macro("AEP_HandheldDrift", "Drift", "Drift", tools)


def beat_breathe_effect():
    """Subtle periodic zoom breathe (1.00 -> 1.035 -> 1.00) with mirrored edges."""
    tools = f"""\t\t\t\tBreathe = Transform {{ Inputs = {{
\t\t\t\t\tSize = Input {{ Value = 1, Expression = "1 + 0.035 * (0.5 - 0.5 * math.cos(time * 0.5236))", }},
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},"""
    return macro("AEP_BeatBreathe", "Breathe", "Breathe", tools)


# --- Phase 5: Multi-layer V2 portal & double-exposure effects ---

def luma_portal_dark_effect():
    """V2 luma-key portal cutting out expanding dark cavity while zooming into center."""
    tools = "\n".join([
        progress("Expo", "Cubic"),
        f"""\t\t\t\tPortalZoom = Transform {{ Inputs = {{
\t\t\t\t\tSize = Input {{ Value = 1, Expression = "1 + 1.45 * Progress.Value", }},
\t\t\t\t\tCenter = Input {{ Value = {{ 0.5, 0.5 }}, }},
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},""",
        f"""\t\t\t\tPortalKey = LumaKeyer {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "PortalZoom", Source = "Output", }},
\t\t\t\t\tLow = Input {{ Value = 0.06, Expression = "0.06 + 0.36 * Progress.Value", }},
\t\t\t\t\tHigh = Input {{ Value = 0.20, Expression = "0.20 + 0.44 * Progress.Value", }},
\t\t\t\t\tSoftEdge = Input {{ Value = 0.14, }},
\t\t\t\t\tInvert = Input {{ Value = 0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 140, 0 }} }}, }},""",
    ])
    return macro("AEP_LumaPortalDark", "PortalKey", "PortalZoom", tools)


def luma_portal_bright_effect():
    """V2 inverted luma-key portal with SoftGlow erupting through bright highlights."""
    tools = "\n".join([
        progress("Expo", "Cubic"),
        f"""\t\t\t\tPortalZoom = Transform {{ Inputs = {{
\t\t\t\t\tSize = Input {{ Value = 1, Expression = "1 + 1.40 * Progress.Value", }},
\t\t\t\t\tCenter = Input {{ Value = {{ 0.5, 0.5 }}, }},
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},""",
        f"""\t\t\t\tPortalKey = LumaKeyer {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "PortalZoom", Source = "Output", }},
\t\t\t\t\tLow = Input {{ Value = 0.58, Expression = "0.58 - 0.34 * Progress.Value", }},
\t\t\t\t\tHigh = Input {{ Value = 0.94, Expression = "0.94 - 0.42 * Progress.Value", }},
\t\t\t\t\tSoftEdge = Input {{ Value = 0.16, }},
\t\t\t\t\tInvert = Input {{ Value = 1, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 140, 0 }} }}, }},""",
        f"""\t\t\t\tPortalGlow = SoftGlow {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "PortalKey", Source = "Output", }},
\t\t\t\t\tThreshold = Input {{ Value = 0.60, }},
\t\t\t\t\tGain = Input {{ Value = 1.25, Expression = "0.8 + 0.9*sin(pi*Progress.Value)", }},
\t\t\t\t\tXGlowSize = Input {{ Value = 22, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 280, 0 }} }}, }},""",
    ])
    return macro("AEP_LumaPortalBright", "PortalGlow", "PortalZoom", tools)


def double_exposure_effect():
    """Screen-blend double exposure Merge with eased AnimCurves opacity ramp."""
    tools = "\n".join([
        progress("Sine", "Sine"),
        mover("LayerA", (0.5, 0.5), (0.515, 0.5), 1.03, ease_in="Sine", ease_out="Sine"),
        mover("LayerB", (0.485, 0.5), (0.5, 0.5), 1.03, ease_in="Sine", ease_out="Sine"),
        f"""\t\t\t\tDoubleBlend = Merge {{ Inputs = {{
\t\t\t\t\tBackground = Input {{ SourceOp = "LayerA", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "LayerB", Source = "Output", }},
\t\t\t\t\tApplyMode = Input {{ Value = FuID {{ "Screen" }}, }},
\t\t\t\t\tBlend = Input {{ Value = 0, Expression = "0.85*sin(pi*Progress.Value)", }},
\t\t\t\t\tPerformDepthMerge = Input {{ Value = 0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 160, 20 }} }}, }},""",
    ])
    return macro("AEP_DoubleExposure", "DoubleBlend", "LayerA", tools, "LayerB")


def silhouette_wipe_effect():
    """Foreground silhouette wipe using a luma matte and a directional reveal."""
    tools = "\n".join([
        progress("Expo", "Sine"),
        mover("WipeA", (0.5, 0.5), (0.5, 0.5), 1.04, ease_in="Expo", ease_out="Sine"),
        mover("WipeB", (0.5, 0.5), (0.5, 0.5), 1.02, ease_in="Sine", ease_out="Expo"),
        f"""\t\t\t\tWipeMatte = BitmapMask {{ Inputs = {{
\t\t\t\t\tFilter = Input {{ Value = FuID {{ "Fast Gaussian" }}, }},
\t\t\t\t\tSoftEdge = Input {{ Value = 0.04, }},
\t\t\t\t\tLow = Input {{ Value = 0.18, }},
\t\t\t\t\tHigh = Input {{ Value = 0.42, }},
\t\t\t\t\tChannel = Input {{ Value = FuID {{ "Luminance" }}, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 60 }} }}, }},""",
        f"""\t\t\t\tWipeMerge = Merge {{ Inputs = {{
\t\t\t\t\tBackground = Input {{ SourceOp = "WipeB", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "WipeA", Source = "Output", }},
\t\t\t\t\tEffectMask = Input {{ SourceOp = "WipeMatte", Source = "Mask", }},
\t\t\t\t\tBlend = Input {{ Value = 1, Expression = "Progress.Value", }},
\t\t\t\t\tPerformDepthMerge = Input {{ Value = 0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 180, 0 }} }}, }},""",
    ])
    return macro("AEP_SilhouetteWipe", "WipeMerge", "WipeA", tools, "WipeB")


def echo_burst_effect():
    """Short echo/trail burst using a delayed merge and exposure pop."""
    tools = "\n".join([
        progress("Quad", "Sine"),
        mover("EchoA", (0.5, 0.5), (0.5, 0.5), 1.0, ease_in="Quad", ease_out="Sine"),
        mover("EchoB", (0.5, 0.5), (0.508, 0.5), 1.03, ease_in="Sine", ease_out="Quad"),
        f"""\t\t\t\tEchoMerge = Merge {{ Inputs = {{
\t\t\t\t\tBackground = Input {{ SourceOp = "EchoA", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "EchoB", Source = "Output", }},
\t\t\t\t\tApplyMode = Input {{ Value = FuID {{ "Screen" }}, }},
\t\t\t\t\tBlend = Input {{ Value = 0, Expression = "0.55*sin(pi*Progress.Value)", }},
\t\t\t\t\tPerformDepthMerge = Input {{ Value = 0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 180, 0 }} }}, }},""",
    ])
    return macro("AEP_EchoBurst", "EchoMerge", "EchoA", tools, "EchoB")


def split_sync_effect():
    """Dual-momentum horizontal/vertical split-screen sliding smoothly into full-frame Clip B."""
    tools = "\n".join([
        progress("Cubic", "Expo"),
        mover("SplitA", (0.5, 0.5), (0.5, 0.5), 1.0, ease_in="Cubic", ease_out="Expo"),
        mover("SplitB", (0.5, 0.5), (0.5, 0.5), 1.0, ease_in="Cubic", ease_out="Expo"),
        f"""\t\t\t\tSplitMask = RectangleMask {{ Inputs = {{
\t\t\t\t\tFilter = Input {{ Value = FuID {{ "Fast Gaussian" }}, }},
\t\t\t\t\tWidth = Input {{ Value = 0.5, Expression = "0.5 + 0.5 * math.max(0, (Progress.Value - 0.55) / 0.45)", }},
\t\t\t\t\tHeight = Input {{ Value = 1.0, }},
\t\t\t\t\tCenter = Input {{ Value = {{ 0.75, 0.5 }}, Expression = "Point(0.75 - 0.25 * math.max(0, (Progress.Value - 0.55) / 0.45), 0.5)", }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 60 }} }}, }},""",
        f"""\t\t\t\tSplitMerge = Merge {{ Inputs = {{
\t\t\t\t\tBackground = Input {{ SourceOp = "SplitA", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "SplitB", Source = "Output", }},
\t\t\t\t\tEffectMask = Input {{ SourceOp = "SplitMask", Source = "Mask", }},
\t\t\t\t\tPerformDepthMerge = Input {{ Value = 0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 180, 0 }} }}, }},""",
    ])
    return macro("AEP_SplitSync", "SplitMerge", "SplitA", tools, "SplitB")


# --- Phase 6: Adjustment Clip Looks & Dynamic Letterbox ---

def adjustment_look(name, contrast, saturation, gain, gamma, lift,
                    gain_rgb, lift_rgb, glow_threshold, glow_gain, glow_size, glow_rgb):
    """Multi-node Fusion adjustment look: BrightnessContrast + ColorGain + SoftGlow."""
    r, g, b = gain_rgb
    lr, lg, lb = lift_rgb
    gr, gg, gb = glow_rgb
    tools = f"""\t\t\t\tGrade = BrightnessContrast {{ Inputs = {{
\t\t\t\t\tContrast = Input {{ Value = {contrast}, }},
\t\t\t\t\tSaturation = Input {{ Value = {saturation}, }},
\t\t\t\t\tGain = Input {{ Value = {gain}, }},
\t\t\t\t\tGamma = Input {{ Value = {gamma}, }},
\t\t\t\t\tLift = Input {{ Value = {lift}, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},
\t\t\t\tTone = ColorGain {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "Grade", Source = "Output", }},
\t\t\t\t\tGainRed = Input {{ Value = {r}, }},
\t\t\t\t\tGainGreen = Input {{ Value = {g}, }},
\t\t\t\t\tGainBlue = Input {{ Value = {b}, }},
\t\t\t\t\tLiftRed = Input {{ Value = {lr}, }},
\t\t\t\t\tLiftGreen = Input {{ Value = {lg}, }},
\t\t\t\t\tLiftBlue = Input {{ Value = {lb}, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 120, 0 }} }}, }},
\t\t\t\tHalation = SoftGlow {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "Tone", Source = "Output", }},
\t\t\t\t\tThreshold = Input {{ Value = {glow_threshold}, }},
\t\t\t\t\tGain = Input {{ Value = {glow_gain}, }},
\t\t\t\t\tXGlowSize = Input {{ Value = {glow_size}, }},
\t\t\t\t\tRedScale = Input {{ Value = {gr}, }},
\t\t\t\t\tGreenScale = Input {{ Value = {gg}, }},
\t\t\t\t\tBlueScale = Input {{ Value = {gb}, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 240, 0 }} }}, }},"""
    return macro(name, "Halation", "Grade", tools)


def dynamic_letterbox_effect():
    """Animated 2.35:1 cinema letterbox framing using RectangleMask & Transform."""
    tools = "\n".join([
        progress("Sine", "Sine"),
        f"""\t\t\t\tFrameTransform = Transform {{ Inputs = {{
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},""",
        f"""\t\t\t\tLetterboxMask = RectangleMask {{ Inputs = {{
\t\t\t\t\tFilter = Input {{ Value = FuID {{ "Fast Gaussian" }}, }},
\t\t\t\t\tWidth = Input {{ Value = 1, }},
\t\t\t\t\tHeight = Input {{ Value = 0.7556, Expression = "1 - 0.2444 * (0.5 + 0.5 * math.cos(pi * Progress.Value))", }},
\t\t\t\t\tCenter = Input {{ Value = {{ 0.5, 0.5 }}, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 60 }} }}, }},""",
        solid("LetterboxMatte", 0, 0, 0),
        f"""\t\t\t\tLetterboxMerge = Merge {{ Inputs = {{
\t\t\t\t\tBackground = Input {{ SourceOp = "LetterboxMatte", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "FrameTransform", Source = "Output", }},
\t\t\t\t\tEffectMask = Input {{ SourceOp = "LetterboxMask", Source = "Mask", }},
\t\t\t\t\tPerformDepthMerge = Input {{ Value = 0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 180, 0 }} }}, }},""",
    ])
    return macro("AEP_DynamicLetterbox", "LetterboxMerge", "FrameTransform", tools)


# --- Phase 5: Resolve Free 18.6 pro Fusion nodes ---

STUDIO_ONLY_NODES = (
    "MagicMask", "Magic Mask", "DepthMap", "Depth Map", "SpeedWarp", "Speed Warp",
    "ResolveFX Halation", "ofx.com.blackmagicdesign.resolvefx.Halation",
)


def vector_motion_blur_effect():
    """Free RSMB: OpticalFlow vectors into VectorMotionBlur with a tunable Scale slider."""
    tools = "\n".join([
        f"""\t\t\t\tFlow = OpticalFlow {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "Plate", Source = "Output", }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 110, 0 }} }}, }},""",
        f"""\t\t\t\tPlate = Transform {{ Inputs = {{
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},""",
        f"""\t\t\t\tVectorBlur = VectorMotionBlur {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "Plate", Source = "Output", }},
\t\t\t\t\tVectors = Input {{ SourceOp = "Flow", Source = "Output", }},
\t\t\t\t\tScale = Input {{ Value = 1.0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 220, 0 }} }}, }},""",
    ])
    extras = (
        '\t\t\t\tScale = InstanceInput { SourceOp = "VectorBlur", Source = "Scale", Name = "Scale", Default = 1.0, },',
    )
    return macro("AEP_VectorMotionBlur", "VectorBlur", "Plate", tools, extra_inputs=extras)


def camera_3d_whip_transition():
    """3D camera whip: ImagePlane3D + Camera3D + Merge3D + Renderer3D with eased Z/tilt."""
    tools = "\n".join([
        progress("Expo", "Expo"),
        mover("Outgoing", (0.5, 0.5), (0.42, 0.5), 1.08, ease_in="Expo", ease_out="Expo"),
        mover("Incoming", (0.58, 0.5), (0.5, 0.5), 1.08, ease_in="Expo", ease_out="Expo"),
        eased_lut("CamZ", -1.35, 2.4, "Expo", "Expo"),
        eased_lut("CamTilt", 18.0, -9.0, "Expo", "Expo"),
        f"""\t\t\t\tOutPlane = ImagePlane3D {{ Inputs = {{
\t\t\t\t\tMaterialInput = Input {{ SourceOp = "Outgoing", Source = "Output", }},
\t\t\t\t\t["Transform3DOp.Translate.Z"] = Input {{ Value = 0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 110, -20 }} }}, }},""",
        f"""\t\t\t\tInPlane = ImagePlane3D {{ Inputs = {{
\t\t\t\t\tMaterialInput = Input {{ SourceOp = "Incoming", Source = "Output", }},
\t\t\t\t\t["Transform3DOp.Translate.Z"] = Input {{ Value = -0.35, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 110, 40 }} }}, }},""",
        f"""\t\t\t\tWhipCam = Camera3D {{ Inputs = {{
\t\t\t\t\t["Transform3DOp.Translate.Z"] = Input {{ SourceOp = "CamZ", Source = "Value", }},
\t\t\t\t\t["Transform3DOp.Rotate.X"] = Input {{ SourceOp = "CamTilt", Source = "Value", }},
\t\t\t\t\tAoV = Input {{ Value = 24.0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 220, 80 }} }}, }},""",
        f"""\t\t\t\tWhipMerge = Merge3D {{ Inputs = {{
\t\t\t\t\tSceneInput1 = Input {{ SourceOp = "OutPlane", Source = "Output", }},
\t\t\t\t\tSceneInput2 = Input {{ SourceOp = "InPlane", Source = "Output", }},
\t\t\t\t\tSceneInput3 = Input {{ SourceOp = "WhipCam", Source = "Output", }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 330, 20 }} }}, }},""",
        f"""\t\t\t\tWhipRender = Renderer3D {{ Inputs = {{
\t\t\t\t\tSceneInput = Input {{ SourceOp = "WhipMerge", Source = "Output", }},
\t\t\t\t\tCameraSelector = Input {{ Value = FuID {{ "WhipCam" }}, }},
\t\t\t\t\tWidth = Input {{ Value = 1920, }},
\t\t\t\t\tHeight = Input {{ Value = 1080, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 440, 20 }} }}, }},""",
        dissolve("Mix", "Outgoing", "Incoming"),
        f"""\t\t\t\tWhipBlend = Dissolve {{ Inputs = {{
\t\t\t\t\tBackground = Input {{ SourceOp = "Mix", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "WhipRender", Source = "Output", }},
\t\t\t\t\tMix = Input {{ Value = 0, Expression = "0.72*sin(pi*Progress.Value)", }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 550, 20 }} }}, }},""",
    ])
    return macro("AEP_3DCameraWhip", "WhipBlend", "Outgoing", tools, "Incoming")


def parallax_3d_push_effect():
    """2.5D parallax push: ImagePlane3D + Camera3D + Merge3D + Renderer3D with eased Z."""
    tools = "\n".join([
        eased_lut("PushZ", -0.85, 2.15, "Sine", "Sine", source="Duration"),
        eased_lut("PushTilt", 4.5, -1.2, "Sine", "Cubic", source="Duration"),
        f"""\t\t\t\tPlate = Transform {{ Inputs = {{
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},""",
        f"""\t\t\t\tHeroPlane = ImagePlane3D {{ Inputs = {{
\t\t\t\t\tMaterialInput = Input {{ SourceOp = "Plate", Source = "Output", }},
\t\t\t\t\t["Transform3DOp.Translate.Z"] = Input {{ Value = 0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 110, 0 }} }}, }},""",
        f"""\t\t\t\tPushCam = Camera3D {{ Inputs = {{
\t\t\t\t\t["Transform3DOp.Translate.Z"] = Input {{ SourceOp = "PushZ", Source = "Value", }},
\t\t\t\t\t["Transform3DOp.Rotate.X"] = Input {{ SourceOp = "PushTilt", Source = "Value", }},
\t\t\t\t\tAoV = Input {{ Value = 22.0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 110, 70 }} }}, }},""",
        f"""\t\t\t\tPushMerge = Merge3D {{ Inputs = {{
\t\t\t\t\tSceneInput1 = Input {{ SourceOp = "HeroPlane", Source = "Output", }},
\t\t\t\t\tSceneInput2 = Input {{ SourceOp = "PushCam", Source = "Output", }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 220, 20 }} }}, }},""",
        f"""\t\t\t\tPushRender = Renderer3D {{ Inputs = {{
\t\t\t\t\tSceneInput = Input {{ SourceOp = "PushMerge", Source = "Output", }},
\t\t\t\t\tCameraSelector = Input {{ Value = FuID {{ "PushCam" }}, }},
\t\t\t\t\tWidth = Input {{ Value = 1920, }},
\t\t\t\t\tHeight = Input {{ Value = 1080, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 330, 20 }} }}, }},""",
    ])
    return macro("AEP_3DParallaxPush", "PushRender", "Plate", tools)


def displace_warp_transition():
    """Liquid/energy wave: FastNoise into Displace with AnimCurves easing."""
    tools = "\n".join([
        progress("Sine", "Sine"),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), 1.04, ease_in="Sine", ease_out="Sine"),
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), 1.04, ease_in="Sine", ease_out="Sine"),
        dissolve("Mix", "Outgoing", "Incoming"),
        f"""\t\t\t\tWarpNoise = FastNoise {{ Inputs = {{
\t\t\t\t\tWidth = Input {{ Value = 1920, }},
\t\t\t\t\tHeight = Input {{ Value = 1080, }},
\t\t\t\t\tDetail = Input {{ Value = 3.4, }},
\t\t\t\t\tXScale = Input {{ Value = 8.5, }},
\t\t\t\t\tSeethe = Input {{ Value = 0, Expression = "Progress.Value * 1.8", }},
\t\t\t\t\tDiscontinuous = Input {{ Value = 0, }},
\t\t\t\t\tInvert = Input {{ Value = 0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 220, 80 }} }}, }},""",
        f"""\t\t\t\tWarpDisplace = Displace {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "Mix", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "WarpNoise", Source = "Output", }},
\t\t\t\t\tXRefraction = Input {{ Value = 0, Expression = "0.22*sin(pi*Progress.Value)", }},
\t\t\t\t\tYRefraction = Input {{ Value = 0, Expression = "0.10*sin(pi*Progress.Value)", }},
\t\t\t\t\tType = Input {{ Value = 1, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 330, 20 }} }}, }},""",
    ])
    return macro("AEP_DisplaceWarp", "WarpDisplace", "Outgoing", tools, "Incoming")


def fisheye_punch_transition():
    """Barrel lens punch using LensDistortion / DVE with Edges = Mirror."""
    tools = "\n".join([
        progress("Expo", "Expo"),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), 1.06, ease_in="Expo", ease_out="Expo"),
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), 1.06, ease_in="Expo", ease_out="Expo"),
        dissolve("Mix", "Outgoing", "Incoming"),
        f"""\t\t\t\tLensDistortion = LensDistort {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "Mix", Source = "Output", }},
\t\t\t\t\tLensDistortion = Input {{ Value = 0, Expression = "-0.42*sin(pi*Progress.Value)", }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 330, 20 }} }}, }},""",
        f"""\t\t\t\tFisheyeDVE = DVE {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "LensDistortion", Source = "Output", }},
\t\t\t\t\tZMove = Input {{ Value = 0, Expression = "0.18*sin(pi*Progress.Value)", }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 440, 20 }} }}, }},""",
        f"""\t\t\t\tFisheyeMirror = Transform {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "FisheyeDVE", Source = "Output", }},
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 550, 20 }} }}, }},""",
    ])
    extras = (
        '\t\t\t\tMirrorEdges = InstanceInput { SourceOp = "FisheyeMirror", Source = "Edges", Name = "Edges", Default = 3, },',
    )
    return macro("AEP_FisheyePunch", "FisheyeMirror", "Outgoing", tools, "Incoming", extra_inputs=extras)


def impact_frame_manga_transition():
    """High-contrast B&W / inverted 2-frame manga flash hit."""
    tools = "\n".join([
        progress("Expo", "Expo"),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), 1.0, ease_in="Expo", ease_out="Expo"),
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), 1.0, ease_in="Expo", ease_out="Expo"),
        dissolve("Mix", "Outgoing", "Incoming"),
        f"""\t\t\t\tMangaGrade = BrightnessContrast {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "Mix", Source = "Output", }},
\t\t\t\t\tContrast = Input {{ Value = 0, Expression = "0.85*sin(pi*Progress.Value)", }},
\t\t\t\t\tSaturation = Input {{ Value = 1, Expression = "1-sin(pi*Progress.Value)", }},
\t\t\t\t\tGain = Input {{ Value = 1, Expression = "1+0.55*sin(pi*Progress.Value)", }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 330, 20 }} }}, }},""",
        f"""\t\t\t\tMangaInvert = ColorGain {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "MangaGrade", Source = "Output", }},
\t\t\t\t\tGainRed = Input {{ Value = 1, Expression = "1-2*math.max(0, sin(pi*Progress.Value)-0.55)/0.45", }},
\t\t\t\t\tGainGreen = Input {{ Value = 1, Expression = "1-2*math.max(0, sin(pi*Progress.Value)-0.55)/0.45", }},
\t\t\t\t\tGainBlue = Input {{ Value = 1, Expression = "1-2*math.max(0, sin(pi*Progress.Value)-0.55)/0.45", }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 440, 20 }} }}, }},""",
        solid("MangaWhite", 1, 1, 1),
        overlay("MangaHit", "MangaInvert", "MangaWhite", "Screen", 0.55),
    ])
    return macro("AEP_ImpactFrameManga", "MangaHit", "Outgoing", tools, "Incoming")


def cinema_halation_pro_effect():
    """Multi-pass Fusion Halation: luma key, warm SoftGlow, Screen merge, FilmGrain, S-curve."""
    tools = "\n".join([
        f"""\t\t\t\tPlate = Transform {{ Inputs = {{
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},""",
        f"""\t\t\t\tHighlightKey = LumaKeyer {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "Plate", Source = "Output", }},
\t\t\t\t\tLow = Input {{ Value = 0.62, }},
\t\t\t\t\tHigh = Input {{ Value = 0.96, }},
\t\t\t\t\tSoftEdge = Input {{ Value = 0.12, }},
\t\t\t\t\tInvert = Input {{ Value = 0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 110, 0 }} }}, }},""",
        f"""\t\t\t\tWarmGlow = SoftGlow {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "HighlightKey", Source = "Output", }},
\t\t\t\t\tThreshold = Input {{ Value = 0.48, }},
\t\t\t\t\tGain = Input {{ Value = 1.35, }},
\t\t\t\t\tXGlowSize = Input {{ Value = 18, }},
\t\t\t\t\tRedScale = Input {{ Value = 1.38, }},
\t\t\t\t\tGreenScale = Input {{ Value = 0.92, }},
\t\t\t\t\tBlueScale = Input {{ Value = 0.62, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 220, 0 }} }}, }},""",
        f"""\t\t\t\tWideBloom = SoftGlow {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "WarmGlow", Source = "Output", }},
\t\t\t\t\tThreshold = Input {{ Value = 0.40, }},
\t\t\t\t\tGain = Input {{ Value = 0.85, }},
\t\t\t\t\tXGlowSize = Input {{ Value = 42, }},
\t\t\t\t\tRedScale = Input {{ Value = 1.22, }},
\t\t\t\t\tGreenScale = Input {{ Value = 1.02, }},
\t\t\t\t\tBlueScale = Input {{ Value = 0.78, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 330, 0 }} }}, }},""",
        f"""\t\t\t\tHaloMerge = Merge {{ Inputs = {{
\t\t\t\t\tBackground = Input {{ SourceOp = "Plate", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "WideBloom", Source = "Output", }},
\t\t\t\t\tApplyMode = Input {{ Value = FuID {{ "Screen" }}, }},
\t\t\t\t\tBlend = Input {{ Value = 0.72, }},
\t\t\t\t\tPerformDepthMerge = Input {{ Value = 0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 440, 0 }} }}, }},""",
        f"""\t\t\t\tHaloGrain = FilmGrain {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "HaloMerge", Source = "Output", }},
\t\t\t\t\tStrength = Input {{ Value = 0.16, }},
\t\t\t\t\tSize = Input {{ Value = 1.15, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 550, 0 }} }}, }},""",
        f"""\t\t\t\tHaloCurve = ColorCurves {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "HaloGrain", Source = "Output", }},
\t\t\t\t\tRed = Input {{ SourceOp = "HaloCurveRed", Source = "Value", }},
\t\t\t\t\tGreen = Input {{ SourceOp = "HaloCurveGreen", Source = "Value", }},
\t\t\t\t\tBlue = Input {{ SourceOp = "HaloCurveBlue", Source = "Value", }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 660, 0 }} }},
\t\t\t\tTools = {{
\t\t\t\t\tHaloCurveRed = LUTBezier {{
\t\t\t\t\t\tKeyColorSplines = {{
\t\t\t\t\t\t\t[0] = {{
\t\t\t\t\t\t\t\t[0] = {{ 0, RH = {{ 0.333, 0 }}, Flags = {{ Linear = true }} }},
\t\t\t\t\t\t\t\t[0.5] = {{ 0.51, LH = {{ 0.333, 0.51 }}, RH = {{ 0.667, 0.51 }} }},
\t\t\t\t\t\t\t\t[1] = {{ 1.04, LH = {{ 0.667, 1.04 }} }},
\t\t\t\t\t\t\t}},
\t\t\t\t\t\t}},
\t\t\t\t\t\tSplineColor = {{ Red = 255, Green = 52, Blue = 52 }},
\t\t\t\t\t\tNameSet = true,
\t\t\t\t\t}},
\t\t\t\t\tHaloCurveGreen = LUTBezier {{
\t\t\t\t\t\tKeyColorSplines = {{
\t\t\t\t\t\t\t[0] = {{
\t\t\t\t\t\t\t\t[0] = {{ 0, RH = {{ 0.333, 0 }}, Flags = {{ Linear = true }} }},
\t\t\t\t\t\t\t\t[0.5] = {{ 0.50, LH = {{ 0.333, 0.50 }}, RH = {{ 0.667, 0.50 }} }},
\t\t\t\t\t\t\t\t[1] = {{ 1.00, LH = {{ 0.667, 1.00 }} }},
\t\t\t\t\t\t\t}},
\t\t\t\t\t\t}},
\t\t\t\t\t\tSplineColor = {{ Red = 0, Green = 255, Blue = 0 }},
\t\t\t\t\t\tNameSet = true,
\t\t\t\t\t}},
\t\t\t\t\tHaloCurveBlue = LUTBezier {{
\t\t\t\t\t\tKeyColorSplines = {{
\t\t\t\t\t\t\t[0] = {{
\t\t\t\t\t\t\t\t[0] = {{ 0, RH = {{ 0.333, 0 }}, Flags = {{ Linear = true }} }},
\t\t\t\t\t\t\t\t[0.5] = {{ 0.49, LH = {{ 0.333, 0.49 }}, RH = {{ 0.667, 0.49 }} }},
\t\t\t\t\t\t\t\t[1] = {{ 0.96, LH = {{ 0.667, 0.96 }} }},
\t\t\t\t\t\t\t}},
\t\t\t\t\t\t}},
\t\t\t\t\t\tSplineColor = {{ Red = 68, Green = 68, Blue = 255 }},
\t\t\t\t\t\tNameSet = true,
\t\t\t\t\t}},
\t\t\t\t}}, }},""",
    ])
    return macro("AEP_CinemaHalationPro", "HaloCurve", "Plate", tools)


def behind_subject_text_title():
    """Resolve Free 18.6 behind-subject sandwich: Merge1(BG, Text+) -> Merge2(..., FG)."""
    tools = "\n".join([
        eased_lut("TextPunch", -0.12, 1.12, "Expo", "Expo", source="Duration"),
        f"""\t\t\t\tBGPlate = Transform {{ Inputs = {{
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},""",
        f"""\t\t\t\tFGPlate = Transform {{ Inputs = {{
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 80 }} }}, }},""",
        f"""\t\t\t\tTitleText = TextPlus {{ Inputs = {{
\t\t\t\t\tStyledText = Input {{ Value = "AMV", }},
\t\t\t\t\tFont = Input {{ Value = "Open Sans", }},
\t\t\t\t\tStyle = Input {{ Value = "Bold", }},
\t\t\t\t\tSize = Input {{ Value = 0.118, }},
\t\t\t\t\tRed1 = Input {{ Value = 1, }},
\t\t\t\t\tGreen1 = Input {{ Value = 1, }},
\t\t\t\t\tBlue1 = Input {{ Value = 1, }},
\t\t\t\t\tCenter = Input {{ Value = {{ 0.5, 0.5 }}, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 110, -40 }} }}, }},""",
        f"""\t\t\t\tTextGlow = SoftGlow {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "TitleText", Source = "Output", }},
\t\t\t\t\tGain = Input {{ Value = 1.35, }},
\t\t\t\t\tXGlowSize = Input {{ Value = 18.0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 220, -40 }} }}, }},""",
        f"""\t\t\t\tTextPunchXform = Transform {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "TextGlow", Source = "Output", }},
\t\t\t\t\tSize = Input {{ SourceOp = "TextPunch", Source = "Value", }},
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 330, -40 }} }}, }},""",
        f"""\t\t\t\tMerge1 = Merge {{ Inputs = {{
\t\t\t\t\tBackground = Input {{ SourceOp = "BGPlate", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "TextPunchXform", Source = "Output", }},
\t\t\t\t\tPerformDepthMerge = Input {{ Value = 0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 440, 0 }} }}, }},""",
        f"""\t\t\t\tMerge2 = Merge {{ Inputs = {{
\t\t\t\t\tBackground = Input {{ SourceOp = "Merge1", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "FGPlate", Source = "Output", }},
\t\t\t\t\tPerformDepthMerge = Input {{ Value = 0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 550, 0 }} }}, }},""",
    ])
    extras = (
        '\t\t\t\tTitle = InstanceInput { SourceOp = "TitleText", Source = "StyledText", Name = "Title", },',
        '\t\t\t\tTextSize = InstanceInput { SourceOp = "TitleText", Source = "Size", Name = "Size", Default = 0.118, },',
    )
    return macro(
        "AEP_BehindSubjectText", "Merge2", "BGPlate", tools,
        second="FGPlate", extra_inputs=extras,
    )


def dynamic_bars_pro_effect():
    """Keyframeable cinema letterbox for V3 Adjustment Clips."""
    tools = "\n".join([
        eased_lut("BarOpen", -0.2444, 1.0, "Sine", "Sine", source="Duration"),
        f"""\t\t\t\tFrameTransform = Transform {{ Inputs = {{
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},""",
        f"""\t\t\t\tBarsMask = RectangleMask {{ Inputs = {{
\t\t\t\t\tFilter = Input {{ Value = FuID {{ "Fast Gaussian" }}, }},
\t\t\t\t\tWidth = Input {{ Value = 1, }},
\t\t\t\t\tHeight = Input {{ SourceOp = "BarOpen", Source = "Value", }},
\t\t\t\t\tCenter = Input {{ Value = {{ 0.5, 0.5 }}, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 60 }} }}, }},""",
        solid("BarsMatte", 0, 0, 0),
        f"""\t\t\t\tBarsMerge = Merge {{ Inputs = {{
\t\t\t\t\tBackground = Input {{ SourceOp = "BarsMatte", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "FrameTransform", Source = "Output", }},
\t\t\t\t\tEffectMask = Input {{ SourceOp = "BarsMask", Source = "Mask", }},
\t\t\t\t\tPerformDepthMerge = Input {{ Value = 0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 180, 0 }} }}, }},""",
    ])
    extras = (
        '\t\t\t\tBarHeight = InstanceInput { SourceOp = "BarsMask", Source = "Height", Name = "Bar Height", Default = 0.7556, },',
    )
    return macro("AEP_DynamicBarsPro", "BarsMerge", "FrameTransform", tools, extra_inputs=extras)


LUA_SRC = ROOT / "resolve_presets" / "Scripts" / "Utility" / "AEP_Assemble_Edit.lua"


def lua_script_path():
    return LUA_SRC


def dracula_blended_text_title():
    """Resolve Free 18.6 Dracula-style editorial serif blended with SoftLight + SoftGlow."""
    tools = "\n".join([
        eased_lut("TextSettle", -0.06, 1.06, "Sine", "Expo", source="Duration"),
        f"""\t\t\t\tPlate = Transform {{ Inputs = {{
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},""",
        f"""\t\t\t\tTitleText = TextPlus {{ Inputs = {{
\t\t\t\t\tStyledText = Input {{ Value = "lyric", }},
\t\t\t\t\tFont = Input {{ Value = "Georgia", }},
\t\t\t\t\tStyle = Input {{ Value = "Regular", }},
\t\t\t\t\tSize = Input {{ Value = 0.132, }},
\t\t\t\t\tRed1 = Input {{ Value = 0.98, }},
\t\t\t\t\tGreen1 = Input {{ Value = 0.94, }},
\t\t\t\t\tBlue1 = Input {{ Value = 0.86, }},
\t\t\t\t\tCenter = Input {{ Value = {{ 0.5, 0.48 }}, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 110, -40 }} }}, }},""",
        f"""\t\t\t\tTextGlow = SoftGlow {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "TitleText", Source = "Output", }},
\t\t\t\t\tThreshold = Input {{ Value = 0.35, }},
\t\t\t\t\tGain = Input {{ Value = 0.65, }},
\t\t\t\t\tXGlowSize = Input {{ Value = 14.0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 220, -40 }} }}, }},""",
        f"""\t\t\t\tTextMove = Transform {{ Inputs = {{
\t\t\t\t\tInput = Input {{ SourceOp = "TextGlow", Source = "Output", }},
\t\t\t\t\tSize = Input {{ SourceOp = "TextSettle", Source = "Value", }},
\t\t\t\t\tEdges = Input {{ Value = 3, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 330, -40 }} }}, }},""",
        f"""\t\t\t\tBlendText = Merge {{ Inputs = {{
\t\t\t\t\tBackground = Input {{ SourceOp = "Plate", Source = "Output", }},
\t\t\t\t\tForeground = Input {{ SourceOp = "TextMove", Source = "Output", }},
\t\t\t\t\tApplyMode = Input {{ Value = FuID {{ "SoftLight" }}, }},
\t\t\t\t\tBlend = Input {{ Value = 0.85, }},
\t\t\t\t\tPerformDepthMerge = Input {{ Value = 0, }},
\t\t\t\t}}, ViewInfo = OperatorInfo {{ Pos = {{ 440, 0 }} }}, }},""",
    ])
    extras = (
        '\t\t\t\tTitle = InstanceInput { SourceOp = "TitleText", Source = "StyledText", Name = "Title", },',
        '\t\t\t\tTextSize = InstanceInput { SourceOp = "TitleText", Source = "Size", Name = "Size", Default = 0.132, },',
        '\t\t\t\tBlend = InstanceInput { SourceOp = "BlendText", Source = "Blend", Name = "Blend", Default = 0.85, },',
    )
    return macro("AEP_DraculaBlendedText", "BlendText", "Plate", tools, extra_inputs=extras)


def luts_dir():
    """Resolve system LUT directory for AnimeEditorPlus (with user-local fallback)."""
    pd = os.environ.get("PROGRAMDATA", r"C:\ProgramData")
    return Path(pd) / "Blackmagic Design" / "DaVinci Resolve" / "Support" / "LUT" / "AnimeEditorPlus"


def scripts_dir():
    """Resolve user Scripts root (parent of Templates)."""
    return templates().parent / "Scripts"


def write(folder=OUT):
    folder = Path(folder)
    transitions = folder / "Transitions"
    effects = folder / "Effects"
    titles = folder / "Titles"
    transitions.mkdir(parents=True, exist_ok=True)
    effects.mkdir(parents=True, exist_ok=True)
    titles.mkdir(parents=True, exist_ok=True)
    written = []
    files = [(transitions / f"AEP Swoosh {name}.setting", swoosh(name)) for name in SWOOSHES]
    files += [(transitions / f"AEP Slide {name}.setting", slide(name)) for name in SLIDES]
    files += [(transitions / f"AEP Whip {name}.setting", whip(name)) for name in WHIPS]
    files += [(transitions / f"AEP Spin {name}.setting", spin(name)) for name in SPINS]
    files += [
        (transitions / "AEP Smooth Dissolve.setting", smooth_dissolve("AEP_SmoothDissolve", "Sine")),
        (transitions / "AEP Fast Dissolve.setting", smooth_dissolve("AEP_FastDissolve", "Quad")),
        (transitions / "AEP Blur Dissolve.setting", blur_dissolve()),
        (transitions / "AEP Whip Zoom In.setting", whip_zoom("In")),
        (transitions / "AEP Whip Zoom Out.setting", whip_zoom("Out")),
        (transitions / "AEP Flash.setting", flash()),
        (transitions / "AEP Exposure Flash.setting", exposure_flash()),
        (transitions / "AEP Impact.setting", impact()),
        (transitions / "AEP Glitch.setting", glitch("AEP_Glitch", 0.018, 0.025)),
        (transitions / "AEP RGB Split.setting", glitch("AEP_RGBSplit", 0.024, 0.008)),
        (transitions / "AEP Zoom Through.setting", zoom_through()),
        (transitions / "AEP Light Leak.setting", light_leak()),
        (transitions / "AEP Dip Black.setting", dip_color("AEP_DipBlack", 0, 0, 0)),
        (transitions / "AEP Dip White.setting", dip_color("AEP_DipWhite", 1, 1, 1)),
        (transitions / "AEP Camera Shake Hard.setting", camera_shake("AEP_CameraShakeHard", 0.027, 0.030, 3.2, 0.08, 0.45, 0.16)),
        (transitions / "AEP Camera Shake Soft.setting", camera_shake("AEP_CameraShakeSoft", 0.015, 0.017, 1.6, 0.045, 0.38, 0.09)),
        (transitions / "AEP Camera Shake Hit.setting", camera_shake("AEP_CameraShakeHit", 0.033, 0.037, 4.0, 0.10, 0.58, 0.20)),
        (transitions / "AEP Optical Flash.setting", optical_flash("AEP_OpticalFlash")),
        (transitions / "AEP Glow Match.setting", glow_match("AEP_GlowMatch")),
        (transitions / "AEP Warm Leak.setting", tinted_leak("AEP_WarmLeak", 1.0, 0.46, 0.12, 30.0, 0.90)),
        (transitions / "AEP Neon Leak.setting", tinted_leak("AEP_NeonLeak", 0.92, 0.18, 0.95, 28.0, 0.86)),
        (transitions / "AEP Glitch Tear.setting", glitch_tear("AEP_GlitchTear")),
        (transitions / "AEP Displace Warp.setting", displace_warp_transition()),
        (transitions / "AEP Fisheye Punch.setting", fisheye_punch_transition()),
        (transitions / "AEP Impact Frame Manga.setting", impact_frame_manga_transition()),
        (transitions / "AEP 3D Camera Whip.setting", camera_3d_whip_transition()),
    ]
    files += [(effects / f"AEP {name}.setting", grade(name, *values)) for name, values in GRADES.items()]
    files += [
        (effects / "AEP Zoom Settle.setting", zoom_settle_effect()),
        (effects / "AEP Impact Shake.setting", impact_shake_effect()),
        (effects / "AEP Exposure Pop.setting", exposure_pop_effect()),
        (effects / "AEP Handheld Drift.setting", handheld_drift_effect()),
        (effects / "AEP Beat Breathe.setting", beat_breathe_effect()),
        (effects / "AEP Luma Portal Dark.setting", luma_portal_dark_effect()),
        (effects / "AEP Luma Portal Bright.setting", luma_portal_bright_effect()),
        (effects / "AEP Double Exposure.setting", double_exposure_effect()),
        (effects / "AEP Silhouette Wipe.setting", silhouette_wipe_effect()),
        (effects / "AEP Echo Burst.setting", echo_burst_effect()),
        (effects / "AEP Split Sync.setting", split_sync_effect()),
        (effects / "AEP Cyberpunk Neon.setting", adjustment_look(
            "AEP_CyberpunkNeon", 0.16, 1.28, 1.02, 0.94, -0.02,
            (1.14, 0.96, 1.16), (-0.03, -0.01, 0.04),
            0.56, 1.45, 22.0, (1.28, 0.88, 1.26),
        )),
        (effects / "AEP Cinema Halation.setting", adjustment_look(
            "AEP_CinemaHalation", 0.12, 1.10, 1.02, 0.97, 0.0,
            (1.12, 1.04, 0.90), (0.02, 0.0, -0.03),
            0.60, 1.25, 20.0, (1.30, 1.06, 0.82),
        )),
        (effects / "AEP Dark Trance.setting", adjustment_look(
            "AEP_DarkTrance", 0.22, 0.94, 1.0, 0.91, -0.03,
            (1.10, 0.97, 0.98), (-0.04, 0.01, 0.05),
            0.58, 1.30, 18.0, (1.24, 0.94, 0.96),
        )),
        (effects / "AEP Dream Romance.setting", adjustment_look(
            "AEP_DreamRomance", 0.04, 1.08, 1.03, 1.05, 0.02,
            (1.08, 1.04, 0.97), (0.03, 0.01, 0.0),
            0.52, 1.15, 24.0, (1.20, 1.08, 0.96),
        )),
        (effects / "AEP Dynamic Letterbox.setting", dynamic_letterbox_effect()),
        (effects / "AEP Vector Motion Blur.setting", vector_motion_blur_effect()),
        (effects / "AEP 3D Parallax Push.setting", parallax_3d_push_effect()),
        (effects / "AEP Cinema Halation Pro.setting", cinema_halation_pro_effect()),
        (effects / "AEP Dynamic Bars Pro.setting", dynamic_bars_pro_effect()),
    ]
    files += [
        (titles / "AEP Behind Subject Text.setting", behind_subject_text_title()),
        (titles / "AEP Dracula Blended Text.setting", dracula_blended_text_title()),
    ]
    for dest, text in files:
        dest.write_text(text, encoding="utf-8")
        written.append(dest)
    lua_dest = folder / "Scripts" / "Utility" / "AEP_Assemble_Edit.lua"
    lua_dest.parent.mkdir(parents=True, exist_ok=True)
    src_lua = lua_script_path()
    if src_lua.is_file() and src_lua.resolve() != lua_dest.resolve():
        shutil.copy2(src_lua, lua_dest)
    return written


def install():
    root = templates()
    copied = []
    written = write()
    for src in written:
        kind = src.parent.name if src.parent.name in ("Effects", "Transitions", "Titles") else "Effects"
        dest = root / "Edit" / kind / "AnimeEditorPlus"
        dest.mkdir(parents=True, exist_ok=True)
        copied.append(Path(shutil.copy2(src, dest / src.name)))
    lua_src = lua_script_path()
    if lua_src.is_file():
        util = scripts_dir() / "Utility"
        util.mkdir(parents=True, exist_ok=True)
        copied.append(Path(shutil.copy2(lua_src, util / lua_src.name)))
    lut_src_dir = OUT / "luts"
    if lut_src_dir.is_dir():
        cubes = sorted(lut_src_dir.glob("*.cube"))
        if cubes:
            dest_luts = luts_dir()
            try:
                dest_luts.mkdir(parents=True, exist_ok=True)
                for cube in cubes:
                    copied.append(Path(shutil.copy2(cube, dest_luts / cube.name)))
            except OSError:
                fallback_luts = templates().parent.parent / "LUT" / "AnimeEditorPlus"
                try:
                    fallback_luts.mkdir(parents=True, exist_ok=True)
                    for cube in cubes:
                        copied.append(Path(shutil.copy2(cube, fallback_luts / cube.name)))
                except OSError:
                    pass
    return copied


def package_drfx(dest=None, folder=None):
    """Bundle Edit/Transitions, Edit/Effects, and Edit/Titles macros into AnimeEditorPlus.drfx."""
    dest = Path(dest) if dest else (ROOT / "AnimeEditorPlus.drfx")
    src_root = Path(folder) if folder else OUT
    written = write(src_root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for kind in ("Transitions", "Effects", "Titles"):
            archive.writestr(f"Edit/{kind}/AnimeEditorPlus/", "")
        for path in written:
            kind = path.parent.name
            archive.write(path, f"Edit/{kind}/AnimeEditorPlus/{path.name}")
    return dest


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["install"]:
        items = install()
    elif args[:1] == ["package"]:
        dest = Path(args[1]) if len(args) > 1 else None
        items = [package_drfx(dest)]
    else:
        items = write()
    for item in items:
        print(item)
