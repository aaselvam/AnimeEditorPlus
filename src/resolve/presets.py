"""Eased Fusion templates for the DaVinci Resolve 18.6 Edit page.

Transitions land in Effects > Fusion Transitions. Grades and clip accents land in Effects.
All transition and clip-accent curves use Fusion AnimCurves (LUTLookup with Easing In/Out)
so animations ease smoothly and scale dynamically to any transition duration.

python -B -S -m src.resolve.presets          writes resolve_presets/
python -B -S -m src.resolve.presets install  also copies them into Resolve's user template folder
"""
import os
import shutil
import sys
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


def macro(name, output, receiver, tools, second=None):
    inputs = [f'\t\t\t\tMainInput1 = InstanceInput {{ SourceOp = "{receiver}", Source = "Input", }},']
    if second:
        inputs.append(f'\t\t\t\tMainInput2 = InstanceInput {{ SourceOp = "{second}", Source = "Input", }},')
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


def mover(name, start, end, size=1.0, angle=None, ease_in="Expo", ease_out="Expo", edges="Mirror"):
    size_line = f"Size = Input {{ Value = {num(size)}, }}," if isinstance(size, (int, float)) else \
        f'Size = Input {{ SourceOp = "{size}", Source = "Value", }},'
    angle_line = ""
    if angle is not None:
        angle_line = f' Angle = Input {{ SourceOp = "{angle}", Source = "Value", }},' if isinstance(angle, str) else \
            f" Angle = Input {{ Value = {num(angle)}, }},"
    edge_line = f' Edges = Input {{ Value = 3, }},' if edges == "Mirror" else ""
    return (
        f'\t\t\t\t{name} = Transform {{ Inputs = {{ Center = Input {{ SourceOp = "{name}Path", Source = "Value", }}, '
        f'{size_line}{angle_line}{edge_line} }}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},\n'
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
    """Expo ease-in-out whip zoom (In punches forward into the cut; Out pulls back cleanly)."""
    if direction == "In":
        out_scale, out_off = 0.55, 1.0
        in_scale, in_off = -0.35, 1.35
    else:
        out_scale, out_off = -0.30, 1.0
        in_scale, in_off = -0.25, 1.25
    tool = f"AEP_WhipZoom{direction}"
    tools = "\n".join([
        progress("Expo", "Expo"),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), "OutSize", ease_in="Expo", ease_out="Expo"),
        eased_lut("OutSize", out_scale, out_off, "Expo", "Expo"),
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), "InSize", ease_in="Expo", ease_out="Expo"),
        eased_lut("InSize", in_scale, in_off, "Expo", "Expo"),
        dir_blur("OutgoingBlur", "Outgoing", 0, 0.16),
        dir_blur("IncomingBlur", "Incoming", 0, 0.16),
        dissolve("Mix", "OutgoingBlur", "IncomingBlur"),
    ])
    return macro(tool, "Mix", "Outgoing", tools, "Incoming")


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


def write(folder=OUT):
    folder = Path(folder)
    transitions = folder / "Transitions"
    effects = folder / "Effects"
    transitions.mkdir(parents=True, exist_ok=True)
    effects.mkdir(parents=True, exist_ok=True)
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
    ]
    files += [(effects / f"AEP {name}.setting", grade(name, *values)) for name, values in GRADES.items()]
    files += [
        (effects / "AEP Zoom Settle.setting", zoom_settle_effect()),
        (effects / "AEP Impact Shake.setting", impact_shake_effect()),
        (effects / "AEP Exposure Pop.setting", exposure_pop_effect()),
    ]
    for dest, text in files:
        dest.write_text(text, encoding="utf-8")
        written.append(dest)
    return written


def install():
    root = templates()
    copied = []
    for src in write():
        kind = "Effects" if src.parent.name == "Effects" else "Transitions"
        dest = root / "Edit" / kind / "AnimeEditorPlus"
        dest.mkdir(parents=True, exist_ok=True)
        copied.append(Path(shutil.copy2(src, dest / src.name)))
    return copied


if __name__ == "__main__":
    for item in (install() if sys.argv[1:] == ["install"] else write()):
        print(item)

