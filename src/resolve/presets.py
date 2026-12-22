"""Fusion templates for the Resolve Edit page.

Transitions land in Effects > Fusion Transitions. Color grades land in Effects.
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
# A whip smears in place. The nudge is a fraction of the frame, not a full slide.
WHIPS = {
    "Left": ((0.40, 0.5), (0.60, 0.5), 0),
    "Right": ((0.60, 0.5), (0.40, 0.5), 0),
    "Up": ((0.5, 0.62), (0.5, 0.38), 90),
    "Down": ((0.5, 0.38), (0.5, 0.62), 90),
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


def path(name, start, end):
    """XYPath whose X/Y are driven 0..1 over the transition by Anim Curves (Scale/Offset)."""
    lines = [f"\t\t\t\t{name} = XYPath {{ ShowKeyPoints = false, DrawMode = \"ModifyOnly\", Inputs = {{"]
    for axis, a, b in (("X", start[0], end[0]), ("Y", start[1], end[1])):
        if a == b:
            lines.append(f"\t\t\t\t\t{axis} = Input {{ Value = {num(a)}, }},")
        else:
            lines.append(f"\t\t\t\t\t{axis} = Input {{ SourceOp = \"{name}{axis}\", Source = \"Value\", }},")
    lines.append("\t\t\t\t}, },")
    for axis, a, b in (("X", start[0], end[0]), ("Y", start[1], end[1])):
        if a != b:
            lines.append(f"\t\t\t\t{name}{axis} = LUTLookup {{ Inputs = {{ "
                         f"Scale = Input {{ Value = {num(b - a)}, }}, Offset = Input {{ Value = {num(a)}, }}, }}, }},")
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


def progress():
    return "\t\t\t\tProgress = LUTLookup { Inputs = { Scale = Input { Value = 1, }, Offset = Input { Value = 0, }, }, },"


def mover(name, start, end, size="1"):
    size_line = f'Size = Input {{ Value = {size}, }},' if isinstance(size, (int, float)) else \
        f'Size = Input {{ SourceOp = "{size}", Source = "Value", }},'
    return (f'\t\t\t\t{name} = Transform {{ Inputs = {{ Center = Input {{ SourceOp = "{name}Path", Source = "Value", }}, '
            f'{size_line} }}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }}, }},\n'
            + path(f"{name}Path", start, end))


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
{path("OutgoingPath", (0.5, 0.5), out_end)}
				IncomingMove = Transform {{ Inputs = {{ Center = Input {{ SourceOp = "IncomingPath", Source = "Value", }}, }}, ViewInfo = OperatorInfo {{ Pos = {{ 0, 50 }} }}, }},
{path("IncomingPath", in_start, (0.5, 0.5))}
				SwooshMerge = Merge {{ Inputs = {{
					Background = Input {{ SourceOp = "OutgoingMove", Source = "Output", }},
					Foreground = Input {{ SourceOp = "IncomingMove", Source = "Output", }},
					PerformDepthMerge = Input {{ Value = 0, }},
				}}, ViewInfo = OperatorInfo {{ Pos = {{ 110, 25 }} }}, }},
				SwooshBlur = DirectionalBlur {{ Inputs = {{
					Input = Input {{ SourceOp = "SwooshMerge", Source = "Output", }},
					Angle = Input {{ Value = {angle}, }},
					Length = Input {{ Value = 0, Expression = "0.12*sin(pi*{progress_expr})", }},
				}}, ViewInfo = OperatorInfo {{ Pos = {{ 220, 25 }} }}, }},
			}},
		}}
	}},
	ActiveTool = "{tool}"
}}
"""


def whip(direction):
    out_end, in_start, angle = WHIPS[direction]
    tool = f"AEP_Whip{direction}"
    tools = "\n".join([
        progress(),
        mover("Outgoing", (0.5, 0.5), out_end, 1.08),
        mover("Incoming", in_start, (0.5, 0.5), 1.08),
        dir_blur("OutgoingBlur", "Outgoing", angle, 0.24),
        dir_blur("IncomingBlur", "Incoming", angle, 0.24),
        dissolve("Mix", "OutgoingBlur", "IncomingBlur"),
    ])
    return macro(tool, "Mix", "Outgoing", tools, "Incoming")


def flash():
    tools = "\n".join([
        progress(),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5)),
        mover("Incoming", (0.5, 0.5), (0.5, 0.5)),
        dissolve("Mix", "Outgoing", "Incoming"),
        solid("White", 1, 1, 1),
        overlay("Flash", "Mix", "White", "Normal", 1),
    ])
    return macro("AEP_Flash", "Flash", "Outgoing", tools, "Incoming")


def light_leak():
    tools = "\n".join([
        progress(),
        mover("Outgoing", (0.5, 0.5), (0.52, 0.5), 1.04),
        mover("Incoming", (0.48, 0.5), (0.5, 0.5), 1.04),
        dissolve("Mix", "Outgoing", "Incoming"),
        solid("Leak", 1, 0.42, 0.12),
        overlay("LeakMerge", "Mix", "Leak", "Screen", 0.9),
    ])
    return macro("AEP_LightLeak", "LeakMerge", "Outgoing", tools, "Incoming")


def zoom_through():
    tools = "\n".join([
        progress(),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), "OutSize"),
        "\t\t\t\tOutSize = LUTLookup { Inputs = { Scale = Input { Value = 0.45, }, Offset = Input { Value = 1, }, }, },",
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), "InSize"),
        "\t\t\t\tInSize = LUTLookup { Inputs = { Scale = Input { Value = -0.5, }, Offset = Input { Value = 1.5, }, }, },",
        dir_blur("OutgoingBlur", "Outgoing", 0, 0.12),
        dir_blur("IncomingBlur", "Incoming", 0, 0.12),
        dissolve("Mix", "OutgoingBlur", "IncomingBlur"),
    ])
    return macro("AEP_ZoomThrough", "Mix", "Outgoing", tools, "Incoming")


def impact():
    tools = "\n".join([
        progress(),
        mover("Outgoing", (0.5, 0.5), (0.5, 0.5), "OutSize"),
        "\t\t\t\tOutSize = LUTLookup { Inputs = { Scale = Input { Value = 0.28, }, Offset = Input { Value = 1, }, }, },",
        mover("Incoming", (0.5, 0.5), (0.5, 0.5), "InSize"),
        "\t\t\t\tInSize = LUTLookup { Inputs = { Scale = Input { Value = -0.22, }, Offset = Input { Value = 1.22, }, }, },",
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


def write(folder=OUT):
    folder = Path(folder)
    transitions = folder / "Transitions"
    effects = folder / "Effects"
    transitions.mkdir(parents=True, exist_ok=True)
    effects.mkdir(parents=True, exist_ok=True)
    written = []
    files = [(transitions / f"AEP Swoosh {name}.setting", swoosh(name)) for name in SWOOSHES]
    files += [(transitions / f"AEP Whip {name}.setting", whip(name)) for name in WHIPS]
    files += [
        (transitions / "AEP Flash.setting", flash()),
        (transitions / "AEP Impact.setting", impact()),
        (transitions / "AEP Zoom Through.setting", zoom_through()),
        (transitions / "AEP Light Leak.setting", light_leak()),
    ]
    files += [(effects / f"AEP {name}.setting", grade(name, *values)) for name, values in GRADES.items()]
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
