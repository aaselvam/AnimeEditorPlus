"""Fusion transition templates for the Resolve Edit page (Effects > Fusion Transitions).

python -B -S -m src.resolve.presets          writes them to resolve_presets/
python -B -S -m src.resolve.presets install  also copies them into Resolve's user template folder
"""
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "resolve_presets" / "Transitions"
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


def path(name, start, end):
    """XYPath whose X/Y are driven 0..1 over the transition by Anim Curves (Scale/Offset)."""
    lines = [f"\t\t\t\t{name} = XYPath {{ ShowKeyPoints = false, DrawMode = \"ModifyOnly\", Inputs = {{"]
    for axis, a, b in (("X", start[0], end[0]), ("Y", start[1], end[1])):
        if a == b:
            lines.append(f"\t\t\t\t\t{axis} = Input {{ Value = {a}, }},")
        else:
            lines.append(f"\t\t\t\t\t{axis} = Input {{ SourceOp = \"{name}{axis}\", Source = \"Value\", }},")
    lines.append("\t\t\t\t}, },")
    for axis, a, b in (("X", start[0], end[0]), ("Y", start[1], end[1])):
        if a != b:
            lines.append(f"\t\t\t\t{name}{axis} = LUTLookup {{ Inputs = {{ "
                         f"Scale = Input {{ Value = {b - a}, }}, Offset = Input {{ Value = {a}, }}, }}, }},")
    return "\n".join(lines)


def swoosh(direction):
    out_end, in_start, angle = SWOOSHES[direction]
    tool = f"AEP_Swoosh{direction}"
    axis = "X" if angle == 0 else "Y"
    progress = f"abs(OutgoingMove.Center.{axis}-0.5)"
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
					Length = Input {{ Value = 0, Expression = "0.12*sin(pi*{progress})", }},
				}}, ViewInfo = OperatorInfo {{ Pos = {{ 220, 25 }} }}, }},
			}},
		}}
	}},
	ActiveTool = "{tool}"
}}
"""


def write(folder=OUT):
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for direction in SWOOSHES:
        dest = folder / f"AEP Swoosh {direction}.setting"
        dest.write_text(swoosh(direction), encoding="utf-8")
        written.append(dest)
    return written


def install():
    folder = templates() / "Edit" / "Transitions" / "AnimeEditorPlus"
    folder.mkdir(parents=True, exist_ok=True)
    return [Path(shutil.copy2(src, folder / src.name)) for src in write()]


if __name__ == "__main__":
    for item in (install() if sys.argv[1:] == ["install"] else write()):
        print(item)
