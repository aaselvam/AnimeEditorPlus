"""24 fps clip and shot dataclasses."""
from dataclasses import dataclass
from pathlib import Path

FPS = 24


@dataclass(frozen=True)
class Clip:
    path: Path
    width: int
    height: int
    frames: int
    fps: float
    motion: float = 0


@dataclass(frozen=True)
class Shot:
    clip: Clip
    start: int
    end: int
    source_in: int
    source_out: int
    punch: bool = False
    transition: str = "cut"
    fade: int = 0
    speed: float = 1.0
    speed_preset: str = "normal"
    speed_keyframes: tuple = ()
    effect: str = "none"
    composite: object = None
    layer: int = 1
    look: str = "native"
    framing: str = "full"
    interp: object = None
