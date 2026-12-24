"""24 fps clip and shot dataclasses and serialization helpers."""
from dataclasses import asdict, dataclass
from pathlib import Path

FPS = 24


def normalize_transform(transform):
    """Return a clean canonical transform dict or None for identity."""
    if not isinstance(transform, dict) or not transform:
        return None
    out = {}
    if transform.get("hflip"):
        out["hflip"] = True
    if transform.get("vflip"):
        out["vflip"] = True
    if transform.get("reverse"):
        out["reverse"] = True
    if transform.get("bounce_tail_s") is not None:
        try:
            b = float(transform["bounce_tail_s"])
            if b > 0.0:
                out["bounce_tail_s"] = round(b, 3)
        except (TypeError, ValueError):
            pass
    if transform.get("reframe_scale") is not None:
        try:
            s = max(1.0, min(1.38, float(transform["reframe_scale"])))
            if s > 1.001:
                half = 0.5 / s
                rx = max(half, min(1.0 - half, float(transform.get("reframe_x", 0.5))))
                ry = max(half, min(1.0 - half, float(transform.get("reframe_y", 0.5))))
                out["reframe_scale"] = round(s, 3)
                out["reframe_x"] = round(rx, 4)
                out["reframe_y"] = round(ry, 4)
                if transform.get("reframe_target"):
                    out["reframe_target"] = str(transform["reframe_target"])
        except (TypeError, ValueError):
            pass
    return out or None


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
    transform: dict | None = None
    transition_anchor_xy: object = None


def shot_to_dict(shot):
    """Serialize a Shot dataclass into a JSON-compatible dictionary."""
    data = asdict(shot)
    data["clip"] = {
        "path": str(shot.clip.path),
        "width": int(shot.clip.width),
        "height": int(shot.clip.height),
        "frames": int(shot.clip.frames),
        "fps": float(shot.clip.fps),
        "motion": float(shot.clip.motion),
    }
    data["speed_keyframes"] = [list(pair) for pair in (shot.speed_keyframes or ())]
    data["transform"] = normalize_transform(shot.transform)
    if isinstance(shot.transition_anchor_xy, (list, tuple)) and len(shot.transition_anchor_xy) == 2:
        data["transition_anchor_xy"] = [float(shot.transition_anchor_xy[0]), float(shot.transition_anchor_xy[1])]
    return data


def shot_from_dict(data, clip=None):
    """Deserialize a dictionary produced by shot_to_dict back into a Shot."""
    if clip is None:
        c = data["clip"]
        clip = c if isinstance(c, Clip) else Clip(
            path=Path(c["path"]),
            width=int(c["width"]),
            height=int(c["height"]),
            frames=int(c["frames"]),
            fps=float(c["fps"]),
            motion=float(c.get("motion", 0)),
        )
    kfs = tuple(tuple(pair) for pair in (data.get("speed_keyframes") or ()))
    return Shot(
        clip=clip,
        start=int(data["start"]),
        end=int(data["end"]),
        source_in=int(data["source_in"]),
        source_out=int(data["source_out"]),
        punch=bool(data.get("punch", False)),
        transition=str(data.get("transition") or "cut"),
        fade=int(data.get("fade", 0)),
        speed=float(data.get("speed", 1.0)),
        speed_preset=str(data.get("speed_preset") or "normal"),
        speed_keyframes=kfs,
        effect=str(data.get("effect") or "none"),
        composite=data.get("composite"),
        layer=int(data.get("layer", 1)),
        look=str(data.get("look") or "native"),
        framing=str(data.get("framing") or "full"),
        interp=data.get("interp"),
        transform=normalize_transform(data.get("transform")),
        transition_anchor_xy=data.get("transition_anchor_xy"),
    )
