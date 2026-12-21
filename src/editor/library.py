"""Persistent clip library: converted media, thumbnails, and a JSON description of each clip."""
import json
import subprocess
import zlib
from pathlib import Path

from .edit import Clip
from .eye import describe, grab, motion
from .media import check_size, ffmpeg, prepare

DEFAULT = Path.home() / "Documents" / "animeeditorplus_projects" / "_library"
SCHEMA = 4


def clip_id(path):
    return f"{zlib.crc32(str(Path(path).resolve()).encode()):08x}"


def stamp(path):
    info = Path(path).stat()
    return {"size": info.st_size, "mtime": round(info.st_mtime, 3)}


def catalog_path(root):
    return Path(root) / "catalog.json"


def load(root):
    path = catalog_path(root)
    if not path.is_file():
        return {"clips": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"clips": {}}
    data.setdefault("clips", {})
    return data


def save(root, catalog):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    catalog_path(root).write_text(json.dumps(catalog, indent=2), encoding="utf-8")


def folder(root, ident):
    dest = Path(root) / "clips" / ident
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def fresh(entry, source):
    if not entry:
        return False
    mark = stamp(source)
    prepared = Path(entry.get("prepared", ""))
    return (entry.get("size") == mark["size"] and entry.get("mtime") == mark["mtime"]
            and entry.get("schema") == SCHEMA and prepared.is_file())


def pace(motion_level):
    if motion_level >= 18:
        return "fast action"
    if motion_level >= 8:
        return "steady motion"
    return "mostly still"


def travel(dx, dy, mag):
    if mag < 6 or (abs(dx) < 0.55 and abs(dy) < 0.55):
        return "holds"
    if abs(dx) >= abs(dy):
        return "left-to-right" if dx > 0 else "right-to-left"
    return "upward" if dy < 0 else "downward"


def shot_scale(look):
    if look["contrast"] >= 42:
        return "close-up"
    if look["contrast"] >= 26:
        return "medium shot"
    return "wide shot"


def camera_angle(look):
    if look["cy"] < 0.38:
        return "low angle"
    if look["cy"] > 0.62:
        return "high angle"
    return "eye level"


def subject_side(look):
    if look["cx"] < 0.38:
        return "subject left"
    if look["cx"] > 0.62:
        return "subject right"
    return "subject centered"


def framing(look):
    return f"{shot_scale(look)}, {camera_angle(look)}, {subject_side(look)}"


def camera_move(samples):
    looks = [item["look"] for item in samples]
    dx = looks[-1]["cx"] - looks[0]["cx"]
    dy = looks[-1]["cy"] - looks[0]["cy"]
    scale = looks[-1]["contrast"] - looks[0]["contrast"]
    parts = []
    if abs(dx) >= 0.08:
        parts.append("pans right" if dx > 0 else "pans left")
    if abs(dy) >= 0.08:
        parts.append("tilts down" if dy > 0 else "tilts up")
    if scale >= 6:
        parts.append("pushes in")
    elif scale <= -6:
        parts.append("pulls out")
    return ", ".join(parts) if parts else "locked"


def average_move(samples):
    moves = [item["move"] for item in samples if item["move"]["mag"] or item["move"]["dx"] or item["move"]["dy"]]
    if not moves:
        return {"dx": 0, "dy": 0, "mag": 0}
    n = len(moves)
    return {"dx": sum(item["dx"] for item in moves) / n,
            "dy": sum(item["dy"] for item in moves) / n,
            "mag": sum(item["mag"] for item in moves) / n}


def summarize(clip, samples):
    seconds = clip.frames / clip.fps
    empty = {"dx": 0, "dy": 0, "mag": 0}
    if not samples:
        return {
            "text": f"{seconds:.1f}s, {clip.width}×{clip.height}, {clip.fps:.2f} fps.",
            "motion": 0, "dx": 0, "dy": 0, "enter": "holds", "exit": "holds",
            "shot": "", "angle": "", "side": "", "camera": "", "impact": False, "samples": [],
        }
    whole = average_move(samples[1:] or samples)
    head_n = max(1, len(samples) // 3)
    enter = average_move(samples[1:head_n + 1] or samples[:1])
    exit_move = average_move(samples[-head_n:] or samples[-1:])
    head, tail = samples[0]["look"], samples[-1]["look"]
    enter_dir = travel(enter["dx"], enter["dy"], enter["mag"])
    exit_dir = travel(exit_move["dx"], exit_move["dy"], exit_move["mag"])
    impact = exit_move["mag"] >= max(14, whole["mag"] * 1.25)
    camera = camera_move(samples)
    text = (f"{seconds:.1f}s. {framing(head).capitalize()} opening, {framing(tail)} ending. "
            f"{pace(whole['mag']).capitalize()}: "
            f"{'opens holding' if enter_dir == 'holds' else 'enters ' + enter_dir}, "
            f"{'ends holding' if exit_dir == 'holds' else 'exits ' + exit_dir}. "
            f"{'Locked camera' if camera == 'locked' else 'Camera ' + camera}."
            + (" Ends on an impact." if impact else ""))
    slim = [{"t": item["t"], "look": {k: round(item["look"][k], 3) for k in item["look"]},
             "move": item["move"]} for item in samples]
    return {
        "text": text, "motion": round(whole["mag"], 2),
        "dx": round(whole["dx"], 2), "dy": round(whole["dy"], 2),
        "enter": enter_dir, "exit": exit_dir, "enter_move": enter, "exit_move": exit_move,
        "shot": shot_scale(head), "angle": camera_angle(head), "side": subject_side(head),
        "camera": camera, "impact": impact, "samples": slim,
    }


def sample(tool, clip, probe):
    seconds = clip.frames / clip.fps
    samples, prev, t = [], None, 0.08
    while t < seconds - 0.05:
        raw = grab(tool, clip.path, t, probe)
        samples.append({"t": round(t, 2), "look": describe(raw),
                        "move": motion(prev, raw) if prev else {"dx": 0, "dy": 0, "mag": 0, "sad": 0}})
        prev = raw
        t += 0.7
    if not samples:
        raw = grab(tool, clip.path, 0, probe)
        samples.append({"t": 0.0, "look": describe(raw), "move": {"dx": 0, "dy": 0, "mag": 0, "sad": 0}})
    return samples


def thumbnail(tool, clip, dest):
    subprocess.run(
        [str(tool), "-nostdin", "-y", "-v", "error", "-ss", f"{min(0.4, clip.frames / clip.fps / 3):.3f}",
         "-i", str(clip.path), "-frames:v", "1", "-vf", "scale=320:-2", "-update", "1", str(dest)],
        check=True, timeout=30)


def describe_clip(root, source, clip):
    ident = clip_id(source)
    dest = folder(root, ident)
    tool = ffmpeg()
    info = summarize(clip, [])
    thumb = dest / "thumb.jpg"
    if tool:
        try:
            info = summarize(clip, sample(tool, clip, dest / "probe.rgb"))
            thumbnail(tool, clip, thumb)
        except (OSError, subprocess.SubprocessError, ValueError):
            info = summarize(clip, [])
        (dest / "probe.rgb").unlink(missing_ok=True)
    (dest / "describe.json").write_text(json.dumps({
        "id": ident, "source": str(Path(source).resolve()), "prepared": str(clip.path),
        "name": Path(source).name, "width": clip.width, "height": clip.height,
        "frames": clip.frames, "fps": clip.fps, **info,
    }, indent=2), encoding="utf-8")
    return info, thumb if thumb.is_file() else None


def admit(path, allow_low=False, root=None):
    """Reuse a cached conversion and description when the source file has not changed."""
    path = Path(path)
    root = Path(root or DEFAULT)
    catalog = load(root)
    ident = clip_id(path)
    entry = catalog["clips"].get(ident)
    if fresh(entry, path):
        clip = Clip(Path(entry["prepared"]), entry["width"], entry["height"],
                    entry["frames"], entry["fps"], entry.get("motion", 0))
        check_size(clip.width, clip.height, allow_low)
        return clip, entry
    prepared = Path(entry["prepared"]) if entry and Path(entry.get("prepared", "")).is_file() else None
    same_file = entry and entry.get("size") == stamp(path)["size"] and entry.get("mtime") == stamp(path)["mtime"]
    clip = (Clip(prepared, entry["width"], entry["height"], entry["frames"], entry["fps"])
            if same_file and prepared else prepare(path, folder(root, ident), allow_low))
    check_size(clip.width, clip.height, allow_low)
    info, thumb = describe_clip(root, path, clip)
    entry = {
        "id": ident, "schema": SCHEMA, "source": str(path.resolve()), "name": path.name,
        "prepared": str(clip.path), **stamp(path),
        "width": clip.width, "height": clip.height, "frames": clip.frames, "fps": clip.fps,
        "seconds": round(clip.frames / clip.fps, 3),
        "description": info["text"], "motion": info["motion"],
        "dx": info["dx"], "dy": info["dy"],
        "enter": info["enter"], "exit": info["exit"],
        "shot": info["shot"], "angle": info["angle"], "side": info["side"],
        "camera": info["camera"], "impact": info["impact"],
        "thumb": str(thumb) if thumb else "",
    }
    catalog["clips"][ident] = entry
    save(root, catalog)
    return clip, entry


def lookup(path, root=None):
    path = Path(path).resolve()
    catalog = load(root or DEFAULT)
    entry = catalog["clips"].get(clip_id(path))
    if entry and Path(entry.get("source", "")).is_file() and fresh(entry, entry["source"]):
        return entry
    for entry in catalog["clips"].values():
        prepared = Path(entry.get("prepared", ""))
        source = Path(entry.get("source", ""))
        if prepared.resolve() == path and source.is_file() and fresh(entry, source):
            return entry
    return None
