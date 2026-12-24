"""Persistent clip library: one folder per clip, with its description and embedding."""
import copy
import json
import shutil
import subprocess
import zlib
from pathlib import Path

from .edit import Clip
from .eye import W, H, describe, grab, motion
from .media import VIDEO, check_size, ffmpeg, ffmpeg_run, ffmpeg_stream_frames, prepare
from .paths import FOOTAGE, LIBRARY, ROOT, UPLOADS

_INDEX_CACHE = {}
_FOOTAGE_MARKS = {}

DEFAULT = LIBRARY
SCHEMA = 4
# Drawings and layout sheets, not finished animation.
UNFINISHED = {"genga", "production_materials"}


def unfinished(tags):
    if isinstance(tags, str):
        tags = tags.split()
    return bool(UNFINISHED.intersection(str(tag) for tag in (tags or []) if tag))


def clip_id(path):
    return f"{zlib.crc32(str(Path(path).resolve()).encode()):08x}"


def stamp(path):
    info = Path(path).stat()
    return {"size": info.st_size, "mtime": round(info.st_mtime, 3)}


def fingerprint(path):
    """Identify a clip by size and the head/tail bytes, independent of filename."""
    path = Path(path)
    size = path.stat().st_size
    crc = 0
    with path.open("rb") as source:
        crc = zlib.crc32(source.read(256 * 1024), crc)
        if size > 512 * 1024:
            source.seek(max(0, size - 256 * 1024))
            crc = zlib.crc32(source.read(256 * 1024), crc)
    return f"{size:x}-{crc:08x}"


def hashed_name(name):
    stem = Path(name).stem.lower()
    return len(stem) >= 16 and all(c in "0123456789abcdef" for c in stem)


def entry_paths(entry):
    paths = [entry.get("source"), entry.get("prepared"), *(entry.get("aliases") or [])]
    found = []
    for item in paths:
        if not item:
            continue
        path = Path(item)
        if path not in found:
            found.append(path)
    return found


def find_fingerprint(catalog, mark):
    for entry in catalog["clips"].values():
        current = entry.get("fingerprint")
        if not current:
            for path in entry_paths(entry):
                if path.is_file():
                    current = fingerprint(path)
                    entry["fingerprint"] = current
                    break
        if current == mark:
            return entry
    return None


def catalog_path(root):
    return Path(root) / "index.json"


def load(root):
    path = catalog_path(root)
    try:
        if not path.is_file():
            return {"clips": {}}
        stat = path.stat()
    except OSError:
        return {"clips": {}}
    key = str(path.resolve())
    stamp_key = (stat.st_mtime_ns, stat.st_size)
    cached = _INDEX_CACHE.get(key)
    if cached and cached[0] == stamp_key:
        return copy.deepcopy(cached[1])
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"clips": {}}
    data.setdefault("clips", {})
    _INDEX_CACHE[key] = (stamp_key, copy.deepcopy(data))
    return data


def save(root, catalog):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = catalog_path(root)
    path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    try:
        stat = path.stat()
        _INDEX_CACHE[str(path.resolve())] = ((stat.st_mtime_ns, stat.st_size), copy.deepcopy(catalog))
    except OSError:
        _INDEX_CACHE.pop(str(path.resolve()), None)


def folder(root, ident):
    dest = Path(root) / ident
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def embed_path(root, entry):
    if not entry or not entry.get("id"):
        return None
    return Path(root) / entry["id"] / "embed.json"


def media_path(entry):
    prepared = Path((entry or {}).get("prepared") or "")
    if prepared.is_file():
        return prepared
    source = Path((entry or {}).get("source") or "")
    return source if source.is_file() else None


def _tag_values(value):
    if isinstance(value, str):
        return [tag for tag in value.split() if tag]
    if isinstance(value, list):
        return [str(tag) for tag in value if tag]
    return []


def clip_tags(root, entry):
    """Tags from the catalog, the embedding file, or the Sakuga sidecar. Embeddings are optional."""
    tags = _tag_values((entry or {}).get("tags"))
    if tags:
        return tags
    path = embed_path(root, entry)
    if path and path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = None
        if data and data.get("tags"):
            return _tag_values(data.get("tags"))
    source = Path((entry or {}).get("source") or "")
    sidecar = source.with_suffix(".json") if source.suffix else None
    if sidecar and sidecar.is_file():
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if data.get("model") in ("clip-vit-b-32", "ViT-B-32/openai", "ViT-B-16/openai", "ViT-L-14/openai"):
            return []
        return _tag_values(data.get("tags"))
    return []


def skip_reason(root, entry):
    """Why a library clip cannot be loaded. Empty when the clip is ready to reuse."""
    label = (entry or {}).get("name") or (entry or {}).get("id") or "clip"
    if not entry:
        return f"{label}: missing file"
    if unfinished(clip_tags(root, entry)):
        return f"{label}: unfinished production material"
    if not entry.get("description"):
        return f"{label}: not described"
    if media_path(entry) is None:
        return f"{label}: missing file"
    source = Path(entry.get("source") or "")
    try:
        if source.is_file() and entry.get("size") not in (None, source.stat().st_size):
            return f"{label}: source size changed"
    except OSError:
        return f"{label}: missing file"
    return ""


def is_ready(root, entry):
    """A clip is ready when it has a description and a playable file. Embeddings are optional."""
    return not skip_reason(root, entry)


def ready(root=None):
    root = Path(root or DEFAULT)
    return [entry for entry in load(root)["clips"].values() if is_ready(root, entry)]


def _entry_rank(entry, footage=None, root=None):
    source = Path((entry or {}).get("source") or "")
    footage_hit = 0
    try:
        footage_hit = 1 if footage and source.is_file() and under(source, footage) else 0
    except OSError:
        footage_hit = 0
    playable = 1 if media_path(entry) else 0
    described = 1 if (entry or {}).get("description") else 0
    caches = 0
    if root and (entry or {}).get("id"):
        folder = Path(root) / entry["id"]
        for name in ("describe.json", "handles.json", "motion.json", "story.json", "embed.json"):
            if (folder / name).is_file():
                caches += 1
    return (footage_hit, playable, described, caches)


def ready_report(root=None, footage=None):
    """Playable described clips, plus a reason for each clip that was left out."""
    root = Path(root or DEFAULT)
    footage = Path(footage) if footage else None
    found, skipped = [], []
    chosen = {}
    leftovers = []
    for entry in load(root)["clips"].values():
        mark = entry.get("fingerprint")
        if not mark:
            leftovers.append(entry)
            continue
        current = chosen.get(mark)
        if current is None or _entry_rank(entry, footage, root) > _entry_rank(current, footage, root):
            if current is not None:
                leftovers.append(current)
            chosen[mark] = entry
        else:
            leftovers.append(entry)
    for entry in list(chosen.values()) + leftovers:
        reason = skip_reason(root, entry)
        if reason:
            skipped.append(reason)
            continue
        mark = entry.get("fingerprint")
        if mark and chosen.get(mark) is not entry:
            continue
        found.append(entry)
    return found, skipped


def fresh(entry, source):
    """Reuse a description when the source still has the same size. A copied file keeps it."""
    if not entry or entry.get("schema") != SCHEMA:
        return False
    prepared = Path(entry.get("prepared", ""))
    try:
        size = Path(source).stat().st_size
    except OSError:
        return False
    return entry.get("size") == size and prepared.is_file()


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
    """Sample a clip every ~0.7s using one FFmpeg stream instead of one process per frame."""
    seconds = clip.frames / clip.fps
    step = 0.7
    max_frames = max(2, int(seconds / step) + 4)
    samples, prev = [], None
    frame_size = W * H * 3
    stream = ffmpeg_stream_frames(
        [str(tool), "-nostdin", "-v", "error", "-i", str(clip.path),
         "-vf", f"fps=1/{step:.2f},scale={W}:{H}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        frame_size, timeout=180, max_frames=max_frames,
    )
    for index, raw in enumerate(stream):
        when = min(max(0.0, seconds - 0.05), round(index * step, 2))
        samples.append({"t": round(when, 2), "look": describe(raw),
                        "move": motion(prev, raw) if prev else {"dx": 0, "dy": 0, "mag": 0, "sad": 0}})
        prev = raw
    if not samples:
        raw = grab(tool, clip.path, 0, probe)
        samples.append({"t": 0.0, "look": describe(raw), "move": {"dx": 0, "dy": 0, "mag": 0, "sad": 0}})
    return samples


def thumbnail(tool, clip, dest):
    ffmpeg_run(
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


def remember(entry, path, name, mark):
    aliases = [str(Path(item).resolve()) for item in entry.get("aliases") or []]
    resolved = str(Path(path).resolve())
    if resolved not in aliases and resolved != entry.get("source"):
        aliases.append(resolved)
    names = list(entry.get("names") or [])
    label = name or Path(path).name
    if label and label not in names:
        names.append(label)
    current = entry.get("name") or label
    if hashed_name(current) and label and not hashed_name(label):
        current = label
    entry.update(fingerprint=mark, aliases=aliases, names=names, name=current)
    return entry


def reuse(entry, allow_low):
    prepared = Path(entry["prepared"])
    clip = Clip(prepared, entry["width"], entry["height"],
                entry["frames"], entry["fps"], entry.get("motion", 0))
    check_size(clip.width, clip.height, allow_low)
    return clip, entry


def admit(path, allow_low=False, root=None, name=None):
    """Reuse a cached conversion and description when the source file has not changed."""
    path = Path(path)
    root = Path(root or DEFAULT)
    catalog = load(root)
    ident = clip_id(path)
    mark = fingerprint(path)
    label = name or path.name
    entry = catalog["clips"].get(ident) or find_fingerprint(catalog, mark)
    if entry and Path(entry.get("prepared", "")).is_file() and entry.get("schema") == SCHEMA:
        same_source = Path(entry.get("source", "")).resolve() == path.resolve()
        stored = entry.get("fingerprint")
        if not stored:
            for candidate in entry_paths(entry):
                if candidate.is_file():
                    stored = fingerprint(candidate)
                    break
        if (same_source and fresh(entry, path)) or (not same_source and stored == mark):
            before = dict(entry)
            remember(entry, path, label, mark)
            if entry != before:
                catalog["clips"][entry["id"]] = entry
                save(root, catalog)
            clip, stored_entry = reuse(entry, allow_low)
            shown = dict(stored_entry)
            shown["reused"] = True
            return clip, shown
    if entry and entry.get("id"):
        ident = entry["id"]
    prepared = Path(entry["prepared"]) if entry and Path(entry.get("prepared", "")).is_file() else None
    same_file = bool(entry and prepared and entry.get("size") == stamp(path)["size"])
    clip = (Clip(prepared, entry["width"], entry["height"], entry["frames"], entry["fps"])
            if same_file and prepared else prepare(path, folder(root, ident), allow_low))
    check_size(clip.width, clip.height, allow_low)
    info, thumb = describe_clip(root, path, clip)
    entry = {
        "id": ident, "schema": SCHEMA, "source": str(path.resolve()), "name": label,
        "names": [label], "aliases": [str(path.resolve())], "fingerprint": mark,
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


def take(path, allow_low=False, root=None, name=None):
    """Use a stored description and embedding when the source file has not changed."""
    path = Path(path)
    root = Path(root or DEFAULT)
    entry = lookup(path, root)
    source = Path((entry or {}).get("source") or "")
    try:
        unchanged = bool(entry) and source.is_file() and entry.get("size") == source.stat().st_size
    except OSError:
        unchanged = False
    if unchanged and is_ready(root, entry):
        return reuse(entry, True)
    return admit(path, allow_low, root, name)


def lookup(path, root=None):
    path = Path(path).resolve()
    catalog = load(root or DEFAULT)
    entry = catalog["clips"].get(clip_id(path))
    if entry and Path(entry.get("prepared", "")).is_file():
        source = Path(entry.get("source", ""))
        if source.is_file() and fresh(entry, source):
            return entry
        if Path(entry.get("prepared", "")).is_file():
            return entry
    for entry in catalog["clips"].values():
        if any(item.exists() and item.resolve() == path for item in entry_paths(entry)):
            return entry
    if path.is_file():
        return find_fingerprint(catalog, fingerprint(path))
    return None


def safe_ident(ident):
    text = str(ident or "")
    return bool(text) and text not in {".", ".."} and "/" not in text and "\\" not in text and Path(text).name == text


def under(path, root):
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except (OSError, ValueError):
        return False


def _footage_stamp(footage):
    latest = 0
    count = 0
    total = 0
    footage = Path(footage)
    if not footage.is_dir():
        return (0, 0, 0)
    for path in footage.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in VIDEO:
            continue
        try:
            info = path.stat()
        except OSError:
            continue
        latest = max(latest, info.st_mtime_ns)
        count += 1
        total += info.st_size
    return (count, total, latest)


def footage_marks(footage=None):
    """Fingerprint every clip under footage/, preferring original names over hashed copies."""
    footage = Path(footage or FOOTAGE)
    key = str(footage.resolve()) if footage.exists() else str(footage)
    stamp = _footage_stamp(footage)
    cached = _FOOTAGE_MARKS.get(key)
    if cached and cached[0] == stamp:
        return cached[1]
    found = {}
    if footage.is_dir():
        for path in footage.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in VIDEO:
                continue
            try:
                mark = fingerprint(path)
            except OSError:
                continue
            current = found.get(mark)
            if current is None or (hashed_name(current.name) and not hashed_name(path.name)):
                found[mark] = path
    _FOOTAGE_MARKS[key] = (stamp, found)
    return found


def find_footage(path, footage=None):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        mark = fingerprint(path)
    except OSError:
        return None
    match = footage_marks(footage).get(mark)
    return match if match and match.is_file() else None


def footage_match_entry(entry, footage=None):
    footage = Path(footage or FOOTAGE)
    marks = footage_marks(footage)
    stored = (entry or {}).get("fingerprint")
    if stored and stored in marks and marks[stored].is_file():
        return marks[stored]
    for path in entry_paths(entry or {}):
        if not path.is_file():
            continue
        try:
            match = marks.get(fingerprint(path))
        except OSError:
            continue
        if match and match.is_file():
            return match
    return None


def _retarget(entry, new_path):
    new_path = Path(new_path).resolve()
    old_source = Path(entry.get("source") or "")
    old_prepared = Path(entry.get("prepared") or "")
    aliases = [str(Path(item).resolve()) for item in entry.get("aliases") or [] if item]
    for item in (old_source, old_prepared, new_path):
        try:
            resolved = str(Path(item).resolve())
        except OSError:
            continue
        if resolved and resolved not in aliases:
            aliases.append(resolved)
    entry["aliases"] = aliases
    entry["source"] = str(new_path)
    try:
        same_prepared = old_prepared and old_source and old_prepared.resolve() == old_source.resolve()
    except OSError:
        same_prepared = False
    if same_prepared or not old_prepared.is_file():
        entry["prepared"] = str(new_path)
    try:
        entry.update(stamp(new_path))
        entry["fingerprint"] = fingerprint(new_path)
    except OSError:
        pass
    return entry


def attach_footage(root, entry, footage=None):
    """Point a library record at the matching footage file when one exists."""
    if not entry or not entry.get("id"):
        return entry
    match = footage_match_entry(entry, footage)
    if not match:
        return entry
    root = Path(root or DEFAULT)
    catalog = load(root)
    stored = catalog["clips"].get(entry["id"]) or entry
    before = dict(stored)
    remember(stored, match, stored.get("name") or match.name, stored.get("fingerprint") or fingerprint(match))
    source = Path(stored.get("source") or "")
    if not source.is_file() or not under(source, footage or FOOTAGE):
        _retarget(stored, match)
    stored["set"] = match.parent.name
    if stored != before:
        catalog["clips"][stored["id"]] = stored
        save(root, catalog)
    entry.update(stored)
    return stored


def keep_upload(path, name, uploads=None):
    """Copy an upload into the durable uploads folder."""
    path = Path(path)
    uploads = Path(uploads or UPLOADS)
    uploads.mkdir(parents=True, exist_ok=True)
    mark = fingerprint(path)
    label = Path(name or path.name).name
    cleaned = "".join(ch if ch.isalnum() or ch in "._- []()" else "_" for ch in label).strip() or "clip.mp4"
    dest = uploads / f"{mark}-{cleaned}"
    if dest.is_file():
        try:
            if fingerprint(dest) == mark:
                return dest
        except OSError:
            pass
    if path.resolve() != dest.resolve():
        shutil.copy2(path, dest)
    return dest


def _scratch_source(path):
    parts = [part.lower() for part in Path(path).parts]
    return "media" in parts and ({"work", "_work"} & set(parts))


def bind_source(path, name, footage=None, uploads=None):
    """Use a footage original when the bytes match; otherwise keep a durable upload copy."""
    path = Path(path)
    match = find_footage(path, footage)
    if match:
        return match
    return keep_upload(path, name, uploads)


def stabilize(root, footage=None, uploads=None):
    """Relink library sources to footage sets, and move scratch copies into uploads/."""
    root = Path(root or DEFAULT)
    footage = Path(footage or FOOTAGE)
    uploads = Path(uploads or UPLOADS)
    catalog = load(root)
    changed = False
    for entry in catalog["clips"].values():
        before = json.dumps(entry, sort_keys=True)
        match = footage_match_entry(entry, footage)
        if match:
            remember(entry, match, entry.get("name") or match.name,
                     entry.get("fingerprint") or fingerprint(match))
            source = Path(entry.get("source") or "")
            if not source.is_file() or not under(source, footage):
                _retarget(entry, match)
            entry["set"] = match.parent.name
        else:
            source = Path(entry.get("source") or "")
            if source.is_file() and _scratch_source(source):
                kept = keep_upload(source, entry.get("name") or source.name, uploads)
                _retarget(entry, kept)
            elif not source.is_file():
                prepared = Path(entry.get("prepared") or "")
                if prepared.is_file() and _scratch_source(prepared):
                    kept = keep_upload(prepared, entry.get("name") or prepared.name, uploads)
                    _retarget(entry, kept)
        if json.dumps(entry, sort_keys=True) != before:
            catalog["clips"][entry["id"]] = entry
            changed = True
    best = {}
    for ident, entry in catalog["clips"].items():
        mark = entry.get("fingerprint")
        if not mark:
            continue
        current = best.get(mark)
        if current is None or _entry_rank(entry, footage, root) > _entry_rank(catalog["clips"][current], footage, root):
            best[mark] = ident
    for ident, entry in list(catalog["clips"].items()):
        mark = entry.get("fingerprint")
        if not mark or best.get(mark) == ident:
            continue
        catalog["clips"].pop(ident, None)
        cache = root / ident
        if cache.is_dir() and under(cache, root):
            shutil.rmtree(cache)
        changed = True
    live_sizes = {}
    for entry in catalog["clips"].values():
        if media_path(entry) is None:
            continue
        size = entry.get("size")
        if size:
            live_sizes.setdefault(size, []).append(entry)
    for ident, entry in list(catalog["clips"].items()):
        if media_path(entry) is not None:
            continue
        size = entry.get("size")
        if size and live_sizes.get(size):
            catalog["clips"].pop(ident, None)
            cache = root / ident
            if cache.is_dir() and under(cache, root):
                shutil.rmtree(cache)
            changed = True
    if changed:
        save(root, catalog)
    return catalog


def group_label(entry, footage=None):
    """Folder name used to group clips in the editor."""
    footage = Path(footage or FOOTAGE)
    for path in entry_paths(entry or {}):
        try:
            relative = path.resolve().relative_to(footage.resolve())
        except (OSError, ValueError):
            continue
        if relative.parts:
            return relative.parts[0]
    match = footage_match_entry(entry, footage)
    if match:
        return match.parent.name
    label = str((entry or {}).get("set") or "").strip()
    if label:
        return label
    source = Path((entry or {}).get("source") or "")
    parts = [part.lower() for part in source.parts]
    if (source.parent.name.lower() in {"media", "uploads"}
            or ("media" in parts and ({"work", "_work"} & set(parts)))
            or "uploads" in parts):
        return "Uploads"
    return source.parent.name or "Clips"


def _owned_roots(owned):
    roots = []
    for item in owned or ():
        if not item:
            continue
        path = Path(item)
        if path not in roots:
            roots.append(path)
    return roots


def _is_owned(path, roots):
    return any(under(path, root) for root in roots)


def _sidecar(path):
    path = Path(path)
    if path.suffix.lower() not in VIDEO:
        return None
    sidecar = path.with_suffix(".json")
    if sidecar.name.lower() == "manifest.json":
        return None
    return sidecar


def _drop_manifest(folder, names):
    path = Path(folder) / "manifest.json"
    if not path.is_file() or not names:
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    clips = data.get("clips")
    if not isinstance(clips, list):
        return
    kept = [item for item in clips if not (isinstance(item, dict) and item.get("file") in names)]
    if len(kept) == len(clips):
        return
    data["clips"] = kept
    data["count"] = len(kept)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _footage_matches(footage, mark):
    found = []
    footage = Path(footage) if footage else None
    if not mark or not footage or not footage.is_dir():
        return found
    for path in footage.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in VIDEO:
            continue
        try:
            if fingerprint(path) == mark:
                found.append(path)
        except OSError:
            continue
    return found


def forget(root, ident, owned=None, footage=None, extra=None):
    """Remove a clip from the library and delete every owned file that belongs to it.

    Source videos outside the owned roots are left in place. Library caches,
    converted copies, Sakuga sidecars, and owned footage or upload copies are
    removed so a later load cannot revive a half-deleted clip.
    """
    root = Path(root)
    ident = str(ident or "")
    if not safe_ident(ident):
        raise ValueError("That clip cannot be deleted.")
    catalog = load(root)
    entry = catalog["clips"].get(ident)
    if not entry:
        raise ValueError("That clip is not in the library.")
    roots = _owned_roots(owned or (ROOT,))
    footage = Path(footage) if footage else None
    if footage and not _is_owned(footage, roots):
        footage = None
    deleted, kept = [], []
    seen = set()

    def remember_path(path):
        path = Path(path)
        key = str(path)
        if key in seen:
            return None
        seen.add(key)
        return path

    candidates = list(entry_paths(entry))
    for item in extra or ():
        if item:
            candidates.append(Path(item))
    mark = entry.get("fingerprint")
    if not mark:
        for path in candidates:
            if path.is_file():
                try:
                    mark = fingerprint(path)
                    break
                except OSError:
                    continue
    candidates.extend(_footage_matches(footage, mark))
    thumbs = []
    thumb = Path(entry.get("thumb") or "")
    if thumb.name:
        thumbs.append(thumb)

    manifest_names = {}
    targets = []
    for path in candidates:
        path = remember_path(path)
        if path is None:
            continue
        targets.append(path)
        sidecar = _sidecar(path)
        if sidecar:
            targets.append(sidecar)
    for target in targets:
        target = remember_path(target) if str(target) not in seen else target
        if not target.exists():
            continue
        owned_file = _is_owned(target, roots) or (footage and under(target, footage))
        if owned_file:
            try:
                if target.is_file():
                    target.unlink()
                    deleted.append(str(target))
                    if target.suffix.lower() in VIDEO:
                        manifest_names.setdefault(target.parent, set()).add(target.name)
            except OSError as exc:
                raise ValueError(f"Could not delete {target.name}.") from exc
        elif target.suffix.lower() in VIDEO:
            kept.append(str(target))

    cache = root / ident
    if cache.is_dir() and under(cache, root):
        shutil.rmtree(cache)
        deleted.append(str(cache))

    remaining = {item.get("id"): item for item in catalog["clips"].values() if item.get("id") != ident}
    for thumb_path in thumbs:
        if not thumb_path.is_file() or not under(thumb_path, root):
            continue
        claimed = False
        for other in remaining.values():
            other_thumb = Path(other.get("thumb") or "")
            try:
                if other_thumb.resolve() == thumb_path.resolve():
                    claimed = True
                    break
            except OSError:
                continue
        if claimed:
            continue
        try:
            thumb_path.unlink()
            deleted.append(str(thumb_path))
        except OSError:
            pass
        parent = thumb_path.parent
        if parent.is_dir() and under(parent, root) and parent.name not in remaining and parent != root:
            if not any(parent.iterdir()):
                parent.rmdir()

    catalog["clips"].pop(ident, None)
    save(root, catalog)
    for folder, names in manifest_names.items():
        _drop_manifest(folder, names)
    return {"id": ident, "name": entry.get("name") or ident, "deleted": deleted, "kept": kept}
