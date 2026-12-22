"""Look through each clip and cache a timed story of what happens on screen."""
import json
import subprocess
from pathlib import Path

from .library import DEFAULT, load, lookup, save
from .media import ffmpeg_run

STORY = 1


def times_for(seconds):
    if seconds <= 1.2:
        count = 3
    elif seconds <= 4:
        count = 5
    elif seconds <= 10:
        count = 6
    else:
        count = 8
    return [round(min(seconds - 0.05, max(0.04, seconds * (i + 0.5) / count)), 2) for i in range(count)]


def handle_times(card, seconds):
    """Prefer cut-handle frames so vision sees the moments we may actually join on."""
    handles = (card or {}).get("handles") or []
    times = []
    for item in handles:
        if item.get("role") not in {"enter", "peak", "impact", "exit"}:
            continue
        when = round(min(seconds - 0.05, max(0.04, float(item.get("t", 0)))), 2)
        if not times or when > times[-1] + 0.12:
            times.append(when)
    if len(times) >= 2:
        if len(times) > 8:
            step = (len(times) - 1) / 7
            times = [times[round(i * step)] for i in range(8)]
        return times
    return times_for(seconds)


def grab_jpeg(tool, source, when, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_run(
        [str(tool), "-nostdin", "-y", "-v", "error", "-ss", f"{max(0, when):.3f}",
         "-i", str(source), "-frames:v", "1", "-vf", "scale=320:180:force_original_aspect_ratio=decrease,"
         "pad=320:180:(ow-iw)/2:(oh-ih)/2", "-q:v", "4", str(dest)],
        check=True, timeout=30)
    return dest


def tile(tool, frames, dest):
    dest = Path(dest)
    if len(frames) == 1:
        dest.write_bytes(Path(frames[0]).read_bytes())
        return dest
    args = [str(tool), "-nostdin", "-y", "-v", "error"]
    for frame in frames:
        args += ["-i", str(frame)]
    n = len(frames)
    if n <= 4:
        layout = "".join(f"[{i}]" for i in range(n)) + f"hstack={n}"
        args += ["-filter_complex", layout, "-q:v", "4", str(dest)]
    else:
        top = (n + 1) // 2
        bottom = n - top
        parts = ["".join(f"[{i}]" for i in range(top)) + f"hstack={top}[top]"]
        if bottom == 1:
            parts.append(f"[{top}]pad=320*{top}:180:(ow-iw)/2:0[bot]")
        else:
            parts.append("".join(f"[{i}]" for i in range(top, n)) + f"hstack={bottom}[bot]")
            if bottom < top:
                parts[-1] = ("".join(f"[{i}]" for i in range(top, n))
                             + f"hstack={bottom},pad=320*{top}:180:(ow-iw)/2:0[bot]")
        parts.append("[top][bot]vstack")
        args += ["-filter_complex", ";".join(parts), "-q:v", "4", str(dest)]
    ffmpeg_run(args, check=True, timeout=30)
    return dest


def local_moments(track):
    samples = track.get("samples") or []
    seconds = track.get("seconds") or 0
    if not samples:
        return [{"t": 0.0, "end": round(seconds, 2), "action": "single shot",
                 "role": "setup", "intensity": 0.3}]
    cuts = [0.0]
    for prev, item in zip(samples, samples[1:]):
        jump = item["move"]["mag"]
        if jump >= 18 or abs(item["look"]["y"] - prev["look"]["y"]) >= 28:
            cuts.append(item["t"])
    cuts.append(seconds)
    moments = []
    for start, end in zip(cuts, cuts[1:]):
        window = [item for item in samples if start <= item["t"] < end] or samples
        mag = sum(item["move"]["mag"] for item in window) / len(window)
        dx = sum(item["move"].get("dx", 0) for item in window)
        dy = sum(item["move"].get("dy", 0) for item in window)
        if abs(dx) < 2 and abs(dy) < 2:
            way = "holding"
        elif abs(dx) >= abs(dy):
            way = "moving right" if dx > 0 else "moving left"
        else:
            way = "moving up" if dy < 0 else "moving down"
        role = "payoff" if mag >= 16 else "build" if mag >= 8 else "setup"
        moments.append({
            "t": round(start, 2), "end": round(max(end, start + 0.2), 2),
            "action": f"{role}, {way}",
            "role": role, "intensity": round(min(1.0, mag / 24), 2),
        })
        if len(moments) >= 6:
            moments[-1]["end"] = round(seconds, 2)
            break
    return moments


def cache_path(clip_path):
    entry = lookup(clip_path)
    if not entry:
        return None
    return Path(DEFAULT) / entry["id"] / "story.json"


def load_story(clip_path):
    path = cache_path(clip_path)
    if not path or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("schema") != STORY or not data.get("moments"):
        return None
    source = Path(clip_path)
    if source.is_file() and data.get("size") not in (None, source.stat().st_size):
        return None
    return data


def save_story(clip_path, story):
    path = cache_path(clip_path)
    if not path:
        return story
    source = Path(clip_path)
    stamp = source.stat()
    payload = {"schema": STORY, "size": stamp.st_size, "mtime": round(stamp.st_mtime, 3), **story}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    entry = lookup(clip_path)
    if entry and story.get("about"):
        entry["about"] = story["about"]
        entry["moments"] = story.get("moments", [])
        if story.get("about") and story["about"] not in entry.get("description", ""):
            entry["description"] = (story["about"] + " " + entry.get("description", "")).strip()
        try:
            catalog = load(DEFAULT)
            catalog.setdefault("clips", {})[entry["id"]] = {**catalog["clips"].get(entry["id"], {}), **{
                "about": entry.get("about", ""), "moments": entry.get("moments", []),
                "description": entry.get("description", ""),
            }}
            save(DEFAULT, catalog)
        except (OSError, json.JSONDecodeError, KeyError):
            pass
    return payload


def sheet_for(tool, clip, dest, stamps=None):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    stamps = list(stamps or times_for(clip.frames / clip.fps))
    frames = []
    for i, when in enumerate(stamps):
        frames.append(grab_jpeg(tool, clip.path, when, dest / f"f{i:02d}.jpg"))
    sheet = tile(tool, frames, dest / "sheet.jpg")
    for frame in frames:
        Path(frame).unlink(missing_ok=True)
    return sheet, stamps


def parse_watch(text):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        start, end = text.find("["), text.rfind("]")
        if start < 0 or end < 0:
            raise ValueError("Clip watch did not return JSON.")
        data = json.loads(text[start:end + 1])
        return data if isinstance(data, list) else data.get("clips", [])
    data = json.loads(text[start:end + 1])
    if isinstance(data, list):
        return data
    return data.get("clips") or data.get("stories") or []


def watch_clips(tool, clips, tracks, work, see=None):
    """Return a story dict per clip. Vision is used when a caller is provided."""
    work = Path(work)
    stories = []
    pending = []
    for index, (clip, track) in enumerate(zip(clips, tracks), 1):
        cached = load_story(clip.path)
        if cached and (cached.get("source") == "vision" or not see):
            stories.append({"clip": index, **cached, "_cached": True})
            continue
        local = {
            "about": (cached or {}).get("about", ""),
            "moments": (cached or {}).get("moments") or local_moments(track),
            "source": "local",
        }
        stamps = handle_times(track.get("card"), track["seconds"])
        sheet = None
        if tool and see:
            try:
                sheet, stamps = sheet_for(tool, clip, work / f"clip-{index:02d}", stamps)
            except (OSError, subprocess.SubprocessError, ValueError):
                sheet = None
        stories.append({"clip": index, **local, "sheet": str(sheet) if sheet else "", "stamps": stamps})
        if sheet:
            pending.append(len(stories) - 1)
    if see and pending:
        for offset in range(0, len(pending), 5):
            batch = pending[offset:offset + 5]
            images = [Path(stories[i]["sheet"]).read_bytes() for i in batch]
            labels = [{"clip": stories[i]["clip"], "seconds": tracks[stories[i]["clip"] - 1]["seconds"],
                       "stamps": stories[i]["stamps"]} for i in batch]
            try:
                raw = see(images, labels)
                parsed = parse_watch(raw)
            except (ValueError, OSError, TypeError, json.JSONDecodeError):
                parsed = []
            by_clip = {}
            for item in parsed:
                try:
                    by_clip[int(item.get("clip"))] = item
                except (TypeError, ValueError, AttributeError):
                    continue
            for i in batch:
                found = by_clip.get(stories[i]["clip"])
                if not found:
                    continue
                moments = []
                for moment in found.get("moments") or []:
                    try:
                        moments.append({
                            "t": round(float(moment.get("t", 0)), 2),
                            "end": round(float(moment.get("end", moment.get("t", 0) + 0.4)), 2),
                            "action": str(moment.get("action", ""))[:180],
                            "role": str(moment.get("role", "build")),
                            "intensity": round(float(moment.get("intensity", 0.5)), 2),
                        })
                    except (TypeError, ValueError):
                        continue
                story = {
                    "about": str(found.get("about") or found.get("story") or "")[:280],
                    "cast": str(found.get("cast") or "")[:120],
                    "moments": moments or stories[i]["moments"],
                    "source": "vision",
                }
                save_story(clips[stories[i]["clip"] - 1].path, story)
                stories[i].update(story)
    for i, story in enumerate(stories):
        was_cached = story.pop("_cached", False)
        if not was_cached and story.get("source") != "vision":
            save_story(clips[i].path, {k: story[k] for k in ("about", "moments", "source") if k in story})
        story.pop("sheet", None)
        story.pop("stamps", None)
        story.pop("schema", None)
        story.pop("size", None)
        story.pop("mtime", None)
    return stories
