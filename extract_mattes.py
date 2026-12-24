"""Offline hero-shot alpha mattes for behind-subject typography.

python extract_mattes.py work/<edit>
python extract_mattes.py --cuts work/<edit>/cuts.json --shot 2 --shot 7
python extract_mattes.py work/<edit> --clip 3

Selects only the top 2-5 hero shots from a build's cuts.json (never the whole
library) and writes compact 24 fps grayscale alpha-matte MP4s into
work/<edit>/mattes/ plus mattes/index.json.

The companion app stays stdlib-only. This optional tool needs rembg / ONNX:
    python -m pip install --user rembg onnxruntime
Anime foregrounds work best with the isnet-anime session.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.editor import media

HERO_MIN = 2
HERO_MAX = 5
MATTE_FPS = 24
MISSING_DEPS = (
    "Hero-shot matting needs rembg and onnxruntime (optional local ONNX).\n"
    "  python -m pip install --user rembg onnxruntime\n"
    "Anime cutouts: rembg session isnet-anime (falls back to the default u2net session).\n"
    "The AnimeEditor+ companion itself does not need these packages."
)


def load_cuts(path):
    """Load cuts.json as a list of shot dicts."""
    src = Path(path)
    data = json.loads(src.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        cuts = data.get("cuts") or data.get("plan") or data.get("shots") or []
        if isinstance(cuts, list):
            return cuts
    raise ValueError(f"No shot list found in {src}")


def _shot_duration(shot):
    if not isinstance(shot, dict):
        return 0.0
    if shot.get("until") is not None and shot.get("at") is not None:
        try:
            return max(0.0, float(shot["until"]) - float(shot["at"]))
        except (TypeError, ValueError):
            pass
    if shot.get("end") is not None and shot.get("start") is not None:
        try:
            return max(0.0, float(shot["end"]) - float(shot["start"]))
        except (TypeError, ValueError):
            pass
    excerpt = shot.get("excerpt") if isinstance(shot.get("excerpt"), dict) else {}
    try:
        return max(0.0, float(excerpt.get("dur") or shot.get("dur") or 0.0))
    except (TypeError, ValueError):
        return 0.0


def _shot_clip(shot):
    if not isinstance(shot, dict):
        return None
    if shot.get("clip") is not None:
        try:
            return int(shot["clip"])
        except (TypeError, ValueError):
            return None
    excerpt = shot.get("excerpt") if isinstance(shot.get("excerpt"), dict) else {}
    try:
        return int(excerpt.get("clip"))
    except (TypeError, ValueError):
        return None


def hero_score(shot, index, total):
    """Rank a planned shot for cutout treatment. Higher is more heroic."""
    dur = _shot_duration(shot)
    score = dur * 2.4
    mode = str(shot.get("phrase_mode") or "").lower()
    if mode in {"drop", "climax", "chorus"}:
        score += 3.2
    elif mode in {"build", "riser"}:
        score += 1.1
    action = str(shot.get("action_type") or "").lower()
    if any(token in action for token in ("sakuga", "impact", "hero", "close")):
        score += 1.6
    framing = str(shot.get("framing_class") or "").lower()
    if framing in {"close_up", "closeup", "portrait"}:
        score += 1.4
    if shot.get("anchor"):
        score += 1.2
    try:
        score += 0.8 * float(shot.get("beat") or 0.0)
    except (TypeError, ValueError):
        pass
    if shot.get("static_reaction") or shot.get("unreadable_dark"):
        score -= 2.0
    if index == 0 or index == total - 1:
        score += 0.35
    if dur < 0.45:
        score -= 1.5
    return score


def select_hero_shots(cuts, shot_indices=None, clip_ids=None, limit=HERO_MAX):
    """Pick 2-5 hero shots from a build. Never returns the whole library.

    ``cuts`` is a cuts.json list (or dict with ``cuts``). Explicit ``shot_indices``
    (0-based) or ``clip_ids`` (1-based clip numbers) override ranking, still
    capped at ``HERO_MAX``.
    """
    if isinstance(cuts, dict):
        cuts = cuts.get("cuts") or cuts.get("plan") or []
    shots = [item for item in (cuts or []) if isinstance(item, dict)]
    n = len(shots)
    cap = max(1, min(int(limit or HERO_MAX), HERO_MAX))
    if n == 0:
        return []

    if shot_indices:
        picked = []
        seen = set()
        for raw in shot_indices:
            try:
                idx = int(raw)
            except (TypeError, ValueError):
                continue
            if 0 <= idx < n and idx not in seen:
                picked.append(idx)
                seen.add(idx)
            if len(picked) >= cap:
                break
        return picked

    candidates = list(range(n))
    if clip_ids:
        wanted = set()
        for raw in clip_ids:
            try:
                wanted.add(int(raw))
            except (TypeError, ValueError):
                continue
        candidates = [i for i in candidates if _shot_clip(shots[i]) in wanted]
        if not candidates:
            return []

    ranked = sorted(
        candidates,
        key=lambda i: (hero_score(shots[i], i, n), _shot_duration(shots[i]), -i),
        reverse=True,
    )
    if clip_ids:
        take = min(cap, max(1, len(ranked)))
        if len(ranked) >= HERO_MIN:
            take = min(cap, max(HERO_MIN, min(len(ranked), cap)))
        return sorted(ranked[:take])

    if n <= HERO_MIN:
        return list(range(n))
    take = min(cap, max(HERO_MIN, min(HERO_MAX, n)))
    # Prefer 3 hero shots on a typical 60s edit, never more than 5.
    if n >= 12:
        take = min(cap, 4)
    if n >= 40:
        take = min(cap, 5)
    return sorted(ranked[:take])


def _load_segmenter():
    try:
        from rembg import new_session, remove
    except ImportError as exc:
        raise RuntimeError(MISSING_DEPS) from exc
    session = None
    for name in ("isnet-anime", "isnet-general-use", "u2net"):
        try:
            session = new_session(name)
            break
        except Exception:
            session = None
    return remove, session


def _rgb_to_png_bytes(rgb, width, height):
    """Encode an RGB24 frame as PNG using only the stdlib (plus rembg's decode path)."""
    import struct
    import zlib

    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = bytearray()
    stride = width * 3
    for y in range(height):
        raw.append(0)
        raw.extend(rgb[y * stride:(y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"".join([
        b"\x89PNG\r\n\x1a\n",
        chunk(b"IHDR", ihdr),
        chunk(b"IDAT", zlib.compress(bytes(raw), 6)),
        chunk(b"IEND", b""),
    ])


def _alpha_from_rgba(png_bytes, width, height):
    try:
        from PIL import Image
        import io
    except ImportError as exc:
        raise RuntimeError(MISSING_DEPS + "\nrembg needs Pillow to decode mattes.") from exc
    image = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    if image.size != (width, height):
        image = image.resize((width, height), Image.BILINEAR)
    return image.getchannel("A").tobytes()


def _probe_size(path):
    clip = media.inspect_mp4(path)
    return int(clip.width), int(clip.height)


def extract_shot_matte(ffmpeg, source, start, duration, dest, width=None, height=None):
    """Write a 24 fps grayscale alpha-matte MP4 for one hero window."""
    remove, session = _load_segmenter()
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    src_w, src_h = _probe_size(source)
    width = int(width or src_w) & ~1
    height = int(height or src_h) & ~1
    width = max(16, width)
    height = max(16, height)
    frames_n = max(1, int(round(float(duration) * MATTE_FPS)))
    argv = [
        str(ffmpeg), "-nostdin", "-v", "error",
        "-ss", f"{max(0.0, float(start)):.3f}",
        "-t", f"{max(0.04, float(duration)):.3f}",
        "-i", str(source),
        "-vf", f"fps={MATTE_FPS},scale={width}:{height}:flags=lanczos,setsar=1",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    frame_size = width * height * 3
    gray_frames = []
    for raw in media.ffmpeg_stream_frames(argv, frame_size, timeout=180, max_frames=frames_n + 2):
        png = _rgb_to_png_bytes(raw, width, height)
        kwargs = {"session": session} if session is not None else {}
        cut = remove(png, **kwargs)
        gray_frames.append(_alpha_from_rgba(cut, width, height))
        if len(gray_frames) >= frames_n:
            break
    if not gray_frames:
        raise RuntimeError(f"No frames decoded from {source}")
    while len(gray_frames) < frames_n:
        gray_frames.append(gray_frames[-1])

    encode = [
        str(ffmpeg), "-nostdin", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{width}x{height}", "-r", str(MATTE_FPS),
        "-i", "-",
        "-frames:v", str(frames_n),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        str(dest),
    ]
    proc = subprocess.Popen(
        encode, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        for gray in gray_frames:
            proc.stdin.write(gray)
        proc.stdin.close()
        err = proc.stderr.read() if proc.stderr else b""
        code = proc.wait(timeout=120)
    except Exception:
        proc.kill()
        raise
    if code != 0:
        raise RuntimeError(f"Matte encode failed: {err[-240:]!r}")
    return dest


def _resolve_work(target):
    path = Path(target)
    if path.is_file() and path.name == "cuts.json":
        return path.parent, path
    if path.is_dir():
        cuts = path / "cuts.json"
        if cuts.is_file():
            return path, cuts
    raise SystemExit(f"Need a build folder with cuts.json, got {target}")


def _clip_paths(work, explicit):
    if explicit:
        return [Path(p) for p in explicit]
    manifest = Path(work) / "resolve_manifest.json"
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        media_list = data.get("media") or []
        paths = []
        for item in media_list:
            if isinstance(item, dict) and item.get("path"):
                paths.append(Path(item["path"]))
            elif isinstance(item, str):
                paths.append(Path(item))
        if paths:
            return paths
    xml = Path(work) / "AnimeEditorPlus.xml"
    if xml.is_file():
        text = xml.read_text(encoding="utf-8", errors="replace")
        found = []
        for line in text.splitlines():
            if "<pathurl>" in line:
                url = line.split("<pathurl>", 1)[1].split("</pathurl>", 1)[0]
                url = url.replace("file://localhost/", "").replace("file://", "")
                found.append(Path(url))
        # Unique, preserve order
        out = []
        seen = set()
        for path in found:
            key = str(path)
            if key not in seen:
                seen.add(key)
                out.append(path)
        if out:
            return out
    return []


def extract_build_mattes(work, cuts_path=None, shot_indices=None, clip_ids=None,
                         clip_files=None, log=None):
    work = Path(work)
    cuts_path = Path(cuts_path) if cuts_path else work / "cuts.json"
    shots = load_cuts(cuts_path)
    chosen = select_hero_shots(shots, shot_indices=shot_indices, clip_ids=clip_ids)
    if log:
        log(f"Selected {len(chosen)} hero shot(s) from {len(shots)} planned cuts (never the whole library).")
    ffmpeg = media.ffmpeg()
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found.")
    sources = _clip_paths(work, clip_files)
    mattes_dir = work / "mattes"
    mattes_dir.mkdir(parents=True, exist_ok=True)
    index = {}
    for idx in chosen:
        shot = shots[idx]
        clip_no = _shot_clip(shot) or 1
        source = None
        if clip_files:
            files = [Path(p) for p in clip_files]
            if 1 <= clip_no <= len(files):
                source = files[clip_no - 1]
            elif len(files) == 1:
                source = files[0]
        elif sources:
            # Manifest media is unique files, not 1-based plan clip ids. Prefer
            # shot-rendered files when present, else the matching unique path.
            shot_mp4 = work / "shots" / f"shot-{idx:03d}.mp4"
            if shot_mp4.is_file():
                source = shot_mp4
            elif 1 <= clip_no <= len(sources):
                source = sources[clip_no - 1]
        else:
            shot_mp4 = work / "shots" / f"shot-{idx:03d}.mp4"
            if shot_mp4.is_file():
                source = shot_mp4
        if source is None or not Path(source).is_file():
            raise RuntimeError(
                f"Could not resolve footage for hero shot {idx} (clip {clip_no}). "
                "Pass --files clip1.mp4 clip2.mp4 ... or keep shots/shot-XXX.mp4 in the build."
            )
        excerpt_start = shot.get("in", shot.get("start", 0.0))
        if isinstance(shot.get("excerpt"), dict):
            excerpt_start = shot["excerpt"].get("start", excerpt_start)
        # Rendered shot files already start at frame 0 of the hero window.
        start = 0.0 if Path(source).name.startswith("shot-") else float(excerpt_start or 0.0)
        duration = _shot_duration(shot) or 1.0
        dest = mattes_dir / f"shot-{idx:03d}.mp4"
        if log:
            log(f"Matting hero shot {idx} ({duration:.2f}s) -> {dest.name}")
        extract_shot_matte(ffmpeg, source, start, duration, dest)
        index[str(idx)] = {
            "shot": idx,
            "clip": clip_no,
            "path": str(dest),
            "rel": f"mattes/{dest.name}",
            "fps": MATTE_FPS,
            "duration": round(duration, 3),
        }
    index_path = mattes_dir / "index.json"
    payload = {"schema": 1, "heroes": chosen, "mattes": index}
    index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser(description="Extract 2-5 hero-shot alpha mattes for a build.")
    parser.add_argument("build", nargs="?", help="work/<edit> folder or cuts.json path")
    parser.add_argument("--cuts", help="Explicit cuts.json path")
    parser.add_argument("--shot", action="append", type=int, default=[],
                        help="0-based shot index to matte (repeatable, max 5)")
    parser.add_argument("--clip", action="append", type=int, default=[],
                        help="1-based clip id whose planned shots may be matted")
    parser.add_argument("--files", nargs="+", help="Source clip files in plan order")
    parser.add_argument("--json", action="store_true", help="Emit only JSON on stdout")
    args = parser.parse_args()
    target = args.cuts or args.build
    if not target:
        parser.error("Provide a build folder or --cuts cuts.json")
    work, cuts_path = _resolve_work(target if not args.cuts else Path(args.cuts).parent)
    if args.cuts:
        cuts_path = Path(args.cuts)
        work = cuts_path.parent
    log = (lambda msg: print(msg, file=sys.stderr, flush=True)) if args.json else (
        lambda msg: print(msg, flush=True)
    )
    try:
        payload = extract_build_mattes(
            work, cuts_path=cuts_path,
            shot_indices=args.shot or None,
            clip_ids=args.clip or None,
            clip_files=args.files,
            log=log,
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
