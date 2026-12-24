"""Score cut-handle frames that look alike, and encode those frames with CLIP.

The app only reads JSON. Encoding is a separate local step:
``python encode_embeddings.py yutapon_cubes``.
"""
import json
import subprocess
from pathlib import Path

from .handles import extract_link_units, in_dead, scan_card
from . import library
from .library import lookup
from .media import ffmpeg_run

MODEL = "clip-vit-b-32"
EMBED_SCHEMA = 3
ROLES = {"enter", "peak", "impact", "exit"}
# Labels on almost every sakuga post. They do not say how two shots differ.
STOP_TAGS = {
    "animated", "effects", "yutaka_nakamura", "yutapon_cubes", "artist_unknown",
    "background_animation", "3d_background", "cgi",
}


def cosine(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = na = nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return dot / ((na * nb) ** 0.5)


def _tag_list(value):
    if isinstance(value, str):
        return [tag for tag in value.split() if tag]
    if isinstance(value, list):
        return [str(tag) for tag in value if tag]
    return []


def read_sidecar_tags(source):
    path = Path(source).with_suffix(".json")
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if data.get("model") == MODEL:
        return []
    return _tag_list(data.get("tags"))


def source_of(path):
    entry = lookup(path)
    if entry and entry.get("source"):
        candidate = Path(entry["source"])
        if candidate.is_file():
            return candidate
    return Path(path)


def embedding_file(source):
    found = library.embed_path(library.DEFAULT, lookup(source))
    if found and found.is_file():
        return found
    sibling = Path(source).parent / "embed.json"
    return sibling if sibling.is_file() else None


def load_record(source):
    path = embedding_file(source)
    if not path:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("model") not in (None, MODEL):
        return None
    if data.get("schema") not in (None, 1, 2, 3):
        return None
    handles = []
    for handle in data.get("handles") or []:
        vector = handle.get("vector")
        if not vector:
            continue
        try:
            when = round(float(handle.get("t", 0)), 2)
        except (TypeError, ValueError):
            continue
        entry = {"t": when, "role": handle.get("role") or "", "vector": vector}
        fg_vector = handle.get("fg_vector")
        if fg_vector:
            entry["fg_vector"] = fg_vector
        fg_vector_hflip = handle.get("fg_vector_hflip")
        if fg_vector_hflip:
            entry["fg_vector_hflip"] = fg_vector_hflip
        handles.append(entry)
    return {"id": data.get("id"), "tags": _tag_list(data.get("tags")), "handles": handles}


def select_handles(card, limit=None, samples=None, seconds=None, moments=None):
    """Select dense link handles from atomic action units or evenly distributed card handles."""
    dead = (card or {}).get("dead") or []
    sec = seconds if seconds is not None else (card or {}).get("seconds")
    if (sec is None or float(sec) <= 0.0) and samples:
        sec = float(samples[-1].get("t", 0.0)) + 0.1
    sec = float(sec or 0.0)
    if limit is None:
        limit = min(32, max(10, int(sec / 2.0)))
    limit = max(1, int(limit))

    if samples and len(samples) >= 3 and sec >= 0.4:
        units = extract_link_units(samples, sec, card=card, moments=moments)
        if units:
            ranked = sorted(units, key=lambda u: (-float(u.get("quality", 0.0)), float(u["in"])))
            picked = []
            seen_t = []
            for unit in ranked:
                for role, sig_key, t_key in (("enter", "enter_sig", "in"), ("exit", "exit_sig", "out")):
                    if len(picked) >= limit:
                        break
                    t_val = round(float(unit.get(t_key, 0.0)), 2)
                    if in_dead(dead, t_val):
                        continue
                    if any(abs(t_val - prev_t) < 0.08 for prev_t in seen_t):
                        continue
                    fg = (unit.get(sig_key) or {}).get("fg") or {}
                    seen_t.append(t_val)
                    picked.append({
                        "t": t_val,
                        "role": role,
                        "fg_cx": round(float(fg.get("cx", 0.5)), 3),
                        "fg_cy": round(float(fg.get("cy", 0.5)), 3),
                        "unit_id": unit.get("id", ""),
                    })
                if len(picked) >= limit:
                    break
            if picked:
                picked.sort(key=lambda item: item["t"])
                return picked

    picked, seen = [], set()
    for handle in (card or {}).get("handles") or []:
        if handle.get("role") not in ROLES:
            continue
        try:
            when = round(float(handle.get("t", 0)), 2)
        except (TypeError, ValueError):
            continue
        if when in seen or in_dead(dead, when):
            continue
        seen.add(when)
        picked.append(handle)
    if not picked and (card or {}).get("shots"):
        for shot in (card or {}).get("shots") or []:
            if shot.get("technique") == "dead":
                continue
            for role, key in (("enter", "t"), ("exit", "end")):
                try:
                    when = round(float(shot.get(key, 0)), 2)
                except (TypeError, ValueError):
                    continue
                if when in seen or in_dead(dead, when):
                    continue
                seen.add(when)
                picked.append({"t": when, "role": role})
    if not picked and sec >= 0.8:
        count = min(limit, max(2, int(sec / 2.0)))
        lo = 0.1
        hi = max(lo, sec - 0.1)
        for i in range(count):
            frac = i / max(1, count - 1)
            when = round(lo + (hi - lo) * frac, 2)
            if when not in seen and not in_dead(dead, when):
                seen.add(when)
                picked.append({"t": when, "role": "enter" if i % 2 == 0 else "exit"})
    picked.sort(key=lambda item: item["t"])
    if len(picked) <= limit:
        return picked
    if limit == 1:
        return [picked[0]]
    step = (len(picked) - 1) / (limit - 1)
    return [picked[round(i * step)] for i in range(limit)]


def mark_distinctive(tracks):
    """Keep tags that actually separate clips. A tag on one clip, or on all of them, does not."""
    lists = []
    for track in tracks:
        tags = [tag for tag in track.get("tags") or [] if tag not in STOP_TAGS]
        lists.append(list(dict.fromkeys(tags)))
    counts = {}
    for tags in lists:
        for tag in set(tags):
            counts[tag] = counts.get(tag, 0) + 1
    many = sum(1 for tags in lists if tags) >= 4
    for track, tags in zip(tracks, lists):
        if many:
            track["distinctive"] = [tag for tag in tags if counts.get(tag, 0) >= 2]
        else:
            track["distinctive"] = tags
    return tracks


def attach_embeddings(clips, tracks, load_vectors=True):
    for clip, track in zip(clips, tracks):
        source = source_of(getattr(clip, "path", clip))
        tags = read_sidecar_tags(source)
        record = load_record(source) if (load_vectors or not tags) else None
        if record and record.get("tags"):
            tags = record["tags"]
        track["tags"] = tags
        track["vectors"] = record["handles"] if (load_vectors and record) else []
    mark_distinctive(tracks)
    return tracks


def nearest_vector(track, when, roles=None, slack=0.15):
    """A vector counts only when it sits on the frame being cut."""
    handles = [item for item in (track or {}).get("vectors") or [] if item.get("vector")]
    pool = [item for item in handles if not roles or item.get("role") in roles] or handles
    if not pool or when is None:
        return None
    found = min(pool, key=lambda item: abs(float(item.get("t", 0)) - float(when)))
    if abs(float(found.get("t", 0)) - float(when)) > slack:
        return None
    return found["vector"]


def nearest_fg_vector(track, when, roles=None, slack=0.45, shot_bounds=None, hflip=False):
    """Return the foreground-crop vector at the cut frame, falling back to the global vector."""
    if isinstance(track, list):
        raw_items = track
    elif isinstance(track, dict):
        raw_items = track.get("vectors")
        if raw_items is None:
            raw_items = track.get("handles")
    else:
        raw_items = None
    handles = [
        item for item in (raw_items or [])
        if item.get("fg_vector") or item.get("fg_vector_hflip") or item.get("vector")
    ]
    if shot_bounds is not None and len(shot_bounds) >= 2:
        s0, s1 = float(shot_bounds[0]), float(shot_bounds[1])
        handles = [
            item for item in handles
            if s0 - 1e-6 <= float(item.get("t", 0)) <= s1 + 1e-6
        ]
    pool = [item for item in handles if not roles or item.get("role") in roles] or handles
    if not pool or when is None:
        return None
    found = min(pool, key=lambda item: abs(float(item.get("t", 0)) - float(when)))
    if abs(float(found.get("t", 0)) - float(when)) > slack:
        return None
    if hflip:
        return found.get("fg_vector_hflip") or found.get("fg_vector") or found.get("vector")
    return found.get("fg_vector") or found.get("vector")


def foreground_similarity(left, right, out_t, in_t):
    """Cosine similarity of touching handle foreground-crop vectors, falling back to global."""
    out_v = nearest_fg_vector(left, out_t, {"peak", "exit", "impact"})
    in_v = nearest_fg_vector(right, in_t, {"enter", "peak", "impact"})
    if not out_v or not in_v:
        return None
    return cosine(out_v, in_v)


def tag_jaccard(left, right):
    a = set((left or {}).get("distinctive") or [])
    b = set((right or {}).get("distinctive") or [])
    if not a or not b:
        return None
    union = a | b
    return len(a & b) / len(union) if union else None


def join_similarity(prev, item, tracks):
    if not tracks:
        return None
    try:
        left, right = tracks[prev["clip"] - 1], tracks[item["clip"] - 1]
    except (IndexError, KeyError, TypeError):
        return None
    out_v = nearest_vector(left, prev.get("start", 0) + prev.get("dur", 0), {"peak", "exit", "impact"})
    in_v = nearest_vector(right, item.get("start", 0), {"enter", "peak", "impact"})
    if not out_v or not in_v:
        return None
    return cosine(out_v, in_v)


def _fresh(path, source, prepared):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if data.get("model") != MODEL or not data.get("handles"):
        return False
    if data.get("schema") != EMBED_SCHEMA:
        return False
    if any(not handle.get("fg_vector") or not handle.get("fg_vector_hflip")
           for handle in data.get("handles") or []):
        return False
    if data.get("source_size") != source.stat().st_size:
        return False
    if prepared and prepared.is_file() and data.get("prepared_size") != prepared.stat().st_size:
        return False
    return True


def _extract_frame(ffmpeg, source, when, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_run(
        [str(ffmpeg), "-nostdin", "-y", "-v", "error", "-ss", f"{max(0, when):.3f}",
         "-i", str(source), "-frames:v", "1", "-vf", "scale=512:-2", "-q:v", "3", str(dest)],
        check=True, timeout=60)


def _load_clip():
    try:
        import open_clip
        import torch
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Encoding needs OpenCLIP and a CPU PyTorch install. "
            "python -m pip install --user torch --index-url https://download.pytorch.org/whl/cpu "
            "&& python -m pip install --user open_clip_torch"
        ) from exc
    # OpenAI CLIP ViT-B/32 uses QuickGELU. The stock ViT-B-32 config does not.
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", force_quick_gelu=True)
    model.eval()
    model.to("cpu")
    return model, preprocess, torch, Image


def _handle_center(handle):
    """Extract normalized foreground center (fg_cx, fg_cy) with fallback to (cx, cy) or frame center."""
    cx = handle.get("fg_cx")
    cy = handle.get("fg_cy")
    if cx is None:
        cx = handle.get("cx")
    if cy is None:
        cy = handle.get("cy")
    try:
        return (
            0.5 if cx is None else max(0.0, min(1.0, float(cx))),
            0.5 if cy is None else max(0.0, min(1.0, float(cy))),
        )
    except (TypeError, ValueError):
        return (0.5, 0.5)


def _crop_foreground(image, center=(0.5, 0.5), ratio=0.6):
    """Return a clamped 60% crop centered around the handle's subject coordinates."""
    w, h = image.size
    crop_w = max(1, round(w * ratio))
    crop_h = max(1, round(h * ratio))
    cx, cy = center
    try:
        cx = max(0.0, min(1.0, float(cx)))
        cy = max(0.0, min(1.0, float(cy)))
    except (TypeError, ValueError):
        cx, cy = 0.5, 0.5
    left = max(0, min(w - crop_w, round(cx * w - crop_w / 2)))
    top = max(0, min(h - crop_h, round(cy * h - crop_h / 2)))
    return image.crop((left, top, left + crop_w, top + crop_h))


def _encode_images(model, preprocess, torch, image_cls, paths, centers=None, include_hflip=False):
    """Batch handle frames (fg crops and optional hflip crops) into memory-safe CPU CLIP passes."""
    if not paths:
        if centers is not None and include_hflip:
            return [], [], []
        return ([], []) if centers is not None else []
    tensors = []
    fg_tensors = []
    fg_hflip_tensors = []
    with_fg = centers is not None
    flip_flag = getattr(image_cls, "FLIP_LEFT_RIGHT", 0)
    for idx, path in enumerate(paths):
        with image_cls.open(path) as opened:
            rgb = opened.convert("RGB")
            tensors.append(preprocess(rgb))
            if with_fg:
                center = centers[idx] if idx < len(centers) else (0.5, 0.5)
                fg_crop = _crop_foreground(rgb, center)
                fg_tensors.append(preprocess(fg_crop))
                if include_hflip:
                    fg_hflip_tensors.append(preprocess(fg_crop.transpose(flip_flag)))
    all_tensors = tensors + (fg_tensors + fg_hflip_tensors if (with_fg and include_hflip) else fg_tensors)
    rows = []
    batch_size = 32
    with torch.no_grad():
        for start_i in range(0, len(all_tensors), batch_size):
            chunk = torch.stack(all_tensors[start_i:start_i + batch_size], dim=0)
            feats = model.encode_image(chunk)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            rows.extend([round(float(value), 5) for value in row] for row in feats.tolist())
    if not with_fg:
        return rows
    split = len(paths)
    if include_hflip:
        return rows[:split], rows[split:2 * split], rows[2 * split:]
    return rows[:split], rows[split:]


def has_fresh_embedding(source, prepared=None, root=None):
    """Return True when the clip has a current schema-3 CLIP embed.json."""
    if not source:
        return False
    source_path = Path(source)
    if not source_path.is_file():
        return False
    lib_root = Path(root or library.DEFAULT)
    entry = library.lookup(source_path, lib_root)
    if not entry and prepared:
        entry = library.lookup(prepared, lib_root)
    embed_file = library.embed_path(lib_root, entry)
    if not embed_file or not embed_file.is_file():
        return False
    prep_path = Path(prepared) if prepared else (Path(entry["prepared"]) if entry and entry.get("prepared") else None)
    return _fresh(embed_file, source_path, prep_path)


def _remember_embeds(root, idents, set_name=None):
    if not idents:
        return
    catalog = library.load(root)
    changed = False
    for ident in idents:
        stored = catalog["clips"].get(ident)
        if stored is None:
            continue
        if stored.get("embedded") is not True or (set_name and stored.get("set") != set_name):
            stored["embedded"] = True
            if set_name:
                stored["set"] = set_name
            changed = True
    if changed:
        library.save(root, catalog)


def encode_clips(videos, ffmpeg, allow_low=True, force=False, root=None, set_name=None, log=None):
    """Scan handle frames and write schema-3 embed.json for an explicit list of video paths."""
    emit = log if callable(log) else (lambda msg: print(msg, flush=True))
    root = Path(root or library.DEFAULT)
    video_paths = [Path(p) for p in videos if Path(p).is_file()]
    if not video_paths:
        raise RuntimeError("No valid video files to encode.")
    pending, cached, errors = [], [], []
    handle_count = 0
    emit(f"Reading {len(video_paths)} clips")
    for path in video_paths:
        emit(f"preparing {path.stem}")
        try:
            clip, entry = library.admit(path, allow_low, root)
        except ValueError as exc:
            errors.append(f"{path.name}: {exc}")
            continue
        source = Path(entry.get("source") or path)
        prepared = Path(clip.path)
        out = library.folder(root, entry["id"]) / "embed.json"
        if not force and out.is_file() and _fresh(out, source, prepared):
            cached.append(entry["id"])
            try:
                handle_count += len(json.loads(out.read_text(encoding="utf-8")).get("handles") or [])
            except (OSError, json.JSONDecodeError):
                pass
            emit(f"cached {source.stem}")
            continue
        pending.append((source, prepared, clip, out, entry["id"]))
        emit(f"queued {source.stem}")
    encoded = 0
    embedded_ids = list(cached)
    if pending:
        emit(f"Loading CLIP for {len(pending)} clips")
        model, preprocess, torch, image_cls = _load_clip()
        frame_dir = root / "_embed_frames"
        frame_dir.mkdir(parents=True, exist_ok=True)
        for index, (source, prepared, clip, out, ident) in enumerate(pending, 1):
            emit(f"encoding {source.stem} ({index}/{len(pending)})")
            frame_paths = []
            try:
                card, samples = scan_card(ffmpeg, clip)
                clip_seconds = (clip.frames / clip.fps) if getattr(clip, "fps", 0) else 0.0
                handles = select_handles(card, samples=samples, seconds=clip_seconds)
                if not handles:
                    errors.append(f"{source.name}: no cut handles")
                    continue
                for h_idx, handle in enumerate(handles):
                    frame_path = frame_dir / f"f{h_idx}.jpg"
                    _extract_frame(ffmpeg, prepared, handle["t"], frame_path)
                    frame_paths.append(frame_path)
                centers = [_handle_center(handle) for handle in handles]
                full_vecs, fg_vecs, fg_hflip_vecs = _encode_images(
                    model, preprocess, torch, image_cls, frame_paths, centers=centers, include_hflip=True)
                vectors = [
                    {
                        "t": round(float(handle["t"]), 2),
                        "role": handle["role"],
                        "vector": vec,
                        "fg_vector": fg_vec,
                        "fg_vector_hflip": fg_hflip_vec,
                    }
                    for handle, vec, fg_vec, fg_hflip_vec in zip(handles, full_vecs, fg_vecs, fg_hflip_vecs)
                ]
                clip_id = int(source.stem) if source.stem.isdigit() else source.stem
                source_stamp, prepared_stamp = source.stat(), prepared.stat()
                payload = {
                    "schema": EMBED_SCHEMA,
                    "id": clip_id,
                    "model": MODEL,
                    "tags": read_sidecar_tags(source),
                    "handles": vectors,
                    "source_size": source_stamp.st_size,
                    "source_mtime": round(source_stamp.st_mtime, 3),
                    "prepared_size": prepared_stamp.st_size,
                    "prepared_mtime": round(prepared_stamp.st_mtime, 3),
                }
                out.write_text(json.dumps(payload), encoding="utf-8")
                embedded_ids.append(ident)
                encoded += 1
                handle_count += len(vectors)
            except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
                errors.append(f"{source.name}: {exc}")
            finally:
                for frame_path in frame_paths:
                    frame_path.unlink(missing_ok=True)
        try:
            frame_dir.rmdir()
        except OSError:
            pass
    _remember_embeds(root, embedded_ids, set_name=set_name)
    return {
        "clips": encoded + len(cached),
        "encoded": encoded,
        "cached": len(cached),
        "handles": handle_count,
        "errors": errors,
        "embedded_ids": embedded_ids,
    }


def encode_folder(clip_dir, ffmpeg, allow_low=True, force=False, root=None, log=None):
    """Scan handle frames and write embed.json beside each clip. Frames are not kept."""
    from .media import VIDEO

    clip_dir = Path(clip_dir)
    videos = [path for path in sorted(clip_dir.iterdir()) if path.suffix.lower() in VIDEO]
    if not videos:
        raise RuntimeError(f"No videos in {clip_dir}")
    return encode_clips(
        videos, ffmpeg, allow_low=allow_low, force=force,
        root=root, set_name=clip_dir.name, log=log,
    )
