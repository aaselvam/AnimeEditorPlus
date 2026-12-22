"""Score cut-handle frames that look alike, and encode those frames with CLIP.

The app only reads JSON. Encoding is a separate local step:
``python encode_embeddings.py yutapon_cubes``.
"""
import json
import subprocess
from pathlib import Path

from .handles import in_dead
from . import library
from .library import lookup
from .media import ffmpeg_run

MODEL = "clip-vit-b-32"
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
    handles = []
    for handle in data.get("handles") or []:
        vector = handle.get("vector")
        if not vector:
            continue
        try:
            when = round(float(handle.get("t", 0)), 2)
        except (TypeError, ValueError):
            continue
        handles.append({"t": when, "role": handle.get("role") or "", "vector": vector})
    return {"id": data.get("id"), "tags": _tag_list(data.get("tags")), "handles": handles}


def select_handles(card, limit=8):
    """Handle frames only: enter, peak, impact, and exit, never a dead range."""
    dead = (card or {}).get("dead") or []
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
    picked.sort(key=lambda item: item["t"])
    if len(picked) <= limit:
        return picked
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


def tag_jaccard(left, right):
    a = set((left or {}).get("distinctive") or [])
    b = set((right or {}).get("distinctive") or [])
    if not a or not b:
        return None
    union = a | b
    return len(a & b) / len(union) if union else None


def visual_cost(left, right, out_t, in_t):
    """Lower is better. Tag overlap leads; cosine similarity breaks the tie. 0 without data."""
    cost = 0.0
    overlap = tag_jaccard(left, right)
    if overlap is not None:
        # Tags are a nudge. Motion at the cut decides the join.
        cost += 2 * (1 - overlap)
    out_v = nearest_vector(left, out_t, {"peak", "exit", "impact"})
    in_v = nearest_vector(right, in_t, {"enter", "peak", "impact"})
    if out_v and in_v:
        sim = cosine(out_v, in_v)
        cost += 14 * (1 - sim)
        # Near-duplicate frames are the eye/hand/shape matches a flow cut wants.
        if sim >= 0.82:
            cost -= 6
    return cost


def related_options(options, prev, tracks):
    """Keep every candidate. A matching motion is useful even when the tags differ."""
    return options


def _peak_vectors(track):
    peaks = [item for item in (track or {}).get("vectors") or []
             if item.get("role") == "peak" and item.get("vector")]
    return peaks or [item for item in (track or {}).get("vectors") or [] if item.get("vector")]


def peak_similarity(left, right):
    a, b = _peak_vectors(left), _peak_vectors(right)
    if not a or not b:
        return None
    return max(cosine(x["vector"], y["vector"]) for x in a for y in b)


def looks_like(track, tracks, limit=3):
    ranked = []
    for other in tracks:
        if other.get("clip") == track.get("clip"):
            continue
        overlap = tag_jaccard(track, other)
        if overlap is not None and overlap < 0.3:
            continue
        sim = peak_similarity(track, other)
        if sim is None:
            continue
        ranked.append((sim, other["clip"]))
    ranked.sort(reverse=True)
    return [clip for sim, clip in ranked[:limit] if sim >= 0.2]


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


def _encode_images(model, preprocess, torch, image_cls, paths):
    """Batch up to 8 handle frames into a single CPU CLIP forward pass."""
    if not paths:
        return []
    tensors = []
    for path in paths:
        with image_cls.open(path) as opened:
            tensors.append(preprocess(opened.convert("RGB")))
    batch = torch.stack(tensors, dim=0)
    with torch.no_grad():
        feats = model.encode_image(batch)
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return [[round(float(value), 5) for value in row] for row in feats.tolist()]


def _remember_embeds(root, idents, clip_dir):
    if not idents:
        return
    catalog = library.load(root)
    changed = False
    set_name = Path(clip_dir).name
    for ident in idents:
        stored = catalog["clips"].get(ident)
        if stored is None:
            continue
        if stored.get("embedded") is not True or stored.get("set") != set_name:
            stored["embedded"] = True
            stored["set"] = set_name
            changed = True
    if changed:
        library.save(root, catalog)


def encode_folder(clip_dir, ffmpeg, allow_low=True, force=False, root=None):
    """Scan handle frames and write embed.json beside each clip. Frames are not kept."""
    from .handles import card_for
    from .media import VIDEO

    clip_dir = Path(clip_dir)
    root = Path(root or library.DEFAULT)
    videos = [path for path in sorted(clip_dir.iterdir()) if path.suffix.lower() in VIDEO]
    if not videos:
        raise RuntimeError(f"No videos in {clip_dir}")
    pending, cached, errors = [], [], []
    handle_count = 0
    print(f"Reading {len(videos)} clips", flush=True)
    for path in videos:
        print(f"preparing {path.stem}", flush=True)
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
            print(f"cached {source.stem}", flush=True)
            continue
        pending.append((source, prepared, clip, out, entry["id"]))
        print(f"queued {source.stem}", flush=True)
    encoded = 0
    embedded_ids = list(cached)
    if pending:
        print(f"Loading CLIP for {len(pending)} clips", flush=True)
        model, preprocess, torch, image_cls = _load_clip()
        frame_dir = root / "_embed_frames"
        frame_dir.mkdir(parents=True, exist_ok=True)
        for index, (source, prepared, clip, out, ident) in enumerate(pending, 1):
            print(f"encoding {source.stem} ({index}/{len(pending)})", flush=True)
            frame_paths = []
            try:
                card = card_for(ffmpeg, clip)
                handles = select_handles(card)
                if not handles:
                    errors.append(f"{source.name}: no cut handles")
                    continue
                for h_idx, handle in enumerate(handles):
                    frame_path = frame_dir / f"f{h_idx}.jpg"
                    _extract_frame(ffmpeg, prepared, handle["t"], frame_path)
                    frame_paths.append(frame_path)
                encoded_vecs = _encode_images(model, preprocess, torch, image_cls, frame_paths)
                vectors = [
                    {
                        "t": round(float(handle["t"]), 2),
                        "role": handle["role"],
                        "vector": vec,
                    }
                    for handle, vec in zip(handles, encoded_vecs)
                ]
                clip_id = int(source.stem) if source.stem.isdigit() else source.stem
                source_stamp, prepared_stamp = source.stat(), prepared.stat()
                payload = {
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
    _remember_embeds(root, embedded_ids, clip_dir)
    return {
        "clips": encoded + len(cached),
        "encoded": encoded,
        "cached": len(cached),
        "handles": handle_count,
        "errors": errors,
    }
