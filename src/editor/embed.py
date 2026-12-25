"""Score cut-handle frames that look alike, and encode those frames with CLIP.

The app only reads JSON. Encoding is a separate local step:
``python encode_embeddings.py yutapon_cubes``.
"""
import json
import operator
import subprocess
from pathlib import Path

from .handles import extract_link_units, in_dead, scan_card
from . import library
from .library import lookup
from .media import ffmpeg_run

CLIP_ARCH = "ViT-B-16"
CLIP_PRETRAINED = "openai"
MODEL = f"{CLIP_ARCH}/{CLIP_PRETRAINED}"
LEGACY_MODELS = ("clip-vit-b-32", "ViT-B-32/openai", "ViT-L-14/openai")
EMBED_SCHEMA = 4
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
    if data.get("model") in (MODEL, *LEGACY_MODELS):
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
    if data.get("model") not in (None, MODEL, *LEGACY_MODELS):
        return None
    if data.get("schema") not in (None, 1, 2, 3, 4):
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
        focal = handle.get("focal")
        if focal:
            entry["focal"] = focal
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


def _track_vector_items(track):
    if isinstance(track, list):
        return track
    if isinstance(track, dict):
        raw_items = track.get("vectors")
        if raw_items is None:
            raw_items = track.get("handles")
        return raw_items
    return None


def nearest_fg_vector(track, when, roles=None, slack=0.45, shot_bounds=None, hflip=False):
    """Return the foreground-crop vector at the cut frame, falling back to the global vector."""
    raw_items = _track_vector_items(track)
    handles = [
        item for item in (raw_items or [])
        if item.get("fg_vector") or item.get("fg_vector_hflip") or item.get("vector") or item.get("focal")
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


def nearest_focal_vector(track, when, roles=None, slack=0.45, shot_bounds=None):
    """Return the upper-center focal-crop vector, falling back to fg then global."""
    raw_items = _track_vector_items(track)
    handles = [
        item for item in (raw_items or [])
        if item.get("focal") or item.get("fg_vector") or item.get("vector")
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
    return found.get("focal") or found.get("fg_vector") or found.get("vector")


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


def _extract_frame(ffmpeg, source, when, dest, seconds=None):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        try:
            dest.unlink()
        except OSError:
            pass
    target = max(0.0, float(when))
    if seconds is not None and float(seconds) > 0.25:
        target = min(target, max(0.0, float(seconds) - 0.12))
    ffmpeg_run(
        [str(ffmpeg), "-nostdin", "-y", "-v", "error", "-ss", f"{target:.3f}",
         "-i", str(source), "-frames:v", "1", "-vf", "scale=512:-2", "-q:v", "3", str(dest)],
        check=True, timeout=60)
    if dest.is_file() and dest.stat().st_size > 0:
        return True
    # Fast-seek near EOF or non-keyframe boundary can exit 0 without writing a frame.
    # Retry with backed-off timestamps and accurate post-input seek.
    for backoff in (0.25, 0.60):
        retry_t = max(0.0, target - backoff)
        ffmpeg_run(
            [str(ffmpeg), "-nostdin", "-y", "-v", "error", "-ss", f"{retry_t:.3f}",
             "-i", str(source), "-frames:v", "1", "-vf", "scale=512:-2", "-q:v", "3", str(dest)],
            check=False, timeout=60)
        if dest.is_file() and dest.stat().st_size > 0:
            return True
    ffmpeg_run(
        [str(ffmpeg), "-nostdin", "-y", "-v", "error", "-i", str(source),
         "-ss", f"{max(0.0, target - 0.25):.3f}", "-frames:v", "1",
         "-vf", "scale=512:-2", "-q:v", "3", str(dest)],
        check=False, timeout=60)
    return dest.is_file() and dest.stat().st_size > 0


def _load_clip(device="auto"):
    try:
        import open_clip
        import torch
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Encoding needs OpenCLIP and PyTorch. "
            "python -m pip install --user torch open_clip_torch"
        ) from exc
    req = str(device or "auto").strip().lower()
    chosen_device = "cuda" if req in ("auto", "gpu", "cuda") and torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    # OpenAI CLIP ViT-L/14 uses QuickGELU. The stock ViT-L-14 config does not.
    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_ARCH, pretrained=CLIP_PRETRAINED, force_quick_gelu=True)
    model.eval()
    model.to(chosen_device)
    return model, preprocess, torch, Image, chosen_device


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


def _crop_focal(image, ratio_w=0.55, ratio_h=0.50, cx=0.50, cy=0.38):
    """Upper-center / subject-focal crop used for match-cut mining."""
    w, h = image.size
    crop_w = max(1, round(w * ratio_w))
    crop_h = max(1, round(h * ratio_h))
    left = max(0, min(w - crop_w, round(cx * w - crop_w / 2)))
    top = max(0, min(h - crop_h, round(cy * h - crop_h / 2)))
    return image.crop((left, top, left + crop_w, top + crop_h))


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


def _encode_images(model, preprocess, torch, image_cls, paths, centers=None, include_hflip=False,
                  include_focal=False, device="cpu"):
    """Batch handle frames (fg crops, optional hflip crops, optional focal crops) into CLIP passes."""
    if not paths:
        if centers is not None and include_hflip and include_focal:
            return [], [], [], []
        if centers is not None and include_hflip:
            return [], [], []
        if include_focal and centers is None:
            return [], []
        return ([], []) if centers is not None else []
    tensors = []
    fg_tensors = []
    fg_hflip_tensors = []
    focal_tensors = []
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
            if include_focal:
                center = centers[idx] if (centers is not None and idx < len(centers)) else (0.50, 0.38)
                focal_tensors.append(preprocess(_crop_focal(rgb, cx=center[0], cy=center[1])))
    all_tensors = list(tensors)
    if with_fg:
        all_tensors.extend(fg_tensors)
        if include_hflip:
            all_tensors.extend(fg_hflip_tensors)
    if include_focal:
        all_tensors.extend(focal_tensors)
    rows = []
    target_device = str(device or "cpu")
    batch_size = 16 if target_device.startswith("cuda") else 8
    with torch.no_grad():
        for start_i in range(0, len(all_tensors), batch_size):
            chunk = torch.stack(all_tensors[start_i:start_i + batch_size], dim=0)
            if target_device != "cpu":
                chunk = chunk.to(target_device)
            feats = model.encode_image(chunk)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            rows.extend([round(float(value), 5) for value in row] for row in feats.tolist())
            if target_device.startswith("cuda") and hasattr(torch.cuda, "empty_cache"):
                del chunk, feats
                torch.cuda.empty_cache()
    split = len(paths)
    if not with_fg and not include_focal:
        return rows
    offset = split
    fg_rows = hflip_rows = focal_rows = None
    if with_fg:
        fg_rows = rows[offset:offset + split]
        offset += split
        if include_hflip:
            hflip_rows = rows[offset:offset + split]
            offset += split
    if include_focal:
        focal_rows = rows[offset:offset + split]
    if with_fg and include_hflip and include_focal:
        return rows[:split], fg_rows, hflip_rows, focal_rows
    if with_fg and include_hflip:
        return rows[:split], fg_rows, hflip_rows
    if with_fg and include_focal:
        return rows[:split], fg_rows, focal_rows
    if with_fg:
        return rows[:split], fg_rows
    return rows[:split], focal_rows


def has_fresh_embedding(source, prepared=None, root=None):
    """Return True when the clip has a current schema-4 ViT-L-14 CLIP embed.json."""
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


def encode_clips(videos, ffmpeg, allow_low=True, force=False, root=None, set_name=None, log=None, device="auto"):
    """Scan handle frames and write schema-4 embed.json for an explicit list of video paths."""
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
        emit(f"Loading CLIP ({MODEL}) for {len(pending)} clips")
        model, preprocess, torch, image_cls, chosen_device = _load_clip(device=device)
        emit(f"CLIP ready on {chosen_device}")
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
                valid_handles = []
                for h_idx, handle in enumerate(handles):
                    frame_path = frame_dir / f"f{h_idx}.jpg"
                    if _extract_frame(ffmpeg, prepared, handle["t"], frame_path, seconds=clip_seconds):
                        frame_paths.append(frame_path)
                        valid_handles.append(handle)
                if not valid_handles:
                    errors.append(f"{source.name}: no frames extracted")
                    continue
                centers = [_handle_center(handle) for handle in valid_handles]
                full_vecs, fg_vecs, fg_hflip_vecs, focal_vecs = _encode_images(
                    model, preprocess, torch, image_cls, frame_paths,
                    centers=centers, include_hflip=True, include_focal=True, device=chosen_device)
                vectors = [
                    {
                        "t": round(float(handle["t"]), 2),
                        "role": handle["role"],
                        "vector": vec,
                        "fg_vector": fg_vec,
                        "fg_vector_hflip": fg_hflip_vec,
                        "focal": focal_vec,
                    }
                    for handle, vec, fg_vec, fg_hflip_vec, focal_vec in zip(
                        valid_handles, full_vecs, fg_vecs, fg_hflip_vecs, focal_vecs)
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


def _unit_vectors(track, unit):
    """Collect focal/fg/full vectors covering a link unit's in/out handles."""
    found = []
    bounds = unit.get("shot_bounds") if isinstance(unit, dict) else None
    try:
        t_in = float(unit.get("in", unit.get("core_in", 0.0)))
        t_out = float(unit.get("out", unit.get("core_out", t_in)))
    except (TypeError, ValueError):
        t_in, t_out = 0.0, 0.4
    queries = (
        (t_in, {"enter", "peak", "impact"}),
        (t_out, {"exit", "peak", "impact"}),
        (0.5 * (t_in + t_out), None),
    )
    for t, roles in queries:
        vec = nearest_focal_vector(track, t, roles, shot_bounds=bounds)
        if not vec:
            vec = nearest_fg_vector(track, t, roles, shot_bounds=bounds)
        if not vec:
            vec = nearest_vector(track, t, roles, slack=0.45)
        if vec:
            found.append(vec)
    uniq = []
    seen = set()
    for vec in found:
        key = tuple(round(float(v), 4) for v in vec[:4]) if vec else None
        if key in seen:
            continue
        seen.add(key)
        uniq.append(vec)
    return uniq


_MINE_UNITS_PER_CLIP = 8
_MINE_VECS_PER_UNIT = 2


def _unit_mine_rank(unit):
    """Prefer high-quality / high-salience units when capping a clip for mining."""
    scores = []
    for key in ("quality", "action_salience", "expressive_salience"):
        try:
            scores.append(float((unit or {}).get(key) or 0.0))
        except (TypeError, ValueError):
            scores.append(0.0)
    return max(scores) if scores else 0.0


def _l2_normalize(vec):
    """Return an L2-normalized copy of ``vec``, or None when the vector is unusable."""
    if not vec:
        return None
    try:
        nums = [float(v) for v in vec]
    except (TypeError, ValueError):
        return None
    n2 = sum(map(operator.mul, nums, nums))
    if n2 < 1e-12:
        return None
    inv = n2 ** -0.5
    return [v * inv for v in nums]


def _best_pair_sim(vecs_a, vecs_b):
    """Best cosine similarity for already L2-normalized vector lists."""
    best = 0.0
    for a in vecs_a:
        for b in vecs_b:
            if not a or not b or len(a) != len(b):
                continue
            sim = sum(map(operator.mul, a, b))
            if sim > best:
                best = sim
    return best


def _iter_track_units(track):
    units = track.get("link_units")
    if units:
        return list(units)
    card = track.get("card") or {}
    samples = track.get("samples") or []
    seconds = float(track.get("seconds") or 0.0)
    if samples and seconds >= 0.4:
        try:
            return extract_link_units(samples, seconds, card=card, moments=track.get("moments"))
        except (TypeError, ValueError, KeyError):
            pass
    # Fall back to embedding handles as 0.4 s pseudo-units.
    pseudo = []
    for idx, handle in enumerate(track.get("vectors") or track.get("handles") or []):
        try:
            t = float(handle.get("t", 0.0))
        except (TypeError, ValueError):
            continue
        pseudo.append({"id": f"h{idx}", "in": t, "out": round(t + 0.4, 2), "core_in": t, "core_out": round(t + 0.4, 2)})
    if not pseudo and card.get("handles"):
        for idx, handle in enumerate(card.get("handles") or []):
            try:
                t = float(handle.get("t", 0.0))
            except (TypeError, ValueError):
                continue
            pseudo.append({"id": f"h{idx}", "in": t, "out": round(t + 0.4, 2)})
    return pseudo


def mine_visual_links(tracks, top_k=24, min_sim=0.80):
    """Scan encoded units across different clips and return top genuine visual twins.

    Same-clip pairs are ignored. Tracks may be flow.py track dicts, cards, or unit lists.
    Each clip is capped to the top units by quality/salience, each unit keeps 1-2
    representative vectors, and vectors are L2-normalized once before pairwise dots.
    """
    prepared = []
    for track in tracks or []:
        if not isinstance(track, dict):
            continue
        clip_id = track.get("clip", track.get("id"))
        if clip_id is None:
            continue
        units = _iter_track_units(track)
        if len(units) > _MINE_UNITS_PER_CLIP:
            units = sorted(units, key=_unit_mine_rank, reverse=True)[:_MINE_UNITS_PER_CLIP]
        encoded = []
        for unit in units:
            raw_vecs = _unit_vectors(track, unit)[:_MINE_VECS_PER_UNIT]
            vecs = []
            for vec in raw_vecs:
                normed = _l2_normalize(vec)
                if normed:
                    vecs.append(normed)
            if not vecs:
                continue
            encoded.append((unit, vecs))
        if encoded:
            prepared.append((clip_id, track, encoded))

    pairs = []
    min_sim = float(min_sim)
    for i in range(len(prepared)):
        clip_a, _ta, units_a = prepared[i]
        for j in range(i + 1, len(prepared)):
            clip_b, _tb, units_b = prepared[j]
            if clip_a == clip_b:
                continue
            for unit_a, vecs_a in units_a:
                for unit_b, vecs_b in units_b:
                    sim = _best_pair_sim(vecs_a, vecs_b)
                    if sim < min_sim:
                        continue
                    pairs.append({
                        "clip_a": clip_a,
                        "clip_b": clip_b,
                        "unit_a": unit_a.get("id"),
                        "unit_b": unit_b.get("id"),
                        "in_a": round(float(unit_a.get("in", unit_a.get("core_in", 0.0))), 2),
                        "out_a": round(float(unit_a.get("out", unit_a.get("core_out", 0.0))), 2),
                        "in_b": round(float(unit_b.get("in", unit_b.get("core_in", 0.0))), 2),
                        "out_b": round(float(unit_b.get("out", unit_b.get("core_out", 0.0))), 2),
                        "sim": round(float(sim), 4),
                    })
    pairs.sort(key=lambda item: (-item["sim"], str(item["clip_a"]), str(item["clip_b"])))
    return pairs[: max(0, int(top_k))]


def encode_folder(clip_dir, ffmpeg, allow_low=True, force=False, root=None, log=None, device="auto"):
    """Scan handle frames and write embed.json beside each clip. Frames are not kept."""
    from .media import VIDEO

    clip_dir = Path(clip_dir)
    videos = [path for path in sorted(clip_dir.iterdir()) if path.suffix.lower() in VIDEO]
    if not videos:
        raise RuntimeError(f"No videos in {clip_dir}")
    return encode_clips(
        videos, ffmpeg, allow_low=allow_low, force=force,
        root=root, set_name=clip_dir.name, log=log, device=device,
    )
