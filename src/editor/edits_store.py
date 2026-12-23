"""List and safely delete generated edits and their dynamic work / interpolation artifacts.

Never touches raw clips in ``footage/``, ``uploads/``, or ``library/``.
"""
import json
import os
import shutil
from pathlib import Path
from urllib.parse import quote

from . import library


def _dir_size(path, skip_names=()):
    total = 0
    skip = set(skip_names)
    try:
        for root, dirs, files in os.walk(path):
            if skip:
                dirs[:] = [d for d in dirs if d not in skip]
            for name in files:
                try:
                    total += (Path(root) / name).stat().st_size
                except OSError:
                    pass
    except OSError:
        return 0
    return total


def _file_size(path):
    try:
        return Path(path).stat().st_size if Path(path).is_file() else 0
    except OSError:
        return 0


def _safe_edit_path(master, name):
    edits_dir = (Path(master) / "edits").resolve()
    raw = str(name or "").strip()
    if not raw or Path(raw).name != raw or not raw.lower().endswith(".mp4"):
        raise ValueError("Invalid edit filename.")
    candidate = (edits_dir / raw).resolve()
    if not library.under(candidate, edits_dir):
        raise ValueError("Invalid edit filename.")
    return candidate


def _extract_aesthetic(scorecard):
    if isinstance(scorecard, (int, float)):
        return round(float(scorecard), 1)
    if isinstance(scorecard, dict):
        after = scorecard.get("after") if isinstance(scorecard.get("after"), dict) else scorecard
        before = scorecard.get("before") if isinstance(scorecard.get("before"), dict) else {}
        for blob in (after, before, scorecard):
            if not isinstance(blob, dict):
                continue
            for key in ("overall", "score", "total"):
                val = blob.get(key)
                if isinstance(val, (int, float)):
                    return round(float(val), 1)
    return None


def _is_protected(master, target):
    """Never allow deleting anything inside footage/, uploads/, or library/."""
    master = Path(master).resolve()
    for folder_name in ("footage", "uploads", "library", "audio"):
        if library.under(target, master / folder_name):
            return True
    return False


def _scan_work_directors(master, extra_work_roots=()):
    """Discover all ``edit-*/director.json`` work folders under ``work/`` and extra roots."""
    master = Path(master).resolve()
    roots = []
    work_root = master / "work"
    if work_root.is_dir():
        roots.append(work_root)
    for extra in extra_work_roots or ():
        p = Path(extra).resolve()
        if p.is_dir() and p not in roots:
            roots.append(p)

    records = []
    seen_dirs = set()
    for root in roots:
        # Match both work/edit-xxxx/director.json and work/<session>/edit-xxxx/director.json
        patterns = ("edit-*/director.json", "*/edit-*/director.json")
        for pat in patterns:
            for meta_path in root.glob(pat):
                work_dir = meta_path.parent.resolve()
                if work_dir in seen_dirs:
                    continue
                seen_dirs.add(work_dir)
                try:
                    data = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(data, dict):
                    continue
                records.append((work_dir, data))
    return records


def _interp_cache_dir(master):
    return (Path(master) / "work" / "_interp_cache").resolve()


def _extract_cache_files(meta, cache_dir):
    files = []
    interp = meta.get("interp") or {}
    for shot in interp.get("shots") or []:
        raw = shot.get("cache_file")
        if not raw:
            continue
        p = Path(raw)
        try:
            resolved = p.resolve()
        except OSError:
            continue
        if resolved.is_file() and library.under(resolved, cache_dir) and resolved not in files:
            files.append(resolved)
    return files


def list_edits(master, extra_work_roots=()):
    """Return all generated edits in ``edits/`` along with their linked work and interp artifacts."""
    master = Path(master).resolve()
    edits_dir = master / "edits"
    cache_dir = _interp_cache_dir(master)
    work_records = _scan_work_directors(master, extra_work_roots)

    # Map normalized output path / filename -> list of (work_dir, director_data)
    by_path = {}
    by_name = {}
    cache_ref_counts = {}
    for work_dir, data in work_records:
        out_raw = str(data.get("output") or "").strip()
        if out_raw:
            out_path = Path(out_raw)
            try:
                by_path.setdefault(str(out_path.resolve()).lower(), []).append((work_dir, data))
            except OSError:
                pass
            by_name.setdefault(out_path.name.lower(), []).append((work_dir, data))
        for cf in _extract_cache_files(data, cache_dir):
            key = str(cf).lower()
            cache_ref_counts[key] = cache_ref_counts.get(key, 0) + 1

    edits = []
    if edits_dir.is_dir():
        mp4s = [p for p in edits_dir.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"]
        mp4s.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for mp4 in mp4s:
            try:
                st = mp4.stat()
            except OSError:
                continue
            resolved_key = str(mp4.resolve()).lower()
            matched = by_path.get(resolved_key) or by_name.get(mp4.name.lower()) or []
            # Sort newest work dir first
            matched = sorted(matched, key=lambda pair: pair[0].stat().st_mtime if pair[0].exists() else 0, reverse=True)
            primary_meta = matched[0][1] if matched else {}

            work_dirs = []
            work_bytes = 0
            interp_files = []
            interp_bytes = 0
            xml_dir = ""
            for wdir, meta in matched:
                if not wdir.is_dir():
                    continue
                work_dirs.append(str(wdir))
                if not xml_dir and (wdir / "AnimeEditorPlus.xml").is_file():
                    xml_dir = str(wdir)
                # Count work dir size excluding interp/ so interp is reported distinctly
                work_bytes += _dir_size(wdir, skip_names=("interp",))
                idir = wdir / "interp"
                if idir.is_dir():
                    for f in sorted(idir.rglob("*")):
                        if f.is_file():
                            interp_files.append(str(f))
                            interp_bytes += _file_size(f)
                for cf in _extract_cache_files(meta, cache_dir):
                    # Only attribute cache file to this edit if not shared by another work record
                    if cache_ref_counts.get(str(cf).lower(), 0) <= 1 and str(cf) not in interp_files:
                        interp_files.append(str(cf))
                        interp_bytes += _file_size(cf)

            interp_meta = primary_meta.get("interp") or {}
            judge_meta = primary_meta.get("judge") or {}
            edits.append({
                "name": mp4.name,
                "path": str(mp4),
                "video_url": f"/edit-media/{quote(mp4.name)}",
                "size_bytes": st.st_size,
                "created": round(st.st_mtime, 3),
                "duration": primary_meta.get("duration"),
                "shots": primary_meta.get("shots"),
                "style": primary_meta.get("style") or "",
                "look": primary_meta.get("look") or primary_meta.get("adjustment_look") or "",
                "framing": primary_meta.get("framing") or "",
                "fx_intensity": primary_meta.get("fx_intensity") or "",
                "direction": primary_meta.get("direction") or "",
                "aesthetic": _extract_aesthetic(primary_meta.get("aesthetic_scorecard")),
                "transitions": primary_meta.get("transitions") or [],
                "judge_ok": judge_meta.get("ok"),
                "interp_shots": int(interp_meta.get("shots_interpolated") or 0),
                "work_dirs": work_dirs,
                "work_size_bytes": work_bytes,
                "interp_files": interp_files,
                "interp_size_bytes": interp_bytes,
                "has_xml": bool(xml_dir),
                "xml_dir": xml_dir,
            })

    cache_count = 0
    cache_bytes = 0
    if cache_dir.is_dir():
        for item in cache_dir.glob("*.mp4"):
            if item.is_file():
                cache_count += 1
                cache_bytes += _file_size(item)

    return {
        "edits": edits,
        "edits_dir": str(edits_dir),
        "interp_cache": {"count": cache_count, "size_bytes": cache_bytes},
    }


def delete_edit(master, name, delete_video=True, delete_work=True, delete_interp=True, extra_work_roots=()):
    """Delete a generated edit and optionally its dynamic work files and interpolated footage.

    Raw source clips and library entries are never touched.
    """
    master = Path(master).resolve()
    target_mp4 = _safe_edit_path(master, name)
    snapshot = list_edits(master, extra_work_roots)
    entry = next((item for item in snapshot["edits"] if item["name"] == target_mp4.name), None)
    if entry is None and not target_mp4.is_file():
        raise ValueError("Edit not found.")

    freed = 0
    deleted_video = False
    removed_work_dirs = 0
    removed_interp_files = 0
    work_root = (master / "work").resolve()
    cache_dir = _interp_cache_dir(master)

    if delete_interp and entry:
        for raw_file in entry.get("interp_files") or []:
            fpath = Path(raw_file).resolve()
            if _is_protected(master, fpath):
                continue
            if not (library.under(fpath, master) or any(library.under(fpath, Path(r).resolve()) for r in (extra_work_roots or ()))):
                continue
            if fpath.is_file():
                freed += _file_size(fpath)
                fpath.unlink(missing_ok=True)
                removed_interp_files += 1
        # Also remove empty interp/ dirs inside matched work dirs
        for raw_dir in entry.get("work_dirs") or []:
            idir = (Path(raw_dir) / "interp").resolve()
            if idir.is_dir() and not _is_protected(master, idir):
                if library.under(idir, master) or any(library.under(idir, Path(r).resolve()) for r in (extra_work_roots or ())):
                    freed += _dir_size(idir)
                    shutil.rmtree(idir, ignore_errors=True)

    if delete_work and entry:
        for raw_dir in entry.get("work_dirs") or []:
            wdir = Path(raw_dir).resolve()
            if not wdir.is_dir() or _is_protected(master, wdir):
                continue
            if not (library.under(wdir, master) or any(library.under(wdir, Path(r).resolve()) for r in (extra_work_roots or ()))):
                continue
            freed += _dir_size(wdir)
            shutil.rmtree(wdir, ignore_errors=True)
            removed_work_dirs += 1
            # Clean up empty parent session directory under work/
            parent = wdir.parent
            if parent != work_root and library.under(parent, work_root) and parent.is_dir():
                try:
                    if not any(parent.iterdir()):
                        parent.rmdir()
                except OSError:
                    pass

    if delete_video and target_mp4.is_file():
        freed += _file_size(target_mp4)
        target_mp4.unlink(missing_ok=True)
        deleted_video = True

    return {
        "name": target_mp4.name,
        "deleted_video": deleted_video,
        "removed_work_dirs": removed_work_dirs,
        "removed_interp_files": removed_interp_files,
        "freed_bytes": freed,
    }


def clear_interp_cache(master):
    """Remove all dynamically created interpolated proxy files from ``work/_interp_cache``."""
    cache_dir = _interp_cache_dir(master)
    removed = 0
    freed = 0
    if cache_dir.is_dir():
        for item in cache_dir.glob("*.mp4"):
            if item.is_file():
                freed += _file_size(item)
                item.unlink(missing_ok=True)
                removed += 1
    return {"removed": removed, "freed_bytes": freed}
