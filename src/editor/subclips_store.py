"""Pure-stdlib sub-clip catalog reader, readiness checker, and media resolver.

Reads ``library/subclips_index.json``, ``library/subclips_embeddings_meta.json``,
and ``library/subclips_siglip256_ids.json`` without importing numpy/torch/cv2.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def _norm_key(value) -> str:
    text = str(value or "")
    if not text:
        return ""
    try:
        text = str(Path(text).resolve())
    except OSError:
        pass
    return text.lower() if os.name == "nt" else text


def _load_json(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_subclip_catalog(library_dir: Path | str) -> dict:
    """Load sub-clip metadata and embedding ID sets from ``library_dir``.

    Prefers ``shots_v3/shots_v3_meta.json`` (virtual sub-clips view) when present
    in ``library_dir``; falls back to legacy ``subclips_index.json`` otherwise so
    synthetic test temp dirs continue working unchanged.
    """
    lib = Path(library_dir)
    v3_meta = lib / "shots_v3" / "shots_v3_meta.json"
    idx_data = None
    v3_vit_ids: set[str] = set()
    v3_sig_ids: set[str] = set()
    if v3_meta.is_file():
        try:
            from . import shot_schema
            slib = shot_schema.ShotLibraryV3.load(lib / "shots_v3")
            idx_data = slib.export_virtual_subclips_view()
            all_ids = [str(s.get("subclip_id") or "") for s in (idx_data.get("subclips") or ()) if s.get("subclip_id")]
            if (lib / "shots_v3" / "shots_v3_emb.bin").is_file():
                v3_vit_ids = set(all_ids)
            sig_sidecar = _load_json(lib / "shots_v3" / "shots_v3_siglip_ids.json")
            if (lib / "shots_v3" / "shots_v3_siglip.fp16.npy").is_file():
                if isinstance(sig_sidecar, list) and sig_sidecar:
                    v3_sig_ids = {str(x) for x in sig_sidecar if x}
                elif isinstance(sig_sidecar, dict):
                    s_list = sig_sidecar.get("shot_ids") or sig_sidecar.get("ids") or []
                    v3_sig_ids = {str(x) for x in s_list if x} if s_list else set(all_ids)
                else:
                    v3_sig_ids = set(all_ids)
        except Exception:
            idx_data = None

    if idx_data is None:
        idx_data = _load_json(lib / "subclips_index.json") or {}
    subclips = [s for s in (idx_data.get("subclips") or ()) if isinstance(s, dict)]

    if v3_vit_ids or v3_sig_ids:
        vitb16_ids = v3_vit_ids
        siglip_ids = v3_sig_ids
    else:
        meta = _load_json(lib / "subclips_embeddings_meta.json") or {}
        meta_ids = {str(x) for x in (meta.get("subclip_ids") or ()) if x}

        vitb16_npy = lib / "subclips_clip_vitb16.fp16.npy"
        vitb16_ids = meta_ids if vitb16_npy.is_file() else set()

        siglip_npy = lib / "subclips_siglip256.fp16.npy"
        siglip_sidecar = _load_json(lib / "subclips_siglip256_ids.json")
        if isinstance(siglip_sidecar, list):
            siglip_list = siglip_sidecar
        elif isinstance(siglip_sidecar, dict):
            siglip_list = siglip_sidecar.get("subclip_ids") or siglip_sidecar.get("ids") or []
        else:
            siglip_list = []
        if siglip_npy.is_file():
            siglip_ids = {str(x) for x in siglip_list if x} if siglip_list else set(meta_ids)
        else:
            siglip_ids = set()

    by_path: dict[str, list[dict]] = {}
    by_name: dict[str, list[dict]] = {}
    by_id: dict[str, dict] = {}
    for rec in subclips:
        sid = str(rec.get("subclip_id") or "")
        if sid:
            by_id[sid] = rec
        pk = _norm_key(rec.get("parent_path"))
        if pk:
            by_path.setdefault(pk, []).append(rec)
        pname = str(rec.get("parent_name") or "").strip().lower()
        if not pname and rec.get("parent_path"):
            pname = Path(str(rec["parent_path"])).name.lower()
        if pname:
            by_name.setdefault(pname, []).append(rec)

    return {
        "schema": idx_data.get("schema") or 0,
        "subclips": subclips,
        "vitb16_ids": vitb16_ids,
        "siglip_ids": siglip_ids,
        "by_path": by_path,
        "by_name": by_name,
        "by_id": by_id,
    }


def parent_status(clip_path, source_path, library_dir: Path | str, catalog: dict | None = None) -> dict:
    """Compute sub-clip & embedding readiness status for a single parent clip."""
    cat = catalog if catalog is not None else load_subclip_catalog(library_dir)
    matches = []
    for candidate in (source_path, clip_path):
        pk = _norm_key(candidate)
        if pk and pk in cat["by_path"]:
            matches = cat["by_path"][pk]
            break
    if not matches:
        for candidate in (source_path, clip_path):
            if not candidate:
                continue
            pname = Path(str(candidate)).name.lower()
            if pname and pname in cat["by_name"]:
                matches = cat["by_name"][pname]
                break

    total = len(matches)
    flow_unique = [r for r in matches if r.get("is_flow_pool") and not r.get("is_dup")]
    flow_count = len(flow_unique)
    flow_ids = [str(r.get("subclip_id") or "") for r in flow_unique if r.get("subclip_id")]

    vitb16_ready = bool(flow_ids) and all(sid in cat["vitb16_ids"] for sid in flow_ids)
    siglip_ready = bool(flow_ids) and all(sid in cat["siglip_ids"] for sid in flow_ids)

    if flow_count > 0 and vitb16_ready:
        state = "ready"
    elif flow_count > 0:
        state = "needs_embed"
    elif total > 0:
        state = "no_flow"
    else:
        state = "unindexed"

    return {
        "ready_state": state,
        "subclip_total": total,
        "subclip_flow_count": flow_count,
        "subclips_indexed": total > 0,
        "vitb16_ready": vitb16_ready,
        "siglip_ready": siglip_ready,
        "embedded": state == "ready",
    }


def list_subclips(library_dir: Path | str) -> dict:
    """Return summary counts and UI-friendly sub-clip cards from ``library_dir``."""
    cat = load_subclip_catalog(library_dir)
    vit_ids = cat["vitb16_ids"]
    sig_ids = cat["siglip_ids"]

    items = []
    pattern_counts: dict[str, int] = {}
    world_counts: dict[str, int] = {}
    role_counts: dict[str, int] = {}
    flow_pool = 0
    unique_flow = 0
    curated_count = 0
    vit_count = 0
    sig_count = 0

    for rec in cat["subclips"]:
        sid = str(rec.get("subclip_id") or "")
        if not sid:
            continue
        is_flow = bool(rec.get("is_flow_pool"))
        is_dup = bool(rec.get("is_dup"))
        is_curated = bool(rec.get("curated"))
        v_ok = sid in vit_ids
        s_ok = sid in sig_ids
        if is_flow:
            flow_pool += 1
            if not is_dup:
                unique_flow += 1
        if is_curated:
            curated_count += 1
        if v_ok:
            vit_count += 1
        if s_ok:
            sig_count += 1

        pat = str(rec.get("pattern_class") or "uncertain")
        world = str(rec.get("palette_world_name") or "unknown")
        role = str(rec.get("role") or "")
        pattern_counts[pat] = pattern_counts.get(pat, 0) + 1
        world_counts[world] = world_counts.get(world, 0) + 1
        if role:
            role_counts[role] = role_counts.get(role, 0) + 1

        ppath = str(rec.get("parent_path") or "")
        exists = bool(ppath and Path(ppath).is_file())
        items.append({
            "subclip_id": sid,
            "parent_name": str(rec.get("parent_name") or (Path(ppath).name if ppath else "")),
            "parent_folder": str(rec.get("parent_folder") or ""),
            "width": int(rec.get("width") or 0),
            "height": int(rec.get("height") or 0),
            "fps": round(float(rec.get("fps") or 24.0), 3),
            "in_t": round(float(rec.get("in_t") or 0.0), 3),
            "out_t": round(float(rec.get("out_t") or 0.0), 3),
            "apex_t": round(float(rec.get("apex_t") or 0.0), 3),
            "duration": round(float(rec.get("duration") or max(0.0, float(rec.get("out_t") or 0.0) - float(rec.get("in_t") or 0.0))), 3),
            "pattern_class": pat,
            "palette_world_name": world,
            "role": role,
            "coolness_pct": round(float(rec.get("coolness_pct") or 0.0), 1),
            "curated": is_curated,
            "is_flow_pool": is_flow,
            "is_dup": is_dup,
            "vitb16_ready": v_ok,
            "siglip_ready": s_ok,
            "ready": bool(is_flow and not is_dup and v_ok),
            "exists": exists,
            "video_url": f"/subclip-media/{sid}",
        })

    # Order curated & unique flow sub-clips first by coolness descending.
    items.sort(key=lambda r: (
        0 if (r["is_flow_pool"] and not r["is_dup"]) else 1,
        0 if r["curated"] else 1,
        -float(r["coolness_pct"]),
        r["parent_name"].lower(),
        float(r["in_t"]),
    ))

    return {
        "schema": cat["schema"],
        "summary": {
            "total": len(items),
            "flow_pool": flow_pool,
            "unique_flow_pool": unique_flow,
            "curated": curated_count,
            "vitb16_count": vit_count,
            "siglip_count": sig_count,
            "pattern_classes": pattern_counts,
            "palette_worlds": world_counts,
            "roles": role_counts,
        },
        "subclips": items,
    }


def resolve_subclip_media(library_dir: Path | str, subclip_id: str) -> Path | None:
    """Safely resolve a cataloged ``subclip_id`` to its existing parent video file."""
    sid = str(subclip_id or "").strip()
    if not sid or "/" in sid or "\\" in sid or ".." in sid:
        return None
    cat = load_subclip_catalog(library_dir)
    rec = cat["by_id"].get(sid)
    if not rec:
        return None
    ppath = str(rec.get("parent_path") or "")
    if not ppath:
        return None
    target = Path(ppath)
    return target if target.is_file() else None
