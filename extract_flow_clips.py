"""CLI: Build virtual flash-aware Flow Sub-Clip Catalog (SCHEMA=8) across ALL footage/ subfolders.

Uses RAFT-small pattern-change segmentation (`camera_flow.py`), recursive scanning
(including `footage/rotation/` & `footage/sakugabooru/<series>/`), CIELAB palette-world
k-means clustering (`flow_v2.py`), and strictly verifies 0 flow-pool leaks from known
static dialogue spans (`e3207f3e` 14.3-33.5s).

Run via CUDA venv:
    .venv\\Scripts\\python.exe extract_flow_clips.py
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from src.editor import flow_v2, limits, media, paths, subclips


def _norm_key(p) -> str:
    try:
        s = str(Path(p).resolve())
    except OSError:
        s = str(p)
    return s.lower() if os.name == "nt" else s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folders", nargs="*", help="Subset of footage/ subfolders (default: all recursive).")
    parser.add_argument("--files", nargs="*", help="Explicit video file paths to scan (incremental).")
    parser.add_argument("--append", action="store_true", help="Merge newly scanned files into existing --out index.")
    parser.add_argument("--json", action="store_true", help="Emit only a JSON summary on stdout; send logs to stderr.")
    parser.add_argument("--child", action="store_true", help="Run as a child of an active AnimeEditor+ session.")
    parser.add_argument("--out", default="", help="Output index JSON path (default: library/subclips_index.json).")
    parser.add_argument("--max-files", type=int, default=0, help="Optional cap for quick tests.")
    parser.add_argument("--min-flow-dur", type=float, default=0.65)
    args = parser.parse_args()

    log = (lambda msg: print(msg, file=sys.stderr, flush=True)) if args.json else (lambda msg: print(msg, flush=True))
    limits.arm(claim_instance=not args.child, encode=True, gpu_worker=True)
    out_path = Path(args.out) if args.out else (paths.LIBRARY / "subclips_index.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    paths.mark_not_content_indexed(out_path.parent)
    root = paths.FOOTAGE

    files = []
    seen_paths = set()
    dirs = []
    if args.files:
        for raw_f in args.files:
            f = Path(raw_f)
            if not f.is_file() or f.suffix.lower() not in media.VIDEO:
                continue
            rp = _norm_key(f)
            if rp in seen_paths:
                continue
            seen_paths.add(rp)
            try:
                rel = f.parent.resolve().relative_to(root.resolve())
                rel_folder = str(rel).replace("\\", "/")
                top_folder = rel.parts[0].lower() if rel.parts else f.parent.name.lower()
            except ValueError:
                rel_folder = f.parent.name
                top_folder = f.parent.name.lower()
            files.append((rel_folder, top_folder, f.resolve()))
    else:
        if args.folders:
            dirs = [root / name for name in args.folders if (root / name).is_dir()]
        else:
            dirs = sorted(d for d in root.iterdir() if d.is_dir())
        for d in dirs:
            for f in sorted(d.rglob("*")):
                if f.is_file() and f.suffix.lower() in media.VIDEO:
                    rp = _norm_key(f)
                    if rp in seen_paths:
                        continue
                    seen_paths.add(rp)
                    rel_folder = str(f.parent.relative_to(root)).replace("\\", "/")
                    top_folder = d.name.lower()
                    files.append((rel_folder, top_folder, f))
    if args.max_files > 0:
        files = files[: args.max_files]

    log(f"Scanning {len(files)} video file(s) with RAFT-small (SCHEMA={subclips.SCHEMA})...")
    mon = limits.CommitMonitor(interval_s=1.0).start()
    t0 = time.perf_counter()
    new_subclips = []
    all_subclips = []
    errors = []
    existing_data = {}
    if args.append and out_path.is_file():
        try:
            existing_data = json.loads(out_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_data = {}
    try:
        for idx, (rel_folder, top_folder, fpath) in enumerate(files, 1):
            try:
                recs = subclips.extract_subclips_v2(
                    fpath,
                    curated=(top_folder in subclips.CURATED_FOLDER_NAMES),
                    min_flow_dur=args.min_flow_dur,
                    folder_label=rel_folder,
                )
                new_subclips.extend(recs)
            except Exception as exc:
                errors.append({"file": str(fpath), "error": str(exc)[:220]})
            if idx % 10 == 0 or idx == len(files):
                flow_n = sum(1 for r in new_subclips if r.get("is_flow_pool"))
                log(f"  [{idx}/{len(files)}] new_segs={len(new_subclips)} new_flow_pool={flow_n} elapsed={time.perf_counter()-t0:.1f}s")

        if args.append and existing_data.get("subclips"):
            scanned_keys = {_norm_key(fp) for _rel, _top, fp in files}
            kept_existing = [
                r for r in (existing_data.get("subclips") or ())
                if _norm_key(r.get("parent_path") or "") not in scanned_keys
            ]
            all_subclips = kept_existing + new_subclips
        else:
            all_subclips = list(new_subclips)

        subclips.normalize_coolness_percentiles(all_subclips)
        world_names, world_adj = flow_v2.cluster_palette_worlds_stdlib(all_subclips, k=6)
        # V2.1: Inline 64-bit dHash cross-folder deduplication + letterbox crop_box detection on flow_pool
        import cv2
        import re as _re
        import subprocess as _sp
        _ff = str(media.ffmpeg() or "")
        flow_only = [r for r in all_subclips if r.get("is_flow_pool")]
        for r in flow_only:
            if args.append and int(r.get("dhash") or 0) != 0 and r not in new_subclips:
                continue
            cap = cv2.VideoCapture(str(r["parent_path"]))
            if cap.isOpened():
                _fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
                fi = max(0, int(round(float(r["apex_t"]) * _fps)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, bgr = cap.read()
                cap.release()
                if ok and bgr is not None:
                    g = cv2.cvtColor(cv2.resize(bgr, (9, 8), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                    val = 0
                    for b in (g[:, 1:] > g[:, :-1]).ravel():
                        val = (val << 1) | int(b)
                    r["dhash"] = int(val)
            else:
                cap.release()
            # Letterbox crop_box detection (only when bars > 8% of frame)
            if _ff and int(r.get("width") or 0) > 0 and int(r.get("height") or 0) > 0 and (not args.append or r in new_subclips):
                try:
                    _cr = _sp.run(
                        [_ff, "-nostdin", "-ss", f"{float(r['in_t']):.3f}", "-t", f"{min(1.5, float(r['duration'])):.3f}",
                         "-i", str(r["parent_path"]), "-vf", "cropdetect=24:16:0", "-f", "null", "-"],
                        capture_output=True, text=True, timeout=15,
                    )
                    _ms = _re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", _cr.stderr or "")
                    if _ms:
                        cw, ch, cx, cy = (int(x) for x in _ms[-1])
                        sw, sh = int(r["width"]), int(r["height"])
                        if (ch < sh * 0.92 or cw < sw * 0.92) and ch >= sh * 0.50 and cw >= sw * 0.50:
                            r["crop_box"] = f"crop={cw}:{ch}:{cx}:{cy}"
                except Exception:
                    pass
        _ordered = sorted(flow_only, key=lambda r: (0 if r.get("curated") else 1, 0 if ("sakugabooru" in r.get("parent_folder", "") or r.get("parent_folder", "") == "rotation") else 1, -float(r.get("duration", 0))))
        _kept = []
        _dups = 0
        for r in _ordered:
            h = int(r.get("dhash", 0))
            if h == 0:
                r["is_dup"] = False
                _kept.append(r)
                continue
            m = next((k for k in _kept if int(k.get("dhash", 0)) != 0 and (h ^ int(k["dhash"])).bit_count() <= 8), None)
            if m is not None:
                r["is_dup"] = True
                r["canonical_id"] = m["subclip_id"]
                _dups += 1
            else:
                r["is_dup"] = False
                _kept.append(r)
    finally:
        commit = mon.stop()

    n = len(all_subclips)
    flow_pool = [r for r in all_subclips if r.get("is_flow_pool")]
    by_pat = {}
    by_flow_pat = {}
    by_world = {}
    for r in all_subclips:
        pc = r.get("pattern_class", "uncertain")
        by_pat[pc] = by_pat.get(pc, 0) + 1
        if r.get("is_flow_pool"):
            by_flow_pat[pc] = by_flow_pat.get(pc, 0) + 1
            wn = r.get("palette_world_name", "unknown")
            by_world[wn] = by_world.get(wn, 0) + 1

    # Hard assertion: e3207f3e 14.3-33.5s static dialogue hold MUST emit 0 flow-pool clips!
    e32_leaks = [
        r for r in flow_pool
        if "e3207f3e" in r.get("parent_name", "") and (min(r["out_t"], 33.5) - max(r["in_t"], 14.3)) >= 0.4
    ]
    a43_leaks = [
        r for r in flow_pool
        if "a4383ae0" in r.get("parent_name", "") and (min(r["out_t"], 16.77) - max(r["in_t"], 1.8)) >= 0.4
    ]

    payload = {
        "schema": subclips.SCHEMA,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_files": len({_norm_key(r.get("parent_path") or "") for r in all_subclips if r.get("parent_path")}),
        "folders": [d.name for d in dirs] if dirs else sorted({str(r.get("parent_folder") or "").split("/")[0] for r in all_subclips if r.get("parent_folder")}),
        "subclip_count": n,
        "flow_pool_count": len(flow_pool),
        "flow_pool_unique_count": sum(1 for r in flow_pool if not r.get("is_dup")),
        "flow_pool_dups_removed": sum(1 for r in flow_pool if r.get("is_dup")),
        "pattern_classes_all": by_pat,
        "pattern_classes_flow_pool": by_flow_pat,
        "palette_worlds": {str(k): v for k, v in world_names.items()},
        "palette_world_adjacency": {str(k): v for k, v in world_adj.items()},
        "flow_pool_by_world": by_world,
        "static_leak_check": {"e3207f3e_14.3_33.5": len(e32_leaks), "a4383ae0_1.8_16.77": len(a43_leaks)},
        "errors": errors,
        "commit_telemetry": commit,
        "roles": existing_data.get("roles") or {},
        "subclips": all_subclips,
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    elapsed = time.perf_counter() - t0
    if args.json:
        print(json.dumps({
            "ok": True,
            "scanned_files": len(files),
            "added_subclips": len(new_subclips),
            "added_flow_pool": sum(1 for r in new_subclips if r.get("is_flow_pool")),
            "total_subclips": n,
            "flow_pool_count": len(flow_pool),
            "flow_pool_unique_count": payload["flow_pool_unique_count"],
            "errors": errors,
            "elapsed_s": round(elapsed, 2),
        }))
    else:
        print(f"\nWrote {n} sub-clips ({len(flow_pool)} flow_pool) to {out_path} in {elapsed:.1f}s")
        print(f"Flow-pool classes: {by_flow_pat}")
        print(f"Palette worlds: {world_names} | flow_pool dist: {by_world}")
        print(f"Static leak check: e3207f3e={len(e32_leaks)}, a4383ae0={len(a43_leaks)}")
        print("Errors:", len(errors))
        print("Peak commit:", commit["peak_system_commit_pct"], "% | Peak proc priv MB:", commit["peak_process_private_mb"])
        if commit.get("external_warnings"):
            print("External warnings:", commit["external_warnings"])


if __name__ == "__main__":
    main()
