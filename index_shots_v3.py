"""CLI: Build or incrementally append ShotGraph V3 binary index (`library/shots_v3/`).

Run via CUDA venv:
    .venv\\Scripts\\python.exe index_shots_v3.py --child
    .venv\\Scripts\\python.exe index_shots_v3.py --files clip1.mp4 clip2.mp4 --append --json --child
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from src.editor import limits, media, paths, shot_indexer, shot_schema


def _norm_key(p: str | Path) -> str:
    try:
        s = str(Path(p).resolve())
    except OSError:
        s = str(p)
    return s.lower() if os.name == "nt" else s


def _collect_files(explicit_files: list[str] | None, limit_n: int = 0) -> list[tuple[str, Path]]:
    root = paths.FOOTAGE
    files: list[tuple[str, Path]] = []
    seen: set[str] = set()
    if explicit_files:
        for raw in explicit_files:
            fp = Path(raw)
            if not fp.is_file() or fp.suffix.lower() not in media.VIDEO:
                continue
            key = _norm_key(fp)
            if key in seen:
                continue
            seen.add(key)
            try:
                rel = fp.parent.resolve().relative_to(root.resolve())
                label = str(rel).replace("\\", "/")
            except ValueError:
                label = fp.parent.name
            files.append((label, fp.resolve()))
    else:
        for fp in sorted(root.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in media.VIDEO:
                continue
            key = _norm_key(fp)
            if key in seen:
                continue
            seen.add(key)
            rel = fp.parent.relative_to(root)
            label = str(rel).replace("\\", "/")
            files.append((label, fp.resolve()))
    if limit_n and limit_n > 0:
        files = files[:limit_n]
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description="Build ShotGraph V3 index on RTX 4070 FP16.")
    parser.add_argument("--files", nargs="*", help="Explicit video paths to index.")
    parser.add_argument("--append", action="store_true", help="Merge into existing out-dir index.")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary on stdout; logs on stderr.")
    parser.add_argument("--child", action="store_true", help="Run as child of an active AnimeEditor+ session.")
    parser.add_argument("--out-dir", default="", help="Output directory (default: library/shots_v3).")
    parser.add_argument("--skip-isnet", action="store_true", help="Skip ISNetDIS anime segmentation.")
    parser.add_argument("--limit", type=int, default=0, help="Optional max clip count for testing.")
    args = parser.parse_args()

    log = (lambda msg: print(msg, file=sys.stderr, flush=True)) if args.json else (lambda msg: print(msg, flush=True))
    limits.arm(claim_instance=not args.child, encode=True, gpu_worker=True)

    out_dir = Path(args.out_dir) if args.out_dir else shot_schema.SHOTS_V3_DIR
    files = _collect_files(args.files, limit_n=args.limit)
    if not files:
        payload = {"ok": False, "error": "No matching video files found."}
        print(json.dumps(payload))
        return 1

    log(f"ShotGraph V3 indexing {len(files)} video(s) -> {out_dir} (append={args.append}, skip_isnet={args.skip_isnet})")
    mon = limits.CommitMonitor(interval_s=1.0).start()
    t0 = time.perf_counter()
    try:
        summary = shot_indexer.index_library(
            files=files,
            out_dir=out_dir,
            append=args.append,
            skip_isnet=args.skip_isnet,
            log=log,
        )
    finally:
        commit = mon.stop()

    elapsed = round(time.perf_counter() - t0, 2)
    summary["ok"] = True
    summary["wall_s"] = elapsed
    summary["commit_telemetry"] = commit
    if args.json:
        print(json.dumps(summary))
    else:
        log(
            f"\nDone in {elapsed:.2f}s | shots={summary['shot_count']} frames={summary['frame_count']} "
            f"bridges={summary['impact_bridge_count']} empty_bg_rate={summary['empty_bg_rate']} "
            f"active_dur={summary['active_duration_s']}s errors={len(summary['errors'])}"
        )
        log(
            f"Peak commit: {commit['peak_system_commit_pct']}% | "
            f"Peak proc priv MB: {commit['peak_process_private_mb']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
