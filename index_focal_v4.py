"""CLI runner to build Flow V5 eye-magnet focal & edge sidecars for ShotGraph V3.

Run with:
    .\\.venv\\Scripts\\python.exe -B index_focal_v4.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.editor import focal_indexer


def main() -> int:
    stats = focal_indexer.index_all_focal(verbose=True)
    print(json.dumps(stats, indent=2))
    return 0 if stats["errors"] == 0 and stats["frames_filled"] == stats["frames_total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
