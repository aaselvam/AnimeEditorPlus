"""One-click installer for DaVinci Resolve 18.6 Free assets.

Syncs:
  1. Fusion .setting Effects, Transitions, and Titles -> Fusion/Templates/Edit/.../AnimeEditorPlus/
  2. AEP_Assemble_Edit.lua -> Fusion/Scripts/Utility/
  3. All 33x33x33 .cube LUTs -> %ProgramData%\\Blackmagic Design\\DaVinci Resolve\\Support\\LUT\\AnimeEditorPlus\\
     (falls back to %APPDATA%\\...\\LUT\\AnimeEditorPlus\\ if ProgramData is read-only)

Usage:
  python -B -S install_resolve_presets.py
  python -B -S install_resolve_presets.py --dry-run
  python -B -S install_resolve_presets.py --check
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from src.resolve import presets


def _plan_copies() -> list[tuple[Path, Path, str]]:
    """Return list of (src, dst, category) pairs without mutating disk."""
    written = presets.write()
    tmpl_root = presets.templates()
    pairs: list[tuple[Path, Path, str]] = []
    for src in written:
        kind = src.parent.name if src.parent.name in ("Effects", "Transitions", "Titles") else "Effects"
        dst = tmpl_root / "Edit" / kind / "AnimeEditorPlus" / src.name
        pairs.append((src, dst, kind))

    lua_src = presets.lua_script_path()
    if lua_src.is_file():
        lua_dst = presets.scripts_dir() / "Utility" / lua_src.name
        pairs.append((lua_src, lua_dst, "LuaScript"))

    lut_src_dir = presets.OUT / "luts"
    if lut_src_dir.is_dir():
        lut_dst_dir = presets.luts_dir()
        for cube in sorted(lut_src_dir.glob("*.cube")):
            pairs.append((cube, lut_dst_dir / cube.name, "LUT"))
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser(description="Install AnimeEditorPlus presets for DaVinci Resolve 18.6 Free.")
    parser.add_argument("--dry-run", action="store_true", help="Print what would be copied without writing files.")
    parser.add_argument("--check", action="store_true", help="Verify installed files exist in Resolve directories.")
    args = parser.parse_args()

    pairs = _plan_copies()
    if args.check:
        missing = [str(dst) for _src, dst, _cat in pairs if not dst.is_file()]
        print(f"Checked {len(pairs)} Resolve assets; missing={len(missing)}")
        for m in missing:
            print(f"  MISSING: {m}")
        return 0 if not missing else 1

    counts: dict[str, int] = {}
    fallback_luts = presets.templates().parent.parent / "LUT" / "AnimeEditorPlus"
    used_fallback_luts = False
    for src, dst, cat in pairs:
        if args.dry_run:
            print(f"[dry-run] {cat}: {src.name} -> {dst}")
            counts[cat] = counts.get(cat, 0) + 1
            continue
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            counts[cat] = counts.get(cat, 0) + 1
        except OSError as exc:
            if cat == "LUT":
                fb_dst = fallback_luts / src.name
                fb_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, fb_dst)
                used_fallback_luts = True
                counts[cat] = counts.get(cat, 0) + 1
            else:
                print(f"ERROR copying {src} -> {dst}: {exc}", file=sys.stderr)
                return 2

    mode_lbl = "Dry-run" if args.dry_run else "Installed"
    print(f"{mode_lbl} AnimeEditorPlus assets for DaVinci Resolve 18.6 Free:")
    for cat in ("Transitions", "Effects", "Titles", "LuaScript", "LUT"):
        if cat in counts:
            print(f"  {cat:<12}: {counts[cat]}")
    if used_fallback_luts:
        print(f"  (Note: LUTs fell back to user folder: {fallback_luts})")
    print("\nQuick Start in DaVinci Resolve 18.6 Free:")
    print("  1. Open or create a 24 fps project.")
    print("  2. Workspace -> Scripts -> Utility -> AEP_Assemble_Edit")
    print("  3. Pick work/<edit_name>/resolve_manifest.json (auto-loads FCPXML 1.10, Rec.709, LUT, titles, macros).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
