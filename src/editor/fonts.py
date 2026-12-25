"""Pure-stdlib font discovery and vibe-based AMV font picker.

Scans BOTH:
  - User-installed fonts in ``%LOCALAPPDATA%\\Microsoft\\Windows\\Fonts`` (e.g. ``Moonscape Demo.otf``)
  - Curated system AMV fonts in ``C:\\Windows\\Fonts`` (e.g. ``SoukouMincho.ttf``, ``georgia.ttf``)

Reads the SFNT ``name`` table directly in stdlib ``struct`` so no Pillow/fontTools
is required under ``python -B -S``.
"""
from __future__ import annotations

import os
import struct
from pathlib import Path

_FONT_EXTS = (".ttf", ".otf")
_CURATED_SYSTEM_FONTS = (
    ("SoukouMincho.ttf", "editorial"),
    ("georgia.ttf", "editorial"),
    ("georgiab.ttf", "editorial"),
    ("georgiai.ttf", "romance"),
    ("Montserrat.ttf", "cyberpunk"),
    ("bahnschrift.ttf", "cyberpunk"),
    ("impact.ttf", "action"),
    ("times.ttf", "editorial"),
    ("timesbd.ttf", "editorial"),
    ("pala.ttf", "romance"),
    ("consola.ttf", "cyberpunk"),
    ("Inkfree.ttf", "romance"),
)

# Priority order per visual look / mood when font_choice == "auto".
_VIBE_PREFERENCES: dict[str, tuple[str, ...]] = {
    "cyberpunk_neon": ("daggersquare", "airobotech", "sprintura", "montserrat", "bahnschrift", "consola"),
    "dream_romance": ("rosehot", "cormorantsc", "moonscape", "edition", "pala", "georgia"),
    "bloom": ("rosehot", "cormorantsc", "moonscape", "pala", "georgia"),
    "dark_trance": ("moonscape", "soukoumincho", "nightmare", "death-font", "edition", "georgia"),
    "ink": ("soukoumincho", "moonscape", "death-font", "times", "georgia"),
    "night": ("moonscape", "cormorantsc", "soukoumincho", "edition", "georgia"),
    "cinema_halation": ("moonscape", "edition", "cormorantsc", "rayandglow", "soukoumincho", "georgia"),
    "ember": ("moonscape", "edition", "rayandglow", "cormorantsc", "impact", "georgia"),
    "heat": ("moonscape", "rayandglow", "sprintura", "impact", "bahnschrift", "georgia"),
    "default": ("moonscape", "edition", "cormorantsc", "soukoumincho", "georgia"),
}


def _infer_vibe(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("dagger", "airobo", "sprintura", "cyber", "bahnschrift", "montserrat", "consola")):
        return "cyberpunk"
    if any(k in low for k in ("rosehot", "cormorant", "pala", "inkfree", "romance", "gabriola")):
        return "romance"
    if any(k in low for k in ("nightmare", "death", "soukou")):
        return "dark"
    if any(k in low for k in ("arcade", "alagard", "pixel")):
        return "retro"
    if any(k in low for k in ("rayandglow", "impact", "argentum")):
        return "action"
    if any(k in low for k in ("moonscape", "edition", "georgia", "times")):
        return "editorial"
    return "general"


def _read_ttf_family(path: Path) -> str:
    """Read font family name (nameID=1) from SFNT TTF/OTF binary header."""
    try:
        data = path.read_bytes()
        if len(data) < 12:
            return path.stem
        sfnt_ver, num_tables = struct.unpack_from(">IH", data, 0)
        if sfnt_ver not in (0x00010000, 0x4F54544F, 0x74727565):  # TTF, OTTO (CFF/OTF), true
            return path.stem
        name_offset = None
        for i in range(num_tables):
            off = 12 + i * 16
            if off + 16 > len(data):
                break
            tag = data[off:off + 4]
            if tag == b"name":
                name_offset = struct.unpack_from(">I", data, off + 8)[0]
                break
        if name_offset is None or name_offset + 6 > len(data):
            return path.stem
        _fmt, count, str_offset = struct.unpack_from(">HHH", data, name_offset)
        storage = name_offset + str_offset
        best_win = None
        best_mac = None
        for i in range(count):
            rec_off = name_offset + 6 + i * 12
            if rec_off + 12 > len(data):
                break
            pid, eid, _lid, nid, length, offset = struct.unpack_from(">HHHHHH", data, rec_off)
            if nid != 1:  # Font Family Name
                continue
            start = storage + offset
            end = start + length
            if end > len(data):
                continue
            raw = data[start:end]
            if pid == 3 and eid in (1, 10):  # Windows Unicode UTF-16BE
                text = raw.decode("utf-16-be", errors="ignore").strip("\x00 ").strip()
                if text:
                    best_win = text
                    break
            elif pid == 0:  # Unicode
                text = raw.decode("utf-16-be", errors="ignore").strip("\x00 ").strip()
                if text and best_win is None:
                    best_win = text
            elif pid == 1 and eid == 0 and best_mac is None:  # Mac Roman
                text = raw.decode("latin-1", errors="ignore").strip("\x00 ").strip()
                if text:
                    best_mac = text
        return best_win or best_mac or path.stem
    except OSError:
        return path.stem


def _make_font_entry(path: Path, source: str, default_vibe: str | None = None) -> dict:
    family = _read_ttf_family(path)
    fid = path.stem.lower().replace(" ", "_")
    vibe = default_vibe or _infer_vibe(f"{family} {path.stem}")
    label = f"{family} ({path.stem})" if family.lower().replace(" ", "") != path.stem.lower().replace(" ", "") else family
    return {
        "id": fid,
        "family": family,
        "label": label,
        "path": str(path),
        "source": source,
        "vibe": vibe,
    }


def list_available_fonts() -> list[dict]:
    """Return user-installed custom fonts first, followed by curated system AMV fonts."""
    out: list[dict] = []
    seen_ids: set[str] = set()

    local_appdata = os.environ.get("LOCALAPPDATA", "")
    user_dir = Path(local_appdata) / "Microsoft" / "Windows" / "Fonts" if local_appdata else None
    if user_dir and user_dir.is_dir():
        for fp in sorted(user_dir.iterdir(), key=lambda p: p.name.lower()):
            if not fp.is_file() or fp.suffix.lower() not in _FONT_EXTS:
                continue
            entry = _make_font_entry(fp, source="user")
            if entry["id"] in seen_ids:
                continue
            seen_ids.add(entry["id"])
            out.append(entry)

    sys_dir = Path(r"C:\Windows\Fonts")
    if sys_dir.is_dir():
        for fname, vibe in _CURATED_SYSTEM_FONTS:
            fp = sys_dir / fname
            if not fp.is_file():
                continue
            entry = _make_font_entry(fp, source="system", default_vibe=vibe)
            if entry["id"] in seen_ids:
                continue
            seen_ids.add(entry["id"])
            out.append(entry)

    return out


def pick_font_for_vibe(
    font_choice: str = "auto",
    look: str = "auto",
    style: str = "flow",
    bpm: float = 120.0,
    energy: float = 0.5,
) -> dict:
    """Resolve an explicit font choice OR pick the best font for the edit's vibe/look."""
    _ = bpm, energy
    available = list_available_fonts()
    if not available:
        return {"id": "default", "family": "Georgia", "label": "Georgia", "path": "", "source": "fallback", "vibe": "editorial"}

    choice = str(font_choice or "auto").strip()
    choice_low = choice.lower()
    if choice_low and choice_low not in ("auto", "vibe", "default"):
        # Direct match by id, family, or filename stem
        norm_choice = choice_low.replace(" ", "_")
        for f in available:
            stem_low = Path(f["path"]).stem.lower()
            if (
                f["id"] == norm_choice
                or f["family"].lower() == choice_low
                or stem_low == choice_low
                or norm_choice in f["id"]
                or choice_low in f["family"].lower()
            ):
                return f
        # Literal existing file path fallback
        cand_p = Path(choice)
        if cand_p.is_file():
            return _make_font_entry(cand_p, source="custom")

    look_key = str(look or "auto").strip().lower()
    if look_key in ("auto", "native", ""):
        style_map = {
            "ink": "ink",
            "leak": "cinema_halation",
            "zoom": "cyberpunk_neon",
            "whip": "heat",
            "mix": "ember",
        }
        look_key = style_map.get(str(style or "flow").strip().lower(), "default")

    prefs = _VIBE_PREFERENCES.get(look_key, _VIBE_PREFERENCES["default"])
    for needle in prefs:
        for f in available:
            hay = f"{f['id']} {f['family']}".lower()
            if needle in hay:
                # Prefer Regular/main weight over Light/Oblique variants when auto-picking
                if "light" in hay or "oblique" in hay or "italic" in hay:
                    continue
                return f
        for f in available:
            hay = f"{f['id']} {f['family']}".lower()
            if needle in hay:
                return f

    return available[0]
