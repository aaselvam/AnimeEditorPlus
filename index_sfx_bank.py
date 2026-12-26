"""Index local SFX bank WAVs with spectral features, transient peaks, and strict guardrails.

Scans:
  - <bank_dir>/weapons/     (Adobe Audition weapon WAVs - NOT copied into Git!)
  - <bank_dir>/cc0_wyzowl/  (CC0 1.0 wyzowl/sfx-kit WAVs)

Writes:
  - <bank_dir>/index.json

Run with project venv for fast NumPy FFT:
  .\\.venv\\Scripts\\python.exe index_sfx_bank.py
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import wave
from collections import Counter
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None  # Pure-stdlib fallback is avoided for full bank runs, guarded below.

DEFAULT_BANK_DIR = Path.home() / "Documents" / "animeeditorplus_projects" / "sfx" / "_bank"
DEFAULT_WYZOWL_META_CANDIDATES = (
    DEFAULT_BANK_DIR / "cc0_wyzowl" / "sounds.json",
    DEFAULT_BANK_DIR / "cc0_wyzowl" / "cc0_wyzowl_manifest.json",
    Path(
        r"C:\Users\aryas\.gemini\antigravity\brain\f7e64c35-77ff-4bb6-b5e2-5d0cba639d8f"
        r"\scratch\swarm_research\foley_research\cc0_wyzowl_manifest.json"
    ),
    Path(
        r"C:\Users\aryas\.gemini\antigravity\brain\f7e64c35-77ff-4bb6-b5e2-5d0cba639d8f"
        r"\scratch\swarm_research\foley_research\wyzowl_sounds.json"
    ),
)

FIREARM_MECH_TOKENS = (
    "cock", "slide", "safety", "clip", "dry fire", "dry-fire", "dryfire",
    "bolt", "reload", "mag ", "magazine", "chamber", "hammer", "trigger",
    "pin ", "pull pin", "pump", "action", "lever", "latch", "cylinder",
    "eject", "load ", "unload", "spin", "insert", "lock", "unlock",
)
GUN_SHOT_TOKENS = (
    "gunshot", "gun shot", "machine gun", "thompson", "submachine", "cannon fire",
    "pistol", "rifle", "shotgun", "revolver", "sniper", "smg", "uzi", "mp5",
    "ak47", "ak-47", "m16", "m4", "glock", "barret", "beretta", "colt", "mac10",
    "mac-10", "musket", "flintlock", "artillery", "howitzer", "bazooka",
    "rpg", "mortar", "blunderbuss", "carbine", "derringer", "magnum", "luger",
    "mauser", "winchester", "remington", "desert eagle", "auto fire",
    "automatic fire", "single shot", "burst fire", "rapid fire",
    "silenced", "suppressed", "cannon", "firearm", "gun ", "guns ",
    "handgun", "shot ", "shots", "shooting", "blast",
)
SHELL_CASING_TOKENS = ("shell", "casing", "brass", "bullet drop", "shells")
GRENADE_TOKENS = ("grenade", "landmine", "mine ", "bomb", "dynamite")
MELEE_WEAPON_TOKENS = (
    "sword", "blade", "katana", "knife", "dagger", "axe", "hatchet",
    "mace", "flail", "halberd", "spear", "lance", "rapier", "scimitar",
    "claymore", "broad sword", "broadsword", "saber", "sabre", "staff",
    "club", "hammer", "whip", "shield", "armor", "arrow", "bow",
)

ALL_CATEGORIES = (
    "sub_drop",
    "air_whoosh_bright",
    "weapon_whip_dark",
    "cloth_rustle",
    "reverse_whoosh",
    "blade_draw",
    "blade_clang",
    "metal_tail",
    "body_hit",
    "riser",
    "faller",
    "glitch",
    "shimmer_spark",
    "gun_mech",
    "gun_shot",
)


def _norm_tokens(name: str) -> str:
    s = name.lower().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", s).strip()


def _has_any(text: str, words: tuple[str, ...]) -> bool:
    padded = f" {text} "
    return any(w in text if " " in w or "-" in w else f" {w} " in padded or w in text for w in words)


def _has_word(text: str, words: tuple[str, ...]) -> bool:
    tokens = set(re.findall(r"[a-z0-9]+", text))
    return any(w in tokens for w in words)


def _load_wyzowl_meta(explicit_path: Path | None = None) -> dict[str, dict]:
    """Return mapping of lower filename stem -> metadata dict containing sync_at_s."""
    candidates = [explicit_path] if explicit_path else list(DEFAULT_WYZOWL_META_CANDIDATES)
    meta: dict[str, dict] = {}
    for p in candidates:
        if not p or not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, list):
            for row in data:
                if not isinstance(row, dict):
                    continue
                fname = row.get("file") or ""
                stem = Path(fname).stem.lower() or str(row.get("id") or "").lower()
                if not stem:
                    continue
                sync_s = row.get("sync_at_s")
                if sync_s is None and isinstance(row.get("sync"), dict):
                    sync_s = row["sync"].get("at")
                if sync_s is not None and stem not in meta:
                    meta[stem] = {
                        "sync_at_s": float(sync_s),
                        "timing": row.get("timing"),
                        "category": row.get("category"),
                        "level": row.get("level"),
                    }
        elif isinstance(data, dict):
            sounds = data.get("sounds") or []
            for row in sounds:
                if not isinstance(row, dict):
                    continue
                fname = row.get("file") or ""
                stem = Path(fname).stem.lower() or str(row.get("id") or "").lower()
                sync_obj = row.get("sync") if isinstance(row.get("sync"), dict) else {}
                sync_s = sync_obj.get("at", row.get("sync_at_s"))
                if stem and sync_s is not None and stem not in meta:
                    meta[stem] = {
                        "sync_at_s": float(sync_s),
                        "timing": row.get("timing"),
                        "category": row.get("category"),
                        "level": row.get("level"),
                    }
    return meta


def _read_wav_mono(path: Path) -> tuple[object, int, int, int]:
    """Read PCM WAV into float32 mono array (-1..1), returning (mono, sr, channels, total_frames)."""
    with wave.open(str(path), "rb") as w:
        channels = w.getnchannels()
        sampwidth = w.getsampwidth()
        sr = w.getframerate()
        nframes = w.getnframes()
        # Cap read length for very long ambiences (12s max for indexing speed & RAM)
        read_frames = min(nframes, sr * 12)
        raw = w.readframes(read_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8)
        n_samp = (len(b) // 3) * 3
        b = b[:n_samp].reshape(-1, 3).astype(np.int32)
        vals = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
        data = vals.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width {sampwidth} for {path}")

    if channels > 1:
        usable = (len(data) // channels) * channels
        data = data[:usable].reshape(-1, channels).mean(axis=1)
    return data, int(sr), int(channels), int(nframes)


def _db(val: float) -> float:
    return round(20.0 * math.log10(max(float(val), 1e-6)), 2)


def _transient_attack_peak_ms(mono: object, sr: int) -> float:
    """Find steepest short-window (4ms) RMS attack slope peak in milliseconds."""
    n = len(mono)
    if n <= 1 or sr <= 0:
        return 0.0
    win = max(16, int(round(0.004 * sr)))
    if n < win * 2:
        idx = int(np.argmax(np.abs(mono)))
        return round(1000.0 * idx / sr, 2)
    # 1ms hop for crisp transient localization
    hop = max(1, int(round(0.001 * sr)))
    sq = mono.astype(np.float64) ** 2
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(0, n - win + 1, hop)
    rms = np.sqrt(np.maximum(0.0, (csum[starts + win] - csum[starts]) / win))
    if len(rms) < 2:
        return 0.0
    slopes = np.diff(rms)
    max_slope = float(np.max(slopes)) if len(slopes) else 0.0
    peak_rms = float(np.max(rms)) if len(rms) else 0.0
    if peak_rms < 1e-5:
        return 0.0
    # Steepest attack slope peak
    slope_idx = int(np.argmax(slopes)) + 1
    # If the sound is a slow swell/riser where the true peak is much later than the slope peak,
    # still report the RMS energy peak only if attack slope is tiny relative to peak RMS.
    if max_slope < peak_rms * 0.08:
        t_idx = int(np.argmax(rms))
    else:
        t_idx = slope_idx
    center_samp = starts[t_idx] + win * 0.5
    return round(1000.0 * float(center_samp) / sr, 2)


def _spectral_profile(mono: object, sr: int) -> dict[str, float]:
    """Compute FFT band energy ratios (20-120, 120-500, 500-2500, 2500-12000) & centroid."""
    n = len(mono)
    if n < 64 or sr <= 0:
        return {
            "sub_20_120": 0.0,
            "low_120_500": 0.0,
            "mid_500_2500": 0.0,
            "high_2500_12000": 0.0,
            "spectral_centroid_hz": 0.0,
        }
    # Analyze up to 6s centered around loudest frame for accuracy on long tails/ambience
    max_fft_n = min(n, sr * 6)
    if n > max_fft_n:
        p_idx = int(np.argmax(np.abs(mono)))
        half = max_fft_n // 2
        s0 = max(0, min(n - max_fft_n, p_idx - half))
        seg = mono[s0:s0 + max_fft_n]
    else:
        seg = mono
    seg = seg.astype(np.float64) - float(np.mean(seg))
    # Window to avoid edge leakage
    win = np.hanning(len(seg))
    spec = np.fft.rfft(seg * win)
    power = (spec.real ** 2 + spec.imag ** 2)
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)

    band_mask = (freqs >= 20.0) & (freqs <= 12000.0)
    total_e = float(np.sum(power[band_mask]))
    if total_e <= 1e-18:
        return {
            "sub_20_120": 0.0,
            "low_120_500": 0.0,
            "mid_500_2500": 0.0,
            "high_2500_12000": 0.0,
            "spectral_centroid_hz": 0.0,
        }

    def ratio(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs < hi)
        return float(np.sum(power[m])) / total_e

    sub = ratio(20.0, 120.0)
    low = ratio(120.0, 500.0)
    mid = ratio(500.0, 2500.0)
    high = ratio(2500.0, 12000.001)
    # Energy-weighted spectral centroid across 20..nyquist
    valid = freqs >= 20.0
    v_total = float(np.sum(power[valid])) or total_e
    centroid = float(np.sum(freqs[valid] * power[valid]) / v_total)

    return {
        "sub_20_120": round(sub, 4),
        "low_120_500": round(low, 4),
        "mid_500_2500": round(mid, 4),
        "high_2500_12000": round(high, 4),
        "spectral_centroid_hz": round(centroid, 1),
    }


def _classify(entry: dict) -> list[str]:
    """Classify a WAV entry into one or more categories using strict spectral + token guardrails."""
    src = entry["source"]
    name_norm = _norm_tokens(entry["name"])
    sub = entry["sub_20_120"]
    mid = entry["mid_500_2500"]
    high = entry["high_2500_12000"]
    ctr = entry["spectral_centroid_hz"]
    dur_ms = entry["dur_ms"]

    cats: list[str] = []

    is_shell = _has_any(name_norm, SHELL_CASING_TOKENS)
    is_grenade = _has_any(name_norm, GRENADE_TOKENS)
    is_ambience = "ambience" in name_norm or "battlefield" in name_norm
    is_bow_arrow = "arrow" in name_norm or "crossbow" in name_norm or "cross bow" in name_norm
    is_dry_fire = "dry fire" in name_norm or "dryfire" in name_norm
    is_shell_mech = is_shell and _has_any(name_norm, FIREARM_MECH_TOKENS)
    is_gun_mech = (
        src == "weapons"
        and (
            is_dry_fire
            or is_shell_mech
            or (not is_shell and _has_any(name_norm, FIREARM_MECH_TOKENS))
        )
    )
    # Distinguish gunshots strictly from mech/dry-fire/shells/melee/bow
    is_melee_rapid = _has_word(name_norm, ("staff", "sword", "axe", "mace", "whip", "body"))
    is_gun_shot_token = (
        src == "weapons"
        and not is_dry_fire
        and not is_melee_rapid
        and not is_bow_arrow
        and not is_shell
        and not is_ambience
        and (
            _has_any(name_norm, GUN_SHOT_TOKENS)
            or (
                "fire" in name_norm
                and not _has_word(name_norm, ("campfire", "fireball", "flame"))
                and not is_dry_fire
            )
        )
    )
    # Refined firearm mech vs shot: if it says "cock", "safety", "clip", "reload", "slide" without "fire"/"shot",
    # keep it strictly in gun_mech (not gun_shot).
    if is_gun_mech and not any(tok in name_norm for tok in ("gunshot", "gun shot", "cannon fire", "burst fire", "auto fire", "single shot", "automatic fire")):
        is_gun_shot = False
    else:
        is_gun_shot = is_gun_shot_token

    if src == "weapons" and "fire" in name_norm and is_dry_fire:
        is_gun_shot = False

    is_firearm_any = is_gun_mech or is_gun_shot or is_shell or is_grenade

    # 1. gun_mech & gun_shot
    if is_gun_mech:
        cats.append("gun_mech")
    if is_gun_shot:
        cats.append("gun_shot")

    # 2. reverse_whoosh
    if "reverse whoosh" in name_norm:
        cats.append("reverse_whoosh")

    # 3. riser / faller / glitch / shimmer_spark
    if "riser" in name_norm:
        cats.append("riser")
    if "faller" in name_norm:
        cats.append("faller")
    if "glitch" in name_norm:
        cats.append("glitch")
    if any(tok in name_norm for tok in ("shimmer", "sparkle", "appear burst")):
        cats.append("shimmer_spark")

    # 4. sub_drop: STRICT spectral guardrail! Never Thompson Sub machine guns, ambience, grenades, or scrapes.
    if (
        sub >= 0.45
        and not is_gun_mech
        and not is_gun_shot
        and not is_shell
        and not is_ambience
        and not is_grenade
        and "thompson" not in name_norm
        and "scrape" not in name_norm
        and "recoil" not in name_norm
    ):
        cats.append("sub_drop")

    # 5. air_whoosh_bright: cc0_wyzowl whooshes/swishes/zips/zooms with centroid >= 1400 Hz
    if (
        src == "cc0_wyzowl"
        and "reverse whoosh" not in name_norm
        and "riser" not in name_norm
        and "faller" not in name_norm
        and any(tok in name_norm for tok in ("whoosh", "swish", "zip", "move zoom"))
        and ctr >= 1400.0
    ):
        cats.append("air_whoosh_bright")

    # 6. weapon_whip_dark: whip/swish WAVs with lower centroid (axe/mace/staff/sword whips)
    if (
        "reverse whoosh" not in name_norm
        and any(tok in name_norm for tok in ("whip", "whips", "swish"))
        and "air_whoosh_bright" not in cats
        and ctr < 1600.0
    ):
        cats.append("weapon_whip_dark")
    elif (
        src == "weapons"
        and any(tok in name_norm for tok in ("whip", "whips"))
        and not is_firearm_any
    ):
        cats.append("weapon_whip_dark")

    # 7. cloth_rustle: fabric/cloth/sheath-remove WAVs
    if any(tok in name_norm for tok in ("fabric", "cloth")) or (
        "sheath" in name_norm and any(tok in name_norm for tok in ("remove", "cloth", "draw"))
    ):
        cats.append("cloth_rustle")

    # 8. blade_draw: sword/knife/dagger/blade draw, unsheath, scrape, slide off, sharpen
    is_blade = any(tok in name_norm for tok in ("sword", "knife", "dagger", "blade", "katana", "saber", "sabre", "rapier"))
    if is_blade and any(tok in name_norm for tok in ("draw", "unsheath", "remove from sheath", "remove from nylon", "scrape", "slide off", "pull from", "sharpen")):
        cats.append("blade_draw")

    # 9. blade_clang: sword hit/clang/deflect/metal/armor with high+mid >= 0.55
    if (
        not is_firearm_any
        and not any(tok in name_norm for tok in ("whip", "whips", "drop", "pick up", "pickup", "place in", "sheath", "holster", "scrape", "sharpen", "fall on"))
        and (mid + high) >= 0.55
        and (
            (is_blade and any(tok in name_norm for tok in ("hit", "hits", "clang", "deflect", "tink", "clash", "metal", "shield", "armor", "stab")))
            or any(tok in name_norm for tok in ("armor hit", "shield hit", "metal deflect", "metal tink", "metal clash", "axe hit metal", "mace hit metal", "hatchet hit metal", "metal shield"))
        )
    ):
        cats.append("blade_clang")

    # 10. metal_tail: shell/casing drop/ring, sword/knife drop/fall, slide off, tink, cinematic metal
    if (
        (is_shell and any(tok in name_norm for tok in ("drop", "hit", "ring", "bounce", "roll", "concrete", "wood", "stone", "metal", "tile")))
        or (is_blade and any(tok in name_norm for tok in ("drop", "fall on metal", "tink", "slide off", "metal ring", "scrape on stone with metal ring")))
        or "cinematic metal" in name_norm
    ):
        cats.append("metal_tail")

    # 11. body_hit: body/wood/armor/staff/drum/slam impact WAVs (NOT dry-fire/gun!)
    if (
        not is_firearm_any
        and not is_dry_fire
        and not any(tok in name_norm for tok in ("whip", "whips", "drop", "pick up", "pickup", "scrape", "sheath", "holster", "war ambience", "ambience"))
        and dur_ms <= 5000.0
        and (
            (
                src == "weapons"
                and (
                    ("body" in name_norm and any(tok in name_norm for tok in ("hit", "strike", "slam", "impact", "thud", "thump")))
                    or ("armor" in name_norm and "hit" in name_norm)
                    or ("wood" in name_norm and any(tok in name_norm for tok in ("hit", "thud", "slam", "impact")))
                    or ("staff" in name_norm and "hit" in name_norm)
                    or "arrow thump" in name_norm
                )
            )
            or (
                src == "cc0_wyzowl"
                and any(tok in name_norm for tok in ("impact heavy", "cinematic drum", "cinematic slam", "boom hit"))
            )
        )
    ):
        cats.append("body_hit")

    # Deduplicate preserving order
    seen: set[str] = set()
    return [c for c in cats if not (c in seen or seen.add(c))]


def build_index(bank_dir: Path, wyzowl_meta_path: Path | None = None) -> dict:
    if np is None:
        raise RuntimeError("NumPy is required to run index_sfx_bank.py. Run with .\\.venv\\Scripts\\python.exe")

    bank_dir = Path(bank_dir).resolve()
    wyzowl_meta = _load_wyzowl_meta(wyzowl_meta_path)
    items: list[dict] = []
    by_category: dict[str, list[int]] = {c: [] for c in ALL_CATEGORIES}
    errors: list[dict] = []

    sources = (("weapons", bank_dir / "weapons"), ("cc0_wyzowl", bank_dir / "cc0_wyzowl"))
    for source_name, folder in sources:
        if not folder.is_dir():
            continue
        wavs = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
        for wav_path in wavs:
            try:
                mono, sr, channels, total_frames = _read_wav_mono(wav_path)
                dur_ms = round(1000.0 * total_frames / max(1, sr), 2)
                peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
                rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2))) if len(mono) else 0.0
                measured_peak_ms = _transient_attack_peak_ms(mono, sr)
                spec = _spectral_profile(mono, sr)

                meta_row = wyzowl_meta.get(wav_path.stem.lower()) if source_name == "cc0_wyzowl" else None
                sync_at_ms = None
                if meta_row and meta_row.get("sync_at_s") is not None:
                    sync_at_ms = round(float(meta_row["sync_at_s"]) * 1000.0, 2)
                # Prefer authoritative wyzowl sync.at when valid within duration
                if sync_at_ms is not None and 0.0 <= sync_at_ms <= max(dur_ms, sync_at_ms):
                    transient_peak_ms = sync_at_ms
                else:
                    transient_peak_ms = measured_peak_ms

                entry = {
                    "path": str(wav_path.resolve()),
                    "source": source_name,
                    "name": wav_path.stem,
                    "sample_rate": sr,
                    "channels": channels,
                    "dur_ms": dur_ms,
                    "rms_db": _db(rms),
                    "peak_db": _db(peak),
                    "transient_peak_ms": transient_peak_ms,
                    "attack_peak_ms": measured_peak_ms,
                    **spec,
                }
                if sync_at_ms is not None:
                    entry["wyzowl_sync_ms"] = sync_at_ms
                cats = _classify(entry)
                entry["categories"] = cats

                idx = len(items)
                items.append(entry)
                for cat in cats:
                    by_category.setdefault(cat, []).append(idx)
            except Exception as exc:
                errors.append({"path": str(wav_path), "error": str(exc)})

    category_counts = {c: len(by_category.get(c, [])) for c in ALL_CATEGORIES}
    # Add any extra categories if ever produced
    for c, idxs in by_category.items():
        if c not in category_counts:
            category_counts[c] = len(idxs)

    return {
        "version": 1,
        "bank_dir": str(bank_dir),
        "count": len(items),
        "error_count": len(errors),
        "errors": errors,
        "category_counts": category_counts,
        "by_category": by_category,
        "items": items,
    }


def _verify_guardrails(index: dict) -> list[str]:
    warnings: list[str] = []
    items = index["items"]
    for idx in index["by_category"].get("sub_drop", []):
        it = items[idx]
        if "thompson" in it["name"].lower():
            warnings.append(f"GUARDRAIL FAIL: Thompson in sub_drop: {it['name']}")
        if it["sub_20_120"] < 0.45:
            warnings.append(f"GUARDRAIL FAIL: low sub ratio in sub_drop: {it['name']} ({it['sub_20_120']})")
    for idx in index["by_category"].get("body_hit", []):
        it = items[idx]
        nl = it["name"].lower()
        if "dry fire" in nl or "thompson" in nl or "pistol" in nl or "rifle" in nl or "gunshot" in nl:
            warnings.append(f"GUARDRAIL FAIL: firearm in body_hit: {it['name']}")
    return warnings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Index local SFX bank WAVs into index.json")
    parser.add_argument("--bank-dir", type=Path, default=DEFAULT_BANK_DIR)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--wyzowl-meta", type=Path, default=None)
    args = parser.parse_args(argv)

    bank_dir = args.bank_dir
    out_path = args.out or (bank_dir / "index.json")
    index = build_index(bank_dir, wyzowl_meta_path=args.wyzowl_meta)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(index, indent=2), encoding="utf-8")

    print(f"Indexed {index['count']} WAVs ({index['error_count']} errors) -> {out_path}")
    counts = Counter(it["source"] for it in index["items"])
    print(f"Sources: {dict(counts)}")
    print("Category counts:")
    for cat, cnt in index["category_counts"].items():
        print(f"  {cat:20s}: {cnt}")
    warnings = _verify_guardrails(index)
    for w in warnings:
        print(w, file=sys.stderr)
    if index["errors"]:
        for err in index["errors"][:10]:
            print(f"ERROR {err['path']}: {err['error']}", file=sys.stderr)
    return 1 if warnings else 0


if __name__ == "__main__":
    raise SystemExit(main())
