"""FoleyGraph engine: bank loading, round-robin picker, intra-shot peak detection,
and micro-timed multi-layer SFX stacking recipes.

100% pure Python stdlib (importable with ``python -B -S``).
"""
from __future__ import annotations

import json
import math
import struct
from collections import deque
from pathlib import Path

from . import paths

DEFAULT_BANK_INDEX = paths.ROOT / "sfx" / "_bank" / "index.json"
DEFAULT_NO_REPEAT_WINDOW = 5
FRAME_STRUCT = struct.Struct("<12f4B4BQ")
FRAME_FG_SPEED_IDX = 6
FRAME_IMPACT_U8_IDX = 17
DEFAULT_SAMPLE_FPS = 8.0
VIDEO_FPS = 24.0

INTRA_SHOT_ROLES = frozenset(("HERO_RIDEOUT", "DROP_FLURRY"))
INTRA_SHOT_MIN_GAP_S = 0.12
BARRAGE_GAP_S = 0.28
MAX_EVENTS_PER_SEC = 2.2
PITCH_JITTER_CYCLE = (1.0, 1.03, 0.97, 1.05, 0.95, 1.02, 0.98)

MODE_GAIN_OFFSET_DB = {
    "auto": 0.0,
    "subtle": -3.5,
    "bold": 1.5,
}

_BANK_CACHE: dict[str, tuple[tuple[int, int], dict]] = {}

_WHOOSH_TRANSITIONS = {
    "whip_left": -0.60,
    "slide_left": -0.50,
    "swoosh_left": -0.55,
    "spin_ccw": -0.55,
    "whip_right": 0.60,
    "slide_right": 0.50,
    "swoosh_right": 0.55,
    "spin_cw": 0.55,
    "whip_up": 0.12,
    "slide_up": 0.10,
    "swoosh_up": 0.12,
    "whip_down": -0.12,
    "slide_down": -0.10,
    "swoosh_down": -0.12,
    "whip_zoom_in": 0.0,
    "whip_zoom_out": 0.0,
    "zoom_through": 0.0,
    "zoom": 0.0,
    "displace_warp": 0.0,
    "lens_zoom": 0.0,
}
_GLITCH_TRANSITIONS = frozenset(("rgb_split", "glitch_tear", "glitch"))
_HIT_STOP_TRANSITIONS = frozenset(("impact_frame_bw", "impact_invert"))
_IMPACT_TRANSITIONS = frozenset(("cam_shake_hard", "fisheye_punch", "impact", "cam_shake_hit"))
_CATEGORY_FALLBACK_KIND = {
    "sub_drop": "impact_sub",
    "air_whoosh_bright": "whoosh_zoom",
    "weapon_whip_dark": "whoosh_left",
    "cloth_rustle": "whoosh_right",
    "reverse_whoosh": "whoosh_zoom",
    "blade_draw": "sword_clang",
    "blade_clang": "sword_clang",
    "metal_tail": "sword_clang",
    "body_hit": "fist_impact",
    "riser": "riser_sweep",
    "faller": "whoosh_down",
    "glitch": "sfx_glitch",
    "shimmer_spark": "energy_charge",
}


def _normalize_mode(mode: str | None) -> str:
    key = str(mode or "auto").strip().lower()
    return key if key in ("auto", "subtle", "bold", "off") else "auto"


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else hi if val > hi else val


def _empty_bank(index_path: Path) -> dict:
    return {
        "version": 1,
        "index_path": str(index_path),
        "bank_dir": str(index_path.parent),
        "available": False,
        "count": 0,
        "items": [],
        "categories": {},
        "category_counts": {},
    }


def _normalize_bank_data(raw: dict, index_path: Path) -> dict:
    items = list(raw.get("items") or ())
    categories: dict[str, list[dict]] = {}
    by_path = {str(it.get("path")): it for it in items if isinstance(it, dict) and it.get("path")}

    raw_by_cat = raw.get("by_category") or raw.get("categories") or {}
    if isinstance(raw_by_cat, dict):
        for cat, refs in raw_by_cat.items():
            resolved: list[dict] = []
            for ref in refs or ():
                if isinstance(ref, int) and 0 <= ref < len(items):
                    resolved.append(items[ref])
                elif isinstance(ref, dict):
                    resolved.append(ref)
                elif isinstance(ref, str) and ref in by_path:
                    resolved.append(by_path[ref])
            categories[str(cat)] = sorted(resolved, key=lambda e: str(e.get("name") or e.get("path") or ""))

    if not categories and items:
        for it in items:
            if not isinstance(it, dict):
                continue
            for cat in it.get("categories") or ():
                categories.setdefault(str(cat), []).append(it)
        for cat in categories:
            categories[cat].sort(key=lambda e: str(e.get("name") or e.get("path") or ""))

    counts = {cat: len(entries) for cat, entries in categories.items()}
    return {
        "version": int(raw.get("version") or 1),
        "index_path": str(index_path),
        "bank_dir": str(raw.get("bank_dir") or index_path.parent),
        "available": bool(items),
        "count": len(items),
        "items": items,
        "categories": categories,
        "category_counts": counts,
    }


def load_sfx_bank(index_path: Path | str | None = None) -> dict:
    """Load and cache ``sfx/_bank/index.json`` keyed by ``(mtime_ns, size)``."""
    p = Path(index_path) if index_path else DEFAULT_BANK_INDEX
    key = str(p)
    try:
        st = p.stat()
    except OSError:
        _BANK_CACHE.pop(key, None)
        return _empty_bank(p)
    sig = (st.st_mtime_ns, st.st_size)
    cached = _BANK_CACHE.get(key)
    if cached is not None and cached[0] == sig:
        return cached[1]
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return _empty_bank(p)
        bank = _normalize_bank_data(raw, p)
    except Exception:
        return _empty_bank(p)
    _BANK_CACHE[key] = (sig, bank)
    return bank


def clear_bank_cache() -> None:
    _BANK_CACHE.clear()


class BankPicker:
    """Deterministic round-robin WAV selector preventing repeats within 5 consecutive hits."""

    def __init__(self, bank: dict | None = None, no_repeat: int = DEFAULT_NO_REPEAT_WINDOW, seed: int = 0):
        self.bank = bank or {}
        self.no_repeat = max(1, int(no_repeat))
        self.seed = int(seed)
        self._cursors: dict[str, int] = {}
        self._recent: dict[str, deque[str]] = {}
        self._pitch_idx: dict[str, int] = {}

    def _pool(self, category: str) -> list[dict]:
        cats = self.bank.get("categories") or {}
        pool = cats.get(category)
        if pool:
            return pool
        # Mild fallback aliases when a niche pool is missing
        if category == "metal_tail":
            return cats.get("shimmer_spark") or []
        return []

    def next_pitch(self, category: str) -> float:
        idx = self._pitch_idx.get(category, self.seed)
        self._pitch_idx[category] = idx + 1
        return PITCH_JITTER_CYCLE[idx % len(PITCH_JITTER_CYCLE)]

    def pick_entry(self, category: str) -> dict | None:
        pool = self._pool(category)
        if not pool:
            return None
        n = len(pool)
        if n == 1:
            return pool[0]
        win = min(self.no_repeat, n - 1)
        recent = self._recent.get(category)
        if recent is None or recent.maxlen != win:
            recent = deque(list(recent)[-win:] if recent else (), maxlen=win)
            self._recent[category] = recent

        cursor = self._cursors.get(category, self.seed % n)
        chosen_idx = cursor % n
        chosen = pool[chosen_idx]
        # Walk round-robin until we find one not in the recent window
        for offset in range(n):
            cand_idx = (cursor + offset) % n
            cand = pool[cand_idx]
            ident = str(cand.get("path") or cand.get("name") or cand_idx)
            if ident not in recent:
                chosen_idx = cand_idx
                chosen = cand
                break
        self._cursors[category] = (chosen_idx + 1) % n
        recent.append(str(chosen.get("path") or chosen.get("name") or chosen_idx))
        return chosen

    def pick(self, category: str, pitch_jitter: bool = True) -> tuple[dict | None, float]:
        entry = self.pick_entry(category)
        pitch = self.next_pitch(category) if pitch_jitter else 1.0
        return entry, pitch


def _unpack_frame_row(row) -> tuple[float, int] | None:
    if isinstance(row, dict):
        try:
            fg = float(row.get("fg_speed") or 0.0)
            imp = int(round(float(row.get("impact_u8") or 0)))
            return fg, max(0, min(255, imp))
        except (TypeError, ValueError):
            return None
    if isinstance(row, (bytes, bytearray, memoryview)):
        if len(row) == FRAME_STRUCT.size:
            unpacked = FRAME_STRUCT.unpack(row)
            return float(unpacked[FRAME_FG_SPEED_IDX]), int(unpacked[FRAME_IMPACT_U8_IDX])
        return None
    if isinstance(row, (list, tuple)) and len(row) > FRAME_IMPACT_U8_IDX:
        try:
            return float(row[FRAME_FG_SPEED_IDX]), int(row[FRAME_IMPACT_U8_IDX])
        except (TypeError, ValueError):
            return None
    return None


def _unpack_frames(frames) -> list[tuple[float, int]]:
    if frames is None:
        return []
    if isinstance(frames, (bytes, bytearray, memoryview)):
        usable = (len(frames) // FRAME_STRUCT.size) * FRAME_STRUCT.size
        out = []
        for unpacked in FRAME_STRUCT.iter_unpack(memoryview(frames)[:usable]):
            out.append((float(unpacked[FRAME_FG_SPEED_IDX]), int(unpacked[FRAME_IMPACT_U8_IDX])))
        return out
    parsed = []
    for row in frames:
        item = _unpack_frame_row(row)
        if item is not None:
            parsed.append(item)
    return parsed


def _shot_semantic_hint(shot: dict) -> str:
    sem = str(shot.get("semantic_sfx") or shot.get("action") or shot.get("label") or "").lower()
    if any(tok in sem for tok in ("sword", "blade", "katana", "slash", "parry", "clang")):
        return "sword_slash"
    if any(tok in sem for tok in ("energy", "beam", "blast", "burst", "fire", "flame", "aura", "zap")):
        return "energy_burst"
    if any(tok in sem for tok in ("punch", "fist", "kick", "slam", "hit", "strike")):
        return "punch_impact"
    return ""


def detect_intra_shot_events(shot: dict, frames=None) -> list[dict]:
    """Detect mid-shot action peaks inside ``HERO_RIDEOUT`` / ``DROP_FLURRY`` shots.

    Accepts optional 8 fps frame tuples matching ``shot_schema.py`` format ``<12f4B4BQ``
    (``fg_speed`` index 6, ``impact_u8`` index 17). Uses prominence thresholding and enforces
    a minimum gap of ``0.12s`` between returned peaks.
    """
    if not isinstance(shot, dict):
        return []
    role = str(shot.get("role") or shot.get("shot_role") or shot.get("regime") or "").strip().upper()
    if role not in INTRA_SHOT_ROLES:
        return []

    start_t = float(shot.get("start") if shot.get("start") is not None else (shot.get("t0") or 0.0))
    end_raw = shot.get("end") if shot.get("end") is not None else shot.get("t1")
    dur = float(shot.get("duration") or shot.get("dur") or (float(end_raw) - start_t if end_raw is not None else 0.0))
    end_t = start_t + max(0.0, dur)
    sample_fps = float(shot.get("sample_fps") or shot.get("meta_fps") or DEFAULT_SAMPLE_FPS)
    if sample_fps <= 0.0:
        sample_fps = DEFAULT_SAMPLE_FPS

    raw_frames = frames if frames is not None else (shot.get("frames") if shot.get("frames") is not None else shot.get("shot_frames"))
    parsed = _unpack_frames(raw_frames)
    if len(parsed) < 3:
        return []

    # Build combined physical action energy signal
    fg_vals = [max(0.0, fg) for fg, _ in parsed]
    imp_vals = [imp / 255.0 for _, imp in parsed]
    # Soft scale for fg_speed (typically 0..2.0+ in normalized units or pixels/frame)
    fg_med = sorted(fg_vals)[len(fg_vals) // 2] if fg_vals else 0.0
    fg_scale = max(1.0, fg_med * 2.5, max(fg_vals) * 0.85 if fg_vals else 1.0)
    energy = [0.45 * (fg_vals[i] / fg_scale) + 0.75 * imp_vals[i] for i in range(len(parsed))]
    med_e = sorted(energy)[len(energy) // 2]
    max_e = max(energy)
    if max_e < 0.25:
        return []

    hint = _shot_semantic_hint(shot)
    candidates: list[dict] = []
    edge_guard_s = 0.08
    n = len(parsed)
    for i in range(1, n - 1):
        val = energy[i]
        if val < energy[i - 1] or val < energy[i + 1]:
            continue
        if val == energy[i - 1] and val == energy[i + 1]:
            continue
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        neighbors = [energy[j] for j in range(lo, hi) if j != i]
        local_base = min(neighbors) if neighbors else med_e
        prominence = val - local_base
        imp_u8 = parsed[i][1]
        fg = parsed[i][0]
        # Prominence + absolute physical action gate (include crisp non-flash swings!)
        if role == "HERO_RIDEOUT":
            if prominence < 0.22 or (imp_u8 < 150 and fg < 0.72):
                continue
        else:
            if prominence < 0.14 and not (fg >= 0.48 and fg >= max(0.48, fg_med * 1.45)):
                continue
            if imp_u8 < 110 and val < max(0.38, med_e + 0.22) and fg < 0.48:
                continue
        src_rel_t = i / sample_fps
        speed_spec = shot.get("speed") or shot.get("velocity_curve")
        if isinstance(speed_spec, dict):
            try:
                from . import velocity as _vel
                rel_t = float(_vel.source_to_timeline_time(speed_spec, src_rel_t, slot_dur=dur or None))
            except Exception:
                rel_t = src_rel_t
        else:
            rel_t = src_rel_t
        if rel_t < edge_guard_s:
            continue
        if dur > 0.0 and rel_t > dur - edge_guard_s:
            continue
        abs_t = start_t + rel_t
        if hint:
            ev_kind = hint
        elif role == "HERO_RIDEOUT":
            ev_kind = "punch_impact" if imp_u8 >= 185 else "kinetic_whip"
        elif imp_u8 >= 155:
            ev_kind = "punch_impact"
        elif fg >= max(0.48, fg_med * 1.45) and imp_u8 < 120:
            ev_kind = "kinetic_whip"
        elif fg >= max(0.8, fg_med * 1.6) and imp_u8 >= 90:
            ev_kind = "kinetic_whip"
        elif imp_u8 >= 120:
            ev_kind = "punch_impact"
        else:
            ev_kind = "kinetic_whip"
        strength = _clamp(max(val, fg * 0.85), 0.35, 1.0)
        candidates.append({
            "t": round(abs_t, 4),
            "rel_t": round(rel_t, 4),
            "kind": ev_kind,
            "strength": round(strength, 3),
            "prominence": round(prominence, 3),
            "fg_speed": round(fg, 4),
            "impact_u8": int(imp_u8),
            "source": "intra_shot",
        })

    # Enforce minimum gap >= 0.12s keeping stronger peak
    candidates.sort(key=lambda c: c["t"])
    kept: list[dict] = []
    for cand in candidates:
        if kept and (cand["t"] - kept[-1]["t"]) < INTRA_SHOT_MIN_GAP_S:
            if cand["strength"] > kept[-1]["strength"]:
                kept[-1] = cand
            continue
        kept.append(cand)
    return kept


def _extract_times(entries) -> list[tuple[float, float]]:
    out = []
    for item in entries or ():
        if isinstance(item, dict):
            t = item.get("t", item.get("time", item.get("drop", item.get("start"))))
            s = item.get("strength", item.get("score", 1.0))
        elif isinstance(item, (list, tuple)) and item:
            t = item[0]
            s = item[1] if len(item) > 1 else 1.0
        else:
            t = item
            s = 1.0
        try:
            out.append((float(t), float(s if s is not None else 1.0)))
        except (TypeError, ValueError):
            continue
    out.sort(key=lambda pair: pair[0])
    return out


def _is_on_beat(t: float, beat_times: list[float], tol_s: float = 0.065) -> bool:
    for bt in beat_times:
        if abs(bt - t) <= tol_s:
            return True
        if bt > t + tol_s:
            break
    return False


def _infer_plan_event(item: dict) -> tuple[str | None, float, bool]:
    """Return ``(recipe_kind, pan, is_major)`` for a plan transition entry."""
    tr = str(item.get("transition") or "cut").strip().lower()
    sem = str(item.get("semantic_sfx") or "").strip().lower()
    pan = _WHOOSH_TRANSITIONS.get(tr, 0.0)
    mbridge = item.get("motion_bridge") if isinstance(item.get("motion_bridge"), dict) else None
    if mbridge:
        mb_sfx = str(mbridge.get("sfx_kind") or "").lower()
        if "left" in mb_sfx:
            pan = -0.60
        elif "right" in mb_sfx:
            pan = 0.60

    if sem in ("sword_clang", "sword_slash", "parry", "blade"):
        return "sword_slash", pan, True
    if sem in ("fist_impact", "punch_impact", "slam"):
        return "punch_impact", pan, True
    if sem in ("energy_charge", "energy_burst", "beam", "fire_whoosh"):
        return "energy_burst", pan, True

    if tr in _HIT_STOP_TRANSITIONS:
        return "hit_stop", 0.0, True
    if tr in _GLITCH_TRANSITIONS:
        return "glitch", 0.0, False
    if tr in _IMPACT_TRANSITIONS:
        return "punch_impact", 0.0, True
    if tr in _WHOOSH_TRANSITIONS:
        return "kinetic_whip", pan, False
    if mbridge and mbridge.get("sfx_kind"):
        return ("punch_impact" if mbridge.get("impact_flash") else "kinetic_whip"), pan, bool(mbridge.get("impact_flash"))
    # Flow V3 semantic & velocity-coupled dry hard cuts carry subtle real foley layers!
    join_type = str(item.get("join_type") or "").strip().lower()
    regime = str(item.get("regime") or "").strip().upper()
    tags = [str(t).lower() for t in (item.get("action_tags") or ())]
    if join_type == "impact_portal" or item.get("on_drop"):
        if any("sword" in t or "blade" in t for t in tags):
            return "sword_slash", pan, True
        if any("beam" in t or "energy" in t or "fire" in t for t in tags):
            return "energy_burst", pan, True
        return "punch_impact", pan, True
    if join_type == "dry_flow" or regime in ("DROP_FLURRY", "RISER_ACCEL"):
        # Pan anticipation along outgoing/incoming motion vector if available
        mv = item.get("fg_motion_vec")
        mv_spd = 0.0
        if isinstance(mv, (list, tuple)) and len(mv) >= 1:
            try:
                mv_x = float(mv[0])
                mv_y = float(mv[1]) if len(mv) >= 2 else 0.0
                mv_spd = math.hypot(mv_x, mv_y)
                pan = _clamp(mv_x * 0.65, -0.65, 0.65)
            except (TypeError, ValueError):
                pass
        # Only trigger real impact/clang hits at a dry cut when there is an actual impact!
        has_cut_impact = bool(
            item.get("exited_on_impact")
            or item.get("on_drop")
            or float(item.get("cut_impact_u8") or 0.0) >= 120.0
        )
        if has_cut_impact:
            if any("sword" in t or "blade" in t for t in tags):
                return "sword_slash", pan, True
            return "punch_impact", pan, True
        if mv_spd >= 0.30 or regime == "DROP_FLURRY":
            return "kinetic_whip", pan, bool(item.get("on_snare"))
        return None, 0.0, False
    return None, 0.0, False


def _plan_duration(plan: list[dict], drops, risers, voicelines) -> float:
    max_t = 0.0
    for item in plan or ():
        if isinstance(item, dict):
            end = item.get("end")
            start = item.get("start")
            if end is not None:
                max_t = max(max_t, float(end))
            elif start is not None:
                max_t = max(max_t, float(start) + float(item.get("duration") or 0.0))
    for t, _ in _extract_times(drops):
        max_t = max(max_t, t + 0.5)
    for r in risers or ():
        if isinstance(r, dict) and r.get("drop") is not None:
            max_t = max(max_t, float(r["drop"]) + 0.5)
    for v in voicelines or ():
        if isinstance(v, dict) and v.get("t") is not None:
            max_t = max(max_t, float(v["t"]) + float(v.get("dur") or 0.5))
    return max_t


def _make_layer(
    picker: BankPicker,
    *,
    category: str,
    anchor_t: float,
    offset_ms: float,
    gain_db: float,
    stem: str,
    mode_db: float,
    pan: float = 0.0,
    hpf_hz: float | None = None,
    lpf_hz: float | None = None,
    max_dur_ms: float | None = None,
    pitch_override: float | None = None,
    cutoff_at: float | None = None,
    fade_out_ms: float = 10.0,
    role: str = "",
    event_idx: int = 0,
) -> dict:
    entry, jitter_pitch = picker.pick(category, pitch_jitter=(pitch_override is None))
    pitch_ratio = round(float(pitch_override if pitch_override is not None else jitter_pitch), 4)
    transient_peak_ms = float(entry.get("transient_peak_ms") or 0.0) if entry else 0.0
    # Peak-onset alignment: place sample's transient peak exactly at anchor_t + offset_ms
    timeline_t = float(anchor_t) + (float(offset_ms) - transient_peak_ms) / 1000.0
    layer = {
        "event_idx": int(event_idx),
        "role": role or category,
        "category": category,
        "fallback_kind": _CATEGORY_FALLBACK_KIND.get(category, "whoosh_zoom"),
        "stem": stem,
        "path": entry.get("path") if entry else None,
        "name": entry.get("name") if entry else f"synth:{category}",
        "source": entry.get("source") if entry else "synth",
        "anchor_t": round(float(anchor_t), 6),
        "offset_ms": round(float(offset_ms), 2),
        "transient_peak_ms": round(transient_peak_ms, 2),
        "timeline_t": round(timeline_t, 6),
        "gain_db": round(float(gain_db) + float(mode_db), 2),
        "pan": round(_clamp(float(pan), -1.0, 1.0), 3),
        "pitch_ratio": pitch_ratio,
        "hpf_hz": float(hpf_hz) if hpf_hz is not None else None,
        "lpf_hz": float(lpf_hz) if lpf_hz is not None else None,
        "max_dur_ms": float(max_dur_ms) if max_dur_ms is not None else None,
        "cutoff_at": round(float(cutoff_at), 6) if cutoff_at is not None else None,
        "fade_out_ms": round(float(fade_out_ms), 2),
    }
    return layer


def _detect_barrages(events: list[dict]) -> int:
    """Group consecutive melee/impact hits with ``gap < 0.28s`` into barrage bursts."""
    eligible_kinds = frozenset(("punch_impact", "sword_slash", "punch_flurry"))
    eligible_idx = [i for i, ev in enumerate(events) if ev["kind"] in eligible_kinds]
    if len(eligible_idx) < 2:
        # Handle explicit single punch_flurry
        for i in eligible_idx:
            if events[i]["kind"] == "punch_flurry":
                events[i]["in_barrage"] = True
                events[i]["barrage_idx"] = 0
                events[i]["barrage_len"] = 1
        return 0

    barrage_count = 0
    run: list[int] = [eligible_idx[0]]
    for idx in eligible_idx[1:]:
        prev_idx = run[-1]
        if (events[idx]["t"] - events[prev_idx]["t"]) < BARRAGE_GAP_S:
            run.append(idx)
        else:
            if len(run) >= 3 or any(events[k]["kind"] == "punch_flurry" for k in run):
                barrage_count += 1
                for bi, ev_i in enumerate(run):
                    events[ev_i]["in_barrage"] = True
                    events[ev_i]["barrage_idx"] = bi
                    events[ev_i]["barrage_len"] = len(run)
            run = [idx]
    if len(run) >= 3 or any(events[k]["kind"] == "punch_flurry" for k in run):
        barrage_count += 1
        for bi, ev_i in enumerate(run):
            events[ev_i]["in_barrage"] = True
            events[ev_i]["barrage_idx"] = bi
            events[ev_i]["barrage_len"] = len(run)
    return barrage_count


def _apply_density_cap(events: list[dict], duration: float) -> list[dict]:
    """Keep non-barrage average event density <= ``2.2 events/sec``."""
    if duration <= 0.0:
        return events
    max_non_barrage = max(2, int(math.floor(MAX_EVENTS_PER_SEC * duration)))
    barrage_evs = [ev for ev in events if ev.get("in_barrage")]
    normal_evs = [ev for ev in events if not ev.get("in_barrage")]
    if len(normal_evs) <= max_non_barrage:
        return events

    # Keep highest priority first, then restore chronological order
    ranked = sorted(
        enumerate(normal_evs),
        key=lambda pair: (-int(pair[1].get("priority", 1)), -float(pair[1].get("strength", 0.5)), pair[1]["t"]),
    )
    keep_indices = {idx for idx, _ in ranked[:max_non_barrage]}
    kept_normal = [ev for idx, ev in enumerate(normal_evs) if idx in keep_indices]
    combined = kept_normal + barrage_evs
    combined.sort(key=lambda e: (e["t"], -int(e.get("priority", 1))))
    return combined


def build_foley_graph(
    plan,
    beats=None,
    drops=None,
    risers=None,
    mode: str = "auto",
    bank: dict | None = None,
    voicelines=None,
) -> dict:
    """Build a micro-timed multi-layer FoleyGraph from an edit plan and audio cues."""
    mode_key = _normalize_mode(mode)
    shots = list(plan or ())
    duration = _plan_duration(shots, drops, risers, voicelines)
    empty = {
        "mode": mode_key,
        "events": [],
        "layers": [],
        "voicelines": [],
        "music_dips": [],
        "eq_windows": [],
        "stats": {
            "event_count": 0,
            "layer_count": 0,
            "voiceline_count": 0,
            "music_dip_count": 0,
            "barrage_count": 0,
            "duration": round(duration, 4),
            "events_per_sec": 0.0,
            "non_barrage_events_per_sec": 0.0,
            "bank_loaded": False,
            "bank_count": 0,
            "fallback_layers": 0,
        },
    }
    if mode_key == "off":
        return empty

    bank_obj = bank if bank is not None else load_sfx_bank()
    picker = BankPicker(bank_obj, no_repeat=DEFAULT_NO_REPEAT_WINDOW)
    mode_db = MODE_GAIN_OFFSET_DB[mode_key]
    beat_times = [t for t, _ in _extract_times(beats)]
    drop_items = _extract_times(drops)

    raw_events: list[dict] = []
    music_dips: list[tuple[float, float, float]] = []
    eq_windows: list[dict] = []

    # 1. Cut-anchored transitions & intra-shot peaks
    for i, item in enumerate(shots):
        if not isinstance(item, dict):
            continue
        start_t = float(item.get("start") or 0.0)
        if i > 0 and start_t >= 0.0:
            recipe, pan, is_major = _infer_plan_event(item)
            if recipe is not None:
                if mode_key == "subtle" and recipe == "kinetic_whip" and not _is_on_beat(start_t, beat_times):
                    pass
                else:
                    on_beat = _is_on_beat(start_t, beat_times)
                    prio = 4 if recipe == "hit_stop" else (3 if is_major else (2 if on_beat else 1))
                    ev = {
                        "t": round(start_t, 4),
                        "kind": recipe,
                        "pan": pan,
                        "is_major": bool(is_major or on_beat),
                        "on_beat": on_beat,
                        "strength": 1.0 if is_major else 0.78,
                        "priority": prio,
                        "source": "cut",
                        "in_barrage": False,
                    }
                    if item.get("hit_stop_ms"):
                        ev["hit_stop_ms"] = float(item["hit_stop_ms"])
                    raw_events.append(ev)
        # Intra-shot action peaks inside HERO_RIDEOUT / DROP_FLURRY shots
        if mode_key != "subtle":
            for peak in detect_intra_shot_events(item):
                on_beat = _is_on_beat(peak["t"], beat_times)
                raw_events.append({
                    "t": peak["t"],
                    "kind": peak["kind"],
                    "pan": 0.0,
                    "is_major": on_beat or peak["strength"] >= 0.72,
                    "on_beat": on_beat,
                    "strength": peak["strength"],
                    "priority": 2,
                    "source": "intra_shot",
                    "in_barrage": False,
                })

    # 2. Explicit drop impacts
    for drop_t, strength in drop_items:
        if drop_t < 0.02:
            continue
        if strength < (0.55 if mode_key == "subtle" else 0.40):
            continue
        # Remove weaker same-instant punch/whip collision within 70ms
        raw_events = [
            ev for ev in raw_events
            if not (abs(ev["t"] - drop_t) < 0.07 and ev["priority"] < 4 and ev["source"] != "drop")
        ]
        raw_events.append({
            "t": round(drop_t, 4),
            "kind": "punch_impact",
            "pan": 0.0,
            "is_major": True,
            "on_beat": True,
            "strength": round(_clamp(strength, 0.5, 1.2), 3),
            "priority": 5,
            "source": "drop",
            "in_barrage": False,
        })

    # 3. Risers, breath gates, and underwater pre-drop EQ windows
    for riser in risers or ():
        if not isinstance(riser, dict):
            continue
        try:
            drop_t = float(riser.get("drop", 0.0))
            r_start = float(riser.get("start", max(0.0, drop_t - 1.6)))
        except (TypeError, ValueError):
            continue
        if drop_t < 0.3:
            continue
        strength = float(riser.get("strength") or 0.7)
        if mode_key == "subtle" and strength < 0.55:
            continue
        bs = riser.get("breath_start")
        be = riser.get("breath_end")
        breath_start = float(bs) if bs is not None else None
        breath_end = float(be) if be is not None else None
        # Riser hard-cut -12ms before breath (or drop if no breath)
        gate_t = breath_start if breath_start is not None else drop_t
        cutoff_at = max(0.05, gate_t - 0.012)
        raw_events.append({
            "t": round(gate_t, 4),
            "kind": "breath_gate",
            "pan": 0.0,
            "is_major": True,
            "on_beat": True,
            "strength": strength,
            "priority": 5,
            "source": "riser",
            "in_barrage": False,
            "riser_start": round(max(0.0, r_start), 4),
            "cutoff_at": round(cutoff_at, 4),
            "drop_t": round(drop_t, 4),
            "breath_end": round(breath_end, 4) if breath_end is not None else None,
        })
        muffle_span = _clamp(drop_t - max(r_start, drop_t - 1.8), 0.55, 1.8)
        eq_start = max(0.0, drop_t - muffle_span)
        if drop_t - eq_start >= 0.45:
            eq_windows.append({
                "start": round(eq_start, 4),
                "end": round(drop_t, 4),
                "drop": round(drop_t, 4),
            })

    raw_events.sort(key=lambda e: (e["t"], -int(e.get("priority", 1))))

    # 4. Detect rapid barrage clusters & apply anti-mud density cap
    barrage_count = _detect_barrages(raw_events)
    events = _apply_density_cap(raw_events, duration)

    # Re-index barrage membership cleanly if cap preserved them
    layers: list[dict] = []
    for ev_idx, ev in enumerate(events):
        anchor_t = float(ev["t"])
        kind = ev["kind"]
        pan = float(ev.get("pan") or 0.0)
        is_major = bool(ev.get("is_major"))
        on_beat = bool(ev.get("on_beat"))
        in_barrage = bool(ev.get("in_barrage"))
        b_idx = int(ev.get("barrage_idx") or 0)
        b_len = int(ev.get("barrage_len") or 1)

        # Barrage overrides: alternating L/R pan ±0.25, pitch ramp +2.5% per hit,
        # body trimmed to 140ms, sub_drop suppressed on intermediate hits 2..N-1.
        barrage_pitch = None
        allow_sub = True
        body_max_ms = None
        if in_barrage:
            pan = -0.25 if (b_idx % 2 == 0) else 0.25
            barrage_pitch = round(1.0 + 0.025 * b_idx, 4)
            body_max_ms = 140.0
            is_first = b_idx == 0
            is_last = b_idx == (b_len - 1)
            allow_sub = is_first or is_last
            ev["pan"] = pan
            ev["pitch_ratio"] = barrage_pitch
            ev["sub_suppressed"] = not allow_sub

        if kind == "sword_slash":
            layers.append(_make_layer(
                picker, category="air_whoosh_bright", anchor_t=anchor_t, offset_ms=-65,
                gain_db=-9.0, stem="A2", mode_db=mode_db, pan=pan, hpf_hz=220.0,
                pitch_override=barrage_pitch, role="air_whip", event_idx=ev_idx,
            ))
            layers.append(_make_layer(
                picker, category="blade_draw", anchor_t=anchor_t, offset_ms=-40,
                gain_db=-7.0, stem="A2", mode_db=mode_db, pan=pan * 0.7,
                max_dur_ms=160.0 if in_barrage else 320.0,
                pitch_override=barrage_pitch, role="blade_draw", event_idx=ev_idx,
            ))
            layers.append(_make_layer(
                picker, category="blade_clang", anchor_t=anchor_t, offset_ms=0,
                gain_db=-2.5, stem="A3", mode_db=mode_db, pan=pan * 0.5, hpf_hz=1200.0,
                max_dur_ms=body_max_ms, pitch_override=barrage_pitch,
                role="blade_clang", event_idx=ev_idx,
            ))
            if is_major and allow_sub:
                layers.append(_make_layer(
                    picker, category="sub_drop", anchor_t=anchor_t, offset_ms=8,
                    gain_db=-6.0, stem="A3", mode_db=mode_db, pan=0.0, lpf_hz=135.0,
                    role="sub_weight", event_idx=ev_idx,
                ))
            tail_cat = "metal_tail" if (ev_idx % 2 == 0) else "shimmer_spark"
            layers.append(_make_layer(
                picker, category=tail_cat, anchor_t=anchor_t, offset_ms=30,
                gain_db=-11.0, stem="A3", mode_db=mode_db, pan=-pan * 0.35, hpf_hz=3200.0,
                max_dur_ms=420.0, role="ring_tail", event_idx=ev_idx,
            ))

        elif kind in ("punch_impact", "punch_flurry"):
            if not in_barrage or b_idx % 2 == 0:
                layers.append(_make_layer(
                    picker, category="reverse_whoosh", anchor_t=anchor_t, offset_ms=-80,
                    gain_db=-10.0, stem="A2", mode_db=mode_db, pan=pan,
                    pitch_override=barrage_pitch, role="approach_air", event_idx=ev_idx,
                ))
            layers.append(_make_layer(
                picker, category="cloth_rustle", anchor_t=anchor_t, offset_ms=-45,
                gain_db=-8.0, stem="A2", mode_db=mode_db, pan=pan, hpf_hz=200.0,
                max_dur_ms=180.0, pitch_override=barrage_pitch,
                role="cloth_snap", event_idx=ev_idx,
            ))
            layers.append(_make_layer(
                picker, category="body_hit", anchor_t=anchor_t, offset_ms=0,
                gain_db=-2.0 if (not in_barrage or b_idx == b_len - 1) else -3.5,
                stem="A3", mode_db=mode_db, pan=pan * 0.6,
                max_dur_ms=body_max_ms, pitch_override=barrage_pitch,
                role="body_hit", event_idx=ev_idx,
            ))
            if allow_sub:
                sub_gain = -5.0 if (not in_barrage or b_idx == b_len - 1) else -7.0
                layers.append(_make_layer(
                    picker, category="sub_drop", anchor_t=anchor_t, offset_ms=6,
                    gain_db=sub_gain, stem="A3", mode_db=mode_db, pan=0.0, lpf_hz=130.0,
                    role="sub_weight", event_idx=ev_idx,
                ))

        elif kind == "kinetic_whip":
            layers.append(_make_layer(
                picker, category="cloth_rustle", anchor_t=anchor_t, offset_ms=-55,
                gain_db=-11.0, stem="A2", mode_db=mode_db, pan=pan * 0.7, hpf_hz=180.0,
                max_dur_ms=200.0, role="cloth_whip", event_idx=ev_idx,
            ))
            layers.append(_make_layer(
                picker, category="weapon_whip_dark", anchor_t=anchor_t, offset_ms=-35,
                gain_db=-8.0, stem="A2", mode_db=mode_db, pan=pan,
                role="whip_body", event_idx=ev_idx,
            ))
            layers.append(_make_layer(
                picker, category="air_whoosh_bright", anchor_t=anchor_t, offset_ms=-35,
                gain_db=-8.0, stem="A2", mode_db=mode_db, pan=pan, hpf_hz=220.0,
                role="whip_air", event_idx=ev_idx,
            ))
            if on_beat:
                layers.append(_make_layer(
                    picker, category="body_hit", anchor_t=anchor_t, offset_ms=0,
                    gain_db=-9.0, stem="A3", mode_db=mode_db, pan=pan * 0.4,
                    max_dur_ms=110.0, role="beat_snap", event_idx=ev_idx,
                ))

        elif kind == "energy_burst":
            lead_cat = "riser" if (ev_idx % 2 == 0) else "reverse_whoosh"
            layers.append(_make_layer(
                picker, category=lead_cat, anchor_t=anchor_t, offset_ms=-80,
                gain_db=-8.0, stem="A2", mode_db=mode_db, pan=pan,
                role="charge_lead", event_idx=ev_idx,
            ))
            layers.append(_make_layer(
                picker, category="shimmer_spark", anchor_t=anchor_t, offset_ms=0,
                gain_db=-3.5, stem="A3", mode_db=mode_db, pan=0.0, hpf_hz=2600.0,
                role="energy_spark", event_idx=ev_idx,
            ))
            layers.append(_make_layer(
                picker, category="sub_drop", anchor_t=anchor_t, offset_ms=8,
                gain_db=-4.5, stem="A3", mode_db=mode_db, pan=0.0, lpf_hz=130.0,
                role="sub_weight", event_idx=ev_idx,
            ))

        elif kind == "glitch":
            layers.append(_make_layer(
                picker, category="glitch", anchor_t=anchor_t, offset_ms=0,
                gain_db=-6.0, stem="A2", mode_db=mode_db, pan=0.0,
                max_dur_ms=160.0, role="digital_glitch", event_idx=ev_idx,
            ))

        elif kind == "hit_stop":
            dip_ms = _clamp(float(ev.get("hit_stop_ms") or 62.0), 42.0, 85.0)
            cutoff_at = max(0.0, anchor_t - 0.012)
            layers.append(_make_layer(
                picker, category="reverse_whoosh", anchor_t=cutoff_at, offset_ms=0,
                gain_db=-8.0, stem="A2", mode_db=mode_db, pan=0.0,
                cutoff_at=cutoff_at, fade_out_ms=12.0, role="hit_stop_lead", event_idx=ev_idx,
            ))
            layers.append(_make_layer(
                picker, category="blade_clang", anchor_t=anchor_t, offset_ms=0,
                gain_db=-2.0, stem="A3", mode_db=mode_db, pan=0.0, hpf_hz=1200.0,
                max_dur_ms=160.0, role="hit_stop_tick", event_idx=ev_idx,
            ))
            layers.append(_make_layer(
                picker, category="sub_drop", anchor_t=anchor_t, offset_ms=10,
                gain_db=-4.0, stem="A3", mode_db=mode_db, pan=0.0, lpf_hz=130.0,
                role="hit_stop_sub", event_idx=ev_idx,
            ))
            # Suppress routine cut-boundary hit_stop music dips to prevent clicking/pumping;
            # keep only subtle -4 dB breath_gate dip on the major pre-drop gate.

        elif kind == "breath_gate":
            cutoff_at = float(ev.get("cutoff_at") or max(0.0, anchor_t - 0.012))
            layers.append(_make_layer(
                picker, category="riser", anchor_t=cutoff_at, offset_ms=0,
                gain_db=-6.5, stem="A2", mode_db=mode_db, pan=0.0,
                cutoff_at=cutoff_at, fade_out_ms=12.0, role="riser_hardcut", event_idx=ev_idx,
            ))
            dip_end = float(ev.get("breath_end") or (anchor_t + 0.085))
            dip_dur = _clamp(dip_end - anchor_t, 0.065, 0.140)
            if not music_dips:
                music_dips.append((round(anchor_t, 4), round(anchor_t + dip_dur, 4), -4.0))

    # 5. Optional A4 voicelines
    voice_out: list[dict] = []
    for vl in voicelines or ():
        if not isinstance(vl, dict):
            continue
        v_path = vl.get("path")
        v_t = vl.get("t", vl.get("start"))
        if v_t is None:
            continue
        voice_out.append({
            "t": round(float(v_t), 4),
            "path": str(v_path) if v_path else None,
            "label": str(vl.get("label") or vl.get("text") or "voiceline"),
            "gain_db": round(float(vl.get("gain_db") if vl.get("gain_db") is not None else -1.5), 2),
            "pan": round(_clamp(float(vl.get("pan") or 0.0), -1.0, 1.0), 3),
            "max_dur_ms": float(vl["max_dur_ms"]) if vl.get("max_dur_ms") is not None else None,
            "trim_start_s": float(vl.get("trim_start_s") or 0.0),
            "stem": "A4",
        })

    layers.sort(key=lambda l: (l["timeline_t"], l["stem"], l["event_idx"]))
    music_dips.sort(key=lambda d: d[0])
    eq_windows.sort(key=lambda w: w["start"])

    non_barrage_n = sum(1 for ev in events if not ev.get("in_barrage"))
    safe_dur = max(duration, 1e-6)
    fallback_n = sum(1 for l in layers if not l.get("path"))
    stats = {
        "event_count": len(events),
        "layer_count": len(layers),
        "voiceline_count": len(voice_out),
        "music_dip_count": len(music_dips),
        "barrage_count": barrage_count,
        "duration": round(duration, 4),
        "events_per_sec": round(len(events) / safe_dur, 3) if duration > 0 else 0.0,
        "non_barrage_events_per_sec": round(non_barrage_n / safe_dur, 3) if duration > 0 else 0.0,
        "bank_loaded": bool(bank_obj.get("available")),
        "bank_count": int(bank_obj.get("count") or 0),
        "fallback_layers": fallback_n,
    }
    return {
        "mode": mode_key,
        "events": events,
        "layers": layers,
        "voicelines": voice_out,
        "music_dips": music_dips,
        "eq_windows": eq_windows,
        "stats": stats,
    }
