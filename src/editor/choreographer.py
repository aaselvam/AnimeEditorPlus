"""Hierarchical musical-dramatic choreographer for Flow V3.

Pure Python standard library only (must remain importable under ``python -B -S``).

Three layers:
  1. ``build_phrase_blueprint``: allocates exact 24fps frame-quantized act slots
     (``SETUP_TENSION``, ``RISER_ACCEL``, ``BREATH_GATE``, ``DROP_FLURRY``,
     ``HERO_RIDEOUT``, ``MOTIF_CALLBACK``) whose sum equals ``duration``.
  2. ``mine_motif_chains``: discovers 3-4 shot distinct-parent visual-rhyme chains
     sharing >= 0.72 combined DINOv2 + dominant-angle + symmetry similarity.
  3. Portfolio diversity helpers: ``load_recent_parent_counts``, ``gumbel_noise``,
     and ``dpp_diversity_bonus``.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

FPS = 24
REGIMES = (
    "SETUP_TENSION",
    "RISER_ACCEL",
    "BREATH_GATE",
    "DROP_FLURRY",
    "HERO_RIDEOUT",
    "MOTIF_CALLBACK",
)

MOTIF_TAGS = (
    "hand_seal",
    "eye_closeup",
    "sword_slash",
    "energy_beam",
    "running_sprint",
    "aerial_leap",
)

_REGIME_DEFAULTS = {
    "SETUP_TENSION": {
        "preferred_tags": ["dramatic_acting", "eye_closeup", "romance_intimate", "hand_seal"],
        "allow_acting": True,
        "target_speed_mode": "dramatic_slowmo_drop",
    },
    "RISER_ACCEL": {
        "preferred_tags": ["running_sprint", "eye_closeup", "hand_seal", "energy_beam"],
        "allow_acting": False,
        "target_speed_mode": "riser_accel",
    },
    "BREATH_GATE": {
        "preferred_tags": ["eye_closeup", "dramatic_acting", "hand_seal"],
        "allow_acting": True,
        "target_speed_mode": "dramatic_slowmo_drop",
    },
    "DROP_FLURRY": {
        "preferred_tags": ["sword_slash", "energy_beam", "aerial_leap", "running_sprint"],
        "allow_acting": False,
        "target_speed_mode": "whip_u_curve",
    },
    "HERO_RIDEOUT": {
        "preferred_tags": ["sword_slash", "energy_beam", "aerial_leap"],
        "allow_acting": False,
        "target_speed_mode": "apex_lock_ramp",
    },
    "MOTIF_CALLBACK": {
        "preferred_tags": ["eye_closeup", "hand_seal", "sword_slash", "dramatic_acting"],
        "allow_acting": True,
        "target_speed_mode": "dramatic_slowmo_drop",
    },
}


def _to_local(times, start: float, duration: float) -> list[float]:
    if not times:
        return []
    out = []
    s = float(start)
    d = float(duration)
    for raw in times:
        try:
            if isinstance(raw, (list, tuple)):
                if not raw:
                    continue
                val = raw[0]
            elif isinstance(raw, dict):
                val = raw.get("t", raw.get("time", raw.get("drop", raw.get("start"))))
                if val is None:
                    continue
            else:
                val = raw
            t = float(val) - s
        except (TypeError, ValueError):
            continue
        if 0.0 <= t <= d:
            out.append(t)
    out.sort()
    return out


def _nearest_beat(target: float, events: list[float], lo: float, hi: float) -> float:
    cands = [e for e in events if lo <= e <= hi]
    if not cands:
        return max(lo, min(hi, target))
    return min(cands, key=lambda e: abs(e - target))


def _q_frame(t_sec: float, fps: int = FPS) -> int:
    return int(round(float(t_sec) * fps))


def _make_slot(
    slot_idx: int,
    t0: float,
    t1: float,
    regime: str,
    local_drops: list[float],
    local_snares: list[float],
    local_risers: list[float],
    breath_window: bool = False,
) -> dict:
    meta = _REGIME_DEFAULTS.get(regime, _REGIME_DEFAULTS["SETUP_TENSION"])
    on_drop = any(abs(t0 - d) <= 0.14 for d in local_drops)
    on_snare = any(abs(t0 - sn) <= 0.10 for sn in local_snares)
    has_riser = (regime == "RISER_ACCEL") or any(t0 - 0.15 <= r <= t1 + 0.15 for r in local_risers)
    return {
        "slot_idx": int(slot_idx),
        "t0": round(float(t0), 6),
        "t1": round(float(t1), 6),
        "dur": round(float(t1 - t0), 6),
        "regime": regime,
        "on_drop": bool(on_drop),
        "on_snare": bool(on_snare),
        "has_riser": bool(has_riser),
        "breath_window": bool(breath_window or regime == "BREATH_GATE"),
        "preferred_tags": list(meta["preferred_tags"]),
        "allow_acting": bool(meta["allow_acting"]),
        "target_speed_mode": str(meta["target_speed_mode"]),
    }


def _pack_act_segments(
    act_start: float,
    act_end: float,
    primary_drop: float | None,
    local_beats: list[float],
    local_kicks: list[float],
    local_snares: list[float],
    local_drops: list[float],
    style: str = "flow",
) -> list[tuple[float, float, str]]:
    """Build ordered (t0, t1, regime) tuples inside [act_start, act_end]."""
    span = act_end - act_start
    if span <= 0.05:
        return []
    if span < 3.6:
        # Very short window: keep a single kinetic burst or setup+drop
        if span < 1.2:
            return [(act_start, act_end, "DROP_FLURRY")]
        mid = _nearest_beat(act_start + span * 0.45, local_beats or local_kicks, act_start + 0.4, act_end - 0.4)
        return [(act_start, mid, "SETUP_TENSION"), (mid, act_end, "DROP_FLURRY")]

    # Place drop anchor inside act window so pre-drop setup/riser/breath and post-drop flurry/rideout all fit.
    min_pre = min(3.2, span * 0.28)
    max_pre = max(min_pre + 0.1, span - min(4.6, span * 0.42))
    if primary_drop is not None and (act_start + min_pre) <= primary_drop <= (act_start + max_pre):
        drop_t = primary_drop
    else:
        drop_t = _nearest_beat(act_start + min(span * 0.40, 6.2), local_drops or local_beats, act_start + min_pre, act_start + max_pre)

    segs: list[tuple[float, float, str]] = []
    hits = sorted(set(local_kicks + local_snares + local_beats))

    # --- Pre-drop: SETUP_TENSION -> RISER_ACCEL (1.05 -> 0.65 -> 0.42s) -> BREATH_GATE (0.25..0.85s) ---
    pre_len = drop_t - act_start
    breath_dur = max(0.28, min(0.75, pre_len * 0.14))
    breath_start = max(act_start + 0.6, drop_t - breath_dur)
    riser_targets = [0.42, 0.65, 1.05]
    if style == "hype":
        riser_targets = [0.38, 0.56, 0.90]

    riser_segs: list[tuple[float, float, str]] = []
    r_cursor = breath_start
    for rd in riser_targets:
        if r_cursor - act_start < rd + 1.25:
            break
        r_prev = _nearest_beat(r_cursor - rd, hits, max(act_start + 0.8, r_cursor - rd - 0.16), r_cursor - max(0.32, rd * 0.72))
        if r_cursor - r_prev < 0.30:
            break
        riser_segs.append((r_prev, r_cursor, "RISER_ACCEL"))
        r_cursor = r_prev
    riser_segs.reverse()

    # Fill SETUP_TENSION from act_start to r_cursor in 1.4..2.6s slots
    setup_cur = act_start
    while r_cursor - setup_cur > 2.65:
        nxt = _nearest_beat(setup_cur + 2.0, local_beats or hits, setup_cur + 1.4, min(r_cursor - 1.4, setup_cur + 2.6))
        if nxt <= setup_cur + 0.5:
            break
        segs.append((setup_cur, nxt, "SETUP_TENSION"))
        setup_cur = nxt
    if r_cursor - setup_cur >= 0.45:
        segs.append((setup_cur, r_cursor, "SETUP_TENSION"))
    elif riser_segs:
        # Absorb tiny remnant into first riser slot
        rt0, rt1, rreg = riser_segs[0]
        riser_segs[0] = (setup_cur, rt1, rreg)

    segs.extend(riser_segs)
    if drop_t - breath_start >= 0.25:
        segs.append((breath_start, drop_t, "BREATH_GATE"))
    elif segs:
        lt0, _lt1, lreg = segs[-1]
        segs[-1] = (lt0, drop_t, lreg)

    # --- Post-drop: DROP_FLURRY (3-5 x 0.42..0.82s) -> HERO_RIDEOUT (2.1..3.4s) -> MOTIF_CALLBACK ---
    post_cur = drop_t
    flurry_count = 4 if (act_end - drop_t) >= 5.2 else 3
    if style == "hype" and (act_end - drop_t) >= 6.0:
        flurry_count = 5
    fast_hits = sorted(set(local_kicks + local_snares)) or local_beats

    for _ in range(flurry_count):
        rem = act_end - post_cur
        if rem < 0.85:
            break
        target_d = 0.58 if style == "flow" else 0.50
        hi = min(0.82, rem - 0.45) if rem > 1.30 else min(0.82, rem)
        lo = min(0.42, hi)
        if hi < 0.40:
            break
        nxt = _nearest_beat(post_cur + target_d, fast_hits, post_cur + lo, post_cur + hi)
        segs.append((post_cur, nxt, "DROP_FLURRY"))
        post_cur = nxt

    rem = act_end - post_cur
    if rem >= 2.1:
        hero_target = min(3.2, max(2.1, rem * 0.62))
        if rem - hero_target < 1.1:
            hero_end = act_end
        else:
            hero_end = _nearest_beat(post_cur + hero_target, local_beats or hits, post_cur + 2.1, min(act_end - 0.8, post_cur + 3.4))
        segs.append((post_cur, hero_end, "HERO_RIDEOUT"))
        post_cur = hero_end
    elif rem >= 0.45:
        segs.append((post_cur, act_end, "HERO_RIDEOUT"))
        post_cur = act_end

    # Remaining tail inside act: schedule a second kinetic wave (RISER_ACCEL -> DROP_FLURRY
    # -> optional 2nd HERO_RIDEOUT) and cap MOTIF_CALLBACK at ONE finale hold (1.0..1.8s).
    rem = act_end - post_cur
    if rem >= 3.2:
        if rem >= 6.5:
            # 1-2 short riser accelerations before the second wave
            for rd in ([0.85, 0.50] if rem >= 7.8 else [0.65]):
                r_nxt = _nearest_beat(post_cur + rd, hits, post_cur + max(0.35, rd * 0.72), post_cur + rd + 0.18)
                if r_nxt <= post_cur + 0.30 or act_end - r_nxt < 3.0:
                    break
                segs.append((post_cur, r_nxt, "RISER_ACCEL"))
                post_cur = r_nxt
        # 3-4 fast DROP_FLURRY cuts (0.45..0.78s)
        w2_count = 4 if (act_end - post_cur) >= 5.2 else 3
        for _ in range(w2_count):
            w_rem = act_end - post_cur
            if w_rem < 1.6:
                break
            target_d = 0.56 if style == "flow" else 0.48
            hi = min(0.78, w_rem - 1.0)
            lo = min(0.45, hi)
            if hi < 0.40:
                break
            nxt = _nearest_beat(post_cur + target_d, fast_hits, post_cur + lo, post_cur + hi)
            segs.append((post_cur, nxt, "DROP_FLURRY"))
            post_cur = nxt
        # Optional 2nd HERO_RIDEOUT (2.0..2.8s)
        w_rem = act_end - post_cur
        if w_rem >= 3.2:
            h2_tgt = min(2.8, max(2.0, w_rem - 1.4))
            h2_end = _nearest_beat(post_cur + h2_tgt, local_beats or hits, post_cur + 2.0, min(act_end - 1.0, post_cur + 2.8))
            segs.append((post_cur, h2_end, "HERO_RIDEOUT"))
            post_cur = h2_end

    # At most ONE final MOTIF_CALLBACK finale hold (1.0..1.8s)
    rem = act_end - post_cur
    if rem >= 0.45:
        if rem > 1.85:
            # Absorb extra overhang into a preceding flurry or hero extension rather than a slow wall
            mid_cut = _nearest_beat(act_end - 1.4, local_beats or hits, max(post_cur + 0.45, act_end - 1.8), act_end - 1.0)
            if mid_cut - post_cur >= 0.45:
                segs.append((post_cur, mid_cut, "DROP_FLURRY" if (mid_cut - post_cur) <= 1.2 else "HERO_RIDEOUT"))
                post_cur = mid_cut
        segs.append((post_cur, act_end, "MOTIF_CALLBACK"))
    elif rem > 0.01 and segs:
        lt0, _lt1, lreg = segs[-1]
        segs[-1] = (lt0, act_end, lreg)

    return segs


def build_phrase_blueprint(
    duration: float,
    start: float,
    beats,
    kicks=None,
    downbeats=None,
    drops=None,
    snares=None,
    risers=None,
    sentence_graph=None,
    style: str = "flow",
) -> list[dict]:
    """Build exact 24fps frame-quantized act blueprint spanning [0.0, duration].

    Guarantees ``slots[0]["t0"] == 0.0``, ``slots[-1]["t1"] == float(duration)``,
    and zero cumulative drift across intermediate 24fps boundaries.
    """
    _ = downbeats, sentence_graph
    dur = max(1.0 / FPS, float(duration))
    local_beats = _to_local(beats, start, dur)
    local_kicks = _to_local(kicks, start, dur)
    local_snares = _to_local(snares, start, dur)
    local_drops = _to_local(drops, start, dur)
    local_risers = _to_local(risers, start, dur)

    # Split very long tracks (>= 24s) into 2 acts if a second drop exists well after the first.
    raw_segs: list[tuple[float, float, str]] = []
    usable_drops = [d for d in local_drops if 2.0 <= d <= dur - 2.5]
    if dur >= 24.0 and len(usable_drops) >= 2:
        d1 = usable_drops[0]
        d2_cands = [d for d in usable_drops[1:] if d - d1 >= 10.0]
        if d2_cands:
            d2 = d2_cands[0]
            split_t = _nearest_beat(0.5 * (d1 + d2) + 1.2, local_beats, d1 + 4.8, d2 - 2.8)
            raw_segs.extend(_pack_act_segments(0.0, split_t, d1, local_beats, local_kicks, local_snares, local_drops, style))
            raw_segs.extend(_pack_act_segments(split_t, dur, d2, local_beats, local_kicks, local_snares, local_drops, style))
        else:
            raw_segs = _pack_act_segments(0.0, dur, d1, local_beats, local_kicks, local_snares, local_drops, style)
    else:
        primary = usable_drops[0] if usable_drops else None
        raw_segs = _pack_act_segments(0.0, dur, primary, local_beats, local_kicks, local_snares, local_drops, style)

    if not raw_segs:
        raw_segs = [(0.0, dur, "SETUP_TENSION")]

    # Quantize internal boundaries cleanly to 24fps frames without cumulative drift.
    total_frames = max(1, _q_frame(dur, FPS))
    boundaries_f = [0]
    for idx, (_t0, t1, _reg) in enumerate(raw_segs):
        if idx == len(raw_segs) - 1:
            boundaries_f.append(total_frames)
        else:
            nf = _q_frame(t1, FPS)
            nf = max(boundaries_f[-1] + 1, min(total_frames - (len(raw_segs) - 1 - idx), nf))
            boundaries_f.append(nf)

    slots: list[dict] = []
    for idx, (_t0, _t1, reg) in enumerate(raw_segs):
        t0 = boundaries_f[idx] / float(FPS) if idx > 0 else 0.0
        t1 = float(dur) if idx == len(raw_segs) - 1 else (boundaries_f[idx + 1] / float(FPS))
        slots.append(_make_slot(
            slot_idx=idx,
            t0=t0,
            t1=t1,
            regime=reg,
            local_drops=local_drops,
            local_snares=local_snares,
            local_risers=local_risers,
            breath_window=(reg == "BREATH_GATE"),
        ))
    return slots


# ---------------------------------------------------------------------------
# Layer 2 — Motif-Chain & Visual-Rhyme Miner
# ---------------------------------------------------------------------------

def _int8_cos_fallback(b1, b2) -> float:
    if not b1 or not b2 or len(b1) != len(b2):
        return 0.0
    dot = 0
    n1 = 0
    n2 = 0
    for x, y in zip(b1, b2):
        xi = x - 256 if x >= 128 else x
        yi = y - 256 if y >= 128 else y
        dot += xi * yi
        n1 += xi * xi
        n2 += yi * yi
    if n1 == 0 or n2 == 0:
        return 0.0
    return dot / math.sqrt(n1 * n2)


def _decode_emb_to_floats(raw) -> list[float]:
    if raw is None:
        return []
    if isinstance(raw, (bytes, bytearray)):
        out = []
        for b in raw:
            val = b - 256 if b >= 128 else b
            out.append(float(val))
        return out
    try:
        return [float(x) for x in raw]
    except (TypeError, ValueError):
        return []


def _pair_motif_sim(a: dict, b: dict) -> float:
    va = a.get("emb_norm")
    vb = b.get("emb_norm")
    has_emb = bool(va) and bool(vb) and len(va) == len(vb)
    if has_emb:
        cos_v = sum(x * y for x, y in zip(va, vb))
        dino_sim = 0.0 if cos_v <= -1.0 else (1.0 if cos_v >= 1.0 else 0.5 * (cos_v + 1.0))
    else:
        dino_sim = 0.0

    ang_sim = 0.5 * (1.0 + math.cos(2.0 * (a["dom_angle"] - b["dom_angle"])))
    sym_sim = max(0.0, 1.0 - abs(a["symmetry"] - b["symmetry"]) / 255.0)
    if has_emb:
        return 0.62 * dino_sim + 0.23 * ang_sim + 0.15 * sym_sim
    return 0.60 * ang_sim + 0.40 * sym_sim


def _extract_motif_records(shot_lib, allowed_parents=None, max_per_tag: int = 24) -> dict[str, list[dict]]:
    by_tag: dict[str, list[dict]] = {t: [] for t in MOTIF_TAGS}
    allowed_set = {str(p) for p in allowed_parents} if allowed_parents else None

    if isinstance(shot_lib, list):
        shots = shot_lib
        frame_at = None
        emb_at = None
    else:
        shots = getattr(shot_lib, "shots", None) or []
        frame_at = getattr(shot_lib, "frame_at", None)
        emb_at = getattr(shot_lib, "emb_at", None)

    for s_idx, shot in enumerate(shots):
        if not isinstance(shot, dict):
            continue
        parent = str(shot.get("parent_name") or shot.get("parent") or shot.get("parent_path") or f"p_{s_idx}")
        if allowed_set is not None:
            ppath = str(shot.get("parent_path") or "")
            if parent not in allowed_set and ppath not in allowed_set:
                continue
        tags = {str(t) for t in (shot.get("action_tags") or ())}
        matched = [t for t in MOTIF_TAGS if t in tags]
        if not matched:
            continue

        emb = shot.get("emb")
        dom_angle = float(shot.get("dom_angle", 0.0))
        symmetry = float(shot.get("symmetry", 0.0))
        sakuga = float(shot.get("sakuga_u8") or shot.get("sakuga") or 128.0)

        if "frame_offset" in shot and "frame_count" in shot:
            f0 = int(shot.get("frame_offset") or 0)
            f1 = f0 + int(shot.get("frame_count") or 0)
        else:
            f0 = shot.get("frame_start")
            f1 = shot.get("frame_end")
        if f0 is not None and f1 is not None and f1 > f0:
            mid_idx = int((f0 + f1) // 2)
            if frame_at is not None:
                try:
                    fr = frame_at(mid_idx)
                    dom_angle = float(fr[10])
                    symmetry = float(fr[15])
                    sakuga = float(fr[16])
                except (IndexError, TypeError, ValueError):
                    pass
            if emb is None and emb_at is not None:
                try:
                    emb = emb_at(mid_idx)
                except (IndexError, TypeError, ValueError):
                    emb = None

        if symmetry <= 1.0 and symmetry > 0.0:
            symmetry *= 255.0
        emb_norm = _normalize_vec(_decode_emb_to_floats(emb)) if emb is not None else []
        rec = {
            "shot_idx": s_idx,
            "shot_id": shot.get("shot_id", s_idx),
            "parent": parent,
            "dom_angle": dom_angle,
            "symmetry": symmetry,
            "sakuga": sakuga,
            "emb_norm": emb_norm,
            "tags": matched,
        }
        for t in matched:
            by_tag[t].append(rec)

    # Keep top candidates per tag by sakuga energy so mining stays <15 ms.
    for t in MOTIF_TAGS:
        recs = by_tag[t]
        if len(recs) > max_per_tag:
            recs.sort(key=lambda r: -r["sakuga"])
            by_tag[t] = recs[:max_per_tag]
    return by_tag


def mine_motif_chains(
    shot_lib,
    max_chains: int = 6,
    min_len: int = 3,
    max_len: int = 4,
    min_sim: float = 0.72,
    allowed_parents=None,
) -> list[dict]:
    """Mine distinct-parent 3-4 shot visual-rhyme chains sharing >= ``min_sim`` similarity."""
    by_tag = _extract_motif_records(shot_lib, allowed_parents=allowed_parents)
    chains: list[dict] = []
    min_l = max(2, int(min_len))
    max_l = max(min_l, int(max_len))

    for tag, recs in by_tag.items():
        if len(recs) < min_l:
            continue
        used_seed_parents: set[str] = set()
        for seed in recs:
            if seed["parent"] in used_seed_parents:
                continue
            chain = [seed]
            parents = {seed["parent"]}
            sims = []
            # Greedily extend with highest similarity distinct-parent match >= min_sim
            for _ in range(max_l - 1):
                best_cand = None
                best_sim = -1.0
                for cand in recs:
                    if cand["parent"] in parents:
                        continue
                    sim_prev = _pair_motif_sim(chain[-1], cand)
                    sim_seed = _pair_motif_sim(seed, cand)
                    sim = min(sim_prev, sim_seed)
                    if sim >= min_sim and sim > best_sim:
                        best_sim = sim
                        best_cand = cand
                if best_cand is None:
                    break
                chain.append(best_cand)
                parents.add(best_cand["parent"])
                sims.append(best_sim)
            if len(chain) >= min_l:
                avg_sim = sum(sims) / len(sims) if sims else 0.0
                chains.append({
                    "tag": tag,
                    "score": round(avg_sim, 4),
                    "shots": [
                        {"shot_idx": c["shot_idx"], "shot_id": c["shot_id"], "parent": c["parent"]}
                        for c in chain
                    ],
                    "parents": sorted(parents),
                })
                used_seed_parents.add(seed["parent"])

    chains.sort(key=lambda c: (-len(c["shots"]), -c["score"]))
    return chains[:max(1, int(max_chains))]


# ---------------------------------------------------------------------------
# Layer 3 — Portfolio Diversity & Recent-Edit Cooldown
# ---------------------------------------------------------------------------

def load_recent_parent_counts(edits_dir=None, last_n: int = 5) -> dict[str, int]:
    """Count parent clip appearances across the most recent ``last_n`` ``cuts.json`` files."""
    counts: dict[str, int] = {}
    if edits_dir is None:
        return counts
    root = Path(edits_dir)
    if not root.is_dir():
        return counts
    found = []
    try:
        for p in root.rglob("cuts.json"):
            try:
                found.append((p.stat().st_mtime, p))
            except OSError:
                continue
    except OSError:
        return counts
    found.sort(key=lambda row: -row[0])
    for _mtime, path in found[:max(1, int(last_n))]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        items = data.get("cuts") if isinstance(data, dict) else (data if isinstance(data, list) else [])
        for item in items or ():
            if not isinstance(item, dict):
                continue
            parent = ""
            if item.get("path"):
                parent = Path(str(item["path"])).name
            elif item.get("clip") and not isinstance(item["clip"], int):
                parent = Path(str(item["clip"])).name
            elif isinstance(item.get("excerpt"), dict) and item["excerpt"].get("parent"):
                parent = str(item["excerpt"]["parent"])
            if parent:
                counts[parent] = counts.get(parent, 0) + 1
    return counts


def gumbel_noise(seed, key, tau: float = 3.5) -> float:
    """Deterministic pure-stdlib Gumbel(0, ``tau``) noise keyed by ``(seed, key)``."""
    t = float(tau)
    if t <= 0.0:
        return 0.0
    digest = hashlib.blake2b(f"{seed}|{key}".encode("utf-8", "replace"), digest_size=8).digest()
    u_int = int.from_bytes(digest, "big")
    u = (u_int + 0.5) / float(1 << 64)
    u = max(1e-7, min(1.0 - 1e-7, u))
    return -t * math.log(-math.log(u))


def _normalize_vec(vec: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in vec))
    if n <= 1e-9:
        return []
    inv = 1.0 / n
    return [x * inv for x in vec]


def dpp_diversity_bonus(cand_emb, selected_embs, scale: float = 6.0) -> float:
    """Incremental Gram-Schmidt orthogonal-projection diversity score in [0, ``scale``]."""
    v = _normalize_vec(_decode_emb_to_floats(cand_emb))
    if not v:
        return 0.0
    if not selected_embs:
        return float(scale)
    basis: list[list[float]] = []
    for raw in selected_embs:
        u = _decode_emb_to_floats(raw)
        if len(u) != len(v):
            continue
        for b in basis:
            proj = sum(x * y for x, y in zip(u, b))
            u = [x - proj * y for x, y in zip(u, b)]
        un = _normalize_vec(u)
        if un:
            basis.append(un)
    resid = list(v)
    for b in basis:
        proj = sum(x * y for x, y in zip(resid, b))
        resid = [x - proj * y for x, y in zip(resid, b)]
    orth_norm = math.sqrt(max(0.0, sum(x * x for x in resid)))
    return round(float(scale) * min(1.0, orth_norm), 4)
