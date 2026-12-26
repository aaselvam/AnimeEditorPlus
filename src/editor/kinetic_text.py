"""Phase P3 / V3: Toggleable Pillow kinetic typography overlay engine.

Dual-Python design:
  - Pure-stdlib importable under ``python -B -S`` (zero top-level PIL/cv2/numpy).
  - Delegates rendering to ``.venv\\Scripts\\python.exe -m src.editor.kinetic_text``.
  - Strictly gated by ``features["on_screen_lyrics"]`` (default False).
  - ZERO GPU launches (pure CPU Pillow/OpenCV + FFmpeg pipe with locked TV/BT.709 color).

V3 upgrades:
  - ALL lyric styles & densities route through the locked pre-rendered full-clause
    crop-reveal renderer (legacy re-wrapping ``_draw_clause_overlay`` removed so
    lines never jump vertically mid-clause).
  - Every-frame real hero alpha matte occlusion (no 4-frame matte cache lag).
  - 2.5D affine camera world-lock (background LK optical flow + RANSAC similarity,
    dampened 0.75, cut-reset).
  - APCA 0.0.98G perceptual contrast guard evaluated on the full uncropped clause.
  - 1.42x anchor-word scale hierarchy inside the locked layout.
  - Subtle beat-decaying red-biased halation + flow-aligned RGB chromatic aberration.
  - Stage 4B voiceline callout clause builder (``build_voiceline_callout_clause``).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from . import fonts as fonts_mod, media, paths, sentences

VENV_PYTHON = Path(__file__).resolve().parents[2] / ".venv" / "Scripts" / "python.exe"
VALID_STYLES = ("auto", "love_me", "dracula")
VALID_DENSITIES = ("drop_only", "occasionally", "scene_blended", "every_line", "always")
VALID_COMPOSITE_MODES = ("auto", "difference", "exclusion", "overlay", "soft_light", "screen")
DEFAULT_DENSITY = "drop_only"
QUADRANT_NAMES = ("top_left", "top_right", "bottom_left", "bottom_right")

ANCHOR_SCALE = 1.42
APCA_MIN_DISPLAY_LC = 45.0
AFFINE_DAMP = 0.75
AFFINE_CUT_DIFF_THRESH = 38.0
BEAT_OPTICS_TAU_S = 0.14
BEAT_CA_MAX_PX = 4.0

_SANS_FONTS = (
    r"C:\Windows\Fonts\bahnschrift.ttf",
    r"C:\Windows\Fonts\impact.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
)
_SERIF_FONTS = (
    r"C:\Windows\Fonts\georgiab.ttf",
    r"C:\Windows\Fonts\timesbd.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
)
_EDITORIAL_SERIF_FONTS = (
    r"C:\Windows\Fonts\georgia.ttf",
    r"C:\Windows\Fonts\times.ttf",
    r"C:\Windows\Fonts\georgiab.ttf",
    r"C:\Windows\Fonts\timesbd.ttf",
)


def is_available() -> bool:
    try:
        import PIL  # noqa: F401
        import numpy  # noqa: F401
        return True
    except ImportError:
        return VENV_PYTHON.is_file()


def _apca_luminance_scalar(rgb) -> float:
    r, g, b = (max(0.0, min(1.0, float(c) / 255.0 if float(c) > 1.0 else float(c))) for c in rgb[:3])
    y = 0.2126729 * (r ** 2.4) + 0.7151522 * (g ** 2.4) + 0.0721750 * (b ** 2.4)
    if y < 0.022:
        y += (0.022 - y) ** 1.414
    return y


def compute_apca_lc(bg_rgb, fg_rgb) -> float:
    """Compute APCA 0.0.98G perceptual lightness contrast ``L_c`` in ``[-108, +106]``.

    Inputs may be ``[0, 1]`` floats or ``[0, 255]`` byte RGB triples.
    Positive ``L_c`` = dark text on light background; negative = light text on dark.
    Pure stdlib (importable under ``python -B -S``).
    """
    y_bg = _apca_luminance_scalar(bg_rgb)
    y_fg = _apca_luminance_scalar(fg_rgb)
    if abs(y_bg - y_fg) < 0.0005:
        return 0.0
    if y_bg > y_fg:
        s_apc = (y_bg ** 0.56 - y_fg ** 0.57) * 1.14
        return 0.0 if s_apc < 0.001 else (s_apc - 0.027) * 100.0
    s_apc = (y_bg ** 0.65 - y_fg ** 0.62) * 1.14
    return 0.0 if s_apc > -0.001 else (s_apc + 0.027) * 100.0


def _apca_lc_array(bg_f, fg_f):
    """Vectorized APCA 0.0.98G ``L_c`` over ``(..., 3)`` float32 arrays in ``[0, 1]``."""
    import numpy as np

    b = np.clip(bg_f, 0.0, 1.0)
    f = np.clip(fg_f, 0.0, 1.0)
    y_bg = 0.2126729 * (b[..., 0] ** 2.4) + 0.7151522 * (b[..., 1] ** 2.4) + 0.0721750 * (b[..., 2] ** 2.4)
    y_fg = 0.2126729 * (f[..., 0] ** 2.4) + 0.7151522 * (f[..., 1] ** 2.4) + 0.0721750 * (f[..., 2] ** 2.4)
    y_bg = np.where(y_bg < 0.022, y_bg + np.power(np.maximum(0.0, 0.022 - y_bg), 1.414), y_bg)
    y_fg = np.where(y_fg < 0.022, y_fg + np.power(np.maximum(0.0, 0.022 - y_fg), 1.414), y_fg)

    bow_s = (np.power(y_bg, 0.56) - np.power(y_fg, 0.57)) * 1.14
    bow_lc = np.where(bow_s < 0.001, 0.0, (bow_s - 0.027) * 100.0)
    wob_s = (np.power(y_bg, 0.65) - np.power(y_fg, 0.62)) * 1.14
    wob_lc = np.where(wob_s > -0.001, 0.0, (wob_s + 0.027) * 100.0)

    lc = np.where(y_bg > y_fg, bow_lc, wob_lc)
    return np.where(np.abs(y_bg - y_fg) < 0.0005, 0.0, lc)


def select_negative_space_quadrant(mean_energy_grid: list[list[float]]) -> str:
    """Choose the lowest-salience quadrant from a 2x2 grid ``[[tl, tr], [bl, br]]``."""
    if not mean_energy_grid or len(mean_energy_grid) < 2 or len(mean_energy_grid[0]) < 2:
        return "bottom_left"
    candidates = [
        (float(mean_energy_grid[0][0]), "top_left"),
        (float(mean_energy_grid[0][1]), "top_right"),
        (float(mean_energy_grid[1][0]), "bottom_left"),
        (float(mean_energy_grid[1][1]), "bottom_right"),
    ]
    candidates.sort(key=lambda item: (item[0] - (0.015 if item[1].startswith("bottom") else 0.0), item[1]))
    return candidates[0][1]


def visible_words_at_frame(clause: dict, frame_idx: int, fps: int = 24) -> list[tuple[dict, bool]]:
    """Return ``[(word_dict, is_anchor), ...]`` visible at ``frame_idx`` (onset - 1f lead)."""
    if not isinstance(clause, dict):
        return []
    words = clause.get("words") or []
    anchor_idx = int(clause.get("anchor_index", -1))
    lead_frames = 1
    out = []
    for i, w in enumerate(words):
        w_start_f = max(0, round(float(w.get("start") or 0.0) * float(fps)) - lead_frames)
        if frame_idx >= w_start_f:
            out.append((w, i == anchor_idx))
    return out


def active_clause_at_time(sentence_graph: dict | None, t_sec: float) -> dict | None:
    """Return active vocal clause at ``t_sec`` (None during instrumental gaps or drops)."""
    if not isinstance(sentence_graph, dict):
        return None
    if sentences.is_in_instrumental_gap(t_sec, sentence_graph, pad_s=0.0):
        return None
    for cl in sentence_graph.get("clauses") or ():
        if cl.get("is_drop"):
            continue
        cs = float(cl.get("start") or 0.0) - 0.04
        # Respect hard cut-cleared end strictly (zero post-cut bleed!)
        tail_pad = 0.0 if cl.get("cut_cleared") else 0.06
        ce = float(cl.get("end") or 0.0) + tail_pad
        if cs <= t_sec <= ce:
            return cl
    return None


def build_voiceline_callout_clause(voiceline_entry: dict) -> dict:
    """Convert an ``audio/voicelines/`` sidecar into a matte-backed ``behind_subject`` clause.

    Expects ``{"callout": "UNLIMITED VOID", "start": t0, "end": t1, "character": "gojo"}``.
    Pure stdlib (importable under ``python -B -S``).
    """
    entry = voiceline_entry if isinstance(voiceline_entry, dict) else {}
    raw_text = str(entry.get("callout") or entry.get("text") or "").strip().upper()
    start = float(entry.get("start") or 0.0)
    end = float(entry.get("end") or (start + 1.4))
    if end <= start:
        end = start + 1.0
    character = str(entry.get("character") or "").strip()
    tokens = [t for t in raw_text.split() if t]
    if not tokens:
        return {}
    span = max(0.08, end - start)
    step = span / float(len(tokens))
    words = []
    for i, tok in enumerate(tokens):
        ws = start + i * step * 0.45
        we = start + (i + 1) * step
        words.append({"start": round(ws, 3), "end": round(max(we, ws + 0.08), 3), "word": tok})
    anchor_idx = len(tokens) - 1
    cid = str(entry.get("id") or f"vl_{character or 'char'}_{int(round(start * 1000))}")
    return {
        "id": cid,
        "text": " ".join(tokens),
        "start": round(start, 3),
        "end": round(end, 3),
        "mode": "lyric_hold",
        "layout": "behind_subject",
        "is_drop": False,
        "is_callout": True,
        "character": character,
        "energy": 0.85,
        "anchor_index": anchor_idx,
        "anchor_word": tokens[anchor_idx],
        "words": words,
    }


def _drop_time(entry) -> float | None:
    if isinstance(entry, dict):
        for k in ("t", "time", "drop", "start"):
            if entry.get(k) is not None:
                try:
                    return float(entry[k])
                except (TypeError, ValueError):
                    return None
        return None
    if isinstance(entry, (list, tuple)) and entry:
        try:
            return float(entry[0])
        except (TypeError, ValueError):
            return None
    try:
        return float(entry)
    except (TypeError, ValueError):
        return None


def _beat_times_list(beats) -> list[float]:
    out = []
    for b in (beats or ()):
        t = _drop_time(b)
        if t is not None:
            out.append(t)
    out.sort()
    return out


def _dt_since_last_beat(t_sec: float, beat_times: list[float]) -> float | None:
    if not beat_times:
        return None
    best = None
    for bt in beat_times:
        if bt <= t_sec + 0.02:
            d = max(0.0, t_sec - bt)
            best = d if best is None else min(best, d)
        else:
            break
    return best


def _split_long_clause_to_micro(cl: dict, max_words: int = 4, max_dur_s: float = 2.25) -> list[dict]:
    """Split >=5-word lyric lines into balanced 2-4 word micro-clauses (no 1-word orphans)."""
    if not isinstance(cl, dict) or cl.get("is_callout"):
        return [cl]
    words = [w for w in (cl.get("words") or ()) if isinstance(w, dict) and str(w.get("word") or "").strip()]
    if len(words) <= max_words:
        cs = float(cl.get("start") or 0.0)
        ce = float(cl.get("end") or (cs + 1.0))
        if ce - cs > max_dur_s:
            out = dict(cl)
            out["end"] = round(cs + max_dur_s, 3)
            return [out]
        return [cl]
    # Balanced split avoiding 1-word chunks (e.g., 5 -> 3+2, 6 -> 3+3, 7 -> 4+3, 8 -> 4+4)
    n = len(words)
    n_chunks = max(2, int(math.ceil(n / float(max_words))))
    base_sz = n // n_chunks
    rem = n % n_chunks
    sizes = [base_sz + (1 if ci < rem else 0) for ci in range(n_chunks)]
    if any(s < 2 for s in sizes) and len(sizes) >= 2:
        # Merge trailing/short chunk into neighbor
        sizes = [s for s in sizes if s >= 2] or [n]
        while sum(sizes) < n:
            sizes[-1] += 1
    chunks = []
    pos = 0
    for ci, sz in enumerate(sizes):
        grp = words[pos : pos + sz]
        pos += sz
        if not grp:
            continue
        gs = float(grp[0].get("start") or cl.get("start") or 0.0)
        ge = float(grp[-1].get("end") or (gs + 0.6))
        if ge - gs > max_dur_s:
            ge = gs + max_dur_s
        if ge <= gs:
            ge = gs + 0.35
        a_idx_orig = int(cl.get("anchor_index", -1))
        chunk_anchor = (a_idx_orig - (pos - sz)) if (pos - sz) <= a_idx_orig < pos else (len(grp) - 1)
        sub = dict(cl)
        sub["id"] = f"{cl.get('id', 'cl')}_m{ci}"
        sub["text"] = " ".join(str(w.get("word") or "").strip() for w in grp)
        sub["start"] = round(gs, 3)
        sub["end"] = round(ge, 3)
        sub["words"] = grp
        sub["anchor_index"] = int(max(0, min(len(grp) - 1, chunk_anchor)))
        sub["anchor_word"] = str(grp[sub["anchor_index"]].get("word") or "")
        sub["is_micro_split"] = True
        chunks.append(sub)
    return chunks if chunks else [cl]


def _clear_clauses_at_cuts(clauses: list[dict], cut_times=None, fps: int = 24) -> list[dict]:
    """End each micro-clause strictly 2 frames before a hard cut; drop cut-truncated/split 1-word orphans."""
    cuts = sorted(float(t) for t in (cut_times or ()) if t is not None)
    two_f = 2.0 / float(max(1, fps))
    out = []
    for cl in clauses:
        is_callout = bool(cl.get("is_callout"))
        words_orig = [w for w in (cl.get("words") or ()) if isinstance(w, dict) and str(w.get("word") or "").strip()]
        if not is_callout and cl.get("is_micro_split") and len(words_orig) < 2:
            continue
        cs = float(cl.get("start") or 0.0)
        ce = float(cl.get("end") or cs)
        trimmed_end = ce
        cut_hit = False
        for ct in cuts:
            if cs + 0.20 <= ct <= trimmed_end + two_f:
                trimmed_end = max(cs + 0.16, ct - two_f)
                cut_hit = True
                break
        if cut_hit or trimmed_end < ce - 1e-4:
            sub = dict(cl)
            sub["end"] = round(trimmed_end, 3)
            sub["cut_cleared"] = True
            kept_w = [w for w in words_orig if float(w.get("start") or 0.0) < trimmed_end - 0.04]
            if not is_callout and len(words_orig) >= 2 and len(kept_w) < 2:
                continue
            if not is_callout and cut_hit and len(kept_w) < 2:
                continue
            if kept_w:
                sub["words"] = kept_w
                sub["anchor_index"] = min(int(sub.get("anchor_index", 0)), len(kept_w) - 1)
                sub["text"] = " ".join(str(w.get("word") or "").strip() for w in kept_w)
            out.append(sub)
        else:
            out.append(cl)
    return out


def select_clauses_for_density(
    sentence_graph: dict | None,
    lyric_density: str = DEFAULT_DENSITY,
    drops=None,
    climax: dict | None = None,
    cut_times=None,
    fps: int = 24,
) -> list[dict]:
    """Select which vocal clauses are eligible for on-screen rendering."""
    if not isinstance(sentence_graph, dict):
        return []
    clauses = [cl for cl in (sentence_graph.get("clauses") or ()) if isinstance(cl, dict) and not cl.get("is_drop")]
    if not clauses:
        return []
    density = str(lyric_density or DEFAULT_DENSITY).strip().lower()
    if density == "every_line":
        density = "scene_blended"
    if density not in VALID_DENSITIES:
        density = DEFAULT_DENSITY
    if density in ("always", "scene_blended"):
        micro = []
        for cl in clauses:
            micro.extend(_split_long_clause_to_micro(cl))
        return _clear_clauses_at_cuts(micro, cut_times=cut_times, fps=fps)

    drop_times = [t for t in (_drop_time(d) for d in (drops or ())) if t is not None]
    climax_start = float(climax["start"]) if isinstance(climax, dict) and climax.get("start") is not None else None
    climax_end = float(climax["end"]) if isinstance(climax, dict) and climax.get("end") is not None else None

    if density == "occasionally":
        cap = 4 if len(clauses) < 6 else max(2, min(4, int(len(clauses) * 0.40)))
        scored_occ = []
        for idx, cl in enumerate(clauses):
            cs = float(cl.get("start") or 0.0)
            ce = float(cl.get("end") or cs)
            mid = 0.5 * (cs + ce)
            dur = max(0.0, ce - cs)
            prev_end = float(clauses[idx - 1].get("end") or clauses[idx - 1].get("start") or 0.0) if idx > 0 else -999.0
            next_start = float(clauses[idx + 1].get("start") or 999.0) if idx + 1 < len(clauses) else 999.0
            gap_before = (cs - prev_end) if idx > 0 else 0.0
            gap_after = (next_start - ce) if idx + 1 < len(clauses) else 0.0
            has_breathing_gap = (gap_before >= 1.2) or (gap_after >= 1.2)
            near_drop = any(abs(cs - dt) <= 2.5 or abs(mid - dt) <= 2.5 or abs(ce - dt) <= 2.5 for dt in drop_times)
            in_climax = (
                climax_start is not None and climax_end is not None
                and not (ce < climax_start - 0.5 or cs > climax_end + 0.5)
            )
            has_anchor = int(cl.get("anchor_index", -1)) >= 0
            is_melodic_hold = (str(cl.get("mode")) == "lyric_hold") or (dur >= 1.85 and has_anchor)
            if not (near_drop or in_climax or has_breathing_gap or is_melodic_hold or cl.get("is_callout")):
                continue
            energy = float(cl.get("energy") or cl.get("intensity") or 0.5)
            priority = (
                (12.0 if cl.get("is_callout") else 0.0)
                + (10.0 if near_drop else 0.0)
                + (6.0 if in_climax else 0.0)
                + (4.5 if is_melodic_hold else 0.0)
                + (min(4.0, max(gap_before, gap_after)) if has_breathing_gap else 0.0)
                + energy * 2.0
            )
            scored_occ.append((priority, cs, cl))
        scored_occ.sort(key=lambda r: (-r[0], r[1]))
        chosen_occ: list[dict] = []
        chosen_starts_occ: list[float] = []
        for _prio, cs, cl in scored_occ:
            if len(chosen_occ) >= cap:
                break
            if any(abs(cs - prev_s) < 3.0 for prev_s in chosen_starts_occ):
                continue
            chosen_occ.append(cl)
            chosen_starts_occ.append(cs)
        chosen_occ.sort(key=lambda cl: float(cl.get("start") or 0.0))
        micro_occ = []
        for cl in chosen_occ:
            micro_occ.extend(_split_long_clause_to_micro(cl))
        return _clear_clauses_at_cuts(micro_occ, cut_times=cut_times, fps=fps)

    cap = 4 if len(clauses) < 6 else max(2, min(4, int(len(clauses) * 0.35)))
    scored = []
    for cl in clauses:
        cs = float(cl.get("start") or 0.0)
        ce = float(cl.get("end") or cs)
        mid = 0.5 * (cs + ce)
        near_drop = any(abs(cs - dt) <= 2.5 or abs(mid - dt) <= 2.5 or abs(ce - dt) <= 2.5 for dt in drop_times)
        in_climax = (
            climax_start is not None and climax_end is not None
            and not (ce < climax_start - 0.5 or cs > climax_end + 0.5)
        )
        energy = float(cl.get("energy") or cl.get("intensity") or 0.5)
        has_anchor = int(cl.get("anchor_index", -1)) >= 0
        priority = (
            (12.0 if cl.get("is_callout") else 0.0)
            + (10.0 if near_drop else 0.0)
            + (6.0 if in_climax else 0.0)
            + energy * 2.5
            + (1.2 if has_anchor else 0.0)
            + (0.8 if str(cl.get("mode")) == "lyric_hold" else 0.0)
        )
        scored.append((priority, near_drop or in_climax or bool(cl.get("is_callout")), cs, cl))

    hits = [row for row in scored if row[1]]
    candidates = hits if hits else scored
    candidates.sort(key=lambda r: (-r[0], r[2]))
    target_cap = cap if hits else min(cap, 3)

    chosen: list[dict] = []
    chosen_starts: list[float] = []
    for _prio, _is_hit, cs, cl in candidates:
        if len(chosen) >= target_cap:
            break
        if any(abs(cs - prev_s) < 3.0 for prev_s in chosen_starts):
            continue
        chosen.append(cl)
        chosen_starts.append(cs)
    chosen.sort(key=lambda cl: float(cl.get("start") or 0.0))
    micro_drop = []
    for cl in chosen:
        micro_drop.extend(_split_long_clause_to_micro(cl))
    return _clear_clauses_at_cuts(micro_drop, cut_times=cut_times, fps=fps)


def compute_word_crop_slices(clause: dict, fps: int = 24) -> list[dict]:
    """Pure-stdlib word-synced crop reveal timing slices for a lyric clause."""
    if not isinstance(clause, dict):
        return []
    words = [w for w in (clause.get("words") or ()) if isinstance(w, dict) and str(w.get("word") or "").strip()]
    if not words:
        return []
    fps_f = float(fps or 24)
    clause_end_f = max(1, int(round(float(clause.get("end") or (float(words[-1].get("end") or 0.0) + 0.25)) * fps_f)))
    char_counts = [max(1, len(str(w.get("word") or "").strip())) for w in words]
    total_chars = float(sum(char_counts) + max(0, len(words) - 1))
    slices = []
    cum_chars = 0.0
    for i, w in enumerate(words):
        sf = max(0, int(round(float(w.get("start") or 0.0) * fps_f)) - 1)
        if i + 1 < len(words):
            ef = max(sf + 1, int(round(float(words[i + 1].get("start") or 0.0) * fps_f)) - 1)
        else:
            ef = max(sf + 1, clause_end_f)
        cum_chars += char_counts[i] + (1.0 if i > 0 else 0.0)
        reveal_frac = min(1.0, cum_chars / max(1.0, total_chars))
        slices.append({
            "word_index": i,
            "start_frame": sf,
            "end_frame": ef,
            "reveal_frac": round(reveal_frac, 4),
            "crop_right_pct": round((1.0 - reveal_frac) * 100.0, 2),
            "crop_bottom_pct": 0.0,
            "revealed_text": " ".join(str(x.get("word") or "").strip() for x in words[:i + 1]),
        })
    return slices


def _pick_font(style: str, size: int, font_path: str | None = None):
    from PIL import ImageFont

    sz = max(8, int(round(size)))
    if font_path and Path(font_path).is_file():
        try:
            return ImageFont.truetype(str(font_path), size=sz)
        except OSError:
            pass
    if style == "scene_blended":
        candidates = _EDITORIAL_SERIF_FONTS
    elif style == "dracula":
        candidates = _SERIF_FONTS
    else:
        candidates = _SANS_FONTS
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=sz)
            except OSError:
                continue
    return ImageFont.load_default()


def _balanced_wrap_tokens(tokens_with_flags: list[tuple[str, bool]], max_chars: int = 18, max_lines: int = 2) -> list[list[tuple[str, bool]]]:
    """Wrap ``[(text, is_anchor), ...]`` into at most ``max_lines`` balanced lines."""
    items = [(str(t).strip(), bool(a)) for t, a in (tokens_with_flags or []) if str(t).strip()]
    if not items:
        return []
    full = " ".join(t for t, _ in items)
    if len(items) <= 2 or len(full) <= max_chars or max_lines <= 1:
        return [items]

    best_split = None
    best_cost = float("inf")
    n = len(items)
    for k in range(1, n):
        left = items[:k]
        right = items[k:]
        if len(right) == 1 and not right[0][1] and n >= 3:
            continue
        if len(left) == 1 and n >= 3 and len(" ".join(t for t, _ in right)) > max_chars:
            continue
        l1 = len(" ".join(t for t, _ in left))
        l2 = len(" ".join(t for t, _ in right))
        overflow = max(0, l1 - max_chars) * 4.0 + max(0, l2 - max_chars) * 4.0
        imbalance = abs(l1 - l2)
        orphan_pen = 6.0 if (len(left) == 1 or (len(right) == 1 and not right[0][1])) else 0.0
        cost = overflow + imbalance + orphan_pen
        if cost < best_cost:
            best_cost = cost
            best_split = [left, right]
    if best_split is not None:
        return best_split
    mid = max(1, n // 2)
    return [items[:mid], items[mid:]]


def _estimate_subject_focus(arr):
    """CPU heuristic focal centroid & silhouette fallback when no hero alpha matte exists."""
    import numpy as np
    from PIL import Image, ImageFilter

    h, w = arr.shape[:2]
    sw, sh = 160, 90
    small = np.asarray(Image.fromarray(arr, mode="RGB").resize((sw, sh), Image.BILINEAR), dtype=np.float32)

    border = np.concatenate([
        small[:6, :, :].reshape(-1, 3),
        small[-6:, :, :].reshape(-1, 3),
        small[:, :8, :].reshape(-1, 3),
        small[:, -8:, :].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(border, axis=0)
    color_dist = np.linalg.norm(small - bg_med[None, None, :], axis=2)

    gray = 0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
    gx = np.abs(np.diff(gray, axis=1, append=gray[:, -1:]))
    gy = np.abs(np.diff(gray, axis=0, append=gray[-1:, :]))
    edge = gx + gy

    yy, xx = np.mgrid[0:sh, 0:sw]
    nx = (xx / float(sw - 1)) - 0.5
    ny = (yy / float(sh - 1)) - 0.45
    center_w = np.exp(-(nx * nx / 0.14 + ny * ny / 0.18))

    cd_norm = color_dist / max(24.0, float(np.percentile(color_dist, 92)))
    ed_norm = edge / max(18.0, float(np.percentile(edge, 92)))
    sal = np.clip(0.58 * cd_norm + 0.42 * ed_norm, 0.0, 2.0) * (0.45 + 0.55 * center_w)

    total = float(sal.sum()) + 1e-6
    cx = float((sal * (xx / float(sw - 1))).sum() / total)
    cy = float((sal * (yy / float(sh - 1))).sum() / total)

    thresh = max(0.58, float(np.percentile(sal, 68)))
    raw_fg = ((sal >= thresh) & (center_w >= 0.28)).astype(np.float32)
    cov = float(raw_fg.mean())
    center_mean = float(color_dist[sh // 4: (3 * sh) // 4, sw // 3: (2 * sw) // 3].mean())
    border_mean = float(np.concatenate([color_dist[:6, :].ravel(), color_dist[-6:, :].ravel()]).mean()) + 1e-3
    contrast_ratio = center_mean / border_mean
    behind = (0.12 <= cov <= 0.48) and (contrast_ratio >= 1.55)

    fg_mask = None
    if behind:
        mask_img = Image.fromarray((raw_fg * 255.0).astype(np.uint8), mode="L")
        mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=1.2))
        mask_img = mask_img.resize((w, h), Image.BILINEAR)
        fg_mask = np.clip(np.asarray(mask_img, dtype=np.float32) / 255.0, 0.0, 1.0)
        fg_mask = np.clip((fg_mask - 0.30) / 0.45, 0.0, 1.0)
    return {"cx": cx, "cy": cy, "behind_subject": behind, "fg_mask": fg_mask, "real_matte": False}


def _focus_from_real_matte(fg_mask):
    """Build a focus dict directly from an exact hero alpha matte ``(H, W)`` float32 in ``[0, 1]``."""
    import numpy as np

    h, w = fg_mask.shape[:2]
    cov = float((fg_mask >= 0.4).mean())
    if cov <= 0.01:
        return {"cx": 0.5, "cy": 0.46, "behind_subject": False, "fg_mask": None, "real_matte": True}
    sw, sh = max(1, w // 8), max(1, h // 8)
    small = fg_mask[::max(1, h // sh), ::max(1, w // sw)]
    total = float(small.sum()) + 1e-6
    yy, xx = np.mgrid[0:small.shape[0], 0:small.shape[1]]
    cx = float((small * (xx / max(1.0, float(small.shape[1] - 1)))).sum() / total)
    cy = float((small * (yy / max(1.0, float(small.shape[0] - 1)))).sum() / total)
    return {"cx": cx, "cy": cy, "behind_subject": True, "fg_mask": fg_mask, "real_matte": True}


def _load_mattes_entries(mattes_index=None, mattes_dir=None) -> list[dict]:
    """Load matte entries with timeline windows ``{start, end, path, fps}``."""
    index_path = None
    data = None
    if isinstance(mattes_index, dict):
        data = mattes_index
    elif mattes_index:
        p = Path(mattes_index)
        if p.is_dir():
            p = p / "index.json"
        if p.is_file():
            index_path = p
    elif mattes_dir:
        p = Path(mattes_dir)
        if p.is_file():
            index_path = p
        elif (p / "index.json").is_file():
            index_path = p / "index.json"

    if index_path is not None:
        try:
            data = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
    if not isinstance(data, dict):
        return []
    raw_mattes = data.get("mattes") or {}
    base_dir = index_path.parent if index_path is not None else (Path(mattes_dir) if mattes_dir else None)

    entries = []
    for _k, item in raw_mattes.items():
        if not isinstance(item, dict):
            continue
        mp = item.get("path")
        cand = Path(mp) if mp else None
        if (cand is None or not cand.is_file()) and base_dir and item.get("rel"):
            rel_p = base_dir.parent / str(item["rel"]) if str(item["rel"]).startswith("mattes/") else base_dir / str(item["rel"])
            if rel_p.is_file():
                cand = rel_p
        if cand is None or not cand.is_file():
            continue
        start = item.get("start")
        end = item.get("end")
        if start is None or end is None:
            continue
        try:
            s0 = float(start)
            s1 = float(end)
        except (TypeError, ValueError):
            continue
        if s1 > s0:
            entries.append({
                "start": s0,
                "end": s1,
                "path": cand,
                "fps": int(item.get("fps") or 24),
            })
    entries.sort(key=lambda r: r["start"])
    return entries


class _MatteFrameReader:
    """Streams exact every-frame grayscale alpha mattes for one hero window (no 4-frame lag)."""

    def __init__(self, entries: list[dict], width: int, height: int):
        self.entries = entries
        self.width = int(width)
        self.height = int(height)
        self._active_path = None
        self._cap = None
        self._active_start = 0.0
        self._active_fps = 24.0
        self._cur_idx = -1

    def _close(self):
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._active_path = None
        self._cur_idx = -1

    def read_at(self, t_sec: float):
        """Return ``(H, W)`` float32 alpha matte in ``[0, 1]`` for ``t_sec``, or ``None``."""
        hit = None
        for entry in self.entries:
            if entry["start"] - 0.02 <= t_sec <= entry["end"] + 0.02:
                hit = entry
                break
        if hit is None:
            return None
        try:
            import cv2
            import numpy as np
        except ImportError:
            return None

        path_str = str(hit["path"])
        if self._active_path != path_str:
            self._close()
            cap = cv2.VideoCapture(path_str)
            if not cap.isOpened():
                return None
            self._cap = cap
            self._active_path = path_str
            self._active_start = float(hit["start"])
            self._active_fps = float(hit.get("fps") or 24)
            self._cur_idx = -1

        target_idx = max(0, int(round((t_sec - self._active_start) * self._active_fps)))
        if target_idx != self._cur_idx + 1:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        self._cur_idx = target_idx
        gray = frame[:, :, 0] if frame.ndim == 3 else frame
        if gray.shape[0] != self.height or gray.shape[1] != self.width:
            gray = cv2.resize(gray, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        return np.clip(gray.astype(np.float32) * (1.0 / 255.0), 0.0, 1.0)

    def close(self):
        self._close()


class _ClauseAffineTracker:
    """Incremental 2.5D background camera lock using LK optical flow + RANSAC similarity."""

    def __init__(self, damp: float = AFFINE_DAMP, cut_thresh: float = AFFINE_CUT_DIFF_THRESH):
        self.damp = max(0.0, min(1.0, float(damp)))
        self.cut_thresh = float(cut_thresh)
        self._prev_gray = None
        self._prev_bg_mask = None
        self._cum = None
        self._scale_x = 1.0
        self._scale_y = 1.0

    def reset(self):
        import numpy as np

        self._prev_gray = None
        self._prev_bg_mask = None
        self._cum = np.eye(3, dtype=np.float32)

    def update(self, frame_bgr, fg_mask=None):
        """Return cumulative ``2x3`` float32 affine warp anchored to clause start frame."""
        import cv2
        import numpy as np

        h, w = frame_bgr.shape[:2]
        tw = min(480, w)
        th = max(16, int(round(h * (tw / float(max(1, w))))))
        self._scale_x = float(w) / float(max(1, tw))
        self._scale_y = float(h) / float(max(1, th))
        small = cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_AREA) if (tw != w or th != h) else frame_bgr
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small

        if fg_mask is not None:
            fm = cv2.resize(fg_mask.astype(np.float32), (tw, th), interpolation=cv2.INTER_AREA) if fg_mask.shape[:2] != (th, tw) else fg_mask.astype(np.float32)
            fg_bin = (fm >= 0.2).astype(np.uint8) * 255
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            fg_dil = cv2.dilate(fg_bin, k, iterations=1)
            bg_mask = (fg_dil == 0).astype(np.uint8) * 255
        else:
            bg_mask = np.full((th, tw), 255, dtype=np.uint8)

        if self._prev_gray is None or self._prev_gray.shape != gray.shape or self._cum is None:
            self._prev_gray = gray
            self._prev_bg_mask = bg_mask
            self._cum = np.eye(3, dtype=np.float32)
            return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

        # Detect shot cut and reset world-lock cleanly
        mad = float(np.mean(np.abs(gray.astype(np.float32) - self._prev_gray.astype(np.float32))))
        if mad >= self.cut_thresh:
            self._prev_gray = gray
            self._prev_bg_mask = bg_mask
            self._cum = np.eye(3, dtype=np.float32)
            return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

        pts = cv2.goodFeaturesToTrack(
            self._prev_gray, maxCorners=180, qualityLevel=0.02, minDistance=12, mask=self._prev_bg_mask
        )
        m_step = np.eye(3, dtype=np.float32)
        if pts is not None and len(pts) >= 6:
            nxt, status, _err = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, pts, None)
            if nxt is not None and status is not None:
                good = status.ravel() == 1
                p0 = pts[good].reshape(-1, 2)
                p1 = nxt[good].reshape(-1, 2)
                if len(p0) >= 6:
                    mat, inliers = cv2.estimateAffinePartial2D(
                        p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0
                    )
                    if mat is not None and (inliers is None or int(inliers.sum()) >= 5):
                        # Extract dampened (tx, ty, scale, rot)
                        a, b = float(mat[0, 0]), float(mat[1, 0])
                        raw_s = math.hypot(a, b)
                        raw_rot = math.atan2(b, a)
                        raw_tx = float(mat[0, 2]) * self._scale_x
                        raw_ty = float(mat[1, 2]) * self._scale_y

                        s_d = 1.0 + (raw_s - 1.0) * self.damp
                        s_d = max(0.99, min(1.01, s_d))
                        r_d = 0.0
                        tx_d = max(-12.0, min(12.0, raw_tx * self.damp))
                        ty_d = max(-12.0, min(12.0, raw_ty * self.damp))

                        cos_r, sin_r = math.cos(r_d) * s_d, math.sin(r_d) * s_d
                        m_step = np.array([
                            [cos_r, -sin_r, tx_d],
                            [sin_r, cos_r, ty_d],
                            [0.0, 0.0, 1.0],
                        ], dtype=np.float32)

        self._cum = (m_step @ self._cum).astype(np.float32)
        # Strict +-12px drift cap so typography stays anchored cleanly on screen
        self._cum[0, 2] = float(max(-12.0, min(12.0, self._cum[0, 2])))
        self._cum[1, 2] = float(max(-12.0, min(12.0, self._cum[1, 2])))
        self._prev_gray = gray
        self._prev_bg_mask = bg_mask
        return self._cum[:2, :].copy()


def _track_clause_affine(frames_bgr, fg_masks=None, damp: float = AFFINE_DAMP, cut_thresh: float = AFFINE_CUT_DIFF_THRESH):
    """Track 2.5D background camera motion across a clause's BGR frames.

    Excludes foreground mattes (``fg_mask >= 0.2``) so character motion never drags
    background-locked text. Returns one ``2x3`` float32 affine matrix per frame,
    anchored to frame 0 (identity) and resetting on shot cuts.
    """
    if not frames_bgr:
        return []
    tracker = _ClauseAffineTracker(damp=damp, cut_thresh=cut_thresh)
    mats = []
    for i, frame in enumerate(frames_bgr):
        fm = fg_masks[i] if (fg_masks is not None and i < len(fg_masks)) else None
        mats.append(tracker.update(frame, fg_mask=fm))
    return mats


def _warp_layer_affine(img_or_arr, m_2x3):
    """Apply a ``2x3`` affine camera-lock warp to a PIL Image or NumPy array."""
    import numpy as np

    if m_2x3 is None:
        return img_or_arr
    if (
        abs(float(m_2x3[0, 0]) - 1.0) < 1e-4
        and abs(float(m_2x3[1, 1]) - 1.0) < 1e-4
        and abs(float(m_2x3[0, 1])) < 1e-4
        and abs(float(m_2x3[1, 0])) < 1e-4
        and abs(float(m_2x3[0, 2])) < 0.05
        and abs(float(m_2x3[1, 2])) < 0.05
    ):
        return img_or_arr
    try:
        import cv2
        from PIL import Image
    except ImportError:
        return img_or_arr
    is_pil = hasattr(img_or_arr, "mode") and hasattr(img_or_arr, "size")
    arr = np.asarray(img_or_arr) if is_pil else img_or_arr
    h, w = arr.shape[:2]
    warped = cv2.warpAffine(
        arr, m_2x3.astype(np.float32), (w, h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    if is_pil:
        return Image.fromarray(warped, mode=img_or_arr.mode)
    return warped


def _apply_beat_optics(roi_rgb, text_alpha, dt_since_beat: float | None, height: int = 1080,
                       flow_dir: tuple[float, float] = (1.0, 0.0)):
    """Apply subtle beat-decaying red-biased halation + flow-aligned RGB chromatic aberration.

    Inputs:
      - ``roi_rgb``: ``(H, W, 3)`` float32 in ``[0, 1]`` (composited ROI).
      - ``text_alpha``: ``(H, W, 1)`` or ``(H, W)`` float32 in ``[0, 1]``.
      - ``dt_since_beat``: seconds since last beat/anchor hit (``None`` disables pulse).
    """
    import numpy as np

    if dt_since_beat is None:
        return roi_rgb
    dt = max(0.0, float(dt_since_beat))
    e = math.exp(-dt / BEAT_OPTICS_TAU_S)
    if e < 0.02:
        return roi_rgb

    out = roi_rgb.astype(np.float32, copy=True)
    alpha_2d = text_alpha[..., 0] if text_alpha.ndim == 3 else text_alpha
    if alpha_2d.size == 0 or float(alpha_2d.max()) <= 0.01:
        return out

    # 1. Red-biased film halation scatter (screen bloom tinted (1.0, 0.18, 0.05))
    y = 0.2126729 * out[..., 0] + 0.7151522 * out[..., 1] + 0.0721750 * out[..., 2]
    # Smoothstep(0.55, 0.85, Y) gated by text alpha so only glowing letters bloom
    t_ss = np.clip((y - 0.55) / (0.85 - 0.55), 0.0, 1.0)
    mask = (t_ss * t_ss * (3.0 - 2.0 * t_ss)) * np.clip(alpha_2d, 0.0, 1.0)
    hal = np.zeros_like(out)
    hal[..., 0] = out[..., 0] * mask * 1.0
    hal[..., 1] = out[..., 1] * mask * 0.18
    hal[..., 2] = out[..., 2] * mask * 0.05

    sigma = max(1.0, min(18.0, 0.012 * float(height)))
    try:
        import cv2
        hal_blur = cv2.GaussianBlur(hal, (0, 0), sigmaX=sigma, sigmaY=sigma)
    except ImportError:
        from PIL import Image, ImageFilter
        hal_u8 = np.clip(hal * 255.0, 0.0, 255.0).astype(np.uint8)
        hal_blur = np.asarray(
            Image.fromarray(hal_u8, mode="RGB").filter(ImageFilter.GaussianBlur(radius=sigma)),
            dtype=np.float32,
        ) * (1.0 / 255.0)
    k_hal = 0.20 + 0.30 * e
    out = 1.0 - (1.0 - np.clip(out, 0.0, 1.0)) * (1.0 - np.clip(k_hal * hal_blur, 0.0, 1.0))

    # 2. Horizontal / flow-aligned RGB chromatic aberration (+/- 4px * e(dt))
    ux, uy = float(flow_dir[0]), float(flow_dir[1])
    norm = math.hypot(ux, uy)
    if norm > 1e-4:
        ux, uy = ux / norm, uy / norm
    else:
        ux, uy = 1.0, 0.0
    dx = int(round(BEAT_CA_MAX_PX * e * ux))
    dy = int(round(BEAT_CA_MAX_PX * e * uy))
    if dx != 0 or dy != 0:
        shifted = out.copy()
        shifted[..., 0] = np.roll(np.roll(out[..., 0], dx, axis=1), dy, axis=0)
        shifted[..., 2] = np.roll(np.roll(out[..., 2], -dx, axis=1), -dy, axis=0)
        # Gate CA strictly to text silhouette band so background stays razor sharp
        ca_w = np.clip(alpha_2d * 1.15, 0.0, 1.0)[..., None] * min(1.0, 0.35 + 0.65 * e)
        out = out * (1.0 - ca_w) + shifted * ca_w

    return np.clip(out, 0.0, 1.0)


def _harmonized_scene_tint(arr, x0: int, y0: int, x1: int, y1: int):
    """Sample local RGB palette behind the text box and return (base_rgb, accent_rgb, is_dark)."""
    import numpy as np

    h, w = arr.shape[:2]
    rx0, rx1 = max(0, min(w - 1, x0)), max(1, min(w, x1))
    ry0, ry1 = max(0, min(h - 1, y0)), max(1, min(h, y1))
    patch = arr[ry0:ry1, rx0:rx1].astype(np.float32)
    if patch.size == 0:
        return (248, 240, 224), (255, 86, 98), True
    mean_rgb = patch.reshape(-1, 3).mean(axis=0)
    luma = float(0.299 * mean_rgb[0] + 0.587 * mean_rgb[1] + 0.114 * mean_rgb[2])
    is_dark = luma < 118.0
    neutral = np.array([255.0, 244.0, 220.0], dtype=np.float32) if mean_rgb[0] >= mean_rgb[2] else np.array([232.0, 246.0, 255.0], dtype=np.float32)
    peak = max(1.0, float(mean_rgb.max()))
    norm_hue = mean_rgb * (255.0 / peak)
    base = np.clip(0.68 * neutral + 0.32 * norm_hue, 0.0, 255.0)
    if not is_dark:
        base = np.clip(base * np.array([1.0, 0.96, 0.80]), 0.0, 255.0)
    if mean_rgb[0] > mean_rgb[2] + 18.0:
        accent = (255, 224, 128) if luma < 90.0 else (238, 68, 72)
    else:
        accent = (255, 64, 88)
    return tuple(int(round(v)) for v in base), accent, is_dark


def _render_editorial_text_layer(tokens: list[tuple[str, bool]], font, width: int, height: int,
                                 base_rgb: tuple[int, int, int], accent_rgb: tuple[int, int, int],
                                 center_y: int, stretch_y: float = 1.28, arc_deg: float = 0.0,
                                 behind_subject: bool = False, return_boxes: bool = False,
                                 flank_split: bool = False, anchor_font=None,
                                 anchor_scale: float = ANCHOR_SCALE):
    """Render tall condensed display text onto RGBA layer with 1.42x anchor hierarchy.

    Returns ``(layer, shadow, word_boxes)`` when ``return_boxes=True`` so callers can
    crop-reveal the pre-rendered full clause word-by-word with zero jitter.
    """
    from PIL import Image, ImageDraw

    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    word_boxes: list[tuple[int, int, int, int, int]] = []
    if not tokens:
        return (layer, shadow, word_boxes) if return_boxes else (layer, shadow)

    # Support 1.42x anchor hierarchy inside the locked pre-rendered layout
    has_anchor = any(is_a for _, is_a in tokens)
    if anchor_font is None and has_anchor and len(tokens) > 1:
        a_sz = max(int(font.size) + 4, int(round(float(font.size) * float(anchor_scale))))
        anchor_font = _pick_font("scene_blended", a_sz, font_path=getattr(font, "path", None))
    eff_anchor_font = anchor_font if (anchor_font is not None and has_anchor and len(tokens) > 1) else font

    dummy = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    glyph_pad = 18

    def _font_for(is_a: bool):
        return eff_anchor_font if is_a else font

    # Shared baseline helper using font ascent
    def _ascent_of(fnt) -> float:
        try:
            asc, _desc = fnt.getmetrics()
            return float(asc)
        except Exception:
            return float(fnt.size) * 0.82

    if flank_split and 2 <= len(tokens) <= 4:
        mid = len(tokens) // 2
        groups = [(tokens[:mid], int(width * 0.06)), (tokens[mid:], None)]
        # Title-safe auto-fit so flank columns stay inside 42% of frame width.
        max_flank_w = max(64, int(width * 0.42))
        peak_grp_w = 0
        for grp, _fixed_x in groups:
            sp_w = dummy.textlength(" ", font=font)
            ww = [dummy.textlength(t, font=_font_for(is_a)) for t, is_a in grp]
            peak_grp_w = max(peak_grp_w, int(math.ceil(sum(ww) + sp_w * max(0, len(grp) - 1))) + glyph_pad * 2)
        if peak_grp_w > max_flank_w:
            fit_scale = max(0.45, max_flank_w / float(peak_grp_w))
            new_f_sz = max(24, int(font.size * fit_scale))
            font = _pick_font("scene_blended", new_f_sz, font_path=getattr(font, "path", None))
            if eff_anchor_font is not font:
                new_a_sz = max(new_f_sz + 2, int(eff_anchor_font.size * fit_scale))
                eff_anchor_font = _pick_font("scene_blended", new_a_sz, font_path=getattr(font, "path", None))
        max_f_sz = max(int(font.size), int(eff_anchor_font.size))
        max_asc = max(_ascent_of(font), _ascent_of(eff_anchor_font))
        strip_h = int(math.ceil(max_f_sz * 1.45)) + glyph_pad * 2
        new_h = max(8, int(round(strip_h * stretch_y)))
        y_line = max(0, min(height - new_h, int(center_y - new_h * 0.5)))
        for g_idx, (grp, fixed_x) in enumerate(groups):
            space_w = dummy.textlength(" ", font=font)
            w_widths = [dummy.textlength(t, font=_font_for(is_a)) for t, is_a in grp]
            tot_w = int(math.ceil(sum(w_widths) + space_w * max(0, len(grp) - 1))) + glyph_pad * 2
            strip = Image.new("RGBA", (max(8, tot_w), strip_h), (0, 0, 0, 0))
            s_strip = Image.new("RGBA", (max(8, tot_w), strip_h), (0, 0, 0, 0))
            sd, shd = ImageDraw.Draw(strip), ImageDraw.Draw(s_strip)
            x_left = int(fixed_x) if fixed_x is not None else max(8, width - tot_w - int(width * 0.06))
            clamped_x_left = max(0, min(width - 1, x_left))
            x_cur = float(glyph_pad)
            baseline_y = int(glyph_pad * 0.5) + max_asc
            for (tok, is_a), tw in zip(grp, w_widths):
                fnt = _font_for(is_a)
                y_tok = baseline_y - _ascent_of(fnt)
                col = (*accent_rgb, 248) if is_a else (*base_rgb, 238)
                for _ox, _oy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                    shd.text((x_cur + _ox, y_tok + _oy), tok, font=fnt, fill=(0, 0, 0, 175))
                shd.text((x_cur + 2, y_tok + 3), tok, font=fnt, fill=(0, 0, 0, 150))
                sd.text((x_cur, y_tok), tok, font=fnt, fill=col)
                word_boxes.append((int(clamped_x_left + x_cur - 6), y_line, int(clamped_x_left + x_cur + tw + 8), y_line + new_h, g_idx))
                x_cur += tw + space_w
            strip = strip.resize((max(8, tot_w), new_h), Image.BICUBIC)
            s_strip = s_strip.resize((max(8, tot_w), new_h), Image.BICUBIC)
            layer.alpha_composite(strip, (clamped_x_left, y_line))
            shadow.alpha_composite(s_strip, (clamped_x_left, y_line))
        return (layer, shadow, word_boxes) if return_boxes else (layer, shadow)

    max_chars = 15 if behind_subject else 22
    lines = _balanced_wrap_tokens(tokens, max_chars=max_chars, max_lines=2)
    max_f_sz = max(int(font.size), int(eff_anchor_font.size))
    max_asc = max(_ascent_of(font), _ascent_of(eff_anchor_font))
    line_step = int(max_f_sz * stretch_y * 0.96)
    y_start = int(center_y - (len(lines) * line_step) * 0.5)

    # Title-safe auto-fit so long uppercase / anchor lines never clip past the frame edges.
    max_line_w = max(64, int(width * 0.88))
    peak_line_w = 0
    for ln in lines:
        sp_w = dummy.textlength(" ", font=font)
        ww = [dummy.textlength(t, font=_font_for(is_a)) for t, is_a in ln]
        peak_line_w = max(peak_line_w, int(math.ceil(sum(ww) + sp_w * max(0, len(ln) - 1))) + glyph_pad * 2)
    if peak_line_w > max_line_w:
        fit_scale = max(0.45, max_line_w / float(peak_line_w))
        new_f_sz = max(24, int(font.size * fit_scale))
        font = _pick_font("scene_blended", new_f_sz, font_path=getattr(font, "path", None))
        if eff_anchor_font is not font:
            new_a_sz = max(new_f_sz + 2, int(eff_anchor_font.size * fit_scale))
            eff_anchor_font = _pick_font("scene_blended", new_a_sz, font_path=getattr(font, "path", None))
        max_f_sz = max(int(font.size), int(eff_anchor_font.size))
        max_asc = max(_ascent_of(font), _ascent_of(eff_anchor_font))
        line_step = int(max_f_sz * stretch_y * 0.96)
        y_start = int(center_y - (len(lines) * line_step) * 0.5)

    for l_idx, ln in enumerate(lines):
        space_w = dummy.textlength(" ", font=font)
        word_widths = [dummy.textlength(t, font=_font_for(is_a)) for t, is_a in ln]
        total_w = int(math.ceil(sum(word_widths) + space_w * max(0, len(ln) - 1))) + glyph_pad * 2
        strip_h = int(math.ceil(max_f_sz * 1.45)) + glyph_pad * 2
        strip_w = max(8, total_w)

        strip = Image.new("RGBA", (strip_w, strip_h), (0, 0, 0, 0))
        s_strip = Image.new("RGBA", (strip_w, strip_h), (0, 0, 0, 0))
        sd = ImageDraw.Draw(strip)
        shd = ImageDraw.Draw(s_strip)
        y_line = y_start + l_idx * line_step
        x_left = int((width - strip_w) * 0.5)
        clamped_x_left = max(0, min(width - 1, x_left))
        clamped_y_line = max(0, min(height - 1, y_line))
        new_h = max(8, int(round(strip_h * stretch_y)))

        x_cur = float(glyph_pad)
        baseline_y = int(glyph_pad * 0.5) + max_asc
        for (tok, is_a), tw in zip(ln, word_widths):
            fnt = _font_for(is_a)
            y_tok = baseline_y - _ascent_of(fnt)
            col = (*accent_rgb, 248) if is_a else (*base_rgb, 238)
            for _ox, _oy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                shd.text((x_cur + _ox, y_tok + _oy), tok, font=fnt, fill=(0, 0, 0, 175))
            shd.text((x_cur + 2, y_tok + 3), tok, font=fnt, fill=(0, 0, 0, 150))
            sd.text((x_cur, y_tok), tok, font=fnt, fill=col)
            # Non-overlapping line band so revealing line 0 never bleeds into line 1.
            band_y0 = max(0, y_line)
            band_y1 = min(height, y_line + line_step) if l_idx + 1 < len(lines) else min(height, y_line + new_h)
            word_boxes.append((int(clamped_x_left + x_cur - 4), band_y0, int(clamped_x_left + x_cur + tw + 6), max(band_y0 + 1, band_y1), l_idx))
            x_cur += tw + space_w

        strip = strip.resize((strip_w, new_h), Image.BICUBIC)
        s_strip = s_strip.resize((strip_w, new_h), Image.BICUBIC)

        if abs(arc_deg) < 0.25 or behind_subject:
            layer.alpha_composite(strip, (clamped_x_left, clamped_y_line))
            shadow.alpha_composite(s_strip, (clamped_x_left, clamped_y_line))
        else:
            n_slices = min(36, max(12, strip_w // 18))
            arc_amp = height * (0.018 * (arc_deg / 6.0))
            for si in range(n_slices):
                sx0 = int(round(si * strip_w / n_slices))
                sx1 = int(round((si + 1) * strip_w / n_slices))
                if sx1 <= sx0:
                    continue
                u = ((sx0 + sx1) * 0.5) / float(max(1, strip_w)) * 2.0 - 1.0
                dy = int(round(arc_amp * (u * u - 0.35)))
                dx_pos = max(0, min(width - 1, clamped_x_left + sx0))
                dy_pos = max(0, min(height - 1, clamped_y_line + dy))
                layer.alpha_composite(strip.crop((sx0, 0, sx1, new_h)), (dx_pos, dy_pos))
                shadow.alpha_composite(s_strip.crop((sx0, 0, sx1, new_h)), (dx_pos, dy_pos))
    return (layer, shadow, word_boxes) if return_boxes else (layer, shadow)


def _choose_layout_and_blend(clause: dict, n_words: int, behind: bool, composite_mode: str = "auto") -> tuple[str, str]:
    """Select aesthetic layout & composite mode."""
    explicit_layout = str(clause.get("layout") or "").strip().lower()
    if explicit_layout in ("behind_subject", "center_impact", "flank_split", "lower_third_editorial"):
        layout = explicit_layout
    else:
        is_short_punch = (1 <= n_words <= 3) and (
            bool(clause.get("is_drop")) or float(clause.get("energy") or 0.5) >= 0.58 or str(clause.get("mode")) == "lyric_hold"
        )
        if behind and 2 <= n_words <= 4 and not is_short_punch:
            layout = "flank_split"
        elif behind:
            layout = "behind_subject"
        elif is_short_punch:
            layout = "center_impact"
        else:
            layout = "lower_third_editorial"

    req = str(composite_mode or "auto").strip().lower()
    if req in ("difference", "exclusion", "overlay", "soft_light", "screen"):
        blend_mode = req
    else:
        # Clean editorial cream-white soft_light by default; avoid harsh difference inversion.
        blend_mode = "soft_light"
    return layout, blend_mode


def _apply_blend_mode(b_f, fg_rgb, mode: str, is_dark: bool):
    import numpy as np

    if mode == "difference":
        return np.abs(b_f - fg_rgb)
    if mode == "exclusion":
        return b_f + fg_rgb - 2.0 * b_f * fg_rgb
    if mode == "overlay":
        return np.where(b_f <= 0.5, 2.0 * b_f * fg_rgb, 1.0 - 2.0 * (1.0 - b_f) * (1.0 - fg_rgb))
    if mode == "screen":
        return 1.0 - (1.0 - b_f) * (1.0 - fg_rgb)
    soft_light = np.where(
        fg_rgb <= 0.5,
        b_f - (1.0 - 2.0 * fg_rgb) * b_f * (1.0 - b_f),
        b_f + (2.0 * fg_rgb - 1.0) * (np.sqrt(np.clip(b_f, 0.0, 1.0)) - b_f),
    )
    screen = 1.0 - (1.0 - b_f) * (1.0 - fg_rgb)
    return (0.58 * soft_light + 0.42 * screen) if is_dark else (0.46 * soft_light + 0.38 * fg_rgb + 0.16 * screen)


def _draw_scene_blended_overlay(
    base_img,
    clause: dict,
    visible: list[tuple[dict, bool]],
    width: int,
    height: int,
    focus_info: dict | None = None,
    font_path: str | None = None,
    composite_mode: str = "auto",
    affine_m=None,
    dt_since_beat: float | None = None,
    flow_dir: tuple[float, float] = (1.0, 0.0),
    lyric_style: str = "auto",
    clause_cache: dict | None = None,
):
    """Unified zero-jitter full-clause crop-reveal renderer with APCA guard, mattes & optics."""
    import numpy as np
    from PIL import Image, ImageFilter

    if not visible:
        return base_img

    arr = np.asarray(base_img, dtype=np.uint8)
    focus = focus_info if focus_info is not None else _estimate_subject_focus(arr)
    behind = bool(focus.get("behind_subject"))
    fg_mask = focus.get("fg_mask")
    cy_frac = float(focus.get("cy", 0.46))

    all_words = [w for w in (clause.get("words") or ()) if isinstance(w, dict) and str(w.get("word") or "").strip()]
    anchor_idx = int(clause.get("anchor_index", -1))
    n_words = len(all_words) if all_words else len(visible)
    cid = str(clause.get("id") or id(clause))

    cached = clause_cache.get(cid) if clause_cache is not None else None
    if cached is not None:
        layout = cached["layout"]
        blend_mode = cached["blend_mode"]
        center_y = cached["center_y"]
        arc_deg = cached["arc_deg"]
        flank = cached["flank"]
        base_rgb = cached["base_rgb"]
        accent_rgb = cached["accent_rgb"]
        is_dark = cached["is_dark"]
        full_pairs = cached["full_pairs"]
        txt_img = cached["txt_base"].copy()
        shd_img = cached["shd_base"].copy()
        word_boxes = list(cached["word_boxes_base"])
    else:
        layout, blend_mode = _choose_layout_and_blend(clause, n_words, behind, composite_mode=composite_mode)

        if layout == "center_impact":
            font_sz = max(72, int(round(height * 0.155)))
            center_y = int(round(height * 0.50))
            arc_deg = 0.0
            flank = False
            case_fn = str.upper
        elif layout == "flank_split":
            font_sz = max(54, int(round(height * 0.105)))
            center_y = int(round(height * max(0.38, min(0.62, cy_frac))))
            arc_deg = 0.0
            flank = True
            case_fn = str.upper
        elif layout == "behind_subject":
            font_sz = max(66, int(round(height * 0.132)))
            center_y = int(round(height * max(0.32, min(0.62, cy_frac - 0.04))))
            arc_deg = 0.0
            flank = False
            case_fn = str.upper
        else:
            font_sz = max(54, int(round(height * 0.105)))
            arc_deg = 0.0
            if cy_frac < 0.52:
                center_y = int(round(height * 0.76))
            else:
                center_y = int(round(height * 0.26))
            flank = False
            case_fn = str.upper if lyric_style == "love_me" else str.lower

        font_kind = "love_me" if lyric_style == "love_me" else ("dracula" if lyric_style == "dracula" else "scene_blended")
        font = _pick_font(font_kind, font_sz, font_path=font_path)
        full_pairs = (
            [(case_fn(str(w.get("word") or "").strip()), idx == anchor_idx) for idx, w in enumerate(all_words)]
            if all_words
            else [(case_fn(str(w.get("word") or "").strip()), is_a) for w, is_a in visible]
        )

        base_rgb, accent_rgb, is_dark = _harmonized_scene_tint(
            arr, int(width * 0.18), max(0, center_y - font_sz), int(width * 0.82), min(height, center_y + font_sz)
        )
        if blend_mode in ("difference", "exclusion"):
            base_rgb = (242, 232, 218) if is_dark else (238, 224, 210)
            accent_rgb = (255, 86, 118) if is_dark else (80, 185, 255)

        txt_base, shd_base, word_boxes_base = _render_editorial_text_layer(
            full_pairs, font, width, height, base_rgb, accent_rgb,
            center_y=center_y, stretch_y=1.28, arc_deg=arc_deg,
            behind_subject=(layout == "behind_subject"), return_boxes=True, flank_split=flank,
        )
        if clause_cache is not None:
            clause_cache.clear()
            clause_cache[cid] = {
                "layout": layout,
                "blend_mode": blend_mode,
                "center_y": center_y,
                "arc_deg": arc_deg,
                "flank": flank,
                "base_rgb": base_rgb,
                "accent_rgb": accent_rgb,
                "is_dark": is_dark,
                "full_pairs": full_pairs,
                "txt_base": txt_base,
                "shd_base": shd_base,
                "word_boxes_base": tuple(word_boxes_base),
            }
            txt_img = txt_base.copy()
            shd_img = shd_base.copy()
            word_boxes = list(word_boxes_base)
        else:
            txt_img = txt_base
            shd_img = shd_base
            word_boxes = word_boxes_base

    n_reveal = min(len(full_pairs), len(visible))

    # Apply 2.5D camera world-lock warp before occlusion compositing
    if affine_m is not None:
        txt_img = _warp_layer_affine(txt_img, affine_m)
        shd_img = _warp_layer_affine(shd_img, affine_m)
        # Warp word reveal boxes by the same affine matrix so crop-reveal stays locked
        warped_boxes = []
        a00, a01, a02 = float(affine_m[0, 0]), float(affine_m[0, 1]), float(affine_m[0, 2])
        a10, a11, a12 = float(affine_m[1, 0]), float(affine_m[1, 1]), float(affine_m[1, 2])
        for x0, y0, x1, y1, l_idx in word_boxes:
            corners = ((x0, y0), (x1, y0), (x0, y1), (x1, y1))
            xs = [a00 * cx + a01 * cy + a02 for cx, cy in corners]
            ys = [a10 * cx + a11 * cy + a12 for cx, cy in corners]
            warped_boxes.append((
                max(0, int(round(min(xs)))),
                max(0, int(round(min(ys)))),
                min(width, int(round(max(xs)))),
                min(height, int(round(max(ys)))),
                l_idx,
            ))
        word_boxes = warped_boxes

    # Evaluate APCA 0.0.98G contrast guard on the FULL uncropped clause BEFORE masking
    # so blend mode/fallback never flips mid-clause (zero color flicker!).
    shd_blur_full = shd_img.filter(ImageFilter.GaussianBlur(radius=4.5))
    full_t_a = np.asarray(txt_img.getchannel("A"), dtype=np.uint8)
    full_s_a = np.asarray(shd_blur_full.getchannel("A"), dtype=np.uint8)
    fy, fx = np.nonzero((full_t_a > 0) | (full_s_a > 0))
    if fy.size == 0:
        return base_img
    fy0, fy1 = int(fy.min()), int(fy.max()) + 1
    fx0, fx1 = int(fx.min()), int(fx.max()) + 1
    ft_crop = np.asarray(txt_img.crop((fx0, fy0, fx1, fy1)), dtype=np.float32) * (1.0 / 255.0)
    fs_alpha = full_s_a[fy0:fy1, fx0:fx1, None].astype(np.float32) * (1.0 / 255.0)
    fb_f = arr[fy0:fy1, fx0:fx1].astype(np.float32) * (1.0 / 255.0)
    f_alpha = ft_crop[:, :, 3:4]
    if layout in ("behind_subject", "flank_split") and fg_mask is not None:
        f_occ = 1.0 - fg_mask[fy0:fy1, fx0:fx1, None]
        f_alpha = f_alpha * f_occ
        fs_alpha = fs_alpha * f_occ
    shade_k = 0.48 if is_dark else 0.66
    fb_shaded = fb_f * (1.0 - fs_alpha * shade_k) if blend_mode not in ("difference", "exclusion") else fb_f
    f_fg_rgb = ft_crop[:, :, :3]
    f_blended = _apply_blend_mode(fb_shaded, f_fg_rgb, blend_mode, is_dark=is_dark)
    f_mix_a = f_alpha * (0.94 if blend_mode in ("difference", "exclusion") else (0.86 if is_dark else 0.78))
    f_cand = fb_shaded * (1.0 - f_mix_a) + f_blended * f_mix_a

    use_fallback = False
    f_active = f_alpha[:, :, 0] > 0.25
    if int(f_active.sum()) >= 20:
        lc_map = _apca_lc_array(fb_shaded, f_cand)
        mean_abs_lc = float(np.abs(lc_map[f_active]).mean())
        use_fallback = mean_abs_lc < APCA_MIN_DISPLAY_LC

    # Zero-jitter word-synced CROP REVEAL on pre-rendered full clause
    if word_boxes and n_reveal < len(full_pairs):
        from PIL import ImageDraw
        reveal_mask = Image.new("L", (width, height), 0)
        md = ImageDraw.Draw(reveal_mask)
        arc_pad = 24 if abs(arc_deg) >= 0.25 else 0
        for x0, y0, x1, y1, _l_idx in word_boxes[:n_reveal]:
            rx0 = max(0, x0 - 4)
            ry0 = max(0, y0 - arc_pad)
            rx1 = min(width, x1 + 4)
            ry1 = min(height, y1 + arc_pad)
            if rx1 > rx0 and ry1 > ry0:
                md.rectangle((rx0, ry0, rx1, ry1), fill=255)
        mask_arr = np.asarray(reveal_mask, dtype=np.uint8)
        txt_img.putalpha(Image.fromarray(np.minimum(full_t_a, mask_arr), mode="L"))
        s_a_u8 = np.minimum(full_s_a, mask_arr)
    else:
        s_a_u8 = full_s_a

    # Fast ROI compositing + beat-synced optics
    t_a_u8 = np.asarray(txt_img.getchannel("A"), dtype=np.uint8)
    nonzero_y, nonzero_x = np.nonzero((t_a_u8 > 0) | (s_a_u8 > 0))
    if nonzero_y.size == 0:
        return base_img
    y0, y1 = int(nonzero_y.min()), int(nonzero_y.max()) + 1
    x0, x1 = int(nonzero_x.min()), int(nonzero_x.max()) + 1

    out_arr = arr.copy()
    t_crop = np.asarray(txt_img.crop((x0, y0, x1, y1)), dtype=np.float32) * (1.0 / 255.0)
    s_alpha = s_a_u8[y0:y1, x0:x1, None].astype(np.float32) * (1.0 / 255.0)
    b_f = out_arr[y0:y1, x0:x1].astype(np.float32) * (1.0 / 255.0)

    alpha = t_crop[:, :, 3:4]
    if layout in ("behind_subject", "flank_split") and fg_mask is not None:
        occ = 1.0 - fg_mask[y0:y1, x0:x1, None]
        alpha *= occ
        s_alpha *= occ

    fg_rgb = t_crop[:, :, :3]
    if use_fallback:
        screen = 1.0 - (1.0 - b_f) * (1.0 - fg_rgb)
        b_dark = b_f * (1.0 - s_alpha * 0.68)
        fb_blend = 0.68 * screen + 0.32 * fg_rgb
        cand = b_dark * (1.0 - alpha * 0.92) + fb_blend * (alpha * 0.92)
    else:
        if blend_mode not in ("difference", "exclusion"):
            b_f *= (1.0 - s_alpha * (0.48 if is_dark else 0.66))
        blended = _apply_blend_mode(b_f, fg_rgb, blend_mode, is_dark=is_dark)
        mix_alpha = alpha * (0.94 if blend_mode in ("difference", "exclusion") else (0.88 if is_dark else 0.84))
        cand = b_f * (1.0 - mix_alpha) + blended * mix_alpha

    if dt_since_beat is not None:
        cand = _apply_beat_optics(cand, alpha, dt_since_beat=dt_since_beat, height=height, flow_dir=flow_dir)

    out_arr[y0:y1, x0:x1] = np.clip(cand * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out_arr, mode="RGB")


def _apply_overlays_inproc(
    src_video: Path,
    dst_video: Path,
    sentence_graph: dict,
    lyric_style: str = "auto",
    lyric_density: str = DEFAULT_DENSITY,
    drops=None,
    climax: dict | None = None,
    font_path: str | None = None,
    composite_mode: str = "auto",
    mattes_index=None,
    mattes_dir=None,
    beats=None,
    enable_camera_lock: bool = False,
    cut_times=None,
    fps: int = 24,
    width: int = 1920,
    height: int = 1080,
) -> Path:
    import numpy as np
    from PIL import Image

    ffmpeg_exe = media.ffmpeg()
    if not ffmpeg_exe:
        raise ValueError("FFmpeg not found for kinetic_text.")

    density_key = str(lyric_density or DEFAULT_DENSITY).strip().lower()
    if density_key == "every_line":
        density_key = "scene_blended"
    if density_key not in VALID_DENSITIES:
        density_key = DEFAULT_DENSITY
    clauses = select_clauses_for_density(
        sentence_graph, lyric_density=density_key, drops=drops, climax=climax,
        cut_times=cut_times, fps=fps,
    )
    filtered_graph = dict(sentence_graph, clauses=clauses)
    beat_times = _beat_times_list(beats)

    matte_entries = _load_mattes_entries(mattes_index=mattes_index, mattes_dir=mattes_dir)
    matte_reader = _MatteFrameReader(matte_entries, width, height) if matte_entries else None
    affine_tracker = _ClauseAffineTracker(damp=AFFINE_DAMP, cut_thresh=AFFINE_CUT_DIFF_THRESH) if enable_camera_lock else None
    active_cid = None

    dec_cmd = [
        str(ffmpeg_exe), "-nostdin", "-v", "error",
        "-filter_threads", "1", "-hwaccel", "none", "-threads", "2",
        "-i", str(src_video), "-an",
        "-vf", f"scale={width}:{height}:in_range=tv:out_range=full:in_color_matrix=bt709:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=rgb24",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    is_inter = dst_video.suffix.lower() == paths.INTERMEDIATE_EXT
    enc_cmd = [
        str(ffmpeg_exe), "-nostdin", "-y", "-v", "error",
        "-filter_threads", "1",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps),
        "-threads", "2", "-i", "-", "-an",
        "-vf", "scale=in_range=full:out_range=tv:in_color_matrix=bt709:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p",
        "-c:v", "libx264", "-threads", "2",
        "-x264-params", "threads=2:lookahead-threads=1:sliced-threads=0:rc-lookahead=16",
        "-preset", "slow", "-crf", "16", "-tune", "animation",
        "-pix_fmt", "yuv420p", "-r", str(fps),
        "-colorspace", "bt709", "-color_primaries", "bt709",
        "-color_trc", "bt709", "-color_range", "tv",
    ]
    if is_inter:
        enc_cmd.extend(["-f", paths.INTERMEDIATE_FMT])
    else:
        enc_cmd.extend(["-video_track_timescale", "12288"])
    enc_cmd.append(str(dst_video))

    frame_bytes = width * height * 3
    cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=cflags)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=cflags)
    try:
        assert dec.stdout is not None and enc.stdin is not None
        f_idx = 0
        focus_cache: dict[str, dict] = {}
        clause_render_cache: dict = {}
        while True:
            raw = dec.stdout.read(frame_bytes)
            if not raw or len(raw) < frame_bytes:
                break
            t_sec = f_idx / float(fps)
            cl = active_clause_at_time(filtered_graph, t_sec)
            if cl is not None:
                vis = visible_words_at_frame(cl, f_idx, fps=fps)
                if vis:
                    arr = np.frombuffer(raw, dtype=np.uint8, count=frame_bytes).reshape((height, width, 3))
                    img = Image.fromarray(arr, mode="RGB")
                    cid = str(cl.get("id"))
                    if cid != active_cid:
                        active_cid = cid
                        focus_cache.clear()
                        clause_render_cache.clear()
                        if affine_tracker is not None:
                            affine_tracker.reset()

                    # Every-frame real hero alpha matte occlusion (zero 4-frame lag!)
                    real_mask = matte_reader.read_at(t_sec) if matte_reader is not None else None
                    if real_mask is not None:
                        focus = _focus_from_real_matte(real_mask)
                    else:
                        if cid not in focus_cache or (f_idx % 4 == 0):
                            focus_cache[cid] = _estimate_subject_focus(arr)
                        focus = focus_cache[cid]

                    affine_m = None
                    if affine_tracker is not None:
                        try:
                            frame_bgr = arr[:, :, ::-1]
                            affine_m = affine_tracker.update(frame_bgr, fg_mask=focus.get("fg_mask"))
                        except Exception:
                            affine_m = None

                    dt_beat = _dt_since_last_beat(t_sec, beat_times)
                    if dt_beat is None:
                        # Subtle pulse on anchor word onset even without explicit beat array
                        a_idx = int(cl.get("anchor_index", -1))
                        cl_words = cl.get("words") or []
                        if 0 <= a_idx < len(cl_words):
                            a_start = float(cl_words[a_idx].get("start") or 0.0)
                            if t_sec >= a_start:
                                dt_beat = t_sec - a_start

                    # ALL styles & densities route through locked pre-rendered crop-reveal renderer
                    out_img = _draw_scene_blended_overlay(
                        img, cl, vis, width, height, focus_info=focus,
                        font_path=font_path, composite_mode=composite_mode,
                        affine_m=affine_m, dt_since_beat=dt_beat,
                        lyric_style=lyric_style,
                        clause_cache=clause_render_cache,
                    )
                    enc.stdin.write(out_img.tobytes())
                    f_idx += 1
                    continue
            else:
                active_cid = None
                if focus_cache:
                    focus_cache.clear()
                if clause_render_cache:
                    clause_render_cache.clear()
            enc.stdin.write(raw)
            f_idx += 1
        enc.stdin.close()
        dec.stdout.close()
        dec_err = dec.stderr.read().decode("utf-8", "replace") if dec.stderr else ""
        enc_err = enc.stderr.read().decode("utf-8", "replace") if enc.stderr else ""
        if dec.stderr:
            dec.stderr.close()
        if enc.stderr:
            enc.stderr.close()
        dec.wait(timeout=60)
        rc = enc.wait(timeout=180)
        if rc != 0:
            raise ValueError(f"kinetic_text FFmpeg encode failed ({rc}): {enc_err.strip() or dec_err.strip()}")
    except Exception:
        for p in (dec, enc):
            if p.poll() is None:
                p.kill()
        raise
    finally:
        if matte_reader is not None:
            matte_reader.close()
    return dst_video


def apply_kinetic_lyrics(
    src_video: Path | str,
    dst_video: Path | str,
    sentence_graph: dict | None,
    enabled: bool = False,
    lyric_style: str = "auto",
    lyric_density: str = DEFAULT_DENSITY,
    drops=None,
    climax: dict | None = None,
    font_path: str | None = None,
    font_choice: str = "auto",
    look: str = "auto",
    composite_mode: str = "auto",
    mattes_index=None,
    mattes_dir=None,
    beats=None,
    enable_camera_lock: bool = False,
    cut_times=None,
    fps: int = 24,
    width: int = 1920,
    height: int = 1080,
) -> bool:
    """Apply Pillow/OpenCV kinetic typography to ``src_video`` -> ``dst_video``.

    Returns ``True`` if text overlay ran, ``False`` if skipped (disabled or no eligible clauses).
    """
    if not enabled or not isinstance(sentence_graph, dict) or not sentence_graph.get("clauses"):
        return False
    style_key = str(lyric_style or "auto").strip().lower()
    if style_key not in VALID_STYLES:
        style_key = "auto"
    density_key = str(lyric_density or DEFAULT_DENSITY).strip().lower()
    if density_key not in VALID_DENSITIES:
        density_key = DEFAULT_DENSITY
    if not select_clauses_for_density(sentence_graph, lyric_density=density_key, drops=drops, climax=climax, cut_times=cut_times, fps=fps):
        return False

    resolved_font_path = font_path
    if not resolved_font_path:
        picked = fonts_mod.pick_font_for_vibe(font_choice, look=look, style=style_key)
        resolved_font_path = picked.get("path") or None

    src_p = Path(src_video)
    dst_p = Path(dst_video)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    try:
        import numpy  # noqa: F401
        import PIL  # noqa: F401
        _apply_overlays_inproc(
            src_p, dst_p, sentence_graph, lyric_style=style_key,
            lyric_density=density_key, drops=drops, climax=climax,
            font_path=resolved_font_path, composite_mode=composite_mode,
            mattes_index=mattes_index, mattes_dir=mattes_dir,
            beats=beats, enable_camera_lock=enable_camera_lock, cut_times=cut_times,
            fps=fps, width=width, height=height,
        )
        return True
    except ImportError:
        pass
    if not VENV_PYTHON.is_file():
        return False

    cfg = {
        "src_video": str(src_p.resolve()),
        "dst_video": str(dst_p.resolve()),
        "sentence_graph": sentence_graph,
        "lyric_style": style_key,
        "lyric_density": density_key,
        "drops": list(drops or ()),
        "climax": climax,
        "font_path": resolved_font_path,
        "composite_mode": composite_mode,
        "mattes_index": str(mattes_index) if isinstance(mattes_index, (str, Path)) else mattes_index,
        "mattes_dir": str(mattes_dir) if mattes_dir else None,
        "beats": list(beats or ()),
        "enable_camera_lock": bool(enable_camera_lock),
        "cut_times": list(cut_times or ()),
        "fps": int(fps),
        "width": int(width),
        "height": int(height),
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(cfg, tmp)
        cfg_path = Path(tmp.name)
    try:
        repo_root = str(Path(__file__).resolve().parents[2])
        cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        done = subprocess.run(
            [str(VENV_PYTHON), "-m", "src.editor.kinetic_text", "--config", str(cfg_path)],
            cwd=repo_root, capture_output=True, text=True, timeout=240,
            creationflags=cflags,
        )
        if done.returncode != 0:
            raise ValueError(f"kinetic_text worker failed: {done.stderr.strip()[-400:]}")
        return True
    finally:
        cfg_path.unlink(missing_ok=True)


def _main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    try:
        import cv2
        cv2.setNumThreads(2)
    except Exception:
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    _apply_overlays_inproc(
        Path(cfg["src_video"]), Path(cfg["dst_video"]),
        cfg["sentence_graph"], lyric_style=cfg.get("lyric_style", "auto"),
        lyric_density=cfg.get("lyric_density", DEFAULT_DENSITY),
        drops=cfg.get("drops"), climax=cfg.get("climax"),
        font_path=cfg.get("font_path"),
        composite_mode=cfg.get("composite_mode", "auto"),
        mattes_index=cfg.get("mattes_index"),
        mattes_dir=cfg.get("mattes_dir"),
        beats=cfg.get("beats"),
        enable_camera_lock=bool(cfg.get("enable_camera_lock", False)),
        cut_times=cfg.get("cut_times"),
        fps=int(cfg.get("fps", 24)), width=int(cfg.get("width", 1920)), height=int(cfg.get("height", 1080)),
    )


if __name__ == "__main__":
    _main()
