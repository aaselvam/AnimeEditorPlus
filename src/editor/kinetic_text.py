"""Phase P3: Toggleable Pillow kinetic typography overlay engine.

Dual-Python design:
  - Pure-stdlib importable under ``python -B -S`` (zero top-level PIL/cv2/numpy).
  - Delegates rendering to ``.venv\\Scripts\\python.exe -m src.editor.kinetic_text``.
  - Strictly gated by ``features["on_screen_lyrics"]`` (default False).
  - ZERO GPU launches (pure CPU Pillow + FFmpeg pipe with locked TV/BT.709 color).

Styles:
  - ``love_me``: sequential word build in a **locked negative-space quadrant**
    (computed from edge/gradient salience averaged over the entire clause hold
    so text never jumps mid-clause or covers faces). Crisp bold sans + punchline accent.
  - ``dracula``: bold centered serif with high-contrast shadow/glow + punchline accent.
  - ``auto``: uses ``love_me`` on ``lyric_hold`` clauses and ``dracula`` on ``lyric_flow``.

Timing:
  - Every word appears at ``word_onset - 1 frame`` (at 24fps).
  - Automatically suppresses ALL text during ``instrumental_gaps`` and drops.
"""
from __future__ import annotations

import argparse
import json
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


def select_negative_space_quadrant(mean_energy_grid: list[list[float]]) -> str:
    """Choose the lowest-salience quadrant from a 2x2 grid ``[[tl, tr], [bl, br]]``.

    Pure stdlib helper so tests can assert locked placement deterministically.
    """
    if not mean_energy_grid or len(mean_energy_grid) < 2 or len(mean_energy_grid[0]) < 2:
        return "bottom_left"
    candidates = [
        (float(mean_energy_grid[0][0]), "top_left"),
        (float(mean_energy_grid[0][1]), "top_right"),
        (float(mean_energy_grid[1][0]), "bottom_left"),
        (float(mean_energy_grid[1][1]), "bottom_right"),
    ]
    # Prefer lower-half slightly on ties (more natural lyric eye-line)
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
        cs = float(cl.get("start") or 0.0) - 0.06  # allow 1-frame lead before clause start
        ce = float(cl.get("end") or 0.0) + 0.14    # crisp hold tail
        if cs <= t_sec <= ce:
            return cl
    return None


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


def select_clauses_for_density(
    sentence_graph: dict | None,
    lyric_density: str = DEFAULT_DENSITY,
    drops=None,
    climax: dict | None = None,
) -> list[dict]:
    """Select which vocal clauses are eligible for on-screen rendering.

    - ``"always"`` / ``"scene_blended"`` / ``"every_line"``: all non-drop vocal clauses.
    - ``"occasionally"``: ONLY clauses near a drop/climax hook, OR with >= 1.2s breathing
      room before/after the sentence, OR melodic holds (``lyric_hold`` / dur >= 1.85s + anchor);
      spaced >= 3.0s apart, capped at 4 (or <= 40% when >= 6 clauses exist).
    - ``"drop_only"`` (default): ONLY 2-4 high-impact drop/climax/hook clauses,
      spaced >= 3.0s apart, capped at <= 35% of clauses when >= 6 clauses exist.
    """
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
        return clauses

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
            if not (near_drop or in_climax or has_breathing_gap or is_melodic_hold):
                continue
            energy = float(cl.get("energy") or cl.get("intensity") or 0.5)
            priority = (
                (10.0 if near_drop else 0.0)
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
        return chosen_occ

    # drop_only: pick key drop / climax / hook clauses only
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
            (10.0 if near_drop else 0.0)
            + (6.0 if in_climax else 0.0)
            + energy * 2.5
            + (1.2 if has_anchor else 0.0)
            + (0.8 if str(cl.get("mode")) == "lyric_hold" else 0.0)
        )
        scored.append((priority, near_drop or in_climax, cs, cl))

    # Prefer drop/climax-matched clauses first; otherwise fall back to top 2-3 highest-priority hooks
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
    return chosen


def compute_word_crop_slices(clause: dict, fps: int = 24) -> list[dict]:
    """Pure-stdlib word-synced crop reveal timing slices for a lyric clause.

    Each slice reports the timeline frame window where ``k`` words are revealed via
    a crisp right-edge crop (no text re-centering jump), suitable for Resolve metadata.
    """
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

    if font_path and Path(font_path).is_file():
        try:
            return ImageFont.truetype(str(font_path), size=size)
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
                return ImageFont.truetype(fp, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _compute_clause_quadrants_inproc(ffmpeg_exe, video_path: Path, clauses: list[dict], fps: int) -> dict[str, str]:
    """Average edge/gradient salience across each clause's full hold to lock 1 quadrant."""
    import numpy as np

    w, h = 160, 90
    frame_bytes = w * h
    argv = [
        str(ffmpeg_exe), "-nostdin", "-v", "error",
        "-i", str(video_path), "-an",
        "-vf", f"scale={w}:{h}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ]
    done = subprocess.run(
        argv, capture_output=True, check=False, timeout=90,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
    )
    raw = done.stdout or b""
    n_f = len(raw) // frame_bytes
    if n_f <= 0:
        return {str(cl.get("id")): "bottom_left" for cl in clauses}

    grays = np.frombuffer(raw, dtype=np.uint8, count=n_f * frame_bytes).reshape((n_f, h, w)).astype(np.float32)
    # Gradient magnitude (high near faces/eyes/sharp anime ink lines; low in negative space)
    gx = np.abs(np.diff(grays, axis=2, append=grays[:, :, -1:]))
    gy = np.abs(np.diff(grays, axis=1, append=grays[:, -1:, :]))
    edge = gx + gy
    # Downweight extreme top/bottom cinema border rows slightly
    my, mx = h // 2, w // 2
    locked = {}
    for cl in clauses:
        cid = str(cl.get("id"))
        f0 = max(0, min(n_f - 1, int(round(float(cl.get("start") or 0.0) * fps))))
        f1 = max(f0 + 1, min(n_f, int(round(float(cl.get("end") or 0.0) * fps))))
        avg = edge[f0:f1].mean(axis=0)
        grid = [
            [float(avg[:my, :mx].mean()), float(avg[:my, mx:].mean())],
            [float(avg[my:, :mx].mean()), float(avg[my:, mx:].mean())],
        ]
        locked[cid] = select_negative_space_quadrant(grid)
    return locked


def _balanced_wrap_tokens(tokens_with_flags: list[tuple[str, bool]], max_chars: int = 18, max_lines: int = 2) -> list[list[tuple[str, bool]]]:
    """Wrap ``[(text, is_anchor), ...]`` into at most ``max_lines`` balanced lines.

    Prevents accidental non-anchor single-word orphans like ``SHE'S GOT / IT``;
    only isolates the final word onto line 2 when ``is_anchor`` is explicitly True.
    """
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
        # Avoid single-word non-anchor orphan on line 2 (or 1-word first line when len >= 3)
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
    """Estimate focal centroid & optional central foreground occlusion mask on CPU.

    Returns ``{"cx": float, "cy": float, "behind_subject": bool, "fg_mask": np.ndarray | None}``
    where ``fg_mask`` (H, W) float32 in [0, 1] is 1.0 on the foreground subject.
    """
    import numpy as np
    from PIL import Image, ImageFilter

    h, w = arr.shape[:2]
    sw, sh = 160, 90
    small = np.asarray(Image.fromarray(arr, mode="RGB").resize((sw, sh), Image.BILINEAR), dtype=np.float32)

    # Border color reference for subject-vs-background separation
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

    # Detect crisp central subject silhouette (like Gojo centered against golden sky)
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
        # Soft feather on silhouette edges so letters melt behind the subject cleanly
        fg_mask = np.clip(np.asarray(mask_img, dtype=np.float32) / 255.0, 0.0, 1.0)
        # Keep mask strong only in core subject (> 0.35) so outer letters stay legible
        fg_mask = np.clip((fg_mask - 0.30) / 0.45, 0.0, 1.0)
    return {"cx": cx, "cy": cy, "behind_subject": behind, "fg_mask": fg_mask}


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
    # Warm/cool harmonic tint pulling 28% toward local hue + 72% luminous cream/ice
    neutral = np.array([255.0, 244.0, 220.0], dtype=np.float32) if mean_rgb[0] >= mean_rgb[2] else np.array([232.0, 246.0, 255.0], dtype=np.float32)
    peak = max(1.0, float(mean_rgb.max()))
    norm_hue = mean_rgb * (255.0 / peak)
    base = np.clip(0.68 * neutral + 0.32 * norm_hue, 0.0, 255.0)
    if not is_dark:
        # Slightly warmer deeper cream-gold on bright scenes (like drac_1)
        base = np.clip(base * np.array([1.0, 0.96, 0.80]), 0.0, 255.0)
    # Accent pop harmonizing with scene temperature (crimson/magenta or electric cyan/gold)
    if mean_rgb[0] > mean_rgb[2] + 18.0:
        accent = (255, 224, 128) if luma < 90.0 else (238, 68, 72)
    else:
        accent = (255, 64, 88)
    return tuple(int(round(v)) for v in base), accent, is_dark


def _render_editorial_text_layer(tokens: list[tuple[str, bool]], font, width: int, height: int,
                                 base_rgb: tuple[int, int, int], accent_rgb: tuple[int, int, int],
                                 center_y: int, stretch_y: float = 1.28, arc_deg: float = 0.0,
                                 behind_subject: bool = False, return_boxes: bool = False,
                                 flank_split: bool = False):
    """Render tall condensed serif/display text onto RGBA layer with optional arc/flank layout.

    When ``return_boxes=True``, also returns ``word_boxes`` (one ``(x0, y0, x1, y1, line_idx)``
    per token) so callers can crop-reveal the pre-rendered clause word-by-word with zero jitter!
    """
    import math
    from PIL import Image, ImageDraw

    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    word_boxes: list[tuple[int, int, int, int, int]] = []
    if not tokens:
        return (layer, shadow, word_boxes) if return_boxes else (layer, shadow)

    dummy = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    glyph_pad = 16

    # Flank-split layout (e.g. "OH MY"   "OH MY" / first half left, second half right around subject)
    if flank_split and 2 <= len(tokens) <= 4:
        mid = len(tokens) // 2
        groups = [(tokens[:mid], int(width * 0.06)), (tokens[mid:], None)]
        strip_h = int(math.ceil(font.size * 1.45)) + glyph_pad * 2
        new_h = max(8, int(round(strip_h * stretch_y)))
        y_line = max(0, min(height - new_h, int(center_y - new_h * 0.5)))
        for g_idx, (grp, fixed_x) in enumerate(groups):
            space_w = dummy.textlength(" ", font=font)
            w_widths = [dummy.textlength(t, font=font) for t, _ in grp]
            tot_w = int(math.ceil(sum(w_widths) + space_w * max(0, len(grp) - 1))) + glyph_pad * 2
            strip = Image.new("RGBA", (max(8, tot_w), strip_h), (0, 0, 0, 0))
            s_strip = Image.new("RGBA", (max(8, tot_w), strip_h), (0, 0, 0, 0))
            sd, shd = ImageDraw.Draw(strip), ImageDraw.Draw(s_strip)
            x_left = int(fixed_x) if fixed_x is not None else max(8, width - tot_w - int(width * 0.06))
            x_cur = float(glyph_pad)
            y_base = int(glyph_pad * 0.5)
            for (tok, is_a), tw in zip(grp, w_widths):
                col = (*accent_rgb, 248) if is_a else (*base_rgb, 238)
                shd.text((x_cur + 2, y_base + 3), tok, font=font, fill=(0, 0, 0, 120))
                sd.text((x_cur, y_base), tok, font=font, fill=col)
                word_boxes.append((int(x_left + x_cur - 6), y_line, int(x_left + x_cur + tw + 8), y_line + new_h, g_idx))
                x_cur += tw + space_w
            strip = strip.resize((max(8, tot_w), new_h), Image.BICUBIC)
            s_strip = s_strip.resize((max(8, tot_w), new_h), Image.BICUBIC)
            layer.alpha_composite(strip, (max(0, min(width - 1, x_left)), y_line))
            shadow.alpha_composite(s_strip, (max(0, min(width - 1, x_left)), y_line))
        return (layer, shadow, word_boxes) if return_boxes else (layer, shadow)

    # Standard centered 1-2 line editorial layout
    max_chars = 15 if behind_subject else 22
    lines = _balanced_wrap_tokens(tokens, max_chars=max_chars, max_lines=2)
    line_step = int(font.size * stretch_y * 1.02)
    y_start = int(center_y - (len(lines) * line_step) * 0.5)

    for l_idx, ln in enumerate(lines):
        space_w = dummy.textlength(" ", font=font)
        word_widths = [dummy.textlength(t, font=font) for t, _ in ln]
        total_w = int(math.ceil(sum(word_widths) + space_w * max(0, len(ln) - 1))) + glyph_pad * 2
        strip_h = int(math.ceil(font.size * 1.45)) + glyph_pad * 2
        strip_w = max(8, total_w)

        strip = Image.new("RGBA", (strip_w, strip_h), (0, 0, 0, 0))
        s_strip = Image.new("RGBA", (strip_w, strip_h), (0, 0, 0, 0))
        sd = ImageDraw.Draw(strip)
        shd = ImageDraw.Draw(s_strip)
        y_line = y_start + l_idx * line_step
        x_left = int((width - strip_w) * 0.5)
        new_h = max(8, int(round(strip_h * stretch_y)))

        x_cur = float(glyph_pad)
        y_base = int(glyph_pad * 0.5)
        for (tok, is_a), tw in zip(ln, word_widths):
            col = (*accent_rgb, 248) if is_a else (*base_rgb, 238)
            shd.text((x_cur + 2, y_base + 3), tok, font=font, fill=(0, 0, 0, 120))
            sd.text((x_cur, y_base), tok, font=font, fill=col)
            word_boxes.append((int(x_left + x_cur - 6), max(0, y_line - 12), int(x_left + x_cur + tw + 8), min(height, y_line + new_h + 12), l_idx))
            x_cur += tw + space_w

        strip = strip.resize((strip_w, new_h), Image.BICUBIC)
        s_strip = s_strip.resize((strip_w, new_h), Image.BICUBIC)

        if abs(arc_deg) < 0.25 or behind_subject:
            layer.alpha_composite(strip, (max(0, min(width - 1, x_left)), max(0, min(height - 1, y_line))))
            shadow.alpha_composite(s_strip, (max(0, min(width - 1, x_left)), max(0, min(height - 1, y_line))))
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
                dx_pos = max(0, min(width - 1, x_left + sx0))
                dy_pos = max(0, min(height - 1, y_line + dy))
                layer.alpha_composite(strip.crop((sx0, 0, sx1, new_h)), (dx_pos, dy_pos))
                shadow.alpha_composite(s_strip.crop((sx0, 0, sx1, new_h)), (dx_pos, dy_pos))
    return (layer, shadow, word_boxes) if return_boxes else (layer, shadow)


def _choose_layout_and_blend(clause: dict, n_words: int, behind: bool, composite_mode: str = "auto") -> tuple[str, str]:
    """Select aesthetic layout & composite mode matching the user's sample edits."""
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
    elif layout in ("center_impact", "flank_split") or n_words <= 2:
        blend_mode = "difference"
    else:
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
    # Default Dracula soft_light + subtle screen rim
    soft_light = np.where(
        fg_rgb <= 0.5,
        b_f - (1.0 - 2.0 * fg_rgb) * b_f * (1.0 - b_f),
        b_f + (2.0 * fg_rgb - 1.0) * (np.sqrt(np.clip(b_f, 0.0, 1.0)) - b_f),
    )
    screen = 1.0 - (1.0 - b_f) * (1.0 - fg_rgb)
    return (0.58 * soft_light + 0.42 * screen) if is_dark else (0.46 * soft_light + 0.38 * fg_rgb + 0.16 * screen)


def _draw_scene_blended_overlay(base_img, clause: dict, visible: list[tuple[dict, bool]], width: int, height: int,
                                focus_info: dict | None = None, font_path: str | None = None,
                                composite_mode: str = "auto"):
    """Composite-mode editorial typography with word-synced crop reveal & aesthetic layout."""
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
    layout, blend_mode = _choose_layout_and_blend(clause, n_words, behind, composite_mode=composite_mode)

    if layout == "center_impact":
        font_sz = max(78, int(round(height * 0.175)))
        center_y = int(round(height * 0.50))
        arc_deg = 0.0
        flank = False
        case_fn = str.upper
    elif layout == "flank_split":
        font_sz = max(58, int(round(height * 0.118)))
        center_y = int(round(height * max(0.38, min(0.62, cy_frac))))
        arc_deg = 0.0
        flank = True
        case_fn = str.upper
    elif layout == "behind_subject":
        font_sz = max(72, int(round(height * 0.145)))
        center_y = int(round(height * max(0.32, min(0.62, cy_frac - 0.04))))
        arc_deg = 0.0
        flank = False
        case_fn = str.upper
    else:
        font_sz = max(56, int(round(height * 0.112)))
        if cy_frac < 0.50:
            center_y = int(round(height * 0.72))
            arc_deg = -6.0
        else:
            center_y = int(round(height * 0.28))
            arc_deg = 6.0
        flank = False
        case_fn = str.lower

    font = _pick_font("scene_blended", font_sz, font_path=font_path)
    full_pairs = [(case_fn(str(w.get("word") or "").strip()), idx == anchor_idx) for idx, w in enumerate(all_words)] if all_words else [
        (case_fn(str(w.get("word") or "").strip()), is_a) for w, is_a in visible
    ]
    n_reveal = min(len(full_pairs), len(visible))

    base_rgb, accent_rgb, is_dark = _harmonized_scene_tint(
        arr, int(width * 0.18), max(0, center_y - font_sz), int(width * 0.82), min(height, center_y + font_sz)
    )
    if blend_mode in ("difference", "exclusion"):
        # High-chroma complementary tint reads razor-sharp under Difference/Exclusion (like caliman/magnetic!)
        base_rgb = (242, 232, 218) if is_dark else (238, 224, 210)
        accent_rgb = (255, 86, 118) if is_dark else (80, 185, 255)

    txt_img, shd_img, word_boxes = _render_editorial_text_layer(
        full_pairs, font, width, height, base_rgb, accent_rgb,
        center_y=center_y, stretch_y=1.28, arc_deg=arc_deg,
        behind_subject=(layout == "behind_subject"), return_boxes=True, flank_split=flank,
    )

    # Decide contrast-guard fallback on the FULL uncropped clause so blend mode/tint
    # never flips mid-clause as words crop-reveal (zero color flicker!).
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
    if layout == "behind_subject" and fg_mask is not None:
        f_occ = 1.0 - fg_mask[fy0:fy1, fx0:fx1, None]
        f_alpha = f_alpha * f_occ
        fs_alpha = fs_alpha * f_occ
    fb_shaded = fb_f * (1.0 - fs_alpha * (0.42 if is_dark else 0.30)) if blend_mode not in ("difference", "exclusion") else fb_f
    f_fg_rgb = ft_crop[:, :, :3]
    f_blended = _apply_blend_mode(fb_shaded, f_fg_rgb, blend_mode, is_dark=is_dark)
    f_mix_a = f_alpha * (0.94 if blend_mode in ("difference", "exclusion") else (0.86 if is_dark else 0.78))
    f_cand = fb_shaded * (1.0 - f_mix_a) + f_blended * f_mix_a
    use_fallback = False
    f_active = f_alpha[:, :, 0] > 0.25
    min_contrast = 0.16 if blend_mode in ("difference", "exclusion") else 0.14
    if int(f_active.sum()) >= 20:
        bg_luma = 0.299 * fb_shaded[:, :, 0] + 0.587 * fb_shaded[:, :, 1] + 0.114 * fb_shaded[:, :, 2]
        cand_luma = 0.299 * f_cand[:, :, 0] + 0.587 * f_cand[:, :, 1] + 0.114 * f_cand[:, :, 2]
        use_fallback = float(np.abs(cand_luma[f_active] - bg_luma[f_active]).mean()) < min_contrast

    # Zero-jitter word-synced CROP REVEAL: mask pre-rendered full clause strictly to revealed words
    if word_boxes and n_reveal < len(full_pairs):
        from PIL import ImageDraw
        reveal_mask = Image.new("L", (width, height), 0)
        md = ImageDraw.Draw(reveal_mask)
        line_right: dict[int, tuple[int, int, int, int]] = {}
        arc_pad = 24 if abs(arc_deg) >= 0.25 else 4
        for x0, y0, x1, y1, l_idx in word_boxes[:n_reveal]:
            yy0, yy1 = max(0, y0 - arc_pad), min(height, y1 + arc_pad)
            prev = line_right.get(l_idx)
            if prev is None:
                line_right[l_idx] = (0, yy0, x1, yy1)
            else:
                line_right[l_idx] = (0, min(prev[1], yy0), max(prev[2], x1), max(prev[3], yy1))
        for rx0, ry0, rx1, ry1 in line_right.values():
            md.rectangle((rx0, ry0, rx1, ry1), fill=255)
        mask_arr = np.asarray(reveal_mask, dtype=np.uint8)
        txt_img.putalpha(Image.fromarray(np.minimum(full_t_a, mask_arr), mode="L"))
        s_a_u8 = np.minimum(full_s_a, mask_arr)
    else:
        s_a_u8 = full_s_a

    # Fast, low-RAM ROI compositing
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
    if layout == "behind_subject" and fg_mask is not None:
        occ = 1.0 - fg_mask[y0:y1, x0:x1, None]
        alpha *= occ
        s_alpha *= occ

    fg_rgb = t_crop[:, :, :3]
    if use_fallback:
        screen = 1.0 - (1.0 - b_f) * (1.0 - fg_rgb)
        b_dark = b_f * (1.0 - s_alpha * 0.58)
        fb_blend = 0.68 * screen + 0.32 * fg_rgb
        cand = b_dark * (1.0 - alpha * 0.90) + fb_blend * (alpha * 0.90)
    else:
        if blend_mode not in ("difference", "exclusion"):
            b_f *= (1.0 - s_alpha * (0.42 if is_dark else 0.30))
        blended = _apply_blend_mode(b_f, fg_rgb, blend_mode, is_dark=is_dark)
        mix_alpha = alpha * (0.94 if blend_mode in ("difference", "exclusion") else (0.86 if is_dark else 0.78))
        cand = b_f * (1.0 - mix_alpha) + blended * mix_alpha

    out_arr[y0:y1, x0:x1] = np.clip(cand * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out_arr, mode="RGB")


def _draw_clause_overlay(base_img, clause: dict, visible: list[tuple[dict, bool]], style: str, quadrant: str, width: int, height: int):
    from PIL import Image, ImageDraw, ImageFilter

    if not visible:
        return base_img

    eff_style = style
    if eff_style == "auto":
        eff_style = "love_me" if str(clause.get("mode")) == "lyric_hold" else "dracula"

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    sdraw = ImageDraw.Draw(shadow_layer)

    accent_rgba = (255, 59, 78, 255)   # #FF3B4E punchline pop
    white_rgba = (248, 248, 252, 255)
    shadow_rgba = (0, 0, 0, 215)

    if eff_style == "dracula":
        font_sz = max(44, int(round(height * 0.088)))
        font = _pick_font("dracula", font_sz)
        pairs = [(str(w.get("word") or "").strip(), is_a) for w, is_a in visible]
        lines = _balanced_wrap_tokens(pairs, max_chars=22, max_lines=2)
        line_h = int(font_sz * 1.18)
        total_h = line_h * len(lines)
        y_cur = int(height * 0.56 - total_h * 0.5)
        for ln in lines:
            space_w = draw.textlength(" ", font=font)
            tok_ws = [draw.textlength(t, font=font) for t, _ in ln]
            lw = sum(tok_ws) + space_w * max(0, len(ln) - 1)
            x_cur = (width - lw) * 0.5
            for (tok, is_a), tw in zip(ln, tok_ws):
                col = accent_rgba if is_a else white_rgba
                sdraw.text((x_cur + 3, y_cur + 4), tok, font=font, fill=shadow_rgba)
                draw.text((x_cur, y_cur), tok, font=font, fill=col, stroke_width=2, stroke_fill=(12, 12, 18, 220))
                x_cur += tw + space_w
            y_cur += line_h
    else:
        font_sz = max(42, int(round(height * 0.072)))
        font = _pick_font("love_me", font_sz)
        pairs = [(str(w_d.get("word") or "").strip().upper(), is_a) for w_d, is_a in visible]
        lines_lm = _balanced_wrap_tokens(pairs, max_chars=16, max_lines=2)
        line_h = int(font_sz * 1.08)
        total_h = line_h * len(lines_lm)
        pad_x = int(width * 0.065)
        pad_y = int(height * 0.11)
        right = quadrant.endswith("right")
        bottom = quadrant.startswith("bottom")
        y_cur = (height - pad_y - total_h) if bottom else pad_y
        for ln in lines_lm:
            space_w = draw.textlength(" ", font=font)
            tok_ws = [draw.textlength(t, font=font) for t, _ in ln]
            lw = sum(tok_ws) + space_w * max(0, len(ln) - 1)
            x_cur = (width - pad_x - lw) if right else pad_x
            for (tok, is_a), tw in zip(ln, tok_ws):
                col = accent_rgba if is_a else white_rgba
                sdraw.text((x_cur + 3, y_cur + 3), tok, font=font, fill=shadow_rgba)
                draw.text((x_cur, y_cur), tok, font=font, fill=col, stroke_width=2, stroke_fill=(8, 8, 12, 230))
                x_cur += tw + space_w
            y_cur += line_h

    shadow_blur = shadow_layer.filter(ImageFilter.GaussianBlur(radius=6))
    comp = Image.alpha_composite(base_img.convert("RGBA"), shadow_blur)
    comp = Image.alpha_composite(comp, overlay)
    return comp.convert("RGB")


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
    clauses = select_clauses_for_density(sentence_graph, lyric_density=density_key, drops=drops, climax=climax)
    filtered_graph = dict(sentence_graph, clauses=clauses)
    use_blended = (density_key in ("scene_blended", "occasionally")) or (
        density_key == "drop_only" and lyric_style in ("auto", "dracula")
    )
    locked_quads = _compute_clause_quadrants_inproc(ffmpeg_exe, src_video, clauses, fps=fps) if not use_blended else {}

    dec_cmd = [
        str(ffmpeg_exe), "-nostdin", "-v", "error",
        "-i", str(src_video), "-an",
        "-vf", f"scale={width}:{height}:in_range=tv:out_range=full:in_color_matrix=bt709:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=rgb24",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    is_inter = dst_video.suffix.lower() == paths.INTERMEDIATE_EXT
    enc_cmd = [
        str(ffmpeg_exe), "-nostdin", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-", "-an",
        "-vf", "scale=in_range=full:out_range=tv:in_color_matrix=bt709:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p",
        "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-tune", "animation",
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
                    if use_blended:
                        cid = str(cl.get("id"))
                        # Refresh subject focus every 4 frames (smooth & fast on CPU)
                        if cid not in focus_cache or (f_idx % 4 == 0):
                            focus_cache[cid] = _estimate_subject_focus(arr)
                        out_img = _draw_scene_blended_overlay(
                            img, cl, vis, width, height, focus_info=focus_cache[cid],
                            font_path=font_path, composite_mode=composite_mode,
                        )
                    else:
                        quad = locked_quads.get(str(cl.get("id")), "bottom_left")
                        out_img = _draw_clause_overlay(img, cl, vis, lyric_style, quad, width, height)
                    enc.stdin.write(out_img.tobytes())
                    f_idx += 1
                    continue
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
    fps: int = 24,
    width: int = 1920,
    height: int = 1080,
) -> bool:
    """Apply Pillow kinetic typography to ``src_video`` -> ``dst_video``.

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
    if not select_clauses_for_density(sentence_graph, lyric_density=density_key, drops=drops, climax=climax):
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
        fps=int(cfg.get("fps", 24)), width=int(cfg.get("width", 1920)), height=int(cfg.get("height", 1080)),
    )


if __name__ == "__main__":
    _main()
