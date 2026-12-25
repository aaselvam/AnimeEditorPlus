"""Inspiration reference profile calibration and style_distance metric.

Pure Python standard library only (importable under ``python -B -S``).
Analyzes the videos in ``inspiration/`` once (cached to
``library/reference_profile.json``) to calibrate director pacing/cadence
defaults and quantify how close a rendered edit sits to the inspiration bar.
"""
from __future__ import annotations

import json
import math
import statistics
import subprocess
from pathlib import Path

from . import media, paths, qa_p0

PROFILE_SCHEMA = 1
DEFAULT_PROFILE_PATH = paths.LIBRARY / "reference_profile.json"
DEFAULT_INSPIRATION_DIR = Path(__file__).resolve().parents[2] / "inspiration"

# Built-in fallback calibrated to the locked implementation_plan.md §3 table.
BUILTIN_TARGETS: dict[str, dict] = {
    "action_amv": {
        "y_mean": {"target": 72.0, "iqr": 20.0, "min": 52.0, "max": 98.0},
        "p2_luma": {"target": 20.0, "iqr": 6.0, "min": 16.0, "max": 36.0},
        "pct_y_le_16": {"target": 0.6, "iqr": 0.8, "min": 0.0, "max": 2.0},
        "satavg": {"target": 12.0, "iqr": 5.5, "min": 7.0, "max": 22.0},
        "median_shot_s": {"target": 1.15, "iqr": 0.45, "min": 0.55, "max": 2.20},
    },
    "lyric_amv": {
        "y_mean": {"target": 98.0, "iqr": 24.0, "min": 75.0, "max": 125.0},
        "p2_luma": {"target": 22.0, "iqr": 8.0, "min": 16.0, "max": 42.0},
        "pct_y_le_16": {"target": 0.4, "iqr": 0.6, "min": 0.0, "max": 2.0},
        "satavg": {"target": 16.5, "iqr": 6.0, "min": 9.0, "max": 26.0},
        "median_shot_s": {"target": 1.65, "iqr": 0.65, "min": 0.80, "max": 3.00},
    },
}


def _detect_cut_cadence(ffmpeg_exe, video_path, sample_fps=12, diff_threshold=22.0, max_seconds=90):
    """Estimate cuts_per_10s and median_shot_s from frame-to-frame Y MAD spikes."""
    w, h = 128, 72
    y_sz = w * h
    frame_sz = y_sz * 3 // 2
    max_frames = int(max_seconds * sample_fps)
    argv = [
        str(ffmpeg_exe), "-nostdin", "-v", "error",
        "-i", str(video_path), "-an",
        "-vf", f"fps={sample_fps},scale={w}:{h}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
    ]
    prev = None
    diffs = []
    try:
        for idx, buf in enumerate(media.ffmpeg_stream_frames(argv, frame_sz, timeout=90, max_frames=max_frames)):
            cur = buf[:y_sz:4]
            if prev is not None:
                mad = sum(abs(a - b) for a, b in zip(cur, prev)) / len(cur)
                diffs.append((idx / float(sample_fps), mad))
            prev = cur
    except (OSError, subprocess.SubprocessError, ValueError):
        return {"cuts_per_10s": None, "median_shot_s": None, "cuts": 0, "duration_s": 0.0}

    dur = (len(diffs) + 1) / float(sample_fps) if diffs else 0.0
    if dur <= 0.5:
        return {"cuts_per_10s": None, "median_shot_s": None, "cuts": 0, "duration_s": round(dur, 2)}

    cuts = []
    for i in range(1, len(diffs) - 1):
        t, d = diffs[i]
        if d >= diff_threshold and d >= diffs[i - 1][1] and d >= diffs[i + 1][1]:
            if not cuts or (t - cuts[-1]) >= 0.25:
                cuts.append(t)

    shot_durs = []
    prev_t = 0.0
    for ct in cuts:
        shot_durs.append(ct - prev_t)
        prev_t = ct
    if dur - prev_t >= 0.25:
        shot_durs.append(dur - prev_t)
    med_shot = round(statistics.median(shot_durs), 3) if shot_durs else round(dur, 3)
    cuts_per_10s = round(len(cuts) * 10.0 / max(1.0, dur), 2)
    return {
        "cuts_per_10s": cuts_per_10s,
        "median_shot_s": med_shot,
        "cuts": len(cuts),
        "duration_s": round(dur, 2),
    }


def _stat_band(vals, default_target, default_iqr, lo_clamp=None, hi_clamp=None):
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"target": default_target, "iqr": default_iqr, "min": lo_clamp, "max": hi_clamp}
    ordered = sorted(clean)
    med = statistics.median(ordered)
    q1 = ordered[max(0, int((len(ordered) - 1) * 0.25))]
    q3 = ordered[min(len(ordered) - 1, int((len(ordered) - 1) * 0.75))]
    iqr = max(default_iqr * 0.35, q3 - q1)
    band = {
        "target": round(med, 2),
        "iqr": round(iqr, 2),
        "min": round(lo_clamp if lo_clamp is not None else ordered[0], 2),
        "max": round(hi_clamp if hi_clamp is not None else ordered[-1], 2),
    }
    return band


def build_reference_profile(inspiration_dir: Path | str | None = None, out_path: Path | str | None = None) -> dict:
    """Scan ``inspiration/`` videos and write ``reference_profile.json``."""
    ffmpeg_exe = media.ffmpeg()
    if not ffmpeg_exe:
        raise ValueError("FFmpeg is required to build reference_profile.json.")
    insp_dir = Path(inspiration_dir) if inspiration_dir else DEFAULT_INSPIRATION_DIR
    videos = sorted(p for p in insp_dir.rglob("*") if p.is_file() and p.suffix.lower() in media.VIDEO)
    refs = []
    for vp in videos:
        luma = qa_p0._probe_luma_metrics(ffmpeg_exe, vp, sample_fps=2, max_frames=180)
        sat = qa_p0._probe_satavg(ffmpeg_exe, vp, sample_fps=2)
        cad = _detect_cut_cadence(ffmpeg_exe, vp, sample_fps=12, max_seconds=60)
        if not luma:
            continue
        dark_frac = round(sum(1 for m in luma["per_frame_mean"] if m < 60.0) / max(1, len(luma["per_frame_mean"])), 3)
        rel_name = str(vp.relative_to(insp_dir)).replace("\\", "/")
        is_text = "text" in rel_name.lower() or "love me" in rel_name.lower() or "dracula" in rel_name.lower()
        refs.append({
            "file": rel_name,
            "kind": "lyric_amv" if is_text else ("dry_flow" if "sorted_flow" in rel_name.lower() else "action_amv"),
            "y_mean": luma["y_mean"],
            "p2_luma": luma["p2_luma"],
            "pct_y_le_16": luma["pct_y_le_16"],
            "pct_highlight_clip": luma["pct_highlight_clip"],
            "dark_frac": dark_frac,
            "satavg": sat,
            "cuts_per_10s": cad["cuts_per_10s"],
            "median_shot_s": cad["median_shot_s"],
            "cuts_sampled": cad["cuts"],
        })

    def _agg(subset):
        if not subset:
            return dict(BUILTIN_TARGETS["action_amv"])
        # Note: several inspiration MP4s bake 2.35:1 black letterbox bars into the frame,
        # which inflates raw Y<=16%; cap the target band at our P0 active-picture ceiling.
        raw_crushed = _stat_band([r["pct_y_le_16"] for r in subset], 0.6, 0.8, 0.0, 2.0)
        crushed_band = {
            "target": round(min(1.5, float(raw_crushed["target"])), 2),
            "iqr": round(min(1.0, max(0.4, float(raw_crushed["iqr"]))), 2),
            "min": 0.0,
            "max": 2.0,
            "raw_with_bars_target": raw_crushed["target"],
        }
        return {
            "y_mean": _stat_band([r["y_mean"] for r in subset], 72.0, 20.0, 48.0, 130.0),
            "p2_luma": _stat_band([r["p2_luma"] for r in subset], 20.0, 6.0, 16.0, 45.0),
            "pct_y_le_16": crushed_band,
            "satavg": _stat_band([r["satavg"] for r in subset], 12.0, 5.5, 6.0, 26.0),
            "median_shot_s": _stat_band([r["median_shot_s"] for r in subset], 1.15, 0.45, 0.55, 2.80),
        }

    action_refs = [r for r in refs if r["kind"] == "action_amv"]
    lyric_refs = [r for r in refs if r["kind"] == "lyric_amv"]
    profile = {
        "schema": PROFILE_SCHEMA,
        "source_dir": str(insp_dir),
        "reference_count": len(refs),
        "references": refs,
        "targets": {
            "action_amv": _agg(action_refs or refs),
            "lyric_amv": _agg(lyric_refs or refs),
            "all": _agg(refs),
        },
    }
    dest = Path(out_path) if out_path else DEFAULT_PROFILE_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile


def load_reference_profile(path: Path | str | None = None) -> dict:
    p = Path(path) if path else DEFAULT_PROFILE_PATH
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "targets" in data:
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {"schema": 0, "references": [], "targets": dict(BUILTIN_TARGETS)}


def compute_style_distance(metrics: dict, profile: dict | None = None, preset: str = "action_amv") -> dict:
    """Compute normalized dimensionless distance from the inspiration IQR bands.

    0.0 = exact median target; <= 1.0 = broadly inside inspiration band; > 2.0 = off-style.
    """
    prof = profile if isinstance(profile, dict) else load_reference_profile()
    targets = (prof.get("targets") or {}).get(preset) or BUILTIN_TARGETS["action_amv"]
    weights = {
        "y_mean": 1.0,
        "p2_luma": 1.2,
        "pct_y_le_16": 1.4,
        "satavg": 0.9,
        "median_shot_s": 0.8,
    }
    breakdown = {}
    num = 0.0
    den = 0.0
    for key, w in weights.items():
        if key not in metrics or metrics[key] is None or key not in targets:
            continue
        band = targets[key]
        val = float(metrics[key])
        tgt = float(band["target"])
        scale = max(1e-3, float(band.get("iqr") or 1.0))
        d = abs(val - tgt) / scale
        # Extra gentle penalty for crushed shadow floor (<16 TV) or runaway Y<=16
        if key == "p2_luma" and val < 16.0:
            d += (16.0 - val) * 0.35
        if key == "pct_y_le_16" and val > 2.0:
            d += (val - 2.0) * 0.40
        breakdown[key] = {
            "value": round(val, 3),
            "target": round(tgt, 3),
            "iqr": round(scale, 3),
            "z": round(d, 3),
        }
        num += w * (d * d)
        den += w
    overall = round(math.sqrt(num / den), 3) if den > 0.0 else None
    return {
        "preset": preset,
        "distance": overall,
        "in_band": (overall is not None and overall <= 1.25),
        "breakdown": breakdown,
    }


def recommended_director_defaults(profile: dict | None = None, preset: str = "action_amv") -> dict:
    """Return calibrated director pacing defaults from ``reference_profile.json``."""
    prof = profile if isinstance(profile, dict) else load_reference_profile()
    targets = (prof.get("targets") or {}).get(preset) or BUILTIN_TARGETS["action_amv"]
    med_shot = float((targets.get("median_shot_s") or {}).get("target") or 1.15)
    return {
        "target_shot_s": round(max(0.75, min(2.2, med_shot)), 2),
        "min_shot_s": round(max(0.55, med_shot * 0.60), 2),
        "max_shot_s": round(min(2.60, med_shot * 1.75), 2),
        "default_look": "cinema_halation" if preset == "action_amv" else "dream_romance",
    }


if __name__ == "__main__":
    prof = build_reference_profile()
    print(f"Built reference_profile.json ({prof['reference_count']} references)")
    for r in prof["references"]:
        print(
            f"  {r['file'][:38]:<38} {r['kind']:<10} Y={r['y_mean']:5.1f} "
            f"p2={r['p2_luma']:4.1f} <=16={r['pct_y_le_16']:4.2f}% "
            f"sat={str(r['satavg']):>5} shot={str(r['median_shot_s']):>5}s"
        )
    print("Targets (action_amv):", json.dumps(prof["targets"]["action_amv"]))
