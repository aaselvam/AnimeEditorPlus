"""Look through each clip and cache a timed story of what happens on screen."""
import json
import math
import re
import subprocess
from pathlib import Path

from .library import DEFAULT, load, lookup, save
from .media import ffmpeg_run

STORY = 2

VALID_ROLES = {"establishing", "setup", "build", "climax", "payoff", "breather"}
_TAG_CLEAN = re.compile(r"[^a-z0-9]+")


def _clamp(value, low, high):
    return max(low, min(high, value))


def _norm_tag(tag):
    text = _TAG_CLEAN.sub("_", str(tag or "").strip().lower()).strip("_")
    return text[:40]


def _norm_tags(raw_tags):
    if isinstance(raw_tags, str):
        items = re.split(r"[,;/]+", raw_tags)
    elif isinstance(raw_tags, (list, tuple, set)):
        items = raw_tags
    else:
        items = []
    seen = set()
    out = []
    for item in items:
        clean = _norm_tag(item)
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def _norm_role(role, default="build"):
    text = _norm_tag(role)
    return text if text in VALID_ROLES else default


def _norm_mood(mood, default="neutral"):
    text = _norm_tag(mood)
    return text or default


def _grid_dims(count):
    if count <= 0:
        return (1, 1)
    if count <= 4:
        return (1, count)
    cols = 4
    rows = int(math.ceil(count / cols))
    return (rows, cols)


def _tile_label(pos_in_chunk, cols):
    row = pos_in_chunk // cols + 1
    col = pos_in_chunk % cols + 1
    return f"R{row}C{col}"


def _handles_helpers():
    """Lazy import of handles helpers so watch.py works independently of sibling edits."""
    try:
        from . import handles as _handles
    except Exception:
        return None, None, None, None
    return (
        getattr(_handles, "visual_shot_cuts", None),
        getattr(_handles, "expressive_salience", None),
        getattr(_handles, "frame_salience", None),
        getattr(_handles, "shot_cuts", None),
    )


def _fallback_cuts(samples, seconds):
    cuts = [0.0]
    if len(samples) < 2:
        return [0.0, round(float(seconds), 2)]
    for prev, item in zip(samples, samples[1:]):
        prev_look = prev.get("look") or {}
        cur_look = item.get("look") or {}
        move = item.get("move") or {}
        mag = float(move.get("mag") or 0)
        y_jump = abs(float(cur_look.get("y") or 0) - float(prev_look.get("y") or 0))
        c_jump = abs(float(cur_look.get("contrast") or 0) - float(prev_look.get("contrast") or 0))
        rgb_jump = (
            abs(float(cur_look.get("r") or 0) - float(prev_look.get("r") or 0))
            + abs(float(cur_look.get("g") or 0) - float(prev_look.get("g") or 0))
            + abs(float(cur_look.get("b") or 0) - float(prev_look.get("b") or 0))
        )
        t = float(item.get("t") or 0)
        if t - cuts[-1] >= 0.45 and (mag >= 18 or y_jump >= 24 or c_jump >= 18 or rgb_jump >= 48):
            cuts.append(round(t, 2))
    end = round(float(seconds), 2)
    if end > cuts[-1]:
        cuts.append(end)
    elif len(cuts) == 1:
        cuts.append(round(max(end, 0.2), 2))
    return cuts


def _fallback_expressive(samples):
    out = []
    for item in samples:
        look = item.get("look") or {}
        move = item.get("move") or {}
        blob = float(look.get("blob") or 0)
        fg_fill = float(look.get("fg_fill") or 0)
        contrast = float(look.get("contrast") or 0)
        mag = float(move.get("mag") or 0)
        hold = bool(item.get("hold"))
        if contrast < 10:
            score = 0.05
        else:
            subject = _clamp(max(blob * 1.8, fg_fill * 2.2), 0.0, 1.0)
            detail = _clamp((contrast - 10.0) / 40.0, 0.0, 1.0)
            motion = _clamp(1.0 - abs(mag - 10.0) / 28.0, 0.0, 1.0) if mag > 0 else 0.35
            score = 0.45 * subject + 0.35 * detail + 0.20 * motion
            if hold:
                score *= 0.8
        out.append({"t": float(item.get("t") or 0), "score": round(_clamp(score, 0.0, 1.0), 4)})
    return out


def _score_list(raw_scores, n):
    """Extract float scores [0..1] from either dicts or floats."""
    vals = []
    for i in range(n):
        if i >= len(raw_scores or []):
            vals.append(0.0)
            continue
        item = raw_scores[i]
        if isinstance(item, dict):
            vals.append(float(item.get("score", item.get("expressive", item.get("kinetic", 0.0))) or 0.0))
        else:
            try:
                vals.append(float(item or 0.0))
            except (TypeError, ValueError):
                vals.append(0.0)
    return vals


def _kinetic_list(raw_scores, samples):
    vals = []
    for i, item in enumerate(samples):
        if i < len(raw_scores or []):
            entry = raw_scores[i]
            if isinstance(entry, dict):
                vals.append(float(entry.get("kinetic", entry.get("score", 0.0)) or 0.0))
                continue
        mag = float((item.get("move") or {}).get("mag") or 0)
        vals.append(_clamp(mag / 40.0, 0.0, 1.0))
    return vals


def times_for(seconds):
    if seconds <= 1.2:
        count = 3
    elif seconds <= 4:
        count = 5
    elif seconds <= 10:
        count = 6
    else:
        count = 8
    return [round(min(seconds - 0.05, max(0.04, seconds * (i + 0.5) / count)), 2) for i in range(count)]


def handle_times(card, seconds):
    """Prefer cut-handle frames so vision sees the moments we may actually join on."""
    handles = (card or {}).get("handles") or []
    times = []
    for item in handles:
        if item.get("role") not in {"enter", "peak", "impact", "exit"}:
            continue
        when = round(min(seconds - 0.05, max(0.04, float(item.get("t", 0)))), 2)
        if not times or when > times[-1] + 0.12:
            times.append(when)
    if len(times) >= 2:
        if len(times) > 8:
            step = (len(times) - 1) / 7
            times = [times[round(i * step)] for i in range(8)]
        return times
    return times_for(seconds)


def _format_frame_descriptors(raw_entries):
    """Assign 1-based idx and per-16-frame-chunk grid tile labels."""
    out = []
    total = len(raw_entries)
    for pos, entry in enumerate(raw_entries):
        chunk_start = (pos // 16) * 16
        chunk_len = min(16, total - chunk_start)
        _rows, cols = _grid_dims(chunk_len)
        out.append({
            "idx": pos + 1,
            "tile": _tile_label(pos - chunk_start, cols),
            "t": round(float(entry["t"]), 2),
            "shot_start": round(float(entry["shot_start"]), 2),
            "shot_end": round(float(entry["shot_end"]), 2),
        })
    return out


def moment_stamps(track, max_frames=32):
    """Select shot-representative timestamps across both action and calm/expressive scenes.

    Caps at <= 16 frames (1 4x4 sheet) for clips <= 35s and <= 32 frames (2 sheets) for > 35s.
    Returns descriptors with 1-based idx, per-sheet tile label ('R1C1'..), t, shot_start, shot_end.
    """
    seconds = float((track or {}).get("seconds") or 0.0)
    if seconds <= 0:
        return []
    cap = min(int(max_frames), 16 if seconds <= 35.0 else 32)
    cap = max(1, cap)
    samples = (track or {}).get("samples") or []
    safe_hi = max(0.04, seconds - 0.05)

    if not samples:
        count = min(cap, 4 if seconds <= 3 else 8 if seconds <= 12 else 12 if seconds <= 25 else cap)
        raw = []
        for i in range(count):
            s = seconds * i / count
            e = seconds * (i + 1) / count
            t = _clamp(seconds * (i + 0.5) / count, 0.04, safe_hi)
            raw.append({"t": t, "shot_start": s, "shot_end": e, "score": 0.5})
        return _format_frame_descriptors(raw)

    vcuts_fn, expr_fn, sal_fn, scuts_fn = _handles_helpers()
    if vcuts_fn:
        cuts = vcuts_fn(samples, seconds)
    elif scuts_fn:
        cuts = scuts_fn(samples, seconds)
    else:
        cuts = _fallback_cuts(samples, seconds)

    cuts = sorted(set([0.0] + [round(_clamp(float(c), 0.0, seconds), 2) for c in cuts] + [round(seconds, 2)]))
    if len(cuts) < 2:
        cuts = [0.0, round(seconds, 2)]

    expr_raw = expr_fn(samples) if expr_fn else _fallback_expressive(samples)
    expr_scores = _score_list(expr_raw, len(samples))
    sal_raw = sal_fn(samples) if sal_fn else []
    kin_scores = _kinetic_list(sal_raw, samples)

    def _is_dead(idx):
        item = samples[idx]
        contrast = float((item.get("look") or {}).get("contrast") or 0)
        return contrast < 8.0 and float((item.get("move") or {}).get("mag") or 0) < 1.0

    def _best_in(indices, allow_dead=False):
        pool = [i for i in indices if allow_dead or not _is_dead(i)]
        if not pool:
            return None
        return max(pool, key=lambda i: (
            max(kin_scores[i], expr_scores[i]),
            expr_scores[i] - (0.08 if samples[i].get("hold") else 0.0),
        ))

    candidates = []
    for shot_start, shot_end in zip(cuts, cuts[1:]):
        if shot_end - shot_start < 0.08:
            continue
        idxs = [i for i, item in enumerate(samples) if shot_start <= float(item.get("t") or 0) < shot_end]
        if not idxs:
            # Sample right near shot midpoint when no sample falls strictly inside.
            mid = _clamp((shot_start + shot_end) * 0.5, 0.04, safe_hi)
            candidates.append({"t": mid, "shot_start": shot_start, "shot_end": shot_end, "score": 0.25, "shot": True})
            continue
        best = _best_in(idxs, allow_dead=False)
        if best is None:
            continue
        best_t = _clamp(float(samples[best].get("t") or shot_start), 0.04, safe_hi)
        best_score = max(kin_scores[best], expr_scores[best])
        candidates.append({"t": best_t, "shot_start": shot_start, "shot_end": shot_end, "score": best_score, "shot": True})

        # For continuous shots > 5.0s, add interior beat frames every ~3.0s so mid-shot shifts show up.
        span = shot_end - shot_start
        if span > 5.0:
            n_beats = max(2, int(round(span / 3.0)))
            step = span / n_beats
            for b in range(n_beats):
                ws = shot_start + b * step
                we = shot_start + (b + 1) * step
                sub_idxs = [i for i in idxs if ws <= float(samples[i].get("t") or 0) < we]
                sub_best = _best_in(sub_idxs, allow_dead=False)
                if sub_best is None:
                    continue
                sub_t = _clamp(float(samples[sub_best].get("t") or ws), 0.04, safe_hi)
                if abs(sub_t - best_t) < 0.9:
                    continue
                candidates.append({
                    "t": sub_t,
                    "shot_start": shot_start,
                    "shot_end": shot_end,
                    "score": max(kin_scores[sub_best], expr_scores[sub_best]) * 0.95,
                    "shot": False,
                })

    if not candidates:
        best = _best_in(list(range(len(samples))), allow_dead=True)
        mid = _clamp(float(samples[best].get("t") or seconds * 0.5), 0.04, safe_hi) if best is not None else seconds * 0.5
        candidates = [{"t": mid, "shot_start": 0.0, "shot_end": seconds, "score": 0.2, "shot": True}]

    # Deduplicate near-identical timestamps while keeping the higher-scoring entry.
    candidates.sort(key=lambda item: item["t"])
    deduped = []
    for item in candidates:
        if deduped and item["t"] - deduped[-1]["t"] < 0.20:
            if item["score"] > deduped[-1]["score"]:
                deduped[-1] = item
        else:
            deduped.append(item)

    if len(deduped) > cap:
        # Preserve timeline coverage: divide into cap buckets and keep the best frame per bucket.
        chosen = []
        bucket_size = len(deduped) / cap
        for i in range(cap):
            lo = int(round(i * bucket_size))
            hi = int(round((i + 1) * bucket_size))
            hi = max(lo + 1, min(len(deduped), hi))
            bucket = deduped[lo:hi]
            best = max(bucket, key=lambda x: (x["score"], 1 if x.get("shot") else 0))
            chosen.append(best)
        deduped = chosen

    return _format_frame_descriptors(deduped)


def _infer_local_mood_tags(window, mag, contrast, blob, fg_fill):
    tags = []
    if blob >= 0.28 or fg_fill >= 0.30:
        tags.append("close_up")
    if mag >= 18:
        tags.append("fast_action")
    elif mag < 4:
        tags.append("still")
    if contrast >= 42:
        tags.append("high_contrast")
    if mag >= 20 and contrast >= 36:
        mood = "dramatic"
    elif mag >= 14:
        mood = "energetic"
    elif blob >= 0.28 or fg_fill >= 0.30:
        mood = "intimate"
    else:
        mood = "calm"
    if not tags:
        tags.append("portrait" if mood == "intimate" else "scene")
    return mood, tags


def local_moments(track):
    samples = track.get("samples") or []
    seconds = float(track.get("seconds") or 0.0)
    if not samples:
        return [{
            "id": "m1",
            "t": 0.0,
            "end": round(seconds, 2),
            "action": "single shot",
            "mood": "calm",
            "tags": ["scene"],
            "role": "setup",
            "importance": 0.3,
            "intensity": 0.3,
        }]
    vcuts_fn, expr_fn, _sal_fn, _scuts_fn = _handles_helpers()
    cuts = vcuts_fn(samples, seconds) if vcuts_fn else _fallback_cuts(samples, seconds)
    cuts = sorted(set([0.0] + [round(_clamp(float(c), 0.0, seconds), 2) for c in cuts] + [round(seconds, 2)]))
    if len(cuts) < 2:
        cuts = [0.0, round(seconds, 2)]

    expr_raw = expr_fn(samples) if expr_fn else _fallback_expressive(samples)
    expr_scores = _score_list(expr_raw, len(samples))
    moments = []
    for idx, (start, end) in enumerate(zip(cuts, cuts[1:]), 1):
        win_pairs = [(i, item) for i, item in enumerate(samples) if start <= float(item.get("t") or 0) < end]
        if not win_pairs:
            win_pairs = list(enumerate(samples))
        window = [item for _, item in win_pairs]
        mag = sum(float((item.get("move") or {}).get("mag") or 0) for item in window) / len(window)
        dx = sum(float((item.get("move") or {}).get("dx") or 0) for item in window)
        dy = sum(float((item.get("move") or {}).get("dy") or 0) for item in window)
        contrast = sum(float((item.get("look") or {}).get("contrast") or 0) for item in window) / len(window)
        blob = max(float((item.get("look") or {}).get("blob") or 0) for item in window)
        fg_fill = max(float((item.get("look") or {}).get("fg_fill") or 0) for item in window)
        expr_peak = max((expr_scores[i] for i, _ in win_pairs), default=0.3)

        if abs(dx) < 2 and abs(dy) < 2:
            way = "holding"
        elif abs(dx) >= abs(dy):
            way = "moving right" if dx > 0 else "moving left"
        else:
            way = "moving up" if dy < 0 else "moving down"

        role = "payoff" if mag >= 16 else "build" if mag >= 8 else "setup"
        mood, tags = _infer_local_mood_tags(window, mag, contrast, blob, fg_fill)
        intensity = round(_clamp(mag / 24.0, 0.0, 1.0), 2)
        importance = round(_clamp(max(expr_peak, intensity * 0.8), 0.0, 1.0), 2)
        moments.append({
            "id": f"m{idx}",
            "t": round(start, 2),
            "end": round(max(end, start + 0.2), 2),
            "action": f"{role}, {way}",
            "mood": mood,
            "tags": tags,
            "role": role,
            "importance": importance,
            "intensity": intensity,
        })
        if len(moments) >= 12:
            moments[-1]["end"] = round(seconds, 2)
            break
    return moments


def _normalize_moment(moment, idx, seconds, frame_map=None, id_prefix="m"):
    sec = max(0.0, float(seconds or 0.0))
    t = float(moment.get("t", 0.0) or 0.0)
    end = float(moment.get("end", t + 0.4) or (t + 0.4))

    if frame_map:
        from_idx = moment.get("from_idx")
        to_idx = moment.get("to_idx")
        try:
            fi = int(from_idx) if from_idx is not None else None
        except (TypeError, ValueError):
            fi = None
        try:
            ti = int(to_idx) if to_idx is not None else None
        except (TypeError, ValueError):
            ti = None
        if fi is not None and fi in frame_map:
            t = float(frame_map[fi]["shot_start"])
        if ti is not None and ti in frame_map:
            end = float(frame_map[ti]["shot_end"])
        elif fi is not None and fi in frame_map and end <= t:
            end = float(frame_map[fi]["shot_end"])

    if sec > 0:
        t = _clamp(t, 0.0, sec)
        end = _clamp(end, 0.0, sec)
        if end < t + 0.1:
            end = min(sec, t + 0.4)
        if end <= t and sec >= 0.1:
            t = max(0.0, sec - 0.2)
            end = sec
    else:
        t = max(0.0, t)
        end = max(t + 0.1, end)

    intensity = round(_clamp(float(moment.get("intensity", 0.5) if moment.get("intensity") is not None else 0.5), 0.0, 1.0), 2)
    imp_raw = moment.get("importance")
    importance = round(_clamp(float(imp_raw if imp_raw is not None else max(0.35, intensity)), 0.0, 1.0), 2)
    raw_id = str(moment.get("id") or "").strip()
    if raw_id and id_prefix == "keep":
        mid = raw_id
    else:
        mid = f"{id_prefix}{idx}"
    return {
        "id": mid,
        "t": round(t, 2),
        "end": round(end, 2),
        "action": str(moment.get("action", "") or "")[:200],
        "mood": _norm_mood(moment.get("mood"), "neutral"),
        "tags": _norm_tags(moment.get("tags")),
        "role": _norm_role(moment.get("role"), "build"),
        "importance": importance,
        "intensity": intensity,
    }


def _normalize_legacy_story(data):
    moments = []
    for i, item in enumerate(data.get("moments") or [], 1):
        if not isinstance(item, dict):
            continue
        try:
            t = float(item.get("t", 0.0) or 0.0)
            end = float(item.get("end", t + 0.4) or (t + 0.4))
            intensity = round(_clamp(float(item.get("intensity", 0.5) or 0.5), 0.0, 1.0), 2)
        except (TypeError, ValueError):
            continue
        imp_raw = item.get("importance")
        importance = round(_clamp(float(imp_raw if imp_raw is not None else max(0.35, intensity)), 0.0, 1.0), 2)
        moments.append({
            "id": str(item.get("id") or f"m{i}"),
            "t": round(t, 2),
            "end": round(max(end, t + 0.1), 2),
            "action": str(item.get("action", "") or "")[:200],
            "mood": _norm_mood(item.get("mood"), "neutral"),
            "tags": _norm_tags(item.get("tags")),
            "role": _norm_role(item.get("role"), "build"),
            "importance": importance,
            "intensity": intensity,
        })
    if not moments:
        return None
    out = dict(data)
    out["moments"] = moments
    return out


def grab_jpeg(tool, source, when, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_run(
        [str(tool), "-nostdin", "-y", "-v", "error", "-ss", f"{max(0, when):.3f}",
         "-i", str(source), "-frames:v", "1", "-vf", "scale=320:180:force_original_aspect_ratio=decrease,"
         "pad=320:180:(ow-iw)/2:(oh-ih)/2", "-q:v", "4", str(dest)],
        check=True, timeout=30)
    return dest


def tile(tool, frames, dest):
    """Tile up to 16 frames in a clean grid (<=4 cols, up to 4 rows) with 2px white borders."""
    dest = Path(dest)
    frames = list(frames or [])
    if not frames:
        raise ValueError("Cannot build a contact sheet with zero frames.")
    if len(frames) == 1:
        dest.write_bytes(Path(frames[0]).read_bytes())
        return dest
    n = len(frames)
    rows, cols = _grid_dims(n)
    args = [str(tool), "-nostdin", "-y", "-v", "error"]
    for frame in frames:
        args += ["-i", str(frame)]

    parts = [
        f"[{i}]scale=320:180:force_original_aspect_ratio=decrease,"
        f"pad=320:180:(ow-iw)/2:(oh-ih)/2,pad=324:184:2:2:color=white[t{i}]"
        for i in range(n)
    ]
    if rows == 1:
        parts.append("".join(f"[t{i}]" for i in range(n)) + f"hstack={n}")
    else:
        row_labels = []
        for r in range(rows):
            start = r * cols
            end = min(n, start + cols)
            count = end - start
            label = f"[r{r}]"
            if count == 1:
                parts.append(f"[t{start}]pad={324 * cols}:184:0:0:color=black{label}")
            else:
                chain = "".join(f"[t{i}]" for i in range(start, end)) + f"hstack={count}"
                if count < cols:
                    chain += f",pad={324 * cols}:184:0:0:color=black"
                parts.append(chain + label)
            row_labels.append(label)
        parts.append("".join(row_labels) + f"vstack={rows}")

    args += ["-filter_complex", ";".join(parts), "-q:v", "4", str(dest)]
    ffmpeg_run(args, check=True, timeout=30)
    return dest


def cache_path(clip_path):
    entry = lookup(clip_path)
    if not entry:
        return None
    return Path(DEFAULT) / entry["id"] / "story.json"


def load_story(clip_path, allow_legacy=False):
    path = cache_path(clip_path)
    if not path or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    schema = data.get("schema")
    if schema != STORY and not (allow_legacy and schema == 1):
        return None
    if not data.get("moments"):
        return None
    source = Path(clip_path)
    if source.is_file() and data.get("size") not in (None, source.stat().st_size):
        return None
    return _normalize_legacy_story(data)


def save_story(clip_path, story):
    path = cache_path(clip_path)
    if not path:
        return story
    source = Path(clip_path)
    stamp = source.stat()
    payload = {"schema": STORY, "size": stamp.st_size, "mtime": round(stamp.st_mtime, 3), **story}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    entry = lookup(clip_path)
    if entry and story.get("about"):
        entry["about"] = story["about"]
        entry["moments"] = story.get("moments", [])
        if story.get("about") and story["about"] not in entry.get("description", ""):
            entry["description"] = (story["about"] + " " + entry.get("description", "")).strip()
        try:
            catalog = load(DEFAULT)
            catalog.setdefault("clips", {})[entry["id"]] = {**catalog["clips"].get(entry["id"], {}), **{
                "about": entry.get("about", ""), "moments": entry.get("moments", []),
                "description": entry.get("description", ""),
            }}
            save(DEFAULT, catalog)
        except (OSError, json.JSONDecodeError, KeyError):
            pass
    return payload


def sheet_for(tool, clip, dest, stamps=None):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if stamps is None:
        stamps = times_for(clip.frames / clip.fps)
    else:
        stamps = list(stamps)
    times = [float(item["t"]) if isinstance(item, dict) else float(item) for item in stamps]
    frames = []
    for i, when in enumerate(times):
        frames.append(grab_jpeg(tool, clip.path, when, dest / f"f{i:02d}.jpg"))
    sheet = tile(tool, frames, dest / "sheet.jpg")
    for frame in frames:
        Path(frame).unlink(missing_ok=True)
    return sheet, stamps


def parse_watch(text):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        start, end = text.find("["), text.rfind("]")
        if start < 0 or end < 0:
            raise ValueError("Clip watch did not return JSON.")
        data = json.loads(text[start:end + 1])
        return data if isinstance(data, list) else data.get("clips", [])
    data = json.loads(text[start:end + 1])
    if isinstance(data, list):
        return data
    return data.get("clips") or data.get("stories") or []


def _dedupe_moments(moments):
    ordered = sorted(moments, key=lambda m: (m["t"], m["end"], -m["importance"]))
    out = []
    for item in ordered:
        if out:
            prev = out[-1]
            same_span = abs(prev["t"] - item["t"]) <= 0.15 and abs(prev["end"] - item["end"]) <= 0.15
            same_action = prev["action"].strip().lower() == item["action"].strip().lower() and prev["action"]
            if same_span and same_action:
                if item["importance"] > prev["importance"]:
                    out[-1] = item
                continue
        out.append(item)
    for i, item in enumerate(out, 1):
        item["id"] = f"m{i}"
    return out


def watch_clips(tool, clips, tracks, work, see=None):
    """Return a schema-2 story dict per clip. Vision is used when a caller is provided."""
    work = Path(work)
    stories = []
    sheet_jobs = []
    for index, (clip, track) in enumerate(zip(clips, tracks), 1):
        cached = load_story(clip.path, allow_legacy=(see is None))
        if cached and (cached.get("source") == "vision" or not see):
            stories.append({"clip": index, **cached, "_cached": True})
            continue
        local = {
            "about": (cached or {}).get("about", ""),
            "cast": (cached or {}).get("cast", ""),
            "moments": (cached or {}).get("moments") or local_moments(track),
            "source": "local",
        }
        story_rec = {"clip": index, **local}
        stories.append(story_rec)

        if tool and see:
            descriptors = moment_stamps(track)
            chunks = [descriptors[off:off + 16] for off in range(0, len(descriptors), 16)][:2]
            parts = len(chunks)
            for part_idx, chunk in enumerate(chunks, 1):
                part_dir = work / (f"clip-{index:02d}" if parts == 1 else f"clip-{index:02d}-p{part_idx}")
                try:
                    sheet, _ = sheet_for(tool, clip, part_dir, chunk)
                except (OSError, subprocess.SubprocessError, ValueError):
                    sheet = None
                if sheet:
                    rows, cols = _grid_dims(len(chunk))
                    sheet_jobs.append({
                        "story_idx": len(stories) - 1,
                        "clip": index,
                        "seconds": round(float(track["seconds"]), 2),
                        "part": part_idx,
                        "parts": parts,
                        "grid": f"{rows}x{cols}",
                        "frames": chunk,
                        "sheet": str(sheet),
                    })

    if see and sheet_jobs:
        grouped = {}
        for offset in range(0, len(sheet_jobs), 5):
            batch = sheet_jobs[offset:offset + 5]
            images = [Path(job["sheet"]).read_bytes() for job in batch]
            labels = [{
                "clip": job["clip"],
                "seconds": job["seconds"],
                "part": job["part"],
                "parts": job["parts"],
                "grid": job["grid"],
                "frames": job["frames"],
            } for job in batch]
            try:
                raw = see(images, labels)
                parsed = parse_watch(raw)
            except (ValueError, OSError, TypeError, json.JSONDecodeError):
                parsed = []

            by_clip_part = {}
            by_clip = {}
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                try:
                    cnum = int(item.get("clip"))
                except (TypeError, ValueError):
                    continue
                try:
                    pnum = int(item.get("part")) if item.get("part") is not None else None
                except (TypeError, ValueError):
                    pnum = None
                if pnum is not None:
                    by_clip_part[(cnum, pnum)] = item
                by_clip.setdefault(cnum, []).append(item)

            for job in batch:
                cnum = job["clip"]
                found = by_clip_part.get((cnum, job["part"]))
                if found is None and cnum in by_clip:
                    if job["parts"] == 1 or len(by_clip[cnum]) == 1:
                        found = by_clip[cnum][0]
                if not found:
                    continue
                frame_map = {int(f["idx"]): f for f in job["frames"]}
                seconds = job["seconds"]
                parsed_moments = []
                for moment in found.get("moments") or []:
                    if not isinstance(moment, dict):
                        continue
                    try:
                        parsed_moments.append(_normalize_moment(moment, len(parsed_moments) + 1, seconds, frame_map))
                    except (TypeError, ValueError):
                        continue
                bucket = grouped.setdefault(job["story_idx"], {
                    "about_parts": [],
                    "cast_parts": [],
                    "moments": [],
                })
                about = str(found.get("about") or found.get("story") or "").strip()
                cast = str(found.get("cast") or "").strip()
                if about and about not in bucket["about_parts"]:
                    bucket["about_parts"].append(about)
                if cast and cast not in bucket["cast_parts"]:
                    bucket["cast_parts"].append(cast)
                bucket["moments"].extend(parsed_moments)

        for story_idx, bucket in grouped.items():
            merged_moments = _dedupe_moments(bucket["moments"]) if bucket["moments"] else stories[story_idx]["moments"]
            about = " ".join(bucket["about_parts"])[:360]
            cast = ", ".join(bucket["cast_parts"])[:160]
            story = {
                "about": about,
                "cast": cast,
                "moments": merged_moments,
                "source": "vision",
            }
            save_story(clips[stories[story_idx]["clip"] - 1].path, story)
            stories[story_idx].update(story)

    for i, story in enumerate(stories):
        was_cached = story.pop("_cached", False)
        if not was_cached and story.get("source") != "vision":
            save_story(clips[i].path, {k: story[k] for k in ("about", "cast", "moments", "source") if k in story})
        story.pop("sheet", None)
        story.pop("stamps", None)
        story.pop("schema", None)
        story.pop("size", None)
        story.pop("mtime", None)
    return stories


def _refine_stamps(track, count=16):
    """Build a fine-grained 16-frame timeline (~0.5-1.0s step) prioritizing expressive windows."""
    seconds = float((track or {}).get("seconds") or 0.0)
    if seconds <= 0:
        return []
    safe_hi = max(0.04, seconds - 0.05)
    samples = (track or {}).get("samples") or []

    def _uniform(start, end, n):
        step = (end - start) / n
        raw = []
        for i in range(n):
            ws = start + i * step
            we = start + (i + 1) * step
            raw.append({"t": _clamp(ws + step * 0.5, 0.04, safe_hi), "shot_start": ws, "shot_end": we})
        return _format_frame_descriptors(raw)

    if seconds <= 20.0 or not samples:
        return _uniform(0.0, seconds, count)

    _, expr_fn, _, _ = _handles_helpers()
    expr_raw = expr_fn(samples) if expr_fn else _fallback_expressive(samples)
    expr_scores = _score_list(expr_raw, len(samples))

    # Pick the best ~12s window (or two ~6s windows) by expressive/close-up density.
    best_win = None
    best_sum = -1.0
    win_len = min(seconds, 12.0)
    step = 2.0
    start = 0.0
    while start + win_len <= seconds + 0.01:
        end = min(seconds, start + win_len)
        idxs = [i for i, item in enumerate(samples) if start <= float(item.get("t") or 0) < end]
        if idxs:
            score = sum(expr_scores[i] for i in idxs) / len(idxs)
            # Small bonus if existing moment tags hint at close-up/intimacy in this window.
            for m in (track or {}).get("moments") or []:
                mt = float(m.get("t") or 0)
                mend = float(m.get("end") or mt)
                if mend >= start and mt <= end:
                    mtags = set(_norm_tags(m.get("tags")))
                    if mtags & {"close_up", "couple", "intimate", "romantic", "blush", "eye_contact", "hug", "embrace", "leaning_in", "kiss"}:
                        score += 0.25
            if score > best_sum:
                best_sum = score
                best_win = (start, end)
        start += step

    if not best_win:
        return _uniform(0.0, seconds, count)
    return _uniform(best_win[0], best_win[1], count)


def _parse_finder_hits(result):
    if isinstance(result, tuple) and result:
        first = result[0]
        if isinstance(first, list):
            return first
        if isinstance(first, str):
            result = first
        else:
            return []
    if isinstance(result, list):
        return result
    if isinstance(result, dict):
        return result.get("hits") or result.get("moments") or []
    if isinstance(result, str):
        start, end = result.find("{"), result.rfind("}")
        if start >= 0 and end >= start:
            try:
                data = json.loads(result[start:end + 1])
                return data.get("hits") or data.get("moments") or []
            except json.JSONDecodeError:
                return []
    return []


def _next_ref_id(moments):
    used = 0
    for item in moments or []:
        mid = str(item.get("id") or "")
        if mid.startswith("m_ref_"):
            try:
                used = max(used, int(mid[len("m_ref_"):]))
            except ValueError:
                pass
    return used + 1


def refine_moment_search(tool, clips, tracks, work, query, suspect_clips, finder):
    """Run one bounded targeted drill-down on at most 2 suspect clips to locate a key moment."""
    if not tool or not finder or not query or not clips or not tracks:
        return []
    valid_nums = []
    seen = set()
    for raw_num in suspect_clips or []:
        try:
            num = int(raw_num)
        except (TypeError, ValueError):
            continue
        if 1 <= num <= len(clips) and num <= len(tracks) and num not in seen:
            seen.add(num)
            valid_nums.append(num)
        if len(valid_nums) >= 2:
            break
    if not valid_nums:
        return []

    work = Path(work)
    images = []
    labels = []
    frame_maps = {}
    for num in valid_nums:
        clip = clips[num - 1]
        track = tracks[num - 1]
        descriptors = _refine_stamps(track, count=16)
        if not descriptors:
            continue
        try:
            sheet, _ = sheet_for(tool, clip, work / f"refine-{num:02d}", descriptors)
            images.append(Path(sheet).read_bytes())
        except (OSError, subprocess.SubprocessError, ValueError):
            continue
        rows, cols = _grid_dims(len(descriptors))
        labels.append({
            "clip": num,
            "seconds": round(float(track["seconds"]), 2),
            "grid": f"{rows}x{cols}",
            "frames": descriptors,
        })
        frame_maps[num] = {int(f["idx"]): f for f in descriptors}

    if not images:
        return []

    try:
        raw_result = finder(images, query, labels)
    except (ValueError, OSError, TypeError, json.JSONDecodeError):
        return []

    hits = _parse_finder_hits(raw_result)
    found = []
    touched = {}
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        try:
            cnum = int(hit.get("clip"))
        except (TypeError, ValueError):
            continue
        if cnum not in frame_maps:
            continue
        track = tracks[cnum - 1]
        moments = track.setdefault("moments", [])
        ref_n = _next_ref_id(moments)
        try:
            moment = _normalize_moment(
                hit,
                ref_n,
                track["seconds"],
                frame_map=frame_maps[cnum],
                id_prefix="m_ref_",
            )
        except (TypeError, ValueError):
            continue
        if not moment.get("action"):
            moment["action"] = str(query)[:180]
        moments.append(moment)
        touched[cnum] = True
        found.append({"clip": cnum, "moment": moment})

    for cnum in touched:
        clip = clips[cnum - 1]
        track = tracks[cnum - 1]
        cached = load_story(clip.path, allow_legacy=True) or {}
        story = {
            "about": cached.get("about") or track.get("about") or "",
            "cast": cached.get("cast") or track.get("cast") or "",
            "moments": track["moments"],
            "source": cached.get("source") or track.get("story_source") or "vision",
        }
        save_story(clip.path, story)

    return found
