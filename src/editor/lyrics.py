"""Pure-stdlib SRT / LRC / JSON lyric parsing and shot/beat alignment.

The companion app reads lyric files under ``python -B -S``. Whisper alignment
lives only in the optional offline tool ``extract_lyrics.py``.
"""
import json
import re
from pathlib import Path

_SRT_TIME = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)
_LRC_LINE = re.compile(r"\[(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\]")
_LRC_WORD = re.compile(r"<(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?>")
_WORD_SPLIT = re.compile(r"\S+")


def _frac_to_seconds(raw, width):
    text = str(raw or "0")
    if width <= 0:
        return 0.0
    value = int(text)
    scale = 10 ** len(text)
    return value / float(scale)


def _hms_ms(h, m, s, frac):
    return int(h) * 3600 + int(m) * 60 + int(s) + _frac_to_seconds(frac, 3)


def _lrc_stamp(m, s, frac):
    extra = 0.0
    if frac is not None and str(frac) != "":
        extra = _frac_to_seconds(frac, 2)
    return int(m) * 60 + int(s) + extra


def _clean_word(text):
    return str(text or "").strip()


def _words_from_text(text, start, end):
    tokens = [_clean_word(tok) for tok in _WORD_SPLIT.findall(str(text or ""))]
    tokens = [tok for tok in tokens if tok]
    if not tokens:
        return []
    span = max(0.04, float(end) - float(start))
    step = span / len(tokens)
    words = []
    for i, tok in enumerate(tokens):
        w0 = float(start) + i * step
        w1 = float(start) + (i + 1) * step
        words.append({"start": round(w0, 3), "end": round(w1, 3), "word": tok})
    return words


def parse_srt(text):
    """Parse SubRip text into lyric lines with optional per-word timestamps."""
    blocks = re.split(r"\n\s*\n", str(text or "").replace("\r\n", "\n").replace("\r", "\n"))
    lines = []
    for block in blocks:
        rows = [row.strip("\ufeff") for row in block.split("\n") if row.strip()]
        if not rows:
            continue
        stamp = None
        body = []
        for row in rows:
            match = _SRT_TIME.search(row)
            if match and stamp is None:
                stamp = match
                continue
            if stamp is not None:
                body.append(row)
        if stamp is None or not body:
            continue
        start = _hms_ms(stamp.group(1), stamp.group(2), stamp.group(3), stamp.group(4))
        end = _hms_ms(stamp.group(5), stamp.group(6), stamp.group(7), stamp.group(8))
        if end <= start:
            end = start + 0.20
        caption = " ".join(body).strip()
        words = _words_from_text(caption, start, end)
        lines.append({
            "start": round(start, 3),
            "end": round(end, 3),
            "text": caption,
            "words": words,
        })
    return _pack("srt", lines)


def parse_lrc(text):
    """Parse LRC / enhanced LRC (word-level ``<mm:ss.xx>`` tags)."""
    raw_lines = str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    stamped = []
    for raw in raw_lines:
        row = raw.strip()
        if not row or row.startswith("[ti:") or row.startswith("[ar:") or row.startswith("[al:"):
            continue
        stamps = list(_LRC_LINE.finditer(row))
        if not stamps:
            continue
        body = _LRC_LINE.sub("", row).strip()
        for match in stamps:
            start = _lrc_stamp(match.group(1), match.group(2), match.group(3))
            stamped.append((start, body))
    stamped.sort(key=lambda item: item[0])
    lines = []
    for i, (start, body) in enumerate(stamped):
        end = stamped[i + 1][0] if i + 1 < len(stamped) else start + 2.4
        if end <= start:
            end = start + 0.40
        words = _enhanced_lrc_words(body, start, end)
        caption = _LRC_WORD.sub("", body).strip()
        if not words:
            words = _words_from_text(caption, start, end)
        lines.append({
            "start": round(start, 3),
            "end": round(end, 3),
            "text": caption,
            "words": words,
        })
    return _pack("lrc", lines)


def _enhanced_lrc_words(body, line_start, line_end):
    tags = list(_LRC_WORD.finditer(body))
    if not tags:
        return []
    words = []
    for i, match in enumerate(tags):
        w_start = _lrc_stamp(match.group(1), match.group(2), match.group(3))
        tail = body[match.end(): tags[i + 1].start() if i + 1 < len(tags) else len(body)]
        token = _clean_word(tail)
        if not token:
            continue
        w_end = (
            _lrc_stamp(tags[i + 1].group(1), tags[i + 1].group(2), tags[i + 1].group(3))
            if i + 1 < len(tags) else float(line_end)
        )
        if w_end <= w_start:
            w_end = w_start + 0.12
        words.append({"start": round(w_start, 3), "end": round(w_end, 3), "word": token})
    if words and words[0]["start"] < float(line_start) - 0.05:
        shift = float(line_start) - words[0]["start"]
        for item in words:
            item["start"] = round(item["start"] + shift, 3)
            item["end"] = round(item["end"] + shift, 3)
    return words


def parse_json_lyrics(data):
    """Accept a list of ``{start, end, word}`` or ``{lines:[...]}`` payloads."""
    if isinstance(data, dict):
        if isinstance(data.get("words"), list) and data["words"] and "word" in (data["words"][0] or {}):
            words = [_norm_word(item) for item in data["words"] if isinstance(item, dict)]
            words = [item for item in words if item]
            lines = data.get("lines") if isinstance(data.get("lines"), list) else _lines_from_words(words)
            packed = _pack("json", lines if isinstance(lines, list) else [])
            packed["words"] = words
            return packed
        if isinstance(data.get("lines"), list):
            return parse_json_lyrics(data["lines"])
        data = data.get("lyrics") or data.get("cues") or []
    if not isinstance(data, list):
        return _pack("json", [])
    if data and isinstance(data[0], dict) and "word" in data[0] and "text" not in data[0]:
        words = [_norm_word(item) for item in data if isinstance(item, dict)]
        words = [item for item in words if item]
        return _pack("json", _lines_from_words(words), words=words)
    lines = []
    for item in data:
        if not isinstance(item, dict):
            continue
        start = float(item.get("start") or 0.0)
        end = float(item.get("end") or (start + 0.4))
        text = str(item.get("text") or item.get("word") or "").strip()
        words = item.get("words")
        if isinstance(words, list) and words:
            norm_words = [_norm_word(w) for w in words if isinstance(w, dict)]
            norm_words = [w for w in norm_words if w]
        else:
            norm_words = _words_from_text(text, start, end)
        lines.append({
            "start": round(start, 3),
            "end": round(max(end, start + 0.04), 3),
            "text": text,
            "words": norm_words,
        })
    return _pack("json", lines)


def _norm_word(item):
    word = _clean_word(item.get("word") or item.get("text"))
    if not word:
        return None
    start = float(item.get("start") or 0.0)
    end = float(item.get("end") or (start + 0.12))
    if end <= start:
        end = start + 0.08
    return {"start": round(start, 3), "end": round(end, 3), "word": word}


def _lines_from_words(words, gap=0.55):
    if not words:
        return []
    lines = []
    bucket = [words[0]]
    for item in words[1:]:
        if item["start"] - bucket[-1]["end"] > gap:
            lines.append(_line_from_bucket(bucket))
            bucket = [item]
        else:
            bucket.append(item)
    lines.append(_line_from_bucket(bucket))
    return lines


def _line_from_bucket(bucket):
    return {
        "start": bucket[0]["start"],
        "end": bucket[-1]["end"],
        "text": " ".join(item["word"] for item in bucket),
        "words": list(bucket),
    }


def _pack(fmt, lines, words=None):
    clean_lines = []
    all_words = []
    for line in lines or []:
        if not isinstance(line, dict):
            continue
        clean_lines.append(line)
        for word in line.get("words") or []:
            if isinstance(word, dict) and word.get("word"):
                all_words.append(word)
    if words:
        all_words = list(words)
    return {"format": fmt, "lines": clean_lines, "words": all_words}


def parse_lyrics_text(text, fmt=None):
    kind = str(fmt or "").strip().lower()
    blob = str(text or "")
    if kind == "json" or (not kind and blob.lstrip()[:1] in "{["):
        try:
            return parse_json_lyrics(json.loads(blob))
        except json.JSONDecodeError:
            if kind == "json":
                raise
    if kind == "lrc" or (not kind and _LRC_LINE.search(blob) and "-->" not in blob):
        return parse_lrc(blob)
    return parse_srt(blob)


def parse_lyrics(path):
    """Load ``.srt``, ``.lrc``, or ``.json`` lyrics from disk."""
    src = Path(path)
    text = src.read_text(encoding="utf-8")
    suffix = src.suffix.lower().lstrip(".")
    fmt = suffix if suffix in {"srt", "lrc", "json"} else None
    packed = parse_lyrics_text(text, fmt=fmt)
    packed["path"] = str(src)
    return packed


def load_lyrics_from_work(work):
    """Find lyrics next to a build: lyrics.json / .srt / .lrc."""
    folder = Path(work) if work else None
    if folder is None or not folder.is_dir():
        return None
    for name in ("lyrics.json", "lyrics.srt", "lyrics.lrc", "song.srt", "song.lrc"):
        path = folder / name
        if path.is_file():
            try:
                return parse_lyrics(path)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
    return None


def _shot_window(shot):
    if not isinstance(shot, dict):
        return 0.0, 0.0
    start = shot.get("start", shot.get("at", 0.0))
    end = shot.get("end", shot.get("until", start))
    try:
        start_f = float(start or 0.0)
        end_f = float(end or start_f)
    except (TypeError, ValueError):
        return 0.0, 0.0
    if end_f < start_f:
        end_f = start_f
    return start_f, end_f


def _overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def snap_to_beat(when, beats, window=0.085):
    """Snap a timestamp to the nearest beat if it is within ``window`` seconds."""
    try:
        t = float(when)
    except (TypeError, ValueError):
        return when
    best = None
    best_d = None
    for beat in beats or ():
        if isinstance(beat, (list, tuple)) and beat:
            bt = float(beat[0])
        elif isinstance(beat, dict):
            bt = float(beat.get("t", beat.get("time", 0.0)))
        else:
            try:
                bt = float(beat)
            except (TypeError, ValueError):
                continue
        dist = abs(bt - t)
        if dist <= window and (best_d is None or dist < best_d):
            best = bt
            best_d = dist
    return t if best is None else best


def align_lyrics_to_shots(lyrics, shots, beats=None):
    """Map lyric lines/words onto shots (and optional beats).

    Returns ``{shot_index: {text, words, lines, start, end}}``.
    """
    packed = lyrics if isinstance(lyrics, dict) and "lines" in lyrics else parse_json_lyrics(lyrics or [])
    aligned = {}
    for index, shot in enumerate(shots or ()):
        s0, s1 = _shot_window(shot)
        hit_lines = []
        hit_words = []
        for line in packed.get("lines") or []:
            ov = _overlap(s0, s1, float(line.get("start") or 0.0), float(line.get("end") or 0.0))
            if ov <= 0.02:
                continue
            hit_lines.append(line)
            for word in line.get("words") or []:
                w0 = float(word.get("start") or 0.0)
                w1 = float(word.get("end") or w0)
                if _overlap(s0, s1, w0, w1) > 0.01:
                    snapped = dict(word)
                    if beats:
                        snapped["beat"] = snap_to_beat(w0, beats)
                    hit_words.append(snapped)
        if not hit_lines and not hit_words:
            continue
        text = " ".join(str(line.get("text") or "").strip() for line in hit_lines).strip()
        aligned[index] = {
            "text": text,
            "words": hit_words,
            "lines": hit_lines,
            "start": s0,
            "end": s1,
        }
    return aligned


def write_lyric_sidecars(packed, dest_dir, stem="lyrics"):
    """Write JSON (and keep the parsed word list) next to a build."""
    folder = Path(dest_dir)
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": packed.get("format") or "json",
        "lines": packed.get("lines") or [],
        "words": packed.get("words") or [],
    }
    json_path = folder / f"{stem}.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return json_path
