"""Pure-stdlib SRT / LRC / JSON lyric parsing, web lyrics search, and alignment.

The companion app reads lyric files under ``python -B -S``. Whisper alignment
lives only in the optional offline tool ``extract_lyrics.py``.
"""
import difflib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

_SRT_TIME = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)
_LRC_LINE = re.compile(r"\[(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\]")
_LRC_WORD = re.compile(r"<(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?>")
_WORD_SPLIT = re.compile(r"\S+")
_AUDIO_EXTS = (".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".aac", ".webm", ".mp4")
_USER_AGENT = "AnimeEditorPlus/3.0"
_TOKEN_NORM = re.compile(r"[^a-z0-9']+")
_TAG_NOISE_RE = re.compile(
    r"[\(\[]\s*(?:"
    r"bass\s*boost(?:ed)?|hq|hd|4k|8d|lossless|"
    r"official\s*(?:music\s*)?(?:video|audio|lyric(?:s)?(?:\s*video)?|visuali[sz]er|mv)?|"
    r"music\s*video|lyric(?:s)?(?:\s*video)?|audio(?:\s*only)?|visuali[sz]er|"
    r"from\s+[^\)\]]+|feat\.?\s+[^\)\]]+|ft\.?\s+[^\)\]]+|featuring\s+[^\)\]]+|"
    r"explicit|clean|radio\s*edit|extended(?:\s*mix)?|original\s*mix|"
    r"slowed(?:\s*(?:\+|&|and)\s*reverb)?|sped\s*up|nightcore|instrumental|karaoke|"
    r"[^\)\]]*\b(?:remix|bootleg|flip|edit|rework|vip|cover|version|ver\.)\b[^\)\]]*"
    r")\s*[\)\]]",
    re.IGNORECASE,
)
_FEAT_INLINE_RE = re.compile(r"\s+(?:feat\.?|ft\.?|featuring)\s+.*$", re.IGNORECASE)
_DOWNLOADER_NOISE_RE = re.compile(
    r"(?:[\s_\-]+(?:soundloadmate\.com|klickaud|y2mate(?:\.com)?|spotdown(?:\.org)?|savetube(?:\.me)?|mp3juices?)|soundloadmate\.com|klickaud)",
    re.IGNORECASE,
)
_LEADING_TRACK_RE = re.compile(r"^\s*\d{1,3}\s*(?:[\.\)\-_]+|\s+-\s+)\s*")
_MULTI_ARTIST_SEP_RE = re.compile(r",\s*|\s+(?:&|x)\s+", re.IGNORECASE)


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
    for meta_key in ("source", "artist_name", "track_name", "ground_truth_aligned"):
        if packed.get(meta_key) is not None:
            payload[meta_key] = packed.get(meta_key)
    json_path = folder / f"{stem}.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return json_path


def _strip_audio_extension(raw: str) -> str:
    text = str(raw or "").strip()
    if "\\" in text or "/" in text:
        text = text.replace("\\", "/").rsplit("/", 1)[-1]
    low = text.lower()
    for ext in _AUDIO_EXTS:
        if low.endswith(ext):
            return text[: -len(ext)]
    return text


def clean_song_query(filename_or_title: str) -> dict:
    """Strip downloader/tag noise and split into ``{artist, title, query}``."""
    raw = _strip_audio_extension(filename_or_title)
    saw_soundloadmate = bool(re.search(r"soundloadmate\.com", raw, flags=re.IGNORECASE))

    cleaned = _DOWNLOADER_NOISE_RE.sub("", raw)
    # Strip trailing downloader numeric suffix like Power_4 before space normalization
    cleaned = re.sub(r"_\d+$", "", cleaned)
    cleaned = _TAG_NOISE_RE.sub("", cleaned)
    # Remove any leftover empty parens/brackets
    cleaned = re.sub(r"[\(\[]\s*[\)\]]", "", cleaned)
    cleaned = cleaned.replace("_", " ")
    cleaned = _LEADING_TRACK_RE.sub("", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" -_\t")

    artist = ""
    title = cleaned
    parts = [p.strip(" -_\t") for p in re.split(r"\s+-\s+", cleaned) if p.strip(" -_\t")]
    if len(parts) >= 2:
        left = _FEAT_INLINE_RE.sub("", parts[0]).strip()
        right = _FEAT_INLINE_RE.sub("", " - ".join(parts[1:])).strip()
        left_multi = bool(_MULTI_ARTIST_SEP_RE.search(left))
        right_multi = bool(_MULTI_ARTIST_SEP_RE.search(right))
        # SoundLoadMate filenames follow "Title - Artist1, Artist2 - SoundLoadMate.com"
        if (right_multi and not left_multi) or (saw_soundloadmate and not left_multi):
            title, artist = left, right
        else:
            artist, title = left, right
    else:
        title = _FEAT_INLINE_RE.sub("", cleaned).strip()
        # Clean trailing standalone track numbers after downloader removal (e.g. "Power 4")
        if re.search(r"_KLICKAUD", raw, flags=re.IGNORECASE):
            title = re.sub(r"\s+\d+$", "", title).strip()

    title = re.sub(r"\s{2,}", " ", title).strip(" -_\t")
    artist = re.sub(r"\s{2,}", " ", artist).strip(" -_\t")
    primary_artist = artist.split(",")[0].strip() if artist else ""
    query = f"{primary_artist} {title}".strip() if primary_artist else title
    return {
        "artist": artist,
        "title": title,
        "query": query,
    }


def _http_get_json(url: str, timeout: float = 6.0):
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            if getattr(resp, "status", 200) >= 400:
                return None
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except (OSError, ValueError, urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError):
        return None


def _token_set(text: str) -> set[str]:
    return {tok for tok in _TOKEN_NORM.sub(" ", str(text or "").lower()).split() if tok}


def _score_lrclib_candidate(item: dict, artist: str, title: str, duration_s: float | None = None) -> float:
    synced = bool(str(item.get("syncedLyrics") or "").strip())
    plain = bool(str(item.get("plainLyrics") or "").strip())
    if not synced and not plain:
        return -1e9
    score = 100.0 if synced else 40.0
    cand_title = _token_set(item.get("trackName") or item.get("name") or "")
    cand_artist = _token_set(item.get("artistName") or "")
    want_title = _token_set(title)
    want_artist = _token_set(artist)
    if want_title and cand_title:
        overlap = len(want_title & cand_title) / float(len(want_title))
        score += 35.0 * overlap
        if want_title == cand_title:
            score += 12.0
    if want_artist and cand_artist:
        overlap = len(want_artist & cand_artist) / float(len(want_artist))
        score += 25.0 * overlap
    if duration_s is not None and item.get("duration") is not None:
        try:
            diff = abs(float(item["duration"]) - float(duration_s))
            if diff <= 3.0:
                score += 25.0
            elif diff <= 8.0:
                score += 15.0
            elif diff <= 15.0:
                score += 5.0
            elif diff > 45.0:
                score -= 20.0
        except (TypeError, ValueError):
            pass
    return score


def _pack_lrclib_hit(item: dict) -> dict | None:
    if not isinstance(item, dict):
        return None
    synced = str(item.get("syncedLyrics") or "").strip() or None
    plain = str(item.get("plainLyrics") or "").strip() or None
    if not synced and not plain:
        return None
    return {
        "source": "lrclib_synced" if synced else "lrclib_plain",
        "synced_lrc": synced,
        "plain_lyrics": plain,
        "track_name": str(item.get("trackName") or item.get("name") or "").strip(),
        "artist_name": str(item.get("artistName") or "").strip(),
    }


def fetch_web_lyrics(
    artist: str,
    title: str,
    duration_s: float | None = None,
    timeout: float = 6.0,
) -> dict | None:
    """Fetch synced or plain ground-truth lyrics from LRCLIB, falling back to lyrics.ovh.

    Gracefully returns ``None`` on HTTP errors, timeouts, or offline environments.
    """
    artist_clean = str(artist or "").strip()
    title_clean = str(title or "").strip()
    if not title_clean and not artist_clean:
        return None

    artist_variants = []
    if artist_clean:
        artist_variants.append(artist_clean)
        primary = artist_clean.split(",")[0].strip()
        if primary and primary != artist_clean:
            artist_variants.append(primary)

    # Step 1a: LRCLIB exact /api/get
    if title_clean and artist_variants:
        for art in artist_variants:
            params = {"artist_name": art, "track_name": title_clean}
            if duration_s is not None:
                try:
                    params["duration"] = str(int(round(float(duration_s))))
                except (TypeError, ValueError):
                    pass
            url = "https://lrclib.net/api/get?" + urllib.parse.urlencode(params)
            data = _http_get_json(url, timeout=timeout)
            hit = _pack_lrclib_hit(data) if isinstance(data, dict) else None
            if hit is not None:
                return hit

    # Step 1b: LRCLIB /api/search
    queries = []
    if artist_variants and title_clean:
        queries.append(f"{artist_variants[-1]} {title_clean}")
    if title_clean:
        queries.append(title_clean)
    best_item = None
    best_score = -1e9
    for q in queries:
        url = "https://lrclib.net/api/search?" + urllib.parse.urlencode({"q": q})
        items = _http_get_json(url, timeout=timeout)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            sc = _score_lrclib_candidate(item, artist_clean, title_clean, duration_s=duration_s)
            if sc > best_score:
                best_score = sc
                best_item = item
        if best_item is not None and str(best_item.get("syncedLyrics") or "").strip():
            break
    if best_item is not None and best_score >= 0.0:
        hit = _pack_lrclib_hit(best_item)
        if hit is not None:
            return hit

    # Step 2: lyrics.ovh fallback (plain ground-truth lyrics)
    if title_clean and artist_variants:
        for art in artist_variants:
            q_art = urllib.parse.quote(art, safe="")
            q_title = urllib.parse.quote(title_clean, safe="")
            url = f"https://api.lyrics.ovh/v1/{q_art}/{q_title}"
            data = _http_get_json(url, timeout=timeout)
            if isinstance(data, dict):
                text = str(data.get("lyrics") or "").strip()
                if text:
                    return {
                        "source": "lyrics_ovh",
                        "synced_lrc": None,
                        "plain_lyrics": text,
                        "track_name": title_clean,
                        "artist_name": art,
                    }
    return None


def _norm_tok(word: str) -> str:
    return _TOKEN_NORM.sub("", str(word or "").lower()).strip("'")


def _split_gt_tokens(ground_truth_text: str) -> list[str]:
    out = []
    for raw_line in str(ground_truth_text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        # Skip section tags like [Chorus], [Verse 1]
        if re.fullmatch(r"\[[^\]]+\]", line):
            continue
        for tok in _WORD_SPLIT.findall(line):
            cleaned = tok.strip()
            if cleaned and _norm_tok(cleaned):
                out.append(cleaned)
    return out


def align_ground_truth_words(whisper_packed: dict, ground_truth_text: str) -> dict:
    """Align Whisper word timestamps onto exact artist ground-truth words (pure stdlib).

    Preserves Whisper's timing while fixing misheard tokens via SequenceMatcher alignment.
    """
    if not isinstance(whisper_packed, dict):
        return whisper_packed
    w_words = [w for w in (whisper_packed.get("words") or []) if isinstance(w, dict) and str(w.get("word") or "").strip()]
    gt_words = _split_gt_tokens(ground_truth_text)
    if not w_words or not gt_words:
        return dict(whisper_packed)

    w_norm = [_norm_tok(w["word"]) for w in w_words]
    gt_norm = [_norm_tok(tok) for tok in gt_words]
    matcher = difflib.SequenceMatcher(a=w_norm, b=gt_norm, autojunk=False)

    aligned_words: list[dict] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for wi, gi in zip(range(i1, i2), range(j1, j2)):
                aligned_words.append({
                    "start": round(float(w_words[wi]["start"]), 3),
                    "end": round(max(float(w_words[wi]["end"]), float(w_words[wi]["start"]) + 0.04), 3),
                    "word": gt_words[gi],
                })
        elif tag == "replace":
            n_w = i2 - i1
            n_g = j2 - j1
            if n_w == n_g:
                for wi, gi in zip(range(i1, i2), range(j1, j2)):
                    aligned_words.append({
                        "start": round(float(w_words[wi]["start"]), 3),
                        "end": round(max(float(w_words[wi]["end"]), float(w_words[wi]["start"]) + 0.04), 3),
                        "word": gt_words[gi],
                    })
            else:
                t0 = float(w_words[i1]["start"])
                t1 = max(t0 + 0.06 * n_g, float(w_words[i2 - 1]["end"]))
                step = (t1 - t0) / float(max(1, n_g))
                for k, gi in enumerate(range(j1, j2)):
                    ws = t0 + k * step
                    we = t0 + (k + 1) * step
                    aligned_words.append({
                        "start": round(ws, 3),
                        "end": round(max(we, ws + 0.04), 3),
                        "word": gt_words[gi],
                    })
        elif tag == "insert":
            n_g = j2 - j1
            if i1 > 0 and i1 < len(w_words):
                t0 = float(w_words[i1 - 1]["end"])
                t1 = float(w_words[i1]["start"])
                if t1 <= t0 + 0.02:
                    t1 = t0 + 0.08 * n_g
            elif i1 == 0:
                t1 = float(w_words[0]["start"])
                t0 = max(0.0, t1 - 0.12 * n_g)
                if t1 <= t0:
                    t1 = t0 + 0.08 * n_g
            else:
                t0 = float(w_words[-1]["end"])
                t1 = t0 + 0.12 * n_g
            step = (t1 - t0) / float(max(1, n_g))
            for k, gi in enumerate(range(j1, j2)):
                ws = t0 + k * step
                we = t0 + (k + 1) * step
                aligned_words.append({
                    "start": round(ws, 3),
                    "end": round(max(we, ws + 0.04), 3),
                    "word": gt_words[gi],
                })
        elif tag == "delete":
            # Drop stray Whisper tokens inside matched spans when replacing with ground truth
            continue

    if not aligned_words:
        return dict(whisper_packed)

    # Ensure strictly non-decreasing starts
    prev_s = 0.0
    for item in aligned_words:
        if item["start"] < prev_s:
            item["start"] = round(prev_s, 3)
        if item["end"] <= item["start"]:
            item["end"] = round(item["start"] + 0.04, 3)
        prev_s = item["start"]

    packed = _pack(whisper_packed.get("format") or "whisper", _lines_from_words(aligned_words), words=aligned_words)
    packed["ground_truth_aligned"] = True
    if whisper_packed.get("language"):
        packed["language"] = whisper_packed["language"]
    if whisper_packed.get("source"):
        packed["source"] = whisper_packed["source"]
    return packed


def _smooth_synced_lrc(packed: dict) -> dict:
    """Clamp synced LRC line durations smoothly for clean word/line timing."""
    lines = []
    raw_lines = [ln for ln in (packed.get("lines") or []) if isinstance(ln, dict) and str(ln.get("text") or "").strip()]
    for i, ln in enumerate(raw_lines):
        start = float(ln.get("start") or 0.0)
        end = float(ln.get("end") or (start + 2.4))
        max_span = 5.5
        if i + 1 < len(raw_lines):
            next_start = float(raw_lines[i + 1].get("start") or end)
            end = min(end, max(start + 0.25, next_start - 0.02))
        end = min(end, start + max_span)
        end = max(end, start + 0.25)
        text = str(ln.get("text") or "").strip()
        words = ln.get("words") or []
        if not words or abs((float(words[-1].get("end") or end)) - end) > 0.25:
            words = _words_from_text(text, start, end)
        lines.append({
            "start": round(start, 3),
            "end": round(end, 3),
            "text": text,
            "words": words,
        })
    return _pack(packed.get("format") or "lrc", lines)


def resolve_lyrics(
    work=None,
    explicit_path=None,
    song_path=None,
    duration_s: float | None = None,
    allow_web: bool = True,
    timeout: float = 6.0,
    aligner=None,
) -> dict | None:
    """Resolve lyrics with strict priority: explicit file > work cache > song sidecar > web.

    When web returns synced LRC, caches JSON sidecar in ``work``.
    When web returns plain ground-truth lyrics, passes ``ground_truth_text`` to ``aligner``
    (or returns a payload carrying ``ground_truth_text`` for offline Whisper alignment).
    """
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file():
            return parse_lyrics(p)

    cached = load_lyrics_from_work(work)
    if cached is not None:
        return cached

    if song_path:
        sp = Path(song_path)
        for ext in (".json", ".lrc", ".srt"):
            cand = sp.with_suffix(ext)
            if cand.is_file():
                try:
                    return parse_lyrics(cand)
                except (OSError, ValueError, json.JSONDecodeError):
                    continue

    if not allow_web or not song_path:
        return None

    info = clean_song_query(str(song_path))
    web = fetch_web_lyrics(info["artist"], info["title"], duration_s=duration_s, timeout=timeout)
    if not web:
        return None

    if web.get("synced_lrc"):
        packed = _smooth_synced_lrc(parse_lrc(web["synced_lrc"]))
        packed["format"] = "lrclib_synced"
        packed["source"] = web.get("source") or "lrclib_synced"
        packed["artist_name"] = web.get("artist_name") or info["artist"]
        packed["track_name"] = web.get("track_name") or info["title"]
        if work:
            write_lyric_sidecars(packed, work, stem="lyrics")
        return packed

    plain = str(web.get("plain_lyrics") or "").strip()
    if plain:
        gt_path = None
        if work:
            folder = Path(work)
            folder.mkdir(parents=True, exist_ok=True)
            gt_path = folder / "ground_truth.txt"
            gt_path.write_text(plain + "\n", encoding="utf-8")
        if aligner is not None:
            aligned = aligner(song_path, plain, work)
            if isinstance(aligned, dict):
                aligned.setdefault("source", web.get("source") or "plain_ground_truth")
                aligned.setdefault("artist_name", web.get("artist_name") or info["artist"])
                aligned.setdefault("track_name", web.get("track_name") or info["title"])
                if work and aligned.get("words"):
                    write_lyric_sidecars(aligned, work, stem="lyrics")
                return aligned
        return {
            "format": "plain_ground_truth",
            "source": web.get("source") or "plain_ground_truth",
            "ground_truth_text": plain,
            "ground_truth_path": str(gt_path) if gt_path else None,
            "artist_name": web.get("artist_name") or info["artist"],
            "track_name": web.get("track_name") or info["title"],
            "lines": [],
            "words": [],
        }
    return None
