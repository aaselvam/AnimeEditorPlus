"""Phase P3: SentenceGraph & song-structure analysis from aligned lyrics + audio beats.

PURE PYTHON STANDARD LIBRARY ONLY (runs under ``python -B -S``).
Turns word-level lyric timestamps (from ``extract_lyrics.py`` / LRCLIB / faster-whisper)
plus ``audio.analyze()`` beats/drops/downbeats into clause-level editing directives:
  - ``lyric_hold`` (Love Me style): 2.0-3.8s emotional/setup clause holds with word builds
  - ``lyric_flow`` (Dracula style): clause-synced rhythmic cuts with punchline anchor words
  - ``hero_showcase``: high-energy beat/drop showcase letting camera work breathe
  - ``instrumental_flow``: pure dry-flow / bridged motion when vocals pause >= 1.8s
"""
from __future__ import annotations

import math
import re

_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "up", "out", "so", "as", "is", "am", "are", "was", "were",
    "be", "been", "being", "do", "does", "did", "have", "has", "had", "i", "me", "my",
    "you", "your", "we", "our", "they", "their", "he", "him", "his", "she", "her",
    "it", "its", "this", "that", "these", "those", "just", "now", "then", "all",
    "not", "no", "oh", "ooh", "ah", "yeah", "yea", "uh", "ay", "ayy", "hey", "la",
})
_PUNCT_RE = re.compile(r"[^a-zA-Z0-9']+")
_CLAUSE_SPLIT_RE = re.compile(r"[,.;:!?—–]+")


def _as_time(item) -> float:
    if isinstance(item, dict):
        return float(item.get("t", item.get("time", 0.0)))
    if isinstance(item, (list, tuple)) and item:
        return float(item[0])
    return float(item)


def _as_pair(item) -> tuple[float, float]:
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        return float(item[0]), float(item[1])
    t = _as_time(item)
    return t, 0.5


def pick_anchor_word(words: list[dict]) -> tuple[str, float, int]:
    """Select the most visually evocative punchline word in a clause.

    Prefers the last non-stopword content token (classic AMV punchline cadence,
    e.g., 'if I turn around now he DIES' -> 'DIES'). Returns ``(word, start_t, idx)``.
    """
    if not words:
        return "", 0.0, -1
    candidates = []
    for i, w in enumerate(words):
        raw = str(w.get("word") or "").strip()
        clean = _PUNCT_RE.sub("", raw).lower()
        if not clean:
            continue
        is_stop = clean in _STOPWORDS
        is_end_bonus = 1.6 if i >= max(0, len(words) - 2) else 0.0
        len_bonus = min(2.0, len(clean) * 0.25)
        score = (0.0 if is_stop else 3.0) + is_end_bonus + len_bonus
        candidates.append((score, i, raw, float(w.get("start") or 0.0)))
    if not candidates:
        return str(words[-1].get("word") or ""), float(words[-1].get("start") or 0.0), len(words) - 1
    candidates.sort(key=lambda row: (row[0], row[1]), reverse=True)
    _sc, idx, tok, ts = candidates[0]
    return tok, ts, idx


def _split_line_into_clauses(line: dict, max_words: int = 7, pause_gap_s: float = 0.42) -> list[dict]:
    """Split a long lyric line on punctuation or inter-word pauses into crisp clauses."""
    words = [w for w in (line.get("words") or []) if isinstance(w, dict) and str(w.get("word") or "").strip()]
    if not words:
        txt = str(line.get("text") or "").strip()
        if not txt:
            return []
        return [{
            "start": float(line.get("start") or 0.0),
            "end": float(line.get("end") or float(line.get("start") or 0.0) + 1.0),
            "text": txt,
            "words": [],
        }]

    buckets: list[list[dict]] = [[words[0]]]
    for w in words[1:]:
        prev = buckets[-1][-1]
        gap = float(w.get("start") or 0.0) - float(prev.get("end") or prev.get("start") or 0.0)
        prev_txt = str(prev.get("word") or "")
        punct_break = bool(_CLAUSE_SPLIT_RE.search(prev_txt[-1:] if prev_txt else ""))
        if gap >= pause_gap_s or punct_break or len(buckets[-1]) >= max_words:
            buckets.append([w])
        else:
            buckets[-1].append(w)

    out = []
    for b in buckets:
        s0 = float(b[0].get("start") or 0.0)
        s1 = max(s0 + 0.25, float(b[-1].get("end") or (s0 + 0.4)))
        txt = " ".join(str(x.get("word") or "").strip() for x in b).strip()
        out.append({"start": s0, "end": s1, "text": txt, "words": b})
    return out


def detect_sections(heard: dict | None, start: float, duration: float) -> list[dict]:
    """Label broad song structure (``intro``/``verse``/``chorus``/``drop``) from beat energy."""
    dur = max(0.5, float(duration or 20.0))
    if not isinstance(heard, dict):
        return [{"start": 0.0, "end": round(dur, 3), "label": "verse", "energy": 0.5}]
    beats = [_as_pair(b) for b in (heard.get("beats") or ())]
    local_beats = [(t - start, e) for t, e in beats if -0.25 <= t - start <= dur + 0.25]
    local_drops = sorted(
        _as_time(d) - start for d in (heard.get("drops") or ()) if 0.0 <= _as_time(d) - start <= dur
    )
    if not local_beats:
        return [{"start": 0.0, "end": round(dur, 3), "label": "verse", "energy": 0.5}]

    win_s = max(3.5, dur / 5.0)
    energies = [e for _, e in local_beats]
    mean_e = sum(energies) / len(energies)
    sections = []
    t = 0.0
    while t < dur - 0.5:
        t1 = min(dur, t + win_s)
        in_w = [e for bt, e in local_beats if t <= bt < t1]
        we = (sum(in_w) / len(in_w)) if in_w else mean_e
        has_drop = any(t <= d < t1 for d in local_drops)
        if has_drop:
            label = "drop"
        elif t < 0.15 * dur and we < mean_e * 0.95:
            label = "intro"
        elif we >= mean_e * 1.12:
            label = "chorus"
        else:
            label = "verse"
        sections.append({
            "start": round(t, 3),
            "end": round(t1, 3),
            "label": label,
            "energy": round(we, 3),
        })
        t = t1
    return sections


def build_sentence_graph(
    lyrics_pack: dict | None,
    heard: dict | None = None,
    start: float = 0.0,
    duration: float = 20.0,
    min_gap_s: float = 1.8,
) -> dict:
    """Build a window-relative ``SentenceGraph`` in ``[0, duration]`` coordinates."""
    dur = max(0.5, float(duration or 20.0))
    s_off = float(start or 0.0)
    sections = detect_sections(heard, s_off, dur)
    local_drops = sorted(
        _as_time(d) - s_off
        for d in ((heard or {}).get("drops") or ())
        if -0.1 <= _as_time(d) - s_off <= dur + 0.1
    )
    local_beats = [_as_pair(b) for b in ((heard or {}).get("beats") or ())]
    local_beats = [(t - s_off, e) for t, e in local_beats if -0.2 <= t - s_off <= dur + 0.2]
    mean_e = (sum(e for _, e in local_beats) / len(local_beats)) if local_beats else 0.5

    raw_lines = (lyrics_pack or {}).get("lines") or []
    clipped_clauses = []
    for line in raw_lines:
        if not isinstance(line, dict):
            continue
        for cl in _split_line_into_clauses(line):
            c0 = float(cl["start"]) - s_off
            c1 = float(cl["end"]) - s_off
            if c1 <= 0.05 or c0 >= dur - 0.05:
                continue
            w_local = []
            for w in cl["words"]:
                ws = float(w.get("start") or 0.0) - s_off
                we = float(w.get("end") or (ws + 0.12)) - s_off
                if we <= 0.0 or ws >= dur:
                    continue
                w_local.append({
                    "word": str(w.get("word") or "").strip(),
                    "start": round(max(0.0, ws), 3),
                    "end": round(min(dur, max(ws + 0.05, we)), 3),
                })
            if not w_local and cl["words"]:
                continue
            c0_cl = round(max(0.0, c0), 3)
            c1_cl = round(min(dur, max(c0_cl + 0.25, c1)), 3)
            clipped_clauses.append({
                "start": c0_cl,
                "end": c1_cl,
                "text": " ".join(x["word"] for x in w_local).strip() if w_local else cl["text"],
                "words": w_local,
            })

    clipped_clauses.sort(key=lambda c: c["start"])

    clauses = []
    for idx, cl in enumerate(clipped_clauses):
        c0, c1 = cl["start"], cl["end"]
        c_dur = c1 - c0
        in_e = [e for bt, e in local_beats if c0 <= bt <= c1]
        ce = (sum(in_e) / len(in_e)) if in_e else mean_e
        is_drop = any(c0 - 0.15 <= d <= c1 + 0.15 for d in local_drops)
        anchor_word, anchor_t, anchor_idx = pick_anchor_word(cl["words"])
        if is_drop:
            mode = "hero_showcase" if c_dur >= 1.8 else "lyric_flow"
        elif c_dur >= 1.95 and ce <= mean_e * 1.12:
            mode = "lyric_hold"
        elif c_dur >= 2.6:
            mode = "lyric_hold"
        else:
            mode = "lyric_flow"
        clauses.append({
            "id": f"c{idx:02d}",
            "start": c0,
            "end": c1,
            "duration": round(c_dur, 3),
            "text": cl["text"],
            "words": cl["words"],
            "anchor_word": anchor_word,
            "anchor_t": round(anchor_t, 3),
            "anchor_index": anchor_idx,
            "energy": round(ce, 3),
            "is_drop": bool(is_drop),
            "mode": mode,
        })

    # Detect instrumental gaps (>= min_gap_s with no vocal clauses)
    gaps = []
    cursor = 0.0
    for cl in clauses:
        if cl["start"] - cursor >= float(min_gap_s):
            gaps.append({
                "start": round(cursor, 3),
                "end": round(cl["start"], 3),
                "duration": round(cl["start"] - cursor, 3),
            })
        cursor = max(cursor, cl["end"])
    if dur - cursor >= float(min_gap_s):
        gaps.append({
            "start": round(cursor, 3),
            "end": round(dur, 3),
            "duration": round(dur - cursor, 3),
        })

    # Also treat the entire window as instrumental if no clauses exist
    if not clauses:
        gaps = [{"start": 0.0, "end": round(dur, 3), "duration": round(dur, 3)}]

    return {
        "schema": 1,
        "start": round(s_off, 3),
        "duration": round(dur, 3),
        "has_lyrics": bool(clauses),
        "clauses": clauses,
        "instrumental_gaps": gaps,
        "sections": sections,
    }


def is_in_instrumental_gap(t_sec: float, sentence_graph: dict | None, pad_s: float = 0.08) -> bool:
    """True when ``t_sec`` (window-relative) sits inside a vocal-free instrumental gap."""
    if not isinstance(sentence_graph, dict):
        return False
    for g in sentence_graph.get("instrumental_gaps") or ():
        gs = float(g.get("start") or 0.0) + pad_s
        ge = float(g.get("end") or 0.0) - pad_s
        if gs <= t_sec <= ge:
            return True
    return False
