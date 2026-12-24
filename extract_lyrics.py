"""Offline optional lyric alignment for kinetic / behind-subject text.

python extract_lyrics.py song.wav --lyrics song.srt
python extract_lyrics.py song.wav --lyrics song.lrc --out work/<edit>
python extract_lyrics.py song.wav --whisper

Passing an existing --lyrics .srt/.lrc/.json file never needs Whisper.
Word-level Whisper alignment is optional and stays outside the companion:

    python -m pip install --user openai-whisper
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.editor.lyrics import parse_lyrics, write_lyric_sidecars

MISSING_WHISPER = (
    "Word-level lyric alignment needs OpenAI Whisper (optional, offline).\n"
    "  python -m pip install --user openai-whisper\n"
    "Or skip Whisper entirely and pass an existing file:\n"
    "  python extract_lyrics.py song.wav --lyrics lyrics.srt\n"
    "The AnimeEditor+ companion itself does not need Whisper."
)


def _load_whisper():
    try:
        import whisper
    except ImportError as exc:
        raise RuntimeError(MISSING_WHISPER) from exc
    return whisper


def align_with_whisper(audio_path, model_name="base", language=None):
    whisper = _load_whisper()
    model = whisper.load_model(model_name)
    kwargs = {"word_timestamps": True}
    if language:
        kwargs["language"] = language
    result = model.transcribe(str(audio_path), **kwargs)
    words = []
    lines = []
    for seg in result.get("segments") or []:
        seg_words = []
        for item in seg.get("words") or []:
            token = str(item.get("word") or "").strip()
            if not token:
                continue
            start = float(item.get("start") or 0.0)
            end = float(item.get("end") or (start + 0.12))
            word = {"start": round(start, 3), "end": round(end, 3), "word": token}
            words.append(word)
            seg_words.append(word)
        text = str(seg.get("text") or "").strip()
        if not text and not seg_words:
            continue
        start = float(seg.get("start") or (seg_words[0]["start"] if seg_words else 0.0))
        end = float(seg.get("end") or (seg_words[-1]["end"] if seg_words else start + 0.4))
        lines.append({
            "start": round(start, 3),
            "end": round(end, 3),
            "text": text,
            "words": seg_words,
        })
    return {"format": "whisper", "lines": lines, "words": words, "language": result.get("language")}


def write_srt(packed, dest):
    dest = Path(dest)
    rows = []
    for i, line in enumerate(packed.get("lines") or [], 1):
        rows.append(str(i))
        rows.append(f"{_srt_ts(line['start'])} --> {_srt_ts(line['end'])}")
        rows.append(str(line.get("text") or ""))
        rows.append("")
    dest.write_text("\n".join(rows), encoding="utf-8")
    return dest


def write_lrc(packed, dest):
    dest = Path(dest)
    rows = []
    for line in packed.get("lines") or []:
        stamp = _lrc_ts(line["start"])
        words = line.get("words") or []
        if words:
            rows.append(stamp + "".join(f"<{_lrc_word_ts(w['start'])}>{w['word']} " for w in words).rstrip())
        else:
            rows.append(f"{stamp}{line.get('text') or ''}")
    dest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return dest


def _srt_ts(seconds):
    ms = int(round(float(seconds) * 1000.0))
    h, rem = divmod(ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{milli:03d}"


def _lrc_ts(seconds):
    total = max(0.0, float(seconds))
    m = int(total // 60)
    s = total - m * 60
    return f"[{m:02d}:{s:05.2f}]"


def _lrc_word_ts(seconds):
    total = max(0.0, float(seconds))
    m = int(total // 60)
    s = total - m * 60
    return f"{m:02d}:{s:05.2f}"


def run(audio=None, lyrics=None, out=None, whisper=False, model="base", language=None):
    if lyrics:
        packed = parse_lyrics(lyrics)
    elif whisper:
        if not audio:
            raise RuntimeError("Whisper alignment needs a song audio path.")
        packed = align_with_whisper(audio, model_name=model, language=language)
    else:
        raise RuntimeError(
            "Pass --lyrics path.srt|path.lrc (no Whisper needed) or --whisper for word-level alignment."
        )
    dest_dir = Path(out) if out else (Path(audio).parent if audio else Path(lyrics).parent)
    if dest_dir.suffix:
        dest_dir = dest_dir.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    json_path = write_lyric_sidecars(packed, dest_dir, stem="lyrics")
    write_srt(packed, dest_dir / "lyrics.srt")
    write_lrc(packed, dest_dir / "lyrics.lrc")
    packed = dict(packed)
    packed["json"] = str(json_path)
    packed["srt"] = str(dest_dir / "lyrics.srt")
    packed["lrc"] = str(dest_dir / "lyrics.lrc")
    return packed


def main():
    parser = argparse.ArgumentParser(description="Align lyrics to word timestamps (SRT/LRC in, JSON out).")
    parser.add_argument("audio", nargs="?", help="Song WAV/MP3 (required for --whisper)")
    parser.add_argument("--lyrics", help="Existing .srt, .lrc, or .json lyric file")
    parser.add_argument("--out", help="Output folder (defaults next to the audio or lyric file)")
    parser.add_argument("--whisper", action="store_true", help="Run optional local Whisper word alignment")
    parser.add_argument("--model", default="base", help="Whisper model name (default: base)")
    parser.add_argument("--language", help="Optional Whisper language code")
    parser.add_argument("--json", action="store_true", help="Emit only JSON on stdout")
    args = parser.parse_args()
    try:
        packed = run(
            audio=args.audio, lyrics=args.lyrics, out=args.out,
            whisper=args.whisper, model=args.model, language=args.language,
        )
    except (RuntimeError, OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    summary = {
        "format": packed.get("format"),
        "lines": len(packed.get("lines") or []),
        "words": len(packed.get("words") or []),
        "json": packed.get("json"),
        "srt": packed.get("srt"),
        "lrc": packed.get("lrc"),
        "words_sample": (packed.get("words") or [])[:8],
    }
    print(json.dumps(summary if args.json else packed, indent=2, default=str))


if __name__ == "__main__":
    main()
