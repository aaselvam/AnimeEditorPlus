"""Offline optional lyric alignment for kinetic / behind-subject text.

python extract_lyrics.py song.wav --lyrics song.srt
python extract_lyrics.py song.wav --lyrics song.lrc --out work/<edit>
python extract_lyrics.py song.wav --faster-whisper --out work/<edit>
python extract_lyrics.py song.mp3 --lrclib --out work/<edit>
python extract_lyrics.py song.wav --whisper

Passing an existing --lyrics .srt/.lrc/.json file never needs Whisper.
``--faster-whisper`` runs via the project ``.venv`` (with optional ``--demucs``
vocal stem separation or lightweight FFmpeg vocal bandpass pre-filtering).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.editor import media
from src.editor.lyrics import (
    align_ground_truth_words,
    clean_song_query,
    fetch_web_lyrics,
    parse_lrc,
    parse_lyrics,
    write_lyric_sidecars,
)

VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"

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


def align_with_whisper(audio_path, model_name="base", language=None, ground_truth_text=None):
    whisper = _load_whisper()
    model = whisper.load_model(model_name)
    kwargs = {"word_timestamps": True}
    if language:
        kwargs["language"] = language
    if ground_truth_text:
        kwargs["initial_prompt"] = str(ground_truth_text)[:200]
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
    packed = {"format": "whisper", "lines": lines, "words": words, "language": result.get("language")}
    if ground_truth_text:
        packed = align_ground_truth_words(packed, ground_truth_text)
    return packed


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


def _guess_track_query(audio_path):
    return clean_song_query(str(audio_path))["query"]


def fetch_lrclib(audio_path, query=None, duration_s=None, timeout=6.0):
    """Fetch synced LRC or plain ground-truth lyrics via LRCLIB + lyrics.ovh fallback."""
    if query:
        info = clean_song_query(query)
    else:
        info = clean_song_query(str(audio_path))
    if not info["title"] and not info["artist"]:
        raise RuntimeError("Could not infer track query for web lyrics lookup.")
    hit = fetch_web_lyrics(info["artist"], info["title"], duration_s=duration_s, timeout=timeout)
    if not hit:
        raise RuntimeError(f"No lyrics found on LRCLIB or lyrics.ovh for '{info['query']}'.")
    if hit.get("synced_lrc"):
        packed = parse_lrc(hit["synced_lrc"])
        packed["format"] = "lrclib_synced"
        packed["source"] = hit.get("source") or "lrclib_synced"
        packed["lrclib_track"] = f"{hit.get('artist_name', '')} - {hit.get('track_name', '')}".strip(" -")
        return packed
    return {
        "format": "plain_ground_truth",
        "source": hit.get("source") or "plain_ground_truth",
        "ground_truth_text": hit.get("plain_lyrics") or "",
        "artist_name": hit.get("artist_name") or info["artist"],
        "track_name": hit.get("track_name") or info["title"],
        "lrclib_track": f"{hit.get('artist_name', '')} - {hit.get('track_name', '')}".strip(" -"),
        "lines": [],
        "words": [],
    }


def _isolate_vocals_bandpass(audio_path, dest_wav):
    ff = media.ffmpeg()
    if not ff:
        return Path(audio_path)
    media.ffmpeg_run(
        [
            str(ff), "-nostdin", "-y", "-v", "error",
            "-i", str(audio_path),
            "-af", "highpass=f=180,lowpass=f=3800",
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dest_wav),
        ],
        check=True, timeout=120,
    )
    return Path(dest_wav)


def align_with_faster_whisper(audio_path, model_name="small", language=None, use_demucs=False, ground_truth_text=None):
    """Run word-level alignment via ``.venv`` ``faster-whisper`` (CPU int8, zero GPU leak).

    When ``ground_truth_text`` is provided, seeds Whisper with ``initial_prompt``
    (first 200 chars) and post-aligns Whisper word timestamps onto exact artist words.
    """
    py_exe = str(VENV_PYTHON) if VENV_PYTHON.is_file() else sys.executable
    with tempfile.TemporaryDirectory(prefix="aep_lyrics_") as td:
        work_wav = Path(td) / "vocals_16k.wav"
        src_for_asr = Path(audio_path)
        if use_demucs and VENV_PYTHON.is_file():
            try:
                demucs_out = Path(td) / "demucs"
                subprocess.run(
                    [py_exe, "-m", "demucs", "--two-stems=vocals", "-o", str(demucs_out), "--segment", "7", "-j", "1", str(audio_path)],
                    check=True, timeout=300,
                )
                hits = list(demucs_out.rglob("vocals.wav"))
                if hits:
                    src_for_asr = hits[0]
            except (OSError, subprocess.SubprocessError):
                src_for_asr = _isolate_vocals_bandpass(audio_path, work_wav)
        else:
            try:
                src_for_asr = _isolate_vocals_bandpass(audio_path, work_wav)
            except (OSError, subprocess.SubprocessError, ValueError):
                src_for_asr = Path(audio_path)

        out_json = Path(td) / "fw_out.json"
        prompt_path = Path(td) / "gt_prompt.txt"
        has_prompt = bool(ground_truth_text and str(ground_truth_text).strip())
        if has_prompt:
            prompt_path.write_text(str(ground_truth_text).strip()[:200], encoding="utf-8")
        worker_code = (
            "import json, subprocess, sys\n"
            "import numpy as np\n"
            "from faster_whisper import WhisperModel\n"
            "wav, out_p, model_name, lang, ff, prompt_p = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] or None, sys.argv[5], sys.argv[6] or None\n"
            "pcm = subprocess.check_output([ff, '-nostdin', '-v', 'error', '-i', wav, '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'])\n"
            "arr = np.frombuffer(pcm, dtype=np.float32).copy()\n"
            "m = WhisperModel(model_name, device='cpu', compute_type='int8', cpu_threads=4)\n"
            "kw = {'word_timestamps': True, 'language': lang, 'vad_filter': True}\n"
            "if prompt_p:\n"
            "    kw['initial_prompt'] = open(prompt_p, 'r', encoding='utf-8').read()\n"
            "segs, info = m.transcribe(arr, **kw)\n"
            "lines, words = [], []\n"
            "for seg in segs:\n"
            "    sw = []\n"
            "    for w in (seg.words or []):\n"
            "        tok = (w.word or '').strip()\n"
            "        if not tok: continue\n"
            "        it = {'start': round(float(w.start), 3), 'end': round(float(w.end), 3), 'word': tok}\n"
            "        sw.append(it); words.append(it)\n"
            "    txt = (seg.text or '').strip()\n"
            "    if txt or sw:\n"
            "        lines.append({'start': round(float(seg.start), 3), 'end': round(float(seg.end), 3), 'text': txt, 'words': sw})\n"
            "open(out_p, 'w', encoding='utf-8').write(json.dumps({'format': 'faster_whisper', 'language': info.language, 'lines': lines, 'words': words}))\n"
        )
        cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        done = subprocess.run(
            [
                py_exe, "-c", worker_code,
                str(src_for_asr), str(out_json), str(model_name),
                str(language or ""), str(media.ffmpeg() or "ffmpeg"),
                str(prompt_path) if has_prompt else "",
            ],
            capture_output=True, text=True, timeout=300, creationflags=cflags,
        )
        if done.returncode != 0 or not out_json.is_file():
            raise RuntimeError(f"faster-whisper failed: {done.stderr.strip()[-400:]}")
        packed = json.loads(out_json.read_text(encoding="utf-8"))
        if has_prompt:
            packed = align_ground_truth_words(packed, ground_truth_text)
        return packed


def _read_ground_truth(ground_truth=None, ground_truth_text=None):
    if ground_truth_text and str(ground_truth_text).strip():
        return str(ground_truth_text).strip()
    if ground_truth:
        p = Path(ground_truth)
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="replace").strip()
    return None


def run(audio=None, lyrics=None, out=None, whisper=False, faster_whisper=False, lrclib=False, demucs=False,
        model="base", language=None, query=None, ground_truth=None, ground_truth_text=None, duration_s=None):
    gt_text = _read_ground_truth(ground_truth=ground_truth, ground_truth_text=ground_truth_text)
    if lyrics:
        packed = parse_lyrics(lyrics)
    elif lrclib:
        if not audio and not query:
            raise RuntimeError("--lrclib needs a song audio path or --query.")
        packed = fetch_lrclib(audio or query, query=query, duration_s=duration_s)
        if not packed.get("lines") and packed.get("ground_truth_text"):
            gt_text = packed["ground_truth_text"]
            if audio and Path(audio).is_file():
                fw_model = "small" if model == "base" else model
                packed = align_with_faster_whisper(
                    audio, model_name=fw_model, language=language,
                    use_demucs=demucs, ground_truth_text=gt_text,
                )
                packed["source"] = packed.get("source") or "plain_ground_truth"
    elif faster_whisper:
        if not audio:
            raise RuntimeError("faster-whisper alignment needs a song audio path.")
        packed = align_with_faster_whisper(
            audio, model_name=("small" if model == "base" else model),
            language=language, use_demucs=demucs, ground_truth_text=gt_text,
        )
    elif whisper:
        if not audio:
            raise RuntimeError("Whisper alignment needs a song audio path.")
        packed = align_with_whisper(audio, model_name=model, language=language, ground_truth_text=gt_text)
    else:
        raise RuntimeError(
            "Pass --lyrics path.srt|path.lrc, --lrclib, --faster-whisper, or --whisper."
        )
    dest_dir = Path(out) if out else (Path(audio).parent if audio else Path(lyrics).parent)
    if dest_dir.suffix:
        dest_dir = dest_dir.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    if gt_text and not packed.get("lines"):
        (dest_dir / "ground_truth.txt").write_text(gt_text + "\n", encoding="utf-8")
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
    parser.add_argument("--faster-whisper", action="store_true", help="Run .venv faster-whisper CPU int8 word alignment")
    parser.add_argument("--demucs", action="store_true", help="Separate vocals with Demucs before faster-whisper")
    parser.add_argument("--lrclib", action="store_true", help="Fetch synced LRC (or plain + lyrics.ovh fallback) lyrics")
    parser.add_argument("--ground-truth", help="Optional plain-text ground-truth lyrics file for Whisper prompt + token alignment")
    parser.add_argument("--query", help="Optional track query override for --lrclib")
    parser.add_argument("--model", default="base", help="Whisper/faster-whisper model name (default: base; small for faster-whisper)")
    parser.add_argument("--language", help="Optional Whisper language code")
    parser.add_argument("--json", action="store_true", help="Emit only JSON on stdout")
    args = parser.parse_args()
    try:
        packed = run(
            audio=args.audio, lyrics=args.lyrics, out=args.out,
            whisper=args.whisper, faster_whisper=args.faster_whisper,
            lrclib=args.lrclib, demucs=args.demucs,
            model=args.model, language=args.language, query=args.query,
            ground_truth=args.ground_truth,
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
