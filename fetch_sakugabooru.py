"""Polite Sakugabooru MP4 downloader for Phase P1.7 Flow Engine V2.

Uses public anonymous `https://www.sakugabooru.com/post.json` (verified HTTP 200).
If BOTH `sakugabooru_login` and `sakugabooru_api_key` are set in `.env`, sends them
and ALWAYS redacts secrets from every log line and exception message.

Politeness guardrails:
  - Sequential requests only, >= 2.5s delay between every API call and download.
  - Descriptive User-Agent + exponential backoff on 429/5xx.
  - MD5 deduplication against ALL existing videos under footage/.
  - Strictly skips `mob_psycho_100` (DMCA).
  - Tags saved as JSON sidecar ONLY (weak file-level priors, never ground truth).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from src.editor import paths

API_URL = "https://www.sakugabooru.com/post.json"
USER_AGENT = "AnimeEditorPlus/1.7 (research AMV flow dataset; polite sequential fetch)"
BLOCKED_SHOWS = frozenset({"mob_psycho_100"})
MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MB cap per clip
DEFAULT_DELAY_S = 2.5

# (series_tag, list of (motion_tag, quota))
DEFAULT_PLAN = [
    ("jujutsu_kaisen", [("rotation", 2), ("background_animation", 2)]),
    ("boku_no_hero_academia", [("rotation", 2), ("camera_work", 2)]),
    ("sousou_no_frieren", [("rotation", 2), ("background_animation", 2)]),
    ("solo_leveling", [("rotation", 2), ("camera_work", 2)]),
    ("kimetsu_no_yaiba", [("rotation", 2), ("camera_work", 1)]),
    ("shingeki_no_kyojin", [("rotation", 2), ("itano_circus", 2)]),
]

_SECRET_RE = re.compile(r"(api_key|password_hash|login)=[^&\s]+", re.IGNORECASE)


def _redact(text: str) -> str:
    return _SECRET_RE.sub(r"\1=[REDACTED]", str(text or ""))


def _read_dotenv(name: str) -> str:
    env_file = ROOT / ".env"
    if not env_file.is_file():
        return ""
    try:
        for raw in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip().lower() == name.lower():
                return v.strip().strip('"').strip("'")
    except OSError:
        return ""
    return ""


def _auth_params() -> dict[str, str]:
    login = os.environ.get("SAKUGABOORU_LOGIN", "").strip() or _read_dotenv("sakugabooru_login")
    api_key = os.environ.get("SAKUGABOORU_API_KEY", "").strip() or _read_dotenv("sakugabooru_api_key")
    # Moebooru api_key requires login username alongside it; otherwise use anonymous read.
    if login and api_key:
        return {"login": login, "api_key": api_key}
    return {}


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def _existing_md5s(footage_root: Path) -> set[str]:
    md5s: set[str] = set()
    if not footage_root.is_dir():
        return md5s
    for p in footage_root.rglob("*"):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf in (".mp4", ".mov", ".mkv", ".webm", ".m4v"):
            # Sakugabooru filenames are often exact 32-hex MD5s; check sidecar or hash
            stem = p.stem.lower()
            if re.fullmatch(r"[0-9a-f]{32}", stem):
                md5s.add(stem)
            else:
                try:
                    md5s.add(_md5_file(p))
                except OSError:
                    pass
        elif suf == ".json":
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                m = str(data.get("md5") or "").strip().lower()
                if m:
                    md5s.add(m)
            except Exception:
                pass
    return md5s


def _http_get(url: str, timeout: int = 30, dest: Path | None = None, max_retries: int = 3):
    delay = 5.0
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if dest is None:
                    return resp.read()
                tmp = dest.with_suffix(dest.suffix + ".part")
                total = 0
                try:
                    with tmp.open("wb") as out:
                        while True:
                            chunk = resp.read(64 * 1024)
                            if not chunk:
                                break
                            total += len(chunk)
                            if total > MAX_FILE_BYTES + 1024 * 1024:
                                raise ValueError("Download exceeded size cap")
                            out.write(chunk)
                    tmp.replace(dest)
                except Exception:
                    tmp.unlink(missing_ok=True)
                    raise
                return total
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                print(f"    HTTP {exc.code} (backoff {delay:.0f}s)...", flush=True)
                time.sleep(delay)
                delay *= 3.0
                continue
            raise RuntimeError(f"HTTP {exc.code} for {_redact(url)}") from None
        except Exception as exc:
            if attempt < max_retries:
                print(f"    Network error ({_redact(exc)[:80]}), backoff {delay:.0f}s...", flush=True)
                time.sleep(delay)
                delay *= 3.0
                continue
            raise RuntimeError(f"Request failed: {_redact(exc)}") from None


def query_posts(tags: str, limit: int = 100, delay_s: float = DEFAULT_DELAY_S) -> list[dict]:
    params = {"tags": f"{tags} order:score", "limit": str(int(limit))}
    params.update(_auth_params())
    url = f"{API_URL}?{urllib.parse.urlencode(params)}"
    raw = _http_get(url, timeout=30)
    time.sleep(max(1.0, float(delay_s)))
    data = json.loads(raw.decode("utf-8", errors="replace"))
    return data if isinstance(data, list) else []


def fetch_batch(max_total: int = 22, delay_s: float = DEFAULT_DELAY_S, dry_run: bool = False) -> dict:
    out_root = paths.FOOTAGE / "sakugabooru"
    out_root.mkdir(parents=True, exist_ok=True)
    seen_md5 = _existing_md5s(paths.FOOTAGE)
    print(f"Indexed {len(seen_md5)} existing footage MD5s for deduplication.", flush=True)

    downloaded = []
    skipped_dup = 0
    skipped_size = 0
    skipped_ext = 0
    errors = []

    for series, tag_quotas in DEFAULT_PLAN:
        if series in BLOCKED_SHOWS:
            continue
        if len(downloaded) >= max_total:
            break
        series_dir = out_root / series
        series_dir.mkdir(parents=True, exist_ok=True)
        for motion_tag, quota in tag_quotas:
            if len(downloaded) >= max_total:
                break
            q_tags = f"{series} {motion_tag}"
            print(f"Querying '{q_tags}' (quota={quota})...", flush=True)
            try:
                posts = query_posts(q_tags, limit=40, delay_s=delay_s)
            except Exception as exc:
                msg = _redact(exc)
                print(f"  WARN query failed: {msg}", flush=True)
                errors.append({"query": q_tags, "error": msg})
                continue

            got_for_q = 0
            for post in posts:
                if got_for_q >= quota or len(downloaded) >= max_total:
                    break
                tags_str = str(post.get("tags") or "")
                if any(b in tags_str.split() for b in BLOCKED_SHOWS):
                    continue
                file_ext = str(post.get("file_ext") or "").lower()
                if file_ext != "mp4":
                    skipped_ext += 1
                    continue
                fsize = int(post.get("file_size") or 0)
                if fsize <= 0 or fsize > MAX_FILE_BYTES:
                    skipped_size += 1
                    continue
                md5 = str(post.get("md5") or "").strip().lower()
                if not md5 or md5 in seen_md5:
                    skipped_dup += 1
                    continue
                file_url = str(post.get("file_url") or "")
                post_id = int(post.get("id") or 0)
                if not file_url or not post_id:
                    continue
                dest_mp4 = series_dir / f"{post_id}.mp4"
                dest_json = series_dir / f"{post_id}.json"
                if dest_mp4.is_file():
                    seen_md5.add(md5)
                    skipped_dup += 1
                    continue
                if dry_run:
                    print(f"  [DRY] would fetch {series}/{post_id}.mp4 ({fsize/1e6:.1f} MB, score={post.get('score')})", flush=True)
                    seen_md5.add(md5)
                    got_for_q += 1
                    downloaded.append({"post_id": post_id, "series": series, "query_tag": motion_tag, "bytes": fsize, "dry": True})
                    continue
                try:
                    n_bytes = _http_get(file_url, timeout=90, dest=dest_mp4)
                    sidecar = {
                        "post_id": post_id,
                        "md5": md5,
                        "series": series,
                        "query_tag": motion_tag,
                        "score": int(post.get("score") or 0),
                        "width": int(post.get("width") or 0),
                        "height": int(post.get("height") or 0),
                        "file_size": n_bytes,
                        "source": str(post.get("source") or ""),
                        "tags": tags_str,
                        "note": "Weak file-level prior ONLY — NEVER use as sub-clip ground truth.",
                    }
                    dest_json.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
                    seen_md5.add(md5)
                    got_for_q += 1
                    downloaded.append({
                        "post_id": post_id, "series": series, "query_tag": motion_tag,
                        "score": sidecar["score"], "bytes": n_bytes, "path": str(dest_mp4),
                    })
                    print(f"  Saved {series}/{post_id}.mp4 ({n_bytes/1e6:.1f} MB, score={sidecar['score']})", flush=True)
                    time.sleep(max(1.0, float(delay_s)))
                except Exception as exc:
                    msg = _redact(exc)
                    print(f"  WARN download failed for {post_id}: {msg}", flush=True)
                    errors.append({"post_id": post_id, "error": msg})

    summary = {
        "downloaded_count": len(downloaded),
        "skipped_dup": skipped_dup,
        "skipped_size": skipped_size,
        "skipped_ext": skipped_ext,
        "errors": errors,
        "downloaded": downloaded,
        "auth_mode": "key+login" if _auth_params() else "anonymous",
    }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-total", type=int, default=22)
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY_S)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    res = fetch_batch(max_total=args.max_total, delay_s=args.delay, dry_run=args.dry_run)
    print(json.dumps({k: v for k, v in res.items() if k != "downloaded"}, indent=2))
    out_log = paths.LIBRARY / "sakugabooru_fetch_log.json"
    out_log.parent.mkdir(parents=True, exist_ok=True)
    out_log.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
