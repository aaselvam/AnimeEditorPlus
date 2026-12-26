"""Polite Sakugabooru MP4 downloader for Phase P1.7 Flow Engine V2.

Uses public anonymous `https://www.sakugabooru.com/post.json` (verified HTTP 200).
If BOTH `sakugabooru_login` and `sakugabooru_api_key` are set in `.env`, sends them
and ALWAYS redacts secrets from every log line and exception message.

Politeness guardrails:
  - Sequential requests only, >= 2.8s delay between every API call and download.
  - Descriptive User-Agent + exponential backoff on 429/5xx.
  - MD5 deduplication against ALL existing videos under footage/.
  - Strictly skips ``mob_psycho`` (substring match, DMCA) and ``genga``,
    ``production_materials``, ``storyboard`` client-side (keeping query URLs <= 4 tags
    to avoid Moebooru HTTP 500s).
  - Tags saved as JSON sidecar ONLY (weak file-level priors, never ground truth).
  - Optional ``--index-v3`` hook invokes ``index_shots_v3.py --files ... --append --child``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from src.editor import paths

API_URL = "https://www.sakugabooru.com/post.json"
USER_AGENT = "AnimeEditorPlus/3.0 (research AMV ShotGraph V3 dataset; polite sequential fetch)"
BLOCKED_SUBSTRINGS = ("mob_psycho",)
BLOCKED_TAGS = frozenset({"genga", "production_materials", "storyboard"})
MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MB cap per clip
DEFAULT_DELAY_S = 2.8
MIN_DELAY_S = 2.8

# Verified live Moebooru queries (<= 4 tags per request URL to avoid HTTP 500).
# Tuple: (bucket_folder, query_tags, quota)
DEFAULT_PLAN = [
    ("impact_bw", "impact_frames black_and_white fighting", 2),
    ("impact_chansard", "impact_frames vincent_chansard", 2),
    ("fighting_sparks", "fighting sparks rotation", 2),
    ("kimetsu_no_yaiba", "kimetsu_no_yaiba_series fighting sparks", 2),
    ("jujutsu_kaisen", "jujutsu_kaisen_season_2 fighting smears", 2),
    ("chainsaw_man", "chainsaw_man_series fighting smears", 2),
    ("kutsuna_lightning", "kutsuna_lightning fighting", 2),
    ("sousou_no_frieren", "sousou_no_frieren_series beams effects", 2),
    ("3d_background", "3d_background fighting running", 2),
    ("kanada_flare", "kanada_light_flare impact_frames", 2),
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
    tag_list = [t for t in str(tags or "").split() if t]
    if len(tag_list) > 5:
        raise ValueError(f"Refusing Moebooru query with {len(tag_list)} tags (max 5 to avoid HTTP 500): {tags}")
    params = {"tags": f"{' '.join(tag_list)} order:score", "limit": str(int(limit))}
    params.update(_auth_params())
    url = f"{API_URL}?{urllib.parse.urlencode(params)}"
    raw = _http_get(url, timeout=30)
    time.sleep(max(MIN_DELAY_S, float(delay_s)))
    data = json.loads(raw.decode("utf-8", errors="replace"))
    return data if isinstance(data, list) else []


def _is_blocked_post(tags_str: str) -> bool:
    low = str(tags_str or "").lower()
    if any(sub in low for sub in BLOCKED_SUBSTRINGS):
        return True
    toks = set(low.split())
    return bool(toks & BLOCKED_TAGS)


def _run_index_v3(paths_list: list[str]) -> dict:
    if not paths_list:
        return {"ok": True, "skipped": True}
    script = ROOT / "index_shots_v3.py"
    if not script.is_file():
        return {"ok": False, "error": f"Missing {script}"}
    cmd = [sys.executable, str(script), "--files", *paths_list, "--append", "--child", "--json"]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        return {"ok": False, "returncode": done.returncode, "stderr": (done.stderr or "")[-600:]}
    try:
        return json.loads((done.stdout or "").strip().splitlines()[-1])
    except Exception:
        return {"ok": True, "raw": (done.stdout or "")[-400:]}


def fetch_batch(
    max_total: int = 20,
    delay_s: float = DEFAULT_DELAY_S,
    dry_run: bool = False,
    index_v3: bool = False,
    dest_dir: str | Path | None = None,
    plan: list[tuple[str, str, int]] | None = None,
    flat_dest: bool = False,
) -> dict:
    delay_s = max(MIN_DELAY_S, float(delay_s))
    out_root = Path(dest_dir) if dest_dir else (paths.FOOTAGE / "sakugabooru")
    out_root.mkdir(parents=True, exist_ok=True)
    active_plan = plan if plan is not None else DEFAULT_PLAN
    seen_md5 = _existing_md5s(paths.FOOTAGE)
    print(f"Indexed {len(seen_md5)} existing footage MD5s for deduplication.", flush=True)

    downloaded = []
    skipped_dup = 0
    skipped_size = 0
    skipped_ext = 0
    skipped_blocked = 0
    errors = []

    for bucket, q_tags, quota in active_plan:
        if len(downloaded) >= max_total:
            break
        bucket_dir = out_root if flat_dest else (out_root / bucket)
        bucket_dir.mkdir(parents=True, exist_ok=True)
        print(f"Querying '{q_tags}' -> {bucket_dir.name}/ (quota={quota})...", flush=True)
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
            if _is_blocked_post(tags_str):
                skipped_blocked += 1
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
            dest_mp4 = bucket_dir / f"{post_id}.mp4"
            dest_json = bucket_dir / f"{post_id}.json"
            if dest_mp4.is_file():
                seen_md5.add(md5)
                skipped_dup += 1
                continue
            if dry_run:
                print(f"  [DRY] would fetch {bucket}/{post_id}.mp4 ({fsize/1e6:.1f} MB, score={post.get('score')})", flush=True)
                seen_md5.add(md5)
                got_for_q += 1
                downloaded.append({"post_id": post_id, "bucket": bucket, "query_tag": q_tags, "bytes": fsize, "dry": True})
                continue
            try:
                n_bytes = _http_get(file_url, timeout=90, dest=dest_mp4)
                sidecar = {
                    "post_id": post_id,
                    "md5": md5,
                    "series": bucket,
                    "query_tag": q_tags,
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
                    "post_id": post_id, "bucket": bucket, "query_tag": q_tags,
                    "score": sidecar["score"], "bytes": n_bytes, "path": str(dest_mp4),
                })
                print(f"  Saved {bucket}/{post_id}.mp4 ({n_bytes/1e6:.1f} MB, score={sidecar['score']})", flush=True)
                time.sleep(max(MIN_DELAY_S, float(delay_s)))
            except Exception as exc:
                msg = _redact(exc)
                print(f"  WARN download failed for {post_id}: {msg}", flush=True)
                errors.append({"post_id": post_id, "error": msg})

    index_result = None
    if index_v3 and not dry_run:
        new_paths = [d["path"] for d in downloaded if d.get("path")]
        if new_paths:
            print(f"Indexing {len(new_paths)} new clip(s) into ShotGraph V3...", flush=True)
            index_result = _run_index_v3(new_paths)

    summary = {
        "downloaded_count": len(downloaded),
        "skipped_dup": skipped_dup,
        "skipped_size": skipped_size,
        "skipped_ext": skipped_ext,
        "skipped_blocked": skipped_blocked,
        "errors": errors,
        "downloaded": downloaded,
        "index_v3": index_result,
        "auth_mode": "key+login" if _auth_params() else "anonymous",
    }
    return summary


def _parse_plan_arg(tags_arg: str | None, plan_json: str | None, default_quota: int = 5) -> list[tuple[str, str, int]] | None:
    if plan_json:
        p = Path(plan_json)
        raw = p.read_text(encoding="utf-8") if p.is_file() else plan_json
        items = json.loads(raw)
        out = []
        for entry in items:
            if isinstance(entry, dict):
                q = str(entry["tags"]).strip()
                b = str(entry.get("bucket") or q.replace(" ", "_"))
                quota = int(entry.get("quota") or default_quota)
            else:
                b, q, quota = str(entry[0]), str(entry[1]), int(entry[2])
            if len([t for t in q.split() if t]) > 4:
                raise ValueError(f"Query exceeds 4 tags (Moebooru HTTP 500 guard): {q}")
            out.append((b, q, quota))
        return out
    if tags_arg:
        out = []
        for part in tags_arg.split(","):
            q = " ".join(part.split()).strip()
            if not q:
                continue
            if len(q.split()) > 4:
                raise ValueError(f"Query exceeds 4 tags (Moebooru HTTP 500 guard): {q}")
            out.append((q.replace(" ", "_"), q, int(default_quota)))
        return out
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-total", type=int, default=20)
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY_S)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--index-v3", action="store_true", help="Append newly fetched clips to library/shots_v3/.")
    parser.add_argument("--dest-dir", default=None, help="Optional output directory override.")
    parser.add_argument("--flat-dest", action="store_true", help="Save directly into --dest-dir without bucket subdirs.")
    parser.add_argument("--tags", default=None, help="Comma-separated Moebooru queries (<=4 tags each).")
    parser.add_argument("--plan-json", default=None, help="JSON string or file of [[bucket, tags, quota], ...].")
    parser.add_argument("--per-query-quota", type=int, default=5, help="Default quota per --tags query.")
    args = parser.parse_args()
    custom_plan = _parse_plan_arg(args.tags, args.plan_json, default_quota=args.per_query_quota)
    res = fetch_batch(
        max_total=args.max_total,
        delay_s=args.delay,
        dry_run=args.dry_run,
        index_v3=args.index_v3,
        dest_dir=args.dest_dir,
        plan=custom_plan,
        flat_dest=args.flat_dest,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "downloaded"}, indent=2))
    out_log = paths.LIBRARY / "sakugabooru_fetch_log.json"
    out_log.parent.mkdir(parents=True, exist_ok=True)
    out_log.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
