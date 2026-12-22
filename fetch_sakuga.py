"""Download a small Sakugabooru set, slowly.

python -B -S fetch_sakuga.py "yutaka_nakamura -yutapon_cubes" --count 20 --name nakamura

Posts come from the public post list. Requests wait between pages and files so
the site is not hit in a burst. Video files are saved under
Documents/animeeditorplus_projects/footage/<name>/.
"""
import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from src.editor import limits, media, paths

API = "https://www.sakugabooru.com/post.json"
AGENT = "AnimeEditorPlus/1.0 (personal AMV study)"
VIDEO = {"mp4", "webm", "mov"}
PAUSE = 3.0


def request(url, timeout=60):
    last = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code not in {420, 421, 429, 500, 503}:
                raise
            time.sleep(15 + attempt * 10)
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
            time.sleep(8 + attempt * 5)
    raise ValueError(f"Sakugabooru did not answer ({last}).")


def download_to_file(url, dest, max_bytes=45_000_000, timeout=180):
    """Stream a video download to disk in chunks so large files never sit in RAM."""
    dest = Path(dest)
    last = None
    for attempt in range(4):
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": AGENT})
            total = 0
            with urllib.request.urlopen(req, timeout=timeout) as response, tmp.open("wb") as out:
                while True:
                    chunk = response.read(64 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError("Download exceeded the file size cap.")
                    out.write(chunk)
            tmp.replace(dest)
            return total
        except urllib.error.HTTPError as exc:
            tmp.unlink(missing_ok=True)
            last = exc
            if exc.code not in {420, 421, 429, 500, 503}:
                raise
            time.sleep(15 + attempt * 10)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            tmp.unlink(missing_ok=True)
            last = exc
            time.sleep(8 + attempt * 5)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    raise ValueError(f"Sakugabooru did not answer ({last}).")


def posts(tags, page):
    query = {"limit": 100, "page": page, "tags": tags}
    url = API + "?" + urllib.parse.urlencode(query)
    data = json.loads(request(url).decode("utf-8"))
    if isinstance(data, dict):
        raise ValueError(f"Sakugabooru rejected the search ({data.get('reason', 'unknown')}).")
    return data


def known_ids(*folders):
    found = set()
    for folder in folders:
        if not folder or not folder.is_dir():
            continue
        for path in folder.glob("*.json"):
            if path.name == "manifest.json":
                continue
            if path.stem.isdigit():
                found.add(int(path.stem))
    return found


def rank(post):
    tags = set(str(post.get("tags") or "").split())
    score = (post.get("score") or 0) / 1000
    if "smears" in tags:
        score += 4
    if "impact_frames" in tags:
        score += 4
    if "fighting" in tags:
        score += 2
    if tags & {"debris", "explosions", "beams", "lightning", "sparks"}:
        score += 1.5
    if post.get("width", 0) >= 1280 and post.get("height", 0) >= 720:
        score += 6
    elif post.get("height", 0) >= 720:
        score += 3
    return score


def usable(post, skip):
    tags = set(str(post.get("tags") or "").split())
    if tags & {"genga", "production_materials"}:
        return False
    if post.get("id") in skip or post.get("rating") != "s":
        return False
    if str(post.get("file_ext") or "").lower() not in VIDEO:
        return False
    if not post.get("file_url") or post.get("width", 0) < 480 or post.get("height", 0) < 360:
        return False
    size = post.get("file_size") or 0
    return 300_000 <= size <= 45_000_000


def duration(tool, path):
    probe = Path(tool).with_name("ffprobe.exe" if str(tool).lower().endswith(".exe") else "ffprobe")
    binary = probe if probe.is_file() else tool
    if binary == tool:
        result = media.ffmpeg_run(
            [str(tool), "-hide_banner", "-i", str(path)],
            capture=True, text=True, timeout=60, check=False)
        text = result.stderr
        marker = "Duration: "
        if marker not in text:
            return 0
        stamp = text.split(marker, 1)[1].split(",", 1)[0].strip()
        hours, minutes, seconds = stamp.split(":")
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    result = media.ffmpeg_run(
        [str(binary), "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture=True, text=True, timeout=60, check=False)
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0


def sidecar(post):
    return {
        "id": post["id"],
        "tags": post.get("tags") or "",
        "source": post.get("source") or "",
        "rating": post.get("rating") or "",
        "score": post.get("score") or 0,
        "md5": post.get("md5") or "",
        "file_size": post.get("file_size") or 0,
        "file_ext": post.get("file_ext") or "",
        "width": post.get("width") or 0,
        "height": post.get("height") or 0,
        "file_url": post.get("file_url") or "",
        "preview_url": post.get("preview_url") or "",
        "post_url": f"https://www.sakugabooru.com/post/show/{post['id']}",
    }


def clean_tags(tags):
    text = " ".join(str(tags or "").split())
    if not text:
        raise ValueError("Enter at least one Sakugabooru tag.")
    if len(text) > 120:
        raise ValueError("That tag search is too long.")
    if not re.fullmatch(r"[A-Za-z0-9_:+\-., ]+", text):
        raise ValueError("Tags can use letters, numbers, and a minus to exclude.")
    return text


def clamp_count(count):
    try:
        count = int(count)
    except (TypeError, ValueError):
        raise ValueError("Choose how many clips to download.") from None
    return max(1, min(20, count))


def folder_name(tags):
    words = re.findall(r"[a-z0-9]+", str(tags or "").lower())
    return "_".join(words[:4])[:40].strip("_") or "sakuga"


def safe_name(name, tags):
    cleaned = re.sub(r"[^a-z0-9_]+", "_", str(name or "").lower()).strip("_")[:40]
    return cleaned or folder_name(tags)


def collect(tags, count=10, name="", pages=5):
    """Download up to 20 safe posts. Returns whatever was kept, including clips already on disk."""
    tags = clean_tags(tags)
    count = clamp_count(count)
    pages = max(1, min(8, int(pages or 1)))
    name = safe_name(name, tags)
    tool = media.ffmpeg()
    if not tool:
        raise ValueError("FFmpeg was not found.")
    dest = paths.FOOTAGE / name
    dest.mkdir(parents=True, exist_ok=True)
    skip = known_ids(dest, paths.FOOTAGE / "yutapon_cubes")
    found = []
    for page in range(1, pages + 1):
        batch = [post for post in posts(tags, page) if usable(post, skip)]
        found.extend(batch)
        print(f"page {page}: {len(batch)} usable", flush=True)
        if len(found) >= count or page == pages:
            break
        time.sleep(2)
    found.sort(key=rank, reverse=True)
    kept = []
    for post in found:
        if len(kept) >= count:
            break
        ext = str(post["file_ext"]).lower()
        path = dest / f"{post['id']}.{ext}"
        meta = dest / f"{post['id']}.json"
        if not path.is_file():
            print(f"get {post['id']} {post['width']}x{post['height']} {post['file_size'] // 1000}KB", flush=True)
            download_to_file(post["file_url"], path, max_bytes=45_000_000, timeout=180)
            time.sleep(PAUSE)
        seconds = duration(tool, path)
        if not 1.0 <= seconds <= 14.0:
            print(f"skip {post['id']} duration {seconds:.2f}s", flush=True)
            path.unlink(missing_ok=True)
            meta.unlink(missing_ok=True)
            continue
        meta.write_text(json.dumps(sidecar(post), indent=2), encoding="utf-8")
        kept.append({"id": post["id"], "file": path.name, "seconds": round(seconds, 2),
                     "width": post["width"], "height": post["height"], "tags": post.get("tags") or "",
                     "rating": post["rating"], "score": post.get("score") or 0, "bytes": path.stat().st_size})
        print(f"keep {post['id']} {seconds:.2f}s {post['width']}x{post['height']}", flush=True)
    if not kept:
        raise ValueError("No clips matched that search. Try a broader tag.")
    manifest = {"query": tags, "count": len(kept), "clips": kept}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"folder": str(dest), "count": len(kept), "query": tags, "name": name}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tags")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--name", default="")
    parser.add_argument("--pages", type=int, default=5)
    args = parser.parse_args()
    try:
        limits.arm()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(limits.banner(), flush=True)
    try:
        count = clamp_count(args.count)
        saved = collect(args.tags, count, args.name, args.pages)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps({"folder": saved["folder"], "count": saved["count"]}, indent=2))
    if saved["count"] < count:
        raise SystemExit(f"Only kept {saved['count']} of {count}.")


if __name__ == "__main__":
    main()
