"""Personal-use client for https://tsukyio.com/developers. No stored credentials."""
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

BASE = "https://tsukyio.com"
MAX_BYTES = 2 * 1024**3


def media_url(url):
    absolute = urljoin(BASE, url)
    parts = urlsplit(absolute)
    host = parts.hostname or ""
    if (parts.scheme != "https" or parts.username or parts.port not in (None, 443)
            or not (host == "tsukyio.com" or host.endswith(".tsukyio.com"))):
        raise ValueError("Unexpected media host. Use a local clip instead.")
    return absolute


class MediaRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if req.has_header("Authorization"):
            raise ValueError("Unexpected redirect from the clip API.")
        return super().redirect_request(req, fp, code, msg, headers, media_url(newurl))


def open_request(request):
    try:
        return build_opener(MediaRedirect).open(request, timeout=30)
    except HTTPError as exc:
        message = {401: "Check your personal API key.", 403: "Clip access denied.",
                   429: "Search limit reached. Try again later."}.get(exc.code, "Request failed.")
        raise ValueError(f"Tsukyio ({exc.code}): {message}") from exc
    except (URLError, OSError) as exc:
        raise ValueError("Could not reach Tsukyio. Local clips are still available.") from exc


def api(key, endpoint, payload=None):
    if not key or not key.isascii() or not key.isprintable():
        raise ValueError("Enter your personal Tsukyio key in Clip source.")
    request = Request(f"{BASE}/api/vault/{endpoint}",
                      data=None if payload is None else json.dumps(payload).encode(),
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with open_request(request) as response:
        result = json.loads(response.read(2_000_000))
    if not isinstance(result, dict) or result.get("success") is False:
        raise ValueError("Unexpected response from Tsukyio.")
    return result.get("data", result)


def search(key, title):
    title = title.strip()
    if not 1 <= len(title) <= 120:
        raise ValueError("Enter an anime title.")
    data = api(key, "search?" + urlencode({"q": title, "limit": 30}))
    results = []
    for entry in data["results"]:
        name = str(entry.get("name", ""))
        if not entry.get("id") or not name.lower().endswith((".mp4", ".mov", ".mkv", ".webm")):
            continue
        results.append({"id": str(entry["id"]), "name": name,
                        "details": str(entry.get("relPath") or entry.get("category") or "Video")})
    return results


def signed_url(key, asset_id):
    data = api(key, "download/sign", {"assetId": asset_id, "ttlSeconds": 300})
    return media_url(data["downloadUrl"])


def download(key, asset_id, approved_ids, dest):
    if asset_id not in approved_ids:
        raise ValueError("Approve this clip before downloading.")
    with open_request(Request(signed_url(key, asset_id))) as response:
        size = int(response.headers.get("Content-Length", 0))
        if size > MAX_BYTES:
            raise ValueError("This clip exceeds the 2 GB limit.")
        written = 0
        with dest.open("xb") as output:
            while block := response.read(256 * 1024):
                written += len(block)
                if written > MAX_BYTES:
                    raise ValueError("This clip exceeds the 2 GB limit.")
                output.write(block)
        if not written or (size and written != size):
            raise ValueError("Incomplete clip download. Try again.")
