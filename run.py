"""Local-only companion launcher. No network requests on startup."""
import json
import math
import os
import secrets
import subprocess
import threading
import wave
import webbrowser
from array import array
from dataclasses import replace
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from src.editor import audio, library, media
from src.editor.director import direct
from src.editor.edit import assemble
from src.editor.render import render
from src.resolve.xml import export

ROOT = Path(__file__).resolve().parent
UI = ROOT / "src" / "app"
OUT = Path.home() / "Documents" / "animeeditorplus_projects"
MAX_CLIP = 2 * 1024**3
STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8")}


def uid():
    return secrets.token_hex(10)


def pick_folder():
    """Native Windows folder dialog, so clips are read in place instead of uploaded."""
    script = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
              "Add-Type -AssemblyName System.Windows.Forms;"
              "$d=New-Object System.Windows.Forms.FolderBrowserDialog;"
              "$d.Description='Choose the folder with your clips';"
              "$o=New-Object System.Windows.Forms.Form -Property @{TopMost=$true};"
              "if($d.ShowDialog($o) -eq 'OK'){[Console]::Out.Write($d.SelectedPath)}")
    try:
        done = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", script],
                              capture_output=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Could not open the folder picker.") from exc
    return done.stdout.decode("utf-8", "replace").strip()


def next_cut(folder, stem="edit"):
    folder.mkdir(parents=True, exist_ok=True)
    version = 1
    while (folder / f"{stem}_{version}.mp4").exists():
        version += 1
    return folder / f"{stem}_{version}.mp4"


class Project:
    def __init__(self, directory, master=None):
        self.directory = directory
        self.master = Path(master) if master else directory
        self.clips = {}
        self.thumbs = {}
        self.analysis = None
        self.last_export = None
        self.last_video = None
        self.lock = threading.Lock()
        self.library = self.master / "_library"

    def analyze(self, raw):
        samples = array("f", raw)
        info = audio.analyze(samples)
        length = len(samples) / audio.RATE
        self.analysis = dict(info, length=length, id=uid())
        return {**self.analysis, "starts": {
            seconds: audio.suggest(info["beats"], length, seconds) for seconds in range(15, 61)}}

    def register(self, name, clip, entry=None):
        code = uid()
        self.clips[code] = clip
        entry = entry or {}
        thumb = Path(entry["thumb"]) if entry.get("thumb") else None
        if thumb and thumb.is_file():
            self.thumbs[code] = thumb
        return {"id": code, "name": name, "width": clip.width, "height": clip.height,
                "seconds": clip.frames / clip.fps, "fps": round(clip.fps, 3),
                "description": entry.get("description", ""),
                "motion": entry.get("motion", 0),
                "thumb": f"/thumb/{code}" if code in self.thumbs else ""}

    def add(self, name, write, allow_low=False):
        code = uid()
        folder = self.directory / "media"
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / f"{code}.mp4"
        try:
            write(path)
            clip, entry = library.admit(path, allow_low, self.library)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return self.register(name, clip, entry)

    def scan(self, folder, allow_low=False):
        """Use clips where they live. Only formats that need conversion are copied to the cache."""
        folder = Path(folder)
        if not folder.is_dir():
            raise ValueError("Choose an existing folder of clips.")
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in media.VIDEO)
        if not files:
            raise ValueError("No videos found in that folder.")
        known = {clip.path.resolve() for clip in self.clips.values()}
        clips, issues = [], []
        for path in files:
            try:
                clip, entry = library.admit(path, allow_low, self.library)
                source = Path(entry["source"]).resolve()
                if clip.path.resolve() not in known and source not in known:
                    clips.append(self.register(path.name, clip, entry))
                    known.add(clip.path.resolve())
                    known.add(source)
            except ValueError as exc:
                issues.append(f"{path.name}: {exc}")
        return {"folder": str(folder), "clips": clips, "issues": issues}

    def action(self, route, data):
        if route == "/folder" and self.last_export:
            os.startfile(str(self.last_video.parent if self.last_video else self.last_export.parent))
            return {}
        if route == "/pick":
            folder = data.get("path") or pick_folder()
            if not folder:
                return {"folder": "", "clips": [], "issues": []}
            return self.scan(folder, bool(data.get("low")))
        raise ValueError("Unknown operation.")

    def generate(self, options, pcm):
        track = self.analysis
        if not track or options["track"] != track["id"]:
            raise ValueError("Reselect your song to refresh its beat analysis.")
        seconds, start = int(options["duration"]), float(options["start"])
        if (not 15 <= seconds <= 60 or not 0 <= start <= track["length"] - seconds + .001
                or len(pcm) != seconds * 48000 * 4):
            raise ValueError("Choose a valid song section.")
        clips = []
        for code, motion in options["clips"].items():
            if code not in self.clips or not math.isfinite(motion):
                raise ValueError("Reselect your footage.")
            clips.append(replace(self.clips[code], motion=motion))
        mode = options["mode"]
        dest = self.directory / f"edit-{uid()[:8]}"
        dest.mkdir(parents=True)
        music = dest / "song.wav"
        with wave.open(str(music), "wb") as output:
            output.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
            output.writeframes(pcm)
        if media.can_render() and mode != "off":
            plan, report = direct(media.ffmpeg(), clips, track["beats"], seconds, start, dest)
            timeline, video, shots = render(dest, clips, plan, music, seconds,
                                            f"AnimeEditor+ • {seconds}s • {dest.name}")
            finished = next_cut(self.master / "edits")
            finished.write_bytes(video.read_bytes())
            (dest / "director.json").write_text(json.dumps({
                "source": report["source"], "error": report["error"],
                "effects": sorted({item["effect"] for item in plan}),
                "transitions": sorted({item["transition"] for item in plan}),
                "joins": report.get("joins", [])[:12],
                "output": str(finished),
            }, indent=2), encoding="utf-8")
            self.last_export = finished
            self.last_video = finished
            return {"path": str(finished), "video": str(finished), "shots": len(shots),
                    "punches": sum(item["effect"] != "none" for item in plan),
                    "director": report["source"],
                    "transitions": sorted({item["transition"] for item in plan})}
        shots = assemble(clips, track["beats"], start, seconds, mode != "off")
        punches = sum(s.punch for s in shots)
        if mode == "bake":
            if not media.converters():
                raise ValueError("Baked effects require the optional FFmpeg tools.")
            shots = [media.bake(s, dest / f"impact-{i}.mp4") if s.punch else s
                     for i, s in enumerate(shots)]
        timeline = dest / "AnimeEditorPlus.xml"
        export(timeline, shots, music, f"AnimeEditor+ • {seconds}s • {dest.name}")
        self.last_export = timeline
        self.last_video = None
        return {"path": str(timeline), "shots": len(shots), "punches": punches}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Never log media URLs or request details.

    def valid_host(self):
        return self.headers.get("Host") == self.server.address

    def reply(self, body, kind="application/json", status=200):
        if not isinstance(body, bytes):
            body = json.dumps(body, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; "
                         "media-src 'self' blob:; "
                         "img-src 'self' data:; style-src 'self' 'unsafe-inline'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self.valid_host():
            return self.send_error(403)
        route = urlsplit(self.path).path
        if route.startswith("/media/"):
            clip = self.server.project.clips.get(route[7:])
            if clip:
                return self.stream(clip.path)
        if route.startswith("/thumb/"):
            thumb = self.server.project.thumbs.get(route[7:])
            if thumb and thumb.is_file():
                return self.reply(thumb.read_bytes(), "image/jpeg")
        if route == "/preview" and self.server.project.last_video:
            return self.stream(self.server.project.last_video)
        if route not in STATIC:
            return self.send_error(404)
        file, kind = STATIC[route]
        content = (UI / file).read_bytes()
        if route == "/":
            content = content.replace(b"__TOKEN__", self.server.token.encode())
            content = content.replace(b"__TOOLS__", b"yes" if media.converters() else b"no")
        self.reply(content, kind)

    def stream(self, path):
        size = path.stat().st_size
        header = self.headers.get("Range")
        start, end = 0, size - 1
        if header:
            try:
                first, last = header.removeprefix("bytes=").split("-")
                start = int(first) if first else max(0, size - int(last))
                if first and last:
                    end = min(end, int(last))
                if not 0 <= start <= end:
                    raise ValueError
            except ValueError:
                return self.send_error(416)
        self.send_response(206 if header else 200)
        if header:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        try:
            with path.open("rb") as stream:
                stream.seek(start)
                while stream.tell() <= end:
                    block = stream.read(min(256 * 1024, end - stream.tell() + 1))
                    if not block:
                        break
                    self.wfile.write(block)
        except ConnectionError:
            pass  # Normal when seeking or closing a preview.

    def upload(self, path, size):
        with path.open("xb") as output:
            while size:
                block = self.rfile.read(min(256 * 1024, size))
                if not block:
                    raise ValueError("Upload interrupted.")
                size -= len(block)
                output.write(block)

    def do_POST(self):
        if not self.valid_host() or self.headers.get("X-Session") != self.server.token:
            return self.send_error(403)
        project = self.server.project
        if not project.lock.acquire(blocking=False):
            return self.reply({"error": "Another operation is running. Please wait."}, status=409)
        try:
            size = int(self.headers.get("Content-Length", -1))
            limit = {"/clip": MAX_CLIP, "/analyze": 48000 * 1200,
                     "/export": 48000 * 4 * 60}.get(self.path, 100000)
            if not 0 < size <= limit:
                raise ValueError("File is empty or too large (20 min audio / 2 GB video).")
            if self.path == "/clip":
                name = unquote(self.headers["X-Name"])[:200]
                result = project.add(name, lambda p: self.upload(p, size),
                                     self.headers.get("X-Low") == "1")
            elif self.path == "/analyze":
                result = project.analyze(self.rfile.read(size))
            elif self.path == "/export":
                result = project.generate(json.loads(self.headers["X-Edit"]), self.rfile.read(size))
            else:
                result = project.action(self.path, json.loads(self.rfile.read(size)))
            self.reply(result)
        except ValueError as exc:
            self.reply({"error": str(exc)}, status=400)
        except (TypeError, KeyError, IndexError, AttributeError):
            self.reply({"error": "Unexpected data. Refresh the source and try again."}, status=400)
        except OSError:
            self.reply({"error": "Could not read or write media. Check disk space and connectivity."}, status=500)
        finally:
            project.lock.release()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    folder = OUT / "_work" / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uid()[:6])
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.address = f"127.0.0.1:{server.server_port}"
        server.token = secrets.token_hex(32)
        server.project = Project(folder, OUT)
        url = f"http://{server.address}/"
        print(f"AnimeEditor+ is ready: {url}\nKeep this window open. Press Ctrl+C to stop.")
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
