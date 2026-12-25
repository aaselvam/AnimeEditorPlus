"""Local-only companion launcher. No network requests on startup."""
import json
import math
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
import wave
import webbrowser
from array import array
from dataclasses import replace
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from src.editor import audio, edits_store, embed, features, finishing, fonts, interpolate, library, limits, media, paths, subclips_store
from src.editor.director import direct, release_track_samples
from src.editor.judge import review
from src.editor.looks import STYLE_LOOK, STYLES
from src.editor.render import render

ROOT = Path(__file__).resolve().parent
UI = ROOT / "src" / "app"
OUT = paths.ROOT
MAX_CLIP = 2 * 1024**3
STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8")}


def uid():
    return secrets.token_hex(10)


def _gui_creationflags(breakaway=True):
    """Hide helper consoles and, when allowed, keep GUI apps out of the Job Object."""
    if os.name != "nt":
        return 0
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if breakaway:
        flags |= getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)
    return flags


def open_browser(url):
    """Open the companion UI without attaching Chrome/Edge to run.py's Job Object."""
    if os.name == "nt":
        try:
            subprocess.Popen(
                ["rundll32.exe", "url.dll,FileProtocolHandler", str(url)],
                creationflags=_gui_creationflags(True),
            )
            return
        except OSError:
            pass
    webbrowser.open(url)


def open_folder(path):
    """Open a folder in Explorer without attaching it to run.py's Job Object."""
    path = str(path)
    if os.name == "nt":
        try:
            subprocess.Popen(
                ["explorer.exe", path],
                creationflags=_gui_creationflags(True),
            )
            return
        except OSError:
            os.startfile(path)
            return
    os.startfile(path)


def focus_dialog(titles, timeout=3):
    """Bring a native picker in front of the browser. Background Python cannot rely on TopMost alone."""
    if os.name != "nt":
        return
    import ctypes
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    deadline = time.time() + timeout
    names = (titles,) if isinstance(titles, str) else tuple(titles)
    while time.time() < deadline:
        hwnd = 0
        for title in names:
            hwnd = user32.FindWindowW(None, title)
            if hwnd:
                break
        if hwnd:
            foreground = user32.GetForegroundWindow()
            current = kernel32.GetCurrentThreadId()
            fg_thread = user32.GetWindowThreadProcessId(foreground, None)
            target_thread = user32.GetWindowThreadProcessId(hwnd, None)
            user32.AttachThreadInput(current, fg_thread, True)
            user32.AttachThreadInput(current, target_thread, True)
            user32.ShowWindow(hwnd, 9)
            user32.BringWindowToTop(hwnd)
            user32.SetWindowPos(hwnd, -1, 120, 120, 0, 0, 0x0001 | 0x0040)
            user32.SetForegroundWindow(hwnd)
            user32.AttachThreadInput(current, fg_thread, False)
            user32.AttachThreadInput(current, target_thread, False)
            return
        time.sleep(0.05)


def run_dialog(script, titles, error):
    command = ["powershell", "-NoProfile", "-STA", "-Command", script]
    pipes = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
    try:
        if os.name == "nt":
            try:
                proc = subprocess.Popen(
                    command, creationflags=_gui_creationflags(True), **pipes)
            except PermissionError:
                proc = subprocess.Popen(
                    command, creationflags=_gui_creationflags(False), **pipes)
            except OSError as exc:
                if getattr(exc, "winerror", None) != 5:
                    raise
                proc = subprocess.Popen(
                    command, creationflags=_gui_creationflags(False), **pipes)
        else:
            proc = subprocess.Popen(command, **pipes)
    except OSError as exc:
        raise ValueError(f"{error} {exc}") from exc
    focus_dialog(titles)
    try:
        stdout, stderr = proc.communicate(timeout=600)
    except subprocess.TimeoutExpired as exc:
        proc.kill()
        raise ValueError(error) from exc
    if proc.returncode:
        detail = stderr.decode("utf-8", "replace").strip() or stdout.decode("utf-8", "replace").strip()
        raise ValueError(detail or error)
    return stdout.decode("utf-8", "replace").strip()


def pick_folder():
    """Native Windows folder dialog, so clips are read in place instead of uploaded."""
    script = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
              "Add-Type -AssemblyName System.Windows.Forms;"
              "$d=New-Object System.Windows.Forms.FolderBrowserDialog;"
              "$d.Description='Choose the folder with your clips';"
              "$o=New-Object System.Windows.Forms.Form -Property @{TopMost=$true};"
              "if($d.ShowDialog($o) -eq 'OK'){[Console]::Out.Write($d.SelectedPath)}")
    return run_dialog(script, ("Browse For Folder", "Choose the folder with your clips"),
                      "Could not open the folder picker.")


def pick_song():
    """Native Windows file dialog that starts in the project audio folder."""
    folder = paths.AUDIO
    folder.mkdir(parents=True, exist_ok=True)
    start = str(folder).replace("'", "''")
    script = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
              "Add-Type -AssemblyName System.Windows.Forms;"
              "$d=New-Object System.Windows.Forms.OpenFileDialog;"
              "$d.Title='Choose a song';"
              f"$d.InitialDirectory='{start}';"
              "$d.Filter='Audio files|*.mp3;*.wav;*.m4a;*.flac;*.ogg;*.opus;*.aac;*.wma;*.webm|All files|*.*';"
              "$d.Multiselect=$false;"
              "$o=New-Object System.Windows.Forms.Form -Property @{TopMost=$true};"
              "if($d.ShowDialog($o) -eq 'OK'){[Console]::Out.Write($d.FileName)}")
    return run_dialog(script, "Choose a song", "Could not open the song picker.")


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
        self.song_path = None
        self.last_export = None
        self.last_video = None
        self.lock = threading.Lock()
        self.library = self.master / "library"
        self.idents = set()
        self.labels = set()
        self.entries = {}

    def footage_root(self):
        master = Path(self.master).resolve()
        if master == paths.ROOT.resolve():
            return paths.FOOTAGE
        return master / "footage"

    def uploads_root(self):
        master = Path(self.master).resolve()
        if master == paths.ROOT.resolve():
            return paths.UPLOADS
        return master / "uploads"

    def edits_root(self, active_features=None):
        master = Path(self.master).resolve()
        if master == paths.ROOT.resolve():
            return features.resolve_edits_dir(active_features)
        return master / "edits"

    def rebuild_known(self):
        self.idents = set()
        self.labels = set()
        for code, clip in self.clips.items():
            entry = self.entries.get(code) or {}
            self.remember(entry.get("name") or Path(clip.path).name, clip, entry)

    def analyze(self, raw):
        samples = array("f", raw)
        info = audio.analyze(samples)
        info.pop("pulse_envelope", None)
        length = len(samples) / audio.RATE
        self.analysis = dict(info, length=length, id=uid())
        return {**self.analysis, "starts": {
            seconds: audio.suggest(info["beats"], length, seconds) for seconds in range(15, 61)}}

    def remember(self, name, clip, entry=None):
        entry = entry or {}
        mark = entry.get("fingerprint") or (library.fingerprint(clip.path) if Path(clip.path).is_file() else "")
        label = (name or entry.get("name") or Path(clip.path).name).lower()
        size = entry.get("size") or (Path(clip.path).stat().st_size if Path(clip.path).is_file() else 0)
        self.idents.update({mark, str(Path(clip.path).resolve())})
        if entry.get("source"):
            self.idents.add(str(Path(entry["source"]).resolve()))
        for alias in entry.get("aliases") or []:
            self.idents.add(str(Path(alias).resolve()))
        self.labels.add((label, size))

    def known_clip(self, path, name=None, entry=None):
        path = Path(path)
        mark = (entry or {}).get("fingerprint")
        if not mark and path.is_file():
            mark = library.fingerprint(path)
        label = (name or path.name).lower()
        size = path.stat().st_size if path.is_file() else 0
        return (mark and mark in self.idents) or str(path.resolve()) in self.idents or (label, size) in self.labels

    def register(self, name, clip, entry=None):
        code = uid()
        self.clips[code] = clip
        entry = entry or {}
        thumb = Path(entry["thumb"]) if entry.get("thumb") else None
        if thumb and thumb.is_file():
            self.thumbs[code] = thumb
        self.remember(name, clip, entry)
        self.entries[code] = entry
        source_path = entry.get("source") or clip.path
        sc_status = subclips_store.parent_status(clip.path, source_path, self.library)
        legacy_ok = embed.has_fresh_embedding(source_path, clip.path, self.library)
        row = {"id": code, "name": name, "width": clip.width, "height": clip.height,
               "seconds": clip.frames / clip.fps, "fps": round(clip.fps, 3),
               "description": entry.get("description", ""),
               "motion": entry.get("motion", 0),
               "thumb": f"/thumb/{code}" if code in self.thumbs else "",
               "library": entry.get("id") or "",
               "folder": library.group_label(entry, self.footage_root()) if entry else "Uploads",
               "ready_state": sc_status["ready_state"],
               "subclip_total": sc_status["subclip_total"],
               "subclip_flow_count": sc_status["subclip_flow_count"],
               "vitb16_ready": sc_status["vitb16_ready"],
               "siglip_ready": sc_status["siglip_ready"],
               "legacy_embedded": legacy_ok,
               "embedded": bool(sc_status["ready_state"] == "ready")}
        if entry.get("reused"):
            row["cached"] = True
        return row

    def add(self, name, write, allow_low=False):
        code = uid()
        folder = self.directory / "media"
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / f"{code}.mp4"
        stored = None
        try:
            write(path)
            if self.known_clip(path, name):
                raise ValueError("This clip is already added.")
            stored = library.bind_source(path, name, self.footage_root(), self.uploads_root())
            clip, entry = library.admit(stored, allow_low, self.library, name)
            entry = library.attach_footage(self.library, entry, self.footage_root())
            if Path(entry.get("prepared") or "").is_file():
                clip, entry = library.reuse(entry, allow_low)
            if self.known_clip(clip.path, entry.get("name") or name, entry):
                raise ValueError("This clip is already added.")
        except Exception:
            path.unlink(missing_ok=True)
            if stored and library.under(stored, self.uploads_root()) and Path(stored).is_file():
                if not library.lookup(stored, self.library):
                    Path(stored).unlink(missing_ok=True)
            raise
        path.unlink(missing_ok=True)
        return self.register(name, clip, entry)

    def scan(self, folder, allow_low=False):
        """Use clips where they live. Only formats that need conversion are copied to the cache."""
        folder = Path(folder)
        if not folder.is_dir():
            raise ValueError("Choose an existing folder of clips.")
        files = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in media.VIDEO),
                       key=lambda path: (library.hashed_name(path.name), path.name.lower()))
        if not files:
            raise ValueError("No videos found in that folder.")
        clips, issues, skipped = [], [], 0
        for path in files:
            try:
                if self.known_clip(path, path.name):
                    entry = library.lookup(path, self.library)
                    if entry:
                        library.attach_footage(self.library, entry, self.footage_root())
                    skipped += 1
                    continue
                clip, entry = library.admit(path, allow_low, self.library, path.name)
                entry = library.attach_footage(self.library, entry, self.footage_root())
                if Path(entry.get("prepared") or "").is_file():
                    clip, entry = library.reuse(entry, allow_low)
                if self.known_clip(path, path.name, entry) or self.known_clip(clip.path, entry.get("name"), entry):
                    skipped += 1
                    continue
                clips.append(self.register(entry.get("name") or path.name, clip, entry))
            except ValueError as exc:
                issues.append(f"{path.name}: {exc}")
        return {"folder": str(folder), "clips": clips, "issues": issues, "skipped": skipped}

    def load_ready(self):
        """Add clips that already have a description and a playable file. Do not describe or encode them."""
        found, skipped, issues = [], 0, []
        library.stabilize(self.library, self.footage_root(), self.uploads_root())
        entries, reasons = library.ready_report(self.library, self.footage_root())
        issues.extend(reasons)
        for entry in entries:
            label = entry.get("name") or Path(entry.get("source") or "clip").name
            media_file = entry.get("prepared") or entry.get("source") or ""
            if self.known_clip(media_file, label, entry):
                skipped += 1
                continue
            try:
                clip, stored = library.reuse(entry, True)
            except ValueError as exc:
                issues.append(f"{label}: {exc}")
                continue
            row = self.register(label, clip, stored)
            row["cached"] = True
            found.append(row)
        if not found and not skipped and not issues:
            issues.append("No described clips are in the library yet.")
        return {"folder": "library", "clips": found, "issues": issues, "skipped": skipped}

    def delete_clips(self, ids):
        """Drop loaded clips and erase their owned files, library caches, and sidecars."""
        if not isinstance(ids, list) or not ids:
            raise ValueError("Choose clips to delete.")
        deleted, kept, missing = [], [], []
        for code in ids:
            code = str(code)
            clip = self.clips.get(code)
            if clip is None:
                missing.append(code)
                continue
            entry = self.entries.get(code) or library.lookup(clip.path, self.library) or {}
            ident = entry.get("id")
            self.clips.pop(code, None)
            self.thumbs.pop(code, None)
            self.entries.pop(code, None)
            if ident:
                result = library.forget(
                    self.library, ident, owned=(self.master, self.directory),
                    footage=self.footage_root(), extra=(clip.path,))
                kept.extend(result.get("kept") or [])
                deleted.append({"id": code, "name": result.get("name") or Path(clip.path).name,
                                "library": ident})
            else:
                path = Path(clip.path)
                if path.is_file() and library.under(path, self.master):
                    path.unlink()
                deleted.append({"id": code, "name": Path(clip.path).name, "library": ""})
        self.rebuild_known()
        if not deleted:
            raise ValueError("Those clips are not loaded.")
        return {"deleted": deleted, "kept": kept, "missing": missing}

    def list_edits(self):
        return edits_store.list_edits(self.master, extra_work_roots=(self.directory,))

    def edit_media_path(self, name):
        try:
            candidate = edits_store._safe_edit_path(self.master, unquote(name))
        except ValueError:
            return None
        return candidate if candidate.is_file() else None

    def delete_edit(self, data):
        name = data.get("name")
        delete_video = bool(data.get("delete_video", True))
        delete_work = bool(data.get("delete_work", True))
        delete_interp = bool(data.get("delete_interp", True))
        if not (delete_video or delete_work or delete_interp):
            raise ValueError("Choose at least one item to delete.")
        result = edits_store.delete_edit(
            self.master, name,
            delete_video=delete_video,
            delete_work=delete_work,
            delete_interp=delete_interp,
            extra_work_roots=(self.directory,),
        )
        if delete_video and self.last_video and Path(self.last_video).name == result["name"]:
            self.last_video = None
            self.last_export = None
        return result

    def clear_interp_cache(self):
        return edits_store.clear_interp_cache(self.master)

    def list_subclips(self):
        return subclips_store.list_subclips(self.library)

    def subclip_media_path(self, subclip_id):
        return subclips_store.resolve_subclip_media(self.library, unquote(subclip_id))

    def index_subclips(self, data):
        ids = data.get("ids") or []
        raw_files = data.get("files") or []
        skip_siglip = bool(data.get("skip_siglip", False))
        file_paths = []
        requested_codes = []
        seen = set()
        for raw_id in ids:
            code = str(raw_id)
            clip = self.clips.get(code)
            if clip is None:
                continue
            entry = self.entries.get(code) or {}
            source = Path(entry.get("source") or clip.path)
            if not source.is_file():
                source = Path(clip.path)
            if not source.is_file():
                continue
            rp = str(source.resolve())
            if rp not in seen:
                file_paths.append(rp)
                seen.add(rp)
            requested_codes.append(code)
        for rf in raw_files:
            p = Path(rf)
            if p.is_file():
                rp = str(p.resolve())
                if rp not in seen:
                    file_paths.append(rp)
                    seen.add(rp)
        if not file_paths:
            raise ValueError("None of the selected clips are available on disk.")

        venv_py = ROOT / ".venv" / "Scripts" / "python.exe"
        py_exe = str(venv_py) if venv_py.is_file() else sys.executable
        idx_path = self.library / "subclips_index.json"
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0) if os.name == "nt" else 0

        def _run_child(cmd, label):
            try:
                try:
                    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1800, creationflags=breakaway)
                except PermissionError:
                    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1800)
            except subprocess.TimeoutExpired as exc:
                raise ValueError(f"{label} timed out.") from exc
            except OSError as exc:
                raise ValueError(f"Could not start {label}: {exc}") from exc
            if proc.returncode != 0:
                lines = (proc.stderr or proc.stdout or "").strip().splitlines()
                raise ValueError(lines[-1] if lines else f"{label} failed.")
            try:
                return json.loads((proc.stdout or "").strip() or "{}")
            except json.JSONDecodeError:
                return {"ok": True, "raw": (proc.stdout or "")[-200:]}

        ext_cmd = [
            py_exe, str(ROOT / "extract_flow_clips.py"),
            "--child", "--append", "--json",
            "--out", str(idx_path),
            "--files", *file_paths,
        ]
        extract_res = _run_child(ext_cmd, "sub-clip extractor")

        enc_cmd = [
            py_exe, str(ROOT / "encode_subclips.py"),
            "--child", "--json",
            "--index", str(idx_path),
        ]
        if skip_siglip:
            enc_cmd.append("--skip-siglip")
        encode_res = _run_child(enc_cmd, "sub-clip embedder")

        catalog = subclips_store.load_subclip_catalog(self.library)
        updated_clips = {}
        for code in requested_codes:
            clip = self.clips.get(code)
            entry = self.entries.get(code) or {}
            if clip:
                updated_clips[code] = subclips_store.parent_status(
                    clip.path, entry.get("source") or clip.path, self.library, catalog=catalog,
                )
        return {
            "ok": True,
            "extract": extract_res,
            "encode": encode_res,
            "updated_clips": updated_clips,
        }

    def encode_embeddings(self, data):
        ids = data.get("ids")
        force = bool(data.get("force", False))
        if not isinstance(ids, list) or not ids:
            raise ValueError("Choose at least one clip to generate CLIP embeddings.")
        file_paths = []
        id_by_lib = {}
        requested_codes = []
        for raw_id in ids:
            code = str(raw_id)
            clip = self.clips.get(code)
            if clip is None:
                continue
            entry = self.entries.get(code) or {}
            source = Path(entry.get("source") or clip.path)
            if not source.is_file():
                source = Path(clip.path)
            if not source.is_file():
                continue
            file_paths.append(str(source))
            requested_codes.append(code)
            if entry.get("id"):
                id_by_lib[entry["id"]] = code
        if not file_paths:
            raise ValueError("None of the selected clips are available on disk.")
        cmd = [sys.executable, str(ROOT / "encode_embeddings.py"), "--json", "--child",
               "--root", str(self.library), "--files", *file_paths]
        if force:
            cmd.append("--force")
        breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0) if os.name == "nt" else 0
        try:
            try:
                proc = subprocess.run(
                    cmd, cwd=str(ROOT), capture_output=True, text=True,
                    timeout=1800, creationflags=breakaway,
                )
            except PermissionError:
                proc = subprocess.run(
                    cmd, cwd=str(ROOT), capture_output=True, text=True,
                    timeout=1800,
                )
        except subprocess.TimeoutExpired as exc:
            raise ValueError("CLIP embedding generation timed out.") from exc
        except OSError as exc:
            raise ValueError(f"Could not start CLIP encoder: {exc}") from exc
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip().splitlines()
            msg = detail[-1] if detail else "CLIP embedding generation failed."
            raise ValueError(msg)
        try:
            summary = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise ValueError("CLIP encoder returned unexpected output.") from exc
        updated_codes = []
        for code in requested_codes:
            clip = self.clips.get(code)
            entry = self.entries.get(code) or {}
            if clip and embed.has_fresh_embedding(entry.get("source") or clip.path, clip.path, self.library):
                updated_codes.append(code)
        summary["updated_ids"] = updated_codes
        return summary

    def action(self, route, data):
        if route == "/folder" and self.last_export:
            open_folder(self.last_video.parent if self.last_video else self.last_export.parent)
            return {}
        if route == "/edits/open":
            name = data.get("name")
            kind = data.get("kind") or "edits"
            if name and kind == "xml":
                listing = self.list_edits()
                found = next((e for e in listing["edits"] if e["name"] == name), None)
                if found and found.get("xml_dir") and Path(found["xml_dir"]).is_dir():
                    open_folder(found["xml_dir"])
                    return {}
            target = self.master / "edits"
            target.mkdir(parents=True, exist_ok=True)
            open_folder(target)
            return {}
        if route == "/edits/delete":
            return self.delete_edit(data)
        if route == "/edits/clear-interp-cache":
            return self.clear_interp_cache()
        if route == "/embeddings":
            return self.encode_embeddings(data)
        if route == "/subclips/index":
            return self.index_subclips(data)
        if route == "/pick":
            folder = data.get("path") or pick_folder()
            if not folder:
                return {"folder": "", "clips": [], "issues": []}
            return self.scan(folder, bool(data.get("low")))
        if route == "/songpick":
            chosen = data.get("path") or pick_song()
            if not chosen:
                self.song_path = None
                return {"name": "", "path": ""}
            path = Path(chosen)
            if not path.is_file():
                raise ValueError("Choose a song file.")
            if path.stat().st_size > 250 * 1024 ** 2:
                raise ValueError("Choose a song smaller than 250 MB.")
            self.song_path = path
            return {"name": path.name, "path": str(path)}
        if route == "/ready":
            return self.load_ready()
        if route == "/sakuga":
            return self.download_sakuga(data)
        if route == "/delete":
            return self.delete_clips(data.get("ids"))
        raise ValueError("Unknown operation.")

    def download_sakuga(self, data):
        """Save a small Sakugabooru batch, then add it like any other footage folder."""
        from fetch_sakuga import collect

        saved = collect(data.get("tags"), data.get("count", 10))
        scanned = self.scan(saved["folder"], True)
        scanned["downloaded"] = saved["count"]
        scanned["query"] = saved["query"]
        if bool(data.get("extract_subclips", False)) and scanned.get("clips"):
            try:
                res = self.index_subclips({"ids": [c["id"] for c in scanned["clips"]]})
                scanned["subclip_index"] = res
                upd = res.get("updated_clips") or {}
                for row in scanned["clips"]:
                    st = upd.get(row["id"])
                    if isinstance(st, dict):
                        row.update(st)
            except ValueError as exc:
                scanned.setdefault("issues", []).append(f"Sub-clip extraction: {exc}")
        return scanned

    def generate(self, options, pcm):
        track = self.analysis
        if not track or options["track"] != track["id"]:
            raise ValueError("Reselect your song to refresh its beat analysis.")
        try:
            seconds, start = float(options["duration"]), float(options["start"])
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError("Choose a valid song section.") from exc
        frames = int(round(seconds * 48000))
        if (not math.isfinite(seconds) or not math.isfinite(start)
                or not 15 <= seconds <= 60 or not 0 <= start <= track["length"] - seconds + .001
                or len(pcm) != frames * 4):
            raise ValueError("Choose a valid song section.")
        markers = []
        for item in options.get("markers") or []:
            try:
                stamp = float(item.get("t") if isinstance(item, dict) else item)
            except (TypeError, ValueError, AttributeError):
                raise ValueError("Choose valid transition markers.")
            if not math.isfinite(stamp) or not start + 0.3 <= stamp <= start + seconds - 0.3:
                raise ValueError("Place transition markers inside the selected section.")
            markers.append(round(stamp, 3))
        clips = []
        for code, motion in options["clips"].items():
            if code not in self.clips or not math.isfinite(motion):
                raise ValueError("Reselect your footage.")
            clips.append(replace(self.clips[code], motion=motion))
        style = options.get("style") if options.get("style") in STYLES else "flow"
        raw_look = str(options.get("look") or "auto").strip().lower()
        look = raw_look if raw_look == "auto" or raw_look in finishing.ADJUSTMENT_LOOKS else "auto"
        raw_framing = str(options.get("framing") or "auto").strip().lower()
        framing = raw_framing if raw_framing in finishing.FRAMINGS else "auto"
        raw_fx = str(options.get("fx_intensity") or "balanced").strip().lower()
        fx_intensity = raw_fx if raw_fx in finishing.FX_INTENSITIES else "balanced"
        raw_sfx = str(options.get("sfx_mode") or options.get("sfx") or "auto").strip().lower()
        sfx_mode = raw_sfx if raw_sfx in ("auto", "subtle", "bold", "off") else "auto"
        raw_interp = str(options.get("interp") or "off").strip().lower()
        active_features = features.normalize_features(options)
        raw_lyrics_mode = str(options.get("lyrics_mode") or "").strip().lower()
        if raw_lyrics_mode == "every_line":
            on_screen_lyrics = True
            lyric_density = "scene_blended"
            lyric_style = "dracula"
        elif raw_lyrics_mode == "occasionally":
            on_screen_lyrics = True
            lyric_density = "occasionally"
            lyric_style = "dracula"
        elif raw_lyrics_mode == "off":
            on_screen_lyrics = False
            lyric_density = "occasionally"
            lyric_style = "auto"
        else:
            on_screen_lyrics = bool(active_features.get("on_screen_lyrics"))
            lyric_density = str(options.get("lyric_density") or "occasionally")
            lyric_style = str(options.get("lyric_style") or "auto")
            raw_lyrics_mode = "every_line" if (on_screen_lyrics and lyric_density in ("scene_blended", "every_line")) else ("occasionally" if on_screen_lyrics else "off")
        active_features["on_screen_lyrics"] = bool(on_screen_lyrics)
        lyric_font = str(options.get("lyric_font") or "auto").strip() or "auto"
        lyric_composite = str(options.get("lyric_composite") or "auto").strip().lower() or "auto"
        if raw_interp == "4x":
            interp_mode, interp_max_factor = "auto", 4
        elif raw_interp in ("2x", "auto"):
            interp_mode, interp_max_factor = "auto", 2
        elif raw_interp == "on":
            interp_mode, interp_max_factor = "on", 2
        else:
            interp_mode, interp_max_factor = "off", 2
        interp_enabled = interp_mode == "on" or (interp_mode == "auto" and interpolate.is_available())
        note = " ".join(str(options.get("direction") or "").split())[:800]
        if not media.can_render():
            raise ValueError("FFmpeg with libx264 is required to build a timeline.")
        dest = self.directory / f"edit-{uid()[:8]}"
        dest.mkdir(parents=True)
        music = dest / "song.wav"
        with wave.open(str(music), "wb") as output:
            output.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
            output.writeframes(pcm)
        sentence_graph = None
        if on_screen_lyrics or active_features.get("lyric_beat_mapping"):
            try:
                from src.editor import lyrics as lyrics_mod, sentences as sentences_mod
                lyric_pack = lyrics_mod.load_lyrics_from_work(dest)
                if not lyric_pack and self.song_path:
                    for ext in (".json", ".lrc", ".srt"):
                        cand = Path(self.song_path).with_suffix(ext)
                        if cand.is_file():
                            lyric_pack = lyrics_mod.parse_lyrics(cand)
                            break
                if not lyric_pack and on_screen_lyrics:
                    try:
                        import extract_lyrics as _el
                        src_audio = str(self.song_path or music)
                        try:
                            lyric_pack = _el.run(audio=src_audio, out=str(dest), lrclib=True)
                        except Exception:
                            lyric_pack = _el.run(audio=src_audio, out=str(dest), faster_whisper=True)
                    except Exception:
                        lyric_pack = None
                if lyric_pack:
                    sentence_graph = sentences_mod.build_sentence_graph(
                        lyric_pack, track, start=start, duration=seconds,
                    )
            except Exception:
                sentence_graph = None
        plan, report = direct(media.ffmpeg(), clips, track["beats"], seconds, start, dest,
                              track.get("kicks"), track.get("downbeats"), track.get("bpm"),
                              style=style, note=note, drops=track.get("drops"),
                              snares=track.get("snares"), risers=track.get("risers"),
                              sub_beats=track.get("sub_beats"), look=look,
                              framing=framing, fx_intensity=fx_intensity, cuts=markers,
                              interp_enabled=interp_enabled, features=active_features,
                              sentence_graph=sentence_graph)
        resolved_look = report.get("adjustment_look") or finishing.resolve_look(
            look, style=style, brief=report.get("brief"), treatment=report.get("treatment"))
        resolved_framing = report.get("framing") or framing
        interp_report = {}
        rb_resets = []
        rb_pre_reset_mb, rb_pre_reset_pids = limits.runtime_broker_commit_mb()
        if active_features.get("auto_reset_runtime_broker"):
            pre_reset = limits.reset_bloated_runtime_broker(threshold_mb=4096.0)
            rb_resets.append({"phase": "pre_render", **pre_reset})
        rb_before_mb, rb_before_pids = limits.runtime_broker_commit_mb()
        commit_mon = limits.CommitMonitor(interval_s=1.0).start()
        verdict = None
        active_plan = plan
        active_interp = interp_mode
        skip_interp_shots = set()
        try:
            from src.editor import director as _dir_mod
            marks = _dir_mod.phrase_marks(
                track["beats"], start, seconds,
                track.get("kicks"), track.get("downbeats"), track.get("drops"),
                snares=track.get("snares"), risers=track.get("risers"),
            )
            for attempt in range(3):
                timeline, video, shots = render(dest, clips, active_plan, music, seconds,
                                                f"AnimeEditor+ • {seconds}s • {dest.name}", resolved_look,
                                                framing=resolved_framing, phrases=report.get("phrases"),
                                                drops=track.get("drops"), climax=report.get("climax"),
                                                fx_intensity=fx_intensity, tracks=report.get("tracks"),
                                                start=start, interp_mode=active_interp,
                                                interp_max_factor=interp_max_factor,
                                                interp_cache_dir=self.master / "work" / "_interp_cache",
                                                interp_report=interp_report,
                                                sfx_mode=sfx_mode, risers=track.get("risers"),
                                                skip_interp_shots=skip_interp_shots,
                                                enable_upscale=active_features["upscale_sd"],
                                                upscale_cache_dir=paths.UPSCALE_CACHE,
                                                use_lut_3d=active_features["lut_3d"],
                                                motion_compositor_enabled=active_features["motion_compositor"],
                                                bridged_transitions=active_features["bridged_transitions"],
                                                sentence_graph=sentence_graph,
                                                on_screen_lyrics=on_screen_lyrics,
                                                lyric_style=lyric_style,
                                                lyric_density=lyric_density,
                                                lyric_font=lyric_font,
                                                lyric_composite=lyric_composite,
                                                sfx_variety=active_features["sfx_variety"],
                                                export_resolve_baked=active_features["resolve_baked_export"])
                verdict = review(media.ffmpeg(), video, active_plan, clips, report.get("tracks") or [],
                                 seconds, dest, brief=report.get("brief"), marks=marks,
                                 phrases=report.get("phrases"), treatment=report.get("treatment"),
                                 climax=report.get("climax"), look=resolved_look,
                                 interp_report=interp_report, intro_s=0.75, outro_s=0.60)
                if verdict.get("ok"):
                    break
                if attempt >= 2:
                    break
                pqa = verdict.get("pixel_qa") or {}
                bad_shots = (pqa.get("interp_qa") or {}).get("bad_shots") or []
                if bad_shots:
                    for bs in bad_shots:
                        if bs.get("shot") is not None:
                            skip_interp_shots.add(int(bs["shot"]))
                if verdict.get("plan") and verdict["plan"] is not active_plan:
                    active_plan = verdict["plan"]
        finally:
            commit_telemetry = commit_mon.stop()
            rb_after_mb, rb_after_pids = limits.runtime_broker_commit_mb()
            if active_features.get("auto_reset_runtime_broker"):
                post_reset = limits.reset_bloated_runtime_broker(threshold_mb=4096.0)
                rb_resets.append({"phase": "post_render", **post_reset})
            commit_telemetry["runtime_broker_present"] = bool(rb_pre_reset_pids or rb_before_pids or rb_after_pids)
            commit_telemetry["runtime_broker_pre_reset_mb"] = rb_pre_reset_mb
            commit_telemetry["runtime_broker_before_mb"] = rb_before_mb
            commit_telemetry["runtime_broker_after_mb"] = rb_after_mb
            commit_telemetry["runtime_broker_delta_mb"] = (
                round(rb_after_mb - rb_before_mb, 1)
                if (rb_before_mb is not None and rb_after_mb is not None)
                else None
            )
            commit_telemetry["runtime_broker_before_pids"] = rb_before_pids[:5]
            commit_telemetry["runtime_broker_after_pids"] = rb_after_pids[:5]
            commit_telemetry["runtime_broker_resets"] = rb_resets
            release_track_samples(report.get("tracks"))
        plan = active_plan
        edits_dir = self.edits_root(active_features)
        edits_dir.mkdir(parents=True, exist_ok=True)
        base_out = next_cut(edits_dir)
        if verdict and not verdict.get("ok"):
            finished = base_out.with_name(f"{base_out.stem}_REJECTED.mp4")
            shutil.copy2(video, finished)
            (dest / "report.json").write_text(json.dumps({
                "ok": False, "output": str(finished), "judge": verdict.get("issues", []),
                "pixel_qa": verdict.get("pixel_qa"), "commit_telemetry": commit_telemetry,
            }, indent=2), encoding="utf-8")
        else:
            finished = base_out
            shutil.copy2(video, finished)
        scorecard = report.get("aesthetic_scorecard")
        set_pieces = report.get("set_pieces") or []
        aesthetic = None
        if isinstance(scorecard, (int, float)):
            aesthetic = scorecard
        elif isinstance(scorecard, dict):
            after = scorecard.get("after") if isinstance(scorecard.get("after"), dict) else scorecard
            before = scorecard.get("before") if isinstance(scorecard.get("before"), dict) else {}
            for blob in (after, before, scorecard):
                if not isinstance(blob, dict):
                    continue
                for key in ("overall", "score", "total"):
                    val = blob.get(key)
                    if isinstance(val, (int, float)):
                        aesthetic = val
                        break
                if aesthetic is not None:
                    break
        (dest / "director.json").write_text(json.dumps({
            "source": report["source"], "error": report["error"],
            "duration": seconds, "shots": len(shots),
            "style": style, "look": resolved_look, "adjustment_look": resolved_look,
            "framing": resolved_framing, "fx_intensity": fx_intensity,
            "sfx_mode": sfx_mode,
            "lyrics_mode": raw_lyrics_mode,
            "lyric_density": lyric_density,
            "lyric_font": lyric_font,
            "lyric_composite": lyric_composite,
            "features": active_features,
            "flow_v2_meta": report.get("flow_v2_meta"),
            "interp": interp_report,
            "direction": note,
            "climax": report.get("climax"),
            "brief": report.get("brief"),
            "treatment": report.get("treatment"),
            "set_pieces": set_pieces,
            "aesthetic_scorecard": scorecard,
            "effects": sorted({item["effect"] for item in plan}),
            "transitions": sorted({item["transition"] for item in plan}),
            "joins": report.get("joins", [])[:12],
            "stories": report.get("stories", []),
            "arc": report.get("arc", []),
            "judge": {"ok": verdict.get("ok"), "issues": verdict.get("issues", [])[:12],
                      "source": verdict.get("source"), "repair": verdict.get("repair"),
                      "pixel_qa": verdict.get("pixel_qa"), "aesthetic": verdict.get("aesthetic")},
            "commit_telemetry": commit_telemetry,
            "output": str(finished),
        }, indent=2), encoding="utf-8")
        self.last_export = finished
        self.last_video = finished
        return {"path": str(finished), "video": str(finished), "shots": len(shots),
                "punches": sum(item["effect"] != "none" for item in plan),
                "director": report["source"],
                "transitions": sorted({item["transition"] for item in plan}),
                "look": resolved_look, "set_pieces": set_pieces,
                "aesthetic": aesthetic}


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
        if route == "/edits":
            return self.reply(self.server.project.list_edits())
        if route == "/fonts":
            return self.reply({"fonts": fonts.list_available_fonts()})
        if route == "/subclips":
            return self.reply(self.server.project.list_subclips())
        if route.startswith("/subclip-media/"):
            media_path = self.server.project.subclip_media_path(route[15:])
            if media_path:
                return self.stream(media_path)
            return self.send_error(404)
        if route.startswith("/edit-media/"):
            media_path = self.server.project.edit_media_path(route[12:])
            if media_path:
                return self.stream(media_path)
            return self.send_error(404)
        if route == "/preview" and self.server.project.last_video:
            return self.stream(self.server.project.last_video)
        if route == "/songfile":
            path = self.server.project.song_path
            if not path or not Path(path).is_file():
                return self.send_error(404)
            data = Path(path).read_bytes()
            return self.reply(data, "application/octet-stream")
        if route not in STATIC:
            return self.send_error(404)
        file, kind = STATIC[route]
        content = (UI / file).read_bytes()
        if route == "/":
            content = content.replace(b"__TOKEN__", self.server.token.encode())
            content = content.replace(b"__TOOLS__", b"yes" if media.converters() else b"no")
            content = content.replace(b"__INTERP__", b"yes" if interpolate.is_available() else b"no")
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
    try:
        limits.arm()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(limits.banner(), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    folder = paths.WORK / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uid()[:6])
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.address = f"127.0.0.1:{server.server_port}"
        server.token = secrets.token_hex(32)
        server.project = Project(folder, OUT)
        url = f"http://{server.address}/"
        print(f"AnimeEditor+ is ready: {url}\nKeep this window open. Press Ctrl+C to stop.")
        open_browser(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
