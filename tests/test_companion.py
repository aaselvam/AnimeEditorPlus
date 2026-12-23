"""Exercise browser-facing requests with in-memory streams, no listener or browser."""
import io
import json
import re
import tempfile
import unittest
from types import SimpleNamespace

from unittest.mock import patch

from pathlib import Path

from run import Handler, Project, ROOT
from src.editor import media
from test_pipeline import clicks, mp4


class CompanionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.server = SimpleNamespace(address="127.0.0.1:9000", token="test-session",
                                      project=Project(ROOT / tmp.name))
        offline = patch.object(media, "can_render", return_value=False)
        offline.start()
        self.addCleanup(offline.stop)

    def request(self, route, data=None, headers=None, expected=200):
        method = "GET" if data is None else "POST"
        fields = {"Host": self.server.address, "X-Session": self.server.token,
                  "Content-Length": len(data or b""), **(headers or {})}
        head = f"{method} {route} HTTP/1.0\r\n"
        head += "".join(f"{k}: {v}\r\n" for k, v in fields.items())
        source = io.BytesIO((head + "\r\n").encode() + (data or b""))
        sink = io.BytesIO()
        socket = SimpleNamespace(makefile=lambda *args: source, sendall=sink.write)
        Handler(socket, ("127.0.0.1", 9000), self.server)
        meta, payload = sink.getvalue().split(b"\r\n\r\n", 1)
        self.assertEqual(int(meta.split()[1]), expected, payload[:200])
        return json.loads(payload) if b"Content-Type: application/json" in meta else payload

    def test_interface_assets(self):
        page = self.request("/").decode()
        self.assertIn('data-session="test-session"', page)
        self.assertNotIn("Clip source", page)
        ids = re.findall(r'\bid="([^"]+)"', page)
        self.assertEqual(len(ids), len(set(ids)))
        script = self.request("/app.js").decode()
        self.assertFalse(set(re.findall(r'\$\("([^"]+)"\)', script)) - set(ids))
        self.assertIn(b".workspace", self.request("/style.css"))

    def test_browser_handoff(self):
        analysis = self.request("/analyze", clicks(15).tobytes())
        self.assertEqual(analysis["starts"]["15"], 0)
        video = mp4()
        clip = self.request("/clip", video, {"X-Name": "Sample%20clip.mp4"})
        self.assertEqual(clip["name"], "Sample clip.mp4")
        self.assertEqual(clip["folder"], "Uploads")
        preview = self.request("/media/" + clip["id"], headers={"Range": "bytes=5-30"}, expected=206)
        self.assertEqual(preview, video[5:31])
        options = {"track": analysis["id"], "start": 0, "duration": 15,
                   "clips": {clip["id"]: 1.5}}
        with self.assertRaises(AssertionError):
            self.request("/export", bytes(15 * 48000 * 4), {"X-Edit": json.dumps(options)}, expected=200)
        err = self.request("/export", bytes(15 * 48000 * 4), {"X-Edit": json.dumps(options)}, expected=400)
        self.assertIn("ffmpeg", err["error"].lower())

        def fake_render(dest, clips, plan, music, seconds, name, look, **_kwargs):
            xml_path = dest / "AnimeEditorPlus.xml"
            mp4_path = dest / "edit.mp4"
            xml_path.write_text("<xmeml/>", encoding="utf-8")
            mp4_path.write_bytes(b"mp4")
            return xml_path, mp4_path, [SimpleNamespace()]

        fake_plan = [{"excerpt": {"clip": 1, "start": 0.0, "dur": 15.0},
                      "start": 0.0, "end": 15.0, "transition": "cut", "effect": "none"}]
        fake_report = {"source": "beam", "error": "", "tracks": [], "planner": "beam"}
        with (patch.object(media, "can_render", return_value=True),
              patch.object(media, "ffmpeg", return_value="ffmpeg"),
              patch("run.direct", return_value=(fake_plan, fake_report)),
              patch("run.render", side_effect=fake_render),
              patch("run.review", return_value={"ok": True, "issues": [], "source": "local", "repair": False})):
            result = self.request("/export", bytes(15 * 48000 * 4), {"X-Edit": json.dumps(options)})
        self.assertEqual(result["shots"], 1)
        self.assertEqual(result["punches"], 0)
        self.assertTrue(self.server.project.last_export.is_file())

        bad = dict(options, markers=[0.1])
        err = self.request("/export", bytes(15 * 48000 * 4), {"X-Edit": json.dumps(bad)}, expected=400)
        self.assertIn("marker", err["error"].lower())

    def test_delete_loaded_clip_clears_media_and_library(self):
        clip = self.request("/clip", mp4(), {"X-Name": "Drop%20me.mp4"})
        ident = clip["library"]
        library_dir = Path(self.server.project.library) / ident
        self.assertTrue(library_dir.is_dir())
        result = self.request("/delete", json.dumps({"ids": [clip["id"]]}).encode())
        self.assertEqual(result["deleted"][0]["id"], clip["id"])
        self.assertFalse(library_dir.exists())
        self.request("/media/" + clip["id"], expected=404)
        self.assertEqual(self.server.project.clips, {})

    def test_song_picker_serves_the_chosen_file(self):
        song = Path(self.server.project.directory) / "theme.wav"
        song.write_bytes(b"RIFF....WAVEfmt ")
        picked = self.request("/songpick", json.dumps({"path": str(song)}).encode())
        self.assertEqual(picked["name"], "theme.wav")
        self.assertEqual(self.request("/songfile"), b"RIFF....WAVEfmt ")

    def test_sakuga_tags_are_checked_before_download(self):
        result = self.request("/sakuga", json.dumps({"tags": "../etc", "count": 50}).encode(), expected=400)
        self.assertIn("tag", result["error"].lower())

    def test_reject_stale_session_and_unknown_files(self):
        self.request("/analyze", b"{}", {"X-Session": ""}, expected=403)
        self.request("/PLAN.md", expected=404)
        self.request("/media/no-such-clip", expected=404)
