"""Exercise browser-facing requests with in-memory streams, no listener or browser."""
import io
import json
import re
import tempfile
import unittest
from types import SimpleNamespace

from unittest.mock import patch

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
        preview = self.request("/media/" + clip["id"], headers={"Range": "bytes=5-30"}, expected=206)
        self.assertEqual(preview, video[5:31])
        options = {"track": analysis["id"], "start": 0, "duration": 15, "mode": "off",
                   "clips": {clip["id"]: 1.5}}
        result = self.request("/export", bytes(15 * 48000 * 4), {"X-Edit": json.dumps(options)})
        self.assertEqual(result["punches"], 0)
        self.assertTrue(self.server.project.last_export.is_file())

    def test_reject_stale_session_and_unknown_files(self):
        self.request("/analyze", b"{}", {"X-Session": ""}, expected=403)
        self.request("/PLAN.md", expected=404)
        self.request("/media/no-such-clip", expected=404)
