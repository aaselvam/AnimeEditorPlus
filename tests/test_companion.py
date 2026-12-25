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
        self.assertIn('id="lyricsMode"', page)
        for val in ('value="off"', 'value="occasionally"', 'value="every_line"'):
            self.assertIn(val, page)
        for req_id in ('id="tabSubclips"', 'id="subclipsView"', 'id="sakugaExtractSubclips"', 'id="autoExtractImport"', 'id="lyricFont"'):
            self.assertIn(req_id, page)
        self.assertIn('value="auto"', page)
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
        self.assertEqual(
            self.server.project.last_export.resolve().parent,
            (Path(self.server.project.master) / "edits").resolve(),
        )

        def test_fake_lyrics_mode(mode, exp_on, exp_density, exp_style):
            captured = {}

            def capture_render(dest, clips, plan, music, seconds, name, look, **kwargs):
                captured.update(kwargs)
                xml_path = dest / "AnimeEditorPlus.xml"
                mp4_path = dest / "edit.mp4"
                xml_path.write_text("<xmeml/>", encoding="utf-8")
                mp4_path.write_bytes(b"mp4")
                return xml_path, mp4_path, [SimpleNamespace()]

            opts = dict(options, lyrics_mode=mode, lyric_font="Moonscape Demo")
            with (patch.object(media, "can_render", return_value=True),
                  patch.object(media, "ffmpeg", return_value="ffmpeg"),
                  patch("run.direct", return_value=(fake_plan, fake_report)),
                  patch("run.render", side_effect=capture_render),
                  patch("run.review", return_value={"ok": True, "issues": [], "source": "local", "repair": False}),
                  patch("extract_lyrics.run", return_value=None)):
                self.request("/export", bytes(15 * 48000 * 4), {"X-Edit": json.dumps(opts)})
            self.assertEqual(captured.get("on_screen_lyrics"), exp_on, mode)
            self.assertEqual(captured.get("lyric_density"), exp_density, mode)
            self.assertEqual(captured.get("lyric_style"), exp_style, mode)
            self.assertEqual(captured.get("lyric_font"), "Moonscape Demo", mode)

        test_fake_lyrics_mode("off", False, "occasionally", "auto")
        test_fake_lyrics_mode("occasionally", True, "occasionally", "dracula")
        test_fake_lyrics_mode("every_line", True, "scene_blended", "dracula")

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

    def test_list_stream_and_delete_generated_edit_with_cleanup(self):
        master = Path(self.server.project.master)
        # Raw clips and library must never be touched
        raw_clip = master / "footage" / "set1" / "raw.mp4"
        raw_clip.parent.mkdir(parents=True, exist_ok=True)
        raw_clip.write_bytes(b"raw-video-bytes")
        lib_meta = master / "library" / "clip01" / "describe.json"
        lib_meta.parent.mkdir(parents=True, exist_ok=True)
        lib_meta.write_text('{"description": "hero"}', encoding="utf-8")

        # Generated edit + linked work dir + interp proxy + shared interp cache file
        edits_dir = master / "edits"
        edits_dir.mkdir(parents=True, exist_ok=True)
        edit_mp4 = edits_dir / "edit_1.mp4"
        edit_mp4.write_bytes(b"0123456789abcdef")

        cache_dir = master / "work" / "_interp_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached_proxy = cache_dir / "deadbeef01.mp4"
        cached_proxy.write_bytes(b"cached-interp-proxy")

        work_dir = master / "work" / "20261223-110000-abc123" / "edit-11223344"
        (work_dir / "interp").mkdir(parents=True, exist_ok=True)
        (work_dir / "AnimeEditorPlus.xml").write_text("<xmeml/>", encoding="utf-8")
        (work_dir / "cuts.json").write_text("[]", encoding="utf-8")
        (work_dir / "interp" / "shot-000-2x.mp4").write_bytes(b"shot-interp-proxy")
        (work_dir / "director.json").write_text(json.dumps({
            "output": str(edit_mp4),
            "duration": 30,
            "shots": 12,
            "style": "flow",
            "look": "cyberpunk_neon",
            "framing": "cinema_235",
            "direction": "sync the drop",
            "aesthetic_scorecard": {"overall": 88},
            "interp": {
                "shots_interpolated": 1,
                "shots": [{"shot": 0, "cache_file": str(cached_proxy)}],
            },
        }), encoding="utf-8")

        listing = self.request("/edits")
        self.assertEqual(len(listing["edits"]), 1)
        item = listing["edits"][0]
        self.assertEqual(item["name"], "edit_1.mp4")
        self.assertTrue(item["has_xml"])
        self.assertEqual(item["style"], "flow")
        self.assertEqual(item["aesthetic"], 88.0)
        self.assertEqual(len(item["work_dirs"]), 1)
        self.assertEqual(len(item["interp_files"]), 2)
        self.assertEqual(listing["interp_cache"]["count"], 1)

        # Stream range from /edit-media/
        chunk = self.request("/edit-media/edit_1.mp4", headers={"Range": "bytes=2-7"}, expected=206)
        self.assertEqual(chunk, b"234567")

        # Delete edit + work + interp
        deleted = self.request("/edits/delete", json.dumps({
            "name": "edit_1.mp4",
            "delete_video": True,
            "delete_work": True,
            "delete_interp": True,
        }).encode())
        self.assertTrue(deleted["deleted_video"])
        self.assertEqual(deleted["removed_work_dirs"], 1)
        self.assertEqual(deleted["removed_interp_files"], 2)
        self.assertGreater(deleted["freed_bytes"], 0)
        self.assertFalse(edit_mp4.exists())
        self.assertFalse(work_dir.exists())
        self.assertFalse(work_dir.parent.exists())  # empty session dir cleaned up
        self.assertFalse(cached_proxy.exists())
        # Raw footage & library untouched!
        self.assertTrue(raw_clip.is_file())
        self.assertTrue(lib_meta.is_file())

    def test_clear_interp_cache_and_reject_bad_edit_name(self):
        master = Path(self.server.project.master)
        cache_dir = master / "work" / "_interp_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "a.mp4").write_bytes(b"12345")
        (cache_dir / "b.mp4").write_bytes(b"67890")
        res = self.request("/edits/clear-interp-cache", b"{}")
        self.assertEqual(res["removed"], 2)
        self.assertEqual(res["freed_bytes"], 10)
        self.assertEqual(list(cache_dir.glob("*.mp4")), [])

        err = self.request("/edits/delete", json.dumps({"name": "../footage/raw.mp4"}).encode(), expected=400)
        self.assertIn("invalid", err["error"].lower())

    def test_embeddings_endpoint_invokes_encoder_subprocess(self):
        clip = self.request("/clip", mp4(), {"X-Name": "Flow%20clip.mp4"})
        self.assertFalse(clip["embedded"])
        fake_proc = SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"clips": 1, "encoded": 1, "cached": 0, "handles": 6, "errors": []}),
            stderr="",
        )
        with patch("run.subprocess.run", return_value=fake_proc) as mocked_run:
            res = self.request("/embeddings", json.dumps({"ids": [clip["id"]]}).encode())
        self.assertEqual(res["encoded"], 1)
        self.assertEqual(res["handles"], 6)
        cmd = mocked_run.call_args[0][0]
        self.assertIn("encode_embeddings.py", cmd[1])
        self.assertIn("--json", cmd)
        self.assertIn("--child", cmd)
        self.assertIn("--files", cmd)

    def test_subclips_browse_stream_and_index_endpoint(self):
        video = mp4()
        clip = self.request("/clip", video, {"X-Name": "Action%20long.mp4"})
        # Initially unindexed (not ready)
        self.assertEqual(clip["ready_state"], "unindexed")
        self.assertFalse(clip["embedded"])

        lib_dir = Path(self.server.project.library)
        lib_dir.mkdir(parents=True, exist_ok=True)
        src_path = Path(self.server.project.entries[clip["id"]]["source"] or self.server.project.clips[clip["id"]].path)
        (lib_dir / "subclips_clip_vitb16.fp16.npy").write_bytes(b"npy")
        (lib_dir / "subclips_siglip256.fp16.npy").write_bytes(b"npy")
        (lib_dir / "subclips_embeddings_meta.json").write_text(json.dumps({
            "schema": 8, "subclip_ids": ["sc_001"],
        }), encoding="utf-8")
        (lib_dir / "subclips_siglip256_ids.json").write_text(json.dumps(["sc_001"]), encoding="utf-8")
        (lib_dir / "subclips_index.json").write_text(json.dumps({
            "schema": 8,
            "subclips": [{
                "subclip_id": "sc_001",
                "parent_path": str(src_path),
                "parent_name": "Action long.mp4",
                "parent_folder": "action",
                "width": 1920, "height": 1080, "fps": 24.0,
                "in_t": 0.5, "out_t": 2.0, "apex_t": 1.2, "duration": 1.5,
                "pattern_class": "orbit_R", "palette_world_name": "fire_warm",
                "role": "action_battle", "coolness_pct": 88.0,
                "curated": True, "is_flow_pool": True, "is_dup": False,
            }],
        }), encoding="utf-8")

        listing = self.request("/subclips")
        self.assertEqual(listing["summary"]["total"], 1)
        self.assertEqual(listing["summary"]["unique_flow_pool"], 1)
        self.assertEqual(listing["summary"]["vitb16_count"], 1)
        self.assertEqual(listing["summary"]["siglip_count"], 1)
        item = listing["subclips"][0]
        self.assertEqual(item["subclip_id"], "sc_001")
        self.assertTrue(item["ready"])
        self.assertEqual(item["video_url"], "/subclip-media/sc_001")

        # Stream byte range from /subclip-media/sc_001 and reject traversal / unknown IDs
        chunk = self.request("/subclip-media/sc_001", headers={"Range": "bytes=4-15"}, expected=206)
        self.assertEqual(chunk, video[4:16])
        self.request("/subclip-media/nonexistent", expected=404)
        self.request("/subclip-media/..%2Fsecret", expected=404)

        # POST /subclips/index runs extractor (--append) + embedder (--child) and refreshes readiness
        fake_ext = SimpleNamespace(returncode=0, stdout=json.dumps({"ok": True, "added_flow_pool": 1, "flow_pool_unique_count": 1}), stderr="")
        fake_enc = SimpleNamespace(returncode=0, stdout=json.dumps({"ok": True}), stderr="")
        with patch("run.subprocess.run", side_effect=[fake_ext, fake_enc]) as mocked_run:
            res = self.request("/subclips/index", json.dumps({"ids": [clip["id"]]}).encode())
        self.assertTrue(res["ok"])
        self.assertEqual(mocked_run.call_count, 2)
        ext_cmd = mocked_run.call_args_list[0][0][0]
        enc_cmd = mocked_run.call_args_list[1][0][0]
        self.assertIn("extract_flow_clips.py", ext_cmd[1])
        self.assertIn("--append", ext_cmd)
        self.assertIn("--child", ext_cmd)
        self.assertIn("encode_subclips.py", enc_cmd[1])
        self.assertIn("--child", enc_cmd)
        st = res["updated_clips"][clip["id"]]
        self.assertEqual(st["ready_state"], "ready")
        self.assertEqual(st["subclip_flow_count"], 1)
        self.assertTrue(st["vitb16_ready"])
        self.assertTrue(st["siglip_ready"])

        # Sakuga download with extract_subclips=True invokes index_subclips on newly added clips
        fake_collect = {"folder": str(self.server.project.directory), "count": 1, "query": "rotation"}
        fake_scan = {"folder": str(self.server.project.directory), "clips": [{"id": clip["id"], "name": "new.mp4"}], "issues": [], "skipped": 0}
        with (patch("fetch_sakuga.collect", return_value=fake_collect),
              patch.object(self.server.project, "scan", return_value=fake_scan),
              patch.object(self.server.project, "index_subclips", return_value={"ok": True, "updated_clips": {clip["id"]: st}}) as mock_idx):
            sres = self.request("/sakuga", json.dumps({"tags": "rotation", "count": 1, "extract_subclips": True}).encode())
        mock_idx.assert_called_once_with({"ids": [clip["id"]]})
        self.assertEqual(sres["clips"][0]["ready_state"], "ready")

    def test_fonts_endpoint_lists_available_fonts(self):
        data = self.request("/fonts")
        self.assertIn("fonts", data)
        self.assertIsInstance(data["fonts"], list)
        self.assertGreater(len(data["fonts"]), 0)
        for item in data["fonts"][:5]:
            for key in ("id", "family", "path", "source", "vibe"):
                self.assertIn(key, item)
