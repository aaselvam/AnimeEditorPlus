"""Unit tests for Phase P0 fixes (limits, finishing/BT.601, FlowFrames, dHash/intercut, Pixel QA)."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.editor import finishing, interpolate, limits, looks, qa_p0, velocity


class P0LimitsTests(unittest.TestCase):
    def test_commit_monitor_schema(self):
        mon = limits.CommitMonitor(interval_s=0.2)
        summary = mon.stop()
        for key in (
            "samples", "peak_system_commit_bytes", "commit_limit_bytes",
            "peak_system_commit_pct", "peak_process_private_bytes",
        ):
            self.assertIn(key, summary)
        self.assertGreaterEqual(summary["samples"], 1)

    def test_thread_and_cuda_env_caps(self):
        limits._limit_threads()
        self.assertEqual(os.environ.get("OMP_NUM_THREADS"), str(limits.THREADS))
        self.assertEqual(os.environ.get("CV_NUM_THREADS"), str(limits.THREADS))
        self.assertIn("CUDA_MODULE_LOADING", os.environ)
        self.assertIn("PYTORCH_CUDA_ALLOC_CONF", os.environ)

    def test_job_unavailable_raises_unless_opted_out(self):
        if os.name != "nt":
            self.skipTest("Windows-only Job Object contract")
        fake_k32 = mock.Mock()
        fake_k32.GetCurrentProcess.return_value = 1
        fake_k32.CreateJobObjectW.return_value = 0
        with mock.patch("ctypes.WinDLL", return_value=fake_k32), \
             mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AEP_ALLOW_NO_JOB", None)
            with self.assertRaises(RuntimeError):
                limits._arm_windows(encode=False)
        with mock.patch("ctypes.WinDLL", return_value=fake_k32), \
             mock.patch.dict(os.environ, {"AEP_ALLOW_NO_JOB": "1"}, clear=False):
            limits._arm_windows(encode=False)
            self.assertIn("AEP_ALLOW_NO_JOB", limits._job_note)


class P0FinishingTests(unittest.TestCase):
    def test_input_matrix_sd_vs_hd(self):
        self.assertIn("in_color_matrix=bt601", finishing.input_matrix_filter(480))
        self.assertIn("out_color_matrix=bt709", finishing.input_matrix_filter(480))
        self.assertIn("in_color_matrix=bt709", finishing.input_matrix_filter(1080))
        self.assertIn("in_color_matrix=bt601", finishing.input_matrix_filter(1080, "smpte170m"))

    def test_relative_smoothing_no_black_clip(self):
        filt = finishing.shot_normalize_filter(
            {"mean_luma": 60.0, "contrast_p50": 45.0, "luma_p10": 30.0, "luma_p90": 200.0},
            look="cyberpunk_neon",
            neighbor_luma=95.0,
        )
        # Never clips black input floor (no rimin=0.06+ black crush).
        self.assertNotIn("rimin=0.06", filt)
        self.assertNotIn("colorlevels=", filt)
        self.assertIn("brightness=", filt)

    def test_adjustment_looks_not_double_darkened(self):
        for name in ("cyberpunk_neon", "cinema_halation", "ember", "heat", "bloom", "dream_romance"):
            spec = finishing.ADJUSTMENT_LOOKS[name]
            self.assertGreaterEqual(spec["gamma"], 0.99, msg=f"{name} gamma too dark")
            self.assertGreaterEqual(spec["brightness"], 0.0, msg=f"{name} brightness negative")
            self.assertLessEqual(spec["vignette_angle"], 0.28, msg=f"{name} vignette too strong")
        for name in ("dark_trance", "night", "ink"):
            self.assertLessEqual(finishing.ADJUSTMENT_LOOKS[name]["vignette_angle"], 0.28)


class P0InterpolateTests(unittest.TestCase):
    def test_defaults_and_model_preference(self):
        self.assertEqual(interpolate.DEFAULT_IMG_EXT, "png")
        self.assertEqual(interpolate.DEFAULT_DEDUP_THRESHOLD, 0.5)
        self.assertEqual(interpolate.DEFAULT_MAX_INTERP_RUN, 3)
        self.assertLess(
            interpolate.MODEL_PREFERENCE.index("rife-v4.6"),
            interpolate.MODEL_PREFERENCE.index("rife-anime"),
        )
        self.assertLess(
            interpolate.MODEL_PREFERENCE.index("rife-anime"),
            interpolate.MODEL_PREFERENCE.index("rife-v3.1"),
        )

    def test_pixel_cut_and_flash_detection(self):
        dark = bytes([20] * (64 * 36))
        bright = bytes([230] * (64 * 36))
        scene_b = bytes([120] * (64 * 36))
        # Flash at frames 3-4 returning to dark at 5; hard cut at frame 8 to scene_b.
        seq = [dark, dark, dark, bright, bright, dark, dark, dark, scene_b, scene_b]
        cuts, flashes = interpolate.detect_pixel_cuts_and_flashes(seq)
        self.assertEqual(flashes, [3, 4])
        self.assertEqual(cuts, [8])

    def test_uhd_disabled_below_1440p(self):
        seen_argv = []

        def fake_popen(argv, **kwargs):
            seen_argv.append(list(argv))
            proc = mock.Mock()
            proc.stderr = mock.Mock()
            proc.stderr.read.return_value = b""
            proc.wait.return_value = 0
            return proc

        with mock.patch.object(interpolate.subprocess, "Popen", side_effect=fake_popen), \
             mock.patch.object(interpolate.limits, "attach"):
            interpolate._run_rife_ncnn(
                exe="rife.exe", in_dir="in", out_dir="out", model_dir="rife-anime",
                img_ext="png", gpu_id=0, uhd=False,
            )
            interpolate._run_rife_ncnn(
                exe="rife.exe", in_dir="in", out_dir="out", model_dir="rife-anime",
                img_ext="png", gpu_id=0, uhd=True,
            )
        self.assertNotIn("-u", seen_argv[0])
        self.assertIn("-u", seen_argv[1])

    def test_tmix_disabled_when_slowmo_blend_false(self):
        curve = velocity.whip_u_curve(1.2, 1.0, min_rate=0.5, max_rate=3.0)
        vf = looks.shot_filter(
            "none", 28, speed=curve, slot_seconds=1.2, slowmo_blend=False, skip_setpts=True, slot_frames=28
        )
        self.assertNotIn("tmix=frames=3", vf)


class P0QaTests(unittest.TestCase):
    def test_dhash_canonicalization(self):
        # Identical clip hash sequences map to same canonical ID; distinct stays separate.
        h1 = [(0, 0x0F0F0F0F0F0F0F0F), (4, 0xF0F0F0F0F0F0F0F0), (8, 0xAAAAAAAAAAAAAAAA)]
        h2 = [(0, 0x0F0F0F0F0F0F0F0E), (4, 0xF0F0F0F0F0F0F0F1), (8, 0xAAAAAAAAAAAAAAAB)]
        h3 = [(0, 0x123456789ABCDEF0), (4, 0x0000000000000000), (8, 0xFFFFFFFFFFFFFFFF)]
        cmap = qa_p0.fingerprint_overlap_pairs({1: h1, 2: h2, 3: h3})
        self.assertEqual(cmap[1], cmap[2])
        self.assertNotEqual(cmap[1], cmap[3])

    def test_intercut_and_overlap_rules(self):
        # Allowed: non-overlapping forward intercut A[0..1] -> B[0..1] -> A[1..2].
        ok_plan = [
            {"start": 0.0, "end": 1.0, "excerpt": {"clip": 1, "start": 0.0, "dur": 1.0}},
            {"start": 1.0, "end": 2.0, "excerpt": {"clip": 2, "start": 0.0, "dur": 1.0}},
            {"start": 2.0, "end": 3.0, "excerpt": {"clip": 1, "start": 1.0, "dur": 1.0}},
        ]
        issues, stats = qa_p0.check_source_span_reuse(ok_plan)
        self.assertEqual(issues, [])
        self.assertEqual(stats["intercuts"], 1)

        # Forbidden: overlapping span on canonical clip (even under different file IDs).
        ov_plan = [
            {"start": 0.0, "end": 1.0, "excerpt": {"clip": 1, "start": 0.0, "dur": 1.0}},
            {"start": 1.0, "end": 2.0, "excerpt": {"clip": 2, "start": 0.0, "dur": 1.0}},
            {"start": 2.0, "end": 3.0, "excerpt": {"clip": 3, "start": 0.5, "dur": 1.0}},
        ]
        issues, _ = qa_p0.check_source_span_reuse(ov_plan, canonical_map={1: 1, 2: 2, 3: 1})
        self.assertEqual([x["kind"] for x in issues], ["repeated_footage"])

        # Forbidden: back-to-back A1 -> A2 jump cut.
        jc_plan = [
            {"start": 0.0, "end": 1.0, "excerpt": {"clip": 1, "start": 0.0, "dur": 1.0}},
            {"start": 1.0, "end": 2.0, "excerpt": {"clip": 1, "start": 1.0, "dur": 1.0}},
        ]
        issues, _ = qa_p0.check_source_span_reuse(jc_plan)
        self.assertEqual([x["kind"] for x in issues], ["same_clip_jumpcut"])

        # Allowed: explicit hook callback repeat.
        cb_plan = [
            {"start": 0.0, "end": 1.0, "excerpt": {"clip": 1, "start": 0.0, "dur": 1.0}},
            {"start": 1.0, "end": 2.0, "excerpt": {"clip": 2, "start": 0.0, "dur": 1.0}},
            {"start": 2.0, "end": 3.0, "excerpt": {"clip": 1, "start": 0.0, "dur": 1.0}, "callback": True},
        ]
        issues, stats = qa_p0.check_source_span_reuse(cb_plan)
        self.assertEqual(issues, [])
        self.assertEqual(stats["callbacks"], 1)

    def test_anchor_sync_check(self):
        good = [
            {"start": 0.0, "anchor_t": 0.0},
            {"start": 1.0, "anchor_t": 1.0 + 0.015},
        ]
        bad = [
            {"start": 0.0, "anchor_t": 0.0},
            {"start": 1.0, "anchor_t": 1.12},
        ]
        self.assertTrue(qa_p0._check_anchor_sync(good, fps=24)["ok"])
        self.assertFalse(qa_p0._check_anchor_sync(bad, fps=24)["ok"])

    def test_pure_stdlib_luma_and_double_edge_no_numpy(self):
        # Must work identically under `python -B -S` with numpy=None.
        y_sz = 320 * 180
        frame_sz = y_sz * 3 // 2
        good_frame = bytes([80] * y_sz + [128] * (y_sz // 2))
        crushed_frame = bytes([4] * y_sz + [128] * (y_sz // 2))

        with tempfile.TemporaryDirectory() as tmp:
            fake_vid = Path(tmp) / "v.mp4"
            fake_vid.write_bytes(b"mp4")
            with mock.patch.object(qa_p0, "np", None), \
                 mock.patch.object(qa_p0.media, "ffmpeg_stream_frames", return_value=[good_frame] * 6):
                st = qa_p0._probe_luma_metrics("ffmpeg.exe", fake_vid)
                self.assertIsNotNone(st)
                self.assertEqual(st["p2_luma"], 80.0)
                self.assertEqual(st["pct_y_le_16"], 0.0)
            with mock.patch.object(qa_p0, "np", None), \
                 mock.patch.object(qa_p0.media, "ffmpeg_stream_frames", return_value=[crushed_frame] * 6):
                st_bad = qa_p0._probe_luma_metrics("ffmpeg.exe", fake_vid)
                self.assertEqual(st_bad["p2_luma"], 4.0)
                self.assertEqual(st_bad["pct_y_le_16"], 100.0)

            # Check pure-stdlib edge density spike detector (> 1.35x).
            w, h = 160, 90
            ey = w * h
            clean_y = bytearray([80] * ey)
            for y in range(0, h, 8):
                for x in range(w):
                    clean_y[y * w + x] = 200
            double_y = bytearray(clean_y)
            for y in range(2, h, 4):
                for x in range(w):
                    double_y[y * w + x] = 220
            clean_f = bytes(clean_y) + bytes([128] * (ey // 2))
            double_f = bytes(double_y) + bytes([128] * (ey // 2))
            with mock.patch.object(qa_p0, "np", None), \
                 mock.patch.object(qa_p0.media, "ffmpeg_stream_frames", return_value=[clean_f, double_f, clean_f]):
                res = qa_p0.check_double_edge_ratio("ffmpeg.exe", fake_vid)
                self.assertFalse(res["skipped"])
                self.assertFalse(res["ok"])
                self.assertGreater(res["max_ratio"], 1.35)

    def test_grab_png_falls_back_on_past_eof_seek(self):
        from src.editor import judge
        calls = []

        def fake_ff(argv, **kwargs):
            ss = argv[argv.index("-ss") + 1]
            out = Path(argv[-1])
            calls.append(ss)
            if float(ss) == 0.0:
                out.write_bytes(b"\x89PNG\r\n\x1a\nOK")

        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "tile.png"
            with mock.patch("src.editor.media.ffmpeg_run", side_effect=fake_ff):
                got = judge._grab_png("ffmpeg.exe", "clip.mp4", 9.9, dst)
            self.assertEqual(got, dst)
            self.assertEqual(calls, ["9.900", "0.000"])

    def test_inspect_plan_allows_non_overlapping_intercuts_when_all_clips_used(self):
        from src.editor import judge
        plan = [
            {"start": 0.0, "end": 1.0, "transition": "cut", "excerpt": {"clip": 1, "start": 0.0, "dur": 1.0}},
            {"start": 1.0, "end": 2.0, "transition": "cut", "excerpt": {"clip": 2, "start": 0.0, "dur": 1.0}},
            {"start": 2.0, "end": 3.0, "transition": "cut", "excerpt": {"clip": 1, "start": 1.2, "dur": 1.0}},
        ]
        issues = judge.inspect_plan(plan, clip_count=2, brief=None)
        self.assertEqual([x["kind"] for x in issues], [])


if __name__ == "__main__":
    unittest.main()
