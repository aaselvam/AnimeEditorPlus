"""Unit tests for Phase P2: features, 3D LUTs, reference_profile, motion_compositor, SFX."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.editor import features, finishing, flow_v2, interpolate, limits, luts, media, motion_compositor, paths, qa_p0, reference_profile, sfx, upscale

_SAVED_ENV_KEYS = ("CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "HIP_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS")
_SAVED_ENV = {}


def setUpModule():
    _SAVED_ENV.clear()
    for k in _SAVED_ENV_KEYS:
        _SAVED_ENV[k] = os.environ.get(k)


def tearDownModule():
    for k, val in _SAVED_ENV.items():
        if val is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = val


class FeatureToggleTests(unittest.TestCase):
    def test_defaults_and_aliases(self):
        d = features.normalize_features(None)
        self.assertTrue(d["flow_engine_v2"])
        self.assertTrue(d["motion_compositor"])
        self.assertTrue(d["bridged_transitions"])
        self.assertTrue(d["lut_3d"])
        self.assertTrue(d["upscale_sd"])
        self.assertFalse(d["on_screen_lyrics"])
        self.assertFalse(d["non_indexed_output"])
        self.assertTrue(d["auto_reset_runtime_broker"])
        self.assertTrue(d["sfx_variety"])
        self.assertTrue(d["resolve_baked_export"])

        custom = features.normalize_features({"flow_v2": False, "on_screen_lyrics": "true", "non_indexed_output": 1, "auto_reset_broker": False})
        self.assertFalse(custom["flow_engine_v2"])
        self.assertTrue(custom["on_screen_lyrics"])
        self.assertTrue(custom["non_indexed_output"])
        self.assertFalse(custom["auto_reset_runtime_broker"])

    def test_resolve_edits_dir(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AEP_EDITS_DIR", None)
            self.assertEqual(features.resolve_edits_dir({"non_indexed_output": False}), paths.EDITS)
            self.assertEqual(features.resolve_edits_dir({"non_indexed_output": True}), paths.LOCAL_EDITS)
        with mock.patch.dict(os.environ, {"AEP_EDITS_DIR": r"C:\Temp\aep_edits_test"}):
            self.assertEqual(features.resolve_edits_dir({"non_indexed_output": False}), Path(r"C:\Temp\aep_edits_test"))


class Lut3DTests(unittest.TestCase):
    def test_generate_validate_and_ffmpeg_lut3d_shadow_floor(self):
        ffmpeg = media.ffmpeg()
        with tempfile.TemporaryDirectory() as td:
            cube = luts.ensure_lut("cinema_halation", lut_dir=td)
            self.assertIsNotNone(cube)
            info = luts.validate_cube_lut(cube)
            self.assertTrue(info["ok"], info)
            self.assertEqual(info["size"], 33)
            self.assertEqual(info["entries"], 35937)
            self.assertGreaterEqual(min(info["black_out"]), 0.015)

            # Native returns None
            self.assertIsNone(luts.ensure_lut("native", lut_dir=td))

            # Build graph uses lut3d when enabled
            graph = finishing.build_adjustment_graph(
                "cinema_halation", duration=1.0, framing="full",
                width=320, height=180,
                intro_s=0.0, outro_s=0.0, use_lut_3d=True, lut_dir=td,
            )
            self.assertIn("lut3d=", graph)

            if not ffmpeg:
                return

            # Generate synthetic gradient clip and execute REAL FFmpeg 7.0.1 lut3d pass
            src = Path(td) / "src.aepseg"
            dst = Path(td) / "graded.mp4"
            subprocess.run(
                [
                    str(ffmpeg), "-nostdin", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=1",
                    "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0",
                    "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_range", "tv",
                    "-f", "matroska", str(src),
                ],
                check=True,
            )

            def _run(args):
                media.ffmpeg_run([str(ffmpeg), "-nostdin", "-y", "-v", "error", *args], check=True, timeout=60)

            finishing.apply_adjustment_pass(
                _run, src, dst, 24, graph,
                ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p"],
            )
            self.assertTrue(dst.is_file())
            luma = qa_p0._probe_luma_metrics(ffmpeg, dst, sample_fps=4)
            self.assertIsNotNone(luma)
            self.assertGreaterEqual(luma["p2_luma"], 16.0, luma)
            self.assertLess(luma["pct_y_le_16"], 2.0, luma)


class ReferenceProfileTests(unittest.TestCase):
    def test_style_distance_in_band_vs_crushed(self):
        prof = {"targets": reference_profile.BUILTIN_TARGETS}
        good = reference_profile.compute_style_distance(
            {"y_mean": 74.0, "p2_luma": 20.0, "pct_y_le_16": 0.5, "satavg": 12.0, "median_shot_s": 1.15},
            profile=prof,
        )
        self.assertLess(good["distance"], 1.0)
        self.assertTrue(good["in_band"])

        bad = reference_profile.compute_style_distance(
            {"y_mean": 30.0, "p2_luma": 4.0, "pct_y_le_16": 18.0, "satavg": 35.0, "median_shot_s": 3.5},
            profile=prof,
        )
        self.assertGreater(bad["distance"], 2.0)
        self.assertFalse(bad["in_band"])


class MotionBridgeSfxTests(unittest.TestCase):
    def test_sfx_emits_direction_matched_whoosh_for_motion_bridge(self):
        plan = [
            {"start": 0.0, "end": 1.2, "transition": "cut"},
            {
                "start": 1.2, "end": 2.4, "transition": "whip_right",
                "motion_bridge": {"kind": "motion_carry", "dx": 0.18, "sfx_kind": "whoosh_right", "impact_flash": False},
            },
        ]
        ev = sfx.plan_sfx_events(plan, duration=2.4, sfx_mode="auto")
        self.assertEqual(len(ev["transitions"]), 1)
        self.assertEqual(ev["transitions"][0]["kind"], "whoosh_right")


@unittest.skipUnless(motion_compositor.is_available() and media.ffmpeg(), "Requires cv2/numpy (or .venv) and FFmpeg")
class MotionCompositorTests(unittest.TestCase):
    def test_identity_luma_and_pan_no_black_border(self):
        ffmpeg = media.ffmpeg()
        with tempfile.TemporaryDirectory() as td:
            a_vid = Path(td) / "a.aepseg"
            b_vid = Path(td) / "b.aepseg"
            for p, color in ((a_vid, "0x4080c0"), (b_vid, "0xc07040")):
                subprocess.run(
                    [
                        str(ffmpeg), "-nostdin", "-y", "-v", "error",
                        "-f", "lavfi", "-i", f"color=c={color}:s=320x180:r=24:d=1",
                        "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0",
                        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_range", "tv",
                        "-f", "matroska", str(p),
                    ],
                    check=True,
                )

            # 1) Identity bridge preserves luma within |dY| <= 1.5 and outputs exact frame count
            id_out = Path(td) / "id.aepseg"
            motion_compositor.render_motion_bridge(
                None, a_vid, b_vid, 0, 0, 3, 3,
                {"dx": 0.0, "dy": 0.0, "zoom_peak": 1.0, "rot_deg": 0.0, "substeps": 1},
                id_out, fps=24, width=320, height=180,
            )
            self.assertTrue(id_out.is_file())
            src_y = qa_p0._probe_luma_metrics(ffmpeg, a_vid, sample_fps=24, sample_w=160, sample_h=90, max_frames=3)
            out_y = qa_p0._probe_luma_metrics(ffmpeg, id_out, sample_fps=24, sample_w=160, sample_h=90, max_frames=6)
            self.assertEqual(out_y["frames_sampled"], 6)
            self.assertLessEqual(abs(out_y["per_frame_mean"][0] - src_y["per_frame_mean"][0]), 1.5)

            # 2) Strong pan + zoom-out + roll produces ZERO black border pixels (BORDER_REFLECT_101)
            pan_out = Path(td) / "pan.aepseg"
            motion_compositor.render_motion_bridge(
                None, a_vid, b_vid, 0, 0, 3, 3,
                {"dx": 0.22, "dy": -0.10, "zoom_peak": 0.88, "rot_deg": 8.0, "substeps": 7, "shutter": 0.85},
                pan_out, fps=24, width=320, height=180,
            )
            pan_y = qa_p0._probe_luma_metrics(ffmpeg, pan_out, sample_fps=24, sample_w=160, sample_h=90, max_frames=10)
            self.assertEqual(pan_y["frames_sampled"], 6)
            self.assertGreaterEqual(pan_y["y_min"], 20, f"Unexpected dark/black border pixel: {pan_y}")


class AepsegConcatSyncTests(unittest.TestCase):
    def test_aepseg_concat_zero_frame_drift(self):
        ffmpeg = media.ffmpeg()
        if not ffmpeg:
            self.skipTest("FFmpeg not available")
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            s0, s1 = td / "s0.aepseg", td / "s1.aepseg"
            for p, col, ss in ((s0, "0x303030", "0.083"), (s1, "0xd0d0d0", "0.125")):
                subprocess.run(
                    [
                        str(ffmpeg), "-nostdin", "-y", "-v", "error",
                        "-ss", ss, "-f", "lavfi", "-i", f"color=c={col}:s=64x64:r=24:d=2",
                        "-vf", "setpts=PTS-STARTPTS", "-frames:v", "22",
                        "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0",
                        "-pix_fmt", "yuv420p", "-r", "24", "-f", "matroska", str(p),
                    ],
                    check=True,
                )
            lst = td / "concat.txt"
            lst.write_text(
                f"file '{str(s0).replace(chr(92), '/')}'\nfile '{str(s1).replace(chr(92), '/')}'\n",
                encoding="utf-8",
            )
            raw = td / "raw.aepseg"
            subprocess.run(
                [str(ffmpeg), "-nostdin", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                 "-i", str(lst), "-c", "copy", "-f", "matroska", str(raw)],
                check=True,
            )
            dst = td / "out.mp4"

            def _run(args):
                media.ffmpeg_run([str(ffmpeg), "-nostdin", "-y", "-v", "error", *args], check=True, timeout=60)

            finishing.apply_adjustment_pass(
                _run, raw, dst, 44, "[0:v]null[out]",
                ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p", "-r", "24"],
                fps=24,
            )
            y_sz = 64 * 64
            f_sz = y_sz * 3 // 2
            lumas = [
                buf[0]
                for buf in media.ffmpeg_stream_frames(
                    [str(ffmpeg), "-nostdin", "-v", "error", "-i", str(dst), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                    f_sz, timeout=30,
                )
            ]
            self.assertEqual(len(lumas), 44)
            # Exact cut between dark (0..21) and bright (22..43) with zero duplicate frames
            self.assertLess(lumas[21], 100)
            self.assertGreater(lumas[22], 150)


class BatchingAndHeadroomTests(unittest.TestCase):
    def test_limits_start_headroom_blocks_at_80_pct(self):
        with (
            mock.patch.object(limits, "available_ram", return_value=8 * 1024 ** 3),
            mock.patch.object(limits, "available_commit", return_value=8 * 1024 ** 3),
            mock.patch.object(limits, "HEADROOM_RECHECK_SECONDS", 0.0),
        ):
            with mock.patch.object(limits, "_system_commit_pct", return_value=80.5):
                with self.assertRaises(ValueError):
                    limits.ensure_headroom(starting=True)
                # Mid-run allows 80.5% / 85% up to MAX_SYSTEM_COMMIT_PCT (88%)
                limits.ensure_headroom(starting=False)
            with mock.patch.object(limits, "_system_commit_pct", return_value=85.0):
                limits.ensure_headroom(starting=False)
            with mock.patch.object(limits, "_system_commit_pct", return_value=88.5):
                with self.assertRaises(ValueError):
                    limits.ensure_headroom(starting=False)

    @unittest.skipUnless(motion_compositor.is_available() and media.ffmpeg(), "Requires cv2/numpy (or .venv) and FFmpeg")
    def test_motion_compositor_batch_renders_multiple_bridges_in_one_worker(self):
        ffmpeg = media.ffmpeg()
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            a_vid, b_vid = td / "a.aepseg", td / "b.aepseg"
            for p, color in ((a_vid, "0x4080c0"), (b_vid, "0xc07040")):
                subprocess.run(
                    [
                        str(ffmpeg), "-nostdin", "-y", "-v", "error",
                        "-f", "lavfi", "-i", f"color=c={color}:s=320x180:r=24:d=1",
                        "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0",
                        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_range", "tv",
                        "-f", "matroska", str(p),
                    ],
                    check=True,
                )
            d1, d2 = td / "mb1.aepseg", td / "mb2.aepseg"
            jobs = [
                {
                    "a_path": a_vid, "b_path": b_vid, "a_start_frame": 0, "b_start_frame": 0,
                    "a_frames": 3, "b_frames": 3,
                    "bridge_spec": {"dx": 0.12, "dy": 0.0, "zoom_peak": 1.0, "rot_deg": 0.0},
                    "dest": d1, "fps": 24, "width": 320, "height": 180,
                },
                {
                    "a_path": b_vid, "b_path": a_vid, "a_start_frame": 0, "b_start_frame": 0,
                    "a_frames": 3, "b_frames": 3,
                    "bridge_spec": {"dx": 0.0, "dy": 0.0, "zoom_peak": 1.12, "rot_deg": 2.0},
                    "dest": d2, "fps": 24, "width": 320, "height": 180,
                },
            ]
            status = motion_compositor.render_motion_bridges_batch(jobs)
            self.assertEqual(status[str(d1.resolve())], "")
            self.assertEqual(status[str(d2.resolve())], "")
            for out_p in (d1, d2):
                py = qa_p0._probe_luma_metrics(ffmpeg, out_p, sample_fps=24, sample_w=160, sample_h=90, max_frames=10)
                self.assertEqual(py["frames_sampled"], 6)
                self.assertGreaterEqual(py["y_min"], 20, py)

    def test_upscale_batch_cache_and_grouping(self):
        import shutil
        ffmpeg = media.ffmpeg()
        if not ffmpeg:
            self.skipTest("FFmpeg not available")
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = td / "sd.aepseg"
            subprocess.run(
                [
                    str(ffmpeg), "-nostdin", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=1",
                    "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0",
                    "-pix_fmt", "yuv420p", "-f", "matroska", str(src),
                ],
                check=True,
            )
            calls = []

            def fake_run(_exe, in_dir, out_dir, _mdir, scale=2, model="", gpu_id=0, timeout=180):
                calls.append((scale, len(list(Path(in_dir).glob("*.png")))))
                for f in Path(in_dir).glob("*.png"):
                    shutil.copy2(f, Path(out_dir) / f.name)

            fake_caps = {"available": True, "exe": str(src), "models_dir": str(td), "model": upscale.DEFAULT_MODEL, "reason": ""}
            jobs = [
                {"shot_idx": 0, "clip_path": src, "clip_seconds": 1.0, "src_start": 0.0, "src_dur": 0.25, "src_height": 480, "dest_mp4": td / "u0.aepseg", "src_fps": 24.0},
                {"shot_idx": 1, "clip_path": src, "clip_seconds": 1.0, "src_start": 0.25, "src_dur": 0.25, "src_height": 480, "dest_mp4": td / "u1.aepseg", "src_fps": 24.0},
                {"shot_idx": 2, "clip_path": src, "clip_seconds": 1.0, "src_start": 0.50, "src_dur": 0.25, "src_height": 480, "dest_mp4": td / "u2.aepseg", "src_fps": 24.0},
            ]
            with (
                mock.patch.object(upscale, "capabilities", return_value=fake_caps),
                mock.patch.object(upscale, "_run_realesrgan", side_effect=fake_run),
            ):
                res = upscale.upscale_batch(jobs, cache_dir=td / "cache", scratch_root=td)
                self.assertEqual(len(calls), 1, f"Expected 1 batched GPU call, got {calls}")
                self.assertEqual(len(res), 3)
                # Second pass hits cache -> ZERO extra GPU launches
                res2 = upscale.upscale_batch(jobs, cache_dir=td / "cache", scratch_root=td)
                self.assertEqual(len(calls), 1)
                self.assertTrue(all(v["cached"] for v in res2.values()))
                self.assertTrue(all(v.get("cache_key") for v in res.values()))
                self.assertEqual(
                    {k: v["cache_key"] for k, v in res.items()},
                    {k: v["cache_key"] for k, v in res2.items()},
                )


class PreP3RegressionTests(unittest.TestCase):
    def test_plan_beat_grid_frames_snaps_to_beats_only_with_lead(self):
        # Beats where -0.015s lead shifts rounding (e.g. 1.025s -> frame 24 vs 25 without lead).
        # Off-beat kicks/snares at 1.35s, 2.35s, 3.35s must be ignored.
        beats = [0.0, 1.025, 2.025, 3.025, 4.025, 5.025, 6.0]
        off_kicks = [1.35, 2.35, 3.35, 4.35]
        off_snares = [1.55, 2.55, 3.55, 4.55]
        slots, _drops = flow_v2._plan_beat_grid_frames(
            beats=beats, duration=6.0, start=0.0,
            kicks=off_kicks, snares=off_snares, fps=24, target_shot_s=1.0,
        )
        expected = [round((b - 0.015) * 24) for b in (1.025, 2.025, 3.025, 4.025)]
        without_lead = [round(b * 24) for b in (1.025, 2.025, 3.025, 4.025)]
        self.assertNotEqual(expected, without_lead)
        internal_bounds = [s[0] for s in slots[1:]]
        self.assertEqual(internal_bounds, expected)

    def test_interpolate_cache_key_source_id_ignores_mtime(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "transient.aepseg"
            p.write_bytes(b"fake-video-1")
            os.utime(p, (1000, 1000))
            k1 = interpolate.cache_key(p, 0.0, 1.0, 2, "rife-v4.6", dedup=True, source_id="upscale:abc123")
            p.write_bytes(b"fake-video-2-longer")
            os.utime(p, (999999, 999999))
            k2 = interpolate.cache_key(p, 0.0, 1.0, 2, "rife-v4.6", dedup=True, source_id="upscale:abc123")
            self.assertEqual(k1, k2)
            # Without source_id, key changes when file changes
            k3 = interpolate.cache_key(p, 0.0, 1.0, 2, "rife-v4.6", dedup=True)
            self.assertNotEqual(k1, k3)


if __name__ == "__main__":
    unittest.main()
