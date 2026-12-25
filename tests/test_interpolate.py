"""Unit tests for bounded Flowframes interpolation wrapper (src/editor/interpolate.py)."""
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.editor import edit, flow, interpolate, media, render, velocity
from src.resolve import xml


def _make_fake_flowframes(root, with_models=True):
    ncnn = Path(root) / "FlowframesData" / "pkgs" / "rife-ncnn"
    ncnn.mkdir(parents=True, exist_ok=True)
    (ncnn / "rife-ncnn-vulkan.exe").write_bytes(b"MZ" + b"\x00" * 64)
    if with_models:
        for name in ("rife-v3.1", "rife-anime"):
            mdir = ncnn / name
            mdir.mkdir(parents=True, exist_ok=True)
            (mdir / "flownet.bin").write_bytes(b"\x01" * 2048)
            (mdir / "flownet.param").write_bytes(b"7767517\n" + b"0 " * 40)
    return Path(root)


class InterpolateGuardrailsTest(unittest.TestCase):
    def test_capabilities_missing_dir(self):
        caps = interpolate.capabilities(Path(tempfile.gettempdir()) / "nonexistent_ff_xyz")
        self.assertFalse(caps["available"])
        self.assertIn("not found", caps["reason"])

    def test_capabilities_missing_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_fake_flowframes(tmp, with_models=False)
            caps = interpolate.capabilities(tmp)
            self.assertFalse(caps["available"])
            self.assertIn("No RIFE-NCNN model weights", caps["reason"])

    def test_capabilities_ready_and_model_preference(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_fake_flowframes(tmp, with_models=True)
            caps = interpolate.capabilities(tmp)
            self.assertTrue(caps["available"])
            self.assertEqual(caps["default_model"], "rife-anime")
            self.assertEqual(interpolate.resolve_model("auto", tmp).name, "rife-anime")
            self.assertEqual(interpolate.resolve_model("rife-v3.1", tmp).name, "rife-v3.1")
            self.assertIsNone(interpolate.resolve_model("does-not-exist", tmp))

    def test_plan_window_rejects_long_clip_explosion(self):
        # A 15-second untrimmed clip must NEVER be accepted.
        plan = interpolate.plan_window(clip_seconds=20.0, src_start=1.0, src_dur=15.0, factor=2, max_factor=2)
        self.assertFalse(plan["ok"])
        self.assertIn("exceeds 2x cap", plan["reason"])

    def test_plan_window_downgrades_4x_to_2x_when_over_4x_cap(self):
        # 2.2s exceeds 4x cap (1.5s) but fits 2x cap (3.5s) -> auto-downgrade to 2x.
        plan = interpolate.plan_window(clip_seconds=10.0, src_start=2.0, src_dur=2.2, factor=4, max_factor=4)
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["factor"], 2)
        self.assertAlmostEqual(plan["target_fps"], 48.0, places=2)

    def test_plan_window_allows_short_4x_and_respects_max_factor(self):
        plan4 = interpolate.plan_window(clip_seconds=10.0, src_start=1.0, src_dur=1.1, factor=4, max_factor=4)
        self.assertTrue(plan4["ok"])
        self.assertEqual(plan4["factor"], 4)
        self.assertAlmostEqual(plan4["target_fps"], 96.0, places=2)

        # When max_factor=2, 4x request is clamped to 2x.
        plan2 = interpolate.plan_window(clip_seconds=10.0, src_start=1.0, src_dur=1.1, factor=4, max_factor=2)
        self.assertTrue(plan2["ok"])
        self.assertEqual(plan2["factor"], 2)

    def test_scene_cut_splitting_protects_boundaries(self):
        cuts = interpolate.detect_internal_cuts([0.5, 2.0, 2.5, 5.0], trim_start=1.5, trim_end=3.0, src_fps=24.0)
        # 2.0s -> frame 12, 2.5s -> frame 24; 0.5 and 5.0 are outside.
        self.assertEqual(cuts, [12, 24])
        frames = [Path(f"f{i:03d}.jpg") for i in range(36)]
        segs = interpolate.split_frame_segments(frames, cuts)
        self.assertEqual([len(s) for s in segs], [12, 12, 12])

    def test_cache_lru_eviction(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            f1 = d / "a.mp4"
            f2 = d / "b.mp4"
            f3 = d / "c.mp4"
            f1.write_bytes(b"x" * 1000)
            f2.write_bytes(b"x" * 1000)
            f3.write_bytes(b"x" * 1000)
            os.utime(f1, (100, 100))
            os.utime(f2, (200, 200))
            os.utime(f3, (300, 300))
            removed = interpolate.enforce_cache_cap(d, max_bytes=2100)
            self.assertEqual(removed, 1)
            self.assertFalse(f1.exists())
            self.assertTrue(f2.exists())
            self.assertTrue(f3.exists())

    def test_temp_cleanup_guaranteed_on_rife_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            ff_root = _make_fake_flowframes(Path(tmp) / "ff", with_models=True)
            work = Path(tmp) / "work"
            work.mkdir()
            src = Path(tmp) / "src.mp4"
            src.write_bytes(b"fake")
            dest = work / "out.mp4"

            def fake_ffmpeg(argv, **kwargs):
                # Populate fake extracted frames in the raw dir.
                out_pattern = Path(argv[-1])
                for i in range(1, 13):
                    (out_pattern.parent / f"{i:08d}.jpg").write_bytes(b"\xff\xd8\xff\xd9")

            with mock.patch.object(media, "ffmpeg", return_value=Path("ffmpeg.exe")), \
                 mock.patch.object(media, "ffmpeg_run", side_effect=fake_ffmpeg), \
                 mock.patch.object(interpolate, "_run_rife_ncnn", side_effect=ValueError("simulated crash")):
                with self.assertRaises(ValueError):
                    interpolate.interpolate_window(
                        clip_path=src, clip_seconds=5.0, src_start=1.0, src_dur=0.5,
                        dest_mp4=dest, base_dir=ff_root, device="gpu", scratch_root=work,
                    )
            # Zero leftover _interp_tmp_* directories after crash!
            leftovers = list(work.glob("_interp_tmp_*"))
            self.assertEqual(leftovers, [])


class InterpolatePipelineIntegrationTest(unittest.TestCase):
    def test_velocity_min_speed_and_recommended_factor(self):
        # Fast ramp never needs Flowframes interpolation.
        fast = velocity.riser_accel(1.8, target_avg=1.55, min_rate=1.05, max_rate=3.0)
        self.assertGreaterEqual(velocity.min_speed(fast), 1.0)
        self.assertEqual(velocity.recommended_interp_factor(fast, max_factor=4), 1)

        # Classic whip U-curve dips into ~0.55x trough -> 2x.
        u = velocity.whip_u_curve(2.4, target_avg=1.0, depth=0.45)
        low = velocity.min_speed(u)
        self.assertLess(low, 0.85)
        self.assertEqual(velocity.recommended_interp_factor(u, max_factor=2), 2)
        spans = velocity.slowmo_source_spans(u, threshold=0.92)
        self.assertTrue(len(spans) >= 1)
        self.assertLess(spans[0][1] - spans[0][0], u["src_dur"])

        # Deep slow-mo drop (< 0.48x) recommends 4x when max_factor=4, 2x when max_factor=2.
        deep = velocity.constant_curve(1.0, rate=0.42)
        self.assertEqual(velocity.recommended_interp_factor(deep, max_factor=2), 2)
        self.assertEqual(velocity.recommended_interp_factor(deep, max_factor=4), 4)

    def test_select_candidates_prioritizes_apex_and_respects_budget(self):
        clips = [edit.Clip(Path(f"c{i}.mp4"), 1920, 1080, 240, 24.0) for i in range(6)]
        u = velocity.whip_u_curve(2.0, target_avg=1.0, depth=0.45)
        apex = velocity.apex_lock_ramp(2.0, 2.0, 0.9, 1.0, hold_speed=0.48)
        plan = []
        for i in range(6):
            item = {
                "start": i * 2.0, "end": (i + 1) * 2.0,
                "excerpt": {"clip": i + 1, "start": 1.0, "dur": 2.0},
                "speed": apex if i == 4 else u,
            }
            if i == 4:
                item["planned_apex"] = {"src_apex": 0.9, "tl_apex": 1.0}
            plan.append(item)
        chosen = interpolate.select_candidates(plan, clips, duration=15.0, max_factor=2, max_shots=2, max_total_source_s=5.0)
        self.assertEqual(len(chosen), 2)
        self.assertIn(4, chosen)
        self.assertEqual(chosen[4]["reason"], "apex_slowmo")

    def test_render_shot_disables_blend_ghosting_when_proxy_active(self):
        clip = edit.Clip(Path("orig.mp4"), 1920, 1080, 240, 24.0)
        curve = velocity.whip_u_curve(2.0, target_avg=1.0, depth=0.45)
        item = {
            "start": 0.0, "end": 2.0,
            "excerpt": {"clip": 1, "start": 2.0, "dur": 2.0},
            "speed": curve, "effect": "none", "transition": "cut",
        }
        captured_cmds = []

        def fake_run(args, timeout=600):
            captured_cmds.append(list(args))

        with mock.patch.object(render, "run", side_effect=fake_run):
            # Without proxy -> minterpolate=mi_mode=blend IS present.
            render.render_shot([clip], item, Path("shot_a.mp4"))
            # With proxy -> minterpolate AND tmix smearing are REMOVED, input is proxy!
            proxy = {"path": Path("proxy_48fps.mp4"), "trim_start": 1.92, "fps": 48.0, "factor": 2}
            render.render_shot([clip], item, Path("shot_b.mp4"), interp_proxy=proxy)

        vf_no_proxy = captured_cmds[0][captured_cmds[0].index("-vf") + 1]
        vf_proxy = captured_cmds[1][captured_cmds[1].index("-vf") + 1]
        in_proxy = captured_cmds[1][captured_cmds[1].index("-i") + 1]
        self.assertIn("minterpolate=fps=24:mi_mode=blend", vf_no_proxy)
        self.assertNotIn("minterpolate", vf_proxy)
        self.assertNotIn("tmix=frames=3", vf_proxy)
        self.assertEqual(in_proxy, "proxy_48fps.mp4")

    def test_elastic_snap_widens_slowdown_only_when_enabled_and_short(self):
        # Target phrase boundary at +1.15s for a 0.75s source clip -> speed 0.652x.
        targets = [(1.15, 6.0, True, "beat")]
        times = [1.15]
        # Default (Flowframes off, floor 0.85x): refuses 0.65x stretch.
        play_off, _s, spd_off, hit_off = flow._elastic_snap(0.0, 0.75, 10.0, 10.0, targets, times, True, min_elastic_speed=0.85)
        self.assertFalse(hit_off)
        self.assertAlmostEqual(spd_off, 1.0, places=3)
        # Flowframes on (floor 0.60x): cleanly locks the beat at ~0.652x!
        play_on, _s2, spd_on, hit_on = flow._elastic_snap(0.0, 0.75, 10.0, 10.0, targets, times, True, min_elastic_speed=0.60)
        self.assertTrue(hit_on)
        self.assertAlmostEqual(play_on, 1.15, places=3)
        self.assertLess(spd_on, 0.70)
        # Safety: long 3.2s clip must NOT stretch deeply (< 0.85x) even when Flowframes is on.
        long_targets = [(4.8, 6.0, True, "beat")]
        _pl, _sl, spd_long, hit_long = flow._elastic_snap(0.0, 3.2, 10.0, 10.0, long_targets, [4.8], True, min_elastic_speed=0.60)
        self.assertFalse(hit_long)
        self.assertAlmostEqual(spd_long, 1.0, places=3)

    def test_resolve_xml_exports_48fps_proxy_and_comment(self):
        with tempfile.TemporaryDirectory() as tmp:
            proxy_path = Path(tmp) / "shot-000-2x.mp4"
            proxy_path.write_bytes(b"mp4")
            music_path = Path(tmp) / "song.wav"
            music_path.write_bytes(b"wav")
            out_xml = Path(tmp) / "AnimeEditorPlus.xml"
            proxy_clip = edit.Clip(proxy_path, 1920, 1080, 96, 48.0)
            curve = velocity.whip_u_curve(2.0, target_avg=1.0, depth=0.45)
            kfs = velocity.resolve_keyframes(curve, 48, 0, 48.0, 24)
            shot = edit.Shot(
                clip=proxy_clip, start=0, end=48, source_in=0, source_out=96,
                speed=1.0, speed_preset="whip_u_curve", speed_keyframes=kfs,
                interp={"factor": 2, "fps": 48.0, "model": "rife-v3.1", "proxy": str(proxy_path)},
            )
            xml.export(out_xml, [shot], music_path, "Test Interp")
            text = out_xml.read_text(encoding="utf-8")
            self.assertIn("shot-000-2x.mp4", text)
            self.assertIn("<timebase>48</timebase>", text)
            self.assertIn("interp: flowframes 48fps (rife-v3.1)", text)
            self.assertIn("<effectid>timeremap</effectid>", text)


class InterpolateDedupTest(unittest.TestCase):
    def test_dedup_segment_frames_collapses_runs_and_flags_static_holds(self):
        sz = interpolate.eye.SCALE_W * interpolate.eye.SCALE_H
        lum_a = bytes([20] * sz)
        lum_b = bytes([110] * sz)
        lum_c = bytes([210] * sz)
        lum_h = bytes([60] * sz)

        # [A, A, B, B, C, C, C] -> [(A, 2), (B, 2), (C, 3)]
        frames = [Path(f"f{i}.jpg") for i in range(7)]
        lumas = [lum_a, lum_a, lum_b, lum_b, lum_c, lum_c, lum_c]
        groups = interpolate.dedup_segment_frames(frames, lumas, threshold=2.2, max_interp_run=6)
        self.assertEqual([(g.frame, g.run) for g in groups], [(frames[0], 2), (frames[2], 2), (frames[4], 3)])
        self.assertTrue(all(not g.is_hold for g in groups))
        self.assertEqual(sum(g.run for g in groups), len(frames))

        # Static hold (> 6 frames) is flagged is_hold=True while <= 6 is not.
        hold_frames = [Path(f"h{i}.jpg") for i in range(15)]
        hold_lumas = [lum_h] * 7 + [lum_a] * 6 + [lum_b] * 2
        hold_groups = interpolate.dedup_segment_frames(hold_frames, hold_lumas, threshold=2.2, max_interp_run=6)
        self.assertEqual([(g.frame, g.run, g.is_hold) for g in hold_groups], [
            (hold_frames[0], 7, True),
            (hold_frames[7], 6, False),
            (hold_frames[13], 2, False),
        ])
        self.assertEqual(sum(g.run for g in hold_groups), len(hold_frames))

    def test_reconstruct_dedup_frames_evenly_spaced_and_holds(self):
        # 3 unique cels with runs [2, 2, 3], factor=2, passes=3 (P=8) -> 14 output frames.
        dense = list(range(24))  # 3 cels * 8 dense sub-frames
        out = interpolate.reconstruct_dedup_frames(dense, runs=[2, 2, 3], factor=2, passes=3, max_interp_run=6)
        self.assertEqual(len(out), (2 + 2 + 3) * 2)
        # Cel 0 (run=2, factor=2, P=8) -> evenly-spaced [0, 2, 4, 6]
        self.assertEqual(out[0:4], [0, 2, 4, 6])
        # Cel 1 (run=2, factor=2, P=8) -> evenly-spaced [8, 10, 12, 14]
        self.assertEqual(out[4:8], [8, 10, 12, 14])
        # Final cel 2 (tail hold) -> U_2 (16) repeated 6 times
        self.assertEqual(out[8:14], [16] * 6)

        # Static hold in middle (run=8 > max_interp_run=6) repeats U_1 cleanly instead of smearing.
        dense_hold = list(range(12))  # 3 cels * 4 dense sub-frames (passes=2)
        out_hold = interpolate.reconstruct_dedup_frames(dense_hold, runs=[2, 8, 2], factor=2, passes=2, max_interp_run=6)
        self.assertEqual(len(out_hold), (2 + 8 + 2) * 2)
        self.assertEqual(out_hold[0:4], [0, 1, 2, 3])
        self.assertEqual(out_hold[4:20], [4] * 16)
        self.assertEqual(out_hold[20:24], [8] * 4)

    def test_cache_key_differs_between_dedup_and_nondedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "clip.mp4"
            clip.write_bytes(b"mp4data")
            k_true = interpolate.cache_key(clip, 1.0, 2.5, 2, "rife-v3.1", dedup=True)
            k_false = interpolate.cache_key(clip, 1.0, 2.5, 2, "rife-v3.1", dedup=False)
            self.assertNotEqual(k_true, k_false)

    def test_extract_luma_stream_falls_back_on_count_mismatch(self):
        sz = interpolate.eye.SCALE_W * interpolate.eye.SCALE_H
        with mock.patch.object(media, "ffmpeg_stream_frames", return_value=iter([bytes(sz)] * 5)):
            self.assertIsNone(interpolate._extract_luma_stream(Path("ffmpeg.exe"), Path("clip.mp4"), 0.0, 1.0, 6))
        with mock.patch.object(media, "ffmpeg_stream_frames", return_value=iter([bytes(sz)] * 6)):
            res = interpolate._extract_luma_stream(Path("ffmpeg.exe"), Path("clip.mp4"), 0.0, 1.0, 6)
            self.assertIsNotNone(res)
            self.assertEqual(len(res), 6)

    def test_interpolate_window_dedup_runs_rife_on_unique_cels_and_reports_telemetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            ff_root = _make_fake_flowframes(Path(tmp) / "ff", with_models=True)
            work = Path(tmp) / "work"
            work.mkdir()
            src = Path(tmp) / "src.mp4"
            src.write_bytes(b"fake")
            dest = work / "out.mp4"

            sz = interpolate.eye.SCALE_W * interpolate.eye.SCALE_H
            # 12 frames animated on 2s/3s -> 5 unique cels [A,A, B,B, C,C,C, D,D, E,E,E]
            lumas = (
                [bytes([10] * sz)] * 2
                + [bytes([60] * sz)] * 2
                + [bytes([120] * sz)] * 3
                + [bytes([180] * sz)] * 2
                + [bytes([240] * sz)] * 3
            )
            rife_input_counts = []
            encoded_frame_counts = []

            def fake_ffmpeg(argv, **kwargs):
                out_arg = Path(argv[-1])
                if out_arg.name in ("%08d.jpg", "%08d.png"):
                    ext = out_arg.suffix
                    for i in range(1, 13):
                        (out_arg.parent / f"{i:08d}{ext}").write_bytes(b"\x89PNG\r\n\x1a\n")
                else:
                    in_pattern = Path(argv[argv.index("-i") + 1])
                    ext = in_pattern.suffix
                    encoded_frame_counts.append(len(list(in_pattern.parent.glob(f"*{ext}"))))
                    out_arg.write_bytes(b"mp4")

            def fake_rife(exe, in_dir, out_dir, model_dir, img_ext="png", **kwargs):
                ins = sorted(Path(in_dir).glob(f"*.{img_ext}"))
                rife_input_counts.append(len(ins))
                seq = 1
                for f in ins:
                    data = f.read_bytes()
                    (Path(out_dir) / f"{seq:08d}.{img_ext}").write_bytes(data)
                    seq += 1
                    (Path(out_dir) / f"{seq:08d}.{img_ext}").write_bytes(data)
                    seq += 1

            fake_clip = edit.Clip(dest, 1920, 1080, 24, 48.0)
            with mock.patch.object(media, "ffmpeg", return_value=Path("ffmpeg.exe")), \
                 mock.patch.object(media, "ffmpeg_run", side_effect=fake_ffmpeg), \
                 mock.patch.object(media, "inspect_mp4", return_value=fake_clip), \
                 mock.patch.object(interpolate, "_extract_luma_stream", return_value=lumas), \
                 mock.patch.object(interpolate, "_run_rife_ncnn", side_effect=fake_rife), \
                 mock.patch.object(interpolate, "detect_pixel_cuts_and_flashes", return_value=([], [])):
                info = interpolate.interpolate_window(
                    clip_path=src, clip_seconds=5.0, src_start=1.0, src_dur=0.5,
                    dest_mp4=dest, factor=2, base_dir=ff_root, device="gpu",
                    scratch_root=work, dedup=True,
                )

            # P0 caps legacy models (rife-anime / rife-v3.x) strictly to 1 pass (no 3-pass 8x cascade)!
            self.assertEqual(rife_input_counts, [5])
            # Reconstructed exact 12 * 2 = 24 frames!
            self.assertEqual(encoded_frame_counts, [24])
            self.assertEqual(info["in_frames"], 12)
            self.assertEqual(info["out_frames"], 24)
            self.assertTrue(info["dedup"])
            self.assertEqual(info["unique_cels"], 5)
            self.assertAlmostEqual(info["dedup_ratio"], round(1.0 - 5 / 12, 3), places=3)


if __name__ == "__main__":
    unittest.main()
