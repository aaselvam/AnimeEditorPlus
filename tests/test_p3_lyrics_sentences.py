"""Unit tests for Phase P3: sign-constrained Flow V2.2, hero breathing shots,
batched RIFE, lut3d full-range roundtrip, overscan/polar blur, SentenceGraph,
SigLIP margin roles, kinetic typography, and upgraded measure_rendered_sync.
"""
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.editor import (
    audio,
    features,
    finishing,
    flow_v2,
    interpolate,
    kinetic_text,
    luts,
    media,
    motion_compositor,
    qa_p0,
    sentences,
    siglip_retrieval,
)


class SignConstrainedFlowAndHeroTests(unittest.TestCase):
    def test_flow_v22_weights_satisfy_physical_signs(self):
        for name, w in flow_v2.FLOW_V22_WEIGHTS.items():
            if name == "role_mismatch":
                self.assertLessEqual(w, 0.0, f"{name} must be <= 0, got {w}")
            else:
                self.assertGreaterEqual(w, 0.0, f"{name} must be >= 0, got {w}")

    def test_hero_breathing_slots_emitted(self):
        beats = [i * 0.5 for i in range(52)]  # 25s @ 120 BPM
        slots, _drops = flow_v2._plan_beat_grid_frames(
            beats=beats, duration=25.0, start=0.0, fps=24, target_shot_s=1.15,
            hero_breathing_shots=True,
        )
        durs = [(ef - sf) / 24.0 for sf, ef, _, _ in slots]
        hero_count = sum(1 for d in durs if d >= 2.0)
        self.assertGreaterEqual(hero_count, 2, f"Expected >=2 hero slots >=2.0s, got durs={durs}")

    def test_merge_contiguous_hero_spans(self):
        pool = [
            {
                "subclip_id": "a1", "parent_name": "p.mp4", "in_t": 1.0, "out_t": 2.2,
                "duration": 1.2, "coolness_pct": 70, "curated": False,
                "entry_window": {"pattern_class": "orbit_R"}, "exit_window": {"pattern_class": "orbit_R"},
            },
            {
                "subclip_id": "a2", "parent_name": "p.mp4", "in_t": 2.3, "out_t": 3.8,
                "duration": 1.5, "coolness_pct": 92, "curated": True,
                "entry_window": {"pattern_class": "orbit_R"}, "exit_window": {"pattern_class": "push_in"},
            },
        ]
        extras = flow_v2._merge_contiguous_hero_spans(pool)
        self.assertEqual(len(extras), 1)
        m = extras[0]
        self.assertAlmostEqual(m["duration"], 2.8, places=2)
        self.assertEqual(m["entry_window"]["pattern_class"], "orbit_R")
        self.assertEqual(m["exit_window"]["pattern_class"], "push_in")
        self.assertEqual(m["coolness_pct"], 92)
        self.assertTrue(m["curated"])

    def test_feature_defaults_include_p3_toggles(self):
        f = features.normalize_features(None)
        self.assertTrue(f["hero_breathing_shots"])
        self.assertTrue(f["lyric_beat_mapping"])
        self.assertFalse(f["on_screen_lyrics"])


class SentenceGraphAndSiglipTests(unittest.TestCase):
    def test_sentence_graph_clauses_anchor_and_instrumental_gaps(self):
        lyrics_pack = {
            "lines": [
                {
                    "start": 2.5, "end": 5.5,
                    "text": "If I turn around now he dies",
                    "words": [
                        {"start": 2.5, "end": 2.8, "word": "If"},
                        {"start": 2.8, "end": 3.0, "word": "I"},
                        {"start": 3.0, "end": 3.4, "word": "turn"},
                        {"start": 3.4, "end": 3.9, "word": "around"},
                        {"start": 3.9, "end": 4.2, "word": "now"},
                        {"start": 4.2, "end": 4.6, "word": "he"},
                        {"start": 4.6, "end": 5.5, "word": "dies"},
                    ],
                },
                {
                    "start": 9.0, "end": 10.2,
                    "text": "Run fast",
                    "words": [
                        {"start": 9.0, "end": 9.5, "word": "Run"},
                        {"start": 9.5, "end": 10.2, "word": "fast"},
                    ],
                },
            ],
        }
        heard = {"beats": [(i * 0.5, 0.5) for i in range(26)], "drops": [11.0]}
        sg = sentences.build_sentence_graph(lyrics_pack, heard, start=0.0, duration=13.0)
        self.assertTrue(sg["has_lyrics"])
        self.assertEqual(len(sg["clauses"]), 2)
        self.assertEqual(sg["clauses"][0]["anchor_word"].lower(), "dies")
        self.assertEqual(sg["clauses"][0]["mode"], "lyric_hold")
        self.assertEqual(sg["clauses"][1]["mode"], "lyric_flow")
        # Expect instrumental gaps: [0, 2.5], [5.5, 9.0], [10.2, 13.0]
        self.assertEqual(len(sg["instrumental_gaps"]), 3)
        self.assertTrue(sentences.is_in_instrumental_gap(1.0, sg))
        self.assertTrue(sentences.is_in_instrumental_gap(7.0, sg))
        self.assertFalse(sentences.is_in_instrumental_gap(3.5, sg))

    def test_siglip_margin_roles(self):
        role, gap = siglip_retrieval.classify_scores_with_margin({"action_battle": 0.42, "character_acting": 0.41}, margin=0.02)
        self.assertEqual(role, "uncertain")
        self.assertLess(gap, 0.02)
        role2, gap2 = siglip_retrieval.classify_scores_with_margin({"aerial_projectile": 0.55, "action_battle": 0.40}, margin=0.02)
        self.assertEqual(role2, "aerial_projectile")
        self.assertGreaterEqual(gap2, 0.14)


class KineticTextTests(unittest.TestCase):
    def test_quadrant_lock_timing_and_instrumental_suppression(self):
        # Top-right has lowest salience -> top_right selected
        q = kinetic_text.select_negative_space_quadrant([[0.8, 0.1], [0.9, 0.7]])
        self.assertEqual(q, "top_right")

        cl = {
            "id": "c00", "start": 2.0, "end": 4.0, "mode": "lyric_hold", "is_drop": False,
            "anchor_index": 1,
            "words": [
                {"start": 2.0, "end": 2.5, "word": "HOLD"},
                {"start": 2.5, "end": 3.5, "word": "FIRE"},
            ],
        }
        # Word onset 2.0s @ 24fps = f48, minus 1f lead = f47
        self.assertEqual(kinetic_text.visible_words_at_frame(cl, 46, fps=24), [])
        v47 = kinetic_text.visible_words_at_frame(cl, 47, fps=24)
        self.assertEqual([(w["word"], is_a) for w, is_a in v47], [("HOLD", False)])
        # Word 2 onset 2.5s @ 24fps = f60, minus 1f lead = f59
        v59 = kinetic_text.visible_words_at_frame(cl, 59, fps=24)
        self.assertEqual([(w["word"], is_a) for w, is_a in v59], [("HOLD", False), ("FIRE", True)])

        sg = {"clauses": [cl], "instrumental_gaps": [{"start": 0.0, "end": 1.8, "duration": 1.8}]}
        self.assertIsNone(kinetic_text.active_clause_at_time(sg, 0.8))
        self.assertIsNotNone(kinetic_text.active_clause_at_time(sg, 2.2))

        # Disabled toggle is a pure no-op
        self.assertFalse(kinetic_text.apply_kinetic_lyrics("a.mp4", "b.mp4", sg, enabled=False))

    def test_balanced_wrap_prevents_non_anchor_orphan(self):
        # 3 words without anchor: never "SHE'S GOT / IT"
        lines = kinetic_text._balanced_wrap_tokens([("SHE'S", False), ("GOT", False), ("IT", False)], max_chars=10, max_lines=2)
        self.assertLessEqual(len(lines), 2)
        if len(lines) == 2:
            self.assertGreaterEqual(len(lines[1]), 2)
        # Explicit anchor word MAY sit alone on line 2
        lines_a = kinetic_text._balanced_wrap_tokens([("SHE'S", False), ("GOT", False), ("IT", True), ("NOW", True)], max_chars=10, max_lines=2)
        self.assertLessEqual(len(lines_a), 2)
        # Short phrase fits cleanly on 1 line
        one = kinetic_text._balanced_wrap_tokens([("SHE'S", False), ("GOT", False), ("IT", False)], max_chars=16, max_lines=2)
        self.assertEqual(len(one), 1)

    def test_align_beat_phase_and_tempo_fixes_half_phase(self):
        # Beat tracker locked on off-beat "and" (0.25, 0.75, 1.25...) while kicks hit 0.5, 1.0, 1.5...
        wrong_beats = [(0.25 + 0.5 * i, 0.5) for i in range(20)]
        kicks = [(0.50 + 0.5 * i, 1.0) for i in range(20)]
        snares = [(1.00 + 1.0 * i, 0.9) for i in range(10)]
        aligned, info = audio.align_beat_phase_and_tempo(wrong_beats, kicks=kicks, snares=snares, start=0.0, duration=10.0)
        self.assertEqual(info["mode"], "half_phase")
        # Aligned beats must now sit within 10ms of real kicks
        self.assertLess(min(abs(b[0] - 1.0) for b in aligned), 0.01)


class BatchedRifeAndLutRangeTests(unittest.TestCase):
    def test_interpolate_batch_single_launch_and_cache(self):
        ffmpeg = media.ffmpeg()
        if not ffmpeg:
            self.skipTest("FFmpeg not available")
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = td / "clip.aepseg"
            subprocess.run(
                [
                    str(ffmpeg), "-nostdin", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=24:duration=2",
                    "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0",
                    "-pix_fmt", "yuv420p", "-f", "matroska", str(src),
                ],
                check=True,
            )
            calls = []

            def fake_rife(exe, in_dir, out_dir, model_dir, img_ext="png", gpu_id=0, uhd=False, threads="1:1:1", timeout=90, tta=False):
                ins = sorted(Path(in_dir).glob(f"*.{img_ext}"))
                calls.append(len(ins))
                seq = 1
                for f in ins:
                    shutil.copy2(f, Path(out_dir) / f"{seq:08d}.{img_ext}"); seq += 1
                    shutil.copy2(f, Path(out_dir) / f"{seq:08d}.{img_ext}"); seq += 1

            fake_caps = {"available": True, "exe": str(src), "models": ["rife-v4.6"], "default_model": "rife-v4.6", "reason": ""}
            jobs = [
                {"shot_idx": 0, "clip_path": src, "clip_seconds": 2.0, "src_start": 0.0, "src_dur": 0.4, "dest_mp4": td / "r0.aepseg", "src_fps": 24.0, "factor": 2},
                {"shot_idx": 1, "clip_path": src, "clip_seconds": 2.0, "src_start": 0.6, "src_dur": 0.4, "dest_mp4": td / "r1.aepseg", "src_fps": 24.0, "factor": 2},
            ]
            with (
                mock.patch.object(interpolate, "capabilities", return_value=fake_caps),
                mock.patch.object(interpolate, "resolve_model", return_value=td),
                mock.patch.object(interpolate, "detect_vulkan_gpu_index", return_value=0),
                mock.patch.object(interpolate, "_run_rife_ncnn", side_effect=fake_rife),
            ):
                res, launches = interpolate.interpolate_batch(jobs, cache_dir=td / "cache", scratch_root=td)
                self.assertEqual(launches, 1)
                self.assertEqual(len(calls), 1)
                self.assertEqual(len(res), 2)
                # Second call hits cache -> 0 launches!
                res2, launches2 = interpolate.interpolate_batch(jobs, cache_dir=td / "cache", scratch_root=td)
                self.assertEqual(launches2, 0)
                self.assertTrue(all(v["cached"] for v in res2.values()))

    def test_identity_cube_lut_full_range_roundtrip(self):
        ffmpeg = media.ffmpeg()
        if not ffmpeg:
            self.skipTest("FFmpeg not available")
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cube = td / "identity.cube"
            n = 17
            lines = [f"LUT_3D_SIZE {n}"]
            for b in range(n):
                for g in range(n):
                    for r in range(n):
                        lines.append(f"{r/(n-1):.6f} {g/(n-1):.6f} {b/(n-1):.6f}")
            cube.write_text("\n".join(lines) + "\n", encoding="utf-8")

            src = td / "src.aepseg"
            dst = td / "out.mp4"
            subprocess.run(
                [
                    str(ffmpeg), "-nostdin", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=0x6080a0:s=160x90:r=24:d=0.5",
                    "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0",
                    "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_range", "tv",
                    "-f", "matroska", str(src),
                ],
                check=True,
            )
            lut_flt = luts.ffmpeg_lut3d_filter(cube)
            graph = (
                f"[0:v]{finishing.TV_BT709_SCALE},format=yuv420p,"
                f"scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=full:flags=accurate_rnd+full_chroma_int,"
                f"format=gbrp,{lut_flt},"
                f"scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=full:out_range=tv:flags=accurate_rnd+full_chroma_int,"
                f"format=yuv420p[out]"
            )
            def _run(args):
                media.ffmpeg_run([str(ffmpeg), "-nostdin", "-y", "-v", "error", *args], check=True, timeout=60)
            finishing.apply_adjustment_pass(
                _run, src, dst, 12, graph,
                ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p"],
            )
            y0 = qa_p0._probe_luma_metrics(ffmpeg, src, sample_fps=24, sample_w=160, sample_h=90, max_frames=4)
            y1 = qa_p0._probe_luma_metrics(ffmpeg, dst, sample_fps=24, sample_w=160, sample_h=90, max_frames=4)
            self.assertLessEqual(abs(y1["y_mean"] - y0["y_mean"]), 1.5, (y0, y1))

    @unittest.skipUnless(motion_compositor.is_available() and media.ffmpeg(), "Requires cv2/numpy and FFmpeg")
    def test_motion_compositor_polar_blur_no_black_border(self):
        ffmpeg = media.ffmpeg()
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            a_vid, b_vid = td / "a.aepseg", td / "b.aepseg"
            for p, col in ((a_vid, "0x5090d0"), (b_vid, "0xd08050")):
                subprocess.run(
                    [
                        str(ffmpeg), "-nostdin", "-y", "-v", "error",
                        "-f", "lavfi", "-i", f"color=c={col}:s=320x180:r=24:d=1",
                        "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0",
                        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_range", "tv",
                        "-f", "matroska", str(p),
                    ],
                    check=True,
                )
            out = td / "polar.aepseg"
            motion_compositor.render_motion_bridge(
                None, a_vid, b_vid, 0, 0, 3, 3,
                {"dx": 0.0, "dy": 0.0, "zoom_peak": 1.16, "rot_deg": 10.0, "shutter": 0.85},
                out, fps=24, width=320, height=180,
            )
            py = qa_p0._probe_luma_metrics(ffmpeg, out, sample_fps=24, sample_w=160, sample_h=90, max_frames=10)
            self.assertEqual(py["frames_sampled"], 6)
            self.assertGreaterEqual(py["y_min"], 20, py)


if __name__ == "__main__":
    unittest.main()
