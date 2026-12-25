"""Unit tests for Phase P1 modules & fixes.

Covers:
  - Synthetic-only max(prev, next) double-edge QA + cut/flash exclusion
  - Independent non-circular rendered sync check
  - Real-ESRGAN lazy upscale scale selection, caching & LRU eviction
  - RIFE v4.6 pinned directory preference & TTA flag
  - Virtual sub-clip sakuga coolness scoring (orbit/orb > static run/closeup)
  - Cross-folder dHash deduplication (curated wins)
  - Momentum-first dry_flow_score & dynamic _crop_focal
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.editor import embed, interpolate, limits, qa_p0, subclips, upscale


class P1DoubleEdgeAndSyncTests(unittest.TestCase):
    def test_synthetic_only_max_neighbor_and_cut_exclusion(self):
        w, h = 160, 90
        y_sz = w * h
        # Clean flat frame (low edges), high-edge source frame, warped synthetic midpoint.
        low = bytes([80] * y_sz + [128] * (y_sz // 2))
        high_b = bytearray([80] * y_sz)
        for y in range(0, h, 8):
            for x in range(w):
                high_b[y * w + x] = 220
        high = bytes(high_b) + bytes([128] * (y_sz // 2))
        warp_b = bytearray(high_b)
        for y in range(2, h, 4):
            for x in range(w):
                warp_b[y * w + x] = 220
        warp = bytes(warp_b) + bytes([128] * (y_sz // 2))

        # Frame 1 (synthetic) between low and high: max(low, high) == high -> no false spike!
        # Frame 3 (even source frame!) is warped -> IGNORED because only synthetic=[1] checked!
        frames = [low, high, high, warp, high]
        with mock.patch.object(qa_p0.media, "ffmpeg_stream_frames", return_value=frames), \
             tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "p.mp4"
            p.write_bytes(b"mp4")
            res = qa_p0.check_double_edge_ratio("ffmpeg.exe", p, synthetic_indices=[1])
            self.assertTrue(res["ok"])
            self.assertEqual(res["checked_frames"], 1)

            # Checking synthetic frame 3 (genuinely warped between two high frames) -> FLAGGED!
            res_bad = qa_p0.check_double_edge_ratio("ffmpeg.exe", p, synthetic_indices=[3])
            self.assertFalse(res_bad["ok"])
            self.assertGreater(res_bad["max_ratio"], 1.35)

            # Excluding cut/flash index 3 skips it cleanly!
            res_exc = qa_p0.check_double_edge_ratio("ffmpeg.exe", p, synthetic_indices=[3], cut_or_flash_indices=[3])
            self.assertTrue(res_exc["ok"])
            self.assertEqual(res_exc["checked_frames"], 0)

    def test_reconstruct_dedup_tracks_exact_synthetic_indices(self):
        synth = []
        dense = [Path(f"d{i}.png") for i in range(6)]
        out = interpolate.reconstruct_dedup_frames(dense, runs=[2, 1, 1], factor=2, passes=1, synthetic_out=synth)
        self.assertEqual(len(out), 8)
        # Only genuinely interpolated intermediate frames (offset != 0) are recorded, never final hold.
        self.assertTrue(all(0 <= i < len(out) for i in synth))
        self.assertNotIn(len(out) - 1, synth)
        self.assertNotIn(0, synth)

    def test_rife_tta_flag_passed_only_when_enabled(self):
        seen = []

        def fake_popen(argv, **kwargs):
            seen.append(list(argv))
            p = mock.Mock()
            p.stderr = mock.Mock()
            p.stderr.read.return_value = b""
            p.wait.return_value = 0
            return p

        with mock.patch.object(interpolate.subprocess, "Popen", side_effect=fake_popen), \
             mock.patch.object(interpolate.limits, "attach"):
            interpolate._run_rife_ncnn("rife.exe", "in", "out", "rife-v4.6", tta=False)
            interpolate._run_rife_ncnn("rife.exe", "in", "out", "rife-v4.6", tta=True)
        self.assertNotIn("-x", seen[0])
        self.assertIn("-x", seen[1])


class P1UpscaleAndLimitsTests(unittest.TestCase):
    def test_recommended_scale_tiers(self):
        self.assertEqual(upscale.recommended_scale(1080), 1)
        self.assertEqual(upscale.recommended_scale(720), 1)
        self.assertEqual(upscale.recommended_scale(480), 2)
        self.assertEqual(upscale.recommended_scale(360), 3)

    def test_upscale_cache_lru_eviction(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            a, b, c = d / "a.mp4", d / "b.mp4", d / "c.mp4"
            for f, mt in ((a, 100), (b, 200), (c, 300)):
                f.write_bytes(b"x" * 1000)
                os.utime(f, (mt, mt))
            removed = upscale.enforce_cache_cap(d, max_bytes=2100)
            self.assertEqual(removed, 1)
            self.assertFalse(a.exists())
            self.assertTrue(b.exists())
            self.assertTrue(c.exists())

    def test_gpu_memory_caps_are_gigabytes(self):
        self.assertGreaterEqual(limits.GPU_JOB_MEMORY, 4 * 1024 ** 3)
        self.assertGreaterEqual(limits.GPU_PROCESS_MEMORY, 4 * 1024 ** 3)
        self.assertLessEqual(limits.GPU_PROCESS_MEMORY, limits.GPU_JOB_MEMORY)

    def test_commit_monitor_reports_external_warnings(self):
        mon = limits.CommitMonitor(interval_s=1.0, external_warn_bytes=4 * 1024 ** 3, commit_warn_pct=85.0)
        with mock.patch.object(limits, "_windows_commit_snapshot", return_value=(38 * 1024 ** 3, 40 * 1024 ** 3, 100 * 1024 ** 2)), \
             mock.patch.object(limits, "top_commit_processes", return_value=[("RuntimeBroker.exe", 99999, 5 * 1024 ** 3)]):
            mon.sample_once()
        summary = mon.summary()
        self.assertGreaterEqual(len(summary["external_warnings"]), 2)
        self.assertTrue(any("95.0%" in w for w in summary["external_warnings"]))
        self.assertTrue(any("CRITICAL" in w for w in summary["external_warnings"]))
        self.assertTrue(any("RuntimeBroker.exe" in w for w in summary["external_warnings"]))

    def test_paths_work_outside_documents_and_not_indexed_helper(self):
        from src.editor import paths
        if os.environ.get("AEP_WORK_DIR"):
            self.assertEqual(str(paths.WORK), os.environ["AEP_WORK_DIR"])
        else:
            self.assertNotIn("Documents", str(paths.WORK))
            self.assertIn("AnimeEditorPlus", str(paths.WORK))
        with tempfile.TemporaryDirectory() as tmp:
            ok = paths.mark_not_content_indexed(tmp)
            if os.name == "nt":
                self.assertTrue(ok)


class P1SubclipsCoolnessAndFlowTests(unittest.TestCase):
    def test_coolness_rewards_orbit_and_projectile_over_static_run_and_closeup(self):
        gojo_orbit = [
            {"cam_rot": 2.4, "cam_zoom": 1.8, "cam_dx": 5.0, "cam_dy": 2.0, "subj_mag": 6.0,
             "bright_ratio": 0.001, "fg_fill": 0.30, "fg_cx": 0.3 + i * 0.06, "fg_cy": 0.45,
             "bdr_std": 28.0, "inlier_ratio": 0.28, "_mad": 18.0}
            for i in range(6)
        ]
        jogo_run = [
            {"cam_rot": 0.05, "cam_zoom": 0.0, "cam_dx": 9.0, "cam_dy": 0.2, "subj_mag": 2.0,
             "bright_ratio": 0.0, "fg_fill": 0.48, "fg_cx": 0.55, "fg_cy": 0.50,
             "bdr_std": 45.0, "inlier_ratio": 0.90}
            for _ in range(6)
        ]
        flying_orb = [
            {"cam_rot": 0.2, "cam_zoom": 0.5, "cam_dx": 3.0, "cam_dy": -2.0, "subj_mag": 7.5 + (i % 2) * 2.0,
             "bright_ratio": 0.025, "fg_fill": 0.05, "fg_cx": 0.2 + i * 0.14, "fg_cy": 0.7 - i * 0.08,
             "bdr_std": 10.0, "inlier_ratio": 0.75}
            for i in range(6)
        ]
        dimple_hit = [
            {"cam_rot": 0.1, "cam_zoom": 0.1, "cam_dx": 0.5, "cam_dy": 0.3, "subj_mag": 1.5,
             "bright_ratio": 0.0, "fg_fill": 0.72, "fg_cx": 0.50, "fg_cy": 0.48,
             "bdr_std": 35.0, "inlier_ratio": 0.92}
            for _ in range(6)
        ]
        c_gojo, cls_gojo = subclips.score_sakuga_coolness(gojo_orbit)
        c_jogo, _ = subclips.score_sakuga_coolness(jogo_run)
        c_orb, cls_orb = subclips.score_sakuga_coolness(flying_orb)
        c_dimple, _ = subclips.score_sakuga_coolness(dimple_hit)

        self.assertEqual(cls_gojo, "camera_orbit")
        self.assertEqual(cls_orb, "projectile_track")
        self.assertGreater(c_gojo, c_jogo)
        self.assertGreater(c_orb, c_dimple)

    def test_dhash_dedup_prefers_curated(self):
        recs = [
            {"subclip_id": "raw_1", "curated": False, "resolution_tier": "480p",
             "dhashes": [0x0F0F0F0F0F0F0F0F, 0xAAAAAAAAAAAAAAAA, 0x5555555555555555]},
            {"subclip_id": "cur_1", "curated": True, "resolution_tier": "1080p",
             "dhashes": [0x0F0F0F0F0F0F0F0E, 0xAAAAAAAAAAAAAAAB, 0x5555555555555554]},
        ]
        dups = subclips.deduplicate_subclips_dhash(recs)
        self.assertEqual(dups, 1)
        self.assertEqual(recs[0]["canonical_id"], "cur_1")
        self.assertEqual(recs[1]["canonical_id"], "cur_1")

    def test_dry_flow_score_rewards_momentum_continuity(self):
        base = {
            "parent_folder": "flow_clips", "sakuga_coolness": 8.0, "clip_class": "camera_orbit",
            "exit_vec": {"cam_dx": 6.0, "cam_dy": 1.0, "cam_zoom": 2.0, "cam_rot": 1.8,
                         "subj_dx": 5.0, "subj_dy": 0.5, "subj_mag": 6.0, "eoh": [0.125] * 8},
        }
        good = {
            "parent_folder": "swords", "sakuga_coolness": 8.5, "clip_class": "kinetic_flow",
            "enter_vec": {"cam_dx": 5.5, "cam_dy": 1.0, "cam_zoom": 1.5, "cam_rot": 1.5,
                          "subj_dx": 4.8, "subj_dy": 0.5, "subj_mag": 5.8, "eoh": [0.125] * 8},
        }
        bad = {
            "parent_folder": "flow_clips", "sakuga_coolness": 2.0, "clip_class": "expressive_hold",
            "enter_vec": {"cam_dx": -6.0, "cam_dy": -1.0, "cam_zoom": -2.0, "cam_rot": -1.8,
                          "subj_dx": -5.0, "subj_dy": -0.5, "subj_mag": 0.2, "eoh": [0.125] * 8},
        }
        self.assertGreater(subclips.dry_flow_score(base, good), subclips.dry_flow_score(base, bad) + 30.0)

    def test_dry_flow_hard_rejects_dead_stop_flash_and_opposite_direction(self):
        moving_a = {
            "sakuga_coolness": 8.0, "clip_class": "camera_orbit",
            "exit_vec": {
                "cam_dx": 4.0, "cam_dy": 0.5, "cam_zoom": 0.4, "cam_rot": 0.6,
                "flow_mag": 3.5, "coherence": 0.65,
                "act_dx": 6.0, "act_dy": 0.5, "act_mag": 6.0, "act_x": 0.5, "act_y": 0.5,
                "grid18": [4.0] * 9 + [0.5] * 9, "luma": 80.0, "lab_a": 0.0, "lab_b": 0.0, "flash_frac": 0.0,
            },
        }
        still_b = {
            "sakuga_coolness": 9.0, "clip_class": "kinetic_flow",
            "enter_vec": {
                "cam_dx": 0.1, "cam_dy": 0.0, "cam_zoom": 0.0, "cam_rot": 0.0,
                "flow_mag": 0.2, "coherence": 0.1,
                "act_dx": 0.1, "act_dy": 0.0, "act_mag": 0.3, "act_x": 0.5, "act_y": 0.5,
                "grid18": [0.0] * 18, "luma": 80.0, "lab_a": 0.0, "lab_b": 0.0, "flash_frac": 0.0,
            },
        }
        flash_b = {
            "sakuga_coolness": 9.0, "clip_class": "kinetic_flow",
            "enter_vec": {
                "cam_dx": 3.0, "cam_dy": 0.5, "cam_zoom": 0.3, "cam_rot": 0.2,
                "flow_mag": 3.0, "coherence": 0.5,
                "act_dx": 5.0, "act_dy": 0.5, "act_mag": 5.0, "act_x": 0.5, "act_y": 0.5,
                "grid18": [3.0] * 9 + [0.5] * 9, "luma": 230.0, "lab_a": 0.0, "lab_b": 0.0, "flash_frac": 0.5,
            },
        }
        opp_b = {
            "sakuga_coolness": 9.0, "clip_class": "kinetic_flow",
            "enter_vec": {
                "cam_dx": -4.5, "cam_dy": -0.5, "cam_zoom": -0.3, "cam_rot": -0.5,
                "flow_mag": 3.8, "coherence": 0.65,
                "act_dx": -6.5, "act_dy": -0.5, "act_mag": 6.5, "act_x": 0.5, "act_y": 0.5,
                "grid18": [-4.5] * 9 + [-0.5] * 9, "luma": 80.0, "lab_a": 0.0, "lab_b": 0.0, "flash_frac": 0.0,
            },
        }
        same_b = {
            "sakuga_coolness": 6.0, "clip_class": "kinetic_flow",
            "enter_vec": {
                "cam_dx": 3.8, "cam_dy": 0.4, "cam_zoom": 0.4, "cam_rot": 0.5,
                "flow_mag": 3.4, "coherence": 0.68,
                "act_dx": 5.8, "act_dy": 0.4, "act_mag": 5.8, "act_x": 0.52, "act_y": 0.5,
                "grid18": [3.8] * 9 + [0.4] * 9, "luma": 85.0, "lab_a": 1.0, "lab_b": 1.0, "flash_frac": 0.0,
            },
        }
        self.assertEqual(subclips.dry_flow_score(moving_a, still_b), 0.0)
        self.assertEqual(subclips.dry_flow_score(moving_a, flash_b), 0.0)
        self.assertEqual(subclips.dry_flow_score(moving_a, opp_b), 0.0)
        self.assertGreaterEqual(subclips.dry_flow_score(moving_a, same_b, clip_sim=0.82, fg_clip_sim=0.80), 75.0)

    def test_percentile_coolness_eliminates_saturation(self):
        recs = [{"sakuga_coolness": 12.0 + i * 0.5} for i in range(10)]
        subclips.normalize_coolness_percentiles(recs)
        scores = [r["sakuga_coolness"] for r in recs]
        self.assertEqual(len(set(scores)), 10)
        self.assertTrue(all(0.5 <= s <= 9.9 for s in scores))
        self.assertLess(max(scores), 9.95)

    def test_p16_camera_tier_role_and_zoom_gates(self):
        moving_action = {
            "sakuga_coolness": 8.0, "clip_class": "kinetic_flow",
            "camera_tier": "moving_camera", "med_bg_cam": 2.2,
            "role": "action_battle",
            "role_scores": {"action_battle": 0.30, "aerial_projectile": 0.25, "character_acting": 0.22, "romance_kiss": 0.18, "calm_walk_stand": 0.20},
            "exit_vec": {
                "cam_dx": 3.5, "cam_dy": 0.5, "cam_zoom": 0.8, "cam_rot": 0.3,
                "flow_mag": 3.2, "coherence": 0.65, "bg_cam": 2.2, "fg_act": 5.0,
                "act_dx": 5.0, "act_dy": 0.5, "act_mag": 5.0, "act_x": 0.5, "act_y": 0.5,
                "grid18": [3.5] * 9 + [0.5] * 9, "luma": 90.0, "lab_a": 0.0, "lab_b": 0.0, "flash_frac": 0.0,
            },
        }
        locked_acting = {
            "sakuga_coolness": 7.0, "clip_class": "kinetic_flow",
            "camera_tier": "locked_camera", "med_bg_cam": 0.2,
            "role": "character_acting",
            "role_scores": {"action_battle": 0.22, "aerial_projectile": 0.20, "character_acting": 0.31, "romance_kiss": 0.20, "calm_walk_stand": 0.25},
            "enter_vec": dict(moving_action["exit_vec"], bg_cam=0.2, cam_zoom=0.0, cam_rot=0.0),
        }
        kiss_clip = {
            "sakuga_coolness": 7.0, "clip_class": "kinetic_flow",
            "camera_tier": "moving_camera", "med_bg_cam": 1.6,
            "role": "romance_kiss",
            "role_scores": {"action_battle": 0.20, "aerial_projectile": 0.18, "character_acting": 0.26, "romance_kiss": 0.33, "calm_walk_stand": 0.20},
            "enter_vec": dict(moving_action["exit_vec"]),
        }
        orb_clip = dict(
            moving_action, clip_class="projectile_track", camera_tier="projectile_sky",
            role="aerial_projectile",
            role_scores={"action_battle": 0.25, "aerial_projectile": 0.30, "character_acting": 0.21, "romance_kiss": 0.15, "calm_walk_stand": 0.18},
        )
        opp_zoom_action = {
            "sakuga_coolness": 8.0, "clip_class": "kinetic_flow",
            "camera_tier": "moving_camera", "med_bg_cam": 2.1,
            "role": "action_battle", "role_scores": moving_action["role_scores"],
            "enter_vec": dict(moving_action["exit_vec"], cam_zoom=-0.8),
        }
        same_zoom_action = {
            "sakuga_coolness": 8.0, "clip_class": "kinetic_flow",
            "camera_tier": "moving_camera", "med_bg_cam": 2.1,
            "role": "action_battle", "role_scores": moving_action["role_scores"],
            "enter_vec": dict(moving_action["exit_vec"], cam_zoom=0.7),
        }
        self.assertEqual(subclips.dry_flow_score(moving_action, locked_acting), 0.0)
        self.assertEqual(subclips.dry_flow_score(locked_acting, moving_action), 0.0)
        self.assertEqual(subclips.dry_flow_score(moving_action, kiss_clip), 0.0)
        self.assertEqual(subclips.dry_flow_score(orb_clip, locked_acting), 0.0)
        sc_same = subclips.dry_flow_score(moving_action, same_zoom_action, clip_sim=0.80, fg_clip_sim=0.80)
        sc_opp = subclips.dry_flow_score(moving_action, opp_zoom_action, clip_sim=0.80, fg_clip_sim=0.80)
        self.assertGreaterEqual(sc_same - sc_opp, 25.0)


if __name__ == "__main__":
    unittest.main()
