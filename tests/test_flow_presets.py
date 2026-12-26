"""Unit tests for src.editor.flow_presets (pure-stdlib + OpenCV checks)."""
from __future__ import annotations

import math
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.editor import flow_presets as fp


class TestFlowPresetsStdlib(unittest.TestCase):
    def test_pure_stdlib_import_no_cv2_or_numpy(self) -> None:
        code = (
            "import sys; "
            "import src.editor.flow_presets as m; "
            "assert 'cv2' not in sys.modules, 'cv2 imported at top level!'; "
            "assert 'numpy' not in sys.modules, 'numpy imported at top level!'; "
            "p = m.select_preset({'action_class': 'fast_orbit', 'fb_mag': 0.015}); "
            "assert p['name'] == 'fusion_carry'"
        )
        res = subprocess.run(
            [sys.executable, "-B", "-S", "-c", code],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"Pure stdlib import failed:\n{res.stderr}\n{res.stdout}")

    def test_no_border_reflect_101_in_source(self) -> None:
        src = (ROOT / "src" / "editor" / "flow_presets.py").read_text(encoding="utf-8")
        # Ignore comments/docstrings that mention the ban.
        code_lines = [
            ln for ln in src.splitlines()
            if not ln.lstrip().startswith("#") and "never" not in ln.lower()
        ]
        self.assertNotIn("BORDER_REFLECT_101", "\n".join(code_lines))

    def test_slow_clip_refuses_speedgraph_whip(self) -> None:
        cfg_auto = fp.select_preset({"action_class": "fast_strike_smear", "fb_mag": 0.004})
        self.assertNotEqual(cfg_auto["name"], fp.PRESET_SPEEDGRAPH_WHIP)
        self.assertEqual(cfg_auto["name"], fp.PRESET_CINEMATIC_BREATH)

        cfg_req = fp.select_preset(
            {"action_class": "fast_strike_smear", "fb_mag": 0.009, "preset": "speedgraph_whip"}
        )
        self.assertNotEqual(cfg_req["name"], fp.PRESET_SPEEDGRAPH_WHIP)
        self.assertEqual(cfg_req["rejected_preset"], fp.PRESET_SPEEDGRAPH_WHIP)

    def test_fast_strike_gets_speedgraph_whip(self) -> None:
        cfg = fp.select_preset({"action_class": "fast_strike_smear", "fb_mag": 0.018, "role": "burst"})
        self.assertEqual(cfg["name"], fp.PRESET_SPEEDGRAPH_WHIP)
        self.assertGreaterEqual(cfg["speed_curve"]["edge_mult"], 3.0)
        self.assertLessEqual(cfg["speed_curve"]["edge_mult"], 3.6)

    def test_fast_orbit_gets_fusion_carry(self) -> None:
        cfg = fp.select_preset({"action_class": "fast_orbit", "fb_mag": 0.016, "orbit_dir": "R2L"})
        self.assertEqual(cfg["name"], fp.PRESET_FUSION_CARRY)
        b = cfg["bridge"]
        self.assertEqual(b["tail_frames"], 6)
        self.assertEqual(b["head_frames"], 8)
        self.assertEqual(b["blur_cut_frames"], 2)
        self.assertLessEqual(abs(b["dx"]), 0.085)
        self.assertLessEqual(abs(b["dy"]), 0.035)
        self.assertLessEqual(abs(b["rot_deg"]), 6.0)
        self.assertLessEqual(b["zoom_peak"], 1.14)

    def test_dramatic_hero_hold_gets_cinematic_breath(self) -> None:
        cfg = fp.select_preset(
            {"action_class": "dramatic_hero_hold", "fb_mag": 0.005, "cross_dissolve_in_frames": 4}
        )
        self.assertEqual(cfg["name"], fp.PRESET_CINEMATIC_BREATH)
        self.assertEqual(cfg["cross_dissolve_in_frames"], 4)
        self.assertEqual(cfg["breath"]["scale_start"], 1.0)
        self.assertAlmostEqual(cfg["breath"]["scale_end"], 1.035, places=4)

    def test_impact_shake_cooldown_and_cap(self) -> None:
        slot = {"action_class": "explosion_impact", "fb_mag": 0.020, "pose_aligned": True, "manga_invert_first": True}
        # First allowed
        c1 = fp.select_preset(slot, recent_presets=())
        self.assertEqual(c1["name"], fp.PRESET_IMPACT_SHAKE)
        self.assertTrue(c1["manga_invert_first"])

        # Cooldown active after 3 slots -> refused
        c_cool = fp.select_preset(
            slot,
            recent_presets=("impact_shake", "fusion_carry", "speedgraph_whip"),
        )
        self.assertNotEqual(c_cool["name"], fp.PRESET_IMPACT_SHAKE)

        # Cooldown cleared after 4 slots -> allowed
        c2 = fp.select_preset(
            slot,
            recent_presets=("impact_shake", "fusion_carry", "speedgraph_whip", "fusion_carry", "cinematic_breath"),
        )
        self.assertEqual(c2["name"], fp.PRESET_IMPACT_SHAKE)

        # Hard cap of 2 reached -> refused even after long cooldown
        c_cap = fp.select_preset(
            slot,
            recent_presets=(
                "impact_shake", "fusion_carry", "fusion_carry", "fusion_carry", "fusion_carry",
                "impact_shake", "fusion_carry", "fusion_carry", "fusion_carry", "fusion_carry",
            ),
        )
        self.assertNotEqual(c_cap["name"], fp.PRESET_IMPACT_SHAKE)

        # Non-pose-aligned disables manga_invert_first
        c_no_inv = fp.select_preset(
            {"action_class": "explosion_impact", "fb_mag": 0.020, "pose_aligned": False, "manga_invert_first": True}
        )
        self.assertEqual(c_no_inv["name"], fp.PRESET_IMPACT_SHAKE)
        self.assertFalse(c_no_inv["manga_invert_first"])

    def test_static_reframe_clamped(self) -> None:
        cfg = fp.select_preset(
            {"action_class": "dramatic_hero_hold", "static_reframe_x": 0.25, "static_reframe_y": -0.15}
        )
        self.assertEqual(cfg["static_reframe_x"], 0.06)
        self.assertEqual(cfg["static_reframe_y"], -0.06)

    def test_fusion_carry_zero_blur_mid_shot(self) -> None:
        cfg = fp.select_preset({"action_class": "fast_orbit", "fb_mag": 0.015})
        bridge = cfg["bridge"]
        n = 28
        for k in range(n):
            p = fp.compute_frame_params(cfg, k, n, in_bridge=bridge, out_bridge=bridge, in_is_drop=True)
            if 2 <= k <= n - 3:
                self.assertEqual(p["shutter"], 0.0, f"Unexpected mid-shot blur at frame {k}")
            else:
                self.assertGreater(p["shutter"], 0.0, f"Expected cut-edge blur at frame {k}")

    def test_fusion_carry_in_bridge_no_zoom_out_bounce(self) -> None:
        cfg = fp.select_preset({"action_class": "fast_orbit", "fb_mag": 0.018})
        bridge = cfg["bridge"]
        ps = [fp.compute_frame_params(cfg, k, 28, in_bridge=bridge, out_bridge=None) for k in range(8)]
        # k=0..2 must push IN monotonically (matching outgoing div > 0, zero bounce!)
        self.assertGreater(ps[1]["zoom"], ps[0]["zoom"])
        self.assertGreater(ps[2]["zoom"], ps[1]["zoom"])
        # Smoothly settles to 1.00 by end of head window (k=7)
        self.assertAlmostEqual(ps[7]["zoom"], 1.0, places=4)
        self.assertLess(ps[5]["zoom"], ps[2]["zoom"])

    def test_fusion_carry_native_cos_sim_attenuates_warp_keeps_blur_glow(self) -> None:
        base_slot = {"action_class": "fast_orbit", "fb_mag": 0.018, "orbit_dir": "R2L"}
        cfg_full = fp.select_preset(dict(base_slot))
        cfg_low = fp.select_preset({**base_slot, "native_cos_sim": 0.20})
        cfg_high = fp.select_preset({**base_slot, "native_cos_sim": 0.78})

        self.assertEqual(cfg_full["bridge"]["warp_scale"], 1.0)
        self.assertEqual(cfg_low["bridge"]["warp_scale"], 1.0)
        self.assertAlmostEqual(cfg_high["bridge"]["warp_scale"], 0.60, places=4)

        p_full_in = fp.compute_frame_params(cfg_full, 0, 28, in_bridge=cfg_full["bridge"], in_is_drop=True)
        p_high_in = fp.compute_frame_params(cfg_high, 0, 28, in_bridge=cfg_high["bridge"], in_is_drop=True)
        # Warp amplitude scaled down by ~40% (0.60x)
        self.assertAlmostEqual(p_high_in["dx_frac"], p_full_in["dx_frac"] * 0.60, places=5)
        self.assertAlmostEqual(p_high_in["dy_frac"], p_full_in["dy_frac"] * 0.60, places=5)
        self.assertAlmostEqual(p_high_in["rot_deg"], p_full_in["rot_deg"] * 0.60, places=5)
        # Slick 2f directional cut blur + SoftGlow stay full strength
        self.assertAlmostEqual(p_high_in["shutter"], p_full_in["shutter"], places=5)
        self.assertAlmostEqual(p_high_in["vx_px"], p_full_in["vx_px"], places=5)
        self.assertAlmostEqual(p_high_in["soft_glow"], p_full_in["soft_glow"], places=5)

        p_full_out = fp.compute_frame_params(cfg_full, 27, 28, out_bridge=cfg_full["bridge"])
        p_high_out = fp.compute_frame_params(cfg_high, 27, 28, out_bridge=cfg_high["bridge"])
        self.assertAlmostEqual(p_high_out["dx_frac"], p_full_out["dx_frac"] * 0.60, places=5)
        self.assertAlmostEqual(p_high_out["rot_deg"], p_full_out["rot_deg"] * 0.60, places=5)
        self.assertAlmostEqual(p_high_out["darkness_dip"], p_full_out["darkness_dip"], places=5)
        self.assertAlmostEqual(p_high_out["shutter"], p_full_out["shutter"], places=5)

    def test_long_sakuga_shot_preserves_untouched_1x_middle(self) -> None:
        # >= 48 frames (2.0s @ 24fps): speedgraph_whip whips ONLY outer 5 frames; middle strictly 1.0x.
        n = 72
        speeds, _ = fp.build_speed_graph_speeds(n, edge_mult=3.2, mid_mult=1.0, power=2.6)
        self.assertGreater(speeds[0], 2.5)
        self.assertGreater(speeds[-1], 2.5)
        for k in range(5, n - 5):
            self.assertEqual(speeds[k], 1.0, f"Expected untouched 1.0x speed at frame {k}, got {speeds[k]}")

        # fusion_carry middle body (k=8..n-7) is 100% pure untouched native animation.
        cfg = fp.select_preset({"action_class": "fast_orbit", "fb_mag": 0.018})
        b = cfg["bridge"]
        for k in range(8, n - 6):
            p = fp.compute_frame_params(cfg, k, n, in_bridge=b, out_bridge=b, in_is_drop=True)
            self.assertEqual(p["dx_frac"], 0.0)
            self.assertEqual(p["dy_frac"], 0.0)
            self.assertEqual(p["rot_deg"], 0.0)
            self.assertEqual(p["zoom"], 1.0)
            self.assertEqual(p["shutter"], 0.0)
            self.assertEqual(p["darkness_dip"], 0.0)
            self.assertEqual(p["soft_glow"], 0.0)

    def test_render_and_build_project_default_hollywood_presets_true(self) -> None:
        import inspect

        from src.editor import render as render_mod

        sig = inspect.signature(render_mod.render)
        self.assertIs(sig.parameters["hollywood_presets"].default, True)
        bp_src = (ROOT / "build_project.py").read_text(encoding="utf-8")
        self.assertIn('"--hollywood-presets"', bp_src)
        self.assertIn('"--no-hollywood-presets"', bp_src)
        self.assertIn("default=True", bp_src)

    def test_damped_shake_decay_below_0002_by_frame_7(self) -> None:
        off0 = fp.compute_damped_shake_offset(0, max_dx=0.035, max_rot_deg=3.0, decay=0.45, n_frames=7, seed=0)
        off6 = fp.compute_damped_shake_offset(6, max_dx=0.035, max_rot_deg=3.0, decay=0.45, n_frames=7, seed=0)
        off7 = fp.compute_damped_shake_offset(7, max_dx=0.035, max_rot_deg=3.0, decay=0.45, n_frames=7, seed=0)
        self.assertGreater(abs(off0["dx_frac"]), 0.01)
        self.assertLess(abs(off6["dx_frac"]), 0.002)
        self.assertLess(abs(off6["dy_frac"]), 0.002)
        self.assertEqual(off7["dx_frac"], 0.0)
        self.assertEqual(off7["dy_frac"], 0.0)
        self.assertEqual(off7["rot_deg"], 0.0)

    def test_cinematic_breath_smooth_drift_no_shake(self) -> None:
        cfg = fp.select_preset({"action_class": "dramatic_hero_hold", "fb_mag": 0.004})
        p0 = fp.compute_frame_params(cfg, 0, 24)
        pm = fp.compute_frame_params(cfg, 12, 24)
        p1 = fp.compute_frame_params(cfg, 23, 24)
        self.assertEqual(p0["dx_frac"], 0.0)
        self.assertEqual(pm["rot_deg"], 0.0)
        self.assertAlmostEqual(p0["zoom"], 1.0, places=4)
        self.assertGreater(pm["zoom"], p0["zoom"])
        self.assertAlmostEqual(p1["zoom"], 1.035, places=4)


try:
    import cv2  # noqa: F401
    import numpy as np  # noqa: F401

    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False


@unittest.skipUnless(_HAS_CV2, "cv2/numpy not installed (running under pure stdlib)")
class TestFlowPresetsOpenCV(unittest.TestCase):
    def test_safe_warp_affine_zero_oob_corners(self) -> None:
        # Distinct bright interior frame with a dark outer border to detect ANY OOB or edge bleed.
        combos = [
            (0.085, 0.035, 6.0, 1.14),
            (-0.085, -0.035, -6.0, 1.0),
            (0.145, 0.095, 6.0, 1.0),  # max fusion + max static_reframe
            (-0.145, 0.095, -6.0, 1.0),
        ]
        for h, w, border in ((180, 320, 1), (1080, 1920, 4)):
            img = np.zeros((h, w, 3), dtype=np.uint8)
            img[border : h - border, border : w - border] = 200
            for dx, dy, rot, z in combos:
                warped = fp.safe_warp_affine(img, dx_frac=dx, dy_frac=dy, rot_deg=rot, extra_zoom=z)
                self.assertEqual(warped.shape, img.shape)
                corners = [warped[0, 0], warped[0, w - 1], warped[h - 1, 0], warped[h - 1, w - 1]]
                for c in corners:
                    self.assertGreater(
                        int(c.min()),
                        150 if border == 1 else 195,
                        f"Corner OOB detected at {w}x{h} for {(dx, dy, rot, z)}: {c}",
                    )

    def test_manga_bw_invert_is_pure_neutral_s0(self) -> None:
        bgr = np.zeros((32, 32, 3), dtype=np.uint8)
        bgr[:, :, 0] = 30
        bgr[:, :, 1] = 120
        bgr[:, :, 2] = 240
        inv = fp.manga_bw_invert(bgr)
        # Pure neutral grayscale: B == G == R everywhere => HSV saturation strictly 0.
        self.assertTrue(np.array_equal(inv[:, :, 0], inv[:, :, 1]))
        self.assertTrue(np.array_equal(inv[:, :, 1], inv[:, :, 2]))
        hsv = cv2.cvtColor(inv, cv2.COLOR_BGR2HSV)
        self.assertEqual(int(hsv[:, :, 1].max()), 0)
        # Verify it actually inverted brightness (luma ~143 -> ~112).
        self.assertLess(int(inv[0, 0, 0]), 160)
        self.assertGreater(int(inv[0, 0, 0]), 80)

    def test_apply_slot_preset_fusion_carry_zero_blur_mid_shot(self) -> None:
        # High-frequency checkerboard reveals any directional blur cleanly via Laplacian variance drop.
        y, x = np.mgrid[0:120, 0:200]
        checker = (((x // 4) + (y // 4)) % 2 * 200 + 25).astype(np.uint8)
        frame = np.stack([checker, checker, checker], axis=-1)
        src = [frame.copy() for _ in range(24)]
        cfg = fp.select_preset({"action_class": "fast_orbit", "fb_mag": 0.018})
        out = fp.apply_slot_preset(src, 24, cfg, in_bridge=cfg["bridge"], out_bridge=cfg["bridge"])
        self.assertEqual(len(out), 24)
        lap_mid = float(cv2.Laplacian(out[12], cv2.CV_64F).var())
        lap_cut = float(cv2.Laplacian(out[0], cv2.CV_64F).var())
        self.assertGreater(lap_mid, lap_cut * 2.0, f"Mid frame should be sharp: mid={lap_mid:.1f} cut={lap_cut:.1f}")

    def test_apply_directional_blur_identity_on_zero_speed(self) -> None:
        img = np.random.default_rng(7).integers(0, 255, (64, 64, 3), dtype=np.uint8)
        out = fp.apply_directional_blur(img, 0.5, 0.2)
        self.assertTrue(np.array_equal(out, img))

    def test_sample_with_speed_graph_no_ghosting(self) -> None:
        # Distinct solid colors guarantee nearest-frame produces exact input pixel values (zero blending).
        colors = [(20, 40, 200), (200, 30, 50), (30, 210, 80), (240, 220, 10)]
        src = [np.full((16, 16, 3), c, dtype=np.uint8) for c in colors]
        _, pos = fp.build_speed_graph_speeds(12, edge_mult=3.2, mid_mult=1.0, power=2.6)
        sampled = fp.sample_with_speed_graph(src, pos)
        self.assertEqual(len(sampled), 12)
        for s in sampled:
            px = tuple(int(v) for v in s[0, 0])
            self.assertIn(px, colors, f"Blended/ghosted pixel detected: {px}")

    def test_manga_invert_still_applies_reframe_and_impact_kick(self) -> None:
        # Asymmetric frame with a bright left half and dark right half so any horizontal shift moves the seam.
        frame = np.zeros((64, 128, 3), dtype=np.uint8)
        frame[:, :64] = (20, 40, 220)
        cfg = fp.select_preset(
            {
                "action_class": "explosion_impact",
                "fb_mag": 0.022,
                "pose_aligned": True,
                "manga_invert_first": True,
                "static_reframe_x": 0.05,
                "shake": {"max_dx": 0.03, "max_rot_deg": 0.0},
            }
        )
        out = fp.apply_slot_preset([frame], 10, cfg)
        f0 = out[0]
        # Still pure neutral S=0 B&W invert
        self.assertTrue(np.array_equal(f0[:, :, 0], f0[:, :, 1]))
        self.assertTrue(np.array_equal(f0[:, :, 1], f0[:, :, 2]))
        # Transformed (shifted right so former center x=64 is now bright-inverted dark)
        self.assertNotEqual(int(f0[32, 66, 0]), 255)

    def test_auto_crop_letterbox_strips_bars_preserves_dark_scene(self) -> None:
        h, w = 180, 320
        # Baked-in 2.39:1-style bars: 20px pure black top/bottom, bright interior.
        bar_frame = np.full((h, w, 3), 180, dtype=np.uint8)
        bar_frame[:20, :] = 0
        bar_frame[h - 20 :, :] = 0
        cropped, info = fp.auto_crop_letterbox([bar_frame, bar_frame.copy()], w, h)
        self.assertIsNotNone(info)
        assert info is not None
        self.assertEqual(info["top_detected"], 20)
        self.assertEqual(info["bot_detected"], 20)
        self.assertEqual(info["top_trim"], 26)
        self.assertEqual(info["bot_trim"], 26)
        self.assertEqual(cropped[0].shape, (h, w, 3))
        # Exact 16:9 crop aspect preserved (cw/ch close to 320/180).
        self.assertAlmostEqual(info["crop_w"] / float(info["crop_h"]), w / float(h), delta=0.02)
        self.assertGreater(int(cropped[0][0, w // 2].min()), 170)
        self.assertGreater(int(cropped[0][h - 1, w // 2].min()), 170)

        # Genuinely dark foreground scene (rm > 3, asymmetric, only 1 bar edge) must NOT crop.
        dark_scene = np.full((h, w, 3), 40, dtype=np.uint8)
        dark_scene[:20, :] = 7  # dark sky luma=7 (rm >= 3, not pure black), bottom bright
        untouched, info_none = fp.auto_crop_letterbox([dark_scene, dark_scene.copy()], w, h)
        self.assertIsNone(info_none)
        self.assertTrue(np.array_equal(untouched[0], dark_scene))


if __name__ == "__main__":
    unittest.main()
