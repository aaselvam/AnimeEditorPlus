"""GATE 1: Synthetic-warp unit test for RAFT-small camera-pattern classifier.

Verifies 100% accuracy across known ground-truth geometric warps AND explicitly
verifies Opus 5.5's divergence sign convention:
  - push_in  => s > 0 (radial expansion)
  - pull_out => s < 0 (radial contraction)
  - roll_cw  => r > 0 (screen clockwise)
  - roll_ccw => r < 0 (screen counter-clockwise)

Run via CUDA venv:
    .venv\\Scripts\\python.exe -m unittest tests.test_camera_flow -v
"""
import math
import unittest

try:
    import cv2
    import numpy as np
    import torch
    _HAS_CUDA_DEPS = True
except ImportError:
    cv2 = np = torch = None
    _HAS_CUDA_DEPS = False

from src.editor import camera_flow as cf


def _make_textured_anime_frame(h=cf.FLOW_H, w=cf.FLOW_W):
    """Build a crisp textured scene with flat anime regions + rich edges on border & center."""
    rng = np.random.default_rng(42)
    img = np.full((h, w, 3), (45, 55, 85), dtype=np.uint8)
    # Background grid of building-like rectangles & diagonal beams (strong border gradients)
    for x in range(0, w, 36):
        col = tuple(int(c) for c in rng.integers(90, 210, size=3))
        cv2.rectangle(img, (x + 2, 0), (x + 26, h), col, 2)
    for y in range(0, h, 28):
        col = tuple(int(c) for c in rng.integers(100, 230, size=3))
        cv2.line(img, (0, y), (w, y + 6), col, 2)
    # Random high-contrast triangles/circles in border and center
    for _ in range(45):
        cx = int(rng.integers(8, w - 8))
        cy = int(rng.integers(8, h - 8))
        rad = int(rng.integers(6, 20))
        col = tuple(int(c) for c in rng.integers(60, 250, size=3))
        cv2.circle(img, (cx, cy), rad, col, -1)
        cv2.circle(img, (cx, cy), rad, (20, 20, 20), 2)
    return img


def _make_affine_seq(base, n=4, tx=0.0, ty=0.0, scale=1.0, angle_deg=0.0):
    h, w = base.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    frames = []
    for k in range(n):
        M = cv2.getRotationMatrix2D((cx, cy), -angle_deg * k, scale ** k)
        M[0, 2] += tx * k
        M[1, 2] += ty * k
        warped = cv2.warpAffine(base, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        frames.append(warped)
    return frames


def _make_orbit_parallax_seq(base, n=4, bg_dx=-10.0):
    """3D parallax orbit: background border streams laterally while center subject stays anchored."""
    h, w = base.shape[:2]
    # Textured subject mask centered in the inner 45%
    subj = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.ellipse(subj, (w // 2, h // 2), (48, 56), 0, 0, 360, (240, 190, 120), -1)
    cv2.ellipse(subj, (w // 2, h // 2), (48, 56), 0, 0, 360, (20, 20, 20), 3)
    cv2.circle(subj, (w // 2 - 14, h // 2 - 10), 8, (40, 50, 220), -1)
    cv2.circle(subj, (w // 2 + 14, h // 2 - 10), 8, (40, 50, 220), -1)
    cv2.line(subj, (w // 2 - 18, h // 2 + 16), (w // 2 + 18, h // 2 + 16), (30, 30, 30), 3)
    mask = np.any(subj > 0, axis=2)
    frames = []
    for k in range(n):
        # Multi-depth background (near strips move faster -> breaks rigid similarity inlier!)
        M_far = np.float32([[1, 0, bg_dx * 0.65 * k], [0, 1, 0]])
        M_near = np.float32([[1, 0, bg_dx * 1.45 * k], [0, 1, 0]])
        bg_far = cv2.warpAffine(base, M_far, (w, h), borderMode=cv2.BORDER_WRAP)
        bg_near = cv2.warpAffine(base, M_near, (w, h), borderMode=cv2.BORDER_WRAP)
        frame = bg_far.copy()
        # Top/bottom bands move faster (near ground/ceiling parallax)
        frame[: h // 5, :] = bg_near[: h // 5, :]
        frame[4 * h // 5:, :] = bg_near[4 * h // 5:, :]
        # Slightly shift subject by ~0.5px/frame (anchored!)
        frame[mask] = subj[mask]
        frames.append(frame)
    return frames


def _make_projectile_seq(n=4):
    """Small bright glowing orb flying diagonally across a static dark textured background."""
    rng = np.random.default_rng(7)
    h, w = cf.FLOW_H, cf.FLOW_W
    bg = np.full((h, w, 3), (30, 35, 50), dtype=np.uint8)
    for _ in range(30):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.rectangle(bg, (x, y), (x + 24, y + 18), (55, 65, 90), 2)
    frames = []
    for k in range(n):
        im = bg.copy()
        cx = int(95 + k * 28)
        cy = int(145 - k * 14)
        cv2.circle(im, (cx, cy), 18, (80, 180, 255), -1)
        cv2.circle(im, (cx, cy), 10, (255, 255, 255), -1)
        frames.append(im)
    return frames


@unittest.skipUnless(_HAS_CUDA_DEPS, "Requires CUDA venv (cv2, numpy, torch)")
class SyntheticCameraFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = _make_textured_anime_frame()
        # Build all synthetic sequences (dt = 1/24 s)
        cls.cases = [
            ("pan_h_R", _make_affine_seq(cls.base, tx=-7.0, ty=0.0)),
            ("pan_h_L", _make_affine_seq(cls.base, tx=+7.0, ty=0.0)),
            ("tilt_v_D", _make_affine_seq(cls.base, tx=0.0, ty=-6.0)),
            ("tilt_v_U", _make_affine_seq(cls.base, tx=0.0, ty=+6.0)),
            # Note: cv2.getRotationMatrix2D uses CCW positive angle, so -angle_deg gives CW screen rotation!
            ("push_in", _make_affine_seq(cls.base, scale=1.045)),
            ("pull_out", _make_affine_seq(cls.base, scale=0.955)),
            ("roll_cw", _make_affine_seq(cls.base, angle_deg=+3.5)),
            ("roll_ccw", _make_affine_seq(cls.base, angle_deg=-3.5)),
            ("static_acting", _make_affine_seq(cls.base, tx=0.0, ty=0.0)),
            ("orbit_L", _make_orbit_parallax_seq(cls.base, bg_dx=-9.0)),
            ("orbit_R", _make_orbit_parallax_seq(cls.base, bg_dx=+9.0)),
            ("projectile", _make_projectile_seq()),
        ]
        prevs, curs, greys, labels = [], [], [], []
        for lbl, seq in cls.cases:
            for k in range(len(seq) - 1):
                prevs.append(seq[k])
                curs.append(seq[k + 1])
                greys.append(cv2.cvtColor(seq[k], cv2.COLOR_BGR2GRAY))
                labels.append(lbl)
        flows = cf.compute_raft_flows(prevs, curs)
        cls.results = {}
        for lbl, fl, g in zip(labels, flows, greys):
            feat = cf.extract_pair_features(fl, g, dt_s=1.0 / 24.0)
            pred = cf.classify_pair(feat)
            cls.results.setdefault(lbl, []).append((feat, pred))

    def test_all_12_synthetic_camera_patterns(self):
        failures = []
        for expected, items in self.results.items():
            for idx, (feat, pred) in enumerate(items):
                got = pred["pattern_class"]
                if got != expected:
                    failures.append(
                        f"{expected}[{idx}] -> got={got} (conf={pred['confidence']}, "
                        f"tx_fw={feat['tx_fw']}, ty_fw={feat['ty_fw']}, s_ps={feat['s_ps']}, r_ps={feat['r_ps']}, "
                        f"inl={feat['border_inlier']}, anc={feat['anchor_ratio']}, resid={feat['border_resid_fw']}, "
                        f"curl_match={feat['curl_sign_match']}, roi_a={feat['roi_area']}, roi_r={feat['roi_mag_ratio']})"
                    )
        self.assertEqual(failures, [], "Synthetic warp failures:\n" + "\n".join(failures))

    def test_divergence_and_curl_sign_convention(self):
        # Explicit Opus #50 §0.1 check: push_in MUST have s > 0, pull_out MUST have s < 0
        for feat, _ in self.results["push_in"]:
            self.assertGreater(feat["s"], 0.015, f"push_in must have positive divergence s: {feat}")
        for feat, _ in self.results["pull_out"]:
            self.assertLess(feat["s"], -0.015, f"pull_out must have negative divergence s: {feat}")
        for feat, _ in self.results["roll_cw"]:
            self.assertGreater(feat["r"], 0.015, f"roll_cw must have positive r: {feat}")
            self.assertTrue(feat["curl_sign_match"], f"roll_cw must match center/border curl sign: {feat}")
        for feat, _ in self.results["roll_ccw"]:
            self.assertLess(feat["r"], -0.015, f"roll_ccw must have negative r: {feat}")
            self.assertTrue(feat["curl_sign_match"], f"roll_ccw must match center/border curl sign: {feat}")


if __name__ == "__main__":
    unittest.main()
