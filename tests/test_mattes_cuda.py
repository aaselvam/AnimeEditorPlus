"""Unit tests for V3 hero matting helpers and 2.5D kinetic typography.

Runs under ``.venv\\Scripts\\python.exe -m unittest tests/test_mattes_cuda.py -v``.
Does NOT launch heavy GPU jobs; safe to run alongside GPU indexing.
"""
import unittest

try:
    import cv2
    import numpy as np
    from PIL import Image
    HAS_CV = True
except ImportError:  # pragma: no cover - pure-stdlib test runner
    cv2 = np = Image = None
    HAS_CV = False

import extract_mattes
from src.editor import kinetic_text


@unittest.skipUnless(HAS_CV, "requires cv2/numpy/PIL (.venv)")
class HeroScoreAndTemporalEmaTests(unittest.TestCase):
    def test_hero_score_boosts_lyric_clauses(self):
        quiet_shot = {"at": 0.0, "until": 1.2, "phrase_mode": "verse", "action_type": "idle"}
        lyric_shot = {"at": 4.0, "until": 5.2, "phrase_mode": "verse", "action_type": "idle"}
        clauses = [(4.1, 5.1)]

        s_quiet = extract_mattes.hero_score(quiet_shot, 0, 10, clause_ranges=clauses)
        s_lyric = extract_mattes.hero_score(lyric_shot, 3, 10, clause_ranges=clauses)
        self.assertGreater(s_lyric - s_quiet, 6.0)

        cuts = [
            {"at": float(i * 1.5), "until": float(i * 1.5 + 1.4), "phrase_mode": "chorus" if i == 0 else "verse"}
            for i in range(10)
        ]
        # Boost shot 7 via lyric clause overlap so it is guaranteed selected
        chosen = extract_mattes.select_hero_shots(cuts, limit=3, clause_ranges=[(10.6, 11.7)])
        self.assertIn(7, chosen)
        self.assertLessEqual(len(chosen), 3)

    def test_smooth_alpha_temporal_dampens_flicker_and_resets_on_cut(self):
        f0 = np.full((64, 64), 100, dtype=np.uint8)
        f1 = np.full((64, 64), 120, dtype=np.uint8)  # small flicker (MAD ~0.078 < 0.32)
        f2 = np.full((64, 64), 250, dtype=np.uint8)  # hard cut (MAD > 0.32)

        out = extract_mattes.smooth_alpha_temporal([f0, f1, f2], cur_weight=0.72, cut_diff_thresh=0.32)
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0].dtype, np.uint8)
        self.assertEqual(int(out[0][0, 0]), 100)
        # 0.72 * 120 + 0.28 * 100 = 114.4 -> 114
        self.assertAlmostEqual(int(out[1][0, 0]), 114, delta=1)
        # Cut resets EMA cleanly to 250 (zero ghosting)
        self.assertEqual(int(out[2][0, 0]), 250)


@unittest.skipUnless(HAS_CV, "requires cv2/numpy/PIL (.venv)")
class KineticTextV3Tests(unittest.TestCase):
    def test_apca_contrast_math_scalar_and_vectorized(self):
        # Black text on white bg -> strong positive L_c (~ +106)
        lc_bow = kinetic_text.compute_apca_lc((255, 255, 255), (0, 0, 0))
        self.assertGreater(lc_bow, 100.0)
        # White text on black bg -> strong negative L_c (~ -108)
        lc_wob = kinetic_text.compute_apca_lc((0, 0, 0), (255, 255, 255))
        self.assertLess(lc_wob, -100.0)
        # Identical colors -> deadzone 0.0
        self.assertEqual(kinetic_text.compute_apca_lc((128, 128, 128), (128, 128, 128)), 0.0)

        bg = np.array([[[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]], dtype=np.float32)
        fg = np.array([[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]], dtype=np.float32)
        lc_arr = kinetic_text._apca_lc_array(bg, fg)
        self.assertAlmostEqual(float(lc_arr[0, 0]), lc_bow, places=2)
        self.assertAlmostEqual(float(lc_arr[0, 1]), lc_wob, places=2)

    def test_anchor_hierarchy_and_zero_jitter_crop_reveal(self):
        w, h = 640, 360
        base = Image.fromarray(np.full((h, w, 3), 24, dtype=np.uint8), mode="RGB")
        clause = {
            "id": "c_lock",
            "start": 0.0,
            "end": 3.0,
            "mode": "lyric_hold",
            "layout": "center_impact",
            "anchor_index": 2,
            "words": [
                {"start": 0.0, "end": 0.6, "word": "HOLD"},
                {"start": 0.6, "end": 1.2, "word": "THE"},
                {"start": 1.2, "end": 2.4, "word": "LINE"},
            ],
        }
        focus = {"cx": 0.5, "cy": 0.5, "behind_subject": False, "fg_mask": None, "real_matte": False}
        vis1 = [(clause["words"][0], False)]
        vis2 = [(clause["words"][0], False), (clause["words"][1], False)]
        vis3 = [(clause["words"][0], False), (clause["words"][1], False), (clause["words"][2], True)]

        img1 = np.asarray(
            kinetic_text._draw_scene_blended_overlay(
                base, clause, vis1, w, h, focus_info=focus, composite_mode="screen", dt_since_beat=None
            ),
            dtype=np.int16,
        )
        img2 = np.asarray(
            kinetic_text._draw_scene_blended_overlay(
                base, clause, vis2, w, h, focus_info=focus, composite_mode="screen", dt_since_beat=None
            ),
            dtype=np.int16,
        )
        img3 = np.asarray(
            kinetic_text._draw_scene_blended_overlay(
                base, clause, vis3, w, h, focus_info=focus, composite_mode="screen", dt_since_beat=None
            ),
            dtype=np.int16,
        )

        # Already-revealed left region (word 1) must be bit-for-bit identical as word 2 & 3 appear
        changed_1 = np.nonzero(np.abs(img1 - 24).max(axis=2) > 4)
        self.assertGreater(len(changed_1[0]), 20)
        x_left_end = int(changed_1[1].max())
        left_diff_12 = int(np.abs(img2[:, :x_left_end] - img1[:, :x_left_end]).max())
        left_diff_13 = int(np.abs(img3[:, :x_left_end] - img1[:, :x_left_end]).max())
        self.assertEqual(left_diff_12, 0, f"Word 1 jumped when word 2 arrived (max_diff={left_diff_12})")
        self.assertEqual(left_diff_13, 0, f"Word 1 jumped when word 3 arrived (max_diff={left_diff_13})")

        # Anchor word ("LINE") rendered taller than supporting words ("HOLD")
        diff_w3 = np.nonzero(np.abs(img3 - img2).max(axis=2) > 4)
        h_word1 = int(changed_1[0].max() - changed_1[0].min())
        h_anchor = int(diff_w3[0].max() - diff_w3[0].min())
        self.assertGreater(h_anchor, h_word1 * 1.15, f"Expected 1.42x anchor height > support ({h_anchor} vs {h_word1})")

    def test_track_clause_affine_dampened_pan_and_cut_reset(self):
        rng = np.random.default_rng(7)
        h, w = 180, 320
        bg = rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)
        bg = cv2.GaussianBlur(bg, (3, 3), 0)

        # Synthesize crisp +12px horizontal camera pan across frames
        frames = [bg]
        for k in (1, 2):
            m = np.array([[1.0, 0.0, 12.0 * k], [0.0, 1.0, 0.0]], dtype=np.float32)
            frames.append(cv2.warpAffine(bg, m, (w, h), borderMode=cv2.BORDER_REFLECT))
        # Append a hard shot cut (completely different brightness)
        frames.append(np.full((h, w, 3), 240, dtype=np.uint8))

        mats = kinetic_text._track_clause_affine(frames, damp=0.75, cut_thresh=38.0)
        self.assertEqual(len(mats), 4)
        # Frame 0 is anchored identity
        np.testing.assert_allclose(mats[0], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], atol=1e-4)
        # Dampened 0.75 pan of +12px -> ~ +9px
        self.assertGreater(float(mats[1][0, 2]), 5.0)
        self.assertLess(float(mats[1][0, 2]), 11.5)
        # Hard cut resets cumulative transform back to identity
        np.testing.assert_allclose(mats[3], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], atol=1e-4)

    def test_beat_optics_decay_and_bounds(self):
        roi = np.full((64, 128, 3), 0.25, dtype=np.float32)
        roi[20:44, 40:88] = 0.92
        alpha = np.zeros((64, 128, 1), dtype=np.float32)
        alpha[20:44, 40:88] = 1.0

        hit = kinetic_text._apply_beat_optics(roi, alpha, dt_since_beat=0.0, height=360)
        late = kinetic_text._apply_beat_optics(roi, alpha, dt_since_beat=1.0, height=360)
        self.assertEqual(hit.shape, roi.shape)
        self.assertGreaterEqual(float(hit.min()), 0.0)
        self.assertLessEqual(float(hit.max()), 1.0)
        # Beat hit changes pixels significantly more than late decayed state
        self.assertGreater(float(np.abs(hit - roi).mean()), float(np.abs(late - roi).mean()))

    def test_build_voiceline_callout_clause(self):
        cl = kinetic_text.build_voiceline_callout_clause({
            "callout": "UNLIMITED VOID",
            "start": 12.0,
            "end": 13.6,
            "character": "gojo",
        })
        self.assertEqual(cl["layout"], "behind_subject")
        self.assertTrue(cl["is_callout"])
        self.assertEqual(cl["character"], "gojo")
        self.assertEqual(cl["text"], "UNLIMITED VOID")
        self.assertEqual(cl["anchor_word"], "VOID")
        self.assertEqual(len(cl["words"]), 2)
        self.assertGreaterEqual(cl["words"][1]["start"], cl["words"][0]["start"])


if __name__ == "__main__":
    unittest.main()
