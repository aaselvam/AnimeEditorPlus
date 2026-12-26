"""Pure-stdlib unit tests for Flow V3, velocity coupling, shutter blur & judge strips."""
from __future__ import annotations

import time
import unittest

from src.editor import flow_v3, judge, looks, velocity


def _make_frame(
    bg_dx=0.0, bg_dy=0.0, bg_zoom=0.0, bg_rot=0.0,
    fg_dx=0.8, fg_dy=0.0, fg_speed=0.8,
    fg_cx=0.5, fg_cy=0.5, fg_scale=0.35,
    dom_angle=0.0, line_aniso=0.7,
    luma=120, lab_a=128, lab_b=128, symmetry=128,
    sakuga=200, impact=0, cadence=220, flags=0,
    fg_mask=0x0000003C3C000000,
):
    return (
        float(bg_dx), float(bg_dy), float(bg_zoom), float(bg_rot),
        float(fg_dx), float(fg_dy), float(fg_speed),
        float(fg_cx), float(fg_cy), float(fg_scale),
        float(dom_angle), float(line_aniso),
        int(luma), int(lab_a), int(lab_b), int(symmetry),
        int(sakuga), int(impact), int(cadence), int(flags),
        int(fg_mask),
    )


def _make_emb(val=64):
    return bytes([val & 0xFF] * 64)


class _SyntheticShotLib:
    def __init__(self, shots, frames, embs=None, impact_bridges=None):
        self.shots = shots
        self.frames = frames
        self.embs = embs or [_make_emb(64) for _ in frames]
        self.impact_bridges = impact_bridges or []

    def frame_at(self, idx):
        return self.frames[idx]

    def emb_at(self, idx):
        return self.embs[idx]


class FlowV3Tests(unittest.TestCase):
    def test_hflip_rescues_opposite_direction_flow(self):
        fa = _make_frame(fg_dx=0.9, fg_dy=0.0, fg_speed=0.9, fg_cx=0.3, fg_cy=0.5)
        fb_opp = _make_frame(fg_dx=-0.9, fg_dy=0.0, fg_speed=0.9, fg_cx=0.7, fg_cy=0.5)

        r_id = flow_v3.score_transition_frames(fa, fb_opp, flip_b="identity", regime="DROP_FLURRY")
        self.assertTrue(r_id["vetoed"])
        self.assertEqual(r_id["score"], 0.0)  # Strict hard-veto integrity (never coerced to 18.0!)

        r_hf = flow_v3.score_transition_frames(fa, fb_opp, flip_b="hflip", regime="DROP_FLURRY")
        self.assertFalse(r_hf["vetoed"])
        self.assertGreater(r_hf["score"], 65.0)
        self.assertAlmostEqual(r_hf["angle_diff"], 0.0, places=1)

    def test_empty_bg_and_hard_vetoes_stay_zero(self):
        fa = _make_frame(fg_dx=0.8, fg_dy=0.0, fg_speed=0.8)
        fb_empty = _make_frame(fg_dx=0.8, fg_dy=0.0, fg_speed=0.8, flags=flow_v3.FLAG_IS_EMPTY_BG)
        r_empty = flow_v3.score_transition_frames(fa, fb_empty, regime="DROP_FLURRY")
        self.assertTrue(r_empty["vetoed"])
        self.assertEqual(r_empty["score"], 0.0)
        self.assertEqual(r_empty["veto_reason"], "empty_bg")

        fb_good = _make_frame(fg_dx=0.8, fg_dy=0.0, fg_speed=0.8)
        r_act = flow_v3.score_transition_frames(
            fa, fb_good, shot_b={"action_tags": ["romance_intimate"]}, regime="DROP_FLURRY",
        )
        self.assertTrue(r_act["vetoed"])
        self.assertEqual(r_act["score"], 0.0)
        self.assertEqual(r_act["veto_reason"], "acting_in_flurry")

        fb_low_cad = _make_frame(fg_dx=0.8, fg_dy=0.0, fg_speed=0.8, cadence=100)
        r_cad = flow_v3.score_transition_frames(fa, fb_low_cad, regime="HERO_RIDEOUT")
        self.assertTrue(r_cad["vetoed"])
        self.assertEqual(r_cad["score"], 0.0)
        self.assertEqual(r_cad["veto_reason"], "low_cadence_hero")

    def test_micro_reframe_snaps_centroid_and_clamps_scale(self):
        fa = _make_frame(fg_cx=0.35, fg_cy=0.45, fg_scale=0.40)
        fb = _make_frame(fg_cx=0.50, fg_cy=0.50, fg_scale=0.30)
        s, rx, ry = flow_v3._solve_micro_reframe(fa, fb)
        self.assertGreater(s, 1.0)
        self.assertLessEqual(s, 1.22)
        margin = (s - 1.0) / (2.0 * s)
        self.assertLessEqual(abs(rx - 0.5), margin + 1e-6)
        self.assertLessEqual(abs(ry - 0.5), margin + 1e-6)
        self.assertGreater(rx, 0.5)  # B is right of A -> crop shifts right to bring B left

    def test_performance_on_10000_synthetic_frames(self):
        # 250 shots * 40 frames = 10,000 frames @ 8 fps
        n_shots = 250
        f_per = 40
        frames = []
        shots = []
        for s_i in range(n_shots):
            ang = (s_i % 8) * (3.14159 / 4.0)
            dx = 0.75 * (1.0 if s_i % 2 == 0 else -1.0)
            dy = 0.25 if (s_i % 3 == 0) else 0.0
            f0 = len(frames)
            for _ in range(f_per):
                frames.append(_make_frame(fg_dx=dx, fg_dy=dy, fg_speed=0.8, dom_angle=ang, sakuga=180 + (s_i % 60), cadence=220))
            shots.append({
                "shot_id": s_i,
                "parent_name": f"clip_{s_i:03d}.mp4",
                "parent_path": f"C:/clips/clip_{s_i:03d}.mp4",
                "frame_start": f0,
                "frame_end": f0 + f_per,
                "t_in": 0.0,
                "action_tags": ["sword_slash"] if s_i % 2 == 0 else ["energy_beam"],
                "impact_indices": [f0 + 18],
                "unique_cadence": 0.88,
                "palette_world": s_i % 4,
            })
        lib = _SyntheticShotLib(shots, frames, impact_bridges=[{"path": "burst.mp4", "frames": 3}])
        beats = [i * 0.5 for i in range(28)]

        t0 = time.perf_counter()
        plan, meta = flow_v3.build_flow_v3_plan(
            lib, beats=beats, duration=12.0, start=0.0,
            kicks=beats, snares=beats[1::2], drops=[5.0],
            beam_width=8, n_trajectories=3,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertGreater(len(plan), 3)
        self.assertEqual(meta["planner"], "flow_v3")
        self.assertLess(elapsed_ms, 1500.0)  # generous CI ceiling; typically <250ms
        for item in plan:
            self.assertIn("transform", item)
            self.assertIn("candidates", item)
            self.assertIn("fg_motion_vec", item)

    def test_velocity_couples_dry_flow_cut(self):
        c1 = velocity.whip_u_curve(0.8, 1.0, min_rate=0.4, max_rate=3.4)
        c2 = velocity.whip_u_curve(0.8, 1.0, min_rate=0.4, max_rate=3.4)
        out_c, in_c = velocity.couple_join_velocity(c1, c2, "cut", target=2.6, join_type="dry_flow")
        self.assertAlmostEqual(out_c["coupled_tail"], 2.6, places=2)
        self.assertAlmostEqual(in_c["coupled_head"], 2.6, places=2)

        # Plain calm cut without join_type="dry_flow" stays untouched
        u1, u2 = velocity.couple_join_velocity(c1, c2, "cut", target=2.6, join_type="calm_cut")
        self.assertIs(u1, c1)
        self.assertIs(u2, c2)

        # couple_plan_velocity respects join_type="dry_flow"
        plan = [
            {"speed": c1, "transition": "cut", "join_type": "start"},
            {"speed": c2, "transition": "cut", "join_type": "dry_flow"},
        ]
        velocity.couple_plan_velocity(plan, target=2.6)
        self.assertAlmostEqual(plan[0]["speed"]["coupled_tail"], 2.6, places=2)
        self.assertAlmostEqual(plan[1]["speed"]["coupled_head"], 2.6, places=2)
        self.assertIn("transition_peak_blur", plan[1])

    def test_looks_pre_decimation_tmix_with_slowmo_blend_false(self):
        curve = velocity.whip_u_curve(1.2, 1.0, min_rate=0.5, max_rate=3.0)
        vf = looks.shot_filter(
            "none", 28, speed=curve, slot_seconds=1.2,
            slowmo_blend=False, skip_setpts=True, slot_frames=28,
            source_fps=48.0,
        )
        # Never emit tmix:enable= (FFmpeg 7.0.1 ring-buffer subtraction artifact bug)
        self.assertNotIn("tmix=", vf)
        self.assertNotIn("minterpolate", vf)

    def test_judge_verify_join_strips_graceful_when_missing_media(self):
        plan = [
            {"clip": 1, "path": "nonexistent_a.mp4", "in": 0.0, "out": 1.0, "flow_score": 60.0},
            {"clip": 2, "path": "nonexistent_b.mp4", "in": 0.0, "out": 1.0, "flow_score": 55.0},
        ]
        out_plan, report = judge.verify_join_strips(None, [], plan, "work_tmp")
        self.assertTrue(report["skipped"])
        self.assertEqual(len(out_plan), 2)

        out_plan2, report2 = judge.verify_join_strips("ffmpeg", [], plan, "work_tmp")
        self.assertTrue(report2["skipped"])
        self.assertEqual(report2["checked"], 0)
        self.assertEqual(len(out_plan2), 2)

    def test_v5_focal_object_morph_and_clutter_penalty(self):
        from src.editor import shot_schema as ss
        # Compact circular yellow orb at top-left -> matching yellow orb at top-left
        orb_mask = 0b00001100_00001100
        orb_a = ss.unpack_focal(ss.pack_focal(
            0.32, 0.24, 0.11, 0.86, 0.18, 0.2, 0.05, 0.05,
            210, 128, 185, 190, 175, 210, ss.SHAPE_ORB_CIRCLE, ss.FOCAL_HIGH_POPOUT, orb_mask,
        ))
        orb_b = ss.unpack_focal(ss.pack_focal(
            0.33, 0.25, 0.10, 0.82, 0.22, 0.25, 0.04, 0.05,
            205, 132, 180, 185, 168, 200, ss.SHAPE_ORB_CIRCLE, ss.FOCAL_HIGH_POPOUT, orb_mask,
        ))
        # Diffuse golden leaves/petals clutter (should be brutally penalized against ORB_CIRCLE!)
        leaves = ss.unpack_focal(ss.pack_focal(
            0.60, 0.62, 0.04, 0.25, 0.45, 0.9, 0.10, -0.05,
            195, 130, 175, 80, 32, 110, ss.SHAPE_DIFFUSE_CLUTTER, 0, 0b01000000_00000000,
        ))
        fa = _make_frame(fg_cx=0.32, fg_cy=0.24, fg_scale=0.14, fg_mask=orb_mask, fg_speed=0.45, sakuga=160)
        fb_orb = _make_frame(fg_cx=0.33, fg_cy=0.25, fg_scale=0.13, fg_mask=orb_mask, fg_speed=0.45, sakuga=160)
        fb_leaf = _make_frame(fg_cx=0.60, fg_cy=0.62, fg_scale=0.08, fg_mask=0b01000000_00000000, fg_speed=0.45, sakuga=160)
        edge_dummy = bytes([2] * 16)

        sc_morph = flow_v3.score_transition_frames(
            fa, fb_orb, shot_b={"unique_cadence": 0.9}, regime="DROP_FLURRY",
            focal_a=orb_a, focal_b_raw=orb_b, edge_a=edge_dummy, edge_b_raw=edge_dummy,
        )
        self.assertEqual(sc_morph["best_mode"], "focal_object_morph")
        self.assertGreaterEqual(sc_morph["score"], 75.0)
        jt = flow_v3.classify_join_v3(
            sc_morph["score"], sc_morph["angle_diff"], "SETUP_TENSION",
            best_mode=sc_morph["best_mode"], luma_diff=sc_morph["luma_diff"],
        )
        self.assertIn(jt["transition"], ("dissolve", "slow_dissolve"))

        sc_clutter = flow_v3.score_transition_frames(
            fa, fb_leaf, shot_b={"unique_cadence": 0.9}, regime="DROP_FLURRY",
            focal_a=orb_a, focal_b_raw=leaves, edge_a=edge_dummy, edge_b_raw=edge_dummy,
        )
        self.assertLess(sc_clutter["score"], 45.0)

    def test_v5_pose_silhouette_match_emits_impact_frame_bw(self):
        from src.editor import shot_schema as ss
        pose_mask = 0b00110000_00110000_00110000_00110000
        fig_a = ss.unpack_focal(ss.pack_focal(
            0.48, 0.50, 0.12, 0.45, 0.65, 1.4, 0.0, 0.0,
            110, 130, 128, 120, 165, 190, ss.SHAPE_SLASH_BLADE, ss.FOCAL_HIGH_POPOUT, pose_mask,
        ))
        fig_b = ss.unpack_focal(ss.pack_focal(
            0.50, 0.48, 0.13, 0.48, 0.60, 1.45, 0.0, 0.0,
            120, 125, 120, 140, 170, 195, ss.SHAPE_SLASH_BLADE, ss.FOCAL_HIGH_POPOUT, pose_mask,
        ))
        fa = _make_frame(fg_cx=0.48, fg_cy=0.50, fg_scale=0.18, fg_mask=pose_mask, fg_speed=0.45, sakuga=170)
        fb = _make_frame(fg_cx=0.50, fg_cy=0.48, fg_scale=0.19, fg_mask=pose_mask, fg_speed=0.45, sakuga=170)
        edge_a = bytes([4 if (i % 4 in (1, 2)) else 255 for i in range(16)])
        edge_b = bytes([4 if (i % 4 in (1, 2)) else 255 for i in range(16)])
        sc = flow_v3.score_transition_frames(
            fa, fb, shot_b={"unique_cadence": 0.9}, regime="DROP_FLURRY",
            focal_a=fig_a, focal_b_raw=fig_b, edge_a=edge_a, edge_b_raw=edge_b,
        )
        self.assertEqual(sc["best_mode"], "pose_silhouette_match")
        self.assertGreaterEqual(sc["score"], 75.0)
        jt = flow_v3.classify_join_v3(
            sc["score"], sc["angle_diff"], "DROP_FLURRY",
            best_mode=sc["best_mode"], impact_bw_count=0, steps_since_impact_bw=5,
        )
        self.assertEqual(jt["transition"], "impact_frame_bw")


if __name__ == "__main__":
    unittest.main()
