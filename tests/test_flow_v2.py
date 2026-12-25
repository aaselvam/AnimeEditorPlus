"""Pure-stdlib unit tests for src/editor/flow_v2.py V2.2 (runs under python -B -S)."""
import unittest

from src.editor import flow_v2


def _win(cls, speed=0.6, conf=0.85, dx=0.0, dy=0.0, trend="steady", foe=(0.5, 0.5), roi=(0.5, 0.5), d8="none"):
    return {
        "pattern_class": cls,
        "norm_speed": speed,
        "confidence": conf,
        "screen_dx": dx,
        "screen_dy": dy,
        "speed_trend": trend,
        "foe_xy": list(foe),
        "roi_xy": list(roi),
        "direction_8way": d8,
    }


def _sub(ex, en, mean_L=45.0, chroma=22.0, tier=1, world=0, hue=None, role="action_battle"):
    return {
        "exit_window": ex,
        "entry_window": en,
        "color": {"mean_L": mean_L, "chroma": chroma, "chroma_tier": tier, "hue_hist": hue or [0.2] * 5 + [0.0] * 7},
        "palette_world": world,
        "role": role,
    }


class FlowV2GrammarTests(unittest.TestCase):
    def test_strong_same_class_passes(self):
        for cls in ("pan_h_R", "pan_h_L", "tilt_v_D", "tilt_v_U", "push_in", "pull_out", "orbit_L", "orbit_R", "roll_cw", "roll_ccw"):
            res = flow_v2.score_join_v2(_sub(_win(cls), _win(cls)), _sub(_win(cls), _win(cls)))
            self.assertTrue(res["passed"], f"{cls}->{cls} should pass: {res}")
            self.assertGreaterEqual(res["score"], flow_v2.MIN_FLOW_SCORE)
            self.assertIn("prob", res)

    def test_allowed_bridges(self):
        # User's Gojo suggestion: orbit -> push_in
        r1 = flow_v2.score_join_v2(_sub(_win("orbit_L"), _win("orbit_L")), _sub(_win("push_in"), _win("push_in")))
        self.assertTrue(r1["passed"], r1)
        self.assertEqual(r1["compat_kind"], "bridge_orbit_to_push")

        # Pan right (screen flow W: dx=-0.6) -> projectile flying W (dx=-0.7)
        r2 = flow_v2.score_join_v2(
            _sub(_win("pan_h_R", dx=-0.6, d8="W"), _win("pan_h_R", dx=-0.6, d8="W")),
            _sub(_win("projectile", dx=-0.7, d8="W"), _win("projectile", dx=-0.7, d8="W")),
        )
        self.assertTrue(r2["passed"], r2)

        # Projectile -> push_in with FOE near ROI
        r3 = flow_v2.score_join_v2(
            _sub(_win("projectile", roi=(0.45, 0.50), dx=0.5, d8="E"), _win("projectile", roi=(0.45, 0.50), dx=0.5, d8="E")),
            _sub(_win("push_in", foe=(0.50, 0.52)), _win("push_in", foe=(0.50, 0.52))),
        )
        self.assertTrue(r3["passed"], r3)

        # Same handedness roll -> orbit
        r4 = flow_v2.score_join_v2(_sub(_win("roll_cw"), _win("roll_cw")), _sub(_win("orbit_R"), _win("orbit_R")))
        self.assertTrue(r4["passed"], r4)

        # Screen-space pan/orbit same sweep (pan_h_R and orbit_L both sweep bg LEFT)
        r5 = flow_v2.score_join_v2(
            _sub(_win("pan_h_R", dx=-0.6, d8="W"), _win("pan_h_R", dx=-0.6, d8="W")),
            _sub(_win("orbit_L", dx=-0.6, d8="W"), _win("orbit_L", dx=-0.6, d8="W")),
        )
        self.assertTrue(r5["passed"], r5)

    def test_hard_clashes(self):
        clashes = [
            (_win("push_in"), _win("pull_out")),
            (_win("orbit_L"), _win("orbit_R")),
            (_win("orbit_L"), _win("tilt_v_D")),
            (_win("pan_h_R"), _win("tilt_v_D")),
            (_win("pan_h_L"), _win("pan_h_R")),
            (_win("projectile", dx=0.5, d8="E"), _win("static_acting")),
            (_win("push_in"), _win("uncertain")),
            (_win("orbit_L", conf=0.30), _win("orbit_L")),
            (_win("orbit_L"), _win("chaos")),
        ]
        for a, b in clashes:
            res = flow_v2.score_join_v2(_sub(a, a), _sub(b, b))
            self.assertFalse(res["passed"], f"Expected clash for {a['pattern_class']}->{b['pattern_class']}: {res}")
            self.assertEqual(res["score"], 0.0)

    def test_speed_and_phase_gates(self):
        r_fast = flow_v2.score_join_v2(_sub(_win("push_in", speed=0.4), _win("push_in", speed=0.4)),
                                       _sub(_win("push_in", speed=1.2), _win("push_in", speed=1.2)))
        self.assertFalse(r_fast["passed"])
        r_decel = flow_v2.score_join_v2(_sub(_win("push_in", speed=0.5, trend="decel_to_rest"), _win("push_in")),
                                        _sub(_win("push_in", speed=0.5), _win("push_in")))
        self.assertFalse(r_decel["passed"])
        r_rest = flow_v2.score_join_v2(_sub(_win("push_in", speed=0.5), _win("push_in")),
                                       _sub(_win("push_in"), _win("push_in", speed=0.5, trend="start_from_rest")))
        self.assertFalse(r_rest["passed"])

    def test_color_world_and_chroma_tier_gates(self):
        # v3_5 trippy high chroma (tier 2) -> grey smoke (tier 0) MUST hard-fail!
        r_tier = flow_v2.score_join_v2(
            _sub(_win("push_in"), _win("push_in"), mean_L=55.0, chroma=48.0, tier=2),
            _sub(_win("push_in"), _win("push_in"), mean_L=50.0, chroma=6.0, tier=0),
        )
        self.assertFalse(r_tier["passed"])
        self.assertEqual(r_tier["compat_kind"], "color_clash")

        # Luma jump > 40 without flash MUST hard-fail
        r_luma = flow_v2.score_join_v2(
            _sub(_win("push_in"), _win("push_in"), mean_L=15.0, chroma=20.0, tier=1),
            _sub(_win("push_in"), _win("push_in"), mean_L=75.0, chroma=20.0, tier=1),
        )
        self.assertFalse(r_luma["passed"])

        # Chain world constraint
        adj = {0: [1], 1: [0, 2], 2: [1]}
        self.assertTrue(flow_v2.chain_worlds_ok([{"palette_world": 0}, {"palette_world": 1}, {"palette_world": 0}], adj))
        self.assertFalse(flow_v2.chain_worlds_ok([{"palette_world": 0}, {"palette_world": 2}], adj))
        self.assertFalse(flow_v2.chain_worlds_ok([{"palette_world": 0}, {"palette_world": 1}, {"palette_world": 2}], adj))

    def test_palette_world_clustering_deterministic(self):
        subs = [
            {"color": {"mean_L": 25.0, "chroma": 45.0, "hue_hist": [0.8] + [0.02] * 11}},
            {"color": {"mean_L": 28.0, "chroma": 42.0, "hue_hist": [0.75] + [0.02] * 11}},
            {"color": {"mean_L": 50.0, "chroma": 6.0, "hue_hist": [0.08] * 12}},
            {"color": {"mean_L": 48.0, "chroma": 8.0, "hue_hist": [0.08] * 12}},
            {"color": {"mean_L": 78.0, "chroma": 18.0, "hue_hist": [0.0] * 6 + [0.8] + [0.04] * 5}},
            {"color": {"mean_L": 75.0, "chroma": 20.0, "hue_hist": [0.0] * 6 + [0.75] + [0.05] * 5}},
        ]
        names, adj = flow_v2.cluster_palette_worlds_stdlib(subs, k=3)
        self.assertEqual(len(names), 3)
        self.assertEqual(subs[0]["palette_world"], subs[1]["palette_world"])
        self.assertEqual(subs[2]["palette_world"], subs[3]["palette_world"])
        self.assertEqual(subs[4]["palette_world"], subs[5]["palette_world"])
        self.assertNotEqual(subs[0]["palette_world"], subs[2]["palette_world"])

    def test_v22_relaxed_vetoes_and_regressions(self):
        # 2D background angle mismatch > 50 deg inside same orbit_R class still clashes
        r_ang = flow_v2.score_join_v2(
            _sub(_win("orbit_R", dx=0.5, dy=0.8, d8="SE"), _win("orbit_R")),
            _sub(_win("orbit_R"), _win("orbit_R", dx=0.9, dy=-0.5, d8="NE")),
        )
        self.assertFalse(r_ang["passed"])

        # Extreme foreground opposition on pure pan/orbit MUST still be rejected
        ea = _win("orbit_R", dx=0.8, dy=0.0, d8="E")
        ea.update({"fg_dx": 0.9, "fg_dy": 0.2, "fg_speed": 0.92})
        eb = _win("orbit_R", dx=0.8, dy=0.0, d8="E")
        eb.update({"fg_dx": -0.9, "fg_dy": -0.2, "fg_speed": 0.92})
        r_fg = flow_v2.score_join_v2(_sub(ea, ea), _sub(eb, eb))
        self.assertFalse(r_fg["passed"])
        self.assertEqual(r_fg["compat_kind"], "fg_dir_clash")

        # Opus #69: fg_dir_clash is DISABLED on push_in / pull_out / roll / approach!
        pa = _win("orbit_R", dx=0.8, dy=0.0, d8="E")
        pa.update({"fg_dx": 0.9, "fg_dy": 0.0, "fg_speed": 0.95})
        pb = _win("push_in", dx=0.0, dy=0.0)
        pb.update({"fg_dx": -0.9, "fg_dy": 0.0, "fg_speed": 0.95})
        r_push = flow_v2.score_join_v2(_sub(pa, pa), _sub(pb, pb))
        self.assertNotEqual(r_push["compat_kind"], "fg_dir_clash")
        self.assertTrue(r_push["passed"], r_push)

        # Opus #69: tracking camera + character_running IS allowed (v4_3 style)!
        sa_t = _sub(_win("orbit_R", speed=1.4, dx=0.9, dy=0.0), _win("orbit_R", speed=1.4), role="action_battle")
        sb_t = _sub(_win("orbit_R", speed=1.5, dx=0.9, dy=0.0), _win("orbit_R", speed=1.5), role="character_running")
        r_track = flow_v2.score_join_v2(sa_t, sb_t)
        self.assertTrue(r_track["passed"], r_track)

        # Aerial projectile -> character_running MUST still hard-fail!
        sa_a = _sub(_win("projectile", speed=1.4, dx=0.9, dy=0.0, d8="E"), _win("projectile"), role="aerial_projectile")
        sb_a = _sub(_win("orbit_R", speed=1.2, dx=0.9, dy=0.0, d8="E"), _win("orbit_R"), role="character_running")
        r_air = flow_v2.score_join_v2(sa_a, sb_a)
        self.assertFalse(r_air["passed"])
        self.assertEqual(r_air["compat_kind"], "role_clash")

        # Soft monotonicity: better speed match + same palette world scores higher
        good = flow_v2.score_join_v2(
            _sub(_win("orbit_R", speed=1.0, dx=0.8), _win("orbit_R"), mean_L=50.0, world=0),
            _sub(_win("orbit_R"), _win("orbit_R", speed=1.0, dx=0.8), mean_L=52.0, world=0),
        )
        worse = flow_v2.score_join_v2(
            _sub(_win("orbit_R", speed=1.0, dx=0.8), _win("orbit_R"), mean_L=30.0, world=0),
            _sub(_win("orbit_R"), _win("orbit_R", speed=1.6, dx=0.8), mean_L=65.0, world=3),
            adjacent_worlds={0: [1], 3: [2]},
        )
        self.assertGreater(good["score"], worse["score"])

    def test_classify_join_type(self):
        sa = _sub(_win("orbit_R", dx=0.8), _win("orbit_R"))
        sb = _sub(_win("orbit_R", dx=0.8), _win("orbit_R"))

        # High-score strong match -> dry_flow hard cut
        jt_dry = flow_v2.classify_join_type(
            sa, sb, {"score": 82.0, "passed": True, "compat_kind": "strong_same_class"}
        )
        self.assertEqual(jt_dry["join_type"], "dry_flow")
        self.assertEqual(jt_dry["transition"], "cut")
        self.assertIsNone(jt_dry["bridge_spec"])

        # Moderate score -> bridged with direction-matched whoosh_right
        jt_br = flow_v2.classify_join_type(
            sa, sb, {"score": 65.0, "passed": True, "compat_kind": "bridge_orbit_to_push"}
        )
        self.assertEqual(jt_br["join_type"], "bridged")
        self.assertIsInstance(jt_br["bridge_spec"], dict)
        self.assertEqual(jt_br["sfx_kind"], "whoosh_right")
        self.assertGreater(jt_br["bridge_spec"]["dx"], 0.0)

        # Drop -> impact_stop
        jt_imp = flow_v2.classify_join_type(
            sa, sb, {"score": 70.0, "passed": True, "compat_kind": "strong_same_class"}, is_drop=True
        )
        self.assertEqual(jt_imp["join_type"], "impact_stop")
        self.assertEqual(jt_imp["sfx_kind"], "impact_sub")

        # bridged_enabled=False -> forced dry_flow
        jt_off = flow_v2.classify_join_type(
            sa, sb, {"score": 55.0, "passed": False, "compat_kind": "bridge_orbit_to_push"}, bridged_enabled=False
        )
        self.assertEqual(jt_off["join_type"], "dry_flow")
        self.assertIsNone(jt_off["bridge_spec"])


if __name__ == "__main__":
    unittest.main()
