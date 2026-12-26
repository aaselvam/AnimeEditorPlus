"""Pure-stdlib unit tests for src.editor.choreographer."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from src.editor import choreographer


def _make_emb(vals: list[float]) -> bytes:
    """Pack float list in [-1, 1] into 64-byte signed int8 bytes."""
    padded = (vals + [0.0] * 64)[:64]
    out = bytearray()
    for v in padded:
        iv = max(-127, min(127, int(round(v * 127.0))))
        out.append(iv & 0xFF)
    return bytes(out)


class ChoreographerTests(unittest.TestCase):
    def test_blueprint_exact_duration_and_no_drift(self):
        dur = 18.75
        beats = [i * 0.5 for i in range(40)]
        kicks = [i * 0.5 for i in range(0, 40, 2)]
        snares = [0.5 + i * 1.0 for i in range(20)]
        drops = [7.5]
        risers = [5.5, 6.0, 6.5, 7.0]

        slots = choreographer.build_phrase_blueprint(
            duration=dur, start=0.0, beats=beats,
            kicks=kicks, snares=snares, drops=drops, risers=risers,
        )
        self.assertGreaterEqual(len(slots), 6)
        self.assertEqual(slots[0]["t0"], 0.0)
        self.assertAlmostEqual(slots[-1]["t1"], dur, places=6)
        total_dur = sum(s["dur"] for s in slots)
        self.assertAlmostEqual(total_dur, dur, places=4)
        for i in range(1, len(slots)):
            self.assertAlmostEqual(slots[i]["t0"], slots[i - 1]["t1"], places=6)
            self.assertGreater(slots[i]["dur"], 0.0)
            for key in (
                "slot_idx", "t0", "t1", "dur", "regime", "on_drop", "on_snare",
                "has_riser", "breath_window", "preferred_tags", "allow_acting",
                "target_speed_mode",
            ):
                self.assertIn(key, slots[i])

    def test_blueprint_regime_ordering(self):
        beats = [i * 0.5 for i in range(36)]
        kicks = [i * 0.5 for i in range(36)]
        snares = [0.5 + i * 1.0 for i in range(18)]
        slots = choreographer.build_phrase_blueprint(
            duration=16.0, start=0.0, beats=beats,
            kicks=kicks, snares=snares, drops=[6.5], risers=[4.5, 5.5, 6.0],
        )
        regimes = [s["regime"] for s in slots]
        self.assertIn("SETUP_TENSION", regimes)
        self.assertIn("RISER_ACCEL", regimes)
        self.assertIn("BREATH_GATE", regimes)
        self.assertIn("DROP_FLURRY", regimes)
        self.assertIn("HERO_RIDEOUT", regimes)
        i_setup = regimes.index("SETUP_TENSION")
        i_riser = regimes.index("RISER_ACCEL")
        i_breath = regimes.index("BREATH_GATE")
        i_flurry = regimes.index("DROP_FLURRY")
        i_hero = regimes.index("HERO_RIDEOUT")
        self.assertLess(i_setup, i_riser)
        self.assertLess(i_riser, i_breath)
        self.assertLess(i_breath, i_flurry)
        self.assertLess(i_flurry, i_hero)

    def test_blueprint_short_duration_safe(self):
        slots = choreographer.build_phrase_blueprint(duration=2.2, start=0.0, beats=[0.5, 1.0, 1.5])
        self.assertGreaterEqual(len(slots), 1)
        self.assertEqual(slots[0]["t0"], 0.0)
        self.assertAlmostEqual(slots[-1]["t1"], 2.2, places=6)

    def test_mine_motif_chains_distinct_parents_and_similarity(self):
        emb_same = _make_emb([0.8, 0.4, -0.2, 0.5])
        emb_diff = _make_emb([-0.8, -0.5, 0.7, -0.4])
        shots = [
            {"shot_id": 0, "parent_name": "a.mp4", "action_tags": ["sword_slash"], "dom_angle": 0.4, "symmetry": 180, "sakuga_u8": 220, "emb": emb_same},
            {"shot_id": 1, "parent_name": "b.mp4", "action_tags": ["sword_slash"], "dom_angle": 0.45, "symmetry": 175, "sakuga_u8": 210, "emb": emb_same},
            {"shot_id": 2, "parent_name": "c.mp4", "action_tags": ["sword_slash"], "dom_angle": 0.42, "symmetry": 185, "sakuga_u8": 230, "emb": emb_same},
            {"shot_id": 3, "parent_name": "a.mp4", "action_tags": ["sword_slash"], "dom_angle": 0.41, "symmetry": 178, "sakuga_u8": 200, "emb": emb_same},
            {"shot_id": 4, "parent_name": "d.mp4", "action_tags": ["sword_slash"], "dom_angle": 1.9, "symmetry": 20, "sakuga_u8": 150, "emb": emb_diff},
        ]
        chains = choreographer.mine_motif_chains(shots, min_len=3, max_len=4, min_sim=0.72)
        self.assertGreaterEqual(len(chains), 1)
        top = chains[0]
        self.assertEqual(top["tag"], "sword_slash")
        self.assertGreaterEqual(top["score"], 0.72)
        self.assertEqual(len(top["shots"]), 3)
        self.assertEqual(len(top["parents"]), 3)
        self.assertNotIn("d.mp4", top["parents"])

    def test_gumbel_determinism(self):
        a = choreographer.gumbel_noise(seed=42, key="0:1:identity", tau=3.5)
        b = choreographer.gumbel_noise(seed=42, key="0:1:identity", tau=3.5)
        c = choreographer.gumbel_noise(seed=43, key="0:1:identity", tau=3.5)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertTrue(math.isfinite(a))

    def test_dpp_diversity_bonus(self):
        e1 = _make_emb([1.0, 0.0, 0.0, 0.0])
        e_orth = _make_emb([0.0, 1.0, 0.0, 0.0])
        e_dup = _make_emb([1.0, 0.0, 0.0, 0.0])
        b_orth = choreographer.dpp_diversity_bonus(e_orth, [e1], scale=6.0)
        b_dup = choreographer.dpp_diversity_bonus(e_dup, [e1], scale=6.0)
        self.assertAlmostEqual(b_orth, 6.0, places=2)
        self.assertAlmostEqual(b_dup, 0.0, places=2)

    def test_load_recent_parent_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "edit1"
            d.mkdir()
            (d / "cuts.json").write_text(json.dumps({
                "cuts": [
                    {"path": "C:/clips/alpha.mp4"},
                    {"path": "C:/clips/alpha.mp4"},
                    {"path": "C:/clips/beta.mp4"},
                ]
            }), encoding="utf-8")
            counts = choreographer.load_recent_parent_counts(tmp, last_n=5)
            self.assertEqual(counts["alpha.mp4"], 2)
            self.assertEqual(counts["beta.mp4"], 1)


if __name__ == "__main__":
    unittest.main()
