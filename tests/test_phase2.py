"""Phase 2: color acts, cause-and-effect chains, artifact reject, visual link mining."""
import unittest
from pathlib import Path

from src.editor.embed import mine_visual_links
from src.editor.eye import SCALE_H, SCALE_W, band_artifact_score, palette_signature
from src.editor.flow import (
    _screen_travel_dir,
    assign_phrase_palette_affinity,
    cause_effect_chain_bonus,
    cluster_clip_palettes,
    directional_momentum_bonus,
    join_directional_momentum,
    palette_chain_increment,
    palette_join_cost,
    search,
    transform_feat_hflip,
)
from src.editor.handles import (
    card_from_samples,
    classify_kinetic_role,
    extract_link_units,
    samples_from_raw,
)


def _solid_frame(rgb, width=SCALE_W, height=SCALE_H):
    r, g, b = rgb
    return bytes([r, g, b] * (width * height))


def _vhs_frame(width=SCALE_W, height=SCALE_H):
    raw = bytearray(width * height * 3)
    for y in range(height):
        if y % 2 == 0:
            pix = (255, 0, 220)
        else:
            pix = (0, 255, 40)
        for x in range(width):
            i = (y * width + x) * 3
            raw[i:i + 3] = bytes(pix)
    return bytes(raw)


def _motion_sample(t, rgb=(80, 90, 120), mag=18.0, dx=4.0, dy=0.0, blob=0.32,
                   artifact=0.0, static=False, key=None, hold=False):
    r, g, b = rgb
    y = 0.3 * r + 0.6 * g + 0.1 * b
    look = {
        "r": r, "g": g, "b": b, "y": y, "cx": 0.50, "cy": 0.48,
        "fg_cx": 0.50, "fg_cy": 0.48, "blob": blob, "contrast": 38.0,
        "band_artifact_score": artifact, "static_filler": static,
    }
    if key:
        look["key_class"] = key
    return {
        "t": round(t, 2), "hold": hold, "look": look,
        "move": {"dx": dx, "dy": dy, "mag": mag, "sad": 4.0, "rel_mag": mag / 40.0, "coherence": 0.7},
        "camera": {"dx": 0.2, "dy": 0.0, "mag": 0.4, "zoom": 0.0, "roll": 0.0},
        "subject": {"dx": dx, "dy": dy, "mag": max(2.0, mag * 0.4)},
        "static_filler": static,
    }


def _clip_track(clip_id, seconds=3.2, rgb=(80, 90, 120), mag=20.0, dx=4.0, dy=0.0,
                key="cool_cyan", role=None, vector=None, static=False):
    samples = []
    n = int(round(seconds * 10))
    for i in range(n):
        samples.append(_motion_sample(
            i / 10.0, rgb=rgb, mag=mag, dx=dx, dy=dy, key=key, static=static,
        ))
    card = card_from_samples(samples, seconds)
    unit = {
        "id": "u0", "clip": clip_id, "in": 0.1, "out": round(seconds - 0.2, 2),
        "core_in": 0.1, "core_out": round(seconds - 0.2, 2),
        "quality": 0.82, "action_salience": 0.82, "expressive_salience": 0.60,
        "in_place_jitter": False, "coherent_travel": 0.74,
        "action_type": "melee_clash", "can_hflip": True, "can_reverse": True,
        "motifs": [], "key_class": key, "kinetic_role": role, "static_filler": static,
        "enter_sig": {
            "t": 0.1, "dx": dx, "dy": dy, "mag": mag,
            "camera": {"dx": 0.0, "dy": 0.0, "zoom": 0.0, "roll": 0.0},
            "fg": {"cx": 0.48, "cy": 0.50, "blob": 0.32},
            "glow": {"br_cx": 0.48, "br_cy": 0.50, "br_area": 0.0, "br_hue": 0},
            "motifs": [], "key_class": key, "r": rgb[0], "g": rgb[1], "b": rgb[2],
        },
        "exit_sig": {
            "t": round(seconds - 0.2, 2), "dx": dx, "dy": dy, "mag": mag,
            "camera": {"dx": 0.0, "dy": 0.0, "zoom": 0.0, "roll": 0.0},
            "fg": {"cx": 0.48, "cy": 0.50, "blob": 0.32},
            "glow": {"br_cx": 0.48, "br_cy": 0.50, "br_area": 0.0, "br_hue": 0},
            "motifs": [], "key_class": key,
        },
    }
    track = {
        "clip": clip_id, "seconds": float(seconds), "samples": samples,
        "path": Path(f"p2_{clip_id}.mp4"), "card": card, "link_units": [unit],
    }
    if vector is not None:
        track["vectors"] = [
            {"t": 0.1, "role": "enter", "vector": list(vector), "fg_vector": list(vector),
             "focal": list(vector)},
            {"t": round(seconds - 0.2, 2), "role": "exit", "vector": list(vector),
             "fg_vector": list(vector), "focal": list(vector)},
        ]
    return track


class ColorActContinuityTest(unittest.TestCase):
    def test_palette_extraction_affinity_whiplash_and_chain_reward(self):
        fire = palette_signature(_solid_frame((220, 70, 28)))
        cyan = palette_signature(_solid_frame((28, 150, 210)))
        dark = palette_signature(_solid_frame((16, 14, 20)))
        day = palette_signature(_solid_frame((70, 190, 55)))
        gray = palette_signature(_solid_frame((118, 118, 118)))
        self.assertEqual(fire["key_class"], "warm_fire")
        self.assertEqual(cyan["key_class"], "cool_cyan")
        self.assertEqual(dark["key_class"], "dark_moody")
        self.assertIn(day["key_class"], {"vibrant_day", "warm_fire"})
        self.assertEqual(gray["key_class"], "monochrome")
        self.assertGreaterEqual(fire["dom_hue_12"], 0)
        self.assertLessEqual(fire["dom_hue_12"], 11)
        self.assertGreater(fire["warmth"], cyan["warmth"])

        scanned = samples_from_raw(
            [_solid_frame((220, 70, 28), 32, 18)] * 6,
            large=[_solid_frame((220, 70, 28))] * 6,
        )
        self.assertEqual(scanned[0]["look"]["key_class"], "warm_fire")
        units = extract_link_units(scanned, 0.6)
        if units:
            self.assertEqual(units[0]["key_class"], "warm_fire")

        tracks = [
            _clip_track(1, rgb=(16, 14, 20), key="dark_moody"),
            _clip_track(2, rgb=(28, 150, 210), key="cool_cyan"),
            _clip_track(3, rgb=(220, 70, 28), key="warm_fire"),
            _clip_track(4, rgb=(70, 190, 55), key="vibrant_day"),
        ]
        counts = cluster_clip_palettes(tracks)
        self.assertGreaterEqual(counts.get("dark_moody", 0), 1)
        self.assertGreaterEqual(counts.get("warm_fire", 0), 1)
        phrases = [
            {"start": 0.0, "end": 4.0, "mode": "build", "is_drop": False},
            {"start": 4.0, "end": 8.0, "mode": "action", "is_drop": False},
            {"start": 8.0, "end": 12.0, "mode": "flurry", "is_drop": True},
        ]
        affinity = assign_phrase_palette_affinity(phrases, counts)
        self.assertEqual(len(affinity), 3)
        self.assertIn(affinity[0]["target"], {"dark_moody", "cool_cyan", "monochrome", "warm_fire"})
        self.assertTrue(affinity[2]["target"])

        whip = palette_join_cost("vibrant_day", "dark_moody", 1, phrase_boundary=False, bridged=False)
        bridged = palette_join_cost("vibrant_day", "dark_moody", 1, phrase_boundary=False, bridged=True)
        boundary = palette_join_cost("vibrant_day", "dark_moody", 1, phrase_boundary=True, bridged=False)
        self.assertGreaterEqual(whip, 10.0)
        self.assertLess(bridged, whip)
        self.assertLess(boundary, whip)

        chain3 = palette_join_cost("warm_fire", "warm_fire", 2)
        chain5 = palette_join_cost("warm_fire", "warm_fire", 4)
        self.assertLessEqual(chain3, -5.0)
        self.assertGreaterEqual(chain3, -9.0)
        self.assertLessEqual(chain5, -5.0)
        self.assertGreaterEqual(chain5, -9.0)

    def test_dark_accent_and_dark_neutral_are_dark_moody(self):
        accent = bytearray(_solid_frame((4, 4, 4)))
        n_pix = SCALE_W * SCALE_H
        n_accent = max(1, int(round(n_pix * 0.05)))
        for i in range(n_accent):
            accent[i * 3:i * 3 + 3] = bytes((220, 28, 28))
        dark_accent = palette_signature(bytes(accent))
        self.assertEqual(dark_accent["key_class"], "dark_moody")

        dark_neutral = palette_signature(_solid_frame((15, 15, 16)))
        self.assertEqual(dark_neutral["key_class"], "dark_moody")

    def test_sixth_palette_shot_has_no_cliff_and_mid_phrase_affinity_applies(self):
        run = 1
        increments = []
        for _shot in range(2, 7):
            nxt = run + 1
            increments.append(palette_chain_increment(run, nxt))
            run = nxt
        self.assertEqual(increments[-1], 0.0)
        self.assertLess(increments[0], 0.0)
        self.assertGreater(increments[-1], -1.0)

        mid_match = palette_join_cost(
            "warm_fire", "warm_fire", 0,
            phrase_boundary=False, bridged=False, target_affinity="warm_fire",
        )
        mid_miss = palette_join_cost(
            "warm_fire", "cool_cyan", 0,
            phrase_boundary=False, bridged=False, target_affinity="warm_fire",
        )
        self.assertLess(mid_match, mid_miss)
        self.assertLessEqual(mid_match, -3.0)


class CauseEffectChainTest(unittest.TestCase):
    def _role_samples(self, **kwargs):
        samples = [_motion_sample(i / 10.0, **kwargs) for i in range(8)]
        return samples

    def test_kinetic_roles_and_beam_chain_rewards(self):
        windup = self._role_samples(mag=12.0, dx=1.0, dy=0.0)
        windup[-1]["move"]["mag"] = 20.0
        self.assertEqual(
            classify_kinetic_role(windup, [{"impact": 0.1}] * 8, action_type="melee_clash"),
            "windup",
        )
        slash = self._role_samples(mag=22.0, dx=5.0, dy=0.2)
        self.assertEqual(
            classify_kinetic_role(slash, [{"impact": 0.2}] * 8, action_type="melee_clash"),
            "strike_slash",
        )
        impact = self._role_samples(mag=28.0, dx=2.0, dy=0.0)
        self.assertEqual(
            classify_kinetic_role(impact, [{"impact": 0.7}] * 8, action_type="impact_burst"),
            "impact_blast",
        )
        rise = self._role_samples(mag=18.0, dx=0.4, dy=-3.2)
        self.assertEqual(
            classify_kinetic_role(rise, [{"impact": 0.1}] * 8, action_type="sakuga_camera"),
            "airborne_rise",
        )
        fall = self._role_samples(mag=18.0, dx=0.4, dy=3.2)
        self.assertEqual(
            classify_kinetic_role(fall, [{"impact": 0.1}] * 8, action_type="sakuga_camera"),
            "airborne_fall",
        )
        land = self._role_samples(mag=8.0, dx=0.2, dy=0.8)
        for s in land:
            s["look"]["fg_cy"] = 0.62
            s["look"]["act_cy"] = 0.62
        self.assertEqual(
            classify_kinetic_role(land, [{"impact": 0.1}] * 8, action_type="reaction_hold"),
            "landing_crouch",
        )
        eyes = self._role_samples(mag=6.0, dx=0.1, dy=0.0, blob=0.55)
        self.assertEqual(
            classify_kinetic_role(
                eyes, [{"impact": 0.0}] * 8, motifs=["eyes_closeup"],
                framing_class="closeup_face", action_type="closeup_motif",
            ),
            "eye_reveal",
        )
        grin = self._role_samples(mag=6.0, dx=0.1, dy=0.0, blob=0.50)
        self.assertEqual(
            classify_kinetic_role(
                grin, [{"impact": 0.0}] * 8, motifs=["grin_smile"],
                framing_class="closeup_face", action_type="closeup_motif",
            ),
            "grin_pose",
        )

        combat = cause_effect_chain_bonus(("windup", "strike_slash"), "impact_blast")
        gravity = cause_effect_chain_bonus(("airborne_rise", "airborne_fall"), "landing_crouch")
        eyes_chain = cause_effect_chain_bonus(("eye_reveal",), "grin_pose", snare_montage=True)
        self.assertLessEqual(combat, -8.0)
        self.assertLessEqual(gravity, -9.0)
        self.assertLessEqual(eyes_chain, -10.0)
        self.assertLessEqual(directional_momentum_bonus(3, True), -6.0)
        self.assertLessEqual(directional_momentum_bonus(4, True), -6.0)
        self.assertEqual(directional_momentum_bonus(3, False), 0.0)

        units = extract_link_units(slash, 0.8)
        self.assertTrue(units)
        self.assertIn(units[0].get("kinetic_role"), {None, "strike_slash", "chase_dash", "windup"})

    def test_hflip_directional_momentum_does_not_double_flip(self):
        raw_in = (
            {"dx": -5.0, "dy": 0.0, "mag": 18.0},
            18.0, 1.0, 0.40, 0.50,
            {"dx": -2.0, "dy": 0.0, "mag": 2.0, "zoom": 0.0, "roll": 0.0},
            False, None, None, None,
        )
        flipped = transform_feat_hflip(raw_in)
        self.assertEqual(_screen_travel_dir(raw_in), "left")
        self.assertEqual(_screen_travel_dir(flipped), "right")

        # Post-hflip incoming travel already matches a rightward chain.
        matched, next_len, next_dir = join_directional_momentum(
            "right", 2, _screen_travel_dir(flipped), "right",
        )
        self.assertLessEqual(matched, -6.0)
        self.assertEqual(next_len, 3)
        self.assertEqual(next_dir, "right")

        # A second flip would turn the already-corrected direction back to left
        # and would miss the chain; search must not do that.
        double_flipped = {"left": "right", "right": "left"}[_screen_travel_dir(flipped)]
        missed, _, _ = join_directional_momentum("right", 2, double_flipped, "right")
        self.assertEqual(missed, 0.0)


class ArtifactRejectTest(unittest.TestCase):
    def test_vhs_band_detection_trimming_and_static_filler(self):
        clean = band_artifact_score(_solid_frame((80, 90, 110)))
        glitch = band_artifact_score(_vhs_frame())
        self.assertLess(clean, 0.35)
        self.assertGreaterEqual(glitch, 0.58)

        samples = []
        for i in range(24):
            t = i / 10.0
            if i in (10, 11):
                samples.append(_motion_sample(t, rgb=(255, 0, 220), mag=22.0, artifact=0.86))
            else:
                samples.append(_motion_sample(t, rgb=(80, 90, 120), mag=20.0, artifact=0.04))
        units = extract_link_units(samples, 2.4)
        self.assertTrue(units)
        for unit in units:
            self.assertLess(float(unit.get("band_artifact_score") or 0.0), 0.62)
            self.assertFalse(unit["in"] < 1.05 < unit["out"] and unit["in"] < 1.15 < unit["out"])
            covered = unit["in"] <= 1.00 <= unit["out"] and unit["in"] <= 1.10 <= unit["out"]
            self.assertFalse(covered)

        still = []
        for i in range(16):
            still.append(_motion_sample(
                i / 10.0, rgb=(90, 70, 60), mag=3.0, dx=0.1, dy=0.0, blob=0.28, static=True,
            ))
            still[-1]["camera"]["mag"] = 0.2
        scanned = samples_from_raw(
            [_solid_frame((90, 70, 60), 32, 18)] * 8,
            large=[_solid_frame((90, 70, 60))] * 8,
        )
        self.assertTrue(any(s.get("static_filler") for s in scanned))
        filler_units = extract_link_units(still, 1.6)
        self.assertTrue(filler_units)
        self.assertTrue(any(u.get("static_filler") for u in filler_units))


class VisualLinkMinerTest(unittest.TestCase):
    def test_cross_clip_twins_ignore_same_clip_and_boost_search(self):
        twin = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        near = [0.96, 0.28, 0.0, 0.0, 0.0, 0.0]
        other = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        tracks = [
            _clip_track(1, vector=twin, key="cool_cyan"),
            _clip_track(2, vector=near, key="cool_cyan"),
            _clip_track(3, vector=other, key="warm_fire", rgb=(220, 70, 28)),
            _clip_track(4, vector=[0.0, 0.0, 1.0, 0.0, 0.0, 0.0], key="dark_moody", rgb=(16, 14, 20)),
        ]
        # Same-clip duplicate handles must not appear as mined twins.
        tracks[0]["link_units"].append(dict(tracks[0]["link_units"][0], id="u1", **{"in": 1.4, "out": 2.6}))
        tracks[0]["vectors"].append({
            "t": 1.4, "role": "enter", "vector": twin, "fg_vector": twin, "focal": twin,
        })

        links = mine_visual_links(tracks, top_k=24, min_sim=0.80)
        self.assertTrue(links)
        self.assertTrue(all(item["clip_a"] != item["clip_b"] for item in links))
        self.assertTrue(all(item["sim"] >= 0.80 for item in links))
        twin_pairs = {
            frozenset((item["clip_a"], item["clip_b"])) for item in links
        }
        self.assertIn(frozenset((1, 2)), twin_pairs)
        self.assertNotIn(frozenset((1, 3)), twin_pairs)

        pool = [
            _clip_track(1, seconds=3.4, vector=twin, key="cool_cyan", role="strike_slash"),
            _clip_track(2, seconds=3.4, vector=near, key="cool_cyan", role="impact_blast"),
        ]
        for i in range(3, 11):
            vec = [0.0] * 12
            vec[i] = 1.0
            pool.append(_clip_track(
                i, seconds=3.4, vector=vec,
                key="cool_cyan", rgb=(80, 90, 120), role="chase_dash",
            ))
        beats = [(round(i * 0.5, 2), 0.7, 0.6) for i in range(24)]
        kicks = [(round(i * 1.0, 2), 0.9) for i in range(12)]
        sequences = search(pool, beats, duration=8.0, start=0.0, kicks=kicks, width=6)
        self.assertTrue(sequences)
        plan = sequences[0]["plan"]
        clips = [shot["excerpt"]["clip"] for shot in plan]
        joined = any(
            {clips[i], clips[i + 1]} == {1, 2} for i in range(len(clips) - 1)
        )
        self.assertTrue(joined, f"mined visual twins were not chained: {clips}")
