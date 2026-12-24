"""Phase 1: match-cut calibration, clip freshness, letterbox strip, judge enforcement."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.editor.flow import (
    _match_cut_score_from_feats,
    _sig_to_feat,
    clip_repeat_penalty,
    plan_join_transition,
    search,
)
from src.editor.handles import card_from_samples
from src.editor.judge import review, score_aesthetics
from src.editor.looks import base as looks_base
from src.editor.eye import aggregate_crop_rect, detect_crop_rect_from_frames, frame_bar_insets
from src.editor.watch import _infer_local_motifs, _needs_local_refresh


def _letterbox_frame(width=64, height=36, bar=4, fill=(80, 90, 110)):
    raw = bytearray(width * height * 3)
    for y in range(height):
        for x in range(width):
            i = (y * width + x) * 3
            if y < bar or y >= height - bar:
                raw[i:i + 3] = b"\x00\x00\x00"
            else:
                raw[i] = fill[0]
                raw[i + 1] = fill[1]
                raw[i + 2] = fill[2]
    return bytes(raw)


def _sig(cx=0.50, cy=0.48, y=90.0, motifs=(), grid=None, eoh=None, vector=None):
    sig = {
        "dx": 3.0, "dy": 0.0, "mag": 14.0,
        "camera": {"dx": 0.4, "dy": 0.0, "zoom": 0.0, "roll": 0.0},
        "fg": {"cx": cx, "cy": cy, "blob": 0.36},
        "fg_grid": grid if grid is not None else [[20, 8, 8, 20] for _ in range(12)],
        "eoh": eoh if eoh is not None else [0.12, 0.14, 0.13, 0.11, 0.12, 0.13, 0.13, 0.12],
        "y": y, "r": 80.0, "g": 90.0, "b": 110.0, "contrast": 36.0,
        "motifs": list(motifs),
    }
    if vector is not None:
        sig["fg_vector"] = list(vector)
    return sig


def _fresh_track(clip_id, seconds=3.2):
    samples = []
    n = int(round(seconds * 10))
    for i in range(n):
        t = round(i / 10.0, 2)
        look = {
            "r": 70, "g": 95, "b": 130, "y": 85.0, "cx": 0.48, "cy": 0.50,
            "fg_cx": 0.48, "fg_cy": 0.50, "blob": 0.32, "contrast": 40.0,
        }
        samples.append({
            "t": t, "hold": False, "look": look,
            "move": {"dx": 4, "dy": 0, "mag": 22.0, "sad": 4.0},
            "camera": {"dx": 0.0, "dy": 0.0, "mag": 0.0, "zoom": 0.0, "roll": 0.0},
            "subject": {"dx": 4, "dy": 0, "mag": 6.0},
        })
    card = card_from_samples(samples, seconds)
    unit = {
        "id": "u0", "clip": clip_id, "in": 0.1, "out": round(seconds - 0.2, 2),
        "core_in": 0.1, "core_out": round(seconds - 0.2, 2),
        "quality": 0.82, "action_salience": 0.82, "expressive_salience": 0.60,
        "in_place_jitter": False, "coherent_travel": 0.74,
        "action_type": "melee_clash", "can_hflip": True, "can_reverse": True,
        "motifs": [],
        "enter_sig": {
            "t": 0.1, "dx": 4.0, "dy": 0.0, "mag": 22.0,
            "camera": {"dx": 0.0, "dy": 0.0, "zoom": 0.0, "roll": 0.0},
            "fg": {"cx": 0.48, "cy": 0.50, "blob": 0.32},
            "glow": {"br_cx": 0.48, "br_cy": 0.50, "br_area": 0.0, "br_hue": 0},
            "motifs": [],
        },
        "exit_sig": {
            "t": round(seconds - 0.2, 2), "dx": 4.0, "dy": 0.0, "mag": 22.0,
            "camera": {"dx": 0.0, "dy": 0.0, "zoom": 0.0, "roll": 0.0},
            "fg": {"cx": 0.48, "cy": 0.50, "blob": 0.32},
            "glow": {"br_cx": 0.48, "br_cy": 0.50, "br_area": 0.0, "br_hue": 0},
            "motifs": [],
        },
    }
    return {
        "clip": clip_id, "seconds": float(seconds), "samples": samples,
        "path": Path(f"fresh_{clip_id}.mp4"), "card": card, "link_units": [unit],
    }


class MatchCutCalibrationTest(unittest.TestCase):
    def test_generic_local_motifs_never_saturate_match_cut_score(self):
        close_up = [{"look": {"contrast": 44.0, "br_area": 0.0, "eoh": [0.12] * 8}, "camera": {}}]
        motifs = _infer_local_motifs(close_up, ["close_up"], 8.0, 44.0, 120.0, "none")
        self.assertNotIn("portrait_face", motifs)
        slash = _infer_local_motifs(close_up, ["scene"], 22.0, 46.0, 140.0, "none")
        self.assertNotIn("blade_arc", slash)

        left_sig = _sig(motifs=("portrait_face", "blade_arc"), y=88.0)
        right_sig = _sig(
            cx=0.62, cy=0.40, y=118.0, motifs=("portrait_face", "blade_arc"),
            grid=[[4, 30, 28, 6] for _ in range(12)],
            eoh=[0.28, 0.04, 0.05, 0.22, 0.18, 0.06, 0.07, 0.10],
        )
        left = _sig_to_feat(left_sig)
        right = _sig_to_feat(right_sig)
        score = _match_cut_score_from_feats(
            left, right, 0.04, ("portrait_face", "blade_arc"), False,
        )
        self.assertLess(score, 1.0)
        self.assertLessEqual(score, 0.84)

        tr, _off, _ax = plan_join_transition(
            left_sig, right_sig,
            match_score=0.91,
            gap=0.04,
            shared_motifs=("portrait_face", "blade_arc"),
        )
        self.assertNotEqual(tr, "match")

        cached = {
            "source": "local",
            "moments": [
                {"t": 0.0, "end": 2.0, "motifs": ["portrait_face"]},
                {"t": 2.0, "end": 4.0, "motifs": ["blade_arc"]},
                {"t": 4.0, "end": 6.0, "motifs": ["portrait_face"]},
            ],
        }
        self.assertTrue(_needs_local_refresh(cached, 12.0))

        refreshed = {
            "source": "local",
            "moments": [
                {"t": 0.0, "end": 2.0, "motifs": ["energy_beam"], "local_motifs": ["portrait_face"]},
                {"t": 2.0, "end": 4.0, "motifs": [], "local_motifs": ["blade_arc"]},
                {"t": 4.0, "end": 6.0, "motifs": ["mouth_open"], "local_motifs": ["portrait_face", "blade_arc"]},
            ],
        }
        self.assertFalse(_needs_local_refresh(refreshed, 12.0))


class ClipFreshnessTest(unittest.TestCase):
    def test_steep_repeat_penalty_and_unique_pool_coverage(self):
        second = clip_repeat_penalty(1, 24, unused_fraction=0.40, duration=60.0)
        third = clip_repeat_penalty(2, 24, unused_fraction=0.30, duration=60.0)
        self.assertGreaterEqual(second, 65.0)
        self.assertGreaterEqual(third, 140.0)

        tracks = [_fresh_track(i, seconds=3.4) for i in range(1, 21)]
        beats = [(round(i * 0.5, 2), 0.7, 0.6) for i in range(28)]
        kicks = [(round(i * 1.0, 2), 0.9) for i in range(14)]
        brief = {"tone": "hype", "pacing": "kinetic", "prefer_tags": [], "avoid_tags": [], "acts": []}
        sequences = search(
            tracks, beats, duration=12.0, start=0.0, kicks=kicks, brief=brief, width=4,
        )
        self.assertTrue(sequences)
        plan = sequences[0]["plan"]
        counts = {}
        for shot in plan:
            cid = shot["excerpt"]["clip"]
            counts[cid] = counts.get(cid, 0) + 1
        self.assertTrue(counts)
        self.assertLess(max(counts.values()), 3)
        repeats = sum(max(0, n - 1) for n in counts.values())
        self.assertLess(repeats / max(1, len(counts)), 1.0)


class LetterboxStripTest(unittest.TestCase):
    def test_crop_rect_detection_and_ffmpeg_crop_filter(self):
        frames = [_letterbox_frame() for _ in range(12)]
        top, bottom, left, right = frame_bar_insets(frames[0])
        self.assertGreaterEqual(top, 2)
        self.assertGreaterEqual(bottom, 2)
        self.assertEqual(left, 0)
        self.assertEqual(right, 0)
        rect = detect_crop_rect_from_frames(frames)
        self.assertEqual(len(rect), 4)
        self.assertGreater(rect[1], 0.05)
        self.assertLess(rect[3], 0.90)
        self.assertAlmostEqual(rect[0], 0.0, places=3)
        self.assertAlmostEqual(rect[2], 1.0, places=3)

        mixed = [_letterbox_frame() for _ in range(10)] + [_letterbox_frame(bar=0, fill=(40, 40, 40))]
        persisted = aggregate_crop_rect(
            [frame_bar_insets(fr) for fr in mixed], persist=0.85,
        )
        self.assertGreater(persisted[1], 0.05)

        vf = looks_base(rect)
        self.assertIn("crop=iw*", vf)
        self.assertIn("scale=1920:1080", vf)
        self.assertNotIn("crop=iw*", looks_base())

        from src.editor import render as render_mod
        from src.editor.edit import Clip

        calls = []

        def fake_run(args, timeout=600):
            calls.append(list(args))

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            clip = Clip(folder / "bars.mp4", 1920, 1080, 48, 24)
            item = {
                "excerpt": {"clip": 1, "start": 0.0, "dur": 1.0},
                "start": 0.0, "end": 1.0, "effect": "none", "crop_rect": rect,
            }
            with patch.object(render_mod, "run", side_effect=fake_run):
                render_mod.render_shot([clip], item, folder / "shot.mp4")
            vf_arg = calls[0][calls[0].index("-vf") + 1]
            self.assertIn("crop=iw*", vf_arg)
            self.assertIn("scale=1920:1080", vf_arg)


class JudgeEnforcementTest(unittest.TestCase):
    def _monotone_plan(self):
        plan = []
        t = 0.0
        for i in range(8):
            clip = 1 if i < 4 else (i - 2)
            plan.append({
                "start": round(t, 3),
                "end": round(t + 0.85, 3),
                "transition": "cut" if i == 0 else "match",
                "effect": "none",
                "excerpt": {"clip": clip, "start": 0.1, "dur": 0.85},
                "match_cut_score": 0.91,
                "flow": 3.0,
            })
            t += 0.85
        return plan

    def test_aesthetic_gates_set_repair_and_polish(self):
        from src.editor.director import polish_plan

        plan = self._monotone_plan()
        marks = [{"t": round(i * 0.5, 2), "kick": True, "snare": False, "accent": 0.8} for i in range(16)]
        phrases = [{"start": 0.0, "end": 6.8, "mode": "flurry", "is_drop": True}]
        tracks = []
        for i in range(1, 21):
            samples = [{
                "t": round(k * 0.2, 2), "hold": False,
                "look": {"r": 80, "g": 90, "b": 100, "y": 88, "cx": 0.5, "cy": 0.5, "contrast": 30},
                "move": {"dx": 2, "dy": 0, "mag": 12, "sad": 3},
            } for k in range(20)]
            tracks.append({
                "clip": i, "seconds": 8.0, "samples": samples,
                "card": {"technique": "slash"},
            })
        scored = score_aesthetics(
            plan, tracks=tracks, marks=marks, phrases=phrases,
            brief={"pacing": "kinetic"}, treatment={"look": "ember"},
        )
        kinds = {d["kind"] for d in scored["defects"]}
        self.assertTrue(
            scored["subscores"]["rhythm_apex"] < 12
            or scored["metrics"]["transition_variety"] < 0.18
            or "excessive_clip_reuse" in kinds
            or "transition_monotony" in kinds
            or "rhythm_collapse" in kinds
        )
        self.assertTrue(
            {"transition_monotony", "excessive_clip_reuse", "rhythm_collapse"} & kinds
        )

        with tempfile.TemporaryDirectory() as tmp:
            clips = [type("C", (), {"path": Path(tmp) / f"{i}.mp4"})() for i in range(1, 21)]
            verdict = review(
                None, Path(tmp) / "missing.mp4", plan, clips, tracks, 6.8, tmp,
                brief={"pacing": "kinetic"}, marks=marks, phrases=phrases,
                treatment={"look": "ember"},
            )
            self.assertTrue(verdict["repair"])

        polished, before, after = polish_plan(
            plan, tracks, marks, phrases, brief={"pacing": "kinetic"},
            treatment={"look": "ember"}, max_iters=2,
        )
        self.assertTrue(before["defects"])
        changed = any(
            str(a.get("transition")) != str(b.get("transition"))
            or (a.get("excerpt") or {}).get("clip") != (b.get("excerpt") or {}).get("clip")
            or abs(float(a.get("start") or 0) - float(b.get("start") or 0)) > 0.001
            for a, b in zip(plan, polished)
        )
        self.assertTrue(changed)
        critical = {"transition_monotony", "excessive_clip_reuse", "rhythm_collapse"}
        before_crit = [d for d in before["defects"] if d.get("kind") in critical]
        after_crit = [d for d in after["defects"] if d.get("kind") in critical]
        self.assertTrue(before_crit)
        self.assertTrue(
            after["total"] > before["total"]
            and (
                len(after_crit) < len(before_crit)
                or not ({d.get("kind") for d in after_crit} & critical)
            ),
            f"polish did not clear/reduce critical defects: before={before} after={after}",
        )
        self.assertLess(len(after_crit), len(before_crit) or 1)
