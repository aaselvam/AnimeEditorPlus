"""Golden regression harness validating P0-P4 invariants for AnimeEditorPlus.

Pure-stdlib runnable via:
  python -B -S -m unittest tests/test_regression_harness.py -q
And also compatible with `.venv\\Scripts\\python.exe`.
"""
from __future__ import annotations

import inspect
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from src.editor import features, flow_v2, fonts, kinetic_text, limits, luts, motion_compositor, paths, sfx
from src.editor.edit import Clip, Shot
from src.resolve.fcpxml import export_fcpxml
from src.resolve.presets import STUDIO_ONLY_NODES, write as write_presets
from src.resolve.resolve_bridge import write_resolve_manifest

ROOT = Path(__file__).resolve().parents[1]
LUA_PATH = ROOT / "resolve_presets" / "Scripts" / "Utility" / "AEP_Assemble_Edit.lua"
LUTS_DIR = ROOT / "resolve_presets" / "luts"


def _strip_lua(text: str) -> str:
    out = []
    i, n = 0, len(text)
    while i < n:
        if text.startswith("--[[", i):
            end = text.find("]]", i + 4)
            i = n if end < 0 else end + 2
            continue
        if text.startswith("--", i):
            end = text.find("\n", i)
            i = n if end < 0 else end
            continue
        ch = text[i]
        if ch in ("'", '"'):
            q = ch
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == q:
                    i += 1
                    break
                i += 1
            out.append('""')
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _lua_block_balance(text: str) -> bool:
    tokens = re.findall(r"\b(function|if|for|while|do|repeat|end|until|elseif)\b", _strip_lua(text))
    depth = 0
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("function", "if", "repeat"):
            depth += 1
        elif tok in ("for", "while"):
            depth += 1
            if i + 1 < len(tokens) and tokens[i + 1] == "do":
                i += 1
        elif tok == "do":
            depth += 1
        elif tok in ("end", "until"):
            depth -= 1
            if depth < 0:
                return False
        i += 1
    return depth == 0


def _braces_balanced(text: str) -> bool:
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


class GoldenRegressionHarnessTests(unittest.TestCase):
    # --- P0 invariants ---
    def test_p0_auto_reset_broker_defaults_and_commit_monitor(self):
        defaults = features.normalize_features(None)
        self.assertTrue(defaults["auto_reset_runtime_broker"])
        self.assertTrue(defaults["sfx_variety"])
        self.assertTrue(defaults["resolve_baked_export"])
        sig = inspect.signature(limits.reset_bloated_runtime_broker)
        self.assertEqual(float(sig.parameters["threshold_mb"].default), 4096.0)
        mon = limits.CommitMonitor(interval_s=0.2)
        mon.sample_once()
        summary = mon.summary()
        self.assertGreaterEqual(summary["samples"], 1)
        # Blocking #2: absent RuntimeBroker.exe returns None (not 0.0)
        from unittest import mock
        with mock.patch.object(limits, "top_commit_processes", return_value=[]):
            mb, pids = limits.runtime_broker_commit_mb()
            self.assertIsNone(mb)
            self.assertEqual(pids, [])
            rst = limits.reset_bloated_runtime_broker(4096.0)
            self.assertFalse(rst["reset"])
            self.assertIsNone(rst["before_mb"])

    def test_p0_gpu_worker_preserves_cuda_visibility(self):
        venv_py = ROOT / ".venv" / "Scripts" / "python.exe"
        if not venv_py.is_file():
            self.skipTest(".venv not available")
        code = (
            "import torch; from src.editor import limits; "
            "limits.arm(claim_instance=False, gpu_worker=True); "
            "assert torch.cuda.is_available(), 'CUDA hidden after gpu_worker arm()'"
        )
        done = subprocess.run([str(venv_py), "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)

    # --- P1 invariants ---
    def test_p1_subclips_index_integrity_if_present(self):
        idx_path = paths.LIBRARY / "subclips_index.json"
        if not idx_path.is_file():
            self.skipTest("subclips_index.json not present")
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        subs = data.get("subclips") or []
        self.assertGreater(len(subs), 10)
        sample = subs[0]
        for key in ("subclip_id", "parent_name", "in_t", "out_t"):
            self.assertIn(key, sample)

    # --- P2 invariants ---
    def test_p2_flow_weights_and_all_luts_valid(self):
        w = flow_v2.FLOW_V22_WEIGHTS
        self.assertTrue(w)
        # Ensure all 9 33x33x33 LUTs exist and satisfy shadow floor
        cubes = sorted(LUTS_DIR.glob("*.cube"))
        self.assertEqual(len(cubes), 9, [c.name for c in cubes])
        for cube in cubes:
            info = luts.validate_cube_lut(cube)
            self.assertTrue(info["ok"], f"{cube.name}: {info}")
            self.assertEqual(info["size"], 33)
            min_floor = 0.010 if cube.name == "ink.cube" else 0.015
            self.assertGreaterEqual(min(info["black_out"]), min_floor, cube.name)
        # Verify motion compositor overscan / polar blur markers exist
        src_mc = Path(motion_compositor.__file__).read_text(encoding="utf-8")
        self.assertIn("BORDER_REFLECT_101", src_mc)
        self.assertIn("warpPolar", src_mc)

    # --- P3 invariants ---
    def test_p3_lyric_density_and_hero_breathing(self):
        self.assertTrue(features.DEFAULT_FEATURES["hero_breathing_shots"])
        clauses = [
            {"id": f"c{i}", "start": i * 3.2, "end": i * 3.2 + 2.0, "mode": "lyric_flow",
             "energy": 0.4 + 0.05 * i, "anchor_index": 0, "is_drop": False,
             "words": [{"word": f"word{i}", "start": i * 3.2, "end": i * 3.2 + 0.8}]}
            for i in range(9)
        ]
        sg = {"has_lyrics": True, "clauses": clauses, "instrumental_gaps": []}
        drop_sel = kinetic_text.select_clauses_for_density(
            sg, lyric_density="drop_only", drops=[6.4, 19.2], climax={"start": 18.0, "end": 23.0},
        )
        self.assertGreaterEqual(len(drop_sel), 1)
        self.assertLessEqual(len(drop_sel), 4)
        self.assertLess(len(drop_sel), len(clauses))

        always_sel = kinetic_text.select_clauses_for_density(sg, lyric_density="always")
        self.assertEqual(len(always_sel), len(clauses))

        every_sel = kinetic_text.select_clauses_for_density(sg, lyric_density="every_line")
        self.assertEqual(len(every_sel), len(clauses))

        # occasionally selects breathing gaps (>= 1.2s) or melodic holds, skipping tight routine verses
        occ_clauses = [
            {"id": "t0", "start": 0.0, "end": 1.0, "mode": "lyric_flow", "energy": 0.4, "anchor_index": -1, "is_drop": False, "words": [{"word": "a", "start": 0.0, "end": 0.5}]},
            {"id": "t1", "start": 1.2, "end": 2.2, "mode": "lyric_flow", "energy": 0.4, "anchor_index": -1, "is_drop": False, "words": [{"word": "b", "start": 1.2, "end": 1.7}]},
            {"id": "t2", "start": 2.4, "end": 3.4, "mode": "lyric_flow", "energy": 0.4, "anchor_index": -1, "is_drop": False, "words": [{"word": "c", "start": 2.4, "end": 2.9}]},
            {"id": "b1", "start": 5.2, "end": 7.4, "mode": "lyric_hold", "energy": 0.7, "anchor_index": 0, "is_drop": False, "words": [{"word": "hold", "start": 5.2, "end": 6.2}]},
            {"id": "t3", "start": 7.7, "end": 8.6, "mode": "lyric_flow", "energy": 0.3, "anchor_index": -1, "is_drop": False, "words": [{"word": "d", "start": 7.7, "end": 8.2}]},
            {"id": "t4", "start": 8.8, "end": 9.8, "mode": "lyric_flow", "energy": 0.3, "anchor_index": -1, "is_drop": False, "words": [{"word": "e", "start": 8.8, "end": 9.3}]},
        ]
        occ_sel = kinetic_text.select_clauses_for_density({"has_lyrics": True, "clauses": occ_clauses, "instrumental_gaps": []}, lyric_density="occasionally")
        occ_ids = [c["id"] for c in occ_sel]
        self.assertIn("b1", occ_ids)
        self.assertNotIn("t1", occ_ids)
        self.assertNotIn("t3", occ_ids)
        self.assertNotIn("t4", occ_ids)

    # --- P4: SFX variety, pitch variation, semantic action synths ---
    def test_p4_semantic_action_synths_and_anti_spam_pitch_shift(self):
        for kind, fn in (
            ("sword_clang", sfx.synth_sword_clang),
            ("fist_impact", sfx.synth_fist_impact),
            ("fire_whoosh", sfx.synth_fire_whoosh),
            ("energy_charge", sfx.synth_energy_charge),
        ):
            l, r = fn(seed=9)
            self.assertEqual(len(l), len(r), kind)
            self.assertGreater(len(l), 4000, kind)
            peak = max(max(abs(x) for x in l), max(abs(x) for x in r))
            self.assertGreater(peak, 0.10, kind)
            self.assertLessEqual(peak, 0.99, kind)

        # Pitch shift changes length deterministically
        l0, r0 = sfx.load_or_synth("whoosh_left", duration=0.30, seed=1, pitch_ratio=1.0)
        l1, r1 = sfx.load_or_synth("whoosh_left", duration=0.30, seed=1, pitch_ratio=1.08)
        self.assertNotEqual(len(l0), len(l1))

        # 10 consecutive whip cuts must NOT produce > 2 consecutive whooshes
        whip_plan = [
            {"start": i * 1.0, "end": (i + 1) * 1.0, "transition": "whip_left" if i % 2 else "whip_right"}
            for i in range(10)
        ]
        ev = sfx.plan_sfx_events(whip_plan, 10.0, sfx_mode="auto", sfx_variety=True)
        whooshes = [e for e in ev["transitions"] if e["kind"] in sfx.WHOOSH_KINDS]
        self.assertLessEqual(len(whooshes), 5)
        ratios = {round(e["pitch_ratio"], 3) for e in whooshes}
        self.assertGreaterEqual(len(ratios), 2)

        # Semantic SFX routing
        sem_plan = [
            {"start": 0.0, "end": 1.0, "transition": "cut"},
            {"start": 1.0, "end": 2.0, "transition": "whip_left", "semantic_sfx": "sword_clang"},
            {"start": 2.0, "end": 3.0, "transition": "whip_right", "semantic_sfx": "fire_whoosh"},
        ]
        sev = sfx.plan_sfx_events(sem_plan, 3.5, sfx_mode="auto", sfx_variety=True)
        self.assertTrue(any(e["kind"] == "sword_clang" for e in sev["impacts"]))
        self.assertTrue(any(e["kind"] == "fire_whoosh" for e in sev["transitions"]))

    # --- P4: Flow V2 whip-streak cap ---
    def test_p4_flow_v2_caps_consecutive_whips(self):
        idx_path = paths.LIBRARY / "subclips_index.json"
        if not idx_path.is_file():
            self.skipTest("subclips_index.json not present")
        idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        by_parent = {}
        for s in idx_data.get("subclips") or ():
            if s.get("is_flow_pool") and not s.get("is_dup") and s.get("parent_path"):
                pp = Path(s["parent_path"])
                if pp.is_file() and str(pp) not in by_parent:
                    by_parent[str(pp)] = Clip(pp, int(s.get("width") or 1920), int(s.get("height") or 1080), 720, float(s.get("fps") or 24.0))
        if len(by_parent) < 6:
            self.skipTest("Not enough live footage files for Flow V2 whip-cap check")
        clips = list(by_parent.values())
        beats = [(i * 0.5, 0.8, 0.7) for i in range(40)]
        plan, _meta = flow_v2.build_flow_v2_plan(clips, beats, duration=14.0, start=0.0, subclips_index_path=idx_path)
        streak = 0
        for item in plan:
            tr = str(item.get("transition") or "")
            if tr.startswith(("whip_", "slide_", "swoosh_")):
                streak += 1
                self.assertLessEqual(streak, 2, f"whip streak > 2: {[p.get('transition') for p in plan]}")
            else:
                streak = 0

    # --- P4: DaVinci Resolve 18.6 Free FCPXML + Manifest + Title + Lua + Installer ---
    def test_p4_resolve_fcpxml_manifest_lua_title_and_installer(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            td = Path(tmp)
            shot0 = td / "shot_000.mp4"
            shot1 = td / "shot_001.mp4"
            music = td / "song.wav"
            sfx_t = td / "sfx_transitions.wav"
            sfx_i = td / "sfx_impacts.wav"
            cube = td / "cinema_halation.cube"
            for p in (shot0, shot1, music, sfx_t, sfx_i, cube):
                p.write_bytes(b"stub")

            baked = [
                {"index": 0, "path": str(shot0), "frames": 24, "transition": "cut", "effect": "none"},
                {"index": 1, "path": str(shot1), "frames": 36, "transition": "glow_match", "effect": "punch_in", "semantic_sfx": "sword_clang"},
            ]
            fcpxml_p = export_fcpxml(
                td / "AnimeEditorPlus.fcpxml", baked, music, "P4 Harness",
                look="cinema_halation", drops=[1.0], risers=[0.5],
                phrases=[{"start": 0.0, "role": "intro"}],
                sfx_transitions=sfx_t, sfx_impacts=sfx_i,
                titles=[{"text": "burn bright", "start": 1.0, "start_frame": 24, "duration_frames": 24}],
            )
            root = ET.parse(fcpxml_p).getroot()
            self.assertEqual(root.attrib.get("version"), "1.10")
            fmt = root.find("./resources/format")
            self.assertIsNotNone(fmt)
            self.assertEqual(fmt.attrib.get("colorSpace"), "1-1-1 (Rec. 709)")
            spine_clips = root.findall("./library/event/project/sequence/spine/asset-clip")
            self.assertEqual(len(spine_clips), 2)
            self.assertEqual(spine_clips[0].attrib["duration"], "2400/2400s")
            self.assertEqual(spine_clips[1].attrib["duration"], "3600/2400s")
            lanes = {c.attrib.get("lane") for c in spine_clips[0].findall("asset-clip")}
            self.assertEqual(lanes, {"-1", "-2", "-3"})
            self.assertTrue(spine_clips[0].findall("marker"))

            shots = [
                Shot(Clip(shot0, 1920, 1080, 24, 24), 0, 24, 0, 24),
                Shot(Clip(shot1, 1920, 1080, 36, 24), 24, 60, 0, 36, transition="glow_match"),
            ]
            mp = write_resolve_manifest(
                td, shots, music, "P4 Harness",
                look="cinema_halation", fcpxml_path=fcpxml_p,
                baked_shots=baked, lut_path=cube,
                titles=[{"text": "burn bright", "start_frame": 24, "template": "AEP Dracula Blended Text"}],
            )
            payload = json.loads(mp.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema"], 2)
            self.assertEqual(payload["timeline"]["primary"], "fcpxml")
            self.assertTrue(payload["timeline"]["fcpxml"].endswith("AnimeEditorPlus.fcpxml"))
            self.assertEqual(payload["color_space"]["fcpxml_tag"], "1-1-1 (Rec. 709)")
            self.assertEqual(payload["lut"]["resolve_name"], "AnimeEditorPlus/cinema_halation.cube")
            self.assertEqual(len(payload["baked_shots"]), 2)
            self.assertEqual(len(payload["titles"]), 1)
            # Blocking #1: pre-look, text-free baked shots guard against double grade / double text
            if payload.get("lut", {}).get("resolve_name"):
                for bs in payload["baked_shots"]:
                    self.assertFalse(bs.get("graded"), bs)
            if payload.get("titles"):
                for bs in payload["baked_shots"]:
                    self.assertFalse(bs.get("text_burned"), bs)

            # Verify sfx/user/ drop folder filename matching
            u_dir = td / "sfx" / "user"
            u_dir.mkdir(parents=True)
            (u_dir / "hero_katana_clang.wav").write_bytes(b"RIFF")
            cands = sfx._pack_candidates(td / "sfx", "sword_clang")
            self.assertTrue(any(p.name == "hero_katana_clang.wav" for p in cands))

            # Verify Dracula Blended Text title macro
            written = write_presets(td / "presets")
            by_name = {p.name: p.read_text(encoding="utf-8") for p in written}
            self.assertIn("AEP Dracula Blended Text.setting", by_name)
            drac = by_name["AEP Dracula Blended Text.setting"]
            self.assertTrue(_braces_balanced(drac))
            self.assertIn("SoftLight", drac)
            self.assertIn("TextPlus", drac)
            for banned in STUDIO_ONLY_NODES:
                self.assertNotIn(banned, drac)

        lua = LUA_PATH.read_text(encoding="utf-8")
        self.assertTrue(_lua_block_balance(lua))
        for required in ("ImportTimelineFromFile", "SetLUT", "SetCurrentTimecode", "InsertFusionTitleIntoTimeline", "ImportFusionComp", "Rec.709"):
            self.assertIn(required, lua)

        proc = subprocess.run(
            [sys.executable, "-B", "-S", "install_resolve_presets.py", "--dry-run"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("AEP Dracula Blended Text.setting", proc.stdout)

    # --- Sample-Edit Upgrades: Fonts, Figure Alignment, Crop Slices & Resolve Lua ---
    def test_sample_edit_fonts_figure_alignment_and_crop_slices(self):
        # 1. Vibe-based font picker returns valid dicts across looks
        for look in ("auto", "cyberpunk_neon", "dream_romance", "dark_trance", "cinema_halation", "ink"):
            picked = fonts.pick_font_for_vibe("auto", look=look)
            self.assertIn("id", picked)
            self.assertIn("family", picked)
            self.assertIn("path", picked)
            self.assertTrue(picked["family"])

        avail = fonts.list_available_fonts()
        self.assertTrue(avail)
        if any("moonscape" in f["id"] or "moonscape" in f["family"].lower() for f in avail):
            ms = fonts.pick_font_for_vibe("Moonscape Demo")
            self.assertEqual(ms["family"], "Moonscape Demo")
            self.assertTrue(ms["path"].lower().endswith(".otf") or ms["path"].lower().endswith(".ttf"))

        # 2. Central-figure alignment: aligned centers beat cross-screen jumps
        aligned_a = {"exit_figure": {"cx": 0.50, "cy": 0.48, "area": 0.25, "grid_4x4": [0.0]*5 + [0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0] + [0.0]*4}}
        aligned_b = {"entry_figure": {"cx": 0.52, "cy": 0.50, "area": 0.26, "grid_4x4": [0.0]*5 + [0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0] + [0.0]*4}}
        jump_a = {"exit_figure": {"cx": 0.12, "cy": 0.15, "area": 0.08, "grid_4x4": [1.0, 0.0, 0.0, 0.0] + [0.0]*12}}
        jump_b = {"entry_figure": {"cx": 0.90, "cy": 0.85, "area": 0.55, "grid_4x4": [0.0]*15 + [1.0]}}
        s_aligned = flow_v2.central_figure_alignment_score(aligned_a, aligned_b)
        s_jump = flow_v2.central_figure_alignment_score(jump_a, jump_b)
        self.assertGreaterEqual(s_aligned["figure_score"], 0.70)
        self.assertTrue(s_aligned["aligned"])
        self.assertLess(s_jump["figure_score"], 0.45)
        self.assertFalse(s_jump["aligned"])

        # 3. Word-synced crop slices have monotonically decreasing crop_right_pct
        clause = {
            "id": "c_crop", "start": 1.0, "end": 2.5,
            "words": [
                {"word": "tell", "start": 1.0, "end": 1.3},
                {"word": "me", "start": 1.3, "end": 1.5},
                {"word": "brother", "start": 1.5, "end": 2.1},
            ],
        }
        slices = kinetic_text.compute_word_crop_slices(clause, fps=24)
        self.assertEqual(len(slices), 3)
        pcts = [s["crop_right_pct"] for s in slices]
        self.assertEqual(pcts, sorted(pcts, reverse=True))
        self.assertGreater(pcts[0], pcts[-1])
        self.assertEqual(pcts[-1], 0.0)

        # 4. Lua assembler sets Font & CompositeMode and stays block-balanced
        lua = LUA_PATH.read_text(encoding="utf-8")
        self.assertTrue(_lua_block_balance(lua))
        self.assertIn('SetInput("Font"', lua)
        self.assertIn("CompositeMode", lua)


if __name__ == "__main__":
    unittest.main()
