"""Unit tests for FoleyGraph engine, SFX bank guardrails, stem rendering,
dynamic sidechain mix bus, and FCPXML A4 voiceline lane.

Pure Python stdlib (runnable with ``python -B -S -m unittest tests/test_foley_graph.py -v``).
"""
from __future__ import annotations

import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from xml.etree import ElementTree as ET

from src.editor import foley_graph, media, sfx
from src.resolve.fcpxml import export_fcpxml

ROOT = Path(__file__).resolve().parents[1]
BANK_INDEX = foley_graph.DEFAULT_BANK_INDEX


def _write_tone_wav(path: Path, seconds: float = 0.5, freq: float = 440.0,
                    amp: float = 0.4, rate: int = 48000, peak_at_s: float | None = None) -> Path:
    n = max(1, int(round(seconds * rate)))
    frames = bytearray()
    for i in range(n):
        t = i / float(rate)
        env = 1.0
        if peak_at_s is not None:
            env = 1.0 if abs(t - peak_at_s) < 0.015 else 0.05
        val = max(-0.99, min(0.99, amp * env * math.sin(2.0 * math.pi * freq * t)))
        s = int(round(val * 32767.0))
        frames.extend(struct.pack("<hh", s, s))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))
    return path


def _wav_info(path: Path) -> dict:
    with wave.open(str(path), "rb") as w:
        return {
            "channels": w.getnchannels(),
            "rate": w.getframerate(),
            "width": w.getsampwidth(),
            "frames": w.getnframes(),
            "duration": w.getnframes() / float(w.getframerate() or 1),
        }


def _make_fake_bank(wav_dir: Path) -> dict:
    cats = [
        "sub_drop", "air_whoosh_bright", "weapon_whip_dark", "cloth_rustle",
        "reverse_whoosh", "blade_draw", "blade_clang", "metal_tail",
        "body_hit", "riser", "faller", "glitch", "shimmer_spark",
    ]
    items = []
    categories = {}
    for c_idx, cat in enumerate(cats):
        entries = []
        n_items = 7 if cat in ("blade_clang", "body_hit", "air_whoosh_bright", "sub_drop") else 2
        for j in range(n_items):
            p = wav_dir / f"{cat}_{j}.wav"
            freq = 65.0 if cat == "sub_drop" else (300.0 + c_idx * 90.0 + j * 40.0)
            peak_ms = 25.0 + j * 15.0
            _write_tone_wav(p, seconds=0.35, freq=freq, amp=0.45, peak_at_s=peak_ms / 1000.0)
            e = {
                "path": str(p),
                "source": "cc0_wyzowl" if j % 2 == 0 else "weapons",
                "name": f"{cat}_{j}",
                "sample_rate": 48000,
                "channels": 2,
                "dur_ms": 350.0,
                "rms_db": -16.0,
                "peak_db": -7.0,
                "transient_peak_ms": peak_ms,
                "sub_20_120": 0.92 if cat == "sub_drop" else 0.02,
                "low_120_500": 0.05 if cat == "sub_drop" else 0.25,
                "mid_500_2500": 0.02 if cat == "sub_drop" else 0.45,
                "high_2500_12000": 0.01 if cat == "sub_drop" else 0.28,
                "spectral_centroid_hz": 75.0 if cat == "sub_drop" else 2200.0,
                "categories": [cat],
            }
            items.append(e)
            entries.append(e)
        categories[cat] = entries
    return {
        "version": 1,
        "index_path": str(wav_dir / "index.json"),
        "bank_dir": str(wav_dir),
        "available": True,
        "count": len(items),
        "items": items,
        "categories": categories,
        "category_counts": {k: len(v) for k, v in categories.items()},
    }


def _pack_frame(fg_speed: float = 0.2, impact_u8: int = 20) -> bytes:
    floats = [0.0] * 12
    floats[6] = float(fg_speed)
    b1 = (0, 0, 0, 0)
    b2 = (0, int(impact_u8), 0, 0)
    return foley_graph.FRAME_STRUCT.pack(*floats, *b1, *b2, 0)


class FoleyGraphTest(unittest.TestCase):
    def test_real_bank_guardrails(self):
        if not BANK_INDEX.is_file():
            self.skipTest("Real SFX bank index.json not present")
        bank = foley_graph.load_sfx_bank(BANK_INDEX)
        self.assertTrue(bank["available"])
        self.assertGreaterEqual(bank["count"], 490)
        sub_drops = bank["categories"].get("sub_drop") or []
        self.assertTrue(sub_drops)
        for it in sub_drops:
            self.assertNotIn("thompson", it["name"].lower())
            self.assertGreaterEqual(it["sub_20_120"], 0.45, it["name"])

        body_hits = bank["categories"].get("body_hit") or []
        self.assertTrue(body_hits)
        for it in body_hits:
            nl = it["name"].lower()
            self.assertNotIn("dry fire", nl, it["name"])
            self.assertNotIn("thompson", nl, it["name"])
            self.assertNotIn("pistol", nl, it["name"])
            self.assertNotIn("rifle", nl, it["name"])
            self.assertNotIn("gunshot", nl, it["name"])

        gun_shots = bank["categories"].get("gun_shot") or []
        for it in gun_shots:
            nl = it["name"].lower()
            self.assertNotIn("dry fire", nl, it["name"])
            self.assertNotIn("arrow", nl, it["name"])
            self.assertNotIn("crossbow", nl, it["name"])

        # Missing bank fails gracefully
        missing = foley_graph.load_sfx_bank(ROOT / "_does_not_exist_index.json")
        self.assertFalse(missing["available"])
        self.assertEqual(missing["count"], 0)

    def test_round_robin_no_repeat_within_5_and_pitch_jitter(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            bank = _make_fake_bank(Path(tmp))
            picker = foley_graph.BankPicker(bank, no_repeat=5)
            picks = []
            pitches = []
            for _ in range(14):
                entry, pitch = picker.pick("blade_clang", pitch_jitter=True)
                picks.append(entry["name"])
                pitches.append(pitch)
            for i in range(len(picks)):
                window = picks[max(0, i - 5):i]
                self.assertNotIn(picks[i], window, f"Repeat at index {i}: {picks}")
            # Pitch jitter stays within ±5% and varies
            self.assertTrue(all(0.94 <= p <= 1.06 for p in pitches))
            self.assertGreaterEqual(len(set(pitches)), 4)

    def test_peak_onset_alignment_math(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            bank = _make_fake_bank(Path(tmp))
            plan = [
                {"start": 0.0, "end": 1.0, "transition": "cut"},
                {"start": 1.0, "end": 2.0, "transition": "whip_left", "semantic_sfx": "sword_clang"},
            ]
            fg = foley_graph.build_foley_graph(plan, beats=[1.0], mode="auto", bank=bank)
            self.assertTrue(fg["layers"])
            for layer in fg["layers"]:
                expected = round(
                    layer["anchor_t"] + (layer["offset_ms"] - layer["transient_peak_ms"]) / 1000.0,
                    6,
                )
                self.assertAlmostEqual(layer["timeline_t"], expected, places=5)
            roles = {l["role"] for l in fg["layers"]}
            self.assertIn("air_whip", roles)
            self.assertIn("blade_draw", roles)
            self.assertIn("blade_clang", roles)
            self.assertIn("sub_weight", roles)
            self.assertIn("ring_tail", roles)

    def test_barrage_sub_suppression_pan_and_pitch_ramp(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            bank = _make_fake_bank(Path(tmp))
            # 4 rapid punch hits (gap = 0.20s < 0.28s)
            plan = [
                {"start": 0.0, "end": 1.0, "transition": "cut"},
                {"start": 1.00, "end": 1.20, "transition": "cut", "semantic_sfx": "fist_impact"},
                {"start": 1.20, "end": 1.40, "transition": "cut", "semantic_sfx": "fist_impact"},
                {"start": 1.40, "end": 1.60, "transition": "cut", "semantic_sfx": "fist_impact"},
                {"start": 1.60, "end": 2.40, "transition": "cut", "semantic_sfx": "fist_impact"},
            ]
            fg = foley_graph.build_foley_graph(plan, mode="auto", bank=bank)
            self.assertEqual(fg["stats"]["barrage_count"], 1)
            punch_evs = [ev for ev in fg["events"] if ev["kind"] == "punch_impact"]
            self.assertEqual(len(punch_evs), 4)
            # Alternating L/R pan ±0.25 and +2.5% pitch ramp
            self.assertEqual([e["pan"] for e in punch_evs], [-0.25, 0.25, -0.25, 0.25])
            self.assertEqual([round(e["pitch_ratio"], 4) for e in punch_evs], [1.0, 1.025, 1.05, 1.075])

            sub_by_ev = {l["event_idx"] for l in fg["layers"] if l["category"] == "sub_drop"}
            self.assertIn(0, sub_by_ev)       # Hit 1 carries sub
            self.assertNotIn(1, sub_by_ev)    # Hit 2 suppressed
            self.assertNotIn(2, sub_by_ev)    # Hit 3 suppressed
            self.assertIn(3, sub_by_ev)       # Finisher carries sub

            body_layers = [l for l in fg["layers"] if l["category"] == "body_hit"]
            self.assertEqual(len(body_layers), 4)
            for bl in body_layers:
                self.assertEqual(bl["max_dur_ms"], 140.0)

    def test_intra_shot_event_detection(self):
        # Packed binary frames at 8 fps (1.5s = 12 frames)
        rows = [
            (0.2, 20), (0.3, 25), (0.2, 20),
            (1.6, 210),  # Peak 1 @ 0.375s
            (0.3, 30), (0.2, 20),
            (1.8, 225),  # Peak 2 @ 0.750s
            (0.3, 25), (0.2, 20), (0.3, 20), (0.2, 15), (0.2, 15),
        ]
        blob = b"".join(_pack_frame(fg, imp) for fg, imp in rows)
        hero_shot = {"role": "HERO_RIDEOUT", "start": 2.0, "end": 3.5, "duration": 1.5}
        peaks = foley_graph.detect_intra_shot_events(hero_shot, frames=blob)
        self.assertEqual(len(peaks), 2)
        self.assertAlmostEqual(peaks[0]["t"], 2.375, delta=0.01)
        self.assertAlmostEqual(peaks[1]["t"], 2.750, delta=0.01)
        self.assertGreaterEqual(peaks[1]["t"] - peaks[0]["t"], 0.12)

        # Tuple frames also supported on DROP_FLURRY
        tuples = [
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, fg, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, imp, 0, 0, 0)
            for fg, imp in rows
        ]
        flurry_shot = {"role": "DROP_FLURRY", "start": 0.0, "end": 1.5, "duration": 1.5}
        self.assertEqual(len(foley_graph.detect_intra_shot_events(flurry_shot, frames=tuples)), 2)

        # Non-action role ignored
        quiet_shot = {"role": "ESTABLISHING", "start": 0.0, "end": 1.5, "duration": 1.5}
        self.assertEqual(foley_graph.detect_intra_shot_events(quiet_shot, frames=blob), [])

    def test_hit_stop_breath_gate_density_cap_and_off_mode(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            bank = _make_fake_bank(Path(tmp))
            # 16 whip cuts in 4s -> density cap keeps non-barrage <= 2.2 ev/sec
            dense_plan = [{"start": i * 0.25, "end": (i + 1) * 0.25, "transition": "whip_left"} for i in range(16)]
            fg_dense = foley_graph.build_foley_graph(dense_plan, mode="auto", bank=bank)
            self.assertLessEqual(fg_dense["stats"]["non_barrage_events_per_sec"], 2.2 + 0.01)

            # hit_stop + breath_gate + voiceline
            plan = [
                {"start": 0.0, "end": 1.5, "transition": "cut"},
                {"start": 1.5, "end": 3.0, "transition": "impact_frame_bw"},
            ]
            risers = [{"start": 0.2, "drop": 1.5, "breath_start": 1.38, "breath_end": 1.44, "strength": 0.9}]
            vl_wav = _write_tone_wav(Path(tmp) / "voice.wav", seconds=0.3, freq=520.0, amp=0.5)
            fg = foley_graph.build_foley_graph(
                plan, risers=risers, mode="auto", bank=bank,
                voicelines=[{"t": 1.38, "path": str(vl_wav), "label": "bankai"}],
            )
            self.assertTrue(fg["music_dips"])
            for t0, t1, db in fg["music_dips"]:
                self.assertEqual(db, -4.0)
                dur_ms = (t1 - t0) * 1000.0
                self.assertGreaterEqual(dur_ms, 60.0)
                self.assertLessEqual(dur_ms, 145.0)
            riser_layers = [l for l in fg["layers"] if l["role"] == "riser_hardcut"]
            self.assertTrue(riser_layers)
            self.assertAlmostEqual(riser_layers[0]["cutoff_at"], 1.38 - 0.012, delta=0.002)
            self.assertEqual(len(fg["voicelines"]), 1)

            off = foley_graph.build_foley_graph(plan, risers=risers, mode="off", bank=bank)
            self.assertEqual(off["events"], [])
            self.assertEqual(off["layers"], [])
            self.assertEqual(off["music_dips"], [])

    def test_stem_render_sidechain_mix_and_fcpxml_a4(self):
        if not media.ffmpeg():
            self.skipTest("FFmpeg not available")
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            td = Path(tmp)
            bank = _make_fake_bank(td)
            music = _write_tone_wav(td / "music.wav", seconds=2.0, freq=160.0, amp=0.80)
            vl_wav = _write_tone_wav(td / "vl.wav", seconds=0.4, freq=620.0, amp=0.55)
            plan = [
                {"start": 0.0, "end": 0.8, "transition": "cut"},
                {"start": 0.8, "end": 1.5, "transition": "whip_left", "semantic_sfx": "sword_clang"},
                {"start": 1.5, "end": 2.0, "transition": "impact_frame_bw"},
            ]
            stems = sfx.build_sfx_stems(
                plan, 2.0, td / "stems", beats=[0.8, 1.5],
                drops=[(1.5, 0.95)],
                risers=[{"start": 0.2, "drop": 1.5, "breath_start": 1.38, "breath_end": 1.44, "strength": 0.9}],
                sfx_mode="auto",
                voicelines=[{"t": 1.38, "path": str(vl_wav), "label": "line1"}],
                bank=bank,
            )
            self.assertEqual(stems["source"], "foley_graph")
            for key in ("transitions", "impacts", "voicelines"):
                p = stems[key]
                self.assertIsNotNone(p)
                self.assertTrue(Path(p).is_file())
                info = _wav_info(Path(p))
                self.assertEqual(info["rate"], 48000)
                self.assertEqual(info["channels"], 2)
                self.assertAlmostEqual(info["duration"], 2.0, delta=0.02)

            # Verify filtergraph construction (3-input and 4-input)
            g3 = sfx.build_master_mix_filter(
                eq_windows=stems["eq_windows"], sfx_mode="auto",
                has_voicelines=False, music_dips=stems["music_dips"],
            )
            self.assertIn("lowpass=f=450:poles=2", g3)
            self.assertIn("highpass=f=180", g3)
            self.assertIn("lowpass=f=6800", g3)
            self.assertIn("sidechaincompress=", g3)
            self.assertIn("ratio=1.5", g3)
            self.assertIn("amix=inputs=3", g3)
            self.assertIn("aresample=192000,alimiter=limit=0.81", g3)

            g4 = sfx.build_master_mix_filter(
                eq_windows=stems["eq_windows"], sfx_mode="auto",
                has_voicelines=True, music_dips=stems["music_dips"],
            )
            self.assertIn("amix=inputs=4", g4)

            # Smoke-render master mix with A1+A2+A3+A4 (kept in separate test below
            # so stem rendering and FCPXML A4 assertions run even if run.py holds lock).

            # Procedural fallback when bank unavailable
            proc_stems = sfx.build_sfx_stems(
                plan, 2.0, td / "proc", sfx_mode="auto",
                bank={"available": False, "items": [], "categories": {}},
                sfx_dir=td / "no_pack",
            )
            self.assertEqual(proc_stems["source"], "procedural")
            self.assertIsNone(proc_stems["voicelines"])

            # FCPXML exports optional A4 lane cleanly
            shot0 = td / "shot_000.mp4"
            shot0.write_bytes(b"stub")
            baked = [{"index": 0, "path": str(shot0), "frames": 48, "transition": "cut"}]
            fcpxml_a4 = export_fcpxml(
                td / "with_a4.fcpxml", baked, music, "A4 Test",
                sfx_stems=stems,
            )
            root = ET.parse(fcpxml_a4).getroot()
            spine_clip = root.find("./library/event/project/sequence/spine/asset-clip")
            lanes = {c.attrib.get("lane"): c.attrib for c in spine_clip.findall("asset-clip")}
            self.assertEqual(set(lanes.keys()), {"-1", "-2", "-3", "-4"})
            self.assertEqual(lanes["-4"]["audioRole"], "dialogue")
            self.assertEqual(lanes["-4"]["name"], "sfx_voicelines")

            # Without voicelines, stays A1/A2/A3
            fcpxml_no_a4 = export_fcpxml(
                td / "no_a4.fcpxml", baked, music, "No A4",
                sfx_transitions=stems["transitions"],
                sfx_impacts=stems["impacts"],
            )
            root2 = ET.parse(fcpxml_no_a4).getroot()
            spine_clip2 = root2.find("./library/event/project/sequence/spine/asset-clip")
            lanes2 = {c.attrib.get("lane") for c in spine_clip2.findall("asset-clip")}
            self.assertEqual(lanes2, {"-1", "-2", "-3"})

    def test_ffmpeg_sidechain_mix_smoke_render(self):
        if not media.ffmpeg():
            self.skipTest("FFmpeg not available")
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            td = Path(tmp)
            bank = _make_fake_bank(td)
            music = _write_tone_wav(td / "music.wav", seconds=2.0, freq=160.0, amp=0.80)
            vl_wav = _write_tone_wav(td / "vl.wav", seconds=0.4, freq=620.0, amp=0.55)
            plan = [
                {"start": 0.0, "end": 0.8, "transition": "cut"},
                {"start": 0.8, "end": 1.5, "transition": "whip_left", "semantic_sfx": "sword_clang"},
                {"start": 1.5, "end": 2.0, "transition": "impact_frame_bw"},
            ]
            stems = sfx.build_sfx_stems(
                plan, 2.0, td / "stems", beats=[0.8, 1.5],
                drops=[(1.5, 0.95)],
                risers=[{"start": 0.2, "drop": 1.5, "breath_start": 1.38, "breath_end": 1.44, "strength": 0.9}],
                sfx_mode="auto",
                voicelines=[{"t": 1.38, "path": str(vl_wav), "label": "line1"}],
                bank=bank,
            )
            master_out = td / "master_mix.wav"
            try:
                sfx.mix_master_audio(
                    music, master_out,
                    transitions=stems["transitions"],
                    impacts=stems["impacts"],
                    voicelines=stems["voicelines"],
                    eq_windows=stems["eq_windows"],
                    music_dips=stems["music_dips"],
                    sfx_mode="auto",
                    duration=2.0,
                )
            except ValueError as exc:
                if "already running" in str(exc).lower():
                    self.skipTest(f"Single-instance lock held by running app: {exc}")
                raise
            self.assertTrue(master_out.is_file())
            self.assertLessEqual(sfx.peak_amplitude(master_out), 0.94)
            self.assertGreater(sfx.peak_amplitude(master_out), 0.05)

    def test_v4_velocity_inverted_sfx_soft_limit_and_click_free_mix(self):
        from src.editor import velocity

        # 1. Velocity inversion round-trip (< 5 ms error inside whip_u_curve)
        curve = velocity.whip_u_curve(1.4, target_avg=1.0, depth=0.55, min_rate=0.35, max_rate=3.4)
        for t_check in (0.15, 0.55, 0.95, 1.25):
            src_t = velocity.eval_src(curve, t_check)
            t_back = velocity.source_to_timeline_time(curve, src_t, slot_dur=1.4)
            self.assertAlmostEqual(t_back, t_check, delta=0.005)

        # 2. Soft-knee limiter produces zero clipped samples
        hot_l = [0.0, 0.5, 0.99, 1.4, -1.6, -0.5]
        hot_r = [0.0, -0.6, 1.2, -1.3, 0.98, 0.0]
        sfx._soft_limit_stereo(hot_l, hot_r, knee=0.82, ceiling=0.94)
        self.assertLessEqual(max(abs(x) for x in hot_l + hot_r), 0.94 + 1e-6)

        # 3. Click-free sine-wave mix across eq_windows + music_dips
        if not media.ffmpeg():
            self.skipTest("FFmpeg not available")
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            td = Path(tmp)
            sine = _write_tone_wav(td / "sine.wav", seconds=2.5, freq=220.0, amp=0.55)
            sil = _write_tone_wav(td / "sil.wav", seconds=2.5, freq=220.0, amp=0.0)
            out = td / "clean.wav"
            try:
                sfx.mix_master_audio(
                    sine, out, transitions=sil, impacts=sil,
                    eq_windows=[{"start": 0.4, "end": 1.4, "drop": 1.4}],
                    music_dips=[(1.3, 1.4, -4.0)],
                    sfx_mode="auto", duration=2.5,
                )
            except ValueError as exc:
                if "already running" in str(exc).lower():
                    self.skipTest(f"Single-instance lock held: {exc}")
                raise
            l, r = sfx.load_wav_stereo(out)
            # A pure 220 Hz sine at 48 kHz has max 2nd-derivative << 0.01; step clicks spike >> 0.15
            max_d2 = max(
                max(abs(l[i] - 2.0 * l[i - 1] + l[i - 2]), abs(r[i] - 2.0 * r[i - 1] + r[i - 2]))
                for i in range(int(0.1 * 48000), len(l) - 10)
            )
            self.assertLess(max_d2, 0.08)


if __name__ == "__main__":
    unittest.main()
