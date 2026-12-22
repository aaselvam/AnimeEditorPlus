"""Offline contract tests. MP4 fixtures model metadata; they are not playable video."""
import json
import math
import struct
import tempfile
import unittest
import wave
from array import array
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

from run import Project, ROOT
from src.editor import audio, media
from src.editor.director import dress, merge_runs, window
from src.editor.flow import beam_plan
from src.editor.judge import inspect_plan, repair
from src.editor.edit import Clip, Shot
from src.editor.handles import (best_handle_pair, card_from_samples, entry_points,
                               live_end, snap_in)
from src.editor import library
from src.editor.embed import load_record
from src.editor.library import summarize
from src.editor.render import handles, overlap_offsets
from src.editor.watch import handle_times, local_moments, parse_watch
from src.resolve.xml import export


def clicks(seconds, bpm=120):
    pcm = array("f", [0]) * (seconds * audio.RATE)
    for i in range(round(seconds * bpm / 60)):
        start = round(i * 60 * audio.RATE / bpm)
        pcm[start:start + 180] = array("f", [.9] * 180)
    return pcm


def thumps(seconds, bpm=120):
    pcm = array("f", [0.0]) * (seconds * audio.RATE)
    for i in range(round(seconds * bpm / 60)):
        start = round(i * 60 * audio.RATE / bpm)
        for k in range(700):
            if start + k >= len(pcm):
                break
            pcm[start + k] += 0.95 * math.sin(2 * math.pi * 70 * k / audio.RATE) * math.exp(-k / 160)
    return pcm


def action_track(clip, seconds=3.0):
    """A swing that rises, hits, and follows through. The early beats fall inside the wind-up."""
    samples = []
    for i in range(max(3, int(seconds * 10))):
        t = round(i / 10, 2)
        if t < 1.2:
            mag, dx = 18 + t * 16, 3
        elif t < 1.7:
            mag, dx = 55, 3
        elif t < 2.7:
            mag, dx = 32, 3
        else:
            mag, dx = 3, 0
        look = {"r": 80, "g": 70, "b": 60, "y": 90, "cx": 0.42, "cy": 0.5, "contrast": 28}
        samples.append({"t": t, "hold": False, "look": look,
                        "move": {"dx": dx, "dy": 0, "mag": mag, "sad": 4}})
    card = card_from_samples(samples, seconds)
    return {"clip": clip, "seconds": seconds, "samples": samples, "path": Path(f"{clip}.mp4"), "card": card}


def fake_track(clip, seconds=6):
    look = {"r": 80, "g": 70, "b": 60, "y": 72, "cx": 0.5, "cy": 0.5, "contrast": 30}
    raw = bytes([90, 80, 70] * (32 * 18))
    samples, t = [], 0.08
    while t < seconds - 0.05:
        samples.append({"t": round(t, 2), "look": look,
                        "move": {"dx": 1, "dy": 0, "mag": 9, "sad": 2}, "raw": raw})
        t += 0.35
    return {"clip": clip, "seconds": seconds, "samples": samples, "path": Path(f"{clip}.mp4")}


def box(kind, data):
    return struct.pack(">I4s", len(data) + 8, kind) + data


def mp4(width=1920, height=1080, frames=960, delta=1000, tag=0):
    description = box(b"stsd", bytes(12) + b"avc1" + bytes(24) + struct.pack(">HH", width, height))
    timing = box(b"stts", struct.pack(">IIII", 0, 1, frames, delta))
    table = box(b"minf", box(b"stbl", description + timing))
    header = box(b"mdhd", bytes(12) + struct.pack(">I", 24000))
    handler = box(b"hdlr", bytes(8) + b"vide")
    movie = box(b"moov", box(b"trak", box(b"mdia", header + handler + table)))
    payload = bytearray(40)
    payload[0] = tag
    return box(b"mdat", bytes(payload)) + movie


class ProjectTest(unittest.TestCase):
    def setUp(self):
        # Explicit directory keeps every test artifact under the repository.
        tmp = tempfile.TemporaryDirectory(dir=ROOT, prefix="test media & ")
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.project = Project(self.folder)
        disabled = patch.object(media, "converters", return_value=False)
        disabled.start()
        self.addCleanup(disabled.stop)
        offline = patch.object(media, "can_render", return_value=False)
        offline.start()
        self.addCleanup(offline.stop)

    def test_media_checks(self):
        with self.assertRaisesRegex(ValueError, "minimum"):
            self.project.add("tiny", lambda path: path.write_bytes(mp4(960, 540)))
        self.assertFalse(list(self.folder.rglob("*.mp4")))
        with self.assertRaisesRegex(ValueError, "H.264"):
            self.project.add("invalid", lambda path: path.write_bytes(b"broken media"))
        data = self.project.add("valid", lambda path: path.write_bytes(mp4(1280, 720, 240, 1001)))
        self.assertAlmostEqual(data["fps"], 23.976, places=3)

    def test_short_and_silent(self):
        with self.assertRaisesRegex(ValueError, "15 seconds"):
            audio.analyze([0] * 12000)
        with self.assertRaisesRegex(ValueError, "distinct beats"):
            audio.analyze([0] * 180000)

    def test_highlight(self):
        beats = [(i / 2, 5 if i >= 30 else 1, 1.0) for i in range(60)]
        self.assertEqual(audio.suggest(beats, 30, 15), 15)

    def test_folder_scan_and_low_res_toggle(self):
        clips = self.folder / "clips"
        clips.mkdir()
        (clips / "sd.mp4").write_bytes(mp4(854, 480))
        (clips / "notes.txt").write_text("ignored")
        strict = self.project.scan(clips)
        self.assertEqual(strict["clips"], [])
        self.assertIn("Turn on low-res", strict["issues"][0])
        loose = self.project.scan(clips, allow_low=True)
        self.assertEqual([c["height"] for c in loose["clips"]], [480])
        self.assertTrue(loose["clips"][0]["description"])
        catalog = self.folder / "library" / "index.json"
        self.assertTrue(catalog.is_file())
        again = self.project.scan(clips, allow_low=True)
        self.assertEqual(again["clips"], [])
        self.assertEqual(again["skipped"], 1)
        self.assertEqual(next(iter(self.project.clips.values())).path, clips / "sd.mp4")
        cached = json.loads(catalog.read_text(encoding="utf-8"))
        self.assertEqual(len(cached["clips"]), 1)
        with self.assertRaisesRegex(ValueError, "already added"):
            self.project.add("sd.mp4", lambda path: path.write_bytes(mp4(854, 480)), allow_low=True)
        self.assertEqual(len(self.project.clips), 1)
        copy = self.folder / "copy"
        copy.mkdir()
        (copy / "sd.mp4").write_bytes(mp4(854, 480))
        third = self.project.scan(copy, allow_low=True)
        self.assertEqual(third["clips"], [])
        self.assertEqual(third["skipped"], 1)
        self.assertEqual(len(json.loads(catalog.read_text(encoding="utf-8"))["clips"]), 1)
        with self.assertRaisesRegex(ValueError, "existing folder"):
            self.project.scan(self.folder / "missing")

    def test_ready_clips_load_without_describing(self):
        root = self.folder / "library"
        media_file = self.folder / "cube.mp4"
        media_file.write_bytes(mp4(854, 480, frames=48))
        ident = "ready01"
        dest = root / ident
        dest.mkdir(parents=True)
        (dest / "embed.json").write_text(json.dumps({
            "model": "clip-vit-b-32",
            "handles": [{"t": 0.2, "role": "enter", "vector": [1, 0]}],
        }), encoding="utf-8")
        (dest / "describe.json").write_text("{}", encoding="utf-8")
        library.save(root, {"clips": {ident: {
            "id": ident, "schema": 4, "source": str(media_file.resolve()),
            "name": "cube.mp4", "prepared": str(media_file.resolve()),
            "description": "already described",
            "width": 854, "height": 480, "frames": 48, "fps": 24, "motion": 4,
            "size": media_file.stat().st_size, "fingerprint": library.fingerprint(media_file),
        }}})
        self.project.library = root
        with patch("src.editor.library.DEFAULT", root):
            record = load_record(media_file)
        self.assertEqual(record["handles"][0]["role"], "enter")
        with patch.object(library, "describe_clip", side_effect=AssertionError("regenerated")):
            result = self.project.load_ready()
        self.assertEqual(len(result["clips"]), 1)
        self.assertTrue(result["clips"][0]["cached"])
        self.assertEqual(result["clips"][0]["description"], "already described")
        again = self.project.load_ready()
        self.assertEqual(again["clips"], [])
        self.assertEqual(again["skipped"], 1)

    def test_described_clip_loads_without_embeddings(self):
        root = self.folder / "library"
        media_file = self.folder / "sword.mp4"
        media_file.write_bytes(mp4(854, 480, frames=48))
        ident = "plain01"
        (root / ident).mkdir(parents=True)
        library.save(root, {"clips": {ident: {
            "id": ident, "schema": 4, "source": str(media_file.resolve()),
            "name": "sword.mp4", "prepared": str(media_file.resolve()),
            "description": "a sword swing",
            "width": 854, "height": 480, "frames": 48, "fps": 24, "motion": 4,
            "size": media_file.stat().st_size, "fingerprint": library.fingerprint(media_file),
        }}})
        self.project.library = root
        with patch.object(library, "describe_clip", side_effect=AssertionError("regenerated")):
            result = self.project.load_ready()
        self.assertEqual(len(result["clips"]), 1)
        self.assertTrue(result["clips"][0]["cached"])
        self.assertEqual(result["clips"][0]["description"], "a sword swing")
        self.assertEqual(result["issues"], [])

        grown = self.folder / "grown.mp4"
        grown.write_bytes(mp4(854, 480, frames=48, tag=3))
        rough = self.folder / "rough.mp4"
        rough.write_bytes(mp4(854, 480, frames=48, tag=4))
        (rough.with_suffix(".json")).write_text(json.dumps({"tags": "animated genga"}), encoding="utf-8")
        missing = root / "gone.mp4"
        library.save(root, {"clips": {
            ident: library.load(root)["clips"][ident],
            "grown": {
                "id": "grown", "schema": 4, "source": str(grown.resolve()),
                "name": "grown.mp4", "prepared": str(grown.resolve()),
                "description": "resized", "width": 854, "height": 480,
                "frames": 48, "fps": 24, "size": 1,
            },
            "rough": {
                "id": "rough", "schema": 4, "source": str(rough.resolve()),
                "name": "rough.mp4", "prepared": str(rough.resolve()),
                "description": "a layout", "width": 854, "height": 480,
                "frames": 48, "fps": 24, "size": rough.stat().st_size,
            },
            "gone": {
                "id": "gone", "schema": 4, "source": str(missing),
                "name": "gone.mp4", "prepared": str(missing),
                "description": "deleted", "width": 854, "height": 480,
                "frames": 48, "fps": 24, "size": 10,
            },
        }})
        listed = self.project.load_ready()
        self.assertEqual(listed["clips"], [])
        self.assertTrue(any("source size changed" in item for item in listed["issues"]))
        self.assertTrue(any("unfinished" in item for item in listed["issues"]))
        self.assertTrue(any("missing file" in item for item in listed["issues"]))

    def test_action_description(self):
        clip = Clip(self.folder / "a.mp4", 852, 480, 48, 24)
        look = {"r": 80, "g": 70, "b": 60, "y": 72, "cx": 0.5, "cy": 0.5, "contrast": 44}
        samples = [
            {"t": 0.1, "look": look, "move": {"dx": 0, "dy": 0, "mag": 0, "sad": 0}},
            {"t": 0.8, "look": look, "move": {"dx": 2, "dy": 0, "mag": 20, "sad": 4}},
            {"t": 1.5, "look": look, "move": {"dx": 2, "dy": 0, "mag": 22, "sad": 4}},
        ]
        info = summarize(clip, samples)
        self.assertEqual(info["enter"], "left-to-right")
        self.assertEqual(info["exit"], "left-to-right")
        self.assertEqual(info["shot"], "close-up")
        self.assertIn("enters left-to-right", info["text"])
        self.assertNotIn("warm", info["text"])

    def test_xml_transitions(self):
        clip = Clip(self.folder / "a.mp4", 1920, 1080, 960, 24)
        shots = [Shot(clip, 0, 48, 0, 48), Shot(clip, 48, 96, 200, 248, False, "dissolve", 8),
                 Shot(clip, 96, 144, 400, 448, False, "swoosh_left", 5),
                 Shot(clip, 144, 192, 0, 48, False, "flash", 4)]
        path = self.folder / "t.xml"
        export(path, shots, self.folder / "song.wav", "t")
        items = ET.parse(path).getroot().findall("sequence/media/video/track/transitionitem")
        self.assertEqual([i.findtext("effect/name") for i in items], ["Cross Dissolve", "Edge Wipe"])
        self.assertEqual([(i.findtext("start"), i.findtext("end")) for i in items], [("44", "52"), ("94", "99")])

    def test_local_clips_only(self):
        with self.assertRaisesRegex(ValueError, "Unknown"):
            self.project.action("/search", {"title": "Series"})
        self.assertEqual(self.project.add("local", lambda p: p.write_bytes(mp4()))["height"], 1080)

    def test_kicks_follow_bass_hits(self):
        info = audio.analyze(thumps(30))
        self.assertGreaterEqual(len(info["kicks"]), 20)
        beats = [t for t, _, _ in info["beats"] if 1 <= t <= 10]
        kicks = [t for t, _ in info["kicks"] if 1 <= t <= 10]
        misses = 0
        for t in beats:
            if min(abs(t - k) for k in kicks) > 0.04:
                misses += 1
        self.assertLessEqual(misses, 2)
        self.assertTrue(info["downbeats"])

    def test_directed_cuts_can_leave_the_grid(self):
        info = audio.analyze(clicks(30))
        tracks = [action_track(1), fake_track(2, 1.2), fake_track(3, 1.2)]
        plan = beam_plan(tracks, info["beats"], 4, 0, kicks=info["kicks"], downbeats=info["downbeats"])
        self.assertEqual(plan[0]["start"], 0)
        self.assertEqual(plan[-1]["end"], 4)
        action = next(shot for shot in plan if shot["excerpt"]["clip"] == 1)
        self.assertGreaterEqual(action["excerpt"]["dur"], 1.5)
        self.assertEqual(len({shot["excerpt"]["clip"] for shot in plan}), len(plan))
        for left, right in zip(plan, plan[1:]):
            self.assertNotEqual(left["excerpt"]["clip"], right["excerpt"]["clip"])

    def test_same_clip_runs_merge_and_judge_repairs_reuse(self):
        tracks = [fake_track(1, 8), fake_track(2, 8), fake_track(3, 8)]
        plan = [
            {"excerpt": {"clip": 1, "start": 0.0, "dur": 0.8}, "start": 0.0, "end": 0.8,
             "transition": "cut", "effect": "none"},
            {"excerpt": {"clip": 1, "start": 0.8, "dur": 0.7}, "start": 0.8, "end": 1.5,
             "transition": "swoosh_left", "effect": "none"},
            {"excerpt": {"clip": 1, "start": 1.5, "dur": 0.7}, "start": 1.5, "end": 2.2,
             "transition": "cut", "effect": "none"},
            {"excerpt": {"clip": 1, "start": 0.0, "dur": 1.0}, "start": 2.2, "end": 3.2,
             "transition": "flash", "effect": "none"},
        ]
        issues = inspect_plan(plan, 3)
        self.assertTrue(any(item["kind"] == "same_clip" for item in issues))
        self.assertTrue(any(item["kind"] == "false_transition" for item in issues))
        merged = merge_runs(plan, tracks)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["excerpt"]["clip"], 1)
        self.assertEqual(merged[0]["end"], 3.2)
        reused = plan + [{"excerpt": {"clip": 2, "start": 0.0, "dur": 1.0}, "start": 3.2, "end": 4.2,
                          "transition": "cut", "effect": "none"},
                         {"excerpt": {"clip": 1, "start": 0.0, "dur": 1.0}, "start": 4.2, "end": 5.2,
                          "transition": "cut", "effect": "none"}]
        fixed = repair(reused, tracks, 5.2)
        clips = [shot["excerpt"]["clip"] for shot in fixed]
        self.assertEqual(clips[0], 1)
        self.assertEqual(len(clips), len(set(clips)))
        self.assertFalse(any(item["kind"] == "same_clip" for item in inspect_plan(fixed, 3)))

    def test_local_story_and_watch_json(self):
        moments = local_moments(fake_track(1, 4))
        self.assertGreaterEqual(len(moments), 1)
        self.assertIn("role", moments[0])
        parsed = parse_watch('noise {"clips":[{"clip":2,"about":"a punch","moments":[]}]}')
        self.assertEqual(parsed[0]["clip"], 2)

    def test_transition_handles_center_on_the_cut(self):
        plan = [
            {"start": 0, "end": 2, "transition": "cut", "excerpt": {"start": 0.4, "clip": 1}},
            {"start": 2, "end": 4, "transition": "dissolve", "excerpt": {"start": 1.0, "clip": 2}},
        ]
        preroll, tail, fade = handles(plan)
        self.assertGreater(preroll[1], 0)
        self.assertEqual(fade[1], preroll[1] + tail[0])
        self.assertEqual(preroll[1], tail[0])
        lengths = [48, 48, 48]
        many = [{"transition": "cut"}, {"transition": "whip_right"}, {"transition": "whip_left"}]
        offsets, stream = overlap_offsets(lengths, [0, 3, 3], [3, 3, 0], many)
        self.assertEqual(offsets, [None, 45, 93])
        self.assertEqual(stream, sum(lengths))


def fake_samples(seconds, kind="hold", fps=10):
    samples = []
    count = max(3, int(seconds * fps))
    for i in range(count):
        t = round(i / fps, 2)
        look = {"r": 80, "g": 70, "b": 60, "y": 72, "cx": 0.5, "cy": 0.5, "contrast": 30}
        move = {"dx": 0, "dy": 0, "mag": 3, "sad": 2}
        if kind == "chase":
            swirl = ((-3, -3), (3, -3), (3, 3), (-3, 3))[i % 4]
            move = {"dx": swirl[0], "dy": swirl[1], "mag": 42, "sad": 8}
            look = dict(look, contrast=48, y=70 + (i % 3) * 4)
        elif kind == "impact" and i == count // 2:
            move = {"dx": 1, "dy": 0, "mag": 48, "sad": 22}
            look = dict(look, y=140, contrast=60)
        elif kind == "fade" and t >= seconds - 1.2:
            look = dict(look, y=max(4, 40 - (t - (seconds - 1.2)) * 30), contrast=12)
            move = {"dx": 0, "dy": 0, "mag": 4, "sad": 2}
        elif kind == "fade":
            swirl = ((3, -3), (-3, 3))[i % 2]
            move = {"dx": swirl[0], "dy": swirl[1], "mag": 46, "sad": 9}
            look = dict(look, contrast=50)
        samples.append({"t": t, "look": look, "move": move})
    return samples


class HandleCardTest(unittest.TestCase):
    def test_hold_chase_impact_and_fade_cards(self):
        hold = card_from_samples(fake_samples(2.0, "hold"), 2.0)
        chase = card_from_samples(fake_samples(3.0, "chase"), 3.0)
        impact = card_from_samples(fake_samples(2.0, "impact"), 2.0)
        fade = card_from_samples(fake_samples(4.0, "fade"), 4.0)
        self.assertEqual(hold["technique"], "hold")
        self.assertEqual(chase["technique"], "chase")
        self.assertTrue(any(shot["technique"] == "impact" for shot in impact["shots"])
                        or impact["technique"] in {"impact", "clash", "effects"})
        self.assertTrue(fade["dead"])
        self.assertGreaterEqual(fade["dead"][-1]["t"], 2.4)
        self.assertLess(live_end(fade, 4.0), 3.8)
        self.assertTrue(chase["handles"])
        self.assertTrue(all(handle["t"] < live_end(fade, 4.0) + 0.05 for handle in fade["handles"]))

    def test_mid_action_handles_beat_head_and_tail(self):
        left = card_from_samples(fake_samples(3.0, "chase"), 3.0)
        right = card_from_samples(fake_samples(3.0, "chase"), 3.0)
        matched = best_handle_pair(left, right)
        self.assertIsNotNone(matched)
        score, outgoing, incoming = matched
        self.assertLess(score, 20)
        self.assertGreaterEqual(outgoing["mag"], 18)
        self.assertGreaterEqual(incoming["mag"], 18)
        self.assertNotEqual(outgoing["role"], "enter")

    def test_dead_tail_is_not_an_entry_or_out_point(self):
        card = card_from_samples(fake_samples(4.0, "fade"), 4.0)
        starts = entry_points(card, 0.0, 0.6, 4.0)
        self.assertTrue(starts)
        self.assertTrue(all(start < live_end(card, 4.0) for start in starts))
        aligned = entry_points({
            "dead": [],
            "handles": [
                {"t": 0.2, "role": "enter", "mag": 20, "technique": "slash"},
                {"t": 2.4, "role": "exit", "mag": 22, "technique": "slash"},
            ],
        }, 0.0, 0.8, 4.0)
        self.assertTrue(any(abs(start - 1.6) < 0.05 for start in aligned))
        snapped = snap_in(card, 3.7, 4.0, 0.4)
        self.assertLess(snapped, live_end(card, 4.0))

    def test_handle_times_prefer_cut_candidates(self):
        card = card_from_samples(fake_samples(3.0, "chase"), 3.0)
        times = handle_times(card, 3.0)
        handle_set = {round(item["t"], 2) for item in card["handles"]}
        self.assertGreaterEqual(len(times), 3)
        self.assertTrue(any(any(abs(when - t) < 0.06 for t in handle_set) for when in times))


class EmbeddingFlowTest(unittest.TestCase):
    def test_shared_tags_and_closer_frames_score_lower(self):
        from src.editor.embed import cosine, mark_distinctive, select_handles, visual_cost

        self.assertAlmostEqual(cosine([1.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertAlmostEqual(cosine([1.0, 0.0], [0.0, 1.0]), 0.0)
        chosen = select_handles({
            "dead": [{"t": 2.0, "end": 3.0}],
            "handles": [
                {"t": 0.2, "role": "enter"}, {"t": 0.8, "role": "peak"},
                {"t": 1.2, "role": "impact"}, {"t": 2.4, "role": "exit"},
            ],
        })
        self.assertEqual([item["t"] for item in chosen], [0.2, 0.8, 1.2])
        left = {"distinctive": ["smears", "impact_frames"], "vectors": [
            {"t": 1.0, "role": "peak", "vector": [1.0, 0.0]}]}
        close = {"distinctive": ["smears", "lightning"], "vectors": [
            {"t": 0.4, "role": "enter", "vector": [0.98, 0.2]}]}
        far = {"distinctive": ["fire"], "vectors": [
            {"t": 0.4, "role": "enter", "vector": [0.0, 1.0]}]}
        self.assertLess(visual_cost(left, close, 1.0, 0.4), visual_cost(left, far, 1.0, 0.4))
        tracks = []
        for index, extra in enumerate(("smears", "smears", "fire", "ice"), 1):
            tracks.append({"clip": index, "tags": ["yutapon_cubes", "animated", extra, f"only{index}"]})
        mark_distinctive(tracks)
        self.assertEqual(tracks[0]["distinctive"], ["smears"])
        self.assertNotIn("only1", tracks[0]["distinctive"])
        self.assertEqual(tracks[2]["distinctive"], [])


def shot_pair(left, right):
    return [
        {"excerpt": left, "start": 0.0, "end": 2.0, "transition": "cut", "effect": "none"},
        {"excerpt": right, "start": 2.0, "end": 4.0, "transition": "cut", "effect": "none"},
    ]


def moving(clip, dx=3, mag=12, contrast=40, cx=0.5, y=80):
    look = {"r": 90, "g": 80, "b": 70, "y": y, "cx": cx, "cy": 0.5, "contrast": contrast}
    move = {"dx": dx, "dy": 0, "mag": mag}
    return {"clip": clip, "start": 0.2, "dur": 1.6, "head": look, "tail": dict(look),
            "enter": dict(move), "exit": dict(move), "energy": mag}


class DirectorToolTest(unittest.TestCase):
    def test_sakuga_request_is_bounded(self):
        from fetch_sakuga import clamp_count, clean_tags, folder_name, safe_name

        self.assertEqual(clamp_count(50), 20)
        self.assertEqual(clamp_count("3"), 3)
        self.assertEqual(clamp_count(0), 1)
        self.assertEqual(clean_tags("  flcl  -genga "), "flcl -genga")
        self.assertEqual(folder_name("FLCL yutaka_nakamura"), "flcl_yutaka_nakamura")
        self.assertEqual(safe_name("../../windows", "flcl"), "windows")
        self.assertEqual(safe_name("", "flcl logo"), "flcl_logo")
        with self.assertRaises(ValueError):
            clean_tags("flcl; rm")
        with self.assertRaises(ValueError):
            clamp_count("many")


class UnfinishedClipTest(unittest.TestCase):
    def test_genga_and_production_materials_are_rejected(self):
        from src.editor.library import unfinished
        self.assertTrue(unfinished("animated genga yutaka_nakamura"))
        self.assertTrue(unfinished(["production_materials", "layout"]))
        self.assertFalse(unfinished("animated smears fighting yutaka_nakamura"))


class FlowDressTest(unittest.TestCase):
    def setUp(self):
        self.beats = [(0.0, 0.4, 0.3), (2.0, 1.0, 0.95), (3.6, 0.3, 0.2)]
        self.kicks = [(2.0, 1.0)]

    def dress(self, left, right, style):
        return dress(shot_pair(left, right), self.beats, 0, 4, kicks=self.kicks, style=style)

    def test_matching_pictures_stay_hard_cuts(self):
        plan = self.dress(moving(1), moving(2), "flow")
        self.assertEqual(plan[1]["transition"], "match")
        self.assertEqual(plan[0]["look"], "ember")
        self.assertFalse(plan[1]["transition"].startswith("swoosh"))

    def test_continued_motion_smears_instead_of_sliding(self):
        left = moving(1, contrast=14, cx=0.15, y=70)
        right = moving(2, contrast=14, cx=0.85, y=72)
        plan = self.dress(left, right, "flow")
        self.assertEqual(plan[1]["transition"], "whip_right")
        whipped = self.dress(left, right, "whip")
        self.assertEqual(whipped[1]["transition"], "whip_right")
        self.assertEqual(whipped[0]["look"], "bloom")

    def test_ink_flashes_the_hit_and_leak_blows_out_brightness(self):
        plan = self.dress(moving(1), moving(2), "ink")
        self.assertIn(plan[1]["transition"], {"flash", "impact"})
        self.assertEqual(plan[1]["effect"], "punch_in")
        self.assertEqual(plan[0]["look"], "ink")
        leaked = self.dress(moving(1, y=24, contrast=16, cx=0.2),
                            moving(2, y=96, contrast=16, cx=0.8), "leak")
        self.assertEqual(leaked[1]["transition"], "leak")
        self.assertEqual(leaked[0]["look"], "heat")

    def test_zoom_style_punches_through_the_hit(self):
        plan = self.dress(moving(1), moving(2), "zoom")
        self.assertEqual(plan[1]["transition"], "zoom")
        self.assertEqual(plan[1]["effect"], "punch_out")
        self.assertEqual(plan[0]["look"], "night")
        mixed = self.dress(moving(1, y=20, contrast=16, cx=0.2),
                           moving(2, y=90, contrast=16, cx=0.8), "mix")
        self.assertEqual(mixed[1]["transition"], "leak")
        self.assertEqual(mixed[0]["look"], "ember")
        from src.editor.director import pick_join
        quiet = {"kick": False, "accent": 0.2, "bar": False, "loop": False, "energy": 0.3}
        smeared = pick_join("mix", moving(1, contrast=12, cx=0.2, y=40, mag=14),
                            moving(2, contrast=12, cx=0.8, y=44, mag=14), quiet, "", False, False)
        self.assertEqual(smeared, "whip_right")
        from src.editor.director import direction_bias
        fight = {"tags": ["smears", "fighting"], "card": {"technique": "slash"}}
        stare = {"tags": ["character_acting"], "card": {"technique": "hold"}}
        self.assertLess(direction_bias(fight, "favor combat"), direction_bias(stare, "favor combat"))
        self.assertEqual(direction_bias(fight, ""), 0)
        logo = {"name": "logo", "about": "FLCL logo flashes", "tags": [], "card": {}}
        other = {"name": "brawl", "about": "a punch", "tags": ["fighting"], "card": {"technique": "slash"}}
        self.assertLess(direction_bias(logo, "Flash the FLCL logo"),
                        direction_bias(other, "Flash the FLCL logo"))

    def test_opposing_motion_smears_into_the_oncoming_shot(self):
        left = moving(1, dx=6, contrast=14, cx=0.2, y=40, mag=16)
        right = moving(2, dx=-6, contrast=14, cx=0.8, y=48, mag=16)
        plan = self.dress(left, right, "flow")
        self.assertEqual(plan[1]["transition"], "whip_right")
        quiet = [(0.0, 0.3, 0.2), (2.0, 0.3, 0.2), (4.0, 0.2, 0.1)]
        stills = dress(shot_pair(moving(1, dx=0, mag=1, contrast=10, cx=0.2, y=30),
                                 moving(2, dx=0, mag=1, contrast=10, cx=0.8, y=90)),
                       quiet, 0, 4, kicks=[], style="flow")
        self.assertEqual(stills[1]["transition"], "cut")
        flashed = dress(shot_pair(moving(1), moving(2)), self.beats, 0, 4, kicks=self.kicks,
                        style="flow", flow=[{"from": 1, "to": 2, "bridge": "flash"}])
        self.assertEqual(flashed[1]["transition"], "flash")

    def test_settle_keeps_beam_shots_and_clamps_bounds(self):
        from src.editor.director import settle

        info = audio.analyze(clicks(30))
        tracks = [fake_track(1, 6), fake_track(2, 6), fake_track(3, 6)]
        plan = [
            {"excerpt": window(tracks[0], 0.1, 1.5), "start": 0.05, "end": 2.0,
             "transition": "cut", "effect": "none"},
            {"excerpt": window(tracks[1], 0.1, 1.5), "start": 2.0, "end": 3.9,
             "transition": "cut", "effect": "none"},
        ]
        kept = settle(plan, tracks, info["beats"], 0, 4, info["kicks"], info["downbeats"], "flow")
        self.assertEqual([shot["excerpt"]["clip"] for shot in kept], [1, 2])
        self.assertEqual(kept[0]["start"], 0.0)
        self.assertEqual(kept[-1]["end"], 4.0)

    def test_held_frames_do_not_count_as_stopped_motion(self):
        from src.editor.eye import W, H
        from src.editor.handles import samples_from_raw

        still = bytes([30, 40, 50]) * (W * H)
        moved = bytes([220, 180, 40]) * (W * H)
        samples = samples_from_raw([still, still, still, moved], fps=10)
        self.assertTrue(samples[1]["hold"])
        self.assertTrue(samples[2]["hold"])
        self.assertFalse(samples[3]["hold"])
        self.assertEqual(samples[1]["move"]["mag"], 0)
        self.assertGreater(samples[3]["move"]["mag"], 20)

    def test_rising_swing_is_not_an_out_point(self):
        from src.editor.flow import segments_for

        segments = segments_for(action_track(1))
        self.assertTrue(segments)
        self.assertTrue(all(segment["in"] < 0.35 for segment in segments))
        self.assertTrue(all(segment["out"] >= 1.4 for segment in segments))
        self.assertTrue(any(segment["phase"] in {"impact", "follow"} for segment in segments))

    def test_close_up_does_not_match_a_distant_figure(self):
        from src.editor.director import picture_continues, pick_join, scale_jump
        from src.editor.flow import pair_cost

        close = moving(1, contrast=46, cx=0.5, y=70)
        close["tail"] = dict(close["tail"], fill=0.62)
        close["head"] = dict(close["head"], fill=0.62)
        wide = moving(2, contrast=44, cx=0.5, y=68)
        wide["head"] = dict(wide["head"], fill=0.18)
        wide["tail"] = dict(wide["tail"], fill=0.18)
        same = moving(3, contrast=45, cx=0.5, y=70)
        same["head"] = dict(same["head"], fill=0.58)
        same["tail"] = dict(same["tail"], fill=0.58)
        self.assertTrue(scale_jump(close, wide))
        self.assertFalse(picture_continues(close, wide))
        quiet = {"kick": True, "accent": 1.0, "bar": True, "loop": False, "energy": 1}
        self.assertEqual(pick_join("flow", close, wide, quiet, "", True, False), "dissolve")
        self.assertTrue(picture_continues(close, same))

        def track(clip, fill):
            look = {"r": 40, "g": 40, "b": 50, "y": 42, "cx": 0.5, "cy": 0.5, "contrast": 40, "fill": fill}
            sample = {"t": 1.0, "look": look, "move": {"dx": 0, "dy": 0, "mag": 1}}
            return {"clip": clip, "seconds": 2, "samples": [sample], "vectors": []}

        self.assertLess(
            pair_cost(track(1, 0.62), 1.0, track(2, 0.58), 1.0),
            pair_cost(track(1, 0.62), 1.0, track(3, 0.18), 1.0),
        )

        def tinted(clip, red):
            look = {"r": red, "g": 40, "b": 180, "y": 70, "cx": 0.5, "cy": 0.5, "contrast": 40,
                    "fill": 0.5, "fg_cx": 0.5, "fg_cy": 0.5, "fg_fill": 0.5}
            sample = {"t": 1.0, "look": look, "move": {"dx": 3, "dy": 0, "mag": 16},
                      "subject": {"dx": 3, "dy": 0, "mag": 4}}
            return {"clip": clip, "seconds": 2, "samples": [sample], "vectors": []}

        same_action = pair_cost(tinted(1, 30), 1.0, tinted(2, 200), 1.0)
        turned = tinted(3, 30)
        turned["samples"][0]["move"] = {"dx": -3, "dy": 0, "mag": 16}
        turned["samples"][0]["subject"] = {"dx": -3, "dy": 0, "mag": 4}
        self.assertLess(same_action, pair_cost(tinted(1, 30), 1.0, turned, 1.0))

    def test_sequence_choice_does_not_invent_times(self):
        from src.editor import grok

        sequences = [{"cost": 3.0, "plan": [{
            "excerpt": {"clip": 4, "start": 0.4, "dur": 1.8, "phase": "follow"},
            "start": 0.0, "end": 1.8, "flow": 6.0, "beat": 0.4, "reason": "held the action",
        }]}]

        def fake(text, images=None, name="AnimeEditor sequence"):
            self.assertIn("Do not invent", text)
            self.assertIn("\"in\":0.4", text.replace(" ", ""))
            return '{"sequence":0,"why":"the follow-through finishes"}', {"model": "test"}

        with patch.object(grok, "run_prompt", fake):
            index, why, usage, _raw = grok.pick_sequence(sequences, "hold the swing")
        self.assertEqual(index, 0)
        self.assertIn("follow-through", why)
        self.assertEqual(usage["model"], "test")

    def test_resolve_presets_include_whips_and_grades(self):
        from src.editor.looks import LOOKS, shot_filter, transition_spec
        from src.resolve.presets import write

        self.assertEqual(transition_spec("whip_up")["axis"], "y")
        self.assertEqual(transition_spec("leak")["edge"], "warm")
        self.assertEqual(transition_spec("swoosh_left")["resolve"], "Edge Wipe")
        self.assertIn("hue=s=0", LOOKS["ink"])
        self.assertIn("gblur", shot_filter("none", 24, "x", None))
        self.assertIn("colorbalance", shot_filter("none", 24, tint_out=True))
        with tempfile.TemporaryDirectory() as tmp:
            written = write(Path(tmp))
            names = {path.name for path in written}
            self.assertIn("AEP Whip Left.setting", names)
            self.assertIn("AEP Light Leak.setting", names)
            self.assertIn("AEP Zoom Through.setting", names)
            self.assertIn("AEP Ink.setting", names)
            text = {path.name: path.read_text(encoding="utf-8") for path in written}
            self.assertIn("DirectionalBlur", text["AEP Whip Left.setting"])
            self.assertIn("MainInput2", text["AEP Whip Left.setting"])
            self.assertIn("Screen", text["AEP Light Leak.setting"])
            self.assertIn("BrightnessContrast", text["AEP Ink.setting"])
            self.assertNotIn("MainInput2", text["AEP Ink.setting"])
            self.assertIn("OutgoingPath", text["AEP Swoosh Left.setting"])


class OptimizationTest(unittest.TestCase):
    def test_load_motion_accepts_schema9_without_motion_rgb(self):
        from src.editor.director import load_motion

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp) / "library"
            clip_path = Path(tmp) / "clip.mp4"
            clip_path.write_bytes(mp4(854, 480, frames=48))
            ident = "opt01"
            clip_dir = root / ident
            clip_dir.mkdir(parents=True)
            samples = [{
                "t": 0.0, "hold": False,
                "look": {"y": 80, "cx": 0.5, "cy": 0.5, "contrast": 30, "blob": 0.25},
                "move": {"dx": 2, "dy": 0, "mag": 12, "sad": 3},
                "camera": {"dx": 0, "dy": 0, "mag": 0, "sad": 0},
                "subject": {"dx": 2, "dy": 0, "mag": 2, "sad": 0},
            }]
            (clip_dir / "motion.json").write_text(json.dumps({
                "schema": 9, "size": clip_path.stat().st_size, "samples": samples,
            }), encoding="utf-8")
            library.save(root, {"clips": {ident: {
                "id": ident, "schema": 4, "source": str(clip_path.resolve()),
                "name": "clip.mp4", "prepared": str(clip_path.resolve()),
                "description": "ok", "width": 854, "height": 480, "frames": 48,
                "fps": 24, "size": clip_path.stat().st_size,
                "fingerprint": library.fingerprint(clip_path),
            }}})
            with patch("src.editor.director.DEFAULT", root), patch("src.editor.library.DEFAULT", root):
                loaded = load_motion(clip_path)
            self.assertEqual(loaded, samples)
            self.assertFalse((clip_dir / "motion.rgb").exists())

    def test_library_index_cache_invalidates_on_save(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp) / "library"
            library.save(root, {"clips": {"a": {"id": "a", "name": "first"}}})
            self.assertEqual(library.load(root)["clips"]["a"]["name"], "first")
            # Mutate returned copy without affecting cached data.
            copy_one = library.load(root)
            copy_one["clips"]["a"]["name"] = "mutated"
            self.assertEqual(library.load(root)["clips"]["a"]["name"], "first")
            library.save(root, {"clips": {"a": {"id": "a", "name": "second"}}})
            self.assertEqual(library.load(root)["clips"]["a"]["name"], "second")

    def test_block_shift_coarse_to_fine_recovers_shift(self):
        from src.editor.eye import split_motion

        w, h = 64, 36
        # Create a frame with a bright high-contrast square and shift it right by 4, down by 2.
        def frame(ox, oy):
            buf = bytearray(w * h * 3)
            for y in range(h):
                for x in range(w):
                    val = 20
                    if ox <= x < ox + 10 and oy <= y < oy + 8:
                        val = 220
                    # Add faint diagonal texture so edge blocks carry the camera shift too.
                    if (x - ox) % 12 == 0 or (y - oy) % 12 == 0:
                        val = max(val, 110)
                    i = (y * w + x) * 3
                    buf[i] = buf[i + 1] = buf[i + 2] = val
            return bytes(buf)

        prev_raw = frame(24, 12)
        curr_raw = frame(28, 14)
        move, camera, _subject = split_motion(prev_raw, curr_raw, search=6, width=w, height=h)
        # In _block_shift, matching a[x] against b[x + ox] returns the positive shift (dx=4, dy=2).
        self.assertEqual((move["dx"], move["dy"]), (4, 2))
        self.assertEqual((camera["dx"], camera["dy"]), (4, 2))

    def test_flow_search_matches_pair_cost_and_respects_order(self):
        from src.editor.flow import pair_cost, search

        info = audio.analyze(clicks(20))
        tracks = [action_track(i, 3.0) for i in range(1, 5)]
        results = search(tracks, info["beats"], 6.0, 0.0, info["kicks"], info["downbeats"])
        self.assertTrue(results)
        plan = results[0]["plan"]
        self.assertEqual(plan[0]["start"], 0.0)
        self.assertEqual(plan[-1]["end"], 6.0)
        for left, right in zip(plan, plan[1:]):
            self.assertNotEqual(left["excerpt"]["clip"], right["excerpt"]["clip"])
            expected = pair_cost(
                tracks[left["excerpt"]["clip"] - 1], left["excerpt"]["start"] + left["excerpt"]["dur"],
                tracks[right["excerpt"]["clip"] - 1], right["excerpt"]["start"],
                left.get("phase") or "", right.get("phase") or "",
            )
            self.assertAlmostEqual(right["flow"], round(expected, 1), places=1)

    def test_render_cluster_ranges_and_join_commands(self):
        from src.editor import render as render_mod

        plan = [
            {"transition": "cut"},
            {"transition": "match"},
            {"transition": "whip_right"},
            {"transition": "cut"},
            {"transition": "dissolve"},
            {"transition": "flash"},
        ]
        offsets = [None, None, 45, None, 93, 120]
        self.assertEqual(render_mod.cluster_ranges(plan, offsets), [[0], [1, 2], [3, 4, 5]])

        calls = []

        def fake_run(args, timeout=600):
            calls.append(list(args))

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            parts = [folder / f"s{i}.mp4" for i in range(3)]
            for p in parts:
                p.write_bytes(b"mp4")
            dest = folder / "picture.mp4"
            hard_plan = [{"transition": "cut"}, {"transition": "match"}, {"transition": "cut"}]
            with patch.object(render_mod, "run", side_effect=fake_run):
                render_mod.join(parts, hard_plan, [24, 24, 24], [0, 0, 0], [0, 0, 0], dest, 72,
                                look="ember", already_graded=True)
            # Hard cuts only must execute exactly 1 concat -c copy call with zero re-encoding.
            self.assertEqual(len(calls), 1)
            self.assertIn("concat", calls[0])
            self.assertIn("copy", calls[0])
            self.assertNotIn("libx264", calls[0])
            self.assertFalse((folder / "_concat.txt").exists())

            calls.clear()
            mixed_plan = [{"transition": "cut"}, {"transition": "whip_right"}, {"transition": "cut"}]
            with patch.object(render_mod, "run", side_effect=fake_run):
                render_mod.join(parts, mixed_plan, [24, 24, 24], [0, 2, 0], [2, 0, 0], dest, 72,
                                look="ember", already_graded=True)
            # 1 localized 2-shot xfade cluster + 1 concat -c copy = 2 calls total (not O(N^2)).
            self.assertEqual(len(calls), 2)
            self.assertIn("xfade=transition=fade", " ".join(calls[0]))
            self.assertIn("concat", calls[1])
            self.assertIn("copy", calls[1])


class HighlightTrimTest(unittest.TestCase):
    def test_dark_impact_frames_are_not_marked_dead(self):
        from src.editor.handles import card_from_samples, dead_ranges

        # Dark night sakuga with 1-frame black/white impact flashes must stay alive.
        samples = []
        for i in range(40):
            t = round(i / 10, 2)
            if i in (12, 13, 25):
                look = {"r": 12, "g": 12, "b": 14, "y": 10.0, "cx": 0.5, "cy": 0.5, "contrast": 52.0}
                move = {"dx": 4, "dy": -2, "mag": 85.0, "sad": 22.0}
            elif i in (14, 26):
                look = {"r": 230, "g": 230, "b": 235, "y": 225.0, "cx": 0.5, "cy": 0.5, "contrast": 64.0}
                move = {"dx": 4, "dy": -1, "mag": 92.0, "sad": 24.0}
            else:
                look = {"r": 14, "g": 14, "b": 20, "y": 13.0, "cx": 0.45, "cy": 0.5, "contrast": 26.0}
                move = {"dx": 3, "dy": 0, "mag": 34.0, "sad": 8.0}
            samples.append({"t": t, "hold": False, "look": look, "move": move,
                            "camera": {"dx": 1, "dy": 0, "mag": 1.0},
                            "subject": {"dx": 2, "dy": 0, "mag": 2.5}})
        self.assertEqual(dead_ranges(samples, 4.0), [])
        card = card_from_samples(samples, 4.0)
        self.assertNotEqual(card["technique"], "dead")
        self.assertTrue(any(shot["technique"] != "dead" for shot in card["shots"]))

        # Genuine dark flat tail must still be marked dead.
        fade_tail = card_from_samples(fake_samples(4.0, "fade"), 4.0)
        self.assertTrue(fade_tail["dead"])

    def test_highlight_segments_trims_fat_and_finds_buried_peaks(self):
        from src.editor.handles import card_from_samples, highlight_segments

        # 34s clip: dead-air intro (0-10s), buried impact burst (11-14s),
        # dead-air mid (14.5-22s), sustained hero sakuga (23-28.5s), dead tail (29.5-34s).
        samples = []
        for i in range(340):
            t = round(i / 10, 2)
            if 11.0 <= t <= 14.0:
                flash = (i % 4 == 0)
                y = 210.0 if flash else 45.0
                look = {"r": y, "g": y, "b": y, "y": y, "cx": 0.5, "cy": 0.5,
                        "contrast": 58.0 if flash else 38.0, "act_fill": 0.36, "blob": 0.28}
                move = {"dx": 4, "dy": 0, "mag": 75.0 if flash else 44.0, "sad": 12.0}
                subj = {"dx": 3, "dy": 0, "mag": 3.8}
            elif 23.0 <= t <= 28.5:
                y = 140.0 if (i % 7 == 0) else 85.0
                look = {"r": 95, "g": 85, "b": 80, "y": y, "cx": 0.5, "cy": 0.5,
                        "contrast": 46.0, "act_fill": 0.38, "blob": 0.30}
                move = {"dx": 3, "dy": -1, "mag": 48.0, "sad": 9.0}
                subj = {"dx": 3, "dy": -1, "mag": 3.4}
            else:
                look = {"r": 40, "g": 40, "b": 42, "y": 40.0 if t < 30.0 else 5.0,
                        "cx": 0.5, "cy": 0.5, "contrast": 8.0, "act_fill": 0.01, "blob": 0.15}
                move = {"dx": 0, "dy": 0, "mag": 2.0, "sad": 1.0}
                subj = {"dx": 0, "dy": 0, "mag": 0.0}
            samples.append({"t": t, "hold": False, "look": look, "move": move,
                            "camera": {"dx": 0, "dy": 0, "mag": 0.0}, "subject": subj})

        card = card_from_samples(samples, 34.0)
        segs = highlight_segments(samples, 34.0, card=card)
        self.assertTrue(segs)
        self.assertLessEqual(len(segs), 12)
        self.assertTrue(any(seg["in"] >= 10.5 and seg["out"] <= 14.8 for seg in segs))
        self.assertTrue(any(seg["in"] >= 22.5 and seg["out"] <= 29.2 for seg in segs))
        self.assertTrue(any(seg["tier"] == "hero" and seg["in"] >= 22.0 for seg in segs))
        self.assertTrue(all(seg["out"] - seg["in"] <= 6.85 for seg in segs))
        self.assertFalse(any(seg["out"] <= 9.5 for seg in segs))

    def test_beam_search_prefers_buried_highlights_and_avoids_micro_chop_spam(self):
        from src.editor.flow import search
        from src.editor.handles import card_from_samples

        def buried_sakuga_track(clip_id):
            samples = []
            for i in range(180):
                t = round(i / 10, 2)
                if 7.0 <= t <= 11.2:
                    look = {"r": 120, "g": 90, "b": 80, "y": 170.0 if i % 5 == 0 else 80.0,
                            "cx": 0.5, "cy": 0.5, "contrast": 50.0, "act_fill": 0.38, "blob": 0.30}
                    move = {"dx": 3, "dy": 0, "mag": 55.0, "sad": 9.0}
                    subj = {"dx": 3, "dy": 0, "mag": 3.5}
                else:
                    look = {"r": 45, "g": 45, "b": 48, "y": 45.0, "cx": 0.5, "cy": 0.5,
                            "contrast": 9.0, "act_fill": 0.01, "blob": 0.30}
                    move = {"dx": 0, "dy": 0, "mag": 2.0, "sad": 1.0}
                    subj = {"dx": 0, "dy": 0, "mag": 0.0}
                samples.append({"t": t, "hold": False, "look": look, "move": move,
                                "camera": {"dx": 0, "dy": 0, "mag": 0.0}, "subject": subj})
            return {"clip": clip_id, "seconds": 18.0, "samples": samples,
                    "path": Path(f"sakuga_{clip_id}.mp4"), "card": card_from_samples(samples, 18.0)}

        tracks = [buried_sakuga_track(i) for i in range(1, 7)]
        info = audio.analyze(clicks(20))
        plan = search(tracks, info["beats"], 10.0, 0.0, info["kicks"], info["downbeats"])[0]["plan"]
        self.assertTrue(plan)
        self.assertLessEqual(len(plan), 8)
        for shot in plan:
            ex = shot["excerpt"]
            self.assertGreaterEqual(ex["start"], 6.4)
            self.assertLessEqual(ex["start"] + ex["dur"], 11.8)
            self.assertGreaterEqual(shot.get("quality", 0), 0.55)


class TransitionsAndSpeedTest(unittest.TestCase):
    def test_quick_eased_transition_and_effect_catalog(self):
        from src.editor.looks import EFFECTS, FUSION, SPEED_PRESETS, XFADES, shot_filter, transition_spec

        # Every transition must stay quick (<= 0.25s = 6 frames @ 24 fps) and have a Fusion mapping.
        for name in XFADES:
            spec = transition_spec(name)
            self.assertLessEqual(spec["seconds"], 0.25, f"{name} is too slow")
            self.assertIn(name, FUSION)

        # Key new presets exist and produce expected FFmpeg filters.
        self.assertEqual(transition_spec("dissolve")["seconds"], 0.25)
        self.assertEqual(transition_spec("fast_dissolve")["resolve"], "Cross Dissolve")
        self.assertEqual(transition_spec("slide_left")["resolve"], "Edge Wipe")
        self.assertEqual(transition_spec("glitch")["edge"], "glitch")
        self.assertIn("zoom_settle", EFFECTS)
        self.assertIn("impact_shake", EFFECTS)
        self.assertIn("exposure_pop", EFFECTS)
        self.assertIn("pow(1-min(1,on/6),3)", EFFECTS["zoom_settle"])

        vf_glitch = shot_filter("zoom_settle", 48, blur_in="x", edge_in="glitch", look="ember")
        self.assertIn("rgbashift", vf_glitch)
        self.assertIn("zoompan", vf_glitch)
        self.assertIn("gblur", vf_glitch)

        # Speed presets include constant scales and eased ramps.
        for key in ("normal", "fast_125", "fast_140", "slow_80", "ramp_out", "ramp_in", "ramp_inout", "impact_slowmo"):
            self.assertIn(key, SPEED_PRESETS)

    def test_speed_math_setpts_and_keyframes(self):
        from src.editor.looks import (shot_filter, speed_keyframes, speed_setpts_filter,
                                      speed_source_seconds, speed_spec)

        # Constant 1.40x speed consumes exactly 1.40 * slot seconds of source.
        self.assertAlmostEqual(speed_source_seconds("fast_140", 5.0), 7.0, places=4)
        pts_const = speed_setpts_filter("fast_140", 5.0)
        self.assertIn("setpts=(PTS-STARTPTS)/1.40000", pts_const)

        # Ramp-out consumes more source than real time and builds piecewise setpts expression.
        ramp_src = speed_source_seconds("ramp_out", 3.5)
        self.assertGreater(ramp_src, 3.5)
        pts_ramp = speed_setpts_filter("ramp_out", 3.5, lead_seconds=0.125)
        self.assertIn("if(lt((PTS-STARTPTS)*TB,", pts_ramp)
        vf = shot_filter("none", 84, speed="ramp_out", slot_seconds=3.5, lead_seconds=0.125)
        self.assertTrue(vf.startswith("setpts="))
        self.assertLess(vf.index("setpts="), vf.index("fps=24"))

        # Keyframes for Resolve timeremap are strictly increasing in both timeline and source frames.
        kfs = speed_keyframes("ramp_out", 84, source_in=100, clip_fps=24, timeline_fps=24)
        self.assertGreater(len(kfs), 2)
        self.assertEqual(kfs[0], (0, 100.0))
        self.assertEqual(kfs[-1][0], 84)
        for (t0, s0), (t1, s1) in zip(kfs, kfs[1:]):
            self.assertGreater(t1, t0)
            self.assertGreater(s1, s0)

        # Normal speed returns empty filter and empty keyframes.
        self.assertEqual(speed_setpts_filter(speed_spec("normal"), 2.0), "")
        self.assertEqual(speed_keyframes("normal", 48, 0, 24), ())

    def test_dress_uses_dissolves_varied_presets_and_headroom_safe_speed(self):
        from src.editor.looks import speed_is_active, speed_source_seconds

        # Build a realistic 6-shot sequence with differing backgrounds & ample headroom vs tight clip.
        tracks = [fake_track(i, 12.0 if i != 4 else 2.0) for i in range(1, 7)]
        beats = [(i * 0.5, 0.8, 0.9 if i % 4 == 0 else 0.5) for i in range(30)]
        kicks = [(i * 2.0, 0.95) for i in range(8)]
        plan = []
        colors = [(40, 60, 120), (160, 70, 50), (50, 140, 80), (180, 150, 40), (70, 40, 140), (140, 100, 110)]
        t = 0.0
        for idx, (r, g, b) in enumerate(colors, 1):
            dur = 2.5 if idx in (1, 6) else 1.8
            look = {"r": r, "g": g, "b": b, "y": (r + g + b) / 3, "cx": 0.45 + (idx % 2) * 0.1,
                    "cy": 0.5, "contrast": 36, "bg_r": r, "bg_g": g, "bg_b": b, "blob": 0.30}
            mv = {"dx": 3 if idx % 2 else -2, "dy": 0, "mag": 18}
            plan.append({
                "excerpt": {"clip": idx, "start": 0.5, "dur": dur, "head": look, "tail": dict(look),
                            "enter": dict(mv), "exit": dict(mv), "energy": 18, "phase": "impact" if idx == 3 else "follow"},
                "start": t, "end": t + dur, "transition": "cut", "effect": "none",
                "phase": "impact" if idx == 3 else "follow",
            })
            t += dur
        dressed = dress(plan, beats, 0.0, t, kicks=kicks, style="flow", tracks=tracks)
        transitions = [sh["transition"] for sh in dressed[1:]]
        # Transitions are actively utilized (not starved to hard cuts).
        self.assertGreaterEqual(sum(1 for tr in transitions if tr not in ("cut", "match")), 3)
        # Speed scaling is actively assigned on opening/closing/mid shots with headroom.
        scaled = [sh for sh in dressed if speed_is_active(sh.get("speed"))]
        self.assertGreaterEqual(len(scaled), 2)
        self.assertEqual(dressed[0]["speed"]["preset"], "ramp_out")
        self.assertEqual(dressed[-1]["speed"]["preset"], "fast_140")
        # Clip 4 only has 1.5s remaining headroom for a 1.8s slot, so it must NEVER be sped up!
        self.assertFalse(speed_is_active(dressed[3]["speed"]))
        # Every speed-scaled shot stays strictly within clip headroom.
        for sh in scaled:
            tr = tracks[sh["excerpt"]["clip"] - 1]
            needed = speed_source_seconds(sh["speed"], sh["end"] - sh["start"])
            self.assertLessEqual(sh["excerpt"]["start"] + needed, tr["seconds"])

    def test_xml_exports_timeremap_zoom_settle_and_slide_wipe(self):
        from src.editor.looks import speed_keyframes

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            clip = Clip(folder / "a.mp4", 1920, 1080, 960, 24)
            kfs = speed_keyframes("ramp_out", 72, 100, 24, 24)
            shots = [
                Shot(clip, 0, 72, 100, 202, False, "cut", 0,
                     speed=1.42, speed_preset="ramp_out", speed_keyframes=kfs, effect="none"),
                Shot(clip, 72, 120, 220, 287, True, "slide_right", 4,
                     speed=1.40, speed_preset="fast_140", speed_keyframes=(), effect="zoom_settle"),
            ]
            xml_path = folder / "speed_and_transitions.xml"
            export(xml_path, shots, folder / "song.wav", "speed_test")
            root = ET.parse(xml_path).getroot()

            # Transition uses Edge Wipe with reverse=TRUE for slide_right.
            trans = root.findall("sequence/media/video/track/transitionitem")
            self.assertEqual(len(trans), 1)
            self.assertEqual(trans[0].findtext("effect/name"), "Edge Wipe")
            self.assertEqual(trans[0].findtext("effect/reverse"), "TRUE")

            # Clip 0 has variable Time Remap (variablespeed=1 + graphdict keyframes).
            clips = root.findall("sequence/media/video/track/clipitem")
            t0 = next(e for e in clips[0].findall("filter/effect") if e.findtext("effectid") == "timeremap")
            p0 = {p.findtext("parameterid"): p for p in t0.findall("parameter")}
            self.assertEqual(p0["variablespeed"].findtext("value"), "1")
            self.assertGreater(len(p0["graphdict"].findall("keyframe")), 2)
            self.assertIn("ramp_out", clips[0].findtext("comment"))

            # Clip 1 has constant Time Remap (variablespeed=0, speed=140.0) + zoom_settle 122->100 Scale!
            t1 = next(e for e in clips[1].findall("filter/effect") if e.findtext("effectid") == "timeremap")
            p1 = {p.findtext("parameterid"): p for p in t1.findall("parameter")}
            self.assertEqual(p1["variablespeed"].findtext("value"), "0")
            self.assertEqual(p1["speed"].findtext("value"), "140.0")
            m1 = next(e for e in clips[1].findall("filter/effect") if e.findtext("effectid") == "basic")
            scale_vals = [kf.findtext("value") for kf in m1.findall("parameter/keyframe")]
            self.assertEqual(scale_vals, ["122", "100"])

    def test_eased_resolve_presets_library(self):
        from src.resolve.presets import write

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            written = write(Path(tmp))
            by_name = {p.name: p.read_text(encoding="utf-8") for p in written}
            self.assertGreaterEqual(len(by_name), 34)
            for expected in (
                "AEP Smooth Dissolve.setting", "AEP Fast Dissolve.setting", "AEP Blur Dissolve.setting",
                "AEP Whip Zoom In.setting", "AEP Whip Zoom Out.setting",
                "AEP Slide Left.setting", "AEP Spin CW.setting", "AEP Spin CCW.setting",
                "AEP Glitch.setting", "AEP RGB Split.setting", "AEP Exposure Flash.setting",
                "AEP Dip Black.setting", "AEP Dip White.setting",
                "AEP Zoom Settle.setting", "AEP Impact Shake.setting", "AEP Exposure Pop.setting",
            ):
                self.assertIn(expected, by_name, f"Missing preset {expected}")
            # Transition curves use real Fusion Easing (AnimCurves EaseIn / EaseOut).
            self.assertIn('FuID { "Easing" }', by_name["AEP Whip Left.setting"])
            self.assertIn('EaseIn = Input { Value = FuID { "Expo" }', by_name["AEP Whip Zoom In.setting"])
            self.assertIn('EaseOut = Input { Value = FuID { "Sine" }', by_name["AEP Smooth Dissolve.setting"])
            self.assertIn("ChannelBoolean", by_name["AEP Glitch.setting"])
            self.assertIn("OutAngle", by_name["AEP Spin CW.setting"])

    def test_render_shot_applies_speed_and_guards_headroom(self):
        from src.editor import render as render_mod

        calls = []

        def fake_run(args, timeout=600):
            calls.append(list(args))

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            long_clip = Clip(folder / "long.mp4", 1920, 1080, 480, 24)
            short_clip = Clip(folder / "short.mp4", 1920, 1080, 60, 24)
            item_ok = {"excerpt": {"clip": 1, "start": 1.0, "dur": 2.0}, "start": 0.0, "end": 2.0,
                       "effect": "zoom_settle", "speed": "fast_140"}
            item_tight = {"excerpt": {"clip": 2, "start": 0.2, "dur": 2.0}, "start": 0.0, "end": 2.0,
                          "effect": "none", "speed": "fast_165"}
            with patch.object(render_mod, "run", side_effect=fake_run):
                _, _, _, spd_ok, body_ok = render_mod.render_shot([long_clip, short_clip], item_ok, folder / "a.mp4")
                _, _, _, spd_tight, _ = render_mod.render_shot([long_clip, short_clip], item_tight, folder / "b.mp4")
            self.assertEqual(spd_ok["preset"], "fast_140")
            self.assertAlmostEqual(body_ok, 2.8, places=2)
            self.assertIn("setpts=", calls[0][calls[0].index("-vf") + 1])
            # Tight clip (2.5s total) cannot play 2.0s @ 1.65x (=3.3s) -> safely falls back to normal 1.0x!
            self.assertEqual(spd_tight["preset"], "normal")
            self.assertNotIn("setpts=", calls[1][calls[1].index("-vf") + 1])


class BeatTimingPacingTest(unittest.TestCase):
    def test_segment_phrases_detects_build_flurry_ride_and_flat_contrast(self):
        from src.editor.audio import phrase_at, segment_phrases

        # 30s dynamic song: quiet build (0-4s), loud drop flurry (4-12s),
        # steady high ride (12-24s), quiet breather (24-30s).
        beats, kicks, downs = [], [], []
        for i in range(60):
            t = round(i * 0.5, 2)
            if t < 4.0:
                e, acc = 0.14 + t * 0.01, 0.45
            elif t < 12.0:
                e, acc = 0.34, 0.90 if i % 2 == 0 else 0.70
                kicks.append((t, 0.85))
            elif t < 24.0:
                e, acc = 0.31, 0.65 if i % 4 == 0 else 0.40
                if i % 4 == 0:
                    kicks.append((t, 0.75))
            else:
                e, acc = 0.16, 0.35
            beats.append((t, e, acc))
            if i % 4 == 0:
                downs.append(t)

        phrases = segment_phrases(beats, 0.0, 30.0, kicks, downs)
        self.assertGreaterEqual(len(phrases), 4)
        self.assertEqual(phrases[0]["start"], 0.0)
        self.assertEqual(phrases[-1]["end"], 30.0)
        self.assertEqual(phrases[0]["mode"], "build")
        modes = [p["mode"] for p in phrases]
        self.assertIn("flurry", modes)
        self.assertIn("ride", modes)
        self.assertIn("breather", modes)
        # Phrase lookup covers entire window cleanly.
        self.assertEqual(phrase_at(phrases, 0.0)["mode"], "build")
        self.assertEqual(phrase_at(phrases, 29.5)["mode"], phrases[-1]["mode"])

        # Flat wall-of-sound song must still generate both flurry and ride contrast phrases!
        flat_beats = [(round(i * 0.5, 2), 0.32, 0.65) for i in range(60)]
        flat_kicks = [(round(i * 0.5, 2), 0.70) for i in range(60)]
        flat_downs = [round(i * 2.0, 2) for i in range(15)]
        flat_phrases = segment_phrases(flat_beats, 0.0, 30.0, flat_kicks, flat_downs)
        flat_modes = [p["mode"] for p in flat_phrases]
        self.assertIn("flurry", flat_modes)
        self.assertIn("ride", flat_modes)
        for a, b, c in zip(flat_modes, flat_modes[1:], flat_modes[2:]):
            self.assertFalse(a == b == c)

        # Short < 8s window falls back cleanly to single action phrase.
        short = segment_phrases(beats, 0.0, 4.0, kicks, downs)
        self.assertEqual(len(short), 1)
        self.assertEqual(short[0]["mode"], "action")

    def test_scale_speed_preset_preserves_exact_average_rate(self):
        from src.editor.looks import scale_speed_preset, speed_average_rate, speed_source_seconds

        for preset, target in (("ramp_out", 1.22), ("beat_burst", 1.15), ("ramp_inout", 1.28), ("normal", 0.90)):
            spec = scale_speed_preset(preset, target)
            self.assertAlmostEqual(speed_average_rate(spec), target, places=2)
            self.assertAlmostEqual(speed_source_seconds(spec, 2.5), 2.5 * target, places=2)

    def test_elastic_beat_snapping_and_phrase_pacing_end_to_end(self):
        from src.editor.director import cut_record, settle
        from src.editor.flow import pair_cost, search
        from src.editor.handles import card_from_samples
        from src.editor.looks import speed_average_rate, speed_source_seconds

        def make_clip(clip_id, hero=False):
            # Hero clips have a 5.4s continuous sakuga span; connector clips have a crisp 1.3s burst.
            total_s = 16.0
            a_end = 9.4 if hero else 5.3
            samples = []
            for i in range(int(total_s * 10)):
                t = round(i / 10, 2)
                if 4.0 <= t <= a_end:
                    flash = (i % 6 == 0)
                    look = {"r": 120, "g": 95, "b": 85, "y": 180.0 if flash else 85.0,
                            "cx": 0.5, "cy": 0.5, "contrast": 52.0 if flash else 42.0,
                            "act_fill": 0.38, "blob": 0.30}
                    move = {"dx": 3, "dy": 0, "mag": 62.0 if flash else 46.0, "sad": 9.0}
                    subj = {"dx": 3, "dy": 0, "mag": 3.4}
                else:
                    look = {"r": 45, "g": 45, "b": 48, "y": 45.0, "cx": 0.5, "cy": 0.5,
                            "contrast": 8.0, "act_fill": 0.01, "blob": 0.30}
                    move = {"dx": 0, "dy": 0, "mag": 2.0, "sad": 1.0}
                    subj = {"dx": 0, "dy": 0, "mag": 0.0}
                samples.append({"t": t, "hold": False, "look": look, "move": move,
                                "camera": {"dx": 0, "dy": 0, "mag": 0.0}, "subject": subj})
            return {"clip": clip_id, "seconds": total_s, "samples": samples,
                    "path": Path(f"clip_{clip_id}.mp4"), "card": card_from_samples(samples, total_s)}

        # Mix of 4 hero sakuga clips and 6 quick connector clips over a 24s build->flurry->ride track.
        tracks = [make_clip(i, hero=(i <= 4)) for i in range(1, 11)]
        beats, kicks, downs = [], [], []
        for i in range(48):
            t = round(i * 0.5, 2)
            if t < 4.0:
                e, acc = 0.14, 0.45
            elif t < 12.0:
                e, acc = 0.35, 0.90 if i % 2 == 0 else 0.72
                kicks.append((t, 0.88))
            else:
                e, acc = 0.32, 0.80 if i % 4 == 0 else 0.45
                if i % 4 == 0:
                    kicks.append((t, 0.82))
            beats.append((t, e, acc))
            if i % 4 == 0:
                downs.append(t)

        seqs = search(tracks, beats, 24.0, 0.0, kicks=kicks, downbeats=downs)
        self.assertTrue(seqs)
        raw_plan = seqs[0]["plan"]
        phrases = seqs[0]["phrases"]
        self.assertGreaterEqual(len(phrases), 3)
        self.assertEqual(raw_plan[0]["start"], 0.0)
        self.assertEqual(raw_plan[-1]["end"], 24.0)

        # Verify contrasting pacing: both short connectors (<= 2.0s) AND at least one hero ride-out (>= 3.8s).
        durs = [sh["end"] - sh["start"] for sh in raw_plan]
        self.assertTrue(any(d <= 2.0 for d in durs), f"Expected short connectors in {durs}")
        self.assertTrue(any(d >= 3.8 for d in durs), f"Expected hero ride-out in {durs}")

        # pair_cost contract remains exact even with elastic speed-snapped excerpts.
        for left, right in zip(raw_plan, raw_plan[1:]):
            expected = pair_cost(
                tracks[left["excerpt"]["clip"] - 1], left["excerpt"]["start"] + left["excerpt"]["dur"],
                tracks[right["excerpt"]["clip"] - 1], right["excerpt"]["start"],
                left.get("phase") or "", right.get("phase") or "",
            )
            self.assertAlmostEqual(right["flow"], round(expected, 1), places=1)

        # settle() shapes elastic planned_speed cleanly while respecting every clip's headroom.
        dressed = settle(raw_plan, tracks, beats, 0.0, 24.0, kicks=kicks, downbeats=downs, style="flow")
        for sh in dressed:
            tr = tracks[sh["excerpt"]["clip"] - 1]
            slot = sh["end"] - sh["start"]
            needed = speed_source_seconds(sh["speed"], slot)
            self.assertLessEqual(sh["excerpt"]["start"] + needed, tr["seconds"] + 0.05)
            planned = float(sh.get("planned_speed") or 1.0)
            if abs(planned - 1.0) >= 0.04:
                self.assertAlmostEqual(speed_average_rate(sh["speed"]), planned, places=1)

        rec = cut_record(dressed, "beam", "beam", phrases=phrases)
        self.assertEqual(rec["phrases"], phrases)
        self.assertTrue(all("phrase_mode" in item and "planned_speed" in item for item in rec["cuts"]))

    def test_crescendo_drop_and_brickwall_chorus_stay_phase_locked(self):
        """Pre-drop silence + brickwalled bass-boosted chorus must not drift off-phase or starve chorus accents."""
        bpm = 119.0
        beat_s = 60.0 / bpm
        drop_beat = 24  # ~12.10s
        drop_t = drop_beat * beat_s
        total_s = 32
        pcm = array("f", [0.0]) * (total_s * audio.RATE)

        # Build pre-chorus (beats 0..19), silent break with off-beat vocal blip (beats 20..23),
        # then brickwalled bass-boosted chorus (beats 24..end) with sustained 38 Hz sub-bass!
        for b in range(int(total_s / beat_s)):
            st = round(b * beat_s * audio.RATE)
            if 20 <= b <= 23:
                # Tiny off-beat breath/reverb blip inside the pre-drop silence (trap for greedy trackers).
                blip = st + round(0.18 * audio.RATE)
                for k in range(180):
                    if blip + k < len(pcm):
                        pcm[blip + k] += 0.06 * math.sin(2 * math.pi * 650 * k / audio.RATE) * math.exp(-k / 60)
                continue
            loud = b >= drop_beat
            amp = 0.85 if loud else 0.38
            for k in range(700):
                if st + k >= len(pcm):
                    break
                # Crisp multi-band kick + snare/synth attack on every beat.
                kick = amp * math.sin(2 * math.pi * 72 * k / audio.RATE) * math.exp(-k / 160)
                snap = (0.45 * amp) * math.sin(2 * math.pi * 1200 * k / audio.RATE) * math.exp(-k / 45)
                pcm[st + k] += kick + snap

        # Add continuous sustained 38 Hz bass-boost bed + brickwall soft-clipping across the chorus.
        drop_sample = round(drop_t * audio.RATE)
        for idx in range(drop_sample, len(pcm)):
            sub = 0.52 * math.sin(2 * math.pi * 38.0 * (idx - drop_sample) / audio.RATE)
            val = pcm[idx] + sub
            pcm[idx] = max(-0.98, min(0.98, val))

        info = audio.analyze(pcm)
        self.assertIn(info["bpm"], (118, 119, 120))
        self.assertTrue(info["drops"], "Expected macro crescendo drop to be detected")
        best_drop = max(info["drops"], key=lambda item: item[1])
        self.assertLessEqual(abs(best_drop[0] - drop_t), 0.12, f"Drop {best_drop} missed true drop {drop_t:.2f}s")
        self.assertGreaterEqual(best_drop[1], 0.80)

        # Every chorus beat after the drop must remain locked to the true 119 BPM grid (no half-beat drift).
        chorus_beats = [b for b in info["beats"] if drop_t - 0.08 <= b[0] <= 26.0]
        self.assertGreaterEqual(len(chorus_beats), 20)
        phase_errs = []
        for bt, _, _ in chorus_beats:
            nearest_k = round(bt / beat_s)
            phase_errs.append(abs(bt - nearest_k * beat_s))
        phase_errs.sort()
        med_err = phase_errs[len(phase_errs) // 2]
        self.assertLessEqual(med_err, 0.05, f"Beat tracker drifted off phase in chorus: median err={med_err:.3f}s")

        # Drop beat gets top accent, and loud brickwalled chorus beats are not starved of >0.7 accents.
        drop_beat_info = min(info["beats"], key=lambda b: abs(b[0] - drop_t))
        self.assertGreaterEqual(drop_beat_info[2], 0.80)
        strong_chorus = sum(1 for _, _, acc in chorus_beats if acc > 0.7)
        self.assertGreaterEqual(strong_chorus, len(chorus_beats) // 3)

        # Downbeats and phrase segmentation anchor directly onto the detected drop!
        nearest_db = min(info["downbeats"], key=lambda d: abs(d - drop_t))
        self.assertLessEqual(abs(nearest_db - drop_t), 0.12)
        phrases = audio.segment_phrases(info["beats"], 0.0, float(total_s),
                                        info["kicks"], info["downbeats"], info["drops"])
        drop_phrases = [ph for ph in phrases if ph.get("is_drop")]
        self.assertTrue(drop_phrases, f"Expected a drop-anchored phrase in {phrases}")
        self.assertLessEqual(abs(drop_phrases[0]["start"] - drop_t), 0.12)
        self.assertEqual(drop_phrases[0]["mode"], "flurry")
        drop_idx = phrases.index(drop_phrases[0])
        if drop_idx > 0:
            self.assertEqual(phrases[drop_idx - 1]["mode"], "build")

        # Steady flat track produces zero false-positive drops.
        flat_info = audio.analyze(thumps(20))
        self.assertEqual(flat_info["drops"], [])


class DirectorGuidedMomentsTest(unittest.TestCase):
    def _scene_samples(self, segments):
        """Build synthetic 10 fps samples from (start, end, look, move, hold) specs."""
        total = max(end for _, end, *_ in segments)
        out = []
        for i in range(int(round(total * 10))):
            t = round(i / 10.0, 2)
            spec = next((s for s in segments if s[0] <= t < s[1]), segments[-1])
            _, _, look, move, hold_fn = spec
            is_hold = hold_fn(t) if callable(hold_fn) else bool(hold_fn)
            lk = dict(look)
            mv = dict(move)
            if is_hold:
                mv = {"dx": 0, "dy": 0, "mag": 0.0, "sad": 0.0}
            out.append({
                "t": t, "hold": is_hold, "look": lk, "move": mv,
                "camera": {"dx": 0, "dy": 0, "mag": 0.0},
                "subject": {"dx": mv["dx"], "dy": mv["dy"], "mag": min(4.0, mv["mag"] / 15.0)},
            })
        return out, total

    def test_visual_shot_cuts_and_story_segments_capture_calm_moments(self):
        from src.editor.handles import card_from_samples, expressive_salience, story_segments, visual_shot_cuts

        warm_closeup = {"r": 185, "g": 120, "b": 100, "y": 135.0, "cx": 0.5, "cy": 0.48,
                        "contrast": 38.0, "bg_r": 120, "bg_g": 80, "bg_b": 70, "blob": 0.42, "fg_fill": 0.48, "act_fill": 0.04}
        cool_wide = {"r": 40, "g": 65, "b": 135, "y": 72.0, "cx": 0.25, "cy": 0.55,
                     "contrast": 30.0, "bg_r": 30, "bg_g": 50, "bg_b": 115, "blob": 0.14, "fg_fill": 0.20, "act_fill": 0.08}
        flash = {"r": 240, "g": 240, "b": 240, "y": 238.0, "cx": 0.5, "cy": 0.5,
                 "contrast": 55.0, "bg_r": 220, "bg_g": 220, "bg_b": 220, "blob": 0.5, "fg_fill": 0.6, "act_fill": 0.5}
        samples, total = self._scene_samples([
            (0.0, 1.5, cool_wide, {"dx": 1, "dy": 0, "mag": 8.0, "sad": 4.0}, lambda t: t >= 1.0),
            # Hard cut right out of a held anime cel into a warm low-motion kiss close-up!
            (1.5, 4.0, warm_closeup, {"dx": 0, "dy": 0, "mag": 4.0, "sad": 22.0}, lambda t: 2.2 <= t <= 3.0),
            # Single-frame flash at 2.8s should be filtered? keep clean separate cut at 4.0s.
            (4.0, 6.0, cool_wide, {"dx": 2, "dy": 0, "mag": 18.0, "sad": 26.0}, False),
        ])
        # Inject a 1-frame flash recovery inside the cool wide shot.
        samples[50]["look"] = dict(flash)
        samples[50]["move"] = {"dx": 0, "dy": 0, "mag": 60.0, "sad": 45.0}

        cuts = visual_shot_cuts(samples, total)
        self.assertTrue(any(abs(c - 1.5) <= 0.12 for c in cuts), f"Missed held-cel cut at 1.5s: {cuts}")
        self.assertTrue(any(abs(c - 4.0) <= 0.12 for c in cuts), f"Missed cut at 4.0s: {cuts}")
        self.assertFalse(any(abs(c - 5.0) <= 0.08 for c in cuts), f"Should filter 1-frame flash recovery: {cuts}")

        exp = expressive_salience(samples)
        kiss_scores = [item["score"] for item in exp if 1.6 <= item["t"] <= 3.8]
        self.assertGreaterEqual(sum(kiss_scores) / len(kiss_scores), 0.45)

        moments = [{
            "id": "m1", "t": 1.6, "end": 3.9, "action": "couple shares a tender kiss",
            "mood": "romantic", "tags": ["kiss", "couple", "close_up"],
            "role": "climax", "importance": 0.96, "intensity": 0.25,
        }]
        card = card_from_samples(samples, total)
        segs = story_segments(samples, total, card=card, moments=moments)
        kiss_segs = [s for s in segs if "kiss" in (s.get("tags") or [])]
        self.assertTrue(kiss_segs, f"Expected kiss moment sub-clip in {segs}")
        self.assertGreaterEqual(kiss_segs[0]["expressive_quality"], 0.45)
        self.assertGreaterEqual(kiss_segs[0]["importance"], 0.90)

    def test_detect_climax_handles_macro_drops_and_ballad_peaks(self):
        from src.editor.audio import detect_climax, narrative_arcs, segment_phrases

        # Drop track: macro drop at 26s inside a 45s window.
        beats, kicks, downs = [], [], []
        for i in range(90):
            t = round(i * 0.5, 2)
            e = 0.16 if t < 26.0 else 0.36
            acc = 0.45 if t < 26.0 else (0.92 if i % 2 == 0 else 0.72)
            beats.append((t, e, acc))
            if t >= 26.0 and i % 2 == 0:
                kicks.append((t, 0.88))
            if i % 4 == 0:
                downs.append(t)
        phrases = segment_phrases(beats, 0.0, 45.0, kicks, downs, drops=[(26.0, 0.95)])
        climax = detect_climax(phrases, beats, 0.0, 45.0, drops=[(26.0, 0.95)])
        self.assertEqual(climax["source"], "drop")
        self.assertLessEqual(abs(climax["peak_at"] - 26.0), 0.2)

        arcs = narrative_arcs(phrases, climax, 45.0)
        self.assertEqual(arcs[0]["arc_role"], "opening")
        self.assertEqual(sum(1 for a in arcs if a["arc_role"] == "climax"), 1)
        self.assertTrue(any(a["arc_role"] == "afterglow" for a in arcs))

        # Ballad without drops: picks highest-energy chorus phrase in middle-to-late window.
        ballad_beats = [(round(i * 0.5, 2), 0.35 if 22.0 <= i * 0.5 <= 30.0 else 0.15, 0.5) for i in range(80)]
        ballad_phrases = [
            {"start": 0.0, "end": 12.0, "mode": "build", "energy": 0.15, "is_drop": False, "strongest_hit": 6.0},
            {"start": 12.0, "end": 22.0, "mode": "build", "energy": 0.18, "is_drop": False, "strongest_hit": 18.0},
            {"start": 22.0, "end": 30.0, "mode": "ride", "energy": 0.36, "is_drop": False, "strongest_hit": 25.5},
            {"start": 30.0, "end": 40.0, "mode": "breather", "energy": 0.14, "is_drop": False, "strongest_hit": 33.0},
        ]
        b_climax = detect_climax(ballad_phrases, ballad_beats, 0.0, 40.0, drops=[])
        self.assertEqual(b_climax["source"], "energy_peak")
        self.assertEqual(b_climax["phrase_index"], 2)
        self.assertAlmostEqual(b_climax["peak_at"], 25.5, places=1)

    def test_watch_schema2_sampling_and_targeted_moment_refinement(self):
        from src.editor import watch as watch_mod
        from src.editor.edit import Clip
        from src.editor.handles import card_from_samples

        self.assertEqual(watch_mod.STORY, 2)
        short_samples, _ = self._scene_samples([
            (0.0, 5.0, {"r": 40, "g": 40, "b": 80, "y": 50, "cx": 0.5, "cy": 0.5, "contrast": 28, "blob": 0.25},
             {"dx": 1, "dy": 0, "mag": 8, "sad": 5}, False),
            (5.0, 12.0, {"r": 180, "g": 110, "b": 90, "y": 140, "cx": 0.5, "cy": 0.5, "contrast": 38, "blob": 0.45},
             {"dx": 0, "dy": 0, "mag": 3, "sad": 25}, False),
        ])
        short_track = {"clip": 1, "seconds": 12.0, "samples": short_samples, "card": card_from_samples(short_samples, 12.0)}
        stamps = watch_mod.moment_stamps(short_track)
        self.assertGreaterEqual(len(stamps), 2)
        self.assertLessEqual(len(stamps), 16)
        self.assertTrue(all("tile" in s and "shot_start" in s and "shot_end" in s for s in stamps))

        long_samples, _ = self._scene_samples([
            (0.0, 48.0, {"r": 120, "g": 100, "b": 90, "y": 100, "cx": 0.5, "cy": 0.5, "contrast": 30, "blob": 0.3},
             {"dx": 1, "dy": 0, "mag": 10, "sad": 6}, False),
        ])
        long_track = {"clip": 2, "seconds": 48.0, "samples": long_samples, "card": card_from_samples(long_samples, 48.0)}
        long_stamps = watch_mod.moment_stamps(long_track)
        self.assertLessEqual(len(long_stamps), 32)
        self.assertGreater(len(long_stamps), 6)

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            work = Path(tmp)
            p1 = work / "clip1.mp4"
            p1.write_bytes(b"mp4")
            clips = [Clip(p1, 1280, 720, 288, 24)]
            tracks = [dict(short_track, path=p1, moments=[])]

            def fake_sheet(_tool, _clip, dest, stamps=None):
                dest = Path(dest)
                dest.mkdir(parents=True, exist_ok=True)
                sheet = dest / "sheet.jpg"
                sheet.write_bytes(b"jpeg")
                return sheet, list(stamps or [])

            def fake_finder(images, query, labels):
                self.assertEqual(len(images), 1)
                self.assertEqual(query, "kiss")
                return [{"clip": 1, "t": 6.2, "end": 9.1, "action": "characters kiss under neon",
                         "mood": "romantic", "tags": ["kiss", "couple"], "importance": 0.98, "intensity": 0.2}], {}, "{}"

            with (patch.object(watch_mod, "sheet_for", side_effect=fake_sheet),
                  patch.object(watch_mod, "save_story", return_value={})):
                hits = watch_mod.refine_moment_search("ffmpeg", clips, tracks, work, "kiss", [1], fake_finder)
            self.assertEqual(len(hits), 1)
            self.assertTrue(tracks[0]["moments"][0]["id"].startswith("m_ref_"))
            self.assertIn("kiss", tracks[0]["moments"][0]["tags"])

    def test_romantic_director_prompt_filters_violence_and_anchors_kiss_at_climax(self):
        from src.editor.director import cut_record, local_brief, settle
        from src.editor.flow import search
        from src.editor.handles import card_from_samples
        from src.editor import judge

        def build_track(clip_id, seconds, specs, moments):
            samples, _ = self._scene_samples(specs)
            return {
                "clip": clip_id, "seconds": seconds, "samples": samples,
                "path": Path(f"ep_{clip_id}.mp4"), "card": card_from_samples(samples, seconds),
                "moments": moments, "story_source": "vision", "about": moments[0]["action"],
                "tags": sorted({tg for m in moments for tg in m["tags"]}),
            }

        gun = {"r": 120, "g": 45, "b": 40, "y": 90, "cx": 0.5, "cy": 0.5, "contrast": 48, "bg_r": 60, "bg_g": 20, "bg_b": 20, "blob": 0.35, "fg_fill": 0.4, "act_fill": 0.35}
        rom = {"r": 190, "g": 125, "b": 115, "y": 138, "cx": 0.5, "cy": 0.5, "contrast": 36, "bg_r": 110, "bg_g": 75, "bg_b": 85, "blob": 0.40, "fg_fill": 0.45, "act_fill": 0.08}

        tracks = [
            build_track(1, 18.0, [(0.0, 18.0, gun, {"dx": 4, "dy": 0, "mag": 55, "sad": 12}, False)], [
                {"id": "m1", "t": 0.0, "end": 4.2, "action": "gunfight shootout violence explosion", "mood": "tense", "tags": ["gun", "shooting", "violence"], "role": "payoff", "importance": 0.7, "intensity": 0.95},
                {"id": "m2", "t": 5.0, "end": 9.5, "action": "bloody gun battle shooting chase", "mood": "dark", "tags": ["shooting", "blood", "fighting"], "role": "payoff", "importance": 0.6, "intensity": 0.92},
                {"id": "m3", "t": 10.5, "end": 15.0, "action": "violent gunfire shootout explosion", "mood": "tense", "tags": ["violence", "gun", "explosion"], "role": "payoff", "importance": 0.65, "intensity": 0.96},
            ]),
            build_track(2, 16.0, [(0.0, 16.0, rom, {"dx": 1, "dy": 0, "mag": 7, "sad": 5}, False)], [
                {"id": "m1", "t": 0.0, "end": 4.0, "action": "couple walking together holding hands smiling", "mood": "romantic", "tags": ["couple", "holding_hands", "smiling"], "role": "setup", "importance": 0.78, "intensity": 0.25},
                {"id": "m2", "t": 5.0, "end": 9.2, "action": "warm eye contact blush tender moment", "mood": "intimate", "tags": ["eye_contact", "blush", "romantic"], "role": "build", "importance": 0.82, "intensity": 0.20},
                {"id": "m3", "t": 10.2, "end": 14.5, "action": "soft embrace hugging at sunset", "mood": "romantic", "tags": ["embrace", "hug", "couple"], "role": "build", "importance": 0.86, "intensity": 0.25},
            ]),
            build_track(3, 16.0, [(0.0, 16.0, rom, {"dx": -1, "dy": 0, "mag": 6, "sad": 4}, False)], [
                {"id": "m1", "t": 0.0, "end": 4.2, "action": "two lovers looking at each other longing", "mood": "emotional", "tags": ["couple", "eye_contact", "close_up"], "role": "setup", "importance": 0.80, "intensity": 0.20},
                {"id": "m2", "t": 5.2, "end": 9.5, "action": "leaning in smiling warmly affectionate", "mood": "romantic", "tags": ["smiling", "blush", "romantic"], "role": "build", "importance": 0.84, "intensity": 0.22},
                {"id": "m3", "t": 10.5, "end": 14.8, "action": "gentle hand holding warm glow", "mood": "calm", "tags": ["hand_holding", "warm", "couple"], "role": "breather", "importance": 0.79, "intensity": 0.18},
            ]),
            build_track(4, 16.0, [(0.0, 16.0, rom, {"dx": 0, "dy": 0, "mag": 4, "sad": 4}, False)], [
                {"id": "m1", "t": 0.0, "end": 4.0, "action": "romantic rooftop close up together", "mood": "romantic", "tags": ["romantic", "close_up", "couple"], "role": "setup", "importance": 0.80, "intensity": 0.18},
                {"id": "m2", "t": 5.2, "end": 9.8, "action": "tender kiss close up lovers embracing", "mood": "romantic", "tags": ["kiss", "couple", "close_up"], "role": "climax", "importance": 0.99, "intensity": 0.25},
                {"id": "m3", "t": 10.8, "end": 15.0, "action": "calm afterglow hugging smiling softly", "mood": "calm", "tags": ["hug", "smiling", "warm"], "role": "breather", "importance": 0.82, "intensity": 0.15},
            ]),
            build_track(5, 16.0, [(0.0, 16.0, rom, {"dx": 1, "dy": 0, "mag": 8, "sad": 5}, False)], [
                {"id": "m1", "t": 0.0, "end": 4.0, "action": "girl smiling warmly at boyfriend close up", "mood": "warm", "tags": ["smiling", "close_up", "romantic"], "role": "setup", "importance": 0.77, "intensity": 0.20},
                {"id": "m2", "t": 5.0, "end": 9.2, "action": "holding hands running through city lights", "mood": "romantic", "tags": ["holding_hands", "couple", "warm"], "role": "build", "importance": 0.81, "intensity": 0.35},
                {"id": "m3", "t": 10.2, "end": 14.5, "action": "comforting hug emotional moment", "mood": "emotional", "tags": ["hug", "embrace", "couple"], "role": "build", "importance": 0.83, "intensity": 0.22},
            ]),
            build_track(6, 16.0, [(0.0, 16.0, gun, {"dx": 3, "dy": 0, "mag": 50, "sad": 11}, False)], [
                {"id": "m1", "t": 0.0, "end": 4.2, "action": "violent ambush gunfire blood shooting", "mood": "dark", "tags": ["shooting", "blood", "violence"], "role": "payoff", "importance": 0.6, "intensity": 0.94},
                {"id": "m2", "t": 5.0, "end": 9.5, "action": "weapon combat fighting explosion", "mood": "tense", "tags": ["fighting", "gun", "explosion"], "role": "payoff", "importance": 0.65, "intensity": 0.96},
                {"id": "m3", "t": 10.5, "end": 14.8, "action": "more shooting violence battle", "mood": "dark", "tags": ["shooting", "violence", "combat"], "role": "payoff", "importance": 0.6, "intensity": 0.90},
            ]),
        ]

        beats, kicks, downs = [], [], []
        for i in range(90):
            t = round(i * 0.5, 2)
            e = 0.16 if t < 26.0 else 0.36
            acc = 0.45 if t < 26.0 else (0.92 if i % 2 == 0 else 0.72)
            beats.append((t, e, acc))
            if t >= 26.0 and i % 2 == 0:
                kicks.append((t, 0.88))
            if i % 4 == 0:
                downs.append(t)

        note = "Create a romantic edit using these clips, have the climax of the song be a kiss."
        phrases = audio.segment_phrases(beats, 0.0, 45.0, kicks, downs, drops=[(26.0, 0.95)])
        climax = audio.detect_climax(phrases, beats, 0.0, 45.0, drops=[(26.0, 0.95)])
        brief = local_brief(note, tracks, phrases, climax)
        self.assertEqual(brief["tone"], "romantic")
        self.assertEqual(brief["pacing"], "emotional")
        self.assertTrue(any("c4:m2" in (act.get("must_include") or []) for act in brief["acts"]))

        seqs = search(tracks, beats, 45.0, 0.0, kicks=kicks, downbeats=downs, note=note, drops=[(26.0, 0.95)], brief=brief)
        self.assertTrue(seqs)
        dressed = settle(seqs[0]["plan"], tracks, beats, 0.0, 45.0, kicks=kicks, downbeats=downs,
                         style="flow", note=note, drops=[(26.0, 0.95)], brief=brief)

        # Kiss anchor must be placed near the 26s climax.
        kiss_shots = [sh for sh in dressed if sh["excerpt"]["clip"] == 4 and sh.get("moment_id") == "m2"]
        self.assertTrue(kiss_shots, f"Kiss missing from plan: {[(s['start'], s['excerpt']['clip'], s.get('moment_id')) for s in dressed]}")
        kiss = kiss_shots[0]
        self.assertTrue(kiss["start"] <= 28.0 and kiss["end"] >= 24.5, f"Kiss not at climax ~26s: {kiss['start']}-{kiss['end']}")
        self.assertLessEqual(float((kiss.get("speed") or {}).get("rate", 1.0)), 1.05)

        # Violence stays well within max_avoid_ratio.
        avoid_time = sum(sh["end"] - sh["start"] for sh in dressed if sh["excerpt"]["clip"] in (1, 6))
        self.assertLessEqual(avoid_time / 45.0, brief["max_avoid_ratio"] + 0.05)

        # Romantic dressing removes harsh glitch/rgb_split/impact_shake transitions & effects.
        self.assertFalse(any(sh.get("transition") in {"glitch", "rgb_split", "impact"} for sh in dressed))
        self.assertFalse(any(sh.get("effect") == "impact_shake" for sh in dressed))

        # Judge reports zero repeated_footage or bogus reuse issues.
        issues = judge.inspect_plan(dressed, len(tracks), brief=brief)
        self.assertFalse(any(item["kind"] in {"repeated_footage", "reuse"} for item in issues), issues)

        rec = cut_record(dressed, "beam", "beam", phrases=phrases, brief=brief, climax=climax)
        self.assertIn("brief", rec)
        self.assertIn("climax", rec)

    def test_anti_reuse_uses_distinct_subclips_without_ping_pong(self):
        from src.editor.flow import search
        from src.editor.handles import card_from_samples
        from src.editor import judge

        def multi_scene(clip_id):
            samples, total = self._scene_samples([
                (0.0, 5.0, {"r": 120, "g": 80, "b": 70, "y": 95, "cx": 0.4, "cy": 0.5, "contrast": 36, "blob": 0.30, "fg_fill": 0.35, "act_fill": 0.25},
                 {"dx": 3, "dy": 0, "mag": 35, "sad": 8}, False),
                (5.0, 10.0, {"r": 70, "g": 110, "b": 150, "y": 115, "cx": 0.6, "cy": 0.48, "contrast": 38, "blob": 0.32, "fg_fill": 0.38, "act_fill": 0.28},
                 {"dx": 2, "dy": -1, "mag": 38, "sad": 22}, False),
                (10.0, 15.0, {"r": 170, "g": 130, "b": 90, "y": 135, "cx": 0.5, "cy": 0.5, "contrast": 40, "blob": 0.35, "fg_fill": 0.40, "act_fill": 0.30},
                 {"dx": -2, "dy": 1, "mag": 42, "sad": 24}, False),
                (15.0, 20.0, {"r": 80, "g": 90, "b": 130, "y": 100, "cx": 0.48, "cy": 0.52, "contrast": 35, "blob": 0.28, "fg_fill": 0.32, "act_fill": 0.22},
                 {"dx": 3, "dy": 0, "mag": 36, "sad": 20}, False),
            ])
            return {"clip": clip_id, "seconds": total, "samples": samples,
                    "path": Path(f"multi_{clip_id}.mp4"), "card": card_from_samples(samples, total)}

        tracks = [multi_scene(i) for i in range(1, 5)]
        info = audio.analyze(clicks(45))
        plan = search(tracks, info["beats"], 45.0, 0.0, info["kicks"], info["downbeats"])[0]["plan"]
        issues = judge.inspect_plan(plan, len(tracks))
        self.assertFalse(any(item["kind"] == "repeated_footage" for item in issues), f"Repeated footage: {issues}")
        # Verify no immediate A -> A duplicates.
        for a, b in zip(plan, plan[1:]):
            self.assertNotEqual(a["excerpt"]["clip"], b["excerpt"]["clip"])




