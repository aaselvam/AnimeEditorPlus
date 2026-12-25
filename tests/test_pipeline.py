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
from src.editor.handles import card_from_samples, entry_points, live_end
from src.editor import library
from src.editor.embed import load_record
from src.editor.library import summarize
from src.editor.watch import local_moments, parse_watch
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

    def test_delete_clip_removes_owned_files_and_library_caches(self):
        footage = self.folder / "footage" / "sakuga"
        footage.mkdir(parents=True)
        source = footage / "12.mp4"
        source.write_bytes(mp4(1280, 720))
        sidecar = footage / "12.json"
        sidecar.write_text(json.dumps({"id": 12, "tags": "animated"}), encoding="utf-8")
        (footage / "manifest.json").write_text(json.dumps({
            "query": "sakuga", "count": 1, "clips": [{"id": 12, "file": "12.mp4"}]
        }), encoding="utf-8")
        scanned = self.project.scan(footage)
        self.assertEqual(len(scanned["clips"]), 1)
        self.assertEqual(scanned["clips"][0]["folder"], "sakuga")
        code = scanned["clips"][0]["id"]
        ident = scanned["clips"][0]["library"]
        cache = self.project.library / ident
        for name in ("handles.json", "motion.json", "story.json", "embed.json"):
            (cache / name).write_text("{}", encoding="utf-8")
        result = self.project.delete_clips([code])
        self.assertEqual([item["id"] for item in result["deleted"]], [code])
        self.assertEqual(result["kept"], [])
        self.assertFalse(source.exists())
        self.assertFalse(sidecar.exists())
        self.assertFalse(cache.exists())
        self.assertNotIn(ident, library.load(self.project.library)["clips"])
        manifest = json.loads((footage / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["clips"], [])
        self.assertEqual(self.project.clips, {})
        ready = self.project.load_ready()
        self.assertEqual(ready["clips"], [])
        with self.assertRaisesRegex(ValueError, "No videos"):
            self.project.scan(footage)

    def test_delete_keeps_original_files_outside_the_project(self):
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        folder = Path(outside.name)
        source = folder / "keep.mp4"
        source.write_bytes(mp4(1280, 720, tag=9))
        scanned = self.project.scan(folder)
        code = scanned["clips"][0]["id"]
        ident = scanned["clips"][0]["library"]
        result = self.project.delete_clips([code])
        self.assertTrue(source.is_file())
        self.assertEqual([Path(item) for item in result["kept"]], [source])
        self.assertFalse((self.project.library / ident).exists())
        self.assertNotIn(ident, library.load(self.project.library)["clips"])

    def test_delete_removes_matching_footage_copies(self):
        footage = self.folder / "footage" / "swords"
        footage.mkdir(parents=True)
        copy = footage / "same.mp4"
        payload = mp4(1280, 720, tag=11)
        copy.write_bytes(payload)
        uploaded = self.project.add("same.mp4", lambda path: path.write_bytes(payload))
        self.assertEqual(uploaded["folder"], "swords")
        result = self.project.delete_clips([uploaded["id"]])
        self.assertEqual(result["kept"], [])
        self.assertFalse(copy.exists())
        self.assertFalse(any(self.folder.rglob("*.mp4")))

    def test_upload_matching_footage_keeps_the_set_folder(self):
        footage = self.folder / "footage" / "flcl"
        footage.mkdir(parents=True)
        source = footage / "clip.mp4"
        payload = mp4(1280, 720, tag=21)
        source.write_bytes(payload)
        uploaded = self.project.add("clip.mp4", lambda path: path.write_bytes(payload))
        self.assertEqual(uploaded["folder"], "flcl")
        self.assertEqual(Path(self.project.clips[uploaded["id"]].path).resolve(), source.resolve())
        self.assertFalse((self.folder / "uploads").exists() and any((self.folder / "uploads").glob("*.mp4")))

    def test_ready_upload_copies_regroup_under_footage_sets(self):
        footage = self.folder / "footage" / "cyberpunk_edgerunners"
        footage.mkdir(parents=True)
        source = footage / "edgerunners.mp4"
        payload = mp4(854, 480, frames=48, tag=22)
        source.write_bytes(payload)
        copied = self.folder / "work" / "session" / "media" / "copied.mp4"
        copied.parent.mkdir(parents=True)
        copied.write_bytes(payload)
        root = self.folder / "library"
        ident = "cyber01"
        (root / ident).mkdir(parents=True)
        library.save(root, {"clips": {ident: {
            "id": ident, "schema": 4, "source": str(copied.resolve()),
            "name": "edgerunners.mp4", "prepared": str(copied.resolve()),
            "description": "a neon street",
            "width": 854, "height": 480, "frames": 48, "fps": 24, "motion": 4,
            "size": copied.stat().st_size, "fingerprint": library.fingerprint(copied),
        }}})
        self.project.library = root
        with patch.object(library, "describe_clip", side_effect=AssertionError("regenerated")):
            result = self.project.load_ready()
        self.assertEqual(len(result["clips"]), 1)
        self.assertEqual(result["clips"][0]["folder"], "cyberpunk_edgerunners")
        stored = library.load(root)["clips"][ident]
        self.assertEqual(Path(stored["source"]).resolve(), source.resolve())

    def test_missing_upload_duplicates_are_dropped(self):
        footage = self.folder / "footage" / "yutapon_cubes"
        footage.mkdir(parents=True)
        source = footage / "250758.mp4"
        payload = mp4(854, 480, frames=48, tag=24)
        source.write_bytes(payload)
        root = self.folder / "library"
        live = "live01"
        ghost = "ghost01"
        (root / live).mkdir(parents=True)
        (root / ghost).mkdir(parents=True)
        missing = self.folder / "work" / "old" / "media" / "gone.mp4"
        library.save(root, {"clips": {
            live: {
                "id": live, "schema": 4, "source": str(source.resolve()),
                "name": "250758.mp4", "prepared": str(source.resolve()),
                "description": "cubes", "width": 854, "height": 480,
                "frames": 48, "fps": 24, "motion": 4,
                "size": source.stat().st_size, "fingerprint": library.fingerprint(source),
            },
            ghost: {
                "id": ghost, "schema": 4, "source": str(missing),
                "name": "gone.mp4", "prepared": str(missing),
                "description": "cubes", "width": 854, "height": 480,
                "frames": 48, "fps": 24, "motion": 4,
                "size": source.stat().st_size,
            },
        }})
        self.project.library = root
        result = self.project.load_ready()
        self.assertEqual(len(result["clips"]), 1)
        self.assertEqual(result["clips"][0]["folder"], "yutapon_cubes")
        self.assertNotIn(ghost, library.load(root)["clips"])
        self.assertFalse(any("missing file" in item for item in result["issues"]))

    def test_still_retries_when_ffmpeg_writes_nothing(self):
        from src.editor import eye
        source = self.folder / "clip.mp4"
        source.write_bytes(mp4(1280, 720, tag=23))
        dest = self.folder / "still.jpg"
        calls = {"n": 0}

        def fake_run(argv, **_kwargs):
            calls["n"] += 1
            if calls["n"] > 1:
                Path(argv[-1]).write_bytes(b"jpeg-bytes")

        with patch.object(eye, "ffmpeg_run", side_effect=fake_run), \
                patch.object(eye, "inspect_mp4", side_effect=ValueError("no")):
            eye.still("ffmpeg", source, 1.05, dest)
        self.assertTrue(dest.is_file())
        self.assertGreater(calls["n"], 1)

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


class EmbeddingFlowTest(unittest.TestCase):
    def test_shared_tags_and_closer_frames_score_lower(self):
        from src.editor.embed import cosine, join_similarity, mark_distinctive, select_handles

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
        self.assertGreater(
            join_similarity({"clip": 1, "start": 0.6, "dur": 0.4}, {"clip": 2, "start": 0.4, "dur": 0.4}, [left, close, far]),
            join_similarity({"clip": 1, "start": 0.6, "dur": 0.4}, {"clip": 3, "start": 0.4, "dur": 0.4}, [left, close, far]),
        )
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

    def test_complete_shot_body_skips_reencode(self):
        from src.editor import render as render_mod

        self.assertTrue(render_mod._slice_is_complete(0, 48, 48))
        self.assertFalse(render_mod._slice_is_complete(2, 46, 48))
        self.assertFalse(render_mod._slice_is_complete(0, 40, 48))

        calls = []

        def fake_run(args, timeout=600):
            calls.append(list(args))

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            shots = [folder / "shot-000.mp4", folder / "shot-001.mp4"]
            for path in shots:
                path.write_bytes(b"mp4")
            cuts = [
                {"kind": "cut", "name": "cut", "take_r": 0, "take_l": 0, "out_frames": 0},
                {"kind": "cut", "name": "cut", "take_r": 0, "take_l": 0, "out_frames": 0},
            ]
            with patch.object(render_mod, "run", side_effect=fake_run):
                segments, temps, frames = render_mod._stitch_timeline(
                    shots, cuts, [24, 24], [0, 0], [24, 24], folder)
            self.assertEqual(segments, shots)
            self.assertEqual(temps, [])
            self.assertEqual(frames, [24, 24])
            self.assertEqual(calls, [])

            cuts[1] = {"kind": "overlap", "name": "whip_left", "take_r": 2, "take_l": 2, "out_frames": 4}
            with patch.object(render_mod, "run", side_effect=fake_run), \
                 patch.object(render_mod.transitions, "render_bridge", return_value=None):
                segments, temps, frames = render_mod._stitch_timeline(
                    shots, cuts, [24, 24], [0, 0], [24, 24], folder)
            self.assertEqual(len(temps), 3)
            self.assertTrue(all(path.name.startswith("_body_") or path.name.startswith("_bridge_")
                                for path in temps))
            self.assertGreaterEqual(len(calls), 2)
            self.assertTrue(all("trim=start_frame=" in " ".join(call) for call in calls))

    def test_release_track_samples_drops_motion_arrays(self):
        from src.editor.director import release_track_samples

        tracks = [{"clip": 1, "samples": [{"t": 0.0}], "card": {"handles": []}},
                  {"clip": 2, "motion": [{"t": 0.1}]}]
        release_track_samples(tracks)
        self.assertNotIn("samples", tracks[0])
        self.assertNotIn("motion", tracks[1])
        self.assertEqual(tracks[0]["card"]["handles"], [])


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

        self.assertEqual(watch_mod.STORY, 3)
        with tempfile.TemporaryDirectory(dir=ROOT) as legacy_tmp:
            from src.editor import library as lib_mod
            legacy_clip = Path(legacy_tmp) / "legacy.mp4"
            legacy_clip.write_bytes(b"mp4-data")
            clip_dir = Path(legacy_tmp) / "cache" / "c1"
            clip_dir.mkdir(parents=True, exist_ok=True)
            legacy_story = {
                "schema": 2,
                "size": legacy_clip.stat().st_size,
                "moments": [{"id": "m1", "t": 0.0, "end": 2.0, "action": "walk", "mood": "calm", "tags": ["walk"]}],
            }
            (clip_dir / "story.json").write_text(json.dumps(legacy_story), encoding="utf-8")
            with (patch.object(watch_mod, "DEFAULT", Path(legacy_tmp) / "cache"),
                  patch.object(watch_mod, "lookup", return_value={"id": "c1"})):
                self.assertIsNone(watch_mod.load_story(legacy_clip, allow_legacy=False))
                loaded = watch_mod.load_story(legacy_clip, allow_legacy=True)
                self.assertIsNotNone(loaded)
                self.assertEqual(loaded["moments"][0]["id"], "m1")
            _ = lib_mod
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


def _check_balanced_graph(test_case, graph, expected_inputs=("0:v",), expected_output="out"):
    """Verify balanced FFmpeg filter_complex pad routing with pure stdlib parsing."""
    import re
    produced = {}
    consumed = {}
    chains = [c.strip() for c in graph.split(";") if c.strip()]
    test_case.assertTrue(chains, "filter_complex graph must not be empty")
    for chain in chains:
        m_in = re.match(r"^((?:\[[^\]]+\])+)", chain)
        if m_in:
            for lbl in re.findall(r"\[([^\]]+)\]", m_in.group(1)):
                consumed[lbl] = consumed.get(lbl, 0) + 1
        m_out = re.search(r"((?:\[[^\]]+\])+)$", chain)
        if m_out:
            for lbl in re.findall(r"\[([^\]]+)\]", m_out.group(1)):
                produced[lbl] = produced.get(lbl, 0) + 1
    for inp in expected_inputs:
        test_case.assertGreaterEqual(consumed.get(inp, 0), 1, f"Missing input [{inp}] in graph: {graph}")
    test_case.assertEqual(produced.get(expected_output, 0), 1, f"Output [{expected_output}] must be produced once: {graph}")
    for lbl, count in produced.items():
        if lbl == expected_output:
            continue
        test_case.assertEqual(count, 1, f"Intermediate pad [{lbl}] produced {count} times: {graph}")
        test_case.assertEqual(consumed.get(lbl, 0), 1, f"Intermediate pad [{lbl}] consumed {consumed.get(lbl, 0)} times: {graph}")
    for lbl, count in consumed.items():
        if lbl in expected_inputs:
            continue
        test_case.assertEqual(produced.get(lbl, 0), 1, f"Consumed pad [{lbl}] was not produced once: {graph}")


class MicroRhythmAudioTest(unittest.TestCase):
    """Phase 1: 4-band snares, risers/breaths, pulse envelopes, and phrase tagging."""

    def test_snares_recall_and_kick_separation_120bpm(self):
        duration = 16  # >= 15s required by audio.analyze
        rate = audio.RATE
        pcm = array("f", [0.0]) * (duration * rate)
        beat_step = 0.5  # 120 BPM
        kick_times = []
        snare_times = []
        # Deterministic pseudo-noise for realistic snare snap in snare_mid + high_air.
        seed = 123456789
        for i in range(int(duration / beat_step)):
            start = round(i * beat_step * rate)
            if i % 2 == 0:
                kick_times.append(i * beat_step)
                for k in range(850):
                    if start + k >= len(pcm):
                        break
                    pcm[start + k] += 0.92 * math.sin(2.0 * math.pi * 65.0 * k / rate) * math.exp(-k / 190.0)
            else:
                snare_times.append(i * beat_step)
                for k in range(720):
                    if start + k >= len(pcm):
                        break
                    seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
                    noise = (seed / 0x80000000) - 1.0
                    env = math.exp(-k / 140.0)
                    tone = 0.35 * math.sin(2.0 * math.pi * 1500.0 * k / rate)
                    pcm[start + k] += 0.85 * env * (0.65 * noise + tone)

        info = audio.analyze(pcm)
        detected_snares = [t for t, _s in info["snares"]]
        hits = sum(1 for st in snare_times if any(abs(ds - st) <= 0.035 for ds in detected_snares))
        recall = hits / len(snare_times)
        self.assertGreaterEqual(recall, 0.85, f"Snare recall {recall:.2%} too low: {detected_snares}")
        # Verify snares are distinguished from kick-only beats (beats 1 & 3).
        kick_false_pos = sum(1 for ds in detected_snares if any(abs(ds - kt) <= 0.030 for kt in kick_times))
        self.assertLessEqual(kick_false_pos, 1, f"Kicks misclassified as snares: {detected_snares}")

    def test_detect_risers_and_breaths_crescendo_gap_drop(self):
        # 12.0s at 10 ms hop: floor (0-4s), crescendo (4-7.65s), 0.35s silence gap (7.65-8.0s), brickwall drop (8-12s).
        n = 1200
        energy = [0.05] * n
        high_air = [0.03] * n
        low_mid = [0.04] * n
        for i in range(400, 765):
            u = (i - 400) / 365.0
            energy[i] = 0.08 + 0.62 * u
            high_air[i] = 0.04 + 0.58 * u
            low_mid[i] = 0.06 + 0.44 * u
        for i in range(765, 800):
            energy[i] = 0.005
            high_air[i] = 0.002
            low_mid[i] = 0.003
        for i in range(800, n):
            energy[i] = 0.85
            high_air[i] = 0.55
            low_mid[i] = 0.65

        risers = audio.detect_risers_and_breaths(energy, high_air, low_mid, drops=[(8.0, 0.95)], hop_s=0.01)
        self.assertEqual(len(risers), 1)
        r = risers[0]
        self.assertAlmostEqual(r["drop"], 8.0, places=2)
        self.assertIsNotNone(r["breath_start"])
        self.assertIsNotNone(r["breath_end"])
        self.assertLessEqual(abs(r["breath_start"] - 7.65), 0.05)
        self.assertLessEqual(abs(r["breath_end"] - 8.00), 0.05)
        self.assertLess(r["start"], r["breath_start"])
        self.assertGreater(r["breath_depth"], 0.80)

    def test_pulse_envelope_and_segment_phrases_riser_tagging(self):
        beats = [(round(i * 0.5, 2), 0.2 if i * 0.5 < 8.0 else 0.7, 0.8 if i % 2 == 0 else 0.5) for i in range(32)]
        kicks = [(round(i * 1.0, 2), 0.85) for i in range(16)]
        snares = [(round(i * 1.0 + 0.5, 2), 0.80) for i in range(15)]
        downs = [round(i * 2.0, 2) for i in range(8)]
        drops = [(8.0, 0.95)]
        risers = [{
            "start": 4.2, "drop": 8.0,
            "breath_start": 7.65, "breath_end": 8.0,
            "breath_depth": 0.95, "strength": 0.9,
        }]
        analyzed = {"beats": beats, "kicks": kicks, "snares": snares, "drops": drops, "risers": risers}

        duration = 12.5
        env = audio.pulse_envelope(analyzed, start=1.0, duration=duration, fps=24)
        expected_frames = round(duration * 24)
        self.assertEqual(env["frames"], expected_frames)
        for key in ("bass_pulse", "snare_pulse", "energy_curve"):
            vals = env[key]
            self.assertEqual(len(vals), expected_frames)
            self.assertTrue(all(0.0 <= v <= 1.0 for v in vals), f"{key} out of [0, 1]")

        phrases = audio.segment_phrases(beats, 0.0, 16.0, kicks=kicks, downbeats=downs, drops=drops, risers=risers, snares=snares)
        tagged = [ph for ph in phrases if ph.get("has_riser")]
        self.assertTrue(tagged, f"Expected a phrase tagged has_riser=True: {phrases}")
        self.assertEqual(tagged[0]["breath_window"], [7.65, 8.0])

    def test_user_cut_markers_become_phrase_boundaries(self):
        from src.editor.audio import section_cuts, segment_phrases

        beats = [(round(i * 0.5, 2), 0.28, 0.7) for i in range(60)]
        kicks = [(round(i * 0.5, 2), 0.7) for i in range(60)]
        downs = [round(i * 2.0, 2) for i in range(15)]
        self.assertEqual(section_cuts([4.0, 11.5, 22.0], 0.0, 30.0), [4.0, 11.5, 22.0])
        self.assertEqual(section_cuts([14.0, 21.5, 32.0], 10.0, 30.0), [4.0, 11.5, 22.0])
        phrases = segment_phrases(beats, 0.0, 30.0, kicks, downs, cuts=[4.0, 11.5, 22.0])
        bounds = [ph["start"] for ph in phrases] + [phrases[-1]["end"]]
        self.assertEqual(bounds, [0.0, 4.0, 11.5, 22.0, 30.0])


class ForegroundFlowPerceptionTest(unittest.TestCase):
    """Phase 2: camera zoom/roll, fg_grid_cost, eoh_cost, portal cues, and legacy offline loads."""

    @staticmethod
    def _textured_luma(w=64, h=36, scale=1.0, angle=0.0):
        cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
        ca, sa = math.cos(-angle), math.sin(-angle)
        buf = bytearray(w * h)
        for y in range(h):
            dy = (y - cy) / scale
            for x in range(w):
                dx = (x - cx) / scale
                sx = cx + dx * ca - dy * sa
                sy = cy + dx * sa + dy * ca
                v = (
                    128.0
                    + 55.0 * math.sin(sx * 0.55) * math.cos(sy * 0.55)
                    + 40.0 * math.sin((sx + sy) * 0.35)
                    + 25.0 * math.cos((sx - 0.7 * sy) * 0.80)
                )
                buf[y * w + x] = max(0, min(255, int(round(v))))
        return bytes(buf)

    def test_split_motion_zoom_and_roll_signs(self):
        from src.editor.eye import split_motion

        base = self._textured_luma(scale=1.0, angle=0.0)
        zoom_in = self._textured_luma(scale=1.18, angle=0.0)
        zoom_out = self._textured_luma(scale=0.84, angle=0.0)
        roll_cw = self._textured_luma(scale=1.0, angle=0.14)
        roll_ccw = self._textured_luma(scale=1.0, angle=-0.14)

        _, cam_in, _ = split_motion(None, None, search=6, width=64, height=36, prev_luma=base, curr_luma=zoom_in)
        _, cam_out, _ = split_motion(None, None, search=6, width=64, height=36, prev_luma=base, curr_luma=zoom_out)
        _, cam_cw, _ = split_motion(None, None, search=6, width=64, height=36, prev_luma=base, curr_luma=roll_cw)
        _, cam_ccw, _ = split_motion(None, None, search=6, width=64, height=36, prev_luma=base, curr_luma=roll_ccw)

        self.assertGreater(cam_in["zoom"], 0.0, cam_in)
        self.assertLess(cam_out["zoom"], 0.0, cam_out)
        self.assertGreater(cam_cw["roll"], 0.0, cam_cw)
        self.assertLess(cam_ccw["roll"], 0.0, cam_ccw)

    def test_fg_grid_cost_and_eoh_cost_discrimination(self):
        from src.editor.eye import eoh_cost, fg_grid_cost

        def make_grid(active_cells, cell_val):
            grid = [[0, 0, 0, 0] for _ in range(12)]
            for idx in active_cells:
                grid[idx] = list(cell_val)
            return grid

        # 4x3 grid: right columns = (2,3,6,7,10,11), bottom row = (8,9,10,11).
        orange_right = make_grid((3, 7, 11), [80, 1, 3, 5])
        red_orange_right = make_grid((3, 7, 11), [78, 0, 3, 5])
        blue_bottom = make_grid((8, 9, 10, 11), [80, 8, 3, 4])

        low_fg = fg_grid_cost(orange_right, red_orange_right)
        high_fg = fg_grid_cost(orange_right, blue_bottom)
        self.assertLess(low_fg, 0.20)
        self.assertGreater(high_fg, 0.65)
        self.assertLess(low_fg * 3.0, high_fg)

        diag_slash = [0.0, 0.05, 0.70, 0.15, 0.0, 0.0, 0.05, 0.05]
        diag_beam = [0.0, 0.08, 0.65, 0.18, 0.02, 0.0, 0.04, 0.03]
        horiz_bar = [0.75, 0.05, 0.0, 0.0, 0.0, 0.0, 0.05, 0.15]

        low_eoh = eoh_cost(diag_slash, diag_beam)
        high_eoh = eoh_cost(diag_slash, horiz_bar)
        self.assertLess(low_eoh, 0.10)
        self.assertGreater(high_eoh, 0.80)

    def test_detect_portal_cues_expanding_circle_vs_fade_to_black(self):
        from src.editor.handles import _portal_metrics, detect_portal_cues

        w, h = 64, 36
        samples = []
        radii = [4.0, 5.5, 7.0, 8.5, 10.0, 11.5, 13.0, 14.5]
        for idx, rad in enumerate(radii):
            buf = bytearray([155] * (w * h))
            cx, cy = 32.0, 18.0
            for y in range(h):
                for x in range(w):
                    if (x - cx) ** 2 + (y - cy) ** 2 <= rad * rad:
                        buf[y * w + x] = 8
            pm = _portal_metrics(bytes(buf), w, h)
            y_mean = sum(buf) / len(buf)
            samples.append({"t": round(idx * 0.15, 2), "hold": False, "look": {"y": y_mean, **pm}})

        cues = detect_portal_cues(samples, 1.2)
        dark_cues = [c for c in cues if c["kind"] == "dark_portal"]
        self.assertTrue(dark_cues, f"Expected dark_portal cue, got {cues}")
        self.assertGreaterEqual(dark_cues[0]["score"], 0.70)

        fade_samples = []
        for idx, lum in enumerate([160, 120, 80, 40, 18, 10, 4, 0]):
            buf = bytes([lum] * (w * h))
            pm = _portal_metrics(buf, w, h)
            fade_samples.append({"t": round(idx * 0.15, 2), "hold": False, "look": {"y": float(lum), **pm}})
        self.assertEqual(detect_portal_cues(fade_samples, 1.2), [])

    def test_legacy_motion_schema9_and_story_schema2_load_offline(self):
        from src.editor import director as dir_mod, watch as watch_mod

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            base = Path(tmp)
            clip = base / "clip.mp4"
            clip.write_bytes(b"video-bytes")
            cache_dir = base / "cache" / "id9"
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / "motion.json").write_text(json.dumps({
                "schema": 9,
                "size": clip.stat().st_size,
                "samples": [{"t": 0.0, "look": {"y": 100}, "move": {"dx": 0, "dy": 0, "mag": 5, "sad": 1}}],
            }), encoding="utf-8")
            (cache_dir / "story.json").write_text(json.dumps({
                "schema": 2,
                "size": clip.stat().st_size,
                "moments": [{"id": "m1", "t": 0.0, "end": 1.5, "action": "dash", "mood": "tense", "tags": ["action"]}],
            }), encoding="utf-8")

            with (patch.object(dir_mod, "DEFAULT", base / "cache"),
                  patch.object(dir_mod, "lookup", return_value={"id": "id9"}),
                  patch.object(watch_mod, "DEFAULT", base / "cache"),
                  patch.object(watch_mod, "lookup", return_value={"id": "id9"})):
                motion = dir_mod.load_motion(clip)
                self.assertIsNotNone(motion)
                self.assertEqual(len(motion), 1)
                self.assertIsNone(watch_mod.load_story(clip, allow_legacy=False))
                story = watch_mod.load_story(clip, allow_legacy=True)
                self.assertIsNotNone(story)
                self.assertEqual(story["moments"][0]["id"], "m1")


class VelocityEngineTest(unittest.TestCase):
    """Phase 3: C1 monotonic splines, apex locking, setpts compilation, and XML keyframes."""

    def test_all_five_curves_monotonic_conserved_and_bounded(self):
        from src.editor import velocity as vel

        slot_dur = 2.4
        curves = [
            vel.whip_u_curve(slot_dur, target_avg=1.15, depth=0.45, min_rate=0.42, max_rate=3.40),
            vel.apex_lock_ramp(slot_dur, 2.75, 1.10, 1.25, hold_speed=0.58, min_rate=0.40, max_rate=3.50),
            vel.beat_pulse_ramp(slot_dur, target_avg=1.10, beat_offsets=(0.5, 1.0, 1.5, 2.0), min_rate=0.50, max_rate=2.80),
            vel.riser_accel(slot_dur, target_avg=1.25, min_rate=0.55, max_rate=3.30),
            vel.dramatic_slowmo_drop(slot_dur, target_avg=1.05, drop_offset=0.90, min_rate=0.42, max_rate=3.20),
        ]
        for curve in curves:
            name = curve["preset"]
            lo, hi = curve["min_rate"], curve["max_rate"]
            src_dur = curve["src_dur"]
            # Exact integral conservation.
            self.assertLess(abs(vel.eval_src(curve, slot_dur) - src_dur), 0.005, name)
            self.assertLess(abs(curve["points"][-1][1] - src_dur), 0.005, name)
            # Strictly monotonic & bounded instantaneous speed.
            prev_s = -1.0
            for k in range(61):
                t = slot_dur * k / 60.0
                s = vel.eval_src(curve, t)
                v = vel.eval_speed(curve, t)
                self.assertGreater(s, prev_s, f"{name} not strictly monotonic at t={t}")
                self.assertGreaterEqual(v, lo - 1e-6, f"{name} speed below min_rate at t={t}: {v}")
                self.assertLessEqual(v, hi + 1e-6, f"{name} speed above max_rate at t={t}: {v}")
                prev_s = s

    def test_apex_lock_ramp_hits_target_with_slowmo_hold(self):
        from src.editor import velocity as vel

        curve = vel.apex_lock_ramp(3.0, 3.2, 1.15, 1.60, hold_speed=0.58)
        self.assertLessEqual(abs(vel.eval_src(curve, 1.60) - 1.15), 0.02)
        self.assertLessEqual(vel.eval_speed(curve, 1.60), 0.78)

    def test_compile_setpts_and_resolve_keyframes_monotonic(self):
        from src.editor import velocity as vel

        curve = vel.whip_u_curve(2.4, target_avg=1.15, depth=0.45)
        expr = vel.compile_setpts(curve, slot_seconds=2.4)
        self.assertTrue(expr.startswith("setpts='((") and expr.endswith(")/TB)'"))
        self.assertIn("if(gte((PTS-STARTPTS)*TB,", expr)
        self.assertNotIn("if(lt((PTS-STARTPTS)*TB,", expr)
        long_curve = vel.whip_u_curve(5.0, target_avg=1.15, depth=0.45)
        long_expr = vel.compile_setpts(long_curve, slot_seconds=5.0)
        self.assertGreater(long_expr.count("if("), 96)
        self.assertEqual(long_expr.count("if(gte("), long_expr.count("if("))
        dense = vel._dense_hermite_points(curve, slot_seconds=2.4)
        prev_t = -1.0
        for frame in range(0, 59):
            src_t = vel.eval_src(curve, min(2.4, frame / 24.0))
            mapped = None
            for (t0, s0), (t1, s1) in zip(dense, dense[1:]):
                if src_t < s1 or (t1 == dense[-1][0] and src_t <= s1 + 1e-9):
                    rate = (s1 - s0) / max(1e-9, t1 - t0)
                    mapped = t0 + (src_t - s0) / rate
                    break
            if mapped is None:
                mapped = dense[-1][0] + (src_t - dense[-1][1])
            self.assertGreaterEqual(mapped + 1e-6, prev_t)
            prev_t = mapped

        kfs = vel.resolve_keyframes(curve, slot_frames=58, source_in=10, clip_fps=24, timeline_fps=24)
        self.assertGreater(len(kfs), 2)
        self.assertEqual(kfs[0][0], 0)
        self.assertEqual(kfs[-1][0], 58)
        for (t0, s0), (t1, s1) in zip(kfs, kfs[1:]):
            self.assertLess(t0, t1)
            self.assertLess(s0, s1)


class TransitionPhysicsTest(unittest.TestCase):
    """Phase 4: optical/physics bridge graphs, physics pick_join, and 55 Resolve .setting presets."""

    def test_every_bridge_spec_compiles_clean_graph_and_overscan(self):
        from src.editor import transitions as tr

        for name in tr.BRIDGE_SPECS:
            bounds = tr.overscan_bounds(name, width=1920, height=1080)
            self.assertGreaterEqual(bounds["os_w"], 1920, name)
            self.assertGreaterEqual(bounds["os_h"], 1080, name)
            self.assertEqual(bounds["os_w"] % 2, 0, name)
            self.assertEqual(bounds["os_h"] % 2, 0, name)
            self.assertGreaterEqual(bounds["max_dx"], 0, name)
            self.assertGreaterEqual(bounds["max_dy"], 0, name)
            self.assertGreaterEqual(bounds["max_deg"], 0.0, name)

            graph = tr.build_bridge_graph(name, fps=24, width=1920, height=1080)
            self.assertNotIn("xfade=radial", graph, name)
            self.assertNotIn("xfade=pixelize", graph, name)
            self.assertNotIn("xfade=transition=radial", graph, name)
            self.assertNotIn("xfade=transition=pixelize", graph, name)
            self.assertNotIn("xfade=", graph, f"Unexpected xfade placeholder in {name}: {graph}")
            _check_balanced_graph(self, graph, expected_inputs=("0:v", "1:v"), expected_output="out")

    def test_physics_pick_join_selection(self):
        from src.editor.director import pick_join

        base_left = {
            "clip": 1,
            "tail": {"y": 80, "r": 80, "g": 80, "b": 80, "bg_r": 20, "bg_g": 20, "bg_b": 20, "cx": 0.2, "cy": 0.2, "contrast": 30, "blob": 0.30},
            "exit": {"dx": 0, "dy": 0, "mag": 3},
        }
        base_right = {
            "clip": 2,
            "head": {"y": 150, "r": 150, "g": 120, "b": 100, "bg_r": 150, "bg_g": 120, "bg_b": 100, "cx": 0.8, "cy": 0.8, "contrast": 35, "blob": 0.32},
            "enter": {"dx": 0, "dy": 0, "mag": 3},
        }
        quiet_mark = {"kick": False, "snare": False, "bar": False, "accent": 0.3, "drop": 0.0}

        self.assertEqual(
            pick_join("flow", base_left, base_right, quiet_mark, "", False, False, match_score=0.85),
            "match",
        )
        self.assertEqual(
            pick_join(
                "flow", base_left, base_right, quiet_mark, "", False, False,
                left_sample={"camera": {"zoom": 2.0, "roll": 0.0}},
                right_sample={"camera": {"zoom": 2.2, "roll": 0.0}},
            ),
            "whip_zoom_in",
        )
        self.assertEqual(
            pick_join(
                "flow", base_left, base_right, quiet_mark, "", False, False,
                left_sample={"camera": {"zoom": 0.0, "roll": 2.1}},
                right_sample={"camera": {"zoom": 0.0, "roll": 1.9}},
            ),
            "spin_cw",
        )
        drop_mark = {"kick": True, "snare": False, "bar": True, "accent": 0.95, "drop": 0.90}
        self.assertEqual(
            pick_join("flow", base_left, base_right, drop_mark, "", True, False, emotional=True),
            "cam_shake_soft",
        )

    def test_all_53_resolve_setting_presets_balanced(self):
        preset_files = sorted((ROOT / "resolve_presets").rglob("*.setting"))
        self.assertEqual(len(preset_files), 67, f"Expected 67 .setting presets, found {len(preset_files)}")
        for path in preset_files:
            text = path.read_text(encoding="utf-8")
            self.assertIn("GroupOperator", text, path.name)
            depth = 0
            for ch in text:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    self.assertGreaterEqual(depth, 0, f"Unbalanced '}}' in {path.name}")
            self.assertEqual(depth, 0, f"Unbalanced '{{' in {path.name}")


class MultiLayerCompositorTest(unittest.TestCase):
    """Phase 5: frame conservation, composite validation, portal gating, and V1/V2 XML."""

    def test_frame_conservation_and_all_five_composite_kinds(self):
        from src.editor import compositor as comp

        res = comp.validate_frame_conservation(48, 60, 18)
        self.assertEqual(res["pre_a"] + res["overlap"] + res["post_b"], 48 + 60 - 18)
        self.assertEqual(res["total"], 90)
        with self.assertRaises(ValueError):
            comp.validate_frame_conservation(20, 20, 25)

        self.assertEqual(len(comp.COMPOSITE_KINDS), 7)
        for kind in comp.COMPOSITE_KINDS:
            norm = comp.normalize_composite({"kind": kind, "anchor_xy": [0.4, 0.6]})
            self.assertTrue(comp.is_valid_composite(norm), kind)
            graph = comp.build_composite_graph(norm, overlap_frames=12, fps=24, width=1920, height=1080)
            _check_balanced_graph(self, graph, expected_inputs=("0:v", "1:v"), expected_output="out")

        self.assertFalse(comp.is_valid_composite({"kind": "nonexistent_kind"}))
        self.assertFalse(comp.is_valid_composite({"kind": "luma_portal_dark", "anchor_xy": [1.5, 0.5]}))

    def test_dress_portal_gate_and_30s_cap(self):
        def make_track(cid, portal_score=None, portal_kind="dark_portal"):
            samples = [{
                "t": round(i * 0.25, 2), "hold": False,
                "look": {"r": 100, "g": 100, "b": 100, "y": 110, "cx": 0.5, "cy": 0.5, "contrast": 35, "blob": 0.30},
                "move": {"dx": 0, "dy": 0, "mag": 8, "sad": 3},
            } for i in range(40)]
            card = card_from_samples(samples, 10.0)
            card["portals"] = (
                [{"kind": portal_kind, "t": 1.0, "end": 3.2, "anchor_xy": [0.5, 0.5], "score": portal_score}]
                if portal_score is not None else []
            )
            return {"clip": cid, "seconds": 10.0, "samples": samples, "path": Path(f"c{cid}.mp4"), "card": card}

        def make_plan(n_shots=8, slot=3.5):
            plan = []
            for i in range(n_shots):
                cid = i + 1
                y_val = 70 if i % 2 == 0 else 170
                cx_val = 0.25 if i % 2 == 0 else 0.75
                plan.append({
                    "start": round(i * slot, 2), "end": round((i + 1) * slot, 2),
                    "transition": "cut", "effect": "none",
                    "excerpt": {
                        "clip": cid, "start": 0.5, "dur": 2.5,
                        "head": {"y": y_val, "bg_r": y_val, "bg_g": y_val, "bg_b": y_val, "cx": cx_val, "cy": 0.5, "blob": 0.30},
                        "tail": {"y": y_val, "bg_r": y_val, "bg_g": y_val, "bg_b": y_val, "cx": cx_val, "cy": 0.5, "blob": 0.30},
                        "enter": {"dx": 2, "dy": 0, "mag": 10},
                        "exit": {"dx": 2, "dy": 0, "mag": 10},
                    },
                })
            return plan

        beats = [(round(i * 0.5, 2), 0.3, 0.7) for i in range(60)]
        # Low-confidence portals (0.50 < 0.65) must never trigger luma_portal_dark.
        low_tracks = [make_track(i, portal_score=0.50) for i in range(1, 9)]
        dressed_low = dress(make_plan(), beats, 0.0, 28.0, style="flow", tracks=low_tracks)
        self.assertFalse(any((s.get("composite") or {}).get("kind") == "luma_portal_dark" for s in dressed_low))

        # Even if every track has a verified 0.90 portal cue, cap stays <= 2 per 30s.
        hi_tracks = [make_track(i, portal_score=0.90) for i in range(1, 9)]
        dressed_hi = dress(make_plan(), beats, 0.0, 28.0, style="flow", tracks=hi_tracks)
        comp_count = sum(1 for s in dressed_hi if (s.get("composite") or {}).get("kind"))
        self.assertGreaterEqual(comp_count, 1)
        self.assertLessEqual(comp_count, 2)

    def test_xml_export_v1_only_vs_multitrack_v2(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            p1, p2, music = folder / "a.mp4", folder / "b.mp4", folder / "song.wav"
            p1.write_bytes(b"a")
            p2.write_bytes(b"b")
            music.write_bytes(b"m")
            c1, c2 = Clip(p1, 1920, 1080, 240, 24), Clip(p2, 1920, 1080, 240, 24)

            xml_v1 = folder / "v1.xml"
            export(xml_v1, [Shot(c1, 0, 48, 0, 48), Shot(c2, 48, 96, 0, 48, transition="dissolve", fade=6)], music, "V1Only")
            tree1 = ET.parse(xml_v1)
            tracks1 = tree1.findall("./sequence/media/video/track")
            self.assertEqual(len(tracks1), 1)
            self.assertEqual(tree1.findall(".//compositeMode"), [])

            xml_v2 = folder / "v2.xml"
            comp_spec = {"kind": "luma_portal_dark", "overlap_s": 0.75, "anchor_xy": [0.45, 0.55], "zoom_out_end": 2.2, "reason": "mouth"}
            export(xml_v2, [Shot(c1, 0, 48, 0, 48), Shot(c2, 48, 96, 0, 48, transition="dissolve", fade=6, composite=comp_spec)], music, "V2Comp")
            tree2 = ET.parse(xml_v2)
            tracks2 = tree2.findall("./sequence/media/video/track")
            self.assertEqual(len(tracks2), 2)
            v2_items = tracks2[1].findall("clipitem")
            self.assertEqual(len(v2_items), 1)
            self.assertIsNotNone(v2_items[0].find("compositeMode"))
            self.assertTrue(v2_items[0].findall(".//keyframe"))


class AdjustmentFinishingTest(unittest.TestCase):
    """Phase 6: adjustment look graphs, shot pre-normalization, and dynamic letterbox bars."""

    def test_all_looks_and_framings_produce_balanced_graphs(self):
        from src.editor import finishing as fin

        phrases = [
            {"start": 0.0, "end": 6.0, "role": "build", "energy": 0.30},
            {"start": 6.0, "end": 12.0, "role": "climax", "is_drop": True, "energy": 0.90},
            {"start": 12.0, "end": 18.0, "role": "outro", "energy": 0.25},
        ]
        climax = {"start": 6.0, "end": 12.0, "peak_at": 6.0}
        for look in fin.ADJUSTMENT_LOOKS:
            for framing in ("full", "cinema_235", "dynamic"):
                graph = fin.build_adjustment_graph(
                    look=look, duration=18.0, framing=framing,
                    phrases=phrases, drops=[(6.0, 0.95)], climax=climax,
                )
                _check_balanced_graph(self, graph, expected_inputs=("0:v",), expected_output="out")

    def test_shot_normalize_filter_lifts_dark_and_tames_bright(self):
        from src.editor import finishing as fin

        dark_f = fin.shot_normalize_filter({"mean_luma": 25.0, "contrast_p50": 35.0, "mean_rgb": (25, 25, 25), "luma_p10": 12.0, "luma_p90": 40.0})
        bright_f = fin.shot_normalize_filter({"mean_luma": 200.0, "contrast_p50": 60.0, "mean_rgb": (200, 200, 200), "luma_p10": 170.0, "luma_p90": 230.0})
        self.assertIn("eq=", dark_f)
        self.assertIn("gamma=", dark_f)
        self.assertTrue("brightness=" in dark_f or "colorlevels=" in dark_f)
        self.assertTrue("brightness=" in bright_f or "colorlevels=" in bright_f)
        self.assertNotEqual(dark_f, bright_f)

    def test_dynamic_letterbox_comma_free_and_narrows_on_climax(self):
        from src.editor import finishing as fin

        phrases = [
            {"start": 0.0, "end": 8.0, "role": "build", "energy": 0.3},
            {"start": 8.0, "end": 16.0, "role": "climax", "is_drop": True, "energy": 0.9},
            {"start": 16.0, "end": 24.0, "role": "outro", "energy": 0.25},
        ]
        climax = {"start": 8.0, "end": 16.0, "peak_at": 8.0}
        expr, plan = fin.letterbox_bars_expr("dynamic", 24.0, phrases=phrases, climax=climax, height=1080)
        self.assertIsInstance(expr, str)
        self.assertNotIn(",", expr)
        bar_open = eval(expr, {"__builtins__": {}}, {"t": 2.0, "abs": abs})
        bar_climax = eval(expr, {"__builtins__": {}}, {"t": 12.0, "abs": abs})
        bar_outro = eval(expr, {"__builtins__": {}}, {"t": 22.0, "abs": abs})
        self.assertGreater(bar_open, 100.0)
        self.assertLess(bar_climax, 5.0)
        self.assertGreater(bar_outro, 100.0)
        self.assertEqual(plan["mode"], "dynamic")


class CreativeDirectorAndCritiqueTest(unittest.TestCase):
    """Phase 7: local_treatment, judge.score_aesthetics separation, and polish_plan safety."""

    def _make_tracks(self, portal_score=0.88, low_portal_score=0.45):
        def tr(cid, portals, moment):
            samples = [{
                "t": round(i * 0.5, 2), "hold": False,
                "look": {"r": 120, "g": 110, "b": 130, "y": 115, "cx": 0.5, "cy": 0.5, "contrast": 36, "blob": 0.32},
                "move": {"dx": 1, "dy": 0, "mag": 12, "sad": 4},
            } for i in range(16)]
            card = card_from_samples(samples, 8.0)
            card["portals"] = portals
            return {"clip": cid, "seconds": 8.0, "samples": samples, "path": Path(f"t{cid}.mp4"), "card": card, "moments": [moment]}

        return [
            tr(1, [{"kind": "dark_portal", "t": 2.0, "end": 3.5, "anchor_xy": [0.5, 0.5], "score": portal_score}],
               {"id": "m1", "t": 0.0, "end": 6.0, "apex_t": 3.0, "action": "kiss under neon", "mood": "romantic", "tags": ["kiss", "couple"]}),
            tr(2, [{"kind": "bright_portal", "t": 1.5, "end": 2.8, "anchor_xy": [0.5, 0.5], "score": low_portal_score}],
               {"id": "m1", "t": 0.0, "end": 6.0, "apex_t": 2.5, "action": "blade slash", "mood": "intense", "tags": ["action", "slash"]}),
        ]

    def test_local_treatment_romantic_cyberpunk_and_action_sakuga(self):
        from src.editor.director import local_treatment

        tracks = self._make_tracks(portal_score=0.88, low_portal_score=0.45)
        phrases = [
            {"start": 0.0, "end": 12.0, "mode": "build", "energy": 0.2, "is_drop": False},
            {"start": 12.0, "end": 28.0, "mode": "flurry", "energy": 0.8, "is_drop": True},
        ]
        climax = {"start": 12.0, "end": 28.0, "peak_at": 12.0, "phrase_index": 1, "strength": 0.9, "source": "drop"}

        rom_brief = {"tone": "romantic", "pacing": "emotional", "acts": [{"must_include": ["c1:m1"]}]}
        rom_t = local_treatment("romantic cyberpunk neon kiss", tracks, phrases, climax, style="flow", brief=rom_brief)
        self.assertEqual(rom_t["look"], "cyberpunk_neon")
        self.assertEqual(rom_t["framing"], "dynamic")
        self.assertEqual(rom_t["velocity_style"], "dramatic_slowmo")
        sp_kinds = {sp["kind"] for sp in rom_t["set_pieces"]}
        self.assertIn("luma_portal_dark", sp_kinds)
        self.assertIn("apex_beat_lock", sp_kinds)
        self.assertNotIn("luma_portal_bright", sp_kinds)  # low-confidence 0.45 portal rejected

        act_brief = {"tone": "hype", "pacing": "kinetic", "acts": []}
        act_t = local_treatment("action sakuga blade fight cinema", tracks, phrases, climax, style="flow", brief=act_brief)
        self.assertEqual(act_t["look"], "cinema_halation")
        self.assertEqual(act_t["framing"], "cinema_235")
        self.assertEqual(act_t["velocity_style"], "kinetic_burst")
        self.assertNotIn("luma_portal_bright", {sp["kind"] for sp in act_t["set_pieces"]})

    def test_score_aesthetics_separates_crafted_vs_naive_plan(self):
        from src.editor import judge, velocity as vel

        marks = [{"t": round(i * 0.5, 2), "kick": (i % 2 == 0), "snare": (i % 2 == 1), "drop": 0.9 if i == 6 else 0.0} for i in range(18)]
        phrases = [
            {"start": 0.0, "end": 3.0, "mode": "build", "breath_window": [2.6, 3.0]},
            {"start": 3.0, "end": 9.0, "mode": "flurry", "is_drop": True},
        ]
        climax = {"start": 3.0, "end": 9.0, "peak_at": 3.0}
        tracks = [{"clip": i, "seconds": 10.0} for i in range(1, 6)]

        crafted = [
            {
                "start": 0.0, "end": 1.0, "transition": "cut", "flow": 3.0,
                "excerpt": {"clip": 1, "start": 0.0, "dur": 1.0},
                "speed": vel.riser_accel(1.0, target_avg=1.2),
            },
            {
                "start": 1.0, "end": 3.0, "transition": "whip_zoom_in", "flow": 4.0, "match_cut_score": 0.80,
                "excerpt": {"clip": 2, "start": 0.0, "dur": 2.0},
                "speed": vel.whip_u_curve(2.0, target_avg=1.1, depth=0.45),
                "composite": {"kind": "luma_portal_dark", "overlap_s": 0.6},
            },
            {
                "start": 3.0, "end": 5.5, "transition": "cam_shake_hit", "flow": 3.5, "anchor": True,
                "apex_tl": 0.0, "apex_error_ms": 10.0,
                "excerpt": {"clip": 3, "start": 0.0, "dur": 2.5},
                "speed": vel.apex_lock_ramp(2.5, 2.5, 1.0, 1.2, hold_speed=0.58),
            },
            {
                "start": 5.5, "end": 7.0, "transition": "spin_cw", "flow": 4.5, "match_cut_score": 0.72,
                "excerpt": {"clip": 4, "start": 0.0, "dur": 1.5},
                "speed": vel.beat_pulse_ramp(1.5, target_avg=1.05, beat_offsets=(0.5, 1.0)),
            },
            {
                "start": 7.0, "end": 9.0, "transition": "optical_flash", "flow": 5.0,
                "excerpt": {"clip": 5, "start": 0.0, "dur": 2.0},
                "speed": vel.dramatic_slowmo_drop(2.0, target_avg=1.0, drop_offset=0.7),
            },
        ]
        naive = [
            {"start": 0.0, "end": 1.77, "transition": "cut", "flow": 25.0, "excerpt": {"clip": 1, "start": 0.0, "dur": 1.77}, "speed": {"kind": "constant", "rate": 1.0}},
            {"start": 1.77, "end": 3.54, "transition": "dissolve", "flow": 26.0, "excerpt": {"clip": 2, "start": 0.0, "dur": 1.77}, "speed": {"kind": "constant", "rate": 1.0}},
            {"start": 3.54, "end": 5.31, "transition": "dissolve", "flow": 24.0, "anchor": True, "apex_error_ms": 400.0, "excerpt": {"clip": 3, "start": 0.0, "dur": 1.77}, "speed": {"kind": "constant", "rate": 1.0}},
            {"start": 5.31, "end": 7.08, "transition": "dissolve", "flow": 27.0, "excerpt": {"clip": 4, "start": 0.0, "dur": 1.77}, "speed": {"kind": "constant", "rate": 1.0}},
            {"start": 7.08, "end": 9.0, "transition": "dissolve", "flow": 25.0, "excerpt": {"clip": 5, "start": 0.0, "dur": 1.92}, "speed": {"kind": "constant", "rate": 1.0}},
        ]

        sc_good = judge.score_aesthetics(crafted, tracks=tracks, marks=marks, phrases=phrases, climax=climax)
        sc_bad = judge.score_aesthetics(naive, tracks=tracks, marks=marks, phrases=phrases, climax=climax)
        self.assertGreaterEqual(sc_good["total"] - sc_bad["total"], 20, f"crafted={sc_good} vs naive={sc_bad}")

    def test_polish_plan_strictly_improves_and_preserves_anchors(self):
        from src.editor.director import polish_plan
        from src.editor import velocity as vel

        tracks = [{"clip": i, "seconds": 10.0} for i in range(1, 6)]
        marks = [{"t": round(i * 0.5, 2), "kick": (i % 2 == 0), "snare": (i % 2 == 1), "drop": 0.0} for i in range(20)]
        phrases = [{"start": 0.0, "end": 10.0, "mode": "flurry"}]
        anchor_speed = vel.apex_lock_ramp(2.0, 2.0, 0.8, 1.0, hold_speed=0.58)
        anchor_shot = {
            "start": 4.0, "end": 6.0, "transition": "cam_shake_hit", "anchor": True,
            "apex_tl": 1.0, "apex_error_ms": 15.0, "flow": 6.0,
            "excerpt": {"clip": 3, "start": 1.0, "dur": 2.0},
            "speed": anchor_speed,
        }
        sabotaged = [
            {"start": 0.0, "end": 2.0, "transition": "cut", "flow": 10.0, "excerpt": {"clip": 1, "start": 0.0, "dur": 2.0}, "speed": {"kind": "constant", "rate": 1.0}},
            {"start": 2.0, "end": 4.0, "transition": "whip_left", "flow": 10.0, "excerpt": {"clip": 2, "start": 0.0, "dur": 2.0}, "speed": {"kind": "constant", "rate": 1.0}},
            dict(anchor_shot, excerpt=dict(anchor_shot["excerpt"]), speed=dict(anchor_speed)),
            {"start": 6.0, "end": 8.0, "transition": "whip_left", "flow": 10.0, "excerpt": {"clip": 4, "start": 0.0, "dur": 2.0}, "speed": {"kind": "constant", "rate": 1.0}},
            {"start": 8.0, "end": 10.0, "transition": "whip_left", "flow": 10.0, "excerpt": {"clip": 5, "start": 0.0, "dur": 2.0}, "speed": {"kind": "constant", "rate": 1.0}},
        ]

        polished, before, after = polish_plan(sabotaged, tracks, marks, phrases, max_iters=2)
        self.assertGreater(after["total"], before["total"], f"before={before} after={after}")
        anchors_after = [s for s in polished if s.get("anchor")]
        self.assertEqual(len(anchors_after), 1)
        self.assertEqual(anchors_after[0]["excerpt"], anchor_shot["excerpt"])
        self.assertEqual(anchors_after[0]["start"], anchor_shot["start"])
        self.assertEqual(anchors_after[0]["end"], anchor_shot["end"])
        self.assertEqual(anchors_after[0]["transition"], anchor_shot["transition"])
        self.assertEqual(anchors_after[0]["speed"], anchor_shot["speed"])


class ReviewFixRegressionTest(unittest.TestCase):
    def test_window_drops_are_section_relative(self):
        from src.editor.finishing import window_drops

        local = window_drops([(32.0, 0.9), (6.0, 0.8)], start=29.0, duration=15.0)
        self.assertEqual(local, [(3.0, 0.9)])

    def test_dip_bridge_keeps_incoming_head_frames(self):
        from src.editor.transitions import build_bridge_graph

        graph = build_bridge_graph("dip_black", 5, fps=24, width=1920, height=1080)
        self.assertIn("trim=start_frame=0:end_frame=", graph)
        self.assertNotIn("trim=start_frame=3:end_frame=", graph)

    def test_spline_shot_filter_keeps_blend_without_second_setpts(self):
        from src.editor.looks import shot_filter
        from src.editor.velocity import whip_u_curve

        curve = whip_u_curve(2.0, target_avg=1.0, depth=0.45)
        vf = shot_filter("none", 48, speed=curve, slot_seconds=2.0, skip_setpts=True,
                         slot_frames=48, preroll_frames=0)
        self.assertNotIn("setpts=", vf)
        self.assertTrue("minterpolate=" in vf or "tmix=" in vf)

    def test_legacy_story_does_not_invent_apex(self):
        from src.editor.watch import _normalize_legacy_story

        story = _normalize_legacy_story({
            "moments": [{"id": "m1", "t": 0.0, "end": 2.0, "action": "kiss"}],
        })
        self.assertIsNone(story["moments"][0]["apex_t"])

    def test_scattered_dark_pixels_are_not_a_portal_blob(self):
        from src.editor.handles import _portal_metrics

        width, height = 64, 36
        luma = bytearray([180] * (width * height))
        for y in range(8, 28, 3):
            for x in range(10, 54, 4):
                luma[y * width + x] = 8
        metrics = _portal_metrics(luma, width, height)
        self.assertLess(metrics["dk_in"], 0.025)

    def test_review_joins_uses_flow_pair_cost_and_match_cut_score(self):
        from src.editor import director as director_mod
        from src.editor.flow import match_cut_score, pair_cost

        tracks = [fake_track(1, 4.0), fake_track(2, 4.0)]
        clips = [
            Clip(Path("a.mp4"), 96, 24.0, 1920, 1080),
            Clip(Path("b.mp4"), 96, 24.0, 1920, 1080),
        ]
        plan = [
            {"excerpt": window(tracks[0], 0.4, 1.5), "start": 0.0, "end": 1.5, "transition": "cut"},
            {"excerpt": window(tracks[1], 0.5, 1.5), "start": 1.5, "end": 3.0, "transition": "match"},
        ]
        expected_score = pair_cost(
            tracks[0], 1.9, tracks[1], 0.5,
            out_phase="", in_phase="", left_seg=plan[0]["excerpt"], right_seg=plan[1]["excerpt"],
        )
        expected_match = match_cut_score(
            tracks[0], 1.9, tracks[1], 0.5,
            left_seg=plan[0]["excerpt"], right_seg=plan[1]["excerpt"],
        )
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            with patch.object(director_mod, "still"):
                notes_with = director_mod.review_joins("ffmpeg", clips, plan, Path(tmp) / "j1", tracks)
                notes_no = director_mod.review_joins("ffmpeg", clips, plan, Path(tmp) / "j2", None)
        self.assertEqual(len(notes_with), 1)
        self.assertAlmostEqual(notes_with[0]["score"], round(expected_score, 1), places=1)
        self.assertAlmostEqual(notes_with[0]["match_cut_score"], round(expected_match, 3), places=3)
        self.assertEqual(len(notes_no), 1)
        self.assertIn("score", notes_no[0])
        self.assertIn("match_cut_score", notes_no[0])


def make_272715_samples(seconds=62.0, fps=10):
    """Build a synthetic 62 s schema-10 sample stream mirroring 272715.mp4.

    - 0-11 s: bright red flashing/shaking close-up (blob=0.95, contrast=82,
      high raw mag=140, pinned centroid (0.50, 0.45), low camera travel, high sad oscillation).
    - 32-44 s: dark low-key architectural action (y=38, coherent camera dive +
      moving glowing orb, mag=20, strong cam.dx/cam.dy/cam.zoom and moving act_cx/act_cy).
    - 56-61 s: downward camera dive + cube explosion (cam.dy, mag=35, coherent travel).
    """
    count = max(10, int(round(seconds * fps)))
    samples = []
    empty_grid = [[0, 0, 0, 0] for _ in range(12)]
    empty_eoh = [0.125] * 8
    for i in range(count):
        t = round(i / fps, 2)
        if t < 11.0:
            # Bright red flashing/shaking close-up with oscillating luma & sad, pinned centroid.
            flash = (i % 2 == 0)
            y_val = 192 if flash else 148
            sad_val = 26.0 if flash else 14.0
            dx_osc = 1 if flash else -1
            look = {
                "r": 215, "g": 54, "b": 48, "y": y_val,
                "cx": 0.50, "cy": 0.45, "contrast": 82.0,
                "blob": 0.95, "fill": 0.88,
                "fg_cx": 0.50, "fg_cy": 0.45, "fg_fill": 0.86,
                "bg_r": 120, "bg_g": 30, "bg_b": 28,
                "act_fill": 0.60, "act_cx": 0.50, "act_cy": 0.45,
                "fg_grid": [[80, 80, 80, 80] for _ in range(12)],
                "eoh": list(empty_eoh),
                "dk_in": 0.0, "dk_all": 0.0, "dk_bdr": 0.0,
                "dk_cx": 0.5, "dk_cy": 0.5, "br_all": 0.12,
            }
            move = {"dx": dx_osc, "dy": 0, "mag": 140.0, "sad": sad_val}
            camera = {"dx": 0, "dy": 0, "mag": 0.0, "zoom": 0.0, "roll": 0.0}
            subject = {"dx": dx_osc, "dy": 0, "mag": 1.0}
        elif 32.0 <= t < 44.0:
            # Dark low-key architectural action: sweeping camera dive + moving glowing orb.
            u = (t - 32.0) / 12.0
            orb_x = round(0.22 + 0.58 * u, 3)
            orb_y = round(0.70 - 0.45 * u, 3)
            look = {
                "r": 34, "g": 38, "b": 46, "y": 38,
                "cx": orb_x, "cy": orb_y, "contrast": 36.0,
                "blob": 0.18, "fill": 0.16,
                "fg_cx": orb_x, "fg_cy": orb_y, "fg_fill": 0.14,
                "bg_r": 26, "bg_g": 28, "bg_b": 34,
                "act_fill": 0.12, "act_cx": orb_x, "act_cy": orb_y,
                "fg_grid": [list(c) for c in empty_grid],
                "eoh": [0.05, 0.25, 0.20, 0.10, 0.05, 0.15, 0.10, 0.10],
                "dk_in": 0.42, "dk_all": 0.65, "dk_bdr": 0.55,
                "dk_cx": 0.48, "dk_cy": 0.52, "br_all": 0.06,
            }
            move = {"dx": 4, "dy": 3, "mag": 20.0, "sad": 4.0}
            camera = {"dx": 4, "dy": 3, "mag": 5.0, "zoom": 1.85, "roll": 0.65}
            subject = {"dx": 5, "dy": -4, "mag": 6.4}
        elif 56.0 <= t < 61.0:
            # Downward camera dive + Yutapon cube explosion.
            u = (t - 56.0) / 5.0
            cube_x = round(0.35 + 0.30 * u, 3)
            cube_y = round(0.25 + 0.55 * u, 3)
            look = {
                "r": 92, "g": 88, "b": 82, "y": 86,
                "cx": cube_x, "cy": cube_y, "contrast": 58.0,
                "blob": 0.40, "fill": 0.38,
                "fg_cx": cube_x, "fg_cy": cube_y, "fg_fill": 0.34,
                "bg_r": 44, "bg_g": 42, "bg_b": 40,
                "act_fill": 0.30, "act_cx": cube_x, "act_cy": cube_y,
                "fg_grid": [list(c) for c in empty_grid],
                "eoh": [0.10, 0.15, 0.25, 0.15, 0.10, 0.10, 0.10, 0.05],
                "dk_in": 0.10, "dk_all": 0.22, "dk_bdr": 0.18,
                "dk_cx": 0.50, "dk_cy": 0.50, "br_all": 0.15,
            }
            move = {"dx": 1, "dy": 6, "mag": 35.0, "sad": 5.5}
            camera = {"dx": 1, "dy": 6, "mag": 6.08, "zoom": 2.20, "roll": 0.30}
            subject = {"dx": 2, "dy": 5, "mag": 5.39}
        else:
            # Calm architectural/recovery connective shots.
            look = {
                "r": 58, "g": 60, "b": 66, "y": 58,
                "cx": 0.50, "cy": 0.50, "contrast": 26.0,
                "blob": 0.26, "fill": 0.24,
                "fg_cx": 0.50, "fg_cy": 0.50, "fg_fill": 0.22,
                "bg_r": 48, "bg_g": 50, "bg_b": 54,
                "act_fill": 0.04, "act_cx": 0.50, "act_cy": 0.50,
                "fg_grid": [list(c) for c in empty_grid],
                "eoh": list(empty_eoh),
                "dk_in": 0.05, "dk_all": 0.15, "dk_bdr": 0.12,
                "dk_cx": 0.50, "dk_cy": 0.50, "br_all": 0.02,
            }
            move = {"dx": 0, "dy": 0, "mag": 5.0, "sad": 2.0}
            camera = {"dx": 0, "dy": 0, "mag": 0.0, "zoom": 0.0, "roll": 0.0}
            subject = {"dx": 0, "dy": 0, "mag": 0.0}
        samples.append({
            "t": t,
            "hold": False,
            "look": look,
            "move": move,
            "camera": camera,
            "subject": subject,
        })
    return samples


def make_272715_track(clip_id=1, seconds=62.0, fps=10):
    """Build a reusable track dict with card from ``make_272715_samples``."""
    samples = make_272715_samples(seconds=seconds, fps=fps)
    return {
        "clip": clip_id,
        "seconds": float(seconds),
        "samples": samples,
        "path": Path("272715.mp4"),
        "card": card_from_samples(samples, seconds),
    }


class FlowDiagnostic272715Test(unittest.TestCase):
    def test_fixture_builds_valid_samples_and_runs_highlight_and_local_moments(self):
        from src.editor.handles import highlight_segments

        seconds = 62.0
        track = make_272715_track(seconds=seconds)
        samples = track["samples"]
        self.assertEqual(len(samples), 620)
        self.assertEqual(samples[0]["t"], 0.0)
        self.assertGreater(samples[-1]["t"], 61.5)

        # Verify distinct diagnostic regimes in the fixture.
        early = [s for s in samples if s["t"] < 11.0]
        arch = [s for s in samples if 32.0 <= s["t"] < 44.0]
        dive = [s for s in samples if 56.0 <= s["t"] < 61.0]
        self.assertEqual(early[0]["look"]["blob"], 0.95)
        self.assertEqual(early[0]["move"]["mag"], 140.0)
        self.assertEqual(arch[0]["look"]["y"], 38)
        self.assertGreater(arch[0]["camera"]["zoom"], 1.5)
        self.assertGreater(abs(arch[-1]["look"]["act_cx"] - arch[0]["look"]["act_cx"]), 0.4)
        self.assertEqual(dive[0]["camera"]["dy"], 6)
        self.assertEqual(dive[0]["move"]["mag"], 35.0)

        # Smoke-test handles.highlight_segments and watch.local_moments without error.
        segs = highlight_segments(samples, seconds, card=track["card"])
        self.assertTrue(segs)
        for seg in segs:
            self.assertGreaterEqual(seg["in"], 0.0)
            self.assertGreater(seg["out"], seg["in"])
            self.assertLessEqual(seg["out"], seconds + 0.05)

        moments = local_moments(track)
        self.assertTrue(moments)
        for moment in moments:
            self.assertGreaterEqual(moment["t"], 0.0)
            self.assertGreater(moment["end"], moment["t"])
            self.assertGreaterEqual(moment["apex_t"], moment["t"])
            self.assertLessEqual(moment["apex_t"], moment["end"])

    def test_arch_and_dive_outrank_screaming_closeup_in_highlights_and_local_moments(self):
        from src.editor.handles import (
            classify_span,
            expressive_salience,
            frame_salience,
            highlight_segments,
            story_segments,
        )

        seconds = 62.31
        track = make_272715_track(seconds=seconds)
        samples = track["samples"]

        sal = frame_salience(samples)
        exp = expressive_salience(samples)
        early_sal = [x for x in sal if x["t"] < 10.5]
        arch_sal = [x for x in sal if 32.5 <= x["t"] < 43.5]
        dive_sal = [x for x in sal if 56.5 <= x["t"] < 60.5]
        self.assertTrue(all(x["in_place_jitter"] for x in early_sal))
        self.assertFalse(any(x["in_place_jitter"] for x in arch_sal + dive_sal))
        self.assertGreater(sum(x["coherent_travel"] for x in arch_sal) / len(arch_sal), 0.7)
        # Expressive salience stays intact on close-up emotional/dramatic frames.
        self.assertGreater(sum(x["score"] for x in exp if x["t"] < 10.5) / len(early_sal), 0.7)

        # Dark architectural moving shot must not be misclassified as a hold.
        dark_arch_samples = [{
            "t": round(i * 0.1, 2),
            "hold": False,
            "look": {"y": 32.0, "contrast": 28.0, "cx": 0.4 + 0.02 * i, "cy": 0.5, "blob": 0.18},
            "move": {"dx": 2, "dy": 1, "mag": 11.0, "sad": 2.5},
            "camera": {"dx": 2, "dy": 1, "mag": 2.24, "zoom": 1.4, "roll": 0.4},
            "subject": {"dx": 0, "dy": 0, "mag": 0.0},
        } for i in range(15)]
        tech, _, _, _ = classify_span(dark_arch_samples)
        self.assertNotIn(tech, {"hold", "reaction", "dead"})

        segs = highlight_segments(samples, seconds, card=track["card"])
        self.assertTrue(segs)
        self.assertTrue(all("in_place_jitter" in s and "coherent_travel" in s for s in segs))
        arch_segs = [s for s in segs if 31.5 <= s["in"] and s["out"] <= 44.5]
        dive_segs = [s for s in segs if 55.5 <= s["in"] and s["out"] <= 61.5]
        early_segs = [s for s in segs if s["out"] <= 11.5]
        self.assertTrue(arch_segs, f"Expected 32-44s segments in {segs}")
        self.assertTrue(dive_segs, f"Expected 56-61s segments in {segs}")
        best_early_q = max((s["quality"] for s in early_segs), default=0.0)
        self.assertGreater(max(s["quality"] for s in arch_segs), best_early_q)
        self.assertGreater(max(s["quality"] for s in dive_segs), best_early_q)

        # story_segments also carries the new motion metadata.
        story_segs = story_segments(samples, seconds, card=track["card"])
        self.assertTrue(all("in_place_jitter" in s and "coherent_travel" in s for s in story_segs))

        # local_moments covers [0..62.31s] evenly with zero >10s collapsed tail blobs.
        moments = local_moments(track)
        self.assertGreaterEqual(len(moments), 12)
        self.assertLessEqual(len(moments), 32)
        self.assertLessEqual(moments[0]["t"], 0.1)
        self.assertGreaterEqual(moments[-1]["end"], 62.0)
        self.assertTrue(all((m["end"] - m["t"]) <= 10.0 for m in moments), moments)
        arch_m = [m for m in moments if 31.0 <= m["t"] and m["end"] <= 45.5]
        dive_m = [m for m in moments if 55.5 <= m["t"] and m["end"] <= 61.5]
        early_m = [m for m in moments if m["end"] <= 11.5]
        self.assertTrue(arch_m and dive_m and early_m)
        self.assertGreater(max(m["importance"] for m in arch_m), max(m["importance"] for m in early_m))
        self.assertGreater(max(m["importance"] for m in dive_m), max(m["importance"] for m in early_m))
        self.assertGreater(max(m["intensity"] for m in arch_m), max(m["intensity"] for m in early_m))
        self.assertGreater(max(m["intensity"] for m in dive_m), max(m["intensity"] for m in early_m))

    def test_watch_clips_upgrades_local_cache_and_refreshes_collapsed_long_stories(self):
        from src.editor import watch as watch_mod
        from src.editor.edit import Clip
        from src.editor.grok import watch_prompt

        seconds = 62.31
        track = make_272715_track(seconds=seconds)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            work = Path(tmp)
            clip_path = work / "272715.mp4"
            clip_path.write_bytes(b"mp4-272715")
            clip = Clip(clip_path, 1280, 720, int(round(seconds * 24)), 24)
            track["path"] = clip_path

            cache_dir = work / "cache" / "c272715"
            cache_dir.mkdir(parents=True, exist_ok=True)
            collapsed_story = {
                "schema": 3,
                "size": clip_path.stat().st_size,
                "source": "local",
                "about": "",
                "cast": "",
                "moments": [
                    {"id": "m1", "t": 0.0, "end": 5.0, "apex_t": 2.5, "action": "yelling",
                     "mood": "dramatic", "tags": ["close_up"], "role": "payoff",
                     "importance": 0.95, "intensity": 0.95},
                    {"id": "m2", "t": 5.0, "end": 62.31, "apex_t": 13.3, "action": "payoff, holding",
                     "mood": "calm", "tags": ["scene"], "role": "payoff",
                     "importance": 0.60, "intensity": 0.20},
                ],
            }
            (cache_dir / "story.json").write_text(json.dumps(collapsed_story), encoding="utf-8")

            with (patch.object(watch_mod, "DEFAULT", work / "cache"),
                  patch.object(watch_mod, "lookup", return_value={"id": "c272715"})):
                # 1. Even without Vision (`see=None`), collapsed local story on >25s clip auto-refreshes.
                offline_stories = watch_mod.watch_clips(None, [clip], [track], work / "w1", see=None)
                self.assertEqual(len(offline_stories), 1)
                refreshed = offline_stories[0]["moments"]
                self.assertGreaterEqual(len(refreshed), 12)
                self.assertTrue(all((m["end"] - m["t"]) <= 10.0 for m in refreshed))

                # 2. Re-seed a non-collapsed local story and verify `see` upgrades it to Vision.
                (cache_dir / "story.json").write_text(json.dumps({
                    "schema": 3,
                    "size": clip_path.stat().st_size,
                    "source": "local",
                    "about": "local",
                    "cast": "",
                    "moments": refreshed,
                }), encoding="utf-8")

                seen_batches = []

                def fake_sheet(_tool, _clip, dest, stamps=None):
                    dest = Path(dest)
                    dest.mkdir(parents=True, exist_ok=True)
                    sheet = dest / "sheet.jpg"
                    sheet.write_bytes(b"jpg")
                    return sheet, list(stamps or [])

                def fake_see(images, labels):
                    seen_batches.append((len(images), labels))
                    moments = [{
                        "from_idx": f["idx"],
                        "to_idx": f["idx"],
                        "t": f["shot_start"],
                        "end": f["shot_end"],
                        "apex_t": f["t"],
                        "action": "glowing orb & building sweep",
                        "mood": "energetic",
                        "tags": ["dynamic_camera", "energy_orb"],
                        "role": "climax",
                        "importance": 0.92,
                        "intensity": 0.90,
                    } for f in labels[0]["frames"][:2]]
                    return json.dumps({"clips": [{
                        "clip": labels[0]["clip"],
                        "part": labels[0]["part"],
                        "about": "sakuga orbs and cubes",
                        "cast": "mob",
                        "moments": moments,
                    }]})

                with patch.object(watch_mod, "sheet_for", side_effect=fake_sheet):
                    upgraded = watch_mod.watch_clips("ffmpeg", [clip], [track], work / "w2", see=fake_see)
                self.assertTrue(seen_batches)
                self.assertEqual(upgraded[0]["source"], "vision")
                saved = json.loads((cache_dir / "story.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["source"], "vision")

        # Verify moment_stamps scales up to 48 tiles (3 sheets) on >55s multi-cut clips.
        many_cut_samples = []
        for idx in range(620):
            t = round(idx / 10.0, 2)
            scene = idx // 10
            luma_v = 45.0 if scene % 2 == 0 else 155.0
            many_cut_samples.append({
                "t": t, "hold": False,
                "look": {"r": luma_v, "g": 80.0, "b": 110.0, "y": luma_v,
                         "cx": 0.5, "cy": 0.5, "contrast": 42.0, "blob": 0.30, "fg_fill": 0.30},
                "move": {"dx": 3 if scene % 2 == 0 else 0, "dy": 0,
                         "mag": 24.0 if scene % 2 == 0 else 3.0, "sad": 4.0},
                "camera": {"dx": 2 if scene % 2 == 0 else 0, "dy": 0,
                           "mag": 2.0 if scene % 2 == 0 else 0.0, "zoom": 0.0, "roll": 0.0},
                "subject": {"dx": 2 if scene % 2 == 0 else 0, "dy": 0,
                            "mag": 2.0 if scene % 2 == 0 else 0.0},
            })
        stamps = watch_mod.moment_stamps({"clip": 9, "seconds": 62.0, "samples": many_cut_samples})
        self.assertGreater(len(stamps), 32)
        self.assertLessEqual(len(stamps), 48)

        # Verify grok.watch_prompt includes phase-1 reaction and sakuga tags/instructions.
        prompt_text = json.dumps(watch_prompt([{"clip": 1, "frames": []}]))
        for tag in ("screaming_reaction", "talking_head", "dynamic_camera", "energy_orb", "debris_cubes", "sakuga_burst"):
            self.assertIn(tag, prompt_text)

    def test_schema10_fallback_loading_and_dark_glow_tracking(self):
        from src.editor import director as dir_mod, handles as h_mod
        from src.editor.eye import SCALE_H, SCALE_W, glow_metrics

        self.assertEqual(h_mod.MOTION_SCHEMA, 11)

        # Synthetic 64x36 dark interior (y ~ 30) with bright orange orb at (0.75, 0.25).
        raw = bytearray([24, 28, 36] * (SCALE_W * SCALE_H))
        for y in range(6, 12):
            for x in range(44, 52):
                p = (y * SCALE_W + x) * 3
                raw[p], raw[p + 1], raw[p + 2] = 240, 140, 30
        glow = glow_metrics(bytes(raw), width=SCALE_W, height=SCALE_H)
        self.assertGreater(glow["br_area"], 0.01)
        self.assertGreater(glow["br_cx"], 0.65)
        self.assertLess(glow["br_cy"], 0.35)
        self.assertEqual(glow["br_hue"], 1)

        # Cached schema-10 motion.json loads cleanly with synthesized schema-11 fallbacks.
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            base = Path(tmp)
            clip = base / "schema10.mp4"
            clip.write_bytes(b"schema10-bytes")
            cache_dir = base / "cache" / "id10"
            cache_dir.mkdir(parents=True, exist_ok=True)
            schema10_samples = [
                {
                    "t": 0.0, "hold": False,
                    "look": {
                        "y": 38.0, "cx": 0.42, "cy": 0.60, "contrast": 32.0,
                        "r": 36.0, "g": 38.0, "b": 44.0, "fill": 0.16,
                        "fg_cx": 0.42, "fg_cy": 0.60, "fg_fill": 0.14,
                        "bg_r": 28.0, "bg_g": 30.0, "bg_b": 36.0,
                        "act_fill": 0.12, "act_cx": 0.42, "act_cy": 0.60,
                        "blob": 0.18, "dk_in": 0.3, "dk_all": 0.5, "dk_bdr": 0.4,
                        "dk_cx": 0.5, "dk_cy": 0.5, "br_all": 0.05,
                        "fg_grid": [[0, 0, 0, 0] for _ in range(12)],
                        "eoh": [0.125] * 8,
                    },
                    "move": {"dx": 3, "dy": 2, "mag": 22.0, "sad": 4.0},
                    "camera": {"dx": 3, "dy": 2, "mag": 3.61, "sad": 4.0, "zoom": 1.2, "roll": 0.4},
                    "subject": {"dx": 3, "dy": -1, "mag": 3.16, "sad": 0.0},
                },
                {
                    "t": 0.1, "hold": False,
                    "look": {
                        "y": 38.0, "cx": 0.48, "cy": 0.54, "contrast": 32.0,
                        "r": 36.0, "g": 38.0, "b": 44.0, "fill": 0.16,
                        "fg_cx": 0.48, "fg_cy": 0.54, "fg_fill": 0.14,
                        "bg_r": 28.0, "bg_g": 30.0, "bg_b": 36.0,
                        "act_fill": 0.12, "act_cx": 0.48, "act_cy": 0.54,
                        "blob": 0.18, "dk_in": 0.3, "dk_all": 0.5, "dk_bdr": 0.4,
                        "dk_cx": 0.5, "dk_cy": 0.5, "br_all": 0.05,
                        "fg_grid": [[0, 0, 0, 0] for _ in range(12)],
                        "eoh": [0.125] * 8,
                    },
                    "move": {"dx": 3, "dy": 2, "mag": 22.0, "sad": 4.0},
                    "camera": {"dx": 3, "dy": 2, "mag": 3.61, "sad": 4.0, "zoom": 1.2, "roll": 0.4},
                    "subject": {"dx": 3, "dy": -1, "mag": 3.16, "sad": 0.0},
                },
            ]
            (cache_dir / "motion.json").write_text(json.dumps({
                "schema": 10,
                "size": clip.stat().st_size,
                "samples": schema10_samples,
            }), encoding="utf-8")

            with (patch.object(h_mod, "DEFAULT", base / "cache"),
                  patch.object(h_mod, "lookup", return_value={"id": "id10"}),
                  patch.object(dir_mod, "DEFAULT", base / "cache"),
                  patch.object(dir_mod, "lookup", return_value={"id": "id10"})):
                loaded = h_mod.load_features(clip)
                self.assertIsNotNone(loaded)
                self.assertEqual(len(loaded), 2)
                for sample in loaded:
                    self.assertIn("rel_mag", sample["move"])
                    self.assertIn("coherence", sample["move"])
                    for key in ("br_cx", "br_cy", "br_area", "br_hue"):
                        self.assertIn(key, sample["look"])
                self.assertGreater(loaded[1]["move"]["rel_mag"], 0.4)
                self.assertGreater(loaded[1]["move"]["coherence"], 0.7)
                self.assertIsNotNone(dir_mod.load_motion(clip))


class Phase2LinkDiscoveryTest(unittest.TestCase):
    def test_extract_link_units_full_coverage_and_signatures_on_272715(self):
        from src.editor.handles import extract_link_units

        seconds = 62.0
        track = make_272715_track(seconds=seconds)
        samples = track["samples"]
        moments = [
            {
                "id": "m_orb", "t": 33.0, "end": 42.0, "apex_t": 37.5,
                "action": "glowing orb sweep", "motifs": ["energy_orb"], "tags": ["dynamic_camera"],
            },
            {
                "id": "m_hud", "t": 46.0, "end": 48.0,
                "action": "status overlay", "motifs": ["hud_screen"], "tags": ["dialogue"],
            },
        ]
        units = extract_link_units(samples, seconds, card=track["card"], moments=moments)
        self.assertGreater(len(units), 12)

        # Full timeline coverage from early footage to late footage (0..62 s).
        self.assertLessEqual(units[0]["in"], 0.2)
        self.assertGreaterEqual(units[-1]["out"], 61.0)
        arch_units = [u for u in units if 32.0 <= u["in"] and u["out"] <= 44.05]
        dive_units = [u for u in units if 56.0 <= u["in"] and u["out"] <= 61.05]
        early_units = [u for u in units if u["out"] <= 11.05]
        self.assertTrue(arch_units, "Expected atomic units in 32-44 s")
        self.assertTrue(dive_units, "Expected atomic units in 56-61 s")
        self.assertTrue(early_units, "Expected atomic units in 0-11 s")

        self.assertGreater(
            max(u["action_salience"] for u in arch_units),
            max(u["action_salience"] for u in early_units),
        )
        self.assertGreater(
            max(u["action_salience"] for u in dive_units),
            max(u["action_salience"] for u in early_units),
        )

        allowed_types = {
            "sakuga_camera", "projectile_orb", "melee_clash",
            "chase_run", "impact_burst", "closeup_motif", "reaction_hold",
        }
        sig_keys = {
            "dx", "dy", "mag", "rel_mag", "camera", "fg", "fg_grid", "eoh",
            "glow", "border_fg_ratio", "motifs", "y", "contrast", "t",
        }
        ids = []
        for u in units:
            ids.append(u["id"])
            dur = u["core_out"] - u["core_in"]
            self.assertGreaterEqual(dur, 0.50 - 1e-6)
            self.assertLessEqual(dur, 3.20 + 1e-6)
            self.assertLessEqual(u["core_in"], u["apex"] + 1e-6)
            self.assertLessEqual(u["apex"], u["core_out"] + 1e-6)
            s0, s1 = u["shot_bounds"]
            in_lo, in_hi = u["in_window"]
            out_lo, out_hi = u["out_window"]
            self.assertLessEqual(s0, in_lo + 1e-6)
            self.assertLessEqual(in_lo, u["in"] + 1e-6)
            self.assertLessEqual(u["in"], in_hi + 1e-6)
            self.assertLess(in_hi, out_lo)
            self.assertLessEqual(out_lo, u["out"] + 1e-6)
            self.assertLessEqual(u["out"], out_hi + 1e-6)
            self.assertLessEqual(out_hi, s1 + 1e-6)
            self.assertIn(u["action_type"], allowed_types)
            self.assertIsInstance(u["can_hflip"], bool)
            self.assertIsInstance(u["can_reverse"], bool)
            for sig_name in ("enter_sig", "exit_sig"):
                sig = u[sig_name]
                self.assertTrue(sig_keys.issubset(sig.keys()), f"Missing keys in {sig_name}: {sig.keys()}")
                self.assertTrue({"dx", "dy", "zoom", "roll"}.issubset(sig["camera"].keys()))
                self.assertTrue({"cx", "cy", "blob"}.issubset(sig["fg"].keys()))
                self.assertTrue({"br_cx", "br_cy", "br_area", "br_hue"}.issubset(sig["glow"].keys()))
                self.assertGreaterEqual(sig["border_fg_ratio"], 0.0)
                self.assertLessEqual(sig["border_fg_ratio"], 1.0)

        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(u["action_type"] == "reaction_hold" and not u["can_reverse"] for u in early_units))
        self.assertTrue(any(u["can_reverse"] and u["can_hflip"] for u in arch_units))
        hud_units = [u for u in units if "hud_screen" in u["enter_sig"]["motifs"]]
        self.assertTrue(hud_units)
        self.assertTrue(all(not u["can_hflip"] and not u["can_reverse"] for u in hud_units))

    def test_dense_embed_schema3_hflip_shot_bounds_and_schema2_fallback(self):
        from src.editor import embed as embed_mod

        self.assertEqual(embed_mod.EMBED_SCHEMA, 4)
        self.assertEqual(embed_mod.MODEL, "ViT-B-16/openai")

        # 1. select_handles scales past 8 on a 60 s clip (both with samples and card fallback).
        track = make_272715_track(seconds=60.0)
        unit_handles = embed_mod.select_handles(track["card"], samples=track["samples"], seconds=60.0)
        self.assertGreater(len(unit_handles), 8)
        self.assertLessEqual(len(unit_handles), 30)

        many_card_handles = [
            {"t": round(i * 1.4, 2), "role": "enter" if i % 2 == 0 else "exit"}
            for i in range(40)
        ]
        card_handles = embed_mod.select_handles({"seconds": 60.0, "dead": [], "handles": many_card_handles})
        self.assertEqual(len(card_handles), 30)

        # 2. nearest_fg_vector: 0.45 s default slack, shot_bounds clamping, hflip, schema-2 fallback.
        schema3_track = {
            "vectors": [
                {
                    "t": 2.90, "role": "exit",
                    "vector": [0.5, 0.5],
                    "fg_vector": [1.0, 0.0],
                    "fg_vector_hflip": [0.0, 1.0],
                },
                {
                    "t": 3.15, "role": "enter",
                    "vector": [0.2, 0.8],
                    "fg_vector": [0.0, 0.5],
                    "fg_vector_hflip": [0.8, 0.2],
                },
            ]
        }
        # Query at t=3.05: default slack=0.45 hits 3.15 globally, but shot_bounds=[0.0, 3.0] rejects 3.15!
        self.assertEqual(
            embed_mod.nearest_fg_vector(schema3_track, 3.05, shot_bounds=(0.0, 3.0)),
            [1.0, 0.0],
        )
        self.assertEqual(
            embed_mod.nearest_fg_vector(schema3_track, 3.05, shot_bounds=(0.0, 3.0), hflip=True),
            [0.0, 1.0],
        )
        # Shot completely outside any vector returns None.
        self.assertIsNone(
            embed_mod.nearest_fg_vector(schema3_track, 3.05, shot_bounds=(4.0, 6.0)),
        )
        # Widened 0.45 s slack succeeds at 0.40 s distance (previously failed at 0.15 s).
        self.assertEqual(
            embed_mod.nearest_fg_vector(schema3_track, 2.50, shot_bounds=(0.0, 3.0)),
            [1.0, 0.0],
        )

        # Schema-2/3 cache fallback: load_record accepts schema 2 and 3 (including legacy clip-vit-b-32)
        # while has_fresh_embedding requires schema 4 + ViT-L-14/openai.
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            base = Path(tmp)
            clip2 = base / "s2.mp4"
            clip2.write_bytes(mp4(854, 480, frames=48))
            cache2 = base / "lib" / "id2"
            cache2.mkdir(parents=True)
            (cache2 / "embed.json").write_text(json.dumps({
                "schema": 2,
                "model": "clip-vit-b-32",
                "source_size": clip2.stat().st_size,
                "handles": [
                    {"t": 0.4, "role": "enter", "vector": [0.7, 0.7], "fg_vector": [0.6, 0.8]},
                ],
            }), encoding="utf-8")

            clip3 = base / "s3.mp4"
            clip3.write_bytes(mp4(854, 480, frames=48, tag=2))
            cache3 = base / "lib" / "id3"
            cache3.mkdir(parents=True)
            (cache3 / "embed.json").write_text(json.dumps({
                "schema": 3,
                "model": "clip-vit-b-32",
                "source_size": clip3.stat().st_size,
                "handles": [
                    {
                        "t": 0.4, "role": "enter",
                        "vector": [1.0] + [0.0] * 511,
                        "fg_vector": [0.6, 0.8] + [0.0] * 510,
                        "fg_vector_hflip": [0.8, 0.6] + [0.0] * 510,
                    },
                ],
            }), encoding="utf-8")

            clip4 = base / "s4.mp4"
            clip4.write_bytes(mp4(854, 480, frames=48, tag=3))
            cache4 = base / "lib" / "id4"
            cache4.mkdir(parents=True)
            (cache4 / "embed.json").write_text(json.dumps({
                "schema": 4,
                "model": embed_mod.MODEL,
                "source_size": clip4.stat().st_size,
                "handles": [
                    {
                        "t": 0.4, "role": "enter",
                        "vector": [1.0] + [0.0] * 767,
                        "fg_vector": [0.6, 0.8] + [0.0] * 766,
                        "fg_vector_hflip": [0.8, 0.6] + [0.0] * 766,
                    },
                ],
            }), encoding="utf-8")

            def fake_lookup(p, _root=None):
                name = Path(p).name
                if name == "s2.mp4":
                    return {"id": "id2"}
                if name == "s3.mp4":
                    return {"id": "id3"}
                return {"id": "id4"}

            with patch.object(embed_mod.library, "DEFAULT", base / "lib"), \
                    patch.object(embed_mod, "lookup", side_effect=fake_lookup), \
                    patch.object(embed_mod.library, "lookup", side_effect=fake_lookup):
                rec2 = embed_mod.load_record(clip2)
                self.assertIsNotNone(rec2)
                self.assertEqual(
                    embed_mod.nearest_fg_vector(rec2, 0.5, hflip=True),
                    [0.6, 0.8],
                )
                self.assertFalse(embed_mod.has_fresh_embedding(clip2, root=base / "lib"))

                rec3 = embed_mod.load_record(clip3)
                self.assertIsNotNone(rec3)
                self.assertEqual(len(rec3["handles"][0]["fg_vector"]), 512)
                self.assertEqual(
                    embed_mod.nearest_fg_vector(rec3, 0.5, hflip=True)[:2],
                    [0.8, 0.6],
                )
                self.assertFalse(embed_mod.has_fresh_embedding(clip3, root=base / "lib"))

                rec4 = embed_mod.load_record(clip4)
                self.assertIsNotNone(rec4)
                self.assertEqual(len(rec4["handles"][0]["fg_vector"]), 768)
                self.assertEqual(
                    embed_mod.nearest_fg_vector(rec4, 0.5, hflip=True)[:2],
                    [0.8, 0.6],
                )
                self.assertTrue(embed_mod.has_fresh_embedding(clip4, root=base / "lib"))

                # Mismatched vector dimensions (legacy 512-dim vs ViT-L-14 768-dim) safely return 0.0.
                self.assertEqual(
                    embed_mod.cosine(rec3["handles"][0]["vector"], rec4["handles"][0]["vector"]),
                    0.0,
                )
                self.assertEqual(
                    embed_mod.foreground_similarity(rec3, rec4, 0.4, 0.4),
                    0.0,
                )

    def test_vit_l14_device_selection_batch_size_and_cli_device_flag(self):
        import sys
        import types
        from contextlib import nullcontext
        import encode_embeddings
        from src.editor import embed as embed_mod, limits

        created_calls = []
        moved_devices = []
        chunk_batches = []
        chunk_devices = []

        class FakeTensor:
            def __init__(self, count, device="cpu"):
                self.count = count
                self.device = device

            def to(self, dev):
                chunk_devices.append(dev)
                return FakeTensor(self.count, dev)

            def norm(self, dim=-1, keepdim=True):
                return self

            def clamp(self, min=1e-8):
                return self

            def __truediv__(self, other):
                return self

            def tolist(self):
                return [[1.0] + [0.0] * 767 for _ in range(self.count)]

        class FakeModel:
            def eval(self):
                return self

            def to(self, dev):
                moved_devices.append(dev)
                return self

            def encode_image(self, chunk):
                chunk_batches.append(chunk.count)
                return FakeTensor(chunk.count, chunk.device)

        fake_open_clip = types.SimpleNamespace(
            create_model_and_transforms=lambda arch, pretrained=None, force_quick_gelu=False: (
                created_calls.append((arch, pretrained, force_quick_gelu)) or (FakeModel(), None, lambda img: img)
            )
        )
        cuda_available = [True]
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: cuda_available[0]),
            set_num_threads=lambda n: None,
            set_num_interop_threads=lambda n: None,
            no_grad=nullcontext,
            stack=lambda items, dim=0: FakeTensor(len(items)),
        )

        class FakeImageObj:
            size = (100, 100)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def convert(self, mode):
                return self

            def crop(self, box):
                return self

            def transpose(self, flag):
                return self

        fake_pil = types.SimpleNamespace(
            Image=types.SimpleNamespace(FLIP_LEFT_RIGHT=0, open=lambda p: FakeImageObj())
        )

        with patch.dict(sys.modules, {"open_clip": fake_open_clip, "torch": fake_torch, "PIL": fake_pil, "PIL.Image": fake_pil.Image}):
            model, preprocess, torch_mod, image_cls, dev = embed_mod._load_clip("auto")
            self.assertEqual(dev, "cuda")
            self.assertEqual(created_calls[-1], ("ViT-B-16", "openai", True))
            self.assertEqual(moved_devices[-1], "cuda")

            paths = [f"f{i}.jpg" for i in range(70)]
            vecs = embed_mod._encode_images(model, preprocess, torch_mod, image_cls, paths, device=dev)
            self.assertEqual(len(vecs), 70)
            self.assertEqual(len(vecs[0]), 768)
            self.assertEqual(chunk_batches, [16, 16, 16, 16, 6])
            self.assertEqual(chunk_devices, ["cuda"] * 5)

            # CPU fallback when CUDA is unavailable (or explicitly requested).
            cuda_available[0] = False
            chunk_batches.clear()
            chunk_devices.clear()
            model, preprocess, torch_mod, image_cls, dev = embed_mod._load_clip("auto")
            self.assertEqual(dev, "cpu")
            self.assertEqual(moved_devices[-1], "cpu")
            vecs_cpu = embed_mod._encode_images(model, preprocess, torch_mod, image_cls, paths[:20], device=dev)
            self.assertEqual(len(vecs_cpu), 20)
            self.assertEqual(chunk_batches, [8, 8, 4])
            self.assertEqual(chunk_devices, [])

        # CLI --device flag arms limits with hwaccel="nvenc" for auto/gpu and "cpu" for cpu.
        for cli_device, expected_hwaccel in (("auto", "nvenc"), ("gpu", "nvenc"), ("cpu", "cpu")):
            with patch.object(sys, "argv", ["encode_embeddings.py", "--files", "clip.mp4", "--child", "--json", "--device", cli_device]), \
                 patch.object(limits, "arm") as arm_mock, \
                 patch.object(limits, "banner", return_value="ok"), \
                 patch.object(encode_embeddings.media, "ffmpeg", return_value="ffmpeg"), \
                 patch.object(encode_embeddings, "encode_clips", return_value={"clips": 1, "encoded": 1}) as enc_mock, \
                 patch("builtins.print"):
                encode_embeddings.main()
            arm_mock.assert_called_once_with(encode=True, claim_instance=False, hwaccel=expected_hwaccel)
            self.assertEqual(enc_mock.call_args.kwargs["device"], cli_device)

    def test_build_link_graph_topk_sliding_refinement_and_speed(self):
        import time
        from src.editor.flow import build_link_graph
        from src.editor.handles import extract_link_units

        def make_sig(dx, dy, mag, cx=0.5, cy=0.5, blob=0.35, t=0.0):
            return {
                "dx": dx, "dy": dy, "mag": mag, "rel_mag": mag / 50.0,
                "camera": {"dx": dx, "dy": dy, "zoom": 0.0, "roll": 0.0},
                "fg": {"cx": cx, "cy": cy, "blob": blob},
                "fg_grid": [[0, 0, 0, 0] for _ in range(12)],
                "eoh": [0.125] * 8,
                "glow": {"br_cx": 0.5, "br_cy": 0.5, "br_area": 0.0, "br_hue": 0},
                "border_fg_ratio": 0.0,
                "motifs": [],
                "y": 70.0,
                "contrast": 35.0,
                "t": t,
            }

        # Boundary sliding test: at unit A out=1.80, motion goes UP-RIGHT (poor match to B's LEFT-DOWN
        # or shifted framing), whereas at 2.00 (+0.20s inside out_window) A aligns cleanly with B!
        unit_a = {
            "id": "u0", "clip": 1,
            "in": 0.4, "out": 1.8, "core_in": 0.4, "core_out": 1.8, "apex": 1.0,
            "shot_bounds": [0.0, 2.5],
            "in_window": [0.05, 0.75], "out_window": [1.45, 2.15],
            "enter_sig": make_sig(4, 0, 18, t=0.4),
            "exit_sig": make_sig(-2, 4, 14, cx=0.25, cy=0.75, blob=0.32, t=1.8),
            "action_type": "melee_clash", "can_hflip": True, "can_reverse": True,
        }
        unit_b = {
            "id": "u0", "clip": 2,
            "in": 0.5, "out": 1.9, "core_in": 0.5, "core_out": 1.9, "apex": 1.1,
            "shot_bounds": [0.0, 3.0],
            "in_window": [0.15, 0.85], "out_window": [1.55, 2.25],
            "enter_sig": make_sig(5, 0, 22, cx=0.60, cy=0.50, blob=0.35, t=0.5),
            "exit_sig": make_sig(5, 0, 22, cx=0.60, cy=0.50, blob=0.35, t=1.9),
            "action_type": "melee_clash", "can_hflip": True, "can_reverse": True,
        }
        unit_c = {
            "id": "u0", "clip": 3,
            "in": 0.5, "out": 1.9, "core_in": 0.5, "core_out": 1.9, "apex": 1.1,
            "shot_bounds": [0.0, 3.0],
            "in_window": [0.15, 0.85], "out_window": [1.55, 2.25],
            "enter_sig": make_sig(-5, 0, 22, cx=0.10, cy=0.90, blob=0.80, t=0.5),
            "exit_sig": make_sig(-5, 0, 22, cx=0.10, cy=0.90, blob=0.80, t=1.9),
            "action_type": "reaction_hold", "can_hflip": True, "can_reverse": False,
        }

        track1_samples = [
            {"t": 1.6, "hold": False, "look": {"y": 70, "cx": 0.25, "cy": 0.75, "blob": 0.32, "contrast": 35},
             "move": {"dx": -2, "dy": 4, "mag": 14}, "subject": {"dx": -2, "dy": 4, "mag": 4}},
            {"t": 1.8, "hold": False, "look": {"y": 70, "cx": 0.25, "cy": 0.75, "blob": 0.32, "contrast": 35},
             "move": {"dx": -2, "dy": 4, "mag": 14}, "subject": {"dx": -2, "dy": 4, "mag": 4}},
            {"t": 2.0, "hold": False, "look": {"y": 70, "cx": 0.60, "cy": 0.50, "blob": 0.35, "contrast": 35},
             "move": {"dx": 5, "dy": 0, "mag": 22}, "subject": {"dx": 5, "dy": 0, "mag": 5}},
        ]
        track2_samples = [
            {"t": 0.3, "hold": False, "look": {"y": 70, "cx": 0.60, "cy": 0.50, "blob": 0.35, "contrast": 35},
             "move": {"dx": 5, "dy": 0, "mag": 22}, "subject": {"dx": 5, "dy": 0, "mag": 5}},
            {"t": 0.5, "hold": False, "look": {"y": 70, "cx": 0.60, "cy": 0.50, "blob": 0.35, "contrast": 35},
             "move": {"dx": 5, "dy": 0, "mag": 22}, "subject": {"dx": 5, "dy": 0, "mag": 5}},
        ]
        tracks = [
            {"clip": 1, "seconds": 2.5, "samples": track1_samples},
            {"clip": 2, "seconds": 3.0, "samples": track2_samples},
            {"clip": 3, "seconds": 3.0, "samples": []},
        ]

        unslid = build_link_graph([unit_a, unit_b, unit_c], tracks=None, top_k=2)
        slid = build_link_graph([unit_a, unit_b, unit_c], tracks=tracks, top_k=2)
        edges = slid["1:u0"]
        self.assertEqual(len(edges), 2)
        self.assertEqual(edges[0]["target"], "2:u0")
        self.assertLessEqual(edges[0]["cost"], edges[1]["cost"])
        self.assertEqual(edges[0]["slide_out"], 2.0)
        self.assertLess(edges[0]["cost"], unslid["1:u0"][0]["cost"] - 15.0)
        for edge in edges:
            self.assertTrue({"target", "cost", "link_kind", "match_score", "slide_out", "slide_in"}.issubset(edge.keys()))

        # Benchmark on 25-clip pool (25 clips x 6 units = 150 units) -> strictly < 350 ms.
        base_samples = make_272715_samples(seconds=12.0, fps=10)
        base_units = extract_link_units(base_samples, 12.0)[:6]
        pool_units = {}
        pool_tracks = []
        for cid in range(1, 26):
            pool_units[cid] = [dict(u, clip=cid) for u in base_units]
            pool_tracks.append({"clip": cid, "seconds": 12.0, "samples": base_samples})

        t0 = time.perf_counter()
        graph = build_link_graph(pool_units, tracks=pool_tracks, top_k=12)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(len(graph), sum(len(v) for v in pool_units.values()))
        self.assertTrue(all(len(v) == 12 for v in graph.values()))
        self.assertLess(elapsed_ms, 350.0, f"build_link_graph took {elapsed_ms:.1f} ms")


class Phase3TransformsTest(unittest.TestCase):
    def _make_sig(self, dx=0.0, dy=0.0, mag=0.0, cx=0.5, cy=0.5, blob=0.35,
                  cam_dx=0.0, cam_dy=0.0, zoom=0.0, roll=0.0,
                  grid=None, eoh=None, glow=None, motifs=(), t=0.0):
        return {
            "dx": dx, "dy": dy, "mag": mag, "rel_mag": round(mag / 50.0, 4),
            "camera": {"dx": cam_dx, "dy": cam_dy, "zoom": zoom, "roll": roll},
            "fg": {"cx": cx, "cy": cy, "blob": blob},
            "fg_grid": grid if grid is not None else [[0, 0, 0, 0] for _ in range(12)],
            "eoh": eoh if eoh is not None else [0.125] * 8,
            "glow": glow if glow is not None else {"br_cx": 0.5, "br_cy": 0.5, "br_area": 0.0, "br_hue": 0},
            "border_fg_ratio": 0.0,
            "motifs": list(motifs),
            "y": 70.0,
            "contrast": 35.0,
            "t": t,
        }

    def test_o1_symmetry_hflip_vflip_reverse_and_eye_eoh_parity(self):
        import math
        from src.editor import eye as eye_mod
        from src.editor.flow import (
            transform_feat_hflip,
            transform_feat_vflip,
            transform_unit_reverse,
        )

        # Verify eye.py exact EOH & fg_grid parity against real flipped synthetic frames.
        w, h = eye_mod.SCALE_W, eye_mod.SCALE_H
        lum = bytearray(w * h)
        raw = bytearray(w * h * 3)
        mask = bytearray(w * h)
        for y in range(h):
            for x in range(w):
                val = max(0, min(255, int(128 + 100 * math.sin(0.27 * x + 0.51 * y))))
                lum[y * w + x] = val
                p = (y * w + x) * 3
                if x < w // 3 and y < h // 3:
                    raw[p], raw[p + 1], raw[p + 2] = 240, 60, 40
                    mask[y * w + x] = 1
                else:
                    raw[p], raw[p + 1], raw[p + 2] = 20, 20, 20

        lum_h, lum_v = bytearray(w * h), bytearray(w * h)
        raw_h, raw_v = bytearray(w * h * 3), bytearray(w * h * 3)
        mask_h, mask_v = bytearray(w * h), bytearray(w * h)
        for y in range(h):
            for x in range(w):
                src_i = y * w + x
                hi = y * w + (w - 1 - x)
                vi = (h - 1 - y) * w + x
                lum_h[hi] = lum[src_i]
                lum_v[vi] = lum[src_i]
                mask_h[hi] = mask[src_i]
                mask_v[vi] = mask[src_i]
                raw_h[hi * 3:hi * 3 + 3] = raw[src_i * 3:src_i * 3 + 3]
                raw_v[vi * 3:vi * 3 + 3] = raw[src_i * 3:src_i * 3 + 3]

        e0 = eye_mod.edge_orientation_hist(lum)
        eh = eye_mod.edge_orientation_hist(lum_h)
        ev = eye_mod.edge_orientation_hist(lum_v)
        g0 = eye_mod.fg_grid(raw, mask=mask)
        gh = eye_mod.fg_grid(raw_h, mask=mask_h)
        gv = eye_mod.fg_grid(raw_v, mask=mask_v)

        sig = {
            "dx": 6.5, "dy": -3.0, "mag": 18.0,
            "cx": 0.25, "fg_cx": 0.28, "act_cx": 0.30, "br_cx": 0.22,
            "cy": 0.35, "fg_cy": 0.38, "act_cy": 0.40, "br_cy": 0.32,
            "camera": {"dx": 2.0, "dy": -1.5, "zoom": 0.8, "roll": 1.25},
            "fg": {"cx": 0.28, "cy": 0.38, "blob": 0.34},
            "glow": {"br_cx": 0.22, "br_cy": 0.32, "br_area": 0.05, "br_hue": 1},
            "fg_grid": g0,
            "eoh": e0,
            "fg_vector": [1.0, 0.0, 0.0],
            "fg_vector_hflip": [0.0, 1.0, 0.0],
        }

        h1 = transform_feat_hflip(sig)
        self.assertEqual(h1["dx"], -6.5)
        self.assertEqual(h1["camera"]["dx"], -2.0)
        self.assertEqual(h1["camera"]["roll"], -1.25)
        self.assertAlmostEqual(h1["cx"], 0.75)
        self.assertAlmostEqual(h1["fg_cx"], 0.72)
        self.assertAlmostEqual(h1["act_cx"], 0.70)
        self.assertAlmostEqual(h1["br_cx"], 0.78)
        self.assertAlmostEqual(h1["fg"]["cx"], 0.72)
        self.assertAlmostEqual(h1["glow"]["br_cx"], 0.78)
        self.assertEqual(h1["fg_grid"], gh)
        self.assertGreater(eye_mod.cosine_vec(h1["eoh"], eh), 0.999)
        self.assertEqual(h1["fg_vector"], [0.0, 1.0, 0.0])
        self.assertEqual(transform_feat_hflip(h1), sig)

        v1 = transform_feat_vflip(sig)
        self.assertEqual(v1["dy"], 3.0)
        self.assertEqual(v1["camera"]["dy"], 1.5)
        self.assertEqual(v1["camera"]["roll"], -1.25)
        self.assertAlmostEqual(v1["cy"], 0.65)
        self.assertAlmostEqual(v1["fg_cy"], 0.62)
        self.assertAlmostEqual(v1["act_cy"], 0.60)
        self.assertAlmostEqual(v1["br_cy"], 0.68)
        self.assertAlmostEqual(v1["fg"]["cy"], 0.62)
        self.assertAlmostEqual(v1["glow"]["br_cy"], 0.68)
        self.assertEqual(v1["fg_grid"], gv)
        self.assertGreater(eye_mod.cosine_vec(v1["eoh"], ev), 0.999)
        self.assertEqual(transform_feat_vflip(v1), sig)

        # Tuple symmetry as well.
        tup = ({"dx": 5.0, "dy": -2.0, "mag": 12.0}, 12.0, 0.3, 0.25, 0.4,
               {"dx": 1.0, "dy": -0.5, "roll": 0.9}, False, [1.0, 0.0], g0, e0)
        self.assertEqual(transform_feat_hflip(transform_feat_hflip(tup)), tup)
        self.assertEqual(transform_feat_vflip(transform_feat_vflip(tup)), tup)

        # Unit reverse symmetry + gating (can_reverse=False or > 2.2s rejected).
        unit_ok = {
            "id": "u1", "in": 0.2, "out": 1.9, "can_reverse": True,
            "enter_sig": self._make_sig(dx=4.0, dy=-2.0, mag=14.0, cam_dx=1.5, cam_dy=-0.5, zoom=0.4, roll=0.7, t=0.2),
            "exit_sig": self._make_sig(dx=-6.0, dy=3.0, mag=18.0, cam_dx=-2.0, cam_dy=1.0, zoom=-0.8, roll=-1.1, t=1.9),
        }
        rev = transform_unit_reverse(unit_ok)
        self.assertIsNotNone(rev)
        self.assertEqual(rev["enter_sig"]["dx"], 6.0)
        self.assertEqual(rev["enter_sig"]["dy"], -3.0)
        self.assertEqual(rev["enter_sig"]["camera"], {"dx": 2.0, "dy": -1.0, "zoom": 0.8, "roll": 1.1})
        self.assertEqual(rev["exit_sig"]["dx"], -4.0)
        self.assertEqual(transform_unit_reverse(rev), unit_ok)
        self.assertIsNone(transform_unit_reverse(dict(unit_ok, can_reverse=False)))
        self.assertIsNone(transform_unit_reverse(dict(unit_ok, out=2.6)))  # 2.4 s > 2.2 s

    def test_hflip_slash_and_bounce_or_reverse_opposing_swing_and_link_graph(self):
        from src.editor.flow import best_transform_for_pair, build_link_graph

        # 1. Rightward slash into leftward slash drops cost by >= 25 with hflip=True.
        grid_left_slash = [
            [80, 1, 3, 6], [20, 1, 3, 6], [0, 0, 0, 0], [0, 0, 0, 0],
            [0, 0, 0, 0], [80, 1, 3, 6], [20, 1, 3, 6], [0, 0, 0, 0],
            [0, 0, 0, 0], [0, 0, 0, 0], [20, 1, 3, 6], [80, 1, 3, 6],
        ]
        grid_right_slash = [
            [0, 0, 0, 0], [0, 0, 0, 0], [20, 1, 3, 6], [80, 1, 3, 6],
            [0, 0, 0, 0], [20, 1, 3, 6], [80, 1, 3, 6], [0, 0, 0, 0],
            [80, 1, 3, 6], [20, 1, 3, 6], [0, 0, 0, 0], [0, 0, 0, 0],
        ]
        eoh_r = [0.0, 0.0, 0.9, 0.1, 0.0, 0.0, 0.0, 0.0]
        eoh_l = [0.0, 0.0, 0.0, 0.0, 0.1, 0.9, 0.0, 0.0]

        slash_a = {
            "id": "u0", "clip": 1, "in": 0.2, "out": 1.6, "shot_bounds": [0.0, 2.0],
            "in_window": [0.1, 0.4], "out_window": [1.4, 1.8],
            "action_type": "melee_clash", "can_hflip": True, "can_reverse": False,
            "enter_sig": self._make_sig(dx=8.0, dy=0.0, mag=20.0, cx=0.75, cy=0.5, blob=0.35, t=0.2),
            "exit_sig": self._make_sig(
                dx=10.0, dy=0.0, mag=22.0, cx=0.78, cy=0.5, blob=0.35,
                cam_dx=4.0, roll=1.2, grid=grid_right_slash, eoh=eoh_r, t=1.6,
            ),
        }
        slash_b = {
            "id": "u0", "clip": 2, "in": 0.3, "out": 1.7, "shot_bounds": [0.0, 2.0],
            "in_window": [0.2, 0.5], "out_window": [1.5, 1.8],
            "action_type": "melee_clash", "can_hflip": True, "can_reverse": False,
            "enter_sig": self._make_sig(
                dx=-10.0, dy=0.0, mag=22.0, cx=0.22, cy=0.5, blob=0.35,
                cam_dx=-4.0, roll=-1.2, grid=grid_left_slash, eoh=eoh_l, t=0.3,
            ),
            "exit_sig": self._make_sig(dx=-8.0, dy=0.0, mag=20.0, cx=0.20, cy=0.5, blob=0.35, t=1.7),
        }

        tx, metrics = best_transform_for_pair(slash_a, slash_b, None, None)
        self.assertEqual(tx, {"hflip": True})
        self.assertGreaterEqual(metrics["transform_lift"], 25.0)
        self.assertLessEqual(metrics["cost"], metrics["base_cost"] - 25.0)

        graph = build_link_graph([slash_a, slash_b], top_k=4)
        edge = graph["1:u0"][0]
        self.assertEqual(edge["transform"], {"hflip": True})
        self.assertGreaterEqual(edge["transform_lift"], 25.0)

        # 2. Opposing hand swing drops cost by >= 20 with bounce_tail (or reverse).
        swing_a = {
            "id": "u0", "clip": 1, "in": 0.2, "out": 1.6, "shot_bounds": [0.0, 2.0],
            "action_type": "melee_clash", "can_hflip": False, "can_reverse": True,
            "enter_sig": self._make_sig(dx=6.0, dy=0.0, mag=16.0, cx=0.5, cy=0.5, blob=0.4, t=0.2),
            "exit_sig": self._make_sig(dx=18.0, dy=0.0, mag=20.0, cx=0.5, cy=0.5, blob=0.4, cam_dx=3.0, t=1.6),
        }
        swing_b = {
            "id": "u0", "clip": 2, "in": 0.3, "out": 3.0, "shot_bounds": [0.0, 3.2],
            "action_type": "melee_clash", "can_hflip": False, "can_reverse": False,
            "enter_sig": self._make_sig(dx=-18.0, dy=0.0, mag=20.0, cx=0.5, cy=0.5, blob=0.4, cam_dx=-3.0, t=0.3),
            "exit_sig": self._make_sig(dx=-12.0, dy=0.0, mag=16.0, cx=0.5, cy=0.5, blob=0.4, t=3.0),
        }
        tx_b, metrics_b = best_transform_for_pair(swing_a, swing_b, None, None)
        self.assertIsInstance(tx_b, dict)
        self.assertIn("bounce_tail_s", tx_b)
        self.assertGreaterEqual(tx_b["bounce_tail_s"], 0.25)
        self.assertLessEqual(tx_b["bounce_tail_s"], 0.42)
        self.assertGreaterEqual(metrics_b["transform_lift"], 20.0)

        # And when left doesn't bounce but short right unit can reverse:
        swing_a_nobounce = dict(swing_a, can_reverse=False, action_type="closeup_motif")
        swing_b_rev = {
            "id": "u0", "clip": 2, "in": 0.3, "out": 1.8, "shot_bounds": [0.0, 2.0],
            "action_type": "melee_clash", "can_hflip": False, "can_reverse": True,
            "enter_sig": self._make_sig(dx=-18.0, dy=0.0, mag=20.0, cx=0.5, cy=0.5, blob=0.4, t=0.3),
            "exit_sig": self._make_sig(dx=-18.0, dy=0.0, mag=20.0, cx=0.5, cy=0.5, blob=0.4, cam_dx=-3.0, t=1.8),
        }
        tx_r, metrics_r = best_transform_for_pair(swing_a_nobounce, swing_b_rev, None, None)
        self.assertEqual(tx_r, {"reverse": True})
        self.assertGreaterEqual(metrics_r["transform_lift"], 20.0)

        # vflip is strictly gated to falling/dive/abstract.
        fall_b = {
            "id": "u0", "clip": 2, "in": 0.2, "out": 2.8, "action_type": "sakuga_camera",
            "can_hflip": False, "can_reverse": False, "motifs": ["falling"],
            "enter_sig": self._make_sig(dx=0.0, dy=-12.0, mag=16.0, cx=0.5, cy=0.25, blob=0.35, t=0.2),
            "exit_sig": self._make_sig(dx=0.0, dy=-12.0, mag=16.0, cx=0.5, cy=0.25, blob=0.35, t=2.8),
        }
        fall_a = {
            "id": "u0", "clip": 1, "in": 0.2, "out": 2.8, "action_type": "sakuga_camera",
            "can_hflip": False, "can_reverse": False,
            "enter_sig": self._make_sig(dx=0.0, dy=12.0, mag=16.0, cx=0.5, cy=0.75, blob=0.35, t=0.2),
            "exit_sig": self._make_sig(dx=0.0, dy=12.0, mag=16.0, cx=0.5, cy=0.75, blob=0.35, t=2.8),
        }
        tx_v, metrics_v = best_transform_for_pair(fall_a, fall_b, None, None)
        self.assertEqual(tx_v, {"vflip": True})
        self.assertGreater(metrics_v["transform_lift"], 0.0)
        tx_no_v, _ = best_transform_for_pair(fall_a, dict(fall_b, motifs=[]), None, None)
        self.assertIsNone(tx_no_v)

    def test_solve_reframe_aligns_shifted_glow_and_subject_edge_safe(self):
        from src.editor.flow import solve_reframe

        sig_a = self._make_sig(
            dx=4.0, dy=0.0, mag=14.0, cx=0.42, cy=0.48, blob=0.32,
            glow={"br_cx": 0.42, "br_cy": 0.48, "br_area": 0.06, "br_hue": 2},
            motifs=("energy_orb",), t=1.2,
        )
        sig_b = self._make_sig(
            dx=4.0, dy=0.0, mag=14.0, cx=0.56, cy=0.55, blob=0.24,
            glow={"br_cx": 0.56, "br_cy": 0.55, "br_area": 0.05, "br_hue": 2},
            motifs=("energy_orb",), t=0.4,
        )
        res = solve_reframe(sig_a, sig_b, out_motifs=("energy_orb",), in_motifs=("energy_orb",))
        self.assertIsNotNone(res)
        tx, aligned = res
        s = tx["reframe_scale"]
        rx = tx["reframe_x"]
        ry = tx["reframe_y"]
        self.assertGreater(s, 1.0)
        self.assertLessEqual(s, 1.38)
        half = 0.5 / s
        self.assertGreaterEqual(rx, half - 1e-6)
        self.assertLessEqual(rx, 1.0 - half + 1e-6)
        self.assertGreaterEqual(ry, half - 1e-6)
        self.assertLessEqual(ry, 1.0 - half + 1e-6)
        self.assertAlmostEqual(aligned["glow"]["br_cx"], 0.42, places=2)
        self.assertAlmostEqual(aligned["glow"]["br_cy"], 0.48, places=2)
        self.assertAlmostEqual(aligned["fg"]["cx"], 0.42, places=2)
        self.assertAlmostEqual(aligned["fg"]["cy"], 0.48, places=2)

        # Low-similarity pair must NOT trigger reframe.
        low_b = self._make_sig(dx=-8.0, dy=8.0, mag=20.0, cx=0.75, cy=0.75, blob=0.70, t=0.4)
        self.assertIsNone(solve_reframe(sig_a, low_b))

    def test_velocity_bounce_tail_curve_forward_apex_reverse(self):
        from src.editor import velocity

        curve = velocity.bounce_tail_curve(slot_dur=1.20, src_dur=1.50, bounce_s=0.35, fps=24.0)
        self.assertEqual(curve["kind"], "bounce_tail")
        self.assertAlmostEqual(curve["bounce_s"], 0.35, places=3)
        self.assertAlmostEqual(curve["split_t"], 0.85, places=3)
        self.assertGreater(curve["forward_span"], 0.5)
        self.assertGreater(curve["reverse_tail_span"], 0.2)
        self.assertLessEqual(curve["reverse_tail_span"], curve["forward_span"])

        # Forward phase increases monotonically to apex and decelerates smoothly to 0 at split_t.
        prev_s = -1.0
        for step in range(1, 17):
            t = (step / 16.0) * curve["split_t"]
            s = velocity.eval_src(curve, t)
            self.assertGreater(s, prev_s)
            prev_s = s
        self.assertAlmostEqual(velocity.eval_speed(curve, curve["split_t"]), 0.0, places=5)
        self.assertAlmostEqual(velocity.eval_src(curve, curve["split_t"]), curve["forward_span"], places=4)

        # Reverse tail whips backward into the cut.
        self.assertLess(velocity.eval_speed(curve, 1.15), -0.5)
        self.assertLess(velocity.eval_src(curve, 1.20), curve["forward_span"] - 0.15)
        self.assertGreaterEqual(velocity.eval_src(curve, 1.20), 0.0)

        kfs = curve["resolve_keyframes"]
        self.assertGreaterEqual(len(kfs), 5)
        src_vals = [sf for _tf, sf in kfs]
        peak_idx = src_vals.index(max(src_vals))
        self.assertGreater(peak_idx, 0)
        self.assertLess(peak_idx, len(src_vals) - 1)
        self.assertGreater(src_vals[peak_idx], src_vals[-1])

    def test_render_transform_filters_and_real_ffmpeg_smoke(self):
        from src.editor import looks, render
        from src.editor.edit import Clip, Shot, shot_from_dict, shot_to_dict
        from src.editor.media import ffmpeg, inspect_mp4

        # 1. Shot serialization round-trip with transform.
        c = Clip(Path("clip.mp4"), 1920, 1080, 120, 24.0)
        s = Shot(c, 0, 24, 0, 24, transform={"hflip": True, "reframe_scale": 1.24, "reframe_x": 0.58, "reframe_y": 0.45})
        s2 = shot_from_dict(shot_to_dict(s))
        self.assertEqual(s2, s)

        # 2. Filter syntax checks for hflip, vflip, reframe (hold vs settle), reverse, bounce_tail.
        vf_hv = looks.shot_filter("none", 24, transform={"hflip": True, "vflip": True})
        self.assertIn("crop=1920:1080,setsar=1,fps=24,hflip,vflip", vf_hv)

        rf_short = looks.reframe_filter({"reframe_scale": 1.25, "reframe_x": 0.58, "reframe_y": 0.45}, slot_seconds=0.7)
        self.assertIn("zoompan=z='1.2500'", rf_short)
        self.assertIn("clip(iw*", rf_short)

        rf_long = looks.reframe_filter({"reframe_scale": 1.25, "reframe_x": 0.58, "reframe_y": 0.45}, slot_seconds=1.2)
        self.assertIn("1.2500-0.2500*(1-pow(1-min(1,on/11),3))", rf_long)
        self.assertIn("clip(iw*", rf_long)

        vf_rev = looks.shot_filter("none", 24, speed="fast_140", look="ember", transform={"reverse": True})
        idx_rev = vf_rev.index("trim=duration=2.500,setpts=PTS-STARTPTS,reverse,setpts=PTS-STARTPTS")
        idx_pts = vf_rev.index("setpts=(PTS-STARTPTS)/1.40000")
        idx_grade = vf_rev.index("colorbalance=")
        self.assertLess(idx_rev, idx_pts)
        self.assertLess(idx_pts, idx_grade)

        bt_graph = looks.bounce_tail_filtergraph(looks.base(), "eq=contrast=1.1", slot_frames=24, bounce_s=0.35, fps=24)
        self.assertIn("split=2[fwd_src][rev_src]", bt_graph)
        self.assertIn("trim=start_frame=0:end_frame=16", bt_graph)
        self.assertIn("trim=start_frame=8:end_frame=16,setpts=PTS-STARTPTS,reverse,setpts=PTS-STARTPTS[rev]", bt_graph)
        self.assertIn("[fwd][rev]concat=n=2:v=1:a=0,fps=24,eq=contrast=1.1[outv]", bt_graph)

        # Mocked render_shot command verification (including reverse clamp <= 2.5s and bounce_tail).
        calls = []
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            tmp_p = Path(tmp)
            clip_p = tmp_p / "src.mp4"
            clip_p.write_bytes(mp4(1920, 1080, frames=144))
            clip_obj = Clip(clip_p, 1920, 1080, 144, 24.0)
            with patch.object(render, "run", side_effect=lambda args, **_kw: calls.append(args)):
                render.render_shot(
                    [clip_obj],
                    {"excerpt": {"clip": 1, "start": 0.0, "dur": 3.0}, "start": 0.0, "end": 3.0,
                     "transform": {"reverse": True}},
                    tmp_p / "rev.mp4",
                )
                render.render_shot(
                    [clip_obj],
                    {"excerpt": {"clip": 1, "start": 0.0, "dur": 1.25}, "start": 0.0, "end": 1.25,
                     "transform": {"bounce_tail_s": 0.35}},
                    tmp_p / "bt.mp4",
                )
        rev_args = calls[0]
        t_val = float(rev_args[rev_args.index("-t") + 1])
        self.assertLessEqual(t_val, 2.5)
        bt_args = calls[1]
        self.assertIn("-filter_complex", bt_args)
        self.assertEqual(bt_args[bt_args.index("-frames:v") + 1], "30")

    def test_real_ffmpeg_transforms_smoke(self):
        from src.editor import render
        from src.editor.media import ffmpeg, inspect_mp4

        ff = ffmpeg()
        if not ff:
            self.skipTest("FFmpeg not available")
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            tmp_p = Path(tmp)
            src = tmp_p / "synthetic.mp4"
            render.run([
                "-f", "lavfi", "-i", "testsrc=duration=3.0:size=640x360:rate=24",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src),
            ])
            src_clip = inspect_mp4(src)
            cases = [
                ("hflip", 1.0, {"hflip": True}),
                ("reverse", 1.0, {"reverse": True}),
                ("bounce", 1.25, {"bounce_tail_s": 0.35}),
                ("reframe", 1.0, {"reframe_scale": 1.24, "reframe_x": 0.60, "reframe_y": 0.44}),
            ]
            for label, dur, tx in cases:
                out_mp4 = tmp_p / f"{label}.mp4"
                render.render_shot(
                    [src_clip],
                    {"excerpt": {"clip": 1, "start": 0.2, "dur": dur}, "start": 0.0, "end": dur, "transform": tx},
                    out_mp4,
                )
                rendered = inspect_mp4(out_mp4)
                self.assertEqual(rendered.frames, round(dur * 24), f"{label} frame count mismatch")

    def test_resolve_xml_exports_flips_reframe_reverse_and_bounce_tail(self):
        from xml.etree import ElementTree as ET
        from src.editor.edit import Clip, Shot
        from src.resolve.xml import export

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            tmp_p = Path(tmp)
            clip_p = tmp_p / "sample.mp4"
            clip_p.write_bytes(b"mp4")
            music_p = tmp_p / "song.wav"
            music_p.write_bytes(b"wav")
            out_xml = tmp_p / "timeline.xml"

            c = Clip(clip_p, 1920, 1080, 240, 24.0)
            shots = [
                Shot(c, 0, 24, 10, 34, transition="cut",
                     transform={"hflip": True, "reframe_scale": 1.24, "reframe_x": 0.58, "reframe_y": 0.46}),
                Shot(c, 24, 48, 40, 64, transition="cut",
                     transform={"vflip": True, "reverse": True}),
                Shot(c, 48, 78, 70, 100, transition="cut",
                     speed_preset="bounce_tail",
                     transform={"bounce_tail_s": 0.35}),
            ]
            export(out_xml, shots, music_p, "Phase3TransformTest")

            tree = ET.parse(out_xml)
            root = tree.getroot()
            self.assertEqual(root.tag, "xmeml")
            self.assertEqual(root.attrib.get("version"), "5")

            items = root.findall(".//video/track/clipitem")
            self.assertEqual(len(items), 3)

            # Shot 0: hflip + reframe Basic Motion keyframes + comments.
            c0 = items[0].findtext("comment") or ""
            self.assertIn("hflip", c0)
            self.assertIn("reframe 1.24x", c0)
            eff_names_0 = [e.findtext("name") for e in items[0].findall("./filter/effect")]
            self.assertIn("Horizontal Flip", eff_names_0)
            self.assertIn("Basic Motion", eff_names_0)
            bm0 = next(e for e in items[0].findall("./filter/effect") if e.findtext("name") == "Basic Motion")
            scale_kfs = [
                (int(k.findtext("when")), float(k.findtext("value")))
                for k in bm0.findall("./parameter[parameterid='scale']/keyframe")
            ]
            self.assertGreaterEqual(len(scale_kfs), 2)
            self.assertAlmostEqual(scale_kfs[0][1], 124.0, places=1)
            self.assertAlmostEqual(scale_kfs[-1][1], 100.0, places=1)
            center_kfs = bm0.findall("./parameter[parameterid='center']/keyframe")
            self.assertGreaterEqual(len(center_kfs), 2)

            # Shot 1: vflip + reverse=TRUE inside Time Remap.
            c1 = items[1].findtext("comment") or ""
            self.assertIn("vflip", c1)
            self.assertIn("reverse", c1)
            eff_names_1 = [e.findtext("name") for e in items[1].findall("./filter/effect")]
            self.assertIn("Vertical Flip", eff_names_1)
            tr1 = next(e for e in items[1].findall("./filter/effect") if e.findtext("effectid") == "timeremap")
            self.assertEqual(tr1.findtext("./parameter[parameterid='reverse']/value"), "TRUE")

            # Shot 2: bounce_tail forward -> backward graphdict keyframes.
            c2 = items[2].findtext("comment") or ""
            self.assertIn("bounce_tail", c2)
            tr2 = next(e for e in items[2].findall("./filter/effect") if e.findtext("effectid") == "timeremap")
            graph_vals = [
                float(k.findtext("value"))
                for k in tr2.findall("./parameter[parameterid='graphdict']/keyframe")
            ]
            self.assertGreaterEqual(len(graph_vals), 5)
            peak_idx = graph_vals.index(max(graph_vals))
            self.assertGreater(peak_idx, 0)
            self.assertLess(peak_idx, len(graph_vals) - 1)
            self.assertGreater(graph_vals[peak_idx], graph_vals[-1])


class Phase4JointFlowSearchTest(unittest.TestCase):
    @staticmethod
    def _feat(dx=0.0, dy=0.0, mag=0.0, scale=0.30, cx=0.5, cy=0.5, roll=0.0, zoom=0.0, glow=None):
        cam = {"dx": 0.0, "dy": 0.0}
        if zoom:
            cam["zoom"] = zoom
        if roll:
            cam["roll"] = roll
        sig = {
            "dx": dx, "dy": dy, "mag": mag,
            "camera": cam,
            "fg": {"cx": cx, "cy": cy, "blob": scale},
        }
        if glow is not None:
            sig["glow"] = glow
        return sig

    @staticmethod
    def _kinetic_track(clip_id, dx=4.0, dy=0.0, mag=26.0, cx=0.5, cy=0.5, blob=0.32,
                       roll=0.0, cam_dx=0.0, action_type="melee_clash", glow=None,
                       jitter=False, seconds=4.0, portals=None, motifs=()):
        samples = []
        n = int(round(seconds * 10))
        for i in range(n):
            t = round(i / 10.0, 2)
            step_cx = round(max(0.12, min(0.88, cx + (0.0 if jitter else 0.015 * (i % 8) * (1 if dx >= 0 else -1)))), 3)
            look = {
                "r": 210 if jitter else 70, "g": 55 if jitter else 95, "b": 50 if jitter else 130,
                "y": 175.0 if (jitter and i % 2 == 0) else 85.0,
                "cx": step_cx, "cy": cy, "fg_cx": step_cx, "fg_cy": cy,
                "act_cx": step_cx, "act_cy": cy,
                "blob": 0.92 if jitter else blob,
                "act_fill": 0.55 if jitter else blob,
                "contrast": 80.0 if jitter else 44.0,
            }
            if glow:
                look.update(glow)
            d_osc = (1.5 if i % 2 == 0 else -1.5) if jitter else dx
            samples.append({
                "t": t, "hold": False, "look": look,
                "move": {"dx": d_osc, "dy": dy, "mag": 140.0 if jitter else mag, "sad": 24.0 if jitter else 4.0},
                "camera": {"dx": 0.0 if jitter else cam_dx, "dy": 0.0, "mag": 0.0 if jitter else abs(cam_dx),
                           "zoom": 0.0, "roll": roll},
                "subject": {"dx": d_osc, "dy": dy, "mag": 1.0 if jitter else max(3.6, mag * 0.25)},
            })
        card = card_from_samples(samples, seconds)
        if portals:
            card["portals"] = list(portals)
        enter_sig = {
            "t": 0.1, "dx": -1.5 if jitter else dx, "dy": dy, "mag": 140.0 if jitter else mag,
            "camera": {"dx": 0.0 if jitter else cam_dx, "dy": 0.0, "zoom": 0.0, "roll": roll},
            "fg": {"cx": cx, "cy": cy, "blob": 0.92 if jitter else blob},
            "glow": glow or {"br_cx": cx, "br_cy": cy, "br_area": 0.0, "br_hue": 0},
            "motifs": list(motifs),
        }
        exit_sig = {
            "t": round(seconds - 0.2, 2), "dx": 1.5 if jitter else dx, "dy": dy, "mag": 140.0 if jitter else mag,
            "camera": {"dx": 0.0 if jitter else cam_dx, "dy": 0.0, "zoom": 0.0, "roll": roll},
            "fg": {"cx": cx, "cy": cy, "blob": 0.92 if jitter else blob},
            "glow": glow or {"br_cx": cx, "br_cy": cy, "br_area": 0.0, "br_hue": 0},
            "motifs": list(motifs),
        }
        unit = {
            "id": "u0", "clip": clip_id, "in": 0.1, "out": round(seconds - 0.2, 2),
            "core_in": 0.1, "core_out": round(seconds - 0.2, 2),
            "quality": 0.35 if jitter else 0.85,
            "action_salience": 0.35 if jitter else 0.85,
            "expressive_salience": 0.85 if jitter else 0.65,
            "in_place_jitter": jitter,
            "coherent_travel": 0.18 if jitter else 0.78,
            "action_type": "reaction_hold" if jitter else action_type,
            "can_hflip": not jitter,
            "can_reverse": (not jitter) and action_type in {"sakuga_camera", "projectile_orb", "melee_clash", "impact_burst"},
            "motifs": list(motifs),
            "enter_sig": enter_sig,
            "exit_sig": exit_sig,
        }
        return {
            "clip": clip_id, "seconds": float(seconds), "samples": samples,
            "path": Path(f"p4_{clip_id}.mp4"), "card": card, "link_units": [unit],
        }

    def test_plan_join_transition_selects_match_zoom_whip_spin_glow_portal(self):
        from src.editor.flow import plan_join_transition

        # 1. Calibrated match gate: generic scores/motifs do not fire match; CLIP >= 0.78
        # or a vision-verified high-specificity motif with tight gap/proximity does.
        tr_no_m, _, _ = plan_join_transition(
            self._feat(dx=4, mag=16, scale=0.35, cx=0.40, cy=0.44),
            self._feat(dx=4, mag=16, scale=0.35, cx=0.44, cy=0.48),
            match_score=0.78,
        )
        self.assertNotEqual(tr_no_m, "match")

        tr_score_only, _, _ = plan_join_transition(
            self._feat(dx=4, mag=16, scale=0.35, cx=0.40, cy=0.44),
            self._feat(dx=4, mag=16, scale=0.35, cx=0.44, cy=0.48),
            match_score=0.87,
            gap=0.05,
        )
        self.assertNotEqual(tr_score_only, "match")

        clip_a = self._feat(dx=4, mag=16, scale=0.35, cx=0.40, cy=0.44)
        clip_b = self._feat(dx=4, mag=16, scale=0.35, cx=0.44, cy=0.48)
        clip_a["fg_vector"] = [1.0, 0.0, 0.0]
        clip_b["fg_vector"] = [0.99, 0.05, 0.0]
        tr_m, off_m, ax_m = plan_join_transition(
            clip_a, clip_b, match_score=0.87, gap=0.05,
        )
        self.assertEqual(tr_m, "match")
        self.assertEqual(off_m, -8.0)
        self.assertAlmostEqual(ax_m[0], 0.42, places=2)
        self.assertAlmostEqual(ax_m[1], 0.46, places=2)

        tr_motif, off_motif, _ = plan_join_transition(
            self._feat(dx=4, mag=16, scale=0.35, cx=0.40, cy=0.44),
            self._feat(dx=4, mag=16, scale=0.35, cx=0.44, cy=0.48),
            match_score=0.83,
            gap=0.08,
            shared_motifs=("eyes_closeup",),
        )
        self.assertEqual(tr_motif, "match")
        self.assertEqual(off_motif, -8.0)

        # 2. Scale-in zoom link -> ("whip_zoom_in", -14.0 when gap >= 0.18, (in_fg_cx, in_fg_cy))
        tr_zi, off_zi, ax_zi = plan_join_transition(
            self._feat(dx=1, mag=6, scale=0.22, cx=0.50, cy=0.50),
            self._feat(dx=1, mag=6, scale=0.48, cx=0.38, cy=0.42),
            match_score=0.40,
            gap=0.26,
        )
        self.assertEqual(tr_zi, "whip_zoom_in")
        self.assertEqual(off_zi, -14.0)
        self.assertEqual(ax_zi, (0.38, 0.42))

        tr_zi_small, off_zi_small, _ = plan_join_transition(
            self._feat(dx=1, mag=6, scale=0.25, cx=0.50, cy=0.50),
            self._feat(dx=1, mag=6, scale=0.40, cx=0.38, cy=0.42),
            match_score=0.40,
            gap=0.15,
        )
        self.assertEqual(tr_zi_small, "whip_zoom_in")
        self.assertEqual(off_zi_small, -4.5)

        # 3. Scale-out zoom link -> ("whip_zoom_out", < 0, (out_fg_cx, out_fg_cy))
        tr_zo, off_zo, ax_zo = plan_join_transition(
            self._feat(dx=1, mag=6, scale=0.52, cx=0.62, cy=0.45),
            self._feat(dx=1, mag=6, scale=0.24, cx=0.50, cy=0.50),
            match_score=0.35,
            gap=0.28,
        )
        self.assertEqual(tr_zo, "whip_zoom_out")
        self.assertLess(off_zo, 0.0)
        self.assertEqual(ax_zo, (0.62, 0.45))

        # 4. Glow / bright-focal link -> ("glow_match", -7.0, glow_anchor_xy)
        tr_gl, off_gl, ax_gl = plan_join_transition(
            self._feat(scale=0.30, cx=0.44, cy=0.48, glow={"br_cx": 0.44, "br_cy": 0.48, "br_area": 0.06, "br_hue": 2}),
            self._feat(scale=0.32, cx=0.46, cy=0.50, glow={"br_cx": 0.46, "br_cy": 0.50, "br_area": 0.05, "br_hue": 3}),
            match_score=0.55,
        )
        self.assertEqual(tr_gl, "glow_match")
        self.assertEqual(off_gl, -7.0)
        self.assertAlmostEqual(ax_gl[0], 0.45, places=2)
        self.assertAlmostEqual(ax_gl[1], 0.49, places=2)

        # 5. Verified portal link -> ("luma_portal_dark" / "luma_portal_bright", -6.0, anchor_xy)
        tr_pd, off_pd, ax_pd = plan_join_transition(
            self._feat(scale=0.30),
            self._feat(scale=0.30),
            portals=[{"kind": "dark_portal", "score": 0.85, "anchor_xy": [0.35, 0.65]}],
        )
        self.assertEqual(tr_pd, "luma_portal_dark")
        self.assertEqual(off_pd, -6.0)
        self.assertEqual(ax_pd, (0.35, 0.65))

        tr_pb, off_pb, ax_pb = plan_join_transition(
            self._feat(scale=0.30),
            self._feat(scale=0.30),
            portals=[
                {"kind": "dark_portal", "score": 0.40, "anchor_xy": [0.2, 0.2]},  # below 0.65 ignored
                {"kind": "bright_portal", "score": 0.78, "anchor_xy": [0.60, 0.40]},
            ],
        )
        self.assertEqual(tr_pb, "luma_portal_bright")
        self.assertEqual(off_pb, -6.0)
        self.assertEqual(ax_pb, (0.60, 0.40))

        # 6. Camera roll link -> ("spin_cw" / "spin_ccw", -4.5, (0.5, 0.5))
        tr_sp, off_sp, ax_sp = plan_join_transition(
            self._feat(scale=0.30, roll=2.1),
            self._feat(scale=0.30, roll=1.8),
        )
        self.assertEqual(tr_sp, "spin_cw")
        self.assertEqual(off_sp, -4.5)
        self.assertEqual(ax_sp, (0.5, 0.5))

        tr_scw, off_scw, _ = plan_join_transition(
            self._feat(scale=0.30, roll=-1.9),
            self._feat(scale=0.30, roll=-1.5),
        )
        self.assertEqual(tr_scw, "spin_ccw")
        self.assertEqual(off_scw, -4.5)

        # 7. Directional travel link -> ("whip_*", -4.5, (0.5, 0.5))
        tr_w, off_w, ax_w = plan_join_transition(
            self._feat(dx=6.0, dy=0.0, mag=22.0, scale=0.30),
            self._feat(dx=5.5, dy=0.5, mag=20.0, scale=0.30),
        )
        self.assertEqual(tr_w, "whip_right")
        self.assertEqual(off_w, -4.5)
        self.assertEqual(ax_w, (0.5, 0.5))

    def test_flow_search_joint_transforms_budgets_kinetic_cadence_and_anti_jitter(self):
        from statistics import median
        from src.editor.flow import search

        # Build a 12-clip kinetic pool with opposite-facing dashes (hflip unlock), shifted positions (reframe),
        # scale-in close-up (whip_zoom_in), and one screaming in_place_jitter trap clip.
        tracks = [
            self._kinetic_track(1, dx=6.0, mag=28.0, cx=0.38, cy=0.50, blob=0.28, action_type="sakuga_camera", seconds=3.2),
            # Opposite dx=-6.0 & mirrored cx=0.62 -> hflip aligns cleanly into rightward momentum chain!
            self._kinetic_track(2, dx=-6.0, mag=28.0, cx=0.62, cy=0.50, blob=0.28, action_type="melee_clash", seconds=3.2),
            self._kinetic_track(3, dx=6.0, mag=30.0, cx=0.40, cy=0.50, blob=0.30, action_type="projectile_orb",
                                glow={"br_cx": 0.40, "br_cy": 0.50, "br_area": 0.05, "br_hue": 2}, seconds=3.2),
            self._kinetic_track(4, dx=-6.0, mag=29.0, cx=0.60, cy=0.50, blob=0.30, action_type="impact_burst", seconds=3.2),
            # Shifted glow/subject for reframe alignment.
            self._kinetic_track(5, dx=5.8, mag=26.0, cx=0.52, cy=0.56, blob=0.24, action_type="chase_run",
                                glow={"br_cx": 0.52, "br_cy": 0.56, "br_area": 0.05, "br_hue": 2},
                                motifs=("energy_orb",), seconds=3.2),
            # Close-up zoom-in target.
            self._kinetic_track(6, dx=5.5, mag=24.0, cx=0.44, cy=0.46, blob=0.48, action_type="closeup_motif", seconds=3.2),
            self._kinetic_track(7, dx=6.0, mag=27.0, cx=0.42, cy=0.50, blob=0.30, action_type="sakuga_camera", seconds=3.2),
            self._kinetic_track(8, dx=-6.0, mag=27.0, cx=0.58, cy=0.50, blob=0.30, action_type="melee_clash", seconds=3.2),
            self._kinetic_track(9, dx=6.0, mag=26.0, cx=0.42, cy=0.50, blob=0.30, action_type="impact_burst", seconds=3.2),
            self._kinetic_track(10, dx=5.8, mag=25.0, cx=0.42, cy=0.50, blob=0.30, action_type="projectile_orb", seconds=3.2),
            # Trap clip: high raw mag=140 screaming jitter close-up (must NOT dominate coherent units!).
            self._kinetic_track(11, jitter=True, seconds=3.2),
        ]
        # 12s energetic beat grid (build 0-2.5s -> flurry drop 2.5-12s at 130 BPM).
        beats, kicks, downs, drops = [], [], [], [(2.5, 0.90)]
        t = 0.0
        idx = 0
        while t <= 12.01:
            is_drop_zone = t >= 2.5
            e = 0.42 if is_drop_zone else 0.14
            acc = 0.92 if (is_drop_zone and idx % 2 == 0) else (0.72 if is_drop_zone else 0.40)
            beats.append((round(t, 3), e, acc))
            if is_drop_zone and idx % 2 == 0:
                kicks.append((round(t, 3), 0.90))
            if idx % 4 == 0:
                downs.append(round(t, 3))
            t += 0.4615
            idx += 1

        seqs = search(tracks, beats, 12.0, 0.0, kicks=kicks, downbeats=downs, drops=drops)
        self.assertTrue(seqs)
        plan = seqs[0]["plan"]
        self.assertGreaterEqual(len(plan), 7)

        # Every shot must persist the Phase 4 fields.
        required_keys = (
            "planned_transition", "transition_anchor_xy", "transform",
            "transform_lift", "action_type", "in_place_jitter",
            "coherent_travel", "match_cut_score",
        )
        for sh in plan:
            for k in required_keys:
                self.assertIn(k, sh, f"Missing {k} on shot {sh}")

        # Median shot length lands crisply inside 0.6-1.4 s on energetic beats.
        durs = [sh["end"] - sh["start"] for sh in plan]
        med_dur = median(durs)
        self.assertGreaterEqual(med_dur, 0.6, f"Median duration too short: {med_dur} ({durs})")
        self.assertLessEqual(med_dur, 1.4, f"Median duration too sluggish: {med_dur} ({durs})")

        # Picks hflip or reframe when it lowers flow cost.
        used_hflip_or_reframe = any(
            isinstance(sh.get("transform"), dict)
            and (sh["transform"].get("hflip") or sh["transform"].get("reframe_scale"))
            for sh in plan
        )
        self.assertTrue(used_hflip_or_reframe, f"Expected hflip/reframe in {[sh.get('transform') for sh in plan]}")
        self.assertTrue(any(float(sh.get("transform_lift") or 0.0) > 0.0 for sh in plan))

        # Transform & portal budgets honored.
        rev_count = sum(1 for sh in plan if isinstance(sh.get("transform"), dict) and sh["transform"].get("reverse"))
        bounce_count = sum(1 for sh in plan if isinstance(sh.get("transform"), dict) and sh["transform"].get("bounce_tail_s"))
        vflip_count = sum(1 for sh in plan if isinstance(sh.get("transform"), dict) and sh["transform"].get("vflip"))
        portal_count = sum(1 for sh in plan if str(sh.get("planned_transition") or "").startswith("luma_portal_"))
        self.assertLessEqual(rev_count, int(len(plan) * 0.25))
        self.assertLessEqual(bounce_count, 1)
        self.assertLessEqual(vflip_count, 1)
        self.assertLessEqual(portal_count, 1)

        # Prefers coherent action units over the in_place_jitter screaming trap clip (clip 11).
        jitter_time = sum((sh["end"] - sh["start"]) for sh in plan if sh.get("in_place_jitter") or sh["excerpt"]["clip"] == 11)
        self.assertLessEqual(jitter_time, 1.5, f"Screaming jitter trap leaked into plan: {jitter_time}s")

    def test_director_dress_honors_planned_transitions_and_preserves_emotional_mode(self):
        from src.editor.director import cut_record, dress
        from src.editor.flow import search
        from src.editor.looks import TRANSITIONS

        tracks = [
            self._kinetic_track(1, dx=6.0, mag=26.0, cx=0.38, cy=0.50, blob=0.26, action_type="sakuga_camera", seconds=3.2),
            self._kinetic_track(2, dx=6.0, mag=26.0, cx=0.40, cy=0.50, blob=0.48, action_type="closeup_motif", seconds=3.2),
            self._kinetic_track(3, dx=6.0, mag=26.0, cx=0.42, cy=0.50, blob=0.28, roll=2.2, action_type="projectile_orb", seconds=3.2),
            self._kinetic_track(4, dx=6.0, mag=26.0, cx=0.42, cy=0.50, blob=0.28, roll=2.0, action_type="melee_clash", seconds=3.2),
            self._kinetic_track(5, dx=6.0, mag=26.0, cx=0.44, cy=0.50, blob=0.30, action_type="impact_burst", seconds=3.2),
            self._kinetic_track(6, dx=-6.0, mag=26.0, cx=0.56, cy=0.50, blob=0.30, action_type="chase_run", seconds=3.2),
            self._kinetic_track(7, dx=6.0, mag=26.0, cx=0.42, cy=0.50, blob=0.30, action_type="sakuga_camera", seconds=3.2),
        ]
        beats, kicks, downs, drops = [], [], [], [(2.0, 0.9)]
        t = 0.0
        idx = 0
        while t <= 10.01:
            beats.append((round(t, 3), 0.36 if t >= 2.0 else 0.14, 0.90 if idx % 2 == 0 else 0.55))
            if idx % 2 == 0:
                kicks.append((round(t, 3), 0.88))
            if idx % 4 == 0:
                downs.append(round(t, 3))
            t += 0.5
            idx += 1

        raw_plan = search(tracks, beats, 10.0, 0.0, kicks=kicks, downbeats=downs, drops=drops)[0]["plan"]
        dressed = dress(raw_plan, beats, 0.0, 10.0, kicks=kicks, downbeats=downs, drops=drops, style="flow", tracks=tracks)

        joins = dressed[1:]
        self.assertGreaterEqual(len(joins), 4)
        preserved = 0
        for sh in joins:
            self.assertIn(sh["transition"], TRANSITIONS)
            pt = sh.get("planned_transition")
            if pt == "glow_match" and sh["transition"] in {"optical_flash", "exposure_flash"}:
                preserved += 1
            elif str(pt).startswith("luma_portal_") and (sh.get("composite") or sh["transition"] in {"blur_dissolve", "optical_flash", "dissolve"}):
                preserved += 1
            elif sh["transition"] == pt:
                preserved += 1
        ratio = preserved / len(joins)
        self.assertGreaterEqual(ratio, 0.85, f"Preserved {preserved}/{len(joins)} planned transitions: {[(s.get('planned_transition'), s.get('transition')) for s in joins]}")

        rec = cut_record(dressed, "beam", "beam")
        for cut in rec["cuts"]:
            for key in (
                "planned_transition", "transition_anchor_xy", "transform",
                "transform_lift", "action_type", "in_place_jitter",
                "coherent_travel", "match_cut_score",
            ):
                self.assertIn(key, cut)

        # Emotional mode still softens transitions and keeps emotional pacing intact.
        emo_brief = {"tone": "romantic", "pacing": "emotional", "acts": [{"start": 0.0, "end": 10.0, "arc_role": "payoff"}]}
        emo_plan = search(tracks, beats, 10.0, 0.0, kicks=kicks, downbeats=downs, drops=drops, brief=emo_brief)[0]["plan"]
        emo_dressed = dress(emo_plan, beats, 0.0, 10.0, kicks=kicks, downbeats=downs, drops=drops,
                            style="flow", tracks=tracks, brief=emo_brief)
        hard_trs = {"whip_zoom_in", "whip_zoom_out", "spin_cw", "spin_ccw", "cam_shake_hard", "cam_shake_hit", "glitch_tear"}
        for sh in emo_dressed[1:]:
            self.assertNotIn(sh["transition"], hard_trs)


class Phase5CreativeBridgesTest(unittest.TestCase):
    """Phase 5: anchor-targeted zooms, glow_match, border-safe fg_carry_wipe, split_sync & Resolve presets."""

    def test_anchor_targeted_whip_zoom_in_and_zoom_through(self):
        from src.editor import render as render_mod, transitions as tr

        for name in ("whip_zoom_in", "zoom_through"):
            graph_off = tr.bridge_filtergraph(name, fps=24, width=1920, height=1080, anchor_xy=(0.72, 0.34))
            _check_balanced_graph(self, graph_off, expected_inputs=("0:v", "1:v"), expected_output="out")
            self.assertIn("0.7200", graph_off)
            self.assertIn("0.3400", graph_off)
            self.assertIn("clip(", graph_off)
            self.assertIn("iw-iw/zoom", graph_off)
            self.assertIn("ih-ih/zoom", graph_off)

            # Out-of-range anchor is clamped safely to [0.18, 0.82].
            graph_clamped = tr.build_bridge_graph(name, fps=24, width=1920, height=1080, anchor_xy=(0.02, 0.99))
            _check_balanced_graph(self, graph_clamped, expected_inputs=("0:v", "1:v"), expected_output="out")
            self.assertIn("0.1800", graph_clamped)
            self.assertIn("0.8200", graph_clamped)

        # render._plan_cuts -> _stitch_timeline passes shot["transition_anchor_xy"] to transitions.render_bridge.
        plan = [
            {"start": 0.0, "end": 1.5, "transition": "cut", "excerpt": {"clip": 1, "start": 0.5, "dur": 1.5}},
            {"start": 1.5, "end": 3.0, "transition": "whip_zoom_in", "transition_anchor_xy": [0.72, 0.34],
             "excerpt": {"clip": 2, "start": 0.5, "dur": 1.5}},
        ]
        cuts, _preroll, _tail = render_mod._plan_cuts(plan, [36, 36])
        self.assertEqual(cuts[1]["anchor_xy"], [0.72, 0.34])
        captured = []
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            s0, s1 = folder / "shot-000.mp4", folder / "shot-001.mp4"
            s0.write_bytes(b"a")
            s1.write_bytes(b"b")
            with patch.object(render_mod, "_trim_shot_slice", side_effect=lambda src, st, cnt, dst: Path(dst)), \
                 patch.object(render_mod.transitions, "render_bridge",
                              side_effect=lambda *args, **kwargs: captured.append(kwargs.get("anchor_xy")) or 7):
                render_mod._stitch_timeline([s0, s1], cuts, [36, 36], [0, 3], [40, 39], folder)
        self.assertEqual(captured, [[0.72, 0.34]])

    def test_glow_match_registered_compiles_and_preserved_by_dress(self):
        from src.editor import looks, transitions as tr
        from src.editor.director import dress

        self.assertIn("glow_match", tr.BRIDGE_SPECS)
        self.assertIn("glow_match", looks.XFADES)
        self.assertIn("glow_match", looks.TRANSITIONS)
        self.assertEqual(looks.FUSION.get("glow_match"), "AEP Glow Match")
        self.assertGreaterEqual(tr.BRIDGE_SPECS["glow_match"]["frames"], 6)
        self.assertLessEqual(tr.BRIDGE_SPECS["glow_match"]["frames"], 8)

        graph = tr.build_bridge_graph("glow_match", fps=24, width=1920, height=1080, anchor_xy=(0.72, 0.34))
        _check_balanced_graph(self, graph, expected_inputs=("0:v", "1:v"), expected_output="out")
        self.assertIn("blend=all_mode=screen", graph)
        self.assertIn("blend=all_mode=multiply", graph)
        self.assertNotIn("geq", graph)

        plan = [
            {"start": 0.0, "end": 1.5, "transition": "cut",
             "excerpt": {"clip": 1, "start": 0.2, "dur": 1.5,
                         "head": {"y": 80, "cx": 0.5, "cy": 0.5, "blob": 0.3},
                         "tail": {"y": 80, "cx": 0.72, "cy": 0.34, "blob": 0.3},
                         "enter": {"dx": 2, "dy": 0, "mag": 10}, "exit": {"dx": 2, "dy": 0, "mag": 10}}},
            {"start": 1.5, "end": 3.0, "transition": "cut",
             "planned_transition": "glow_match", "transition_anchor_xy": [0.72, 0.34],
             "excerpt": {"clip": 2, "start": 0.2, "dur": 1.5,
                         "head": {"y": 90, "cx": 0.72, "cy": 0.34, "blob": 0.3},
                         "tail": {"y": 90, "cx": 0.5, "cy": 0.5, "blob": 0.3},
                         "enter": {"dx": 2, "dy": 0, "mag": 10}, "exit": {"dx": 2, "dy": 0, "mag": 10}}},
        ]
        beats = [(round(i * 0.5, 2), 0.35, 0.85) for i in range(8)]
        dressed = dress(plan, beats, 0.0, 3.0, style="flow")
        self.assertEqual(dressed[1]["transition"], "glow_match")
        self.assertEqual(dressed[1]["preset"], "AEP Glow Match")
        self.assertEqual(dressed[1]["transition_anchor_xy"], [0.72, 0.34])

    def test_fg_carry_wipe_strictly_gated_by_border_fg_ratio(self):
        from src.editor import compositor as comp
        from src.editor.director import dress

        # Strict border_fg_ratio < 0.15 gate.
        self.assertTrue(comp.can_fg_carry_wipe({"border_fg_ratio": 0.08, "contrast": 42.0, "blob": 0.28}))
        self.assertTrue(comp.can_fg_carry_wipe({"enter_sig": {"border_fg_ratio": 0.14}}))
        self.assertFalse(comp.can_fg_carry_wipe({"border_fg_ratio": 0.15, "contrast": 60.0, "blob": 0.28}))
        self.assertFalse(comp.can_fg_carry_wipe({"border_fg_ratio": 0.32, "contrast": 60.0, "blob": 0.28}))
        self.assertFalse(comp.can_fg_carry_wipe({"contrast": 60.0, "blob": 0.28}))  # missing border_fg_ratio -> fail-closed

        graph = comp.build_composite_graph(
            {"kind": "fg_carry_wipe", "overlap_s": 0.21, "anchor_xy": [0.5, 0.5]},
            overlap_frames=5, fps=24, width=1920, height=1080,
        )
        _check_balanced_graph(self, graph, expected_inputs=("0:v", "1:v"), expected_output="out")
        self.assertIn("blend=all_mode=difference", graph)
        self.assertIn("alphamerge", graph)
        self.assertNotIn("geq", graph)

        def make_track(cid, border_ratio):
            samples = [{
                "t": round(i * 0.25, 2), "hold": False,
                "look": {"r": 120, "g": 120, "b": 120, "y": 120, "cx": 0.5, "cy": 0.5,
                         "contrast": 52.0, "blob": 0.26, "border_fg_ratio": border_ratio},
                "move": {"dx": 1, "dy": 0, "mag": 8, "sad": 3},
            } for i in range(40)]
            card = card_from_samples(samples, 10.0)
            card["portals"] = []
            return {"clip": cid, "seconds": 10.0, "samples": samples, "path": Path(f"fg{cid}.mp4"), "card": card}

        def make_plan():
            return [
                {"start": 0.0, "end": 4.5, "transition": "cut",
                 "excerpt": {"clip": 1, "start": 0.5, "dur": 4.0,
                             "head": {"y": 70, "bg_r": 70, "bg_g": 70, "bg_b": 70, "cx": 0.25, "cy": 0.5, "blob": 0.26},
                             "tail": {"y": 70, "bg_r": 70, "bg_g": 70, "bg_b": 70, "cx": 0.25, "cy": 0.5, "blob": 0.26},
                             "enter": {"dx": 0, "dy": 0, "mag": 2}, "exit": {"dx": 0, "dy": 0, "mag": 2}}},
                {"start": 4.5, "end": 9.0, "transition": "cut",
                 "excerpt": {"clip": 2, "start": 0.5, "dur": 4.0,
                             "head": {"y": 160, "bg_r": 160, "bg_g": 160, "bg_b": 160, "cx": 0.72, "cy": 0.5, "blob": 0.26, "contrast": 52.0},
                             "tail": {"y": 160, "bg_r": 160, "bg_g": 160, "bg_b": 160, "cx": 0.72, "cy": 0.5, "blob": 0.26},
                             "enter": {"dx": 0, "dy": 0, "mag": 2}, "exit": {"dx": 0, "dy": 0, "mag": 2}}},
            ]

        beats = [(round(i * 0.5, 2), 0.25, 0.40) for i in range(20)]
        # Edge-clipped incoming subject (border_fg_ratio >= 0.15) MUST be rejected.
        clipped = dress(make_plan(), beats, 0.0, 9.0, style="flow",
                        tracks=[make_track(1, 0.08), make_track(2, 0.22)])
        self.assertIsNone(clipped[1].get("composite"))

        # Clean centered incoming subject (border_fg_ratio < 0.15) attaches fg_carry_wipe.
        clean = dress(make_plan(), beats, 0.0, 9.0, style="flow",
                      tracks=[make_track(1, 0.08), make_track(2, 0.06)])
        self.assertIsNotNone(clean[1].get("composite"))
        self.assertEqual(clean[1]["composite"]["kind"], "fg_carry_wipe")

    def test_split_sync_compiles_and_capped_at_one_per_30s(self):
        from src.editor import compositor as comp
        from src.editor.director import dress

        for direction in ("left", "right", "up", "down"):
            graph = comp.build_composite_graph(
                {"kind": "split_sync", "overlap_s": 0.70, "direction": direction},
                overlap_frames=17, fps=24, width=1920, height=1080,
            )
            _check_balanced_graph(self, graph, expected_inputs=("0:v", "1:v"), expected_output="out")
            self.assertNotIn("geq", graph)

        def make_track(cid):
            samples = [{
                "t": round(i * 0.25, 2), "hold": False,
                "look": {"r": 90, "g": 110, "b": 130, "y": 110, "cx": 0.5, "cy": 0.5,
                         "contrast": 35.0, "blob": 0.30, "border_fg_ratio": 0.25},
                "move": {"dx": 6.0, "dy": 0.0, "mag": 20.0, "sad": 4.0},
            } for i in range(28)]
            card = card_from_samples(samples, 7.0)
            card["portals"] = []
            return {"clip": cid, "seconds": 7.0, "samples": samples, "path": Path(f"ss{cid}.mp4"), "card": card}

        tracks = [make_track(i) for i in range(1, 13)]
        plan = []
        slot = 2.0
        for i in range(12):
            cid = i + 1
            y_val = 70 if i % 2 == 0 else 160
            cx_val = 0.25 if i % 2 == 0 else 0.75
            plan.append({
                "start": round(i * slot, 2), "end": round((i + 1) * slot, 2),
                "transition": "cut", "shared_motifs": ["dash"],
                "excerpt": {
                    "clip": cid, "start": 0.5, "dur": 1.8,
                    "head": {"y": y_val, "bg_r": y_val, "bg_g": y_val, "bg_b": y_val, "cx": cx_val, "cy": 0.5, "blob": 0.30},
                    "tail": {"y": y_val, "bg_r": y_val, "bg_g": y_val, "bg_b": y_val, "cx": cx_val, "cy": 0.5, "blob": 0.30},
                    "enter": {"dx": 6.0, "dy": 0.0, "mag": 20.0},
                    "exit": {"dx": 6.0, "dy": 0.0, "mag": 20.0},
                },
            })
        # High-energy flurry beats across 24s -> max 1 split_sync!
        beats = [(round(i * 0.5, 2), 0.85, 0.90) for i in range(49)]
        kicks = [(round(i * 0.5, 2), 0.90) for i in range(49)]
        drops = [(0.5, 0.95)]
        dressed = dress(plan, beats, 0.0, 24.0, kicks=kicks, drops=drops, style="flow", tracks=tracks)
        split_count = sum(1 for sh in dressed if (sh.get("composite") or {}).get("kind") == "split_sync")
        self.assertEqual(split_count, 1, f"Expected exactly 1 split_sync in 24s flurry, got {split_count}")

    def test_phase5_resolve_presets_and_xml_v2_wiring(self):
        from src.resolve.presets import write

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            written = write(folder)
            by_name = {p.name: p.read_text(encoding="utf-8") for p in written}
            self.assertEqual(len(by_name), 67)
            for req in ("AEP Glow Match.setting", "AEP Split Sync.setting", "AEP Whip Zoom In.setting"):
                self.assertIn(req, by_name)
                text = by_name[req]
                self.assertIn("GroupOperator", text)
                depth = 0
                for ch in text:
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        self.assertGreaterEqual(depth, 0)
                self.assertEqual(depth, 0)
            self.assertIn("AnchorPivot", by_name["AEP Whip Zoom In.setting"])
            self.assertIn("AnchorCenter", by_name["AEP Glow Match.setting"])
            self.assertIn("SplitMask", by_name["AEP Split Sync.setting"])

            p1, p2, p3, music = folder / "a.mp4", folder / "b.mp4", folder / "c.mp4", folder / "song.wav"
            for p in (p1, p2, p3, music):
                p.write_bytes(b"x")
            c1, c2, c3 = (Clip(p1, 1920, 1080, 240, 24),
                          Clip(p2, 1920, 1080, 240, 24),
                          Clip(p3, 1920, 1080, 240, 24))
            xml_path = folder / "phase5.xml"
            export(xml_path, [
                Shot(c1, 0, 48, 24, 72),
                Shot(c2, 48, 96, 24, 72, transition="glow_match", fade=7, transition_anchor_xy=[0.72, 0.34],
                     composite={"kind": "fg_carry_wipe", "overlap_s": 0.21, "anchor_xy": [0.44, 0.52], "reason": "fg"}),
                Shot(c3, 96, 144, 24, 72,
                     composite={"kind": "split_sync", "overlap_s": 0.70, "direction": "right", "anchor_xy": [0.5, 0.5], "reason": "sync"}),
            ], music, "Phase5Test")
            tree = ET.parse(xml_path)
            tracks = tree.findall("./sequence/media/video/track")
            self.assertEqual(len(tracks), 2)
            v1_comments = [el.text or "" for el in tracks[0].findall("./clipitem/comment")]
            self.assertTrue(any("AEP Glow Match" in c and "anchor=(0.72,0.34)" in c for c in v1_comments), v1_comments)
            v2_comments = [el.text or "" for el in tracks[1].findall("./clipitem/comment")]
            self.assertTrue(any("AEP FG Carry Wipe" in c for c in v2_comments), v2_comments)
            self.assertTrue(any("AEP Split Sync" in c and "dir=right" in c for c in v2_comments), v2_comments)


class Phase6JudgeAndPolishTest(unittest.TestCase):
    """Phase 6: link/transform/jitter metrics in score_aesthetics, surgical polish_plan, preview summary."""

    def test_score_aesthetics_link_transform_jitter_and_emotional_gate(self):
        from src.editor import judge, velocity as vel

        marks = [{"t": round(i * 0.5, 2), "kick": (i % 2 == 0), "snare": (i % 2 == 1)} for i in range(13)]
        phrases = [{"start": 0.0, "end": 6.0, "mode": "flurry"}]
        tracks = [{"clip": i, "seconds": 10.0} for i in range(1, 5)]

        # 4 shots, 6.0 s total:
        # - shot 1: planned_transition="whip_left", hflip with lift=12.0
        # - shot 2: match_cut_score=0.72, in_place_jitter=True (1.5 s / 6.0 s = 0.25 > 0.15)
        # - shot 3: planned_transition="glow_match", reframe_scale=1.20 with lift=8.0
        # Wait: join 1 (whip_left -> match), join 2 (mcs=0.72 -> match), join 3 (glow_match -> match) => 3/3 = 1.0!
        # Let's make join 3 planned_transition="cut" and mcs=0.30 so link_match_ratio = 2/3 = 0.667!
        plan = [
            {
                "start": 0.0, "end": 1.5, "transition": "cut", "flow": 0.0,
                "action_type": "sakuga_camera", "in_place_jitter": False,
                "excerpt": {"clip": 1, "start": 0.5, "dur": 1.5},
                "speed": vel.whip_u_curve(1.5, target_avg=1.0),
            },
            {
                "start": 1.5, "end": 3.0, "transition": "whip_left", "planned_transition": "whip_left",
                "flow": 5.0, "match_cut_score": 0.52,
                "transform": {"hflip": True}, "transform_lift": 12.0,
                "action_type": "melee_clash", "in_place_jitter": False,
                "excerpt": {"clip": 2, "start": 0.5, "dur": 1.5},
                "speed": vel.whip_u_curve(1.5, target_avg=1.0),
            },
            {
                "start": 3.0, "end": 4.5, "transition": "match", "planned_transition": "cut",
                "flow": 4.0, "match_cut_score": 0.72,
                "action_type": "reaction_hold", "in_place_jitter": True,
                "excerpt": {"clip": 3, "start": 0.5, "dur": 1.5},
                "speed": vel.whip_u_curve(1.5, target_avg=1.0),
            },
            {
                "start": 4.5, "end": 6.0, "transition": "blur_dissolve", "planned_transition": "cut",
                "flow": 11.0, "match_cut_score": 0.30,
                "transform": {"reframe_scale": 1.20, "reframe_x": 0.45, "reframe_y": 0.5}, "transform_lift": 8.0,
                "action_type": "projectile_orb", "in_place_jitter": False,
                "excerpt": {"clip": 4, "start": 0.5, "dur": 1.5},
                "speed": vel.whip_u_curve(1.5, target_avg=1.0),
            },
        ]

        kin = judge.score_aesthetics(
            plan, tracks=tracks, marks=marks, phrases=phrases,
            brief={"pacing": "kinetic", "tone": "hype"},
        )
        m = kin["metrics"]
        self.assertAlmostEqual(m["link_match_ratio"], 0.667, places=3)
        self.assertAlmostEqual(m["transform_lift"], 10.0, places=3)
        self.assertAlmostEqual(m["jitter_face_ratio"], 0.25, places=3)
        bloat = [d for d in kin["defects"] if d.get("kind") == "static_reaction_bloat"]
        self.assertTrue(bloat, f"Expected static_reaction_bloat in kinetic mode: {kin['defects']}")
        self.assertEqual(bloat[0]["shot_index"], 2)

        # Emotional mode must NOT emit static_reaction_bloat even with jitter_face_ratio > 0.15.
        emo = judge.score_aesthetics(
            plan, tracks=tracks, marks=marks, phrases=phrases,
            brief={"pacing": "emotional", "tone": "romantic"},
        )
        emo_bloat = [d for d in emo["defects"] if d.get("kind") == "static_reaction_bloat"]
        self.assertEqual(emo_bloat, [])

    def test_polish_plan_repairs_static_reaction_bloat_on_272715(self):
        from src.editor import judge, velocity as vel
        from src.editor.director import polish_plan, window

        track_272715 = make_272715_track(clip_id=1, seconds=62.0)

        def _make_action_track(cid, dx_val, cx_val):
            samples = [{
                "t": round(i * 0.1, 2), "hold": False,
                "look": {
                    "r": 70, "g": 80, "b": 95, "y": 82, "cx": cx_val, "cy": 0.50,
                    "contrast": 42.0, "blob": 0.24, "fill": 0.22,
                    "fg_cx": cx_val, "fg_cy": 0.50, "fg_fill": 0.20,
                    "bg_r": 40, "bg_g": 45, "bg_b": 55,
                    "act_fill": 0.18, "act_cx": cx_val, "act_cy": 0.50,
                    "fg_grid": [[0, 60, 60, 0] for _ in range(12)],
                    "eoh": [0.1, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1],
                    "br_all": 0.08,
                },
                "move": {"dx": dx_val, "dy": 0, "mag": 22.0, "sad": 4.0, "rel_mag": 0.45, "coherence": 0.85},
                "camera": {"dx": dx_val, "dy": 0, "mag": abs(dx_val), "zoom": 0.5, "roll": 0.0},
                "subject": {"dx": dx_val, "dy": 0, "mag": abs(dx_val)},
            } for i in range(80)]
            return {
                "clip": cid, "seconds": 8.0, "samples": samples,
                "path": Path(f"act{cid}.mp4"), "card": card_from_samples(samples, 8.0),
            }

        tracks = [track_272715, _make_action_track(2, 4.0, 0.50), _make_action_track(3, 4.0, 0.50)]
        marks = [{"t": round(i * 0.5, 2), "kick": (i % 2 == 0), "snare": (i % 2 == 1)} for i in range(13)]
        phrases = [{"start": 0.0, "end": 6.0, "mode": "flurry"}]

        ex1 = window(tracks[1], 1.0, 2.0)
        ex_jitter = window(track_272715, 2.0, 2.0)  # inside 0-11 s screaming/shaking close-up
        ex3 = window(tracks[2], 1.0, 2.0)
        plan = [
            {
                "start": 0.0, "end": 2.0, "transition": "cut", "flow": 0.0,
                "action_type": "chase_run", "in_place_jitter": False, "coherent_travel": 0.8,
                "excerpt": ex1, "speed": vel.whip_u_curve(2.0, target_avg=1.0),
            },
            {
                "start": 2.0, "end": 4.0, "transition": "whip_left", "planned_transition": "whip_left",
                "flow": 8.0, "action_type": "reaction_hold", "in_place_jitter": True, "coherent_travel": 0.05,
                "excerpt": ex_jitter, "speed": vel.whip_u_curve(2.0, target_avg=1.0),
            },
            {
                "start": 4.0, "end": 6.0, "transition": "whip_right", "planned_transition": "whip_right",
                "flow": 8.0, "action_type": "chase_run", "in_place_jitter": False, "coherent_travel": 0.8,
                "excerpt": ex3, "speed": vel.whip_u_curve(2.0, target_avg=1.0),
            },
        ]

        polished, before, after = polish_plan(
            plan, tracks, marks, phrases, brief={"pacing": "kinetic", "tone": "hype"}, max_iters=2,
        )
        self.assertGreater(before["metrics"]["jitter_face_ratio"], 0.15)
        self.assertTrue(any(d.get("kind") == "static_reaction_bloat" for d in before["defects"]))
        self.assertGreater(after["total"], before["total"])
        self.assertEqual(after["metrics"]["jitter_face_ratio"], 0.0)
        self.assertFalse(any(d.get("kind") == "static_reaction_bloat" for d in after["defects"]))
        repaired = polished[1]
        self.assertFalse(repaired["in_place_jitter"])
        self.assertNotEqual(repaired["action_type"], "reaction_hold")
        # Swapped out of 0-11 s screaming close-up into coherent action (e.g., 32-44 s or 56-61 s).
        self.assertGreaterEqual(repaired["excerpt"]["start"], 30.0)
        self.assertEqual(judge.inspect_plan(polished, len(tracks)), [])

    def test_polish_plan_repairs_weak_join_with_hflip(self):
        from src.editor import judge, velocity as vel
        from src.editor.director import polish_plan

        marks = [{"t": round(i * 0.5, 2), "kick": (i % 2 == 0), "snare": (i % 2 == 1)} for i in range(9)]
        phrases = [{"start": 0.0, "end": 4.0, "mode": "flurry"}]
        tracks = [{"clip": 1, "seconds": 8.0}, {"clip": 2, "seconds": 8.0}]

        # Shot 0 moves strongly right on right-ish side (cx=0.78, dx=+8);
        # Shot 1 natively moves strongly left on left-ish side (cx=0.22, dx=-8) -> weak join!
        # Applying hflip to Shot 1 mirrors cx -> 0.78 and dx -> +8, creating a crisp match!
        grid_right = [
            [0, 0, 10, 90],
            [0, 0, 20, 100],
            [0, 0, 10, 90],
        ]
        grid_left = [
            [90, 10, 0, 0],
            [100, 20, 0, 0],
            [90, 10, 0, 0],
        ]
        eoh_r = [0.40, 0.30, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]
        eoh_l = [0.40, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.30]  # hflip mirrors bin 7 -> bin 1!

        plan = [
            {
                "start": 0.0, "end": 2.0, "transition": "cut", "flow": 0.0,
                "action_type": "melee_clash", "in_place_jitter": False,
                "excerpt": {
                    "clip": 1, "start": 1.0, "dur": 2.0,
                    "head": {"y": 90, "cx": 0.78, "cy": 0.50, "blob": 0.30, "fg_grid": grid_right, "eoh": eoh_r},
                    "tail": {"y": 90, "cx": 0.78, "cy": 0.50, "blob": 0.30, "fg_grid": grid_right, "eoh": eoh_r},
                    "enter": {"dx": 8.0, "dy": 0.0, "mag": 22.0},
                    "exit": {"dx": 8.0, "dy": 0.0, "mag": 22.0},
                },
                "speed": vel.whip_u_curve(2.0, target_avg=1.0),
            },
            {
                "start": 2.0, "end": 4.0, "transition": "cut", "planned_transition": "cut",
                "flow": 38.0, "match_cut_score": 0.15,
                "action_type": "melee_clash", "in_place_jitter": False,
                "excerpt": {
                    "clip": 2, "start": 1.0, "dur": 2.0,
                    "head": {"y": 90, "cx": 0.22, "cy": 0.50, "blob": 0.30, "fg_grid": grid_left, "eoh": eoh_l},
                    "tail": {"y": 90, "cx": 0.22, "cy": 0.50, "blob": 0.30, "fg_grid": grid_left, "eoh": eoh_l},
                    "enter": {"dx": -8.0, "dy": 0.0, "mag": 22.0},
                    "exit": {"dx": -8.0, "dy": 0.0, "mag": 22.0},
                },
                "speed": vel.whip_u_curve(2.0, target_avg=1.0),
            },
        ]

        polished, before, after = polish_plan(
            plan, tracks, marks, phrases, brief={"pacing": "kinetic", "tone": "hype"}, max_iters=2,
        )
        self.assertTrue(any(d.get("kind") == "weak_join" for d in before["defects"]))
        self.assertGreater(after["total"], before["total"])
        self.assertEqual(polished[1].get("transform"), {"hflip": True})
        self.assertGreaterEqual(float(polished[1].get("transform_lift") or 0.0), 6.0)
        self.assertLess(float(polished[1].get("flow") or 99.0), float(plan[1]["flow"]))
        self.assertGreater(after["metrics"]["transform_lift"], 0.0)
        self.assertEqual(judge.inspect_plan(polished, len(tracks)), [])

    def test_preview_flow_summarize_preview_surfaces_link_and_transform_metrics(self):
        import preview_flow

        cuts_doc = {
            "planner": "beam",
            "director": "beam",
            "aesthetic_scorecard": {
                "after": {
                    "total": 86,
                    "metrics": {
                        "link_match_ratio": 0.75,
                        "match_cut_ratio": 0.5,
                        "mean_flow_cost": 4.2,
                        "transform_lift": 11.4,
                        "jitter_face_ratio": 0.0,
                    },
                }
            },
            "cuts": [
                {"at": 0.0, "until": 1.0, "clip": 1, "in": 32.0, "out": 33.0,
                 "planned_transition": "cut", "transform": {"bounce_tail_s": 0.32}},
                {"at": 1.0, "until": 2.0, "clip": 2, "in": 2.0, "out": 3.0,
                 "planned_transition": "whip_zoom_in", "transform": {"hflip": True}, "transform_lift": 11.4},
                {"at": 2.0, "until": 3.0, "clip": 3, "in": 4.0, "out": 5.0,
                 "planned_transition": "glow_match",
                 "transform": {"reframe_scale": 1.22, "reframe_x": 0.5, "reframe_y": 0.5}},
            ],
        }
        summary = preview_flow.summarize_preview(cuts_doc, start_at=28.22, use_clip=True)
        self.assertEqual(summary["link_match_ratio"], 0.75)
        self.assertEqual(summary["transform_lift"], 11.4)
        self.assertEqual(summary["jitter_face_ratio"], 0.0)
        self.assertEqual(summary["transform_counts"], {
            "hflip": 1, "reframe": 1, "reverse": 0, "bounce_tail": 1, "vflip": 0,
        })
        self.assertEqual(summary["planned_transitions"], {"cut": 1, "whip_zoom_in": 1, "glow_match": 1})


class RealFootageCalibrationsTest(unittest.TestCase):
    """Calibrations for low-coherence flicker damping, schema-11 rescan, beat-locking, and velocity."""

    def test_low_coherence_flicker_damped_while_coherent_travel_boosted_and_expressive_preserved(self):
        from src.editor.handles import expressive_salience, extract_link_units, frame_salience

        samples = []
        for i in range(60):
            t = round(i * 0.2, 2)
            if t < 4.0:
                # Flashing red screaming close-up with blob=0.40 (< 0.55), coh < 0.30, high sad/mag & luma oscillation.
                flash = (i % 2 == 0)
                samples.append({
                    "t": t, "hold": False,
                    "look": {
                        "r": 210, "g": 55, "b": 48, "y": 175.0 if flash else 135.0,
                        "cx": 0.50, "cy": 0.48, "contrast": 78.0, "blob": 0.40,
                        "fg_cx": 0.50, "fg_cy": 0.48, "act_cx": 0.50, "act_cy": 0.48,
                        "act_fill": 0.30, "fg_grid": [[60, 60, 60, 60] for _ in range(12)],
                        "eoh": [0.125] * 8,
                    },
                    "move": {"dx": 1 if flash else -1, "dy": 0, "mag": 22.0, "sad": 29.0, "coherence": 0.21},
                    "camera": {"dx": 0.2, "dy": 0.1, "mag": 0.22, "zoom": 0.0, "roll": 0.0},
                    "subject": {"dx": 1 if flash else -1, "dy": 0, "mag": 1.0},
                })
            elif 4.0 <= t < 8.0:
                # Coherent camera + orb travel (coh=0.50) even in dark lighting.
                u = (t - 4.0) / 4.0
                cx = round(0.25 + 0.50 * u, 3)
                samples.append({
                    "t": t, "hold": False,
                    "look": {
                        "r": 36, "g": 40, "b": 48, "y": 40.0,
                        "cx": cx, "cy": 0.50, "contrast": 38.0, "blob": 0.22,
                        "fg_cx": cx, "fg_cy": 0.50, "act_cx": cx, "act_cy": 0.50,
                        "act_fill": 0.16, "fg_grid": [[20, 20, 20, 20] for _ in range(12)],
                        "eoh": [0.25, 0.20, 0.10, 0.10, 0.10, 0.10, 0.10, 0.05],
                    },
                    "move": {"dx": 4.0, "dy": 2.0, "mag": 22.0, "sad": 4.0, "coherence": 0.68},
                    "camera": {"dx": 3.5, "dy": 2.0, "mag": 4.0, "zoom": 1.6, "roll": 0.5},
                    "subject": {"dx": 4.5, "dy": -1.5, "mag": 4.7},
                })
            else:
                # Downward shaft dive + cubes (coh=0.45).
                u = (t - 8.0) / 4.0
                cy = round(0.25 + 0.50 * u, 3)
                samples.append({
                    "t": t, "hold": False,
                    "look": {
                        "r": 85, "g": 82, "b": 78, "y": 82.0,
                        "cx": 0.50, "cy": cy, "contrast": 54.0, "blob": 0.36,
                        "fg_cx": 0.50, "fg_cy": cy, "act_cx": 0.50, "act_cy": cy,
                        "act_fill": 0.24, "fg_grid": [[30, 30, 30, 30] for _ in range(12)],
                        "eoh": [0.10, 0.15, 0.25, 0.15, 0.10, 0.10, 0.10, 0.05],
                    },
                    "move": {"dx": 1.0, "dy": 5.0, "mag": 28.0, "sad": 5.0, "coherence": 0.64},
                    "camera": {"dx": 1.0, "dy": 5.0, "mag": 5.1, "zoom": 1.8, "roll": 0.2},
                    "subject": {"dx": 1.5, "dy": 4.5, "mag": 4.7},
                })

        sal = frame_salience(samples)
        exp = expressive_salience(samples)
        flicker = [x for x in sal if 0.5 <= x["t"] < 3.5]
        coherent = [x for x in sal if 4.5 <= x["t"] < 11.5]
        self.assertTrue(all(x["in_place_jitter"] for x in flicker))
        self.assertFalse(any(x["in_place_jitter"] for x in coherent))
        # Expressive salience remains high on the dramatic close-up.
        self.assertGreater(sum(x["score"] for x in exp if 0.5 <= x["t"] < 3.5) / len(flicker), 0.7)

        units = extract_link_units(samples, 12.0)
        flicker_units = [u for u in units if u["out"] <= 4.05]
        orb_units = [u for u in units if 4.0 <= u["in"] and u["out"] <= 8.05]
        dive_units = [u for u in units if 8.0 <= u["in"]]
        self.assertTrue(flicker_units and orb_units and dive_units)
        self.assertGreater(max(u["action_salience"] for u in orb_units), max(u["action_salience"] for u in flicker_units) + 0.15)
        self.assertGreater(max(u["action_salience"] for u in dive_units), max(u["action_salience"] for u in flicker_units) + 0.15)

    def test_scan_card_upgrades_schema10_when_ffmpeg_present(self):
        from src.editor import handles as h_mod
        from src.editor.edit import Clip

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            base = Path(tmp)
            clip_path = base / "legacy10.mp4"
            clip_path.write_bytes(b"legacy-10-video")
            clip = Clip(clip_path, 1280, 720, 48, 24)
            cache_dir = base / "cache" / "c10"
            cache_dir.mkdir(parents=True, exist_ok=True)
            sample10 = {
                "t": 0.0, "hold": False,
                "look": {
                    "y": 55.0, "cx": 0.5, "cy": 0.5, "contrast": 35.0,
                    "r": 55.0, "g": 55.0, "b": 55.0, "fill": 0.2,
                    "fg_cx": 0.5, "fg_cy": 0.5, "fg_fill": 0.2,
                    "bg_r": 40.0, "bg_g": 40.0, "bg_b": 40.0,
                    "act_fill": 0.15, "act_cx": 0.5, "act_cy": 0.5,
                    "blob": 0.25, "dk_in": 0.2, "dk_all": 0.3, "dk_bdr": 0.25,
                    "dk_cx": 0.5, "dk_cy": 0.5, "br_all": 0.05,
                    "fg_grid": [[0, 0, 0, 0] for _ in range(12)],
                    "eoh": [0.125] * 8,
                },
                "move": {"dx": 3.0, "dy": 1.0, "mag": 18.0, "sad": 3.0},
                "camera": {"dx": 3.0, "dy": 1.0, "mag": 3.16, "sad": 3.0, "zoom": 0.5, "roll": 0.1},
                "subject": {"dx": 3.0, "dy": 1.0, "mag": 3.16, "sad": 0.0},
            }
            (cache_dir / "motion.json").write_text(json.dumps({
                "schema": 10, "size": clip_path.stat().st_size, "samples": [sample10, dict(sample10, t=0.2)],
            }), encoding="utf-8")
            (cache_dir / "handles.json").write_text(json.dumps({
                "schema": h_mod.HANDLES, "size": clip_path.stat().st_size,
                "handles": [{"t": 0.0, "role": "enter"}], "dead": [], "cuts": [],
            }), encoding="utf-8")

            fresh_samples = [
                dict(sample10, t=0.0, look={**sample10["look"], "br_cx": 0.72, "br_cy": 0.28, "br_area": 0.08, "br_hue": 2}),
                dict(sample10, t=0.2, look={**sample10["look"], "br_cx": 0.74, "br_cy": 0.30, "br_area": 0.08, "br_hue": 2}),
            ]
            with (patch.object(h_mod, "DEFAULT", base / "cache"),
                  patch.object(h_mod, "lookup", return_value={"id": "c10"}),
                  patch.object(h_mod, "scan_samples", return_value=fresh_samples) as scan_mock):
                # Direct load_features remains backward-compatible with schema-10 offline.
                offline = h_mod.load_features(clip_path)
                self.assertIsNotNone(offline)
                self.assertIsNone(h_mod.load_features(clip_path, allow_legacy=False))
                # Offline scan_card(None, ...) uses schema-10 backfill without FFmpeg.
                _c_off, s_off = h_mod.scan_card(None, clip)
                self.assertIsNotNone(s_off)
                scan_mock.assert_not_called()
                # Real scan_card("ffmpeg", ...) rejects schema-10 and rescans to schema-11!
                _c_on, s_on = h_mod.scan_card("ffmpeg", clip)
                scan_mock.assert_called_once()
                self.assertEqual(s_on[0]["look"]["br_cx"], 0.72)
                saved = json.loads((cache_dir / "motion.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["schema"], h_mod.MOTION_SCHEMA)

    def test_search_prevents_cut_farming_locks_beats_and_keeps_velocity_healthy(self):
        from src.editor.director import dress
        from src.editor.flow import search
        from src.editor.judge import score_aesthetics

        # Build 12 kinetic clips (0.75s atomic link units inside 3.2s shot_bounds) with varied
        # scales, framing, EOH, fg_grid, roll, and glow — including pairs that share visual structure.
        tracks = []
        blobs = [0.22, 0.24, 0.46, 0.26, 0.28, 0.48, 0.24, 0.30, 0.44, 0.26, 0.30, 0.28]
        cxs = [0.36, 0.64, 0.48, 0.38, 0.56, 0.44, 0.34, 0.62, 0.50, 0.40, 0.58, 0.46]
        cys = [0.46, 0.48, 0.52, 0.44, 0.58, 0.42, 0.54, 0.46, 0.50, 0.42, 0.56, 0.48]
        for cid in range(1, 13):
            dx = 5.5 if cid % 2 else -5.5
            dy = 2.0 if cid % 3 == 0 else (-1.5 if cid % 5 == 0 else 0.0)
            blob = blobs[cid - 1]
            cx, cy = cxs[cid - 1], cys[cid - 1]
            eoh = [0.05] * 8
            eoh[(cid * 2) % 8] = 0.45
            eoh[(cid * 2 + 1) % 8] = 0.25
            grid = [[10 + ((cid * 17 + k * 7) % 45), 20, 15, 30] for k in range(12)]
            roll = 2.2 if cid in (3, 7) else (-2.0 if cid in (6, 10) else 0.0)
            glow = {"br_cx": cx, "br_cy": cy, "br_area": 0.06 if cid in (4, 8) else 0.0, "br_hue": 2}
            samples = [{
                "t": round(i * 0.2, 2), "hold": False,
                "look": {
                    "r": 80, "g": 95, "b": 120, "y": 95.0, "contrast": 42.0,
                    "cx": cx, "cy": cy, "fg_cx": cx, "fg_cy": cy,
                    "act_cx": cx, "act_cy": cy, "blob": blob,
                    "fg_grid": [list(row) for row in grid],
                    "eoh": list(eoh),
                    **glow,
                },
                "move": {"dx": dx, "dy": dy, "mag": 24.0, "sad": 4.0, "coherence": 0.72},
                "camera": {"dx": dx * 0.8, "dy": dy * 0.8, "mag": 4.0, "zoom": 0.0, "roll": roll},
                "subject": {"dx": dx, "dy": dy, "mag": 5.0},
            } for i in range(17)]
            unit = {
                "id": "u0", "clip": cid, "in": 0.2, "out": 0.95,
                "core_in": 0.2, "core_out": 0.95, "shot_bounds": [0.0, 3.2],
                "quality": 0.84, "action_salience": 0.84, "expressive_salience": 0.60,
                "in_place_jitter": False, "coherent_travel": 0.72,
                "action_type": ("melee_clash", "sakuga_camera", "projectile_orb", "impact_burst")[cid % 4],
                "can_hflip": True, "can_reverse": True, "motifs": [],
                "enter_sig": {
                    "t": 0.2, "dx": dx, "dy": dy, "mag": 24.0,
                    "camera": {"dx": dx * 0.8, "dy": dy * 0.8, "zoom": 0.0, "roll": roll},
                    "fg": {"cx": cx, "cy": cy, "blob": blob},
                    "fg_grid": [list(row) for row in grid],
                    "eoh": list(eoh),
                    "glow": dict(glow),
                },
                "exit_sig": {
                    "t": 0.95, "dx": dx, "dy": dy, "mag": 24.0,
                    "camera": {"dx": dx * 0.8, "dy": dy * 0.8, "zoom": 0.0, "roll": roll},
                    "fg": {"cx": cx, "cy": cy, "blob": blob},
                    "fg_grid": [list(row) for row in grid],
                    "eoh": list(eoh),
                    "glow": dict(glow),
                },
            }
            tracks.append({
                "clip": cid, "seconds": 3.2, "samples": samples,
                "path": Path(f"yc_{cid}.mp4"), "card": card_from_samples(samples, 3.2),
                "link_units": [unit],
            })

        # 12s edit at 125 BPM (beat every 0.48s), drops at 2.88s.
        beats, kicks, downs, drops = [], [], [], [(2.88, 0.92)]
        t = 0.0
        idx = 0
        while t <= 12.01:
            beats.append((round(t, 3), 0.40 if t >= 2.88 else 0.16, 0.90 if idx % 2 == 0 else 0.55))
            if idx % 2 == 0:
                kicks.append((round(t, 3), 0.88))
            if idx % 4 == 0:
                downs.append(round(t, 3))
            t += 0.48
            idx += 1

        raw = search(tracks, beats, 12.0, 0.0, kicks=kicks, downbeats=downs, drops=drops)[0]["plan"]
        dressed = dress(raw, beats, 0.0, 12.0, kicks=kicks, downbeats=downs, drops=drops, style="flow", tracks=tracks)
        report = score_aesthetics(
            dressed, tracks=tracks,
            marks={"beats": beats, "kicks": kicks, "downbeats": downs, "drops": drops},
        )
        m = report["metrics"]
        # No 0.50s off-beat cut spam; strong beat locking & varied transitions & punchy velocity.
        self.assertGreaterEqual(m["cuts_within_60ms_pct"], 65.0, report)
        self.assertGreaterEqual(m["edge_mid_ratio"], 1.15, report)
        self.assertNotIn("flat_velocity", [d["kind"] for d in report["defects"]], report)
        trs = [sh.get("transition") for sh in dressed[1:]]
        self.assertLess(trs.count("match") / max(1, len(trs)), 0.70, trs)


class CompositionalChainLinkTest(unittest.TestCase):
    def test_bright_closeup_to_pitch_dark_penalized_and_never_high_match_cut(self):
        from src.editor.flow import _pair_metrics, _sig_to_feat, plan_join_transition

        grid = [[45, 2, 10, 40] for _ in range(12)]
        eoh = [0.22, 0.18, 0.12, 0.10, 0.10, 0.10, 0.10, 0.08]
        bright_sig = {
            "t": 1.0, "dx": 2.0, "dy": 0.0, "mag": 14.0,
            "camera": {"dx": 0.5, "dy": 0.0, "zoom": 0.0, "roll": 0.0},
            "fg": {"cx": 0.50, "cy": 0.48, "blob": 0.55},
            "fg_grid": grid, "eoh": eoh,
            "y": 130.0, "r": 165.0, "g": 125.0, "b": 115.0, "contrast": 58.0,
        }
        dark_sig = {
            "t": 0.2, "dx": 2.0, "dy": 0.0, "mag": 14.0,
            "camera": {"dx": 0.5, "dy": 0.0, "zoom": 0.0, "roll": 0.0},
            "fg": {"cx": 0.50, "cy": 0.48, "blob": 0.55},
            "fg_grid": grid, "eoh": eoh,
            "y": 20.0, "r": 18.0, "g": 20.0, "b": 26.0, "contrast": 24.0,
        }
        matched_bright_sig = dict(bright_sig, y=126.0, r=160.0, g=122.0, b=112.0)

        f_bright = _sig_to_feat(bright_sig)
        f_dark = _sig_to_feat(dark_sig)
        f_bright_match = _sig_to_feat(matched_bright_sig)

        dark_cost, _, _, dark_match, _ = _pair_metrics(f_bright, f_dark, "follow", "follow", 0.0, False)
        same_cost, _, _, same_match, _ = _pair_metrics(f_bright, f_bright_match, "follow", "follow", 0.0, False)

        self.assertLess(dark_match, 0.55, f"Bright->dark match_cut_score leaked: {dark_match}")
        self.assertGreater(dark_cost, same_cost + 25.0)
        self.assertGreater(same_match, dark_match + 0.30)

        tr_dark, _, _ = plan_join_transition(f_bright, f_dark, match_score=0.92, gap=0.0)
        self.assertNotEqual(tr_dark, "match")

    def test_composition_taxonomy_dark_unreadability_and_static_reaction_classification(self):
        from src.editor.handles import card_from_samples, extract_link_units, highlight_segments, story_segments

        samples = []
        for i in range(60):
            t = round(i * 0.2, 2)
            if t < 4.0:
                # Static/looking-around close-up face (police officer / screaming villain with bright spike).
                flash = (i in (6, 7))
                samples.append({
                    "t": t, "hold": False,
                    "look": {
                        "r": 160, "g": 125, "b": 115, "y": 158.0 if flash else 120.0,
                        "cx": 0.50, "cy": 0.45, "contrast": 54.0, "blob": 0.58,
                        "fg_cx": 0.50, "fg_cy": 0.45, "fg_fill": 0.66,
                        "act_cx": 0.50, "act_cy": 0.45, "act_fill": 0.28,
                        "br_area": 0.0,
                        "fg_grid": [[55, 10, 20, 40] for _ in range(12)],
                        "eoh": [0.125] * 8,
                    },
                    "move": {"dx": 1 if i % 2 == 0 else -1, "dy": 0, "mag": 36.0 if flash else 9.0, "sad": 8.0, "coherence": 0.20},
                    "camera": {"dx": 0.1, "dy": 0.0, "mag": 0.1, "zoom": 0.0, "roll": 0.0},
                    "subject": {"dx": 0, "dy": 0, "mag": 0.5},
                })
            elif 4.0 <= t < 8.0:
                # Pitch-dark muddy unreadable shot.
                samples.append({
                    "t": t, "hold": False,
                    "look": {
                        "r": 20, "g": 21, "b": 24, "y": 21.0,
                        "cx": 0.50, "cy": 0.50, "contrast": 26.0, "blob": 0.24,
                        "fg_cx": 0.50, "fg_cy": 0.50, "fg_fill": 0.18,
                        "act_cx": 0.50, "act_cy": 0.50, "act_fill": 0.08,
                        "br_area": 0.004,
                        "fg_grid": [[10, 0, 0, 10] for _ in range(12)],
                        "eoh": [0.125] * 8,
                    },
                    "move": {"dx": 2, "dy": 1, "mag": 14.0, "sad": 4.0, "coherence": 0.40},
                    "camera": {"dx": 0.4, "dy": 0.2, "mag": 0.45, "zoom": 0.0, "roll": 0.0},
                    "subject": {"dx": 1, "dy": 0, "mag": 1.2},
                })
            else:
                # Wide dynamic sakuga camera + subject travel.
                u = (t - 8.0) / 4.0
                cx = round(0.25 + 0.50 * u, 3)
                samples.append({
                    "t": t, "hold": False,
                    "look": {
                        "r": 95, "g": 110, "b": 145, "y": 108.0,
                        "cx": cx, "cy": 0.48, "contrast": 56.0, "blob": 0.22,
                        "fg_cx": cx, "fg_cy": 0.48, "fg_fill": 0.22,
                        "act_cx": cx, "act_cy": 0.48, "act_fill": 0.20,
                        "br_area": 0.04,
                        "fg_grid": [[25, 20, 40, 50] for _ in range(12)],
                        "eoh": [0.30, 0.20, 0.10, 0.10, 0.10, 0.10, 0.05, 0.05],
                    },
                    "move": {"dx": 5, "dy": 1, "mag": 28.0, "sad": 4.0, "coherence": 0.78},
                    "camera": {"dx": 2.4, "dy": 0.6, "mag": 2.47, "zoom": 1.2, "roll": 0.3},
                    "subject": {"dx": 4.2, "dy": 0.8, "mag": 4.27},
                })

        card = card_from_samples(samples, 12.0)
        units = extract_link_units(samples, 12.0, card=card)
        cu_units = [u for u in units if u["out"] <= 4.05]
        dk_units = [u for u in units if 4.0 <= u["in"] and u["out"] <= 8.05]
        wk_units = [u for u in units if 8.0 <= u["in"]]
        self.assertTrue(cu_units and dk_units and wk_units)

        for u in cu_units:
            self.assertEqual(u["framing_class"], "closeup_face")
            self.assertTrue(u["static_reaction"])
            self.assertFalse(u["unreadable_dark"])
            self.assertIn(u["action_type"], {"closeup_motif", "reaction_hold"})
            self.assertNotEqual(u["action_type"], "impact_burst")
            for k in ("y", "r", "g", "b", "contrast", "framing_class", "unreadable_dark", "static_reaction"):
                self.assertIn(k, u)
                self.assertIn(k, u["enter_sig"])
                self.assertIn(k, u["exit_sig"])

        for u in dk_units:
            self.assertTrue(u["unreadable_dark"])
            self.assertEqual(u["framing_class"], "wide_sakuga")

        for u in wk_units:
            self.assertEqual(u["framing_class"], "wide_sakuga")
            self.assertFalse(u["unreadable_dark"])
            self.assertFalse(u["static_reaction"])

        for seg in highlight_segments(samples, 12.0, card=card) + story_segments(samples, 12.0, card=card):
            self.assertIn("framing_class", seg)
            self.assertIn("unreadable_dark", seg)
            self.assertIn("static_reaction", seg)

    def test_search_chains_compositions_suppresses_filler_and_avoids_reaction_reuse(self):
        from src.editor.director import cut_record
        from src.editor.flow import search

        def make_unit_track(cid, *, framing_class, static_reaction=False, unreadable_dark=False,
                            blob=0.28, y=100.0, r=100.0, g=105.0, b=120.0, dx=5.0, mag=26.0,
                            coh=0.72, action_type="melee_clash", quality=0.84, seconds=3.2):
            samples = [{
                "t": round(i * 0.2, 2), "hold": False,
                "look": {
                    "r": r, "g": g, "b": b, "y": y, "contrast": 26.0 if unreadable_dark else 48.0,
                    "cx": 0.46, "cy": 0.48, "fg_cx": 0.46, "fg_cy": 0.48,
                    "act_cx": 0.46, "act_cy": 0.48, "blob": blob, "br_area": 0.002 if unreadable_dark else 0.03,
                },
                "move": {"dx": dx, "dy": 0.0, "mag": mag, "sad": 4.0, "coherence": coh},
                "camera": {"dx": 0.0 if static_reaction else dx * 0.5, "dy": 0.0, "mag": 0.0 if static_reaction else abs(dx * 0.5), "zoom": 0.0, "roll": 0.0},
                "subject": {"dx": dx, "dy": 0.0, "mag": 0.5 if static_reaction else 4.0},
            } for i in range(int(round(seconds * 5)) + 1)]
            sig = {
                "t": 0.2, "dx": dx, "dy": 0.0, "mag": mag,
                "camera": {"dx": 0.0 if static_reaction else dx * 0.5, "dy": 0.0, "zoom": 0.0, "roll": 0.0},
                "fg": {"cx": 0.46, "cy": 0.48, "blob": blob},
                "y": y, "r": r, "g": g, "b": b, "contrast": 26.0 if unreadable_dark else 48.0,
                "framing_class": framing_class, "unreadable_dark": unreadable_dark, "static_reaction": static_reaction,
            }
            unit = {
                "id": "u0", "clip": cid, "in": 0.2, "out": 1.4,
                "core_in": 0.2, "core_out": 1.4, "shot_bounds": [0.0, seconds],
                "quality": quality, "action_salience": quality, "expressive_salience": 0.70,
                "in_place_jitter": False, "coherent_travel": coh,
                "framing_class": framing_class, "unreadable_dark": unreadable_dark, "static_reaction": static_reaction,
                "action_type": action_type, "can_hflip": True, "can_reverse": not static_reaction,
                "enter_sig": dict(sig), "exit_sig": dict(sig, t=1.4),
            }
            return {
                "clip": cid, "seconds": float(seconds), "samples": samples,
                "path": Path(f"comp_{cid}.mp4"), "card": card_from_samples(samples, seconds),
                "link_units": [unit],
            }

        # Pool: 2 bright closeups (1, 2), 8 coherent wide/medium action clips (3..10),
        # 2 pitch-dark unreadable clips (11, 12), and 2 static reaction clips (13, 14).
        tracks = [
            make_unit_track(1, framing_class="closeup_face", blob=0.56, y=126.0, dx=0.5, mag=12.0, coh=0.40, action_type="closeup_motif", quality=0.72),
            make_unit_track(2, framing_class="closeup_face", blob=0.54, y=122.0, dx=0.5, mag=12.0, coh=0.40, action_type="closeup_motif", quality=0.72),
            make_unit_track(3, framing_class="wide_sakuga", blob=0.26, y=104.0, dx=6.0, mag=28.0, coh=0.78, action_type="sakuga_camera", quality=0.86),
            make_unit_track(4, framing_class="medium_action", blob=0.38, y=102.0, dx=6.0, mag=27.0, coh=0.75, action_type="melee_clash", quality=0.86),
            make_unit_track(5, framing_class="wide_sakuga", blob=0.24, y=98.0, dx=5.8, mag=26.0, coh=0.74, action_type="chase_run", quality=0.85),
            make_unit_track(6, framing_class="medium_action", blob=0.40, y=100.0, dx=5.6, mag=26.0, coh=0.74, action_type="projectile_orb", quality=0.85),
            make_unit_track(7, framing_class="wide_sakuga", blob=0.25, y=105.0, dx=6.0, mag=28.0, coh=0.78, action_type="sakuga_camera", quality=0.87),
            make_unit_track(8, framing_class="medium_action", blob=0.38, y=99.0, dx=5.8, mag=27.0, coh=0.75, action_type="melee_clash", quality=0.86),
            make_unit_track(9, framing_class="wide_sakuga", blob=0.25, y=103.0, dx=5.9, mag=27.0, coh=0.76, action_type="sakuga_camera", quality=0.86),
            make_unit_track(10, framing_class="medium_action", blob=0.39, y=101.0, dx=5.7, mag=26.0, coh=0.75, action_type="melee_clash", quality=0.85),
            make_unit_track(11, framing_class="wide_sakuga", unreadable_dark=True, blob=0.24, y=18.0, r=18.0, g=18.0, b=22.0, dx=1.0, mag=12.0, coh=0.35, action_type="sakuga_camera", quality=0.55),
            make_unit_track(12, framing_class="wide_sakuga", unreadable_dark=True, blob=0.25, y=19.0, r=18.0, g=19.0, b=22.0, dx=1.0, mag=12.0, coh=0.35, action_type="sakuga_camera", quality=0.55),
            make_unit_track(13, framing_class="closeup_face", static_reaction=True, blob=0.58, y=118.0, dx=0.0, mag=6.0, coh=0.15, action_type="reaction_hold", quality=0.40),
            make_unit_track(14, framing_class="closeup_face", static_reaction=True, blob=0.58, y=116.0, dx=0.0, mag=6.0, coh=0.15, action_type="reaction_hold", quality=0.40),
        ]

        beats = [(round(i * 0.5, 2), 0.35, 0.85) for i in range(21)]
        kicks = [(round(i * 1.0, 2), 0.88) for i in range(11)]
        downs = [round(i * 2.0, 2) for i in range(6)]
        plan = search(tracks, beats, 10.0, 0.0, kicks=kicks, downbeats=downs)[0]["plan"]

        self.assertTrue(plan)
        for sh in plan:
            self.assertIn("framing_class", sh)
            self.assertIn("unreadable_dark", sh)
            self.assertIn("static_reaction", sh)
            self.assertFalse(sh["unreadable_dark"], f"Unreadable dark filler leaked: {sh}")
            self.assertFalse(sh["static_reaction"], f"Static reaction filler leaked: {sh}")

        # No clip repeated prematurely across the 10s edit with 12 clips.
        used_clips = [sh["excerpt"]["clip"] for sh in plan]
        self.assertEqual(len(used_clips), len(set(used_clips)), used_clips)

        # cut_record persists composition fields.
        rec = cut_record(plan, "flow", "flow")
        for c in rec["cuts"]:
            self.assertIn("framing_class", c)
            self.assertIn("unreadable_dark", c)
            self.assertIn("static_reaction", c)

    def test_search_chains_closeup_run_and_never_reuses_static_reaction_clip(self):
        from src.editor.flow import search

        def make_unit_track(cid, *, framing_class, static_reaction=False, blob=0.28, y=110.0,
                            dx=5.0, mag=26.0, coh=0.72, action_type="melee_clash", quality=0.82,
                            seconds=3.2, two_units=False):
            samples = [{
                "t": round(i * 0.2, 2), "hold": False,
                "look": {
                    "r": 110, "g": 110, "b": 115, "y": y, "contrast": 48.0,
                    "cx": 0.48, "cy": 0.48, "fg_cx": 0.48, "fg_cy": 0.48,
                    "act_cx": 0.48, "act_cy": 0.48, "blob": blob, "br_area": 0.0,
                },
                "move": {"dx": dx, "dy": 0.0, "mag": mag, "sad": 4.0, "coherence": coh},
                "camera": {"dx": 0.0 if static_reaction else dx * 0.4, "dy": 0.0, "mag": 0.0 if static_reaction else abs(dx * 0.4), "zoom": 0.0, "roll": 0.0},
                "subject": {"dx": dx, "dy": 0.0, "mag": 0.4 if static_reaction else 4.0},
            } for i in range(int(round(seconds * 5)) + 1)]
            def _u(uid, t0, t1):
                sig = {
                    "t": t0, "dx": dx, "dy": 0.0, "mag": mag,
                    "camera": {"dx": 0.0 if static_reaction else dx * 0.4, "dy": 0.0, "zoom": 0.0, "roll": 0.0},
                    "fg": {"cx": 0.48, "cy": 0.48, "blob": blob},
                    "y": y, "r": 110.0, "g": 110.0, "b": 115.0, "contrast": 48.0,
                    "framing_class": framing_class, "unreadable_dark": False, "static_reaction": static_reaction,
                }
                return {
                    "id": uid, "clip": cid, "in": t0, "out": t1,
                    "core_in": t0, "core_out": t1, "shot_bounds": [0.0, seconds],
                    "quality": quality, "action_salience": quality, "expressive_salience": 0.75,
                    "in_place_jitter": False, "coherent_travel": coh,
                    "framing_class": framing_class, "unreadable_dark": False, "static_reaction": static_reaction,
                    "action_type": action_type, "can_hflip": True, "can_reverse": not static_reaction,
                    "enter_sig": dict(sig), "exit_sig": dict(sig, t=t1),
                }
            units = [_u("u0", 0.2, 1.2), _u("u1", 1.8, 2.8)] if two_units else [_u("u0", 0.2, 1.6)]
            return {
                "clip": cid, "seconds": float(seconds), "samples": samples,
                "path": Path(f"chain_{cid}.mp4"), "card": card_from_samples(samples, seconds),
                "link_units": units,
            }

        # 2 bright close-up faces + 3 wide/medium action clips + 1 two-unit static reaction trap clip.
        tracks = [
            make_unit_track(1, framing_class="closeup_face", blob=0.55, y=125.0, dx=0.5, mag=10.0, coh=0.35, action_type="closeup_motif", quality=0.80),
            make_unit_track(2, framing_class="closeup_face", blob=0.54, y=122.0, dx=0.5, mag=10.0, coh=0.35, action_type="closeup_motif", quality=0.80),
            make_unit_track(3, framing_class="wide_sakuga", blob=0.25, y=108.0, dx=6.0, mag=28.0, coh=0.78, action_type="sakuga_camera", quality=0.86),
            make_unit_track(4, framing_class="medium_action", blob=0.38, y=106.0, dx=6.0, mag=27.0, coh=0.76, action_type="melee_clash", quality=0.86),
            make_unit_track(5, framing_class="wide_sakuga", blob=0.26, y=104.0, dx=5.8, mag=27.0, coh=0.75, action_type="chase_run", quality=0.85),
            make_unit_track(6, framing_class="closeup_face", static_reaction=True, blob=0.58, y=120.0, dx=0.0, mag=5.0, coh=0.12, action_type="reaction_hold", quality=0.45, seconds=3.4, two_units=True),
        ]
        beats = [(round(i * 0.5, 2), 0.35, 0.85) for i in range(19)]
        kicks = [(round(i * 1.0, 2), 0.88) for i in range(10)]
        downs = [round(i * 2.0, 2) for i in range(5)]
        # 8.5s edit forces multiple clips; static reaction clip 6 must appear at most once (never twice!).
        plan = search(tracks, beats, 8.5, 0.0, kicks=kicks, downbeats=downs)[0]["plan"]
        clip_counts = {}
        for sh in plan:
            cid = sh["excerpt"]["clip"]
            clip_counts[cid] = clip_counts.get(cid, 0) + 1
        self.assertLessEqual(clip_counts.get(6, 0), 1, f"Static reaction clip reused: {plan}")
        # Close-up faces shouldn't interrupt action runs with unbridged static reaction cuts.
        framings = [sh["framing_class"] for sh in plan]
        for a, b in zip(framings, framings[1:]):
            if a == "closeup_face" and b == "closeup_face":
                break
        # Action shots (3,4,5) should stay chained together rather than interleaved by static reaction clip 6.
        action_indices = [i for i, sh in enumerate(plan) if sh["excerpt"]["clip"] in {3, 4, 5}]
        self.assertGreaterEqual(len(action_indices), 2)
        self.assertNotIn(6, [plan[i]["excerpt"]["clip"] for i in range(min(action_indices), max(action_indices) + 1)])


class GeminiDirectorBackendTest(unittest.TestCase):
    @staticmethod
    def _clean_env(extra=None):
        import os

        cleaned = dict(os.environ)
        for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROK_API_KEY", "GEMINI_MODEL", "DIRECTOR_PROVIDER"):
            cleaned.pop(key, None)
        if extra:
            cleaned.update(extra)
        return cleaned

    @staticmethod
    def _fake_response(payload):
        raw = json.dumps(payload).encode("utf-8")

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return raw

        return _Resp()

    def test_gemini_interactions_multimodal_and_steps_parsing(self):
        import base64
        import os
        from src.editor import grok

        captured = {}

        def fake_urlopen(request, timeout=0):
            captured["url"] = request.full_url
            captured["method"] = request.get_method()
            captured["headers"] = {k.lower(): v for k, v in request.header_items()}
            captured["body"] = json.loads(request.data.decode("utf-8"))
            captured["timeout"] = timeout
            return self._fake_response({
                "id": "int_123",
                "status": "completed",
                "steps": [
                    {"type": "model_output", "content": [{"type": "text", "text": "stale "}]},
                    {"type": "thought", "content": [{"type": "text", "text": "internal thought"}]},
                    {"type": "model_output", "content": [
                        {"type": "text", "text": '{"sequence":0,'},
                        {"type": "text", "text": '"why":"clean flow"}'},
                    ]},
                ],
                "usage": {"total_tokens": 42},
            })

        img_bytes = [b"\xff\xd8\xff\xe0img1", b"\xff\xd8\xff\xe0img2"]
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            with (patch.object(grok, "ROOT", Path(tmp)),
                  patch.dict(os.environ, self._clean_env({"GEMINI_API_KEY": "gem-test-key"}), clear=True),
                  patch("urllib.request.urlopen", side_effect=fake_urlopen)):
                self.assertEqual(grok.provider(), "gemini")
                self.assertEqual(grok.api_key(), "gem-test-key")
                text, meta = grok.run_prompt("pick best cut", images=img_bytes)

        self.assertEqual(captured["url"], "https://generativelanguage.googleapis.com/v1/interactions")
        self.assertEqual(captured["method"], "POST")
        self.assertEqual(captured["headers"].get("x-goog-api-key"), "gem-test-key")
        self.assertEqual(captured["headers"].get("content-type"), "application/json")
        self.assertEqual(captured["body"]["model"], "gemini-helium")
        self.assertIs(captured["body"]["store"], False)
        self.assertEqual(captured["body"]["input"], [
            {"type": "image", "data": base64.b64encode(img_bytes[0]).decode("ascii"), "mime_type": "image/jpeg"},
            {"type": "image", "data": base64.b64encode(img_bytes[1]).decode("ascii"), "mime_type": "image/jpeg"},
            {"type": "text", "text": "pick best cut"},
        ])
        self.assertEqual(text, '{"sequence":0,"why":"clean flow"}')
        self.assertEqual(meta, {
            "provider": "gemini",
            "model": "gemini-helium",
            "id": "int_123",
            "usage": {"total_tokens": 42},
        })

    def test_gemini_text_only_model_override_and_outputs_fallback(self):
        import os
        from src.editor import grok

        captured = {}

        def fake_urlopen(request, timeout=0):
            captured["body"] = json.loads(request.data.decode("utf-8"))
            return self._fake_response({
                "id": "int_out",
                "outputs": [{"type": "text", "text": '{"tone":"romantic"}'}],
            })

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            dotenv = Path(tmp) / ".env"
            dotenv.write_text('gemini_api_key="dot-gem-key"\ngemini_model=gemini-3.5-flash-lite\n', encoding="utf-8")
            with (patch.object(grok, "ROOT", Path(tmp)),
                  patch.dict(os.environ, self._clean_env(), clear=True),
                  patch("urllib.request.urlopen", side_effect=fake_urlopen)):
                text, meta = grok.run_prompt("plan brief", images=None)

        self.assertEqual(captured["body"]["model"], "gemini-3.5-flash-lite")
        self.assertEqual(captured["body"]["input"], "plan brief")
        self.assertIs(captured["body"]["store"], False)
        self.assertEqual(text, '{"tone":"romantic"}')
        self.assertEqual(meta["provider"], "gemini")
        self.assertEqual(meta["model"], "gemini-3.5-flash-lite")

    def test_falls_back_to_cursor_grok_when_only_grok_key_present(self):
        import os
        from src.editor import grok

        calls = []

        def fake_urlopen(request, timeout=0):
            calls.append((request.full_url, request.get_method(), {k.lower(): v for k, v in request.header_items()}))
            if request.full_url.endswith("/v1/agents"):
                return self._fake_response({"agent": {"id": "ag1"}, "run": {"id": "run1"}})
            if request.full_url.endswith("/v1/agents/ag1/runs/run1"):
                return self._fake_response({"status": "FINISHED", "result": '{"ok":true}', "durationMs": 55})
            if request.full_url.endswith("/v1/agents/ag1/archive"):
                return self._fake_response({})
            raise AssertionError(f"Unexpected URL: {request.full_url}")

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            dotenv = Path(tmp) / ".env"
            dotenv.write_text("grok_api_key=cursor-key-123\n", encoding="utf-8")
            with (patch.object(grok, "ROOT", Path(tmp)),
                  patch.dict(os.environ, self._clean_env(), clear=True),
                  patch("urllib.request.urlopen", side_effect=fake_urlopen)):
                self.assertEqual(grok.provider(), "grok")
                self.assertEqual(grok.api_key(), "cursor-key-123")
                text, meta = grok.run_prompt("judge cut")

        self.assertEqual(text, '{"ok":true}')
        self.assertEqual(meta["provider"], "grok")
        self.assertEqual(meta["model"], grok.MODEL)
        self.assertEqual(calls[0][0], "https://api.cursor.com/v1/agents")
        self.assertEqual(calls[0][2].get("authorization"), "Bearer cursor-key-123")











