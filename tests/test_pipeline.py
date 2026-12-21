"""Offline contract tests. MP4 fixtures model metadata; they are not playable video."""
import json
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
from src.editor.edit import Clip, Shot, assemble
from src.editor.library import summarize
from src.resolve.xml import export


def clicks(seconds, bpm=120):
    pcm = array("f", [0]) * (seconds * audio.RATE)
    for i in range(round(seconds * bpm / 60)):
        start = round(i * 60 * audio.RATE / bpm)
        pcm[start:start + 180] = array("f", [.9] * 180)
    return pcm


def box(kind, data):
    return struct.pack(">I4s", len(data) + 8, kind) + data


def mp4(width=1920, height=1080, frames=960, delta=1000):
    description = box(b"stsd", bytes(12) + b"avc1" + bytes(24) + struct.pack(">HH", width, height))
    timing = box(b"stts", struct.pack(">IIII", 0, 1, frames, delta))
    table = box(b"minf", box(b"stbl", description + timing))
    header = box(b"mdhd", bytes(12) + struct.pack(">I", 24000))
    handler = box(b"hdlr", bytes(8) + b"vide")
    movie = box(b"moov", box(b"trak", box(b"mdia", header + handler + table)))
    return box(b"mdat", bytes(40)) + movie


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

    def test_song_to_xml(self):
        track = self.project.analyze(clicks(60).tobytes())
        self.assertEqual(track["bpm"], 120)
        self.assertEqual([b[0] for b in track["beats"]], [i / 2 for i in range(120)])
        ids = [self.project.add(f"source-{i}.mp4", lambda path: path.write_bytes(mp4()))["id"]
               for i in range(2)]
        for seconds in (15, 30, 60):
            with self.subTest(duration=seconds):
                config = {"duration": seconds, "start": 0 if seconds == 60 else 1.5,
                          "track": track["id"], "clips": {ids[0]: 1, ids[1]: 10}, "mode": "xml"}
                result = self.project.generate(config, bytes(48000 * 4 * seconds))
                path = Path(result["path"])
                root = ET.parse(path).getroot()
                self.assertEqual(root.tag, "xmeml")
                self.assertEqual(root.findtext("sequence/duration"), str(seconds * 24))
                shots = root.findall("sequence/media/video/track/clipitem")
                position, refs, consumed = 0, set(), {}
                for clip in shots:
                    start, end, a, b = [int(clip.findtext(k)) for k in ("start", "end", "in", "out")]
                    self.assertEqual(position, start)
                    self.assertEqual(start % 12, 0)
                    self.assertGreater(end, start)
                    self.assertEqual(end - start, b - a)
                    self.assertLessEqual(b, 960)
                    file = clip.find("file")
                    ref = file.get("id")
                    if ref not in refs:
                        self.assertIn("%20", file.findtext("pathurl"))
                        refs.add(ref)
                    self.assertGreaterEqual(a, consumed.get(ref, 0))
                    consumed[ref] = b
                    position = end
                self.assertEqual(position, seconds * 24)
                self.assertEqual(len(refs), 2)
                self.assertGreater(result["punches"], 0)
                self.assertEqual(len(root.findall(".//keyframe")), result["punches"] * 2)
                channels = root.findall("sequence/media/audio/track/clipitem")
                self.assertEqual([c.findtext("sourcetrack/trackindex") for c in channels], ["1", "2"])
                for c in channels:
                    self.assertEqual(int(c.findtext("end")), position)
                with wave.open(str(path.with_name("song.wav"))) as song:
                    self.assertEqual(song.getnframes(), seconds * 48000)
                    self.assertEqual(song.getnchannels(), 2)

    def test_noninteger_beat_grid_and_mixed_rate(self):
        beats = audio.analyze(clicks(60, 137))["beats"]
        clip = Clip(self.folder / "a.mp4", 1920, 1080, 1800, 24000 / 1001)
        shots = assemble([clip], beats, 0, 60, punches=False)
        self.assertGreater(len(shots), 85)
        for shot in shots:
            index = round(shot.start * 137 / (24 * 60))
            self.assertLessEqual(abs(shot.start - index * 24 * 60 / 137), 1)
            self.assertFalse(shot.punch)
            self.assertLessEqual(shot.source_out, clip.frames)
        self.assertEqual(shots[-1].end, 1440)
        self.assertGreater(shots[1].source_in, shots[0].source_out)

    def test_media_checks_and_footage_shortage(self):
        with self.assertRaisesRegex(ValueError, "minimum"):
            self.project.add("tiny", lambda path: path.write_bytes(mp4(960, 540)))
        self.assertFalse(list(self.folder.rglob("*.mp4")))
        with self.assertRaisesRegex(ValueError, "H.264"):
            self.project.add("invalid", lambda path: path.write_bytes(b"broken media"))
        data = self.project.add("valid", lambda path: path.write_bytes(mp4(1280, 720, 240, 1001)))
        self.assertAlmostEqual(data["fps"], 23.976, places=3)
        with self.assertRaisesRegex(ValueError, "Not enough"):
            assemble(list(self.project.clips.values()), [(i, 1, 1) for i in range(15)], 0, 15)

    def test_short_and_silent(self):
        with self.assertRaisesRegex(ValueError, "15 seconds"):
            audio.analyze([0] * 12000)
        with self.assertRaisesRegex(ValueError, "distinct beats"):
            audio.analyze([0] * 180000)

    def test_highlight_and_motion(self):
        beats = [(i / 2, 5 if i >= 30 else 1, 1.0) for i in range(60)]
        self.assertEqual(audio.suggest(beats, 30, 15), 15)
        clips = [Clip(self.folder / str(i), 1920, 1080, 960, 24, i) for i in range(4)]
        shots = assemble(clips, beats, 0, 30)
        quiet = [s.clip.motion for s in shots if s.start < 360]
        loud = [s.clip.motion for s in shots if s.start >= 360]
        self.assertGreater(len(loud), len(quiet))
        self.assertGreater(min(loud), max(quiet))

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
        catalog = self.folder / "_library" / "catalog.json"
        self.assertTrue(catalog.is_file())
        again = self.project.scan(clips, allow_low=True)
        self.assertEqual(again["clips"], [])
        self.assertEqual(next(iter(self.project.clips.values())).path, clips / "sd.mp4")
        cached = json.loads(catalog.read_text(encoding="utf-8"))
        self.assertEqual(len(cached["clips"]), 1)
        with self.assertRaisesRegex(ValueError, "existing folder"):
            self.project.scan(self.folder / "missing")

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
