"""Phase 4: procedural SFX, Fairlight stems, pre-drop LPF, and master mix."""
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from xml.etree import ElementTree as ET

from src.editor import media, sfx
from src.editor.edit import Clip, Shot
from src.resolve.xml import export


ROOT = Path(__file__).resolve().parents[1]


def _tone_sample(i, rate, freq, amp, extra_freq=None, extra_amp=0.0):
    t = i / float(rate)
    sample = amp * math.sin(2.0 * math.pi * freq * t)
    if extra_freq:
        sample += extra_amp * math.sin(2.0 * math.pi * extra_freq * t)
    return max(-0.99, min(0.99, sample))


def _write_tone_wav(path, seconds=2.0, freq=440.0, amp=0.4, rate=48000, extra_freq=None,
                    extra_amp=0.0, channels=2, sampwidth=2):
    n = max(1, int(round(seconds * rate)))
    raw = bytearray()
    for i in range(n):
        sample = _tone_sample(i, rate, freq, amp, extra_freq, extra_amp)
        if sampwidth == 2:
            packed = struct.pack("<h", int(round(sample * 32767.0)))
        elif sampwidth == 3:
            val = int(round(sample * 8388607.0))
            packed = struct.pack("<i", val)[:3]
        elif sampwidth == 1:
            packed = struct.pack("<B", int(round(sample * 127.0)) + 128)
        else:
            raise ValueError(f"Unsupported test sampwidth: {sampwidth}")
        raw.extend(packed * channels)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(sampwidth)
        handle.setframerate(rate)
        handle.writeframes(bytes(raw))


def _write_float32_wav(path, seconds=0.4, freq=440.0, amp=0.4, rate=48000, channels=2):
    """Write a WAVE_FORMAT_IEEE_FLOAT file that the stdlib wave module rejects."""
    n = max(1, int(round(seconds * rate)))
    data = bytearray()
    for i in range(n):
        sample = _tone_sample(i, rate, freq, amp)
        packed = struct.pack("<f", sample)
        data.extend(packed * channels)
    byte_rate = rate * channels * 4
    block_align = channels * 4
    fmt = struct.pack(
        "<HHIIHH",
        3, channels, rate, byte_rate, block_align, 32,
    )
    riff_size = 4 + (8 + len(fmt)) + (8 + len(data))
    with open(path, "wb") as handle:
        handle.write(b"RIFF")
        handle.write(struct.pack("<I", riff_size))
        handle.write(b"WAVE")
        handle.write(b"fmt ")
        handle.write(struct.pack("<I", len(fmt)))
        handle.write(fmt)
        handle.write(b"data")
        handle.write(struct.pack("<I", len(data)))
        handle.write(data)


def _estimate_hz(samples, rate, seconds=None):
    n = len(samples)
    if seconds is not None:
        n = min(n, max(8, int(round(float(seconds) * rate))))
    zc = 0
    for i in range(1, n):
        if samples[i - 1] == 0:
            continue
        if (samples[i - 1] < 0) != (samples[i] < 0):
            zc += 1
    duration = n / float(rate or 1)
    return (zc / 2.0) / max(duration, 1e-9)


def _wav_info(path):
    with wave.open(str(path), "rb") as handle:
        return {
            "channels": handle.getnchannels(),
            "rate": handle.getframerate(),
            "width": handle.getsampwidth(),
            "frames": handle.getnframes(),
            "duration": handle.getnframes() / float(handle.getframerate() or 1),
        }


def _highband_rms(samples, rate, start_s, end_s, cutoff=1800.0):
    start = max(0, int(start_s * rate))
    end = min(len(samples), int(end_s * rate))
    if end - start < 8:
        return 0.0
    alpha = 1.0 - math.exp(-2.0 * math.pi * cutoff / rate)
    lp = 0.0
    acc = 0.0
    count = 0
    for i in range(start, end):
        lp += alpha * (samples[i] - lp)
        hp = samples[i] - lp
        acc += hp * hp
        count += 1
    return math.sqrt(acc / max(1, count))


def _apply_eq(src, dest, windows):
    tool = media.ffmpeg()
    graph = sfx.build_music_eq_filter(windows)
    media.ffmpeg_run([
        str(tool), "-nostdin", "-y", "-v", "error",
        "-i", str(src), "-filter_complex", graph, "-map", "[aeq]",
        "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(dest),
    ], check=True, timeout=60)


class SfxSynthAndMixTest(unittest.TestCase):
    """Validate Phase 4 synthesis, panning, FFmpeg mix graphs, and Resolve XML stems."""

    @classmethod
    def setUpClass(cls):
        cls.ff = media.ffmpeg()
        if not cls.ff:
            raise unittest.SkipTest("FFmpeg not available")

    def test_synth_wavs_are_48k_stereo(self):
        cues = {
            "whoosh_left": sfx.synth_whoosh("whoosh_left"),
            "whoosh_right": sfx.synth_whoosh("whoosh_right"),
            "whoosh_up": sfx.synth_whoosh("whoosh_up"),
            "whoosh_down": sfx.synth_whoosh("whoosh_down"),
            "whoosh_zoom": sfx.synth_whoosh("whoosh_zoom"),
            "impact_sub": sfx.synth_impact("impact_sub"),
            "impact_punch": sfx.synth_impact("impact_punch"),
            "riser_sweep": sfx.synth_riser(1.6),
            "sfx_glitch": sfx.synth_glitch(),
        }
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            for name, (left, right) in cues.items():
                path = folder / f"{name}.wav"
                sfx._write_wav(path, left, right)
                info = _wav_info(path)
                self.assertEqual(info["channels"], 2, name)
                self.assertEqual(info["rate"], 48000, name)
                self.assertEqual(info["width"], 2, name)
                self.assertGreater(info["frames"], 100, name)
                self.assertGreater(max(abs(v) for v in left), 0.05, name)
            glitch = _wav_info(folder / "sfx_glitch.wav")
            self.assertAlmostEqual(glitch["duration"], 0.120, delta=0.01)
            riser = _wav_info(folder / "riser_sweep.wav")
            self.assertGreaterEqual(riser["duration"], 1.2)
            self.assertLessEqual(riser["duration"], 2.2)

    def test_user_pack_override_loads_custom_wav(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            pack = Path(tmp) / "sfx"
            whoosh_dir = pack / "whoosh"
            whoosh_dir.mkdir(parents=True)
            custom = whoosh_dir / "custom_left.wav"
            _write_tone_wav(custom, seconds=0.22, freq=880.0, amp=0.55)
            left, right = sfx.load_or_synth("whoosh_left", sfx_dir=pack, seed=9)
            self.assertGreater(len(left), 1000)
            # Custom 880 Hz tone should dominate; procedural whoosh is broadband noise.
            info_n = min(len(left), int(0.18 * 48000))
            zc = 0
            for i in range(1, info_n):
                if left[i - 1] == 0:
                    continue
                if (left[i - 1] < 0) != (left[i] < 0):
                    zc += 1
            hz_est = (zc / 2.0) / (info_n / 48000.0)
            self.assertGreater(hz_est, 500.0)
            self.assertLess(hz_est, 1400.0)

    def test_whoosh_stereo_panning_rms(self):
        left_l, left_r = sfx.synth_whoosh("whoosh_left", duration=0.36, seed=21)
        right_l, right_r = sfx.synth_whoosh("whoosh_right", duration=0.36, seed=21)
        n = min(len(left_l), len(left_r), len(right_l), len(right_r))
        mid = n // 2
        l_first_l = sfx.channel_rms(left_l, 0, mid)
        l_first_r = sfx.channel_rms(left_r, 0, mid)
        l_second_l = sfx.channel_rms(left_l, mid, n)
        l_second_r = sfx.channel_rms(left_r, mid, n)
        self.assertGreater(l_first_r, l_first_l * 1.15)
        self.assertGreater(l_second_l, l_second_r * 1.15)

        r_first_l = sfx.channel_rms(right_l, 0, mid)
        r_first_r = sfx.channel_rms(right_r, 0, mid)
        r_second_l = sfx.channel_rms(right_l, mid, n)
        r_second_r = sfx.channel_rms(right_r, mid, n)
        self.assertGreater(r_first_l, r_first_r * 1.15)
        self.assertGreater(r_second_r, r_second_l * 1.15)

    def test_plan_events_and_density(self):
        plan = [
            {"start": 0.0, "end": 1.0, "transition": "cut"},
            {"start": 1.0, "end": 1.4, "transition": "whip_left"},
            {"start": 1.4, "end": 1.8, "transition": "whip_right"},
            {"start": 1.8, "end": 2.2, "transition": "rgb_split"},
            {"start": 2.2, "end": 3.0, "transition": "cam_shake_hard"},
            {"start": 3.0, "end": 4.2, "transition": "fisheye_punch"},
        ]
        events = sfx.plan_sfx_events(
            plan, 6.0,
            drops=[(4.0, 0.92)],
            risers=[{
                "start": 2.2, "drop": 4.0, "breath_start": 3.55, "breath_end": 3.92,
                "breath_depth": 0.7, "strength": 0.8,
            }],
            sfx_mode="auto",
        )
        kinds_t = {ev["kind"] for ev in events["transitions"]}
        kinds_i = {ev["kind"] for ev in events["impacts"]}
        self.assertIn("whoosh_left", kinds_t)
        self.assertIn("whoosh_right", kinds_t)
        self.assertIn("sfx_glitch", kinds_t)
        self.assertTrue({"impact_sub", "impact_punch"} & kinds_i)
        self.assertIn("riser_sweep", kinds_i)
        self.assertTrue(events["eq_windows"])
        self.assertAlmostEqual(events["eq_windows"][0]["drop"], 4.0, delta=0.05)

        off = sfx.plan_sfx_events(plan, 6.0, drops=[(4.0, 0.92)], sfx_mode="off")
        self.assertEqual(off["transitions"], [])
        self.assertEqual(off["impacts"], [])

    def test_ffmpeg_lpf_muffle_and_master_mix_peak(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            music = folder / "music.wav"
            muffled = folder / "muffled.wav"
            mixed = folder / "master.wav"
            _write_tone_wav(music, seconds=3.0, freq=180.0, amp=0.35, extra_freq=4500.0, extra_amp=0.35)
            windows = [{"start": 1.0, "end": 2.0, "drop": 2.0}]
            graph = sfx.build_music_eq_filter(windows)
            self.assertIn("lowpass=f=650", graph)
            _apply_eq(music, muffled, windows)
            left, _right = sfx.load_wav_stereo(muffled)
            during = _highband_rms(left, 48000, 1.25, 1.85)
            after = _highband_rms(left, 48000, 2.15, 2.80)
            before = _highband_rms(left, 48000, 0.20, 0.80)
            self.assertLess(during, before * 0.55)
            self.assertGreater(after, during * 1.6)

            events = {
                "mode": "auto",
                "duration": 3.0,
                "transitions": [
                    {"t": 0.4, "kind": "whoosh_left", "gain": 1.0, "dur": 0.32},
                    {"t": 1.1, "kind": "sfx_glitch", "gain": 1.0, "dur": 0.12},
                ],
                "impacts": [
                    {"t": 2.0, "kind": "impact_sub", "gain": 1.0, "dur": 0.5},
                    {"t": 0.5, "kind": "riser_sweep", "gain": 1.0, "dur": 1.5},
                ],
                "eq_windows": windows,
            }
            stems = sfx.render_audio_stems(events, folder, 3.0)
            self.assertTrue(stems["transitions"].is_file())
            self.assertTrue(stems["impacts"].is_file())
            trans_info = _wav_info(stems["transitions"])
            self.assertEqual(trans_info["rate"], 48000)
            self.assertEqual(trans_info["channels"], 2)
            self.assertAlmostEqual(trans_info["duration"], 3.0, delta=0.02)

            loud_music = folder / "loud.wav"
            _write_tone_wav(loud_music, seconds=3.0, freq=90.0, amp=0.92, extra_freq=4500.0, extra_amp=0.2)
            sfx.mix_master_audio(
                loud_music, mixed,
                transitions=stems["transitions"],
                impacts=stems["impacts"],
                eq_windows=windows,
                sfx_mode="auto",
                duration=3.0,
            )
            peak = sfx.peak_amplitude(mixed)
            self.assertLessEqual(peak, 0.94)
            self.assertGreater(peak, 0.05)
            mix_info = _wav_info(mixed)
            self.assertEqual(mix_info["rate"], 48000)
            self.assertEqual(mix_info["channels"], 2)

    def test_resolve_xml_multitrack_and_sfx_off(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            music = folder / "song.wav"
            trans = folder / "sfx_transitions.wav"
            hits = folder / "sfx_impacts.wav"
            _write_tone_wav(music, seconds=2.0, freq=220.0, amp=0.2)
            _write_tone_wav(trans, seconds=2.0, freq=660.0, amp=0.1)
            _write_tone_wav(hits, seconds=2.0, freq=55.0, amp=0.1)
            clip = Clip(folder / "a.mp4", 1920, 1080, 48, 24)
            shots = [Shot(clip, 0, 24, 0, 24), Shot(clip, 24, 48, 0, 24, transition="whip_left")]

            xml_on = folder / "on.xml"
            export(xml_on, shots, music, "SFX On", sfx_transitions=trans, sfx_impacts=hits)
            root_on = ET.parse(xml_on).getroot()
            tracks_on = root_on.findall("sequence/media/audio/track")
            names_on = [n.findtext("name") for n in root_on.findall("sequence/media/audio/track/clipitem")]
            self.assertGreaterEqual(len(tracks_on), 6)
            self.assertIn("song.wav", names_on)
            self.assertIn("sfx_transitions.wav", names_on)
            self.assertIn("sfx_impacts.wav", names_on)

            xml_plain = folder / "plain.xml"
            export(xml_plain, shots, music, "SFX Off Compat")
            root_plain = ET.parse(xml_plain).getroot()
            tracks_plain = root_plain.findall("sequence/media/audio/track")
            names_plain = [n.findtext("name") for n in root_plain.findall("sequence/media/audio/track/clipitem")]
            self.assertEqual(len(tracks_plain), 2)
            self.assertEqual(set(names_plain), {"song.wav"})

            off_events = sfx.plan_sfx_events(
                [{"start": 0.0, "end": 1.0, "transition": "cut"},
                 {"start": 1.0, "end": 2.0, "transition": "whip_left"}],
                2.0, drops=[(1.0, 1.0)], sfx_mode="off",
            )
            stems = sfx.render_audio_stems(off_events, folder / "offbuild", 2.0)
            self.assertIsNone(stems["transitions"])
            self.assertIsNone(stems["impacts"])
            self.assertFalse((folder / "offbuild" / "sfx_transitions.wav").exists())
            self.assertFalse((folder / "offbuild" / "sfx_impacts.wav").exists())

            mixed_off = folder / "off_master.wav"
            sfx.mix_master_audio(music, mixed_off, sfx_mode="off", duration=2.0)
            self.assertTrue(mixed_off.is_file())
            self.assertEqual(_wav_info(mixed_off)["channels"], 2)

            outputs = root_on.find("sequence/media/audio/outputs")
            self.assertIsNotNone(outputs)
            group = outputs.find("group")
            self.assertEqual(group.findtext("index"), "1")
            self.assertEqual(group.findtext("numchannels"), "2")
            self.assertEqual(group.findtext("downmix"), "0")
            self.assertEqual([ch.findtext("index") for ch in group.findall("channel")], ["1", "2"])

            pair_links = []
            for track in tracks_on:
                clip = track.find("clipitem")
                links = [int(link.findtext("trackindex")) for link in clip.findall("link")]
                pair_links.append(tuple(links))
            self.assertEqual(pair_links[0], (1, 2))
            self.assertEqual(pair_links[1], (1, 2))
            self.assertEqual(pair_links[2], (3, 4))
            self.assertEqual(pair_links[3], (3, 4))
            self.assertEqual(pair_links[4], (5, 6))
            self.assertEqual(pair_links[5], (5, 6))

    def test_user_wav_load_preserves_pitch_across_formats(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            cases = [
                ("mono16.wav", dict(seconds=0.40, freq=440.0, rate=48000, channels=1, sampwidth=2)),
                ("k44.wav", dict(seconds=0.40, freq=440.0, rate=44100, channels=2, sampwidth=2)),
                ("pcm24.wav", dict(seconds=0.40, freq=440.0, rate=48000, channels=2, sampwidth=3)),
                ("long.wav", dict(seconds=2.00, freq=440.0, rate=48000, channels=2, sampwidth=2)),
            ]
            for name, kwargs in cases:
                path = folder / name
                _write_tone_wav(path, **kwargs)
                max_seconds = 0.55 if name == "long.wav" else None
                left, right = sfx.load_wav_stereo(path, max_seconds=max_seconds)
                self.assertGreater(len(left), 1000, name)
                self.assertEqual(len(left), len(right), name)
                if name == "long.wav":
                    self.assertAlmostEqual(len(left) / 48000.0, 0.55, delta=0.02)
                    hz = _estimate_hz(left, 48000, seconds=0.40)
                else:
                    hz = _estimate_hz(left, 48000, seconds=0.30)
                self.assertGreater(hz, 400.0, name)
                self.assertLess(hz, 480.0, name)

            float_path = folder / "float32.wav"
            _write_float32_wav(float_path, seconds=0.40, freq=440.0, amp=0.45)
            left, _right = sfx.load_wav_stereo(float_path)
            hz = _estimate_hz(left, 48000, seconds=0.30)
            self.assertGreater(hz, 400.0)
            self.assertLess(hz, 480.0)

    def test_riser_ends_at_breath_when_window_is_short(self):
        events = sfx.plan_sfx_events(
            [{"start": 0.0, "end": 1.0, "transition": "cut"}],
            2.0,
            risers=[{
                "start": 0.0, "drop": 1.0,
                "breath_start": 0.90, "breath_end": 0.96,
                "breath_depth": 0.7, "strength": 0.9,
            }],
            sfx_mode="auto",
        )
        risers = [ev for ev in events["impacts"] if ev["kind"] == "riser_sweep"]
        self.assertTrue(risers)
        cue = risers[0]
        self.assertLess(cue["dur"], 1.2)
        self.assertAlmostEqual(cue["t"] + cue["dur"], 0.90, delta=0.02)
        self.assertAlmostEqual(cue.get("cutoff_at"), 0.90, delta=0.02)

        left, _right = sfx.synth_riser(duration=cue["dur"], seed=3)
        self.assertAlmostEqual(len(left) / 48000.0, cue["dur"], delta=0.02)

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            pack = folder / "sfx"
            riser_dir = pack / "riser"
            riser_dir.mkdir(parents=True)
            _write_tone_wav(riser_dir / "long_riser.wav", seconds=2.2, freq=330.0, amp=0.5)
            stems = sfx.render_audio_stems(events, folder / "stems", 2.0, sfx_dir=pack)
            hits, _ = sfx.load_wav_stereo(stems["impacts"])
            after = sfx.channel_rms(hits, int(0.93 * 48000), int(1.10 * 48000))
            during = sfx.channel_rms(hits, int(0.40 * 48000), int(0.85 * 48000))
            self.assertGreater(during, 0.01)
            self.assertLess(after, during * 0.12)


if __name__ == "__main__":
    unittest.main()
