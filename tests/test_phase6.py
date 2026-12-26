"""Phase 6: behind-subject sandwich, cutout carry, 2.5D parallax, lyrics, mattes, join audit."""
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from src.editor import compositor as comp
from src.editor import judge, lyrics, media, render
from src.resolve.presets import STUDIO_ONLY_NODES, package_drfx, write

import extract_lyrics
import extract_mattes


ROOT = Path(__file__).resolve().parents[1]
SMOKE_W = 640
SMOKE_H = 360
SMOKE_FPS = 24
SMOKE_FRAMES = 12
ENC = (
    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
    "-pix_fmt", "yuv420p", "-r", str(SMOKE_FPS),
)


def _edge_mean_luma(frame, width, height, band=4):
    total = 0.0
    count = 0
    band = max(1, min(band, width // 8, height // 8))
    for y in range(height):
        edge_row = y < band or y >= height - band
        for x in range(width):
            if not (edge_row or x < band or x >= width - band):
                continue
            i = (y * width + x) * 3
            total += 0.299 * frame[i] + 0.587 * frame[i + 1] + 0.114 * frame[i + 2]
            count += 1
    return total / max(1, count)


def _pixel(frame, x, y, width):
    i = (y * width + x) * 3
    return frame[i], frame[i + 1], frame[i + 2]


def _balanced_braces(text):
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


class SandwichCompositeTest(unittest.TestCase):
    """Real FFmpeg smoke tests and stdlib validators for Phase 6 set-pieces."""

    @classmethod
    def setUpClass(cls):
        cls.ff = media.ffmpeg()
        if not cls.ff:
            raise unittest.SkipTest("FFmpeg not available")

    def _color_clip(self, path, color, frames=SMOKE_FRAMES):
        render.run([
            "-f", "lavfi",
            "-i", f"color=c={color}:s={SMOKE_W}x{SMOKE_H}:r={SMOKE_FPS}:d={frames / SMOKE_FPS:.4f}",
            "-frames:v", str(frames),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ])
        return path

    def _matte_clip(self, path, frames=SMOKE_FRAMES):
        # White character slab in the center; black elsewhere.
        render.run([
            "-f", "lavfi",
            "-i", f"color=c=black:s={SMOKE_W}x{SMOKE_H}:r={SMOKE_FPS}:d={frames / SMOKE_FPS:.4f}",
            "-vf", "drawbox=x=230:y=90:w=180:h=180:color=white:t=fill",
            "-frames:v", str(frames),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ])
        return path

    def _time_varying_matte(self, path, frames, on_from):
        # Black until ``on_from``, then a white center slab so the tail is distinct.
        render.run([
            "-f", "lavfi",
            "-i", f"color=c=black:s={SMOKE_W}x{SMOKE_H}:r={SMOKE_FPS}:d={frames / SMOKE_FPS:.4f}",
            "-vf", f"drawbox=x=230:y=90:w=180:h=180:color=white:t=fill:enable='gte(n,{int(on_from)})'",
            "-frames:v", str(frames),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ])
        return path

    def _decode(self, path, frames):
        argv = [
            str(self.ff), "-nostdin", "-v", "error", "-i", str(path),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        decoded = list(media.ffmpeg_stream_frames(argv, SMOKE_W * SMOKE_H * 3, max_frames=frames + 2))
        self.assertEqual(len(decoded), frames)
        return decoded

    def test_behind_subject_text_sandwich_occludes_center(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            bg = self._color_clip(folder / "bg.mp4", "0x2244CC")
            fg = self._color_clip(folder / "fg.mp4", "0xEE2222")
            matte = self._matte_clip(folder / "matte.mp4")
            dest = folder / "sandwich.mp4"
            graph = comp.build_behind_subject_text_graph(
                "WWWWWWWWWWWWWW", SMOKE_FRAMES, fps=SMOKE_FPS, width=SMOKE_W, height=SMOKE_H,
            )
            self.assertIn("alphamerge", graph)
            self.assertIn("drawtext", graph)
            self.assertIn("overlay", graph)
            comp.render_behind_subject_text(
                render.run, bg, fg, matte, dest, "WWWWWWWWWWWWWW", ENC, SMOKE_FRAMES,
                fps=SMOKE_FPS, width=SMOKE_W, height=SMOKE_H,
            )
            clip = media.inspect_mp4(dest)
            self.assertEqual(clip.frames, SMOKE_FRAMES)
            self.assertEqual(clip.width, SMOKE_W)
            self.assertEqual(clip.height, SMOKE_H)
            frame = self._decode(dest, SMOKE_FRAMES)[SMOKE_FRAMES // 2]
            cr, cg, cb = _pixel(frame, SMOKE_W // 2, SMOKE_H // 2, SMOKE_W)
            self.assertGreater(cr, 140, f"center should be FG red, got {(cr, cg, cb)}")
            self.assertLess(cb, 90, f"center should not show blue BG/text, got {(cr, cg, cb)}")
            # Outside the matte slab, kinetic type stays visible over the blue plate.
            samples = []
            for x in range(8, 220, 4):
                samples.append(_pixel(frame, x, SMOKE_H // 2, SMOKE_W))
            for x in range(430, SMOKE_W - 8, 4):
                samples.append(_pixel(frame, x, SMOKE_H // 2, SMOKE_W))
            text_hits = 0
            bg_hits = 0
            for r, g, b in samples:
                if r > 160 and g > 160 and b > 160:
                    text_hits += 1
                if b > r + 20 and b > 80:
                    bg_hits += 1
            self.assertGreater(
                text_hits + bg_hits, 0,
                f"expected type or background outside the matte, samples={samples}",
            )
            self.assertGreater(text_hits, 0, f"text should remain visible outside FG mask, samples={samples}")

    def test_cutout_carry_transition_conserves_frames(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            outgoing = self._color_clip(folder / "out.mp4", "0xEE2222")
            incoming = self._color_clip(folder / "in.mp4", "0x22CC66")
            matte = self._matte_clip(folder / "matte.mp4")
            dest = folder / "carry.mp4"
            graph = comp.build_cutout_carry_graph(
                SMOKE_FRAMES, fps=SMOKE_FPS, width=SMOKE_W, height=SMOKE_H,
            )
            self.assertIn("alphamerge", graph)
            comp.render_cutout_carry_transition(
                render.run, outgoing, incoming, matte, dest, ENC, SMOKE_FRAMES,
                fps=SMOKE_FPS, width=SMOKE_W, height=SMOKE_H,
            )
            clip = media.inspect_mp4(dest)
            self.assertEqual(clip.frames, SMOKE_FRAMES)
            self.assertEqual(clip.width, SMOKE_W)
            self.assertEqual(clip.height, SMOKE_H)
            frame = self._decode(dest, SMOKE_FRAMES)[1]
            cr, cg, cb = _pixel(frame, SMOKE_W // 2, SMOKE_H // 2, SMOKE_W)
            self.assertGreater(cr, 140, f"carried FG should occupy the center, got {(cr, cg, cb)}")
            er, eg, eb = _pixel(frame, 20, 20, SMOKE_W)
            self.assertGreater(eg, er, f"incoming scene should remain outside the matte, got {(er, eg, eb)}")

    def test_cutout_carry_uses_outgoing_tail_matte(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            outgoing_frames = 16
            matte_frames = 14
            n = 6
            out_start = 10
            outgoing = self._color_clip(folder / "out.mp4", "0xEE2222", frames=outgoing_frames)
            incoming = self._color_clip(folder / "in.mp4", "0x22CC66", frames=outgoing_frames)
            matte = self._time_varying_matte(folder / "matte.mp4", matte_frames, on_from=8)
            dest = folder / "carry_tail.mp4"
            comp.render_cutout_carry_transition(
                render.run, outgoing, incoming, matte, dest, ENC, n,
                fps=SMOKE_FPS, width=SMOKE_W, height=SMOKE_H,
                out_start_frame=out_start,
                in_start_frame=0,
            )
            clip = media.inspect_mp4(dest)
            self.assertEqual(clip.frames, n)
            frame = self._decode(dest, n)[0]
            cr, cg, cb = _pixel(frame, SMOKE_W // 2, SMOKE_H // 2, SMOKE_W)
            self.assertGreater(cr, 140, f"tail matte should carry outgoing FG, got {(cr, cg, cb)}")
            self.assertLess(cg, 90, f"head of matte must not leak into the carry window, got {(cr, cg, cb)}")
            er, eg, eb = _pixel(frame, 20, 20, SMOKE_W)
            self.assertGreater(eg, er, f"incoming scene should remain outside the matte, got {(er, eg, eb)}")

    def test_parallax_cutout_rates_frames_and_borders(self):
        graph = comp.build_parallax_cutout_graph(
            SMOKE_FRAMES, fps=SMOKE_FPS, width=SMOKE_W, height=SMOKE_H, shift_px=28.0,
        )
        self.assertIn("0.6000", graph)
        self.assertIn("1.1500", graph)
        self.assertEqual(comp.BG_PARALLAX_RATE, 0.60)
        self.assertEqual(comp.FG_PARALLAX_RATE, 1.15)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            bg = folder / "bg.mp4"
            fg = folder / "fg.mp4"
            render.run([
                "-f", "lavfi",
                "-i", f"testsrc=duration={SMOKE_FRAMES / SMOKE_FPS:.4f}:size={SMOKE_W}x{SMOKE_H}:rate={SMOKE_FPS}",
                "-frames:v", str(SMOKE_FRAMES), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(bg),
            ])
            self._color_clip(fg, "0xEE2222")
            matte = self._matte_clip(folder / "matte.mp4")
            dest = folder / "parallax.mp4"
            comp.render_parallax_cutout(
                render.run, bg, fg, matte, dest, ENC, SMOKE_FRAMES,
                fps=SMOKE_FPS, width=SMOKE_W, height=SMOKE_H, shift_px=28.0,
            )
            clip = media.inspect_mp4(dest)
            self.assertEqual(clip.frames, SMOKE_FRAMES)
            self.assertEqual(clip.width, SMOKE_W)
            self.assertEqual(clip.height, SMOKE_H)
            for idx, frame in enumerate(self._decode(dest, SMOKE_FRAMES)):
                edge = _edge_mean_luma(frame, SMOKE_W, SMOKE_H)
                self.assertGreater(edge, 8.0, f"black border on parallax frame {idx} (edge {edge:.2f})")

    def test_behind_subject_text_macro_is_free_and_packaged(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            written = write(folder)
            by_name = {path.name: path for path in written}
            self.assertIn("AEP Behind Subject Text.setting", by_name)
            title_path = by_name["AEP Behind Subject Text.setting"]
            self.assertEqual(title_path.parent.name, "Titles")
            text = title_path.read_text(encoding="utf-8")
            self.assertTrue(_balanced_braces(text))
            for needle in ("TextPlus", "SoftGlow", "Merge1", "Merge2", "TextPunch"):
                self.assertIn(needle, text)
            self.assertIn('SourceOp = "BGPlate"', text)
            self.assertIn('SourceOp = "TitleText"', text)
            self.assertIn("Merge1 = Merge", text)
            self.assertIn("Merge2 = Merge", text)
            self.assertLess(text.index("Merge1 = Merge"), text.index("Merge2 = Merge"))
            for banned in STUDIO_ONLY_NODES:
                self.assertNotIn(banned, text)
            packed = package_drfx(folder / "pack.drfx", folder=folder)
            with zipfile.ZipFile(packed) as archive:
                names = archive.namelist()
            self.assertTrue(
                any(n.endswith("Edit/Titles/AnimeEditorPlus/AEP Behind Subject Text.setting")
                    or n.endswith("AEP Behind Subject Text.setting") for n in names),
                names,
            )

        disk = ROOT / "resolve_presets" / "Titles" / "AEP Behind Subject Text.setting"
        self.assertTrue(disk.is_file(), "disk resolve_presets must include the title macro")

    def test_srt_lrc_parse_and_align_under_stdlib(self):
        srt = (
            "1\n"
            "00:00:00,500 --> 00:00:01,500\n"
            "Hello world\n"
            "\n"
            "2\n"
            "00:00:01,500 --> 00:00:02,500\n"
            "Behind you\n"
        )
        lrc = (
            "[00:00.50]Hello world\n"
            "[00:01.50]<00:01.50>Behind <00:02.00>you\n"
        )
        parsed_srt = lyrics.parse_srt(srt)
        parsed_lrc = lyrics.parse_lrc(lrc)
        self.assertEqual(len(parsed_srt["lines"]), 2)
        self.assertEqual(parsed_srt["words"][0]["word"], "Hello")
        self.assertIn("start", parsed_srt["words"][0])
        self.assertIn("end", parsed_srt["words"][0])
        self.assertEqual(parsed_lrc["lines"][1]["words"][0]["word"], "Behind")
        self.assertAlmostEqual(parsed_lrc["lines"][1]["words"][1]["start"], 2.0, places=2)

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            srt_path = folder / "song.srt"
            lrc_path = folder / "song.lrc"
            srt_path.write_text(srt, encoding="utf-8")
            lrc_path.write_text(lrc, encoding="utf-8")
            loaded = lyrics.parse_lyrics(srt_path)
            self.assertEqual(loaded["format"], "srt")
            shots = [
                {"start": 0.0, "end": 1.0},
                {"start": 1.0, "end": 2.0},
                {"start": 2.0, "end": 3.0},
            ]
            beats = [(0.5, 1.0, 1.0), (1.5, 1.0, 1.0), (2.0, 1.0, 1.0)]
            aligned = lyrics.align_lyrics_to_shots(loaded, shots, beats=beats)
            self.assertIn(0, aligned)
            self.assertIn("Hello", aligned[0]["text"])
            self.assertTrue(aligned[1]["words"])
            snapped = lyrics.snap_to_beat(1.52, beats)
            self.assertAlmostEqual(snapped, 1.5, places=2)

            proc = subprocess.run(
                [sys.executable, "-B", "-S", "-c",
                 "from src.editor.lyrics import parse_lyrics, align_lyrics_to_shots;"
                 f"p=parse_lyrics(r'{lrc_path}');"
                 "a=align_lyrics_to_shots(p,[{'start':0.0,'end':1.2},{'start':1.2,'end':2.6}]);"
                 "print(len(p['words']), sorted(a))"],
                cwd=str(ROOT), capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("0", proc.stdout)

    def test_write_lrc_round_trips_through_parse_lrc(self):
        packed = {
            "lines": [
                {
                    "start": 0.5,
                    "end": 1.5,
                    "text": "Hello world",
                    "words": [
                        {"start": 0.5, "end": 1.0, "word": "Hello"},
                        {"start": 1.0, "end": 1.5, "word": "world"},
                    ],
                },
                {
                    "start": 1.5,
                    "end": 2.5,
                    "text": "Behind you",
                    "words": [
                        {"start": 1.5, "end": 2.0, "word": "Behind"},
                        {"start": 2.0, "end": 2.5, "word": "you"},
                    ],
                },
            ]
        }
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            dest = Path(tmp) / "lyrics.lrc"
            extract_lyrics.write_lrc(packed, dest)
            text = dest.read_text(encoding="utf-8")
            self.assertNotIn("<[", text)
            self.assertIn("<00:01.50>Behind", text)
            self.assertIn("<00:02.00>you", text)
            parsed = lyrics.parse_lrc(text)
            self.assertEqual(len(parsed["lines"]), 2)
            self.assertEqual(parsed["lines"][1]["words"][0]["word"], "Behind")
            self.assertEqual(parsed["lines"][1]["words"][1]["word"], "you")
            self.assertAlmostEqual(parsed["lines"][1]["words"][0]["start"], 1.5, places=2)
            self.assertAlmostEqual(parsed["lines"][1]["words"][1]["start"], 2.0, places=2)

    def test_extract_mattes_hero_selection_never_whole_library(self):
        cuts = []
        for i in range(24):
            cuts.append({
                "at": i * 1.2,
                "until": i * 1.2 + (1.6 if i % 5 == 0 else 0.7),
                "clip": (i % 18) + 1,
                "phrase_mode": "drop" if i % 5 == 0 else "action",
                "action_type": "sakuga_impact" if i % 5 == 0 else "travel",
                "beat": 0.9 if i % 5 == 0 else 0.2,
            })
        heroes = extract_mattes.select_hero_shots(cuts)
        self.assertGreaterEqual(len(heroes), 2)
        self.assertLessEqual(len(heroes), 5)
        self.assertLess(len(heroes), len(cuts))
        self.assertLess(len(heroes), 18)
        explicit = extract_mattes.select_hero_shots(cuts, shot_indices=[1, 4, 9, 12, 20, 22])
        self.assertLessEqual(len(explicit), 5)
        clip_pick = extract_mattes.select_hero_shots(cuts, clip_ids=[1])
        self.assertTrue(clip_pick)
        self.assertLessEqual(len(clip_pick), 5)
        for idx in clip_pick:
            self.assertEqual(cuts[idx]["clip"], 1)

        proc = subprocess.run(
            [sys.executable, "-B", "-S", "-c",
             "import extract_mattes; print(extract_mattes.HERO_MAX)"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("5", proc.stdout)

        missing = extract_mattes.MISSING_DEPS
        self.assertIn("PyTorch CUDA", missing)
        self.assertIn("onnxruntime", missing)

    def test_join_strip_png_and_vision_audit_fallback(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            clip_a = folder / "a.mp4"
            clip_b = folder / "b.mp4"
            render.run([
                "-f", "lavfi",
                "-i", f"testsrc=duration=1.0:size={SMOKE_W}x{SMOKE_H}:rate={SMOKE_FPS}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip_a),
            ])
            render.run([
                "-f", "lavfi",
                "-i", f"testsrc2=duration=1.0:size={SMOKE_W}x{SMOKE_H}:rate={SMOKE_FPS}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip_b),
            ])
            clips = [
                media.inspect_mp4(clip_a),
                media.inspect_mp4(clip_b),
            ]
            # inspect_mp4 returns Clip without guaranteeing path on older helpers; attach it.
            from src.editor.edit import Clip
            clips = [
                Clip(clip_a, clips[0].width, clips[0].height, clips[0].frames, clips[0].fps),
                Clip(clip_b, clips[1].width, clips[1].height, clips[1].frames, clips[1].fps),
            ]
            plan = []
            for i in range(8):
                plan.append({
                    "start": i * 0.4,
                    "end": (i + 1) * 0.4,
                    "excerpt": {"clip": 1 if i % 2 == 0 else 2, "start": 0.05, "dur": 0.40},
                    "transition": "cut" if i else "cut",
                    "match_cut_score": 0.20 if i in (2, 5, 7) else 0.80,
                    "flow": 14.0 if i in (2, 5) else 3.0,
                    "phrase_mode": "drop" if i == 4 else "action",
                })
            picked = judge.select_audit_joins(plan, limit=6)
            self.assertEqual(len(picked), 6)
            sheet = folder / "join_strip.png"
            built = judge.build_join_strip_sheet(
                self.ff, clips, plan, sheet, work=folder / "tiles", join_indices=picked,
            )
            self.assertTrue(sheet.is_file())
            self.assertGreater(sheet.stat().st_size, 200)
            self.assertEqual(sheet.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(len(built["joins"]), 6)

            odd_sheet = folder / "join_strip_odd.png"
            odd = judge.build_join_strip_sheet(
                self.ff, clips, plan, odd_sheet, work=folder / "tiles_odd",
                join_indices=picked[:5],
            )
            self.assertTrue(odd_sheet.is_file())
            self.assertEqual(odd_sheet.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(len(odd["joins"]), 5)
            self.assertEqual(odd["tiles"], 15)

            def fake_vision(image, joins_meta):
                self.assertTrue(image.startswith(b"\x89PNG"))
                return json.dumps({
                    "ok": False,
                    "repair": True,
                    "joins": [{"join": joins_meta[0]["join"], "kind": "palette_clash",
                               "detail": "warm to cold without a bridge", "severity": 0.7}],
                })

            mocked = judge.audit_joins_with_vision(sheet, joins=built["joins"], vision_fn=fake_vision)
            self.assertFalse(mocked["skipped"])
            self.assertTrue(mocked["repair"])
            self.assertEqual(mocked["joins"][0]["kind"], "palette_clash")

            with patch("src.editor.grok.api_key", return_value=None):
                offline = judge.audit_joins_with_vision(sheet, joins=built["joins"], enabled=True)
            self.assertTrue(offline["skipped"])
            self.assertEqual(offline["joins"], [])

            skipped = judge.audit_joins_with_vision(sheet, enabled=False)
            self.assertTrue(skipped["skipped"])

    def test_signature_set_pieces_are_noop_without_mattes(self):
        plan = [{"start": 0.0, "end": 1.0, "excerpt": {"clip": 1, "start": 0.0, "dur": 1.0}}]
        out = comp.apply_signature_set_pieces(plan, {})
        self.assertIs(out, plan)
        self.assertNotIn("behind_subject_text", plan[0])
        self.assertNotIn("parallax_cutout", plan[0])


if __name__ == "__main__":
    unittest.main()
