"""Phase 5: Resolve Free 18.6 Fusion macros, .drfx, .otio, manifest, and Lua assembler."""
import json
import re
import subprocess
import sys
import tempfile
import unittest
import wave
import zipfile
from array import array
from pathlib import Path
from unittest.mock import patch

from src.editor.edit import Clip, Shot
from src.editor.looks import fusion_name
from src.resolve.otio import export as export_otio, track_duration_frames
from src.resolve.presets import STUDIO_ONLY_NODES, install, package_drfx, write
from src.resolve.resolve_bridge import write_resolve_manifest


ROOT = Path(__file__).resolve().parents[1]
LUA_PATH = ROOT / "resolve_presets" / "Scripts" / "Utility" / "AEP_Assemble_Edit.lua"

NEW_MACROS = {
    "AEP Vector Motion Blur.setting": ("OpticalFlow", "VectorMotionBlur", "Scale"),
    "AEP 3D Camera Whip.setting": ("ImagePlane3D", "Camera3D", "Merge3D", "Renderer3D"),
    "AEP 3D Parallax Push.setting": ("ImagePlane3D", "Camera3D", "Merge3D", "Renderer3D"),
    "AEP Displace Warp.setting": ("FastNoise", "Displace"),
    "AEP Fisheye Punch.setting": ("LensDistortion", "DVE", "Mirror"),
    "AEP Impact Frame Manga.setting": ("BrightnessContrast",),
    "AEP Cinema Halation Pro.setting": ("SoftGlow", "FilmGrain", "ColorCurves"),
    "AEP Dynamic Bars Pro.setting": ("RectangleMask",),
}


def _balanced_lua_braces(text):
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _strip_lua(text):
    out = []
    i = 0
    n = len(text)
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
            quote = ch
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == quote:
                    i += 1
                    break
                i += 1
            out.append('""')
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _lua_block_balance(text):
    cleaned = _strip_lua(text)
    tokens = re.findall(r"\b(function|if|for|while|do|repeat|end|until|elseif)\b", cleaned)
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


def _walk_schemas(node, found):
    if isinstance(node, dict):
        schema = node.get("OTIO_SCHEMA")
        if schema:
            found.add(schema)
        for value in node.values():
            _walk_schemas(value, found)
    elif isinstance(node, list):
        for item in node:
            _walk_schemas(item, found)


class ResolveFreeSuiteTest(unittest.TestCase):
    """Validate Phase 5 Resolve Free 18.6 macros, packages, OTIO, manifest, and Lua."""

    def test_new_fusion_macros_are_free_and_balanced(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            written = write(Path(tmp))
            by_name = {path.name: path.read_text(encoding="utf-8") for path in written}
            self.assertGreaterEqual(len(by_name), 65)
            for name, needles in NEW_MACROS.items():
                self.assertIn(name, by_name, name)
                text = by_name[name]
                self.assertTrue(_balanced_lua_braces(text), name)
                self.assertIn("GroupOperator", text)
                for needle in needles:
                    if needle == "LensDistortion":
                        self.assertTrue("LensDistortion" in text or "LensDistort" in text, name)
                    elif needle == "Mirror":
                        self.assertTrue("Mirror" in text or "Edges = Input { Value = 3" in text, name)
                    else:
                        self.assertIn(needle, text, f"{name} missing {needle}")
                for banned in STUDIO_ONLY_NODES:
                    self.assertNotIn(banned, text, f"{name} contains Studio-only {banned}")
            blur = by_name["AEP Vector Motion Blur.setting"]
            self.assertIn("Flow = OpticalFlow", blur)
            self.assertIn("VectorBlur = VectorMotionBlur", blur)
            self.assertLess(blur.index("Flow = OpticalFlow"), blur.index("VectorBlur = VectorMotionBlur"))
            self.assertIn("Scale = Input { Value = 1.0", blur)
            self.assertNotIn("XScale", blur)
            self.assertNotIn("YScale", blur)
            self.assertIn('Source = "Scale"', blur)
            whip = by_name["AEP 3D Camera Whip.setting"]
            self.assertIn('CameraSelector = Input { Value = FuID { "WhipCam" }', whip)
            self.assertNotIn("Camera = Input { SourceOp", whip)
            push = by_name["AEP 3D Parallax Push.setting"]
            self.assertIn('CameraSelector = Input { Value = FuID { "PushCam" }', push)
            self.assertNotIn("Camera = Input { SourceOp", push)
            warp = by_name["AEP Displace Warp.setting"]
            self.assertIn("Type = Input { Value = 1", warp)
            self.assertIn("XScale = Input { Value = 8.5", warp)
            self.assertNotIn("WarpAmt", warp)
            self.assertNotIn('FuID { "Radial" }', warp)
            fish = by_name["AEP Fisheye Punch.setting"]
            self.assertIn("LensDistortion = Input", fish)
            self.assertIsNone(re.search(r"(?<!Lens)Distortion = Input", fish))
            self.assertIn("FisheyeMirror = Transform", fish)
            self.assertIn('SourceOp = "FisheyeMirror", Source = "Edges"', fish)
            halo = by_name["AEP Cinema Halation Pro.setting"]
            self.assertIn("LUTBezier", halo)
            self.assertIn("HaloCurveRed = LUTBezier", halo)
            self.assertNotIn("GainRed", halo)
            self.assertEqual(fusion_name("impact_frame_bw"), "AEP Impact Frame Manga")
            self.assertEqual(fusion_name("impact_invert"), "AEP Impact Frame Manga")

    def test_drfx_package_and_cli(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            dest = folder / "AnimeEditorPlus.drfx"
            packed = package_drfx(dest, folder=folder / "presets")
            self.assertTrue(packed.is_file())
            with zipfile.ZipFile(packed) as archive:
                names = archive.namelist()
            self.assertTrue(any(n.startswith("Edit/Transitions/") and n.endswith(".setting") for n in names), names)
            self.assertTrue(any(n.startswith("Edit/Effects/") and n.endswith(".setting") for n in names), names)
            self.assertTrue(any(n.startswith("Edit/Titles/") for n in names), names)
            self.assertTrue(any(n.endswith("AEP Vector Motion Blur.setting") for n in names), names)
            self.assertTrue(any(n.endswith("AEP Cinema Halation Pro.setting") for n in names), names)

            cli_dest = folder / "cli.drfx"
            proc = subprocess.run(
                [sys.executable, "-B", "-S", "-m", "src.resolve.presets", "package", str(cli_dest)],
                cwd=str(ROOT), capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(cli_dest.is_file())
            with zipfile.ZipFile(cli_dest) as archive:
                cli_names = archive.namelist()
            self.assertTrue(any(n.startswith("Edit/Effects/") for n in cli_names))

    def test_otio_schema_tracks_and_duration(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            clip_a = folder / "a.mp4"
            clip_b = folder / "b.mp4"
            music = folder / "song.wav"
            trans = folder / "sfx_transitions.wav"
            hits = folder / "sfx_impacts.wav"
            for path in (clip_a, clip_b, music, trans, hits):
                path.write_bytes(b"x")
            c1 = Clip(clip_a, 1920, 1080, 240, 24)
            c2 = Clip(clip_b, 1920, 1080, 240, 24)
            shots = [
                Shot(c1, 0, 48, 12, 60, speed=1.4, speed_preset="fast_140"),
                Shot(c2, 48, 96, 0, 48, transition="fisheye_punch", fade=6,
                     composite={"kind": "double_exposure", "overlap_s": 0.25, "anchor_xy": [0.5, 0.5]}),
            ]
            out = folder / "AnimeEditorPlus.otio"
            export_otio(
                out, shots, music, "Phase5 OTIO",
                look="cinema_halation", framing="dynamic",
                phrases=[{"start": 0.5, "role": "drop", "has_riser": True, "breath_window": [0.2, 0.4]}],
                drops=[(1.0, 1.0)], risers=[{"t": 0.4}],
                sfx_transitions=trans, sfx_impacts=hits,
            )
            data = json.loads(out.read_text(encoding="utf-8"))
            schemas = set()
            _walk_schemas(data, schemas)
            for required in (
                "Timeline.1", "Stack.1", "Track.1", "Clip.2", "Gap.1", "Transition.1",
                "LinearTimeWarp.1", "Marker.2", "ExternalReference.1", "RationalTime.1", "TimeRange.1",
            ):
                self.assertIn(required, schemas, required)
            tracks = data["tracks"]["children"]
            names = [tr["name"] for tr in tracks]
            self.assertEqual(names, ["V1", "V2", "V3", "A1", "A2", "A3"])
            self.assertEqual(track_duration_frames(tracks[0]), 96)
            self.assertEqual(track_duration_frames(tracks[1]), 96)
            self.assertEqual(track_duration_frames(tracks[2]), 96)
            self.assertEqual(track_duration_frames(tracks[3]), 96)
            self.assertEqual(data["metadata"]["aep"]["duration_frames"], 96)
            v1_clips = [c for c in tracks[0]["children"] if c["OTIO_SCHEMA"] == "Clip.2"]
            self.assertEqual(sum(c["source_range"]["duration"]["value"] for c in v1_clips), 96)
            self.assertTrue(any(e.get("OTIO_SCHEMA") == "LinearTimeWarp.1" for e in v1_clips[0]["effects"]))
            self.assertTrue(tracks[0]["metadata"].get("transitions"))
            self.assertEqual(tracks[0]["metadata"]["transitions"][0]["OTIO_SCHEMA"], "Transition.1")

    def test_manifest_and_lua_assembler(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            clip = folder / "a.mp4"
            music = folder / "song.wav"
            trans = folder / "sfx_transitions.wav"
            hits = folder / "sfx_impacts.wav"
            xml_path = folder / "AnimeEditorPlus.xml"
            otio_path = folder / "AnimeEditorPlus.otio"
            for path in (clip, music, trans, hits, xml_path, otio_path):
                path.write_bytes(b"x")
            shots = [
                Shot(Clip(clip, 1920, 1080, 120, 24), 0, 24, 0, 24),
                Shot(Clip(clip, 1920, 1080, 120, 24), 24, 48, 24, 48, transition="displace_warp", fade=6),
            ]
            manifest_path = write_resolve_manifest(
                folder, shots, music, "Phase5 Manifest",
                look="cinema_halation", framing="dynamic",
                phrases=[{"start": 0.0, "role": "intro"}, {"start": 1.0, "role": "drop", "has_riser": True}],
                drops=[1.0], risers=[0.5],
                sfx_transitions=trans, sfx_impacts=hits,
                xml_path=xml_path, otio_path=otio_path,
            )
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            for key in (
                "schema", "timeline", "media", "interp_proxies", "sfx", "look", "framing",
                "bars", "markers", "cuts", "v3",
            ):
                self.assertIn(key, payload, key)
            self.assertTrue(payload["timeline"]["otio"].endswith("AnimeEditorPlus.otio"))
            self.assertTrue(payload["timeline"]["xml"].endswith("AnimeEditorPlus.xml"))
            self.assertEqual(payload["sfx"]["transitions"], str(trans.resolve()))
            self.assertEqual(payload["v3"]["motion_blur"], "AEP Vector Motion Blur")
            self.assertEqual(payload["v3"]["bars_preset"], "AEP Dynamic Bars Pro")
            kinds = {mk["kind"] for mk in payload["markers"]}
            self.assertTrue({"drop", "riser", "phrase"} <= kinds or {"drop", "riser"} <= kinds)
            self.assertTrue(any(cut["fusion"] == "AEP Displace Warp" for cut in payload["cuts"]))

            lua = LUA_PATH.read_text(encoding="utf-8")
            self.assertTrue(_lua_block_balance(lua), "Lua function/if/for/while/do/end imbalance")
            self.assertIn("parse_json", lua)
            self.assertIn("resolve_manifest.json", lua)
            self.assertIn("ImportTimelineFromFile", lua)
            self.assertIn("AddMarker", lua)
            self.assertIn("Resolve()", lua)
            self.assertRegex(lua, r"if .+ == nil")
            self.assertIn("Free 18.6", lua)
            self.assertNotIn("DaVinciResolveScript", lua)
            self.assertIn("0x80", lua)
            self.assertIn("0x800", lua)
            self.assertNotIn("InsertFusionCompositionIntoTimeline()", lua)
            self.assertNotIn("timeline:InsertFusionCompositionIntoTimeline", lua)
            self.assertIn("AddTrack V3", lua)
            self.assertNotIn("Fusion cut marker", lua)

    def test_install_copies_lua_into_scripts_utility(self):
        from src.resolve import presets
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp) / "Fusion" / "Templates"
            with patch.object(presets, "templates", return_value=root):
                copied = install()
            lua_dest = root.parent / "Scripts" / "Utility" / "AEP_Assemble_Edit.lua"
            self.assertTrue(lua_dest.is_file(), lua_dest)
            self.assertTrue(any(Path(path).name == "AEP_Assemble_Edit.lua" for path in copied))
            self.assertIn("parse_json", lua_dest.read_text(encoding="utf-8"))

    def test_otio_transition_placement_and_regressions(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            clip_a = folder / "a.mp4"
            clip_b = folder / "b.mp4"
            clip_c = folder / "c.mp4"
            music = folder / "song.wav"
            for path in (clip_a, clip_b, clip_c, music):
                path.write_bytes(b"x")
            c1 = Clip(clip_a, 1920, 1080, 240, 24)
            c2 = Clip(clip_b, 1920, 1080, 300, 30)
            c3 = Clip(clip_c, 1920, 1080, 240, 24)
            shots = [
                Shot(c1, 0, 48, 12, 60),
                Shot(c2, 48, 96, 30, 90, transition="fisheye_punch", fade=6,
                     composite={"kind": "double_exposure", "overlap_s": 0.25, "anchor_xy": [0.5, 0.5]}),
                Shot(c3, 96, 144, 0, 48, transition="cut", fade=0),
            ]
            out = folder / "AnimeEditorPlus.otio"
            export_otio(out, shots, music, "Phase5 OTIO regressions")
            data = json.loads(out.read_text(encoding="utf-8"))
            tracks = {tr["name"]: tr for tr in data["tracks"]["children"]}
            v1 = tracks["V1"]["children"]
            schemas = [child["OTIO_SCHEMA"] for child in v1]
            self.assertEqual(schemas, ["Clip.2", "Transition.1", "Clip.2", "Clip.2"])
            self.assertEqual(v1[1]["name"], "fisheye_punch")
            self.assertNotIn("enabled", v1[1])
            self.assertNotIn("incoming_transition", v1[3]["metadata"])
            self.assertEqual(v1[2]["metadata"].get("incoming_transition", {}).get("name"), "fisheye_punch")
            clip_frames = sum(
                child["source_range"]["duration"]["value"]
                for child in v1 if child["OTIO_SCHEMA"] == "Clip.2"
            )
            self.assertEqual(clip_frames, 144)
            self.assertEqual(track_duration_frames(tracks["V1"]), 144)
            v2_clips = [child for child in tracks["V2"]["children"] if child["OTIO_SCHEMA"] == "Clip.2"]
            self.assertTrue(v2_clips)
            v2 = v2_clips[0]
            self.assertEqual(v2["media_references"]["DEFAULT_MEDIA"]["available_range"]["duration"]["rate"], 30.0)
            self.assertEqual(v2["source_range"]["start_time"]["rate"], 24.0)
            self.assertAlmostEqual(v2["source_range"]["start_time"]["value"], 30 * (24 / 30))
            v3_ref = tracks["V3"]["children"][0]["media_references"]["DEFAULT_MEDIA"]
            self.assertEqual(v3_ref["OTIO_SCHEMA"], "GeneratorReference.1")
            self.assertEqual(v3_ref.get("generator_kind"), "AdjustmentClip")
            self.assertNotEqual(v3_ref.get("target_url", None), "")
            self.assertNotIn("target_url", v3_ref)
            warp = v1[0]["effects"]
            self.assertFalse(any("enabled" in effect for effect in warp))

    def test_render_emits_otio_and_manifest_with_fallback(self):
        from src.editor import media, render
        if not media.ffmpeg():
            self.skipTest("FFmpeg not available")
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            src = folder / "src.mp4"
            music = folder / "music.wav"
            render.run([
                "-f", "lavfi", "-i", "testsrc=duration=1.2:size=640x360:rate=24",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src),
            ])
            n = max(1, int(round(1.2 * 48000)))
            with wave.open(str(music), "wb") as handle:
                handle.setnchannels(2)
                handle.setsampwidth(2)
                handle.setframerate(48000)
                handle.writeframes(array("h", [0] * (n * 2)).tobytes())
            clip = media.inspect_mp4(src)
            plan = [{
                "start": 0.0, "end": 1.0,
                "excerpt": {"clip": 1, "start": 0.0, "dur": 1.0},
                "transition": "cut", "effect": "none", "speed": "normal",
            }]
            dest = folder / "plain"
            render.render(
                dest, [clip], plan, music, 1.0,
                "Phase5 Render", look="native",
                intro_s=0, outro_s=0, sfx_mode="off",
            )
            self.assertTrue((dest / "AnimeEditorPlus.xml").is_file())
            self.assertTrue((dest / "AnimeEditorPlus.otio").is_file())
            self.assertTrue((dest / "resolve_manifest.json").is_file())

            fallback = folder / "fallback"
            with patch("src.editor.render.export_otio", side_effect=RuntimeError("otio boom")):
                render.render(
                    fallback, [clip], plan, music, 1.0,
                    "Phase5 Render Fallback", look="native",
                    intro_s=0, outro_s=0, sfx_mode="off",
                )
            self.assertTrue((fallback / "AnimeEditorPlus.xml").is_file())
            self.assertTrue((fallback / "resolve_manifest.json").is_file())

            manifest_fail = folder / "manifest_fail"
            with patch("src.editor.render.write_resolve_manifest", side_effect=RuntimeError("manifest boom")):
                timeline, final, shots = render.render(
                    manifest_fail, [clip], plan, music, 1.0,
                    "Phase5 Manifest Fallback", look="native",
                    intro_s=0, outro_s=0, sfx_mode="off",
                )
            self.assertTrue(Path(timeline).is_file())
            self.assertTrue(Path(final).is_file())
            self.assertTrue(shots)
