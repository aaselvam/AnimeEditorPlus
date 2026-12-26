"""Unit + end-to-end GPU tests for ShotGraph V3 schema, indexer, and fetcher."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.editor import limits, paths, shot_schema


class TestShotSchemaStdlib(unittest.TestCase):
    def test_pure_stdlib_import_zero_ml(self):
        out = subprocess.check_output(
            [sys.executable, "-B", "-S", "-c", "import src.editor.shot_schema as s; print(s.FRAME_STRUCT.size)"],
            cwd=str(Path(__file__).resolve().parents[1]),
            text=True,
        ).strip()
        self.assertEqual(out, "64")

    def test_pack_unpack_and_size(self):
        raw = shot_schema.pack_frame(
            0.25, -0.5, 0.1, 0.3,
            -0.4, 0.6, 0.72, 0.2, 0.8, 0.35,
            2.1, 0.66,
            120, 140, 110, 200,
            180, 90, 220,
            shot_schema.FLAG_IS_FLASH | shot_schema.FLAG_CAN_VFLIP,
            0x0102040810204080,
        )
        self.assertEqual(len(raw), 64)
        tup = shot_schema.unpack_frame(raw)
        self.assertEqual(len(tup), 21)
        self.assertAlmostEqual(tup[shot_schema.F_BG_DX], 0.25, places=5)
        self.assertAlmostEqual(tup[shot_schema.F_FG_CX], 0.2, places=5)
        self.assertEqual(tup[shot_schema.F_FG_MASK], 0x0102040810204080)
        self.assertEqual(tup[shot_schema.F_FLAGS], shot_schema.FLAG_IS_FLASH | shot_schema.FLAG_CAN_VFLIP)

    def test_flip_luts_roundtrip(self):
        m = 0x8040201008040201
        self.assertEqual(shot_schema.hflip_mask_u64(shot_schema.hflip_mask_u64(m)), m)
        self.assertEqual(shot_schema.vflip_mask_u64(shot_schema.vflip_mask_u64(m)), m)
        self.assertEqual(shot_schema.rot180_mask_u64(shot_schema.rot180_mask_u64(m)), m)
        self.assertEqual(
            shot_schema.rot180_mask_u64(m),
            shot_schema.hflip_mask_u64(shot_schema.vflip_mask_u64(m)),
        )
        # Single pixel at (row=0, col=0) -> hflip (row=0, col=7) -> vflip (row=7, col=7)
        self.assertEqual(shot_schema.hflip_mask_u64(1 << 0), 1 << 7)
        self.assertEqual(shot_schema.vflip_mask_u64(1 << 0), 1 << 56)
        self.assertEqual(shot_schema.rot180_mask_u64(1 << 0), 1 << 63)

    def test_transform_frame_roundtrip_and_math(self):
        tup = shot_schema.unpack_frame(shot_schema.pack_frame(
            0.3, -0.2, 0.05, 0.15,
            -0.5, 0.4, 0.64, 0.25, 0.75, 0.30,
            0.8, 0.7,
            100, 130, 125, 180,
            190, 50, 210, 0,
            0x0F00000000000003,
        ))
        hf = shot_schema.transform_frame(tup, "hflip")
        self.assertAlmostEqual(hf[shot_schema.F_BG_DX], -0.3, places=5)
        self.assertAlmostEqual(hf[shot_schema.F_BG_ROT], -0.15, places=5)
        self.assertAlmostEqual(hf[shot_schema.F_FG_CX], 0.75, places=5)
        self.assertAlmostEqual(hf[shot_schema.F_DOM_ANGLE], math.pi - 0.8, places=5)
        hf2 = shot_schema.transform_frame(hf, "hflip")
        self.assertAlmostEqual(hf2[shot_schema.F_BG_DX], tup[shot_schema.F_BG_DX], places=5)
        self.assertEqual(hf2[shot_schema.F_FG_MASK], tup[shot_schema.F_FG_MASK])

        vf = shot_schema.transform_frame(tup, "vflip")
        self.assertAlmostEqual(vf[shot_schema.F_BG_DY], 0.2, places=5)
        self.assertAlmostEqual(vf[shot_schema.F_FG_CY], 0.25, places=5)
        vf2 = shot_schema.transform_frame(vf, "vflip")
        self.assertAlmostEqual(vf2[shot_schema.F_BG_DY], tup[shot_schema.F_BG_DY], places=5)
        self.assertEqual(vf2[shot_schema.F_FG_MASK], tup[shot_schema.F_FG_MASK])

        r180 = shot_schema.transform_frame(tup, "rot180")
        hv = shot_schema.transform_frame(hf, "vflip")
        self.assertAlmostEqual(r180[shot_schema.F_BG_DX], hv[shot_schema.F_BG_DX], places=5)
        self.assertAlmostEqual(r180[shot_schema.F_BG_DY], hv[shot_schema.F_BG_DY], places=5)
        self.assertAlmostEqual(r180[shot_schema.F_BG_ROT], hv[shot_schema.F_BG_ROT], places=5)
        self.assertEqual(r180[shot_schema.F_FG_MASK], hv[shot_schema.F_FG_MASK])

    def test_mask_iou_and_int8_cos(self):
        self.assertAlmostEqual(shot_schema.mask_iou_u64(0b1111, 0b1111), 1.0)
        self.assertAlmostEqual(shot_schema.mask_iou_u64(0b1100, 0b0110), 1.0 / 3.0)
        self.assertAlmostEqual(shot_schema.mask_iou_u64(0, 0), 0.0)
        a = bytes([127, 0, 129, 0] * 16)   # [+127, 0, -127, 0]
        b = bytes([129, 0, 127, 0] * 16)   # [-127, 0, +127, 0]
        self.assertAlmostEqual(shot_schema.int8_cos(a, a), 1.0, places=5)
        self.assertAlmostEqual(shot_schema.int8_cos(a, b), -1.0, places=5)

    def test_library_load_and_export(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            f0 = shot_schema.pack_frame(0.3, 0, 0, 0, 0.4, 0, 0.4, 0.5, 0.5, 0.2, 0.5, 0.5, 128, 128, 128, 150, 200, 10, 240, 0, 0xFF)
            (d / "shots_v3_frames.bin").write_bytes(f0 * 4)
            (d / "shots_v3_emb.bin").write_bytes(bytes([10] * 64) * 4)
            meta = {
                "schema": shot_schema.SHOTS_V3_SCHEMA,
                "shots": [{
                    "shot_id": "s3_test01",
                    "parent_path": "C:/clips/a.mp4",
                    "parent_name": "a.mp4",
                    "parent_folder": "flow_clips",
                    "width": 1280,
                    "height": 720,
                    "fps": 24.0,
                    "duration": 0.5,
                    "in_t": 0.0,
                    "out_t": 0.5,
                    "frame_offset": 0,
                    "frame_count": 4,
                    "sakuga_score": 0.78,
                    "empty_scenery_prob": 0.05,
                    "is_empty_bg": False,
                    "palette_world": 0,
                    "palette_world_name": "neon_night",
                    "action_tags": ["sword_slash"],
                }],
                "impact_bridges": [],
                "palette_worlds": {"0": "neon_night"},
            }
            (d / "shots_v3_meta.json").write_text(json.dumps(meta), encoding="utf-8")
            lib = shot_schema.ShotLibraryV3.load(d)
            self.assertEqual(len(lib.shots), 1)
            self.assertEqual(len(lib.frames), 4)
            self.assertEqual(len(lib.emb_at(0)), 64)
            self.assertEqual(len(lib.shots_for_parents(["a.mp4"])), 1)
            virt = lib.export_virtual_subclips_view()
            self.assertEqual(virt["schema"], 8)
            self.assertEqual(virt["source"], "shots_v3")
            self.assertEqual(virt["flow_pool_count"], 1)


class TestFetcherPolicy(unittest.TestCase):
    def test_fetcher_plan_and_blocklist(self):
        import fetch_sakugabooru as fs

        self.assertGreaterEqual(fs.DEFAULT_DELAY_S, 2.8)
        for _bucket, q, _quota in fs.DEFAULT_PLAN:
            self.assertLessEqual(len(q.split()), 4)
            self.assertNotIn("camera_work", q)
            self.assertNotIn("boku_no_hero_academia", q)
        self.assertTrue(fs._is_blocked_post("mob_psycho_100 fighting"))
        self.assertTrue(fs._is_blocked_post("mob_psycho_100_iii fighting"))
        self.assertTrue(fs._is_blocked_post("fighting genga key_animation"))
        self.assertTrue(fs._is_blocked_post("production_materials"))
        self.assertTrue(fs._is_blocked_post("storyboard"))
        self.assertFalse(fs._is_blocked_post("impact_frames fighting sparks"))


class TestShotIndexerGPU(unittest.TestCase):
    def test_two_real_clips_end_to_end(self):
        try:
            import numpy  # noqa: F401
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("requires numpy/torch (.venv GPU runner)")
        clip1 = paths.FOOTAGE / "sakugabooru" / "shingeki_no_kyojin" / "88098.mp4"
        clip2 = paths.FOOTAGE / "yutapon_cubes" / "306329.mp4"
        if not clip1.is_file() or not clip2.is_file():
            self.skipTest("Local test clips 88098.mp4 / 306329.mp4 not present")
        limits.arm(claim_instance=False, encode=True, gpu_worker=True)
        from src.editor import shot_indexer

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            summary = shot_indexer.index_library(
                files=[
                    ("sakugabooru/shingeki_no_kyojin", clip1),
                    ("yutapon_cubes", clip2),
                ],
                out_dir=out_dir,
                append=False,
                skip_isnet=False,
            )
            self.assertEqual(summary["errors"], [])
            self.assertGreater(summary["shot_count"], 0)
            self.assertGreater(summary["frame_count"], 0)
            self.assertTrue(shot_schema.is_available(out_dir))
            self.assertTrue((out_dir / "shots_v3_pca.npz").is_file())
            self.assertTrue((out_dir / "shots_v3_siglip.fp16.npy").is_file())

            lib = shot_schema.ShotLibraryV3.load(out_dir)
            self.assertEqual(len(lib.shots), summary["shot_count"])
            self.assertEqual(len(lib.frames), summary["frame_count"])
            # 306329.mp4 should be cleanly segmented (internal cut near ~11s or multiple shots)
            shots_306 = [s for s in lib.shots if s["parent_name"] == "306329.mp4"]
            self.assertGreaterEqual(len(shots_306), 1)
            shots_880 = [s for s in lib.shots if s["parent_name"] == "88098.mp4"]
            self.assertGreaterEqual(len(shots_880), 1)


if __name__ == "__main__":
    unittest.main()
