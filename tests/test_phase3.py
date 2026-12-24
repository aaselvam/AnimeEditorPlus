"""Phase 3: optical VFX, velocity continuity, color unification, cinema framing."""
import tempfile
import unittest
import wave
from array import array
from pathlib import Path
from unittest.mock import patch

from src.editor import finishing as fin
from src.editor import interpolate, media, render, transitions as tr, velocity
from src.editor.director import dress, pick_join
from src.editor.edit import Clip
from src.editor.looks import TRANSITIONS, fusion_name


ROOT = Path(__file__).resolve().parents[1]
SMOKE_W = 640
SMOKE_H = 360
SMOKE_FPS = 24


def _edge_mean_luma(frame, width, height, band=4):
    """Mean luma of a thin border band on an RGB24 frame."""
    if not frame or width <= 0 or height <= 0:
        return 0.0
    total = 0.0
    count = 0
    band = max(1, min(band, width // 8, height // 8))
    for y in range(height):
        edge_row = y < band or y >= height - band
        for x in range(width):
            if not (edge_row or x < band or x >= width - band):
                continue
            i = (y * width + x) * 3
            r, g, b = frame[i], frame[i + 1], frame[i + 2]
            total += 0.299 * r + 0.587 * g + 0.114 * b
            count += 1
    return total / max(1, count)


def _frame_mean_luma(frame):
    if not frame:
        return 0.0
    total = 0.0
    n = len(frame) // 3
    for i in range(n):
        r, g, b = frame[i * 3], frame[i * 3 + 1], frame[i * 3 + 2]
        total += 0.299 * r + 0.587 * g + 0.114 * b
    return total / max(1, n)


def _count_black_pixels(frame, thresh=8):
    if not frame:
        return 0
    black = 0
    for i in range(0, len(frame), 3):
        if frame[i] < thresh and frame[i + 1] < thresh and frame[i + 2] < thresh:
            black += 1
    return black


def _write_silence_wav(path, seconds=1.0, rate=48000):
    n = max(1, int(round(seconds * rate)))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(array("h", [0] * (n * 2)).tobytes())


class OpticalBlurAndWarpTest(unittest.TestCase):
    """Real FFmpeg smoke tests for Phase 3 optical transitions."""

    @classmethod
    def setUpClass(cls):
        cls.ff = media.ffmpeg()
        if not cls.ff:
            raise unittest.SkipTest("FFmpeg not available")

    def _make_pair(self, folder, solid=False):
        a = folder / "a.mp4"
        b = folder / "b.mp4"
        src_a = (
            f"color=c=0xCC6633:s={SMOKE_W}x{SMOKE_H}:r={SMOKE_FPS}:d=1.0"
            if solid else
            f"testsrc=duration=1.0:size={SMOKE_W}x{SMOKE_H}:rate={SMOKE_FPS}"
        )
        src_b = (
            f"color=c=0x3366CC:s={SMOKE_W}x{SMOKE_H}:r={SMOKE_FPS}:d=1.0"
            if solid else
            f"testsrc2=duration=1.0:size={SMOKE_W}x{SMOKE_H}:rate={SMOKE_FPS}"
        )
        render.run([
            "-f", "lavfi", "-i", src_a,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(a),
        ])
        render.run([
            "-f", "lavfi", "-i", src_b,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(b),
        ])
        return a, b

    def _render_bridge(self, name, folder, anchor_xy=(0.46, 0.52), solid=False):
        a, b = self._make_pair(folder, solid=solid)
        dest = folder / f"{name}.mp4"
        mode, a_frames, b_frames, out_frames = tr.split_frames(name)
        tr.render_bridge(
            render.run, a, b, name, out_frames, dest, render._ENC_ARGS,
            fps=SMOKE_FPS, width=SMOKE_W, height=SMOKE_H, anchor_xy=anchor_xy,
            a_start_frame=8, b_start_frame=0,
        )
        clip = media.inspect_mp4(dest)
        self.assertEqual(clip.frames, out_frames, f"{name} frame conservation")
        self.assertEqual(clip.width, SMOKE_W)
        self.assertEqual(clip.height, SMOKE_H)
        return dest, out_frames, mode

    def _assert_zero_black_borders(self, path, frames, allow_black=False):
        argv = [
            str(self.ff), "-nostdin", "-v", "error", "-i", str(path),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        decoded = list(media.ffmpeg_stream_frames(argv, SMOKE_W * SMOKE_H * 3, max_frames=frames + 2))
        self.assertEqual(len(decoded), frames)
        for idx, frame in enumerate(decoded):
            if allow_black:
                self.assertLess(_frame_mean_luma(frame), 8.0, f"blackout frame {idx} not pitch black")
                continue
            edge = _edge_mean_luma(frame, SMOKE_W, SMOKE_H)
            self.assertGreater(edge, 8.0, f"black border on frame {idx} (edge luma {edge:.2f})")

    def test_whip_graphs_use_anisotropic_blur_and_tmix(self):
        horiz = tr.build_bridge_graph("whip_left", fps=24, width=1920, height=1080)
        vert = tr.build_bridge_graph("whip_up", fps=24, width=1920, height=1080)
        self.assertIn("gblur=sigma=32.00:sigmaV=0.50", horiz)
        self.assertIn("tmix=frames=3", horiz)
        self.assertIn("gblur=sigma=0.50:sigmaV=32.00", vert)
        self.assertNotIn("gblur=sigma=32.00:enable", horiz)

    def test_radial_zoom_streak_uses_three_scaled_taps(self):
        for name in ("whip_zoom_in", "whip_zoom_out", "zoom_through"):
            graph = tr.build_bridge_graph(name, fps=24, width=1920, height=1080, anchor_xy=(0.62, 0.38))
            self.assertRegex(graph, r"scale=19\d{2}:11\d{2}", name)
            self.assertRegex(graph, r"scale=20\d{2}:11\d{2}", name)
            self.assertIn("blend=all_mode=average", graph, name)

    def test_new_primitives_are_registered(self):
        for name in (
            "fisheye_punch", "lens_zoom", "displace_warp",
            "impact_frame_bw", "impact_invert", "breath_blackout",
        ):
            self.assertIn(name, tr.BRIDGE_SPECS)
            self.assertIn(name, TRANSITIONS)
            self.assertTrue(tr.is_bridge_transition(name))
            self.assertNotEqual(fusion_name(name), "Hard Cut")
            graph = tr.build_bridge_graph(name, fps=24, width=1920, height=1080)
            self.assertIn("[out]", graph)

    def test_real_ffmpeg_optical_bridges_conserve_frames_and_borders(self):
        names = (
            "whip_left", "whip_up", "whip_zoom_in", "whip_zoom_out", "zoom_through",
            "fisheye_punch", "lens_zoom", "displace_warp",
            "impact_frame_bw", "impact_invert", "breath_blackout",
        )
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            for name in names:
                dest, frames, _mode = self._render_bridge(name, folder)
                self._assert_zero_black_borders(
                    dest, frames, allow_black=(name == "breath_blackout"),
                )

    def test_fisheye_and_displace_graphs_use_native_filters(self):
        fish = tr.build_bridge_graph("fisheye_punch", fps=24, width=1920, height=1080)
        lens = tr.build_bridge_graph("lens_zoom", fps=24, width=1920, height=1080)
        warp = tr.build_bridge_graph("displace_warp", fps=24, width=1920, height=1080)
        self.assertIn("lenscorrection=cx=", fish)
        self.assertIn("k1=-0.280", fish)
        self.assertIn("lenscorrection=cx=", lens)
        self.assertIn("displace=edge=mirror", warp)
        self.assertEqual(warp.count("geq=lum="), 2)
        self.assertIn("split=2[a_xmap][b_xmap]", warp)
        self.assertIn("split=2[a_ymap][b_ymap]", warp)
        self.assertIn("hstack=inputs=3", fish)

    def test_lens_zoom_offcenter_anchors_have_zero_black_pixels(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            for name in ("lens_zoom", "fisheye_punch"):
                for anchor in ((0.15, 0.15), (0.85, 0.85)):
                    dest, frames, _mode = self._render_bridge(
                        name, folder, anchor_xy=anchor, solid=True,
                    )
                    argv = [
                        str(self.ff), "-nostdin", "-v", "error", "-i", str(dest),
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
                    ]
                    decoded = list(media.ffmpeg_stream_frames(
                        argv, SMOKE_W * SMOKE_H * 3, max_frames=frames + 2,
                    ))
                    self.assertEqual(len(decoded), frames)
                    for idx, frame in enumerate(decoded):
                        black = _count_black_pixels(frame)
                        self.assertEqual(
                            black, 0,
                            f"{name} anchor {anchor} frame {idx} leaked {black} black pixels",
                        )
        bw = tr.build_bridge_graph("impact_frame_bw", fps=24, width=1920, height=1080)
        inv = tr.build_bridge_graph("impact_invert", fps=24, width=1920, height=1080)
        blk = tr.build_bridge_graph("breath_blackout", fps=24, width=1920, height=1080)
        self.assertIn("lutrgb=", bw)
        self.assertIn("hue=s=0", bw)
        self.assertIn("negval", inv)
        self.assertIn("drawbox=", blk)


class VelocityContinuityAndInterpTest(unittest.TestCase):
    def test_cross_cut_speed_coupling_locks_whip_edges(self):
        out_curve = velocity.whip_u_curve(1.6, target_avg=1.05, depth=0.42)
        in_curve = velocity.whip_u_curve(1.6, target_avg=1.00, depth=0.42)
        coupled_out, coupled_in = velocity.couple_join_velocity(out_curve, in_curve, "whip_left")
        tail = velocity.eval_speed(coupled_out, coupled_out["slot_dur"])
        head = velocity.eval_speed(coupled_in, 0.0)
        self.assertGreaterEqual(tail, 2.05)
        self.assertGreaterEqual(head, 2.05)
        self.assertAlmostEqual(tail, head, delta=0.45)
        self.assertAlmostEqual(coupled_out["src_dur"], out_curve["src_dur"], delta=0.04)
        self.assertAlmostEqual(coupled_in["src_dur"], in_curve["src_dur"], delta=0.04)

        plan = [
            {"start": 0.0, "end": 1.6, "transition": "cut", "speed": out_curve, "excerpt": {"clip": 1}},
            {"start": 1.6, "end": 3.2, "transition": "whip_right", "speed": in_curve, "excerpt": {"clip": 2}},
        ]
        velocity.couple_plan_velocity(plan)
        self.assertGreaterEqual(velocity.eval_speed(plan[0]["speed"], plan[0]["speed"]["slot_dur"]), 2.05)
        self.assertGreaterEqual(velocity.eval_speed(plan[1]["speed"], 0.0), 2.05)
        peak = plan[0]["speed"].get("peak_blur")
        self.assertIsNotNone(peak)
        self.assertAlmostEqual(plan[1].get("transition_peak_blur", 0), float(peak), places=2)
        self.assertLessEqual(plan[1]["transition_peak_blur"], 32.0)
        whip = tr.build_bridge_graph(
            "whip_left", fps=24, width=1920, height=1080,
            peak_blur=plan[1]["transition_peak_blur"],
        )
        self.assertIn(f"gblur=sigma={float(peak):.2f}:sigmaV=0.50", whip)

    def test_chained_whip_coupling_preserves_head_and_tail(self):
        a = velocity.whip_u_curve(1.6, target_avg=1.05, depth=0.42)
        b = velocity.whip_u_curve(1.6, target_avg=1.00, depth=0.42)
        c = velocity.whip_u_curve(1.6, target_avg=1.02, depth=0.42)
        plan = [
            {"start": 0.0, "end": 1.6, "transition": "cut", "speed": a, "excerpt": {"clip": 1}},
            {"start": 1.6, "end": 3.2, "transition": "whip_left", "speed": b, "excerpt": {"clip": 2}},
            {"start": 3.2, "end": 4.8, "transition": "whip_right", "speed": c, "excerpt": {"clip": 3}},
        ]
        velocity.couple_plan_velocity(plan)
        mid = plan[1]["speed"]
        self.assertIsNotNone(mid.get("coupled_head"))
        self.assertIsNotNone(mid.get("coupled_tail"))
        self.assertGreaterEqual(velocity.eval_speed(mid, 0.0), 2.05)
        self.assertGreaterEqual(velocity.eval_speed(mid, mid["slot_dur"]), 2.05)
        self.assertAlmostEqual(
            plan[2].get("transition_peak_blur", 0),
            float(mid.get("peak_blur") or 0.0),
            places=2,
        )

    def test_recommended_interp_factor_covers_slowmo_trough_080(self):
        trough = velocity.constant_curve(1.2, rate=0.80)
        self.assertLessEqual(velocity.min_speed(trough), 0.80)
        self.assertEqual(velocity.recommended_interp_factor(trough, max_factor=2), 2)

        mild = velocity.constant_curve(1.2, rate=0.86)
        self.assertGreater(velocity.min_speed(mild), 0.80)
        self.assertEqual(velocity.recommended_interp_factor(mild, max_factor=2), 1)

        u = velocity.whip_u_curve(2.4, target_avg=1.0, depth=0.45)
        self.assertLessEqual(velocity.min_speed(u), 0.80)
        self.assertEqual(velocity.recommended_interp_factor(u, max_factor=2), 2)

    def test_select_candidates_covers_hero_u_curve_troughs(self):
        from src.editor.edit import Clip

        clips = [Clip(Path(f"c{i}.mp4"), 1920, 1080, 240, 24.0) for i in range(8)]
        u = velocity.whip_u_curve(2.0, target_avg=1.0, depth=0.45)
        plan = []
        for i in range(8):
            item = {
                "start": i * 2.0, "end": (i + 1) * 2.0,
                "excerpt": {"clip": i + 1, "start": 1.0, "dur": 2.0},
                "speed": u,
                "phrase_mode": "flurry" if i % 2 == 0 else "ride",
            }
            if i == 3:
                item["planned_apex"] = {"src_apex": 0.9, "tl_apex": 1.0}
            plan.append(item)
        chosen = interpolate.select_candidates(plan, clips, duration=16.0, max_factor=2)
        self.assertGreaterEqual(len(chosen), 6)
        self.assertIn(3, chosen)
        self.assertEqual(chosen[3]["factor"], 2)
        used_s = sum(row["source_s"] for row in chosen.values())
        sec_cap = round(28.0 * 16.0 / 30.0, 2)
        self.assertLessEqual(used_s, sec_cap + 1e-6)
        for idx, item in chosen.items():
            self.assertEqual(item["factor"], 2)
            self.assertLessEqual(velocity.min_speed(plan[idx]["speed"]), 0.80)

    def test_deferred_heroes_overflow_only_true_hero_shots(self):
        clips = [Clip(Path(f"c{i}.mp4"), 1920, 1080, 240, 24.0) for i in range(40)]
        u = velocity.whip_u_curve(2.0, target_avg=1.0, depth=0.45)
        plan = []
        for i in range(40):
            plan.append({
                "start": i * 2.0, "end": (i + 1) * 2.0,
                "excerpt": {"clip": i + 1, "start": 1.0, "dur": 2.0},
                "speed": u,
                "phrase_mode": "flurry",
            })
        chosen = interpolate.select_candidates(plan, clips, duration=60.0, max_factor=2)
        shot_cap = max(4, round(16 * 60.0 / 30.0))
        self.assertLessEqual(len(chosen), shot_cap)

        for item in plan:
            item["planned_apex"] = {"src_apex": 0.9, "tl_apex": 1.0}
        chosen_heroes = interpolate.select_candidates(plan, clips, duration=60.0, max_factor=2)
        self.assertGreater(len(chosen_heroes), shot_cap)
        self.assertEqual(len(chosen_heroes), 40)


class ColorBarsAndFramingTest(unittest.TestCase):
    def test_shot_normalize_filter_unifies_black_gamma_sat_highlights(self):
        dark = fin.shot_normalize_filter(
            {"mean_luma": 28.0, "contrast_p50": 30.0, "mean_rgb": (22, 30, 48),
             "luma_p10": 8.0, "luma_p90": 52.0, "sat": 26.0},
            look="ember",
        )
        bright = fin.shot_normalize_filter(
            {"mean_luma": 198.0, "contrast_p50": 62.0, "mean_rgb": (210, 190, 170),
             "luma_p10": 160.0, "luma_p90": 236.0, "sat": 40.0},
            look="ember",
        )
        neon = fin.shot_normalize_filter(
            {"mean_luma": 90.0, "contrast_p50": 50.0, "mean_rgb": (40, 220, 210),
             "luma_p10": 20.0, "luma_p90": 180.0, "sat": 180.0},
            look="cyberpunk_neon",
        )
        self.assertIn("colorlevels=", dark)
        self.assertIn("gamma=", dark)
        self.assertTrue("saturation=" in neon or "eq=" in neon)
        self.assertIn("colorlevels=", bright)
        self.assertNotEqual(dark, bright)

    def test_dynamic_bars_tighten_265_and_open_on_drop(self):
        phrases = [
            {"start": 0.0, "end": 8.0, "role": "build", "has_riser": True, "energy": 0.30},
            {"start": 8.0, "end": 16.0, "role": "climax", "is_drop": True, "energy": 0.92},
            {"start": 16.0, "end": 24.0, "role": "outro", "energy": 0.25},
        ]
        climax = {"start": 8.0, "end": 16.0, "peak_at": 8.0}
        expr, plan = fin.letterbox_bars_expr("dynamic", 24.0, phrases=phrases, climax=climax, height=1080)
        self.assertIsInstance(expr, str)
        self.assertNotIn(",", expr)
        bar_build = eval(expr, {"__builtins__": {}}, {"t": 2.0, "abs": abs})
        bar_drop = eval(expr, {"__builtins__": {}}, {"t": 12.0, "abs": abs})
        self.assertGreaterEqual(bar_build, 160.0)
        self.assertLessEqual(bar_build, 190.0)
        self.assertLess(bar_drop, 140.0)
        self.assertEqual(plan["tight_bar_px"], 178)
        self.assertEqual(plan["cinema_bar_px"], 132)
        self.assertEqual(plan["mode"], "dynamic")

        eye_phrases = [
            {"start": 0.0, "end": 6.0, "role": "montage", "eye_match": True, "energy": 0.40},
            {"start": 6.0, "end": 12.0, "role": "drop", "is_drop": True, "energy": 0.95},
        ]
        expr2, plan2 = fin.letterbox_bars_expr("dynamic", 12.0, phrases=eye_phrases, height=1080)
        bar_eye = eval(expr2, {"__builtins__": {}}, {"t": 2.0, "abs": abs})
        bar_open = eval(expr2, {"__builtins__": {}}, {"t": 9.0, "abs": abs})
        self.assertGreaterEqual(bar_eye, 160.0)
        self.assertLess(bar_open, 140.0)
        self.assertEqual(plan2["tight_bar_px"], 178)

    def test_intro_outro_fade_and_optional_title_card(self):
        graph = fin.build_adjustment_graph(
            look="ember", duration=8.0, framing="full", title="UNDER PRESSURE",
        )
        self.assertIn("fade=t=in", graph)
        self.assertIn("fade=t=out", graph)
        self.assertIn("vignette=", graph)
        self.assertIn("drawtext=", graph)
        self.assertIn("UNDER PRESSURE", graph)
        self.assertTrue(graph.endswith("[out]"))

        untitled = fin.build_adjustment_graph(look="native", duration=6.0, framing="full")
        self.assertIn("fade=t=in", untitled)
        self.assertIn("fade=t=out", untitled)
        self.assertNotIn("drawtext=", untitled)

        passthrough = fin.build_adjustment_graph(
            look="native", duration=6.0, framing="full",
            title=None, intro_s=0, outro_s=0,
        )
        self.assertEqual(passthrough, "[0:v]null[out]")

        disabled = fin.build_adjustment_graph(
            look="ember", duration=6.0, framing="full",
            title=None, intro_s=0.0, outro_s=0.0,
        )
        self.assertNotIn("fade=t=in", disabled)
        self.assertNotIn("fade=t=out", disabled)
        self.assertTrue(disabled.endswith("[out]"))

    def test_breath_blackout_gated_to_in_breath_marks(self):
        left = {
            "clip": 1,
            "tail": {"y": 80, "r": 80, "g": 80, "b": 80, "bg_r": 20, "bg_g": 20, "bg_b": 20, "cx": 0.4, "cy": 0.4, "contrast": 30, "blob": 0.30},
            "exit": {"dx": 2, "dy": 0, "mag": 8},
        }
        right = {
            "clip": 2,
            "head": {"y": 90, "r": 90, "g": 80, "b": 70, "bg_r": 30, "bg_g": 30, "bg_b": 30, "cx": 0.5, "cy": 0.5, "contrast": 32, "blob": 0.31},
            "enter": {"dx": 2, "dy": 0, "mag": 8},
        }
        breath = {"kick": False, "snare": False, "bar": False, "accent": 0.4, "drop": 0.0, "in_breath": True}
        dry = dict(breath, in_breath=False)
        self.assertEqual(pick_join("flow", left, right, breath, "", False, False), "breath_blackout")
        self.assertNotEqual(pick_join("flow", left, right, dry, "", False, False), "breath_blackout")

        beats = [(0.5, 0.6, 0.6), (1.0, 0.7, 0.7), (1.5, 0.8, 0.85), (2.0, 0.7, 0.7), (2.5, 0.6, 0.6), (3.0, 0.5, 0.5)]
        plan = [
            {"start": 0.0, "end": 1.5, "excerpt": {"clip": 1, "start": 0.0, "dur": 1.5,
             "tail": left["tail"], "head": left["tail"], "exit": left["exit"], "enter": left["exit"]},
             "transition": "cut"},
            {"start": 1.5, "end": 3.0, "excerpt": {"clip": 2, "start": 0.0, "dur": 1.5,
             "tail": right["head"], "head": right["head"], "exit": right["enter"], "enter": right["enter"]},
             "transition": "cut", "planned_transition": "breath_blackout"},
        ]
        dressed = dress(plan, beats, 0.0, 3.0, style="flow", risers=[
            {"start": 0.4, "drop": 1.55, "breath_start": 1.40, "breath_end": 1.58},
        ])
        self.assertEqual(dressed[1]["transition"], "breath_blackout")

        plan_dry = [dict(plan[0]), dict(plan[1], planned_transition="breath_blackout")]
        dressed_dry = dress(plan_dry, beats, 0.0, 3.0, style="flow")
        self.assertNotEqual(dressed_dry[1]["transition"], "breath_blackout")

    def test_real_ffmpeg_intro_outro_graph_smoke(self):
        ff = media.ffmpeg()
        if not ff:
            self.skipTest("FFmpeg not available")
        graph = fin.build_adjustment_graph(
            look="native", duration=2.0, framing="full",
            title="UNDER PRESSURE", intro_s=0.75, outro_s=0.60,
            width=SMOKE_W, height=SMOKE_H, fps=SMOKE_FPS,
        )
        self.assertIn("fade=t=in", graph)
        self.assertIn("fade=t=out", graph)
        self.assertIn("vignette=", graph)
        self.assertIn("drawtext=", graph)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            src = folder / "src.mp4"
            dest = folder / "finished.mp4"
            render.run([
                "-f", "lavfi", "-i",
                f"color=c=0xCC8844:s={SMOKE_W}x{SMOKE_H}:r={SMOKE_FPS}:d=2.0",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src),
            ])
            fin.apply_adjustment_pass(
                render.run, src, dest, 48, graph, render._ENC_ARGS,
            )
            clip = media.inspect_mp4(dest)
            self.assertEqual(clip.frames, 48)
            argv = [
                str(ff), "-nostdin", "-v", "error", "-i", str(dest),
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ]
            decoded = list(media.ffmpeg_stream_frames(
                argv, SMOKE_W * SMOKE_H * 3, max_frames=50,
            ))
            self.assertEqual(len(decoded), 48)
            first = _frame_mean_luma(decoded[0])
            mid = _frame_mean_luma(decoded[24])
            last = _frame_mean_luma(decoded[-1])
            self.assertLess(first, mid)
            self.assertLess(last, mid)

    def test_render_burns_title_only_when_title_card_is_passed(self):
        ff = media.ffmpeg()
        if not ff:
            self.skipTest("FFmpeg not available")
        captured = []
        real_build = fin.build_adjustment_graph

        def spy_build(*args, **kwargs):
            graph = real_build(*args, **kwargs)
            captured.append({"title": kwargs.get("title"), "graph": graph})
            return graph

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            src = folder / "src.mp4"
            music = folder / "music.wav"
            render.run([
                "-f", "lavfi", "-i", "testsrc=duration=1.2:size=640x360:rate=24",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src),
            ])
            _write_silence_wav(music, seconds=1.2)
            clip = media.inspect_mp4(src)
            plan = [{
                "start": 0.0, "end": 1.0,
                "excerpt": {"clip": 1, "start": 0.0, "dur": 1.0},
                "transition": "cut", "effect": "none", "speed": "normal",
            }]
            with patch.object(fin, "build_adjustment_graph", side_effect=spy_build):
                render.render(
                    folder / "plain", [clip], plan, music, 1.0,
                    "AnimeEditor+ • 1s • work", look="native",
                    intro_s=0, outro_s=0,
                )
            self.assertTrue(captured)
            self.assertIsNone(captured[-1]["title"])
            self.assertNotIn("drawtext=", captured[-1]["graph"])
            self.assertNotIn("AnimeEditor+", captured[-1]["graph"])

            captured.clear()
            with patch.object(fin, "build_adjustment_graph", side_effect=spy_build):
                render.render(
                    folder / "titled", [clip], plan, music, 1.0,
                    "AnimeEditor+ • 1s • work", look="native",
                    title_card="UNDER PRESSURE", intro_s=0.75, outro_s=0.60,
                )
            self.assertEqual(captured[-1]["title"], "UNDER PRESSURE")
            self.assertIn("UNDER PRESSURE", captured[-1]["graph"])
            self.assertNotIn("AnimeEditor+", captured[-1]["graph"])


if __name__ == "__main__":
    unittest.main()
