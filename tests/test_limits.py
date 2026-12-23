"""Resource-cap contracts. These checks do not start FFmpeg or encode video."""
import unittest
from unittest import mock

from src.editor import limits


class LimitTests(unittest.TestCase):
    def test_ffmpeg_args_hide_the_gpu_and_cap_threads(self):
        args = limits.ffmpeg_args([
            "ffmpeg", "-nostdin", "-i", "clip.mp4", "-c:v", "libx264", "out.mp4"])
        self.assertEqual(args[args.index("-hwaccel") + 1], "none")
        self.assertEqual(args[args.index("-threads") + 1], "2")
        self.assertEqual(args[args.index("-filter_threads") + 1], "1")
        self.assertIn("threads=2", args[args.index("-x264-params") + 1])
        self.assertEqual(args.count("-nostdin"), 1)

    def test_ffprobe_is_left_alone(self):
        args = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "clip.mp4"]
        self.assertEqual(limits.ffmpeg_args(args), args)

    def test_memory_readings_are_positive(self):
        self.assertGreater(limits.available_ram(), 0)
        self.assertGreater(limits.available_commit(), 0)

    def test_caps_stay_strict(self):
        self.assertEqual(limits.JOB_MEMORY, 2 * 1024 ** 3)
        self.assertEqual(limits.ENCODE_MEMORY, 3 * 1024 ** 3)
        self.assertEqual(limits.CPU_PERCENT, 25)
        self.assertEqual(limits.THREADS, 2)
        self.assertEqual(limits.VRAM_BYTES, 0)
        self.assertEqual(limits.MIN_FREE_RAM, 1536 * 1024 ** 2)
        self.assertEqual(limits.MIN_FREE_COMMIT, 2 * 1024 ** 3)
        self.assertLessEqual(limits.MAX_CAPTURE, 64 * 1024 ** 2)

    def test_banner_reports_headroom(self):
        text = limits.banner()
        self.assertIn("Resource caps:", text)
        self.assertIn("RAM free", text)
        self.assertIn("commit free", text)
        self.assertIn("0 bytes of GPU memory", text)

    def test_top_commit_processes_lists_named_consumers(self):
        rows = limits.top_commit_processes()
        self.assertIsInstance(rows, list)
        if rows:
            name, pid, commit = rows[0]
            self.assertTrue(name)
            self.assertGreater(pid, 0)
            self.assertGreater(commit, 0)
            commits = [item[2] for item in rows]
            self.assertEqual(commits, sorted(commits, reverse=True))

    def test_headroom_error_names_commit_and_consumers(self):
        with mock.patch.object(limits, "available_ram", return_value=8 * 1024 ** 3), \
             mock.patch.object(limits, "available_commit", return_value=100 * 1024 ** 2), \
             mock.patch.object(limits, "top_commit_processes",
                               return_value=[("RuntimeBroker.exe", 21044, 24 * 1024 ** 3)]), \
             mock.patch.object(limits.time, "sleep"):
            with self.assertRaises(ValueError) as caught:
                limits.ensure_headroom()
        text = str(caught.exception)
        self.assertIn("100 MB of commit is free", text)
        self.assertIn("2048 MB of commit", text)
        self.assertIn("Free RAM is", text)
        self.assertIn("job cap is 2 GB", text)
        self.assertIn("RuntimeBroker.exe (PID 21044)", text)

    def test_headroom_rechecks_before_failing(self):
        commits = [100 * 1024 ** 2, 3 * 1024 ** 3]
        with mock.patch.object(limits, "available_ram", return_value=8 * 1024 ** 3), \
             mock.patch.object(limits, "available_commit", side_effect=commits), \
             mock.patch.object(limits.time, "sleep") as slept:
            limits.ensure_headroom()
        slept.assert_called_once_with(limits.HEADROOM_RECHECK_SECONDS)

    def test_ffmpeg_args_caps_every_input_and_places_x264_before_output(self):
        args = limits.ffmpeg_args([
            "ffmpeg", "-i", "a.mp4", "-i", "b.mp4", "-filter_complex", "concat",
            "-c:v", "libx264", "-crf", "16", "out.mp4",
        ])
        self.assertEqual(args.count("-hwaccel"), 2)
        # Every -i must be preceded by software decode and thread cap.
        for idx, token in enumerate(args):
            if token == "-i":
                self.assertIn("-hwaccel", args[max(0, idx - 4):idx])
                self.assertIn("-threads", args[max(0, idx - 4):idx])
        x264_idx = args.index("-x264-params")
        self.assertLess(x264_idx, args.index("out.mp4"))
        self.assertIn("rc-lookahead=20", args[x264_idx + 1])
        self.assertIn("lookahead-threads=1", args[x264_idx + 1])
        # Explicit output -threads must not be duplicated.
        capped = limits.ffmpeg_args([
            "ffmpeg", "-i", "a.mp4", "-c:v", "libx264", "-threads", "1", "out.mp4",
        ])
        last_input = capped.index("-i")
        out_threads = [i for i in range(last_input + 1, len(capped)) if capped[i] == "-threads"]
        self.assertEqual(len(out_threads), 1)
        self.assertEqual(capped[out_threads[0] + 1], "1")
