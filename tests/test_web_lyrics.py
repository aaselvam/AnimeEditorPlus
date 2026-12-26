"""Pure-stdlib unit tests for web lyrics search, filename cleaning, and GT alignment.

Run with: python -B -S -m unittest tests/test_web_lyrics.py -v
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.editor import lyrics


class CleanSongQueryTests(unittest.TestCase):
    def test_real_user_filenames(self):
        cases = [
            (
                "Cali Man - EsDeeKid, Rico Ace - SoundLoadMate.com.mp3",
                "EsDeeKid, Rico Ace",
                "Cali Man",
            ),
            (
                "Carly Rae Jepsen - Run Away With Me [Bass Boosted].m4a",
                "Carly Rae Jepsen",
                "Run Away With Me",
            ),
            (
                "Paramore - Misery Business (HQ).m4a",
                "Paramore",
                "Misery Business",
            ),
            (
                "Power_4_KLICKAUD.mp3",
                "",
                "Power",
            ),
            (
                "NewJeans - OMG (BRLLNT Remix).mp3",
                "NewJeans",
                "OMG",
            ),
            (
                "Like That - Future, Metro Boomin, Kendrick Lamar - SoundLoadMate.com.mp3",
                "Future, Metro Boomin, Kendrick Lamar",
                "Like That",
            ),
        ]
        for raw, exp_artist, exp_title in cases:
            with self.subTest(raw=raw):
                got = lyrics.clean_song_query(raw)
                self.assertEqual(got["artist"], exp_artist, got)
                self.assertEqual(got["title"], exp_title, got)
                self.assertTrue(got["query"], got)

    def test_strips_extra_tags_feat_and_track_numbers(self):
        got = lyrics.clean_song_query(
            "03. Artist Name - My Song (Official Video) (Lyrics) (From The Movie) feat. Someone.mp3"
        )
        self.assertEqual(got["artist"], "Artist Name", got)
        self.assertEqual(got["title"], "My Song", got)


class FetchWebLyricsTests(unittest.TestCase):
    def test_lrclib_get_synced_hit(self):
        payload = {
            "trackName": "Misery Business",
            "artistName": "Paramore",
            "duration": 211,
            "syncedLyrics": "[00:01.00] I'm in the business of misery\n[00:03.50] Let's take it from the top",
            "plainLyrics": "I'm in the business of misery\nLet's take it from the top",
        }
        with mock.patch.object(lyrics, "_http_get_json", return_value=payload) as mocked:
            hit = lyrics.fetch_web_lyrics("Paramore", "Misery Business", duration_s=211.0, timeout=6.0)
        self.assertIsNotNone(hit)
        self.assertEqual(hit["source"], "lrclib_synced")
        self.assertIn("[00:01.00]", hit["synced_lrc"])
        self.assertEqual(hit["artist_name"], "Paramore")
        self.assertEqual(hit["track_name"], "Misery Business")
        self.assertEqual(mocked.call_args.kwargs.get("timeout"), 6.0)

    def test_lrclib_search_prefers_synced_and_duration_match(self):
        search_items = [
            {
                "trackName": "Run Away With Me",
                "artistName": "Carly Rae Jepsen",
                "duration": 310,
                "syncedLyrics": "[00:00.50] Wrong long remix",
            },
            {
                "trackName": "Run Away With Me",
                "artistName": "Carly Rae Jepsen",
                "duration": 251,
                "plainLyrics": "Plain only",
            },
            {
                "trackName": "Run Away With Me",
                "artistName": "Carly Rae Jepsen",
                "duration": 252,
                "syncedLyrics": "[00:00.50] Exact synced match",
            },
        ]

        def fake_get(url, timeout=6.0):
            if "/api/get?" in url:
                return None
            if "/api/search?" in url:
                return search_items
            return None

        with mock.patch.object(lyrics, "_http_get_json", side_effect=fake_get):
            hit = lyrics.fetch_web_lyrics("Carly Rae Jepsen", "Run Away With Me", duration_s=251.0)
        self.assertIsNotNone(hit)
        self.assertEqual(hit["source"], "lrclib_synced")
        self.assertIn("Exact synced match", hit["synced_lrc"])

    def test_lrclib_plain_when_no_synced(self):
        plain_payload = {
            "trackName": "Track X",
            "artistName": "Artist Y",
            "plainLyrics": "Line one\nLine two",
        }
        with mock.patch.object(lyrics, "_http_get_json", return_value=plain_payload):
            hit = lyrics.fetch_web_lyrics("Artist Y", "Track X")
        self.assertIsNotNone(hit)
        self.assertEqual(hit["source"], "lrclib_plain")
        self.assertIsNone(hit["synced_lrc"])
        self.assertEqual(hit["plain_lyrics"], "Line one\nLine two")

    def test_lyrics_ovh_fallback(self):
        calls = []

        def fake_get(url, timeout=6.0):
            calls.append(url)
            if "api.lyrics.ovh" in url:
                return {"lyrics": "Ground truth line one\nGround truth line two"}
            return None

        with mock.patch.object(lyrics, "_http_get_json", side_effect=fake_get):
            hit = lyrics.fetch_web_lyrics("Paramore", "Misery Business")
        self.assertIsNotNone(hit)
        self.assertEqual(hit["source"], "lyrics_ovh")
        self.assertIsNone(hit["synced_lrc"])
        self.assertIn("Ground truth line one", hit["plain_lyrics"])
        self.assertTrue(any("api.lyrics.ovh/v1/Paramore/Misery%20Business" in u for u in calls))

    def test_offline_returns_none_gracefully(self):
        with mock.patch.object(lyrics, "_http_get_json", return_value=None):
            hit = lyrics.fetch_web_lyrics("Paramore", "Misery Business")
        self.assertIsNone(hit)


class GroundTruthAlignmentTests(unittest.TestCase):
    def test_fuzzy_alignment_fixes_misheard_and_preserves_timestamps(self):
        whisper_packed = {
            "format": "faster_whisper",
            "words": [
                {"start": 1.00, "end": 1.25, "word": "I'm"},
                {"start": 1.25, "end": 1.40, "word": "in"},
                {"start": 1.40, "end": 1.55, "word": "the"},
                {"start": 1.55, "end": 2.00, "word": "busyness"},   # misheard
                {"start": 2.00, "end": 2.20, "word": "of"},
                {"start": 2.20, "end": 2.85, "word": "mystery"},    # misheard
            ],
            "lines": [],
        }
        gt = "[Chorus]\nI'm in the business of misery"
        aligned = lyrics.align_ground_truth_words(whisper_packed, gt)
        self.assertTrue(aligned["ground_truth_aligned"])
        toks = [w["word"] for w in aligned["words"]]
        self.assertEqual(toks, ["I'm", "in", "the", "business", "of", "misery"])
        # Timestamps preserved identically on 1:1 replacement
        self.assertAlmostEqual(aligned["words"][3]["start"], 1.55, places=3)
        self.assertAlmostEqual(aligned["words"][3]["end"], 2.00, places=3)
        self.assertAlmostEqual(aligned["words"][5]["start"], 2.20, places=3)
        self.assertAlmostEqual(aligned["words"][5]["end"], 2.85, places=3)

    def test_alignment_interpolates_dropped_word_monotonically(self):
        whisper_packed = {
            "format": "faster_whisper",
            "words": [
                {"start": 0.50, "end": 0.90, "word": "Run"},
                {"start": 1.50, "end": 1.90, "word": "with"},
                {"start": 1.90, "end": 2.30, "word": "me"},
            ],
        }
        aligned = lyrics.align_ground_truth_words(whisper_packed, "Run away with me")
        toks = [w["word"] for w in aligned["words"]]
        self.assertEqual(toks, ["Run", "away", "with", "me"])
        starts = [w["start"] for w in aligned["words"]]
        self.assertEqual(starts, sorted(starts))
        self.assertGreaterEqual(aligned["words"][1]["start"], 0.90)
        self.assertLessEqual(aligned["words"][1]["end"], 1.50)


class ResolveLyricsPriorityTests(unittest.TestCase):
    def test_priority_explicit_then_cache_then_web(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            explicit = work / "explicit.lrc"
            explicit.write_text("[00:01.00] Explicit lyric", encoding="utf-8")
            cached = work / "lyrics.json"
            cached.write_text(json.dumps({
                "format": "json",
                "lines": [{"start": 2.0, "end": 3.0, "text": "Cached lyric", "words": [{"start": 2.0, "end": 3.0, "word": "Cached"}]}],
            }), encoding="utf-8")

            with mock.patch.object(lyrics, "fetch_web_lyrics") as web_mock:
                got_exp = lyrics.resolve_lyrics(work=work, explicit_path=explicit, song_path="Artist - Song.mp3")
                self.assertIn("Explicit", got_exp["lines"][0]["text"])
                web_mock.assert_not_called()

                got_cache = lyrics.resolve_lyrics(work=work, song_path="Artist - Song.mp3")
                self.assertIn("Cached", got_cache["lines"][0]["text"])
                web_mock.assert_not_called()

    def test_resolve_web_synced_writes_cache(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            fake_hit = {
                "source": "lrclib_synced",
                "synced_lrc": "[00:01.00] Hello world\n[00:03.00] Next line",
                "plain_lyrics": None,
                "track_name": "Misery Business",
                "artist_name": "Paramore",
            }
            with mock.patch.object(lyrics, "fetch_web_lyrics", return_value=fake_hit):
                got = lyrics.resolve_lyrics(work=work, song_path="Paramore - Misery Business (HQ).m4a")
            self.assertEqual(got["source"], "lrclib_synced")
            self.assertTrue((work / "lyrics.json").is_file())
            self.assertGreaterEqual(len(got["words"]), 4)

    def test_resolve_web_plain_invokes_aligner(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            fake_hit = {
                "source": "lyrics_ovh",
                "synced_lrc": None,
                "plain_lyrics": "Run away with me",
                "track_name": "Run Away With Me",
                "artist_name": "Carly Rae Jepsen",
            }
            seen = {}

            def fake_aligner(song_path, gt_text, out_dir):
                seen["song_path"] = song_path
                seen["gt_text"] = gt_text
                return {
                    "format": "faster_whisper",
                    "ground_truth_aligned": True,
                    "lines": [{"start": 0.5, "end": 2.0, "text": gt_text, "words": [{"start": 0.5, "end": 0.9, "word": "Run"}]}],
                    "words": [{"start": 0.5, "end": 0.9, "word": "Run"}],
                }

            with mock.patch.object(lyrics, "fetch_web_lyrics", return_value=fake_hit):
                got = lyrics.resolve_lyrics(
                    work=work,
                    song_path="Carly Rae Jepsen - Run Away With Me [Bass Boosted].m4a",
                    aligner=fake_aligner,
                )
            self.assertEqual(seen["gt_text"], "Run away with me")
            self.assertTrue((work / "ground_truth.txt").is_file())
            self.assertTrue(got["ground_truth_aligned"])
            self.assertTrue((work / "lyrics.json").is_file())


if __name__ == "__main__":
    unittest.main()
