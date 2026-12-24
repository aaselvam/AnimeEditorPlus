"""GUI launches must leave run.py's Windows Job Object so browsers are not quota-killed."""
import os
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import run


class _DialogProc:
    returncode = 0

    def communicate(self, timeout=None):
        return b"C:\\clips", b""

    def kill(self):
        pass


class BreakawayLaunchTests(unittest.TestCase):
    def test_open_browser_breaks_away_on_windows(self):
        url = "http://127.0.0.1:9/"
        with (patch.object(run.os, "name", "nt"),
              patch.object(run.subprocess, "Popen") as popen,
              patch.object(run.webbrowser, "open") as browser):
            run.open_browser(url)
        popen.assert_called_once()
        args, kwargs = popen.call_args
        self.assertEqual(args[0], ["rundll32.exe", "url.dll,FileProtocolHandler", url])
        flags = kwargs["creationflags"]
        self.assertTrue(flags & getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000))
        self.assertTrue(flags & getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
        browser.assert_not_called()

    def test_open_browser_falls_back_when_breakaway_is_denied(self):
        url = "http://127.0.0.1:9/"
        with (patch.object(run.os, "name", "nt"),
              patch.object(run.subprocess, "Popen", side_effect=PermissionError("denied")),
              patch.object(run.webbrowser, "open") as browser):
            run.open_browser(url)
        browser.assert_called_once_with(url)

    def test_open_browser_uses_webbrowser_off_windows(self):
        url = "http://127.0.0.1:9/"
        with (patch.object(run.os, "name", "posix"),
              patch.object(run.subprocess, "Popen") as popen,
              patch.object(run.webbrowser, "open") as browser):
            run.open_browser(url)
        popen.assert_not_called()
        browser.assert_called_once_with(url)

    def test_run_dialog_breaks_away_on_windows(self):
        with (patch.object(run.os, "name", "nt"),
              patch.object(run, "focus_dialog"),
              patch.object(run.subprocess, "Popen", return_value=_DialogProc()) as popen):
            chosen = run.run_dialog("Write-Output hi", "Choose a song", "Could not open the song picker.")
        self.assertEqual(chosen, "C:\\clips")
        flags = popen.call_args.kwargs["creationflags"]
        self.assertTrue(flags & getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000))
        self.assertTrue(flags & getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
        self.assertEqual(popen.call_args.args[0][:4], ["powershell", "-NoProfile", "-STA", "-Command"])

    def test_run_dialog_retries_without_breakaway_on_access_denied(self):
        denied = OSError("Access is denied")
        denied.winerror = 5
        calls = []

        def fake_popen(*args, **kwargs):
            calls.append(kwargs.get("creationflags", 0))
            if len(calls) == 1:
                raise denied
            return _DialogProc()

        with (patch.object(run.os, "name", "nt"),
              patch.object(run, "focus_dialog"),
              patch.object(run.subprocess, "Popen", side_effect=fake_popen)):
            chosen = run.run_dialog("Write-Output hi", "Choose a song", "Could not open the song picker.")
        self.assertEqual(chosen, "C:\\clips")
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0] & getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000))
        self.assertFalse(calls[1] & getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000))
        self.assertTrue(calls[1] & getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))

    def test_run_dialog_retries_without_breakaway_on_permission_error(self):
        calls = []

        def fake_popen(*args, **kwargs):
            calls.append(kwargs.get("creationflags", 0))
            if len(calls) == 1:
                raise PermissionError("denied")
            return _DialogProc()

        with (patch.object(run.os, "name", "nt"),
              patch.object(run, "focus_dialog"),
              patch.object(run.subprocess, "Popen", side_effect=fake_popen)):
            run.run_dialog("Write-Output hi", "Choose a song", "Could not open the song picker.")
        self.assertEqual(len(calls), 2)
        self.assertFalse(calls[1] & getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000))

    def test_run_dialog_raises_on_non_access_denied_oserror(self):
        missing = FileNotFoundError("powershell missing")
        with (patch.object(run.os, "name", "nt"),
              patch.object(run, "focus_dialog"),
              patch.object(run.subprocess, "Popen", side_effect=missing) as popen):
            with self.assertRaises(ValueError) as raised:
                run.run_dialog("Write-Output hi", "Choose a song", "Could not open the song picker.")
        self.assertIn("Could not open the song picker.", str(raised.exception))
        self.assertIn("powershell missing", str(raised.exception))
        popen.assert_called_once()

    def test_open_folder_breaks_away_on_windows(self):
        folder = r"C:\edits"
        with (patch.object(run.os, "name", "nt"),
              patch.object(run.subprocess, "Popen") as popen,
              patch.object(run.os, "startfile") as startfile):
            run.open_folder(folder)
        popen.assert_called_once()
        self.assertEqual(popen.call_args.args[0], ["explorer.exe", folder])
        flags = popen.call_args.kwargs["creationflags"]
        self.assertTrue(flags & getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000))
        startfile.assert_not_called()

    def test_open_browser_passes_special_characters_without_cmd(self):
        url = "http://127.0.0.1:9/path?a=1&b=%TEMP%&(x)|y^z"
        with (patch.object(run.os, "name", "nt"),
              patch.object(run.subprocess, "Popen") as popen,
              patch.object(run.webbrowser, "open") as browser):
            run.open_browser(url)
        argv = popen.call_args.args[0]
        self.assertEqual(argv, ["rundll32.exe", "url.dll,FileProtocolHandler", url])
        self.assertNotIn("cmd", argv)
        self.assertNotIn("cmd.exe", argv)
        self.assertEqual(argv[-1], url)
        browser.assert_not_called()

    def test_open_folder_passes_special_characters_without_cmd(self):
        folder = r"C:\edits & clips (%TEMP%)\show (final)"
        with (patch.object(run.os, "name", "nt"),
              patch.object(run.subprocess, "Popen") as popen,
              patch.object(run.os, "startfile") as startfile):
            run.open_folder(folder)
        argv = popen.call_args.args[0]
        self.assertEqual(argv, ["explorer.exe", folder])
        self.assertNotIn("cmd", argv)
        self.assertNotIn("cmd.exe", argv)
        self.assertEqual(argv[-1], folder)
        startfile.assert_not_called()

    def test_open_folder_falls_back_when_breakaway_is_denied(self):
        folder = r"C:\edits"
        with (patch.object(run.os, "name", "nt"),
              patch.object(run.subprocess, "Popen", side_effect=OSError("denied")),
              patch.object(run.os, "startfile") as startfile):
            run.open_folder(folder)
        startfile.assert_called_once_with(folder)

    @unittest.skipUnless(os.name == "nt", "Windows Job Object flags")
    def test_run_dialog_flags_launch_powershell(self):
        flags = run._gui_creationflags(True)
        try:
            done = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", "exit 0"],
                creationflags=flags,
                capture_output=True,
                timeout=30,
            )
        except PermissionError:
            done = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", "exit 0"],
                creationflags=run._gui_creationflags(False),
                capture_output=True,
                timeout=30,
            )
        except OSError as exc:
            if getattr(exc, "winerror", None) != 5:
                raise
            done = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", "exit 0"],
                creationflags=run._gui_creationflags(False),
                capture_output=True,
                timeout=30,
            )
        self.assertEqual(done.returncode, 0, done.stderr)


class FolderRouteBreakawayTests(unittest.TestCase):
    def test_folder_route_uses_open_folder(self):
        project = SimpleNamespace(last_video=None, last_export=SimpleNamespace(parent=r"C:\edits"))
        with patch.object(run, "open_folder") as opener:
            result = run.Project.action(project, "/folder", {})
        self.assertEqual(result, {})
        opener.assert_called_once_with(r"C:\edits")
