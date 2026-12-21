# AnimeEditor+

A Windows companion for DaVinci Resolve Free 18.6. Pick a song, collect footage, and build a **15–60 second editable timeline**. The output is a Final Cut Pro 7 XML file, linked video clips, and a stereo WAV. Render the finished video in Resolve.

## Start

1. Use Python 3.11+ with `python` on PATH and a recent browser such as Edge or Chrome. No Python packages, plugin installation, or Resolve scripting settings are needed.
2. Double-click **[Start AnimeEditorPlus.bat](Start%20AnimeEditorPlus.bat)**, or run `python -B -S run.py` from this folder.
3. Keep the terminal open. If a tab doesn't open automatically, paste the printed `http://127.0.0.1:…` address into your browser. Use one tab per launcher. Close the tab and press Ctrl+C in the terminal to stop.

The app listens only on loopback. Local editing needs no internet connection. The launcher does not install software, open Resolve, or modify a Resolve project.

## Make an edit

1. **Choose song** or drop a file onto the soundtrack panel. Use MP3 or WAV for best compatibility (15 seconds to 20 minutes, up to 250 MB). Analysis runs on your computer. Steady percussion works best; tempo and accent detection are estimates.
2. Pick a duration, starting at 30 seconds by default. **Find highlight** selects a high-energy section. Drag the highlighted region or enter the start time in seconds to override it. Press play to check the section. Green marks indicate stronger accents.
3. **Add local clips** or drop videos onto the footage panel. The simplest starting point is several 1920×1080, 24 fps, 8-bit H.264 MP4s. See below for online search. Check the clips you want to use. Clips without browser previews are opt-in.
4. Select **Punch-ins · editable** for scale keyframes on strong accents, **Cuts only** for clean cuts, or **Punch-ins · rendered** with optional FFmpeg. The app samples motion, favors faster footage in louder sections, and distributes shots without reusing source ranges within a clip. Add more footage than the target length for more variety.
5. Click **Build timeline** and **Show XML in folder**. Each build gets a separate folder under `projects/<session>/`. The song is the only timeline audio.

## Import in Resolve

1. Create a fresh project with a **24 fps** timeline. Choose **File → Import → Timeline** and select `AnimeEditorPlus.xml`.
2. Allow automatic source clip import. Enable sizing information if offered. For mixed resolutions, use **Scale entire image to fit**. Verify that the sequence is 1920×1080, 24 fps and that all media is online.
3. Check the first and last cuts against the song, both audio channels, and a strong-beat zoom in the Inspector. If Resolve ignores the scale keyframes, generate a new timeline with **Punch-ins · rendered**. This renders just the affected shots and leaves the original clips intact.

**Keep the entire session folder in place.** XML references absolute paths in `media/` and `edit-…/`; moving files requires relinking. Imported videos are copied, so budget disk space accordingly. Closing or refreshing the tab clears in-memory selections, not exported files. Delete unused session folders only after checking that Resolve no longer needs them.

## Optional online clips

Use **Clip source** to provide your own [Tsukyio personal developer key](https://tsukyio.com/developers) with vault read access. For this single-user client, the key stays in tab memory and passes through the local service for API requests. It is not saved in the project. Do not commit keys or share a key across users.

Search by title and click **Preview** to stream a candidate through a temporary signed URL. Check the desired results, then choose **Approve & download**. Only approved downloads are saved as source files. Preview playback itself uses network data. The app allows signed media URLs on Tsukyio domains only. Access, results, and availability depend on the provider; local editing remains available without a key.

Use music and footage you have permission to edit and publish. Provider access does not grant publication rights. This app does not scrape AnimeClips. You can import files you obtained manually.

## Video compatibility

- Minimum source size: 1280×720, measured before scaling. The app prefers 1080p, rejects clips under 0.35 seconds, and limits individual files to 2 GB.
- Without extra tools, use constant-rate H.264 MP4 at 23.976, 24, 25, 29.97, 30, 48, 50, 59.94 or 60 fps. For the most predictable interchange use 24 fps; mixed-rate source frame rounding depends on Resolve.
- For other formats, variable frame rates, or rendered effects, optionally put a trusted Windows FFmpeg build with `libx264` in **`tools/ffmpeg.exe`** and **`tools/ffprobe.exe`**, then restart. These binaries are not bundled. Conversion targets 1080p24 with aspect-preserving padding. The app uses only the copies in `tools/`, not a system-wide installation.

## Offline checks

Run `python -B -S -m unittest discover -s tests -v`. With Node 18+ available, also run `node tests/interface.test.js`. Node is not needed to run the app.

These checks cover timing, shot selection, XML structure, WAV length, media metadata, simulated Tsukyio requests, and interface logic. They do not launch a browser or Resolve, contact a live provider, or test FFmpeg. The final import and effect compatibility check must be done in Resolve with playable footage.
