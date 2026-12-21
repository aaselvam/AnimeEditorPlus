# AnimeEditor+

A Windows companion for DaVinci Resolve Free 18.6. Pick a local song, add local clips, and build a **15–60 second** AMV. With FFmpeg available, the app asks Cursor for a short brief, renders a 1080p24 MP4 with directed transitions, and writes a Final Cut Pro 7 XML timeline.

## Start

1. Use Python 3.11+ with `python` on PATH and a recent browser such as Edge or Chrome. No Python packages, plugin installation, or Resolve scripting settings are needed.
2. Double-click **[Start AnimeEditorPlus.bat](Start%20AnimeEditorPlus.bat)**, or run `python -B -S run.py` from this folder.
3. Keep the terminal open. If a tab doesn't open automatically, paste the printed `http://127.0.0.1:…` address into your browser. Use one tab per launcher. Close the tab and press Ctrl+C in the terminal to stop.

The app listens only on loopback. Local editing needs no internet connection. The launcher does not install software, open Resolve, or modify a Resolve project.

## Make an edit

1. **Choose song** or drop a file onto the soundtrack panel. Use MP3 or WAV for best compatibility (15 seconds to 20 minutes, up to 250 MB). Analysis runs on your computer. Steady percussion works best; tempo and accent detection are estimates.
2. Pick a duration, starting at 30 seconds by default. **Find highlight** selects a high-energy section. Drag the highlighted region or enter the start time in seconds to override it. Press play to check the section. Green marks indicate stronger accents.
3. **Choose clip folder** to use every video in a folder where it lives (nothing is uploaded; `.mov`, variable-rate, and odd-rate clips are converted once into `animeeditorplus_projects/_library/`). Each clip is described in `_library/catalog.json` and `_library/clips/<id>/describe.json`, and reused until the source file changes. **Add files** or dropping videos still works. Turn on **Allow low-res clips** to accept footage under 720p; it is upscaled to 1080p in the render. Check the clips you want to use. Clips without browser previews are opt-in.
4. Select **Directed transitions** for the story-arc brief plus match cuts and motion-led transitions, or **Cuts only** for the older beat-cut XML path. Add more footage than the target length for more variety.
5. Click **Build timeline**. The finished cut is saved in `Documents/animeeditorplus_projects/edits/` as `edit_1.mp4`, `edit_2.mp4`, and so on. Working files stay in `_work`. The song is the only timeline audio.

Put songs and clip folders in `_source/<project>/`, not in the project folder that holds finished cuts. See [IMPORT.md](IMPORT.md).

## Import in Resolve

1. Create a fresh project with a **24 fps** timeline. Choose **File → Import → Timeline** and select `AnimeEditorPlus.xml`.
2. Allow automatic source clip import. Enable sizing information if offered. For mixed resolutions, use **Scale entire image to fit**. Verify that the sequence is 1920×1080, 24 fps and that all media is online.
3. Check the first and last cuts against the song, both audio channels, and a strong-beat zoom in the Inspector. If Resolve ignores the scale keyframes, generate a new timeline with **Punch-ins · rendered**. This renders just the affected shots and leaves the original clips intact.

### Transitions

The rendered MP4 uses real two-clip overlaps: `dissolve`, `blur_dissolve`, `flash` (dip to white), `dip_black`, `zoom`, and `swoosh_left/right/up/down` (a slide with directional motion blur that follows the on-screen action). Most joins stay hard cuts or match cuts.

Resolve's FCP7 XML import only understands Cross Dissolve, Additive Dissolve, Dip to Color Dissolve, Edge Wipe, and a few other wipes and irises, so the XML carries the nearest of those (centered on the cut when the source has handles). For the real swoosh in Resolve, use the Fusion presets in `resolve_presets/Transitions/`: run `python -B -S -m src.resolve.presets install` (copies them to `%APPDATA%\Blackmagic Design\DaVinci Resolve\Support\Fusion\Templates\Edit\Transitions\AnimeEditorPlus`), restart Resolve, then drag **AEP Swoosh Left/Right/Up/Down** from *Effects → Fusion Transitions* onto the imported Edge Wipes. Resolve's built-in **Blur Dissolve** and **Brightness Flash** match `blur_dissolve` and `flash`.

### Build from the command line

`python -B -S build_project.py project2 "Polaris (Instrumental).m4a" sword_clips --seconds 20 --low --name POLARIS_SWORDS` reads `_source/project2/` and writes a versioned cut (`POLARIS_SWORDS_1.mp4`, `_2`, …) in `project2/`. Working files go to `_work/project2/`. Omit `--start` to use the detected highlight.

**Keep the entire session folder in place.** XML references absolute paths; moving files requires relinking. Closing or refreshing the tab clears in-memory selections, not exported files.

Use music and footage you have permission to edit and publish.

## Video compatibility

- Minimum source size: 1280×720, measured before scaling. The app prefers 1080p, rejects clips under 0.35 seconds, and limits individual files to 2 GB.
- Without extra tools, use constant-rate H.264 MP4 at 23.976, 24, 25, 29.97, 30, 48, 50, 59.94 or 60 fps. For the most predictable interchange use 24 fps; mixed-rate source frame rounding depends on Resolve.
- For other formats, variable frame rates, or rendered effects, FFmpeg with `libx264` is needed. The app looks in `tools/ffmpeg.exe`, then PATH, then `Documents/twitchdownloader/ffmpeg.exe`. Conversion keeps the native size at 24 fps; the render scales and crops to 1920×1080.

## Offline checks

Run `python -B -S -m unittest discover -s tests -v`. With Node 18+ available, also run `node tests/interface.test.js`. Node is not needed to run the app.

These checks cover timing, shot selection, XML structure, WAV length, media metadata, and interface logic. They do not launch a browser or Resolve, or test FFmpeg. The final import and effect compatibility check must be done in Resolve with playable footage.
