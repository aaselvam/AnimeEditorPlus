# AnimeEditor+

A Windows companion for DaVinci Resolve Free 18.6. Pick a local song and local clips, and build a **15–60 second** AMV. With FFmpeg available, the app asks Cursor for a short brief, renders a 1080p24 MP4 with directed transitions, and writes a Final Cut Pro 7 XML timeline.

The app imports only the Python standard library. CLIP encoding is a separate local step and is not imported by the companion.

Developer and agent notes live in [docs/README.md](docs/README.md). That folder documents each module, the build pipeline, the resource caps, and the measured bottlenecks.

> **Branching rule:** `main` keeps a single canonical editing pipeline (the motion-led `beam` flow planner). Do not add legacy fallbacks or alternate editing modes to `main` — if you want to build or experiment with a new mode, create a new git branch for it.

## Folder layout

Songs, footage, and derived clip data live in `Documents/animeeditorplus_projects/`. Each kind of file has one place:

```
Documents/animeeditorplus_projects/
  audio/                  songs only
  footage/
    flcl/                 source clips
    swords/
    yutapon_cubes/        source clips, plus a Sakuga JSON sidecar per post
  library/
    index.json            one record per clip
    <id>/
      describe.json       framing and motion
      handles.json        cut handles, once a build has scanned them
      story.json          what happens in the clip, once a build has logged it
      embed.json          CLIP vectors for the cut handles, once encoded
      thumb.jpg
  edits/                  finished MP4s
  work/                   scratch. Safe to delete
```

A clip is **ready** when it has a description and a playable file. Embeddings remain optional and improve join matching after `encode_embeddings.py`. Ready clips are reused. They are not imported or described again.

## Start

1. Use Python 3.11+ with `python` on PATH and a recent browser such as Edge or Chrome. No Python packages, plugin installation, or Resolve scripting settings are needed.
2. Double-click **Start AnimeEditorPlus.bat**, or run `python -B -S run.py` from this folder.
3. Keep the terminal open. If a tab doesn't open automatically, paste the printed `http://127.0.0.1:…` address into your browser. Use one tab per launcher. Close the tab and press Ctrl+C in the terminal to stop.

The app listens only on loopback. The launcher does not install software, open Resolve, or modify a Resolve project.

The process is capped at 2 GB of RAM, 25% of the CPU, two worker threads, and no GPU memory. FFmpeg runs one job at a time, with software decode only. CLIP encoding is capped at 3 GB of RAM and stays on the CPU. A second copy of the app will not start while one copy is already running. If less than 1.5 GB of system RAM or 2 GB of commit is free, the next FFmpeg step waits 2 seconds, checks again, and then stops if the machine is still low. The error names free RAM, free commit, and the processes holding the most commit. GPU memory is not used as extra system RAM.

## Make an edit

1. **Choose song** or drop a file onto the soundtrack panel. Use MP3 or WAV for best compatibility (15 seconds to 20 minutes, up to 250 MB). Analysis runs on your computer. Cuts and transitions lock to detected beats and kicks.
2. Pick a duration, starting at 30 seconds by default, then **Confirm length**. **Find highlight** selects a high-energy section. Drag the highlighted region or enter the start time in seconds to override it. After confirm, click inside the selection to jump and play from that point, use **Mark transitions** to place cut spots, and nudge **Start** / **End** to cover a few more notes.
3. Click **Load ready clips** to add every clip that already has a description and a playable file. This does not scan source files or write new descriptions. The yutapon cubes set is the ready set, and it is under 720p; loading it does not require the low-res toggle.
4. **Choose folder** only for footage that is not ready yet. **Allow low-res clips** is on by default, so sources under 720p are kept. Turn it off to require 1280×720. A clip is described once, then reused until the source file size changes. **Add files** and dropping videos still work.
5. Pick a **Flow style** and check the clips you want to use. Clips are grouped by footage folder. **Select all**, **Select none**, and the folder checkbox make a short list without scrolling through every row. **Delete** removes a loaded clip and its saved data: the app’s video copies, library description, scans, story, embeddings, thumbnail, and Sakuga sidecar.
6. Write a **director note** when you know the cut. That note is the edit: logo, then the computer guy, then the fight. The director follows that order and uses a hard cut when the picture continues. When two shots do not match, a directional blur sells the speed, including a left-to-right smear into a body moving the other way. The note is a short assignment. The model can look up handles and how two frames join, instead of receiving every clip in one dump.
7. Click **Build timeline**. The finished cut is saved in `edits/` as `edit_1.mp4`, `edit_2.mp4`, and so on. Scratch stays in `work/`. The song is the only timeline audio.

Shots stay on the beat and are held about 1.25–2.5 seconds so the action can be read. A hard kick can cut a little sooner. Most joins stay hard cuts.

## Add footage

1. Put the song in `audio/`. MP3, WAV, and M4A all work.
2. Put the clips in one folder under `footage/`, for example `footage/swords/`. MP4, MOV, MKV, WEBM, and AVI are accepted. A Sakuga post can keep its JSON sidecar next to the video. In the app, **Sakuga** downloads a batch from Sakugabooru: type the tags and how many clips, up to 20. Safe posts only. Sources under 720p are kept, and the download pauses between files.
3. In the app, choose that folder. The first visit writes `library/<id>/describe.json`. The next visit reuses it.

To let the director match cut frames that look alike, encode that folder once:

```
python encode_embeddings.py yutapon_cubes
```

Run that command without `-S`. It needs FFmpeg plus a user install of CPU PyTorch and OpenCLIP (`open_clip_torch`). Vectors are written to `library/<id>/embed.json`. A clip whose source file is unchanged is skipped. `--force` encodes it again.

Handle embeddings use CLIP ViT-B/32. Each clip stores at most 8 cut-handle frames (`enter`, `peak`, `impact`, `exit`), not every frame. Tag overlap picks the kind of motion. Cosine similarity breaks ties between clips that share tags. Tags on nearly every clip, including `yutapon_cubes` and `yutaka_nakamura`, do not separate one join from another.

The yutapon cubes set is 20 Sakugabooru posts tagged `yutaka_nakamura yutapon_cubes`, at 854×480. Sidecars sit next to the videos in `footage/yutapon_cubes/`. `manifest.json` lists the set.

## Command-line build

```
python -B -S build_project.py "Polaris (Instrumental).m4a" swords --seconds 20 --low --name POLARIS_SWORDS
```

`--style` chooses how joins flow. `flow` hard-cuts matching shapes and smears the rest (ember grade), including a blur that sells speed when the next shot is coming the other way. `ink` is a monochrome flash cut. `leak` blows color across impacts. `zoom` punches through close-ups. `whip` keeps screen direction moving with directional blur. `mix` uses all of those in one cut. `--note` is the cut itself. The editor follows that story and does not swap those shots for a closer visual match. Clips tagged `genga` or `production_materials` are skipped.

```
python -B -S build_project.py TRUST.m4a nakamura --seconds 24 --low --style flow --name TRUST_FLOW
```

The song is read from `audio/` and the clips from `footage/swords/`. Ready clips are loaded from `library/` without a new description. Finished cuts are `edits/POLARIS_SWORDS_1.mp4`, `_2`, and so on. Omit `--start` to use the detected highlight. `--low` is only needed for new clips under 720p.

```
python -B -S build_project.py AKIRA.m4a yutapon_cubes --seconds 20 --name AKIRA_CUBES
```

## Import in Resolve

1. Create a fresh project with a **24 fps** timeline. Choose **File → Import → Timeline** and select `AnimeEditorPlus.xml` from the scratch folder for that build.
2. Allow automatic source clip import. Enable sizing information if offered. For mixed resolutions, use **Scale entire image to fit**. Verify that the sequence is 1920×1080, 24 fps and that all media is online.
3. Check the first and last cuts against the song and both audio channels. The rendered MP4 already bakes the style's grade and joins.

The rendered MP4 bakes the style's grade and its joins: hard match cuts, `whip_*` directional smears, `flash` and `impact` (a couple of white frames), `leak` (a warm blow-out), `zoom`, plus the older dissolves and swooshes. Most joins in the flow style stay hard cuts when the picture or the motion continues.

Resolve's FCP7 XML import only understands Cross Dissolve, Additive Dissolve, Dip to Color Dissolve, Edge Wipe, and a few other wipes and irises, so the XML carries the nearest of those. The Fusion presets in `resolve_presets/` are the real versions: run `python -B -S -m src.resolve.presets install`, restart Resolve, then drag **AEP Whip**, **AEP Flash**, **AEP Impact**, **AEP Zoom Through**, **AEP Light Leak**, or **AEP Swoosh** from *Effects → Fusion Transitions* onto a cut. Drag **AEP Ember**, **Ink**, **Heat**, **Night**, or **Bloom** from *Effects* onto the clips. The MP4 already has the matching grade.

**Keep the media folders in place.** XML references absolute paths. Moving a source file means relinking.

Use music and footage you have permission to edit and publish. Do not put API keys in the project folder or in Git. `grok_api_key` and `sakugabooru_api_key` stay in the app `.env`. CLIP weights stay in the local PyTorch cache.

## Video compatibility

- **Allow low-res clips** is on by default. Turn it off to require 1280×720 for a new import. The app prefers 1080p, rejects clips under 0.35 seconds, and limits individual files to 2 GB. Even with low-res allowed, 320×240 is the floor.
- Without extra tools, use constant-rate H.264 MP4 at 23.976, 24, 25, 29.97, 30, 48, 50, 59.94 or 60 fps.
- For other formats, variable frame rates, or rendered effects, FFmpeg with `libx264` is needed. The app looks in `tools/ffmpeg.exe`, then PATH, then `Documents/twitchdownloader/ffmpeg.exe`. Conversion keeps the native size at 24 fps; the render scales and crops to 1920×1080. A converted file is stored in that clip's library folder and reused.

## Offline checks

Run `python -B -S -m unittest discover -s tests -v`. With Node 18+ available, also run `node tests/interface.test.js`. Node is not needed to run the app.

These checks cover timing, shot selection, XML structure, media metadata, and the ready-clip loader. They do not launch a browser or Resolve, or test FFmpeg. The final import check is done in Resolve with playable footage.

## Making a PR

Open pull requests against `main` from a feature branch on your machine. Do not commit API keys or `.env` (see the permission note above). For a new editing mode or pipeline experiment, branch off `main` instead of adding alternate modes on `main` (see **Branching rule** at the top).

### 1. Update `main` and create a branch

From the project root:

```powershell
git fetch origin
git checkout main
git pull origin main
git checkout -b your-branch-name
```

Use a short, descriptive branch name (for example `docs/pr-workflow` or `fix/xml-timecode`).

### 2. Commit and push your changes

Edit files, then stage and commit:

```powershell
git status
git add path\to\changed\file
git commit -m "Short summary of what changed and why"
```

Push the branch to GitHub and set upstream tracking:

```powershell
git push -u origin your-branch-name
```

Repeat `git add`, `git commit`, and `git push` as you add more commits to the same branch. The open PR updates automatically.

### 3. Open the pull request

After the first `git push`, open the link Git prints in the terminal, or on GitHub choose **Compare & pull request** for your branch. Set the base branch to `main`, add a title, and paste the description from step 4.

Optional: with [GitHub CLI](https://cli.github.com/) (`gh`) installed and signed in:

```powershell
gh pr create --base main --title "Brief title" --body-file PR_BODY.md
```

Write the markdown body to `PR_BODY.md` first (see step 4). Omit `--head` when you run this from the branch you pushed.

### 4. PR description and test plan

Use a short summary and a concrete test checklist. Example body:

```markdown
## Summary
- What problem this fixes or what it adds
- Any behavior or pipeline change worth calling out

## Test plan
- [ ] `python -B -S -m unittest discover -s tests -v`
- [ ] `node tests/interface.test.js` (if UI or static assets changed)
- [ ] Manual smoke test: start the app, one build path you touched
- [ ] Resolve import check (only if XML or timeline output changed)
```

Fill in only the checks that apply. Note anything you could not run locally (missing FFmpeg, keys, footage).
