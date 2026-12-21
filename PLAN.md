# AnimeEditorPlus: beat-synced edits for Resolve Free 18.6

Build a Windows companion app that turns a local song and approved footage into an editable widescreen timeline. Import the generated XML in DaVinci Resolve Free 18.6. No plugin, Studio license, or external control of Resolve is required.

## User workflow
1. Pick a song, enter an anime title, and choose **15–60 seconds** (default 30). Suggest a high-energy section and let the user move the start point.
2. Review matching clips, preview candidates, and approve a selection before downloading full files. Allow local clips as an alternative or supplement.
3. Generate a **1920×1080, 16:9** edit. Use longer shots during quiet sections, quicker cuts as energy rises, and short punch-ins on strong beats. Keep the song as the only audio.
4. Import the XML as a new timeline in Resolve. Keep individual shots editable and the referenced media together in a stable project folder.

## Build order
1. **Prove the Resolve handoff first.** In [src/resolve/](src/resolve/), export a small Final Cut Pro 7 XML test timeline with separate shots, a music track, and one punch-in. Verify timing, media links, and scale changes in Resolve Free 18.6 with user approval. If scale changes do not transfer, render only the affected shots and retain their originals.
2. **Build the local editor.** In [src/editor/](src/editor/), use Python audio analysis to detect beats and strong accents. Match higher-motion footage to stronger sections, avoid repeated shots, and place cuts using absolute frame positions to prevent drift. Use FFmpeg/ffprobe to check media and normalize incompatible formats. Prefer 1080p or better, reject sources below 720p by default, and preserve aspect ratios. If footage runs short, request more clips or a shorter edit.
3. **Add discovery and review.** In [src/providers/](src/providers/), integrate [Tsukyio's documented API](https://tsukyio.com/developers) for title search, previews, and approved downloads. Show attribution, use a personal API key for single-user use, and keep credentials and media out of Git. Verify actual resolution after download. Support manual imports from other sources; do not automate AnimeClips without [written permission](https://animeclips.online/terms/). API access does not grant rights to publish footage.
4. **Connect the Windows interface.** In [src/app/](src/app/), provide song selection, duration and start controls, clip review, generation progress, and a direct path to the exported XML. Document setup and import in [README.md](README.md).

## Acceptance checks
- In [tests/](tests/), use synthetic footage, known beat times, and simulated provider responses. Check 15-, 30-, and 60-second exports, beat alignment within one frame on the test track, and no timeline gaps or cumulative drift.
- Confirm that unapproved clips never download, low-resolution footage is flagged, and missing results or unavailable API access leave local editing usable.
- With permission, verify the live provider and import a sample into Resolve Free 18.6. Confirm linked media, editable cuts, visible punch-ins, and synced music through the last frame.

## Scope and permissions
Keep implementation, test artifacts, and local Git commits inside this repository. Ask first before any outside action, including dependency downloads, live API calls, launching Resolve, accessing external media, or pushing to GitHub. Plan approval alone does not authorize those actions.
