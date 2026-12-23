# Build pipeline

This is the order of a directed build, which is the path used by the UI, `build_project.py`, and `preview_flow.py`.

## 1. Song

1. Decode the song to 12 kHz mono float PCM.
2. `audio.analyze` finds beats, kicks, downbeats, and BPM.
3. The UI or CLI picks a 15–60 second window. `audio.suggest` can choose a highlight. In the UI, the user confirms that length, may nudge the edges by up to 2 seconds, and may mark transition spots that the planner should cut on.
4. FFmpeg writes that window as 48 kHz stereo WAV for the MP4.

## 2. Clips

1. Load files from a footage folder, a ready-library scan, or uploads.
2. `library.take` reuses a description when the source size is unchanged.
3. A new clip is inspected, converted if needed, sampled, and described once.
4. Unfinished tags `genga` and `production_materials` are skipped.
5. Duplicate fingerprints are skipped.

## 3. Director

`director.direct` does this:

1. Load or scan each clip's handle card and schema-10 `motion.json` once via `scan_card`, reusing scanned samples in memory. Schema 3/9 caches are a read-only fallback when a fresh scan cannot run.
2. `catalog` uses preloaded samples, cached `motion.json` (no longer requiring `motion.rgb` for schemas 2–10), or a single-pass fallback stream.
3. Attach cards and call `attach_embeddings` (loading float vectors when `flow.USE_CLIP` is not false).
4. `watch_clips` loads or writes `story.json` (skipping rewrites for unchanged cached entries).
5. `flow.search` ranks sequences from action phases. The model may pick among the top sequences.
6. `settle` clamps start/end and dresses joins.
7. `cuts.json` records every kept shot, the losing candidates, and the reason.
8. `review_joins` runs only when `save_joins=True` (opt-in `--review-joins` on `build_project.py`).

## 4. Render

1. Each shot is trimmed, scaled to 1920×1080, optionally speed-ramped, and encoded once to `shots/shot-XXX.mp4` (`-preset fast`, fixed timescale).
2. Hard cuts stay `-c copy`. Physics bridges and V2 composites render only the overlap window, then the master is concatenated.
3. `finishing.py` applies the adjustment look, letterbox, and window-relative drop pulses. The song is muxed into `edit.mp4` and XML is written.

## 5. Judge

The UI and `build_project.py` run `judge.review` on the finished MP4. Local checks look for reused clips, same-clip joins, and shots that are too short. If a Cursor key exists, the model sees a contact sheet. `preview_flow.py` skips the judge.
