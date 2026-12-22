# Build pipeline

This is the order of a directed build, which is the path used by the UI, `build_project.py`, and `preview_flow.py`.

## 1. Song

1. Decode the song to 12 kHz mono float PCM.
2. `audio.analyze` finds beats, kicks, downbeats, and BPM.
3. The UI or CLI picks a 15–60 second window. `audio.suggest` can choose a highlight.
4. FFmpeg writes that window as 48 kHz stereo WAV for the MP4.

## 2. Clips

1. Load files from a footage folder, a ready-library scan, or uploads.
2. `library.take` reuses a description when the source size is unchanged.
3. A new clip is inspected, converted if needed, sampled, and described once.
4. Unfinished tags `genga` and `production_materials` are skipped.
5. Duplicate fingerprints are skipped.

## 3. Director

`director.direct` does this:

1. Load or scan each clip's handle card and schema-9 `motion.json` once via `scan_card`, reusing scanned samples in memory.
2. `catalog` uses preloaded samples, cached `motion.json` (no longer requiring `motion.rgb` for schemas 2–9), or a single-pass fallback stream.
3. Attach cards and call `attach_embeddings` (loading float vectors only when `flow.USE_CLIP` is true).
4. `watch_clips` loads or writes `story.json` (skipping rewrites for unchanged cached entries).
5. `flow.search` ranks sequences from action phases. The model may pick among the top sequences.
6. `settle` clamps start/end and dresses joins.
7. `cuts.json` records every kept shot, the losing candidates, and the reason.
8. `review_joins` runs only when `save_joins=True` (opt-in `--review-joins` on `build_project.py`).

## 4. Render

1. Each shot is trimmed, scaled to 1920×1080, graded with `LOOKS[look]`, and encoded once to `shots/shot-XXX.mp4` (`-preset fast`, fixed timescale).
2. Adjacent `xfade` shots are joined inside small local clusters; hard cuts are concatenated directly with `-f concat -safe 0 -c copy`.
3. The song is muxed into `edit.mp4`, temporary shot/cluster files are cleaned up, and XML is written.

## 5. Judge

The UI and `build_project.py` run `judge.review` on the finished MP4. Local checks look for reused clips, same-clip joins, and shots that are too short. If a Cursor key exists, the model sees a contact sheet. `preview_flow.py` skips the judge.
