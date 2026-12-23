# Bottleneck findings

Measured on 21 Dec 2026, after the resource caps were in place. The machine is a Ryzen 7 7700X, 16 GB RAM, RTX 4070. The caps were armed: 2 GB RAM, 25% CPU, 2 threads, no GPU memory.

The question was where the application spends its computation. The short answer: a cold clip scan is the heavy path, and `_block_shift` is the inner loop. On a warm cache, the beam search is the remaining cost. Audio analysis is cheap. A healthy render is also cheap. Render became expensive only while the machine was already out of memory.

## What was measured

Yutapon cubes pool used by the preview scripts:

- 23 unique clips after unfinished files and duplicate fingerprints were skipped
- 909 seconds of footage in total
- average clip length 39.5 seconds
- longest clip 148.6 seconds
- every clip already had schema-9 `handles.json` and `motion.json`

Song: `Polaris (Instrumental).m4a`, 225.07 seconds, 2,700,800 samples at 12 kHz.

Preview section: 15 seconds starting at 28.22. Planner: beam. Model: off.

## Warm path, cache already written

| Stage | Time | Notes |
|---|---|---|
| Load cached song samples | instant | `song-12k.f32` already on disk |
| `audio.analyze` | 0.58 s | 352 beats |
| `library.take` for 23 clips | 0.55 s | descriptions reused |
| `direct()` end to end | 11.61 s | 11 shots |
| `catalog` / load `motion.json` | 0.18 s | 9,090 samples |
| `attach_cards` | 0.32 s | cache hit |
| `attach_embeddings` | 0.28 s | JSON vectors only |
| local `watch_clips` | 0.15 s | no model |
| `flow.search` | 9.32 s | 3 sequences |
| `review_joins` | 1.18 s | 10 joins, full-resolution stills |

On a warm cache, about 80% of director time is the beam search.

## Cold path, one clip

Clip `281196.mp4`, 53.93 seconds, scanned at 10 fps, 539 frames.

| Stage | Time |
|---|---|
| FFmpeg decode to 32×18 RGB | 1.18 s |
| FFmpeg decode to 64×36 RGB | 1.22 s |
| `samples_from_raw` in Python | 22.18 s |
| Whole scan | 24.6 s |

`cProfile` on the same `samples_from_raw` call, with profiler overhead:

- 190 million function calls
- 181 million `abs()` calls
- `split_motion`: 455 calls, 37.9 s cumulative
- `_block_shift`: 4,095 calls, 37.3 s cumulative
- `action_motion`: 455 calls, 5.0 s cumulative
- `foreground`: 1,078 calls, 3.3 s cumulative

`_block_shift` is the bottleneck inside the scan. Each live frame pair runs a ±6 pixel search on nine blocks of the 64×36 proxy. Held cels skip that work. This clip still had 455 live pairs.

A first scan of the whole yutapon set is several minutes. Decode is the smaller part. The Python pixel loops are the larger part.

## Render

Healthy reference, `FLOW_AFTER` on the same evening before the machine ran out of memory:

- shot encodes finished in about 7 seconds
- join and grade finished in about 7 seconds
- whole render about 14 seconds

`FLOW_ACTION_C`, while Windows was already reporting low virtual memory:

- planning finished at 7:46:11 PM
- 15 shot files finished at 7:46:22 PM
- `edit.mp4` finished at 7:51:39 PM

Shot encodes stayed cheap. The pairwise join then took more than five minutes. `render.join` re-encodes the growing 1080p timeline after every shot, with libx264, CRF 16, and `-threads 1`. That path is acceptable on a healthy machine and collapses when the PC is already swapping.

Windows Resource Exhaustion Detector events from that crash:

- 7:43:49 PM: `ffmpeg.exe` held about 1.53 GB virtual memory
- 7:48:49 PM: `ffmpeg.exe` held about 804 MB
- 8:14:22 PM: `RuntimeBroker.exe` held about 40 GB virtual memory
- 8:14:52 PM: unexpected shutdown

The application caps exist so FFmpeg and the editor cannot push the machine through that path again. See [resource-limits.md](resource-limits.md).

## What is not the bottleneck

- Beat analysis of the full Polaris file: under a second on a healthy machine
- Loading ready clips
- Reading CLIP vectors from `embed.json`
- Local story fallback when the model is off
- Individual 1080p shot encodes of a 15-second preview, when memory is healthy

`FLOW_AFTER` once showed a 78-second gap between song decode and `song.wav`. A later isolated `analyze()` call took 0.58 seconds. Treat that 78-second gap as machine load from the previous preview, and trust the isolated measurement.

## Optimizations implemented (21 Dec 2026)

1. **Resource-cap fixes (`limits.py`, `media.py`, `run.py`, `fetch_sakuga.py`)**:
   - Fixed `-x264-params` placement before the output filename with `rc-lookahead=20`, and applied `-hwaccel none -threads 2` to every `-i` input.
   - Surface explicit warnings in `limits.banner()` when Windows Job Object caps or CPU-rate limits cannot be attached.
   - Added `media.ffmpeg_stream_frames()` to stream rawvideo frames in O(1) memory with hard frame/timeout caps, replacing dual 64 MB buffers.
   - Streamed finished MP4 copies (`shutil.copy2`) and Sakuga downloads in 64 KB chunks.
2. **Cache & pipeline fixes (`director.py`, `library.py`, `watch.py`, `embed.py`, `app.js`)**:
   - Fixed `director.load_motion()` so schema 2–9 `motion.json` no longer requires legacy `motion.rgb` (eliminating cache misses and double scans on newly added clips).
   - Scanned/loaded each clip's handle card and schema-9 `motion.json` once per `direct()` call, passing scanned samples in memory instead of re-reading from disk.
   - Cached parsed `library/index.json` in memory keyed by `(mtime_ns, size)`, and stopped rewriting unchanged `index.json` / `story.json` entries.
   - Skipped `best_pairs()` and CLIP vector parsing when `planner == "beam"` and `flow.USE_CLIP` is `False`.
   - Made full-resolution `review_joins()` opt-in (`save_joins=False` default; `--review-joins` on `build_project.py`).
   - Replaced per-frame FFmpeg spawn loops in `library.sample()` and fallback `director.sample_clip()` with single-pass streams.
   - Ran local `judge.inspect_plan()` + `repair()` before rendering on un-noted `grid` builds.
   - Skipped client-side browser `<video>` measurement when the server already supplied a thumbnail.
   - Batched handle-frame CLIP encoding per clip inside `embed.encode_folder()`.
3. **Cold clip scan (`eye.py`, `handles.py`)**:
   - Single-pass streamed 64×36 decode deriving 32×18 in Python (`downsample_rgb_2x`).
   - Cached integer luma (`bytes`) once per frame, short-circuited held cels to skip `describe`/`foreground`/`_largest_blob`, removed redundant 32×18 foreground work, and reused the foreground mask inside `_largest_blob`.
   - Replaced exhaustive ±6 pure-Python `_block_shift` loops with a 2-level coarse-to-fine search using C-level `sum(map(abs, map(sub, ...)))` and exact row-level early exit.
   - Synthetic 455-live-pair benchmark (no FFmpeg decode, uncapped CPU): **~1.71 s** (`0.10 s` downsample + `1.61 s` analyze), vs **22.18 s** measured previously.
4. **Warm beam search (`flow.py`)**:
   - Replaced linear `min()` scans in `frame_at` and `beat_bonus` with `bisect_left` O(log N) lookups matching exact tie-breaking.
   - Precomputed per-segment features, `direction_bias`, and `frozenset` tag overlap; memoized `(left, right) -> (cost, gap, stopped)` and switched `unused` checks to O(1).
   - Synthetic 23-clip / 690-segment / 15 s edit benchmark (uncapped CPU): **~166.5 ms**, vs **9.32 s** measured previously.
5. **Linear-time render join (`render.py`, `looks.py`)**:
   - Applied `LOOKS[look]` directly inside `render_shot()` with `-preset fast` and fixed `-r 24 -video_track_timescale 12288`.
   - Replaced O(N²) pairwise re-encoding in `render.join()` with localized `xfade` clusters + `-f concat -safe 0 -c copy`.
   - Cleaned up temporary cluster files and `shots/shot-*.mp4` after `edit.mp4` finishes (`keep_shots=False`).

Those measurements used `handles.json` schema 3 and `motion.json` schema 9. Current writers use schema 4 and schema 10; a live build rescans older caches when FFmpeg is available.

## Commit headroom (22 Dec 2026)

The `2044 MB of commit is free` failure is the 2 GB commit gate in `limits.ensure_headroom()`, not the 2 GB job RAM cap. On this 16 GB machine, free physical RAM can still be several gigabytes while free commit sits near 2 GB. A leaked `RuntimeBroker.exe` was measured at about 24 GB of commit and 81 MB of working set, which Task Manager's default Memory column does not show. Cursor was about 1.9 GB of commit. The companion itself was about 45 MB while idle.

VRAM on the RTX 4070 does not extend Windows commit. The caps still hide the GPU. After planning, the director now drops the extra `preloaded` sample map, and the companion drops track sample arrays after the judge. Hard-cut shot bodies that already match the encoded file stay `-c copy`; a trim still re-encodes for frame accuracy.

## Capped measurements (22 Dec 2026 evening)

Caps armed. Pool: 23 ready `yutapon_cubes` clips, 9,090 cached motion samples. Song window: 15 s Polaris from 28.22. Model off. `USE_CLIP` off.

| Stage | Result |
|---|---|
| Warm `direct()` | 1.80–2.07 s |
| 20× warm `direct()` after sample release | commit 46 → 57 MB, then oscillated 55–57 MB; handles stayed 152; no leftover `ffmpeg.exe` |
| Isolated scan of `306329.mp4` (1,486 frames) | 9.3 s wall, 16.4 s under profiler |
| `action_motion` on 399 real 64×36 pairs | 2.1 ms/pair |
| 15 s render after the setpts fix | 78.3 s, twice, identical 23,706,589-byte MP4 |
| Python peak commit during render | 53–57 MB |
| FFmpeg peak commit during render | 803 MB, one child at a time |
| Shot encodes | 5 calls, 23–25 s |
| Body trims | 4 calls, 10.7 s |
| Whip bridge | 1 call, 0.6 s |
| Finishing pass | 42–44 s |

FFmpeg 7.0.1 accepts nested `if()` through 96 levels and rejects 97. The 15 s plan emitted 121–127 nested levels on the long spline shots, so those encodes failed before the compiler change. A flat sum of the same per-frame pieces encoded a 135-piece curve. On a 2.4 s `whip_u_curve`, nested and flat expressions produced identical decoded RGB hashes (`7e7706b8…`).

Finishing subsets on the kept 15 s master, each including a CRF 16 re-encode:

| Graph | Time |
|---|---|
| `null` re-encode | 14.7 s |
| bloom only | 15.8 s |
| unsharp only | 15.2 s |
| grain only | 19.2 s |
| vignette only | 17.4 s |
| full ember, no bars | 44.5 s |
| full ember, dynamic bars | 44.2 s |

The finishing look is the remaining render cost. Dropping grain, bloom, vignette, or the CRF 16 re-encode would change the picture, so those filters stayed.
