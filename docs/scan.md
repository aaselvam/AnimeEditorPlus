# Scan: eyes, handles, and motion

Files: `src/editor/eye.py`, `src/editor/handles.py`

This is the expensive local vision path. It never keeps the decoded frames after the scan.

## Proxies

`SCAN_FPS` is 10.

`scan_samples` streams a single FFmpeg raw RGB decode at 64×36 via `media.ffmpeg_stream_frames` (capped at `MAX_SCAN_FRAMES = 3000`, O(1) memory) and derives the 32×18 frame in Python with `eye.downsample_rgb_2x`.

`SCALE_W, SCALE_H = 64, 36`.

## Per-frame look

`describe` measures luma, color, contrast, and center of mass on 32×18 (skipping 32×18 foreground when 64×36 is available).

`foreground` and `_largest_blob` run on 64×36 (sharing the computed foreground mask) and estimate subject position and how much of the frame the largest shape fills. That blob size is the scale cue used later by the beam.

`held` / `held_luma` treats two frames as the same cel when mean luma change is below 2. Held frames reuse the previous unique frame's look and do not count as stopped motion.

## Motion

`split_motion` divides the frame into nine blocks. On 64×36 frames with `search >= 4`, it runs a 2-level coarse-to-fine SAD search (32×18 ±3 coarse pass, 64×36 ±1 refinement) using C-level `sum(map(abs, map(sub, ...)))` and exact row-level early exit. Edge blocks estimate camera. The center block minus camera is subject motion.

`action_motion` then searches ±3 pixels around foreground pixels that disagree with the camera, reusing precomputed integer luma bytes.

## Cards

`samples_from_raw` turns the proxies into timed samples: look, move, camera, subject, hold.

`card_from_samples` then:

1. Marks dead ranges: black, fade, near-still tail
2. Cuts internal shots on hard residual jumps, then splits long holds
3. Classifies each span: chase, slash, clash, impact, camera, effects, hold, reaction, dead
4. Splits a live span into wind-up, impact, and follow-through
5. Picks enter, peak, impact, and exit handles

`card_for` returns a cached card when `handles.json` schema is 3 and `motion.json` schema is 9 with `blob` present. Otherwise it rescans and writes both files.

## How the planner uses a card

- `entry_points` offers legal in points
- `snap_in` moves an in point onto a live handle
- `ride_limit` lets a chase or slash finish
- `live_end` stops before a dead tail
- `best_handle_pair` scores two cards for the older pair ranking

Handles are the legal cut points. The beam should not invent a time that the card does not support.
