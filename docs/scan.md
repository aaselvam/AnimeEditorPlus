# Scan: eyes, handles, and motion

Files: `src/editor/eye.py`, `src/editor/handles.py`

This is the expensive local vision path. It never keeps the decoded frames after the scan.

## Proxies

`SCAN_FPS` is 10.

`scan_samples` streams a single FFmpeg raw RGB decode at 64×36 via `media.ffmpeg_stream_frames` (capped at `MAX_SCAN_FRAMES = 3000`, O(1) memory) and derives the 32×18 frame in Python with `eye.downsample_rgb_2x`.

`SCALE_W, SCALE_H = 64, 36`.

## Per-frame look

`describe` measures luma, color, contrast, and center of mass on 32×18 (skipping 32×18 foreground when 64×36 is available).

`foreground` and `_largest_blob` run on 64×36 (sharing the computed foreground mask) and estimate subject position and how much of the frame the largest shape fills. That blob size is the scale cue used later by the beam. `fg_grid` writes a 4×3 spatial foreground grid, and `edge_orientation_hist` writes an 8-bin edge orientation histogram for shape/composition matching.

`held` / `held_luma` treats two frames as the same cel when mean luma change is below 2. Held frames reuse the previous unique frame's look and do not count as stopped motion.

## Motion

`split_motion` divides the frame into nine blocks. On 64×36 frames with `search >= 4`, it runs a 2-level coarse-to-fine SAD search (32×18 ±3 coarse pass, 64×36 ±1 refinement) using C-level `sum(map(abs, map(sub, ...)))` and exact row-level early exit. Edge blocks estimate camera translation plus `camera.zoom` and `camera.roll`. The center block minus camera is subject motion.

`action_motion` then searches ±3 pixels around foreground pixels that disagree with the camera, reusing precomputed integer luma bytes.

## Cards

`samples_from_raw` turns the proxies into timed samples: look, move, camera, subject, hold.

`card_from_samples` then:

1. Marks dead ranges: truly dark, flat, still spans (`y < 14`, `contrast <= 14`, `mag < 10`) and near-still fades at the tail. Dark sakuga scenes and brief 1–2 frame black impact flashes are never marked dead.
2. Cuts internal shots on hard residual jumps, then splits long holds
3. Classifies each span: chase, slash, clash, impact, camera, effects, hold, reaction, dead
4. Splits a live span into wind-up, impact, and follow-through
5. Picks enter, peak, impact, and exit handles

## Highlight extraction ("trim the fat")

`frame_salience(samples)` scores each 10 fps sample `[0..1]` directly from cached schema-10 (or legacy schema-9) motion features (zero rescan required):

- **Impact-frame signature**: frame-to-frame luma swings, contrast surges, and sharp motion spikes.
- **Foreground kinetic energy**: `move.mag`, independent `subject.mag`, and active foreground coverage `act_fill`.
- **Flowy momentum**: coherent travel across active cels, bridging short anime 2s/3s cel holds (`<= 0.36s`) without masking dead air.

`highlight_segments(samples, seconds, card)` trims away static intros, dialogue holds, and dead tails by extracting Active Action Islands, finding multiple local peaks per clip, walking outward to organic onset/settle valleys (never ending on a rising swing), and keeping only the Top-K highest-salience non-redundant segments across three duration tiers: `connector` (`< 1.8s`), `action` (`1.8–3.8s`), and `hero` (`3.8–6.8s`, earned only by sustained high-salience islands).

## Visual shot cuts & story sub-clips

`visual_shot_cuts(samples, seconds)` detects editorial shot boundaries across both action and calm/emotional footage by comparing each non-held frame against the last unique cel (catching cuts out of anime holds) using luma, RGB/background color, scale/blob, and centroid jumps while filtering 1-frame flash recoveries.

`expressive_salience(samples)` scores frames `[0..1]` for close-up scale, lighting clarity, and gentle intentional motion (preserving ~0.75 weight on held close-up cels).

`story_segments(samples, seconds, card=None, moments=None, max_segments=None, include_expressive=True)` merges vision-anchored moments, expressive visual-shot sub-clips (subdividing uninterrupted shots `> 5.5s` at salience valleys), and kinetic `highlight_segments` into a deduplicated sub-clip pool carrying both `kinetic_quality` and `expressive_quality` plus moment metadata.

`scan_card` returns a cached card when `handles.json` schema is 4 and `motion.json` schema is 10 with `blob` and `fg_grid` present. If a fresh scan cannot run, it falls back read-only to schema 3/9 caches and does not overwrite them. Otherwise it rescans and writes both files.

`detect_portal_cues` scans sample metrics to emit deduplicated visual-transition cues (`dark_portal`, `bright_portal`, `silhouette_wipe`, and `negative_space`) for the V2 compositor and transition choreographer.

## How the planner uses a card

- `entry_points` offers legal in points
- `snap_in` moves an in point onto a live handle
- `ride_limit` lets a chase or slash finish
- `live_end` stops before a dead tail
- `best_handle_pair` scores two cards for the older pair ranking

Handles are the legal cut points. The beam should not invent a time that the card does not support.
