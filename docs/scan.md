# Scan: eyes, handles, and motion

Files: `src/editor/eye.py`, `src/editor/handles.py`

This is the expensive local vision path. It never keeps the decoded frames after the scan.

## Proxies

`SCAN_FPS` is 10.

`scan_samples` streams a single FFmpeg raw RGB decode at 64×36 via `media.ffmpeg_stream_frames` (capped at `MAX_SCAN_FRAMES = 3000`, O(1) memory) and derives the 32×18 frame in Python with `eye.downsample_rgb_2x`.

`SCALE_W, SCALE_H = 64, 36`.

## Per-frame look

`describe` measures luma, color, contrast, center of mass, and bright focal glow anchors (`br_cx`, `br_cy`, `br_area`, `br_hue`) on 32×18 (skipping 32×18 foreground when 64×36 is available).

`foreground` and `_largest_blob` run on 64×36 (sharing the computed foreground mask) and estimate subject position, border occlusion (`border_fg_ratio`), and how much of the frame the largest shape fills. That blob size is the scale cue used later by the beam. `fg_grid` writes a 4×3 spatial foreground grid, and `edge_orientation_hist` writes an 8-bin edge orientation histogram for shape/composition matching.

`held` / `held_luma` treats two frames as the same cel when mean luma change is below 2. Held frames reuse the previous unique frame's look and do not count as stopped motion.

## Motion

`split_motion` divides the frame into nine blocks. On 64×36 frames with `search >= 4`, it runs a 2-level coarse-to-fine SAD search (32×18 ±3 coarse pass, 64×36 ±1 refinement) using C-level `sum(map(abs, map(sub, ...)))` and exact row-level early exit. Edge blocks estimate camera translation plus `camera.zoom` and `camera.roll`. The center block minus camera is subject motion.

`action_motion` then searches ±3 pixels around foreground pixels that disagree with the camera, reusing precomputed integer luma bytes. Each active sample records `rel_mag` (luminance-normalized motion energy) and `coherence` (structured block-flow + temporal consistency vs. flicker/jitter).

## Cards

`samples_from_raw` turns the proxies into timed samples: look, move, camera, subject, hold.

`card_from_samples` then:

1. Marks dead ranges: truly dark, flat, still spans (`y < 14`, `contrast <= 14`, `mag < 10`) and near-still fades at the tail. Dark sakuga scenes and brief 1–2 frame black impact flashes are never marked dead.
2. Cuts internal shots on hard residual jumps, then splits long holds
3. Classifies each span: chase, slash, clash, impact, camera, effects, hold, reaction, dead
4. Splits a live span into wind-up, impact, and follow-through
5. Picks enter, peak, impact, and exit handles

## Highlight extraction & link units

`frame_salience(samples)` scores each 10 fps sample `[0..1]` directly from schema-11 (or backfilled schema-10/9) motion features (zero rescan required):

- **Luminance-normalized energy (`rel_mag`) & coherence**: prevents dark architectural sakuga from being outscored by bright flashing close-ups.
- **Foreground kinetics & travel arcs**: `rel_mag`, `camera`, `subject`, and centroid travel across consecutive active cels.
- **Static jitter damping**: detects `in_place_jitter` windows (large pinned `blob` with low net centroid/camera travel and oscillating `sad`) and applies a `0.45×` kinetic damping factor while leaving `expressive_salience` untouched.

`highlight_segments(samples, seconds, card)` trims away static intros, dialogue holds, and dead tails into `connector`, `action`, and `hero` segments. `extract_link_units(samples, seconds, card, moments)` partitions the entire clip along `visual_shot_cuts`, direction inflections, and impact peaks into `0.50–3.2 s` atomic action units with `in_window`/`out_window`, 3-cel `enter_sig`/`exit_sig`, `action_type`, `in_place_jitter`, `coherent_travel`, and `can_hflip`/`can_reverse` flags.

## Visual shot cuts & story sub-clips

`visual_shot_cuts(samples, seconds)` detects editorial shot boundaries across both action and calm/emotional footage by comparing each non-held frame against the last unique cel (catching cuts out of anime holds) using luma, RGB/background color, scale/blob, and centroid jumps while filtering 1-frame flash recoveries.

`expressive_salience(samples)` scores frames `[0..1]` for close-up scale, lighting clarity, and gentle intentional motion (preserving ~0.75 weight on held close-up cels).

`story_segments(samples, seconds, card=None, moments=None, max_segments=None, include_expressive=True)` merges vision-anchored moments, expressive visual-shot sub-clips (subdividing uninterrupted shots `> 5.5s` at salience valleys), and kinetic `highlight_segments` into a deduplicated sub-clip pool carrying both `kinetic_quality` and `expressive_quality` plus moment metadata.

`scan_card` returns a cached card when `handles.json` schema is 4 and `motion.json` schema is 11 (or backfills schema 10 on read) with `blob` and `fg_grid` present. If a fresh scan cannot run, it falls back read-only to schema 3/9 caches and does not overwrite them. Otherwise it rescans and writes both files.

`detect_portal_cues` scans sample metrics to emit deduplicated visual-transition cues (`dark_portal`, `bright_portal`, `silhouette_wipe`, and `negative_space`) for the V2 compositor and transition choreographer.

## How the planner uses a card

- `extract_link_units` produces full-timeline atomic action units and sliding link boundaries for `flow.py`
- `entry_points` and `live_end` expose legal in/out limits before dead tails
- `highlight_segments` and `story_segments` provide fallback/story-weighted highlight spans (legacy pre-beam helpers `snap_in`, `ride_limit`, and `best_handle_pair` have been removed)
