# Render, looks, and the older assembler

Files: `src/editor/render.py`, `src/editor/looks.py`, `src/editor/velocity.py`, `src/editor/transitions.py`, `src/editor/compositor.py`, `src/editor/finishing.py`, `src/editor/edit.py`

## Looks, transitions, and speed scaling

`looks.py` owns styles, grades, quick eased transitions, clip accents, and speed scaling/ramping presets.

Styles: `flow`, `ink`, `leak`, `zoom`, `whip`, `mix`.

Each style maps to a grade: ember, ink, heat, night, or bloom. The MP4 bakes that grade. Resolve gets the matching Fusion effect from `resolve_presets/`.

Transitions are quick (2–6 frames, `0.08–0.25s`) and include hard cut, match, smooth/fast/blur cross dissolves (`dissolve`, `fast_dissolve`, `blur_dissolve`), directional whips (`whip_*`), eased slides (`slide_*`), whip zooms (`whip_zoom_in`, `whip_zoom_out`, `zoom`), rotational spins (`spin_cw`, `spin_ccw`), flashes and impacts (`flash`, `exposure_flash`, `impact`), chromatic glitches (`glitch`, `rgb_split`), light leaks (`leak`), dips (`dip_black`, `dip_white`), and swooshes.

Clip-entry accents use cubic/quadratic easing (`zoom_settle`, `zoom_punch`, `impact_shake`, `exposure_pop`, `slow_push`, `punch_in`, `punch_out`).

`velocity.py` provides C1-smooth cubic Hermite time-remapping splines (`whip_u_curve`, `apex_lock_ramp`, `beat_pulse_ramp`, `riser_accel`, `dramatic_slowmo_drop`) with exact integral conservation between `[min_rate, max_rate]`. Speed scaling presets (`SPEED_PRESETS`) also remain supported for backward compatibility. `compile_setpts` writes the per-frame Hermite pieces as a flat sum of exclusive `if()` terms, because FFmpeg rejects nested `if()` deeper than 96 levels. `shot_filter` applies that single-pass monotonic `setpts` expression before `fps=24`, uses `minterpolate` motion blending on slow-mo ranges and `tmix` shutter blur on fast whip spans, then scales/crops to 1920×1080 and applies entry accents, directional blur, or edge treatments (`warm`, `bright`, `glitch`).

## Localized micro-bridges & V2 compositor

`transitions.py` renders localized micro-bridge FFmpeg filter graphs directly across the touching shot slices (`build_bridge_graph`, `render_bridge`) for whips, whip zooms, spins, shakes, flashes/leaks, glitches, dissolves, dips, and slides—with zero fake `xfade` placeholders.

`compositor.py` composites bounded V2 overlap windows (`0.17–1.5s`) between two encoded shot slices for `luma_portal_dark`, `luma_portal_bright`, `double_exposure`, `silhouette_wipe`, and `echo_burst`.

## Finishing pass

`finishing.py` runs a single linear O(N) Adjustment Clip pass (`build_adjustment_graph`, `apply_adjustment_pass`) after concatenation: per-shot pre-normalization, curves S-curve, split-tone color balance, downscaled highlight halation/bloom, lineart unsharp, fine grain, vignette, beat-reactive micro-exposure drop pulses, and static `cinema_235` or per-frame `dynamic` letterbox bars. Available `ADJUSTMENT_LOOKS` include `cyberpunk_neon`, `cinema_halation`, `dark_trance`, `dream_romance`, `ember`, `ink`, `heat`, `night`, `bloom`, and `native`.

## Shot encode

`render_shot` seeks into the source, checks available clip headroom before enabling speed scaling (safely falling back to 1.0x if a clip would overrun), applies `shot_filter` (including `setpts` and `LOOKS[look]`), pads with a cloned tail only when the slot or outgoing transition handle needs extra frames, and writes one `shots/shot-XXX.mp4` with libx264 `-preset fast`, CRF 16, `-r 24`, and `-video_track_timescale 12288`.

## Join

`render` plans hard cuts, physics bridges, and V2 composites with `_plan_cuts`, then stitches them with `_stitch_timeline`. A shot body stays untouched when the concat slice is already the entire encoded file. Any other body trim still re-encodes so the cut stays frame-accurate. Bridges and composites render only the touching overlap frames. All resulting segments are concatenated in linear time with FFmpeg's concat demuxer (`-f concat -safe 0 -c copy`), followed by the single-pass `finishing.py` Adjustment Clip pass when enabled.

Intermediate cluster files and `shots/shot-*.mp4` are removed once `edit.mp4` is written (`keep_shots=False` by default). For direct callers passing ungraded shots (`already_graded=False`), `join` still supports a single final linear grade pass.

## XML shots

While shots are encoded, `render` also builds `edit.Shot` records for `src/resolve/xml.py`. Timeline times are frames at 24 fps.

## Older assembler

`edit.assemble` is the cuts-only path. It places clips on the beat grid from `cut_points`, prefers unused footage, and can mark punch-ins. The UI uses this when FFmpeg is missing or the mode is Cuts only.
