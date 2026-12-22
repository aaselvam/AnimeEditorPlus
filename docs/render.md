# Render, looks, and the older assembler

Files: `src/editor/render.py`, `src/editor/looks.py`, `src/editor/edit.py`

## Looks, transitions, and speed scaling

`looks.py` owns styles, grades, quick eased transitions, clip accents, and speed scaling/ramping presets.

Styles: `flow`, `ink`, `leak`, `zoom`, `whip`, `mix`.

Each style maps to a grade: ember, ink, heat, night, or bloom. The MP4 bakes that grade. Resolve gets the matching Fusion effect from `resolve_presets/`.

Transitions are quick (2–6 frames, `0.08–0.25s`) and include hard cut, match, smooth/fast/blur cross dissolves (`dissolve`, `fast_dissolve`, `blur_dissolve`), directional whips (`whip_*`), eased slides (`slide_*`), whip zooms (`whip_zoom_in`, `whip_zoom_out`, `zoom`), rotational spins (`spin_cw`, `spin_ccw`), flashes and impacts (`flash`, `exposure_flash`, `impact`), chromatic glitches (`glitch`, `rgb_split`), light leaks (`leak`), dips (`dip_black`, `dip_white`), and swooshes.

Clip-entry accents use cubic/quadratic easing (`zoom_settle`, `zoom_punch`, `impact_shake`, `exposure_pop`, `slow_push`, `punch_in`, `punch_out`).

Speed scaling presets (`SPEED_PRESETS`) cover both constant speed scales (`fast_125`, `fast_140`, `fast_165`, `slow_80`) and eased piecewise speed ramps (`ramp_out`, `ramp_in`, `ramp_inout`, `impact_slowmo`, `beat_burst`). `shot_filter` applies a single-pass monotonic `setpts` expression before `fps=24`, then scales/crops to 1920×1080 and applies entry accents, directional blur, or edge treatments (`warm`, `bright`, `glitch`).

## Shot encode

`render_shot` seeks into the source, checks available clip headroom before enabling speed scaling (safely falling back to 1.0x if a clip would overrun), applies `shot_filter` (including `setpts` and `LOOKS[look]`), pads with a cloned tail only when the slot or outgoing transition handle needs extra frames, and writes one `shots/shot-XXX.mp4` with libx264 `-preset fast`, CRF 16, `-r 24`, and `-video_track_timescale 12288`.

## Join

`join` partitions shots into contiguous clusters connected by `xfade` transitions (`cluster_ranges`). Hard-cut shots stay standalone size-1 clusters (zero re-encodes). Multi-shot transition clusters run `xfade` strictly across the shots in that small cluster, never over the entire timeline built so far. All resulting segments are concatenated in linear time with FFmpeg's concat demuxer (`-f concat -safe 0 -c copy`).

Intermediate cluster files and `shots/shot-*.mp4` are removed once `edit.mp4` is written (`keep_shots=False` by default). For direct callers passing ungraded shots (`already_graded=False`), `join` still supports a single final linear grade pass.

## XML shots

While shots are encoded, `render` also builds `edit.Shot` records for `src/resolve/xml.py`. Timeline times are frames at 24 fps.

## Older assembler

`edit.assemble` is the cuts-only path. It places clips on the beat grid from `cut_points`, prefers unused footage, and can mark punch-ins. The UI uses this when FFmpeg is missing or the mode is Cuts only.
