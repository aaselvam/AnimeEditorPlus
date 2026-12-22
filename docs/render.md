# Render, looks, and the older assembler

Files: `src/editor/render.py`, `src/editor/looks.py`, `src/editor/edit.py`

## Looks

`looks.py` owns styles, grades, and transitions.

Styles: `flow`, `ink`, `leak`, `zoom`, `whip`, `mix`.

Each style maps to a grade: ember, ink, heat, night, or bloom. The MP4 bakes that grade. Resolve gets the matching Fusion effect from `resolve_presets/`.

Transitions include hard cut, match, whip, flash, impact, leak, zoom, dissolve, and the older swooshes. `shot_filter` scales and crops to 1920×1080 at 24 fps, then adds punch, directional blur, or a warm edge when the join asks for it.

## Shot encode

`render_shot` seeks into the source, applies `shot_filter` (including `LOOKS[look]`), pads with a cloned tail only when the slot or outgoing transition handle needs extra frames, and writes one `shots/shot-XXX.mp4` with libx264 `-preset fast`, CRF 16, `-r 24`, and `-video_track_timescale 12288`.

## Join

`join` partitions shots into contiguous clusters connected by `xfade` transitions (`cluster_ranges`). Hard-cut shots stay standalone size-1 clusters (zero re-encodes). Multi-shot transition clusters run `xfade` strictly across the shots in that small cluster, never over the entire timeline built so far. All resulting segments are concatenated in linear time with FFmpeg's concat demuxer (`-f concat -safe 0 -c copy`).

Intermediate cluster files and `shots/shot-*.mp4` are removed once `edit.mp4` is written (`keep_shots=False` by default). For direct callers passing ungraded shots (`already_graded=False`), `join` still supports a single final linear grade pass.

## XML shots

While shots are encoded, `render` also builds `edit.Shot` records for `src/resolve/xml.py`. Timeline times are frames at 24 fps.

## Older assembler

`edit.assemble` is the cuts-only path. It places clips on the beat grid from `cut_points`, prefers unused footage, and can mark punch-ins. The UI uses this when FFmpeg is missing or the mode is Cuts only.
