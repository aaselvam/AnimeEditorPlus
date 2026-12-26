# Resolve export

Files: `src/resolve/fcpxml.py`, `src/resolve/resolve_bridge.py`, `src/resolve/xml.py`, `src/resolve/otio.py`, `src/resolve/presets.py`, `install_resolve_presets.py`, `resolve_presets/`

## Baked Media & FCPXML 1.10 (Primary)

When `resolve_baked_export` is enabled (default), `render()` exports pre-look (`graded=false`), text-free (`text_burned=false`) baked per-shot clips into `resolve_media/` before cleanup—preferring **DNxHR HQ `.mxf`** (`yuv422p`, BT.709) with automatic fallback to `libx264` CRF 16 Rec.709 `.mp4` for non-standard dimensions.

`src/resolve/fcpxml.py` writes `AnimeEditorPlus.fcpxml` (FCPXML 1.10, `colorSpace="1-1-1 (Rec. 709)"`) referencing those baked shots for frame-accurate cuts with zero speed-ramp drift:
- Lanes `-1`, `-2`, `-3` attach A1 master music, A2 `sfx_transitions.wav`, and A3 `sfx_impacts.wav`.
- Sequence markers record drops, risers, phrases, and `lyric_title` cues (marker notes carry `font=`, `comp=`, and `layout=`).

## Legacy FCP7 XML & OTIO

`export` writes multi-track (`V1`+`V2`) Final Cut Pro 7 XML at 1920×1080, 24 fps. Clip paths are absolute. Moving the footage breaks the import until the clips are relinked.

When SFX stems exist, the XML also carries A1 music plus A2 `sfx_transitions.wav` and A3 `sfx_impacts.wav` as stereo pairs.

V2 overlap layers (`luma_portal_dark`, `luma_portal_bright`, `double_exposure`, `silhouette_wipe`, `echo_burst`) export with `<compositeMode>`, scale/center motion keyframes, and opacity ramps (`_collect_v2_entries`, `_xml_composite_mode`, `_add_portal_motion`, `_add_opacity_ramp`). Adjustment Clip looks, drops, and framing cues export as sequence adjustment markers (`_add_marker`).

Resolve Free 18.6 imports a small set of transitions: Cross Dissolve, Additive Dissolve, Dip to Color, Edge Wipe, and a few other wipes. `looks.transition_spec` maps each editor transition onto the nearest of those. Clips with constant speed scaling or C1 velocity splines export an FCP7 `Time Remap` (`timeremap`) filter (`variablespeed=0` for constant speed; `variablespeed=1` with deduplicated `graphdict` keyframes via `_dedupe_keyframes`), and `zoom_settle`/`zoom_punch` export `Basic Motion` scale keyframes. Each clip's `<comment>` records the exact AEP Fusion preset, speed preset, and accent effect.

## OTIO, schema-2 manifest, and Lua assembler

`render()` also writes `AnimeEditorPlus.otio` and schema-2 `resolve_manifest.json` next to the FCPXML/XML. Failures there are non-fatal and do not change the XML return value.

The `.otio` file is stdlib JSON (`Timeline.1`, `Stack.1`, `Track.1`, `Clip.2`, `Gap.1`, `Transition.1`, `LinearTimeWarp.1`, `Marker.2`) with V1/V2/V3 and A1/A2/A3 tracks. V1 clip durations stay locked to the 24 fps timeline. Fusion transitions live as `Transition.1` objects on the V1 track metadata so duration stays conserved.

`resolve_manifest.json` (schema 2) lists timeline paths (`primary: "fcpxml"`), `color_space`, shared `.cube` `lut`, `baked_shots` (`graded=false`, `text_burned=false`), `titles` (with `template`, `font`, `composite_mode`, and monotonic `crop_slices`), `interp/` proxies, SFX stems, look/framing/bars metadata, color-coded markers, per-cut Fusion preset assignments, and `v3` staging info.

`AEP_Assemble_Edit.lua` runs inside Resolve Free 18.6 from **Workspace → Scripts → Utility**. It parses the manifest with an embedded Lua JSON parser, configures Rec.709 / Gamma 2.4, prefers `.fcpxml` (falling back to `.xml` then `.otio`), imports media/stems, adds markers, applies the shared `.cube` LUT to V1 node 1, imports per-clip Fusion macros, inserts `Text+` lyric titles at exact timecodes (`SetCurrentTimecode`, `SetInput("Font", ...)`, and safe `SetProperty("CompositeMode", ...)`), and stages V3 looks (`AEP <Look>`, `AEP Vector Motion Blur`, `AEP Dynamic Bars Pro`).

## Fusion presets, LUTs & one-click installer

The real eased joins, effects, and titles live in `resolve_presets/` alongside 9 calibrated 33×33×33 `.cube` 3D LUTs (`resolve_presets/luts/`):

```powershell
python -B -S install_resolve_presets.py
python -B -S install_resolve_presets.py --dry-run
python -B -S install_resolve_presets.py --check
```

`install_resolve_presets.py` syncs **77** Resolve 18.6 Free assets into Resolve's user Fusion and LUT directories (or `resolve_templates=` from `.env`):
- **40** Fusion Transitions
- **25** Fusion Effects
- **2** Fusion Titles (`AEP Behind Subject Text.setting`, `AEP Dracula Blended Text.setting`)
- **1** Lua utility script (`AEP_Assemble_Edit.lua`)
- **9** 33×33×33 `.cube` 3D LUTs

Studio-only tools (Magic Mask, Depth Map, Speed Warp, ResolveFX Halation) and paid Studio MCP APIs are not used. Lower-level packaging (`python -B -S -m src.resolve.presets install|package`) remains available to build `AnimeEditorPlus.drfx`.

## Import

Create a 24 fps project and run **Workspace → Scripts → Utility → AEP_Assemble_Edit**, picking `resolve_manifest.json` from the build's work folder. The rendered MP4 already contains the finished look and blended lyrics; the baked Resolve clips are pre-look and text-free for clean grading inside Resolve.
