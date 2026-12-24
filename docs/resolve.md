# Resolve export

Files: `src/resolve/xml.py`, `src/resolve/otio.py`, `src/resolve/resolve_bridge.py`, `src/resolve/presets.py`, `resolve_presets/`

## XML

`export` writes multi-track (`V1`+`V2`) Final Cut Pro 7 XML at 1920×1080, 24 fps. Clip paths are absolute. Moving the footage breaks the import until the clips are relinked.

When SFX stems exist, the XML also carries A1 music plus A2 `sfx_transitions.wav` and A3 `sfx_impacts.wav` as stereo pairs.

V2 overlap layers (`luma_portal_dark`, `luma_portal_bright`, `double_exposure`, `silhouette_wipe`, `echo_burst`) export with `<compositeMode>`, scale/center motion keyframes, and opacity ramps (`_collect_v2_entries`, `_xml_composite_mode`, `_add_portal_motion`, `_add_opacity_ramp`). Adjustment Clip looks, drops, and framing cues export as sequence adjustment markers (`_add_marker`).

Resolve Free 18.6 imports a small set of transitions: Cross Dissolve, Additive Dissolve, Dip to Color, Edge Wipe, and a few other wipes. `looks.transition_spec` maps each editor transition onto the nearest of those. Clips with constant speed scaling or C1 velocity splines export an FCP7 `Time Remap` (`timeremap`) filter (`variablespeed=0` for constant speed; `variablespeed=1` with deduplicated `graphdict` keyframes via `_dedupe_keyframes`), and `zoom_settle`/`zoom_punch` export `Basic Motion` scale keyframes. Each clip's `<comment>` records the exact AEP Fusion preset, speed preset, and accent effect.

## OTIO, manifest, and Lua assembler

`render()` also writes `AnimeEditorPlus.otio` and `resolve_manifest.json` next to the XML. Failures there are non-fatal and do not change the XML return value.

The `.otio` file is stdlib JSON (`Timeline.1`, `Stack.1`, `Track.1`, `Clip.2`, `Gap.1`, `Transition.1`, `LinearTimeWarp.1`, `Marker.2`) with V1/V2/V3 and A1/A2/A3 tracks. V1 clip durations stay locked to the 24 fps timeline. Fusion transitions live as `Transition.1` objects on the V1 track metadata so duration stays conserved.

`resolve_manifest.json` lists timeline paths, media, `interp/` proxies, SFX stems, look/framing/bars metadata, color-coded markers, and per-cut Fusion preset assignments.

`AEP_Assemble_Edit.lua` runs inside Resolve Free 18.6 from **Workspace → Scripts → Utility**. It parses the manifest with an embedded Lua JSON parser, prefers `.otio` and falls back to `.xml`, imports media/stems, adds markers, and stages V3 looks (`AEP <Look>`, `AEP Vector Motion Blur`, `AEP Dynamic Bars Pro`). If an Edit-page API is missing, it falls back to markers plus preset names.

## Fusion presets

The real eased joins and clip accents live in `resolve_presets/` and use Fusion `AnimCurves` (`LUTLookup` with `Curve = "Easing"`, `EaseIn`/`EaseOut` profiles):

```
python -B -S -m src.resolve.presets
python -B -S -m src.resolve.presets install
python -B -S -m src.resolve.presets package
```

`install` copies templates into the Resolve user Fusion folder, or into `resolve_templates=` from `.env`, and also copies `AEP_Assemble_Edit.lua` into `Scripts/Utility`. `package` writes a double-clickable `AnimeEditorPlus.drfx` ZIP with `Edit/Transitions`, `Edit/Effects`, and `Edit/Titles`.

Total: **66** Fusion `.setting` macros. Phase 5 adds Resolve Free 18.6 nodes only: `OpticalFlow` → `VectorMotionBlur`, `ImagePlane3D`/`Camera3D`/`Merge3D`/`Renderer3D`, `FastNoise` → `Displace`, `LensDistortion`/`DVE`, multi-pass `SoftGlow` Halation, `FilmGrain`, and `ColorCurves`. Phase 6 adds `AEP Behind Subject Text` (`TextPlus` + `SoftGlow` + `Merge1(BG, Text+) -> Merge2(Merge1, FG)`). Studio-only tools (Magic Mask, Depth Map, Speed Warp, ResolveFX Halation) are not used.

The rendered MP4 already contains the matching grade and joins. The presets are for the editable Resolve timeline.

## Import

Create a 24 fps project, import `AnimeEditorPlus.otio` or `AnimeEditorPlus.xml`, allow source clip import, and use Scale entire image to fit when resolutions differ. Then run **Workspace → Scripts → Utility → AEP_Assemble_Edit**.
