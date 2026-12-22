# Resolve export

Files: `src/resolve/xml.py`, `src/resolve/presets.py`, `resolve_presets/`

## XML

`export` writes Final Cut Pro 7 XML at 1920×1080, 24 fps, with the song as the only timeline audio. Clip paths are absolute. Moving the footage breaks the import until the clips are relinked.

Resolve Free 18.6 imports a small set of transitions: Cross Dissolve, Additive Dissolve, Dip to Color, Edge Wipe, and a few other wipes. `looks.transition_spec` maps each editor transition onto the nearest of those. Clips with constant speed scaling or speed ramps export an FCP7 `Time Remap` (`timeremap`) filter (`variablespeed=0` for constant speed; `variablespeed=1` with `graphdict` keyframes for ramps), and `zoom_settle`/`zoom_punch` export `Basic Motion` scale keyframes. Each clip's `<comment>` records the exact AEP Fusion preset, speed preset, and accent effect.

## Fusion presets

The real eased joins and clip accents live in `resolve_presets/` and use Fusion `AnimCurves` (`LUTLookup` with `Curve = "Easing"`, `EaseIn`/`EaseOut` profiles):

```
python -B -S -m src.resolve.presets
python -B -S -m src.resolve.presets install
```

`install` copies templates into the Resolve user Fusion folder, or into `resolve_templates=` from `.env`.

Transitions (28): AEP Smooth/Fast/Blur Dissolve, Whip Left/Right/Up/Down, Whip Zoom In/Out, Slide Left/Right/Up/Down, Spin CW/CCW, Swoosh Left/Right/Up/Down, Flash, Exposure Flash, Impact, Glitch, RGB Split, Light Leak, Zoom Through, Dip Black/White.  
Effects (8): AEP Ember, Ink, Heat, Night, Bloom grades + AEP Zoom Settle, Impact Shake, Exposure Pop.

The rendered MP4 already contains the matching grade and joins. The presets are for the editable Resolve timeline.

## Import

Create a 24 fps project, import `AnimeEditorPlus.xml`, allow source clip import, and use Scale entire image to fit when resolutions differ.
