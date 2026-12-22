# Resolve export

Files: `src/resolve/xml.py`, `src/resolve/presets.py`, `resolve_presets/`

## XML

`export` writes Final Cut Pro 7 XML at 1920×1080, 24 fps, with the song as the only timeline audio. Clip paths are absolute. Moving the footage breaks the import until the clips are relinked.

Resolve Free 18.6 imports a small set of transitions: Cross Dissolve, Additive Dissolve, Dip to Color, Edge Wipe, and a few other wipes. `looks.transition_spec` maps each editor transition onto the nearest of those. A whip becomes a Cross Dissolve in XML.

## Fusion presets

The real joins live in `resolve_presets/`:

```
python -B -S -m src.resolve.presets
python -B -S -m src.resolve.presets install
```

`install` copies templates into the Resolve user Fusion folder, or into `resolve_templates=` from `.env`.

Transitions: AEP Whip, Flash, Impact, Zoom Through, Light Leak, Swoosh.  
Grades: AEP Ember, Ink, Heat, Night, Bloom.

The rendered MP4 already contains the matching grade and joins. The presets are for the editable Resolve timeline.

## Import

Create a 24 fps project, import `AnimeEditorPlus.xml`, allow source clip import, and use Scale entire image to fit when resolutions differ.
