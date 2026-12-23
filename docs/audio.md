# Audio

File: `src/editor/audio.py`

The companion never imports an audio package. The UI decodes the song in the browser to 12 kHz mono. CLI scripts ask FFmpeg for the same PCM and store it as `song-12k.f32`.

## Analysis

`RATE` is 12000. `HOP` is 10 ms.

`features` runs two one-pole filters and writes energy, flux, and bass level on that 10 ms grid. `band_features` computes the same legacy curves plus four cascaded one-pole RMS bands (`sub_bass`, `low_mid`, `snare_mid`, `high_air`). `analyze` then:

1. Picks multi-band flux peaks above a local floor, and smooths `bass_level` across 40 ms (`smooth_box`) before kick onset detection so sustained 25–50 Hz sub-bass notes in bass-boosted tracks don't alias into false ripple kicks
2. Detects macro crescendo/drop impact fronts directly from multi-scale RMS energy contrast (`detect_drops`)
3. Detects snare/clap hits (`detect_snares`), high-air riser sweeps and breath windows (`detect_risers_and_breaths`), and half/quarter-beat micro-rhythm targets (`build_sub_beats`)
4. Refines the beat period to sub-hop precision (via 8-beat / 4-beat harmonics) and runs a global Ellis-style dynamic-programming beat tracker so quiet breakdowns and pre-drop silences never cause half-beat phase drift
5. Snaps beats onto nearby kicks (`±30 ms`), measures flux in a `±30 ms` window, lifts genuine transients in brickwalled choruses, and boosts accent on detected drops
6. Aligns downbeats every four beats using both accents and detected drops
7. Computes a 24 fps beat-reactive `pulse_envelope`
8. Returns beats as `(seconds, energy, accent)`, plus `kicks`, `downbeats`, `drops`, `snares`, `risers`, `sub_beats`, `pulse_envelope`, and `bpm`

A song shorter than 15 seconds, or a song without enough distinct beats, is rejected.

`suggest` scores every beat-aligned window of the requested duration and returns the start of the strongest window.

## Musical phrase segmentation

`segment_phrases(beats, start, duration, kicks, downbeats, drops)` anchors phrase boundaries directly onto detected macro drops first (falling back to beat-level energy jumps if `drops` is omitted), then subdivides each inter-drop span along bar downbeats into contrasting ~3.5–6.8s musical phrases. When the UI sends user transition marks, those times become the phrase boundaries instead:

- `build`: rising or lower-energy lead-in into a drop (target `2.0–4.4s`)
- `flurry`: post-drop (`is_drop=True`) or dense-kick attack favoring quick transitional cuts (`0.75–1.95s`)
- `ride`: sustained high-energy chorus favoring continuous hero sakuga ride-outs (`3.6–7.0s`)
- `breather`: local energy dip favoring steady holds (`2.0–3.8s`)

An anti-monotony contrast pass guarantees both `flurry` and `ride` phrases (and breaks 3-in-a-row identical runs) even on flat wall-of-sound tracks. When `risers` are provided, phrases also carry `has_riser` and `breath_window` flags to cue riser accelerations, pre-drop breaths, and micro-bridges. `phrase_at(phrases, when)` looks up the active phrase for any timeline timestamp.

## Waveform markers

The UI draws markers on the waveform canvas directly from `/analyze`: mint ticks (`#90efd3`) for strong beats (`accent > 0.7`) inside the selected window, amber markers (`#ffb86c`) for detected macro beat drops (`track.drops`) inside and outside the selection, and cyan lines (`#7af0ff`) for transition spots the user marked after confirming length.

## Cost

On the 225-second Polaris file, `analyze` took 0.58 seconds with the CPU cap on. See [bottlenecks.md](bottlenecks.md).

## Callers

- `run.py` `Project.analyze` receives PCM from the browser
- `build_project.py` and `preview_flow.py` decode with FFmpeg, then call `analyze`
