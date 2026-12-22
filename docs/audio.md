# Audio

File: `src/editor/audio.py`

The companion never imports an audio package. The UI decodes the song in the browser to 12 kHz mono. CLI scripts ask FFmpeg for the same PCM and store it as `song-12k.f32`.

## Analysis

`RATE` is 12000. `HOP` is 10 ms.

`features` runs two one-pole filters and writes energy, flux, and bass level on that 10 ms grid. `analyze` then:

1. Picks flux peaks above a local floor
2. Tracks a beat period between 32 and 90 hops
3. Snaps beats onto nearby kicks
4. Marks downbeats every four beats
5. Returns beats as `(seconds, energy, accent)`, plus kicks, downbeats, and BPM

A song shorter than 15 seconds, or a song without enough distinct beats, is rejected.

`suggest` scores every beat-aligned window of the requested duration and returns the start of the strongest window.

## Musical phrase segmentation

`segment_phrases(beats, start, duration, kicks, downbeats)` divides the selected 8–60s section into contrasting ~3.5–7.5s musical phrases, snapping boundaries onto bar downbeats and sharp energy drops (`>= 1.32x`):

- `build`: rising or lower-energy lead-in into a drop (target `2.0–4.4s`)
- `flurry`: post-drop or dense-kick attack favoring quick transitional cuts (`0.75–1.95s`)
- `ride`: sustained high-energy chorus favoring continuous hero sakuga ride-outs (`3.6–7.0s`)
- `breather`: local energy dip favoring steady holds (`2.0–3.8s`)

An anti-monotony contrast pass guarantees both `flurry` and `ride` phrases (and breaks 3-in-a-row identical runs) even on flat wall-of-sound tracks. `phrase_at(phrases, when)` looks up the active phrase for any timeline timestamp.

## Cost

On the 225-second Polaris file, `analyze` took 0.58 seconds with the CPU cap on. See [bottlenecks.md](bottlenecks.md).

## Callers

- `run.py` `Project.analyze` receives PCM from the browser
- `build_project.py` and `preview_flow.py` decode with FFmpeg, then call `analyze`
