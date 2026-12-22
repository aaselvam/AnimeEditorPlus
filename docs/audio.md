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

## Cost

On the 225-second Polaris file, `analyze` took 0.58 seconds with the CPU cap on. See [bottlenecks.md](bottlenecks.md).

## Callers

- `run.py` `Project.analyze` receives PCM from the browser
- `build_project.py` and `preview_flow.py` decode with FFmpeg, then call `analyze`
