# Agent guide

Read this before changing the editor or running a preview.

## Start with the docs

1. [architecture.md](architecture.md)
2. [pipeline.md](pipeline.md)
3. [bottlenecks.md](bottlenecks.md)
4. The page for the module you will edit

## Safe commands

```
python -B -S -m unittest discover -s tests -v
node tests/interface.test.js
python -B -S run.py
```

`encode_embeddings.py` must run without `-S`, because it imports torch.

Do not start two copies of the app. Do not launch parallel FFmpeg encodes. Do not raise the resource caps to make a preview finish faster.

## Preview work

`preview_flow.py` builds a frozen 15-second Polaris cut from `yutapon_cubes`. Use it when a change is about flow, not when you only need a unit test.

A warm preview still spends about 12 seconds in `direct()` under the CPU cap, then renders. A cold scan of this pool is several minutes. Check `handles.json` and `motion.json` before forcing a rescan.

`preview_flow.py` turns the model off. It writes `work/<name>/cuts.json` and `edits/<name>_N.mp4`.

## Editing rules that the product already chose

- Flow first, beat second.
- A director note is the assignment. Do not replace those shots with a closer visual match.
- Handle times are the legal in and out points.
- A rising swing is not an out point. Prefer impact or the end of follow-through.
- Hard cut when the picture or motion already continues.
- Embeddings are optional for loading a clip. The beam currently leaves `USE_CLIP` false unless a preview mode turns it on.

## Cache discipline

If you change scan features, bump the matching schema and say so in [scan.md](scan.md) and [data-layout.md](data-layout.md). Expect the next build to rescan. Do not bump a schema for a comment or a rename.

## What not to do

- Do not import torch from the companion.
- Do not call FFmpeg except through `media.ffmpeg_run`.
- Do not decode full-resolution frames into Python lists.
- Do not join every shot in one filter graph. The pairwise join exists because that graph ran out of memory.
- Do not commit `.env`, footage, library caches, or finished MP4s.
