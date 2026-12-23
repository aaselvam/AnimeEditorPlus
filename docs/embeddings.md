# Embeddings

Files: `src/editor/embed.py`, `encode_embeddings.py`

The companion only reads JSON. It never imports torch.

## Encode step

```
python encode_embeddings.py yutapon_cubes
```

Run this without `-S`. It needs FFmpeg plus a user install of CPU PyTorch and OpenCLIP.

For each clip the encoder:

1. Admits or reuses the library entry
2. Skips a fresh `embed.json` unless `--force` is set
3. Loads CLIP ViT-B/32 with QuickGELU, forced onto CPU, two threads
4. Builds or reuses the handle card
5. Extracts at most 8 handle frames, scaled to 512 px wide
6. Writes L2-normalized vectors to `library/<id>/embed.json`

Tags come from the Sakuga sidecar. Stop tags such as `yutapon_cubes` and `yutaka_nakamura` do not separate one join from another.

## How scores use vectors

`attach_embeddings` loads handle vectors onto each track.

`visual_cost` uses distinctive tag overlap as a small nudge and cosine similarity of the touching handle frames as the larger visual term. A similarity of 0.82 or more is treated as a near match.

`peak_similarity` and `looks_like` rank clips that share a look.

`flow.USE_CLIP` defaults to `"auto"`. When cached vectors exist, `pair_cost` adds a CLIP term and prefers `fg_vector` crops. Preview mode `noclip` leaves it off. Modes `after`, `scale`, and `scaleb` turn it on. Re-run `encode_embeddings.py` after this schema bump so schema-2 `fg_vector`s are written.

## Current role

Embeddings can break ties between frames that look alike. They do not choose the action phase, the in point, or the out point. Handle cards and touching-frame motion do that work.
