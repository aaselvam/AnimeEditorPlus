# Data layout

Project media lives outside the git repo, in `Documents/animeeditorplus_projects/`.

```
Documents/animeeditorplus_projects/
  audio/                  songs
  footage/<set>/          source clips and optional Sakuga JSON sidecars
  uploads/                clips added from the browser, kept outside work scratch
  library/
    index.json            one record per clip
    <id>/
      describe.json       framing, motion, description
      handles.json        cut handles and shot phases
      motion.json         10 fps feature samples (schema 11)
      story.json          what happens in the clip
      embed.json          CLIP vectors (`fg_vector` + `fg_vector_hflip`, schema 3)
      thumb.jpg
      *-24.mp4            converted constant-rate copy, when needed
  edits/                  finished MP4s
  work/                   scratch for one build or preview
```

`src/editor/paths.py` is the only place those roots are named.

## Library identity

`library.clip_id` is a CRC of the resolved source path. `fingerprint` uses file size plus the first and last 256 KB. A renamed file with the same bytes can still be recognized. Deleting a clip in the editor removes that library folder, the index record, owned source copies, and any Sakuga sidecar.

## Cache validity

| File | Fresh when |
|---|---|
| `describe.json` | schema matches and source size matches |
| `handles.json` | `schema == 4` and source size matches (schema 3 accepted read-only for legacy fallback) |
| `motion.json` | `schema == 11` (schema 10 backfilled on read; schema 9 accepted read-only) with `blob`, `fg_grid`, `rel_mag`, `coherence`, and `br_cx`/`br_cy`/`br_area`/`br_hue` |
| `story.json` | `schema == 3` and source size matches (schemas 1–2 accepted read-only for offline legacy fallback; `local` stories auto-upgrade when Vision is available) |
| `embed.json` | `schema == 3`, model is `clip-vit-b-32`, source size matches, and every handle has `fg_vector` and `fg_vector_hflip` (schemas 1–2 accepted read-only for fallback) |

`scan_card` validates schemas and sample feature presence (`blob` and `fg_grid`) directly, forcing a rescan when caches are stale or incomplete.

## Work folders

A build writes `cuts.json`, join stills, shot MP4s, `song.wav`, XML, and `edit.mp4` under `work/<name>/`. Scratch is safe to delete. Finished cuts are copied to `edits/`. Browser uploads live in `uploads/`. If an upload matches a file under `footage/<set>/`, the library keeps the footage original and groups the clip with that set.

## V3 Binary ShotGraph & Local SFX Bank (`feat/shotgraph-flow-v3`)

- `library/shots_v3/` — continuous cut-only 8 fps shot-stream index (`SHOTS_V3_SCHEMA = 1`):
  - `shots_v3_meta.json` — cut-only shot records (`in_t`, `out_t`, `crop_box`, `has_audio`, `frame_offset`, `frame_count`, `impact_indices`, `action_tags`, `tag_scores`, `sakuga_score`, `empty_scenery_prob`, `unique_cadence`, `palette_world`) + `impact_bridges`.
  - `shots_v3_frames.bin` — fixed 64-byte (`<12f4B4BQ`) record per 8 fps timestamp (`bg_*`, `fg_*`, `dom_angle`, `line_aniso`, Lab, `symmetry_u8`, `sakuga_u8`, `impact_u8`, `unique_cadence_u8`, `flags_u8`, bitpacked 8×8 `fg_mask_u64`).
  - `shots_v3_emb.bin` + `shots_v3_pca.npz` — 64-dim L2-normalized int8 DINOv2-Small + SigLIP PCA vectors.
  - `shots_v3_siglip.fp16.npy` + `shots_v3_siglip_ids.json` — shot-level SigLIP vectors for lyric-clause retrieval.
- `sfx/_bank/` — local non-Git unpacked SFX bank (466 `weapons.zip` WAVs + 32 CC0 `wyzowl/sfx-kit` WAVs) with FFT-profiled `index.json` storing exact `transient_peak_ms`, `dur_ms`, `rms_db`, and spectral band ratios.
- `audio/voicelines/` — optional user diegetic voiceline folder (`A4` stem).

## Secrets

`grok_api_key` and `sakugabooru_api_key` stay in the repo `.env`. CLIP weights stay in the local PyTorch cache. Neither belongs in git.
