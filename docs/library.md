# Library

Files: `src/editor/library.py`, `src/editor/paths.py`

The library is the durable memory of each clip. A later build should reuse it.

## Ready clips

`is_ready` is true when the clip has a description and a playable file. Embeddings are optional. The UI copy matches that loader rule.

`load_ready` in `run.py` adds every ready library entry. It does not describe or encode. Before listing, it relinks records whose bytes match a `footage/<set>/` file, so a clip first seen as an upload still groups with that set.

`take` reuses a ready unchanged source. Otherwise `admit` inspects, converts if needed, and writes `describe.json`.

## Description

`describe_clip` samples the clip about every 0.7 seconds by streaming frames, summarizes framing and motion, and writes a thumbnail. Those samples are coarser than the 10 fps handle scan.

## Skip rules

- `genga` and `production_materials` are unfinished production material
- A missing file, a changed source size, or a description-less entry is skipped
- `ready_report` returns both the usable entries and the skip reasons

## Delete

`forget` removes a clip from `index.json` and deletes `library/<id>/`, including descriptions, handles, motion, stories, embeddings, thumbnails, and converted copies. Owned source videos, upload copies, and Sakuga JSON sidecars go with it. A matching file under `footage/` is treated as the same clip. Original files outside the project folder stay in place. The editor calls this through `POST /delete`.

## Index

`library/index.json` stores schema 4 records: source path, prepared path, size, fingerprint, description, and thumbnail. Per-clip folders hold the heavier caches listed in [data-layout.md](data-layout.md).
