# Architecture

AnimeEditor+ is a local Windows companion. The browser talks to a loopback HTTP server. The server analyzes a song, reads local clips, asks an optional Cursor model for a brief, and writes a 1080p24 MP4 plus Final Cut Pro 7 XML for DaVinci Resolve 18.6.

```mermaid
flowchart TD
  ui[Browser UI] --> server[run.py loopback server]
  cli[CLI scripts] --> director
  server --> audio[audio.analyze]
  server --> library[library cache]
  library --> scan[handles scan]
  scan --> embed[embed.json vectors]
  audio --> director[director.direct]
  library --> director
  embed --> director
  director --> flow[flow.search]
  director --> model[Cursor brief]
  flow --> render[render MP4]
  director --> xml[Resolve XML]
  render --> judge[judge.review]
```

## Process shape

- `run.py` serves `src/app` on `127.0.0.1` and owns one `Project`.
- CLI scripts call the same library, director, and render modules.
- FFmpeg is an external binary. The app looks in `tools/ffmpeg.exe`, then PATH, then `Documents/twitchdownloader/ffmpeg.exe`.
- Cursor is optional. Without `grok_api_key` in `.env`, the local planner still cuts.

## Layers

1. **Ingest.** Song bytes become 12 kHz mono PCM. Clips are inspected as H.264 MP4 or converted with FFmpeg.
2. **Cache.** Each clip gets a library folder: description, thumbnail, handles, motion features, optional story, optional embeddings.
3. **See.** Proxies and handle cards describe motion, scale, and cut points. CLIP vectors, when present, score how alike two handle frames look.
4. **Cut.** The beam planner chooses shots from action phases. A director note guides the assignment.
5. **Finish.** Looks and transitions are baked into an MP4. XML carries the nearest Resolve-legal transition. Fusion presets hold the real versions.

## Important boundaries

- `python -B -S` is the companion runtime. Do not import torch from `run.py`.
- `encode_embeddings.py` is the only CLIP writer.
- `flow.USE_CLIP` defaults to `"auto"` and loads cached CLIP vectors when they exist. Preview modes can force it on or off.
- Resource caps live in `src/editor/limits.py` and wrap every FFmpeg child.
