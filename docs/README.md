# AnimeEditor+ documentation

This folder is the map of the application. Start here, then open the page for the part you are changing.

The root [README.md](../README.md) is the user guide: install, make an edit, import into Resolve. These pages describe how the code actually works.

## Read first

| Page | Use it when |
|---|---|
| [current-state.md](current-state.md) | **Start here**: full current state, priorities, dual-Python runtime, testing, and known limitations |
| [architecture.md](architecture.md) | You need the module map and data flow |
| [pipeline.md](pipeline.md) | You need the order of a build, from song to MP4 |
| [bottlenecks.md](bottlenecks.md) | You are changing scan, search, render, or resource use |
| [resource-limits.md](resource-limits.md) | You start the app, FFmpeg, or CLIP |
| [agent-guide.md](agent-guide.md) | You are an agent working in this repo |
| [data-layout.md](data-layout.md) | You touch songs, footage, library caches, or scratch |
| [creative-xfactor-plan.md](creative-xfactor-plan.md) | You are implementing the phased Creative "X-Factor" roadmap |
| [flowframes-integration-plan.md](flowframes-integration-plan.md) | Flowframes RIFE speed-ramp interpolation plan & guardrails |
| [flowframes-progress.md](flowframes-progress.md) | Phase-by-phase Flowframes implementation status & benchmarks |

## Parts of the application

| Page | Code |
|---|---|
| [audio.md](audio.md) | `src/editor/audio.py` |
| [media.md](media.md) | `src/editor/media.py`, `src/editor/limits.py` |
| [library.md](library.md) | `src/editor/library.py`, `src/editor/paths.py` |
| [scan.md](scan.md) | `src/editor/eye.py`, `src/editor/handles.py` |
| [embeddings.md](embeddings.md) | `src/editor/embed.py`, `encode_embeddings.py` |
| [director.md](director.md) | `src/editor/director.py`, `src/editor/watch.py`, `src/editor/grok.py` |
| [flow.md](flow.md) | `src/editor/flow.py` |
| [current-state.md](current-state.md) | `src/editor/flow_v2.py`, `src/editor/subclips.py`, `src/editor/subclips_store.py`, `extract_flow_clips.py`, `encode_subclips.py` |
| [current-state.md](current-state.md) | `src/editor/kinetic_text.py`, `src/editor/fonts.py`, `src/editor/sentences.py`, `src/editor/lyrics.py`, `extract_lyrics.py` |
| [current-state.md](current-state.md) | `src/editor/sfx.py`, `src/editor/luts.py`, `src/editor/finishing.py`, `src/editor/upscale.py`, `src/editor/interpolate.py` |
| [render.md](render.md) | `src/editor/render.py`, `src/editor/looks.py`, `src/editor/edit.py` |
| [judge.md](judge.md) | `src/editor/judge.py` |
| [resolve.md](resolve.md) | `src/resolve/fcpxml.py`, `src/resolve/resolve_bridge.py`, `src/resolve/xml.py`, `src/resolve/otio.py`, `src/resolve/presets.py`, `install_resolve_presets.py` |
| [ui.md](ui.md) | `run.py`, `src/app/` |
| [cli.md](cli.md) | `build_project.py`, `preview_flow.py`, `fetch_sakuga.py` |
| [tests.md](tests.md) | `tests/` |

## Rules that stay true

- The companion and core modules (`src/editor/*.py`, `src/resolve/*.py`) import only the Python standard library. Start the launcher with `python -B -S`.
- Heavy ML/CV/imaging workers (`extract_flow_clips.py`, `encode_subclips.py`, `extract_lyrics.py`, `motion_compositor.py`, `kinetic_text.py`) run in `.venv\Scripts\python.exe`; GPU scripts arm `limits.arm(gpu_worker=True)`.
- Internal video intermediates use leak-free `.aepseg` (Matroska) and `auto_reset_runtime_broker` defaults ON (`>= 4096 MB`) to guard against Windows 11 `RuntimeBroker.exe` commit leaks.
- Flow comes first (with central-figure continuity and hero breathing slots). The beat is a bonus. A strong action can skip a beat.
- A director note is the cut. Later repair must not swap those shots.
- Every FFmpeg call goes through `media.ffmpeg_run`, which applies the resource caps.
- Keep API keys in `.env`. Do not commit that file.
