# Tests

```powershell
# Full pure-stdlib Python test suite (307 tests; 2 optional skips)
python -B -S -m unittest discover -s tests -q

# Standalone GPU / RAFT-small camera-flow test
.\.venv\Scripts\python.exe -m unittest tests/test_camera_flow.py -v

# Browser UI checks (Node 18+ optional)
node tests/interface.test.js

# Verify installed DaVinci Resolve 18.6 Free assets
python -B -S install_resolve_presets.py --check
```

Node is optional. The stdlib Python tests do not need a browser, Resolve, or a playable video.

## Python test modules (18 files)

| Module | What it covers |
|---|---|
| `tests/test_regression_harness.py` | Golden P0–P4 & sample-edit invariants: `auto_reset_runtime_broker` defaults, `gpu_worker=True` CUDA visibility, `subclips_index.json` integrity, all 9 `.cube` LUT shadow floors, lyric density (`drop_only` / `occasionally` / `every_line`), SFX anti-spam & pitch shift & action synths, Flow V2 whip-streak cap, FCPXML/manifest/Lua/installer checks, `fonts.pick_font_for_vibe`, `flow_v2.central_figure_alignment_score`, `kinetic_text.compute_word_crop_slices`, and Lua `Font`/`CompositeMode` balance |
| `tests/test_companion.py` | In-memory HTTP handler tests: session token, host check, static assets & DOM ID parity (`app.js` vs `index.html`), `GET /fonts`, `GET /subclips`, `GET /subclip-media/<id>`, `POST /subclips/index`, Sakuga auto-extract, `lyrics_mode` & `lyric_font` forwarding on `/export`, generated edit CRUD, clip deletion |
| `tests/test_flow_v2.py` | Flow Engine V2.2 compatibility matrix, hard vetoes, logistic scorer, join typing, and beam search |
| `tests/test_p0_fixes.py` | P0 RuntimeBroker reset, honest `None` telemetry, commit headroom guards, and `.aepseg` intermediates |
| `tests/test_p1_subclips_upscale_rife.py` | Sub-clip extraction contracts, Real-ESRGAN upscale planning/caching, and Flowframes RIFE guardrails |
| `tests/test_p2_compositor_luts.py` | `motion_compositor` carry specs/fallbacks and 3D `.cube` LUT generation/validation |
| `tests/test_p3_lyrics_sentences.py` | Lyric parsing, `SentenceGraph` clauses/anchors, SigLIP margin classification, and `kinetic_text` timing/quadrants |
| `tests/test_phase1.py` – `tests/test_phase6.py` | Incremental phase tests covering transforms, velocity splines, audio/SFX, bridged transitions, Resolve Free 18.6 macros/OTIO/manifest/`AEP_Assemble_Edit.lua` invariants (`test_phase5.py`), and compositor/cutouts |
| `tests/test_pipeline.py` | Core contract tests for beat grids, clip assembly, XML, handle cards, flow scoring, director tools, embeddings helpers, ready-clip loading, and clip deletion |
| `tests/test_interpolate.py` | Flowframes RIFE candidate selection, windowing, deduplication, and cache caps |
| `tests/test_limits.py` | Job Object cap constants, FFmpeg arg injection, `ffprobe` passthrough, and headroom checks |
| `tests/test_breakaway.py` | Windows Job Object breakaway flags for GUI/child helpers |
| `tests/test_camera_flow.py` | RAFT-small camera motion & pattern classification (run **standalone** under `.venv`) |

> **Why run `test_camera_flow.py` standalone?** Inside the combined discovery run, running CUDA initialization in-process after `test_p2_compositor_luts.py` can hit `torch.OutOfMemoryError` because the 2 GB CPU Job Object limits CUDA virtual address mappings even with free VRAM.

## `tests/interface.test.js`

Browser-side checks for duration, length confirm, highlight, start time, section margins, cut marks, footage gate, clip selection controls, and stereo selection.

## What the unit tests do not cover

- Full end-to-end FFmpeg renders and live pixel/visual review of finished AMVs
- Live Resolve 18.6 Free GUI import and playback
- Live Gemini / Grok / LRCLIB network calls

For typography/blend-mode visual changes, render sample 1080p PNG stills via `.venv` and inspect them directly (and confirm partial vs full crop reveal produces `left_region_max_diff=0`). See [current-state.md](current-state.md) for the full verification checklist.
