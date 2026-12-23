# Tests

```
python -B -S -m unittest discover -s tests -v
node tests/interface.test.js
```

Node is optional. The Python tests do not need a browser, Resolve, or a playable video.

## `tests/test_pipeline.py`

Contract tests for beat grids, clip assembly, XML, handle cards, flow scoring, director tools, embeddings helpers, ready-clip loading, and clip deletion. MP4 fixtures carry metadata only. They are not playable. `compile_setpts` is checked for a flat exclusive-piece expression, including curves with more than 96 pieces.

## `tests/test_companion.py`

In-memory HTTP handler tests: session token, host check, static files, clip deletion, and rejected Sakuga tags. Render is patched off.

## `tests/test_limits.py`

Checks that FFmpeg arguments hide the GPU and cap threads, that `ffprobe` arguments stay unchanged, that memory readings work, that the cap constants stay at the documented values, and that a short headroom reading rechecks once and then names free commit plus the top commit consumers.

## `tests/interface.test.js`

Browser-side checks for duration, length confirm, highlight, start time, section margins, cut marks, footage gate, clip selection controls, and stereo selection.

## What the tests do not cover

- A real FFmpeg render
- CLIP encoding
- The Cursor API
- Resolve import

After a scan or planner change, run the Python suite first. Use `preview_flow.py` only when the change is about the picture of the cut.
