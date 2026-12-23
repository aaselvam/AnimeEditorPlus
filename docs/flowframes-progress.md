# Flowframes Integration Progress

Tracks implementation progress for [flowframes-integration-plan.md](flowframes-integration-plan.md) so work can resume cleanly across sessions.

## Confirmed Decisions (2026-12-23)

1. **Preflight first:** Run a brief Phase 0 hardware/model test before full implementation.
2. **Strict GPU & Memory-Leak Safety:** Cap RTX 4070 usage well below 50% VRAM (`< 5.5 GB` of `12.2 GB` VRAM; measured `~0.5–0.9 GB` with `rife-ncnn-vulkan.exe -g 0 -j 1:1:1 -u`), keep FFmpeg software-only (`-hwaccel none`), run one child at a time (`limits.exclusive()`), and spawn a fresh short-lived process per shot (so VRAM/RAM is 100% reclaimed by the OS after every shot—zero cross-shot memory leaks).
3. **2× First, Then 4× Side-by-Side:** Start with `2x` (`48 fps`) + `jpg -q:v 2` temp frames as default; once `2x` is working, run `4x` (`96 fps`) tests on shorter clips and produce a side-by-side comparison video.
4. **Resolve Proxies:** Keep compact trimmed H.264 interpolated proxy MP4s (`~0.3–4 MB` each) in `work/<edit>/interp/` and reference them in `AnimeEditorPlus.xml` to keep DaVinci Resolve RAM usage low.

---

## Phase Checklist

| Phase | Name | Status | Summary / Verified Results |
|---|---|---|---|
| **Phase 0** | Preflight, Model Provisioning & Hardware Benchmark | `done` | Installed `rife-v3.1`, `rife-anime`, `rife-v3.0`, `rife-v2.4` into `FlowframesData/pkgs/rife-ncnn/`. Verified `rife-ncnn-vulkan.exe -g 0 -j 1:1:1 -u` runs in **3.38 s** for 1.0 s 1080p24→48 fps **inside untouched 1.5 GB companion cap** with **0 MiB VRAM leak**. |
| **Phase 1** | Core Safe Wrapper (`src/editor/interpolate.py`) | `done` | Built stdlib-only Flowframes discovery, hard duration/frame/disk guardrails (`3.5 s` @ 2×, `1.5 s` @ 4×, `<= 220` frames), scene-cut splitting, `limits.exclusive()` runner, immediate `finally:` temp cleanup, and `500 MB` LRU cache. |
| **Phase 2** | Render & Velocity Integration | `done` | Added `velocity.min_speed`, `recommended_interp_factor`, `slowmo_source_spans`; added `96`/`120`/`47.952`/`95.904` fps to `media.RATES`; wired `render.py` (`render_shot` disables `minterpolate=mi_mode=blend` on interpolated proxies while keeping `tmix` shutter blur on fast wings). |
| **Phase 3** | Beat-Stretch & Planner Awareness | `done` | Parameterized `flow._elastic_snap` (`min_elastic_speed=0.60` for short `<= 2.5 s` clips when Flowframes is enabled, `0.85` when off) and threaded `interp_enabled` through `director.py` (`direct`, `settle`, `dress`, `assign_speed`, `_solve_apex_curve_for_shot`). |
| **Phase 4** | Resolve 18.6 Proxy Parity & Bounded Cache | `done` | Added `paths.FLOWFRAMES` & `paths.INTERP_CACHE`; `render.py` + `src/resolve/xml.py` export compact trimmed `48/96 fps` proxy `<clipitem>`s with `timeremap/graphdict` keyframes and `interp: flowframes ...` comments. |
| **Phase 5** | CLI, UI, Side-by-Side 2×/4× Test & Tests | `done` | Wired `--interp`, `--interp-model`, `--interp-device`, `--interp-max-factor` in `build_project.py`; added **Slow-mo interp** selector (`off` / `2x` / `4x`) in `run.py` + `src/app/`; **121/121 Python tests + Node UI test green**; generated real anime 3-way side-by-side MP4 (`blend` vs `2x` vs `4x`). |

---

## Real Anime Side-by-Side Verification (2026-12-23)

- **Source:** `cyberpunk_edgerunners/5af3baeb471b0f189994b27ca889a990.mp4` (`1.10 s` source → `2.40 s` `apex_lock_ramp`, `0.46x` avg, `0.35x` slow-mo trough)
- **Output:** `C:\Users\aryas\Documents\animeeditorplus_projects\edits\flowframes_compare_blend_2x_4x.mp4` (`0.36 MB`)
- **Metrics (under untouched 2 GB Job / 1.5 GB Process / 25% CPU cap):**
  - **FFmpeg Blend (24 fps):** `1.11 s`
  - **Flowframes 2× (48 fps, `rife-v3.1`, GPU):** `2.24 s`, `34f → 68f`, `31.83 MB` peak temp JPGs, `0.26 MB` proxy MP4
  - **Flowframes 4× (96 fps, `rife-v3.1`, GPU):** `4.47 s`, `34f → 136f`, `69.76 MB` peak temp JPGs, `0.28 MB` proxy MP4
  - **VRAM leak check:** `2579 MiB` start → `2579 MiB` end (**`+0 MiB` delta**)
  - **Temp cleanup:** `0` leftover `_interp_tmp_*` directories
