# Flowframes Integration Plan (Speed-Ramps & Beat-Matched Slow-Mo)

**Goal:** Integrate the local Flowframes installation (`C:\Users\aryas\Documents\Flowframes`) into AnimeEditor+ as a tightly bounded, optical-flow frame interpolation tool for **speed-ramped shots** and **beat-matched slow-downs**—delivering silky 48–96 fps slow-motion in 24 fps AMVs without frame-blending ghosting, while strictly preventing the file-size, scratch-disk, and RAM explosions that happen when interpolating long clips.

---

## 1. Why Add Flowframes to AnimeEditor+

Right now, AnimeEditor+ has a continuous C1 velocity engine (`src/editor/velocity.py`: `whip_u_curve`, `apex_lock_ramp`, `dramatic_slowmo_drop`, `beat_pulse_ramp`, `riser_accel`), but slow-motion rendering and beat stretching hit two hard quality walls:

1. **Ghosting / stutter inside speed-ramp troughs (`looks.py:575-581`):**
   - When a velocity spline dips below `0.82x` (`velocity.has_slowmo`), `shot_filter()` currently inserts FFmpeg's `minterpolate=fps=24:mi_mode=blend`. That only alpha-blends neighboring 24 fps frames, creating double-exposed anime lineart ghosts—or, without it, choppy 10–12 fps frame duplication.
2. **Rigid beat-matching slow-down floor (`flow.py:951, 969`):**
   - `_elastic_snap()` clamps slow-down to `0.85x` because slowing 24 fps anime further looks visibly stuttery without synthesized intermediate frames.
   - With optical-flow interpolation on demand, the planner can cleanly stretch a short hero cut (e.g., `0.70 s` source stretched to a `1.10 s` beat/drop window at `0.64x`) so the action finishes dead-on the beat instead of cutting early or getting rejected.

**The AMV Payoff:**
- **Silky speed-ramp troughs:** Fast whip-in (`2.4x`) → buttery RIFE slow-mo focus (`0.40x–0.65x` drawn from 48/96 fps source) → explosive whip-out (`2.4x`), with `tmix` shutter blur preserved on fast edges and `minterpolate=blend` disabled on interpolated slow-mo.
- **Beat-locked slow-downs:** Short sakuga cuts and `apex_lock_ramp` payoffs (kiss, sword clash, punch impact) can breathe in real optical-flow slow-mo to hit the exact beat.

---

## 2. Ground-Truth Audit of the Local Flowframes Install & Machine

Inspected directly at `C:\Users\aryas\Documents\Flowframes` and matched against `docs/resource-limits.md`:

| Component | Observed State | Implication for Integration |
|---|---|---|
| **Flowframes Version** | `1.36.0` (`FlowframesData/ver.ini`) | `Flowframes.exe` is a WinForms GUI wrapper; do **not** automate the GUI. Invoke its bundled CLI engines directly. |
| **Machine GPU** | **NVIDIA GeForce RTX 4070** (`12,282 MiB VRAM`, driver `621.14`) | Dedicated 12 GB VRAM pool (separate from 16 GB system RAM / pagefile). |
| **Engine A (Primary): `rife-ncnn-vulkan.exe`** | `FlowframesData/pkgs/rife-ncnn/rife-ncnn-vulkan.exe` (`4.3 MB` native C++ binary). Flags: `-i indir -o outdir -m model -g gpu-id -j load:proc:save -f %08d.png [-u] [-x]`. Supports `rife-anime` (RIFE 1.8 2D), `rife-v2.4`, `rife-v3.0`, `rife-v3.1`. | **Recommended default engine.** Fast cold start, zero Python/PyTorch overhead, native Vulkan works cleanly on RTX 4070, low host RAM (`~300–600 MB`), tunable threads (`-j 1:1:1` or `1:2:1`), and CPU fallback (`-g -1`). Exact `2x` per pass (2 passes on a tiny window for `4x`). |
| **Engine B (Optional): `rife-cuda/rife.py`** | `FlowframesData/pkgs/py-amp/python.exe` + `pkgs/rife-cuda/rife.py` (`torchvision 0.8.2+cu110`). Supports `--multi N`, `--fp16`, `--scale`, `--rbuffer`, `--wthreads`, RIFE `1.8`–`4.0`. | **Secondary / opt-in only.** Two major caveats: (1) `cu110` predates RTX 4070 Ada Lovelace (`sm_89`), so PyTorch CUDA kernels may fail or stall on PTX JIT; (2) loading `torch_cuda.dll` on Windows can commit `1.8–3.0 GB` virtual memory, colliding with `limits.py`'s `1.5 GB` per-process cap. |
| **Bundled FFmpeg** | `FlowframesData/pkgs/av/ffmpeg.exe` | Ignore; continue using AnimeEditor+'s own `media.ffmpeg()` through `media.ffmpeg_run()` so all FFmpeg caps stay uniform. |
| **Model Weights Status** | **Not yet downloaded.** `pkgs/rife-ncnn/` and `pkgs/rife-cuda/arch/` contain `models.json` manifests, but no `.bin`/`.param` or `.pkl` model weight folders yet (`fetchModelsFromRepo: False` in `config.json`). | **Phase 0 prerequisite:** Provision model weights once (via Flowframes or verified model folder) and validate them in preflight. If absent, AnimeEditor+ must cleanly fall back to `minterpolate=mi_mode=blend` with a clear status note. |
| **AnimeEditor+ Resource Caps** | `src/editor/limits.py`: 2 GB job RAM, 1.5 GB process RAM, 25% CPU, 2 threads, `CUDA/HIP/OpenCL` hidden, one heavy child at a time (`limits.exclusive()`). | `rife-ncnn-vulkan.exe` must run serialized under `limits.exclusive()` + `limits.ensure_headroom()` + `limits.attach(pid)` + strict timeouts. Never run FFmpeg and RIFE concurrently. Note that Vulkan is not hidden by `CUDA_VISIBLE_DEVICES=-1`; GPU usage must be an explicit opt-in/bounded policy (`--interp-device auto|gpu|cpu`). |
| **MP4 Inspector (`media.py:16`)** | `RATES = (24, 25, 30, 48, 50, 60, 23.976, 29.97, 59.94)` | `48` is already legal in `inspect_mp4()`, but **`96` (and `48000/1001`, `96000/1001`) must be added** if `4x` interpolated MP4s are inspected as `Clip`s. |

---

## 3. Why File Sizes Explode — And the Hard Guardrails Against It

Both `rife-ncnn-vulkan.exe` and `rife-cuda/rife.py` operate on **extracted image sequences on disk**, not streaming video pipes. That is why interpolating an untrimmed 10–20 second 1080p clip explodes:

| Scenario (1080p24 source) | Input Frames | Output Frames | Temp Disk (PNG @ ~2.5 MB/f) | Temp Disk (JPG q=2 @ ~250 KB/f) | Encoded H.264 Proxy (CRF 16) |
|---|---:|---:|---:|---:|---:|
| **Bad:** Full 20 s clip @ `4x` (96 fps) | 480 (~1.2 GB) | 1,920 (~4.8 GB) | **~6.0 GB** | ~600 MB | ~45–90 MB |
| **Bad:** Full 15 s clip @ `8x` (192 fps) | 360 (~0.9 GB) | 2,880 (~7.2 GB) | **~8.1 GB** | ~810 MB | ~90–160 MB |
| **Good (Plan):** Trimmed 1.5 s shot @ `2x` (48 fps) | 36 (~90 MB) | 72 (~180 MB) | ~270 MB | **~27 MB** | **~2.5–4 MB** |
| **Good (Plan):** Surgical 0.9 s slow-mo trough @ `4x` (96 fps) | 22 (~55 MB) | 88 (~220 MB) | ~275 MB | **~28 MB** | **~2.5–4 MB** |

### Seven Non-Negotiable File-Size & Resource Guardrails

Every Flowframes invocation MUST enforce all seven rules in code (not just prompt advice):

1. **Never Interpolate a Full Source Clip:**
   - Only extract the **exact trimmed source window** `[src_start, src_end]` actually consumed by a speed-ramped shot (plus at most `±2` source frames of boundary pad for clean optical-flow endpoints, `~0.08 s` each side).
   - For longer speed-ramped shots (`> 2.5 s` source) where only a middle trough or beat-drop window slows below `0.92x`, **surgically extract and interpolate only the slow-mo sub-span** (Phase 3), leaving the `>= 1.0x` normal/fast wings untouched!
2. **Hard Per-Shot Duration & Frame Ceilings:**
   - **Never interpolate a span longer than `MAX_SOURCE_SECONDS`:**
     - `2x` (`24 → 48 fps`): hard cap **`3.5 s`** source (`<= 84` input frames, `<= 168` output frames).
     - `4x` (`24 → 96 fps`): hard cap **`1.5 s`** source (`<= 36` input frames, `<= 144` output frames).
   - **Hard total output-frame ceiling per shot:** `<= 220` frames. If a shot exceeds the cap and cannot be narrowed to a slow-mo sub-span, automatically downgrade `4x → 2x` or fall back cleanly to FFmpeg `minterpolate=mi_mode=blend`.
   - **Never allow `8x` (`192 fps`)** in automated builds.
3. **Minimum Necessary Multiplier Selection:**
   - Compute the curve's true minimum sustained speed `min_v` over any `>= 0.15 s` slow-mo span (using `velocity.eval_speed`):
     - `min_v >= 0.90x` → **Skip Flowframes (`1x`)**. Fast ramps (`> 1.0x`) need zero interpolation; `tmix` shutter blur handles them.
     - `0.48x <= min_v < 0.90x` → **`2x` (`48 fps`)**. At `0.50x` playback on a 24 fps timeline, 48 fps provides **1 unique real/RIFE frame per output frame**!
     - `0.25x <= min_v < 0.48x` → **`4x` (`96 fps`)**. Only triggered for deep slow-mo troughs or heavy beat stretches, and strictly subject to the `1.5 s` cap.
4. **Compact Intermediate Frame Format + Immediate `finally:` Cleanup:**
   - Support high-quality temporary frames (`jpg` at FFmpeg `-q:v 2` ≈ 10× smaller than PNG and virtually indistinguishable before H.264 CRF 16 encoding, with optional `png` lossless mode for maximum purity).
   - Write temp frame folders inside a dedicated per-shot scratch directory (`work/<edit>/_interp_tmp_<shot>/`), encode the compact H.264 MP4 (`CRF 16`, `-preset fast`, `yuv420p`), and **delete the entire temp frame folder immediately inside a `finally:` block** before starting the next shot—even if RIFE or FFmpeg errors or times out!
   - Never keep raw extracted PNGs/JPGs across multiple shots at once. Peak temp disk is strictly **one shot at a time** (`< 300 MB` worst-case PNG, `< 40 MB` JPG).
5. **Pre-Flight Disk Space Check:**
   - Before extracting frames, verify `shutil.disk_usage(work).free >= max(1.5 GB, 4 * estimated_temp_bytes)`. If disk headroom is low, skip Flowframes gracefully and fall back to `minterpolate=mi_mode=blend`.
6. **Per-Edit Interpolation Budget:**
   - Cap total interpolated work per edit (e.g., max **`6` shots** and max **`12.0 s` total interpolated source seconds** per 30 s edit, scaling proportionally for 15–60 s edits).
   - Prioritize shots by impact score: (1) `apex_lock_ramp` climax/beat-drop shots, (2) beat-stretched elastic slow-downs (`planned_speed < 0.85x`), (3) `dramatic_slowmo_drop` / `whip_u_curve` hero shots with deepest slow-mo (`lowest min_v`).
7. **Bounded Persistent Proxy Cache (Optional, LRU-Capped):**
   - If reusing interpolated sub-clips across re-renders or exporting for DaVinci Resolve, store compact H.264 sub-clips under `Documents/animeeditorplus_projects/work/` or `library/<clip_id>/interp/` with a **hard total cache cap (e.g., `500 MB` LRU eviction)** so repeated experiments never silently accumulate gigabytes.

---

## 4. Anime-Specific Visual Quality Safeguards

Interpolating 2D anime has two classic failure modes that live-action video does not. The integration must handle both explicitly:

1. **Internal Scene-Cut Protection (Zero Morphing Across Cuts):**
   - Even inside a 2-second trimmed excerpt, an uncleaned clip or wide handle might cross a hard cut. Running RIFE across a cut creates ugly warped "melting" frames.
   - **Solution:** Before interpolating `[src_start, src_end]`, check the clip's cached `handles.json` / `motion.json` cut timestamps (or run a fast lightweight luma-diff check on the extracted frames with threshold `~0.25`, matching Flowframes' own `scnDetectValue = 0.2`). If an internal cut exists at frame `k`:
     - Either split the interpolation batch into `[0..k]` and `[k+1..end]` and duplicate boundary frames across the cut (never synthesize between `k` and `k+1`), OR refuse to interpolate across the cut boundary.
2. **Anime "On Twos / On Threes" Duplicate Frames (Cel-Aware Dedup):**
   - Much anime is drawn at 12 fps (each drawing held for 2 frames in a 24 fps file) or 8 fps (held for 3 frames).
   - If raw duplicate pairs `(A, A, B, B)` are passed directly to RIFE `2x`, the output is `(A, A, A, A_B, B, B, B)`—a 3-frame freeze followed by a sudden jump, which looks like pulsing/stuttering in slow-mo!
   - **Phase 2 Baseline:** Run directly on extracted frames first (works great on 24 fps sakuga / camera pans / 3D-assisted cuts).
   - **Phase 3 Anime Upgrade (`dedup_mode="auto"`):** Detect near-identical consecutive frames (`mean_abs_diff < 1.5 / 255` on a tiny downscaled check, or FFmpeg `mpdecimate` metadata), collapse duplicate runs `A×k → A`, interpolate smoothly across unique drawings with variable timestamp allocation `(t_i)` (or `rife-ncnn-vulkan` pairs + uniform timestamp redistribution across the original span `k * factor`), so `A, A, B, B` becomes a smooth, even ramp `A → A_25 → A_50 → A_75 → B`!
3. **No Double-Processing in `shot_filter()`:**
   - When a shot uses a Flowframes-interpolated `48/96 fps` source clip, `render_shot()` MUST pass **`slowmo_blend=False`** to `looks.shot_filter()` so FFmpeg does **not** stack `minterpolate=mi_mode=blend` on top of real RIFE frames.
   - Keep `tmix=frames=3:weights='1 2 1'` active **only** on fast ramp wings (`v(t) >= 1.60x`) so fast whips still have buttery shutter blur.
4. **Exact FPS-Agnostic Time Remapping:**
   - `velocity.compile_setpts()` (`src/editor/velocity.py:1088`) computes `X = (PTS-STARTPTS)*TB` in **zero-based source seconds** (not frame numbers).
   - Therefore, feeding a trimmed `48 fps` or `96 fps` H.264 sub-clip into the **exact same `compile_setpts()` expression followed by `fps=24`** automatically samples the real RIFE intermediate frames at the exact C1 spline timestamps with zero drift!

---

## 5. Target Architecture & Module Touchpoints

```mermaid
flowchart TD
  plan[Director Plan + Velocity Curves] --> sel[interpolate.select_candidates<br/>min_v < 0.90x, priority & edit budget]
  sel --> guard[Hard Guardrails<br/>trim to exact shot/slowmo span,<br/>duration/frame caps, disk & RAM check]
  guard --> cutcheck[Scene-Cut & Anime Dedup Check<br/>never morph across internal cuts]
  cutcheck --> extract[FFmpeg Trim & Frame Extract<br/>media.ffmpeg_run -> temp dir JPG/PNG]
  extract --> rife[Flowframes Engine Runner<br/>rife-ncnn-vulkan.exe under limits.exclusive<br/>2x -> 48fps or 2-pass 4x -> 96fps]
  rife --> encode[FFmpeg Encode Compact Proxy MP4<br/>H.264 CRF 16, 48/96fps -> ~2-4 MB]
  encode --> cleanup[Immediate finally: Cleanup<br/>delete raw frame temp dirs]
  cleanup --> rshot[render.render_shot<br/>input=proxy MP4, slowmo_blend=False,<br/>same velocity.compile_setpts -> 1080p24]
  cleanup --> xml[resolve/xml.py<br/>reference persistent proxy Clip<br/>with 48/96fps Time Remap keyframes]
```

### Files to Add / Modify

| File | Role in Integration |
|---|---|
| `src/editor/interpolate.py` *(new)* | Self-contained, stdlib-only Flowframes discovery, preflight validation, model resolution, candidate scoring & budget planner, hard size/frame/disk guardrails, scene-cut splitting, anime dedup helper, `rife-ncnn-vulkan.exe` (and optional `rife-cuda`) subprocess runner under `limits.exclusive()`, compact proxy encoder, immediate temp cleanup, and LRU cache manager. |
| `src/editor/velocity.py` | Add small read-only curve inspection helpers: `min_speed(curve)`, `slowmo_source_spans(curve, threshold=0.92, pad_s=0.08)` (returns exact source `[s0, s1]` intervals where `v(t) < threshold` for surgical sub-span interpolation!), and `recommended_interp_factor(curve)`. |
| `src/editor/render.py` | In `render()` / `render_shot()`: accept `interp_mode` (`"off" | "auto" | "on"`), `interp_engine`, `interp_device`, `interp_cache`. Pre-select budgeted shots via `interpolate.select_candidates()`, materialize each trimmed high-FPS proxy right before rendering that shot (or on demand), feed the proxy clip into `render_shot()` with `slowmo_blend=False`, adjust `start` offset to the proxy's local origin, and record interpolation telemetry for `cuts.json` / `edit-notes.json` / Resolve XML. |
| `src/editor/looks.py` | Ensure `shot_filter(..., slowmo_blend=False)` cleanly skips `minterpolate=mi_mode=blend` while keeping `scale/crop/setsar/fps=24` and fast-wing `tmix`. |
| `src/editor/media.py` | Add `96`, `48000 / 1001`, `96000 / 1001`, `120` to `RATES` so `inspect_mp4()` validates `48/96 fps` interpolated proxy MP4s cleanly. |
| `src/editor/flow.py` | Add optional `min_elastic_speed` parameter (default `0.85` when Flowframes is off; widened to `0.60` when Flowframes is enabled, with a small budget/regularization cost so beat-stretches stay earned rather than overused). |
| `src/editor/director.py` | Pass `interp_enabled` into `flow.search` and `assign_speed()`. Allow slightly deeper slow-mo troughs (`hold_speed` down to `0.45x` on emotional/climax `apex_lock_ramp` & `dramatic_slowmo_drop`) when Flowframes is available. Tag shots with `interp_hint` (`"apex"`, `"beat_stretch"`, `"speedramp"`). |
| `src/editor/paths.py` | Add `FLOWFRAMES` default discovery paths (`FLOWFRAMES_DIR` env / `.env` override → `Path.home() / "Documents" / "Flowframes"`) and `INTERP_CACHE = WORK / "_interp_cache"` (or per-project `interp/` media folder for Resolve export). |
| `src/resolve/xml.py` | When a `Shot` carries an interpolated persistent proxy clip, reference that `48/96 fps` proxy file with `source_in` / `source_out` and `speed_keyframes` in the proxy's timebase (with clean fallback to original 24 fps clip + `<comment>` note if proxy persistence is off). |
| `build_project.py`, `run.py`, `src/app/` | Expose `--interp {off,auto,on}`, `--interp-model`, `--interp-device {auto,gpu,cpu}`, `--interp-max-factor {2,4}` in CLI; add a clean **Speed-ramp interpolation (Flowframes)** toggle/selector + availability badge in the companion UI. |
| `tests/test_pipeline.py`, `tests/test_limits.py` | Comprehensive mocked + synthetic FFmpeg tests covering guardrails, caps, cleanup, fallback, spline sync, beat-stretch, and XML export (zero dependency on Flowframes being installed in CI). |

---

## 6. Phased Implementation Roadmap

### Phase 0 — Flowframes Preflight, Model Provisioning & Hardware Verification
*Goal: Confirm exact runtime behavior on this RTX 4070 machine before wiring into the editor.*

1. **Provision RIFE Models Once:**
   - Open Flowframes (or fetch the official RIFE-NCNN models) so `FlowframesData/pkgs/rife-ncnn/` contains at least **`rife-v3.1`** (general default) and **`rife-anime`** (2D anime option), each with `flownet.param` and `flownet.bin`.
   - Record the exact directory structure and verified files in `docs/flowframes.md`.
2. **Controlled Single-Clip Benchmark (1.0 s 1080p24 test slice):**
   - Benchmark `rife-ncnn-vulkan.exe -i in -o out -m <model> -g 0 -j 1:1:1` vs `-g -1` (CPU):
     - Measure wall time, peak host RAM / Windows commit, peak VRAM, and verify whether it runs cleanly inside `limits.py`'s 2 GB Job Object (`1.5 GB` process cap).
   - Benchmark `jpg -q:v 2` vs `png` intermediate frames for disk size, I/O speed, and visual quality after H.264 CRF 16 re-encode.
   - Optionally probe `py-amp/python.exe rife-cuda/rife.py` on RTX 4070 to confirm whether `cu110` works or fails on `sm_89` (documenting the result so we never ship a broken default).
3. **Exit Criteria:**
   - Verified command line for `rife-ncnn-vulkan.exe` completes a 1.0 s 1080p24 → 48 fps clip in `< 5 s` on GPU, `< 1.0 GB` host RAM, `< 100 MB` temp disk (JPG), and cleanly exits with code `0` inside `limits.py`.

---

### Phase 1 — Core Safe Wrapper (`src/editor/interpolate.py`)
*Goal: Build a rock-solid, pure-stdlib Flowframes wrapper with unbreakable size/disk/RAM safety.*

1. **Discovery & Preflight (`discover_flowframes`, `is_available`, `capabilities`):**
   - Resolution order: explicit arg → `FLOWFRAMES_DIR` in env / `.env` → `~/Documents/Flowframes`.
   - Verifies both `rife-ncnn-vulkan.exe` and at least one valid model directory (`flownet.param` + `flownet.bin` non-empty).
   - Prefers `rife-v3.1` (general/sakuga) or `rife-anime` (configurable via `model="auto" | "rife-v3.1" | "rife-anime" | ...`).
2. **Hard Guardrail Validator (`plan_clip_interp`):**
   - Computes exact trimmed window `[trim_start, trim_end]` with `<= 2` frames boundary pad (clamped to `[0, clip_duration]`).
   - Enforces `MAX_SOURCE_SECONDS = {2: 3.5, 4: 1.5}`, `MAX_OUTPUT_FRAMES = 220`, `MIN_FREE_DISK_BYTES = 1.5 GB`.
   - Automatically downgrades `4x → 2x` if `source_len > 1.5 s`, or returns `skip_reason` if `source_len > 3.5 s`.
3. **Subprocess Runner (`_run_rife_ncnn`):**
   - Runs under `limits.exclusive()` + `limits.ensure_headroom()` + `limits.attach(proc.pid)`.
   - Caps stdout/stderr capture (`limits.MAX_CAPTURE`), enforces per-pass timeout (`timeout = max(30, int(frame_count * 1.5))`), kills child tree cleanly on timeout/error.
   - Uses `-j 1:1:1` (or `1:2:1`) to keep host RAM and CPU spikes bounded.
4. **End-to-End Bounded Clip Interpolator (`interpolate_window`):**
   - Step A: `media.ffmpeg_run` extracts ONLY `[trim_start, trim_end]` at `1920x1080` (or native if `<= 1080p`, never upscaling 4K!) into `_tmp/in/%08d.jpg` (default `q:v 2`, configurable `png`).
   - Step B: Scene-cut detection across extracted frames (from `handles.json` cuts + lightweight neighbor check); splits batches at internal cuts so RIFE never morphs across a cut.
   - Step C: Runs `rife-ncnn-vulkan.exe` (1 pass for `2x`, 2 sequential passes for `4x`, deleting pass-1 output immediately after pass-2 completes!).
   - Step D: `media.ffmpeg_run` encodes output frames at exact `src_fps * factor` (`48` or `96` fps) to a single compact H.264 MP4 (`-crf 16 -preset fast -pix_fmt yuv420p -movflags +faststart`).
   - Step E (`finally:`): `shutil.rmtree(tmp_dir, ignore_errors=True)` guarantees **zero leftover frame folders**, even on crash or Ctrl+C.
5. **Verification & Exit Criteria:**
   - Unit tests with mocked RIFE binary verifying: (a) untrimmed 20 s requests are rejected/clamped, (b) `4x` auto-downgrades to `2x` past `1.5 s`, (c) temp directories are always deleted even when RIFE exits non-zero or times out, (d) low-disk preflight skips cleanly, (e) missing Flowframes returns clean unavailable status without crashing.

---

### Phase 2 — Velocity & Render Pipeline Integration (`velocity.py`, `render.py`, `looks.py`, `media.py`)
*Goal: Automatically interpolate eligible speed-ramped shots during `render()` and feed them seamlessly into `compile_setpts()`.*

1. **Curve Introspection (`src/editor/velocity.py`):**
   - `min_speed(curve, window_s=0.15)`: sliding-window minimum instantaneous speed so 1-frame dips don't falsely trigger `4x`.
   - `recommended_interp_factor(curve, max_factor=4)`:
     - `1` if `min_speed >= 0.90`
     - `2` if `0.48 <= min_speed < 0.90`
     - `4` if `min_speed < 0.48` (clamped by `max_factor`).
   - `slowmo_source_spans(curve, threshold=0.92, pad_s=0.08)`: exact source intervals `[(s0, s1), ...]` where the shot is actually in slow motion.
2. **Edit-Level Candidate Selection & Budget (`interpolate.select_candidates`):**
   - Scans `plan` before shot rendering, ranks shots needing `factor >= 2` by priority (`planned_apex` > `beat_stretch` > deepest `min_speed` > climax/drop phrase), and enforces per-edit caps (`max_shots = max(2, round(6 * duration / 30))`, `max_total_source_s = 12.0 * duration / 30`).
3. **Render Wiring (`src/editor/render.py`, `looks.py`, `media.py`):**
   - Add `96`, `48000 / 1001`, `96000 / 1001`, `120` to `media.RATES`.
   - In `render_shot()`:
     - When a shot is selected for Flowframes interpolation, materialize its trimmed `[start, start + source_len]` proxy MP4 at `48` or `96` fps (with `lead_seconds` and `handle / FPS` included when small, keeping exact frame alignment for Phase 4 bridges and Phase 5 V2 composites!).
     - Substitute that proxy MP4 as the `-i` input starting at `0.000` (local origin), keep the exact same `velocity.compile_setpts(active_speed, slot_seconds, lead_seconds)`, and pass **`slowmo_blend=False`** to `looks.shot_filter()`.
     - Keep `tmix` enabled on `fast_frame_ranges()` (`v(t) >= 1.60x`).
     - On any Flowframes runtime error, log a warning on the shot report and seamlessly fall back to the original 24 fps clip with `slowmo_blend=True`—**never fail an edit build because of Flowframes.**
4. **Verification & Exit Criteria:**
   - Synthetic FFmpeg + mocked-RIFE test verifying exact frame count (`total`), zero `minterpolate=mi_mode=blend` in the FFmpeg filter graph when interpolated, preserved `tmix` on fast wings, and fallback to `minterpolate=blend` on RIFE failure.
   - Real-media A/B visual check on a 3 s `whip_u_curve` (`0.45x` trough) and an `apex_lock_ramp` shot: compare ghosting/smoothness before vs. after and confirm net temp disk never exceeds `300 MB` and `0` temp frame files remain after render.

---

### Phase 3 — Beat-Matching Slow-Down, Surgical Sub-Spans & Anime Dedup (`flow.py`, `director.py`, `interpolate.py`)
*Goal: Unlock Flowframes as a true creative AMV tool—letting the planner slow clips down smoothly to hit beats, and minimizing interpolated bytes on longer shots.*

1. **Elastic Beat-Stretch Unlock (`src/editor/flow.py`):**
   - Parameterize `_elastic_snap(..., min_elastic_speed=0.85)`:
     - When Flowframes is disabled (`off` or unavailable): keep `min_elastic_speed = 0.85` (100% unchanged behavior).
     - When Flowframes is enabled: widen `min_elastic_speed` to **`0.60`** (for shots whose natural `dur <= 2.5 s`), with a mild speed-deviation regularization so the planner only slows down below `0.85x` when it earns a genuine kick/snare/phrase-drop lock!
2. **Deeper Hero Slow-Mo Curves (`src/editor/director.py`):**
   - In `_solve_apex_curve_for_shot()` and `assign_speed()`: when `interp_enabled=True`, allow `apex_lock_ramp` and `dramatic_slowmo_drop` troughs down to `0.45x–0.55x` (instead of `0.58x–0.65x`) on climax/emotional drops for true anime AMV "time-stop" punch.
   - Record `interp_reason` on each planned shot (`"apex_slowmo"`, `"beat_stretch"`, `"u_curve_trough"`).
3. **Surgical Slow-Mo Sub-Span Interpolation (For Shots `> 2.5 s`):**
   - If a 4.0 s `beat_pulse_ramp` or `apex_lock_ramp` exceeds the `3.5 s` whole-shot cap, use `velocity.slowmo_source_spans()` to interpolate **only** the `~1.0–1.8 s` sub-span where `v(t) < 0.92x`, then assemble `[head_24fps (fps-normalized), slowmo_48fps, tail_24fps]` (or apply `setpts` per piece and concat) so even long hero shots stay under the tiny disk budget!
4. **Anime "On-Twos" Cel Dedup (`dedup_mode="auto"`):**
   - Optional lightweight duplicate-frame detector before RIFE so 12 fps anime cels don't double-hold/pulse in slow-mo; collapses identical frames (`diff < 1.5/255`), interpolates unique cel transitions evenly, and preserves exact original duration (`abs(out_dur - in_dur) <= 1 frame`).
5. **Verification & Exit Criteria:**
   - Unit test in `tests/test_pipeline.py`: given a `0.75 s` source clip and a target phrase drop at `+1.15 s` (`0.65x`), verify `_elastic_snap` refuses it when `min_elastic_speed=0.85` (Flowframes off) and cleanly locks the beat at `0.65x` when `min_elastic_speed=0.60` (Flowframes on).
   - Unit test for surgical sub-span extraction: verify a 5.0 s clip with a 1.1 s slow-mo trough extracts `<= 32` frames instead of `120`.
   - Unit test for anime on-twos dedup: synthetic 12 fps stepped-motion clip (`[A, A, B, B, C, C]`) produces smooth monotonic motion without 3-frame freezes.

---

### Phase 4 — DaVinci Resolve 18.6 Parity & Bounded Proxy Cache (`src/resolve/xml.py`, `paths.py`)
*Goal: Give DaVinci Resolve the actual buttery 48/96 fps speed-ramped media, not just the 24 fps original.*

1. **Compact Persistent Proxies for Resolve (`work/<edit>/interp/`):**
   - Keep the tiny (`~2–5 MB`) trimmed H.264 interpolated sub-clips in `work/<edit>/interp/shot-XXX-48fps.mp4` (unlike the raw temp frames, which are always deleted immediately!).
   - Also maintain an optional LRU-capped cross-build cache (`work/_interp_cache/`, hard cap `500 MB`, keyed by `(clip_fingerprint, trim_start_ms, trim_end_ms, factor, model, dedup)`) so re-rendering the same edit with a different look or transition doesn't re-run RIFE.
2. **Resolve FCP7 XML Export (`src/resolve/xml.py`):**
   - When a `Shot` has a persisted interpolated proxy `Clip` (`48` or `96` fps):
     - Point the XML `<clipitem>` to the proxy file (`source_in = 0` or local lead offset, `source_out = proxy_span`, `clip.fps = 48` or `96`).
     - Emit exact `velocity.resolve_keyframes(spd, frames, local_source_in, proxy.fps, FPS)` under `timeremap/graphdict`.
     - Add `interp: flowframes 48fps (rife-v3.1)` to the clip `<comment>`.
   - **Compatibility Check (to test in Phase 4):** Verify Resolve 18.6 Free cleanly imports `<timebase>48</timebase>` and `<timebase>96</timebase>` in FCP7 `xmeml` v5. If Resolve 18.6 rejects `<timebase>96</timebase>`, write `4x` Resolve proxies at `60` or `48` fps conformed slow-mo (or fall back to referencing the original 24 fps clip with a `<comment>` cue for `4x` while using native `48 fps` proxies for `2x`).
3. **Verification & Exit Criteria:**
   - Unit test verifying `xml.export()` emits valid `<file>` + `<rate><timebase>48</timebase>` + strictly increasing `timeremap/graphdict` keyframes for interpolated shots, and normal 24 fps references for non-interpolated shots.
   - Manual Resolve 18.6 import test confirming no media-offline errors and smooth slow-mo playback on the imported timeline.

---

### Phase 5 — CLI, Companion UI, Telemetry & Docs (`build_project.py`, `run.py`, `src/app/`, `docs/`)
*Goal: Make Flowframes effortless to toggle, inspect, and troubleshoot.*

1. **CLI Flags (`build_project.py`):**
   - `--interp {off,auto,on}` (default `off` initially until validated, or `auto` once Phase 0–2 are battle-tested: uses Flowframes when installed & models exist, falls back cleanly when absent).
   - `--interp-model {auto,rife-v3.1,rife-anime,rife-v2.4,rife-v3.0}` (default `auto`: `rife-v3.1`, or `rife-anime` when user opts in).
   - `--interp-device {auto,gpu,cpu}` (default `auto`: Vulkan GPU `0` for `rife-ncnn-vulkan`, CPU `-1` fallback).
   - `--interp-max-factor {2,4}` (default `2` for ultra-safe speed & disk; `4` for deep slow-mo).
2. **Companion UI (`run.py`, `src/app/index.html`, `src/app/app.js`):**
   - Pass Flowframes availability status in initial page state (alongside `__TOOLS__`), e.g. `"Ready (RIFE-NCNN)"` vs `"Models missing"` vs `"Not found"`.
   - Add a compact dropdown in the Build Options panel: **Slow-Mo Interpolation:** `Off (FFmpeg blend)` / `Flowframes 2x (48 fps)` / `Flowframes Auto (up to 4x)`.
3. **Telemetry (`edit-notes.json`, `director.json`, `cuts.json`):**
   - Log per-build summary: `interp: {"enabled": true, "engine": "rife-ncnn", "model": "rife-v3.1", "shots_interpolated": 4, "total_source_s": 5.2, "peak_temp_mb": 42, "proxy_total_mb": 14.1, "elapsed_s": 11.4, "fallbacks": []}`.
   - Print `48fps` / `96fps` tag on interpolated rows in `build_project.py`'s sequence table.
4. **Docs Update:**
   - Add `docs/flowframes.md`, link it from `docs/README.md`, and update `docs/render.md`, `docs/cli.md`, `docs/ui.md`, `docs/resource-limits.md`, and `docs/data-layout.md`.

---

## 7. Configuration & Graceful Fallback Contract

| Setting / Env | Default | Behavior |
|---|---|---|
| `.env` `flowframes_dir=` | `~/Documents/Flowframes` | Overrides local Flowframes installation directory. |
| `--interp` | `off` (Phase 1–2) → `auto` (Phase 5) | `off`: zero Flowframes calls (exact legacy behavior). `auto`: use Flowframes if binary + model weights + disk headroom are ready, else fall back silently to `minterpolate=blend`. `on`: require Flowframes and surface a clear setup message if models are missing. |
| Temp frame format | `jpg` (`-q:v 2`) | ~10× smaller temp disk than PNG (`~25–40 MB` per shot vs `~250–350 MB`), visually transparent before H.264 CRF 16. Optional `png` flag for lossless testing. |
| Failure fallback | Always non-fatal in `auto` | If RIFE crashes, times out, hits the Job RAM cap, or lacks disk headroom, clean up temp dir immediately and render that shot with FFmpeg `minterpolate=mi_mode=blend`. |

---

## 8. Confirmed Decisions (2026-12-23)

1. **Preflight First (Phase 0):** Test Flowframes briefly on a short clip before full implementation, verifying model weights, runtime, RAM, and VRAM behavior.
2. **Strict GPU & Memory-Leak Cap:** Keep RTX 4070 usage strictly under half of VRAM (`< 5.5 GB` of `12.2 GB`, targeting `~0.5–1.5 GB` via `rife-ncnn-vulkan.exe -g 0 -j 1:1:1` with `-g -1` CPU fallback). Keep FFmpeg software-only (`-hwaccel none`). Spawn a fresh short-lived RIFE process per shot and always clean up in `finally:` so the OS reclaims 100% of VRAM and host RAM after each shot (preventing memory leaks).
3. **2× Default, Then 4× Side-by-Side:** Implement and validate `2x` (`48 fps`) + `jpg -q:v 2` temp frames first; then test `4x` (`96 fps`) on shorter clips and generate a side-by-side comparison (`blend` vs `2x` vs `4x`).
4. **Compact Proxies for DaVinci Resolve:** Persist the small (`~2–5 MB`) trimmed H.264 interpolated proxy MP4s in `work/<edit>/interp/` and reference them in `AnimeEditorPlus.xml` to keep DaVinci Resolve RAM usage low, while deleting all raw frame temp folders immediately.
5. **Phase Progress Tracking:** Maintain [flowframes-progress.md](flowframes-progress.md) throughout implementation so any interrupted session can resume cleanly.
