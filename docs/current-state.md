# AnimeEditor+ — Current State Reference

This document is the authoritative snapshot of how **AnimeEditor+** works today: architecture, subsystem internals, priority order, toggleable feature flags, how to test and verify changes, and known limitations.

For historical design plans and earlier module notes, see [README.md](README.md).

---

## 1. Snapshot & Design Priorities

### V3 Upgrade Status (`feat/shotgraph-flow-v3`)
- **Stage 1 (`ShotGraph V3`):** Indexed **172/172** videos (`5,616` cut-only shots, `29,229` 8 fps frames, `3,175` `impact_bridges`, **`90.4%` active duration recovered** vs `3.35%` old; `ShotLibraryV3.load()` = `59.1 ms` pure stdlib). True `ISNetDIS` (`skytnt/anime-seg`) CUDA FP16 foreground masks + RAFT-Small + Structure Tensor + DINOv2-Small + SigLIP-256 + 64-d int8 PCA. Fixed `fetch_sakugabooru.py` (`<=4`-tag verified Moebooru queries, substring `mob_psycho` filter, `--index-v3` hook).
- **Stage 2 (`Flow V3` + Physics Fixes):** `choreographer.py` + `flow_v3.py` dynamic `[t_in, t_out]` hunter (`identity` + `hflip` only, white-paper genga & empty-bg guards, second kinetic wave, drop-only `impact_portal` cap), full `velocity.py` spline coupling on `dry_flow` cuts, `format=gbrp,tmix` pre-decimation 48 fps shutter blur (zero green YUV frames), `BORDER_REFLECT_101` cubic-bezier bridges, `<0.70s` blend-ghost guard, and `judge.verify_join_strips()` + exemption of clean `"cut"`/`"impact"` from `transition_monotony`.
- **Stage 3 (`FoleyGraph`):** `index_sfx_bank.py` profiled **498 local WAVs** (`466` `weapons.zip` + `32` CC0 `wyzowl/sfx-kit`) into `sfx/_bank/index.json` (`0` traps). `foley_graph.py` + `sfx.py` deliver peak-onset alignment, round-robin rotation, barrage sub-suppression, intra-shot peaks, `450 Hz` pre-drop LPF, FFmpeg `sidechaincompress` + `alimiter=0.92`, and optional `A4` voiceline lane (`fcpxml.py`).
- **Stage 4 (Web Lyrics & 2.5D Matte Typography):** `lyrics.py` (`clean_song_query`, live LRCLIB + `lyrics.ovh`, fuzzy ground-truth alignment onto Whisper), `extract_mattes.py` (pure-PyTorch/ONNX CUDA replacing `rembg`, `--child`/`--limit`, temporal EMA, lyric-clause `hero_score` boost), and `kinetic_text.py` (removed legacy re-wrapping karaoke overlay, every-frame matte read, 2.5D affine camera world-lock, APCA 0.0.98G, `1.42×` anchor hierarchy, beat-decaying halation/CA, capped FFmpeg worker threads/`rc-lookahead=16`).
- **Verification:** `356/356` pure-stdlib tests OK, `15/15` `.venv` GPU/CV tests OK, `77/77` Resolve assets synced (`missing=0`). Showcase benchmarks (`V3_SHOWCASE_CALIMAN.mp4`, `V3_SHOWCASE_OMG.mp4`, `V3_SHOWCASE_MISERY_LYRICS.mp4`) rendered cleanly (`38.8–44.6%` peak system commit, `0.0 ms` beat-sync error).

---

### Current Baseline
- **Phases P0–P4 complete & signed off** (runtime stability, Flow Engine V2.2, sub-clip catalog + embeddings, 3D LUT grading, batched Real-ESRGAN & Flowframes RIFE interpolation, lyrics/SentenceGraph, SFX anti-spam & action synths, and DaVinci Resolve 18.6 Free integration).
- **3-tab Companion Web UI** (**Editor**, **Sub-clips**, **Generated edits**) with sub-clip readiness badges, incremental extraction/embedding, Sakugabooru auto-extract, 3-level **On-Screen Lyrics**, dynamic **Lyric font** picker, and collapsible **Engine & Resolve options** drawer.
- **Sample-edit upgrades shipped**: last-frame A ↔ first-frame B central-figure alignment, composite-mode typography (`difference`, `exclusion`, `overlay`, `soft_light`, `screen`), aesthetic layouts (`center_impact`, `flank_split`, `behind_subject`, `lower_third_editorial`), zero-jitter/zero-flicker word-synced crop reveals, and SFNT-based custom/system font discovery (e.g., `Moonscape Demo.otf`).
- **Verification baseline**: **307 stdlib unit tests** (`OK (skipped=2)`), **77 DaVinci Resolve 18.6 Free assets** synced (`missing=0`), live `.venv` typography & blend-mode smoke checks passing with `left_region_max_diff=0`.

### Priority Hierarchy
When subsystems trade off against each other, the codebase follows this order:

1. **Visual flow & central-figure continuity first, beat sync second**
   - Prefer clean `dry_flow` hard cuts whenever motion direction and central figure align (`fig_score >= 0.72` on passing non-clash joins, or `score >= 72.0` on strong same-class joins).
   - Protect standout camera work with longer **hero breathing shots** (`2.0–3.8 s`) instead of over-cutting every shot to 1 second.
   - Zero genuine clip reuse inside an edit; use direction-matched motion-blur carry bridges (`motion_compositor.py`) only when cuts need help, capping consecutive whips/whooshes at `<= 2`.
2. **Windows 11 stability & strict resource safety**
   - Pure-stdlib core (`python -B -S`) with zero top-level `torch`, `cv2`, `PIL`, or `numpy` imports.
   - Hard Windows Job Object caps (`limits.py`), leak-free `.aepseg` Matroska intermediates instead of ephemeral `.mp4` writes, non-indexed scratch under `%LOCALAPPDATA%\AnimeEditorPlus\work`, single-launch GPU batching for Real-ESRGAN and RIFE, and `auto_reset_runtime_broker=True` (`>= 4096 MB`).
3. **DaVinci Resolve 18.6 Free compatibility**
   - Zero Studio-only Fusion nodes (no Magic Mask, Depth Map, Speed Warp, or ResolveFX Halation).
   - Zero dependency on paid Studio MCP or external scripting APIs.
   - Pre-look (`graded=false`), text-free (`text_burned=false`) DNxHR HQ `.mxf` baked shots + Rec.709 FCPXML 1.10 + schema-2 `resolve_manifest.json` + `AEP_Assemble_Edit.lua`.
4. **Restrained, editorial aesthetics**
   - 9 calibrated 33×33×33 `.cube` 3D LUTs with shadow-floor protection (`>= 0.015`, `0.010` for `ink.cube`).
   - SFX anti-spam, 5-step deterministic pitch variation, and semantic action synths (`sword_clang`, `fist_impact`, `fire_whoosh`, `energy_charge`).
   - Sparing composite-mode typography and zero-jitter word-synced crop reveals.

---

## 2. Architecture & Dual-Python Runtime

```mermaid
flowchart TD
  ui["Browser UI (src/app/)"] --> srv["run.py loopback server"]
  cli["CLI (build_project.py)"] --> dir["director.py"]
  srv --> dir

  subidx["library/subclips_index.json + ViT-B-16 / SigLIP"] --> flow["Flow Engine V2.2 (flow_v2.py)"]
  aud["audio.py + beat_map.json"] --> sent["sentences.py (SentenceGraph)"]
  lyr["lyrics.py / extract_lyrics.py"] --> sent
  sent --> flow
  dir --> flow

  flow --> ren["render.py"]
  ren --> up["upscale.py (batched Real-ESRGAN)"]
  up --> rife["interpolate.py (batched Flowframes RIFE)"]
  rife --> seg[".aepseg lossless shots"]
  seg --> mc["motion_compositor.py (cv2 carry bridges)"]
  mc --> fin["finishing.py + luts.py (3D LUT)"]
  fin --> kt["kinetic_text.py + fonts.py"]
  kt --> sfx["sfx.py (stems + pitch variation + LPF)"]
  sfx --> mp4["Final edit.mp4 (H.264 Rec.709)"]
  ren --> res["Resolve 18.6 Free: .mxf + FCPXML 1.10 + manifest"]
  mp4 --> judge["judge.py (QA + pixel_qa)"]
```

### Dual-Python Boundary
AnimeEditor+ intentionally splits its runtime into two Python environments:

| Runtime | Command | What runs here | Allowed dependencies |
|---|---|---|---|
| **Core / Companion** | `python -B -S` | `run.py`, `build_project.py`, `install_resolve_presets.py`, all `src/editor/*.py` and `src/resolve/*.py` imports | Python standard library + FFmpeg subprocesses only |
| **ML / CV / Imaging Workers** | `.venv\Scripts\python.exe` | `extract_flow_clips.py`, `encode_subclips.py`, `extract_lyrics.py`, `motion_compositor.py`, `kinetic_text.py`, `upscale.py`, `interpolate.py` | `torch`, `open_clip`, `cv2`, `numpy`, `PIL`, `scenedetect`, `faster-whisper` |

Core modules such as [kinetic_text.py](../src/editor/kinetic_text.py), [motion_compositor.py](../src/editor/motion_compositor.py), and [siglip_retrieval.py](../src/editor/siglip_retrieval.py) use a **dual-Python delegation pattern**: importing them under `python -B -S` succeeds cleanly, and heavy calls automatically dispatch to `.venv\Scripts\python.exe -m <module> --config <json>` when in-process packages are absent.

### Resource Caps (`src/editor/limits.py`)
| Profile | Job RAM | Process RAM | CPU Cap | Threads | CUDA Visibility |
|---|---|---|---|---|---|
| Companion / preview / build | `2 GB` | `1.5 GB` | `25%` | `2` | Hidden (`VRAM_BYTES = 0`) |
| CPU CLIP encoding (`encode=True`) | `3 GB` | `2.5 GB` | `25%` | `2` | Hidden |
| Dedicated GPU ML worker (`gpu_worker=True`) | `8 GB` | `6 GB` | `25%` | `2` | Unhidden for CUDA |

- Single-instance mutex: `Local\AnimeEditorPlus.Instance` (`--child` skips claiming it).
- Headroom checks stop FFmpeg/render steps when free RAM `< 1.5 GB` or free commit `< 2 GB` (with one 2-second recheck) or when system commit exceeds `START_MAX_SYSTEM_COMMIT_PCT` (`80%`) / `MAX_SYSTEM_COMMIT_PCT` (`88%`).
- `CommitMonitor` samples system commit in the background and writes telemetry into `edit-notes.json` / `director.json`. Absent `RuntimeBroker.exe` is reported honestly as `None` (not `0.0`).
- All media FFmpeg invocations must go through `media.ffmpeg_run` or `media.ffmpeg_stream_frames`.

---

## 3. Subsystem Deep Dive

### 3.1 Data Layout & Leak-Free Storage
Code: [paths.py](../src/editor/paths.py), [subclips_store.py](../src/editor/subclips_store.py), [edits_store.py](../src/editor/edits_store.py)

- **User project root**: `Documents\animeeditorplus_projects\`
  - `audio/` — songs
  - `footage/` — raw video clips (recursive; includes `flow_clips/`, `rotation/`, `sakugabooru/<series>/`, etc.)
  - `uploads/` — browser-uploaded clips kept outside scratch
  - `library/` — clip metadata plus the global sub-clip catalog:
    - `subclips_index.json` (`SCHEMA = 8`)
    - `subclips_clip_vitb16.fp16.npy` + `subclips_embeddings_meta.json`
    - `subclips_siglip256.fp16.npy` + `subclips_siglip256_ids.json`
  - `edits/` — final `.mp4` deliverables (overridable by `AEP_EDITS_DIR` or `non_indexed_output`)
  - `sfx/` — optional user WAV drop folders (`whoosh/`, `impact/`, `riser/`, `glitch/`, `sword/`, `fist/`, `fire/`, `energy/`, `user/`)
- **Non-indexed local data root**: `%LOCALAPPDATA%\AnimeEditorPlus\`
  - `work/` — build scratch, `beat_map.json`, `resolve_media/`, `resolve_manifest.json` (`AEP_WORK_DIR` overrides)
  - `work/_interp_cache/` — LRU cache of Flowframes RIFE proxies (`500 MB` cap)
  - `work/_upscale_cache/` — LRU cache of Real-ESRGAN upscaled windows (`2 GB` cap)
  - `edits/` — alternate output dir when `non_indexed_output=True`
- **Why `.aepseg` intermediates?** Windows Media Foundation / RuntimeBroker leaks private commit bytes on newly written ephemeral `.mp4` files. All internal shot clips, trimmed bodies, bridges, and intermediate masters use unregistered **`.aepseg` (Matroska)** with lossless H.264 and `concat -c copy`, keeping final deliverables as standard `.mp4`.

### 3.2 Sub-Clip Extraction & Readiness
Code: [subclips.py](../src/editor/subclips.py), [camera_flow.py](../src/editor/camera_flow.py), [extract_flow_clips.py](../extract_flow_clips.py), [subclips_store.py](../src/editor/subclips_store.py)

- **Strict internal cut rejection**: 24 fps full-frame detection combines PySceneDetect (`ContentDetector` + `AdaptiveDetector`) and per-frame MAD/HSV checks so internal hard cuts do not leak inside a single sub-clip.
- **RAFT-small camera pattern classification**: Separates border-ring camera motion (`top/bottom 20%`, `left/right 15%`) from inner subject motion and classifies edge windows into `orbit_L/R`, `pan_h_L/R`, `tilt_v_U/D`, `push_in`, `pull_out`, `roll_cw/ccw`, `projectile`, `tracking_chase`, `static_acting`, and `chaos`.
- **Boundary central-figure descriptors** (`entry_figure` / `exit_figure`): For `is_flow_pool` sub-clips, `extract_subclips_v2()` captures a `96×54` border-contrast + Sobel salience descriptor (`cx`, `cy`, `area`, normalized 4×4 grid) on the actual entry and exit boundary frames.
- **Palette-world clustering**: CIELAB k-means clusters sub-clips into 6 worlds: `neon_night`, `fire_warm`, `cold_blue`, `pastel_day`, `grey_mono`, `psychedelic`.
- **Incremental CLI**:
  ```powershell
  .\.venv\Scripts\python.exe extract_flow_clips.py --files <clip1> <clip2> --append --json --child --out <library>\subclips_index.json
  ```
- **Readiness states** (`subclips_store.parent_status`):
  - `ready` — has unique `is_flow_pool` sub-clips **and** all have ViT-B-16 embeddings (`embedded=True`).
  - `needs_embed` — flow sub-clips extracted, embeddings missing.
  - `no_flow` — scanned/indexed, but 0 dynamic flow sub-clips found.
  - `unindexed` — not present in `subclips_index.json`.

### 3.3 Sub-Clip Embeddings, Shot Roles & SigLIP Retrieval
Code: [encode_subclips.py](../encode_subclips.py), [siglip_retrieval.py](../src/editor/siglip_retrieval.py)

- Embeds **only** flow sub-clips (not full 30s raw files) with **3 guaranteed handles** (`enter`, `apex`, `exit`) stored as float16 `.npy` arrays.
- **Zero-shot ViT-B-16 shot-role tagging** assigns `role` and `role_scores` across: `action_battle`, `aerial_projectile`, `character_running`, `romance_kiss`, `character_acting`, `calm_walk_stand`.
- **SigLIP-256 text-to-clip retrieval** (`ViT-B-16-SigLIP-256`, `webli`) runs tiny text query encoding on CPU against memory-mapped `subclips_siglip256.fp16.npy` (validating row count against `subclips_siglip256_ids.json`) to match lyric clauses to relevant sub-clips.

### 3.4 Flow Engine V2.2 & Central-Figure Alignment
Code: [flow_v2.py](../src/editor/flow_v2.py)

- **Minimal hard vetoes** (kept small to avoid overfitting):
  - Blocked non-action roles (`romance_kiss`, `character_acting`, `calm_walk_stand`).
  - `uncertain` pattern class or confidence `< 0.45` (`MIN_CONFIDENCE`).
  - `moving <-> static_acting` (and `static_acting -> static_acting`).
  - Opposite camera axes (`push_in <-> pull_out`, `pan_h_L <-> pan_h_R`, `tilt_v_U <-> tilt_v_D`, `orbit_L <-> orbit_R`, `roll_cw <-> roll_ccw`) and orthogonal translation clashes.
  - CIELAB `chroma_tier` jump `>= 2`.
  - Extreme foreground opposition on pure pan/orbit (disabled on radial/roll/approach fields).
  - `aerial_projectile -> character_running`, or fast A into slow/locked `character_running` B.
- **9-feature L2 logistic regression scorer** (`FLOW_V22_WEIGHTS`, `FLOW_V22_BIAS = 1.7938`, `FLOW_V22_THRESHOLD = 0.625`):
  - Active weights: `fg_angle_cos` (`1.2084`), `speed_log_err` (`1.7372`), `luma_diff_norm` (`2.4193`), `role_mismatch` (`-2.5035`); remaining features (`compat_mult`, `same_class`, `bg_angle_cos`, `hue_sim`, `same_world`) regularized to `0.0` in the fitted model.
  - Score thresholds: `MIN_FLOW_SCORE = 62.5`, `DRY_FLOW_SCORE = 72.0`, `BRIDGE_MIN_SCORE = 40.0`, `MAX_LUMA_JUMP = 40.0`, `SPEED_RATIO ∈ [0.60, 1.70]`.
- **Last-frame A ↔ first-frame B central-figure alignment** (`central_figure_alignment_score`):
  - Uses `exit_figure` / `entry_figure` when available (`0.50 * pos_score + 0.20 * scale_ratio + 0.30 * max(0, grid_sim)`).
  - Seamlessly falls back to `exit_window["roi_xy"]` / `exit_vec["fg_cx"/"fg_cy"]` and `anchor_ratio` for older catalogs (`0.72 * pos_score + 0.28 * scale_ratio`).
  - Returns `{source, center_dist, scale_ratio, grid_sim, figure_score, aligned}` where `aligned = figure_score >= 0.58`.
  - Beam search applies `fig_bonus = (figure_score - 0.50) * 26.0`, and `classify_join_type()` promotes passing non-clash joins with `figure_score >= 0.72` to clean `dry_flow` hard cuts.
- **3-tier join typing**:
  - `dry_flow` — clean hard cut (no bridge/whoosh).
  - `bridged` — direction-matched `motion_compositor.py` sub-step motion-blur carry (`cv2.warpAffine`, `DEFAULT_SUBSTEPS = 7`, `DEFAULT_SHUTTER = 0.85`, with FFmpeg fallback transitions). Consecutive whip/slide/swoosh cuts are capped at `<= 2`.
  - `impact_stop` — `optical_flash` (drops) or `cam_shake_hit` (strong beat + chaos).
- **Hero breathing shots**: `hero_breathing_shots=True` allows standout high-energy sequences to live for `2.0–3.8 s` so impressive camera movement can play out.

### 3.5 Audio, Unified Beat Map, Lyrics & SentenceGraph
Code: [audio.py](../src/editor/audio.py), [lyrics.py](../src/editor/lyrics.py), [extract_lyrics.py](../extract_lyrics.py), [sentences.py](../src/editor/sentences.py)

- `audio.analyze()` extracts beats, kicks, snares, downbeats, drops, risers, sub-beats, and BPM from 12 kHz mono PCM.
- `align_beat_phase_and_tempo()` aligns beat phase/tempo against kicks and snares and writes shared `beat_map.json` so planning and QA use the exact same grid.
- Lyric resolution order: explicit `--lyrics` file (`.json`/`.lrc`/`.srt`) → existing sidecar in work/song dir → LRCLIB → local `faster-whisper` via `extract_lyrics.py`.
- `SentenceGraph` splits lines on punctuation or `>= 0.42 s` pauses (max 7 words/clause), detects broad song sections (`intro`/`verse`/`chorus`/`drop`), labels clauses (`lyric_hold`, `lyric_flow`, `hero_showcase`, `instrumental_flow`), picks the punchline `anchor_word` (prefers final non-stopword content token), and suppresses on-screen overlays during instrumental gaps (`>= 1.8 s`).

### 3.6 Kinetic Typography, Composite Modes, Crop Reveals & Dynamic Fonts
Code: [kinetic_text.py](../src/editor/kinetic_text.py), [fonts.py](../src/editor/fonts.py)

- **3 UI lyric modes** (`#lyricsMode`):
  - `off` — disabled (`on_screen_lyrics=False`).
  - `occasionally` — renders only high-impact hooks near drops/climax, clauses with `>= 1.2 s` breathing room, or melodic holds (`lyric_hold` / `>= 1.85 s` with anchor); spaced `>= 3.0 s`, capped at `<= 4` (or `<= 40%` when `>= 6` clauses exist).
  - `every_line` — maps to `lyric_density="scene_blended"` + `lyric_style="dracula"` (all non-drop vocal clauses, blended into the scene).
- **4 aesthetic layouts** (`_choose_layout_and_blend`): `center_impact`, `flank_split`, `behind_subject`, `lower_third_editorial`.
- **5 composite blend modes** (`VALID_COMPOSITE_MODES`): `auto`, `difference`, `exclusion`, `overlay`, `soft_light`, `screen`. Under `auto`, short punch hooks, `flank_split`, and `<= 2`-word clauses use `difference`; longer lines use `soft_light`.
- **Zero-jitter, zero-flicker word-synced crop reveal**:
  - Pre-renders the **full clause** once in its locked layout (so earlier words never re-center or jump as later words arrive).
  - Evaluates the contrast-guard fallback (`< 0.16` for `difference`/`exclusion`, `< 0.14` for `soft_light`) over the **full uncropped clause** before applying the reveal mask, eliminating mid-clause color/blend flicker (`left_region_max_diff=0`).
  - Masks the pre-rendered layer strictly to revealed words with vertical arc padding (`24 px` when `|arc_deg| >= 0.25`, else `4 px`), compositing within the tight nonzero ROI to keep RAM low.
  - Pure-stdlib `compute_word_crop_slices(clause, fps=24)` exports monotonic `crop_right_pct` slice timing for `resolve_manifest.json`.
- **Dynamic font picker** (`fonts.py`):
  - Pure-stdlib SFNT `name` table reader (`_read_ttf_family`) supporting both `.ttf` and `.otf`.
  - Scans `%LOCALAPPDATA%\Microsoft\Windows\Fonts` first (`source="user"`, e.g., `Moonscape Demo.otf`, `CormorantSC`, `DAGGERSQUARE`, `Rosehot`, `EDITION`), then curated `C:\Windows\Fonts` (`source="system"`, e.g., `SoukouMincho.ttf`, `georgia.ttf`, `Montserrat.ttf`, `bahnschrift.ttf`, `impact.ttf`).
  - `pick_font_for_vibe(font_choice="auto", look="auto", style="flow")` matches explicit choices or auto-picks based on look/style vibe preferences.

### 3.7 Render, Upscale, Flowframes RIFE, Color & SFX
Code: [render.py](../src/editor/render.py), [upscale.py](../src/editor/upscale.py), [interpolate.py](../src/editor/interpolate.py), [luts.py](../src/editor/luts.py), [finishing.py](../src/editor/finishing.py), [sfx.py](../src/editor/sfx.py)

- **Batched GPU preprocessing**:
  - SD (`< 720p`) shots are batched into **one** `realesrgan-ncnn-vulkan.exe` (`realesr-animevideov3`) launch before RIFE (`2×` default, `3×` for `<= 360p`, `5.0 s` max window, `2 GB` LRU cache).
  - Eligible slow-mo shots (`min_speed < 0.90`) are batched into **one** `rife-ncnn-vulkan.exe` launch (`MODEL_PREFERENCE`: `rife-v4.6` → `rife-anime` → `rife-v3.1` → `rife-v3.0` → `rife-v2.4`; `MAX_SOURCE_SECONDS = {2: 3.5, 4: 1.5}`, `MAX_OUTPUT_FRAMES = 220`, TTA on `apex_slowmo`, `500 MB` LRU cache). Falls back cleanly to FFmpeg blend in `auto` mode.
- **Linear O(N) stitch & final encode**:
  - Per-shot lossless `.aepseg` renders with rolling `±2` neighbor median luma smoothing (`finishing.py`) and BT.601→BT.709 matrix fix for untagged SD clips.
  - Batched `motion_compositor.py` bridges or FFmpeg optical micro-bridges are spliced without re-encoding untouched hard-cut bodies.
  - Single final encode: `libx264 -preset slow -crf 16 -tune animation -pix_fmt yuv420p -r 24`, tagged BT.709 TV range.
- **3D LUT color grading** (`luts.py`):
  - 9 generated 33×33×33 Adobe `.cube` LUTs in `resolve_presets/luts/`: `cyberpunk_neon`, `cinema_halation`, `dark_trance`, `dream_romance`, `ember`, `heat`, `night`, `bloom`, `ink`.
  - Protected shadow toe floor: `>= 0.015` (`0.010` for stylized noir `ink.cube`).
- **SFX anti-spam, pitch variation & action synths** (`sfx.py`):
  - Modes: `auto`, `subtle`, `bold`, `off`.
  - Anti-spam: limits consecutive whooshes/whips (`<= 2`) and total auto whoosh ratio.
  - Deterministic 5-step pitch cycle: `(1.0, 1.055, 0.945, 1.08, 0.925)`.
  - 4 procedural action synths: `sword_clang`, `fist_impact`, `fire_whoosh`, `energy_charge`, plus whooshes, impacts, risers, and glitches.
  - Optional WAV drop folders under `sfx/{whoosh,impact,riser,glitch,sword,fist,fire,energy,user}/` (filename matching inside `sfx/user/`).
  - Writes separate `sfx_transitions.wav` and `sfx_impacts.wav` stems for Resolve plus pre-drop LPF mixdown.

### 3.8 DaVinci Resolve 18.6 Free Integration
Code: [fcpxml.py](../src/resolve/fcpxml.py), [resolve_bridge.py](../src/resolve/resolve_bridge.py), [xml.py](../src/resolve/xml.py), [otio.py](../src/resolve/otio.py), [presets.py](../src/resolve/presets.py), [install_resolve_presets.py](../install_resolve_presets.py), [AEP_Assemble_Edit.lua](../resolve_presets/Scripts/Utility/AEP_Assemble_Edit.lua)

- **Baked pre-look, text-free shots**: `render()` writes `resolve_media/shot_XXX.mxf` (`dnxhr_hq`, `yuv422p`, BT.709, `graded=false`, `text_burned=false`) with automatic fallback to `libx264` CRF 16 Rec.709 `.mp4` on non-standard dimensions.
- **Timeline exports**:
  - Primary: `AnimeEditorPlus.fcpxml` (FCPXML 1.10, `colorSpace="1-1-1 (Rec. 709)"`, A1 music lane `-1`, A2 transitions `-2`, A3 impacts `-3`, markers for drops/risers/phrases/`lyric_title` with `font=`, `comp=`, `layout=`).
  - Secondary / legacy: `AnimeEditorPlus.xml` (FCP7 XML) and `AnimeEditorPlus.otio` (OpenTimelineIO JSON).
- **Schema-2 `resolve_manifest.json`** carries timeline paths, `color_space`, `lut`, `baked_shots`, `titles` (including `font`, `composite_mode`, and `crop_slices`), `sfx` stems, `markers`, `cuts`, and `v3` staging metadata.
- **77 installed assets** (synced via `python -B -S install_resolve_presets.py`, verified with `--check`):
  - `40` Fusion Transitions
  - `25` Fusion Effects
  - `2` Fusion Titles (including `AEP Dracula Blended Text.setting` and `AEP Behind Subject Text.setting`)
  - `1` Lua utility script (`AEP_Assemble_Edit.lua`)
  - `9` 33×33×33 `.cube` LUTs
- **`AEP_Assemble_Edit.lua`** runs inside Resolve 18.6 Free (**Workspace → Scripts → Utility**): sets Rec.709 / Gamma 2.4, imports FCPXML (fallback XML → OTIO), adds markers, applies the shared `.cube` LUT on V1 node 1, imports per-clip Fusion macros, and inserts `Text+` lyric titles using `SetCurrentTimecode`, `SetInput("Font", ...)`, and safe `SetProperty("CompositeMode", ...)` (`difference=3`, `screen=5`, `overlay=6`, `softlight=8`, `exclusion=15`, etc.).

### 3.9 Companion Web UI & Feature Flags
Code: [run.py](../run.py), [index.html](../src/app/index.html), [app.js](../src/app/app.js), [style.css](../src/app/style.css), [features.py](../src/editor/features.py)

The studio UI has 3 header tabs:
- **Editor** — waveform + playhead + cut marks, clip library with sub-clip readiness badges, **Sakuga** download dialog (with `#sakugaExtractSubclips`, default ON), `#autoExtractImport` toggle (default OFF), **On-Screen Lyrics** (`#lyricsMode`), **Lyric font** (`#lyricFont`), and collapsible **Engine & Resolve options** drawer (`#advancedToggles`).
- **Sub-clips** — browsable catalog of extracted 1–3.5s flow cuts with pool/pattern/palette-world filters, ViT-B-16/SigLIP readiness tags, and trimmed looping playback via `/subclip-media/<id>`.
- **Generated edits** — gallery of finished renders with metadata pills, XML folder shortcut, shared Flowframes cache cleaner, and granular delete (video / work dir / interp proxies without touching raw clips).

#### Canonical Feature Flags (`src/editor/features.py`)
| Flag | Default | CLI Flag (`build_project.py`) | UI Control | Purpose |
|---|---|---|---|---|
| `flow_engine_v2` | `True` | `--[no-]flow-v2` | `#featFlowV2` | Flow Engine V2.2 sub-clip beam search + figure alignment |
| `motion_compositor` | `True` | `--[no-]motion-compositor` | `#featMotionComp` | `cv2.warpAffine` sub-step motion-blur carry bridges |
| `bridged_transitions` | `True` | `--[no-]bridged-transitions` | `#featMotionComp` | Direction-matched bridges & panned whooshes |
| `lut_3d` | `True` | `--[no-]lut-3d` | `#featLut3d` | Single-stage 33×33×33 `.cube` 3D LUT grading |
| `upscale_sd` | `True` | `--no-upscale` | `#featUpscaleSd` | Lazy batched Real-ESRGAN `<720p` → 1080p upscaling |
| `on_screen_lyrics` | `False` | `--[no-]on-screen-lyrics` | `#lyricsMode` | Pillow kinetic/composite-mode lyric overlay pass |
| `non_indexed_output` | `False` | `--[no-]non-indexed-output` | `#featNonIndexed` | Route final `.mp4` to `%LOCALAPPDATA%\AnimeEditorPlus\edits` |
| `auto_reset_runtime_broker` | `True` | `--[no-]auto-reset-broker` | `#featAutoResetBroker` | Auto-reset `RuntimeBroker.exe` `>= 4096 MB` pre/post render |
| `hero_breathing_shots` | `True` | `--[no-]hero-breathing` | `#featHeroBreathing` | Weave 2–3 longer showcase slots (`2.0–3.8 s`) |
| `lyric_beat_mapping` | `True` | `--[no-]lyric-beat-mapping` | `#featLyricBeatMap` | Align cuts to lyric sentence/clause boundaries |
| `sfx_variety` | `True` | `--[no-]sfx-variety` | `#featSfxVariety` | SFX anti-spam, 5-step pitch cycle, semantic action synths |
| `resolve_baked_export` | `True` | `--[no-]resolve-baked` | `#featResolveBaked` | Export pre-look text-free DNxHR `.mxf` + FCPXML 1.10 |

---

## 4. How to Test & Verify

All commands below use **Windows PowerShell 5.1** syntax (use `;` instead of `&&`).

### Automated Suites
```powershell
# Full pure-stdlib Python test suite (307 tests; 2 optional skips)
python -B -S -m unittest discover -s tests -q

# Targeted suites
python -B -S -m unittest tests/test_regression_harness.py -v
python -B -S -m unittest tests/test_companion.py -v
python -B -S -m unittest tests/test_phase5.py -v
python -B -S -m unittest tests/test_flow_v2.py -v
python -B -S -m unittest tests/test_limits.py -v

# Standalone GPU / RAFT test (must run outside the 2 GB CPU Job Object suite)
.\.venv\Scripts\python.exe -m unittest tests/test_camera_flow.py -v

# Browser UI JS tests (Node 18+)
node tests/interface.test.js

# Verify all 77 DaVinci Resolve 18.6 Free assets are installed
python -B -S install_resolve_presets.py --check
```

### Indexing & Embedding Sub-Clips
```powershell
# Full recursive scan of footage/ (writes library/subclips_index.json)
.\.venv\Scripts\python.exe extract_flow_clips.py

# Incremental append for specific files
.\.venv\Scripts\python.exe extract_flow_clips.py --files "C:\path\to\clip.mp4" --append

# Encode ViT-B-16 + SigLIP-256 embeddings and shot roles for flow sub-clips
.\.venv\Scripts\python.exe encode_subclips.py --batch-size 8
```

### End-to-End CLI Build
```powershell
python -B -S build_project.py "Song.m4a" flow_pool --seconds 20 --name SMOKE_TEST `
  --auto-lyrics --on-screen-lyrics --lyric-density occasionally `
  --lyric-font "Moonscape Demo" --lyric-composite auto
```

### Post-Build QA Checklist
1. Inspect `work/<name>/edit-notes.json`:
   - `judge.ok` and `judge.pixel_qa.ok`
   - `commit_telemetry.peak_system_commit_pct` and `runtime_broker_resets`
   - `interp.gpu_process_launches` (confirm batched launches, not 1 per shot)
2. Visually inspect rendered video frames/MP4 for:
   - Flow continuity across joins (central figure & camera momentum)
   - Color grading (no crushed shadows / overly dark frames)
   - Lyric legibility, zero mid-clause flicker, and zero re-centering jump
3. In DaVinci Resolve 18.6 Free: create a 24 fps project, run **Workspace → Scripts → Utility → AEP_Assemble_Edit**, pick `resolve_manifest.json`, and verify Rec.709 color space, V1 cuts, A1–A3 audio sync, LUT on node 1, and `Text+` fonts/modes.

---

## 5. Known Limitations, Pitfalls & Next Steps

### Known Limitations
- **Windows 11 Build 26300 `RuntimeBroker.exe` commit leak**:
  - Root cause: Explorer/Media Foundation thumbnailing on newly written `.mp4` files inside `Documents\` plus repeated Vulkan/GPU subprocess spawns.
  - Mitigations: `.aepseg` intermediates, non-indexed `LOCALAPPDATA` scratch, single-launch GPU batching, and `auto_reset_runtime_broker=True` (`>= 4096 MB`).
  - Remaining caveat: final `.mp4` deliverables still go to `Documents\...\edits` unless `non_indexed_output` is enabled. Manual reset escape hatch: `.\fix_runtimebroker.ps1 -ResetBrokerOnly`.
- **2 GB Job Object vs CUDA virtual memory**:
  - Running `tests/test_camera_flow.py` in-process after `tests/test_p2_compositor_luts.py` triggers `torch.OutOfMemoryError` because the 2 GB CPU Job Object restricts CUDA virtual address mappings even when physical VRAM is free. Always run GPU tests standalone and arm `.venv` GPU scripts with `limits.arm(gpu_worker=True)`.
- **DaVinci Resolve 18.6 Free API boundaries**:
  - No programmatic Edit-page Adjustment Clip insertion on V3 (staged via track + marker + preset names).
  - No live keyframing of per-word `Text+` crop rectangles via Free scripting API (the MP4 renders exact zero-jitter crop reveals; `resolve_manifest.json` exports `crop_slices` timing metadata for manual refinement or future Studio automation).
  - Paid Studio MCP/API is **not** required for current workflows, but would mainly unlock live frame-accurate clip trimming, keyframing Fusion properties, and programmatic V3 Adjustment Clips.
- **Flow quality depends on pool size & re-indexing**:
  - Multi-clip pose/motif cohesion and exact figure matching are constrained by pool diversity (currently ~127 `flow_pool` / 117 unique sub-clips).
  - Existing `library/subclips_index.json` entries seamlessly use `roi_xy` fallback today; re-running `extract_flow_clips.py` populates exact last/first-frame pixel `exit_figure` / `entry_figure` descriptors.
- **External API & environment pitfalls**:
  - `src.editor.media` exposes `media.ffmpeg()` only — there is **no** `media.ffprobe()` helper (derive `ffprobe.exe` next to `ffmpeg.exe` or parse `ffmpeg -hide_banner -i`).
  - Free-tier Gemini API quotas can throttle cloud vision/director calls.
  - Restart `run.py` after backend changes so new routes (like `GET /fonts`) and updated UI HTML/JS are served.
  - Windows PowerShell 5.1 does not support `&&` or `||`; chain commands with `;`.

### Recommended Next Steps
1. Expand and re-index the `footage/` sub-clip pool so `exit_figure` / `entry_figure` pixel descriptors are populated across all clips and multi-clip motif/pose cohesion improves naturally.
2. Add curated user WAV packs into `Documents\animeeditorplus_projects\sfx\user\` for richer weapon/impact/fire layering.
3. Evaluate DaVinci Resolve Studio MCP only if live Resolve-side keyframing of `Text+` crop slices or automated V3 Adjustment Clip placement becomes a priority.
