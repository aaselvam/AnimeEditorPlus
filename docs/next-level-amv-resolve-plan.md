# AnimeEditor+ Next-Level Flow AMV & DaVinci Resolve 18.6 Master Plan

## Goal Description

Elevate AnimeEditor+ on the `better-flow` branch from a beat-synced clip assembler with under-utilized effects into a **pro-grade AMV & Flow Editor** that genuinely rivals the hand-crafted edits in `inspiration/` (`Under Pressure`, `Trance`, `Family Ties`, `Don Toliver - 4X4`, `Chicago`, `RICK OWENS - Maki`, `Leather Jacket`, `Dracula`, `Love Me`)—both in the **rendered MP4** and by pushing **DaVinci Resolve Free 18.6** (Fusion, Fairlight, Color/Adjustment Clips, `.drfx`, `.otio`, and internal Lua automation) to its absolute fullest.

---

## 1. Forensic Gap Analysis: Why `edit_3` Still Pales Compared to `inspiration/`

Watching `edit_3.mp4` and `edit_2.mp4` directly alongside `Under Pressure`, `Trance`, `Dracula`, `Chicago`, `Fashion`, `Leather Jacket`, `Family Ties`, and `RICK OWENS`, and inspecting `edit_3`'s exact build telemetry (`work/20261223-175801-8bb589/edit-23f17aef/cuts.json` and `judge.json`), exposed **two distinct layers of gaps**:

### 1.1 Silent Pipeline Saboteurs Found in `edit_3` (Code Already Exists, But Is Being Short-Circuited)

| # | Observed Symptom in `edit_3` | Measured Evidence (`cuts.json` / Visual Audit) | Exact Code Root Cause |
|---|---|---|---|
| **1** | **84% plain hard cuts; zero whips, zero camera shakes, zero RGB splits, zero double exposures** | Out of **81 cuts**: `match`: **68**, `whip_*`: **0**, `cam_shake_*`: **0**, `rgb_split`/`glitch_tear`: **0**, `double_exposure`/`split_sync`/`fg_carry_wipe`: **0**, `effect: "none"`: **73/81**, `transition_variety: 0.087`. **78/81 cuts** scored `match_cut_score >= 0.72` (47 scored `0.90–1.00`, `match_cut_ratio: 1.0`). | [`_infer_local_motifs`](../src/editor/watch.py#L201-L226) tags virtually every close-up as `portrait_face` (49 cuts!) and every `mag>=18 & contrast>=40` shot as `blade_arc` (27 cuts!). [`plan_join_transition`](../src/editor/flow.py#L1480-L1493) treats `has_shared_motif` as `match_verified=True` and returns `"match"` *before* whips, zooms, spins, portals, or camera shakes are ever evaluated. Then [`dress`](../src/editor/director.py#L2330-L2410) only runs its `match` streak-breaker inside the `else:` (`not has_planned`) branch! |
| **2** | **Heavy clip recycling across 60 seconds** | 81 cuts from only 32 unique clips: Vivy indoor room fight repeats **4×** (`0:14`, `0:24.6`, `0:32.6`, `0:48.6`); bush fire, straw hat, Re:Zero cape, Geto wave, grass slide, falling embers, and foot kick each repeat **3–4×**. Zero inspiration edits recycle fights like this. | In [`search`](../src/editor/flow.py#L3148-L3166), clip-reuse penalty is only `10–14 * clip_count`, which is completely drowned out by `-28` semantic rewards and `-26` inflated motif/flow bonuses. |
| **3** | **Tonal, lighting & aspect-ratio whiplash** | Bright green daytime meadow (`0:11.3`) → dark indoor counter with two guys sitting (`0:12.0`) → crimson blood (`0:13.3`) → muddy dark floor (`0:14.6`) → green grass (`0:15.3`). Baked-in black letterbox bars pop in/out randomly (`0:05.3`, `0:16.0`, `0:37.3`, `0:46.6`) because `framing: "full"` was chosen and source bars weren't auto-cropped. | No **color-palette / lighting act clustering** in `flow.py`; `looks.base()` scales/crops 16:9 blindly without `cropdetect` bar stripping; `framing="dynamic"` is rarely selected for kinetic edits despite `Under Pressure` (`0.99`) and `Trance` (`0.81`) relying on cinema bars. |
| **4** | **Rhythm & judge blind spots** | `judge.json` reported `rhythm_apex: 7` (out of 25!) and **`98` defects** (off-beat cuts up to `252 ms` off!), yet returned `ok: true, repair: false`. 45/81 shots stayed at flat `1.0x` (`normal`). | `judge.py` marks `ok=True` when structural `inspect_plan` issues are empty even when `rhythm_apex` collapses or `transition_variety < 0.15`; Flowframes (`interp`) only triggered on 12/81 shots. |
| **5** | **Corrupt/filler frames slipping in** | `edit_3` shows a purple/VHS horizontal glitch frame at `0:47.3` and calm seated characters at a bar (`0:12.0`) mid-metalcore chorus. | No scan-time artifact/VHS-band detector or stricter filler-frame gating during high-energy chorus phrases. |

### 1.2 Missing Pro AMV & DaVinci Resolve Techniques (What `inspiration/` Does That Our Pipeline Cannot Do Yet)

Cross-referencing our visual audit of `inspiration/` with online research into **professional DaVinci Resolve AMV workflows**:

1. **Audio Sound Design & Fairlight Mixing (Currently Zero SFX / Zero Audio Dynamics):**
   - Today *"the song is the only timeline audio."* Every pro flow edit (`Under Pressure`, `Trance`, `Dracula`, `4X4`) sells physical weight with **stereo-panned whooshes** on whips/spins, **sub-bass impacts/hits** on drops and match cuts, **tension risers / reverse-reverb swells** before drops, and **Low-Pass Filter (LPF) muffled build-ups** (`16 kHz → 550 Hz`, snapping wide open on frame 0 of the drop!).
2. **True Multi-Shot Flow Chains (Not Just Greedy A→B Pairs):**
   - `Under Pressure` chains 3 anime by **glowing red chains** (`0:04.5–0:06.0`), then transitions through a **Crimson Act** (`0:14.6–0:19.3`) into a graphic logo outro. `Trance` chains **exact centered T-pose match** (`0:15.3→0:16.0`), **3-shot fire explosion color chain** (`0:07.3–0:08.6`), **tension-tightening cinema bars over close-up eyes/grins** (`0:19.3–0:23.3`), and a **3-shot airborne fall → crouch landing** gravity arc (`0:28.6–0:30.6`).
   - We need **color-act arcs**, **cause-and-effect / gravity / combat-exchange chains**, and **library-wide visual match-cut mining** (spatial-crop CLIP + real silhouette IoU) *before* sequencing.
3. **True Optical Motion Blur, Displacement Warps, Fisheye Punches & Impact Frames:**
   - Currently whips/zooms use flat `gblur` (producing muddy smears like `edit_3 0:28.0`) instead of **true directional / radial zoom streak blur** and **optical-flow vector motion blur** (RSMB-style, natively possible in Resolve Free via Fusion `OpticalFlow` → `VectorMotionBlur`!).
   - Missing signature pro AMV optics: **Displacement / Turbulence wave warps** (`Under Pressure 0:07.3`, Fusion `FastNoise → Displace`), **Fisheye / Lens Distortion beat punches** (`LensDistortion` / `DVE`), **1–2 frame Manga/B&W Impact Frames** (`Dracula 0:30.6`), **intentional 2–5 frame pitch-black breath cutouts before drops** (`Trance 0:05.3`, `Dracula 0:26.0`), and **clean title/outro framing** (`Under Pressure 0:01.3, 0:19.3`).
4. **Cross-Cut Adjustment-Clip Rig & Real DaVinci Resolve Free 18.6 Automation:**
   - Today `src/resolve/xml.py` downgrades all custom transitions to Cross Dissolve / Edge Wipe, puts Adjustment Clip looks only as **text markers/comments** (not real V3 Adjustment Clips), and forces the user to manually drag 30+ Fusion presets in Resolve.
   - **Verified DaVinci Resolve Free 18.6 capabilities** (no \$295 Studio license required!):
     - Full **Fusion page** (`OpticalFlow` + `VectorMotionBlur`, `Camera3D` + `ImagePlane3D` + `Merge3D` + `Renderer3D`, `Displace` + `FastNoise`, `LensDistortion`, `DirectionalBlur` Zoom mode, multi-pass red-fringe `SoftGlow` Halation, `Text+`, `AnimCurves`/`Spline`). *(Studio-only tools like Magic Mask, Depth Map, Speed Warp, and ResolveFX Halation are cleanly bypassed via Flowframes RIFE, Fusion custom Halation, and optional offline local segmentation!)*
     - **`.drfx` one-click template bundles** (fully supported in Free 18.6!).
     - **Internal Lua scripts in `Workspace → Scripts → Utility`** (works inside Resolve Free 18.6, unlike external RPC scripting which is Studio-only!) to auto-assemble V3 Adjustment Clips, apply Fusion `.setting` macros, and wire A2/A3 Fairlight SFX tracks directly from `cuts.json`!
     - **OpenTimelineIO (`.otio`)** native import/export (fully supported in Resolve Free 18.6!).
5. **Foreground Cutouts, 2.5D Parallax & Behind-Subject Kinetic Typography:**
   - Seen in `inspiration/text/Dracula` and `Love Me`: sandwiching animated lyrics/titles *behind* an anime character (`BG → Text+ → FG Cutout`) and carrying an isolated character cleanly across a cut. While Resolve Free lacks Studio's Magic Mask / Depth Map, an optional offline script (parallel to `encode_embeddings.py`, keeping the companion 100% pure stdlib!) can extract clean alpha mattes on just the 2–5 chosen hero shots in seconds.

---

## 2. Target End-to-End Architecture

```mermaid
flowchart TD
  song["Song Audio (WAV/MP3)"] --> audio["Audio Micro-Rhythm + Phrase/Drop/Riser/Breath Map"]
  clips["Footage Pool"] --> scan["Phase 1-2: Clean Scan (CropDetect + Artifact Reject + Palette/OKLab + Real Motifs)"]
  clips --> embed["Phase 2: Dense Multi-Crop CLIP + Global Visual Link Miner"]

  audio --> planner["Phase 1-2: Multi-Shot Link & Color-Act Beam Planner<br/>(Hard Freshness + Cause-Effect Chains + Verified Match Cuts)"]
  scan --> planner
  embed --> planner

  planner --> choreo["Phase 1 & 3: Transition, Impact-Frame & Camera Rig Choreographer<br/>(Radial/Dir Blur + Displace Warp + Fisheye Punch + Breath Blackouts + Dynamic Bars)"]
  choreo --> sfx["Phase 4: Audio SFX & Fairlight Engine<br/>(Stereo Whooshes + Sub Impacts + Risers + Pre-Drop LPF Muffle)"]
  choreo --> cutout["Phase 6 (Opt): Offline Hero Cutout & Lyric Sandwich<br/>(BG -> Kinetic Text -> FG Matte + 2.5D Parallax)"]

  choreo --> mp4["Linear O(N) FFmpeg Renderer -> edit_N.mp4<br/>(Per-Act Color Match + Halation + Grain + Mixed Master Audio)"]
  sfx --> mp4
  cutout --> mp4

  choreo --> resolve["Phase 5: DaVinci Resolve Free 18.6 Suite<br/>(.xml + .otio + .drfx + Internal Lua Auto-Assembler -> V1/V2/V3/V4 + A1/A2/A3)"]
  sfx --> resolve
  cutout --> resolve
```

---

## 3. Non-Negotiable Architecture Guardrails

1. **Pure Stdlib Companion (`python -B -S`):** The companion app (`run.py`, `src/editor/`, `src/resolve/`) stays **100% Python standard library + FFmpeg**. Any ML model (CLIP in `encode_embeddings.py`, optional Phase 6 anime foreground segmentation / Whisper lyrics) runs strictly as a separate offline pre-pass script.
2. **Strict Resource Caps Untouched:** All `limits.py` resource caps (2 GB job RAM, 1.5 GB process RAM, 25% CPU, 2 threads, one FFmpeg child at a time, Flowframes bounded VRAM) remain intact.
3. **DaVinci Resolve Free 18.6 Parity:** Every visual/audio effect rendered in `edit_N.mp4` has a **DaVinci Resolve Free 18.6** counterpart (never requiring Resolve Studio watermarks or Studio-only APIs).
4. **Schema & Cache Migrations:**
   - Phase 1 bumps `story.json` local motif calibration (auto-refreshing over-tagged local stories so `portrait_face`/`blade_arc` stop flooding `match_cut_score`) and stores optional `crop_rect` (detected baked-in letterbox bounds) in `motion.json` (schema 11 compatible field or schema 12 with read fallback).
   - Phase 2 adds dominant-palette OKLab/HSV stats + optional spatial-quadrant CLIP vectors (`embed.json` schema 3 compatible / schema 4 with read fallback).

---

## 4. Open Questions / Design Choices

1. **Phase Scope & Priority:** Should we execute **Phases 1 → 4 first** (immediate massive jump in rendered MP4 flow, link chains, optical VFX, and SFX/LPF audio) and then **Phases 5 → 6** (Resolve Free Lua auto-assembler + `.drfx`/`.otio` + behind-subject typography/cutouts), or prioritize **Phase 5 (Resolve Free Lua + Fusion 3D/RSMB macros)** earlier?
2. **SFX Audio Layer (Phase 4):** Should we build **procedural stdlib WAV synthesis** (zero external downloads—clean filtered-noise whooshes, pitched sub-drops, risers, LPF muffle) with automatic support for dropping your own `.wav` SFX pack into `Documents/animeeditorplus_projects/sfx/`? *(Recommended: Yes, hybrid — built-in procedural SFX by default + custom `sfx/` folder override.)*
3. **Kinetic Typography & Behind-Subject Cutouts (Phase 6):** Do you want Phase 6 to include **optional offline local AI matting + Whisper lyric sync** (like `Dracula` / `Love Me` in `inspiration/text/`, requiring local PyTorch/ONNX like `encode_embeddings.py`), or keep text strictly to **clean intro/outro titles + manual Resolve `Text+` templates** for now?
4. **DaVinci Resolve Version:** Are you still targeting **DaVinci Resolve Free 18.6** (so we avoid Studio-only Magic Mask / Depth Map / Speed Warp / external RPC scripting and use Free-compatible internal Lua scripts + `.drfx` + Fusion `OpticalFlow`/`VectorMotionBlur`), or have you upgraded to Resolve 19/20 or Studio?

---

## 5. Phased Implementation Plan

### Phase 1 — Stop the Bleeding: Real Match-Cut Calibration, Clip Freshness, Bar Stripping & Judge Enforcement
*Goal: Immediately eliminate the 5 silent saboteurs discovered in `edit_3` so the existing physics transitions, V2 composites, velocity ramps, and Flowframes engine actually fire and shine.*

#### [MODIFY] `src/editor/watch.py`
- **Fix `_infer_local_motifs()` (L201–L226):**
  - Remove blanket `portrait_face` tagging for every `close_up` and blanket `blade_arc` tagging for every `mag >= 18 & contrast >= 40`.
  - Distinguish **`vision`-verified motifs** from weak local heuristic hints (`local_motifs` vs `motifs`): local heuristics may only emit high-confidence structural motifs (`mouth_open` / `explosion_cloud` strictly from verified portal cues, or `energy_beam` when `glow_area` + directional diagonal `eoh` peak actually agree).
  - Add a story refresh trigger in `_needs_local_refresh()` when a cached local story has `>= 60%` of its moments tagged `portrait_face` or `blade_arc`.

#### [MODIFY] `src/editor/flow.py`
- **Calibrate `_match_cut_score_from_feats()` & `plan_join_transition()` (L524–L602, L1415–L1590):**
  - Remove generic `portrait_face` from match-cut verification; require **real visual convergence** for a hard `"match"` cut:
    - Either `clip_sim >= 0.78` (real CLIP visual similarity), OR (`fg_grid_cost <= 0.24` AND `eoh_cost <= 0.22` AND `luma_diff < 32` AND `rgb_diff < 38`), OR a **Vision-verified** high-specificity motif (`eyes_closeup`, `chains_ribbons`, `grin_smile`, `hands_gesture`, `silhouette_moon`) with `gap < 0.14` and spatial proximity `< 0.22`.
  - Cap hard `"match"` bonus (`-8.0`) so strong directional whips, anchor-targeted `whip_zoom_in`, `spin_cw/ccw`, `glow_match`, `cam_shake_hard`, and verified portals actively compete and win on non-match joins!
- **Enforce Hard Clip Freshness in `search()` (L3148–L3170):**
  - When `len(active_pool_clips) >= 12`, scale `repeat` penalty steeply by `(unused_fraction)` and `clip_count`:
    - 2nd use of a clip while `>= 25%` of pool is unused: `+65.0` (blocks premature looping).
    - 3rd+ use of the same clip in a 60 s edit when `>= 20` clips exist: `+140.0 * (clip_count - 1)` + minimum `12.0 s` cooldown between uses of the same clip!
  - Fix `_elastic_snap` + `_fit` so post-snap cuts stay tightly locked (`<= 60 ms`) to beats/snares/kicks, preventing the `98` off-beat defects seen in `edit_3`.

#### [MODIFY] `src/editor/director.py`
- **Fix `dress()` Transition Starvation (L2330–L2440):**
  - Apply the **hard-match streak breaker** (max 2 consecutive plain `match` hard cuts in kinetic `flow` style, unless inside an intentional snare-locked `motif_montage` with verified `clip_sim >= 0.78`) **even when `has_planned=True`**!
  - Guarantee macro drops (`is_drop_cut`) and heavy snares (`snare_strength >= 0.65`) always receive kinetic punctuation (`cam_shake_hard`, `whip_zoom_in`, `optical_flash`, `neon_leak`, or `rgb_split`) rather than silent plain `match` cuts.
  - Upgrade `accent_shots()` so sustained shots (`>= 0.9 s`) receive subtle purposeful life (`zoom_settle`, `impact_shake` on drop entries, `beat_breathe`, `handheld_drift`) instead of leaving 73/81 shots at `effect: "none"`.
  - Default `framing` in `local_treatment()` / `_merge_treatment()` to `"dynamic"` (or `"cinema_235"` when `cinema_halation`/`dark_trance`) for kinetic `flow` edits rather than `"full"`.

#### [MODIFY] `src/editor/eye.py`, `src/editor/handles.py`, `src/editor/looks.py`, `src/editor/render.py`
- **Automatic Baked-In Letterbox / Pillarbox Detection & Stripping:**
  - During `scan_samples()` (zero extra FFmpeg passes — directly on the sampled frames!), detect persistent top/bottom or left/right black bars (`mean_luma < 10` across `>= 85%` of frames) and store normalized `crop_rect: [x, y, w, h]` in `card` / `motion.json`.
  - In `looks.base(crop_rect=...)` and `render.render_shot()`, automatically pre-crop baked bars before scaling to `1920x1080` so black bars **never** flicker randomly per source clip!

#### [MODIFY] `src/editor/judge.py`
- **Enforce Aesthetic Quality Gates:**
  - Flag `transition_monotony` (`transition_variety < 0.18` or `> 65%` plain hard cuts on kinetic edits), `excessive_clip_reuse` (any clip used `>= 3×` when `clip_count >= 16`), and `rhythm_collapse` (`rhythm_apex < 12` or `cuts_within_85ms_pct < 55%`).
  - Set `repair = True` when critical aesthetic defects fire and wire `director.polish_plan()` to fix transition monotony, off-beat drift, and clip-reuse offenders cleanly.

---

### Phase 2 — Multi-Shot Link Choreography: Color Acts, Cause-and-Effect Chains & Visual Match Mining
*Goal: Transform the edit from "cool random anime clips" into cohesive visual sentences with deliberate color journeys and jaw-dropping match cuts like `Under Pressure`, `Trance`, and `4X4`.*

#### [MODIFY] `src/editor/eye.py`, `src/editor/handles.py`
- **Perceptual Color Palette & Artifact Detection (Zero Extra FFmpeg Passes):**
  - Extract per-frame **dominant palette signature** in compact perceptual space (`dom_hue_12`, `dom_sat`, `dom_val`, `warmth`, `key_class` ∈ `{"dark_moody", "warm_fire", "cool_cyan", "vibrant_day", "monochrome"}`) on the 64×36 stream and aggregate per link unit in `extract_link_units()`.
  - Add a **bad-frame / VHS-glitch / horizontal-band artifact detector** (`band_artifact_score`: sharp horizontal stripe variance spike + extreme chroma tear lasting 1–3 frames, catching frames like `edit_3 0:47.3`) and **seated/static-dialogue rejection** (`static_filler` flag) so `extract_link_units` automatically trims around them.
  - Classify each link unit's **kinetic role** for cause-and-effect chaining: `windup`, `strike_slash`, `impact_blast`, `airborne_rise`, `airborne_fall`, `landing_crouch`, `chase_dash`, `eye_reveal`, `grin_pose`.

#### [MODIFY] `encode_embeddings.py`, `src/editor/embed.py`
- **Library-Wide Visual Match-Cut Mining & Focal-Crop CLIP:**
  - Add an **upper-center / subject-focal crop vector** (or keep full + fg + hflip) and a fast **Cross-Clip Top-K Visual Match Miner** (`embed.mine_visual_links(tracks, top_k=24)`) that scans all encoded units across different clips before beam search to surface the **top genuine visual twins** (e.g., identical poses, glowing orbs, eyes, crimson chains, fire rings) with `sim >= 0.80`!
  - Feed mined visual-link pairs as high-priority **Anchor Chains** into `flow.search()` so the planner builds phrases *around* the pool's best visual links (Molob's #1 rule!).

#### [MODIFY] `src/editor/flow.py`
- **Color-Act Continuity & Cause-and-Effect Grammar inside `search()`:**
  - Assign each musical phrase a target **palette affinity** (e.g., Phrase 1 `dark_moody/cool_cyan` → Phrase 2 `warm_fire/crimson` → Climax `high_contrast/glow`, derived dynamically from the library's actual clip clusters!).
  - Penalize abrupt unmotivated palette whiplash (`daylight_green -> pitch_black_indoor` without a phrase boundary or flash/leak bridge) and reward **3–5 shot color-matched chains** (`-5.0` to `-9.0`).
  - Reward **Cause-and-Effect & Gravity Chains** in beam state:
    - `windup -> strike_slash -> impact_blast` (`-8.0`)
    - `airborne_rise -> airborne_fall -> landing_crouch` (`-9.0`, recreating `Trance 0:28–0:30`)
    - `eye_reveal -> eye_reveal / grin_pose` (`-10.0` during snare montages, recreating `Family Ties` & `Trance`)
    - Sustained **3–4 shot directional momentum runs** (using `hflip` when needed to maintain left→right or diving flow).

---

### Phase 3 — Pro Optical VFX, Velocity Continuity, Impact Grammar & Cinema Polish
*Goal: Replace flat/muddy FFmpeg approximations with crisp, high-craft optics matching `Under Pressure`, `Trance`, and `Dracula`, and maximize Flowframes RIFE smoothness.*

#### [MODIFY] `src/editor/transitions.py`
- **Upgrade Motion Blur from Flat `gblur` to True Directional & Radial Zoom Blur:**
  - For `whip_left/right` and `whip_up/down`: use strictly **1-axis anisotropic directional blur** (`gblur=sigma=32:sigmaV=0.5` for horizontal, `sigma=0.5:sigmaV=32` for vertical!) + micro-frame-trail (`tmix`) so whips streak cleanly along the motion vector instead of turning into muddy circular bokeh (`edit_3 0:28.0`)!
  - For `whip_zoom_in`, `whip_zoom_out`, `zoom_through`: add a **multi-tap radial zoom-streak blend** (blending 3 concentrically scaled copies `[1.00x, 1.04x, 1.08x]` centered on `anchor_xy` during the 3 peak cut frames!) — pure native FFmpeg, fast, and looks unmistakably like AE/Fusion Zoom Blur (`Under Pressure 0:14.0`, `Trance 0:23.3`)!
- **Add New Pro AMV Transition Primitives:**
  - **`fisheye_punch` / `lens_zoom`**: optical barrel/pincushion lens distortion punch (`lenscorrection=k1=-0.28:k2=-0.08` animated across the cut with mirrored overscan!) — signature modern AMV drop transition.
  - **`displace_warp`**: liquid/energy wave displacement bridge (procedural sinusoidal wave LUT via FFmpeg `displace` filter on the 6-frame overlap, recreating `Under Pressure 0:07.3`!).
  - **`impact_frame_bw` & `impact_invert`**: 2-frame crisp high-contrast black-and-white / inverted manga impact snap (`lutrgb` + thresholded contrast) locked dead-on heavy kicks or weapon clashes (`Dracula 0:30.6`)!
  - **`breath_blackout`**: intentional 3–5 frame pitch-black silence drop right before a major drop (`Trance 0:05.3`, `Dracula 0:26.0`), strictly gated to Phase 1's detected `in_breath` windows!

#### [MODIFY] `src/editor/velocity.py`, `src/editor/interpolate.py`, `src/editor/director.py`
- **Cross-Cut Velocity Continuity & Smarter Flowframes Coverage:**
  - Couple outgoing shot's exit speed (`whip_u_curve` tail `2.4x`) with incoming shot's entry speed (`2.4x` head) and transition peak blur so speed ramps feel continuous *across* the cut rather than resetting abruptly.
  - Expand Flowframes RIFE candidate selection (`recommended_interp_factor`) so **every** U-curve slow-mo trough (`min_speed <= 0.80`) on hero/drop shots gets crisp 48 fps interpolation (within the existing 500 MB LRU cache and VRAM guardrails) instead of only 12/81 shots.

#### [MODIFY] `src/editor/finishing.py`, `src/editor/render.py`
- **Cross-Anime Perceptual Color Unification:**
  - Upgrade `shot_normalize_filter()` from gentle brightness nudge to **black-floor + midtone-gamma + saturation clamping + highlight-rolloff matching** toward the active Look's target gamut, so wildly different anime (e.g., pastel Re:Zero vs dark JJK vs saturated Mob Psycho) actually look like ONE cohesive film!
- **Tension-Responsive Dynamic Cinema Bars & Clean Intro/Outro Framing:**
  - Refine `dynamic` letterbox bars in `finishing.py` so bars smoothly tighten to `2.65:1` during pre-drop builds / eye-match montages and snap open to `2.35:1` (or `16:9`) on the explosion drop (`Trance 0:19–0:24`).
  - Add clean optional **0.5–1.0 s intro fade-in (with minimal title card)** and **0.6 s outro fade/vignette-out** so edits start and end with intentional polish (`Under Pressure`).

---

### Phase 4 — Pro Audio Sound Design & Fairlight Mixing Layer
*Goal: Give the edit physical sonic weight—whooshes, sub-bass impacts, tension risers, and muffled pre-drop LPF sweeps—baked cleanly into the MP4 and exported as editable Fairlight tracks in DaVinci Resolve.*

#### [NEW] `src/editor/sfx.py`
- **Pure-Stdlib Procedural SFX Engine + User Pack Override (`Documents/animeeditorplus_projects/sfx/`):**
  - If the user drops real `.wav` samples into `sfx/{whoosh,impact,riser,glitch}/`, prefer them; otherwise synthesize crisp 48 kHz stereo PCM WAV cues using pure Python stdlib (`math`, `wave`, `struct`, `random` — zero external deps!):
    1. **Directional Stereo Whoosh (`whoosh_left/right/up/down/zoom`)**: bandpass-swept pink/white noise envelope (`250 Hz → 2400 Hz → 350 Hz`) with **true L↔R stereo panning** following the visual whip direction!
    2. **Sub-Bass Impact / Boom (`impact_sub`, `impact_punch`)**: pitch-dropping sine body (`115 Hz → 36 Hz` over 280 ms) + transient click + short tail, aligned within `±1 frame` of drops and `cam_shake_hard` / `impact_frame_bw` cuts.
    3. **Tension Riser (`riser_sweep`)**: rising filtered noise + harmonic swell spanning `1.2–2.2 s` into detected Phase 1 `risers`, cutting off sharply on the breath window!
    4. **Glitch / Digital Tear Tick (`sfx_glitch`)**: short 120 ms bit-crushed metallic burst on `rgb_split` / `glitch_tear`.
- **Pre-Drop Low-Pass Filter (LPF) Muffled Buildup (`build_music_eq_filter`):**
  - On high-confidence Phase 1 `risers` / `breath_window` (`0.6–1.8 s` right before a macro drop), apply a smooth FFmpeg `lowpass` muffle (`f=650 Hz`, wet-blended cleanly) on the music track that snaps instantaneously back to full 20 kHz clarity on the exact drop frame!
- **Master Limiter & Headroom Mix (`mix_master_audio`):**
  - Mixes `A1 (Music + LPF automation)` + `A2 (Transition Whooshes/Glitches, -9 dB)` + `A3 (Impacts/Risers, -6 dB)` through FFmpeg `amix` + `alimiter=limit=0.92` so the master track hits hard with **zero digital clipping**.
  - Keeps a clean CLI/UI toggle (`--sfx auto|subtle|bold|off`, default `auto`).

#### [MODIFY] `src/editor/render.py`, `src/resolve/xml.py`, `build_project.py`, `run.py`
- Wire `sfx.plan_sfx_events()` and `sfx.render_audio_stems()` into `render.py` so both the final MP4 and Resolve XML receive:
  - `A1`: Music stereo track
  - `A2`: `sfx_transitions.wav` (whooshes & glitches)
  - `A3`: `sfx_impacts.wav` (sub-impacts & risers)
  so the user can tweak SFX faders, reverb, or Fairlight EQ independently inside DaVinci Resolve!

---

### Phase 5 — Pushing DaVinci Resolve Free 18.6 to Its Fullest (`.drfx` + Internal Lua Auto-Assembler + Pro Fusion Nodes + `.otio`)
*Goal: Turn the Resolve export from a basic FCP7 XML with manual preset dragging into a one-click, pro-level Fusion + Fairlight + Adjustment-Clip Resolve project—100% compatible with DaVinci Resolve Free 18.6.*

#### [MODIFY] `src/resolve/presets.py`
- **Upgrade Fusion Macro Library with True Pro Nodes (All Resolve Free 18.6 Compatible!):**
  - `AEP Vector Motion Blur.setting` *(Free RSMB!)*: chains native Fusion `OpticalFlow` → `VectorMotionBlur` with tunable `Scale` slider!
  - `AEP 3D Camera Whip.setting` & `AEP 3D Parallax Push.setting`: real `ImagePlane3D` + `Camera3D` + `Merge3D` + `Renderer3D` with Spline-eased Z-depth & tilt motion!
  - `AEP Displace Warp.setting`: `FastNoise` → `Displace` liquid/energy wave transition with `AnimCurves` easing!
  - `AEP Fisheye Punch.setting`: `LensDistortion` / `DVE` barrel punch with `Edges = Mirror`!
  - `AEP Impact Frame Manga.setting`: high-contrast B&W / inverted 2-frame flash hit!
  - `AEP Cinema Halation Pro.setting`: true multi-pass Fusion Halation (highlight luma key → red/orange channel `SoftGlow` + wide warm bloom → `Merge` Screen + `FilmGrain` + S-curve `ColorCurves` — replicates Studio-only ResolveFX Halation in Free 18.6!).
  - `AEP Dynamic Bars Pro.setting`: keyframeable cinema letterbox effect ready for V3 Adjustment Clips.
- **One-Click `.drfx` Packager:**
  - Add `python -B -S -m src.resolve.presets package` to bundle all `Edit/Transitions`, `Edit/Effects`, and `Edit/Titles` `.setting` macros into a single double-clickable `AnimeEditorPlus.drfx` archive!

#### [NEW] `resolve_presets/Scripts/Utility/AEP_Assemble_Edit.lua` & `src/resolve/resolve_bridge.py`
- **Internal Resolve Free 18.6 Lua Auto-Assembler (`Workspace → Scripts → Utility`):**
  - Installed cleanly alongside presets via `python -B -S -m src.resolve.presets install`.
  - Reads `resolve_manifest.json` (written next to `AnimeEditorPlus.xml` in `work/<edit>/`) inside Resolve Free's internal Fusion/Resolve Lua host:
    1. Imports the timeline (`AnimeEditorPlus.xml` or `.otio`) and links all media + `interp/` proxies + `A2/A3` SFX stems.
    2. Automatically adds color-coded **Timeline Markers** for every drop, riser, breath, set-piece, and phrase.
    3. Builds/attaches **V3 Adjustment Clip / Fusion Comp** with the selected `AEP <Look>` + `AEP Vector Motion Blur` + `AEP Dynamic Bars Pro`, and attaches Fusion transition/effect settings per cut where supported by the Free 18.6 internal API—gracefully falling back to exact color-coded markers + bin preset staging for any Edit-page transition API constraint!

#### [NEW] `src/resolve/otio.py`
- **Native OpenTimelineIO (`.otio`) Exporter (Pure Python Stdlib JSON!):**
  - Because `.otio` is a clean, documented JSON schema (`Timeline.1`, `Track.1`, `Clip.2`, `Transition.1`, `LinearTimeWarp.1`, `Marker.2`), we can emit valid `AnimeEditorPlus.otio` with **zero external packages** (`python -B -S`) alongside `AnimeEditorPlus.xml`!
  - Carries full V1/V2/V3 video tracks, A1/A2/A3 audio tracks, frame-accurate markers, and rich Fusion metadata natively into DaVinci Resolve Free 18.6.

---

### Phase 6 — Signature Set-Pieces: Foreground Subject Cutouts, Behind-Subject Kinetic Typography & Vision Critique Loop
*Goal: Unlock the `inspiration/text/` (`Dracula`, `Love Me`) wow-factor—kinetic lyrics/titles sandwiched behind anime characters and true foreground character carryover transitions—without violating stdlib companion rules or requiring Resolve Studio.*

#### [NEW] `extract_mattes.py` *(Offline Optional Tool, Parallel to `encode_embeddings.py`)*
- Runs offline (outside `-S`, strictly on the 2–5 selected hero shots of a build, NOT the whole library!) using lightweight local anime foreground segmentation (e.g., ONNX `isnet-anime` / `rmbg` on GPU/CPU) to produce compact 24 fps grayscale alpha-matte MP4s in `work/<edit>/mattes/`.
- Optional offline **Whisper word-level lyric alignment** (`extract_lyrics.py` or `--lyrics` SRT/LRC file input) mapping exact word timestamps (`start`, `end`, `word`) onto beats/phrases for lyric-driven edits (`Dracula`, `Love Me`).

#### [MODIFY] `src/editor/compositor.py`, `src/resolve/presets.py`, `src/editor/director.py`
- **3-Layer Character Sandwich (`behind_subject_text` & `cutout_carry_transition`):**
  - FFmpeg `alphamerge` + `drawtext` / `overlay` graph: `V1 (Background) → V2 (Animated Bold/Glow Typography or Incoming Scene) → V3 (Foreground Character Cutout with Alpha Matte)`.
  - Matching Resolve Free Fusion macro **`AEP Behind Subject Text.setting`** (`Merge1(BG, Text+) → Merge2(Merge1, FG_Matte)` + `SoftGlow` + Spline scale punch) — works in Resolve Free without Studio Magic Mask!
  - **2.5D Depth Parallax Accent** on hero cutout shots: shifts background layer at `0.6×` camera velocity and foreground character layer at `1.15×` velocity for genuine 3D anime depth!
- **Pre-Render Vision Join Audit (`judge.py`):**
  - When Grok Vision is available, inspect a compact 2-row **Join Strip Contact Sheet** (exact `frame_out | bridge_mid | frame_in` triplets for the 6 weakest/highest-impact joins) to catch visual clashing or awkward cuts *before* final export!

---

## 6. Verification Plan

### Automated Tests (Must Pass After Every Phase)
1. **Python Unit & Integration Suite:**
   ```powershell
   python -B -S -m unittest discover -s tests -v
   ```
   New test classes added per phase:
   - **Phase 1:** `MatchCutCalibrationTest` (verifying generic local motifs never saturate `match_cut_score` to `1.0`), `ClipFreshnessTest` (verifying `< 1` repeat per clip when pool covers duration), `LetterboxStripTest` (`crop_rect` detection & FFmpeg crop verification), `JudgeEnforcementTest` (verifying `rhythm_apex < 12` or `transition_variety < 0.18` sets `repair=True`).
   - **Phase 2:** `ColorActContinuityTest`, `CauseEffectChainTest`, `ArtifactRejectTest`, `VisualLinkMinerTest`.
   - **Phase 3:** `OpticalBlurAndWarpTest` (real FFmpeg smoke tests rendering directional anisotropic whip blur, radial zoom blur, `fisheye_punch`, `displace_warp`, `impact_frame_bw`, and `breath_blackout` with exact frame conservation & zero black borders).
   - **Phase 4:** `SfxSynthAndMixTest` (validating 48 kHz stereo WAV synthesis, L/R stereo panning on directional whooshes, pre-drop LPF muffle graph, `-1 dBTP` peak limit, and multi-track A1/A2/A3 Resolve XML).
   - **Phase 5:** `ResolveFreeSuiteTest` (validating all new Fusion `.setting` macros including `OpticalFlow -> VectorMotionBlur`, `Camera3D/ImagePlane3D`, `Displace`, `SoftGlow` Halation; `.drfx` ZIP archive structure; valid `.otio` JSON schema; Lua script syntax/manifest schema).
   - **Phase 6:** `SandwichCompositeTest` (validating 3-layer `BG → Text → FG Matte` FFmpeg compositing and `AEP Behind Subject Text.setting`).
2. **UI Test Suite:**
   ```powershell
   node tests/interface.test.js
   ```
3. **Resource & Stdlib Guardrail Check:**
   - Every phase verified under `python -B -S` (zero third-party imports in `src/`) and untouched `limits.py` caps (2 GB job / 1.5 GB process / 25% CPU / 0 MiB VRAM leak).

### Manual & Visual A/B Verification (The Real Quality Bar)
- **Head-to-Head `edit_3` Benchmark:** After each phase (especially Phases 1, 3, and 4), rebuild an edit using the **exact same song and footage pool as `edit_3`**, then inspect both the `cuts.json` metrics and the rendered video frames/audio directly side-by-side:
  - **Target Quantitative Benchmarks (Matching `inspiration/`):**
    - Cuts within `±85 ms` of beat/snare/kick: **`>= 75%`** (`rhythm_apex >= 20/25`, up from `7/25`)
    - Plain hard `match` cuts: **`30%–50%`** (only real visual/motion matches!) — rest choreographed across whips, whip-zooms, camera shakes, spins, optical flashes, displacement warps, impact frames, and V2 composites (`transition_variety >= 0.35`, up from `0.087`)
    - Clip repetition on 30+ clip pools: **`<= 1.2×` avg uses per clip** (zero 4× fight loops!)
    - Edge/mid velocity ratio: **`1.35–1.55`** with Flowframes RIFE smooth troughs
    - Consistent framing: **0 random per-clip baked black bars**; unified color world across shots
- **DaVinci Resolve Free 18.6 Import Check (Phase 5):**
  - Double-click `AnimeEditorPlus.drfx` (or run `presets install`), restart Resolve Free 18.6, run `Workspace → Scripts → Utility → AEP_Assemble_Edit`, and verify: V1 cut + V2 composites + V3 Adjustment Clip Look/Bars + A1 Music / A2 Whooshes / A3 Impacts + Markers import cleanly with zero Studio watermarks!
