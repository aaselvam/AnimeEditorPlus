# Creative "X-Factor" Master Plan

**Goal:** Elevate AnimeEditor+ from a reliable beat-synced clip assembler into a **creatively inventive, cinema-grade AMV & Flow Editor** that matches—and scales beyond—hand-crafted edits in flow continuity, beat-locked speed ramping, foreground-element matching, physics-based camera transitions, multi-layer creative FX (such as luma-key portals and double exposures), cohesive adjustment-clip grading, and director-level creative ingenuity.

---

## 1. What the "X-Factor" Actually Is (Evidence from Human Reference Edits)

To design a concrete engineering plan rather than vague heuristics, every human-crafted reference edit was watched frame-by-frame and measured forensically alongside the current codebase (strictly excluding AI-generated outputs in `edits/` as inspiration; AI outputs such as `edit_6.mp4` were inspected only as a "before" diagnostic baseline).

### 1.1 Measured Reference Benchmarks

Forensic 24 fps frame-diff and 12 kHz audio analysis across the human references vs. a current AI baseline:

| Edit (Human Reference) | Dur | BPM | Cuts (/10s) | Shot Dur (med / p25–p75 / max) | Cuts ≤85 ms to Beat | Edge/Mid Velocity Ratio | Letterbox Bars | Key Signature Techniques Observed |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `example_cyberpunk_love.mov` *(Timeline 2)* | 30.4 s | 119 | 29 (9.5) | 0.77 s (0.50–1.25 / 5.17 s) | 41.4% | **1.41** | 0.02 | Global neon bloom/halation adjustment clip; literal visual metaphor (`ENGINE START`); vocal riser + breath into **kiss dead-on the `"BABY!"` drop (0:15.0)**; damped **camera-shake transitions**; centered eye-to-eye match cut (0:16→0:17); **luma-key mouth portal** zoom-through on V2 over V1 (0:22–0:26); flame foreground fade |
| `my_example_as.mov` *(Timeline 1)* | 30.0 s | 178 | 27 (9.0) | 1.00 s (0.48–1.45 / 2.21 s) | 22.2% | 1.00 | 0.08 | High-BPM sakuga kinetic continuity, lightning/energy-arc continuation, crisp white impact flashes, punch-rush rhythmic sync |
| `Chicago` *(inspiration)* | 32.5 s | 68 | 11 (3.4) | 1.83 s (0.64–4.53 / 7.46 s) | 18.2% | 0.71 | **0.54** | Dynamic cinema bars; orange flame ring → red hoop foreground match; ghost double-exposure overlay; white/black negative-space blast wipe; orange fire → orange smoke continuity; warm highlight halation |
| `Family Ties` *(inspiration)* | 44.5 s | 116 | 49 (11.0) | 0.58 s (0.50–1.00 / 7.08 s) | **59.2%** | 1.13 | 0.00 | Rapid snare-locked eye-to-eye montage (Broly green eye → Muzan red eye); mirrored-edge directional whips; hair-whip match cut; **sinister grin → toothy grin** coordinate match; ink/light-beam wipe outro |
| `RICK OWENS - Maki` *(inspiration)* | 26.3 s | 88 | 17 (6.5) | 0.90 s (0.46–2.38 / 4.33 s) | 11.8% | **1.54** | **0.46** | Extreme U-curve velocity ramps (fast whip-in → slow-mo pose hang → explosive whip-out); heavy contrast/halation cinema grade; dynamic bars |
| `Trance` *(inspiration)* | 36.5 s | 119 | 34 (9.3) | 0.96 s (0.46–1.12 / 3.58 s) | **64.7%** | **1.29** | **0.81** | Dynamic bars tightening on build and opening on climax; fist-bump → hands → Rinnegan → red orbs motif chain; **V2 screen/luma double-exposure** overlays (0:23–0:24); foreground hand occlusion wipe into Sharingan eye (0:28–0:30) |
| `Under Pressure` *(inspiration)* | 24.6 s | 123 | 19 (7.7) | 0.83 s (0.47–1.41 / 5.00 s) | **73.7%** | **1.50** | **0.99** | Symmetrical two-palm → Kakashi hand-seal match; **3-anime glowing red-chain flow chain**; diagonal energy beam → lightsaber → ice-fan arc match; red-bg arm → crimson slash wipe; warm halation + 2.35:1 framing |
| *Baseline (current AI `edit_6.mp4`)* | *45.0 s* | *119* | *81 (18.0)* | *0.42 s (0.29–0.59 / 2.29 s)* | *28.4%* | *1.21* | *0.03* | *Flat color grade; no halation/bloom; fake FFmpeg xfade placeholders; no camera shake transition; no V2 compositing; no foreground shape matching; no interior apex-to-beat lock* |

> **Key Insight:** Notice the three clearest quantitative fingerprints of top-tier human flow edits:
> 1. **High Beat Precision where Rhythm Matters:** `59%–74%` of cuts land within `±85 ms` (`±2` frames at 24 fps) of a beat/snare/kick in beat-driven flow edits, and hero events (like a kiss or punch) hit the drop within `±1 frame` (`±42 ms`).
> 2. **True U-Curve Velocity Ramping (`edge/mid ≈ 1.30–1.55`):** Shots enter fast (whipping in with motion blur), decelerate into a smooth slow-mo focus window (`0.45x–0.75x`) on the face/pose/impact, and rocket out (`2.0x–3.2x`) into the next beat cut.
> 3. **Foreground Geometry + Cohesive Polish + Earned Set-Pieces:** Editors chain matching foreground elements (eyes, mouths, hands, flames, blades, chains, hair arcs), unify disparate anime sources through a single **Adjustment Clip** (halation bloom + S-curve + clarity + grain + optional dynamic bars), and punctuate each 30-second edit with **1–3 unforgettable creative set-pieces** (e.g., luma-key mouth portal, double-exposure ghost overlap, snare-locked eye montage, breath-before-drop silence hold).

---

## 2. Root-Cause Audit of Current Codebase Gaps

Mapping every observed gap directly to the existing modules:

1. **Audio Perception (`src/editor/audio.py`):** Detects quarter-note beats, kicks, downbeats, and macro drops, but lacks **snare/clap (high-mid transient) detection**, **pre-drop risers & silence/breath gaps**, **8th-note sub-beat grids** for rapid montage bursts, and a **24 fps reactive pulse envelope** for camera/bloom modulation.
2. **Visual & Foreground Understanding (`src/editor/eye.py`, `handles.py`, `embed.py`, `watch.py`, `flow.py`):**
   - `eye.py` only stores scalar `(fg_cx, fg_cy, blob, bg_rgb)` + 2D translation `(dx, dy)` — completely blind to **foreground silhouette geometry**, **foreground color zones**, **edge orientation (slash/eye/ring angles)**, **camera Z-zoom (push/pull)**, **camera roll/spin**, and **portal surfaces** (growing dark cavities like an open screaming mouth, bright fire blasts, or sweeping silhouette wipes).
   - `flow.USE_CLIP` is hardcoded `False` (`flow.py:406`), and even when turned on, CLIP only scores `2 * (1 - sim)` (at most 2 points in an ~80-point cost function) across at most 8 global frames.
   - `watch.py` (`story.json` schema 2) logs `[t, end]` spans but does **not** record exact interior event timestamps (`apex_t`, e.g., the exact frame lips touch or a fist connects), visual motifs (`eyes_closeup`, `mouth_open`, `chains_ribbons`, `blade_arc`, `flame_fire`), camera Z-axis, or portal cues.
3. **Speed Ramping & Interior Beat-Locking (`src/editor/looks.py`, `flow.py`, `render.py`):**
   - `SPEED_PRESETS` uses coarse 4-step piecewise-constant jumps (`1.0x → 1.4x → 1.9x → 2.75x`) rather than smooth continuous velocity splines.
   - Slow-motion (`< 1.0x`) duplicates frames via `fps=24` after `setpts` (stuttery 8–12 fps) with zero motion blending, and fast ramps (`> 1.6x`) have zero velocity-coupled shutter motion blur.
   - `_elastic_snap` only solves constant average speed (`0.85x–1.38x`) for clip *out-points*, is disabled on emotional climax anchors (`flow.py:988`), and cannot lock an interior `apex_t` (kiss/impact) onto a specific beat drop while also locking `in` and `out` to beats.
4. **Fake Placeholder Transitions & Modulo Picking (`src/editor/looks.py`, `director.py`, `render.py`):**
   - In `looks.py:30–59`, rendered MP4 transitions use crude FFmpeg `xfade` fallbacks: `whip_left/right/up/down` and `whip_zoom_out` are literally plain `xfade=fade` (no pan or zoom!), `spin_cw/ccw` is PowerPoint clock-wipe `xfade=radial`, `glitch` is `xfade=pixelize`, and `flash` is flat `fadewhite`.
   - There is **no cross-cut Camera Shake transition** (anticipation kick + damped multi-octave X/Y/roll spring settle across the cut) and no subtle organic handheld camera rig.
   - `director.py` picks transitions using modulo rotation (`index % 4`, `index % 6`) instead of physics- and motif-driven choreography.
5. **Single-Track Rendering & XML (`src/editor/render.py`, `src/resolve/xml.py`):**
   - Both `render.py` and `xml.py` are strictly single-track (`V1` only). They cannot composite `V2` overlapping clips for **luma-key portals** (flowing through an open mouth/dark void or fire burst), **double-exposure screen/add overlays**, **silhouette occlusion wipes**, or emit a `V3` **Adjustment Clip** track in Resolve XML.
6. **Flat Grade vs. Adjustment Clip Finishing (`src/editor/looks.py`, `render.py`, `resolve/presets.py`):**
   - `LOOKS` is a basic `colorbalance + eq` baked per-shot with no per-shot exposure/black-level normalization, no **highlight bloom/halation**, no filmic S-curve, no micro-sharpen/grain texture, no beat-reactive subtle pulse, and no dynamic cinema letterbox.
7. **Director Creative Agency & Self-Critique (`src/editor/grok.py`, `director.py`, `judge.py`):**
   - `grok.py` only selects tags/acts and chooses beam index `0/1/2`. It cannot invent a **Creative Treatment** (bespoke look palette, 1–3 signature VFX set-pieces, motif montages, visual metaphors, velocity style), and `judge.py` only checks technical defects (`same_clip`, `reuse`, `short_shot`) without scoring aesthetic quality or performing a targeted creative polish pass.

---

## 3. Target Architecture & Non-Negotiable Guardrails

```mermaid
flowchart TD
  song[Song 12kHz PCM] --> p1[Phase 1: Audio Micro-Rhythm<br/>beats, kicks, snares, 8ths, risers, silences, pulse]
  clips[Source Clips] --> p2[Phase 2: Rich Vision & Motion Scan<br/>schema-10 FG grid, EOH, cam Z/roll, portals, schema-3 moments + apex_t]

  p1 --> p7a[Phase 7A: Creative Treatment<br/>look, framing, 1-3 signature set-pieces, velocity & FX palette]
  p2 --> p7a
  note[Director Note + Style] --> p7a

  p1 --> p3[Phase 3: Flow Search + Beat-Locked Velocity Solver<br/>FG match cuts, motif montages, C1 apex-locked speed splines]
  p2 --> p3
  p7a --> p3

  p3 --> p4[Phase 4: Transition & Camera Physics Choreographer<br/>mirrored whips, damped camera shakes, spins, optical flashes]
  p4 --> p5[Phase 5: Multi-Layer V2 Compositor<br/>luma portals, double exposures, silhouette wipes]
  p5 --> p7b[Phase 7B: Aesthetic Scorecard & Bounded Polish Loop<br/>pre-render critique + 1 targeted repair pass]

  p7b --> render[Linear O(N) Renderer + Phase 6 Finishing<br/>shot normalize -> micro-bridges -> V2 composites -> Adjustment Clip Look]
  p7b --> xml[Multi-Track Resolve 18.6 XML + Fusion Presets<br/>V1 cut, V2 portals/overlays, V3 adjustment & letterbox]
```

### Hard Engineering Guardrails (Inherited from `docs/agent-guide.md` & `docs/resource-limits.md`)

Every phase MUST uphold all six invariants:

1. **Pure Stdlib Companion (`python -B -S`):** `run.py` and everything under `src/editor/` and `src/resolve/` MUST remain 100% Python standard library + FFmpeg. Never import `torch`, `numpy`, `cv2`, or `scipy` inside the companion. (`encode_embeddings.py` stays the sole offline CLIP writer.)
2. **Strict Resource Caps Untouched:** Keep `limits.py` hard caps intact (2 GB job RAM, 1.5 GB process RAM, 25% CPU, 2 threads, 0 GPU memory, one FFmpeg child at a time through `media.ffmpeg_run` / `media.ffmpeg_stream_frames`). Never join the entire timeline in one monolithic filter graph; render transition bridges and V2 composites strictly over their short `0.25–1.6 s` overlap windows, then concat linearly with `-c copy`.
3. **Backward-Compatible Cache & Schema Hygiene:** Whenever a cache schema changes (`motion.json` `9 -> 10`, `story.json` `2 -> 3`, `embed.json` `1 -> 2`), bump the schema integer, update `docs/scan.md` and `docs/data-layout.md`, and retain safe read-only fallback for legacy caches when running offline.
4. **DaVinci Resolve 18.6 Free Parity:** Every creative look, speed ramp, camera shake, whip, luma portal, and double exposure baked into `edit.mp4` MUST also export cleanly into `AnimeEditorPlus.xml` (FCP7 `xmeml` v5) and `resolve_presets/` Fusion `.setting` macros.
5. **Earned Creativity, Never Gimmick Spam:** Every high-impact FX (luma portals, double exposures, hard camera shakes, motif montages) must be **visually/musically earned** by measured scene geometry and song structure, and strictly budgeted per 30 seconds.
6. **Zero Regression on Existing Contracts:** All 64 existing Python tests (`python -B -S -m unittest discover -s tests -v`) and Node UI tests (`node tests/interface.test.js`) must remain green at the end of every phase.

---

## 4. Phased Roadmap

Each phase is scoped as an independent, testable milestone (1 branch/PR per phase) that delivers a visible improvement on its own while laying clean foundations for the next phase.

| Phase | Name | Primary Modules | Core Creative Leap |
|---|---|---|---|
| **Phase 1** | Deeper Musical Intelligence & Micro-Rhythm | `audio.py`, `director.py`, `app.js` | Snares/backbeats, pre-drop risers & silence breaths, 8th-note sub-beats, 24 fps beat-pulse envelope |
| **Phase 2** | Foreground-Element, Motif, Camera-Axis & Portal Perception | `eye.py`, `handles.py`, `embed.py`, `watch.py`, `flow.py`, `grok.py` | Foreground shape/color/edge match cuts, Z-zoom & roll continuity, `apex_t` precision, automatic portal/wipe detection |
| **Phase 3** | Beat-Locked Continuous Velocity Engine ("Kiss on the Beat") | `velocity.py` *(new)*, `flow.py`, `looks.py`, `render.py`, `xml.py` | Smooth C1 U-curve & multi-beat speed splines, `±1 frame` interior apex-to-beat locking, blended slow-mo + speed motion blur |
| **Phase 4** | Real Physics Transitions & Procedural Camera Rig | `transitions.py` *(new)*, `looks.py`, `director.py`, `render.py`, `presets.py` | True mirrored whips/zooms/spins, damped **Camera Shake Transitions**, optical flashes, handheld life; kills fake xfade placeholders & modulo picking |
| **Phase 5** | Multi-Layer Compositing, Luma-Key Portals & VFX Set-Pieces | `compositor.py` *(new)*, `render.py`, `xml.py`, `presets.py` | V2 **Luma-Key Mouth/Dark/Fire Portals**, double-exposure Screen/Add ghost overlaps, silhouette occlusion wipes + multi-track Resolve XML |
| **Phase 6** | Adjustment Clip Finishing Layer ("The Filter") & Cinema Polish | `finishing.py` *(new)*, `looks.py`, `render.py`, `presets.py`, `xml.py`, `src/app/` | Per-shot normalization, highlight **halation/bloom**, filmic S-curve, grain/clarity, beat-reactive glow pulse, dynamic 2.35:1 cinema bars, V3 Resolve Adjustment track |
| **Phase 7** | Creative Director Brain, Set-Piece Planning & Critique Loop | `grok.py`, `director.py`, `judge.py`, `flow.py` | Bespoke Creative Treatment (1–3 signature set-pieces, visual metaphors, mood look), offline deterministic parity, 0–100 Aesthetic Scorecard & bounded pre-render polish loop |

---

### Phase 1 — Deeper Musical Intelligence & Micro-Rhythm Grammar

#### Creative Payoff
Gives the editor the musical ear of a seasoned AMV cutter: knowing not only quarter-note kicks and macro drops, but **snare/clap backbeats** (which drive rapid eye-match cuts and camera shakes), **pre-drop risers and breath-silences** (like the rising vocal `"Ooh---"` pause right before `"BABY!"` in `example_cyberpunk_love.mov`), **8th-note sub-beats** for flurry montages, and a **24 fps continuous energy/bass pulse** that downstream effects can breathe with.

#### Technical Design

1. **Multi-Band Transient & Snare/Clap Detection (`src/editor/audio.py`):**
   - Extend `features(samples)` (still 12 kHz mono, 10 ms hop, pure Python stdlib) to track **4 spectral bands** via cascaded one-pole filters:
     - `sub_bass` (< 120 Hz): kick & 808 body
     - `low_mid` (120–600 Hz): vocal body / warm synth pad
     - `snare_mid` (600–2800 Hz): snare snap, clap crack, brass stabs
     - `high_air` (> 2800 Hz): hi-hats, cymbal crashes, riser white-noise sweep
   - Detect **`snares`** `[(t, strength), ...]` from positive spectral flux peaks in `snare_mid + 0.5 * high_air` that do not merely echo a kick within 30 ms, preferring off-beat/backbeat positions (beats 2 and 4 relative to `downbeats`).
2. **Pre-Drop Riser & Silence/Breath Detector (`audio.detect_risers_and_breaths`):**
   - Before every detected macro drop `d_t` (window `[d_t - 4.0s, d_t]`):
     - Detect **riser span** (`riser_start` → `d_t`): monotonically rising `high_air` or `low_mid` slope (synth/vocal swell) or accelerating percussion density.
     - Detect **breath / pre-drop silence pocket** (`breath_start`, `breath_end`, `depth`): a brief `0.12–0.65 s` energy dip (`rms < 0.35 * post_drop_rms`) ending within `0.15 s` of `d_t` (classic "hold your breath before the drop" window).
   - Output `risers`: `[{"start": s, "drop": d_t, "breath_start": bs, "breath_end": be, "strength": 0..1}]`.
3. **Sub-Beat Grid (`sub_beats`):**
   - Interpolate 8th-note midpoints between consecutive tracked beats, snapping within `±25 ms` onto strong `snares` or `extra_kicks`, tagged with `kind` (`"beat"`, `"snare"`, `"kick"`, `"eighth"`).
4. **24 fps Reactive Pulse Envelope (`audio.pulse_envelope`):**
   - Produce a lightweight 24 fps normalized `[0..1]` per-frame envelope (`bass_pulse`, `snare_pulse`, `energy_curve`) over `[start, start + duration]` for downstream Phase 4 camera sway and Phase 6 subtle bloom/exposure breathing.
5. **Phrase & Mark Integration (`audio.py`, `director.py`, `src/app/app.js`):**
   - Enrich `phrase_marks(...)` with `snare: bool`, `snare_strength: float`, `in_riser: bool`, `in_breath: bool`, and optional `sub_beats`.
   - Enrich `segment_phrases(...)` so a phrase immediately preceding a drop with a detected riser/breath is explicitly tagged `has_riser: True` and `breath_window: (bs, be)`.
   - Optionally display subtle violet ticks for detected risers/breaths on the UI waveform canvas (`src/app/app.js`) without cluttering the mint beat / amber drop legend.

#### Resource Budget
- Pure Python stdlib; full 4-minute track analysis must stay `< 1.0 s` under the 25% CPU cap and `< 40 MB` RAM.

#### Verification & Exit Criteria
- **Unit Tests (`tests/test_pipeline.py` — `MicroRhythmAudioTest`):**
  1. Synthetic 4/4 track (120 BPM kick on beats 1 & 3, high-mid snare burst on beats 2 & 4): verify `snares` detects ≥ 90% of synthetic snares within `±30 ms` and distinguishes them from kicks.
  2. Synthetic crescendo + 0.35 s silence gap + brickwall drop: verify `detect_risers_and_breaths` finds `riser_start`, `breath_start`, `breath_end`, and `drop` within `±50 ms`.
  3. Verify `pulse_envelope` returns exact length `round(duration * 24)` with values strictly in `[0.0, 1.0]` and peaks aligned to beat/drop frames.
  4. Verify backward compatibility: existing `analyze()` keys (`beats`, `bpm`, `kicks`, `downbeats`, `drops`) remain unchanged in format; all 64 existing tests pass.
- **Real-Audio Benchmark Test:** Run `audio.analyze()` on the audio tracks of `example_cyberpunk_love.mov`, `Under Pressure`, `Trance`, and `Family Ties`; verify pre-drop riser/breath before `0:15.0` in `example_cyberpunk_love` is detected within `±0.15 s` and snare/kick hits cover ≥ 80% of human cut points in `Under Pressure` and `Trance`.

---

### Phase 2 — Foreground-Element, Motif, Camera-Axis & Portal Perception

#### Creative Payoff
Gives the editor **eyes for cinematography and visual metaphors**: matching an orange flame ring into a red hoop (`Chicago`), glowing red chains into glowing red chains (`Under Pressure`), centered close-up eyes into centered eyes (`example_cyberpunk_love`, `Family Ties`), diagonal slashes into diagonal beams, zoom-in into zoom-in — AND automatically spotting **portal surfaces** (a screaming open mouth darkening the center of the frame, an expanding fire/white flash, or a sweeping foreground silhouette wipe) plus the **exact frame timestamp (`apex_t`)** of a kiss or impact!

#### Technical Design

1. **Schema-10 Local Motion & Foreground Geometry Scan (`src/editor/eye.py`, `src/editor/handles.py`):**
   - Bump `motion.json` from schema `9` → **`10`** (keep read-only graceful fallback for schema 9 when offline; update `docs/scan.md` and `docs/data-layout.md`).
   - Compute four ultra-fast pure-Python descriptors directly on the existing 64×36 RGB/luma proxy (zero extra FFmpeg passes!):
     1. **4×3 Spatial Foreground Silhouette & Color Grid (`fg_grid`):**
        - Partition the 64×36 foreground mask (`foreground()`) into 12 cells (4 columns × 3 rows).
        - For each cell, store compact quantized `(occ, hue_bin, sat_bin, luma_bin)` (packed as 12 small ints/bytes in JSON).
        - Allows O(1) spatial IoU + color-zone similarity between outgoing frame A and incoming frame B: a glowing orange shape in the right third matches another orange shape in the right third; centered eyes match centered eyes!
     2. **8-Bin Foreground Edge Orientation Histogram (`eoh`):**
        - Simple 3×3 Sobel (`gx`, `gy`) strictly on foreground mask pixels (`fg_fill` pixels only, skipping flat background and held cels!) quantized into 8 orientation bins (`0°..157.5°`), L1-normalized.
        - Matches diagonal blade slashes → diagonal energy beams, horizontal eye bands → horizontal eye bands, circular rings → circular rings!
     3. **Camera Z-Axis Zoom & Roll (`cam_zoom`, `cam_roll`) at ZERO extra block-search cost:**
        - `split_motion` ALREADY computes `(dx, dy)` for all 9 blocks `(bx, by) ∈ {0,1,2}²`!
        - Compute radial divergence of the 8 outer blocks relative to center `(1, 1)`:
          - `cam_zoom = mean( (bx-1)*dx + (by-1)*dy )` (positive = zoom-in / push-in; negative = zoom-out / pull-out!)
          - `cam_roll = mean( (bx-1)*dy - (by-1)*dx )` (positive = clockwise spin; negative = counter-clockwise spin!)
        - Store `zoom` and `roll` inside each sample's `camera` dict!
     4. **Portal & Occlusion Wipe Cue Detector (`handles.detect_portal_cues`):**
        - Scans every clip's 10 fps samples to flag genuine creative VFX windows:
          - **`dark_portal`** (e.g., David's screaming mouth, tunnel, eye pupil, dark doorway): a connected interior dark blob (`y < 18`, not touching all 4 borders initially) whose area grows monotonically over `0.4–1.4 s` from `3%..25%` up to `12%..65%` of the frame, with stable centroid `(cx, cy)` and high contrast surround (so dark fades-to-black are NEVER misclassified as portals!).
          - **`bright_portal`** (e.g., fire burst, energy explosion, glowing moon/flash): an expanding high-luma (`y > 215`) or high-warm-chroma region growing across the tail of a shot (`10% → 55%+`).
          - **`silhouette_wipe`**: a dark foreground mass sweeping across the frame horizontally or vertically (`cx` or `cy` crossing from one edge past center within `0.25–0.60 s`).
          - **`negative_space`**: shots with `≥ 45%` clean dark/uniform backdrop and a strong high-contrast foreground subject — prime candidates for `double_exposure` (`Trance` / `Chicago`)!
        - Save detected cues in `handles.json` (bump `HANDLES` schema `3 -> 4`, with backward-compatible fallback when absent).
2. **Schema-3 Vision Moment Logger (`src/editor/watch.py`, `src/editor/grok.py`):**
   - Bump `story.json` schema `2 -> 3` (accept schema 2 read-only offline).
   - Upgrade `watch_prompt` and `find_moment_prompt` to also return per moment:
     - `apex_t` *(seconds)*: the exact timestamp of the visual climax inside the moment (exact lips-touch frame for a kiss, exact fist-connect frame for a punch, exact eyes-snap-open frame!).
     - `motifs` *(list of canonical snake_case visual motifs)*: e.g., `eyes_closeup`, `mouth_open`, `hands_gesture`, `blade_arc`, `flame_fire`, `chains_ribbons`, `silhouette_moon`, `grin_smile`, `hair_whip`, `hud_screen`, `explosion_cloud`, `falling_drop`.
     - `camera_axis`: `zoom_in | zoom_out | pan_left | pan_right | tilt_up | tilt_down | spin | static`.
     - `portal_hint`: `dark_cavity | bright_blast | foreground_wipe | double_exposure_friendly | none` (+ optional description like `"screaming open mouth fills center"`).
   - Add a **high-density apex refinement helper** (`watch.pinpoint_apex`): for a clip's `must_include` climax anchor (e.g., the kiss clip), extract a fine `0.15 s`-spaced 16-frame contact sheet strictly across the 2.5 s moment window so `apex_t` is locked to `±0.08 s` (`±2` frames) accuracy!
3. **Foreground-Aware CLIP & Upgraded Flow Pair Cost (`src/editor/embed.py`, `src/editor/flow.py`):**
   - Change `flow.USE_CLIP` default from `False` to `"auto"`: automatically activates whenever `track["vectors"]` are present on disk (zero overhead if user hasn't run `encode_embeddings.py`, full visual power when they have!).
   - Upgrade `encode_embeddings.py` (`embed.json` schema 2, backward-compatible with schema 1) to optionally store a **foreground-focused center/bbox crop vector** alongside the full-frame CLIP vector so matching foreground elements don't get diluted by mismatched skies/backgrounds.
   - Upgrade `flow.pair_cost` / `_pair_metrics` to include:
     - `fg_shape_cost`: spatial `fg_grid` IoU + foreground dominant color agreement
     - `eoh_cost`: cosine distance of foreground 8-bin edge orientation histograms
     - `z_roll_cost`: agreement of `cam_zoom` (push-in → push-in!) and `cam_roll` (spin → spin!)
     - `motif_bonus`: strong reward (`-10` to `-18`) when outgoing & incoming segments share a high-specificity visual motif (`eyes_closeup`, `chains_ribbons`, `blade_arc`, `flame_fire`, `grin_smile`, `hands_gesture`) AND compatible scale/position!
     - `clip_match_bonus`: meaningful weight (`10 * (1 - sim)` with `-10` match-cut bonus when `sim >= 0.80`) when CLIP vectors exist.
     - Expose a clean **`match_cut_score` (`0..1`)** on every candidate join so Phase 4 knows when to preserve a crisp hard match cut vs. when to bridge with a whip/shake!

#### Resource Budget
- Cold scan overhead for `fg_grid` + `eoh` + `cam_zoom/roll` must stay **< 15% slower** than current schema-9 scan (well under 2.2 s per 50 s clip uncapped, O(1) streaming RAM).
- Warm beam search with precomputed segment descriptors stays `< 300 ms` on the 23-clip benchmark.

#### Verification & Exit Criteria
- **Unit Tests (`tests/test_pipeline.py` — `ForegroundFlowPerceptionTest`):**
  1. Synthetic 64×36 zoom-in sequence (expanding square) and CW rotation sequence: verify `split_motion` recovers positive `cam_zoom` for push-in, negative for pull-out, and correct sign for `cam_roll`.
  2. Synthetic foreground shape test: orange ring on right half vs. red-orange ring on right half scores dramatically lower `pair_cost` (and higher `match_cut_score`) than orange ring vs. blue horizontal bar on bottom!
  3. Synthetic diagonal slash (`45°`) vs. diagonal beam (`45°`) beats horizontal bar (`0°`) via `eoh`.
  4. Synthetic expanding dark center circle inside bright face (`dark_portal`) triggers `detect_portal_cues` with accurate `(cx, cy)` and `portal_score >= 0.70`, while a uniform fade-to-black returns `[]` (zero false positives!).
  5. Verify schema-9 `motion.json` and schema-2 `story.json` still load gracefully offline without crashing.
- **Benchmark Test:** On a mixed multi-clip test pool with motif-tagged segments (`eyes_closeup`, `flame_fire`, `blade_arc`), verify `flow.search` pairs matching foreground motifs ≥ 2× more frequently than baseline without increasing `scale_gap` violations.

---

### Phase 3 — Beat-Locked Continuous Velocity Engine & Intra-Shot Event Sync ("Kiss on the Beat")

#### Creative Payoff
Delivers the unmistakable **silky speed-ramping flow** of `Under Pressure` (`edge/mid = 1.50`), `RICK OWENS` (`1.54`), `Trance` (`1.29`), and `example_cyberpunk_love` (`1.41`) — AND guarantees that iconic moments (a kiss, sword clash, punch impact, or eye reveal) land **dead-on the target beat drop within `±1 frame` (`±42 ms`)**, with smooth slow-mo bloom and velocity-coupled motion blur!

#### Technical Design

1. **New Dedicated Velocity Engine (`src/editor/velocity.py`):**
   - Replaces coarse 4-step speed tables with a **continuous, strictly monotonic C1-smooth time-remapping spline** $S(t): [0, D_{\text{tl}}] \to [0, D_{\text{src}}]$ (cubic Hermite / eased Bézier segments) with instantaneous speed $v(t) = S'(t) \in [0.40, 3.50]$.
   - **Five Expressive Curve Generators:**
     1. **`whip_u_curve(slot_dur, target_avg, depth=0.45)`**: classic pro AMV U-curve — fast whip-in (`2.2x–3.0x` over first 15%) → silky slow-mo trough (`0.55x–0.75x` across middle 55%) → explosive whip-out (`2.2x–3.0x` over final 15%), analytically normalized so $\int_0^{D_{\text{tl}}} v(t)\,dt = D_{\text{src}}$ exactly!
     2. **`apex_lock_ramp(slot_dur, src_dur, src_apex, tl_apex, hold_speed=0.58)`** *(The "Kiss on the Beat" Solver)*:
        - Solves two joined monotonic C1 cubic Hermite spans:
          - Lead-in `[0 → tl_apex]` maps `[0 → src_apex]` (smoothly accelerating/gliding into the beat drop!)
          - Payoff `[tl_apex → slot_dur]` maps `[src_apex → src_dur]` (dropping immediately to dramatic slow-mo `0.50x–0.72x` right AT `tl_apex`, then optionally ramping out cleanly to the exit cut!)
        - Guarantees `|S(tl_apex) - src_apex| <= 0.02 s` (`≤ 0.5 frame`!) while clamping instantaneous speed inside `[0.42x, 3.20x]`.
        - If geometric constraints cannot be met without exceeding bounds, cleanly trims/shifts `src_in` within legal handles so the apex STILL locks dead-on the beat!
     3. **`beat_pulse_ramp(slot_dur, target_avg, internal_beat_offsets)`**: for 2.5–5.5 s continuous action ride-outs spanning 2–4 beats — modulates velocity cleanly into speed surges on each internal beat/kick and slight hang between hits (`Under Pressure` / `Family Ties` feel!).
     4. **`riser_accel(slot_dur, target_avg)`**: exponential acceleration `0.75x → 2.9x` riding a Phase 1 pre-drop riser straight into the drop cut!
     5. **`dramatic_slowmo_drop(slot_dur, target_avg, drop_offset)`**: brisk `1.45x` entry decelerating smoothly into a `0.50x` lush slow-mo bloom right on the beat drop (ideal for emotional/romantic payoffs!).
   - **High-Resolution FFmpeg `setpts` Compiler (`velocity.compile_setpts`):**
     - Samples the continuous spline at `K = 12–20` adaptive breakpoints (finer where curvature is high) into a single-pass monotonic `setpts` expression, eliminating the audible/visible "gear-shift stair-step" of 4-segment tables!
     - Exact inverse lookup `tl_time_for_src(src_t)` and headroom check `source_seconds(curve)` guarantee zero source overruns or tail cloning artifacts.
   - **DaVinci Resolve XML Spline Export (`velocity.resolve_keyframes`):**
     - Exports `K` clean `(tl_frame, src_frame)` keyframes to `src/resolve/xml.py`'s `Time Remap` (`timeremap` / `graphdict`) filter so Resolve 18.6 imports the exact smooth speed-ramp curve!
2. **Fluid Slow-Mo & Speed-Coupled Shutter Motion Blur (`src/editor/render.py`, `src/editor/looks.py`):**
   - **No more stuttery slow-mo:** Whenever a shot's velocity curve dips below `0.82x` for `>= 0.25 s`, enable lightweight frame blending (`minterpolate=fps=24:mi_mode=blend`, O(1) RAM, fast on 2 threads!) — with an optional CLI/setting `slowmo_quality="optical"` that applies bounded `minterpolate=fps=24:mi_mode=mci:mc_mode=aobmc:me_mode=bidir` strictly on the short slow-mo sub-clip (clamped to `<= 2.5 s` to protect the 2 GB RAM cap).
   - **Pro RSMB-style fast-ramp motion blur:** Whenever instantaneous speed exceeds `1.60x` (e.g., first/last 4–6 frames of a `whip_u_curve` or `riser_accel`), apply localized frame-blended shutter trail (`tmix=frames=3:weights='1 2 1'` enabled strictly on those high-velocity frame ranges!) so fast speed-ramps smear like butter instead of flickering!
3. **Planner Upgrades (`src/editor/flow.py`, `src/editor/director.py`):**
   - **Fix the Emotional Climax Sync Bug:** Remove the restriction in `flow.py:988` & `director.py:1135` that blocked beat-syncing on emotional anchors! Instead, when an anchor has `apex_t` (e.g., the kiss contact!), `flow.search` explicitly aligns `state_t + tl_apex == climax["peak_at"]` using `velocity.apex_lock_ramp`, locking the kiss to the drop beat while letting the kiss itself breathe in lush `0.60x–0.85x` slow-motion!
   - **Snap More Cuts Tightly to Beats/Snares:** Expand `_build_snap_targets` to include Phase 1 `snares`, `risers`, and `sub_beats` (in `flurry` / rapid montage windows), tightening snap tolerance so beat-driven styles achieve `60%–75%` of cuts within `±60 ms` of a rhythmic hit (matching `Under Pressure` / `Trance` / `Family Ties`) while preserving "flow first" when a hero sakuga move needs to finish!
   - **Rapid Motif-Montage Mode:** In `flurry` or pre-drop snare bursts, allow curated `0.38–0.70 s` snare-locked runs ONLY when consecutive shots have high `match_cut_score >= 0.72` (e.g. eye → eye → eye) so micro-cuts feel intentional and electric instead of noisy spam!

#### Resource Budget
- `velocity.py` spline solving: `< 0.2 ms` per shot (pure stdlib math).
- `minterpolate=mi_mode=blend` + localized `tmix` adds `< 15%` to single-shot encode time and `< 80 MB` peak RAM (tested under `limits.py`).

#### Verification & Exit Criteria
- **Unit Tests (`tests/test_pipeline.py` — `VelocityEngineTest`):**
  1. Monotonicity & integral conservation across all 5 curve types: verify `S(0) == 0`, `|S(slot_dur) - src_dur| < 0.005 s`, strictly increasing `S(t)`, and `min_v >= 0.40`, `max_v <= 3.50`.
  2. **`apex_lock_ramp` Accuracy Test:** Given a 3.2 s clip with kiss `apex_t = 1.15 s` and beat drop at `tl_apex = 1.60 s` inside a 3.0 s slot, verify `|S(1.60) - 1.15| <= 0.02 s` (`≤ 0.5 frame`) AND instantaneous speed at `tl_apex` is slow-mo (`<= 0.78x`)!
  3. Verify `compile_setpts` evaluates monotonically at 24 fps over synthetic timestamps and never overruns clip headroom.
  4. Verify `resolve_keyframes` produces valid strictly increasing FCP7 XML `<keyframe>` nodes under `timeremap/graphdict`.
- **Real-FFmpeg Smoke Test:** Render a 3 s synthetic moving-bar test clip through `whip_u_curve` and `apex_lock_ramp` via `media.ffmpeg_run`; verify exact 72 output frames, frame-diff `edge/mid >= 1.35`, and the synthetic apex marker lands on the exact target frame `±1 frame`!

---

### Phase 4 — Real Physics-Based Transitions & Procedural Camera Motion Rig

#### Creative Payoff
Eliminates every cheap-looking placeholder transition in the rendered MP4 (`fade` pretending to be a whip, PowerPoint `radial` clock-wipe pretending to be a spin, `pixelize` pretending to be a glitch) and adds the **damped Camera Shake Transitions** seen right after the kiss drop in `example_cyberpunk_love.mov`, **mirrored-edge exponential whips & whip-zooms** from `Family Ties` and `Under Pressure`, **optical halation flashes**, and **subtle handheld camera life** on held/slow shots!

#### Technical Design

1. **Localized Overlap Micro-Bridge Renderer (`src/editor/transitions.py` [new], `src/editor/render.py`):**
   - **Why `xfade` failed us:** FFmpeg's stock `xfade` cannot do mirrored-edge exponential pan/zoom/rotate/camera-shake across a cut.
   - **O(N) Fast & O(1)-RAM Architecture:**
     - Keep `render_shot` fast and clean for the untouched body of every shot.
     - For any stylized join (`whip_*`, `cam_shake_*`, `whip_zoom_*`, `spin_*`, `optical_flash`, `rgb_split`, `glitch_tear`, `warm_leak`, `neon_leak`), render **ONLY the tiny 6–14 frame (`0.25–0.58 s`) overlap bridge** (`_bridge_NNN.mp4`) using a dedicated 2-input `filter_complex` graph in `transitions.py`, trim the overlapping frames from the adjacent shot bodies (or render body `[body_start .. body_end]` directly), and concatenate `[shot_0_body, bridge_1, shot_1_body, bridge_2, ...]` with `-f concat -safe 0 -c copy`!
     - **Huge win:** Every single transition renders in **~0.3–0.6 seconds** with `< 350 MB` peak RAM, total render time stays strictly **O(N)**, and hard cuts stay **zero re-encode**!
2. **Real Optical Transition Library (`src/editor/transitions.py` & mirrored in `src/resolve/presets.py`):**
   - **Helper — Mirrored Edge Padding (Motion Tile):** Before translating, zooming out, shaking, or rotating, reflect-pad each frame cleanly (using FFmpeg's `split` + `hflip`/`vflip` or `crop`+`scale` overscan `1.16x` / mirror-tile pad) so **black border edges NEVER appear** during aggressive whips, spins, or camera shakes!
   - **1. Damped Camera Shake Transitions (`cam_shake_hard`, `cam_shake_soft`, `cam_shake_hit`):**
     - **Outgoing tail (last 3 frames before cut):** anticipation micro-zoom (`1.0 → 1.06`) + rising X/Y jolt + slight directional blur.
     - **Cut frame (frame 0 of incoming shot):** peak multi-frequency damped spring displacement:
       $$x(k) = A_x \cdot e^{-\lambda k} \cdot (\sin(2.4 k) + 0.45\sin(5.1 k + 0.7))$$
       $$y(k) = A_y \cdot e^{-\lambda k} \cdot (\cos(2.9 k) + 0.4\sin(6.3 k))$$
       $$\theta(k) = A_\theta \cdot e^{-\lambda k} \cdot \sin(3.1 k)$$
       $$z(k) = 1.0 + A_z \cdot e^{-1.4\lambda k}$$
       plus velocity-coupled directional `gblur` decaying to zero over 6–9 frames (`cam_shake_hard` for beat drops/impacts, `cam_shake_soft` for emotional drops like `example_cyberpunk_love.mov`!).
   - **2. True Mirrored-Edge Exponential Whip Pan (`whip_left`, `whip_right`, `whip_up`, `whip_down`):**
     - Outgoing shot accelerates exponentially along axis (`0 → ±0.42W`) with rising `gblur(sigma 0 → 36)`; at midpoint frame, crossfades across 2 frames into incoming shot decelerating exponentially (`∓0.42W → 0`) with falling `gblur(36 → 0)`!
   - **3. True Exponential Whip Zoom (`whip_zoom_in`, `whip_zoom_out`, `zoom_through`):**
     - Outgoing shot Expo-zooms (`1.0 → 1.75` for zoom-in; `1.0 → 0.65` with mirror-tile for zoom-out) + blur burst → incoming shot enters zoomed (`0.68 → 1.0` or `1.65 → 1.0`) with cubic overshoot settle!
   - **4. True Rotational Whip Spin (`spin_cw`, `spin_ccw`):**
     - Mirrored-edge overscan + Expo-eased `rotate` (`0° → ±35°` on outgoing, `∓35° → 0°` on incoming) + tangential blur — permanently replacing the PowerPoint `radial` wipe!
   - **5. True Optical Halation Flash & Light Leak (`optical_flash`, `warm_leak`, `neon_leak`):**
     - Extract bright highlights → strong `gblur` → `blend=all_mode=screen` bloom ramp (peaking on cut frame, decaying cleanly over 4–6 frames) + subtle warm amber or cyberpunk magenta-cyan color wash — replacing flat `fadewhite`!
   - **6. True Chromatic Glitch / Film-Gate Tear (`rgb_split`, `glitch_tear`):**
     - Peak-frame `rgbashift` (`±14 px` horizontal, `±4 px` vertical) + horizontal scan-jitter + brief contrast snap — permanently replacing `pixelize`!
   - **7. Smooth Cinema Dissolves (`dissolve`, `fast_dissolve`, `blur_dissolve`):** Kept crisp (3–7 frames) for true emotional bridges and scale-jump softeners.
3. **Procedural Organic Camera Motion Rig (`looks.py`):**
   - Add subtle, edge-safe continuous shot-level motion accents so held anime cels never feel like dead PowerPoint slides:
     - `handheld_drift`: very gentle organic low-frequency float (`±0.6%` X/Y, `1.03x` overscan, slow sinusoidal irrational-ratio drift)
     - `beat_breathe`: subtle `1.00 → 1.035 → 1.00` zoom pulse triggered on downbeats/kicks inside sustained shots (driven by Phase 1 `pulse_envelope`!)
     - `slow_push` / `slow_pull`: upgraded smooth cubic zoom-in/out centered on foreground subject `(fg_cx, fg_cy)` instead of blindly zooming into dead center `(0.5, 0.5)`!
4. **Physics- & Motif-Driven Transition Choreography (`src/editor/director.py`):**
   - **Eliminate `index % 4` / `index % 6` modulo cycling** in `pick_join()` and `dress()`.
   - Replace with a deterministic **Transition Choreographer** scoring every candidate transition by:
     - `match_cut_score >= 0.72` → crisp `match` (hard cut! Optionally paired with `cam_shake_soft` or `zoom_settle` if on a drop!)
     - Strong camera Z-axis (`cam_zoom > 0` on both sides) → `whip_zoom_in` / `zoom_through`
     - Strong camera roll (`cam_roll` agrees) → `spin_cw` / `spin_ccw`
     - Strong directional subject/camera travel (`|dx| > |dy|` or opposed velocity) → matching directional `whip_*`
     - Macro beat drop or climax hit → `cam_shake_hard` (action) or `cam_shake_soft` + `optical_flash` / `neon_leak` (emotional/romantic)
     - Scale jump or sudden stop onto held frame → `blur_dissolve` or `dissolve`
     - Variety memory penalty (no identical heavy transition within 3 joins, enforcing clean visual rhythm!).
5. **Resolve 18.6 Fusion Presets (`src/resolve/presets.py`):**
   - Add `AEP Camera Shake Hard.setting`, `AEP Camera Shake Soft.setting`, `AEP Optical Flash.setting`, `AEP Neon Leak.setting`, `AEP Handheld Drift.setting`, and upgrade `AEP Whip*`, `AEP Spin*`, and `AEP Glitch` macros to match the new FFmpeg optics 1:1.

#### Resource Budget
- Rendering a 10-frame bridge at 1080p24 takes `~0.35–0.60 s` and `< 400 MB` RAM; total 30-second edit with 12 stylized joins renders in `< 25 s` under the 25% CPU / 2 GB RAM cap.

#### Verification & Exit Criteria
- **Unit Tests (`tests/test_pipeline.py` — `TransitionPhysicsTest`):**
  1. Verify every stylized transition name compiles a valid FFmpeg filter graph with **zero** `xfade=radial` and **zero** `xfade=pixelize` fallbacks.
  2. Verify mirrored-edge overscan bounds mathematically guarantee no out-of-frame black margins at max shake/whip/spin amplitude.
  3. Verify Transition Choreographer selects: `match` on high `match_cut_score`, `whip_zoom_in` on matching positive `cam_zoom`, `spin_cw` on matching CW `cam_roll`, `cam_shake_soft` on emotional drop, and never uses raw `index % N` cycling.
  4. Verify all new `.setting` presets generate valid Fusion `GroupOperator` syntax with `Edges = Input { Value = 3, }` (Mirror).
- **Real-FFmpeg Visual/Pixel Smoke Tests:**
  1. Render 2 synthetic colored-grid clips across `cam_shake_hard`, `whip_left`, `whip_zoom_in`, `spin_cw`, and `optical_flash`; verify exact frame count (`len_a + len_b`), zero pure-black border edge pixels on the peak displacement frame, and non-zero lateral/rotational pixel shift on the bridge midpoint!

---

### Phase 5 — Multi-Layer Compositing, Luma-Key Portals & Creative VFX Set-Pieces

#### Creative Payoff
Directly unlocks the most jaw-dropping creative signature in `example_cyberpunk_love.mov` (**luma-keying David's screaming open mouth so the camera flows straight through into the next shot!**) AND the haunting **double-exposure overlays** from `Trance` and `Chicago` AND the **fire/flash luma bleeds** and **silhouette occlusion wipes** from `Chicago`, `Family Ties`, and `Under Pressure` — both baked into `edit.mp4` AND cleanly editable across **V1 + V2** tracks in DaVinci Resolve 18.6!

#### Technical Design

1. **Multi-Layer Timeline Schema Extension (`src/editor/edit.py`, `director.py`, `cuts.json`):**
   - Extend shot/join records with an optional `composite` dict (backward-compatible; `None` = normal V1 join):
     ```json
     {
       "kind": "luma_portal_dark",
       "overlap_s": 1.15,
       "anchor_xy": [0.51, 0.56],
       "threshold_start": 0.06,
       "threshold_end": 0.42,
       "softness": 0.14,
       "zoom_out_end": 2.45,
       "zoom_in_start": 1.14,
       "blend_mode": "normal",
       "reason": "Expanding dark cavity at outgoing tail (portal_score=0.84)"
     }
     ```
   - Supported `composite.kind` primitives:
     1. **`luma_portal_dark` (Mouth / Shadow / Pupil / Doorway Flow-Through):**
        - **Layering:** Outgoing Clip A sits on **`V2` (top)**; incoming Clip B sits underneath on **`V1` (bottom)** during the `0.7–1.4 s` overlap.
        - **Optics:**
          - Outgoing Clip A zooms smoothly (`1.0 → 2.3–2.8x`, Expo ease-in) directly toward the detected dark-cavity center `anchor_xy = (cx, cy)` (from Phase 2's `dark_portal` detector!).
          - FFmpeg `lumakey` (ramping dark threshold cleanly via animated luma matte / `geq`-free lightweight `curves` + `gblur` feather + `alphamerge`!) keys the dark cavity transparent so Clip B shines through inside the mouth/pupil/shadow and expands until it fills 100% of the screen, with a soft 3-frame fade of the remaining outer rim!
          - Incoming Clip B gently settles (`1.14x → 1.0x`) underneath with subtle pre-entry exposure match so the emergence feels 3D and seamless!
     2. **`luma_portal_bright` (Fire / Explosion / White-Flash Bleed-Through):**
        - Same V2-over-V1 architecture with inverted luma key (keying high-luma / fiery regions of Clip A transparent via bright-pass `curves` + `gblur` feather + `alphamerge`) so Clip B erupts through the fire/flash!
     3. **`double_exposure` (`screen_bleed` / `ghost_echo`):**
        - Overlaps Clip B over Clip A on **`V2`** for `0.6–1.3 s` using `blend=all_mode=screen` (or `addition` with capped highlight gain) driven by a smooth sine/cubic opacity ramp (`0.0 → 0.70 → 1.0`) plus gentle opposing parallax drift (`+1.5%` vs `-1.5%`), recreating `Trance` (0:23–0:24) and `Chicago` (0:06)!
     4. **`silhouette_wipe`:**
        - Triggered when Phase 2 detects a sweeping dark foreground silhouette (`hand`, `pillar`, `hair`, `cloak`) crossing the frame: builds a feathered directional wipe + luma occlusion matte revealing Clip B cleanly behind the foreground pass-by (`Trance` 0:28–0:30)!
     5. **`echo_burst` (Optional Impact Accent):**
        - Brief 4–6 frame ghosted motion echo (`tblend` / damped frame-trail) on a single high-energy sakuga drop hit.
2. **Bounded Overlap Compositor (`src/editor/compositor.py` [new], `src/editor/render.py`):**
   - Renders ONLY the `0.5–1.5 s` multi-layer overlap window (`_comp_NNN.mp4`) using a bounded 2-input FFmpeg graph through `media.ffmpeg_run`, then seamlessly stitches `[shot_A_pre_body, _comp_NNN.mp4, shot_B_post_body]` with `-f concat -safe 0 -c copy`!
   - **Zero timeline-length drift:** Exact frame accounting ensures `shot_A` and `shot_B` overlap by `overlap_frames` while keeping the downstream timeline beat timestamps locked to the exact frame!
   - **Headroom & Safety Guards:** Never enables a composite if either Clip A lacks tail headroom or Clip B lacks head headroom; gracefully degrades to a Phase 4 transition (`whip_zoom_in` or `blur_dissolve`) if headroom is short.
3. **Earned Eligibility & Strict Budget:**
   - `luma_portal_dark` / `luma_portal_bright` / `silhouette_wipe`: ONLY eligible when Phase 2's portal detector or Vision Director confirms a real portal surface (`portal_score >= 0.65`) at the outgoing tail!
   - `double_exposure`: ONLY eligible when outgoing/incoming clips have high `negative_space` compatibility or an explicit emotional/memory narrative link in the brief!
   - Strict cap: **at most 1–2 multi-layer VFX set-pieces per 30 seconds** (never spammed!).
4. **Multi-Track DaVinci Resolve 18.6 XML & Fusion Presets (`src/resolve/xml.py`, `src/resolve/presets.py`):**
   - Upgrade `src/resolve/xml.py` to emit **multiple `<track>` elements inside `<video>`**:
     - **Track `V1`:** primary sequence (incoming Clip B starts early by `overlap_frames` underneath `V2`!).
     - **Track `V2`:** outgoing portal / double-exposure overlap clip aligned at exact timeline frames, carrying FCP7 `<compositeMode>` (`screen` / `add` / `normal`), Basic Motion `scale` & `center` keyframes aimed at `anchor_xy`, opacity keyframes, and a clear `<comment>` naming the matching Fusion effect!
   - Add Resolve 18.6 Fusion `.setting` effects in `src/resolve/presets.py`:
     - `AEP Luma Portal Dark.setting` (`LumaKeyer` with animated `Low`/`High` + `SoftEdge` + `Transform` zoom toward portal!)
     - `AEP Luma Portal Bright.setting` (inverted `LumaKeyer` + `SoftGlow`!)
     - `AEP Double Exposure.setting` (`Merge` Screen/Add + `AnimCurves` opacity ramp!)

#### Resource Budget
- A 1.2 s 1080p24 composite bridge (29 frames) renders in `~1.0–1.8 s` and `< 450 MB` RAM — completely within the 2 GB Job RAM cap!

#### Verification & Exit Criteria
- **Unit Tests (`tests/test_pipeline.py` — `MultiLayerCompositorTest`):**
  1. Verify exact timeline frame-conservation math: adding a 24-frame `luma_portal_dark` or `double_exposure` overlap leaves total sequence duration and every downstream shot's timeline beat start frame unchanged (`delta == 0 frames`).
  2. Verify portal eligibility guard: a clip without a detected portal (`portal_score < 0.65`) is NEVER assigned `luma_portal_dark` or `luma_portal_bright`; cap enforces `<= 2` multi-layer composites per 30 s.
  3. Verify `src/resolve/xml.py` emits valid multi-track FCP7 XML with both `V1` and `V2` `<track>` elements, valid `<clipitem>` overlap frames, `<compositeMode>`, and keyframes; single-track edits (no composites) still emit clean `V1`-only XML!
  4. Verify new Fusion `.setting` files (`AEP Luma Portal Dark`, `AEP Luma Portal Bright`, `AEP Double Exposure`) generate valid `LumaKeyer` / `Merge` syntax.
- **Real-FFmpeg Pixel Proof Test:**
  1. Synthesize Clip A (bright white frame with an expanding pure-black circle in the center, mimicking an open mouth!) and Clip B (solid bright magenta frame).
  2. Render `luma_portal_dark` through `compositor.py` + `media.ffmpeg_run`.
  3. Inspect rendered frames: verify at the midpoint frame, the **center pixels are magenta (Clip B visible through the dark portal!)** while the **outer frame pixels remain white (Clip A framing the portal!)**, and by the final frame the entire image smoothly transitions to 100% Clip B!
  4. Synthesize `double_exposure` (`screen` blend) between red-left Clip A and blue-right Clip B; verify midpoint frame preserves both red and blue channels simultaneously without clipping!

---

### Phase 6 — Cohesive Adjustment Clip Finishing Layer ("The Filter") & Cinema Polish

#### Creative Payoff
Gives every AnimeEditor+ export the **expensive, glossy, theater-grade visual cohesion** of `example_cyberpunk_love.mov` (neon halation adjustment clip) and all 5 `inspiration/` edits (`Under Pressure`, `Trance`, `Chicago`, `RICK OWENS`, `Family Ties`) — automatically unifying raw clips from different anime into one cinematic visual world, with optional dynamic 2.35:1 cinema bars and subtle beat-reactive highlight breathing!

#### Technical Design

1. **Stage A — Per-Shot Pre-Normalization (`src/editor/finishing.py` [new]):**
   - Compute per-clip luminance quantiles (from cached schema-10 `motion.json` stats — zero extra decode!): mean luma, contrast, and color cast.
   - Generate a gentle per-shot pre-normalization filter (`eq` gamma/brightness + mild saturation normalization) so an overly dark or washed-out anime clip smoothly matches the rest of the edit **before** entering the global Adjustment Clip grade (replacing the narrow RGB-only `color_pull` hack!).
2. **Stage B — Multi-Node Adjustment Clip Look Engine (`ADJUSTMENT_LOOKS` in `src/editor/finishing.py` & `looks.py`):**
   - Replaces flat `colorbalance + eq` grades with a real cinema finishing pipeline:
     - **Highlight Halation / Bloom Node:** `split[main][hi]; [hi]eq=brightness=-0.55:contrast=2.4,gblur=sigma=18,colorbalance=<tint>[glow]; [main][glow]blend=all_mode=screen:all_opacity=<0.25..0.50>` — makes neon signs, fire, eyes, blades, and moons glow like pro After Effects / Resolve Glow!
     - **Filmic S-Curve & Split Toning (`curves` + `colorbalance`):** deep rich shadows without crushing lineart, clean midtone skin preservation, stylized highlight roll-off.
     - **Lineart Clarity & Fine Organic Grain (`unsharp` + subtle `noise=alls=4:allf=t+u`):** sharpens anime linework cleanly while breaking up H.264 banding!
     - **Subtle Cinema Vignette (`vignette`):** frames focal energy toward center without heavy dark corners.
   - **Curated Adjustment Clip Presets (plus upgraded legacy names):**
     1. `cyberpunk_neon` *(inspired by `example_cyberpunk_love.mov`)*: magenta-cyan highlight halation bloom, deep obsidian shadows, vivid neon saturation, subtle edge prism clarity.
     2. `cinema_halation` *(inspired by `Under Pressure` & `Chicago`)*: warm amber-orange halation on fire/sky highlights, deep contrast S-curve, subtle vignette, fine film grain.
     3. `dark_trance` *(inspired by `Trance` & `RICK OWENS`)*: moody cool-teal shadows + crisp crimson/white highlight glow, punchy micro-contrast, fine grain.
     4. `dream_romance`: soft warm pastel bloom, gently lifted shadows, creamy skin highlights, delicate glow.
     5. Upgraded `ember`, `ink`, `heat`, `night`, `bloom`: retain exact existing style-to-look defaults and character while upgrading each with real bloom/S-curve finishing!
3. **Stage C — Beat-Reactive Glow Pulse & Dynamic Cinema Letterbox (`finishing.py`):**
   - **Beat-Reactive Subtle Pulse:** Uses Phase 1's drop & downbeat timestamps to apply a delicate 3-frame exposure/contrast breathe (`+0.04..0.08` lift decaying over 3 frames) right on macro drops and climax beats!
   - **Dynamic Cinema Aspect Framing (`framing`: `auto | full | cinema_235 | dynamic`):**
     - `full`: native 16:9 (1920×1080).
     - `cinema_235`: crisp 2.35:1 cinema bars (`132 px` top/bottom `drawbox`, matching `Under Pressure`).
     - `dynamic`: bars smoothly animate across phrase boundaries (e.g., tightening to `132 px` during `build`/`breather` tension, breathing open to `0–64 px` on the climax drop — matching `Trance` and `Chicago`!).
   - **Single Linear Finishing Pass (`render.py`):**
     - Apply per-shot normalization during `render_shot`, concat all bodies + Phase 4 micro-bridges + Phase 5 V2 composites via `-c copy` into `_master_raw.mp4`, then run **ONE clean linear Adjustment Clip pass** (`finishing.apply_adjustment_pass`) to write `picture.mp4`!
     - **Why this is huge:** Transitions and V2 composites get graded *together* with the footage under the exact same halation, grain, vignette, and letterbox — just like a real DaVinci Resolve Adjustment Clip on `V3`! And it runs in a single linear O(N) pass well inside the 2 GB RAM cap!
4. **Resolve 18.6 `V3` Adjustment Track & Fusion Macros (`src/resolve/presets.py`, `src/resolve/xml.py`):**
   - Add Fusion Adjustment `.setting` macros using native Resolve 18.6 `SoftGlow` + `ColorCorrector`/`BrightnessContrast` + `FilmGrain` + `RectangleMask` letterbox:
     - `AEP Cyberpunk Neon.setting`, `AEP Cinema Halation.setting`, `AEP Dark Trance.setting`, `AEP Dream Romance.setting`, `AEP Dynamic Letterbox.setting`.
   - Emit a `V3` Adjustment/Look metadata track (and sequence markers at phrase/framing changes) in `AnimeEditorPlus.xml` so the Resolve editor immediately sees which Adjustment Clip preset and framing keyframes apply!
5. **Minimal, Clean UI & CLI Controls (`src/app/index.html`, `src/app/app.js`, `run.py`, `build_project.py`):**
   - Add three unobtrusive optional selectors (all defaulting to `auto` so existing 1-click workflow stays effortless!):
     - **Look / Filter:** `Auto (from mood/style)`, `Cyberpunk Neon`, `Cinema Halation`, `Dark Trance`, `Dream Romance`, `Ember`, `Ink`, `Heat`, `Night`, `Bloom`, `Native (None)`.
     - **Framing:** `Auto`, `Full 16:9`, `Cinema 2.35:1`, `Dynamic Bars`.
     - **FX Intensity:** `Subtle`, `Balanced` *(default)*, `Bold`.

#### Resource Budget
- Single linear Adjustment Clip finishing pass on a 30 s 1080p24 master: `~8–14 s` under 25% CPU / 2 threads, `< 500 MB` peak RAM (`split` + single `gblur` + `blend=screen`).

#### Verification & Exit Criteria
- **Unit Tests (`tests/test_pipeline.py`, `tests/interface.test.js`, `tests/test_companion.py`):**
  1. Verify every `ADJUSTMENT_LOOKS` entry builds a valid FFmpeg `filter_complex` string with balanced pad labels `[main]`, `[glow]`, `[out]` and no unescaped commas/quotes.
  2. Verify `shot_normalize_filter` narrows luma/contrast disparity between synthetic dark (`y=25`) and bright (`y=200`) clips without clipping to 0 or 255.
  3. Verify `dynamic` letterbox framing generates valid bar-height keyframes synchronized to phrase/climax timestamps.
  4. Verify UI/server contract tests pass with new optional `look`, `framing`, and `fx_intensity` options (and preserve full backward compatibility when omitted!).
  5. Verify all new Resolve Fusion Adjustment `.setting` presets generate valid `SoftGlow` / `BrightnessContrast` graphs.
- **Real-FFmpeg Visual/Pixel Smoke Test:**
  1. Render a synthetic dark scene containing a bright neon circle through `cyberpunk_neon` and `cinema_halation` via `media.ffmpeg_run`: verify bright pixels create a measurable **halo bloom** (`luma > 15` in a 10 px ring outside the original circle boundary!) while preserving deep blacks far from the circle.
  2. Verify `cinema_235` outputs pure black (`y <= 2`) in the top/bottom 132 rows and active picture in the center 816 rows.

---

### Phase 7 — Creative Director Ingenuity Brain, Set-Piece Planning & Aesthetic Self-Critique Loop

#### Creative Payoff
This is the capstone that elevates AnimeEditor+ **beyond rigid rules AND beyond imitating any single human edit**. Instead of following a fixed template, the editor acts like an inventive human director: looking at *this specific song* and *these specific clips*, inventing **1–3 bespoke creative set-pieces**, spotting visual/lyrical metaphors, designing a cohesive look & rhythm arc, scoring its own draft cut against concrete aesthetic criteria, and **self-polishing weak spots before final render**!

#### Technical Design

1. **Creative Treatment Planner (`grok.plan_treatment` + Deterministic Offline `director.local_treatment`):**
   - Runs right after `plan_brief` (combined into the single brief/treatment call when online — **zero extra API round-trip latency!**) and always has a strong deterministic offline counterpart (`local_treatment`) when `--no-director` or no API key is used.
   - **Inputs:** Song phrases, drops, risers, breath-silence pockets, climax peak, clip schema-3 moments (with `motifs`, `apex_t`, `camera_axis`), AND Phase 2's verified `portal_cues` and top foreground-match pairs!
   - **Creative Treatment Output JSON:**
     ```json
     {
       "look": "cyberpunk_neon",
       "framing": "dynamic",
       "velocity_style": "expressive_u_curve",
       "camera_rig": "handheld_drift",
       "set_pieces": [
         {
           "kind": "metaphor_insert",
           "at_phrase": 1,
           "moment_key": "c3:m2",
           "why": "Engine start button amplifies lyrical build before rooftop reveal"
         },
         {
           "kind": "breath_before_drop",
           "at_time": 14.4,
           "duration": 0.55,
           "why": "Hold tense lean-in during vocal breath before explosive drop"
         },
         {
           "kind": "apex_beat_lock",
           "moment_key": "c1:m7",
           "target_beat": 15.0,
           "entry_fx": "cam_shake_soft",
           "why": "Lock moon-silhouette kiss dead-on the 'BABY!' drop"
         },
         {
           "kind": "luma_portal_dark",
           "from_moment": "c4:m5",
           "to_moment": "c6:m1",
           "why": "Flow straight through screaming open mouth into dark cyberpsycho reveal"
         }
       ],
       "act_choreography": [
         {"act": 0, "transitions": ["dissolve", "blur_dissolve"], "speed_feel": "gentle"},
         {"act": 1, "transitions": ["whip_zoom_in", "cut"], "speed_feel": "riser_accel"},
         {"act": 2, "transitions": ["cam_shake_soft", "match"], "speed_feel": "apex_lock_slowmo"},
         {"act": 3, "transitions": ["luma_portal_dark", "optical_flash"], "speed_feel": "dramatic"}
       ]
     }
     ```
   - **Six Inventive Set-Piece Archetypes the Director Can Compose:**
     1. `luma_portal_dark` / `luma_portal_bright` *(verified by Phase 2 portal cues!)*
     2. `motif_montage` *(3–4 rapid snare-locked cuts sharing a motif like `eyes_closeup`, `hands_gesture`, or `blade_arc`!)*
     3. `apex_beat_lock` *(locks `apex_t` ±1 frame onto the macro drop via Phase 3 `apex_lock_ramp`!)*
     4. `double_exposure_bridge` *(V2 screen/add emotional memory bleed via Phase 5!)*
     5. `breath_before_drop` *(deliberate tense hold / slow zoom-in across a Phase 1 pre-drop silence pocket before exploding on the drop!)*
     6. `metaphor_insert` *(short symbolic insert shot—HUD, clock, moon, trigger, eye blink—placed at a narrative build inflection point!)*
   - **Validation Guard:** Every proposed set-piece is validated against real clip data (verified moment keys, verified portal cue score ≥ 0.65, sufficient source headroom) so the model can NEVER hallucinate broken timestamps or impossible portals!
2. **Aesthetic Quality Scorecard (`src/editor/judge.py` — `score_aesthetics`):**
   - Evaluates any candidate plan **BEFORE rendering the full 1080p MP4** (instant local scoring + optional fast join-strip vision check when online!) across 5 transparent 0–20 sub-scores (total **0–100**):
     1. **Rhythmic & Apex Precision (0–20):** % of cuts within `±60 ms` of beat/snare/kick, drop-boundary lock accuracy, and climax `apex_t` frame error (`<= 1 frame` = full score).
     2. **Foreground & Motion Flow (0–20):** Mean upgraded `pair_cost` quality, count of genuine high-confidence foreground/motif match cuts, absence of unmasked `scale_gap` or dead stops.
     3. **Velocity Dynamism & Fluidity (0–20):** Healthy intra-shot `edge/mid` ratio (`1.25–1.65` for flow/action; `1.10–1.45` for emotional), contrast between fast bursts and sustained hero moments, zero headroom/stutter violations.
     4. **Creative Ingenuity & Transition Craft (0–20):** Earned signature set-piece(s) executed cleanly, transition variety (zero lazy repetition), physics-aligned whips/shakes/portals.
     5. **Narrative Cohesion & Visual Unity (0–20):** Director-note adherence, zero forbidden/repeated spans, smooth per-shot exposure/luma progression across joins.
3. **Bounded Pre-Render Critique & Self-Polish Loop (`director.polish_plan`):**
   - After `flow.search` + `dress` produces the initial draft plan, run `judge.score_aesthetics(plan, ...)`.
   - If total score `< 82` OR any sub-score `< 13` OR a specific defect is flagged (e.g., worst-scoring join, off-beat drop, flat velocity stretch, unused high-confidence portal opportunity, or vision judge flagging a jarring cut):
     - Execute **at most 1–2 targeted local surgical repairs** (strictly bounded, deterministic convergence, **never overrides explicit director-note anchors!**):
       - Re-solve an off-beat cut or apex using `velocity.apex_lock_ramp` / tighter beat snap.
       - Swap the single weakest non-anchor join with the next-best beam/segment candidate that improves `pair_cost` / foreground match.
       - Upgrade a flat/repetitive transition to a physics-matched whip, camera shake, or verified portal/double-exposure.
       - Keep the polished plan **ONLY if** its Aesthetic Scorecard strictly improves (`after.total > before.total`) and introduces zero technical `inspect_plan` issues!
4. **Transparent Creative Report (`cuts.json` + `director.json` + UI Done Summary):**
   - Record the full `treatment`, executed `set_pieces`, per-shot `velocity_curve` & `apex_error_ms`, `composite` spec, `adjustment_look`, and `aesthetic_scorecard` (before & after polish!) in `cuts.json` and `director.json`.
   - Show a crisp 1-line creative badge summary in the UI when done (e.g., `30s · 16 shots · Aesthetic 89/100 · Cyberpunk Neon · Set-pieces: Kiss Beat-Lock, Luma Mouth Portal`).

#### Resource Budget
- Offline `local_treatment` + `score_aesthetics` + 1 bounded polish pass adds `< 250 ms` to warm `direct()`.
- Online treatment piggybacks on `plan_brief` (zero extra Vision API calls!).

#### Verification & Exit Criteria
- **Unit Tests (`tests/test_pipeline.py` — `CreativeDirectorAndCritiqueTest`):**
  1. Verify `local_treatment` deterministically selects: `cyberpunk_neon` / `dream_romance` + `apex_beat_lock` + `luma_portal_dark` (when a verified `dark_portal` exists) for a romantic cyberpunk brief, AND `cinema_halation` / `dark_trance` + `motif_montage` + `whip_u_curve` for a high-energy sakuga brief!
  2. Verify treatment validator rejects hallucinated moment keys, low-confidence portals (`portal_score < 0.65`), and insufficient headroom without crashing.
  3. Verify `score_aesthetics` assigns a meaningfully higher score (`+20` pts minimum) to a beat-locked, foreground-matched, velocity-curved plan with an earned portal than to a naive flat-speed, off-beat, mismatched baseline plan!
  4. Verify `polish_plan` strictly improves a deliberately sabotaged draft (1 off-beat apex + 1 repeated heavy transition + 1 poor join) in `<= 2` iterations and NEVER worsens a healthy plan or drops a `must_include` climax anchor.
  5. Verify `cuts.json` and `director.json` serialize the complete treatment and scorecard cleanly.

---

## 5. End-to-End "X-Factor" Golden Acceptance Suite

Once all 7 phases are complete, success is marked not only by unit tests, but by passing **both** Golden End-to-End Benchmarks (and verifying them in DaVinci Resolve 18.6):

### Golden Benchmark A — Romantic Narrative AMV (Cyberpunk Benchmark)
- **Inputs:** Romantic director note requesting a climax kiss on the beat drop + Cyberpunk footage pool (including screaming mouth clip, rooftop/kiss clip, neon/HUD/character clips) + pop/synth track with vocal riser & drop.
- **Automated Quantitative Pass Gates:**
  - `inspect_plan` technical issues: **0** (zero repeated spans, zero same-clip joins, zero shots `< 0.38 s`).
  - Climax kiss `apex_t` locked to drop beat: **≤ ±1 frame (±42 ms)**.
  - Cuts within `±85 ms` of beat/snare/kick: **≥ 55%**.
  - `edge/mid` velocity curve dynamism: **≥ 1.25**.
  - Forbidden violence/avoid ratio: **≤ 0.15** (0% in climax & afterglow).
  - Earned signature set-pieces executed: **≥ 2** (e.g., `apex_beat_lock` + `luma_portal_dark` on screaming mouth OR `double_exposure_bridge` + `breath_before_drop`).
  - Adjustment Clip Look applied (`cyberpunk_neon` / `dream_romance`): verified halation glow halo present.
  - Aesthetic Scorecard: **≥ 85 / 100**.
  - Peak render RAM: **≤ 1.5 GB process / 2.0 GB job**; total warm build + render **≤ 45 s**.

### Golden Benchmark B — High-Energy Flow Sakuga AMV (`preview_flow.py` / `yutapon_cubes` + Action Pool)
- **Inputs:** Unprompted `flow` edit on `Polaris (Instrumental).m4a` + `yutapon_cubes` (and multi-anime action pool).
- **Automated Quantitative Pass Gates:**
  - `inspect_plan` technical issues: **0**.
  - Cuts within `±85 ms` of beat/snare/kick: **≥ 65%** (matching `Under Pressure` / `Trance` / `Family Ties`!).
  - `edge/mid` velocity curve dynamism: **1.30–1.70** (matching `Under Pressure` `1.50` / `RICK OWENS` `1.54`!).
  - Foreground/motif match-cut ratio: **≥ 30%** of joins have `match_cut_score >= 0.65` (hard-cut or camera-axis bridged).
  - Real transitions only: **0** `xfade=radial` / `xfade=pixelize` / fake-fade whips in rendered FFmpeg commands.
  - Aesthetic Scorecard: **≥ 85 / 100**.
  - Peak render RAM: **≤ 1.5 GB process / 2.0 GB job**; warm `direct()` **≤ 1.0 s**.

### DaVinci Resolve 18.6 Free Verification Checklist
1. Run `python -B -S -m src.resolve.presets install` — confirm all new transitions, effects, portals, and adjustment grades appear under `Edit > Transitions/Effects > AnimeEditorPlus`.
2. Import generated `AnimeEditorPlus.xml` into a 24 fps Resolve 18.6 project (`File > Import > Timeline`).
3. Confirm:
   - `V1` timeline stays frame-accurate to the song waveform from `00:00:00:00` to exact end frame.
   - `V2` carries any `luma_portal_*` or `double_exposure` overlapping clips with scale/center keyframes and blend modes intact.
   - `V3` carries the Adjustment Clip look/framing notes & sequence markers.
   - Speed-ramped clips show smooth `Retime Curve` keyframes in Resolve's Retime Controls.

---

## 6. Recommended Execution Cadence & PR Map

Build and merge one clean PR per phase (branching sequentially or off `feat/creative-xfactor`), running the full test suite (`python -B -S -m unittest discover -s tests -v` + `node tests/interface.test.js`) plus that phase's real-FFmpeg smoke test before moving to the next phase:

1. **PR 1 (Phase 1):** `audio.py` micro-rhythm (snares, risers, breaths, sub-beats, 24 fps pulse) — *Low risk, foundational.*
2. **PR 2 (Phase 2):** `eye.py` / `handles.py` / `watch.py` / `embed.py` / `flow.py` foreground geometry, Z-zoom/roll, `apex_t`, motifs, portal cues — *Medium effort; bumps `motion.json` → schema 10, `handles.json` → schema 4, `story.json` → schema 3.*
3. **PR 3 (Phase 3):** `velocity.py` + beat-locked C1 splines + `apex_lock_ramp` ("kiss on the beat") + blended slow-mo & fast-ramp motion blur — *High visible impact!*
4. **PR 4 (Phase 4):** `transitions.py` + real mirrored whips/zooms/spins + damped **Camera Shake Transitions** + procedural camera rig + physics transition choreographer — *Massive visual upgrade!*
5. **PR 5 (Phase 5):** `compositor.py` + V2 **Luma-Key Portals** & **Double Exposures** + multi-track Resolve XML & Fusion `.setting` macros — *Signature "X-Factor" VFX breakthrough!*
6. **PR 6 (Phase 6):** `finishing.py` + per-shot normalization + **Adjustment Clip Halation/Bloom Looks** + dynamic cinema bars + Resolve V3 + clean UI controls — *Instant cinema-grade polish!*
7. **PR 7 (Phase 7):** Creative Treatment Brain (`plan_treatment` / `local_treatment`) + 0–100 Aesthetic Scorecard + bounded pre-render polish loop + Golden Acceptance Suite — *Elevates creativity and consistency beyond manual templates!*
