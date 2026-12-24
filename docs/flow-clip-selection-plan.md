# Flow Editing, Link Discovery & Clip Selection Upgrade Plan

**Goal:** Overhaul AnimeEditor+'s clip selection engine, link-moment discovery, spatial/temporal transform solver (`hflip`, `reverse`, `bounce_tail`, `reframe`), and joint clip+transition flow planner so automated edits match the kinetic precision, link continuity, and shot-selection taste of hand-crafted anime flow edits—while pruning dead legacy code and staying strictly inside the existing pure-stdlib (`python -B -S`) + FFmpeg + DaVinci Resolve 18.6 architecture.

---

## 1. Ground-Truth Diagnosis: Reference Quality Bar vs. Current Engine

### 1.1 Core Principles from Molob's Flow Editing Basics (`YCfDb799jsY`)

Studying *"How to Make Your Anime Edits Flow PERFECTLY"* (Molob, `https://www.youtube.com/watch?v=YCfDb799jsY`) establishes six foundational rules that our current planner violates:

1. **Clip Selection Precedes Everything (`0:08–0:55`):** Good transitions and shakes cannot rescue disconnected clips. Flow is a *sentence*, not random words—a punch, zoom, camera arc, or character trajectory must finish where the next shot begins.
2. **Hunt for "Links" Across a Wide Pool First (`1:22–2:08`):** Editors do not slice each clip in isolation into arbitrary highlights and hope they line up. They scan the pool for **links**—pairs of moments sharing motion direction, camera movement, subject position/scale, or visual shape—and then place those linked chains onto beats.
3. **Time-Remapping Bounce-Back & Reverse (`2:35–3:00`):** When two clips *almost* link but the motion opposes at the cut (e.g., hand swings right, next clip swings left), reverse the outgoing tail (bounce-back) or reverse a short kinetic clip so momentum carries seamlessly across the cut.
4. **Horizontal Flip (`3:01–3:23`):** When movement matches but facing/travel direction is mirrored (right-facing into left-facing), horizontally flipping one clip turns a broken cut into a seamless flow link.
5. **Visual-Connection & Spatial Matching (`4:01–5:55`):** When clips don't natively match, bridge them by aligning position + size (e.g., glowing eye -> glowing volleyball in the exact same screen coordinates), zooming *into* a close-up eye/subject rather than dissolving flatly (`3:40`), or carrying a masked subject across the cut **only when it isn't clipped by the frame edge** (`4:40`).
6. **Plan Transitions *While* Choosing Clips (`6:15–6:46`):** Molob's #1 warning is never to pick clips first and bolt transitions on afterward. A wide -> close-up jump is *intended* to be a `whip_zoom_in` into the face; a dark cavity is *intended* to be a portal. Clip choice, transform choice, and transition choice must be solved **jointly**.

### 1.2 Quality Bar Observed Across `inspiration/` Flow Edits

Watching the edits in `inspiration/` (`Under Pressure`, `Don Toliver - 4X4`, `Family Ties`, `Trance`, `RICK OWENS - Maki`, `Chicago`, `Fashion`, `Leather Jacket`, `Sweetest Pie`) confirms what makes high-craft flow edits hit so hard:

- **Crisp Kinetic Link Cadence:** On drops and flurries, shots are typically **`0.45–1.35 s`**—just long enough to deliver one clean gesture, slash, orb throw, or camera whip before handing momentum to the next shot. Sustained `2.0–3.5 s` holds are earned strictly by continuous sakuga camera/body choreography, never static yelling close-ups.
- **Multi-Shot Directional Chains:** Editors build 3–6 shot momentum runs—e.g., 5 consecutive left-to-right dashes (`Family Ties` 0:23–0:25), 4 high-speed diagonal vehicle tracking shots (`4X4` 0:08–0:09.5), 3-anime glowing chain continuation (`Under Pressure` 0:04.5–0:05.5), and 6-shot punch/block combat continuity (`Leather Jacket` 0:36–0:39). Many of these rely on **horizontal flips** so every clip moves in the same screen direction.
- **Gravity & Orientation Flips:** Airborne/falling shots use **vertical / 180° flips** and downward diving trajectories (`Under Pressure` 0:06.5–0:07.0, `4X4` 0:03.0–0:04.5, `Trance` 0:28–0:30).
- **Exact Coordinate & Symmetry Locks:** Eye-to-eye (`Family Ties` 0:02–0:03.5), symmetrical hands (`4X4` 0:10–0:10.5, `Leather Jacket` 0:11.5–0:13.0), grins (`Family Ties` 0:34–0:35), and glowing palms (`4X4` 0:16–0:17.5) land on the **same screen position and scale** across cuts.
- **Velocity Whip-In / Whip-Out:** Strong speed ramps (`edge/mid ≈ 1.3–1.55`) whip out of one link and catch the next directly on kicks/snares (`59%–74%` of cuts within `±85 ms`).

### 1.3 Forensic Root-Cause Case Study: Why `272715.mp4` Always Picks the Old Man Screaming

Inspecting `272715.mp4` (62.31 s, Mob Psycho 100 sakuga) frame-by-frame alongside its actual library cache (`library/1d569b09/{handles,story,motion,embed}.json` and `library/index.json`) pinpoints **six concrete bugs** explaining why the engine always picks `0:00–0:11` (old man yelling) and completely ignores `0:32–0:44` (fisheye shaft, glowing orb charge/fire, dramatic high-angle concrete building shot) and `0:56–1:01` (shaft camera dive + Yutapon cubes floor smash):

| # | Defect Location | What Happened on `272715.mp4` (`1d569b09`) | Result |
|---|---|---|---|
| **1** | `handles.py`: `frame_salience` | Raw global pixel-diff `mag` explodes to **`173–190`** at `6.1–7.4 s` because the bright red-lit screaming close-up face flashes and shakes in place (`luma_spike` + `mag >= 42` -> `score = 1.0`, `impact = 1.0`). Meanwhile, dark architectural wide sakuga at `32–44 s` has a dark concrete background (`y ≈ 30–60`), so raw pixel-diff `mag` is only `11–38`, and `handles.json` misclassifies `34.8–36.6 s` and `39.5–41.2 s` as **`technique: "hold"` (`energy: 5.7–11.0`)**. | Flashing/screaming close-up outscores sleek dark architectural action by 3×–5×. |
| **2** | `handles.py`: `expressive_salience` | Rewards `blob` (`0.45` weight) + `contrast` (`0.35` weight). At `0:00–0:04`, the screaming old man fills `blob = 0.98`, `contrast = 83.8` -> `expressive_quality ≈ 1.0`. The wide building angle + flying orb (`43–44 s`) has small subject `blob` -> low score. | Screaming close-up wins *both* kinetic and expressive salience rankings. |
| **3** | `watch.py:591`: `local_moments` hard cap | Loops through cuts from `t = 0` and executes **`if len(moments) >= 12: moments[-1]["end"] = seconds; break`**. In `1d569b09/story.json`, `m1..m11` consume `0.0–13.1 s` (all screaming old man, all `importance = 0.87–1.0`), and **`m12` collapses the entire remaining 49.2 seconds (`13.1–62.31 s`) into one blob with `apex_t = 13.3` and `action = "payoff, holding"`!** | 79% of the clip (all orbs, building angle, cubes) is invisible to moment selection. |
| **4** | `watch.py:900`: `watch_clips` sticky local cache | `if cached and (cached.get("source") == "vision" or not see or cached.get("moments")): continue`. Because `local_moments` always writes non-empty `moments`, once a clip is ever touched offline (e.g., `preview_flow.py`), **it can never upgrade to Vision even when Grok Vision is enabled!** | Broken local story persists permanently. |
| **5** | `embed.py:106,162`: Sparse CLIP + tight slack | `select_handles(card, limit=8)` encodes at most **8 frames** across a 62 s clip (~1 frame every 8 s), and `nearest_fg_vector(..., slack=0.15)` returns `None` if a segment cut isn't within `±0.15 s` of one of those 8 timestamps. | CLIP visual matching silently drops out on ~90% of candidate joins. |
| **6** | `handles.py` + `flow.py`: Isolated boxes, zero transforms, hero bloat | `highlight_segments` slices each clip in isolation into ≤ 12 rigid `(in, out)` boxes. `flow.search` cannot try `hflip`, `reverse`, `bounce_tail`, or `reframe`, cannot plan transitions jointly with clip selection, and heavily rewards `3.8–6.8 s` hero holds (`-5.8 * play`, `quality * 14 * play`) while penalizing `< 1.15 s` flow cuts. | Planner grabs long high-`mag` screaming segments instead of crisp linked action chains. |

---

## 2. Architecture Reuse & Dead-Code Deletion Inventory

We will build directly on the existing clean module boundaries (`eye.py` -> `handles.py` -> `watch.py` -> `embed.py` -> `flow.py` -> `director.py` -> `velocity.py` / `transitions.py` / `compositor.py` -> `render.py` / `resolve/xml.py`), keeping 100% stdlib compliance (`python -B -S`), `limits.py` resource caps, and DaVinci Resolve 18.6 XML parity.

Before adding new capabilities, **Phase 0 deletes verified dead/redundant code** so we don't carry parallel legacy paths:

| Module | Dead / Redundant Symbols to Delete or Consolidate | Why Safe to Remove |
|---|---|---|
| `src/editor/render.py` | `handles()`, `overlap_offsets()`, `cluster_ranges()`, `_join_cluster()`, `join()` | Superseded by `_plan_cuts()` + `_stitch_timeline()` O(N) micro-bridge/composite pipeline; zero production callers (migrate/prune 2 legacy tests in `tests/test_pipeline.py`). |
| `src/editor/director.py` | `save_motion()`, schema-1 `motion.rgb` branch in `load_motion()` / `sample_clip()`, `excerpt_join()`, `asked_bridge()`, `carried()`, `parse_plan()`, unused `scale_speed_preset` import | `handles.scan_card` + `motion.json` (schema 10+) superseded schema-1 `motion.rgb`; `flow` list is always `[]`; `grok.read_json` supersedes `parse_plan`; repoint `review_joins()` directly to `flow.pair_cost` + `flow.match_cut_score`. |
| `src/editor/handles.py` | `decode_proxy()`, `attach_cards()`, `ride_limit()`, `slim_card()`, `snap_in()`, `best_handle_pair()`, `features_ready()`, `_round_look()`, `handle_score()`, `handle_near()`, `card_from_track()` | Pre-beam-search handle APIs with zero production callers once `director.excerpt_join` is removed (update/replace legacy tests). |
| `src/editor/eye.py` | `_block_shift()`, `join_score()` | `_block_shift` is unused; `join_score` is replaced by `flow.pair_cost`. |
| `src/editor/embed.py` | `related_options()`, `looks_like()`, `peak_similarity()`, `visual_cost()` | Unused pre-beam-search helpers (`related_options` is a literal no-op; `visual_cost` was only called by dead `director.excerpt_join`). |
| `src/editor/audio.py` | `features()` | Superseded by `band_features()`; zero callers anywhere. |
| `src/editor/watch.py` | `handle_times()` | Superseded by `moment_stamps()`; zero production callers. |
| `src/editor/looks.py` | `scale_speed_preset()`, redundant `xfade` render tuples in `XFADES` | `scale_speed_preset` has zero callers; unify transition metadata (`resolve` name, duration, mode) with `transitions.BRIDGE_SPECS` so one registry drives both FFmpeg and Resolve XML. |
| `src/editor/velocity.py` | `_smoothstep()`, `eval_tl()`, `solve_apex_window()` *(unless wired into Phase 3)* | Zero production callers; keep `velocity.py` lean and focused on active spline + reverse/bounce-back curves. |

---

## 3. Target Data Flow (After Upgrade)

```mermaid
flowchart TD
  clip[Source Clip] --> scan[Phase 1: Coherent Action Scan<br/>handles.py + eye.py schema-11<br/>rel_mag, travel_coherence, jitter_ratio, glow_xy]
  clip --> watch[Phase 1: Full-Timeline Watch<br/>watch.py stratified moments + auto-upgrade local->vision]
  scan --> links[Phase 2: Atomic Action Units & Link Extractor<br/>sliding in/out link windows + dense CLIP schema-3]
  watch --> links

  links --> graph[Phase 2-3: Transform-Aware Link Graph<br/>O1 eval of identity, hflip, vflip, reverse, bounce_tail, reframe]
  audio[Audio Beats / Snares / Drops / Phrases] --> search[Phase 4: Joint Clip + Transform + Transition Beam Search<br/>flow.py plans match/whip/zoom/portal + flow cadence]
  graph --> search

  search --> dress[Phase 4-5: Choreographer & Creative Bridges<br/>director.py honors planned links + glow_match / safe fg_carry / split_sync]
  dress --> render[Phase 3 & 5: Transform-Aware Linear Renderer<br/>hflip, reverse, bounce_tail, reframe zoompan + micro-bridges + V2]
  dress --> xml[Resolve 18.6 XML<br/>Basic Motion scale/center/flip + Time Remap reverse/spline + V2/V3]
```

---

## 4. Phased Implementation Plan

Each phase is self-contained, preserves `python -B -S` stdlib purity and `limits.py` resource caps, and ends with concrete verification criteria.

| Phase | Name | Primary Modules | Core Deliverable |
|---|---|---|---|
| **Phase 0** | Dead-Code Pruning & `272715` Diagnostic Harness | `render.py`, `director.py`, `handles.py`, `eye.py`, `embed.py`, `audio.py`, `watch.py`, `looks.py`, `velocity.py`, `tests/` | Remove unused legacy pipelines; unify `review_joins` onto `flow.py`; add regression fixture reproducing `272715`'s screaming-vs-action bug |
| **Phase 1** | Coherent Action Salience & Full-Clip Coverage | `eye.py`, `handles.py`, `watch.py`, `grok.py` | Stop flashing/screaming close-ups from outscoring dark architectural sakuga; eliminate `local_moments` 12-cap truncation & sticky local cache |
| **Phase 2** | Link-Moment Discovery & Dense Visual Indexing | `handles.py`, `embed.py`, `flow.py`, `encode_embeddings.py` | Replace blind isolated boxes with atomic action units, sliding `±0.4 s` link boundaries, glow/highlight anchors, dense CLIP (schema 3), and sparse Top-K link graph |
| **Phase 3** | Spatial & Temporal Clip Transforms (`hflip`, `reverse`, `bounce_tail`, `reframe`) | `flow.py`, `velocity.py`, `looks.py`, `render.py`, `edit.py`, `resolve/xml.py` | O(1) transform algebra inside flow scoring + full FFmpeg rendering and DaVinci Resolve 18.6 XML export |
| **Phase 4** | Joint Clip + Transition + Flow-Cadence Search | `flow.py`, `director.py` | Plan transitions *during* beam search (Molob rule #6); zoom-into-close-up reward; inspiration-calibrated kinetic cadence & directional momentum chains |
| **Phase 5** | Creative Flow Bridges & Anchor-Targeted Transitions | `transitions.py`, `compositor.py`, `director.py`, `resolve/presets.py` | Subject-anchored `whip_zoom_in`, Molob's `glow_match` (eye <-> orb/ball), frame-edge-safe `fg_carry_wipe`, and optional `split_sync` dual-momentum beat |
| **Phase 6** | Aesthetic Judge Calibration & End-to-End Verification | `judge.py`, `preview_flow.py`, `tests/` | Score link quality, transform lift, and action-vs-screaming ratio; verify on `yutapon_cubes` (`272715.mp4`), `swords`, and `jujutsu_kaisen` |

---

### Phase 0 — Dead-Code Pruning & `272715` Diagnostic Harness

**Objective:** Strip unused legacy code paths so Phases 1–5 modify a single, clean architecture with zero dead branches.

#### Tasks
1. **Remove Legacy Renderer (`src/editor/render.py`):** Delete `handles`, `overlap_offsets`, `cluster_ranges`, `_join_cluster`, and `join`. Ensure all render paths go solely through `_plan_cuts` and `_stitch_timeline`.
2. **Consolidate Join Scoring (`src/editor/director.py`, `eye.py`, `embed.py`):**
   - Update `director.review_joins()` to score joins using `flow.pair_cost` and `flow.match_cut_score` instead of `director.excerpt_join`.
   - Delete `director.excerpt_join`, `director.asked_bridge`, `director.carried`, `director.parse_plan`, `director.save_motion`, legacy schema-1 `motion.rgb` loading in `director.load_motion`/`sample_clip`, `eye.join_score`, `eye._block_shift`, `embed.visual_cost`, `embed.related_options`, `embed.looks_like`, and `embed.peak_similarity`.
3. **Prune Dead Pre-Beam Handle & Audio Helpers (`handles.py`, `audio.py`, `watch.py`, `looks.py`, `velocity.py`):**
   - Delete `handles.{decode_proxy, attach_cards, ride_limit, slim_card, snap_in, best_handle_pair, features_ready, _round_look, handle_score, handle_near, card_from_track}`.
   - Delete `audio.features`, `watch.handle_times`, `looks.scale_speed_preset`, `velocity._smoothstep`, and `velocity.eval_tl`.
   - Unify transition metadata: derive `looks.XFADES` Resolve names/durations from `transitions.BRIDGE_SPECS` (keeping `looks.TRANSITIONS` API intact).
4. **Update Legacy Tests & Add `272715` Diagnostic Fixture (`tests/test_pipeline.py`):**
   - Remove or update unit tests that solely exercised deleted legacy functions (`overlap_offsets`, `cluster_ranges`, `best_handle_pair`, `snap_in`, `handle_times`, `scale_speed_preset`, `visual_cost`).
   - Add a synthetic regression fixture mirroring `272715.mp4`: a 60 s clip with `(0–11 s)` bright red flashing/shaking close-up (`blob=0.95`, `contrast=82`, high raw `mag=140`, pinned centroid) followed by `(32–44 s)` dark low-key architectural action (`y=38`, coherent camera dive + moving glowing orb, `mag=20`) and `(56–61 s)` downward camera dive + cube explosion.

#### Exit Criteria
- `python -B -S -m unittest discover -s tests -v` and `node tests/interface.test.js` pass 100%.
- Zero unreferenced legacy functions remain in `src/editor/`.

---

### Phase 1 — Coherent Action Salience & Whole-Clip Coverage

**Objective:** Make the clip selection engine distinguish *real fast-paced kinetic sakuga and cinematic camera angles* from *static/shaking screaming faces*, and ensure every second of long clips (30–150 s) is represented.

#### Tasks
1. **Luminance-Normalized Motion & Coherent Travel Metrics (`src/editor/eye.py`, `handles.py` — `motion.json` schema `10 -> 11`, backward-compatible read fallback for schema 10):**
   - Compute three lightweight per-frame features directly on the existing 64×36 stream (zero extra FFmpeg passes):
     - **`rel_mag` (luminance-normalized motion energy):** `mag / max(24.0, 0.55 * mean_luma + 18.0)`. Prevents dark architectural/night sakuga (`y = 30–50`) from being penalized by 3×–4× relative to bright close-ups (`y = 130+`).
     - **`coherence` (structured flow vs. flicker/jitter):** ratio of explained block motion to unexplained residual `sad`, combined with temporal consistency of `(cam.dx, cam.dy, cam.zoom, cam.roll)` and `(subj.dx, subj.dy)` across consecutive active cels.
     - **`glow_xy` & `glow_area` (bright focal element):** centroid `(br_cx, br_cy)` and dominant hue `br_hue` of high-luma pixels (`v > 205` or top-5% relative luma peak) so glowing orbs, eyes, flames, and energy slashes are tracked even inside dark concrete interiors!
2. **Rewrite `handles.frame_salience` to Demote Static Jitter/Screaming Close-Ups:**
   - Detect **in-place jitter / screaming-face signature** over a rolling `0.8 s` window:
     - High `blob >= 0.55` (face fills frame) AND low net centroid travel (`std(act_cx) + std(act_cy) < 0.08`) AND low sustained camera travel (`|mean(cam.dx)| + |mean(cam.dy)| + |mean(cam.zoom)| < 1.2`) AND high `sad / max(1, mag)` oscillation.
   - Replace raw `mag / 55.0` saturation with a balanced **`action_salience`** combining:
     - Coherent camera kinetics (`|cam.dx|`, `|cam.dy|`, `|cam.zoom|`, `|cam.roll|`) — directly rewards sweeping building camera angles & dives!
     - Luminance-normalized foreground displacement & travel (`rel_mag`, `subj.mag`, `act_cx/act_cy` displacement arc) — rewards orbs/characters moving across the frame!
     - True multi-frame sakuga/impact surges (only rewarded when paired with directional change or structural shift, not repetitive red-face flicker).
   - Apply a `0.45×` damping factor to `in_place_jitter` windows inside kinetic salience (while preserving them in `expressive_salience` if an emotional/dramatic prompt explicitly asks for a screaming/reaction close-up!).
3. **Fix `watch.py` Whole-Clip Moment Coverage & Sticky Cache Bug:**
   - **Kill the 12-moment truncation bug (`watch.py:591`):** Never `break` at `len(moments) >= 12` and dump the tail into `m12`. Instead, partition the entire clip `[0..seconds]` across all detected visual shots, score each shot by `max(action_salience, expressive_salience)`, and select timeline-stratified moments across **every time bucket** (scaling up to `min(32, max(12, int(seconds / 2.2)))` moments for 60–150 s clips).
   - **Fix `watch_clips` cache upgrade (`watch.py:900`):** Change the skip condition to:
     ```python
     if cached and (cached.get("source") == "vision" or not see):
     ```
     so local fallback stories automatically upgrade to Vision whenever `see` is available, AND auto-refresh legacy schema-1/2 stories on long clips (`> 25 s`) that have fewer than 1 moment per 6 seconds.
   - **Upgrade `moment_stamps()` & `grok.watch_prompt()`:**
     - For long clips (`> 35 s`), distribute contact-sheet tiles across *both* high-`action_salience` and high-`expressive_salience` buckets across the full timeline (up to 32 tiles across 2 sheets, or 48 tiles / 3 sheets for `> 55 s` clips) so `32–62 s` of `272715.mp4` gets crisp frame coverage.
     - Add explicit tags in `watch_prompt`: `screaming_reaction`, `talking_head`, `dynamic_camera`, `energy_orb`, `debris_cubes`, `sakuga_burst`—and instruct the logger to score `talking_head`/`screaming_reaction` with low `intensity` (`0.15–0.35`) even if the face shakes, reserving `0.75–1.0` for genuine physical/camera/effects action!

#### Exit Criteria
- On the `272715`-mirroring fixture (and real `272715.mp4` offline scan), segments in `32–44 s` (orbs + building angle) and `56–61 s` (shaft dive + cubes) rank **strictly above** `0–11 s` (screaming old man) in `highlight_segments` and `local_moments`.
- `local_moments` covers `[0..62.31 s]` evenly with zero > 10 s collapsed tail blobs.
- `watch_clips` upgrades cached `source == "local"` stories when `see` is provided.

---

### Phase 2 — Link-Moment Discovery & Dense Visual Indexing

**Objective:** Replace blind per-clip box slicing with a true **Link Discovery Engine** that identifies atomic action units, sliding link boundaries, and dense visual embeddings across the entire clip.

#### Tasks
1. **Atomic Action Units with Entry/Exit Link Windows (`src/editor/handles.py`):**
   - Alongside existing `highlight_segments` / `story_segments`, add `extract_link_units(samples, seconds, card=None, moments=None)`:
     - Segments the clip along `visual_shot_cuts` + major motion-direction inflections + impact peaks into clean **atomic action units** (`0.50–3.2 s` core spans covering the full clip, never capped at 12 boxes that ignore late footage!).
     - Each unit records:
       - `core_in`, `core_out` (the meat of the action)
       - `in_window = [min_in, max_in]` and `out_window = [min_out, max_out]` (legal `±0.35 s` sliding link zones inside the same visual shot where no shot cut or dead frame occurs)
       - **`enter_sig` & `exit_sig`**: compact motion/camera/position/shape/glow descriptors averaged over the first/last 3 active cels (`0.3 s` trajectory vector instead of 1 noisy frame!), including:
         - `(dx, dy, mag, rel_mag)`, `camera (dx, dy, zoom, roll)`, `fg (cx, cy, blob)`, `fg_grid`, `eoh`, `glow (br_cx, br_cy, br_hue, br_all)`, `motifs`, and `action_type` (`"sakuga_camera" | "projectile_orb" | "melee_clash" | "chase_run" | "impact_burst" | "closeup_motif" | "reaction_hold"`).
       - `can_hflip: bool` (False if `hud_screen` or text/UI detected) and `can_reverse: bool` (True for camera sweeps, zooms, orbs, explosions, energy slashes, falling; False for dialogue/walking/reaction).
2. **Dense CLIP Embedding Index (`src/editor/embed.py`, `encode_embeddings.py` — `embed.json` schema `2 -> 3`, backward-compatible read fallback for schema 2):**
   - Remove the hard `limit=8` cap in `select_handles`. Instead, encode **entry and exit frames of every top atomic action unit** (up to `min(32, max(10, int(seconds / 2.0)))` frames per clip) in batched CPU passes (still `< 1.5 s` per clip on CPU!).
   - Store **both `fg_vector` AND `fg_vector_hflip`** (encoded from `rgb.transpose(Image.FLIP_LEFT_RIGHT)` in the same batch!) so horizontally-flipped match cuts get exact CLIP visual similarity!
   - Fix `nearest_fg_vector` lookup: widen `slack` from `0.15 s` to `0.45 s` **clamped to the same visual shot** (never crossing a shot cut!), so CLIP reliably scores nearly every candidate join.
3. **Sparse Precomputed Link Graph (`src/editor/flow.py`):**
   - Before beam search starts, build a lightweight **Top-K outgoing link index** (`link_graph[unit_a] -> top 12 (unit_b, best_transform, link_cost, link_kind, slide_in, slide_out)`), keeping beam search fast (`< 250 ms` on 25-clip pools) even with 3× more action units and transform candidates!
   - **Boundary Sliding Refinement:** When evaluating promising links, test up to 3 offsets (`-0.2, 0.0, +0.2 s`) inside `out_window` / `in_window` to catch the exact peak-momentum or matching-pose frame!

#### Exit Criteria
- On a 60 s clip, `extract_link_units` surfaces clean link units across the entire `[0..60 s]` timeline (including `32–44 s` and `56–61 s` on `272715.mp4`).
- CLIP vector hit-rate across candidate joins rises from `< 15%` to `>= 85%` on embedded pools.
- Link graph construction + beam search completes in `< 350 ms` on a 25-clip benchmark under stdlib Python.

---

### Phase 3 — Spatial & Temporal Clip Transforms (`hflip`, `reverse`, `bounce_tail`, `reframe`)

**Objective:** Give the planner, renderer, and DaVinci Resolve XML full creative mastery over clip orientation, playback direction, time-remap bounce-backs, and position/scale matching.

#### Tasks
1. **O(1) Exact Feature Transform Algebra (`src/editor/flow.py`):**
   - Add pure-Python feature transform helpers requiring **zero rescanning**:
     - **`transform_feat_hflip(feat)`**: negates `dx`, `cam.dx`, `cam.roll`; mirrors `cx`, `fg_cx`, `act_cx`, `br_cx` via `1.0 - x`; flips each 4-column row of `fg_grid` (`[c3, c2, c1, c0]`); mirrors 8-bin `eoh` (`bin[k] -> bin[(8 - k) % 8]`); swaps to `fg_vector_hflip` when present.
     - **`transform_feat_vflip(feat)`** *(restricted to airborne/falling/diving/abstract-effects units)*: negates `dy`, `cam.dy`, `cam.roll`; mirrors `cy`, `fg_cy`, `act_cy`, `br_cy`; flips the 3 rows of `fg_grid`; mirrors `eoh`.
     - **`transform_unit_reverse(unit)`** *(restricted to `can_reverse=True` units `<= 2.2 s`)*: swaps `enter_sig <-> exit_sig` and negates `(dx, dy, cam.dx, cam.dy, cam.zoom, cam.roll)`.
     - **`solve_reframe(out_feat, in_feat)`**: when `match_cut_score` or motif/glow/CLIP similarity is promising (`>= 0.50`) but `(cx, cy)` differs by `0.06–0.24` or `scale_gap` is `0.08–0.25`, analytically computes the smallest edge-safe `(reframe_scale ∈ [1.0, 1.38], reframe_x, reframe_y)` that snaps Clip B's entry subject/glow directly onto Clip A's outgoing anchor pixel (with smooth ease-back to `1.0x` over the first `0.4–0.6 s` so framing breathes naturally!).
     - **`eval_bounce_tail(left_unit, right_unit)`** *(Molob `2:40` time-remap reversal)*: when `left_unit` exits with strong motion opposing `right_unit`'s entry (`cosine < -0.35`, `mag >= 14`) and `left_unit.can_reverse` or `action_type` is melee/gesture/orb, evaluate reversing the final `0.25–0.42 s` of `left_unit` (ping-pong bounce-back) so its exit vector flips to `( -dx, -dy )` and flows straight into `right_unit`!
   - **Tasteful Transform Priors:**
     - `identity`: `+0.0`
     - `hflip`: `+1.5` (free whenever it saves `>= 6` flow cost—no gratuitous flipping!)
     - `reframe`: `+2.0 + 8.0 * (reframe_scale - 1.0)` (capped at `1.38x` to preserve 1080p sharpness!)
     - `reverse`: `+5.5` (only chosen when reversing genuinely unlocks a strong link, max 25% of shots per edit, never on talking/walking shots!)
     - `bounce_tail`: `+4.5` (max 2 per 30 s edit, synced to hit the cut frame at peak whip velocity!)
     - `vflip`: `+6.5` (strictly gated to `falling_drop` / vertical dive / abstract effects, max 1 per 30 s!)
2. **Bounce-Back & Reverse Curves in `src/editor/velocity.py`:**
   - Add `bounce_tail_curve(slot_dur, src_dur, bounce_s=0.35)` returning a structured curve spec with `forward_span` + `reverse_tail_span` + exact Resolve `Time Remap` keyframes (forward up to apex, smoothly decelerating to 0 velocity at apex, whipping backward into the cut!).
3. **Transform-Aware Shot Rendering (`src/editor/edit.py`, `looks.py`, `render.py`):**
   - Extend `Shot` dataclass and `plan` shot dicts with `transform: dict | None`.
   - In `render.py` / `looks.py`:
     - **`hflip` / `vflip`**: inject `hflip` / `vflip` cleanly right after `scale/crop`.
     - **`reframe` (`reframe_scale`, `reframe_x`, `reframe_y`)**: compile an overscan-safe `zoompan` / `crop` expression settling smoothly from `(reframe_scale, reframe_x, reframe_y)` to `(1.0, 0.5, 0.5)` (or holding if the entire shot is `< 0.9 s` match-cut), guaranteeing zero black borders!
     - **`reverse`**: apply FFmpeg `reverse` filter strictly on the short trimmed shot window (`<= 2.5 s`, `< 180 MB` RAM under `limits.py`), before velocity `setpts` and grading.
     - **`bounce_tail_s`**: trim `[0..split_f]` forward + `[split_f - rev_f..split_f]` reversed with eased velocity whip-out, concat seamlessly inside the single shot render pass.
4. **DaVinci Resolve 18.6 XML Parity (`src/resolve/xml.py`):**
   - Emit FCP7 `Basic Motion` `scale` + `center` keyframes for `reframe`.
   - Emit FCP7 `Flop` / `Horizontal Flip` video filter (and `Vertical Flip` when `vflip=True`) plus explicit clip comment tags (`hflip`, `reverse`, `bounce_tail`, `reframe 1.24x`).
   - Set `<parameterid>reverse</parameterid><value>TRUE</value>` inside `time_remap()` for reversed shots, and emit the exact forward->backward `graphdict` keyframes for `bounce_tail` shots!

#### Exit Criteria
- Unit tests verify exact O(1) symmetry of `hflip`, `vflip`, and `reverse` on synthetic moving shapes: a rightward slash into a leftward slash drops `pair_cost` by `>= 25` points with `hflip=True`, and an opposing hand swing drops `pair_cost` by `>= 20` points with `bounce_tail` or `reverse`.
- Real FFmpeg smoke tests render `hflip`, `reverse`, `bounce_tail`, and `reframe` shots at 1080p24 with exact frame count, zero black margins, and peak RAM well under `limits.py` caps.
- Resolve XML parser test validates well-formed `xmeml` v5 output with `reverse=TRUE`, flip filters, and `Basic Motion` keyframes.

---

### Phase 4 — Joint Clip + Transition + Flow-Cadence Search

**Objective:** Eliminate the "clips first, transitions second" flaw (`director.dress` guessing after `flow.search`) and calibrate kinetic flow pacing to match `inspiration/`.

#### Tasks
1. **Joint `(Unit, Transform, PlannedTransition)` Scoring inside `src/editor/flow.py`:**
   - Replace the isolated post-hoc transition guess with a lightweight **`plan_join_transition(out_feat, in_feat, transform, match_score, gap, mark, phrase_mode, portals)`** called *inside* `_pair_metrics` / beam expansion!
   - **Transition-Aware Cost Shaping (Molob `3:40` & `6:21`):**
     - `match_cut_score >= 0.72` (native or via `hflip`/`reframe`) -> `planned_transition = "match"`, bonus `-14.0`!
     - **Scale-In Zoom Link** (`in_scale - out_scale >= 0.14` and subject centered/trackable) -> `planned_transition = "whip_zoom_in"` targeted at `(in_fg_cx, in_fg_cy)`! Replaces the harsh `+20` scale-jump penalty with a small `+4` zoom-bridge cost so the planner *actively creates* cinematic wide -> close-up zoom-ins!
     - **Scale-Out Zoom Link** (`out_scale - in_scale >= 0.14`) -> `planned_transition = "whip_zoom_out"`.
     - **Directional Travel Link** (strong aligned or whip-able `(dx, dy)`) -> `planned_transition = "whip_{dir}"` with continuity bonus `-6.0`.
     - **Camera Roll Link** (`out.roll * in.roll > 0`) -> `planned_transition = "spin_cw/ccw"`, bonus `-6.0`.
     - **Glow / Bright-Focal Link** (`out.glow` and `in.glow` strong & aligned via reframe) -> `planned_transition = "glow_match"`, bonus `-10.0`.
     - **Verified Portal Link** (outgoing `dark_portal` / `bright_portal` / `silhouette_wipe`) -> `planned_transition = "luma_portal_*"`, bonus `-8.0` (budgeted per state: max 2 per 30 s!).
   - Persist `planned_transition`, `transition_anchor_xy`, and `transform` directly on every shot returned by `flow.search()`. Update `director.dress()` to **honor** `planned_transition` (applying only style overrides, emotional softening, and transition variety/budget guards).
2. **Inspiration-Calibrated Flow Pacing (`src/editor/flow.py`):**
   - In kinetic / `style="flow"` mode (when `pacing != "emotional"`):
     - **Recalibrate `_duration_cost` & `_phrase_pacing_cost`:**
       - Sweet-spot `flurry` / drop links: **`0.50–1.35 s`** (remove the `+12.0` punishment on `0.50–0.75 s` shots when `link_quality` is strong!).
       - Sweet-spot `action` / build links: **`1.10–2.40 s`**.
       - Cap `ride` / `hero` durations to **`2.4–4.2 s`** AND require **`coherent_travel >= 0.55` AND `not in_place_jitter`** (so only genuine continuous sakuga camera/fight runs can ride long—never a 4-second screaming face!).
     - **Eliminate length-inflation bias in `quality_reward`:** Change `quality * 14.0 * play` (which let mediocre 4 s clips beat brilliant 0.9 s links) to a **per-second density reward** weighted by coherent action + link quality!
3. **Directional Momentum Chains & Diversity:**
   - Track `chain_dir` (current screen travel direction / camera axis) in beam state: award a `-4.0` to `-8.0` **momentum chain bonus** for 2–4 consecutive clips continuing the same travel direction (or alternating punch -> hit reaction!), matching `Family Ties` and `4X4`.
   - Track `used_action_types` so an action edit naturally alternates camera angles (wide architectural -> close-up orb/hand -> diving shaft -> impact smash) instead of repeating 4 close-up faces in a row.

#### Exit Criteria
- On `yutapon_cubes` (`Polaris`, 15 s and 30 s), median shot length lands in `0.70–1.35 s` (matching `Under Pressure` / `Trance` / `Family Ties`), with `>= 60%` of cuts within `±60 ms` of a beat/snare/kick.
- `director.dress()` preserves `>= 85%` of `flow.search()`'s jointly planned transitions instead of replacing them with fallback dissolves.
- Beam search selects `hflip` and/or `reframe` on real multi-clip pools when it measurably lowers flow cost.

---

### Phase 5 — Creative Flow Bridges & Anchor-Targeted Transitions

**Objective:** Upgrade `transitions.py` and `compositor.py` to execute Molob's creative flow transitions and `inspiration/` visual bridges cleanly within our O(N) micro-bridge architecture.

#### Tasks
1. **Anchor-Targeted `whip_zoom_in` & `zoom_through` (`src/editor/transitions.py`):**
   - Accept optional `anchor_xy = (cx, cy)` (from `shot["transition_anchor_xy"]`, defaulting to `(0.5, 0.5)`).
   - Zoom Clip A *toward* `(cx, cy)` and settle Clip B *from* `(cx, cy)` so a wide -> close-up face/eye/orb transition feels like the camera physically pushed straight into the subject (Molob `3:40`)!
2. **Glow-Match Bridge (`glow_match` in `transitions.py` / `compositor.py`):**
   - Implements Molob's `5:34` glowing-eye -> glowing-volleyball/orb match: combines reframed Clip A + Clip B (whose `glow_xy` centers align!) with an exponential screen-blended localized highlight bloom peaking on the cut frame (`6–8 frames`), seamlessly fusing glowing orbs, eyes, energy beams, or fireballs.
3. **Frame-Edge-Safe Foreground Carryover Wipe (`fg_carry_wipe` in `compositor.py`):**
   - Inspired by Molob's mask transition (`4:23–4:55`), strictly gated by **`border_fg_ratio < 0.15`** (verifying from `handles.py`'s `fg_grid`/border mask that the incoming foreground subject is NOT clipped by the frame edge—preventing the ugly straight-line mask cutoff Molob explicitly warns against!).
   - Uses a high-contrast luma/chroma difference matte (on cleanly isolated `negative_space` / high-contrast subjects) to bring the incoming subject onto V2 3–5 frames early before cutting the background.
4. **Optional `split_sync` Dual-Momentum Set-Piece (`compositor.py`, max 1 per 30 s):**
   - Inspired by `Family Ties` (`0:10`) and `RICK OWENS - Maki` (`0:12`): when two clips in a `flurry` share identical direction/motif (e.g., two dashes or two slashes), optionally composite a crisp `0.5–0.9 s` horizontal or vertical split-screen sliding into full-frame Clip B on the next beat!
5. **Resolve 18.6 Fusion Presets (`src/resolve/presets.py`, `src/resolve/xml.py`):**
   - Add matching `.setting` macros (`AEP Glow Match.setting`, `AEP Split Sync.setting`, anchor-aware `AEP Whip Zoom In.setting`) and XML comment/V2 mappings.

#### Exit Criteria
- Real FFmpeg smoke tests render `glow_match`, anchor-targeted `whip_zoom_in`, `fg_carry_wipe`, and `split_sync` with exact frame conservation and zero black-border pixels.
- Unit test verifies `fg_carry_wipe` is **rejected** whenever `border_fg_ratio >= 0.15` (preventing clipped-mask artifacts).

---

### Phase 6 — Aesthetic Judge Calibration & End-to-End Verification

**Objective:** Update the pre-render critique loop (`judge.py`) and run end-to-end benchmarks verifying the quality jump on real footage, including `272715.mp4`.

#### Tasks
1. **Upgrade `judge.score_aesthetics` (`src/editor/judge.py`):**
   - Add **Link & Transform Craft** metrics:
     - `link_match_ratio`: fraction of joins achieving `match_cut_score >= 0.65` or intentional motion/zoom link.
     - `transform_lift`: average flow-cost reduction earned by `hflip` / `reverse` / `reframe` / `bounce_tail` (verifying transforms are used purposefully, never spammed).
     - `jitter_face_ratio`: fraction of runtime spent on `in_place_jitter` / `screaming_reaction` close-ups during kinetic flow edits—emit a `"static_reaction_bloat"` defect if `> 15%` when unused high-travel action units exist in the pool!
   - Update `director.polish_plan()` so a `"static_reaction_bloat"` or `"weak_join"` defect can surgically swap the offending shot's sub-clip to a higher-travel action unit (or apply `hflip` / `reframe`) from the precomputed link graph!
2. **Real-Footage Verification Suite:**
   - **Primary `272715.mp4` Gate:** Run `preview_flow.py` and `build_project.py` on `yutapon_cubes` (with `272715.mp4` in the pool). Inspect `cuts.json` and rendered join frames to verify:
     1. `272715.mp4` selects segments from the **orb / concrete building camera angle (`32–44 s`)** and/or **shaft dive + Yutapon cubes (`56–61 s`)** rather than `0–11 s` (old man yelling).
     2. Measurable drop in mean `flow` cost (`>= 30%` reduction vs. baseline) and rise in `match_cut_score` across joins.
     3. Visible, tasteful use of `hflip`, `reframe`, and/or `bounce_tail`/`reverse` where it measurably improves continuity.
     4. Smooth, cohesive output verified visually via frame inspection and Resolve XML import check.
   - **Cross-Pool Verification:** Run on `swords` and `jujutsu_kaisen` pools, plus a romantic/emotional prompt test on `cyberpunk_edgerunners` to ensure emotional/kiss-on-the-beat behavior has **zero regressions**.
   - **Docs Hygiene:** Update `docs/flow.md`, `docs/scan.md`, `docs/data-layout.md`, and `docs/director.md` to reflect `motion.json` schema 11, `embed.json` schema 3, `transform` fields, and removed dead modules.

#### Exit Criteria
- All Python unit/integration tests (`python -B -S -m unittest discover -s tests -v`) and UI tests (`node tests/interface.test.js`) pass.
- `272715.mp4` consistently contributes its fast-paced orb/building/cubes sakuga rather than the screaming close-up.
- Aesthetic scorecard improves across `rhythm_apex`, `foreground_flow`, `velocity_craft`, and `creative_craft` without exceeding `limits.py` CPU/RAM/disk budgets.
