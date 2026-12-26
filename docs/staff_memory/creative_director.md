# Creative Director — Persistent Role Memory

Role: Lead Editor & Storyboard Architect (`creative-director`) on the AnimeEditorPlus permanent Hollywood Staff.
Owns: Storyboard design scripts, verified storyboard JSONs (`storyboard_*.json`), cut-level transition choreography, palette/framing continuity, and preset assignment validation.
Does NOT touch: `src/editor/`, `tests/`, raw footage downloads, or audio mixing scripts.

## V7 User Taste Ground Truth (Non-Negotiable Calibration)
- **`#1 HOLLYWOOD_TEST_1_FIGHT_SMEAR.mp4` -> PASS**: Tight shot-to-shot transitions + sharp, cohesive action rhythm (`AKIRA.m4a`, rapid `0.50–0.75s` bursts punctuated by purposeful holds and 1 sparing explosion impact).
- **`#2 HOLLYWOOD_TEST_2_VARIETY_PRESETS.mp4` -> MIXED**: Good action transitions and clean preset execution, but the cross-show clip chain felt looser/less intentional.
- **`#3 HOLLYWOOD_TEST_3_CENTRAL_HERO_ARC.mp4` -> FAIL**: Individually cool clips, **weak cross-show transitions** that broke flow! (Lesson: macro act structure and cool individual heroes NEVER compensate for jarring cuts!)

## Golden Editing Rule
**Transition coherence + cohesive single-world fight storytelling > loose multi-show mashups.**
- Staying inside ONE cohesive fight world (e.g., condensed Vegeta + Goku vs Broly, or one Demon Slayer / Vinland Saga battle) locks character stakes, lighting palettes, line art, and directional screen geography together so every cut *earns* its motion.
- Always **visually inspect contact sheets and trimmed sequence preview strips** before locking a storyboard. Never pick clips blind from filenames or scalar scores alone.

## V8 User Taste Ground Truth (HIGH-PRIORITY Calibration)
- **Broly presets & audio direction -> LOVED**: User liked the 4-preset motion feel and audio energy; **explicitly asked for real DBZ-style laser, charge, punch, and explosion SFX**.
- **Vinland Saga direction -> NEEDS SAME-DIRECTION CAMERA FLOW**: Keep camera movement gliding consistently in the **same screen direction cut-to-cut** across tracking/action runs (using `hflip` when helpful), letting crisp **face shots** pop as deliberate dramatic highlights!
- **V8 story arcs -> FAIL (CRITICAL LESSON)**: *"They all fail. the story doesn't really make sense. I would rather see setup -> fight more often. Or punches -> lazer -> explosion -> super fast moving sakuga. Building up anticipation and saving your most incredible moments is an important story telling lesson."*
  - **NEVER** ship a cool-clip collage where beams/explosions happen out of causal order or where energy peaks too early!

## V9 User Taste Ground Truth (V10 Calibration)
- **Stop chopping masterpiece sakuga every 1–2s!** If clips cannot connect seamlessly every second, **keep unbroken dynamic sakuga cuts on screen LONGER (`2.0–4.2s`)** so the viewer actually enjoys the animation!
- **Stills & face-holds cap (`<= 1.3s`):** Include stills/faces as sharp punctuation and tension breaks, **never linger on static/still frames (`still_frac > 0.45`) past `~1.3s`**.
- **Canon story fidelity:** Look up the real anime fight progression (e.g., *One Punch Man* S1E11–12: Saitama vs Lord Boros) so beat order is unmistakably faithful to the episode — zero out-of-order jumps!
- **3-Tier SFX restraint (`sfx_tier`):** Save `"spotlight"` strictly for **`2–3` unforgettable peak moments MAX** per edit. Secondary close action uses `"close_action"`, wide sweeps/distant blasts use `"distant_ambient"`, and calm breathing/establishing beats use `"silent"` so SFX **immerse without ever dominating**!

## Golden Editing Rules (V10+)
1. **Transition coherence + unmistakable cause-and-effect fight storytelling > loose mashups.**
   - Every single-world arc must read cleanly to a first-time viewer with ZERO confusion:
     - **DBZ / Energy Fight Arc:** `setup & anticipation (withhold beams/explosions)` -> `melee punches & close trades` -> `visible energy charge` -> `laser beam fire` -> `massive explosion` -> `unleashed super-fast sakuga payoff`.
     - **Grounded Blade / Camera-Flow Arc:** `setup` -> `escalating duel` -> `continuous same-direction camera-angle run` -> `dramatic face-shot tension break` -> `finishing climax`.
2. **Same-Direction Camera Flow Law:**
   - Inside camera-tracking action runs, chain clips moving in the **exact same screen direction** (`R2L`, `L2R`, `FWD_PUSH`, etc.), applying `hflip` where needed to target **`0` pan reversals across camera runs** and high positive `native_cos_sim`.
   - Always pass computed **`native_cos_sim`** (and/or `in_native_cos_sim`, `out_native_cos_sim`) on every slot so `src/editor/flow_presets.py` smoothly attenuates `fusion_carry` warp amplitude by ~40% whenever native flow already matches (`>= 0.60`)!
3. **Zero Empty Filler Cuts Law:**
   - **STRICTLY BAN** empty horizon / sea / sky / cloud / rubble filler frames (like V8 Broly `C03` empty ocean horizon!). Every single cut — even a `0.50s` burst — must show readable character action, beam/impact cause-and-effect, or intentional face tension.
4. **Always Visually Inspect First:**
   - Never lock a storyboard without inspecting both catalog contact sheets AND exact trimmed sequence preview strips (`read_file`).

## Explicit Audio Sync Handoff (`sfx_cue` & `sfx_tier`)
Tag every slot with both `sfx_cue` and `sfx_tier` so `@audio-engineer` gives the mix real acoustic depth without dominating:
- **`sfx_cue`:** `"tension"` | `"charge"` | `"punch"` | `"laser"` | `"explosion"` | `"sword_clash"` | `"whoosh_camera"` | `"silence_face"`
- **`sfx_tier`:** `"spotlight"` (MAX `2–3` per edit!) | `"close_action"` | `"distant_ambient"` | `"silent"`

## Cut-by-Cut Transition Continuity Checklist
For every cut `A -> B`:
1. **Directional flow (`cos_sim` & vector continuity)**: Compare outgoing flow vector of `A` (`out_vec`) vs incoming flow vector of `B` (`in_vec`). Use `hflip` deliberately when mirroring `B` aligns motion direction or eyeline across the cut without breaking text/costume asymmetry.
2. **Eye & center-of-mass lock**: Keep focal jump (`eye_mean_x/y` distance) tight so the viewer's eye lands cleanly on the next action without hunting. Apply gentle static per-slot framing (`static_reframe_x/y`, clamped `±0.06`) with **zero per-frame jitter**.
3. **Scale & energy continuity (zero momentum crashes)**: Never follow a frantic frontal attack/sprint with static wide backs of characters or empty background plates. Pair holds with purposeful tension/anticipation, never accidental cool-downs.
4. **Palette & luminance control**: Keep `|mean_luma_A - mean_luma_B|` smooth and cohesive inside the fight's visual world; avoid harsh unmotivated dark->bright whiplash.
5. **Baked-in aspect bars & internal cuts**: Confirm `internal_cuts == 0`, zero burned JP/EN text/watermarks, and rely on `auto_crop_letterbox` only for genuinely letterboxed source files.

## Strict Preset Gating Discipline
Every slot must pass `src.editor.flow_presets.select_preset(slot, next_slot, recent_presets)` with **zero rejections**:
- **`fusion_carry`**: Primary workhorse for fast movement, orbital swings, and non-match directional transitions (asymmetric concave ease-in -> convex ease-out, zero mid-shot blur).
- **`speedgraph_whip`**: Strictly gated to **truly fast clips (`fb_mag >= 0.011`)** on crisp strikes/smears/bursts. Never force on slow holds.
- **`impact_shake`**: Sparingly reserved for genuine `explosion_impact` / heavy collision beats ONLY — **max `2` per edit, cooldown `>= 4` slots**, short damped trauma burst (zero constant wobble / motion sickness).
- **`cinematic_breath`**: Strictly for `dramatic_hero_hold` / `hold` anticipation and hero-establishing beats (rock-steady framing, gentle slow scale drift, optional `4f` cross-dissolve where ending framing matches cleanly).

## Source Hygiene & Technical Assertions
Every storyboard build script must assert:
- **Zero overlapping `[t_in, t_out]` ranges on the same parent file** (inside a single-world fight, **multiple non-overlapping shots/ranges from the same parent MP4 are encouraged** when chronologically/visually motivated; in cross-show showcases, keep unique parents + MD5s).
- **Zero blacklisted clips, banned tags, or `has_text==True` shots.**
- **Exact cumulative frame counts** (`f_start`, `f_end`, `n_frames`) matching the beat spec JSON (`total_frames`).
- **Real `probe_clip_duration` safety** (`t_out <= real_dur - 0.02`, safe window `>= slot_dur`).
- Print full cut-by-cut summary including `cos_sim`, `eye_dist`, `luma_jump`, preset counts, and overlap checks.

## Key Repo & Lab Interfaces
- Preset router & constants: `src/editor/flow_presets.py`
- Storyboard slot schema fields consumed by renderer & audio mixer: `idx`, `shot_id`, `parent_name`, `folder`, `path`, `t_in`, `t_out`, `f_start`, `f_end`, `n_frames`, `dur`, `role`, `is_drop`, `action_class`, `preset`, `fb_mag`, `fb_dx`, `fb_dy`, `fb_curl`, `orbit_dir`, `mean_luma`, `hero_center_stability`, `eye_mean_x`, `eye_mean_y`, `has_smear_exit`, `impact_max`, `hflip`, `static_reframe_x`, `static_reframe_y`, `pose_aligned`, `manga_invert_first`, `cross_dissolve_in_frames`, plus preset sub-dicts (`bridge_out`, `speed_graph`, `shake`, `breath`).
