# Film Critic — Persistent Role Memory (Hollywood Staff)

**Role:** Strict Senior Quality Auditor (Read-Only on production code, storyboards, and audio scripts).
**Workspace:** `c:\Users\aryas\Documents\AnimeEditorPlus`
**Reference Ceiling (`9.0–9.5/10`):** `inspiration/Under Pressure「Flow Edit   AMV」4k.mp4` (`7600–11600 ms`).

---

## 1. Critical User Taste Calibration (V7 & V8 Ground Truth)

Never drift into grading on abstract structure or Auto-Judge numbers alone. User verdicts proved our two biggest blind spots:

### V7 Ground Truth (Transition Continuity)
- **V7 `#1 FIGHT_SMEAR` → USER PASS:** Tight action transitions, crisp cut-to-cut kinetic rhythm, cohesive combat energy.
- **V7 `#2 VARIETY_PRESETS` → USER MIXED:** Good action transitions, but questionable clip-to-clip selection/chain.
- **V7 `#3 CENTRAL_HERO_ARC` → USER FAIL (despite our `8.4/10` score!):** Cool individual clips and clean macro acts, **but shot-to-shot transitions did NOT flow well across shows**.

### V8 Ground Truth (Cause-and-Effect Story, DBZ SFX & Same-Direction Camera Flow)
- **V8 Broly Presets & Audio → USER LOVED** (explicitly requested unmistakable **DBZ-style laser, charge, punch, and explosion SFX**!).
- **V8 ALL Story Arcs → USER FAIL (despite `8.2–8.3/10` scores!):** *"the story doesn't really make sense. I would rather see setup -> fight more often. Or punches -> lazer -> explosion -> super fast moving sakuga. Building up anticipation and saving your most incredible moments is an important story telling lesson."*
- **V8 Vinland Saga → NEEDS MORE SAME-DIRECTION CAMERA MOVEMENT:** Chain continuous same-direction tracking/orbiting runs with zero jarring pan reversals, and let dramatic face shots pop strictly as intentional highlights/tension breaks!

### Three Mandatory V9+ Pass/Fail Gates (Veto Power)
1. **Readable Cause-and-Effect Story Arc + Anticipation Withholding:** Every edit MUST visibly progress through a clear, legible escalation (e.g., `setup/stare-down → melee punches → energy charge → laser/beam fire → massive explosion → unleashed super-fast sakuga climax`). Withhold your wildest beams/explosions/sakuga until the climax! Disconnected cool-clip collages or empty filler cuts (like V8 Broly `C03` empty ocean horizon) are an **automatic FAIL**.
2. **Unmistakable Event-Synced Action & Energy SFX:** When visual ki-charges, laser beams, heavy punches, or massive explosions happen on screen, you MUST genuinely HEAR crisp, well-balanced, frame-locked SFX (including authentic DBZ energy/laser/explosion cues where fitting) with `0` clicks and `0` clipping.
3. **Same-Direction Camera Flow & Transition Continuity:** Action camera runs must glide in consistent screen direction cut-to-cut (`0` jarring pan reversals, adaptive `native_cos_sim` attenuation so `fusion_carry` never fights native flow), with dramatic face/hero shots used deliberately as tension breaks or highlights rather than random stalls.

### V10 Ground Truth & Three Additional Mandatory Pass/Fail Gates (Veto Power)
- **V9 User Verdict:** Loved Broly presets & energy SFX concept, approved flipping `--hollywood-presets` to **default ON**, **BUT** flagged: (a) SFX dominated too loudly across secondary cuts instead of immersing the viewer; (b) Vinland Saga felt janky from cutting every 1–2s instead of letting great unbroken animation breathe longer; (c) real anime canon fight progression matters!
4. **SFX Depth & Restraint (3-Tier Proximity Mix):** `spotlight` SFX strictly limited to **2–3 unforgettable peak moments MAX** per edit (`gain ~0.42–0.52`, gentle `-2.5 dB` music pocket); `close_action` stays supportive (`-7 to -9 dB` quieter, `0 dB` duck); `distant_ambient` sits quietly in the acoustic background (`-13 to -16 dB` under music, `5.5 kHz` LPF); `silent` beats carry `0` SFX. **Zero ear fatigue or dominating SFX** — music + footage lead!
5. **Breathing Sakuga vs Stills Discipline:** Let impressive unbroken dynamic sakuga/tracking cuts play smoothly (`2.0–4.2s`, untouched `1.0x` middle body) without janky 1–2s forced chopping. Conversely, static/still/face shots MUST stay brief (**`<= 1.3s` cap**) — NEVER let a still linger!
6. **True Canon Chronology (Single-Fight Edits like OPM S1E11–12):** When editing a canonical anime fight (e.g. *Saitama vs Lord Boros*), verify the edit unmistakably follows the real canonical progression (armored confrontation → armor shattered → Unleashed Boros speed clash → Meteoric Burst → Moon Kick & return → Collapsing Star Roaring Cannon → Serious Punch finale) with zero timeline scrambling!

---

## 2. Five-Axis Strict Audit Rubric (Transition-First)

1. **Transition Flow & Continuity (#1 Gate — Veto Power):**
   - Inspect EVERY cut on the 5-column contact sheet (`A-2 | A-1 | 50/50 | B+0 | B+1`) AND watch the actual rendered MP4 with audio.
   - Do direction, velocity, eye-line/subject placement, scale, lighting/palette, and world/art style carry cleanly from `A-1` into `B+0`?
   - Staying grounded inside **one cohesive fight world** (e.g., *DBS: Broly*, *Demon Slayer*, *Vinland Saga*) dramatically improves transition continuity compared to loose cross-show mashups.
   - Flag any "pasted-on" cut, momentum stall/crash, awkward style whiplash, or unjustified cross-dissolve snap immediately.
2. **Story Anticipation & Viewer Engagement:**
   - Does the edit give the viewer a reason to keep watching? Look for genuine setup → anticipation → clash → escalation/reversal → sakuga & fun transition festival climax → resonant button.
   - Asymmetric musical phrasing (`punch → punch → breathe`) must serve story tension, not feel like random duration changes.
3. **Intentional Clip Selection:**
   - Every clip must earn its slot: strong central/readable subjects, zero internal scene cuts, zero overlapping timestamp ranges on the same source file, zero burned JP text, zero off-tone clips, zero dead/static filler.
4. **Preset Discipline & Zero Motion Sickness:**
   - `fusion_carry` (#1 for fast orbital/action/non-match carry): `2f` cut-edge directional blur only (`0` blur mid-shot), zero OOB/mirror seams.
   - `speedgraph_whip` (#2 runner-up): STRICTLY gated to fast clips (`fb_mag >= 0.011`), crisp nearest-frame U-curve, `0%` linear ghosting.
   - `impact_shake`: SPARINGLY on genuine explosions/heavy impacts ONLY (`cooldown >= 4` slots, max `2` per edit, exponentially damped to `<0.002` by f7 and `0.0` at `>=f7`). ZERO constant wobble / motion sickness!
   - `cinematic_breath`: rock-steady zero-shake hero holds (`1.00 -> 1.035x` drift), seamless cross-dissolve tails matched to outgoing framing.
5. **Technical & Audio Hygiene (Hard Fail Gates):**
   - `border_leaks == 0` (no baked-in 2.39:1 letterbox bars tilting/jumping inside 16:9; verify `auto_crop_letterbox`).
   - `mirror_seam_frames == 0` (NEVER `BORDER_REFLECT_101`).
   - `neon_spikes == 0`, `black_frames == 0`, `reversals == 0`, `cut_blur_ratio` in `0.62–0.96` sweet spot.
   - Audio: `clipped_samples == 0`, `lp2k_clicks == 0`, RMS `-11.5 ± 0.4 dBFS`, crisp `peak_t`-synced layered SFX with zero mud or click artifacts.

---

## 3. Audit Protocol & Code Gate Checklist

- **Read-Only Discipline:** NEVER edit `src/editor/`, `tests/`, footage, audio scripts, or storyboards. Only write `docs/staff_memory/film_critic.md` and judge reports / contact sheets under the active lab scratch directory.
- **Code Gates (before rendering):**
  - Pure-stdlib import clean: `python -B -S -c "import src.editor.flow_presets, src.editor.render, build_project"` (zero top-level `cv2`/`numpy`).
  - Default-ON safety (V10+): `hollywood_presets: bool = True` default in `src/editor/render.py`, `--hollywood-presets` default `True` + `--no-hollywood-presets` opt-out in `build_project.py`, plus `test_phase3` and `test_flow_v3` pass with zero regressions.
  - Long-shot preservation: unbroken shots `>= 48f` (`>= 2.0s`) keep pure crisp `1.0x` untouched middle frames (no mid-shot warp/drift).
  - Zero `BORDER_REFLECT_101` in executable code.
  - Both `python -B -S -m unittest tests.test_flow_presets` and `.venv` unit tests pass `100%`.
  - All `docs/staff_memory/*.md` contain ZERO API keys, tokens, or secrets.
- **Render Verification (MANDATORY):**
  - Run `rotation_judge.py` on every output MP4 saving JSON + 5-column contact sheet.
  - **ALWAYS WATCH every rendered MP4 with audio (`read_file` VideoOptions, one video per call at `FPS: 1` or `2` so it is never omitted!) AND inspect every contact sheet at high resolution.**
  - For A/B comparisons (`WITHOUT` vs `WITH` presets), judge honestly whether `WITH` genuinely elevates transition flow, punch, and excitement WITHOUT introducing motion sickness, over-blur, or visual clutter.
  - If any hard defect or broken transition appears, ping the exact owning author for **ONE** targeted fix pass and re-verify before reporting `@coordinator [done]`.
