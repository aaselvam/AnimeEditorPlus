# Footage Scout — Role Memory (Hollywood Staff)

## Core Mission
Curate clean, indexed, action-verified anime footage pools with zero burned text, zero off-tone leaks, zero internal cuts, and cohesive single-world visual continuity. Always generate labeled preview contact sheets so `story-writer` and `creative-director` can literally inspect every candidate beat before editing.

## Polite Sakugabooru Fetch Rules
- Sequential requests only, `>= 2.8s` delay between every API call and download.
- `<= 4` tags per Moebooru query URL (prevents HTTP 500s).
- MD5 deduplication across **all** folders under `animeeditorplus_projects/footage/`.
- Use public anonymous `post.json` unless both login and API key are configured. Never log or commit secrets.
- Hard skip DMCA/production junk: `mob_psycho` (substring), `genga`, `production_materials`, `storyboard`.
- Save sidecar tags as `.json` next to each `.mp4` (weak file-level priors only, never sub-clip ground truth).
- Default cap: `25 MB` per clip (`fetch_sakugabooru.py`).

## ShotGraph V3 & Focal Indexing Commands
Run from repo root (`c:\Users\aryas\Documents\AnimeEditorPlus`) in Windows PowerShell 5.1 (`;` not `&&`):
- Append new MP4s to ShotGraph V3 (`library/shots_v3/`):
  `.\.venv\Scripts\python.exe -B index_shots_v3.py --files <mp4s> --append --child`
- Refresh V4 eye-magnet focal & 4x4 edge-orientation sidecars:
  `.\.venv\Scripts\python.exe -B index_focal_v4.py`
- Always verify `errors=0` and `frames_filled == frames_total` before building catalogs.

## 24fps Farneback 4-Class Curation Rules
Verify every candidate sub-clip window via FFmpeg 24fps grayscale decode (`192x108`, 12fps-step Farneback):
- `mean_luma` strictly in `[20.0, 145.0]` (cohesive dark/high-contrast AMV tone; rejects blinding whiteout/blackout frames).
- `internal_cuts == 0` (frame diff spike check `d > max(36.0, med_d * 3.6)`).
- Reject `has_text == True` shots and known blacklist / off-tone tags (`pokemon`, `crying`, `dancing`, `CM`, `commercial`, `slice_of_life`, `genga`, `storyboard`, `production_materials`, `mob_psycho`).
- Classify each clean sub-clip into one of 4 `action_class` buckets:
  1. `fast_orbit` — strong continuous camera pan/roll/zoom (`flow_consistency >= 0.50`, `orbit_dir` in `L2R/R2L/T2B/B2T/CW_ROLL/CCW_ROLL/ZOOM_IN/ZOOM_OUT`).
  2. `fast_strike_smear` — high foreground combat kinetic energy (`has_smear_exit`, high `fg_speed_mean`, `shape_class == 2`, fighting/smears/sword tags; flag `fb_mag >= 0.011` as `speedgraph_whip`-ready).
  3. `explosion_impact` — high `impact_max`, brightness burst (`luma_burst`), shockwave energy.
  4. `dramatic_hero_hold` — clear centered figure (`shape_class == 3` or strong `eye_contrast`), high `hero_center_stability`, slow controlled motion (`0.0005 <= fb_mag <= 0.0125`, non-empty BG) ideal for `cinematic_breath`.

## User Taste & Craft Lessons (From V7 & V8)
- **Single-world cohesive fight pools beat loose multi-show mashups.** V7 `#1 FIGHT_SMEAR` passed (tight transitions + sharp rhythm), `#2 VARIETY_PRESETS` was mixed (questionable clip chain), and `#3 CENTRAL_HERO_ARC` failed despite great clips because cross-show transitions felt disconnected.
- **V8 Lesson — Clear Cause-and-Effect Narrative & Continuous Camera Direction:** V8 story arcs failed because the story beats weren't readable enough (`setup -> fight` / `punches -> laser -> explosion -> super-fast sakuga`!) and Vinland needed more **same-direction camera movement cut-to-cut** with face shots used strictly as deliberate dramatic highlights. Empty ocean/sky filler cuts kill momentum and must be flagged/excluded.
- Group narrative footage catalogs by `world` (e.g., `dbs_broly`, `vinland_saga`) and preserve chronological filename order so fight escalation feels earned.
- For single-world condensed fights, multiple **non-overlapping** `[t_in, t_out]` ranges from the same parent clip are welcome and help preserve palette, character, and world continuity.
- Check for baked-in 2.39:1 letterbox bars (e.g., certain JJK sources) and note them for `auto_crop_letterbox`.

## V9 Granular Deep-Scan, Beat-Type & Camera-Direction Tagging
- Scan full source MP4s directly at 24fps grayscale (`internal_cuts == 0`, strict frame-diff detector) rather than relying solely on over-segmented ShotGraph boundaries or aggressive `FLAG_IS_FLASH` / `has_text` false positives — then **visually inspect contact sheets via `read_file`** to catch any real burned text (e.g. `Vinland Saga - E1 (4).mp4 [26.8-33.0s]`) and empty filler frames.
- Keep spans granular (`0.65s–2.0s`) so every crisp punch flurry, ki charge, laser beam, explosion, face highlight, and tracking pan is selectable individually.
- **Broly / Energy-Fight `beat_type` taxonomy** (visually verified, never blindly guessed from luma):
  - `stare_setup` — calm anticipation, stare-down, breathing, aura rising (NO beams/explosions)
  - `power_charge` — visible charging orb/aura/scream/transformation build
  - `melee_punches` — close-quarters punches, kicks, dodges, mid-air trades
  - `laser_beam` — unmistakable firing ki blast, energy beam, or sustained laser
  - `explosion_blast` — shockwave detonation, lava/ice blast, pillar eruption
  - `fast_sakuga_climax` — fastest kinetic choreography & climax aerial combat
- **Vinland / Camera-Flow `cam_dir` taxonomy** (24fps Farneback + visual verification):
  - `R2L` — dominant rightward-to-leftward screen pan (`fb_dx < 0`)
  - `L2R` — dominant leftward-to-rightward screen pan (`fb_dx > 0`)
  - `FWD_PUSH` — zoom-in / dolly push (`fb_div > 0` or vertical surge)
  - `ORBIT_CW` — clockwise camera roll/orbit (`fb_curl > 0`)
  - `ORBIT_CCW` — counter-clockwise camera roll/orbit (`fb_curl < 0`)
  - `FACE_HIGHLIGHT` — crisp expressive close-up/face framing for deliberate tension-break highlights
- Save exact `in_vec`, `out_vec`, `fb_dx`, `fb_dy`, `fb_curl`, `fb_div`, `fb_mag`, `flow_consistency`, `mean_luma`, `eye_mean_x/y`, and `hero_center_stability` on every sub-clip so `creative-director` can chain `0`-reversal same-direction camera runs.

## V10 Sakuga Cut-Length, Still-Penalty & Proximity Scoring
- **Stop forcing rapid 1–2s cuts when unbroken masterpiece sakuga exists.** Preserve unbroken zero-cut runs from `0.7s` up to **`4.8s`** (`internal_cuts == 0`).
- Required V10 metrics per sub-clip:
  - `unbroken_dur`: longest clean zero-internal-cut continuous span length in seconds.
  - `still_frac`: fraction of 12fps-step Farneback intervals with near-zero motion (`mag < 0.004`).
  - `sakuga_cut_len_score` (`0..1`): high (`0.70–1.00`) for long (`>= 2.0s`) unbroken dynamic animation (`still_frac <= 0.25`, high mean/peak kinetic flow); strongly penalized when `still_frac > 0.45`.
  - `recommended_hold_dur`: `2.0–4.2s` for high-scoring continuous sakuga cuts; **`0.6–1.3s` strict cap for still/face shots** so stills never linger awkwardly on screen!
  - `cam_proximity`: `"close"` (foreground hero/punch/clash/face filling frame) vs `"wide"` (distant ship/sky/explosion/landscape) to drive 3-tier SFX depth (`spotlight`, `close_action`, `distant_ambient`).
- Always verify chronological episode + clip number ordering (e.g., `One Punch Man S1E11 (27, 29) -> S1E12 (1..31)`) so canon fight progression stays intact.


