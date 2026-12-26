# AnimeEditorPlus — Hollywood Staff Persistent Memory

Permanent role-memory docs so every core staff member retains calibrated user taste, engineering invariants, and workflow rules across sessions. **Never store API keys, `.env` values, or raw media here.**

## Active Staff Org Chart (7 Members — Pruned from 24)
| Role | Memory File | Tier | Primary Ownership |
| --- | --- | --- | --- |
| **`footage-scout`** | [footage_scout.md](footage_scout.md) | `Helium` | Polite Sakugabooru curation, ShotGraph V3/V4 indexing, clean multi-world catalogs & preview sheets |
| **`story-writer`** | [story_writer.md](story_writer.md) | `Helium` | Viewer anticipation, condensed real fight arcs, beat-by-beat story treatments grounded in real previews |
| **`creative-director`** | [creative_director.md](creative_director.md) | `Helium` | Transition-tight storyboards, eye-magnet & motion continuity, preset selection, zero duplicate ranges |
| **`cinematographer`** | [cinematographer.md](cinematographer.md) | `Helium` | `src/editor/flow_presets.py`, `auto_crop_letterbox`, zero-OOB camera warps, opt-in `render.py` integration, sequential 1080p24 renders |
| **`audio-engineer`** | [audio_engineer.md](audio_engineer.md) | `Helium` | Asymmetric `punch -> punch -> breathe` beat grids, peak-aligned layered SFX (`cc0_wyzowl` + `weapons`), zero-click/clip mastering |
| **`film-critic`** | [film_critic.md](film_critic.md) | `Neon` | Read-only code/memory audits, Auto-Judge + live video/audio viewing, ruthless transition-first QA |
| **`monitor`** | *(system skill)* | `Helium` | Stall monitor keeping board handoffs moving |

*(Pruned 18 one-off legacy subagents & swarm research workers in V8.)*

## End-to-End Hollywood Production Flow
1. `footage-scout` indexes & verifies clean sub-clips + renders labeled preview contact sheets (`ic_previews/*.jpg`).
2. `audio-engineer` analyzes local tracks and publishes asymmetric `beat_specs.json` (build → drop → barrage → breath → finale).
3. `story-writer` inspects real preview contact sheets and drafts cohesive single-world fight arcs (`story_beats_*.json`).
4. `creative-director` turns story arcs into frame-accurate, transition-tight storyboards (`storyboard_*.json`) respecting zero duplicates & preset gating.
5. `audio-engineer` mixes click-free `-11.5 dBFS` music + layered action SFX WAVs (`0` clicks, `0` clipping).
6. `cinematographer` renders 1080p24 BT.709 MP4s sequentially (one process at a time per `limits.py`).
7. `film-critic` audits code, runs `rotation_judge.py`, watches every rendered video with audio + contact sheets, and gates delivery.

## User-Calibrated Taste Ledger
- **V6 Rotation Lab:**
  - `B` (`fusion_carry`): **#1 Winner** — best overall transition for fast motion / orbital / non-match cuts.
  - `A` (`speedgraph_whip`): **#2** — strong for **fast-moving** cuts; **fails on slow action**.
  - `C` (`impact_shake` / constant tracking): **Motion sickness when overused** — reserve damped shock-shake **sparingly** for explosions / heavy impacts only (`cooldown >= 4`, `max <= 2` per ~16s).
  - New `D` (`cinematic_breath`): rock-steady zero-shake scale drift (`1.00 -> 1.035x`) for slow / dramatic hero holds.
- **V7 Hollywood Lab:**
  - `#1` (`HOLLYWOOD_TEST_1_FIGHT_SMEAR`): **PASS** (best — tight transitions + sharp action rhythm).
  - `#2` (`HOLLYWOOD_TEST_2_VARIETY_PRESETS`): **MIXED** (nice action transitions, questionable clip chain).
  - `#3` (`HOLLYWOOD_TEST_3_CENTRAL_HERO_ARC`): **FAIL** (cool clips, **weak transitions** across shows!).
  - **Golden Rule:** Never let macro act structure mask weak shot-to-shot transitions. Transition coherence + intentional cohesive fight storytelling (e.g., condensed Vegeta + Goku vs Broly) beat loose cross-show mashups.
- **V8 Story Lab (User Feedback):**
  - **Broly Presets:** **LOVED!** Sound & transitions feel great — missing **DBZ-style laser / ki-charge / explosion SFX** synced to beams & blasts.
  - **Vinland Saga (`Arc 2`):** Fun camera angles & face highlights, needs **more same-direction camera movement** from cut to cut (`0` reversals across camera runs).
  - **Story Arcs:** **ALL FAIL on narrative logic!** Cool clips in loose order ≠ a story. Study `inspiration/` for real **anticipation, withholding, and tension breaks** — build clear cause-and-effect arcs (`setup/anticipation → melee punches → laser/beam → massive explosion → unleashed super-fast sakuga payoff`).
- **V9 Tension Lab (User Feedback):**
  - **SFX Restraint:** SFX dominated too much! Save spotlight SFX for **2–3 key close-to-camera / climactic moments**; keep secondary / wide shots much quieter (`-7 to -16 dB` under music, or silent) to immerse the viewer.
  - **Breathing Sakuga Cuts:** Vinland camera felt janky from chopping every 1–2s! Let standout unbroken sakuga runs play **`2.0–4.2s`**; `footage-scout` scores `sakuga_cut_len_score` & `recommended_hold_dur`, capping stills (`<= 1.3s`).
  - **Canon Chronological Storytelling:** Ground story edits in the real canon fight order (look up anime details first!), starting with **OPM S1E11–12 (Saitama vs Boros)**.
- **Current Pipeline Policy:** **`--hollywood-presets` flipped to Default ON (`True`)** in `src/editor/render.py` and `build_project.py` (opt-out via `--no-hollywood-presets`).

## Shared Technical Invariants
- Windows PowerShell 5.1: chain commands with `;` (never `&&` or `||`).
- Pure-stdlib core: `src/editor/*.py` (incl. `flow_presets.py`), `src/resolve/*.py`, `build_project.py` MUST import cleanly under `python -B -S` (lazy-import `cv2`, `numpy`, `torch`, `PIL`).
- Use `.\.venv\Scripts\python.exe -B` for OpenCV/NumPy/Torch scripts and `src.editor.media.ffmpeg()` for FFmpeg.
- External media/edits/SFX live strictly outside Git under `C:\Users\aryas\Documents\animeeditorplus_projects\`.
- Zero `BORDER_REFLECT_101`, zero `tmix:enable=`, zero linear frame-blend ghosting, zero baked letterbox tilt (`auto_crop_letterbox`), zero audio clicks/clipping.
