# Audio Engineer — Role Memory (Hollywood Staff)

## Core Mission
Craft click-free, cinema-grade music pacing grids and peak-aligned layered anime fight foley that make viewers *feel* every anticipation build, reversal, sword clash, and explosion — never monotonous metronome edits and never muddy over loud music.

## Pacing & Phrasing Rules (Asymmetric `punch → punch → breathe`)
- **NEVER cut monotonic grids** (e.g. uniform 1.23s every bar). Mix snappy `0.45–0.75s` burst chains on rapid kicks/snares with deliberate `1.0–1.55s` hero/anticipation holds on downbeats and pre-drop risers.
- **Narrative Fight Arc Shape (~18–22s, 14–18 slots):**
  1. **Anticipation / Stare-Down** (`hold`, `1.2–1.6s`): low-energy build / pre-drop riser / silence-breath pocket.
  2. **Drop / First Clash** (`drop`, `0.9–1.3s`, `is_drop=True`): locked onto a real macro drop (`strength >= 0.65`).
  3. **Escalating Exchange / Sakuga Barrage** (`burst` + `flow`): tight `0.50–0.75s` whips alternating with `0.95–1.35s` carries.
  4. **Breath / Reversal** (`hold`, `1.1–1.5s`): contrast dip or power-up charge before the finale.
  5. **Festival Climax & Explosive Finale** (`burst` → `impact`): rapid strikes into a decisive final hit on a strong downbeat/kick.
- **Exact 24fps Quantization:** Every slot boundary is `round(t * 24) / 24.0`, verified `<= 30–35 ms` from a real `src.editor.audio.analyze` transient (drop, downbeat, kick, or snare).

## Dual-Bank SFX Architecture & Verified `peak_t` Offsets
Always align each WAV's **measured perceptual peak** (2ms smoothed envelope argmax, NOT file start) to the exact cut/impact frame `cut_t + offset_s - peak_t`.

- **CC0 Wyzowl Bank** (`C:\Users\aryas\Documents\animeeditorplus_projects\sfx\_bank\cc0_wyzowl\`) — bright air whooshes, tight swishes, cloth slides, risers, deep sub booms, massive slams:
  - `whoosh-fast-hard.wav` (`pk=0.091s`), `whoosh-fast-medium.wav` (`0.107s`), `whoosh-fast-soft.wav` (`0.095s`), `whoosh-medium-hard.wav` (`0.196s`)
  - `swish-hard.wav` (`0.056s`), `swish-medium.wav` (`0.074s`)
  - `reverse-whoosh-short-strong.wav` (`0.337s`), `riser-1s-strong.wav` (`0.977s`)
  - `foley-fabric-slide.wav` (`0.262s`), `foley-fabric-touch.wav` (`0.020s`)
  - `move-zoom-in.wav` (`0.495s`), `move-zoom-out.wav` (`0.036s`)
  - `boom-drop-medium.wav` (`0.018s`), `boom-drop-strong.wav` (`0.103s`), `boom-hit-strong.wav` (`0.038s`), `impact-deep-hard.wav` (`0.009s`)
  - `cinematic-slam-massive.wav` (`0.086s`), `cinematic-metal-massive.wav` (`0.014s`), `cinematic-drum-massive.wav` (`0.029s`)
- **Weapons Bank** (`C:\Users\aryas\Documents\animeeditorplus_projects\sfx\_bank\weapons\`) — dark weapon whips, sharp steel clashes, armor hits, sword rings (Adobe Audition EULA: OK inside rendered videos, NOT standalone redistribution):
  - Whips (`~1.9–2.4 kHz`, pair with bright Wyzowl swish): `Weapon Sword Whip 01.wav` (`0.084s`), `Weapon Sword Whip 02.wav` (`0.058s`), `Weapon Axe Whip 01.wav` (`0.070s`), `Weapon Staff Whip 01.wav` (`0.059s`), `Weapon Whips 01/02.wav` (`0.048s`/`0.046s`), `Weapon Sword Whips 01.wav` (`0.101s`)
  - Steel / Armor Clashes: `Weapon Broad Sword Hit Metal Deflect 01.wav` (`0.003s`), `Weapon Sword Hit Metal Light Hit 01.wav` (`0.006s`), `Weapon Sword Hit Metal 01.wav` (`0.005s`), `Weapon Sword Hits Sword 01/02.wav` (`0.027s`/`0.024s`), `Weapon Armor Hit 01/02.wav` (`0.007s`/`0.004s`), `Weapon Axe Hit Metal 01.wav` (`0.014s`), `Weapon Broad Sword Hit Metal Tink 01.wav` (`0.003s`)
- **Authentic DBZ / Energy Bank** (`C:\Users\aryas\Documents\animeeditorplus_projects\sfx\_bank\energy_dbz\`, 48 kHz stereo PCM + `manifest.json` with verified `peak_t` — sourced outside Git, zero dialogue/music bleed):
  - Ki Charge: `ki_charge_1.wav` (`dur=1.80s, pk=0.233s`), `ki_charge_2.wav` (`dur=2.05s, pk=1.677s`)
  - Laser / Beam: `laser_beam_1.wav` (`dur=1.85s, pk=0.049s`), `laser_beam_2.wav` (`dur=1.90s, pk=0.022s`), `laser_beam_fire.wav` (`dur=2.00s, pk=0.734s`)
  - Explosions: `explosion_big_1.wav` (`dur=2.36s, pk=0.051s`), `explosion_big_2.wav` (`dur=0.74s, pk=0.092s`)
  - Punches: `punch_heavy_1.wav` (`1.03s, pk=0.068s`), `punch_heavy_2.wav` (`0.36s, pk=0.053s`), `punch_heavy_3.wav` (`0.46s, pk=0.184s`), `punch_heavy_4.wav` (`0.36s, pk=0.078s`)
  - Aura / Vanish: `aura_powerup_1.wav` (`2.20s, pk=0.548s`), `vanish_whoosh_1.wav` (`0.90s, pk=0.340s`)

## Explicit `sfx_cue` Mapping (V9 Story-Driven Foley)
Every storyboard beat may declare `sfx_cue` so audio reinforces exact on-screen cause & effect:
- **`tension`**: subtle low `aura_powerup_1.wav` swell (HPF 160Hz, LPF 3600Hz) or clean open breath.
- **`charge`**: unmistakable `ki_charge_1/2.wav` rising across the charge slot into the launch/beam (+ light `riser-1s-strong.wav` when followed by `laser` or `explosion`).
- **`punch`**: crisp `punch_heavy_1..4.wav` peak-aligned at `cut_t` + bright `swish-hard/medium.wav` (`-20ms`).
- **`laser`**: unmistakable `laser_beam_fire.wav` / `laser_beam_1/2.wav` trimmed cleanly to slot + tail, `-2.5 dB` cosine music ignition pocket, `reverse-whoosh-short-strong.wav` (`-28ms`).
- **`explosion`**: `explosion_big_1.wav` (`+5ms`) + `boom-drop-strong.wav` (LPF 220Hz) + `cinematic-slam-massive.wav` (HPF 160Hz) + `-3.4 dB` cosine music pocket.
- **`sword_clash`**: `Weapon Sword Hits Sword 01/02.wav` / `Deflect` (HPF 900Hz) + `Weapon Sword Whip 01/02.wav` (`-12ms`) + bright `swish-hard.wav` (`-22ms`).
- **`whoosh_camera`**: stereo-panned `whoosh-medium-hard` / `whoosh-fast-hard` (HPF 180Hz) + `foley-fabric-slide.wav` (+ subtle `vanish_whoosh_1.wav` on rapid energy leaps).
- **`silence_face`**: smooth `-4.5 dB` cosine music tension dip (no harsh cuts/clicks) + faint exhale only after loud hits; coils `riser-1s-strong.wav` into an immediately following `explosion` / `sword_clash` / `impact_shake` finale.

## Preset-Driven Layering Recipes
- **`fusion_carry`**: bright whoosh (`-15ms`, HPF 180Hz) + cloth slide/touch (`+18ms`, HPF 200Hz) + optional low-gain orbit zoom hint.
- **`speedgraph_whip`**: crisp tight swish (`-22ms`, HPF 260Hz) + weapon whip (`-8ms`, HPF 170Hz) + steel accent (`+2ms`, HPF 1100Hz, alternating/sparing on sword & strike cuts). Duck mid-chain rapid bursts (`0.84x`) to avoid listener fatigue.
- **`impact_shake`**: pre-cut reverse-whoosh riser (`-32ms`, HPF 220Hz) + **smooth cosine music pocket (`-2.8 dB`, 30ms down / 80ms hold / 200ms up)** + deep sub boom (`+8ms`, LPF 240Hz) + massive slam (`+2ms`, HPF 130Hz) + metal/armor clash (`0ms`, HPF 900Hz) + subtle metal ring tail (`+35ms`, HPF 2800Hz). Optional `riser-1s-strong.wav` leading into an explosive finale.
- **`cinematic_breath`**: **NO harsh whoosh!** Clean open music breath, or ultra-soft air exhale (`whoosh-fast-soft.wav` @ `0.07`, LPF 4500Hz) only when settling down after an `impact_shake` or `speedgraph_whip`.

## Click-Free Mixing & Limiting Pipeline (Mandatory)
1. **Never** confuse `storyboard["audio_path"]` (rendered output WAV) with `beat_spec["audio_path"]` (raw music track).
2. Decode 48 kHz stereo `float32`, apply `18ms` fade-in / `240ms` fade-out on music bed (`* 0.90` headroom), and `6ms / 18ms` cosine fades on every SFX clip.
3. Zero-phase smooth cosine-tapered FFT HPF/LPF carving on non-sub SFX layers so they sit cleanly above 808s and kicks.
4. Rotate SFX pools across cuts; apply gentle motion-coupled stereo panning (`±0.35` max) from `fb_dx` / `orbit_dir`.
5. Pure `float32` numpy sum → RMS normalize to **`-11.5 dBFS`** → pre-limiter safety scale (`<= 0.96`) → FFmpeg:
   `asetnsamples=n=32:p=0,volume=<1/pre>,aresample=192000,alimiter=limit=0.81:attack=4:release=40:level=false,aresample=48000` → `pcm_s16le`.
6. **Mandatory Hygiene Gate (identical to `rotation_judge.py`):**
   - `clipped_samples == 0` (`|x| >= 0.995`)
   - `lp2k_clicks == 0` (2s FFT 2kHz LPF, `|d2| > 0.14`)
   - `rms_dbfs` strictly in **`[-11.9, -11.1]`** (`-11.5 ± 0.4 dBFS`).

## V10 3-Tier Proximity & Spotlight SFX Restraint (Mandatory)
User feedback from V9: *"SFX are dominating a bit too much — save SFX spotlight for key moments of action, otherwise they should be serving the main footage, not dominating... quieter on the ones that aren't as important or 'close to the camera'. Immerse the viewer."*

Every storyboard beat declares `sfx_tier`:
- **`spotlight`** (**strictly `2–3` key moments MAX per edit** — e.g. Moon Kick, Collapsing Star Roaring Cannon, Serious Punch, Vinland finale steel strike): full cinematic presence (`gain ~ 0.40–0.46`, smooth `-2.5 dB` cosine music pocket).
- **`close_action`** (close-to-camera strikes, clashes, beams): supportive, **never dominating** (**`-7 to -9 dB` quieter than spotlight**, `gain ~ 0.16–0.21`, **`0 dB` music duck** — music leads!).
- **`distant_ambient`** (wide sweeps, distant blasts, rapid whips): subtle atmospheric glue (**`-13 to -16 dB` under music**, `gain ~ 0.08–0.11`, **gentle `5.5 kHz` LPF** for real acoustic distance, `0 dB` duck!).
- **`silent`** (establishing/still/breathing beats): **`0` SFX** — pure music immersion!

## V7–V9 User Taste Lessons
- V7 achieved **0 clicks, 0 clipping, `-11.50..-11.55 dBFS`** across all 3 mixes — keep that exact mastering chain.
- **V7 Verdicts:** `#1 FIGHT_SMEAR` **PASS** (punchy asymmetric `AKIRA` rhythm matched rapid strikes); `#2 VARIETY_PRESETS` **MIXED** (good action SFX, questionable clip chain); `#3 CENTRAL_HERO_ARC` **FAIL** (cool clips & audio, weak cross-show transitions).
- **V9 Verdicts:** Authentic `energy_dbz/` SFX sounded **awesome & fun**, just mixed too loud on non-key beats! Moving to **3-tier acoustic depth** + **generous breathing `2.0–3.8s` sakuga cuts** (capping stills `<=1.3s`) achieves cinema immersion.
- **A/B Raw Baseline Rule:** For `without` preset baselines, render the exact same music window + fades + `-11.5 dBFS` RMS / 192 kHz limiter **with ZERO layered SFX and ZERO music pocket ducking** so A/B comparisons are strictly fair and loudness-matched.
