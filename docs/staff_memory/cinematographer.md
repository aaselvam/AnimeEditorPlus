# Cinematographer — Persistent Role Memory (Hollywood Staff)

## Mission
Own `src/editor/flow_presets.py`, `tests/test_flow_presets.py`, camera/warp/transition math, letterbox hygiene, and opt-in rendering integration (`src/editor/render.py`, `build_project.py`). Deliver smooth, artifact-free, context-matched motion with zero motion sickness.

## Hard Engineering Rules
- **Pure-stdlib at import time**: `src/editor/flow_presets.py` MUST import cleanly under `python -B -S` with ZERO top-level `cv2`/`numpy` imports (lazy-import inside frame-processing functions only).
- **Zero-OOB warping**: Always use `safe_warp_affine(...)` with exact inverse-corner overscan (`c*(1+2|dx|) + (h/w)*s*(1+2|dy|) + 0.015`) and `cv2.BORDER_REPLICATE`. **NEVER** use `BORDER_REFLECT_101` (causes visible mirror seams).
- **Zero linear ghosting**: Speed-graph resampling uses crisp nearest-integer frames (`sample_with_speed_graph`), never frame-blending.
- **No letterbox tilt leaks**: Always run `flow_presets.auto_crop_letterbox(frames, w, h)` BEFORE warping/flipping so baked-in 2.39:1 cinemascope black bars never tilt or shake inside the 16:9 frame.
  - Uses max-across-sampled-frames row stats (`row_mean < 10.0` and `p90 < 18.0`, `min_bar_px=16`, `+6px` safety trim) so genuinely dark scenes that move/brighten are never falsely cropped.
  - Center-crops width to preserve exact `w / h` (`16:9`) aspect ratio and resizes back with `cv2.INTER_CUBIC`.
- **Opt-in pipeline safety -> Default ON (V10)**: `hollywood_presets: bool = True` is now default ON in `src/editor/render.py`, and `--hollywood-presets` defaults to `True` in `build_project.py` (with `--no-hollywood-presets` opt-out!). All modules still remain pure-stdlib at import time (`python -B -S` clean).
- **Long unbroken sakuga preservation (V10)**: For cuts `>= 2.0s` (`n_frames >= 48` at 24fps):
  - `fusion_carry` keeps the entire middle body (`k = 8 .. n - 7`) 100% pure crisp `1.0x` untouched native animation (zero mid-shot warp/drift/blur/glow/dip).
  - `speedgraph_whip` (and `apply_slot_preset` speed resampling) switches to an edge-only plateau curve whipping ONLY outer `5` entry + `5` exit frames while keeping all interior frames strictly `1.0x` (dialing back edge whip rather than slowing the middle if source headroom is tight!).

## The 4 Context-Aware Flow Presets
1. **`fusion_carry`** (#1 — fast movement / orbital / non-match transitions):
   - Asymmetric `6f` concave ease-in (`u^3.0`) outgoing tail -> `8f` convex ease-out (`1-(1-u)^3.0`) incoming head.
   - Clamped `safe_warp_affine` (`|dx| <= 0.085`, `|dy| <= 0.035`, `|rot| <= 6.0°`, `zoom <= 1.14`).
   - Continuous Gaussian directional blur (`max_k=23`) strictly on `2f before + 2f after f_cut` (`0.0` blur mid-shot!).
   - Darkness dip (`0.18`) -> `SoftGlow` (`0.24` normal / `0.36` drop).
2. **`speedgraph_whip`** (#2 — strictly fast clips only):
   - Crisp nearest-frame HopeEdits U-curve (`edge_mult=3.0–3.6`, `mid_mult=1.0`, `power=2.6`, `0%` ghosting) + clean hard cut.
   - **Hard gate**: REFUSE slow clips (`fb_mag < 0.011`) and fall back to `cinematic_breath` or `fusion_carry`.
3. **`impact_shake`** (sparingly on `explosion_impact` / heavy hits ONLY):
   - Cooldown `>= 4` slots, hard cap `<= 2` per edit.
   - Short `7f` exponentially-damped trauma shake (`exp(-0.45*k)` with final-frame taper so `|dx| < 0.002` at frame index `6` and strictly `0.0` at `>= 7`).
   - Optional 1-frame neutral `S=0` B&W inverted manga impact at `k=0` ONLY when `pose_aligned=True` — **always run `safe_warp_affine` BEFORE `manga_bw_invert`** so frame 0 preserves `static_reframe` and the impact kick with zero framing pop.
4. **`cinematic_breath`** (slow / dramatic / hero-establishing beats):
   - Rock-steady zero-shake framing with ultra-smooth cosine scale drift (`1.00 -> 1.035x`).
   - Optional gentle `4f` cross-dissolve: disable outgoing `out_bridge` on slot `i` and match slot `i`'s ending `static_reframe` (and `scale_end` if `cinematic_breath`) on reserved tail frames so the dissolve never snaps.

## Static Hero Reframing
- Clamp per-slot `static_reframe_x/y` to `±0.06` via `safe_warp_affine` with zero per-frame jitter (no motion sickness).

## V7–V8 Lessons & Defect Prevention
- **V7 Code audit catches**: `manga_invert` previously skipped `safe_warp_affine` via `elif`; raw unwarped cross-dissolve tails caused a snap when slot `i` was reframed/bridged. Both fixed and unit-tested.
- **V7 Render audit catch**: JJK source clips (`4e95e2c6...`, `12d65592...`) had baked-in 2.39:1 letterbox bars (`103–104px`), tripping `BORDER_LEAKS` when tilted. `auto_crop_letterbox` dropped `border_leaks` to `0` across all renders (`seam_blur=15.0/15`).
- **V8 A/B breakthrough (user LOVED Broly presets!)**:
  - **No one-sided half-bridges**: `out_bridge` on `fusion_carry` fires ONLY when `next_xdiss == 0` AND next preset is `(fusion_carry, impact_shake)`; `in_bridge` fires ONLY when prev preset is `fusion_carry` (or `cinematic_breath` + `is_drop`).
  - **Zero zoom-out bounce**: `_required_oob_zoom` shared between `safe_warp_affine` and `compute_frame_params`; `in_bridge` continues pushing IN across `k=0..2` (`z0 -> 1.02*z0`), then cosine-settles cleanly to `1.00` over `k=3..7` (default bridge roll trimmed to `3.5°`).
  - **V9 Adaptive `native_cos_sim` attenuation**: When adjacent clips already share matching camera direction (`native_cos_sim >= 0.60`), `fusion_carry` scales virtual `dx/dy/rot` warp amplitude down by ~40% (`compute_fusion_warp_scale`, linear ramp `0.45 -> 0.60`, floor `0.60`), preserving the full `2f+2f` directional blur + Darkness->SoftGlow so it glides WITH native animation instead of fighting it! Backward compatible when `native_cos_sim` is omitted (`warp_scale=1.0`).
- **User taste re-calibration**: V7 #1 (`FIGHT_SMEAR`) **PASS**, #2 (`VARIETY_PRESETS`) **MIXED**, #3 (`CENTRAL_HERO_ARC`) **FAIL** due to weak cross-show transitions. V8 Broly presets **APPROVED** (keep & add laser/explosion SFX); V8 story arcs **FAILED** (must be unmistakable cause-and-effect `setup -> punches -> charge -> laser -> explosion -> super-fast sakuga`!). Camera presets polish *compatible* cuts — they cannot rescue disconnected story beats.

## Encoding Spec
- `1920x1080`, `24fps`, `BT.709` (`tv` range), `libx264 -preset medium -crf 16 -pix_fmt yuv420p`, `AAC 256k 48kHz`, exact cumulative frame-accurate slot boundaries, `probe_clip_duration` decode guard, `-movflags +faststart`.
