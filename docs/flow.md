# Flow search

File: `src/editor/flow.py`

The beam planner chooses shots by how the touching frames move. A kick is a bonus. A strong action can skip a beat.

## Segments & Link Units

`segments_for(track, brief=None)` extracts fat-trimmed, quality-scored highlight segments directly from 10 fps motion samples. When a director `brief` or vision-logged `story.json` moments are present (or kinetic highlights are sparse), it calls `handles.story_segments` to combine vision-anchored moments, editorial visual-shot sub-clips (`expressive_salience`), and kinetic highlights (`highlight_segments`). Otherwise it uses `handles.highlight_segments` directly (falling back to the handle card when raw samples are absent):

- Dead ranges (truly dark/flat/still gaps and fades) are illegal; dark impact frames stay alive
- Bloated low-salience windups and static tails are trimmed to organic action onset and follow-through settle valleys
- Multiple buried peaks inside long clips (30–150s) are surfaced across the full timeline
- A rising swing is never an out point

For kinetic flow link discovery, `handles.extract_link_units` segments each clip along `visual_shot_cuts`, direction inflections, and impact peaks into `0.50–3.2 s` atomic action units carrying sliding `in_window`/`out_window` bounds, 3-cel `enter_sig`/`exit_sig` descriptors (motion, camera, foreground grid, EOH, and glow anchor), `action_type`, `in_place_jitter`, `coherent_travel`, and `can_hflip`/`can_reverse` flags.

## Pair cost & Transforms

`pair_cost` scores the outgoing frame of the previous shot against the incoming frame of the next shot.

Lower is better. The terms are:

- direction of travel (`rel_mag` luminance-normalized + vector cosine)
- speed match
- foreground position and 4×3 `fg_grid_cost`
- edge-orientation histogram match (`eoh_cost`)
- camera agreement, plus zoom/roll agreement (`z_roll_cost`)
- scale gap from blob or fill
- motif match bonus (`motif_bonus`)
- a penalty when moving action lands on a held frame
- a bonus when an impact or follow-through continues into more action
- optional schema-3 CLIP (`fg_vector` and `fg_vector_hflip` via `0.45 s` shot-bounded lookup) and tag terms

`best_transform_for_pair` evaluates identity, `hflip`, edge-safe `reframe` (`1.0–1.38×`), `reverse`, `bounce_tail` (outgoing tail reversal), and gated `vflip` in O(1) algebra without rescanning, recording `transform` and `transform_lift`. `plan_join_transition` jointly chooses `match`, `whip_*`, `whip_zoom_in`/`out`, `spin_*`, `glow_match`, or `luma_portal_*` along with `transition_anchor_xy` during beam expansion. `match_cut_score` exposes the normalized 0–1 visual match-cut quality for choreography and scoring.

## Search

`search(..., brief=None)` precomputes a sparse Top-K link graph over atomic action units and keeps a beam of width 8 (or at least 10 when the brief has `must_include` climax anchors) for up to `max(36, int(duration * 1.6))` steps. When `note` is passed with `brief=None`, `search` builds a deterministic `local_brief` automatically.

Beam states track exact `used_spans` (`(clip_id, in, out)`), `clip_counts`, `recent_clips`, `used_anchors`, transform/portal budgets, directional momentum chains (`chain_dir`), and `avoid_time`:

- Overlapping sub-clips (`>= 25%` of the shorter span) are hard-skipped whenever any non-overlapping eligible sub-clip remains (`+220` fallback if exhausted).
- Off-theme/violent (`avoid`) clips are never forced into an edit just to satisfy unused-clip coverage; once eligible clips are sampled, graduated spread and anti-ping-pong penalties favor distinct non-overlapping sub-clips from other clips.
- Future `must_include` climax anchors are reserved (`+95` penalty if used early) and decisively rewarded when placed in the target climax act (`-90` plus proximity bonus to `anchor_at`), with incoming `scale_gap` softened in `step_rank` (keeping `shot["flow"]` equal to exact `pair_cost`). Finished sequences pay `+120` per unplaced required anchor.

Sample and beat lookups use `bisect_left` over pre-indexed timestamp arrays, per-segment features and `direction_bias` are precomputed once, and `(left, right)` pair metrics are memoized across steps.

Beam states are ranked by **time-normalized cost per second** (`rank_cost / max(0.5, t)`), combining a neutralized cut baseline (so adding extra cuts never earns free negative score), calibrated kinetic duration pacing (`0.50–1.35 s` flurry/drop links, `2.4–4.2 s` coherent ride-outs gated against `in_place_jitter`), musical phrase pacing (`_phrase_pacing_cost`), elastic beat snapping (`_elastic_snap`), internal impact-peak alignment, coherent action density reward, and beat bonuses. Every output shot carries `planned_transition`, `transition_anchor_xy`, `transform`, `transform_lift`, `action_type`, `in_place_jitter`, and `coherent_travel`, while `shot["flow"]` continues to report the exact `pair_cost`.

## Dynamic beat timing & elastic snapping

For multi-phrase windows (`>= 8s`), `search` reads `audio.segment_phrases` and guides shot lengths to match each phrase's pacing mode:

- `flurry` phrases reward quick `0.75–1.95s` connector cuts, relax consecutive short-shot damping, and enable rapid motif-montage cuts on dense sections.
- `ride` phrases reward sustained `3.6–6.85s` high-salience hero ride-outs (with a flow-first fallback when no hero clips exist) and reward aligning a hero shot's internal impact peak onto an internal kick.
- `build` phrases favor `2.0–4.5s` lead-ins ending on the drop boundary.

`_build_snap_targets` merges phrase boundaries, kicks, `snares`, `risers`, `sub_beats`, and any user transition marks as micro-rhythm snap targets. `_elastic_snap` pulls a segment's natural out-point onto a nearby target via gentle speed scaling (`0.85x–1.38x`), preserving the full source excerpt `[in, out]` without chopping follow-through. When the user marked cut spots, `_force_user_cut` lands the current shot on the next mark whenever the clip can reach it, and crossing a mark is penalized. For anchored climax moments, `planned_apex` unlocks kiss-on-the-beat timing so the emotional apex lands directly on the target beat. `_fit` locks beat-snapped cuts directly to cumulative 24-fps target frames to prevent cumulative rounding drift. Finished sequences are ranked and the top 3 (each carrying its `phrases` list) are returned.

Previously this search took 9.3 seconds on the warm yutapon preview; after indexing and memoization, the synthetic 690-segment benchmark completes in ~167 ms (uncapped CPU). See [bottlenecks.md](bottlenecks.md).

## Fit

`_fit` converts the chosen excerpts into timeline shots whose starts and ends land on frames. The last shot is stretched or trimmed so the cut ends on the requested duration.

## Flow V3 (`src/editor/flow_v3.py`, `src/editor/choreographer.py`, `src/editor/shot_schema.py`)

When `library/shots_v3/` is present, `director.direct()` uses **Hierarchical Choreography + Dynamic 8 fps Frame-Stream Hunting** instead of rigid pre-cut sub-clips:

- **Cut-only `ShotGraph V3` (`index_shots_v3.py`):** 172 indexed clips -> `5,616` shots, `29,229` frames, `3,175` `impact_bridges`, `90.4%` active duration recovered (`3,654.9s` vs `3.35%` old).
- **Act Blueprint (`choreographer.py`):** exact 24 fps quantized pacing waves (`SETUP_TENSION`, `RISER_ACCEL`, `BREATH_GATE`, `DROP_FLURRY`, `HERO_RIDEOUT`, single finale `MOTIF_CALLBACK`), distinct-parent Motif-Chain mining, and Gumbel+DPP portfolio diversity.
- **3-Stage Dynamic `[t_in, t_out]` Hunter (`flow_v3.py`):** stride-4 inverted bucket recall (`identity` + `hflip` only; `vflip`/`rot180` hard-banned), `±3` `0.125s` fine boundary sliding clamped to `[in_t, out_t]`, analytical micro-reframe (`1.0–1.22×`), white-paper genga & empty-bg filtering, luma/world stickiness, and drop/impact-only `impact_portal` typing.
- **Unified Physics:** full `velocity.py` splines coupled across `dry_flow` `"cut"` joins (`target=2.6`), pre-decimation 48 fps `format=gbrp,tmix` shutter blur, `BORDER_REFLECT_101` cubic-bezier bridges (`motion_compositor.py`), and `judge.verify_join_strips()`.

## CLIP switch

`USE_CLIP` defaults to `"auto"` (loads cached CLIP vectors when available). `preview_flow.py` can override it from the chosen mode.
