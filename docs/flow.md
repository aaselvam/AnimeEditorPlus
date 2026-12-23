# Flow search

File: `src/editor/flow.py`

The beam planner chooses shots by how the touching frames move. A kick is a bonus. A strong action can skip a beat.

## Segments

`segments_for(track, brief=None)` extracts fat-trimmed, quality-scored highlight segments directly from 10 fps motion samples. When a director `brief` or vision-logged `story.json` moments are present (or kinetic highlights are sparse), it calls `handles.story_segments` to combine vision-anchored moments, editorial visual-shot sub-clips (`expressive_salience`), and kinetic highlights (`highlight_segments`). Otherwise it uses `handles.highlight_segments` directly (falling back to the handle card when raw samples are absent):

- Dead ranges (truly dark/flat/still gaps and fades) are illegal; dark impact frames stay alive
- Bloated low-salience windups and static tails are trimmed to organic action onset and follow-through settle valleys
- Multiple buried peaks inside long clips (30–150s) are surfaced and pruned to Top-K non-redundant highlights per clip across `connector` (`< 1.8s`), `action` (`1.8–3.8s`), and `hero` (`3.8–6.8s`) tiers
- A rising swing is never an out point

## Pair cost

`pair_cost` scores the outgoing frame of the previous shot against the incoming frame of the next shot.

Lower is better. The terms are:

- direction of travel
- speed match
- foreground position and 4×3 `fg_grid_cost`
- edge-orientation histogram match (`eoh_cost`)
- camera agreement, plus zoom/roll agreement (`z_roll_cost`)
- scale gap from blob or fill
- motif match bonus (`motif_bonus`)
- a penalty when moving action lands on a held frame
- a bonus when an impact or follow-through continues into more action
- optional CLIP (`fg_vector` when present) and tag terms

`_pair_metrics` memoizes these terms per `(left, right)` pair, and `match_cut_score` exposes the normalized 0–1 visual match-cut quality for choreography and scoring. `scale_gap` of 0.18 or more is treated as a close-up against a distant figure. That join stays expensive even if a kick is nearby.

## Search

`search(..., brief=None)` keeps a beam of width 8 (or at least 10 when the brief has `must_include` climax anchors) for up to `max(36, int(duration * 1.6))` steps. When `note` is passed with `brief=None`, `search` builds a deterministic `local_brief` automatically.

Beam states track exact `used_spans` (`(clip_id, in, out)`), `clip_counts`, `recent_clips`, `used_anchors`, and `avoid_time`:

- Overlapping sub-clips (`>= 25%` of the shorter span) are hard-skipped whenever any non-overlapping eligible sub-clip remains (`+220` fallback if exhausted).
- Off-theme/violent (`avoid`) clips are never forced into an edit just to satisfy unused-clip coverage; once eligible clips are sampled, graduated spread and anti-ping-pong penalties favor distinct non-overlapping sub-clips from other clips.
- Future `must_include` climax anchors are reserved (`+95` penalty if used early) and decisively rewarded when placed in the target climax act (`-90` plus proximity bonus to `anchor_at`), with incoming `scale_gap` softened in `step_rank` (keeping `shot["flow"]` equal to exact `pair_cost`). Finished sequences pay `+120` per unplaced required anchor.

Sample and beat lookups use `bisect_left` over pre-indexed timestamp arrays, per-segment features and `direction_bias` are precomputed once, and `(left, right)` pair metrics are memoized across steps.

Beam states are ranked by **time-normalized cost per second** (`rank_cost / max(0.5, t)`), combining a neutralized cut baseline (so adding extra cuts never earns free negative score), duration-pacing regularization, musical phrase pacing (`_phrase_pacing_cost`), elastic beat snapping (`_elastic_snap`), internal impact-peak alignment for hero ride-outs, interior highlight `quality` reward proportional to `play`, and beat bonuses. `shot["flow"]` continues to report the exact `pair_cost`.

## Dynamic beat timing & elastic snapping

For multi-phrase windows (`>= 8s`), `search` reads `audio.segment_phrases` and guides shot lengths to match each phrase's pacing mode:

- `flurry` phrases reward quick `0.75–1.95s` connector cuts, relax consecutive short-shot damping, and enable rapid motif-montage cuts on dense sections.
- `ride` phrases reward sustained `3.6–6.85s` high-salience hero ride-outs (with a flow-first fallback when no hero clips exist) and reward aligning a hero shot's internal impact peak onto an internal kick.
- `build` phrases favor `2.0–4.5s` lead-ins ending on the drop boundary.

`_build_snap_targets` merges phrase boundaries, kicks, `snares`, `risers`, `sub_beats`, and any user transition marks as micro-rhythm snap targets. `_elastic_snap` pulls a segment's natural out-point onto a nearby target via gentle speed scaling (`0.85x–1.38x`), preserving the full source excerpt `[in, out]` without chopping follow-through. When the user marked cut spots, `_force_user_cut` lands the current shot on the next mark whenever the clip can reach it, and crossing a mark is penalized. For anchored climax moments, `planned_apex` unlocks kiss-on-the-beat timing so the emotional apex lands directly on the target beat. `_fit` locks beat-snapped cuts directly to cumulative 24-fps target frames to prevent cumulative rounding drift. Finished sequences are ranked and the top 3 (each carrying its `phrases` list) are returned.

Previously this search took 9.3 seconds on the warm yutapon preview; after indexing and memoization, the synthetic 690-segment benchmark completes in ~167 ms (uncapped CPU). See [bottlenecks.md](bottlenecks.md).

## Fit

`_fit` converts the chosen excerpts into timeline shots whose starts and ends land on frames. The last shot is stretched or trimmed so the cut ends on the requested duration.

## CLIP switch

`USE_CLIP` defaults to `"auto"` (loads cached CLIP vectors when available). `preview_flow.py` can override it from the chosen mode.
