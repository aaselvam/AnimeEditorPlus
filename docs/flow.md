# Flow search

File: `src/editor/flow.py`

The beam planner chooses shots by how the touching frames move. A kick is a bonus. A strong action can skip a beat.

## Segments

`segments_for` extracts fat-trimmed, quality-scored highlight segments directly from 10 fps motion samples via `handles.highlight_segments` (falling back to the handle card when raw samples are absent):

- Dead ranges (truly dark/flat/still gaps and fades) are illegal; dark impact frames stay alive
- Bloated low-salience windups and static tails are trimmed to organic action onset and follow-through settle valleys
- Multiple buried peaks inside long clips (30–150s) are surfaced and pruned to Top-K non-redundant highlights per clip across `connector` (`< 1.8s`), `action` (`1.8–3.8s`), and `hero` (`3.8–6.8s`) tiers
- A rising swing is never an out point

## Pair cost

`pair_cost` scores the outgoing frame of the previous shot against the incoming frame of the next shot.

Lower is better. The terms are:

- direction of travel
- speed match
- foreground position
- camera agreement
- scale gap from blob or fill
- a penalty when moving action lands on a held frame
- a bonus when an impact or follow-through continues into more action
- optional CLIP and tag terms

`scale_gap` of 0.18 or more is treated as a close-up against a distant figure. That join stays expensive even if a kick is nearby.

## Search

`search` keeps a beam of width 8 for at most 32 steps.

At each step every live state tries unused clips first (O(1) set-size check), then unused segments. Each state keeps its best 5 candidates. Sample and beat lookups use `bisect_left` over pre-indexed timestamp arrays, per-segment features and `direction_bias` are precomputed once, and `(left, right)` pair metrics are memoized across steps.

Beam states are ranked by **time-normalized cost per second** (`rank_cost / max(0.5, t)`), combining a neutralized cut baseline (so adding extra cuts never earns free negative score), duration-pacing regularization (preventing consecutive micro-cut spam while letting high-salience hero spans ride), interior highlight `quality` reward proportional to `play`, and beat bonuses. `shot["flow"]` continues to report the exact `pair_cost`. Finished sequences are ranked, fitted to the exact duration at 24 fps, and the top 3 are returned.

Previously this search took 9.3 seconds on the warm yutapon preview; after indexing and memoization, the synthetic 690-segment benchmark completes in ~167 ms (uncapped CPU). See [bottlenecks.md](bottlenecks.md).

## Fit

`_fit` converts the chosen excerpts into timeline shots whose starts and ends land on frames. The last shot is stretched or trimmed so the cut ends on the requested duration.

## CLIP switch

`USE_CLIP` defaults to false. `preview_flow.py` sets it from the chosen mode.
