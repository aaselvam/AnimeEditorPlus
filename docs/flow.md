# Flow search

File: `src/editor/flow.py`

The beam planner chooses shots by how the touching frames move. A kick is a bonus. A strong action can skip a beat.

## Segments

`segments_for` reads the handle card.

- In point: wind-up if present, otherwise the shot start
- Out points: impact end, follow-through end, or the live shot end
- A hold may also leave at 1, 2, or 4 seconds
- Dead ranges are illegal

A rising swing is not an out point.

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

At each step every live state tries unused clips first (O(1) set-size check), then unused segments. Each state keeps its best 5 candidates. Sample and beat lookups use `bisect_left` over pre-indexed timestamp arrays, per-segment features and `direction_bias` are precomputed once, and `(left, right)` pair metrics are memoized across steps. Finished sequences are ranked, fitted to the exact duration at 24 fps, and the top 3 are returned.

Previously this search took 9.3 seconds on the warm yutapon preview; after indexing and memoization, the synthetic 690-segment benchmark completes in ~167 ms (uncapped CPU). See [bottlenecks.md](bottlenecks.md).

## Fit

`_fit` converts the chosen excerpts into timeline shots whose starts and ends land on frames. The last shot is stretched or trimmed so the cut ends on the requested duration.

## CLIP switch

`USE_CLIP` defaults to false. `preview_flow.py` sets it from the chosen mode.
