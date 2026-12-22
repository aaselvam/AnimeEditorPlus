# Judge

File: `src/editor/judge.py`

The judge looks at the finished plan, and at the MP4 when a model key exists.

## Local checks

`inspect_plan` flags:

- a join that stays inside the same source clip
- a styled transition that does not change clips
- a shot shorter than 0.4 seconds
- reused clips while unused clips remain

## Aesthetic scorecard

`score_aesthetics` returns a 0–100 total score across five 0–20 sub-scores plus summary metrics and sorted, actionable defects:

- `rhythm_apex`: cut sync within 60/85 ms of beat/snare/kick targets and climax apex accuracy (`<= 42 ms` recommended)
- `foreground_flow`: mean pair flow cost, match-cut ratio, scale jumps, and stopped-motion joins
- `velocity_craft`: edge-to-mid velocity ratio, active-curve coverage, preset variety, duration contrast, and headroom safety
- `creative_craft`: executed set-pieces, transition variety, and physics alignment
- `narrative_unity`: `inspect_plan` hygiene, avoid ratio, brief/anchor fit, and luma jump masking

Emitted defect kinds are `off_beat_cut`, `off_beat_apex`, `weak_join`, `scale_jump`, `flat_velocity`, `missing_set_piece`, `repeated_transition`, and `luma_jump`. `review` attaches the scorecard summary (`total`, `subscores`, `defect_count`) to `judge.json`.

## Vision check

If FFmpeg and a Cursor key are both present, `contact_sheet` samples the MP4 and `judge_cut` asks the model to flag broken joins, repeated footage, black frames, and cuts that make no story sense.

## Repair

`repair` merges same-clip runs, replaces reused clips when unused clips remain, and forces hard cuts on same-clip joins.

`preview_flow.py` does not run the judge.
