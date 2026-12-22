# Judge

File: `src/editor/judge.py`

The judge looks at the finished plan, and at the MP4 when a model key exists.

## Local checks

`inspect_plan` flags:

- a join that stays inside the same source clip
- a styled transition that does not change clips
- a shot shorter than 0.4 seconds
- reused clips while unused clips remain

## Vision check

If FFmpeg and a Cursor key are both present, `contact_sheet` samples the MP4 and `judge_cut` asks the model to flag broken joins, repeated footage, black frames, and cuts that make no story sense.

## Repair

`repair` merges same-clip runs, replaces reused clips when unused clips remain, and forces hard cuts on same-clip joins.

`preview_flow.py` does not run the judge.
