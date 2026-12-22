# Director, watch, and model

Files: `src/editor/director.py`, `src/editor/watch.py`, `src/editor/grok.py`

`direct()` is the cut. Everything before it prepares tracks. Everything after it renders the plan.

## Tracks

A track is one clip plus:

- `samples` from `motion.json` or a fresh sample
- `card` from the handle scan
- `vectors` and tags from embeddings
- optional `about` and `cast` from the story

`load_motion` accepts schema 2 through 9 feature samples. Schema 1 still reads `motion.rgb`.

If the motion cache is missing, `sample_clip` grabs a 32×18 frame every 0.35 seconds. That path starts one FFmpeg process per frame and should stay a fallback.

## Planner

**Beam** (`planner="beam"`): `flow.search` builds sequences from action phases. See [flow.md](flow.md).

## Director note

The note is the assignment. `direction_bias` prefers named clips and matching combat/action tags. The model picks among the top candidate sequences when multiple sequences are returned.

## Watch

`watch_clips` writes `story.json`. Without a model it uses local motion moments. With a model it builds a contact sheet from handle times, sends up to five sheets at once, and stores the returned moments.

## Model

`grok.py` talks to `https://api.cursor.com/v1` with `grok_api_key` from `.env`. The current model id is `grok-4.6`, effort low, fast true.

The model is asked for JSON only. It does not edit files. Images are JPEG contact sheets, at most five per call.

## Join review

After the plan is settled, `review_joins` writes a full-resolution still of each outgoing and incoming frame, plus `joins.json`. That is a review artifact. It costs about a second on a 15-second preview.

## Output record

`cuts.json` stores planner, director source, detected musical `phrases`, and every shot: clip, in, out, phase, `phrase_mode`, `phrase_boundary`, preset, transition, effect, speed, `speed_rate`, `planned_speed`, beat bonus, reason, and the candidates that lost. `dress()` shapes elastically beat-snapped `planned_speed` values into phrase-matched velocity curves (`looks.scale_speed_preset`) without drifting off the locked beat, and couples transition cadence to `build -> flurry` drops and `ride` entries.
