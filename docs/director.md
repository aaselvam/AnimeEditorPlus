# Director, watch, and model

Files: `src/editor/director.py`, `src/editor/watch.py`, `src/editor/grok.py`

`direct()` is the cut. Everything before it prepares tracks. Everything after it renders the plan.

## Tracks

A track is one clip plus:

- `samples` from `motion.json` or a fresh sample
- `card` from the handle scan
- `vectors` and tags from embeddings
- optional `about` and `cast` from the story

`load_motion` accepts schema 2 through 10 feature samples. Schema 1 still reads `motion.rgb`.

If the motion cache is missing, `sample_clip` grabs a 32×18 frame every 0.35 seconds. That path starts one FFmpeg process per frame and should stay a fallback.

## Planner

**Beam** (`planner="beam"`): `flow.search` builds sequences from action phases. See [flow.md](flow.md).

## Director note

The note is the assignment. When a note is present, `direct()` computes the song `climax` (`audio.detect_climax`) and builds an editorial `brief` via `grok.plan_brief` (single text-only call reading each clip's `about`, `cast`, and schema-3 `moments`), falling back cleanly to deterministic `local_brief`. The brief defines `tone`, `pacing`, `prefer_tags`, `avoid_tags`, `allow_avoid_in_opening`, `max_avoid_ratio`, narrative `acts`, per-moment `moment_scores`, and `must_include` climax anchors. If the brief flags a `missing_anchor` (e.g., a requested kiss not spotted on the first pass), `direct()` runs one targeted `watch.refine_moment_search` drill-down via `grok.find_moment` and patches the brief. Creative Treatment plans are validated via `grok.validate_treatment` (with deterministic fallback `local_treatment`), and `watch.pinpoint_apex` locks exact climax apex timestamps for beat-synced velocity ramping. `grok.pick_sequence` receives each shot's matched moment description, mood, and semantic fit alongside the brief goal.

A bounded pre-render critique loop (`polish_plan`) pairs `judge.score_aesthetics` defects with targeted plan adjustments before encoding.

## Watch

`watch_clips` writes schema-3 `story.json`. Without a model it uses local visual-shot/motion moments (`local_moments`, also accepting legacy schema-1/2 caches when offline). With a model it builds 1–2 shot-representative contact sheets per clip via `moment_stamps` (up to 16 frames per sheet with 2px white borders, up to 32 frames for clips >35s), batches up to 5 sheets per call, snaps `from_idx`/`to_idx` tile ranges onto editorial shot boundaries, and stores genre-agnostic `moments` with `mood`, `tags`, `importance` (emotional significance), and `intensity` (kinetic energy). `direct()` attaches `story["moments"]` and `story["source"]` onto every track.

## Model

`grok.py` talks to `https://api.cursor.com/v1` with `grok_api_key` from `.env`. The current model id is `grok-4.6`, effort low, fast true.

The model is asked for JSON only. It does not edit files. Images are JPEG contact sheets, at most five per call.

## Join review

After the plan is settled, `review_joins` writes a full-resolution still of each outgoing and incoming frame, plus `joins.json`. That is a review artifact. It costs about a second on a 15-second preview.

## Output record

`cuts.json` stores planner, director source, detected musical `phrases`, `climax`, optional `brief` summary, and every shot: clip, in, out, flow, beat bonus, phase, `phrase_mode`, `phrase_boundary`, `moment_id`, `moment_action`, `mood`, `semantic_fit`, `anchor`, preset, transition, effect, speed, `speed_rate`, `planned_speed`, reason, and the candidates that lost. `dress()` shapes elastically beat-snapped `planned_speed` values into phrase-matched velocity curves (`looks.scale_speed_preset`) without drifting off the locked beat, couples transition cadence to `build -> flurry` drops and `ride` entries using physics-driven selection (avoiding blind modulo cycling), and softens harsh transitions/effects/speed (`glitch`, `rgb_split`, `impact_shake`, frantic ramps → dissolves, warm `leak`, `slow_push`, gentle climax speed) when the brief is romantic, calm, or emotional under `flow` style.
