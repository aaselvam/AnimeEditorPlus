# Command-line tools

All of these arm the resource caps before they touch media.

## `build_project.py`

```
python -B -S build_project.py "Polaris (Instrumental).m4a" yutapon_cubes --seconds 20 --name AKIRA_CUBES
```

Reads the song from `audio/` and the clips from `footage/<name>/`. `--low` allows new clips under 720p. `--style` chooses the flow style. `--look`, `--framing`, and `--fx-intensity` override the finishing pass. `--note` is the cut. `--no-director` keeps the local ranking and skips the model.

Writes `edits/<name>_N.mp4` and scratch under `work/<name>/`.

## `preview_flow.py`

```
python -B -S preview_flow.py after
```

Frozen 15-second Polaris / yutapon comparison. Start times are fixed so highlight detection cannot move the grid. The model stays off.

| Mode | Start | CLIP |
|---|---|---|
| `after` | 28.22 | on |
| `scale` | 28.22 | on |
| `noclip` | 28.22 | off |
| `scaleb` | 72.0 | on |
| `action` | 28.22 | off |
| `actionb` | 72.0 | off |
| `actionc` | 120.0 | off |

Prints the cut list and writes `cuts.json`.

## `encode_embeddings.py`

```
python encode_embeddings.py yutapon_cubes
```

No `-S`. See [embeddings.md](embeddings.md).

## `fetch_sakuga.py`

```
python -B -S fetch_sakuga.py "yutaka_nakamura -genga" --count 10 --name swords
```

Downloads at most 20 safe posts, waits between files, keeps clips from 1 to 14 seconds, and writes sidecars plus `manifest.json`.

## `src.resolve.presets`

Writes or installs Fusion templates. See [resolve.md](resolve.md).
