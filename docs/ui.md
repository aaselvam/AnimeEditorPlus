# UI and local server

Files: `run.py`, `src/app/index.html`, `src/app/app.js`, `src/app/style.css`, `Start AnimeEditorPlus.bat`

## Server

`run.py` binds `127.0.0.1` on a free port, prints the URL, and opens a browser. It serves the three UI files, clip media, thumbnails, and the last MP4 preview.

Every request must use the printed host. POST requests also need the session token. One project lock allows one operation at a time.

## Routes

| Route | Role |
|---|---|
| `GET /` `/app.js` `/style.css` | UI (supports dark and light themes) |
| `GET /media/<id>` | clip bytes, with Range |
| `GET /thumb/<id>` | thumbnail |
| `GET /preview` | last rendered MP4 |
| `GET /edits` | list generated edits in `edits/`, linked work dirs, and interpolation artifacts |
| `GET /edit-media/<name>` | stream any generated edit MP4 from `edits/`, with Range |
| `POST /analyze` | 12 kHz mono PCM, returns beats and highlight starts |
| `POST /clip` | upload one video |
| `POST /pick` | folder dialog or a given path |
| `POST /songpick` | song file dialog starting in `audio/`, or a given path |
| `GET /songfile` | bytes of the song chosen with `/songpick` |
| `POST /ready` | load described library clips |
| `POST /sakuga` | download a small Sakuga batch, then scan it |
| `POST /delete` | delete loaded clips and their library caches, owned videos, and sidecars |
| `POST /embeddings` | generate CLIP visual embeddings for selected clips/folders via `encode_embeddings.py` |
| `POST /edits/delete` | delete a generated edit and optionally its dynamic work folder and interpolated footage (keeps raw clips) |
| `POST /edits/clear-interp-cache` | clear dynamically generated Flowframes proxies in `work/_interp_cache/` |
| `POST /edits/open` | open `edits/` or a specific edit's Resolve XML work folder |
| `POST /export` | build the edit from the selected section PCM |
| `POST /folder` | open the last export folder |

Upload limits: 2 GB per clip, 20 minutes of analysis PCM, 60 seconds of export PCM.

## Browser flow

1. Choose a song. The picker opens in the project `audio` folder. The page downmixes to 12 kHz mono and posts `/analyze`. Dropping a file onto the soundtrack panel still works.
2. Pick duration, confirm the length, then place the section or Find highlight. After confirm, click inside the selection to jump and play from that point, mark transition spots, and nudge the start or end by up to 2 seconds.
3. Load ready clips, choose a folder, add files, or download Sakuga. **Allow low-res clips** starts on. The list is grouped by footage folder, with select all, select none, and a filter.
4. Delete a clip, a folder, or the current selection to erase that clip’s owned files and library caches.
5. Choose style, look, framing, FX intensity, and an optional director note.
6. Build timeline. The page posts the selected stereo section, any user transition marks, and the edit options.

The folder picker is a short PowerShell WinForms dialog. It is not an FFmpeg call.

## Generate

`Project.generate` writes the section WAV, calls `direct` and `render` (FFmpeg with `libx264` is required), runs the judge, copies the MP4 to `edits/edit_N.mp4`, and returns the path.
