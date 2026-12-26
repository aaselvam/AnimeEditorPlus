# UI and local server

Files: `run.py`, `src/app/index.html`, `src/app/app.js`, `src/app/style.css`, `Start AnimeEditorPlus.bat`

## Server

`run.py` binds `127.0.0.1` on a free port, prints the URL, and opens a browser. It serves the three UI files, clip media, thumbnails, and the last MP4 preview.

Every request must use the printed host. POST requests also need the session token. One project lock allows one operation at a time.

## Routes

| Route | Role |
|---|---|
| `GET /` `/app.js` `/style.css` | UI (supports dark and light themes; 3 tabs: Editor, Sub-clips, Generated edits) |
| `GET /fonts` | list user-installed custom fonts + curated system AMV fonts for the Lyric font picker |
| `GET /subclips` | list extracted sub-clips catalog, summary counts, and ViT-B-16 / SigLIP readiness |
| `GET /subclip-media/<id>` | stream parent clip bytes for trimmed sub-clip playback, with Range |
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
| `POST /embeddings` | legacy CLIP visual embeddings endpoint via `encode_embeddings.py` |
| `POST /subclips/index` | incrementally extract 1–3.5s flow sub-clips (`extract_flow_clips.py --append`) and embed ViT-B-16 + SigLIP (`encode_subclips.py`) |
| `POST /edits/delete` | delete a generated edit and optionally its dynamic work folder and interpolated footage (keeps raw clips) |
| `POST /edits/clear-interp-cache` | clear dynamically generated Flowframes proxies in `work/_interp_cache/` |
| `POST /edits/open` | open `edits/` or a specific edit's Resolve XML work folder |
| `POST /export` | build the edit from the selected section PCM |
| `POST /folder` | open the last export folder |

Upload limits: 2 GB per clip, 20 minutes of analysis PCM, 60 seconds of export PCM.

## Browser flow

1. Choose a song. The picker opens in the project `audio` folder. The page downmixes to 12 kHz mono and posts `/analyze`. Dropping a file onto the soundtrack panel still works.
2. Pick duration, confirm the length, then place the section or Find highlight. After confirm, click inside the selection to jump and play from that point, mark transition spots, and nudge the start or end by up to 2 seconds.
3. Load ready clips, choose a folder, add files, or download Sakuga. **Allow low-res clips** starts on. The **Sakuga** dialog includes **Extract & embed flow sub-clips after download** (on by default), and Footage includes **Auto-extract sub-clips on import** (off by default). Clips display sub-clip readiness badges (`Ready · N cuts`, `Needs embed`, `Static · 0 flow`, or `Needs sub-clips`).
4. Switch to the **Sub-clips** tab to browse, filter (pool, camera pattern, palette world, search), and preview individual extracted flow cuts. Switch to **Generated edits** to preview finished renders, open XML folders, clear shared Flowframes cache, or delete edits selectively.
5. Delete a clip, a folder, or the current selection to erase that clip’s owned files and library caches.
6. Choose style, look, framing, FX intensity, SFX mix, slow-mo interp, **On-Screen Lyrics** (`Off` / `Occasionally` / `Every line`), **Lyric font** (`Auto (pick by vibes)` or any installed user/system font), optional **Engine & Resolve options** drawer (all feature flags), and an optional director note.
7. Build timeline. The page posts the selected stereo section, any user transition marks, and the edit options (including `lyrics_mode` and `lyric_font`).

The folder picker is a short PowerShell WinForms dialog. It is not an FFmpeg call.

## Generate

`Project.generate` writes the section WAV, calls `direct` and `render` (FFmpeg with `libx264` is required), runs the judge, copies the MP4 to `edits/edit_N.mp4`, and returns the path.
