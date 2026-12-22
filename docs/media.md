# Media and FFmpeg

Files: `src/editor/media.py`, `src/editor/limits.py`

## Finding FFmpeg

`media.ffmpeg()` returns the first hit:

1. `tools/ffmpeg.exe`
2. `ffmpeg` on PATH
3. `Documents/twitchdownloader/ffmpeg.exe`

`can_render()` is true when that binary exists.

## Inspect and convert

`inspect_mp4` reads ISO BMFF boxes and accepts constant-rate H.264. Variable frame rate, missing video, and nonstandard rates are rejected.

`prepare` uses a legal MP4 in place. Anything else is converted to 24 fps at native size, stored in the clip library folder, and reused.

`check_size` requires 1280×720 unless low-res clips are allowed. Even then, 320×240 is the floor. Files larger than 2 GB are rejected by the UI.

## The FFmpeg gate

`ffmpeg_run` is the only approved way to start FFmpeg. It applies [resource-limits.md](resource-limits.md), serializes encodes, and caps captured stdout and stderr.

Callers include convert, render, handle scan, frame grabs, thumbnails, song decode, watch sheets, embeddings, and Sakuga duration checks.

`ffprobe` arguments are left unchanged. FFmpeg arguments gain software decode and thread caps.
