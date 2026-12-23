# Resource limits

The machine has 16 GB of RAM. On 21 Dec 2026 it shut down unexpectedly after repeated low-virtual-memory warnings. The editor now runs inside hard caps.

## Caps

| Limit | Companion, preview, build | CLIP encode |
|---|---|---|
| Job RAM | 2 GB | 3 GB |
| Process RAM | 1.5 GB | 2.5 GB |
| CPU | 25% hard cap | 25% hard cap |
| Threads | 2 | 2 |
| GPU memory | 0 | 0 |
| Processes in the job | 12 | 12 |
| Captured FFmpeg output | 64 MB | 64 MB |

The process also runs at below-normal priority. CUDA, HIP, and OpenCL are hidden from child processes. FFmpeg is started with software decode, two threads, and one filter thread.

## Headroom

The next FFmpeg step stops when free physical RAM is under 1.5 GB or free commit is under 2 GB. If the first reading is short, AnimeEditor+ waits 2 seconds and checks again, so a brief dip of a few megabytes can recover. If the machine is still short, the error names free RAM, free commit, the job RAM cap, and the largest commit consumers on the machine.

Windows commit is physical RAM plus the pagefile. GPU memory is a separate pool and is not used as overflow RAM. `limits.banner()` prints the same free-RAM and free-commit snapshot at startup.

## One job at a time

`limits.arm()` takes `Local\AnimeEditorPlus.Instance`. A second copy of the app exits with a clear message. Inside one process, `media.ffmpeg_run` allows one FFmpeg child at a time.

## Where it is armed

- `run.py`
- `build_project.py`
- `preview_flow.py`
- `encode_embeddings.py` with the encode memory cap
- `fetch_sakuga.py`

`media.ffmpeg_run` also arms the companion caps if a caller forgot.

## FFmpeg gate

Every media FFmpeg call goes through `media.ffmpeg_run` (or `media.ffmpeg_stream_frames` for bounded O(1)-memory rawvideo streams). Those helpers:

- inject `-filter_threads 1` and `-filter_complex_threads 1` as global options
- inject `-hwaccel none` and `-threads 2` before **every** `-i` input flag
- inject output `-threads 2` and `-x264-params threads=2:lookahead-threads=1:sliced-threads=0:rc-lookahead=20` right after `-c:v libx264` (before the output path, so FFmpeg applies them)
- leave `ffprobe` arguments unchanged
- kill the child on timeout or capture overflow
- put the child in the same Windows job when needed

If Windows Job Object creation or CPU-rate setup fails, `limits.banner()` prints an explicit warning rather than falling back silently. `limits.ensure_headroom()` is also checked at the start of `direct()` and `render()`, not only inside FFmpeg calls.

Do not add a raw `subprocess.run` around FFmpeg.

## Failure mode

If a process tries to grow past the job memory limit, Windows stops that process. The rest of the machine stays up. That is the intended failure.
