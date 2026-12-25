"""Write schema-4 ViT-B-16/openai CLIP vectors (global, foreground crop, hflip crop, and dynamic focal crop).

For Phase P1 sub-clip-only float16 .npy embeddings (ViT-B-16 + SigLIP-256), use:
    .venv\\Scripts\\python.exe encode_subclips.py

python encode_embeddings.py yutapon_cubes
python encode_embeddings.py --files clip1.mp4 clip2.mp4 --json

Reads Documents/animeeditorplus_projects/footage/<clips>/ (or explicit files)
and writes library/<id>/embed.json (schema 4). The app itself does not need PyTorch.
"""
import argparse
import json
import sys
from pathlib import Path

from src.editor import limits, media, paths
from src.editor.embed import encode_clips, encode_folder


def clip_dir(name):
    path = Path(name)
    if path.is_dir():
        return path
    found = paths.FOOTAGE / name
    if found.is_dir():
        return found
    raise SystemExit(f"Put the clip folder in {paths.FOOTAGE}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("clips", nargs="?", help="Folder name under footage/, or a path to a clip folder.")
    parser.add_argument("--files", nargs="+", help="Explicit video file paths to encode.")
    parser.add_argument("--root", help="Optional library root directory.")
    parser.add_argument("--force", action="store_true", help="Encode again even if the vectors are current.")
    parser.add_argument("--json", action="store_true", help="Emit only the JSON summary on stdout.")
    parser.add_argument("--child", action="store_true", help="Run as a child of an active AnimeEditor+ session.")
    parser.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto",
                        help="Execution device for CLIP encoding (default: auto).")
    args = parser.parse_args()
    if not args.clips and not args.files:
        parser.error("Provide a clip folder or --files.")
    hwaccel = "nvenc" if args.device in ("auto", "gpu") else "cpu"
    try:
        limits.arm(encode=True, claim_instance=not args.child, hwaccel=hwaccel)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    log = (lambda msg: print(msg, file=sys.stderr, flush=True)) if args.json else (lambda msg: print(msg, flush=True))
    log(limits.banner())
    tool = media.ffmpeg()
    if not tool:
        raise SystemExit("FFmpeg was not found.")
    try:
        if args.files:
            summary = encode_clips(
                args.files, tool, force=args.force, root=args.root, log=log, device=args.device,
            )
        else:
            summary = encode_folder(
                clip_dir(args.clips), tool, force=args.force, root=args.root, log=log, device=args.device,
            )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
