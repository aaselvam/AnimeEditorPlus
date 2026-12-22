"""Write CLIP vectors for cut-handle frames.

python encode_embeddings.py yutapon_cubes

Reads Documents/animeeditorplus_projects/footage/<clips>/ and writes
library/<id>/embed.json. The app itself does not need PyTorch.
"""
import argparse
import json
from pathlib import Path

from src.editor import limits, media, paths
from src.editor.embed import encode_folder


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
    parser.add_argument("clips", help="Folder name under footage/, or a path to a clip folder.")
    parser.add_argument("--force", action="store_true", help="Encode again even if the vectors are current.")
    args = parser.parse_args()
    try:
        limits.arm(encode=True)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(limits.banner(), flush=True)
    tool = media.ffmpeg()
    if not tool:
        raise SystemExit("FFmpeg was not found.")
    try:
        summary = encode_folder(clip_dir(args.clips), tool, force=args.force)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
