"""Cold-archive helper: backs up indexes, float16 embeddings, captions, flow tests & edits.

Keeps Google Drive strictly OFF the hot render path:
  - Default mode copies versioned snapshots into a local Mirror-mode Drive folder
    (e.g. ``C:\\Users\\aryas\\AEP_archive`` or ``D:\\AEP_archive``).
  - Optional ``--gdrive`` flag uploads files to a dedicated ``AnimeEditorPlus_Archive``
    folder using the authenticated ``gdrive`` CLI.
Never places ``work/``, ``library/``, or local caches inside a cloud-synced directory.
"""
import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

from src.editor import paths

DEFAULT_ARCHIVE_DIR = Path.home() / "AEP_archive"


def collect_backup_targets():
    targets = []
    for name in (
        "subclips_index.json",
        "subclips_clip_vitb16.fp16.npy",
        "subclips_clip_vitb16_fg.fp16.npy",
        "subclips_siglip256.fp16.npy",
        "subclip_captions.json",
        "index.json",
    ):
        p = paths.LIBRARY / name
        if p.is_file():
            targets.append(("library", p))
    ft_dir = paths.EDITS / "flow_tests"
    if ft_dir.is_dir():
        for mp4 in sorted(ft_dir.glob("*.mp4")):
            targets.append(("flow_tests", mp4))
    return targets


def copy_to_mirror(archive_root, stamp):
    dest = Path(archive_root) / stamp
    copied = []
    for bucket, src in collect_backup_targets():
        out_dir = dest / bucket
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / src.name
        shutil.copy2(src, dst)
        copied.append({"bucket": bucket, "file": str(dst), "bytes": dst.stat().st_size})
    manifest = dest / "manifest.json"
    manifest.write_text(json.dumps({"stamp": stamp, "files": copied}, indent=2), encoding="utf-8")
    return dest, copied


def upload_via_gdrive(folder_name="AnimeEditorPlus_Archive"):
    cli = shutil.which("gdrive")
    if not cli:
        return {"ok": False, "error": "gdrive CLI not found on PATH"}
    # Ensure folder exists or create it.
    res = subprocess.run([cli, "readonly", "search", "--name-exact", folder_name, "--json"], capture_output=True, text=True)
    folder_id = ""
    if res.returncode == 0 and res.stdout.strip():
        try:
            data = json.loads(res.stdout)
            files = data if isinstance(data, list) else data.get("files", [])
            if files:
                folder_id = files[0].get("id", "")
        except json.JSONDecodeError:
            pass
    if not folder_id:
        mk = subprocess.run([cli, "mutate", "mkdir", folder_name, "--json"], capture_output=True, text=True)
        if mk.returncode != 0:
            return {"ok": False, "error": mk.stderr.strip() or mk.stdout.strip()}
        try:
            folder_id = json.loads(mk.stdout).get("id", "")
        except json.JSONDecodeError:
            pass
    uploaded = []
    for _bucket, src in collect_backup_targets():
        if src.stat().st_size > 200 * 1024 ** 2:
            continue
        up = subprocess.run([cli, "mutate", "upload", str(src), "--parent", folder_id], capture_output=True, text=True)
        uploaded.append({"file": src.name, "ok": up.returncode == 0})
    return {"ok": True, "folder_id": folder_id, "uploaded": uploaded}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", default=str(DEFAULT_ARCHIVE_DIR), help="Local Mirror-mode Drive archive folder.")
    parser.add_argument("--gdrive", action="store_true", help="Also upload snapshots via authenticated gdrive CLI.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    targets = collect_backup_targets()
    total_mb = sum(p.stat().st_size for _, p in targets) / (1024 ** 2)
    print(f"Found {len(targets)} backup target(s) ({total_mb:.2f} MB total).")
    if args.dry_run:
        for b, p in targets:
            print(f"  [{b}] {p}")
        return
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest, copied = copy_to_mirror(args.dest, stamp)
    print(f"Archived {len(copied)} file(s) to Mirror folder: {dest}")
    if args.gdrive:
        res = upload_via_gdrive()
        print("gdrive upload:", json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
