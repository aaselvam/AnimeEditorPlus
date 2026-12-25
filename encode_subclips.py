"""Phase P1.6: Fast sequential sub-clip-only float16 .npy encoder + zero-shot ViT-B-16 shot roles.

Embeds ONLY the virtual flow sub-clips from ``library/subclips_index.json`` (SCHEMA=7),
with EXACTLY 3 guaranteed handles per sub-clip (enter, apex, exit) and dynamic foreground
focal crops. Also tags every sub-clip with zero-shot ViT-B-16 ``role`` & ``role_scores``
(action_battle, aerial_projectile, romance_kiss, character_acting, calm_walk_stand) in <2s!

Run via CUDA venv:
    .venv\\Scripts\\python.exe encode_subclips.py --batch-size 8
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

from src.editor import embed, limits, paths

ROLE_PROMPTS = {
    "action_battle": "anime fight scene, action explosion, flying debris, energy slash, intense battle motion",
    "aerial_projectile": "anime glowing energy orb, missiles, beam or character flying fast through sky or city",
    "character_running": "anime character running, jogging, or sprinting sideways in side profile",
    "romance_kiss": "anime couple kissing, romantic close up of two faces looking at each other, intimate portrait",
    "character_acting": "anime character close up face talking, breathing, screaming, staring, emotional acting",
    "calm_walk_stand": "anime character standing still or walking calmly on a quiet street or room",
}


def _grab_frames_sequential(cap, frame_requests, cv2):
    from PIL import Image
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 24.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    targets = []
    for key, t in frame_requests:
        fi = max(0, int(round(float(t) * fps)))
        if total > 0:
            fi = min(total - 1, fi)
        targets.append((fi, key))
    targets.sort(key=lambda x: x[0])

    out = {}
    cache = {}
    cur_pos = -1
    for fi, key in targets:
        if fi in cache:
            out[key] = cache[fi]
            continue
        if cur_pos < 0 or fi < cur_pos or (fi - cur_pos) > 90:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            cur_pos = fi
        else:
            while cur_pos < fi:
                if not cap.grab():
                    break
                cur_pos += 1
        ok, bgr = cap.read()
        cur_pos += 1
        if not ok or bgr is None:
            img = Image.new("RGB", (224, 224), (0, 0, 0))
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
        cache[fi] = img
        out[key] = img
    return out


def _tag_shot_roles(model, arch, subclips, mat, device="cuda", log=print):
    """Zero-shot ViT-B-16 shot-role tagging using mean (enter, apex, exit) embeddings."""
    import numpy as np
    import open_clip
    import torch

    keys = list(ROLE_PROMPTS.keys())
    tok = open_clip.get_tokenizer(arch)
    with torch.no_grad():
        tokens = tok([ROLE_PROMPTS[k] for k in keys]).to(device)
        tf = model.encode_text(tokens)
        tf = (tf / tf.norm(dim=-1, keepdim=True).clamp(min=1e-6)).float().cpu().numpy()

    mean_v = mat.astype(np.float32).mean(axis=1)  # (N, D)
    norms = np.linalg.norm(mean_v, axis=1, keepdims=True)
    mean_v = mean_v / np.maximum(norms, 1e-6)
    sim = mean_v @ tf.T  # (N, K)

    counts = {}
    for i, rec in enumerate(subclips):
        scores = {keys[k]: round(float(sim[i, k]), 4) for k in range(len(keys))}
        top = max(scores, key=scores.get)
        rec["role"] = top
        rec["role_scores"] = scores
        counts[top] = counts.get(top, 0) + 1
    log(f"  [Roles] {counts}", flush=True)
    return counts


def _encode_model(subclips, arch, pretrained, out_npy, fg_npy=None, tag_roles=False, device="cuda", batch_size=8, log=print):
    import cv2
    import numpy as np
    import open_clip
    import torch
    from PIL import Image

    cv2.setNumThreads(2)
    t0 = time.perf_counter()
    log(f"Loading {arch} ({pretrained}) on {device} (fp16, batch={batch_size})...", flush=True)
    model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
    model.eval().to(device)
    if device.startswith("cuda"):
        model.half()

    n = len(subclips)
    with torch.no_grad():
        probe_t = preprocess(Image.new("RGB", (224, 224))).unsqueeze(0).to(device)
        if device.startswith("cuda"):
            probe_t = probe_t.half()
        dim = int(model.encode_image(probe_t).shape[-1])
        del probe_t

    mat = np.zeros((n, 3, dim), dtype=np.float16)
    fg_mat = np.zeros((n, 3, dim), dtype=np.float16) if fg_npy is not None else None

    by_parent = {}
    for idx, rec in enumerate(subclips):
        by_parent.setdefault(rec["parent_path"], []).append((idx, rec))

    done = 0
    for parent_path, items in by_parent.items():
        cap = cv2.VideoCapture(str(parent_path))
        if not cap.isOpened():
            done += len(items)
            continue
        try:
            reqs = []
            centers_map = {}
            for idx, rec in items:
                en = rec.get("enter_vec") or {}
                ap = rec.get("apex_vec") or {}
                ex = rec.get("exit_vec") or {}
                ts = [float(en.get("t", rec["in_t"])), float(ap.get("t", rec["apex_t"])), float(ex.get("t", rec["out_t"]))]
                cs = [
                    (float(en.get("fg_cx", 0.5)), float(en.get("fg_cy", 0.5))),
                    (float(ap.get("fg_cx", 0.5)), float(ap.get("fg_cy", 0.5))),
                    (float(ex.get("fg_cx", 0.5)), float(ex.get("fg_cy", 0.5))),
                ]
                for h_i in range(3):
                    key = (idx, h_i)
                    reqs.append((key, ts[h_i]))
                    centers_map[key] = cs[h_i]
            imgs = _grab_frames_sequential(cap, reqs, cv2)
        finally:
            cap.release()

        g_tensors, f_tensors, meta_idx = [], [], []
        for idx, _rec in items:
            for h_i in range(3):
                key = (idx, h_i)
                im = imgs[key]
                g_tensors.append(preprocess(im))
                if fg_mat is not None:
                    cx, cy = centers_map[key]
                    f_tensors.append(preprocess(embed._crop_focal(im, ratio_w=0.60, ratio_h=0.60, cx=cx, cy=cy)))
                meta_idx.append(key)
        del imgs

        with torch.no_grad():
            for s in range(0, len(g_tensors), batch_size):
                chunk = torch.stack(g_tensors[s:s + batch_size]).to(device)
                if device.startswith("cuda"):
                    chunk = chunk.half()
                feats = model.encode_image(chunk)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                arr = feats.float().cpu().numpy().astype(np.float16)
                for k, (r_idx, h_i) in enumerate(meta_idx[s:s + batch_size]):
                    mat[r_idx, h_i] = arr[k]
                del chunk, feats
            if fg_mat is not None:
                for s in range(0, len(f_tensors), batch_size):
                    chunk = torch.stack(f_tensors[s:s + batch_size]).to(device)
                    if device.startswith("cuda"):
                        chunk = chunk.half()
                    feats = model.encode_image(chunk)
                    feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    arr = feats.float().cpu().numpy().astype(np.float16)
                    for k, (r_idx, h_i) in enumerate(meta_idx[s:s + batch_size]):
                        fg_mat[r_idx, h_i] = arr[k]
                    del chunk, feats
        del g_tensors, f_tensors, meta_idx
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        done += len(items)
        if done % 200 == 0 or done == n:
            log(f"  [{arch}] {done}/{n} subclips ({time.perf_counter()-t0:.1f}s)", flush=True)

    role_counts = _tag_shot_roles(model, arch, subclips, mat, device=device, log=log) if tag_roles else None

    np.save(str(out_npy), mat)
    if fg_mat is not None and fg_npy is not None:
        np.save(str(fg_npy), fg_mat)
    del model, mat, fg_mat
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    info = {
        "arch": arch, "pretrained": pretrained,
        "shape": [n, 3, dim], "file": str(out_npy),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    if role_counts is not None:
        info["role_counts"] = role_counts
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="", help="Path to subclips_index.json")
    parser.add_argument("--skip-siglip", action="store_true")
    parser.add_argument("--json", action="store_true", help="Emit only JSON summary on stdout; logs to stderr.")
    parser.add_argument("--child", action="store_true", help="Run as a child of an active AnimeEditor+ session.")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    log = (lambda msg, **_kw: print(msg, file=sys.stderr, flush=True)) if args.json else (lambda msg, **kw: print(msg, **kw))
    idx_path = Path(args.index) if args.index else (paths.LIBRARY / "subclips_index.json")
    if not idx_path.is_file():
        raise SystemExit(f"Run extract_flow_clips.py first ({idx_path} not found).")
    lib_dir = idx_path.parent
    data = json.loads(idx_path.read_text(encoding="utf-8"))
    all_subclips = data.get("subclips") or []
    # SCHEMA=8: embed ONLY flow-pool sub-clips (never static holds or whole 30s+ raw files!)
    if int(data.get("schema") or 0) >= 8:
        subclips = [r for r in all_subclips if r.get("is_flow_pool")]
        log(f"SCHEMA=8: embedding {len(subclips)}/{len(all_subclips)} flow-pool sub-clips only.", flush=True)
    else:
        subclips = all_subclips
    if not subclips:
        raise SystemExit("No sub-clips found in index.")

    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    limits.arm(claim_instance=not args.child, encode=True, gpu_worker=(device == "cuda"))
    mon = limits.CommitMonitor(interval_s=1.0).start()
    results = []
    try:
        clip_out = lib_dir / "subclips_clip_vitb16.fp16.npy"
        clip_fg_out = lib_dir / "subclips_clip_vitb16_fg.fp16.npy"
        results.append(_encode_model(
            subclips, "ViT-B-16", "openai", clip_out,
            fg_npy=clip_fg_out, tag_roles=True, device=device, batch_size=args.batch_size, log=log,
        ))
        # Persist role & role_scores back into subclips_index.json!
        role_counts = results[0].get("role_counts") or {}
        data["roles"] = role_counts
        data["subclips"] = all_subclips
        idx_path.write_text(json.dumps(data), encoding="utf-8")

        if not args.skip_siglip:
            sig_out = lib_dir / "subclips_siglip256.fp16.npy"
            results.append(_encode_model(
                subclips, "ViT-B-16-SigLIP-256", "webli", sig_out,
                fg_npy=None, tag_roles=False, device=device, batch_size=args.batch_size, log=log,
            ))
            sig_ids_out = lib_dir / "subclips_siglip256_ids.json"
            sig_ids_out.write_text(json.dumps([r["subclip_id"] for r in subclips]), encoding="utf-8")
    finally:
        commit = mon.stop()

    meta_out = lib_dir / "subclips_embeddings_meta.json"
    meta_out.write_text(json.dumps({
        "schema": data.get("schema") or 7,
        "subclip_count": len(subclips),
        "subclip_ids": [r["subclip_id"] for r in subclips],
        "handles": ["enter", "apex", "exit"],
        "role_prompts": ROLE_PROMPTS,
        "roles": results[0].get("role_counts") or {},
        "models": results,
        "commit_telemetry": commit,
    }, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "models": results, "commit_telemetry": commit}, indent=2))


if __name__ == "__main__":
    main()
