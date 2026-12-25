"""Phase P3: SigLIP margin-based role classification & lyric-clause retrieval.

Dual-Python design:
  - Pure-stdlib importable under ``python -B -S`` (zero top-level torch/numpy/open_clip).
  - Delegates GPU/embedding encoding to ``.venv\\Scripts\\python.exe -m src.editor.siglip_retrieval``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

VENV_PYTHON = Path(__file__).resolve().parents[2] / ".venv" / "Scripts" / "python.exe"

ROLE_PROMPTS = {
    "action_battle": "fast anime action battle sword fight explosion dynamic camera",
    "aerial_projectile": "glowing energy orb missile projectile flying through sky anime",
    "character_running": "anime character running fast sprint chase",
    "character_acting": "anime character close up face talking emotional acting static camera",
    "calm_walk_stand": "anime character walking calmly or standing still",
    "romance_kiss": "anime romantic couple kissing intimate close up",
}


def is_available() -> bool:
    try:
        import numpy  # noqa: F401
        import open_clip  # noqa: F401
        import torch  # noqa: F401
        return True
    except ImportError:
        return VENV_PYTHON.is_file()


def classify_scores_with_margin(scores: dict[str, float], margin: float = 0.02) -> tuple[str, float]:
    """Label ``uncertain`` when top-1 and top-2 role similarities differ by < ``margin``."""
    if not scores:
        return "uncertain", 0.0
    ordered = sorted(scores.items(), key=lambda kv: float(kv[1]), reverse=True)
    top_role, top_val = ordered[0]
    if len(ordered) >= 2:
        gap = float(top_val) - float(ordered[1][1])
        if gap < float(margin):
            return "uncertain", round(gap, 4)
        return str(top_role), round(gap, 4)
    return str(top_role), 1.0


def _retrieve_inproc(subclips_index_path: Path, clauses: list[dict], top_k: int = 8) -> dict[str, dict[str, float]]:
    import numpy as np
    import open_clip
    import torch

    npy_path = subclips_index_path.with_name("subclips_siglip256.fp16.npy")
    ids_path = subclips_index_path.with_name("subclips_siglip256_ids.json")
    meta_path = subclips_index_path.with_name("subclips_embeddings_meta.json")
    if not (npy_path.is_file() and clauses):
        return {}

    idx = json.loads(subclips_index_path.read_text(encoding="utf-8"))
    emb_ids = []
    if ids_path.is_file():
        id_data = json.loads(ids_path.read_text(encoding="utf-8"))
        emb_ids = [str(x) for x in (id_data.get("subclip_ids") or [])]
    elif meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        emb_ids = [str(x) for x in (meta.get("siglip_ids") or meta.get("subclip_ids") or meta.get("ids") or [])]
    if not emb_ids:
        return {}
    mat = np.load(str(npy_path), mmap_mode="r")
    # Refuse silent row-misalignment if array rows don't match explicit ID sidecar
    if int(mat.shape[0]) != len(emb_ids) or len(emb_ids) == 0:
        return {}
    n_rows = int(mat.shape[0])
    if mat.ndim == 3:
        h_idx = 1 if mat.shape[1] >= 3 else 0
        mat_f = np.array(mat[:n_rows, h_idx, :], dtype=np.float32)
    else:
        mat_f = np.array(mat[:n_rows], dtype=np.float32)
    norms = np.linalg.norm(mat_f, axis=1, keepdims=True)
    norms[norms < 1e-6] = 1.0
    mat_f /= norms

    # Run tiny text query encoding on CPU (+0 MB RuntimeBroker on Insider 26300!)
    device = "cpu"
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-16-SigLIP-256", pretrained="webli")
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-16-SigLIP-256")

    queries = []
    q_ids = []
    for cl in clauses:
        txt = str(cl.get("text") or "").strip()
        anchor = str(cl.get("anchor_word") or "").strip()
        if not txt and not anchor:
            continue
        q = f"anime scene illustrating: {txt} {anchor}".strip()
        queries.append(q)
        q_ids.append(str(cl.get("id")))

    if not queries:
        return {}

    with torch.no_grad():
        toks = tokenizer(queries).to(device)
        t_feats = model.encode_text(toks)
        t_feats = t_feats / t_feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        t_np = t_feats.cpu().numpy().astype(np.float32)

    sims = t_np @ mat_f.T  # (Q, N)
    pool_ids = {str(s.get("subclip_id")) for s in idx.get("subclips") or () if s.get("is_flow_pool") and not s.get("is_dup")}
    out: dict[str, dict[str, float]] = {}
    for qi, cid in enumerate(q_ids):
        row = sims[qi]
        pairs = []
        for r_idx in range(n_rows):
            sid = str(emb_ids[r_idx])
            if pool_ids and sid not in pool_ids:
                continue
            pairs.append((float(row[r_idx]), sid))
        pairs.sort(key=lambda x: x[0], reverse=True)
        if not pairs:
            continue
        # Rescale top scores into [0, 1] relative to query distribution
        hi = max(pairs[0][0], 0.05)
        lo = min(pairs[min(len(pairs) - 1, top_k * 2)][0], hi - 0.02)
        span = max(0.02, hi - lo)
        out[cid] = {
            sid: round(max(0.0, min(1.0, (sc - lo) / span)), 4)
            for sc, sid in pairs[:top_k]
        }
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def retrieve_for_clauses(subclips_index_path: Path | str, clauses: list[dict], top_k: int = 8) -> dict[str, dict[str, float]]:
    """Return ``{clause_id: {subclip_id: rel_score_0_1}}`` via SigLIP-256 (or {} if unavailable)."""
    idx_p = Path(subclips_index_path)
    if not idx_p.is_file() or not clauses:
        return {}
    if not idx_p.with_name("subclips_siglip256.fp16.npy").is_file():
        return {}
    try:
        import numpy  # noqa: F401
        import open_clip  # noqa: F401
        import torch  # noqa: F401
        return _retrieve_inproc(idx_p, clauses, top_k=top_k)
    except ImportError:
        pass
    if not VENV_PYTHON.is_file():
        return {}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp_in:
        json.dump({"subclips_index": str(idx_p.resolve()), "clauses": clauses, "top_k": int(top_k)}, tmp_in)
        in_path = Path(tmp_in.name)
    out_path = in_path.with_suffix(".out.json")
    try:
        repo_root = str(Path(__file__).resolve().parents[2])
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        done = subprocess.run(
            [str(VENV_PYTHON), "-m", "src.editor.siglip_retrieval", "--config", str(in_path), "--out", str(out_path)],
            cwd=repo_root, capture_output=True, text=True, timeout=120,
            creationflags=creationflags,
        )
        if done.returncode == 0 and out_path.is_file():
            return json.loads(out_path.read_text(encoding="utf-8"))
        return {}
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return {}
    finally:
        in_path.unlink(missing_ok=True)
        out_path.unlink(missing_ok=True)


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    res = _retrieve_inproc(Path(cfg["subclips_index"]), cfg.get("clauses") or [], top_k=int(cfg.get("top_k") or 8))
    Path(args.out).write_text(json.dumps(res), encoding="utf-8")


if __name__ == "__main__":
    _main()
