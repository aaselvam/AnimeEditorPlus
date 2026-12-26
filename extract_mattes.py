"""Offline hero-shot alpha mattes for behind-subject typography.

python extract_mattes.py work/<edit>
python extract_mattes.py work/<edit> --model auto
python extract_mattes.py --cuts work/<edit>/cuts.json --shot 2 --shot 7
python extract_mattes.py work/<edit> --clip 3

Selects only the top 2-5 hero shots from a build's cuts.json (never the whole
library) and writes compact 24 fps grayscale alpha-matte MP4s into
work/<edit>/mattes/ plus mattes/index.json.

Uses pure PyTorch CUDA FP16 NCHW tensor batching (no slow PNG zlib roundtrip):
  - Primary (--model toonout / auto): joelseytre/toonout (MIT, BiRefNet Swin)
    when cached/available with BiRefNet architecture.
  - Fallback / fast (--model isnet / auto): skytnt/anime-seg (Apache-2.0, ~204 MB)
    via isnetis.ckpt (PyTorch) or isnetis.onnx (onnxruntime).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.editor import limits, media

HERO_MIN = 2
HERO_MAX = 5
MATTE_FPS = 24
DEFAULT_MODEL = "auto"
DEFAULT_BATCH_SIZE = 4
EMA_CUR_WEIGHT = 0.72
EMA_CUT_DIFF_THRESH = 0.32
TOONOUT_REPO = "joelseytre/toonout"
TOONOUT_FILE = "birefnet_finetuned_toonout.pth"
ISNET_REPO = "skytnt/anime-seg"
ISNET_SAFETENSORS_FILE = "model.safetensors"
ISNET_ONNX_FILE = "isnetis.onnx"
ISNET_CKPT_FILE = "isnetis.ckpt"

MISSING_DEPS = (
    "Hero-shot matting needs PyTorch CUDA or onnxruntime plus numpy.\n"
    "  Models (cached via huggingface_hub):\n"
    f"    - Primary:  {TOONOUT_REPO} ({TOONOUT_FILE}, MIT)\n"
    f"    - Fallback: {ISNET_REPO} ({ISNET_ONNX_FILE} / {ISNET_CKPT_FILE}, Apache-2.0)\n"
    "The AnimeEditor+ companion itself stays pure-stdlib and does not need these packages."
)


def load_cuts(path):
    """Load cuts.json as a list of shot dicts."""
    src = Path(path)
    data = json.loads(src.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        cuts = data.get("cuts") or data.get("plan") or data.get("shots") or []
        if isinstance(cuts, list):
            return cuts
    raise ValueError(f"No shot list found in {src}")


def _shot_window(shot):
    if not isinstance(shot, dict):
        return 0.0, 0.0
    if shot.get("until") is not None and shot.get("at") is not None:
        try:
            s0 = float(shot["at"])
            s1 = max(s0, float(shot["until"]))
            return s0, s1
        except (TypeError, ValueError):
            pass
    if shot.get("end") is not None and shot.get("start") is not None:
        try:
            s0 = float(shot["start"])
            s1 = max(s0, float(shot["end"]))
            return s0, s1
        except (TypeError, ValueError):
            pass
    dur = _shot_duration(shot)
    return 0.0, dur


def _shot_duration(shot):
    if not isinstance(shot, dict):
        return 0.0
    if shot.get("until") is not None and shot.get("at") is not None:
        try:
            return max(0.0, float(shot["until"]) - float(shot["at"]))
        except (TypeError, ValueError):
            pass
    if shot.get("end") is not None and shot.get("start") is not None:
        try:
            return max(0.0, float(shot["end"]) - float(shot["start"]))
        except (TypeError, ValueError):
            pass
    excerpt = shot.get("excerpt") if isinstance(shot.get("excerpt"), dict) else {}
    try:
        return max(0.0, float(excerpt.get("dur") or shot.get("dur") or 0.0))
    except (TypeError, ValueError):
        return 0.0


def _shot_clip(shot):
    if not isinstance(shot, dict):
        return None
    if shot.get("clip") is not None:
        try:
            return int(shot["clip"])
        except (TypeError, ValueError):
            return None
    excerpt = shot.get("excerpt") if isinstance(shot.get("excerpt"), dict) else {}
    try:
        return int(excerpt.get("clip"))
    except (TypeError, ValueError):
        return None


def _norm_clause_ranges(clause_ranges):
    ranges = []
    for item in (clause_ranges or ()):
        try:
            if isinstance(item, dict):
                s0 = float(item.get("start", item.get("at", 0.0)))
                s1 = float(item.get("end", item.get("until", s0)))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                s0 = float(item[0])
                s1 = float(item[1])
            else:
                continue
        except (TypeError, ValueError):
            continue
        if s1 > s0:
            ranges.append((s0, s1))
    return ranges


def _load_clause_ranges_from_work(work):
    folder = Path(work)
    if not folder.is_dir():
        return []
    for name in ("sentence_graph.json", "lyrics.json"):
        p = folder / name
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        items = data.get("clauses") or data.get("lines") or []
        ranges = _norm_clause_ranges(items)
        if ranges:
            return ranges
    return []


def hero_score(shot, index, total, clause_ranges=None):
    """Rank a planned shot for cutout treatment. Higher is more heroic.

    Strongly boosts shots overlapping selected lyric clauses so the exact
    2-5 lyric hero shots receive razor-sharp 1080p24 alpha mattes.
    """
    dur = _shot_duration(shot)
    score = dur * 2.4
    mode = str(shot.get("phrase_mode") or "").lower()
    if mode in {"drop", "climax", "chorus"}:
        score += 3.2
    elif mode in {"build", "riser"}:
        score += 1.1
    action = str(shot.get("action_type") or "").lower()
    if any(token in action for token in ("sakuga", "impact", "hero", "close")):
        score += 1.6
    framing = str(shot.get("framing_class") or "").lower()
    if framing in {"close_up", "closeup", "portrait"}:
        score += 1.4
    if shot.get("anchor"):
        score += 1.2
    try:
        score += 0.8 * float(shot.get("beat") or 0.0)
    except (TypeError, ValueError):
        pass
    if shot.get("static_reaction") or shot.get("unreadable_dark"):
        score -= 2.0
    if index == 0 or index == total - 1:
        score += 0.35
    if dur < 0.45:
        score -= 1.5

    ranges = _norm_clause_ranges(clause_ranges)
    if ranges:
        s0, s1 = _shot_window(shot)
        max_ov = 0.0
        for c0, c1 in ranges:
            ov = max(0.0, min(s1, c1) - max(s0, c0))
            if ov > max_ov:
                max_ov = ov
        if max_ov >= 0.08:
            score += 6.5 + min(2.5, max_ov * 1.5)
    return score


def select_hero_shots(cuts, shot_indices=None, clip_ids=None, limit=HERO_MAX, clause_ranges=None):
    """Pick 2-5 hero shots from a build. Never returns the whole library.

    ``cuts`` is a cuts.json list (or dict with ``cuts``). Explicit ``shot_indices``
    (0-based) or ``clip_ids`` (1-based clip numbers) override ranking, still
    capped at ``HERO_MAX``. When ``clause_ranges`` is supplied, shots overlapping
    selected lyric clauses are strongly prioritized.
    """
    if isinstance(cuts, dict):
        cuts = cuts.get("cuts") or cuts.get("plan") or []
    shots = [item for item in (cuts or []) if isinstance(item, dict)]
    n = len(shots)
    cap = max(1, min(int(limit or HERO_MAX), HERO_MAX))
    if n == 0:
        return []

    if shot_indices:
        picked = []
        seen = set()
        for raw in shot_indices:
            try:
                idx = int(raw)
            except (TypeError, ValueError):
                continue
            if 0 <= idx < n and idx not in seen:
                picked.append(idx)
                seen.add(idx)
            if len(picked) >= cap:
                break
        return picked

    candidates = list(range(n))
    if clip_ids:
        wanted = set()
        for raw in clip_ids:
            try:
                wanted.add(int(raw))
            except (TypeError, ValueError):
                continue
        candidates = [i for i in candidates if _shot_clip(shots[i]) in wanted]
        if not candidates:
            return []

    ranked = sorted(
        candidates,
        key=lambda i: (hero_score(shots[i], i, n, clause_ranges=clause_ranges), _shot_duration(shots[i]), -i),
        reverse=True,
    )
    if clip_ids:
        take = min(cap, max(1, len(ranked)))
        if len(ranked) >= HERO_MIN:
            take = min(cap, max(HERO_MIN, min(len(ranked), cap)))
        return sorted(ranked[:take])

    if n <= HERO_MIN:
        return list(range(n))
    take = min(cap, max(HERO_MIN, min(HERO_MAX, n)))
    if n >= 12:
        take = min(cap, 4)
    if n >= 40:
        take = min(cap, 5)
    return sorted(ranked[:take])


def smooth_alpha_temporal(alpha_frames, cur_weight=EMA_CUR_WEIGHT, cut_diff_thresh=EMA_CUT_DIFF_THRESH):
    """Apply temporal EMA smoothing across grayscale alpha frames, resetting on cuts.

    Accepts a sequence of 2D numpy arrays (uint8 ``[0,255]`` or float32 ``[0,1]``)
    and returns a list of 2D numpy arrays in the same dtype and shape.
    """
    import numpy as np

    if not alpha_frames:
        return []
    w_cur = max(0.0, min(1.0, float(cur_weight)))
    w_prev = 1.0 - w_cur
    is_u8 = np.asarray(alpha_frames[0]).dtype == np.uint8

    out = []
    prev = None
    for frame in alpha_frames:
        arr = np.asarray(frame)
        cur = arr.astype(np.float32) * (1.0 / 255.0) if is_u8 else np.clip(arr.astype(np.float32), 0.0, 1.0)
        if prev is None or prev.shape != cur.shape:
            smoothed = cur
        else:
            mad = float(np.mean(np.abs(cur - prev)))
            if mad >= float(cut_diff_thresh):
                # Hard shot boundary: clamp/reset EMA so edges never ghost across cuts.
                smoothed = cur
            else:
                smoothed = np.clip(w_cur * cur + w_prev * prev, 0.0, 1.0)
        prev = smoothed
        if is_u8:
            out.append(np.clip(np.round(smoothed * 255.0), 0.0, 255.0).astype(np.uint8))
        else:
            out.append(smoothed)
    return out


def _letterbox_nchw(frames_u8, target_size=1024):
    """Convert a batch of RGB uint8 ``(H, W, 3)`` arrays into letterboxed float32 NCHW ``[0, 1]``."""
    import cv2
    import numpy as np

    b = len(frames_u8)
    h, w = frames_u8[0].shape[:2]
    scale = min(float(target_size) / float(max(1, w)), float(target_size) / float(max(1, h)))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    pad_x = (target_size - nw) // 2
    pad_y = (target_size - nh) // 2

    batch = np.zeros((b, 3, target_size, target_size), dtype=np.float32)
    for i, img in enumerate(frames_u8):
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
        batch[i] = canvas.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
    return batch, (pad_x, pad_y, nw, nh, w, h)


def _unletterbox_alpha(masks_2d, meta):
    """Strip letterbox padding and resize float32 masks ``(N, S, S)`` back to native ``(H, W)``."""
    import cv2
    import numpy as np

    pad_x, pad_y, nw, nh, orig_w, orig_h = meta
    out = []
    for m in masks_2d:
        crop = m[pad_y:pad_y + nh, pad_x:pad_x + nw]
        if crop.size == 0:
            crop = m
        resized = cv2.resize(np.clip(crop.astype(np.float32), 0.0, 1.0), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        out.append(np.clip(np.round(resized * 255.0), 0.0, 255.0).astype(np.uint8))
    return out


class _ToonOutSegmenter:
    """Pure-PyTorch FP16 CUDA BiRefNet (ToonOut) segmenter when BiRefNet arch + weights exist."""

    name = "toonout"

    def __init__(self, weights_path):
        import torch
        from transformers import AutoModelForImageSegmentation

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModelForImageSegmentation.from_pretrained(
            "ZhengPeng7/BiRefNet", trust_remote_code=True, local_files_only=True,
        )
        state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        cleaned = {k.replace("module.", ""): v for k, v in state.items()}
        self.model.load_state_dict(cleaned, strict=False)
        self.model.to(self.device, dtype=self.dtype)
        self.model.eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=self.dtype).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=self.dtype).view(1, 3, 1, 1)

    def predict_batch(self, frames_u8):
        import numpy as np

        torch = self.torch
        h, w = frames_u8[0].shape[:2]
        batch_np = np.stack([f.transpose(2, 0, 1) for f in frames_u8], axis=0)
        x = torch.from_numpy(batch_np).to(device=self.device, dtype=self.dtype) * (1.0 / 255.0)
        x = torch.nn.functional.interpolate(x, size=(1024, 1024), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        with torch.inference_mode():
            out = self.model(x)
            logits = out[-1] if isinstance(out, (list, tuple)) else out
            if hasattr(logits, "logits"):
                logits = logits.logits
            probs = torch.sigmoid(logits.float())
            probs = torch.nn.functional.interpolate(probs, size=(h, w), mode="bilinear", align_corners=False)
        arr = probs[:, 0].cpu().numpy()
        return [np.clip(np.round(m * 255.0), 0.0, 255.0).astype(np.uint8) for m in arr]


class _IsNetTorchSegmenter:
    """Pure-PyTorch FP16 CUDA skytnt/anime-seg ISNetDIS segmenter (~50x faster than CPU ONNX)."""

    name = "isnet"

    def __init__(self, safetensors_path):
        import torch
        from safetensors.torch import load_file
        from src.editor.shot_indexer import _build_isnet_dis

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.is_half = (self.device.type == "cuda")
        sd = load_file(str(safetensors_path))
        cleaned = {}
        for k, v in sd.items():
            nk = k[4:] if k.startswith("net.") else k
            if nk.startswith(("gt_encoder.", "side2.", "side3.", "side4.", "side5.", "side6.")):
                continue
            cleaned[nk] = v
        net = _build_isnet_dis()
        missing, _unexpected = net.load_state_dict(cleaned, strict=False)
        if len(missing) > 0:
            raise RuntimeError(f"ISNetDIS missing keys ({len(missing)}): {missing[:5]}")
        net = net.to(self.device).eval()
        if self.is_half:
            net = net.half()
        self.net = net

    def predict_batch(self, frames_u8):
        import numpy as np

        torch = self.torch
        F = torch.nn.functional
        h, w = frames_u8[0].shape[:2]
        u8_np = np.stack(frames_u8, axis=0)
        with torch.inference_mode():
            t = torch.from_numpy(u8_np).to(self.device, non_blocking=True).permute(0, 3, 1, 2)
            inp = (t.half() if self.is_half else t.float()) * (1.0 / 255.0)
            inp = F.interpolate(inp, size=(576, 1024), mode="bilinear", align_corners=False)
            pred = self.net(inp)
            pred = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=False)
            arr = pred[:, 0].clamp_(0.0, 1.0).float().cpu().numpy()
        return [np.clip(np.round(m * 255.0), 0.0, 255.0).astype(np.uint8) for m in arr]


class _IsNetOnnxSegmenter:
    """Fast skytnt/anime-seg (ISNet-IS, Apache-2.0) segmenter via onnxruntime."""

    name = "isnet"

    def __init__(self, onnx_path):
        import onnxruntime as ort

        avail = set(ort.get_available_providers())
        providers = []
        if "CUDAExecutionProvider" in avail:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict_batch(self, frames_u8):
        import numpy as np

        batch_np, meta = _letterbox_nchw(frames_u8, target_size=1024)
        out = []
        # Run 1 frame at a time if ONNX graph has fixed batch dim 1
        try:
            preds = self.session.run([self.output_name], {self.input_name: batch_np})[0]
            masks = preds[:, 0] if preds.ndim == 4 else preds
            return _unletterbox_alpha(masks, meta)
        except Exception:
            for i in range(batch_np.shape[0]):
                preds = self.session.run([self.output_name], {self.input_name: batch_np[i:i + 1]})[0]
                m = preds[0, 0] if preds.ndim == 4 else preds[0]
                out.append(m)
            return _unletterbox_alpha(np.stack(out, axis=0), meta)


def _try_hf_download(repo_id, filename, local_only=True):
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None
    try:
        return Path(hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=local_only))
    except Exception:
        return None


def _load_segmenter(model=DEFAULT_MODEL):
    """Load pure-PyTorch CUDA ToonOut segmenter or skytnt/anime-seg ISNet fallback."""
    mode = str(model or DEFAULT_MODEL).strip().lower()
    if mode not in ("auto", "toonout", "isnet"):
        mode = "auto"

    errors = []
    if mode in ("auto", "toonout"):
        local_only = (mode == "auto")
        wt = _try_hf_download(TOONOUT_REPO, TOONOUT_FILE, local_only=local_only)
        if wt is None and mode == "toonout":
            wt = _try_hf_download(TOONOUT_REPO, TOONOUT_FILE, local_only=False)
        if wt is not None and wt.is_file():
            try:
                return _ToonOutSegmenter(wt)
            except Exception as exc:
                errors.append(f"toonout load failed ({exc})")
        elif mode == "toonout":
            errors.append(f"{TOONOUT_REPO}/{TOONOUT_FILE} unavailable")

    if mode in ("auto", "isnet"):
        st_p = _try_hf_download(ISNET_REPO, ISNET_SAFETENSORS_FILE, local_only=True)
        if st_p is None:
            st_p = _try_hf_download(ISNET_REPO, ISNET_SAFETENSORS_FILE, local_only=False)
        if st_p is not None and st_p.is_file():
            try:
                return _IsNetTorchSegmenter(st_p)
            except Exception as exc:
                errors.append(f"isnet torch load failed ({exc})")
        else:
            errors.append(f"{ISNET_REPO}/{ISNET_SAFETENSORS_FILE} unavailable")

        onnx_p = _try_hf_download(ISNET_REPO, ISNET_ONNX_FILE, local_only=True)
        if onnx_p is None:
            onnx_p = _try_hf_download(ISNET_REPO, ISNET_ONNX_FILE, local_only=False)
        if onnx_p is not None and onnx_p.is_file():
            try:
                return _IsNetOnnxSegmenter(onnx_p)
            except Exception as exc:
                errors.append(f"isnet onnx load failed ({exc})")
        else:
            errors.append(f"{ISNET_REPO}/{ISNET_ONNX_FILE} unavailable")

    detail = "; ".join(errors) if errors else "no compatible model backend found"
    raise RuntimeError(f"{MISSING_DEPS}\nDetails: {detail}")


def _probe_size(path):
    try:
        clip = media.inspect_video(path)
        return int(clip.width), int(clip.height)
    except Exception:
        pass
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            cap.release()
            if w > 0 and h > 0:
                return w, h
    except Exception:
        pass
    ff = media.ffmpeg()
    if ff:
        import re
        pr = subprocess.run([str(ff), "-nostdin", "-i", str(path)], capture_output=True, text=True)
        m = re.search(r"Stream #[^\n]*Video:[^\n]*?\b(\d{2,5})x(\d{2,5})\b", pr.stderr)
        if m:
            return int(m.group(1)), int(m.group(2))
    return 1920, 1080


def extract_shot_matte(
    ffmpeg,
    source,
    start,
    duration,
    dest,
    width=None,
    height=None,
    model=DEFAULT_MODEL,
    batch_size=DEFAULT_BATCH_SIZE,
    segmenter=None,
    temporal_ema=True,
):
    """Write a 24 fps grayscale alpha-matte MP4 for one hero window using batched CUDA/ONNX."""
    import numpy as np

    seg = segmenter if segmenter is not None else _load_segmenter(model=model)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    src_w, src_h = _probe_size(source)
    width = int(width or src_w) & ~1
    height = int(height or src_h) & ~1
    width = max(16, width)
    height = max(16, height)
    frames_n = max(1, int(round(float(duration) * MATTE_FPS)))
    bs = max(1, int(batch_size or DEFAULT_BATCH_SIZE))

    argv = [
        str(ffmpeg), "-nostdin", "-v", "error",
        "-ss", f"{max(0.0, float(start)):.3f}",
        "-t", f"{max(0.04, float(duration)):.3f}",
        "-i", str(source),
        "-vf", f"fps={MATTE_FPS},scale={width}:{height}:flags=lanczos,setsar=1",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    frame_size = width * height * 3
    batch = []
    alpha_frames = []
    for raw in media.ffmpeg_stream_frames(argv, frame_size, timeout=180, max_frames=frames_n + 2):
        arr = np.frombuffer(raw, dtype=np.uint8, count=frame_size).reshape((height, width, 3)).copy()
        batch.append(arr)
        if len(batch) >= bs:
            alpha_frames.extend(seg.predict_batch(batch))
            batch.clear()
        if len(alpha_frames) >= frames_n:
            break
    if batch and len(alpha_frames) < frames_n:
        alpha_frames.extend(seg.predict_batch(batch))
        batch.clear()
    alpha_frames = alpha_frames[:frames_n]
    if not alpha_frames:
        raise RuntimeError(f"No frames decoded from {source}")
    while len(alpha_frames) < frames_n:
        alpha_frames.append(alpha_frames[-1].copy())

    if temporal_ema:
        alpha_frames = smooth_alpha_temporal(
            alpha_frames, cur_weight=EMA_CUR_WEIGHT, cut_diff_thresh=EMA_CUT_DIFF_THRESH
        )

    encode = [
        str(ffmpeg), "-nostdin", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{width}x{height}", "-r", str(MATTE_FPS),
        "-i", "-",
        "-frames:v", str(frames_n),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        str(dest),
    ]
    proc = subprocess.Popen(
        encode, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        for gray in alpha_frames:
            proc.stdin.write(gray.tobytes())
        proc.stdin.close()
        err = proc.stderr.read() if proc.stderr else b""
        code = proc.wait(timeout=120)
    except Exception:
        proc.kill()
        raise
    if code != 0:
        raise RuntimeError(f"Matte encode failed: {err[-240:]!r}")
    return {
        "dest": dest,
        "model": getattr(seg, "name", str(model)),
        "width": width,
        "height": height,
        "frames": frames_n,
        "temporal_ema": bool(temporal_ema),
    }


def _resolve_work(target):
    path = Path(target)
    if path.is_file() and path.name == "cuts.json":
        return path.parent, path
    if path.is_dir():
        cuts = path / "cuts.json"
        if cuts.is_file():
            return path, cuts
    raise SystemExit(f"Need a build folder with cuts.json, got {target}")


def _clip_paths(work, explicit):
    if explicit:
        return [Path(p) for p in explicit]
    manifest = Path(work) / "resolve_manifest.json"
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        media_list = data.get("media") or []
        paths = []
        for item in media_list:
            if isinstance(item, dict) and item.get("path"):
                paths.append(Path(item["path"]))
            elif isinstance(item, str):
                paths.append(Path(item))
        if paths:
            return paths
    xml = Path(work) / "AnimeEditorPlus.xml"
    if xml.is_file():
        text = xml.read_text(encoding="utf-8", errors="replace")
        found = []
        for line in text.splitlines():
            if "<pathurl>" in line:
                url = line.split("<pathurl>", 1)[1].split("</pathurl>", 1)[0]
                url = url.replace("file://localhost/", "").replace("file://", "")
                found.append(Path(url))
        out = []
        seen = set()
        for path in found:
            key = str(path)
            if key not in seen:
                seen.add(key)
                out.append(path)
        if out:
            return out
    return []


def extract_build_mattes(
    work,
    cuts_path=None,
    shot_indices=None,
    clip_ids=None,
    clip_files=None,
    clause_ranges=None,
    model=DEFAULT_MODEL,
    batch_size=DEFAULT_BATCH_SIZE,
    temporal_ema=True,
    limit=HERO_MAX,
    log=None,
):
    work = Path(work)
    cuts_path = Path(cuts_path) if cuts_path else work / "cuts.json"
    shots = load_cuts(cuts_path)
    eff_ranges = clause_ranges if clause_ranges is not None else _load_clause_ranges_from_work(work)
    chosen = select_hero_shots(
        shots, shot_indices=shot_indices, clip_ids=clip_ids, limit=limit, clause_ranges=eff_ranges
    )
    if log:
        clause_note = f" (lyric-boosted from {len(eff_ranges)} clause(s))" if eff_ranges else ""
        log(f"Selected {len(chosen)} hero shot(s) from {len(shots)} planned cuts{clause_note}.")
    ffmpeg = media.ffmpeg()
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found.")
    sources = _clip_paths(work, clip_files)
    try:
        from src.editor import paths as _paths_mod
        inter_ext = getattr(_paths_mod, "INTERMEDIATE_EXT", ".aepseg")
    except Exception:
        inter_ext = ".aepseg"
    picture_inter = work / f"picture{inter_ext}"
    mattes_dir = work / "mattes"
    mattes_dir.mkdir(parents=True, exist_ok=True)
    seg = _load_segmenter(model=model)
    index = {}
    for idx in chosen:
        shot = shots[idx]
        clip_no = _shot_clip(shot) or 1
        s0, s1 = _shot_window(shot)
        excerpt_start = shot.get("in", shot.get("start", 0.0))
        if isinstance(shot.get("excerpt"), dict):
            excerpt_start = shot["excerpt"].get("start", excerpt_start)
        source = None
        start = None
        if clip_files:
            files = [Path(p) for p in clip_files]
            if 1 <= clip_no <= len(files):
                source = files[clip_no - 1]
            elif len(files) == 1:
                source = files[0]
            if source is not None:
                start = 0.0 if Path(source).name.startswith("shot-") else float(excerpt_start or 0.0)
        elif picture_inter.is_file():
            source = picture_inter
            start = float(s0)
        else:
            shot_inter = work / "shots" / f"shot-{idx:03d}{inter_ext}"
            shot_mp4 = work / "shots" / f"shot-{idx:03d}.mp4"
            shot_path_raw = shot.get("path") or (shot.get("excerpt") or {}).get("path")
            shot_path = Path(shot_path_raw) if shot_path_raw else None
            edit_mp4 = work / "edit.mp4"
            if shot_inter.is_file():
                source = shot_inter
                start = 0.0
            elif shot_mp4.is_file():
                source = shot_mp4
                start = 0.0
            elif shot_path is not None and shot_path.is_file():
                source = shot_path
                start = float(excerpt_start or 0.0)
            elif sources and 1 <= clip_no <= len(sources):
                source = sources[clip_no - 1]
                start = 0.0 if Path(source).name.startswith("shot-") else float(excerpt_start or 0.0)
            elif edit_mp4.is_file():
                source = edit_mp4
                start = float(s0)
        if source is None or not Path(source).is_file():
            raise RuntimeError(
                f"Could not resolve footage for hero shot {idx} (clip {clip_no}). "
                "Pass --files clip1.mp4 clip2.mp4 ... or keep shots/shot-XXX.mp4 in the build."
            )
        if start is None:
            start = 0.0 if Path(source).name.startswith("shot-") else float(excerpt_start or 0.0)
        duration = max(0.04, _shot_duration(shot) or 1.0)
        dest = mattes_dir / f"shot-{idx:03d}.mp4"
        if log:
            log(f"Matting hero shot {idx} ({duration:.2f}s, {seg.name}) -> {dest.name}")
        meta = extract_shot_matte(
            ffmpeg, source, start, duration, dest,
            model=model, batch_size=batch_size, segmenter=seg, temporal_ema=temporal_ema,
        )
        index[str(idx)] = {
            "shot": idx,
            "clip": clip_no,
            "path": str(dest),
            "rel": f"mattes/{dest.name}",
            "model": meta["model"],
            "width": meta["width"],
            "height": meta["height"],
            "frames": meta["frames"],
            "fps": MATTE_FPS,
            "start": round(s0, 3),
            "end": round(s1, 3),
            "duration": round(duration, 3),
            "temporal_ema": meta["temporal_ema"],
        }
    index_path = mattes_dir / "index.json"
    payload = {
        "schema": 2,
        "model": getattr(seg, "name", str(model)),
        "heroes": chosen,
        "mattes": index,
    }
    index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser(description="Extract 2-5 hero-shot alpha mattes for a build (CUDA/ONNX).")
    parser.add_argument("build", nargs="?", help="work/<edit> folder or cuts.json path")
    parser.add_argument("--cuts", help="Explicit cuts.json path")
    parser.add_argument("--shot", action="append", type=int, default=[],
                        help="0-based shot index to matte (repeatable, max 5)")
    parser.add_argument("--clip", action="append", type=int, default=[],
                        help="1-based clip id whose planned shots may be matted")
    parser.add_argument("--files", nargs="+", help="Source clip files in plan order")
    parser.add_argument("--model", choices=("auto", "toonout", "isnet"), default=DEFAULT_MODEL,
                        help="Matting backend: auto (ToonOut -> ISNet), toonout, or isnet (default: auto)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"Inference batch size (default: {DEFAULT_BATCH_SIZE})")
    parser.add_argument("--limit", type=int, default=HERO_MAX,
                        help=f"Maximum hero shots to matte (default: {HERO_MAX})")
    parser.add_argument("--child", action="store_true",
                        help="Run as child worker without claiming the single-instance mutex")
    parser.add_argument("--no-ema", action="store_true", help="Disable temporal alpha EMA smoothing")
    parser.add_argument("--json", action="store_true", help="Emit only JSON on stdout")
    args = parser.parse_args()
    limits.arm(claim_instance=not args.child, gpu_worker=True)
    target = args.cuts or args.build
    if not target:
        parser.error("Provide a build folder or --cuts cuts.json")
    work, cuts_path = _resolve_work(target if not args.cuts else Path(args.cuts).parent)
    if args.cuts:
        cuts_path = Path(args.cuts)
        work = cuts_path.parent
    log = (lambda msg: print(msg, file=sys.stderr, flush=True)) if args.json else (
        lambda msg: print(msg, flush=True)
    )
    try:
        payload = extract_build_mattes(
            work, cuts_path=cuts_path,
            shot_indices=args.shot or None,
            clip_ids=args.clip or None,
            clip_files=args.files,
            model=args.model,
            batch_size=args.batch_size,
            temporal_ema=not args.no_ema,
            limit=args.limit,
            log=log,
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
