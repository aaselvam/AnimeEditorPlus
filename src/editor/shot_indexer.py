"""ShotGraph V3 GPU Indexer (RTX 4070 FP16, `.venv\\Scripts\\python.exe`).

Heavy ML/CV dependencies are lazily imported inside functions so importing
constants/helpers from pure-stdlib code never crashes.

Pipeline per video:
  1. Single-pass FFmpeg probe + raw frame stream (`media.ffmpeg_run` / `media.ffmpeg_stream_frames`).
  2. Cut-only segmentation: PySceneDetect ContentDetector(19.0, min_scene_len=4) +
     AdaptiveDetector(2.3, min_scene_len=4) + 24 fps MAD/HSV OR-gate (MAD>=24 OR HSV_L1>=0.32),
     with anime flash/impact burst preservation (`FLAG_IS_FLASH`, `impact_u8`, `impact_bridges`).
  3. Batched FP16 extraction @ 8 fps (`DT = 0.125s`):
     - RAFT-Small (384x216) -> 4-DOF bg camera + residual fg flow + unique_cadence_u8.
     - ISNetDIS (`skytnt/anime-seg` model.safetensors, 512x512 FP16) fused with bright
       elemental/projectile motion saliency -> fg_cx/cy/scale, symmetry_u8, 8x8 fg_mask_u64.
     - Mask-weighted 2x2 structure tensor -> dom_angle [0, pi), line_aniso [0, 1].
     - DINOv2-Small (timm `vit_small_patch14_dinov2.lvd142m`, 384-d, 224x224 FP16).
     - SigLIP (`ViT-B-16-SigLIP-256` webli, 768-d, ~2 fps FP16) -> zero-shot ACTION_TAG_LABELS,
       shot-level `shots_v3_siglip.fp16.npy`, `is_empty_bg`, `sakuga_u8`, `can_vflip`.
  4. Orthogonal 64-d PCA (`shots_v3_pca.npz`) -> L2-normalized int8 `shots_v3_emb.bin`.
  5. 6-cluster CIELAB palette world assignment via `flow_v2.cluster_palette_worlds_stdlib`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from . import camera_flow, flow_v2, media, paths
from . import shot_schema as ss

FLOW_W = camera_flow.FLOW_W  # 384
FLOW_H = camera_flow.FLOW_H  # 216
ISNET_W = 384
ISNET_H = 256
DINO_SIZE = 224
MIN_SHOT_S = 0.40
CUT_MAD_THRESH = 24.0
CUT_HSV_THRESH = 0.32
FLASH_REVERT_HSV = 0.26
IMPACT_CHROMA_DROP = 0.60
IMPACT_LUMA_JUMP = 42.0

ACTION_PROMPTS = {
    "sword_slash": "anime character slashing with a sword, blade smear effect, dynamic weapon strike",
    "punch_flurry": "anime characters punching and fighting hand-to-hand combat, kinetic impact",
    "energy_beam": "anime glowing energy beam blast laser magic attack, bright luminous rays",
    "fire_explosion": "anime massive fire explosion smoke debris shockwave flames",
    "hand_seal": "anime close-up of hands forming martial arts seal or casting spell gesture",
    "eye_closeup": "anime dramatic extreme close-up of a character's eye",
    "aerial_leap": "anime character leaping soaring flying mid-air in the sky",
    "running_sprint": "anime character running sprinting fast across landscape",
    "dramatic_acting": "anime character expressive dramatic face standing talking emotional pose",
    "romance_intimate": "anime romantic intimate close couple gentle tender scene",
    "empty_scenery": "empty anime background landscape dirt ground wall sky with no character",
}

_MODELS: dict[str, Any] = {}


def _norm_key(p: str | Path) -> str:
    try:
        s = str(Path(p).resolve())
    except OSError:
        s = str(p)
    return s.lower() if os.name == "nt" else s


def _make_shot_id(parent_path: Path, in_t: float, out_t: float) -> str:
    raw = f"{parent_path.name}|{in_t:.3f}|{out_t:.3f}".encode("utf-8", "replace")
    return f"s3_{hashlib.sha1(raw).hexdigest()[:12]}"


def _probe_video(video_path: Path) -> dict[str, Any]:
    """Probe width, height, fps, duration, and audio presence via ``media.ffmpeg_run``."""
    ff = media.ffmpeg()
    if ff is None:
        raise RuntimeError("FFmpeg not found.")
    done = media.ffmpeg_run(
        [str(ff), "-hide_banner", "-i", str(video_path)],
        timeout=20,
        capture=True,
        check=False,
        text=True,
    )
    txt = (done.stderr or "") + "\n" + (done.stdout or "")
    dur = 0.0
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", txt)
    if m_dur:
        dur = int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))
    width = height = 0
    fps = 24.0
    m_vid = re.search(r"Stream\s+#\d+:\d+.*?Video:.*?", txt)
    if m_vid:
        vline = txt[m_vid.start() : txt.find("\n", m_vid.start()) if "\n" in txt[m_vid.start() :] else len(txt)]
        m_wh = re.search(r"(\d{2,5})x(\d{2,5})", vline)
        if m_wh:
            width, height = int(m_wh.group(1)), int(m_wh.group(2))
        m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", vline)
        if m_fps:
            val = float(m_fps.group(1))
            if 1.0 <= val <= 240.0:
                fps = val
    has_audio = bool(re.search(r"Stream\s+#\d+:\d+.*?Audio:", txt))
    # Fallback dimensions/fps via pure-stdlib MP4 inspector if regex missed anything
    if width <= 0 or height <= 0:
        try:
            clip = media.inspect_video(video_path)
            width, height, fps = clip.width, clip.height, clip.fps
            if dur <= 0:
                dur = clip.frames / max(clip.fps, 1e-3)
        except Exception:
            pass
    return {
        "width": width,
        "height": height,
        "fps": fps,
        "duration": dur,
        "has_audio": has_audio,
    }


def _stream_frames_384(video_path: Path, src_fps: float, max_frames: int = 4500) -> tuple[list[Any], float]:
    """Stream video frames at 384x216 BGR24 through ``media.ffmpeg_stream_frames``."""
    import numpy as np

    ff = media.ffmpeg()
    if ff is None:
        raise RuntimeError("FFmpeg not found.")
    eff_fps = float(src_fps) if src_fps > 0 else 24.0
    vf = f"scale={FLOW_W}:{FLOW_H}:flags=area"
    if eff_fps > 31.0:
        vf = f"fps=24,{vf}"
        eff_fps = 24.0
    argv = [
        str(ff),
        "-v",
        "error",
        "-i",
        str(video_path),
        "-an",
        "-sn",
        "-dn",
        "-vf",
        vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    frame_size = FLOW_W * FLOW_H * 3
    frames = []
    for raw in media.ffmpeg_stream_frames(argv, frame_size=frame_size, timeout=240, max_frames=max_frames, check=True):
        arr = np.frombuffer(raw, dtype=np.uint8).reshape((FLOW_H, FLOW_W, 3)).copy()
        frames.append(arr)
    return frames, eff_fps


def _stream_and_detect_single_pass(video_path: Path, src_fps: float, max_frames: int = 4500):
    """Single-pass FFmpeg decode: full 24fps cut/flash detection + ~8fps 384x216 retention.

    Uses ~3x less host RAM than storing every 24fps 384x216 frame while keeping
    full native-fps precision on PySceneDetect, MAD/HSV cuts, flashes, and cadence.
    """
    import cv2
    import numpy as np
    from scenedetect.common import FrameTimecode
    from scenedetect.detectors import AdaptiveDetector, ContentDetector

    ff = media.ffmpeg()
    if ff is None:
        raise RuntimeError("FFmpeg not found.")
    eff_fps = float(src_fps) if src_fps > 0 else 24.0
    vf = f"scale={FLOW_W}:{FLOW_H}:flags=area"
    if eff_fps > 31.0:
        vf = f"fps=24,{vf}"
        eff_fps = 24.0
    argv = [
        str(ff), "-v", "error", "-i", str(video_path),
        "-an", "-sn", "-dn", "-vf", vf,
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    stride = max(1, int(round(eff_fps / ss.SAMPLE_FPS)))
    cd = ContentDetector(threshold=19.0, min_scene_len=4)
    ad = AdaptiveDetector(adaptive_threshold=2.3, min_scene_len=4)
    scenedetect_cuts: set[int] = set()

    grays_sm = []
    hists = []
    lumas: list[float] = []
    chromas: list[float] = []
    change_ratios: list[float] = [0.0]
    # Sparse 384x216 store keyed by native frame index (~8 fps)
    kept_384: dict[int, Any] = {}
    frame_size = FLOW_W * FLOW_H * 3
    idx = 0
    for raw in media.ffmpeg_stream_frames(argv, frame_size=frame_size, timeout=240, max_frames=max_frames, check=True):
        bgr = np.frombuffer(raw, dtype=np.uint8).reshape((FLOW_H, FLOW_W, 3))
        if idx % stride == 0:
            kept_384[idx] = bgr.copy()
        sm = cv2.resize(bgr, (128, 72), interpolation=cv2.INTER_AREA)
        tc = FrameTimecode(idx, fps=eff_fps)
        if cd.process_frame(tc, sm):
            scenedetect_cuts.add(idx)
        if ad.process_frame(tc, sm):
            scenedetect_cuts.add(idx)
        g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
        grays_sm.append(g)
        lumas.append(float(np.mean(g)))
        hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
        chromas.append(float(np.mean(hsv[..., 1])))
        h = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])
        cv2.normalize(h, h, alpha=1.0, norm_type=cv2.NORM_L1)
        hists.append(h)
        if idx > 0:
            diff = np.abs(g.astype(np.int16) - grays_sm[idx - 1].astype(np.int16))
            change_ratios.append(float(np.mean(diff >= 12)))
        idx += 1

    hard_cuts, impact_scores, flash_frames, mads = _classify_spikes_to_cuts(
        grays_sm, hists, lumas, chromas, scenedetect_cuts, idx
    )
    return kept_384, idx, eff_fps, stride, hard_cuts, impact_scores, flash_frames, change_ratios, lumas, mads


def _build_isnet_dis():
    """Compact parameterized ISNetDIS matching ``skytnt/anime-seg`` state dict keys."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def _up(src, tar):
        if src.shape[2:] == tar.shape[2:]:
            return src
        return F.interpolate(src, size=tar.shape[2:], mode="bilinear", align_corners=False)

    class REBNCONV(nn.Module):
        def __init__(self, in_ch, out_ch, dirate=1):
            super().__init__()
            self.conv_s1 = nn.Conv2d(in_ch, out_ch, 3, padding=dirate, dilation=dirate)
            self.bn_s1 = nn.BatchNorm2d(out_ch)
            self.relu_s1 = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.relu_s1(self.bn_s1(self.conv_s1(x)))

    class _RSU(nn.Module):
        def __init__(self, depth: int, in_ch: int, mid_ch: int, out_ch: int, dilated: bool = False):
            super().__init__()
            self.depth = depth
            self.dilated = dilated
            self.rebnconvin = REBNCONV(in_ch, out_ch, dirate=1)
            for i in range(1, depth + 1):
                ic = out_ch if i == 1 else mid_ch
                dr = (2 ** (i - 1)) if dilated else (2 if i == depth else 1)
                setattr(self, f"rebnconv{i}", REBNCONV(ic, mid_ch, dirate=dr))
                if not dilated and i <= depth - 2:
                    setattr(self, f"pool{i}", nn.MaxPool2d(2, stride=2, ceil_mode=True))
            for i in range(depth - 1, 0, -1):
                oc = out_ch if i == 1 else mid_ch
                dr = (2 ** (i - 1)) if dilated else 1
                setattr(self, f"rebnconv{i}d", REBNCONV(mid_ch * 2, oc, dirate=dr))

        def forward(self, x):
            hxin = self.rebnconvin(x)
            encs = [hxin]
            hx = hxin
            for i in range(1, self.depth + 1):
                hx = getattr(self, f"rebnconv{i}")(hx)
                encs.append(hx)
                if not self.dilated and i <= self.depth - 2:
                    hx = getattr(self, f"pool{i}")(hx)
            hd = encs[self.depth]
            for i in range(self.depth - 1, 0, -1):
                target = encs[i]
                if not self.dilated and i < self.depth - 1:
                    hd = _up(hd, target)
                hd = getattr(self, f"rebnconv{i}d")(torch.cat((hd, target), dim=1))
            return hd + hxin

    class ISNetDIS(nn.Module):
        def __init__(self, in_ch=3, out_ch=1):
            super().__init__()
            self.conv_in = nn.Conv2d(in_ch, 64, 3, stride=2, padding=1)
            self.pool_in = nn.MaxPool2d(2, stride=2, ceil_mode=True)
            self.stage1 = _RSU(7, 64, 32, 64)
            self.pool12 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
            self.stage2 = _RSU(6, 64, 32, 128)
            self.pool23 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
            self.stage3 = _RSU(5, 128, 64, 256)
            self.pool34 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
            self.stage4 = _RSU(4, 256, 128, 512)
            self.pool45 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
            self.stage5 = _RSU(4, 512, 256, 512, dilated=True)
            self.pool56 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
            self.stage6 = _RSU(4, 512, 256, 512, dilated=True)
            self.stage5d = _RSU(4, 1024, 256, 512, dilated=True)
            self.stage4d = _RSU(4, 1024, 128, 256)
            self.stage3d = _RSU(5, 512, 64, 128)
            self.stage2d = _RSU(6, 256, 32, 64)
            self.stage1d = _RSU(7, 128, 16, 64)
            self.side1 = nn.Conv2d(64, out_ch, 3, padding=1)

        def forward(self, x):
            hxin = self.conv_in(x)
            hx1 = self.stage1(hxin)
            hx2 = self.stage2(self.pool12(hx1))
            hx3 = self.stage3(self.pool23(hx2))
            hx4 = self.stage4(self.pool34(hx3))
            hx5 = self.stage5(self.pool45(hx4))
            hx6 = self.stage6(self.pool56(hx5))
            hx5d = self.stage5d(torch.cat((_up(hx6, hx5), hx5), 1))
            hx4d = self.stage4d(torch.cat((_up(hx5d, hx4), hx4), 1))
            hx3d = self.stage3d(torch.cat((_up(hx4d, hx3), hx3), 1))
            hx2d = self.stage2d(torch.cat((_up(hx3d, hx2), hx2), 1))
            hx1d = self.stage1d(torch.cat((_up(hx2d, hx1), hx1), 1))
            return torch.sigmoid(_up(self.side1(hx1d), x))

    return ISNetDIS()


def _load_models(skip_isnet: bool = False, log: Callable[[str], None] | None = None):
    """Lazily initialize RAFT-Small, ISNetDIS, DINOv2-Small, and SigLIP on CUDA FP16."""
    import torch

    if _MODELS.get("ready"):
        if not skip_isnet and _MODELS.get("isnet") is None and not _MODELS.get("isnet_failed"):
            pass
        else:
            return _MODELS

    _log = log or (lambda _m: None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _MODELS["device"] = device

    # 1. RAFT-Small (reuse camera_flow singleton)
    if "raft" not in _MODELS:
        raft, rdev = camera_flow._get_raft()
        _MODELS["raft"] = raft
        _MODELS["raft_device"] = rdev
        _log(f"  Loaded RAFT-Small on {rdev}")

    # 2. ISNetDIS (`skytnt/anime-seg`)
    if not skip_isnet and "isnet" not in _MODELS:
        try:
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file

            ckpt_path = hf_hub_download(repo_id="skytnt/anime-seg", filename="model.safetensors")
            sd = load_file(ckpt_path)
            cleaned = {}
            for k, v in sd.items():
                nk = k[4:] if k.startswith("net.") else k
                if nk.startswith(("gt_encoder.", "side2.", "side3.", "side4.", "side5.", "side6.")):
                    continue
                cleaned[nk] = v
            net = _build_isnet_dis()
            missing, unexpected = net.load_state_dict(cleaned, strict=False)
            if len(missing) > 0:
                raise RuntimeError(f"ISNetDIS missing keys ({len(missing)}): {missing[:5]}")
            net = net.to(device).eval()
            if device.type == "cuda":
                net = net.half()
            _MODELS["isnet"] = net
            _MODELS["isnet_backend"] = "skytnt/anime-seg:isnet_dis_fp16"
            _log(f"  Loaded ISNetDIS (fp16={device.type == 'cuda'}, unexpected={len(unexpected)})")
        except Exception as exc:
            _MODELS["isnet"] = None
            _MODELS["isnet_failed"] = True
            _MODELS["isnet_backend"] = f"fallback_raft_residual ({type(exc).__name__})"
            _log(f"  WARN ISNetDIS unavailable ({exc}); using RAFT residual + bright saliency fallback.")
    elif skip_isnet and "isnet" not in _MODELS:
        _MODELS["isnet"] = None
        _MODELS["isnet_backend"] = "fallback_raft_residual (skipped)"

    # 3. DINOv2-Small via timm (384-d)
    if "dino" not in _MODELS:
        import timm

        dino = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=True,
            num_classes=0,
            dynamic_img_size=True,
        ).to(device).eval()
        if device.type == "cuda":
            dino = dino.half()
        _MODELS["dino"] = dino
        _log(f"  Loaded DINOv2-Small (vit_small_patch14_dinov2.lvd142m, {DINO_SIZE}px)")

    # 4. SigLIP via open_clip (768-d, cached on disk!)
    if "siglip" not in _MODELS:
        import open_clip

        model, _preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
            "ViT-B-16-SigLIP-256",
            pretrained="webli",
        )
        tokenizer = open_clip.get_tokenizer("ViT-B-16-SigLIP-256")
        model = model.to(device).eval()
        if device.type == "cuda":
            model = model.half()
        prompts = [ACTION_PROMPTS[lbl] for lbl in ss.ACTION_TAG_LABELS]
        with torch.inference_mode():
            toks = tokenizer(prompts).to(device)
            text_feats = model.encode_text(toks)
            text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        _MODELS["siglip"] = model
        _MODELS["siglip_preprocess"] = preprocess_val
        _MODELS["siglip_text_feats"] = text_feats.float()
        _MODELS["siglip_logit_scale"] = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 10.0
        _MODELS["siglip_logit_bias"] = float(model.logit_bias.item()) if hasattr(model, "logit_bias") and model.logit_bias is not None else 0.0
        _log("  Loaded SigLIP ViT-B-16-SigLIP-256 (webli)")

    _MODELS["ready"] = True
    return _MODELS


def _classify_spikes_to_cuts(
    grays_sm, hists, lumas: list[float], chromas: list[float], scenedetect_cuts: set[int], n: int
) -> tuple[list[int], dict[int, float], set[int], list[float]]:
    import numpy as np

    impact_scores: dict[int, float] = {}
    flash_frames: set[int] = set()
    hard_candidates: set[int] = set()
    mads: list[float] = [0.0]

    for i in range(1, n):
        mad = float(np.mean(np.abs(grays_sm[i].astype(np.float32) - grays_sm[i - 1].astype(np.float32))))
        mads.append(mad)
        hsv_l1 = float(np.sum(np.abs(hists[i] - hists[i - 1]))) * 0.5
        luma_jump = abs(lumas[i] - lumas[i - 1])
        chroma_drop = (chromas[i - 1] - chromas[i]) / max(chromas[i - 1], 1.0)

        or_spike = (mad >= CUT_MAD_THRESH) or (hsv_l1 >= CUT_HSV_THRESH)
        if not or_spike and i not in scenedetect_cuts:
            continue

        # Reversible flash/impact preservation ONLY on genuine sharp spikes
        reverts = False
        if or_spike:
            reverts = any(
                float(np.sum(np.abs(hists[i - 1] - hists[j]))) * 0.5 <= FLASH_REVERT_HSV
                for j in range(i + 1, min(n, i + 4))
            )
        is_bw_drop = (chroma_drop >= IMPACT_CHROMA_DROP and chromas[i - 1] >= 18.0)
        is_luma_flash = (luma_jump >= IMPACT_LUMA_JUMP) and (lumas[i] >= 185.0 or lumas[i] <= 30.0 or chromas[i] < 40.0)
        bw_reverts = False
        if is_bw_drop:
            bw_reverts = any(chromas[j] >= 0.65 * chromas[i - 1] for j in range(i + 1, min(n, i + 5)))
        elif is_luma_flash:
            bw_reverts = any(abs(lumas[j] - lumas[i - 1]) <= 0.55 * luma_jump for j in range(i + 1, min(n, i + 5)))

        if reverts or bw_reverts:
            flash_frames.add(i)
            score = min(1.0, max(mad / 55.0, luma_jump / 85.0, max(0.0, chroma_drop)))
            impact_scores[i] = max(impact_scores.get(i, 0.0), score)
            if i + 1 < n and abs(lumas[i + 1] - lumas[i - 1]) > 25.0:
                impact_scores[i + 1] = max(impact_scores.get(i + 1, 0.0), score * 0.7)
        else:
            hard_candidates.add(i)

    hard_cuts: list[int] = []
    for ci in sorted(hard_candidates):
        if ci < 2 or ci >= n - 2:
            continue
        if hard_cuts and ci - hard_cuts[-1] < 4:
            continue
        hard_cuts.append(ci)

    return hard_cuts, impact_scores, flash_frames, mads


def _detect_cuts_and_impacts(frames_bgr: Sequence[Any], fps: float) -> tuple[list[int], dict[int, float], set[int], list[float], list[float], list[float]]:
    """Cut-only segmentation combining PySceneDetect + 24fps MAD/HSV OR-gate + flash preservation."""
    import cv2
    import numpy as np
    from scenedetect.common import FrameTimecode
    from scenedetect.detectors import AdaptiveDetector, ContentDetector

    n = len(frames_bgr)
    if n < 2:
        return [], {}, set(), [0.0] * n, [0.0] * n, [0.0] * n

    cd = ContentDetector(threshold=19.0, min_scene_len=4)
    ad = AdaptiveDetector(adaptive_threshold=2.3, min_scene_len=4)
    scenedetect_cuts: set[int] = set()

    grays_sm = []
    hists = []
    lumas: list[float] = []
    chromas: list[float] = []
    change_ratios: list[float] = [0.0]

    for i, bgr in enumerate(frames_bgr):
        sm = cv2.resize(bgr, (128, 72), interpolation=cv2.INTER_AREA)
        tc = FrameTimecode(i, fps=fps)
        if cd.process_frame(tc, sm):
            scenedetect_cuts.add(i)
        if ad.process_frame(tc, sm):
            scenedetect_cuts.add(i)

        g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
        grays_sm.append(g)
        lumas.append(float(np.mean(g)))
        hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
        chromas.append(float(np.mean(hsv[..., 1])))
        h = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])
        cv2.normalize(h, h, alpha=1.0, norm_type=cv2.NORM_L1)
        hists.append(h)
        if i > 0:
            diff = np.abs(g.astype(np.int16) - grays_sm[i - 1].astype(np.int16))
            change_ratios.append(float(np.mean(diff >= 12)))

    hard_cuts, impact_scores, flash_frames, mads = _classify_spikes_to_cuts(
        grays_sm, hists, lumas, chromas, scenedetect_cuts, n
    )
    return hard_cuts, impact_scores, flash_frames, change_ratios, lumas, mads


def _run_raft_batch(models: dict[str, Any], prev_list: Sequence[Any], cur_list: Sequence[Any], batch_size: int = 16) -> list[Any]:
    import cv2
    import numpy as np
    import torch

    if not prev_list:
        return []
    raft = models["raft"]
    dev = models["raft_device"]
    out = []
    use_amp = dev.type == "cuda"
    with torch.inference_mode():
        for i in range(0, len(prev_list), batch_size):
            bp = prev_list[i : i + batch_size]
            bc = cur_list[i : i + batch_size]
            t1 = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in bp], axis=0)
            t2 = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in bc], axis=0)
            x1 = (torch.from_numpy(t1).permute(0, 3, 1, 2).float() / 127.5 - 1.0).to(dev, non_blocking=True)
            x2 = (torch.from_numpy(t2).permute(0, 3, 1, 2).float() / 127.5 - 1.0).to(dev, non_blocking=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    fl = raft(x1, x2, num_flow_updates=6)[-1]
            else:
                fl = raft(x1, x2, num_flow_updates=6)[-1]
            fl_np = fl.float().permute(0, 2, 3, 1).cpu().numpy()
            for k in range(fl_np.shape[0]):
                out.append(fl_np[k])
    return out


def _run_isnet_batch(models: dict[str, Any], frames_bgr: Sequence[Any], batch_size: int = 8) -> list[Any] | None:
    """Return list of float32 (FLOW_H, FLOW_W) foreground alpha masks [0, 1], or None on fallback.

    Runs fully-convolutional ISNetDIS directly at (ISNET_H=256, ISNET_W=384) with zero
    letterbox padding and on-GPU resize/normalization for 3x faster FP16 throughput and
    minimal host RAM allocation.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    net = models.get("isnet")
    if net is None or not frames_bgr:
        return None
    dev = models["device"]
    is_half = dev.type == "cuda"

    masks_out = []
    with torch.inference_mode():
        for i in range(0, len(frames_bgr), batch_size):
            batch = frames_bgr[i : i + batch_size]
            # uint8 HWC BGR -> flip channel to RGB on GPU, resize on GPU (zero float32 host alloc!)
            u8_np = np.stack(batch, axis=0)
            t = torch.from_numpy(u8_np).to(dev, non_blocking=True)
            t = t[..., (2, 1, 0)].permute(0, 3, 1, 2)
            inp = t.half() if is_half else t.float()
            inp = inp * (1.0 / 255.0)
            inp = F.interpolate(inp, size=(ISNET_H, ISNET_W), mode="bilinear", align_corners=False)
            pred = net(inp)
            pred = F.interpolate(pred, size=(FLOW_H, FLOW_W), mode="bilinear", align_corners=False)
            pred_np = pred[:, 0].clamp_(0.0, 1.0).float().cpu().numpy()
            for k in range(pred_np.shape[0]):
                masks_out.append(pred_np[k])
    return masks_out


def _run_dino_batch(models: dict[str, Any], frames_bgr: Sequence[Any], batch_size: int = 32):
    import numpy as np
    import torch
    import torch.nn.functional as F

    dino = models["dino"]
    dev = models["device"]
    is_half = dev.type == "cuda"
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=torch.float16 if is_half else torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=torch.float16 if is_half else torch.float32).view(1, 3, 1, 1)

    chunks = []
    with torch.inference_mode():
        for i in range(0, len(frames_bgr), batch_size):
            batch = frames_bgr[i : i + batch_size]
            u8_np = np.stack(batch, axis=0)
            t = torch.from_numpy(u8_np).to(dev, non_blocking=True)
            t = t[..., (2, 1, 0)].permute(0, 3, 1, 2)
            x = (t.half() if is_half else t.float()) * (1.0 / 255.0)
            x = F.interpolate(x, size=(DINO_SIZE, DINO_SIZE), mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
            x = (x - mean) / std
            feat = dino(x).float()
            feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            chunks.append(feat.cpu().numpy())
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 384), dtype=np.float32)


def _run_siglip_batch(models: dict[str, Any], frames_bgr: Sequence[Any], batch_size: int = 32):
    """Return ``(img_feats [N, 768] float32 L2-normed, tag_probs [N, 11] float32)``."""
    import cv2
    import numpy as np
    import torch
    from PIL import Image

    model = models["siglip"]
    preprocess = models["siglip_preprocess"]
    text_feats = models["siglip_text_feats"]
    scale = models["siglip_logit_scale"]
    bias = models["siglip_logit_bias"]
    dev = models["device"]
    is_half = dev.type == "cuda"

    feat_chunks = []
    prob_chunks = []
    with torch.inference_mode():
        for i in range(0, len(frames_bgr), batch_size):
            batch = frames_bgr[i : i + batch_size]
            imgs = [preprocess(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))) for bgr in batch]
            x = torch.stack(imgs, dim=0).to(dev, non_blocking=True)
            if is_half:
                x = x.half()
            img_f = model.encode_image(x).float()
            img_f = img_f / img_f.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            logits = scale * (img_f @ text_feats.T) + bias
            probs = torch.sigmoid(logits)
            feat_chunks.append(img_f.cpu().numpy())
            prob_chunks.append(probs.cpu().numpy())
    if not feat_chunks:
        return np.zeros((0, 768), dtype=np.float32), np.zeros((0, len(ss.ACTION_TAG_LABELS)), dtype=np.float32)
    return np.concatenate(feat_chunks, axis=0), np.concatenate(prob_chunks, axis=0)


def _pack_mask_8x8(mask_bin) -> int:
    """Bitpack a binary (H, W) mask into u64: row r at shift r*8, col c at bit c."""
    import cv2

    small = cv2.resize(mask_bin.astype("float32"), (8, 8), interpolation=cv2.INTER_AREA)
    bits = 0
    for r in range(8):
        for c in range(8):
            if float(small[r, c]) >= 0.25:
                bits |= 1 << (r * 8 + c)
    return bits


def _bilateral_symmetry_u8(mask_bin, cx_norm: float) -> int:
    import numpy as np

    h, w = mask_bin.shape
    cx = int(round(max(0.25, min(0.75, cx_norm)) * w))
    half = min(cx, w - cx)
    if half < 8:
        return 0
    left = mask_bin[:, cx - half : cx]
    right = np.fliplr(mask_bin[:, cx : cx + half])
    inter = int(np.count_nonzero(left & right))
    union = int(np.count_nonzero(left | right))
    if union == 0:
        return 0
    return int(round(255.0 * inter / union))


def _structure_tensor(gray, weight_map) -> tuple[float, float, float]:
    """Return ``(dom_angle in [0, pi), line_aniso in [0, 1], edge_energy)``."""
    import cv2
    import numpy as np

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    w = weight_map.astype(np.float32)
    wsum = float(np.sum(w)) + 1e-6
    jxx = float(np.sum(w * gx * gx)) / wsum
    jxy = float(np.sum(w * gx * gy)) / wsum
    jyy = float(np.sum(w * gy * gy)) / wsum
    # Dominant gradient orientation mapped cleanly to [0, pi)
    dom_angle = (0.5 * math.atan2(2.0 * jxy, jxx - jyy)) % math.pi
    denom = jxx + jyy + 1e-6
    aniso = math.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / denom
    edge_energy = float(np.mean(np.hypot(gx, gy) > 28.0))
    return float(dom_angle), float(max(0.0, min(1.0, aniso))), edge_energy


def _detect_letterbox(shot_bgrs: Sequence[Any]) -> list[float]:
    """Return normalized ``[x, y, w, h]`` crop_box detecting persistent black bars."""
    import numpy as np

    if not shot_bgrs:
        return [0.0, 0.0, 1.0, 1.0]
    idxs = np.linspace(0, len(shot_bgrs) - 1, num=min(6, len(shot_bgrs))).astype(int)
    stack = np.stack([shot_bgrs[int(i)] for i in idxs], axis=0).astype(np.float32)
    gray = 0.114 * stack[..., 0] + 0.587 * stack[..., 1] + 0.299 * stack[..., 2]
    row_mean = gray.mean(axis=(0, 2))
    row_std = gray.std(axis=(0, 2))
    col_mean = gray.mean(axis=(0, 1))
    col_std = gray.std(axis=(0, 1))
    h, w = FLOW_H, FLOW_W
    top = 0
    while top < h // 4 and row_mean[top] < 14.0 and row_std[top] < 6.0:
        top += 1
    bot = h
    while bot > (3 * h) // 4 and row_mean[bot - 1] < 14.0 and row_std[bot - 1] < 6.0:
        bot -= 1
    left = 0
    while left < w // 4 and col_mean[left] < 14.0 and col_std[left] < 6.0:
        left += 1
    right = w
    while right > (3 * w) // 4 and col_mean[right - 1] < 14.0 and col_std[right - 1] < 6.0:
        right -= 1
    # Only report crop when bars exceed 4% of frame dimension
    if top < h * 0.04 and (h - bot) < h * 0.04:
        top, bot = 0, h
    if left < w * 0.04 and (w - right) < w * 0.04:
        left, right = 0, w
    cw = max(0.5, (right - left) / float(w))
    ch = max(0.5, (bot - top) / float(h))
    return [round(left / float(w), 4), round(top / float(h), 4), round(cw, 4), round(ch, 4)]


def _detect_has_text(shot_bgrs: Sequence[Any]) -> bool:
    """Simple high-contrast horizontal subtitle/UI heuristic in bottom 22% / top 15%."""
    import cv2
    import numpy as np

    if not shot_bgrs:
        return False
    hits = 0
    idxs = np.linspace(0, len(shot_bgrs) - 1, num=min(4, len(shot_bgrs))).astype(int)
    for ii in idxs:
        g = cv2.cvtColor(shot_bgrs[int(ii)], cv2.COLOR_BGR2GRAY)
        for band in (g[int(FLOW_H * 0.78) :, :], g[: int(FLOW_H * 0.15), :]):
            gx = np.abs(cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3))
            hi = band > 220
            lo = band < 35
            edge_frac = float(np.mean(gx > 120.0))
            if edge_frac > 0.08 and float(np.mean(hi)) > 0.015 and float(np.mean(lo)) > 0.05:
                hits += 1
                break
    return hits * 2 >= len(idxs) and len(idxs) >= 2


def index_single_video(
    video_path: Path,
    folder_label: str,
    models: dict[str, Any],
) -> dict[str, Any]:
    """Extract cut-only shots, impact bridges, 8fps 64B records, DINOv2 & SigLIP features."""
    import cv2
    import numpy as np

    probe = _probe_video(video_path)
    (
        kept_384, n_total, eff_fps, stride,
        hard_cuts, impact_scores, flash_frames, change_ratios, lumas, mads,
    ) = _stream_and_detect_single_pass(video_path, probe["fps"])
    if n_total < 2 or not kept_384:
        return {"shots": [], "frame_tuples": [], "dino_feats": [], "siglip_interp": [], "siglip_shots": [], "impact_bridges": []}

    available_idxs = sorted(kept_384.keys())
    bounds = [0] + hard_cuts + [n_total]
    is_impact_folder = "impact" in folder_label.replace("\\", "/").lower().split("/")

    kept_spans: list[tuple[int, int, bool]] = []
    for s_idx in range(len(bounds) - 1):
        f0, f1 = bounds[s_idx], bounds[s_idx + 1]
        nf = f1 - f0
        dur = nf / eff_fps
        if dur >= MIN_SHOT_S:
            kept_spans.append((f0, f1, is_impact_folder))
        elif is_impact_folder and nf >= 2:
            kept_spans.append((f0, f1, True))
        elif 2 <= nf <= 6:
            seg_mad = max(mads[f0:f1]) if f0 < f1 else 0.0
            seg_luma_span = (max(lumas[f0:f1]) - min(lumas[f0:f1])) if nf >= 2 else 0.0
            if seg_mad >= 18.0 or seg_luma_span >= 32.0 or any(k in impact_scores for k in range(f0, f1)):
                kept_spans.append((f0, f1, True))

    if not kept_spans:
        return {"shots": [], "frame_tuples": [], "dino_feats": [], "siglip_interp": [], "siglip_shots": [], "impact_bridges": []}

    # Map every kept shot to retained ~8 fps frame indices (nearest if a very short shot falls between strides)
    import bisect
    sample_indices_all: list[int] = []
    shot_slices: list[tuple[int, int, int, int, bool]] = []
    raft_prev: list[Any] = []
    raft_cur: list[Any] = []
    raft_dt: list[float] = []
    raft_map: list[int | None] = []

    for f0, f1, is_bridge in kept_spans:
        lo = bisect.bisect_left(available_idxs, f0)
        hi = bisect.bisect_left(available_idxs, f1)
        idxs = available_idxs[lo:hi]
        if not idxs:
            # Shot fell between 8fps stride ticks (e.g. crisp 2-3 frame impact bridge) -> pick nearest frame
            mid = (f0 + f1) // 2
            pos = bisect.bisect_left(available_idxs, mid)
            if pos >= len(available_idxs):
                pos = len(available_idxs) - 1
            elif pos > 0 and abs(available_idxs[pos - 1] - mid) <= abs(available_idxs[pos] - mid):
                pos -= 1
            idxs = [available_idxs[pos]]
        s_start = len(sample_indices_all)
        sample_indices_all.extend(idxs)
        shot_slices.append((f0, f1, s_start, len(idxs), is_bridge))
        for k in range(len(idxs)):
            if k + 1 < len(idxs):
                r_idx = len(raft_prev)
                raft_prev.append(kept_384[idxs[k]])
                raft_cur.append(kept_384[idxs[k + 1]])
                raft_dt.append(max(1.0 / eff_fps, (idxs[k + 1] - idxs[k]) / eff_fps))
                raft_map.append(r_idx)
            elif len(idxs) >= 2:
                raft_map.append(len(raft_prev) - 1)
            else:
                raft_map.append(None)

    sampled_bgrs = [kept_384[i] for i in sample_indices_all]
    del kept_384  # release any unused frames immediately before GPU inference
    sampled_grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in sampled_bgrs]

    # Single batched GPU pass: RAFT + ISNet (384x256 GPU-resized) + DINOv2 (224px) + SigLIP (~2 fps)
    flows = _run_raft_batch(models, raft_prev, raft_cur, batch_size=16)
    del raft_prev, raft_cur
    isnet_masks = _run_isnet_batch(models, sampled_bgrs, batch_size=8)
    dino_feats = _run_dino_batch(models, sampled_bgrs, batch_size=32)

    # SigLIP sampled at ~2 fps (every 4th 8-fps sample, plus shot midpoint if shot has 1-3 samples)
    sig_pos: list[int] = []
    shot_sig_pos_ranges: list[tuple[int, int]] = []
    for _f0, _f1, s_start, s_count, _is_bridge in shot_slices:
        sp0 = len(sig_pos)
        local_picks = list(range(0, s_count, 4))
        if not local_picks:
            local_picks = [0]
        if s_count > 2 and (s_count - 1) not in local_picks and (s_count - 1 - local_picks[-1]) >= 2:
            local_picks.append(s_count - 1)
        for lp in local_picks:
            sig_pos.append(s_start + lp)
        shot_sig_pos_ranges.append((sp0, len(sig_pos) - sp0))

    sig_bgrs = [sampled_bgrs[i] for i in sig_pos]
    sig_feats_sub, sig_probs_sub = _run_siglip_batch(models, sig_bgrs, batch_size=32)

    # Precompute flow grid once
    dx_g, dy_g, _bmask, cmask, _cx, _cy, _hd = camera_flow._get_grids(FLOW_H, FLOW_W)
    win_half = max(1, int(round(0.25 * eff_fps)))

    frame_tuples: list[tuple] = []
    siglip_interp_list: list[Any] = []
    siglip_shots_list: list[Any] = []
    shots_out: list[dict[str, Any]] = []
    impact_bridges_out: list[dict[str, Any]] = []

    for shot_i, (f0, f1, s_start, s_count, is_bridge) in enumerate(shot_slices):
        sp0, sp_cnt = shot_sig_pos_ranges[shot_i]
        shot_sig_feats = sig_feats_sub[sp0 : sp0 + sp_cnt]
        shot_sig_probs = sig_probs_sub[sp0 : sp0 + sp_cnt]
        shot_sig_anchors = [sig_pos[sp0 + j] - s_start for j in range(sp_cnt)]

        # Shot-level SigLIP vector (normalized mean) & zero-shot action probabilities
        mean_sig = shot_sig_feats.mean(axis=0)
        mn = float(np.linalg.norm(mean_sig))
        if mn > 1e-6:
            mean_sig = mean_sig / mn
        mean_probs = shot_sig_probs.mean(axis=0)
        tag_scores = {
            lbl: round(float(mean_probs[k]), 4)
            for k, lbl in enumerate(ss.ACTION_TAG_LABELS)
        }
        empty_prob = float(tag_scores["empty_scenery"])
        action_tags = [
            lbl for lbl, sc in sorted(tag_scores.items(), key=lambda kv: kv[1], reverse=True)
            if sc >= 0.16 and lbl != "empty_scenery"
        ][:4]
        can_vflip_shot = bool(
            is_bridge
            or tag_scores["aerial_leap"] >= 0.22
            or tag_scores["energy_beam"] >= 0.22
            or tag_scores["fire_explosion"] >= 0.22
        )
        has_face_eye_shot = bool(
            tag_scores["eye_closeup"] >= 0.18
            or tag_scores["dramatic_acting"] >= 0.28
            or tag_scores["romance_intimate"] >= 0.28
        )

        # Interpolate SigLIP per frame across the shot
        for lk in range(s_count):
            if sp_cnt == 1:
                siglip_interp_list.append(shot_sig_feats[0])
            else:
                nearest_j = min(range(sp_cnt), key=lambda j: abs(shot_sig_anchors[j] - lk))
                siglip_interp_list.append(shot_sig_feats[nearest_j])

        # Shot-level letterbox & text heuristic & CIELAB color summary
        shot_bgrs = sampled_bgrs[s_start : s_start + s_count]
        crop_box = _detect_letterbox(shot_bgrs)
        has_text = _detect_has_text(shot_bgrs)
        color_info = camera_flow.frame_color_features(shot_bgrs[:6])

        # Build 64-byte frame records
        shot_impact_local: list[int] = []
        sakuga_vals: list[float] = []
        cadence_vals: list[float] = []
        empty_votes = 0

        for lk in range(s_count):
            gi = s_start + lk
            fi = sample_indices_all[gi]
            bgr = sampled_bgrs[gi]
            gray = sampled_grays[gi]
            r_idx = raft_map[gi]

            if r_idx is not None:
                fl = flows[r_idx]
                dt_s = raft_dt[r_idx]
                feat = camera_flow.extract_pair_features(fl, gray, dt_s=dt_s)
                bg_dx = float(feat["tx_fw"])
                bg_dy = float(feat["ty_fw"])
                bg_zoom = float(feat["s_ps"])
                bg_rot = float(feat["r_ps"])
                tx, ty, s_raw, r_raw = float(feat["tx"]), float(feat["ty"]), float(feat["s"]), float(feat["r"])
                res_u = fl[..., 0] - (tx + s_raw * dx_g - r_raw * dy_g)
                res_v = fl[..., 1] - (ty + r_raw * dx_g + s_raw * dy_g)
                res_mag = np.hypot(res_u, res_v)
                scale_w = FLOW_W * max(1.0 / 60.0, dt_s)
            else:
                dt_s = ss.DT
                bg_dx = bg_dy = bg_zoom = bg_rot = 0.0
                res_u = np.zeros((FLOW_H, FLOW_W), dtype=np.float32)
                res_v = np.zeros((FLOW_H, FLOW_W), dtype=np.float32)
                res_mag = np.zeros((FLOW_H, FLOW_W), dtype=np.float32)
                scale_w = FLOW_W * ss.DT

            # Bright elemental/projectile motion saliency fusion
            bdr = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
            bg_med = float(np.median(bdr))
            bright_sal = (gray.astype(np.float32) > max(bg_med + 50.0, 195.0)) & (res_mag >= 1.0)
            if isnet_masks is not None:
                mask_f = np.maximum(isnet_masks[gi], bright_sal.astype(np.float32) * 0.85)
                mask_bin = mask_f >= 0.42
            else:
                # Fallback: RAFT residual + bright saliency
                p80 = max(1.2, float(np.percentile(res_mag, 80))) if res_mag.size else 1.2
                mask_bin = (res_mag >= p80) | bright_sal
                mask_f = mask_bin.astype(np.float32)

            fg_scale = float(np.mean(mask_bin))
            if fg_scale >= 0.002:
                ys, xs = np.nonzero(mask_bin)
                fg_cx = float(np.mean(xs)) / FLOW_W
                fg_cy = float(np.mean(ys)) / FLOW_H
                fg_dx = float(np.median(res_u[ys, xs])) / scale_w
                fg_dy = float(np.median(res_v[ys, xs])) / scale_w
            else:
                fg_cx, fg_cy = 0.5, 0.5
                fg_dx = float(np.median(res_u[cmask])) / scale_w
                fg_dy = float(np.median(res_v[cmask])) / scale_w
            fg_speed = math.hypot(fg_dx, fg_dy)

            sym_u8 = _bilateral_symmetry_u8(mask_bin, fg_cx)
            fg_mask_u64 = _pack_mask_8x8(mask_bin)
            dom_angle, line_aniso, edge_energy = _structure_tensor(gray, 0.15 + mask_f)

            lab = cv2.cvtColor(cv2.resize(bgr, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB)
            luma_u8 = int(round(float(np.mean(lab[..., 0]))))
            lab_a_u8 = int(round(float(np.mean(lab[..., 1]))))
            lab_b_u8 = int(round(float(np.mean(lab[..., 2]))))

            # Unique frame cadence ratio within +-0.25s around native index fi
            c0 = max(1, fi - win_half)
            c1 = min(n_total, fi + win_half + 1)
            if c1 > c0:
                uniq_ratio = sum(1 for k in range(c0, c1) if change_ratios[k] >= 0.03) / float(c1 - c0)
            else:
                uniq_ratio = 0.0
            cadence_u8 = int(round(255.0 * max(0.0, min(1.0, uniq_ratio))))
            cadence_vals.append(uniq_ratio)

            # Flash / impact intensity around native index fi
            imp_win = [impact_scores.get(k, 0.0) for k in range(max(f0, fi - 1), min(f1, fi + 2))]
            imp_val = max(imp_win) if imp_win else 0.0
            is_flash_frame = any(k in flash_frames for k in range(max(f0, fi - 1), min(f1, fi + 2)))
            if is_flash_frame or imp_val >= 0.35:
                shot_impact_local.append(lk)
            impact_u8 = int(round(255.0 * max(0.0, min(1.0, imp_val))))

            # Empty background & sakuga energy
            is_empty_f = (empty_prob >= 0.42) and (fg_scale < 0.07)
            if is_empty_f:
                empty_votes += 1
            bg_speed = math.hypot(bg_dx, bg_dy)
            is_hold_f = (uniq_ratio < 0.15) and (fg_speed < 0.12) and (bg_speed < 0.12)
            raw_sakuga = (
                0.40 * min(1.0, fg_speed / 1.2)
                + 0.25 * uniq_ratio
                + 0.20 * min(1.0, edge_energy / 0.25)
                + 0.15 * line_aniso
            )
            sakuga_norm = max(0.0, min(1.0, raw_sakuga * (1.0 - 0.85 * empty_prob)))
            sakuga_u8 = int(round(255.0 * sakuga_norm))
            sakuga_vals.append(sakuga_norm)

            flags_u8 = 0
            if is_flash_frame or imp_val >= 0.45:
                flags_u8 |= ss.FLAG_IS_FLASH
            if is_hold_f:
                flags_u8 |= ss.FLAG_IS_HOLD
            if is_empty_f:
                flags_u8 |= ss.FLAG_IS_EMPTY_BG
            if has_face_eye_shot:
                flags_u8 |= ss.FLAG_HAS_FACE_EYE
            if can_vflip_shot:
                flags_u8 |= ss.FLAG_CAN_VFLIP

            packed = ss.pack_frame(
                bg_dx, bg_dy, bg_zoom, bg_rot,
                fg_dx, fg_dy, fg_speed, fg_cx, fg_cy, fg_scale,
                dom_angle, line_aniso,
                luma_u8, lab_a_u8, lab_b_u8, sym_u8,
                sakuga_u8, impact_u8, cadence_u8, flags_u8,
                fg_mask_u64,
            )
            frame_tuples.append(ss.unpack_frame(packed))

        in_t = round(f0 / eff_fps, 3)
        out_t = round(f1 / eff_fps, 3)
        dur = round(max(0.0, out_t - in_t), 3)
        shot_id = _make_shot_id(video_path, in_t, out_t)
        is_empty_bg = (empty_prob >= 0.42) and (empty_votes * 2 >= max(1, s_count))
        sakuga_score = round(sum(sakuga_vals) / max(1, len(sakuga_vals)), 4)
        uniq_cadence = round(sum(cadence_vals) / max(1, len(cadence_vals)), 4)
        shot_rec = {
            "shot_id": shot_id,
            "parent_path": str(video_path.resolve()),
            "parent_name": video_path.name,
            "parent_folder": folder_label,
            "width": int(probe["width"] or FLOW_W),
            "height": int(probe["height"] or FLOW_H),
            "fps": round(float(probe["fps"] or eff_fps), 3),
            "duration": dur,
            "in_t": in_t,
            "out_t": out_t,
            "crop_box": crop_box,
            "has_audio": bool(probe["has_audio"]),
            "has_text": bool(has_text),
            "frame_offset": 0,  # filled by caller when assembling flat arrays
            "frame_count": s_count,
            "impact_indices": shot_impact_local,
            "action_tags": action_tags,
            "tag_scores": tag_scores,
            "sakuga_score": sakuga_score,
            "empty_scenery_prob": round(empty_prob, 4),
            "is_empty_bg": is_empty_bg,
            "unique_cadence": uniq_cadence,
            "color": color_info,
            "palette_world": 0,
            "palette_world_name": ss.PALETTE_WORLD_NAMES[0],
            "is_impact_bridge": bool(is_bridge),
            "can_vflip": can_vflip_shot,
        }
        shots_out.append(shot_rec)
        siglip_shots_list.append(mean_sig.astype(np.float16))
        if is_bridge:
            impact_bridges_out.append({
                "shot_id": shot_id,
                "parent_path": str(video_path.resolve()),
                "parent_name": video_path.name,
                "parent_folder": folder_label,
                "in_t": in_t,
                "out_t": out_t,
                "duration": dur,
                "peak_impact": round(max((float(frame_tuples[-s_count + k][ss.F_IMPACT]) / 255.0) for k in range(s_count)), 3),
            })

    return {
        "shots": shots_out,
        "frame_tuples": frame_tuples,
        "dino_feats": dino_feats,
        "siglip_interp": np.stack(siglip_interp_list, axis=0) if siglip_interp_list else np.zeros((0, 768), dtype=np.float32),
        "siglip_shots": np.stack(siglip_shots_list, axis=0) if siglip_shots_list else np.zeros((0, 768), dtype=np.float16),
        "impact_bridges": impact_bridges_out,
    }


def _fit_or_apply_pca(
    concat_feats,
    existing_pca: dict[str, Any] | None = None,
    out_dim: int = ss.EMB_DIM,
):
    """Fit orthogonal PCA (or apply existing saved PCA) -> int8 L2-normalized embeddings."""
    import numpy as np

    n, d = concat_feats.shape
    if n == 0:
        mean = np.zeros(d, dtype=np.float32) if existing_pca is None else existing_pca["mean"]
        comp = np.eye(out_dim, d, dtype=np.float32) if existing_pca is None else existing_pca["components"]
        return np.zeros((0, out_dim), dtype=np.int8), {"mean": mean, "components": comp}

    if existing_pca is not None and existing_pca["components"].shape == (out_dim, d):
        mean = existing_pca["mean"].astype(np.float32)
        comp = existing_pca["components"].astype(np.float32)
    else:
        max_fit = min(n, 20000)
        if n > max_fit:
            step = n / float(max_fit)
            sample = concat_feats[[int(i * step) for i in range(max_fit)]].astype(np.float32)
        else:
            sample = concat_feats.astype(np.float32)
        mean = sample.mean(axis=0)
        centered = sample - mean
        # Exact SVD on centered sample (<= 20k x 1152 -> fast in numpy)
        if centered.shape[0] >= out_dim:
            _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
            comp = vt[:out_dim].astype(np.float32)
        else:
            _u, _s, vt = np.linalg.svd(centered, full_matrices=True)
            comp = vt[:out_dim].astype(np.float32)
            if comp.shape[0] < out_dim:
                pad = np.zeros((out_dim - comp.shape[0], d), dtype=np.float32)
                comp = np.vstack([comp, pad])

    proj = (concat_feats.astype(np.float32) - mean) @ comp.T
    norms = np.linalg.norm(proj, axis=1, keepdims=True)
    proj = proj / np.maximum(norms, 1e-6)
    emb_i8 = np.clip(np.rint(proj * 127.0), -127, 127).astype(np.int8)
    return emb_i8, {"mean": mean.astype(np.float32), "components": comp.astype(np.float32)}


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def index_library(
    files: Sequence[tuple[str, Path]],
    out_dir: Path | None = None,
    append: bool = False,
    skip_isnet: bool = False,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Index a sequence of ``(folder_label, video_path)`` pairs into ShotGraph V3."""
    import numpy as np

    _log = log or (lambda msg: print(msg, flush=True))
    out_path = Path(out_dir) if out_dir is not None else ss.SHOTS_V3_DIR
    out_path.mkdir(parents=True, exist_ok=True)
    paths.mark_not_content_indexed(out_path)

    models = _load_models(skip_isnet=skip_isnet, log=_log)
    t0 = time.perf_counter()

    # Load existing store when --append
    kept_shots: list[dict[str, Any]] = []
    kept_frame_bytes = bytearray()
    kept_emb_bytes = bytearray()
    kept_siglip_vecs: list[Any] = []
    kept_siglip_ids: list[str] = []
    kept_bridges: list[dict[str, Any]] = []
    existing_pca: dict[str, Any] | None = None
    replaced_keys = {_norm_key(fp) for _fl, fp in files}

    if append and ss.is_available(out_path):
        old_meta = json.loads((out_path / "shots_v3_meta.json").read_text(encoding="utf-8"))
        old_frames = (out_path / "shots_v3_frames.bin").read_bytes()
        old_embs = (out_path / "shots_v3_emb.bin").read_bytes()
        sig_npy = out_path / "shots_v3_siglip.fp16.npy"
        sig_ids_p = out_path / "shots_v3_siglip_ids.json"
        old_sig_map: dict[str, Any] = {}
        if sig_npy.is_file() and sig_ids_p.is_file():
            arr = np.load(sig_npy)
            ids = json.loads(sig_ids_p.read_text(encoding="utf-8"))
            for i, sid in enumerate(ids):
                if i < len(arr):
                    old_sig_map[str(sid)] = arr[i]
        pca_p = out_path / "shots_v3_pca.npz"
        if pca_p.is_file():
            with np.load(pca_p) as pz:
                existing_pca = {"mean": pz["mean"].copy(), "components": pz["components"].copy()}
        new_off = 0
        for s in old_meta.get("shots") or ():
            if _norm_key(s.get("parent_path") or "") in replaced_keys:
                continue
            off = int(s["frame_offset"])
            cnt = int(s["frame_count"])
            kept_frame_bytes.extend(old_frames[off * ss.FRAME_SIZE : (off + cnt) * ss.FRAME_SIZE])
            kept_emb_bytes.extend(old_embs[off * ss.EMB_DIM : (off + cnt) * ss.EMB_DIM])
            sc = dict(s)
            sc["frame_offset"] = new_off
            kept_shots.append(sc)
            sid = str(sc["shot_id"])
            if sid in old_sig_map:
                kept_siglip_vecs.append(old_sig_map[sid])
                kept_siglip_ids.append(sid)
            if sc.get("is_impact_bridge"):
                kept_bridges.append({
                    "shot_id": sid,
                    "parent_path": sc["parent_path"],
                    "parent_name": sc["parent_name"],
                    "parent_folder": sc["parent_folder"],
                    "in_t": sc["in_t"],
                    "out_t": sc["out_t"],
                    "duration": sc["duration"],
                })
            new_off += cnt

    new_shots: list[dict[str, Any]] = []
    new_frame_tuples: list[tuple] = []
    new_dino_chunks: list[Any] = []
    new_sig_interp_chunks: list[Any] = []
    new_sig_shot_chunks: list[Any] = []
    new_bridges: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    frame_cursor = len(kept_frame_bytes) // ss.FRAME_SIZE
    for idx, (folder_label, fp) in enumerate(files, 1):
        ct0 = time.perf_counter()
        try:
            res = index_single_video(fp, folder_label=folder_label, models=models)
            for s in res["shots"]:
                s["frame_offset"] = frame_cursor
                frame_cursor += int(s["frame_count"])
                new_shots.append(s)
            new_frame_tuples.extend(res["frame_tuples"])
            if len(res["dino_feats"]):
                new_dino_chunks.append(res["dino_feats"])
                new_sig_interp_chunks.append(res["siglip_interp"])
            if len(res["siglip_shots"]):
                new_sig_shot_chunks.append(res["siglip_shots"])
            new_bridges.extend(res["impact_bridges"])
        except Exception as exc:
            errors.append({"file": str(fp), "error": str(exc)[:260]})
            _log(f"  ERR [{idx}/{len(files)}] {fp.name}: {exc}")
        if idx % 10 == 0 or idx == len(files) or len(files) <= 5:
            _log(
                f"  [{idx}/{len(files)}] {fp.name} ({time.perf_counter()-ct0:.2f}s) "
                f"| shots={len(new_shots)} frames={len(new_frame_tuples)} elapsed={time.perf_counter()-t0:.1f}s"
            )

    # Concatenate new DINOv2 + SigLIP and project via PCA -> int8 embeddings
    if new_dino_chunks:
        dino_all = np.concatenate(new_dino_chunks, axis=0)
        sig_all = np.concatenate(new_sig_interp_chunks, axis=0)
        concat_all = np.concatenate([dino_all, sig_all], axis=1)
        new_emb_i8, pca_dict = _fit_or_apply_pca(concat_all, existing_pca=existing_pca, out_dim=ss.EMB_DIM)
    else:
        new_emb_i8, pca_dict = _fit_or_apply_pca(np.zeros((0, 1152), dtype=np.float32), existing_pca=existing_pca, out_dim=ss.EMB_DIM)

    # Pack frames and embeddings
    new_frame_bytes = bytearray()
    for tup in new_frame_tuples:
        new_frame_bytes.extend(ss.FRAME_STRUCT.pack(*tup))

    all_shots = kept_shots + new_shots
    all_bridges = kept_bridges + new_bridges
    all_frame_bytes = bytes(kept_frame_bytes) + bytes(new_frame_bytes)
    all_emb_bytes = bytes(kept_emb_bytes) + new_emb_i8.tobytes()

    # Palette world clustering across all shots
    world_names, world_adj = flow_v2.cluster_palette_worlds_stdlib(all_shots, k=6)

    # Assemble shot-level SigLIP matrix
    all_sig_ids = list(kept_siglip_ids) + [s["shot_id"] for s in new_shots]
    sig_parts = []
    if kept_siglip_vecs:
        sig_parts.append(np.stack(kept_siglip_vecs, axis=0).astype(np.float16))
    if new_sig_shot_chunks:
        sig_parts.extend(new_sig_shot_chunks)
    if sig_parts:
        all_sig_mat = np.concatenate(sig_parts, axis=0).astype(np.float16)
    else:
        all_sig_mat = np.zeros((0, 768), dtype=np.float16)

    # Coverage stats
    total_dur = round(sum(float(s.get("duration") or 0.0) for s in all_shots), 2)
    empty_shots = sum(1 for s in all_shots if s.get("is_empty_bg"))
    active_dur = round(sum(float(s.get("duration") or 0.0) for s in all_shots if not s.get("is_empty_bg")), 2)
    total_frames = len(all_frame_bytes) // ss.FRAME_SIZE
    elapsed = time.perf_counter() - t0

    meta = {
        "schema": ss.SHOTS_V3_SCHEMA,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "sample_fps": ss.SAMPLE_FPS,
        "dt": ss.DT,
        "frame_size": ss.FRAME_SIZE,
        "emb_dim": ss.EMB_DIM,
        "seg_backend": str(models.get("isnet_backend") or "unknown"),
        "source_files": len({_norm_key(s.get("parent_path") or "") for s in all_shots}),
        "shot_count": len(all_shots),
        "frame_count": total_frames,
        "impact_bridge_count": len(all_bridges),
        "total_duration_s": total_dur,
        "active_duration_s": active_dur,
        "empty_bg_shot_count": empty_shots,
        "empty_bg_rate": round(empty_shots / max(1, len(all_shots)), 4),
        "palette_worlds": {str(k): v for k, v in world_names.items()},
        "palette_world_adjacency": {str(k): v for k, v in world_adj.items()},
        "errors": errors,
        "elapsed_s": round(elapsed, 2),
        "shots": all_shots,
        "impact_bridges": all_bridges,
    }

    # Atomic writes
    _atomic_write_bytes(out_path / "shots_v3_frames.bin", all_frame_bytes)
    _atomic_write_bytes(out_path / "shots_v3_emb.bin", all_emb_bytes)
    tmp_pca = out_path / "shots_v3_pca.tmp.npz"
    np.savez_compressed(tmp_pca, mean=pca_dict["mean"], components=pca_dict["components"])
    tmp_pca.replace(out_path / "shots_v3_pca.npz")
    tmp_sig = out_path / "shots_v3_siglip.fp16.tmp.npy"
    np.save(tmp_sig, all_sig_mat)
    tmp_sig.replace(out_path / "shots_v3_siglip.fp16.npy")
    _atomic_write_bytes(
        out_path / "shots_v3_siglip_ids.json",
        json.dumps(all_sig_ids).encode("utf-8"),
    )
    _atomic_write_bytes(
        out_path / "shots_v3_meta.json",
        json.dumps(meta).encode("utf-8"),
    )

    return {k: v for k, v in meta.items() if k not in ("shots", "impact_bridges")}
