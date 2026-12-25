"""Environment verification & live 3-frame smoke test for AnimeEditorPlus P1 stack.

Run via:
    .venv\\Scripts\\python.exe verify_env.py
"""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / "tools"
CHECKSUMS = TOOLS / "checksums.json"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _find_ffmpeg():
    from src.editor import media
    return media.ffmpeg()


def main():
    report = {"python": sys.executable, "checks": {}, "ok": True}

    # 1) PyTorch + CUDA RTX 4070
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        dev = torch.cuda.get_device_name(0) if cuda_ok else "NONE"
        if cuda_ok:
            t = torch.ones((64, 64), device="cuda", dtype=torch.float16)
            _ = float((t @ t).mean().item())
        report["checks"]["torch_cuda"] = {"ok": bool(cuda_ok), "version": torch.__version__, "device": dev}
        if not cuda_ok:
            report["ok"] = False
    except Exception as exc:
        report["checks"]["torch_cuda"] = {"ok": False, "error": str(exc)}
        report["ok"] = False

    # 2) OpenCLIP / OpenCV / PySceneDetect
    for mod_name in ("open_clip", "cv2", "scenedetect", "PIL", "numpy"):
        try:
            m = __import__(mod_name)
            if mod_name == "cv2":
                m.setNumThreads(2)
            report["checks"][mod_name] = {"ok": True, "version": str(getattr(m, "__version__", "ok"))}
        except Exception as exc:
            report["checks"][mod_name] = {"ok": False, "error": str(exc)}
            report["ok"] = False

    # 3) SHA256 checksums for pinned tools/
    if CHECKSUMS.is_file():
        expected = json.loads(CHECKSUMS.read_text(encoding="utf-8-sig"))
        sum_ok = True
        bad = []
        for rel, want in expected.items():
            p = TOOLS / rel
            if not p.is_file():
                sum_ok = False
                bad.append(f"MISSING:{rel}")
                continue
            got = _sha256(p)
            if got != want.upper():
                sum_ok = False
                bad.append(f"MISMATCH:{rel}")
        report["checks"]["checksums"] = {"ok": sum_ok, "count": len(expected), "bad": bad}
        if not sum_ok:
            report["ok"] = False
    else:
        report["checks"]["checksums"] = {"ok": False, "error": "tools/checksums.json missing"}
        report["ok"] = False

    # 4) Live 3-frame smoke test on BOTH rife-v4.6 (-g 0, NO -u) and realesr-animevideov3 (-g 0)
    ff = _find_ffmpeg()
    rife_exe = TOOLS / "rife-ncnn-vulkan" / "rife-ncnn-vulkan.exe"
    rife_model = TOOLS / "rife-ncnn-vulkan" / "rife-v4.6"
    esr_exe = TOOLS / "realesrgan-ncnn-vulkan" / "realesrgan-ncnn-vulkan.exe"
    esr_models = TOOLS / "realesrgan-ncnn-vulkan" / "models"

    tmp = Path(tempfile.mkdtemp(prefix="aep_verify_"))
    try:
        in_dir = tmp / "in"
        rife_out = tmp / "rife_out"
        esr_out = tmp / "esr_out"
        for d in (in_dir, rife_out, esr_out):
            d.mkdir()
        subprocess.run(
            [str(ff), "-nostdin", "-y", "-v", "error", "-f", "lavfi",
             "-i", "testsrc=size=128x72:rate=24:duration=0.2", "-frames:v", "3",
             str(in_dir / "%08d.png")],
            check=True, timeout=30,
        )
        # RIFE v4.6 smoke test (3 frames -> 6 frames)
        if rife_exe.is_file() and rife_model.is_dir():
            r = subprocess.run(
                [str(rife_exe), "-i", str(in_dir), "-o", str(rife_out),
                 "-m", str(rife_model), "-g", "0", "-f", "%08d.png"],
                capture_output=True, text=True, timeout=60,
            )
            r_cnt = len(list(rife_out.glob("*.png")))
            r_ok = (r.returncode == 0 and r_cnt == 6)
            report["checks"]["rife_v46_smoke"] = {"ok": r_ok, "rc": r.returncode, "out_frames": r_cnt}
            if not r_ok:
                report["ok"] = False
        else:
            report["checks"]["rife_v46_smoke"] = {"ok": False, "error": "missing exe/model"}
            report["ok"] = False

        # Real-ESRGAN animevideov3 smoke test (3 frames -> 3 upscaled frames)
        if esr_exe.is_file() and esr_models.is_dir():
            e = subprocess.run(
                [str(esr_exe), "-i", str(in_dir), "-o", str(esr_out),
                 "-n", "realesr-animevideov3", "-s", "2", "-m", str(esr_models),
                 "-g", "0", "-f", "png"],
                capture_output=True, text=True, timeout=60,
            )
            e_cnt = len(list(esr_out.glob("*.png")))
            e_ok = (e.returncode == 0 and e_cnt == 3)
            report["checks"]["realesrgan_smoke"] = {"ok": e_ok, "rc": e.returncode, "out_frames": e_cnt}
            if not e_ok:
                report["ok"] = False
        else:
            report["checks"]["realesrgan_smoke"] = {"ok": False, "error": "missing exe/models"}
            report["ok"] = False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(json.dumps(report, indent=2))
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
