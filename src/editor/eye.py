"""Look at join frames and score whether two shots share motion, color, and framing."""
import subprocess
from pathlib import Path

W, H = 32, 18


def grab(ffmpeg, path, when, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(ffmpeg), "-nostdin", "-y", "-v", "error", "-ss", f"{max(0, when):.3f}",
         "-i", str(path), "-frames:v", "1", "-vf", f"scale={W}:{H}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", str(dest)],
        check=True, timeout=30)
    raw = dest.read_bytes()
    if len(raw) < W * H * 3:
        return bytes(W * H * 3)
    return raw[:W * H * 3]


def luma(raw):
    return [0.3 * raw[i] + 0.6 * raw[i + 1] + 0.1 * raw[i + 2] for i in range(0, len(raw), 3)]


def describe(raw):
    ys = luma(raw)
    n = len(ys)
    r = sum(raw[0::3]) / n
    g = sum(raw[1::3]) / n
    b = sum(raw[2::3]) / n
    y = sum(ys) / n
    mass = sum(abs(v - y) for v in ys) or 1
    cx = sum((i % W) * abs(ys[i] - y) for i in range(n)) / mass / W
    cy = sum((i // W) * abs(ys[i] - y) for i in range(n)) / mass / H
    contrast = (sum((v - y) ** 2 for v in ys) / n) ** 0.5
    return {"r": r, "g": g, "b": b, "y": y, "cx": cx, "cy": cy, "contrast": contrast}


def motion(prev, curr):
    a, b = luma(prev), luma(curr)
    best, dx, dy = 1e9, 0, 0
    for oy in range(-3, 4):
        for ox in range(-3, 4):
            sad = n = 0
            for y in range(3, H - 3):
                for x in range(3, W - 3):
                    sad += abs(a[y * W + x] - b[(y + oy) * W + (x + ox)])
                    n += 1
            score = sad / n
            if score < best:
                best, dx, dy = score, ox, oy
    mag = sum(abs(p - q) for p, q in zip(a, b)) / len(a)
    return {"dx": dx, "dy": dy, "mag": mag, "sad": best}


def cosine(a, b):
    denom = ((a["dx"] ** 2 + a["dy"] ** 2) * (b["dx"] ** 2 + b["dy"] ** 2)) ** 0.5
    if denom < 0.5:
        return 0.0
    return (a["dx"] * b["dx"] + a["dy"] * b["dy"]) / denom


def join_score(left, right):
    color = abs(left["tail"]["y"] - right["head"]["y"]) + 0.25 * abs(left["tail"]["r"] - right["head"]["r"])
    framing = 40 * (abs(left["tail"]["cx"] - right["head"]["cx"]) + abs(left["tail"]["cy"] - right["head"]["cy"]))
    scale = abs(left["tail"]["contrast"] - right["head"]["contrast"])
    direction = 18 * (1 - cosine(left["exit"], right["enter"]))
    energy = abs(left["exit"]["mag"] - right["enter"]["mag"])
    return color + framing + scale + direction + energy


def still(ffmpeg, path, when, dest):
    subprocess.run(
        [str(ffmpeg), "-nostdin", "-y", "-v", "error", "-ss", f"{max(0, when):.3f}",
         "-i", str(path), "-frames:v", "1", "-update", "1", str(dest)],
        check=True, timeout=30)
