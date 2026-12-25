"""Procedural SFX synthesis, stem rendering, pre-drop LPF, and master mix.

Pure Python stdlib plus FFmpeg. Optional user packs live in
``Documents/animeeditorplus_projects/sfx/{whoosh,impact,riser,glitch}/``.
"""
from __future__ import annotations

import math
import random
import wave
from array import array
from collections import OrderedDict
from pathlib import Path

from . import media, paths

SAMPLE_RATE = 48000
CHANNELS = 2
SAMPLE_WIDTH = 2
FPS = 24
SFX_MODES = ("auto", "subtle", "bold", "off")
DEFAULT_SFX_DIR = paths.ROOT / "sfx"

WHOOSH_KINDS = (
    "whoosh_left", "whoosh_right", "whoosh_up", "whoosh_down", "whoosh_zoom",
)
IMPACT_KINDS = ("impact_sub", "impact_punch")
RISER_KIND = "riser_sweep"
GLITCH_KIND = "sfx_glitch"
SEMANTIC_ACTION_KINDS = ("sword_clang", "fist_impact", "fire_whoosh", "energy_charge")
SEMANTIC_TRANSITION_KINDS = frozenset(("fire_whoosh", "energy_charge"))
SEMANTIC_IMPACT_KINDS = frozenset(("sword_clang", "fist_impact"))
_PITCH_CYCLE = (1.0, 1.055, 0.945, 1.08, 0.925)

_WHOOSH_TRANSITIONS = {
    "whip_left": "whoosh_left",
    "slide_left": "whoosh_left",
    "swoosh_left": "whoosh_left",
    "whip_right": "whoosh_right",
    "slide_right": "whoosh_right",
    "swoosh_right": "whoosh_right",
    "whip_up": "whoosh_up",
    "slide_up": "whoosh_up",
    "swoosh_up": "whoosh_up",
    "whip_down": "whoosh_down",
    "slide_down": "whoosh_down",
    "swoosh_down": "whoosh_down",
    "whip_zoom_in": "whoosh_zoom",
    "whip_zoom_out": "whoosh_zoom",
    "zoom_through": "whoosh_zoom",
    "zoom": "whoosh_zoom",
    "spin_cw": "whoosh_right",
    "spin_ccw": "whoosh_left",
    "displace_warp": "whoosh_zoom",
    "lens_zoom": "whoosh_zoom",
}
_GLITCH_TRANSITIONS = frozenset(("rgb_split", "glitch_tear", "glitch"))
_IMPACT_TRANSITIONS = frozenset((
    "cam_shake_hard", "impact_frame_bw", "impact_invert", "fisheye_punch",
    "impact", "cam_shake_hit",
))
_PACK_FOLDER = {
    "whoosh_left": "whoosh",
    "whoosh_right": "whoosh",
    "whoosh_up": "whoosh",
    "whoosh_down": "whoosh",
    "whoosh_zoom": "whoosh",
    "impact_sub": "impact",
    "impact_punch": "impact",
    "riser_sweep": "riser",
    "sfx_glitch": "glitch",
    "sword_clang": "sword",
    "fist_impact": "fist",
    "fire_whoosh": "fire",
    "energy_charge": "energy",
}
_MODE_GAPS = {
    "subtle": {"whoosh": 0.28, "impact": 0.34, "glitch": 0.30},
    "auto": {"whoosh": 0.16, "impact": 0.22, "glitch": 0.18},
    "bold": {"whoosh": 0.11, "impact": 0.16, "glitch": 0.12},
}
_MODE_MIX_DB = {
    "auto": (-9.0, -6.0),
    "subtle": (-14.0, -11.0),
    "bold": (-6.0, -3.0),
}
_CUE_CACHE = OrderedDict()
_CUE_CACHE_MAX = 32
_TAIL_FADE_S = 0.010


def normalize_sfx_mode(value):
    key = str(value or "auto").strip().lower()
    return key if key in SFX_MODES else "auto"


def default_sfx_dir():
    return DEFAULT_SFX_DIR


def _clamp(value, lo, hi):
    return lo if value < lo else hi if value > hi else value


def _soft_clip(sample, ceiling=0.97):
    mag = abs(sample)
    if mag <= ceiling:
        return sample
    extra = math.tanh((mag - ceiling) / 0.08) * 0.03
    return math.copysign(min(0.999, ceiling + extra), sample)


def _n_samples(seconds):
    return max(1, int(round(float(seconds) * SAMPLE_RATE)))


def _snap_frame(when):
    return round(float(when) * FPS) / FPS


def _db_to_lin(db):
    return 10.0 ** (float(db) / 20.0)


def _write_wav(path, left, right):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = min(len(left), len(right))
    frames = array("h")
    for i in range(n):
        lv = int(_clamp(round(_soft_clip(left[i]) * 32767.0), -32767, 32767))
        rv = int(_clamp(round(_soft_clip(right[i]) * 32767.0), -32767, 32767))
        frames.append(lv)
        frames.append(rv)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(CHANNELS)
        handle.setsampwidth(SAMPLE_WIDTH)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(frames.tobytes())
    return path


def _pcm_to_float(raw, sampwidth, nchannels):
    if sampwidth == 2:
        ints = array("h")
        ints.frombytes(raw)
        scale = 32768.0
        values = [s / scale for s in ints]
    elif sampwidth == 1:
        values = [(b - 128) / 128.0 for b in raw]
    elif sampwidth == 3:
        values = []
        for i in range(0, len(raw), 3):
            chunk = raw[i:i + 3]
            if len(chunk) < 3:
                break
            val = chunk[0] | (chunk[1] << 8) | (chunk[2] << 16)
            if val >= 0x800000:
                val -= 0x1000000
            values.append(val / 8388608.0)
    elif sampwidth == 4:
        ints = array("i")
        ints.frombytes(raw)
        values = [s / 2147483648.0 for s in ints]
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")
    if nchannels <= 1:
        return values, list(values)
    left = values[0::nchannels]
    right = values[1::nchannels] if nchannels > 1 else list(left)
    if len(right) < len(left):
        right.extend([0.0] * (len(left) - len(right)))
    return left, right


def _resample_channel(src, src_rate, dst_rate, dst_n):
    if not src:
        return [0.0] * dst_n
    if src_rate == dst_rate and len(src) == dst_n:
        return list(src)
    out = [0.0] * dst_n
    if dst_n <= 1 or len(src) == 1:
        fill = src[0] if src else 0.0
        return [fill] * dst_n
    scale = (len(src) - 1) / max(1, dst_n - 1)
    last = len(src) - 1
    for i in range(dst_n):
        pos = i * scale
        j = int(pos)
        frac = pos - j
        a = src[j]
        b = src[j + 1] if j < last else src[last]
        out[i] = a + (b - a) * frac
    return out


def _fade_tail(left, right, rate, fade_s=_TAIL_FADE_S):
    n = min(len(left), len(right))
    if n <= 1:
        return left, right
    fade_n = min(n, max(1, int(round(float(fade_s) * float(rate or SAMPLE_RATE)))))
    for i in range(fade_n):
        gain = (fade_n - 1 - i) / max(1, fade_n - 1)
        idx = n - fade_n + i
        left[idx] *= gain
        right[idx] *= gain
    return left, right


def _slice_resample_stereo(left, right, rate, max_seconds=None):
    """Trim at the source rate, then resample to 48 kHz without changing pitch."""
    rate = int(rate or SAMPLE_RATE)
    src_n = min(len(left), len(right))
    left, right = list(left[:src_n]), list(right[:src_n])
    truncated = False
    if max_seconds is not None:
        keep_n = min(src_n, max(1, int(round(float(max_seconds) * rate))))
        truncated = keep_n < src_n
        left, right = left[:keep_n], right[:keep_n]
        src_n = keep_n
    if truncated:
        _fade_tail(left, right, rate)
    duration = src_n / float(rate)
    dst_n = _n_samples(duration)
    left = _resample_channel(left, rate, SAMPLE_RATE, dst_n)
    right = _resample_channel(right, rate, SAMPLE_RATE, dst_n)
    return left, right


def _s16le_to_stereo(raw):
    usable = len(raw) - (len(raw) % 2)
    ints = array("h")
    ints.frombytes(raw[:usable])
    scale = 32768.0
    values = [s / scale for s in ints]
    if len(values) < 2:
        fill = values[0] if values else 0.0
        return [fill], [fill]
    left = values[0::2]
    right = values[1::2]
    if len(right) < len(left):
        right.extend([0.0] * (len(left) - len(right)))
    return left, right


def _load_wav_ffmpeg(path, max_seconds=None):
    """Decode any FFmpeg-readable audio file to 48 kHz stereo float channels."""
    tool = media.ffmpeg()
    if not tool:
        raise ValueError("FFmpeg was not found. Put ffmpeg.exe in tools/ or on PATH.")
    args = [str(tool), "-nostdin", "-v", "error", "-i", str(path)]
    if max_seconds is not None:
        # Decode a hair past the trim so the Python slice can still detect truncation.
        args += ["-t", f"{float(max_seconds) + 0.05:.4f}"]
    args += ["-ac", "2", "-ar", "48000", "-f", "s16le", "-"]
    done = media.ffmpeg_run(args, check=True, capture=True, timeout=60)
    raw = done.stdout or b""
    if not raw:
        raise ValueError(f"FFmpeg produced no audio for {path}")
    left, right = _s16le_to_stereo(raw)
    return _slice_resample_stereo(left, right, SAMPLE_RATE, max_seconds=max_seconds)


def _load_wav_pcm(path, max_seconds=None):
    path = Path(path)
    with wave.open(str(path), "rb") as handle:
        nchannels = handle.getnchannels()
        sampwidth = handle.getsampwidth()
        rate = handle.getframerate()
        nframes = handle.getnframes()
        keep_n = nframes
        if max_seconds is not None:
            keep_n = min(nframes, max(1, int(round(float(max_seconds) * rate))))
        raw = handle.readframes(keep_n)
        truncated = keep_n < nframes
    left, right = _pcm_to_float(raw, sampwidth, nchannels)
    src_n = min(len(left), len(right))
    left, right = left[:src_n], right[:src_n]
    if truncated:
        _fade_tail(left, right, rate)
    duration = src_n / float(rate or SAMPLE_RATE)
    dst_n = _n_samples(duration)
    left = _resample_channel(left, rate, SAMPLE_RATE, dst_n)
    right = _resample_channel(right, rate, SAMPLE_RATE, dst_n)
    return left, right


def load_wav_stereo(path, max_seconds=None):
    """Load a WAV as 48 kHz stereo float channels, resampling/trimming as needed."""
    path = Path(path)
    try:
        return _load_wav_pcm(path, max_seconds=max_seconds)
    except (wave.Error, ValueError, EOFError):
        return _load_wav_ffmpeg(path, max_seconds=max_seconds)


def _pink_noise(n, rng):
    b0 = b1 = b2 = b3 = b4 = b5 = b6 = 0.0
    out = [0.0] * n
    for i in range(n):
        white = rng.uniform(-1.0, 1.0)
        b0 = 0.99886 * b0 + white * 0.0555179
        b1 = 0.99332 * b1 + white * 0.0750759
        b2 = 0.96900 * b2 + white * 0.1538520
        b3 = 0.86650 * b3 + white * 0.3104856
        b4 = 0.55000 * b4 + white * 0.5329522
        b5 = -0.7616 * b5 - white * 0.0168980
        sample = b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362
        b6 = white * 0.115926
        out[i] = sample * 0.11
    return out


def _one_pole_alpha(cutoff):
    cutoff = _clamp(float(cutoff), 20.0, SAMPLE_RATE * 0.45)
    return 1.0 - math.exp(-2.0 * math.pi * cutoff / SAMPLE_RATE)


def _bandpass_sweep(noise, cuts):
    """Apply a time-varying one-pole HP+LP bandpass following ``cuts`` Hz."""
    n = len(noise)
    hp = lp = 0.0
    out = [0.0] * n
    for i in range(n):
        cutoff = cuts[i] if i < len(cuts) else cuts[-1]
        a_lp = _one_pole_alpha(cutoff * 1.35)
        a_hp = _one_pole_alpha(max(40.0, cutoff * 0.45))
        lp += a_lp * (noise[i] - lp)
        hp += a_hp * (lp - hp)
        out[i] = lp - hp
    return out


def _envelope(n, attack=0.12, release=0.38):
    att = max(1, int(n * attack))
    rel = max(1, int(n * release))
    env = [1.0] * n
    for i in range(att):
        env[i] = i / att
    for i in range(rel):
        env[n - 1 - i] *= i / rel
    return env


def _pan_gains(pan):
    pan = _clamp(float(pan), -1.0, 1.0)
    angle = (pan + 1.0) * 0.25 * math.pi
    return math.cos(angle), math.sin(angle)


def _apply_pan_curve(left, right, pan_fn):
    n = min(len(left), len(right))
    out_l = [0.0] * n
    out_r = [0.0] * n
    for i in range(n):
        t = i / max(1, n - 1)
        lg, rg = _pan_gains(pan_fn(t))
        mid = 0.5 * (left[i] + right[i])
        out_l[i] = mid * lg * 1.414
        out_r[i] = mid * rg * 1.414
    return out_l, out_r


def _whoosh_pan_fn(kind):
    if kind == "whoosh_left":
        return lambda t: 0.92 - 1.84 * t
    if kind == "whoosh_right":
        return lambda t: -0.92 + 1.84 * t
    if kind == "whoosh_up":
        return lambda t: 0.18 * math.sin(t * math.pi)
    if kind == "whoosh_down":
        return lambda t: -0.18 * math.sin(t * math.pi)
    return lambda t: 0.08 * math.sin(t * 2.0 * math.pi)


def synth_whoosh(kind="whoosh_left", duration=0.32, seed=1):
    kind = kind if kind in WHOOSH_KINDS else "whoosh_left"
    n = _n_samples(duration)
    rng = random.Random(seed + hash(kind) % 997)
    noise = _pink_noise(n, rng)
    white = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    mixed = [0.72 * noise[i] + 0.28 * white[i] for i in range(n)]
    cuts = [0.0] * n
    for i in range(n):
        t = i / max(1, n - 1)
        if t < 0.5:
            cuts[i] = 250.0 + (2400.0 - 250.0) * (t / 0.5)
        else:
            cuts[i] = 2400.0 + (350.0 - 2400.0) * ((t - 0.5) / 0.5)
    filtered = _bandpass_sweep(mixed, cuts)
    env = _envelope(n, attack=0.10, release=0.42)
    peak = max((abs(v) for v in filtered), default=1.0) or 1.0
    scale = 0.78 / peak
    left = [filtered[i] * env[i] * scale for i in range(n)]
    right = list(left)
    return _apply_pan_curve(left, right, _whoosh_pan_fn(kind))


def synth_impact(kind="impact_sub", seed=2):
    kind = kind if kind in IMPACT_KINDS else "impact_sub"
    body_s = 0.280
    tail_s = 0.22 if kind == "impact_sub" else 0.14
    n = _n_samples(body_s + tail_s)
    rng = random.Random(seed + (0 if kind == "impact_sub" else 17))
    left = [0.0] * n
    right = [0.0] * n
    body_n = _n_samples(body_s)
    start_hz = 115.0 if kind == "impact_sub" else 148.0
    end_hz = 36.0 if kind == "impact_sub" else 52.0
    phase = 0.0
    click_n = max(8, int(0.004 * SAMPLE_RATE))
    for i in range(n):
        t = i / SAMPLE_RATE
        frac = min(1.0, i / max(1, body_n - 1))
        hz = start_hz + (end_hz - start_hz) * (frac ** 0.72)
        phase += 2.0 * math.pi * hz / SAMPLE_RATE
        body_env = math.exp(-t * (7.4 if kind == "impact_sub" else 10.5))
        body = math.sin(phase) * body_env
        click = 0.0
        if i < click_n:
            click = (1.0 - i / click_n) * (0.85 if kind == "impact_punch" else 0.55)
            click *= 1.0 if (i % 2 == 0) else -0.35
        noise = rng.uniform(-1.0, 1.0) * math.exp(-t * 28.0) * 0.18
        sample = body * (0.92 if kind == "impact_sub" else 0.78) + click + noise
        left[i] = sample
        right[i] = sample * (0.98 if kind == "impact_sub" else 1.0)
    peak = max(max(abs(v) for v in left), max(abs(v) for v in right), 1e-6)
    scale = 0.90 / peak
    return [v * scale for v in left], [v * scale for v in right]


def synth_riser(duration=1.6, seed=3):
    duration = _clamp(float(duration), 0.5, 2.2)
    n = _n_samples(duration)
    rng = random.Random(seed)
    noise = _pink_noise(n, rng)
    cuts = [0.0] * n
    left = [0.0] * n
    right = [0.0] * n
    phase_a = phase_b = 0.0
    for i in range(n):
        t = i / max(1, n - 1)
        cuts[i] = 280.0 + 4200.0 * (t ** 1.15)
    filtered = _bandpass_sweep(noise, cuts)
    peak = max((abs(v) for v in filtered), default=1.0) or 1.0
    for i in range(n):
        t = i / max(1, n - 1)
        swell = t ** 1.35
        phase_a += 2.0 * math.pi * (180.0 + 520.0 * t) / SAMPLE_RATE
        phase_b += 2.0 * math.pi * (360.0 + 880.0 * t) / SAMPLE_RATE
        harm = 0.22 * math.sin(phase_a) + 0.12 * math.sin(phase_b)
        sample = (filtered[i] / peak) * 0.62 * swell + harm * swell
        # Sharp cutoff at the end of the cue.
        if i > n - int(0.012 * SAMPLE_RATE):
            sample *= max(0.0, (n - 1 - i) / max(1, int(0.012 * SAMPLE_RATE)))
        pan = -0.25 + 0.50 * t
        lg, rg = _pan_gains(pan)
        left[i] = sample * lg * 1.2
        right[i] = sample * rg * 1.2
    return left, right


def synth_glitch(duration=0.120, seed=4):
    n = _n_samples(duration)
    rng = random.Random(seed)
    left = [0.0] * n
    right = [0.0] * n
    hold = 0.0
    hold_r = 0.0
    step = max(2, int(SAMPLE_RATE / 4200.0))
    phase = 0.0
    for i in range(n):
        t = i / SAMPLE_RATE
        env = math.exp(-t * 18.0) * (1.0 if i < n * 0.82 else (n - i) / max(1, n * 0.18))
        if i % step == 0:
            raw = rng.uniform(-1.0, 1.0)
            crushed = math.floor(raw * 6.0) / 6.0
            hold = crushed
            hold_r = math.floor(rng.uniform(-1.0, 1.0) * 6.0) / 6.0
        phase += 2.0 * math.pi * (1480.0 + 620.0 * math.sin(t * 90.0)) / SAMPLE_RATE
        metal = math.sin(phase) * 0.45 + math.sin(phase * 1.97) * 0.22
        left[i] = (hold * 0.55 + metal) * env * 0.72
        right[i] = (hold_r * 0.55 + metal * 0.92) * env * 0.72
    return left, right


def synth_sword_clang(duration=0.42, seed=5):
    """Metallic inharmonic sword clang + crisp steel scrape transient."""
    n = _n_samples(duration)
    rng = random.Random(seed)
    base_hz = 1180.0 + rng.uniform(-55.0, 55.0)
    partials = ((1.0, 0.44, 6.2), (2.756, 0.30, 8.8), (5.404, 0.18, 12.5), (8.933, 0.10, 16.0))
    phases = [0.0] * len(partials)
    left = [0.0] * n
    right = [0.0] * n
    hp_prev_x = hp_prev_y = 0.0
    scrape_n = max(16, int(0.024 * SAMPLE_RATE))
    for i in range(n):
        t = i / SAMPLE_RATE
        sig = 0.0
        for p_idx, (mult, amp, decay) in enumerate(partials):
            phases[p_idx] += 2.0 * math.pi * (base_hz * mult) / SAMPLE_RATE
            sig += amp * math.sin(phases[p_idx]) * math.exp(-t * decay)
        if i < scrape_n:
            w = rng.uniform(-1.0, 1.0)
            hp = 0.86 * (hp_prev_y + w - hp_prev_x)
            hp_prev_x, hp_prev_y = w, hp
            sig += hp * (1.0 - i / scrape_n) * 0.58
        env = min(1.0, i / max(1, int(0.002 * SAMPLE_RATE)))
        left[i] = sig * env * 0.92
        right[i] = sig * env * 0.86 + 0.06 * math.sin(phases[1] + 0.7) * math.exp(-t * 10.0)
    peak = max(max(abs(v) for v in left), max(abs(v) for v in right), 1e-6)
    scale = 0.88 / peak
    return [v * scale for v in left], [v * scale for v in right]


def synth_fist_impact(duration=0.36, seed=6):
    """Tight punch sub-drop + bandpass air/crack burst + short body resonance."""
    n = _n_samples(duration)
    rng = random.Random(seed)
    left = [0.0] * n
    right = [0.0] * n
    crack_n = max(16, int(0.022 * SAMPLE_RATE))
    raw_noise = [rng.uniform(-1.0, 1.0) for _ in range(crack_n)]
    cuts = [650.0 + 1950.0 * (i / max(1, crack_n - 1)) for i in range(crack_n)]
    crack_bp = _bandpass_sweep(raw_noise, cuts)
    phase = 0.0
    body_phase = 0.0
    for i in range(n):
        t = i / SAMPLE_RATE
        frac = min(1.0, t / max(0.05, duration))
        hz = 140.0 + (40.0 - 140.0) * (frac ** 0.55)
        phase += 2.0 * math.pi * hz / SAMPLE_RATE
        body_phase += 2.0 * math.pi * 210.0 / SAMPLE_RATE
        sub = math.sin(phase) * math.exp(-t * 11.5) * 0.92
        body = math.sin(body_phase) * math.exp(-t * 18.0) * 0.34
        crack = crack_bp[i] * (1.0 - i / crack_n) * 1.45 if i < crack_n else 0.0
        sample = sub + body + crack
        left[i] = sample
        right[i] = sample * 0.97 + crack * 0.10
    peak = max(max(abs(v) for v in left), max(abs(v) for v in right), 1e-6)
    scale = 0.90 / peak
    return [v * scale for v in left], [v * scale for v in right]


def synth_fire_whoosh(duration=0.44, seed=7):
    """Warm low-mid swept pink noise roar + sparse flame crackle impulses."""
    n = _n_samples(duration)
    rng = random.Random(seed)
    noise = _pink_noise(n, rng)
    cuts = [0.0] * n
    for i in range(n):
        t = i / max(1, n - 1)
        if t < 0.45:
            cuts[i] = 160.0 + (980.0 - 160.0) * (t / 0.45)
        else:
            cuts[i] = 980.0 + (240.0 - 980.0) * ((t - 0.45) / 0.55)
    roar = _bandpass_sweep(noise, cuts)
    env = _envelope(n, attack=0.14, release=0.44)
    crackle_raw = [0.0] * n
    for i in range(n):
        if rng.random() < 0.0022:
            burst_len = min(n - i, rng.randint(6, 28))
            amp = rng.uniform(0.35, 0.95) * env[i]
            for j in range(burst_len):
                crackle_raw[i + j] += rng.uniform(-1.0, 1.0) * amp * (1.0 - j / burst_len)
    crackle_cuts = [3800.0 + 3400.0 * (i / max(1, n - 1)) for i in range(n)]
    crackle = _bandpass_sweep(crackle_raw, crackle_cuts)
    peak = max((abs(roar[i] * env[i] + crackle[i] * 0.45) for i in range(n)), default=1.0) or 1.0
    scale = 0.84 / peak
    left = [(roar[i] * env[i] + crackle[i] * 0.45) * scale for i in range(n)]
    right = [(roar[i] * env[i] + crackle[i] * 0.35) * scale for i in range(n)]
    return _apply_pan_curve(left, right, lambda t: -0.35 + 0.70 * t)


def synth_energy_charge(duration=0.52, seed=8):
    """Rising detuned harmonic fifth/octave shimmer + airy filtered sweep."""
    n = _n_samples(duration)
    rng = random.Random(seed)
    noise = _pink_noise(n, rng)
    cuts = [320.0 + 3600.0 * ((i / max(1, n - 1)) ** 1.2) for i in range(n)]
    air = _bandpass_sweep(noise, cuts)
    air_peak = max((abs(v) for v in air), default=1.0) or 1.0
    left = [0.0] * n
    right = [0.0] * n
    p1 = p2 = p3 = 0.0
    for i in range(n):
        t = i / max(1, n - 1)
        f0 = 260.0 + (920.0 - 260.0) * (t ** 1.15)
        p1 += 2.0 * math.pi * f0 / SAMPLE_RATE
        p2 += 2.0 * math.pi * (f0 * 1.498) / SAMPLE_RATE
        p3 += 2.0 * math.pi * (f0 * 2.008) / SAMPLE_RATE
        env = math.sin(min(1.0, t) * math.pi) ** 0.75
        if t > 0.90:
            env *= max(0.0, (1.0 - t) / 0.10)
        tone_l = (0.45 * math.sin(p1) + 0.28 * math.sin(p2) + 0.20 * math.sin(p3))
        tone_r = (0.45 * math.sin(p1 + 0.12) + 0.28 * math.sin(p2 - 0.18) + 0.20 * math.sin(p3 + 0.24))
        sw = (air[i] / air_peak) * 0.34
        left[i] = (tone_l * 0.72 + sw) * env
        right[i] = (tone_r * 0.72 + sw) * env
    peak = max(max(abs(v) for v in left), max(abs(v) for v in right), 1e-6)
    scale = 0.84 / peak
    return [v * scale for v in left], [v * scale for v in right]


def _pitch_shift_stereo(left, right, pitch_ratio=1.0):
    """Pure-stdlib pitch variation via linear resampling + 8ms tail fade."""
    ratio = _clamp(float(pitch_ratio or 1.0), 0.75, 1.35)
    if abs(ratio - 1.0) < 0.005:
        return left, right
    src_n = min(len(left), len(right))
    if src_n <= 16:
        return left, right
    dst_n = max(16, int(round(src_n / ratio)))
    out_l = _resample_channel(left[:src_n], SAMPLE_RATE, SAMPLE_RATE, dst_n)
    out_r = _resample_channel(right[:src_n], SAMPLE_RATE, SAMPLE_RATE, dst_n)
    return _fade_tail(out_l, out_r, SAMPLE_RATE, fade_s=0.008)


_USER_FAMILY_KEYWORDS = {
    "sword_clang": ("sword", "blade", "katana", "clang", "slash", "steel"),
    "fist_impact": ("fist", "punch", "hit", "kick", "strike", "smack"),
    "fire_whoosh": ("fire", "flame", "blaze", "burn", "boom_fire"),
    "energy_charge": ("energy", "charge", "power", "beam", "aura", "zap"),
    "whoosh_left": ("whoosh", "whip", "swoosh", "left"),
    "whoosh_right": ("whoosh", "whip", "swoosh", "right"),
    "whoosh_up": ("whoosh", "whip", "swoosh", "up"),
    "whoosh_down": ("whoosh", "whip", "swoosh", "down"),
    "whoosh_zoom": ("whoosh", "whip", "zoom", "swoosh"),
    "impact_sub": ("impact", "sub", "drop", "boom", "thump", "bass"),
    "impact_punch": ("impact", "punch", "hit", "boom"),
    "riser_sweep": ("riser", "sweep", "swell", "build"),
    "sfx_glitch": ("glitch", "tear", "stutter", "digital"),
}


def _pack_candidates(sfx_dir, kind):
    folder_name = _PACK_FOLDER.get(kind)
    if not folder_name:
        return []
    root = Path(sfx_dir) if sfx_dir else DEFAULT_SFX_DIR
    token = kind.split("_")[-1]
    folder = root / folder_name
    if folder.is_dir():
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
        if files:
            named = [p for p in files if token in p.stem.lower() or kind in p.stem.lower()]
            return named or files
    # Also scan flat sfx/user/ drop folder, inferring family/action from filenames.
    user_dir = root / "user"
    if user_dir.is_dir():
        ufiles = sorted(p for p in user_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
        kws = _USER_FAMILY_KEYWORDS.get(kind, (token,))
        exact = [p for p in ufiles if kind in p.stem.lower()]
        if exact:
            return exact
        matched = [p for p in ufiles if any(kw in p.stem.lower() for kw in kws)]
        if matched:
            return matched
    return []


def _max_cue_seconds(kind):
    if kind in WHOOSH_KINDS:
        return 0.55
    if kind in IMPACT_KINDS:
        return 0.85
    if kind == RISER_KIND:
        return 2.2
    if kind == GLITCH_KIND:
        return 0.20
    if kind == "sword_clang":
        return 0.65
    if kind == "fist_impact":
        return 0.55
    if kind == "fire_whoosh":
        return 0.55
    if kind == "energy_charge":
        return 0.70
    return 1.0


def _cache_get(key):
    cached = _CUE_CACHE.get(key)
    if cached is not None:
        _CUE_CACHE.move_to_end(key)
    return cached


def _cache_put(key, cue):
    _CUE_CACHE[key] = cue
    _CUE_CACHE.move_to_end(key)
    while len(_CUE_CACHE) > _CUE_CACHE_MAX:
        _CUE_CACHE.popitem(last=False)
    return cue


def _pack_mtime_ns(path):
    try:
        return Path(path).stat().st_mtime_ns
    except OSError:
        return 0


def _user_max_seconds(kind, duration=None):
    cap = _max_cue_seconds(kind)
    if kind == RISER_KIND and duration is not None:
        return min(float(duration), cap)
    return cap


def load_or_synth(kind, sfx_dir=None, duration=None, seed=1, pitch_ratio=1.0):
    """Prefer a user pack WAV when present; otherwise synthesize the cue (optional pitch_ratio)."""
    dur_key = None if duration is None else round(float(duration), 3)
    pitch_key = round(_clamp(float(pitch_ratio or 1.0), 0.75, 1.35), 3)
    candidates = _pack_candidates(sfx_dir, kind)
    user_path = candidates[0] if candidates else None
    if user_path is not None:
        cache_key = ("user", str(kind), str(user_path), _pack_mtime_ns(user_path), dur_key, pitch_key)
    else:
        cache_key = ("synth", str(kind), dur_key, int(seed), pitch_key)
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached
    cue = None
    if user_path is not None:
        try:
            left, right = load_wav_stereo(user_path, max_seconds=_user_max_seconds(kind, duration))
            if kind in WHOOSH_KINDS:
                left, right = _apply_pan_curve(left, right, _whoosh_pan_fn(kind))
            cue = (left, right)
        except Exception:
            cue = None
    if cue is None:
        if kind in WHOOSH_KINDS:
            cue = synth_whoosh(kind, duration=duration or 0.32, seed=seed)
        elif kind in IMPACT_KINDS:
            cue = synth_impact(kind, seed=seed)
        elif kind == RISER_KIND:
            cue = synth_riser(duration=duration or 1.6, seed=seed)
        elif kind == GLITCH_KIND:
            cue = synth_glitch(duration=duration or 0.120, seed=seed)
        elif kind == "sword_clang":
            cue = synth_sword_clang(duration=duration or 0.42, seed=seed)
        elif kind == "fist_impact":
            cue = synth_fist_impact(duration=duration or 0.36, seed=seed)
        elif kind == "fire_whoosh":
            cue = synth_fire_whoosh(duration=duration or 0.44, seed=seed)
        elif kind == "energy_charge":
            cue = synth_energy_charge(duration=duration or 0.52, seed=seed)
        else:
            cue = synth_whoosh("whoosh_zoom", duration=duration or 0.28, seed=seed)
        cache_key = ("synth", str(kind), dur_key, int(seed), pitch_key)
    if abs(pitch_key - 1.0) >= 0.005:
        cue = _pitch_shift_stereo(cue[0], cue[1], pitch_key)
    return _cache_put(cache_key, cue)


def _as_time_strength(entry):
    if isinstance(entry, dict):
        t = entry.get("t", entry.get("time", entry.get("drop", entry.get("start"))))
        strength = entry.get("strength", entry.get("score", 1.0))
        try:
            return float(t), float(strength if strength is not None else 1.0)
        except (TypeError, ValueError):
            return None
    if isinstance(entry, (list, tuple)) and entry:
        try:
            t = float(entry[0])
            strength = float(entry[1]) if len(entry) > 1 else 1.0
            return t, strength
        except (TypeError, ValueError):
            return None
    try:
        return float(entry), 1.0
    except (TypeError, ValueError):
        return None


def _window_times(entries, start, duration):
    start = float(start or 0.0)
    duration = float(duration or 0.0)
    local = []
    for entry in entries or ():
        parsed = _as_time_strength(entry)
        if not parsed:
            continue
        t, strength = parsed
        rel = t - start
        if rel < -0.05 and 0.0 <= t <= duration + 0.05:
            rel = t
        if 0.0 <= rel < duration:
            local.append((round(rel, 3), strength))
    local.sort()
    return local


def _window_risers(risers, start, duration):
    start = float(start or 0.0)
    duration = float(duration or 0.0)
    local = []
    for item in risers or ():
        if not isinstance(item, dict):
            continue
        try:
            drop = float(item.get("drop", 0.0))
            r_start = float(item.get("start", drop))
        except (TypeError, ValueError):
            continue
        drop_rel = drop - start
        start_rel = r_start - start
        if drop_rel < -0.05 and 0.0 <= drop <= duration + 0.05:
            drop_rel = drop
            start_rel = r_start
        if not (0.15 <= drop_rel <= duration + 0.05):
            continue
        breath = None
        bs, be = item.get("breath_start"), item.get("breath_end")
        if bs is not None and be is not None:
            try:
                b0 = float(bs) - start
                b1 = float(be) - start
                if b0 < -0.05 and 0.0 <= float(bs) <= duration + 0.05:
                    b0, b1 = float(bs), float(be)
                breath = [round(b0, 3), round(b1, 3)]
            except (TypeError, ValueError):
                breath = None
        local.append({
            "start": round(start_rel, 3),
            "drop": round(drop_rel, 3),
            "breath_window": breath,
            "strength": float(item.get("strength") or 0.7),
            "breath_depth": float(item.get("breath_depth") or 0.0),
        })
    local.sort(key=lambda r: r["drop"])
    return local


def _phrase_risers(phrases):
    found = []
    for i, ph in enumerate(phrases or ()):
        if not isinstance(ph, dict):
            continue
        nxt = phrases[i + 1] if i + 1 < len(phrases) else None
        if not (ph.get("has_riser") and isinstance(nxt, dict) and nxt.get("is_drop")):
            continue
        drop = float(nxt.get("start") or 0.0)
        breath = ph.get("breath_window")
        found.append({
            "start": max(0.0, drop - 1.8),
            "drop": drop,
            "breath_window": breath if isinstance(breath, (list, tuple)) else None,
            "strength": 0.72,
            "breath_depth": 0.4 if breath else 0.0,
        })
    return found


def _too_close(stamps, when, gap):
    return any(abs(when - prev) < gap for prev in stamps)


def _sfx_family(kind):
    k = str(kind or "")
    if k in WHOOSH_KINDS:
        return "whoosh"
    if k in IMPACT_KINDS:
        return "impact"
    if k == "sword_clang":
        return "sword"
    if k == "fist_impact":
        return "fist"
    if k == "fire_whoosh":
        return "fire"
    if k == "energy_charge":
        return "energy"
    if k == GLITCH_KIND:
        return "glitch"
    return k


def _infer_semantic_sfx(item):
    """Return explicit semantic_sfx or None."""
    if not isinstance(item, dict):
        return None
    sem = str(item.get("semantic_sfx") or "").strip().lower()
    if sem in SEMANTIC_ACTION_KINDS:
        return sem
    return None


def plan_sfx_events(plan, duration, drops=None, risers=None, phrases=None,
                    sfx_mode="auto", start=0.0, sfx_variety=True):
    """Plan A2 transition cues and A3 impact/riser cues from the directed timeline."""
    mode = normalize_sfx_mode(sfx_mode)
    duration = max(0.0, float(duration or 0.0))
    empty = {
        "mode": mode,
        "duration": duration,
        "transitions": [],
        "impacts": [],
        "eq_windows": [],
    }
    if mode == "off" or duration <= 0.0:
        return empty

    gaps = _MODE_GAPS[mode]
    local_drops = _window_times(drops, start, duration)
    local_risers = _window_risers(risers, start, duration) or _phrase_risers(phrases)
    transitions = []
    impacts = []
    whoosh_times = []
    glitch_times = []
    impact_times = []
    consecutive_whoosh = 0
    last_whoosh_t = -999.0

    shots = list(plan or ())
    for i, item in enumerate(shots):
        if not isinstance(item, dict) or i == 0:
            continue
        try:
            when = _snap_frame(float(item.get("start") or 0.0))
        except (TypeError, ValueError):
            continue
        if when < 0.02 or when > duration - 0.02:
            continue
        name = str(item.get("transition") or "cut")
        sem = _infer_semantic_sfx(item) if sfx_variety else None
        if sem in SEMANTIC_IMPACT_KINDS:
            if not _too_close(impact_times, when, gaps["impact"]):
                impacts.append({
                    "t": round(when, 4),
                    "kind": sem,
                    "stem": "impacts",
                    "gain": 0.86 if mode != "bold" else 0.98,
                    "dur": 0.42 if sem == "sword_clang" else 0.36,
                })
                impact_times.append(when)
            consecutive_whoosh = 0
            continue
        if sem in SEMANTIC_TRANSITION_KINDS:
            if not _too_close(whoosh_times, when, gaps["whoosh"]):
                transitions.append({
                    "t": round(max(0.0, when - 0.05), 4),
                    "kind": sem,
                    "stem": "transitions",
                    "gain": 0.80 if mode != "bold" else 0.94,
                    "dur": 0.44 if sem == "fire_whoosh" else 0.52,
                })
                whoosh_times.append(when)
            consecutive_whoosh = 0
            continue

        mbridge = item.get("motion_bridge") if isinstance(item.get("motion_bridge"), dict) else None
        mb_sfx = str(mbridge.get("sfx_kind") or "") if mbridge else ""
        if mb_sfx in WHOOSH_KINDS:
            if sfx_variety and (consecutive_whoosh >= 2 or (consecutive_whoosh >= 2 and when - last_whoosh_t < 0.90)):
                consecutive_whoosh = 0
                if mbridge.get("impact_flash") and not _too_close(impact_times, when, gaps["impact"]):
                    impacts.append({
                        "t": round(when, 4),
                        "kind": "fist_impact",
                        "stem": "impacts",
                        "gain": 0.84 if mode != "bold" else 0.96,
                        "dur": 0.36,
                    })
                    impact_times.append(when)
                continue
            if not _too_close(whoosh_times, when, gaps["whoosh"]):
                transitions.append({
                    "t": round(max(0.0, when - 0.04), 4),
                    "kind": mb_sfx,
                    "stem": "transitions",
                    "gain": 0.78 if mode != "bold" else 0.92,
                    "dur": 0.30,
                })
                whoosh_times.append(when)
                consecutive_whoosh += 1
                last_whoosh_t = when
            if mbridge.get("impact_flash") and not _too_close(impact_times, when, gaps["impact"]):
                impacts.append({
                    "t": round(when, 4),
                    "kind": "impact_punch",
                    "stem": "impacts",
                    "gain": 0.85 if mode != "bold" else 0.98,
                    "dur": 0.44,
                })
                impact_times.append(when)
            continue
        if name in _WHOOSH_TRANSITIONS:
            if mode == "subtle" and name.startswith(("slide_", "swoosh_")):
                consecutive_whoosh = 0
                continue
            if sfx_variety and consecutive_whoosh >= 2:
                consecutive_whoosh = 0
                continue
            if _too_close(whoosh_times, when, gaps["whoosh"]):
                continue
            kind = _WHOOSH_TRANSITIONS[name]
            transitions.append({
                "t": round(max(0.0, when - 0.04), 4),
                "kind": kind,
                "stem": "transitions",
                "gain": 0.78 if mode != "bold" else 0.92,
                "dur": 0.32,
            })
            whoosh_times.append(when)
            consecutive_whoosh += 1
            last_whoosh_t = when
        elif name in _GLITCH_TRANSITIONS:
            consecutive_whoosh = 0
            if mode == "subtle" and name == "glitch":
                continue
            if _too_close(glitch_times, when, gaps["glitch"]):
                continue
            transitions.append({
                "t": round(when, 4),
                "kind": GLITCH_KIND,
                "stem": "transitions",
                "gain": 0.70 if mode != "bold" else 0.86,
                "dur": 0.120,
            })
            glitch_times.append(when)
        else:
            consecutive_whoosh = 0

        impact_hit = name in _IMPACT_TRANSITIONS
        if mode == "subtle":
            impact_hit = name in ("cam_shake_hard", "impact_frame_bw", "impact_invert", "fisheye_punch")
        if impact_hit and not _too_close(impact_times, when, gaps["impact"]):
            kind = "impact_punch" if name in ("impact_frame_bw", "impact_invert", "fisheye_punch") else "impact_sub"
            impacts.append({
                "t": round(when, 4),
                "kind": kind,
                "stem": "impacts",
                "gain": 0.88 if mode != "bold" else 1.0,
                "dur": 0.50,
            })
            impact_times.append(when)

    for drop_t, strength in local_drops:
        when = _snap_frame(drop_t)
        if when < 0.02 or when > duration - 0.02:
            continue
        if strength < (0.55 if mode == "subtle" else 0.40):
            continue
        if _too_close(impact_times, when, gaps["impact"] * 0.7):
            # Keep the drop hit; drop a weaker nearby impact if needed.
            impacts[:] = [ev for ev in impacts if abs(ev["t"] - when) >= gaps["impact"] * 0.7]
            impact_times[:] = [t for t in impact_times if abs(t - when) >= gaps["impact"] * 0.7]
        impacts.append({
            "t": round(when, 4),
            "kind": "impact_sub",
            "stem": "impacts",
            "gain": 0.96 if mode != "bold" else 1.05,
            "dur": 0.52,
        })
        impact_times.append(when)

    eq_windows = []
    for riser in local_risers:
        drop = float(riser["drop"])
        if drop < 0.4 or drop > duration:
            continue
        strength = float(riser.get("strength") or 0.0)
        breath = riser.get("breath_window")
        high_conf = strength >= 0.45 or (isinstance(breath, (list, tuple)) and len(breath) == 2)
        if mode == "subtle" and strength < 0.55:
            continue
        span = drop - float(riser.get("start") or (drop - 1.6))
        span = _clamp(span, 0.5, 2.2)
        cutoff = drop
        if isinstance(breath, (list, tuple)) and breath:
            try:
                cutoff = min(drop, float(breath[0]))
            except (TypeError, ValueError):
                cutoff = drop
        cue_start = max(0.0, cutoff - span)
        if cutoff - cue_start >= 0.5:
            impacts.append({
                "t": round(cue_start, 4),
                "kind": RISER_KIND,
                "stem": "impacts",
                "gain": 0.74 if mode != "bold" else 0.88,
                "dur": round(cutoff - cue_start, 4),
                "cutoff_at": round(cutoff, 4),
            })
        if high_conf:
            muffle = _clamp(drop - max(float(riser.get("start") or 0.0), drop - 1.8), 0.6, 1.8)
            if isinstance(breath, (list, tuple)) and breath:
                try:
                    muffle = _clamp(drop - float(breath[0]) + 0.12, 0.6, 1.8)
                except (TypeError, ValueError):
                    pass
            eq_start = max(0.0, drop - muffle)
            if drop - eq_start >= 0.55:
                eq_windows.append({
                    "start": round(eq_start, 4),
                    "end": round(drop, 4),
                    "drop": round(drop, 4),
                })

    transitions.sort(key=lambda ev: ev["t"])
    impacts.sort(key=lambda ev: ev["t"])
    eq_windows.sort(key=lambda w: w["start"])

    # Global density cap on long auto timelines + deterministic pitch variation on repeated families.
    if sfx_variety:
        if mode == "auto" and len(shots) >= 10:
            max_whooshes = max(4, int(round(len(shots) * 0.48)))
            whoosh_indices = [idx for idx, ev in enumerate(transitions) if ev.get("kind") in WHOOSH_KINDS]
            if len(whoosh_indices) > max_whooshes:
                # Keep evenly-spaced whooshes across the timeline.
                keep = {
                    whoosh_indices[int(round(j * (len(whoosh_indices) - 1) / max(1, max_whooshes - 1)))]
                    for j in range(max_whooshes)
                }
                transitions = [
                    ev for idx, ev in enumerate(transitions)
                    if ev.get("kind") not in WHOOSH_KINDS or idx in keep
                ]
        fam_counts = {}
        for ev in sorted(transitions + impacts, key=lambda e: (e["t"], e.get("stem", ""))):
            fam = _sfx_family(ev.get("kind"))
            cnt = fam_counts.get(fam, 0)
            ev["pitch_ratio"] = _PITCH_CYCLE[cnt % len(_PITCH_CYCLE)]
            fam_counts[fam] = cnt + 1

    return {
        "mode": mode,
        "duration": duration,
        "transitions": transitions,
        "impacts": impacts,
        "eq_windows": eq_windows,
    }


def _mix_cue(buf_l, buf_r, cue_l, cue_r, start_s, gain):
    start = int(round(float(start_s) * SAMPLE_RATE))
    n = min(len(cue_l), len(cue_r))
    total = len(buf_l)
    g = float(gain)
    for i in range(n):
        j = start + i
        if j < 0:
            continue
        if j >= total:
            break
        buf_l[j] += cue_l[i] * g
        buf_r[j] += cue_r[i] * g


def render_audio_stems(events, dest_dir, duration, sfx_dir=None):
    """Write exact-length 48 kHz stereo PCM stems into ``dest_dir``."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    mode = normalize_sfx_mode((events or {}).get("mode"))
    duration = max(0.0, float(duration or (events or {}).get("duration") or 0.0))
    trans_path = dest_dir / "sfx_transitions.wav"
    impact_path = dest_dir / "sfx_impacts.wav"
    if mode == "off" or duration <= 0.0:
        trans_path.unlink(missing_ok=True)
        impact_path.unlink(missing_ok=True)
        return {"transitions": None, "impacts": None, "mode": mode}

    n = _n_samples(duration)
    t_l = [0.0] * n
    t_r = [0.0] * n
    i_l = [0.0] * n
    i_r = [0.0] * n

    idx = 0
    for ev in (events or {}).get("transitions") or ():
        kind = ev.get("kind") or "whoosh_zoom"
        seed = 11 + (idx % 4)
        cue_l, cue_r = load_or_synth(
            kind, sfx_dir=sfx_dir, duration=ev.get("dur"), seed=seed,
            pitch_ratio=ev.get("pitch_ratio", 1.0),
        )
        idx += 1
        _mix_cue(t_l, t_r, cue_l, cue_r, ev.get("t") or 0.0, ev.get("gain") or 1.0)
    for ev in (events or {}).get("impacts") or ():
        kind = ev.get("kind") or "impact_sub"
        seed = 11 + (idx % 4)
        cue_l, cue_r = load_or_synth(
            kind, sfx_dir=sfx_dir, duration=ev.get("dur"), seed=seed,
            pitch_ratio=ev.get("pitch_ratio", 1.0),
        )
        idx += 1
        _mix_cue(i_l, i_r, cue_l, cue_r, ev.get("t") or 0.0, ev.get("gain") or 1.0)

    _write_wav(trans_path, t_l, t_r)
    _write_wav(impact_path, i_l, i_r)
    return {"transitions": trans_path, "impacts": impact_path, "mode": mode}


def _eq_volume_expr(windows, wet):
    """Build a frame-eval volume expression for dry (wet=False) or muffled (wet=True)."""
    if not windows:
        return "1" if not wet else "0"
    fade = 0.08
    parts = []
    for win in windows:
        start = float(win["start"])
        drop = float(win.get("drop", win.get("end", start)))
        fade_end = min(drop, start + fade)
        if wet:
            parts.append(
                f"if(lt(t,{start:.4f}),0,"
                f"if(lt(t,{fade_end:.4f}),(t-{start:.4f})/{max(0.001, fade_end - start):.4f},"
                f"if(lt(t,{drop:.4f}),1,0)))"
            )
        else:
            parts.append(
                f"if(lt(t,{start:.4f}),1,"
                f"if(lt(t,{fade_end:.4f}),({fade_end:.4f}-t)/{max(0.001, fade_end - start):.4f},"
                f"if(lt(t,{drop:.4f}),0,1)))"
            )
    expr = parts[0]
    for extra in parts[1:]:
        if wet:
            expr = f"max({expr},{extra})"
        else:
            expr = f"min({expr},{extra})"
    return expr


def build_music_eq_filter(eq_windows, duration=None):
    """Return an FFmpeg filtergraph that muffles music before drops, then snaps open.

    The graph consumes ``[0:a]`` and produces ``[aeq]``. With no windows it is a
    stereo 48 kHz passthrough.
    """
    windows = []
    for win in eq_windows or ():
        if not isinstance(win, dict):
            continue
        try:
            start = float(win.get("start"))
            drop = float(win.get("drop", win.get("end")))
        except (TypeError, ValueError):
            continue
        if drop - start >= 0.45:
            windows.append({"start": start, "end": drop, "drop": drop})
    fmt = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
    if not windows:
        return f"[0:a]{fmt}[aeq]"
    dry_expr = _eq_volume_expr(windows, wet=False)
    wet_expr = _eq_volume_expr(windows, wet=True)
    return (
        f"[0:a]{fmt},asplit=2[eqdry][eqsrc];"
        f"[eqsrc]lowpass=f=650:poles=2[eqwet];"
        f"[eqdry]volume='{dry_expr}':eval=frame[eqd];"
        f"[eqwet]volume='{wet_expr}':eval=frame[eqw];"
        f"[eqd][eqw]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aeq]"
    )


def _ffmpeg_audio(args, timeout=180):
    tool = media.ffmpeg()
    if not tool:
        raise ValueError("FFmpeg was not found. Put ffmpeg.exe in tools/ or on PATH.")
    media.ffmpeg_run(
        [str(tool), "-nostdin", "-y", "-v", "error", *args],
        check=True, timeout=timeout,
    )


def mix_master_audio(music, dest, transitions=None, impacts=None, eq_windows=None,
                     sfx_mode="auto", duration=None):
    """Mix A1 music (+ optional LPF) with A2/A3 stems through amix + alimiter."""
    music = Path(music)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    mode = normalize_sfx_mode(sfx_mode)
    trans = Path(transitions) if transitions else None
    hits = Path(impacts) if impacts else None
    use_sfx = mode != "off" and trans and trans.is_file() and hits and hits.is_file()
    duration_args = []
    if duration is not None and float(duration) > 0:
        duration_args = ["-t", f"{float(duration):.4f}"]

    if not use_sfx:
        _ffmpeg_audio([
            "-i", str(music), *duration_args,
            "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(dest),
        ])
        return dest

    a2_db, a3_db = _MODE_MIX_DB.get(mode, _MODE_MIX_DB["auto"])
    eq = build_music_eq_filter(eq_windows, duration=duration)
    graph = (
        f"{eq};"
        f"[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
        f"volume={_db_to_lin(a2_db):.5f}[a2];"
        f"[2:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
        f"volume={_db_to_lin(a3_db):.5f}[a3];"
        f"[aeq][a2][a3]amix=inputs=3:duration=first:dropout_transition=0:normalize=0,"
        f"alimiter=limit=0.92:attack=5:release=40:level=disabled[outa]"
    )
    _ffmpeg_audio([
        "-i", str(music), "-i", str(trans), "-i", str(hits),
        "-filter_complex", graph, "-map", "[outa]", *duration_args,
        "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(dest),
    ])
    return dest


def peak_amplitude(path):
    """Return the peak absolute sample value of a WAV in 0..1 float units."""
    left, right = load_wav_stereo(path)
    peak = 0.0
    for a, b in zip(left, right):
        peak = max(peak, abs(a), abs(b))
    return peak


def channel_rms(samples, start, end):
    start = max(0, int(start))
    end = min(len(samples), int(end))
    if end <= start:
        return 0.0
    acc = 0.0
    for i in range(start, end):
        acc += samples[i] * samples[i]
    return math.sqrt(acc / (end - start))
