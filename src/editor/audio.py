"""Music analysis on 12 kHz mono PCM. Feature and beat times use a 10 ms grid."""
from math import exp, log, log1p, pi, sqrt
from statistics import median

RATE = 12000
HOP = RATE // 100

_ALPHA_SUB = 1.0 - exp(-2.0 * pi * 120.0 / RATE)
_ALPHA_LMID = 1.0 - exp(-2.0 * pi * 600.0 / RATE)
_ALPHA_SMID = 1.0 - exp(-2.0 * pi * 2800.0 / RATE)


def band_features(samples):
    """Compute legacy (energy, flux, bass_level) plus 4-band cascaded one-pole RMS curves.

    Bands on 12 kHz mono audio (10 ms hop):
      - sub_bass  (< ~120 Hz):     kick & 808 body (2-pole LP)
      - low_mid   (~120-600 Hz):   vocal body / warm pad (1-pole HP -> 1-pole LP)
      - snare_mid (~600-2800 Hz):  snare snap, clap crack, brass stabs (2-pole HP -> 1-pole LP)
      - high_air  (> ~2800 Hz):    hi-hats, cymbals, riser sweeps (2-pole HP)
    """
    bass = low = 0.0
    previous = [0.0] * 3
    sub1 = sub2 = lm1 = 0.0
    sh_lp1 = sh_lp2 = sm_lp = 0.0
    ha_lp1 = ha_lp2 = 0.0
    a_sub, a_lmid, a_smid = _ALPHA_SUB, _ALPHA_LMID, _ALPHA_SMID

    energy, flux, bass_level = [], [], []
    sub_bass, low_mid, snare_mid, high_air = [], [], [], []

    for pos in range(0, len(samples) - HOP + 1, HOP):
        b = m = h = 0.0
        sb = lm = sm = ha = 0.0
        for sample in samples[pos:pos + HOP]:
            bass += .075 * (sample - bass)
            low += .6 * (sample - low)
            b += bass * bass
            md = low - bass
            m += md * md
            hd = sample - low
            h += hd * hd

            sub1 += a_sub * (sample - sub1)
            sub2 += a_sub * (sub1 - sub2)
            sb += sub2 * sub2

            lm_in = sample - sub1
            lm1 += a_lmid * (lm_in - lm1)
            lm += lm1 * lm1

            sh_lp1 += a_lmid * (sample - sh_lp1)
            sh_hp1 = sample - sh_lp1
            sh_lp2 += a_lmid * (sh_hp1 - sh_lp2)
            sh_hp2 = sh_hp1 - sh_lp2
            sm_lp += a_smid * (sh_hp2 - sm_lp)
            sm += sm_lp * sm_lp

            ha_lp1 += a_smid * (sample - ha_lp1)
            ha_hp1 = sample - ha_lp1
            ha_lp2 += a_smid * (ha_hp1 - ha_lp2)
            ha_hp2 = ha_hp1 - ha_lp2
            ha += ha_hp2 * ha_hp2

        levels = [log1p(200 * sqrt(x / HOP)) for x in (b, m, h)]
        energy.append(sqrt((b + m + h) / HOP))
        flux.append(sum(max(0, a - p) for a, p in zip(levels, previous)))
        bass_level.append(sqrt(b / HOP))
        previous = levels

        sub_bass.append(sqrt(sb / HOP))
        low_mid.append(sqrt(lm / HOP))
        snare_mid.append(sqrt(sm / HOP))
        high_air.append(sqrt(ha / HOP))

    bands = {
        "sub_bass": sub_bass,
        "low_mid": low_mid,
        "snare_mid": snare_mid,
        "high_air": high_air,
    }
    return energy, flux, bass_level, bands


def smooth_box(values, width=4):
    """Causal moving average used to suppress sub-bass 10 ms window aliasing."""
    n = len(values)
    if width <= 1 or n == 0:
        return list(values)
    out = [0.0] * n
    total = 0.0
    for i, val in enumerate(values):
        total += val
        if i >= width:
            total -= values[i - width]
            out[i] = total / width
        else:
            out[i] = total / (i + 1)
    return out


def onset_curve(values):
    onset = [0.0]
    for i in range(1, len(values)):
        onset.append(max(0.0, values[i] - values[i - 1]))
    return onset


def peak_strengths(values, floor_scale, min_value):
    n = len(values)
    peaks = [0.0] * n
    for i, value in enumerate(values):
        if value > min_value and value == max(values[max(0, i - 4):i + 5]):
            peaks[i] = max(0.0, value - floor_scale * median(values[max(0, i - 15):i + 16]))
    return peaks


def spaced_peaks(strengths, gap=8):
    kept = []
    for i, value in enumerate(strengths):
        if value <= 0:
            continue
        if kept and i - kept[-1] < gap:
            if value > strengths[kept[-1]]:
                kept[-1] = i
            continue
        kept.append(i)
    return kept


def nearest_index(indices, target, radius):
    nearby = [i for i in indices if abs(i - target) <= radius]
    return nearby


def detect_drops(energy):
    """Detect macro crescendo/drop impact hops directly from 10 ms RMS energy.

    Uses O(N) prefix-sum multi-scale energy contrast (0.4s / 1.0s / 2.0s) so both
    silence-to-drop walls and sustained crescendo lifts pinpoint the exact attack front
    without firing on steady tracks or brief single-beat pauses.
    """
    n = len(energy)
    if n < 300:
        return []
    pref = [0.0] * (n + 1)
    acc = 0.0
    for i, val in enumerate(energy):
        acc += val
        pref[i + 1] = acc

    def avg(a, b):
        a = max(0, a)
        b = min(n, b)
        return (pref[b] - pref[a]) / max(1, b - a)

    # Normalize against 90th percentile of 0.5s smoothed energy (handles continuous & sparse tracks).
    env50 = [avg(i - 25, i + 25) for i in range(0, n, 10)]
    e_ref = max(1e-4, sorted(env50)[int(len(env50) * 0.90)])

    raw = [0.0] * n
    for i in range(60, n - 60):
        pre_s, post_s = avg(i - 40, i), avg(i, i + 40)
        pre_m, post_m = avg(i - 100, i), avg(i, i + 100)
        pre_w, post_w = avg(i - 200, i), avg(i, i + 200)
        if post_m < e_ref * 0.50 or post_s <= pre_s * 1.15:
            continue
        ratio_m = (post_m + 0.01 * e_ref) / (pre_m + 0.05 * e_ref)
        ratio_w = (post_w + 0.01 * e_ref) / (pre_w + 0.04 * e_ref)
        if not ((ratio_m >= 1.45 and ratio_w >= 1.15) or (ratio_w >= 1.34 and ratio_m >= 1.22)):
            continue
        diff_s = max(0.0, post_s - pre_s)
        diff_m = max(0.0, post_m - pre_m)
        diff_w = max(0.0, post_w - pre_w)
        lift = (0.35 * diff_s + 0.40 * diff_m + 0.25 * diff_w) / e_ref
        if lift < 0.16:
            continue
        raw[i] = lift * min(2.8, sqrt(ratio_m * ratio_w))

    cands = []
    for i in range(60, n - 60):
        val = raw[i]
        if val > 0.26 and val == max(raw[max(0, i - 45):min(n, i + 46)]):
            cands.append((val, i))
    cands.sort(reverse=True)
    kept = []
    for val, i in cands:
        if all(abs(i - k[1]) >= 400 for k in kept):
            # Refine to exact local energy-step attack front within +/- 25 hops.
            best_j = max(
                range(max(20, i - 25), min(n - 20, i + 26)),
                key=lambda j: (avg(j, j + 25) - avg(j - 25, j))
                + 0.25 * max(0.0, energy[j] - energy[max(0, j - 3)]),
            )
            kept.append((val, best_j))
    kept.sort(key=lambda item: item[1])
    if not kept:
        return []
    scale = max(0.65, max(v for v, _ in kept))
    return [
        (idx, round(min(1.0, val / scale), 3))
        for val, idx in kept
        if val / scale >= 0.42
    ]


def _prefix_sum(values):
    pref = [0.0] * (len(values) + 1)
    acc = 0.0
    for i, val in enumerate(values):
        acc += val
        pref[i + 1] = acc
    return pref


def _pref_avg(pref, a, b):
    n = len(pref) - 1
    if n <= 0:
        return 0.0
    a = max(0, a)
    b = min(n, b)
    if b <= a:
        return 0.0
    return (pref[b] - pref[a]) / (b - a)


def detect_snares(bands, kicks, kick_peaks, kick_scale, beats=None, downbeats=None):
    """Detect snare/clap backbeats from snare_mid + 0.5 * high_air spectral flux."""
    snare_mid = (bands or {}).get("snare_mid") or []
    high_air = (bands or {}).get("high_air") or []
    sub_bass = (bands or {}).get("sub_bass") or []
    n = min(len(snare_mid), len(high_air))
    if n < 20:
        return []

    raw_snare = [snare_mid[i] + 0.5 * high_air[i] for i in range(n)]
    snare_env = [log1p(100.0 * v) for v in raw_snare]
    snare_flux = onset_curve(snare_env)
    snare_peaks = peak_strengths(snare_flux, 1.5, 0.08)
    cand_hops = spaced_peaks(snare_peaks, 10)
    if not cand_hops:
        return []

    sorted_raw = sorted(raw_snare)
    raw_p90 = sorted_raw[int(len(sorted_raw) * 0.90)]
    raw_floor = max(0.004, 0.08 * raw_p90)

    filtered = [
        i for i in cand_hops
        if max(raw_snare[i:min(n, i + 3)]) >= raw_floor
    ]
    if not filtered:
        return []

    strong_kicks = [
        k for k in (kicks or [])
        if 0 <= k < len(kick_peaks) and kick_peaks[k] >= 0.45 * max(1e-6, kick_scale)
    ]

    # Estimate peak scale primarily from non-kick-dominated snare transients.
    clean_vals = []
    for i in filtered:
        snare_loc = max(raw_snare[max(0, i - 1):min(n, i + 3)])
        if sub_bass:
            sub_loc = max(sub_bass[max(0, i - 1):min(len(sub_bass), i + 4)])
        else:
            sub_loc = 0.0
        if snare_loc >= 0.25 * sub_loc:
            clean_vals.append(snare_peaks[i])
    scale_src = clean_vals if clean_vals else [snare_peaks[i] for i in filtered]
    scale_src.sort(reverse=True)
    min_scale = 0.25 if clean_vals else 1.0
    snare_scale = max(min_scale, scale_src[max(0, len(scale_src) // 10)])

    # Identify backbeat hops (beats 2 and 4 relative to downbeats).
    backbeat_hops = []
    if beats and downbeats:
        down_hops = [round(float(d) * 100) for d in downbeats]
        beat_hops = [round(float(b[0]) * 100) for b in beats]
        down_indices = [
            idx for idx, bh in enumerate(beat_hops)
            if any(abs(bh - dh) <= 6 for dh in down_hops)
        ]
        if down_indices:
            phase = down_indices[0] % 4
            backbeat_hops = [
                bh for idx, bh in enumerate(beat_hops)
                if (idx - phase) % 4 in (1, 3)
            ]
    elif downbeats and len(downbeats) >= 2:
        for d1, d2 in zip(downbeats, downbeats[1:]):
            bar = float(d2) - float(d1)
            if 0.8 <= bar <= 5.0:
                backbeat_hops.append(round((float(d1) + 0.25 * bar) * 100))
                backbeat_hops.append(round((float(d1) + 0.75 * bar) * 100))

    snares = []
    for i in filtered:
        is_kick_echo = False
        for k in strong_kicks:
            if abs(i - k) <= 3:
                sub_loc = max(sub_bass[max(0, k - 1):min(len(sub_bass), k + 4)]) if sub_bass else 0.0
                snare_loc = max(raw_snare[max(0, i - 1):min(n, i + 3)])
                if snare_loc < 0.25 * sub_loc and not (
                    snare_loc >= 0.15 * sub_loc
                    and snare_peaks[i] >= 1.5
                    and snare_peaks[i] >= 0.70 * snare_scale
                ):
                    is_kick_echo = True
                    break
        if is_kick_echo:
            continue

        strength = min(1.0, snare_peaks[i] / snare_scale)
        if backbeat_hops and any(abs(i - bh) <= 6 for bh in backbeat_hops):
            strength = min(1.0, strength * 1.18)
        if strength >= 0.20:
            snares.append((round(i / 100.0, 2), round(strength, 3)))

    snares.sort()
    return snares


def detect_risers_and_breaths(energy, high_air, low_mid, drops, hop_s=0.01):
    """Detect pre-drop risers and silence/breath pockets preceding each macro drop."""
    if not energy or not drops:
        return []
    hop_s = max(1e-4, float(hop_s))
    n = len(energy)
    e_pref = _prefix_sum(energy)
    ha_list = list(high_air) if high_air is not None else [0.0] * n
    lm_list = list(low_mid) if low_mid is not None else [0.0] * n
    if len(ha_list) < n:
        ha_list.extend([0.0] * (n - len(ha_list)))
    if len(lm_list) < n:
        lm_list.extend([0.0] * (n - len(lm_list)))
    ha_pref = _prefix_sum(ha_list)
    lm_pref = _prefix_sum(lm_list)

    # Light 3-hop smoothing suppresses single-hop zero-crossings during breath detection.
    e_sm = smooth_box(energy, 3)

    min_breath_hops = max(1, int(round(0.12 / hop_s)))
    max_breath_hops = max(min_breath_hops, int(round(0.65 / hop_s)))
    max_gap_to_drop = int(round(0.18 / hop_s))
    post_hops = max(1, int(round(0.80 / hop_s)))
    win_hops = max(1, int(round(4.00 / hop_s)))
    step_hops = max(1, int(round(0.10 / hop_s)))
    avg_half = max(1, int(round(0.15 / hop_s)))

    def _find_riser(ch_pref, win_start, riser_end):
        span_total = riser_end - win_start
        min_span = max(step_hops * 4, int(round(0.45 / hop_s)))
        if span_total < min_span:
            return None
        pts_i = list(range(win_start, riser_end + 1, step_hops))
        if pts_i[-1] != riser_end:
            pts_i.append(riser_end)
        if len(pts_i) < 5:
            return None
        vals = [_pref_avg(ch_pref, idx - avg_half, idx + avg_half) for idx in pts_i]
        ch_max = max(vals)
        if ch_max <= 1e-6:
            return None

        best = None
        m = len(pts_i)
        for s_k in range(m - 4):
            xs = [pts_i[k] * hop_s for k in range(s_k, m)]
            ys = vals[s_k:]
            k_len = len(ys)
            y_head = sum(ys[:min(2, k_len)]) / min(2, k_len)
            y_tail = sum(ys[-min(2, k_len):]) / min(2, k_len)
            lift = (y_tail - y_head) / ch_max
            if lift < 0.22:
                continue
            mean_x = sum(xs) / k_len
            mean_y = sum(ys) / k_len
            num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
            den_x = sum((x - mean_x) ** 2 for x in xs)
            den_y = sum((y - mean_y) ** 2 for y in ys)
            if den_x <= 1e-12 or den_y <= 1e-12:
                continue
            r = num / sqrt(den_x * den_y)
            if r < 0.55:
                continue
            score = lift * (r * r)
            if best is None or score > best[0]:
                best = (score, pts_i[s_k] * hop_s)
        return best

    risers = []
    for item in drops:
        try:
            d_t = float(item[0])
            d_str = float(item[1]) if len(item) > 1 else 1.0
        except (TypeError, ValueError, IndexError):
            continue
        d_idx = int(round(d_t / hop_s))
        if d_idx <= 0 or d_idx >= n:
            continue

        post_drop_rms = _pref_avg(e_pref, d_idx, min(n, d_idx + post_hops))
        if post_drop_rms <= 1e-6:
            continue

        # Detect pre-drop silence/breath pocket ending within 0.18s of d_t.
        thresh = 0.38 * post_drop_rms
        breath_start = None
        breath_end = None
        breath_depth = 0.0
        b_start_idx = None

        scan_lo = max(0, d_idx - max_breath_hops - max_gap_to_drop - 10)
        idx = d_idx - 1
        while idx >= scan_lo and d_idx - (idx + 1) <= max_gap_to_drop:
            if e_sm[idx] < thresh:
                run_end = idx + 1
                while idx >= 0 and e_sm[idx] < thresh:
                    idx -= 1
                run_start = idx + 1
                # Use raw energy edges inside the smoothed dip for crisp timing.
                while run_end < d_idx and energy[run_end] < thresh:
                    run_end += 1
                while run_start > 0 and energy[run_start - 1] < thresh:
                    run_start -= 1
                run_len = run_end - run_start
                if (
                    min_breath_hops <= run_len <= max_breath_hops
                    and 0 <= d_idx - run_end <= max_gap_to_drop
                ):
                    b_rms = _pref_avg(e_pref, run_start, run_end)
                    breath_start = round(run_start * hop_s, 3)
                    breath_end = round(run_end * hop_s, 3)
                    breath_depth = round(max(0.0, min(1.0, 1.0 - b_rms / post_drop_rms)), 3)
                    b_start_idx = run_start
                    break
                if run_len > max_breath_hops:
                    break
            else:
                idx -= 1

        # Detect rising slope into the drop (stopping before any breath silence).
        win_start = max(0, d_idx - win_hops)
        riser_end = b_start_idx if b_start_idx is not None else d_idx
        best_riser = None
        for ch_pref in (ha_pref, lm_pref, e_pref):
            cand = _find_riser(ch_pref, win_start, riser_end)
            if cand is not None and (best_riser is None or cand[0] > best_riser[0]):
                best_riser = cand

        has_slope = best_riser is not None and best_riser[0] >= 0.14
        if has_slope or breath_start is not None:
            if has_slope:
                r_start = round(best_riser[1], 3)
                slope_norm = min(1.0, best_riser[0] / 0.65)
                strength = min(1.0, 0.55 * slope_norm + 0.30 * min(1.0, d_str) + 0.15 * breath_depth)
            else:
                r_start = breath_start
                strength = min(1.0, 0.60 * breath_depth + 0.25 * min(1.0, d_str))
            risers.append({
                "start": r_start,
                "drop": round(d_t, 2),
                "breath_start": breath_start,
                "breath_end": breath_end,
                "breath_depth": breath_depth,
                "strength": round(max(0.0, strength), 3),
            })

    risers.sort(key=lambda r: r["drop"])
    return risers


def build_sub_beats(beats, kicks=None, snares=None):
    """Build sorted, deduplicated rhythmic grid combining beats, snares, kicks, and 8ths."""
    events = []
    beat_list = sorted(beats or [], key=lambda b: float(b[0]))
    kick_list = [(float(t), float(s)) for t, s in (kicks or [])]
    snare_list = [(float(t), float(s)) for t, s in (snares or [])]

    strong_snaps = [(t, s) for t, s in snare_list if s >= 0.45]
    strong_snaps.extend((t, s) for t, s in kick_list if s >= 0.45)

    for b in beat_list:
        bt = float(b[0])
        acc = float(b[2]) if len(b) > 2 else 0.6
        events.append({"t": round(bt, 2), "kind": "beat", "strength": round(max(0.0, min(1.0, acc)), 3)})

    for st, ss in snare_list:
        events.append({"t": round(st, 2), "kind": "snare", "strength": round(max(0.0, min(1.0, ss)), 3)})

    for kt, ks in kick_list:
        events.append({"t": round(kt, 2), "kind": "kick", "strength": round(max(0.0, min(1.0, ks)), 3)})

    for left, right in zip(beat_list, beat_list[1:]):
        t0, t1 = float(left[0]), float(right[0])
        gap = t1 - t0
        if not (0.20 <= gap <= 1.50):
            continue
        mid = 0.5 * (t0 + t1)
        nearby = [(t, s) for t, s in strong_snaps if abs(t - mid) <= 0.025]
        if nearby:
            snap_t, _ = max(nearby, key=lambda x: x[1])
            mid = snap_t
        a0 = float(left[2]) if len(left) > 2 else 0.5
        a1 = float(right[2]) if len(right) > 2 else 0.5
        est = max(0.15, min(0.60, 0.45 * 0.5 * (a0 + a1)))
        events.append({"t": round(mid, 2), "kind": "eighth", "strength": round(est, 3)})

    prio = {"beat": 3, "snare": 2, "kick": 1, "eighth": 0}
    events.sort(key=lambda e: (e["t"], -prio[e["kind"]], -e["strength"]))

    deduped = []
    for ev in events:
        if not deduped or ev["t"] - deduped[-1]["t"] > 0.030:
            deduped.append(ev)
        else:
            prev = deduped[-1]
            if (prio[ev["kind"]], ev["strength"]) > (prio[prev["kind"]], prev["strength"]):
                deduped[-1] = ev
    return deduped


def pulse_envelope(analyzed, start, duration, fps=24):
    """Build per-frame [0.0, 1.0] bass_pulse, snare_pulse, and energy_curve envelopes."""
    fps = max(1, int(fps))
    duration = max(0.0, float(duration or 0.0))
    start = float(start or 0.0)
    n_frames = max(1, int(round(duration * fps)))
    end = start + n_frames / fps

    data = analyzed or {}
    beats = data.get("beats") or []
    kicks = data.get("kicks") or []
    snares = data.get("snares") or []
    drops = data.get("drops") or []

    bass_decay = exp(-log(2.0) / (0.14 * fps))
    snare_decay = exp(-log(2.0) / (0.09 * fps))

    # Track impulses starting slightly before the window so tails decay smoothly across frame 0.
    pre_s = 1.0
    pre_frames = int(round(pre_s * fps))
    total_len = pre_frames + n_frames
    bass_imp = [0.0] * total_len
    snare_imp = [0.0] * total_len

    def _add_imp(buf, t, amp):
        idx = int(round((float(t) - start) * fps)) + pre_frames
        if 0 <= idx < total_len:
            val = max(0.0, min(1.0, float(amp)))
            if val > buf[idx]:
                buf[idx] = val

    for b in beats:
        bt = float(b[0])
        if start - pre_s <= bt <= end:
            acc = float(b[2]) if len(b) > 2 else 0.7
            _add_imp(bass_imp, bt, 0.75 * acc)

    for kt, ks in kicks:
        kt = float(kt)
        if start - pre_s <= kt <= end:
            _add_imp(bass_imp, kt, float(ks))

    for dt, ds in drops:
        dt = float(dt)
        if start - pre_s <= dt <= end:
            _add_imp(bass_imp, dt, max(0.90, float(ds)))

    for st, ss in snares:
        st = float(st)
        if start - pre_s <= st <= end:
            _add_imp(snare_imp, st, float(ss))

    bass_pulse = []
    snare_pulse = []
    bc = sc = 0.0
    for i in range(total_len):
        bc = max(bc * bass_decay, bass_imp[i])
        sc = max(sc * snare_decay, snare_imp[i])
        if i >= pre_frames:
            bass_pulse.append(round(max(0.0, min(1.0, bc)), 4))
            snare_pulse.append(round(max(0.0, min(1.0, sc)), 4))

    # Build normalized energy curve via linear interpolation over beat energies.
    e_pts = sorted((float(b[0]), max(0.0, float(b[1]))) for b in beats if len(b) >= 2)
    e_max = max((e for _, e in e_pts), default=0.0)
    energy_curve = []
    if e_pts and e_max > 1e-9:
        p_idx = 0
        m = len(e_pts)
        for f in range(n_frames):
            t = start + f / fps
            while p_idx + 1 < m and e_pts[p_idx + 1][0] < t:
                p_idx += 1
            if t <= e_pts[0][0]:
                raw_e = e_pts[0][1]
            elif t >= e_pts[-1][0]:
                raw_e = e_pts[-1][1]
            else:
                t0, e0 = e_pts[p_idx]
                t1, e1 = e_pts[p_idx + 1]
                frac = (t - t0) / max(1e-9, t1 - t0)
                raw_e = e0 + frac * (e1 - e0)
            energy_curve.append(round(max(0.0, min(1.0, raw_e / e_max)), 4))
    else:
        energy_curve = [0.0] * n_frames

    return {
        "fps": fps,
        "frames": n_frames,
        "bass_pulse": bass_pulse,
        "snare_pulse": snare_pulse,
        "energy_curve": energy_curve,
    }


def analyze(samples):
    energy, flux, bass_level, bands = band_features(samples)
    n = len(flux)
    if n < 1500:
        raise ValueError("Choose a song at least 15 seconds long.")
    # Remove the local noise floor and suppress multiple attacks from one hit.
    peaks = peak_strengths(flux, 1.6, .05)
    active = [i for i, p in enumerate(peaks) if p > .05]
    if len(active) < 6:
        raise ValueError("Not enough distinct beats detected. Try a track with clearer percussion.")

    # Smooth bass_level across 40 ms (4 hops) so sustained 25-50 Hz sub-bass notes in
    # bass-boosted tracks don't alias into false ripple kicks every 20 ms.
    bass_smooth = smooth_box(bass_level, 4)
    kick_onset = onset_curve(bass_smooth)
    kick_peaks = peak_strengths(kick_onset, 1.45, .0006)
    kicks = spaced_peaks(kick_peaks, 10)
    kick_scale = max(.0001, sorted((kick_peaks[i] for i in kicks), reverse=True)[max(0, len(kicks) // 10)]
                     if kicks else 1.0)
    flux_p90 = max(.05, sorted(peaks[i] for i in active)[int(len(active) * .90)])

    raw_drops = detect_drops(energy)
    drop_boost = [0.0] * n
    for d_idx, d_str in raw_drops:
        for off in range(-2, 3):
            pos = d_idx + off
            if 0 <= pos < n:
                drop_boost[pos] = max(drop_boost[pos], d_str * (1.0 - 0.25 * abs(off)))

    # Rhythmic onset curve (flux + smoothed bass kicks) for clean tempo/octave estimation.
    rhythm = [0.0] * n
    for i in range(n):
        f_val = min(2.0, peaks[i] / flux_p90) if peaks[i] > 0 else 0.0
        k_val = min(2.0, kick_peaks[i] / kick_scale) if kick_peaks[i] > 0 else 0.0
        rhythm[i] = f_val + 0.55 * k_val

    active_o = [i for i, val in enumerate(rhythm) if val > 0.12]
    spread = [max(rhythm[max(0, i - 2):min(n, i + 3)]) for i in range(n)]

    def correlation(lag):
        if lag >= n:
            return 0.0
        return sum(rhythm[i] * (spread[i + lag] + rhythm[i + lag] * .2)
                   for i in active_o if i + lag < n)

    lag = max(range(32, 91), key=lambda k: correlation(k) + .45 * correlation(2 * k))
    # Sub-hop tempo refinement via 8-beat / 4-beat harmonics + parabolic peak interpolation.
    period = float(lag)
    for mult in (8, 4):
        center = mult * lag
        if center + mult < n - 50:
            lo_k = max(1, center - mult)
            hi_k = min(n - 1, center + mult)
            scores = {k: correlation(k) for k in range(lo_k, hi_k + 1)}
            best_k = max(scores, key=scores.get)
            if best_k - 1 in scores and best_k + 1 in scores:
                y1, y2, y3 = scores[best_k - 1], scores[best_k], scores[best_k + 1]
                denom = y1 - 2.0 * y2 + y3
                delta = 0.5 * (y1 - y3) / denom if abs(denom) > 1e-9 else 0.0
                sub_k = best_k + max(-0.5, min(0.5, delta))
            else:
                sub_k = float(best_k)
            period = sub_k / mult
            break

    # Global dynamic-programming beat tracker (Ellis style): bridges quiet breakdowns and
    # pre-drop silences cleanly without drifting off-phase when the chorus explodes.
    onset = [rhythm[i] + 2.2 * drop_boost[i] for i in range(n)]
    obs = [0.0] * n
    for i in range(n):
        left = onset[i - 1] if i > 0 else 0.0
        right = onset[i + 1] if i + 1 < n else 0.0
        obs[i] = onset[i] + 0.30 * (left if left > right else right)

    d_lo = max(20, int(round(period * 0.80)))
    d_hi = min(n - 1, int(round(period * 1.20)))
    alpha = 85.0
    lags = list(range(d_lo, d_hi + 1))
    pens = [alpha * ((d - period) / period) ** 2 for d in lags]

    dp = [0.0] * n
    back = [-1] * n
    for i in range(n):
        if i < d_lo:
            dp[i] = obs[i]
            continue
        best_val = -1e18
        best_prev = -1
        for d, pen in zip(lags, pens):
            prev = i - d
            if prev < 0:
                break
            cand = dp[prev] - pen
            if cand > best_val:
                best_val = cand
                best_prev = prev
        dp[i] = obs[i] + best_val
        back[i] = best_prev

    end_start = max(0, n - d_hi)
    cur = max(range(end_start, n), key=lambda i: dp[i])
    times = []
    while cur >= 0:
        times.append(cur)
        cur = back[cur]
    times.reverse()

    # Gently snap each tracked beat (+/- 30 ms) onto a nearby kick so cuts land on the drum.
    snapped = []
    for i in times:
        nearby = nearest_index(kicks, i, 3)
        if nearby:
            i = max(nearby, key=lambda k: kick_peaks[k] / (1 + 0.45 * (k - i) ** 2))
        if not snapped or i > snapped[-1]:
            snapped.append(i)
    times = snapped or times

    # Snap detected macro drops onto the exact nearest tracked beat (within 180 ms).
    drop_by_beat = {}
    drops = []
    for d_idx, d_str in raw_drops:
        near_b = min(times, key=lambda b: abs(b - d_idx))
        snap_idx = near_b if abs(near_b - d_idx) <= 18 else d_idx
        drop_by_beat[snap_idx] = max(drop_by_beat.get(snap_idx, 0.0), d_str)
        drops.append((round(snap_idx / 100.0, 2), d_str))

    # Measure flux in a +/- 30 ms beat window so kick-snapping doesn't miss concurrent transients.
    beat_flux = [max(peaks[max(0, i - 3):min(n, i + 4)]) for i in times]
    flux_scale = max(.01, sorted(beat_flux)[int(len(beat_flux) * .90)])
    beat_energies = [
        sum(energy[max(0, i - 35):min(n, i + 36)]) / len(energy[max(0, i - 35):min(n, i + 36)])
        for i in times
    ]
    e_hi = max(1e-4, sorted(beat_energies)[int(len(beat_energies) * .90)])

    beats = []
    kick_hits = []
    for idx_b, i in enumerate(times):
        e_val = beat_energies[idx_b]
        nearby = nearest_index(kicks, i, 4)
        kick = 0.0
        if nearby:
            kick_i = max(nearby, key=lambda k: kick_peaks[k])
            kick = min(1.0, kick_peaks[kick_i] / kick_scale)
            kick_hits.append((kick_i / 100, round(kick, 3)))
        flux_accent = min(1.0, beat_flux[idx_b] / flux_scale)
        accent = min(1.0, 0.45 * flux_accent + 0.55 * kick) if kick else flux_accent * 0.72
        # Lift genuine transient beats inside brickwalled/sustained-loud choruses so they
        # aren't drowned out by quieter pre-chorus hits.
        if (kick >= 0.35 or flux_accent >= 0.35) and e_val >= 0.78 * e_hi:
            accent = min(1.0, accent + 0.14 * min(1.0, e_val / e_hi))
        d_str = drop_by_beat.get(i, 0.0)
        if d_str > 0:
            accent = max(accent, min(1.0, 0.80 + 0.20 * d_str))
        beats.append((i / 100, round(e_val, 5), round(accent, 3)))

    downbeats = []
    if beats:
        def _phase_score(p):
            score = sum(beats[k][2] for k in range(p, len(beats), 4))
            for k in range(p, len(beats), 4):
                bt = beats[k][0]
                for dt, ds in drops:
                    if abs(bt - dt) <= 0.15:
                        score += 4.0 * ds
            return score

        phase = max(range(min(4, len(beats))), key=_phase_score)
        downbeats = [beats[i][0] for i in range(phase, len(beats), 4)]

    extra_kicks = []
    beat_hops = {round(t * 100) for t, _, _ in beats}
    for i in kicks:
        if all(abs(i - hop) > 4 for hop in beat_hops) and kick_peaks[i] >= 0.55 * kick_scale:
            extra_kicks.append((i / 100, round(min(1.0, kick_peaks[i] / kick_scale), 3)))
    kick_hits.extend(extra_kicks)
    kick_hits.sort()
    snares = detect_snares(bands, kicks, kick_peaks, kick_scale, beats=beats, downbeats=downbeats)
    risers = detect_risers_and_breaths(energy, bands["high_air"], bands["low_mid"], drops, hop_s=0.01)
    sub_beats = build_sub_beats(beats, kicks=kick_hits, snares=snares)
    bpm = round(6000.0 / period)
    analyzed = {
        "beats": beats,
        "bpm": bpm,
        "kicks": kick_hits,
        "downbeats": downbeats,
        "drops": drops,
        "snares": snares,
        "risers": risers,
        "sub_beats": sub_beats,
    }
    analyzed["pulse_envelope"] = pulse_envelope(analyzed, 0.0, len(samples) / RATE, fps=24)
    return analyzed


def suggest(beats, length, duration):
    """Prefer sustained energy over a single loud transient, starting on a beat."""
    best = left = right = 0
    score = high = 0.0
    for start, _, _ in beats:
        if start + duration > length:
            break
        while right < len(beats) and beats[right][0] < start + duration:
            score += beats[right][1] * (1 + beats[right][2])
            right += 1
        while left < right and beats[left][0] < start:
            score -= beats[left][1] * (1 + beats[left][2])
            left += 1
        if score > high:
            best, high = start, score
    return best


PHRASE_TARGETS = {
    "build": (2.0, 4.4),
    "flurry": (0.75, 1.95),
    "ride": (3.6, 7.0),
    "breather": (2.0, 3.8),
    "action": (1.2, 3.5),
}


def _subdivide_span(a, b, bar_edges, target_phrase):
    """Divide [a, b] into clean bar-aligned phrases of ~target_phrase without tiny leftovers."""
    span = b - a
    if span <= target_phrase * 1.25:
        return [round(b, 3)]
    n_parts = max(2, int(round(span / target_phrase)))
    while n_parts > 1 and span / n_parts < 2.4:
        n_parts -= 1
    if n_parts <= 1:
        return [round(b, 3)]
    inner_bars = [t for t in bar_edges if a + 1.8 <= t <= b - 1.8]
    pts = []
    prev = a
    for k in range(1, n_parts):
        ideal = a + span * (k / n_parts)
        cands = [t for t in inner_bars if t - prev >= 2.0 and b - t >= 2.0]
        if cands:
            pick = min(cands, key=lambda t: abs(t - ideal))
            if abs(pick - ideal) <= target_phrase * 0.48:
                pts.append(round(pick, 3))
                prev = pick
                continue
        if ideal - prev >= 2.0 and b - ideal >= 2.0:
            pts.append(round(ideal, 3))
            prev = ideal
    pts.append(round(b, 3))
    return pts


def section_cuts(cuts, start, duration, min_gap=0.4, edge=0.35):
    """Return sorted section-relative cut times the user marked inside the window."""
    duration = float(duration or 0)
    start = float(start or 0)
    found = []
    for item in cuts or []:
        try:
            if isinstance(item, dict):
                raw = float(item.get("t", item.get("time", 0.0)))
            elif isinstance(item, (list, tuple)):
                raw = float(item[0])
            else:
                raw = float(item)
        except (TypeError, ValueError, IndexError):
            continue
        local = raw - start
        if local < -0.05 and 0.0 <= raw <= duration + 0.05:
            local = raw
        if edge <= local <= duration - edge:
            found.append(round(local, 3))
    found.sort()
    kept = []
    for stamp in found:
        if not kept or stamp - kept[-1] >= min_gap:
            kept.append(stamp)
    return kept


def segment_phrases(beats, start, duration, kicks=None, downbeats=None, drops=None, risers=None, snares=None,
                    cuts=None):
    """Segment the selected audio window into contrasting musical phrases.

    Anchors phrase boundaries directly on detected macro drops first, then subdivides
    each inter-drop span along bar downbeats into ~3.5-6.8s pacing zones:
      - 'build'    : rising / lower-energy lead-in into a drop (2.0-4.4s)
      - 'flurry'   : post-drop or dense-kick attack favoring quick 0.8-2.0s cuts
      - 'ride'     : sustained high-energy section favoring 4-7s hero sakuga ride-outs
      - 'breather' : local energy valley favoring steady 2.0-3.8s holds
      - 'action'   : neutral fallback for very short windows (< 8s)

    When `cuts` is given, those user-marked transition times become the phrase
    boundaries instead of the automatic drop/bar split.
    """
    duration = float(duration or 0)
    start = float(start or 0)
    if duration <= 0:
        return []
    local_beats = sorted(
        (float(t) - start, float(e), float(a))
        for t, e, a in (beats or [])
        if start - 0.05 <= float(t) <= start + duration + 0.05
    )
    local_kicks = sorted(
        (float(t) - start, float(s))
        for t, s in (kicks or [])
        if start - 0.05 <= float(t) <= start + duration + 0.05
    )
    local_downs = sorted(
        float(t) - start
        for t in (downbeats or [])
        if start - 0.05 <= float(t) <= start + duration + 0.05
    )
    local_drops = sorted(
        (float(t) - start, float(s))
        for t, s in (drops or [])
        if start + 1.5 <= float(t) <= start + duration - 1.5
    )
    local_cuts = section_cuts(cuts, start, duration)

    if (duration < 8.0 or len(local_beats) < 6) and not local_cuts:
        avg_e = sum(b[1] for b in local_beats) / len(local_beats) if local_beats else 0.0
        lo, hi = PHRASE_TARGETS["action"]
        return [{
            "start": 0.0, "end": round(duration, 3), "mode": "action",
            "energy": round(avg_e, 5), "slope": 0.0, "density": 0.0, "drop": 0.0,
            "is_drop": False,
            "has_riser": False,
            "breath_window": None,
            "target_min": lo, "target_max": hi,
            "strongest_hit": round(local_beats[0][0], 3) if local_beats else 0.0,
        }]

    drop_times = set()
    if local_cuts:
        bounds = [0.0]
        for stamp in local_cuts:
            if stamp - bounds[-1] >= 0.4:
                bounds.append(stamp)
        if duration - bounds[-1] < 0.4 and len(bounds) > 1:
            bounds[-1] = round(duration, 3)
        elif abs(bounds[-1] - duration) > 0.01:
            bounds.append(round(duration, 3))
        drop_times = {round(dt, 3) for dt, ds in local_drops if ds >= 0.45}
    else:
        # Build bar anchors from detected downbeats (or every 4th beat).
        bars = [t for t in local_downs if 0.25 <= t <= duration - 0.25]
        if len(bars) < 2:
            bars = [local_beats[i][0] for i in range(0, len(local_beats), 4)
                    if 0.25 <= local_beats[i][0] <= duration - 0.25]
        bar_edges = [0.0]
        for t in bars:
            if t - bar_edges[-1] >= 0.6:
                bar_edges.append(t)
        if duration - bar_edges[-1] < 0.8 and len(bar_edges) > 1:
            bar_edges[-1] = duration
        else:
            bar_edges.append(duration)

        bar_durs = [b - a for a, b in zip(bar_edges, bar_edges[1:]) if b - a >= 0.5]
        med_bar = median(bar_durs) if bar_durs else 2.0
        target_phrase = max(3.6, min(6.6, round(4.8 / max(0.6, med_bar)) * med_bar))
        if duration >= 15.0:
            target_phrase = min(target_phrase, max(4.2, duration / 4.2))

        # Step 1: Anchor phrase boundaries directly onto detected macro drops first!
        anchor_drops = []
        if local_drops:
            for dt, ds in sorted(local_drops, key=lambda x: -x[1]):
                if ds >= 0.45 and all(abs(dt - a) >= 2.6 for a, _ in anchor_drops):
                    anchor_drops.append((round(dt, 3), ds))
        else:
            # Fallback when `drops` wasn't passed: detect sharp beat-level macro energy jumps.
            beat_es = [b[1] for b in local_beats]
            med_be = median(beat_es) if beat_es else 0.0
            cands = []
            for idx in range(3, len(local_beats) - 2):
                bt = local_beats[idx][0]
                if not (1.8 <= bt <= duration - 1.8):
                    continue
                pre = sum(beat_es[max(0, idx - 3):idx]) / min(3, idx)
                post = sum(beat_es[idx:min(len(beat_es), idx + 3)]) / min(3, len(beat_es) - idx)
                if pre > 1e-5 and post >= pre * 1.35 and (post - pre) >= med_be * 0.22:
                    cands.append(((post - pre) * (post / pre), bt))
            cands.sort(reverse=True)
            for _, bt in cands:
                if all(abs(bt - a) >= 3.0 for a, _ in anchor_drops):
                    anchor_drops.append((round(bt, 3), 0.75))
        anchor_drops.sort(key=lambda x: x[0])
        drop_times = {t for t, _ in anchor_drops}

        # Step 2: Subdivide each inter-drop span along bar edges so no drop is ever straddled.
        anchors = [0.0] + [t for t, _ in anchor_drops] + [round(duration, 3)]
        bounds = [0.0]
        for a, b in zip(anchors, anchors[1:]):
            if b - a < 0.5:
                continue
            for pt in _subdivide_span(a, b, bar_edges, target_phrase):
                if pt > bounds[-1] + 0.4:
                    bounds.append(pt)
        if abs(bounds[-1] - duration) > 0.01:
            bounds[-1] = round(duration, 3)

    # Step 3: Compute per-phrase metrics.
    phrases = []
    for a, b in zip(bounds, bounds[1:]):
        span = max(0.5, b - a)
        p_beats = [item for item in local_beats if a - 0.02 <= item[0] < b]
        p_kicks = [item for item in local_kicks if a - 0.02 <= item[0] < b]
        energies = [item[1] for item in p_beats]
        mean_e = sum(energies) / len(energies) if energies else 0.0
        mid = a + span / 2.0
        first_e = [item[1] for item in p_beats if item[0] < mid]
        second_e = [item[1] for item in p_beats if item[0] >= mid]
        e1 = sum(first_e) / len(first_e) if first_e else mean_e
        e2 = sum(second_e) / len(second_e) if second_e else mean_e
        strong_hits = [k for k in p_kicks if k[1] >= 0.45]
        if not strong_hits:
            strong_hits = [(t, acc) for t, _, acc in p_beats if acc >= 0.65]
        density = len(strong_hits) / span
        if strong_hits:
            best_hit = max(strong_hits, key=lambda item: item[1])[0]
        elif p_beats:
            best_hit = max(p_beats, key=lambda item: item[2])[0]
        else:
            best_hit = a
        is_drop = any(abs(a - dt) <= 0.08 for dt in drop_times)
        phrases.append({
            "start": round(a, 3),
            "end": round(b, 3),
            "energy": round(mean_e, 5),
            "e1": e1,
            "e2": e2,
            "density": round(density, 2),
            "strongest_hit": round(best_hit, 3),
            "is_drop": is_drop,
        })

    med_e = median([p["energy"] for p in phrases]) or 1e-5
    med_d = median([p["density"] for p in phrases]) or 0.1

    for i, ph in enumerate(phrases):
        prev_e = phrases[i - 1]["energy"] if i > 0 else ph["energy"]
        next_ph = phrases[i + 1] if i + 1 < len(phrases) else None
        next_e = next_ph["energy"] if next_ph else ph["energy"]
        slope = (ph["e2"] - ph["e1"]) / med_e if med_e > 0 else 0.0
        drop = (ph["energy"] - prev_e) / med_e if i > 0 and med_e > 0 else 0.0
        ph["slope"] = round(slope, 3)
        ph["drop"] = round(drop, 3)

        if ph["is_drop"]:
            mode = "flurry"
        elif next_ph and next_ph["is_drop"] and (next_e >= ph["energy"] * 1.15 or slope >= 0.08):
            mode = "build"
        elif i == 0 and len(phrases) >= 2 and (slope >= 0.12 or next_e >= ph["energy"] * 1.20):
            mode = "build"
        elif drop >= 0.20:
            mode = "flurry"
        elif ph["energy"] < med_e * 0.80:
            mode = "breather"
        elif ph["density"] >= med_d * 1.15 and ph["energy"] >= med_e * 0.95:
            mode = "flurry"
        else:
            mode = "ride"
        ph["mode"] = mode

    # Anti-monotony contrast pass: ensure dynamic interplay between quick flurries and hero ride-outs.
    if len(phrases) >= 3:
        if phrases[0]["mode"] == "build":
            if phrases[1]["mode"] != "breather":
                phrases[1]["mode"] = "flurry"
            if phrases[2]["mode"] != "breather" and not phrases[2]["is_drop"]:
                phrases[2]["mode"] = "ride"

        # After any drop flurry, let the following high-energy phrase ride out when it isn't another drop.
        for i in range(1, len(phrases) - 1):
            if phrases[i]["is_drop"] and phrases[i]["mode"] == "flurry":
                nxt = phrases[i + 1]
                if not nxt["is_drop"] and nxt["mode"] == "flurry" and nxt["energy"] >= med_e * 0.90:
                    nxt["mode"] = "ride"

        # Break any run of 3 consecutive identical modes.
        for i in range(2, len(phrases)):
            if phrases[i]["mode"] == phrases[i - 1]["mode"] == phrases[i - 2]["mode"]:
                if phrases[i]["mode"] == "flurry":
                    phrases[i]["mode"] = "ride"
                elif phrases[i]["mode"] in ("ride", "breather"):
                    phrases[i]["mode"] = "flurry" if phrases[i]["mode"] == "ride" else "ride"

        modes = {p["mode"] for p in phrases}
        if "ride" not in modes:
            cands = [i for i in range(len(phrases)) if phrases[i]["mode"] != "build" and not phrases[i]["is_drop"]] or [len(phrases) - 1]
            best_i = max(cands, key=lambda idx: (phrases[idx]["end"] - phrases[idx]["start"], phrases[idx]["energy"]))
            phrases[best_i]["mode"] = "ride"
        if "flurry" not in modes:
            ride_indices = [i for i, p in enumerate(phrases) if p["mode"] == "ride"]
            cands = [i for i in range(len(phrases)) if phrases[i]["mode"] != "build" and (len(ride_indices) > 1 or i not in ride_indices)]
            if cands:
                best_i = max(cands, key=lambda idx: (phrases[idx]["density"], phrases[idx]["drop"]))
                phrases[best_i]["mode"] = "flurry"

    local_risers = []
    for r in (risers or []):
        if not isinstance(r, dict):
            continue
        try:
            d_t = float(r.get("drop", 0.0)) - start
            r_s = float(r.get("start", d_t)) - start
        except (TypeError, ValueError):
            continue
        bs = r.get("breath_start")
        be = r.get("breath_end")
        if bs is not None and be is not None:
            b_win = [round(float(bs) - start, 3), round(float(be) - start, 3)]
        else:
            b_win = None
        local_risers.append({"start": r_s, "drop": d_t, "breath_window": b_win})

    for i, ph in enumerate(phrases):
        ph.pop("e1", None)
        ph.pop("e2", None)
        ph["has_riser"] = False
        ph["breath_window"] = None
        next_ph = phrases[i + 1] if i + 1 < len(phrases) else None
        if next_ph and next_ph.get("is_drop") and local_risers:
            drop_t = float(next_ph["start"])
            matched = [r for r in local_risers if abs(r["drop"] - drop_t) <= 0.25]
            if matched:
                ph["has_riser"] = True
                ph["breath_window"] = matched[0]["breath_window"]
        lo, hi = PHRASE_TARGETS.get(ph["mode"], PHRASE_TARGETS["action"])
        ph["target_min"] = lo
        ph["target_max"] = hi
    return phrases


def phrase_at(phrases, when):
    """Return the phrase covering timeline time `when`, or None if empty."""
    if not phrases:
        return None
    t = float(when)
    for ph in phrases:
        if ph["start"] - 1e-6 <= t < ph["end"] - 1e-6:
            return ph
    return phrases[-1] if t >= phrases[-1]["start"] else phrases[0]


def detect_climax(phrases, beats, start, duration, drops=None):
    """Identify the primary climax phrase and exact impact/arrival timestamp.

    Priority 1: Strongest macro drop phrase inside [0.30 * duration, 0.90 * duration],
    gently favoring middle-to-late chorus drops over early intro accents.
    Priority 2: Any raw drop in `drops` inside [0.30 * duration, 0.90 * duration], else
    the highest-energy phrase in [0.35 * duration, 0.92 * duration] (or overall for
    short windows).
    """
    duration = max(0.0, float(duration or 0.0))
    start = float(start or 0.0)
    local_drops = []
    for item in drops or []:
        try:
            dt = float(item[0]) - start
            ds = float(item[1])
        except (TypeError, ValueError, IndexError):
            continue
        local_drops.append((dt, ds))

    if not phrases:
        lo, hi = 0.30 * duration, 0.90 * duration
        win_drops = [(dt, ds) for dt, ds in local_drops if lo <= dt <= hi]
        if win_drops:
            best_dt, best_ds = max(
                win_drops,
                key=lambda x: max(0.5, x[1]) * (0.85 + 0.30 * (x[0] / max(1.0, duration))),
            )
            return {
                "start": round(max(0.0, best_dt), 3),
                "end": round(duration, 3),
                "peak_at": round(max(0.0, best_dt), 3),
                "phrase_index": 0,
                "strength": round(min(1.0, max(0.5, best_ds)), 3),
                "source": "drop",
            }
        return {
            "start": 0.0,
            "end": round(duration, 3),
            "peak_at": round(duration * 0.65, 3),
            "phrase_index": 0,
            "strength": 0.0,
            "source": "energy_peak",
        }

    eff_dur = max(duration, max(float(ph.get("end", 0.0)) for ph in phrases), 1e-6)
    win_lo = 0.30 * eff_dur
    win_hi = 0.90 * eff_dur

    # Priority 1: Strongest macro drop phrase inside [0.30 * duration, 0.90 * duration].
    best_drop = None
    for idx, ph in enumerate(phrases):
        if not ph.get("is_drop"):
            continue
        ph_start = float(ph.get("start", 0.0))
        if not (win_lo - 1e-6 <= ph_start <= win_hi + 1e-6):
            continue
        matched = [ds for dt, ds in local_drops if abs(dt - ph_start) <= 0.25]
        drop_strength = max(matched) if matched else float(ph.get("drop") or 0.0)
        score = max(0.5, drop_strength) * (0.85 + 0.30 * (ph_start / max(1.0, eff_dur)))
        if best_drop is None or score > best_drop[0]:
            best_drop = (score, idx, ph, drop_strength)

    if best_drop is not None:
        _, idx, ph, drop_strength = best_drop
        ph_start = float(ph.get("start", 0.0))
        ph_end = float(ph.get("end", ph_start))
        return {
            "start": round(ph_start, 3),
            "end": round(ph_end, 3),
            "peak_at": round(ph_start, 3),
            "phrase_index": idx,
            "strength": round(min(1.0, max(0.5, drop_strength)), 3),
            "source": "drop",
        }

    # Priority 2a: Any drop in `drops` falling in [0.30 * duration, 0.90 * duration].
    raw_in_win = [(dt, ds) for dt, ds in local_drops if win_lo - 1e-6 <= dt <= win_hi + 1e-6]
    if raw_in_win:
        best_dt, best_ds = max(
            raw_in_win,
            key=lambda x: max(0.5, x[1]) * (0.85 + 0.30 * (x[0] / max(1.0, eff_dur))),
        )
        idx = len(phrases) - 1
        for i, ph in enumerate(phrases):
            if float(ph["start"]) - 1e-6 <= best_dt < float(ph["end"]) - 1e-6:
                idx = i
                break
        ph = phrases[idx]
        return {
            "start": round(float(ph["start"]), 3),
            "end": round(float(ph["end"]), 3),
            "peak_at": round(best_dt, 3),
            "phrase_index": idx,
            "strength": round(min(1.0, max(0.5, best_ds)), 3),
            "source": "drop",
        }

    # Priority 2b: Highest-energy phrase in [0.35 * duration, 0.92 * duration] (or overall).
    e_lo = 0.35 * eff_dur
    e_hi = 0.92 * eff_dur
    max_e = max((float(ph.get("energy") or 0.0) for ph in phrases), default=0.0)

    def _ph_energy(ph):
        val = float(ph.get("energy") or 0.0)
        if val > 0.0 or not beats:
            return val
        ps = start + float(ph.get("start", 0.0))
        pe = start + float(ph.get("end", 0.0))
        b_es = [float(b[1]) for b in beats if ps - 0.05 <= float(b[0]) <= pe + 0.05]
        return sum(b_es) / len(b_es) if b_es else 0.0

    cands = [
        idx for idx, ph in enumerate(phrases)
        if e_lo - 1e-6 <= float(ph.get("start", 0.0)) <= e_hi + 1e-6
    ]
    if not cands:
        cands = [
            idx for idx, ph in enumerate(phrases)
            if e_lo - 1e-6 <= 0.5 * (float(ph.get("start", 0.0)) + float(ph.get("end", 0.0))) <= e_hi + 1e-6
        ]
    if not cands:
        cands = list(range(len(phrases)))

    energies = {idx: _ph_energy(phrases[idx]) for idx in cands}
    max_e = max(max_e, max(energies.values(), default=0.0))
    best_idx = max(
        cands,
        key=lambda idx: (
            energies[idx],
            float(phrases[idx].get("density") or 0.0),
            float(phrases[idx].get("start", 0.0)),
        ),
    )
    ph = phrases[best_idx]
    ph_start = float(ph.get("start", 0.0))
    ph_end = float(ph.get("end", ph_start))
    peak_raw = float(ph.get("strongest_hit", ph_start))
    peak_at = max(ph_start, min(ph_end, peak_raw))
    strength = (energies[best_idx] / max_e) if max_e > 1e-9 else 0.0
    return {
        "start": round(ph_start, 3),
        "end": round(ph_end, 3),
        "peak_at": round(peak_at, 3),
        "phrase_index": best_idx,
        "strength": round(min(1.0, max(0.0, strength)), 3),
        "source": "energy_peak",
    }


def narrative_arcs(phrases, climax, duration):
    """Map musical phrases into ordered narrative arc roles around the climax."""
    if not phrases:
        return []
    if climax is None:
        climax = detect_climax(phrases, [], 0.0, duration)
    climax_idx = int(climax.get("phrase_index", len(phrases) - 1))
    climax_idx = max(0, min(len(phrases) - 1, climax_idx))

    arcs = []
    for idx, ph in enumerate(phrases):
        if idx == climax_idx:
            role = "climax"
        elif idx == 0:
            role = "opening"
        elif idx < climax_idx:
            role = "build"
        else:
            role = "afterglow"
        arcs.append({
            "start": round(float(ph.get("start", 0.0)), 3),
            "end": round(float(ph.get("end", 0.0)), 3),
            "arc_role": role,
            "mode": ph.get("mode", "action"),
            "energy": round(float(ph.get("energy") or 0.0), 5),
            "is_drop": bool(ph.get("is_drop")),
            "strongest_hit": round(float(ph.get("strongest_hit", ph.get("start", 0.0))), 3),
            "phrase_index": idx,
        })
    return arcs


def align_beat_phase_and_tempo(beats, kicks=None, snares=None, start=0.0, duration=None, tol_s=0.055):
    """Choose beat phase and tempo multiple maximizing kick/snare onset strength.

    Fixes off-beat ("and") phase locks and double-time traps on fast tracks (e.g.
    173 BPM pop-punk) using a single pure-stdlib pass over ``beats``.
    Returns ``(aligned_beats, info_dict)`` preserving ``(time_s, energy)`` tuples.
    """
    raw = []
    for item in beats or ():
        if isinstance(item, (list, tuple)) and item:
            t = float(item[0])
            rest = tuple(item[1:]) if len(item) >= 2 else (0.5, 0.0)
            if len(rest) == 1:
                rest = (float(rest[0]), 0.0)
        elif isinstance(item, dict):
            t = float(item.get("t", item.get("time", 0.0)))
            rest = (float(item.get("energy", 0.5)), float(item.get("accent", 0.0)))
        else:
            t, rest = float(item), (0.5, 0.0)
        raw.append((t, *rest))
    raw.sort(key=lambda x: x[0])
    if len(raw) < 4:
        return raw, {"mode": "base", "bpm_est": 0.0, "score": 0.0}

    lo_t = float(start or 0.0)
    hi_t = lo_t + float(duration) if duration is not None else raw[-1][0]
    win_beats = [b for b in raw if lo_t - 0.5 <= b[0] <= hi_t + 0.5]
    if len(win_beats) < 4:
        win_beats = raw

    dts = [b[0] - a[0] for a, b in zip(win_beats, win_beats[1:]) if 0.22 <= (b[0] - a[0]) <= 1.25]
    if not dts:
        return raw, {"mode": "base", "bpm_est": 0.0, "score": 0.0}
    dt = float(median(dts))

    # Build weighted onset list (kicks + snares) inside the analysis window
    onsets = []
    for seq, weight in ((kicks, 1.0), (snares, 0.9)):
        for item in seq or ():
            if isinstance(item, (list, tuple)) and item:
                ot = float(item[0])
                os_ = float(item[1]) if len(item) >= 2 else 0.6
            elif isinstance(item, dict):
                ot = float(item.get("t", item.get("time", 0.0)))
                os_ = float(item.get("strength", 0.6))
            else:
                ot, os_ = float(item), 0.6
            if lo_t - 1.0 <= ot <= hi_t + 1.0:
                onsets.append((ot, max(0.1, os_) * weight))

    if not onsets:
        return raw, {"mode": "base", "bpm_est": round(60.0 / dt, 1), "score": 0.0}

    def _score(grid_times, step_s):
        hits = []
        for gt in grid_times:
            if gt < lo_t - 0.25 or gt > hi_t + 0.25:
                continue
            best_w = 0.0
            for ot, ow in onsets:
                if abs(ot - gt) <= tol_s and ow > best_w:
                    best_w = ow
            hits.append(best_w)
        if not hits:
            return 0.0
        mean_hit = sum(hits) / len(hits)
        bpm = 60.0 / max(0.15, step_s)
        # Gentle comfort prior for AMV cut pacing (70-150 BPM)
        if 70.0 <= bpm <= 150.0:
            prior = 1.0
        elif bpm > 150.0:
            prior = max(0.72, 1.0 - (bpm - 150.0) / 140.0)
        else:
            prior = max(0.75, 1.0 - (70.0 - bpm) / 80.0)
        return mean_hit * prior

    candidates = [
        ("base", raw, dt),
        ("half_phase", [(row[0] + 0.5 * dt, *row[1:]) for row in raw], dt),
        ("half_time_even", raw[::2], 2.0 * dt),
        ("half_time_odd", raw[1::2], 2.0 * dt),
    ]
    if dt > 0.58:
        dbl = []
        for r0, r1 in zip(raw, raw[1:]):
            dbl.append(r0)
            mid_e = 0.7 * max(float(r0[1]), float(r1[1]))
            mid_rest = (mid_e, *r0[2:]) if len(r0) >= 3 else (mid_e,)
            dbl.append((0.5 * (r0[0] + r1[0]), *mid_rest))
        dbl.append(raw[-1])
        candidates.append(("double_time", dbl, 0.5 * dt))

    scored = []
    for name, grid, step_s in candidates:
        sc = _score([g[0] for g in grid], step_s)
        scored.append((sc, name, grid, step_s))
    scored.sort(key=lambda x: x[0], reverse=True)
    best_sc, best_name, best_grid, best_step = scored[0]
    base_sc = next((s for s, n, _, _ in scored if n == "base"), best_sc)
    # Switch away from base only when clearly stronger (>= +6%)
    if best_name != "base" and best_sc < base_sc * 1.06:
        best_name, best_grid, best_step, best_sc = "base", raw, dt, base_sc
    return best_grid, {
        "mode": best_name,
        "bpm_est": round(60.0 / max(0.15, best_step), 1),
        "base_score": round(base_sc, 4),
        "selected_score": round(best_sc, 4),
        "candidates": {n: round(s, 4) for s, n, _, _ in scored},
    }

