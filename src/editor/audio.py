"""Music analysis on 12 kHz mono PCM. Feature and beat times use a 10 ms grid."""
from math import log1p, sqrt
from statistics import median

RATE = 12000
HOP = RATE // 100


def features(samples):
    # Two one-pole filters separate bass hits from mids and sharp transients.
    bass = low = 0.0
    previous = [0.0] * 3
    energy, flux, bass_level = [], [], []
    for pos in range(0, len(samples) - HOP + 1, HOP):
        b = m = h = 0.0
        for sample in samples[pos:pos + HOP]:
            bass += .075 * (sample - bass)
            low += .6 * (sample - low)
            b += bass * bass
            m += (low - bass) ** 2
            h += (sample - low) ** 2
        levels = [log1p(200 * sqrt(x / HOP)) for x in (b, m, h)]
        energy.append(sqrt((b + m + h) / HOP))
        flux.append(sum(max(0, a - p) for a, p in zip(levels, previous)))
        bass_level.append(sqrt(b / HOP))
        previous = levels
    return energy, flux, bass_level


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


def analyze(samples):
    energy, flux, bass_level = features(samples)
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
    bpm = round(6000.0 / period)
    return {"beats": beats, "bpm": bpm, "kicks": kick_hits, "downbeats": downbeats, "drops": drops}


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


def segment_phrases(beats, start, duration, kicks=None, downbeats=None, drops=None):
    """Segment the selected audio window into contrasting musical phrases.

    Anchors phrase boundaries directly on detected macro drops first, then subdivides
    each inter-drop span along bar downbeats into ~3.5-6.8s pacing zones:
      - 'build'    : rising / lower-energy lead-in into a drop (2.0-4.4s)
      - 'flurry'   : post-drop or dense-kick attack favoring quick 0.8-2.0s cuts
      - 'ride'     : sustained high-energy section favoring 4-7s hero sakuga ride-outs
      - 'breather' : local energy valley favoring steady 2.0-3.8s holds
      - 'action'   : neutral fallback for very short windows (< 8s)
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

    if duration < 8.0 or len(local_beats) < 6:
        avg_e = sum(b[1] for b in local_beats) / len(local_beats) if local_beats else 0.0
        lo, hi = PHRASE_TARGETS["action"]
        return [{
            "start": 0.0, "end": round(duration, 3), "mode": "action",
            "energy": round(avg_e, 5), "slope": 0.0, "density": 0.0, "drop": 0.0,
            "is_drop": False,
            "target_min": lo, "target_max": hi,
            "strongest_hit": round(local_beats[0][0], 3) if local_beats else 0.0,
        }]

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

    for ph in phrases:
        ph.pop("e1", None)
        ph.pop("e2", None)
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

