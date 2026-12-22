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

    kick_onset = onset_curve(bass_level)
    kick_peaks = peak_strengths(kick_onset, 1.45, .0006)
    kicks = spaced_peaks(kick_peaks, 8)
    kick_scale = max(.0001, sorted((kick_peaks[i] for i in kicks), reverse=True)[max(0, len(kicks) // 10)]
                     if kicks else 1)

    # Score recurring attacks, allowing slight timing variation around each lag.
    spread = [max(peaks[max(0, i - 2):i + 3]) for i in range(n)]

    def correlation(lag):
        return sum(peaks[i] * (spread[i + lag] + peaks[i + lag] * .2)
                   for i in active if i + lag < n)

    lag = max(range(32, 91), key=lambda k: correlation(k) + .45 * correlation(2 * k))
    period = float(lag)
    anchor = max(active, key=lambda i: peaks[i] + sum(
        spread[j] for j in (i - lag, i + lag, i + 2 * lag) if 0 <= j < n))

    def follow(direction):
        current = anchor
        step = period
        while True:
            expected = current + direction * step
            radius = round(step * .19)
            indices = range(max(0, round(expected) - radius), min(n, round(expected) + radius + 1))
            if not indices:
                break
            best = max(indices, key=lambda j: (peaks[j] + 0.65 * kick_peaks[j])
                       / (1 + .12 * (j - expected) ** 2))
            if peaks[best] > .05 or kick_peaks[best] > 0:
                step = min(period * 1.12, max(period * .88, .85 * step + .15 * abs(best - current)))
                current = best
            elif 0 <= round(expected) < n:
                current = expected
            else:
                break
            yield round(current)

    times = list(reversed(list(follow(-1)))) + [anchor] + list(follow(1))
    # Pull each tracked beat onto a nearby kick so cuts land on the drum, not beside it.
    snapped = []
    for i in times:
        nearby = nearest_index(kicks, i, 4)
        if nearby:
            i = max(nearby, key=lambda k: kick_peaks[k] / (1 + 0.35 * (k - i) ** 2))
        if not snapped or i > snapped[-1]:
            snapped.append(i)
    times = snapped or times
    flux_scale = max(.01, sorted(peaks[i] for i in times)[int(len(times) * .90)])
    beats = []
    kick_hits = []
    for i in times:
        neighborhood = energy[max(0, i - 35):i + 36]
        nearby = nearest_index(kicks, i, 4)
        kick = 0.0
        if nearby:
            kick_i = max(nearby, key=lambda k: kick_peaks[k])
            kick = min(1.0, kick_peaks[kick_i] / kick_scale)
            kick_hits.append((kick_i / 100, round(kick, 3)))
        flux_accent = min(1.0, peaks[i] / flux_scale)
        accent = min(1.0, 0.4 * flux_accent + 0.6 * kick) if kick else flux_accent * 0.72
        beats.append((i / 100, round(sum(neighborhood) / len(neighborhood), 5), round(accent, 3)))

    downbeats = []
    if beats:
        phase = max(range(min(4, len(beats))),
                    key=lambda p: sum(beats[i][2] for i in range(p, len(beats), 4)))
        downbeats = [beats[i][0] for i in range(phase, len(beats), 4)]

    extra_kicks = []
    beat_hops = {round(t * 100) for t, _, _ in beats}
    for i in kicks:
        if all(abs(i - hop) > 4 for hop in beat_hops) and kick_peaks[i] >= 0.55 * kick_scale:
            extra_kicks.append((i / 100, round(min(1.0, kick_peaks[i] / kick_scale), 3)))
    kick_hits.extend(extra_kicks)
    kick_hits.sort()
    bpm = round(6000 * (len(times) - 1) / max(1, times[-1] - times[0]))
    return {"beats": beats, "bpm": bpm, "kicks": kick_hits, "downbeats": downbeats}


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
