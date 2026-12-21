"""Music analysis on 12 kHz mono PCM. Feature and beat times use a 10 ms grid."""
from math import log1p, sqrt
from statistics import median

RATE = 12000
HOP = RATE // 100


def features(samples):
    # Two one-pole filters separate bass hits from mids and sharp transients.
    bass = low = 0.0
    previous = [0.0] * 3
    energy, flux = [], []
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
        previous = levels
    return energy, flux


def analyze(samples):
    energy, flux = features(samples)
    n = len(flux)
    if n < 1500:
        raise ValueError("Choose a song at least 15 seconds long.")
    # Remove the local noise floor and suppress multiple attacks from one hit.
    peaks = [0.0] * n
    for i, value in enumerate(flux):
        if value > .05 and value == max(flux[max(0, i - 4):i + 5]):
            peaks[i] = max(0, value - 1.6 * median(flux[max(0, i - 15):i + 16]))
    active = [i for i, p in enumerate(peaks) if p > .05]
    if len(active) < 6:
        raise ValueError("Not enough distinct beats detected. Try a track with clearer percussion.")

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
            best = max(indices, key=lambda j: peaks[j] / (1 + .12 * (j - expected) ** 2))
            if peaks[best] > .05:
                step = min(period * 1.12, max(period * .88, .85 * step + .15 * abs(best - current)))
                current = best
            elif 0 <= round(expected) < n:
                current = expected
            else:
                break
            yield round(current)

    times = list(reversed(list(follow(-1)))) + [anchor] + list(follow(1))
    scale = max(.01, sorted(peaks[i] for i in times)[int(len(times) * .90)])
    beats = []
    for i in times:
        neighborhood = energy[max(0, i - 35):i + 36]
        beats.append((i / 100, round(sum(neighborhood) / len(neighborhood), 5),
                      round(min(1, peaks[i] / scale), 3)))
    return {"beats": beats, "bpm": round(6000 * (len(times) - 1) / (times[-1] - times[0]))}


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
