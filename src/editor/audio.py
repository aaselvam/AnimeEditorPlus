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


PHRASE_TARGETS = {
    "build": (2.0, 4.4),
    "flurry": (0.75, 1.95),
    "ride": (3.6, 7.0),
    "breather": (2.0, 3.8),
    "action": (1.2, 3.5),
}


def segment_phrases(beats, start, duration, kicks=None, downbeats=None):
    """Segment the selected audio window into contrasting musical phrases.

    Classifies each ~3.5-7.5s phrase into a pacing mode:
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

    if duration < 8.0 or len(local_beats) < 6:
        avg_e = sum(b[1] for b in local_beats) / len(local_beats) if local_beats else 0.0
        lo, hi = PHRASE_TARGETS["action"]
        return [{
            "start": 0.0, "end": round(duration, 3), "mode": "action",
            "energy": round(avg_e, 5), "slope": 0.0, "density": 0.0, "drop": 0.0,
            "target_min": lo, "target_max": hi,
            "strongest_hit": round(local_beats[0][0], 3) if local_beats else 0.0,
        }]

    # Build bar anchors from detected downbeats (or every 4th beat).
    bars = [t for t in local_downs if 0.25 <= t <= duration - 0.25]
    if len(bars) < 2:
        bars = [local_beats[i][0] for i in range(0, len(local_beats), 4) if 0.25 <= local_beats[i][0] <= duration - 0.25]
    bar_edges = [0.0]
    for t in bars:
        if t - bar_edges[-1] >= 0.6:
            bar_edges.append(t)
    if duration - bar_edges[-1] < 0.8 and len(bar_edges) > 1:
        bar_edges[-1] = duration
    else:
        bar_edges.append(duration)

    bar_energies = []
    for a, b in zip(bar_edges, bar_edges[1:]):
        in_bar = [e for t, e, _ in local_beats if a <= t < b]
        bar_energies.append(sum(in_bar) / len(in_bar) if in_bar else 0.0)

    bar_durs = [b - a for a, b in zip(bar_edges, bar_edges[1:]) if b - a >= 0.5]
    med_bar = median(bar_durs) if bar_durs else 2.0
    target_phrase = max(3.6, min(6.8, round(4.8 / max(0.6, med_bar)) * med_bar))
    # Cap target_phrase so a 15-60s edit gets 3-10 contrasting phrases.
    if duration >= 15.0:
        target_phrase = min(target_phrase, max(4.2, duration / 4.2))

    # Group bars into phrases, snapping early onto sharp energy drops/jumps (>= 1.32x).
    bounds = [0.0]
    for idx in range(1, len(bar_edges) - 1):
        t = bar_edges[idx]
        span = t - bounds[-1]
        remain = duration - t
        if remain < 2.2:
            continue
        prev_e = bar_energies[idx - 1]
        cur_e = bar_energies[idx]
        energy_jump = (prev_e > 1e-5 and cur_e >= prev_e * 1.32) or (cur_e > 1e-5 and prev_e >= cur_e * 1.32)
        # Also detect sharp onset/kick drop right on a strong downbeat after a build.
        if (energy_jump and span >= 2.2) or span >= target_phrase - 0.35:
            # Snap boundary to a strong nearby kick (<= 0.22s) when an energy jump occurs.
            snapped = t
            if energy_jump and local_kicks:
                near = [k for k in local_kicks if abs(k[0] - t) <= 0.22 and k[1] >= 0.55]
                if near:
                    snapped = max(near, key=lambda k: k[1])[0]
            if snapped - bounds[-1] >= 2.0 and duration - snapped >= 2.0:
                bounds.append(round(snapped, 3))
    bounds.append(round(duration, 3))

    # Compute per-phrase metrics.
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
        phrases.append({
            "start": round(a, 3),
            "end": round(b, 3),
            "energy": round(mean_e, 5),
            "e1": e1,
            "e2": e2,
            "density": round(density, 2),
            "strongest_hit": round(best_hit, 3),
        })

    med_e = median([p["energy"] for p in phrases]) or 1e-5
    med_d = median([p["density"] for p in phrases]) or 0.1

    for i, ph in enumerate(phrases):
        prev_e = phrases[i - 1]["energy"] if i > 0 else ph["energy"]
        next_e = phrases[i + 1]["energy"] if i + 1 < len(phrases) else ph["energy"]
        slope = (ph["e2"] - ph["e1"]) / med_e if med_e > 0 else 0.0
        drop = (ph["energy"] - prev_e) / med_e if i > 0 and med_e > 0 else 0.0
        ph["slope"] = round(slope, 3)
        ph["drop"] = round(drop, 3)

        if i == 0 and len(phrases) >= 2 and (slope >= 0.12 or next_e >= ph["energy"] * 1.20):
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
        # After an opening build, lead into a flurry on the drop, then let a hero ride-out breathe.
        if phrases[0]["mode"] == "build":
            if phrases[1]["mode"] != "breather":
                phrases[1]["mode"] = "flurry"
            if phrases[2]["mode"] != "breather":
                phrases[2]["mode"] = "ride"

        # Break any run of 3 consecutive identical modes.
        for i in range(2, len(phrases)):
            if phrases[i]["mode"] == phrases[i - 1]["mode"] == phrases[i - 2]["mode"]:
                if phrases[i]["mode"] == "flurry":
                    phrases[i]["mode"] = "ride"
                elif phrases[i]["mode"] == "ride":
                    phrases[i]["mode"] = "flurry"

        modes = {p["mode"] for p in phrases}
        if "ride" not in modes:
            # Promote the longest / most sustained non-build phrase to a hero ride-out.
            cands = [i for i in range(len(phrases)) if phrases[i]["mode"] != "build"] or [len(phrases) - 1]
            best_i = max(cands, key=lambda idx: (phrases[idx]["end"] - phrases[idx]["start"], phrases[idx]["energy"]))
            phrases[best_i]["mode"] = "ride"
        if "flurry" not in modes:
            # Promote the highest-onset-density non-build phrase (distinct from the primary ride) to flurry.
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

