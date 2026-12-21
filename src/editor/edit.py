"""Build a 24 fps sequence. Timeline boundaries are absolute, never summed beat lengths."""
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median

FPS = 24


@dataclass(frozen=True)
class Clip:
    path: Path
    width: int
    height: int
    frames: int
    fps: float
    motion: float = 0


@dataclass(frozen=True)
class Shot:
    clip: Clip
    start: int
    end: int
    source_in: int
    source_out: int
    punch: bool = False
    transition: str = "cut"
    fade: int = 0


def cut_points(beats, offset, duration):
    total = duration * FPS
    events = [(round((t - offset) * FPS), intensity, accent)
              for t, intensity, accent in beats if offset <= t < offset + duration]
    if len(events) < 2:
        raise ValueError("No steady rhythm here. Try a different section or song.")
    mid = median(energy for _, energy, _ in events)
    points = [(0, events[0][1], False)]
    last_punch = -3 * FPS
    for frame, energy, accent in events:
        if total - frame < 10:
            break
        # Ignore small level fluctuations from the analysis window straddling a hit.
        fast = energy >= .88 * mid
        minimum = 10 if fast else 24
        if frame - points[-1][0] < minimum:
            continue
        if accent < .45 and frame - points[-1][0] < (20 if fast else 42):
            continue
        punch = accent >= .72 and frame - last_punch >= 2 * FPS
        if punch:
            last_punch = frame
        points.append((frame, energy, punch))
    points.append((total, 0, False))
    return points


def assemble(clips, beats, offset, duration, punches=True):
    if not 15 <= duration <= 60 or offset < 0:
        raise ValueError("Choose a 15–60 second section within the song.")
    points = cut_points(beats, offset, duration)
    used = [0] * len(clips)
    available = [int(c.frames * FPS / c.fps + 1e-6) for c in clips]
    if sum(available) < duration * FPS:
        raise ValueError("Not enough usable footage. Add clips or shorten the edit.")
    energies = sorted({level for _, level, _ in points[:-1]})
    motion = sorted(c.motion for c in clips)
    shots = []
    previous = None
    for (start, level, punch), (end, _, _) in zip(points, points[1:]):
        rank = energies.index(level) / max(1, len(energies) - 1)
        target = motion[round(rank * (len(motion) - 1))]
        while start < end:
            remaining = [i for i in range(len(clips)) if used[i] < available[i]]

            def score(i):
                left = available[i] - used[i]
                return (left < end - start, i == previous, left < 8, clips[i].height < 1080,
                        abs(clips[i].motion - target), used[i] / available[i], -left)

            i = min(remaining, key=score)
            clip = clips[i]
            length = min(end - start, available[i] - used[i])
            source_in = round(used[i] * clip.fps / FPS)
            used[i] += length
            source_out = min(clip.frames, round(used[i] * clip.fps / FPS))
            shot = Shot(clip, start, start + length, source_in, source_out,
                        punches and punch and length >= 8)
            if shots and previous == i and length < 5 and not shot.punch:
                shots[-1] = replace(shots[-1], end=shot.end, source_out=source_out)
            else:
                shots.append(shot)
            start += length
            previous = i
            punch = False
    # Space excerpts across longer sources. Adjacent cuts in a single long clip
    # would otherwise play as one continuous shot, even on high-energy beats.
    counts = Counter(s.clip for s in shots)
    consumed = Counter()
    for s in shots:
        consumed[s.clip] += s.source_out - s.source_in
    seen = Counter()
    for index, s in enumerate(shots):
        extra = s.clip.frames - consumed[s.clip]
        shift = round(extra * (seen[s.clip] + .5) / counts[s.clip])
        seen[s.clip] += 1
        shots[index] = replace(s, source_in=s.source_in + shift, source_out=s.source_out + shift)
    return shots
