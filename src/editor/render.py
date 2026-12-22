"""Render a directed plan to a 1080p24 MP4 and an editable XML timeline."""
from pathlib import Path

from . import limits
from .edit import FPS, Shot
from .looks import LOOKS, shot_filter, transition_spec
from .media import ffmpeg, ffmpeg_run
from src.resolve.xml import export

# Fixed codec/timescale params so shot clips and xfade clusters concat cleanly via -c copy.
_TIMESCALE = "12288"
_ENC_ARGS = (
    "-c:v", "libx264", "-preset", "fast", "-crf", "16",
    "-pix_fmt", "yuv420p", "-r", str(FPS), "-video_track_timescale", _TIMESCALE,
)


def run(args, timeout=600):
    tool = ffmpeg()
    if not tool:
        raise ValueError("FFmpeg was not found. Put ffmpeg.exe in tools/ or on PATH.")
    ffmpeg_run([str(tool), "-nostdin", "-y", "-v", "error", *args],
               check=True, timeout=timeout)


def render_shot(clips, item, dest, preroll=0, handle=0, blur_in=None, blur_out=None,
                tint_in=False, tint_out=False, look="native"):
    excerpt = item["excerpt"]
    clip = clips[excerpt["clip"] - 1]
    slot = max(1, round((item["end"] - item["start"]) * FPS))
    legal = max(1, round(float(excerpt.get("dur") or (slot / FPS)) * FPS))
    visible = min(slot, legal)
    lead = min(preroll, max(0, round(excerpt["start"] * FPS)))
    total = lead + slot + handle
    start = max(0.0, excerpt["start"] - lead / FPS)
    source_len = (lead + visible) / FPS + 0.06
    available = clip.frames / clip.fps if clip.fps else 0
    if available and start + source_len > available:
        start = max(0.0, available - source_len)
    vf = shot_filter(item["effect"], total, blur_in, blur_out, tint_in, tint_out,
                     correct=item.get("correct"), look=look)
    # Only pad with a cloned tail when the slot or outgoing transition handle needs extra frames.
    if slot > visible or handle > 0:
        pad = max(0.4, (slot - visible + handle) / FPS + 0.5)
        vf += f",tpad=stop_mode=clone:stop_duration={pad:.3f}"
    run(["-ss", f"{start:.3f}", "-t", f"{source_len:.3f}", "-i", str(clip.path), "-an",
         "-vf", vf, "-frames:v", str(total), *_ENC_ARGS, str(dest)])
    return clip, slot, lead


def handles(plan):
    """Split each overlap so the transition midpoint lands on the beat."""
    lengths = [max(1, round((item["end"] - item["start"]) * FPS)) for item in plan]
    preroll = [0] * len(plan)
    tail = [0] * len(plan)
    fade = [0] * len(plan)
    for i in range(1, len(plan)):
        preset = transition_spec(plan[i]["transition"])
        if not preset:
            continue
        want = round(preset["seconds"] * FPS)
        half = max(1, want // 2)
        source_lead = max(0, round(plan[i]["excerpt"]["start"] * FPS))
        can_center = source_lead >= half and lengths[i] > half + 1 and lengths[i - 1] > half + 1
        if can_center:
            tail[i - 1] = min(half, lengths[i - 1] - 2)
            preroll[i] = min(half, lengths[i] - 2, source_lead)
            fade[i] = preroll[i] + tail[i - 1]
        else:
            tail[i - 1] = max(0, min(want, lengths[i] - 2, lengths[i - 1]))
            fade[i] = tail[i - 1]
    return preroll, tail, fade


def overlap_offsets(lengths, preroll, tail, plan):
    """Place each overlap on the real stream, so fades do not eat the timeline."""
    spans = [preroll[i] + lengths[i] + tail[i] for i in range(len(lengths))]
    stream = spans[0]
    offsets = [None]
    for i in range(1, len(lengths)):
        overlap = preroll[i] + tail[i - 1] if transition_spec(plan[i]["transition"]) else 0
        if overlap and overlap < stream and overlap < spans[i]:
            offsets.append(stream - overlap)
            stream = stream + spans[i] - overlap
        else:
            offsets.append(None)
            stream += spans[i]
    return offsets, stream


def cluster_ranges(plan, offsets):
    """Group adjacent shots connected by an xfade; hard cuts stay standalone size-1 clusters."""
    if not plan:
        return []
    clusters = [[0]]
    for i in range(1, len(plan)):
        if transition_spec(plan[i]["transition"]) and offsets[i] is not None:
            clusters[-1].append(i)
        else:
            clusters.append([i])
    return clusters


def _concat_quote(path):
    return str(Path(path).resolve()).replace("\\", "/").replace("'", "'\\''")


def _join_cluster(cluster, parts, plan, spans, preroll, tail, folder, cluster_id):
    """Run xfade strictly inside one small transition cluster, never over the full timeline."""
    temps = []
    current = Path(parts[cluster[0]])
    built = spans[cluster[0]]
    for step_idx, shot_idx in enumerate(cluster[1:], 1):
        preset = transition_spec(plan[shot_idx]["transition"])
        overlap = preroll[shot_idx] + tail[shot_idx - 1]
        out = folder / f"_cluster{cluster_id:03d}_{step_idx:02d}.mp4"
        offset = max(0.0, (built - overlap) / FPS)
        graph = (
            f"[0:v]fps={FPS},settb=1/{FPS},format=yuv420p[a];"
            f"[1:v]fps={FPS},settb=1/{FPS},format=yuv420p[b];"
            f"[a][b]xfade=transition={preset['xfade']}:duration={overlap / FPS:.4f}:offset={offset:.4f}[out]"
        )
        run(["-i", str(current), "-i", str(parts[shot_idx]), "-filter_complex", graph,
             "-map", "[out]", *_ENC_ARGS, str(out)])
        if temps:
            temps[-1].unlink(missing_ok=True)
        temps.append(out)
        built = built + spans[shot_idx] - overlap
        current = out
    return current, temps


def join(parts, plan, lengths, preroll, tail, dest, target, look="native", already_graded=False):
    """Join hard-cut shots with -c copy concat and localize xfades to small clusters (O(N))."""
    if not parts:
        raise ValueError("No shots to join.")
    offsets, _stream = overlap_offsets(lengths, preroll, tail, plan)
    spans = [preroll[i] + lengths[i] + tail[i] for i in range(len(lengths))]
    clusters = cluster_ranges(plan, offsets)
    folder = Path(dest).parent
    segments = []
    temps = []
    try:
        for cluster_id, cluster in enumerate(clusters):
            if len(cluster) == 1:
                segments.append(Path(parts[cluster[0]]))
            else:
                merged, created = _join_cluster(cluster, parts, plan, spans, preroll, tail, folder, cluster_id)
                segments.append(merged)
                temps.extend(created)
        concat_list = folder / "_concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{_concat_quote(seg)}'" for seg in segments) + "\n",
            encoding="utf-8",
        )
        temps.append(concat_list)
        grade = "" if already_graded else (LOOKS.get(look) or "")
        if grade:
            joined = folder / "_joined.mp4"
            temps.append(joined)
            run(["-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(joined)])
            graph = f"[0:v]{grade},tpad=stop_mode=clone:stop_duration=2[out]"
            run(["-i", str(joined), "-filter_complex", graph, "-map", "[out]",
                 "-frames:v", str(target), *_ENC_ARGS, str(dest)])
        elif len(segments) == 1:
            run(["-i", str(segments[0]), "-c", "copy", "-t", f"{target / FPS:.6f}", str(dest)])
        else:
            run(["-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy",
                 "-t", f"{target / FPS:.6f}", str(dest)])
    finally:
        for path in temps:
            path.unlink(missing_ok=True)


def render(dest, clips, plan, music, duration, title, look=None, keep_shots=False):
    limits.ensure_headroom()
    parts = dest / "shots"
    parts.mkdir(exist_ok=True)
    for old in parts.glob("shot-*.mp4"):
        old.unlink()
    target = duration * FPS
    plan = [dict(item) for item in plan]
    lengths, cursor = [], 0
    for i, item in enumerate(plan):
        frames = max(1, round((item["end"] - item["start"]) * FPS))
        if i == len(plan) - 1:
            frames = target - cursor
            item["end"] = item["start"] + frames / FPS
        lengths.append(frames)
        cursor += frames
    preroll, tail, fade = handles(plan)
    look = look or next((item.get("look") for item in plan if item.get("look")), "native")
    files, xml_shots, cursor = [], [], 0
    for i, item in enumerate(plan):
        shot = parts / f"shot-{i:03d}.mp4"
        into = transition_spec(item["transition"]) if i else None
        out = transition_spec(plan[i + 1]["transition"]) if i + 1 < len(plan) and tail[i] else None
        clip, frames, lead = render_shot(
            clips, item, shot, preroll[i], tail[i],
            into["axis"] if into and fade[i] else None,
            out["axis"] if out else None,
            bool(into and into["edge"] == "warm" and fade[i]),
            bool(out and out["edge"] == "warm"),
            look=look)
        files.append(shot)
        source_in = round(item["excerpt"]["start"] * clip.fps)
        xml_shots.append(Shot(clip, cursor, cursor + frames, source_in,
                              min(clip.frames, source_in + round(frames * clip.fps / FPS)),
                              item["effect"] in ("punch_in", "punch_out"),
                              item["transition"] if i else "cut",
                              fade[i] if i else 0))
        cursor += frames
    silent = dest / "picture.mp4"
    join(files, plan, lengths, preroll, tail, silent, target, look, already_graded=True)
    final = dest / "edit.mp4"
    run(["-i", str(silent), "-i", str(music), "-c:v", "copy", "-c:a", "aac",
         "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(final)])
    silent.unlink(missing_ok=True)
    if not keep_shots and final.is_file() and final.stat().st_size > 0:
        for shot_file in files:
            shot_file.unlink(missing_ok=True)
        try:
            parts.rmdir()
        except OSError:
            pass
    timeline = dest / "AnimeEditorPlus.xml"
    export(timeline, xml_shots, music, title)
    return timeline, final, xml_shots
