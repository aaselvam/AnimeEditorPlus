"""Native OpenTimelineIO exporter using only the Python standard library."""
import json
from pathlib import Path

from src.editor.edit import FPS
from src.editor.looks import fusion_name
from src.resolve.xml import COMPOSITE_PRESETS, LOOK_PRESETS, _collect_v2_entries

PRO_LOOKS = dict(LOOK_PRESETS)
PRO_LOOKS["cinema_halation"] = "AEP Cinema Halation Pro"

MARKER_COLORS = {
    "drop": "RED",
    "riser": "YELLOW",
    "breath": "BLUE",
    "set_piece": "PURPLE",
    "phrase": "CYAN",
    "look": "GREEN",
    "fusion": "MAGENTA",
}


def rational(value, rate=FPS):
    return {"OTIO_SCHEMA": "RationalTime.1", "rate": float(rate), "value": float(value)}


def time_range(start, duration, rate=FPS):
    return {
        "OTIO_SCHEMA": "TimeRange.1",
        "start_time": rational(start, rate),
        "duration": rational(duration, rate),
    }


def marker(name, start, duration=1, color="CYAN", comment="", rate=FPS, metadata=None):
    return {
        "OTIO_SCHEMA": "Marker.2",
        "name": str(name),
        "metadata": dict(metadata or {}),
        "marked_range": time_range(start, max(1, duration), rate),
        "color": color,
        "comment": str(comment or ""),
    }


def linear_time_warp(scalar, name="Speed"):
    return {
        "OTIO_SCHEMA": "LinearTimeWarp.1",
        "name": name,
        "metadata": {},
        "effect_name": "LinearTimeWarp",
        "time_scalar": float(scalar),
    }


def transition_item(name, fade, fusion="", rate=FPS):
    half = max(1, int(fade) // 2)
    other = max(1, int(fade) - half)
    return {
        "OTIO_SCHEMA": "Transition.1",
        "name": name,
        "metadata": {"fusion": fusion, "aep_transition": name},
        "transition_type": "Custom_Transition",
        "in_offset": rational(half, rate),
        "out_offset": rational(other, rate),
        "parameters": {"fusion": fusion},
    }


def external_ref(path, frames, fps):
    path = Path(path)
    return {
        "OTIO_SCHEMA": "ExternalReference.1",
        "metadata": {},
        "name": path.name,
        "available_range": time_range(0, max(1, int(frames)), fps),
        "available_image_bounds": None,
        "target_url": path.resolve().as_uri(),
    }


def clip_item(name, path, frames, fps, source_in, duration, metadata=None, effects=None, markers=None):
    ref = external_ref(path, frames, fps)
    return {
        "OTIO_SCHEMA": "Clip.2",
        "metadata": dict(metadata or {}),
        "name": name,
        "source_range": time_range(source_in, duration, fps if fps else FPS),
        "effects": list(effects or []),
        "markers": list(markers or []),
        "enabled": True,
        "media_references": {"DEFAULT_MEDIA": ref},
        "active_media_reference_key": "DEFAULT_MEDIA",
    }


def gap_item(duration, name="", rate=FPS):
    return {
        "OTIO_SCHEMA": "Gap.1",
        "metadata": {},
        "name": name,
        "source_range": time_range(0, max(0, duration), rate),
        "effects": [],
        "markers": [],
        "enabled": True,
    }


def track(name, kind, children, markers=None, metadata=None):
    return {
        "OTIO_SCHEMA": "Track.1",
        "metadata": dict(metadata or {}),
        "name": name,
        "source_range": None,
        "effects": [],
        "markers": list(markers or []),
        "enabled": True,
        "children": list(children),
        "kind": kind,
    }


def _shot_media(shot):
    interp = getattr(shot, "interp", None)
    if isinstance(interp, dict) and interp.get("proxy"):
        return Path(interp["proxy"])
    return Path(shot.clip.path)


def _speed_effects(shot):
    speed = float(getattr(shot, "speed", 1.0) or 1.0)
    effects = []
    if abs(speed - 1.0) >= 0.02:
        warp = linear_time_warp(speed, getattr(shot, "speed_preset", "Speed") or "Speed")
        kfs = list(getattr(shot, "speed_keyframes", ()) or ())
        if kfs:
            warp["metadata"]["keyframes"] = [[int(a), float(b)] for a, b in kfs]
        effects.append(warp)
    elif getattr(shot, "speed_keyframes", None):
        warp = linear_time_warp(speed, getattr(shot, "speed_preset", "Ramp") or "Ramp")
        warp["metadata"]["keyframes"] = [[int(a), float(b)] for a, b in shot.speed_keyframes]
        effects.append(warp)
    return effects


def _timeline_markers(total, phrases=None, markers=None, drops=None, risers=None, look=None, framing=None):
    out = []
    look_key = str(look or "").strip().lower()
    if look_key and look_key not in ("native", "auto", "none"):
        out.append(marker(
            PRO_LOOKS.get(look_key, f"AEP {look_key}"),
            0, total, MARKER_COLORS["look"], f"look={look_key}",
            metadata={"kind": "look"},
        ))
    framing_key = str(framing or "full").strip().lower()
    if framing_key in ("cinema_235", "dynamic"):
        out.append(marker(
            "AEP Dynamic Bars Pro", 0, total, "GREEN", f"framing={framing_key}",
            metadata={"kind": "bars", "framing": framing_key},
        ))
    for idx, ph in enumerate(phrases or ()):
        if not isinstance(ph, dict) or ph.get("start") is None:
            continue
        frame = min(max(0, total - 1), max(0, round(float(ph["start"]) * FPS)))
        role = str(ph.get("role") or ph.get("label") or ph.get("kind") or f"Phrase {idx + 1}")
        kind = "breath" if ph.get("breath_window") or "breath" in role.lower() else "phrase"
        if ph.get("has_riser") or "riser" in role.lower():
            kind = "riser"
        out.append(marker(role, frame, 1, MARKER_COLORS.get(kind, "CYAN"), kind, metadata={"kind": kind}))
        breath = ph.get("breath_window")
        if isinstance(breath, (list, tuple)) and breath:
            bframe = min(max(0, total - 1), max(0, round(float(breath[0]) * FPS)))
            out.append(marker("Breath", bframe, 1, MARKER_COLORS["breath"], "breath", metadata={"kind": "breath"}))
    for entry in drops or ():
        if isinstance(entry, dict):
            t = entry.get("t", entry.get("time"))
        elif isinstance(entry, (list, tuple)) and entry:
            t = entry[0]
        else:
            t = entry
        if t is None:
            continue
        frame = min(max(0, total - 1), max(0, round(float(t) * FPS)))
        out.append(marker("Drop", frame, 1, MARKER_COLORS["drop"], "drop", metadata={"kind": "drop"}))
    for entry in risers or ():
        if isinstance(entry, dict):
            t = entry.get("t", entry.get("start", entry.get("time")))
        elif isinstance(entry, (list, tuple)) and entry:
            t = entry[0]
        else:
            t = entry
        if t is None:
            continue
        frame = min(max(0, total - 1), max(0, round(float(t) * FPS)))
        out.append(marker("Riser", frame, 1, MARKER_COLORS["riser"], "riser", metadata={"kind": "riser"}))
    for mk in markers or ():
        if not isinstance(mk, dict):
            continue
        if mk.get("frame") is not None:
            frame = int(mk["frame"])
        else:
            t_val = mk.get("t", mk.get("time"))
            if t_val is None:
                continue
            frame = round(float(t_val) * FPS)
        frame = min(max(0, total - 1), max(0, frame))
        kind = str(mk.get("kind") or "phrase")
        out.append(marker(
            str(mk.get("name") or "Marker"), frame, int(mk.get("duration") or 1),
            str(mk.get("color") or MARKER_COLORS.get(kind, "CYAN")).upper(),
            str(mk.get("comment") or ""), metadata={"kind": kind},
        ))
    return out


def track_duration_frames(track_obj, rate=FPS):
    """Visible track duration: clips/gaps add time; transitions contribute 0."""
    total = 0.0
    for child in track_obj.get("children") or ():
        schema = child.get("OTIO_SCHEMA")
        if schema == "Transition.1":
            continue
        rng = child.get("source_range") or {}
        dur = rng.get("duration") or {}
        value = float(dur.get("value") or 0.0)
        src_rate = float(dur.get("rate") or rate) or rate
        total += value * (float(rate) / src_rate)
    return int(round(total))


def export(path, shots, music, name, look=None, framing="full", phrases=None, markers=None,
           sfx_transitions=None, sfx_impacts=None, drops=None, risers=None):
    if not shots:
        raise ValueError("OTIO export needs at least one shot")
    path = Path(path)
    total = int(shots[-1].end)
    look_key = str(look or "").strip().lower()
    framing_key = str(framing or "full").strip().lower() or "full"
    look_preset = PRO_LOOKS.get(look_key, "") if look_key not in ("", "native", "auto", "none") else ""

    v1_children = []
    v1_transitions = []
    for i, shot in enumerate(shots):
        incoming = None
        if i and shot.fade >= 2 and shot.transition not in ("cut", "match", None, ""):
            incoming = transition_item(
                shot.transition, shot.fade, fusion_name(shot.transition),
            )
            v1_transitions.append(incoming)
            v1_children.append(incoming)
        media_path = _shot_media(shot)
        duration = max(1, int(shot.end) - int(shot.start))
        src_dur = max(1, int(shot.source_out) - int(shot.source_in))
        clip_fps = float(shot.clip.fps or FPS) or FPS
        source_in_tl = float(shot.source_in) * (FPS / clip_fps)
        meta = {
            "fusion": fusion_name(shot.transition if i else "cut"),
            "transition": shot.transition if i else "cut",
            "effect": getattr(shot, "effect", "none") or "none",
            "speed_preset": getattr(shot, "speed_preset", "normal") or "normal",
            "look": look_key,
            "framing": framing_key,
        }
        interp = getattr(shot, "interp", None)
        if isinstance(interp, dict):
            meta["interp"] = dict(interp)
        tx = getattr(shot, "transform", None)
        if isinstance(tx, dict):
            meta["transform"] = dict(tx)
        item = clip_item(
            media_path.name, media_path, shot.clip.frames, clip_fps,
            source_in_tl, duration, metadata=meta, effects=_speed_effects(shot),
        )
        item["source_range"] = time_range(source_in_tl, duration, FPS)
        item["media_references"]["DEFAULT_MEDIA"]["available_range"] = time_range(
            0, max(1, int(shot.clip.frames)), clip_fps,
        )
        item["metadata"]["source_frames"] = src_dur
        item["metadata"]["clip_fps"] = clip_fps
        if incoming:
            item["metadata"]["incoming_transition"] = incoming
        v1_children.append(item)

    v2_children = []
    cursor = 0
    for _i, shot, comp, kind, v2_start, v2_end, _pre, _post in _collect_v2_entries(shots, total):
        if v2_start > cursor:
            v2_children.append(gap_item(v2_start - cursor, "V2 Gap"))
        owner = shot
        media_path = _shot_media(owner)
        dur = max(1, v2_end - v2_start)
        clip_fps = float(owner.clip.fps or FPS) or FPS
        source_in_tl = float(owner.source_in) * (FPS / clip_fps)
        preset = COMPOSITE_PRESETS.get(kind, f"AEP {kind.replace('_', ' ').title()}")
        item = clip_item(
            media_path.name, media_path, owner.clip.frames, clip_fps,
            source_in_tl, dur,
            metadata={"composite": kind, "fusion": preset, "anchor_xy": comp.get("anchor_xy")},
        )
        item["source_range"] = time_range(source_in_tl, dur, FPS)
        item["media_references"]["DEFAULT_MEDIA"]["available_range"] = time_range(
            0, max(1, int(owner.clip.frames)), clip_fps,
        )
        v2_children.append(item)
        cursor = v2_end
    if cursor < total:
        v2_children.append(gap_item(total - cursor, "V2 Tail" if v2_children else "V2 Empty"))
    if not v2_children:
        v2_children.append(gap_item(total, "V2 Empty"))

    v3_meta = {
        "kind": "adjustment",
        "look": look_key,
        "look_preset": look_preset or "AEP Cinema Halation Pro",
        "motion_blur": "AEP Vector Motion Blur",
        "bars_preset": "AEP Dynamic Bars Pro",
        "framing": framing_key,
    }
    v3_clip = {
        "OTIO_SCHEMA": "Clip.2",
        "metadata": v3_meta,
        "name": "AEP V3 Adjustment",
        "source_range": time_range(0, total, FPS),
        "effects": [],
        "markers": [],
        "enabled": True,
        "media_references": {
            "DEFAULT_MEDIA": {
                "OTIO_SCHEMA": "GeneratorReference.1",
                "metadata": dict(v3_meta),
                "name": "AEP V3 Adjustment",
                "available_range": time_range(0, total, FPS),
                "available_image_bounds": None,
                "generator_kind": "AdjustmentClip",
                "parameters": {
                    "look_preset": v3_meta["look_preset"],
                    "motion_blur": v3_meta["motion_blur"],
                    "bars_preset": v3_meta["bars_preset"],
                },
            }
        },
        "active_media_reference_key": "DEFAULT_MEDIA",
    }

    def audio_track(label, media_path, fallback_gap=False):
        children = []
        if media_path and Path(media_path).is_file():
            children.append(clip_item(
                Path(media_path).name, media_path, total, FPS, 0, total,
                metadata={"role": label},
            ))
        else:
            children.append(gap_item(total, f"{label} Empty" if fallback_gap else label))
        return track(label, "Audio", children)

    tl_markers = _timeline_markers(total, phrases, markers, drops, risers, look, framing)
    timeline = {
        "OTIO_SCHEMA": "Timeline.1",
        "metadata": {
            "aep": {
                "fps": FPS,
                "duration_frames": total,
                "look": look_key,
                "framing": framing_key,
                "look_preset": look_preset,
                "v3": v3_meta,
            }
        },
        "name": name or "AnimeEditorPlus",
        "global_start_time": rational(0, FPS),
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "metadata": {},
            "name": "tracks",
            "source_range": None,
            "effects": [],
            "markers": tl_markers,
            "enabled": True,
            "children": [
                track("V1", "Video", v1_children, metadata={"role": "main", "transitions": v1_transitions}),
                track("V2", "Video", v2_children, metadata={"role": "composites"}),
                track("V3", "Video", [v3_clip], metadata={"role": "adjustment"}),
                audio_track("A1", music),
                audio_track("A2", sfx_transitions, fallback_gap=True),
                audio_track("A3", sfx_impacts, fallback_gap=True),
            ],
        },
    }
    path.write_text(json.dumps(timeline, indent=2), encoding="utf-8")
    return path
