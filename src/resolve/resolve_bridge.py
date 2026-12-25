"""Write the Resolve Free 18.6 assemble manifest next to the exported timeline."""
import json
from pathlib import Path

from src.editor.edit import FPS
from src.editor.looks import fusion_name
from src.resolve.xml import COMPOSITE_PRESETS, LOOK_PRESETS

PRO_LOOKS = dict(LOOK_PRESETS)
PRO_LOOKS["cinema_halation"] = "AEP Cinema Halation Pro"

MARKER_COLORS = {
    "drop": "Red",
    "riser": "Yellow",
    "breath": "Blue",
    "set_piece": "Purple",
    "phrase": "Cyan",
    "look": "Green",
    "fusion": "Pink",
}


def _as_path(value):
    if not value:
        return None
    path = Path(value)
    return str(path.resolve()) if path.exists() else str(path)


def _marker(kind, name, frame, comment="", duration=1):
    return {
        "kind": kind,
        "name": name,
        "frame": int(frame),
        "duration": int(duration),
        "color": MARKER_COLORS.get(kind, "Cyan"),
        "comment": comment,
    }


def _time_frame(value, total):
    try:
        frame = round(float(value) * FPS)
    except (TypeError, ValueError):
        return None
    return min(max(0, total - 1), max(0, frame))


def collect_markers(total, phrases=None, markers=None, drops=None, risers=None, look=None, framing=None):
    out = []
    look_key = str(look or "").strip().lower()
    if look_key and look_key not in ("native", "auto", "none"):
        out.append(_marker("look", PRO_LOOKS.get(look_key, f"AEP {look_key}"), 0, f"look={look_key}", total))
    framing_key = str(framing or "full").strip().lower()
    if framing_key in ("cinema_235", "dynamic"):
        out.append(_marker("bars", "AEP Dynamic Bars Pro", 0, f"framing={framing_key}", total))
    for idx, ph in enumerate(phrases or ()):
        if not isinstance(ph, dict) or ph.get("start") is None:
            continue
        frame = _time_frame(ph["start"], total)
        if frame is None:
            continue
        role = str(ph.get("role") or ph.get("label") or ph.get("kind") or f"Phrase {idx + 1}")
        kind = "phrase"
        if ph.get("has_riser") or "riser" in role.lower():
            kind = "riser"
        if ph.get("breath_window") or "breath" in role.lower():
            kind = "breath"
        out.append(_marker(kind, role, frame, kind))
        breath = ph.get("breath_window")
        if isinstance(breath, (list, tuple)) and breath:
            bframe = _time_frame(breath[0], total)
            if bframe is not None:
                out.append(_marker("breath", "Breath", bframe, "breath"))
        if ph.get("set_piece") or ph.get("setpiece"):
            out.append(_marker("set_piece", str(ph.get("set_piece") or ph.get("setpiece")), frame, "set-piece"))
    for entry in drops or ():
        t = entry.get("t", entry.get("time")) if isinstance(entry, dict) else (
            entry[0] if isinstance(entry, (list, tuple)) and entry else entry
        )
        frame = _time_frame(t, total) if t is not None and not isinstance(t, (dict,)) else None
        if isinstance(entry, dict) and entry.get("frame") is not None:
            frame = min(max(0, total - 1), max(0, int(entry["frame"])))
        if frame is None and t is not None:
            frame = _time_frame(t, total)
        if frame is not None:
            out.append(_marker("drop", "Drop", frame, "drop"))
    for entry in risers or ():
        t = entry.get("t", entry.get("start", entry.get("time"))) if isinstance(entry, dict) else (
            entry[0] if isinstance(entry, (list, tuple)) and entry else entry
        )
        frame = _time_frame(t, total) if t is not None else None
        if frame is not None:
            out.append(_marker("riser", "Riser", frame, "riser"))
    for mk in markers or ():
        if not isinstance(mk, dict):
            continue
        if mk.get("frame") is not None:
            frame = min(max(0, total - 1), max(0, int(mk["frame"])))
        else:
            frame = _time_frame(mk.get("t", mk.get("time")), total)
        if frame is None:
            continue
        kind = str(mk.get("kind") or "phrase")
        out.append(_marker(kind, str(mk.get("name") or "Marker"), frame, str(mk.get("comment") or ""),
                           int(mk.get("duration") or 1)))
    return out


def _fusion_setting_path(label):
    if not label or label == "Hard Cut":
        return None
    base = Path(__file__).resolve().parents[2] / "resolve_presets"
    for sub in ("Effects", "Transitions", "Titles"):
        cand = base / sub / f"{label}.setting"
        if cand.is_file():
            return str(cand.resolve())
    return None


def write_resolve_manifest(dest, shots, music, name, look=None, framing="full", phrases=None,
                           markers=None, drops=None, risers=None, sfx_transitions=None,
                           sfx_impacts=None, xml_path=None, otio_path=None,
                           fcpxml_path=None, baked_shots=None, lut_path=None, titles=None):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    xml_path = Path(xml_path) if xml_path else dest / "AnimeEditorPlus.xml"
    otio_path = Path(otio_path) if otio_path else dest / "AnimeEditorPlus.otio"
    total = int(shots[-1].end) if shots else 0
    look_key = str(look or "").strip().lower()
    framing_key = str(framing or "full").strip().lower() or "full"
    look_preset = PRO_LOOKS.get(look_key, "") if look_key not in ("", "native", "auto", "none") else ""

    media = []
    seen = set()
    interp_proxies = []
    cuts = []
    for i, shot in enumerate(shots or ()):
        path = Path(shot.clip.path)
        key = str(path)
        if key not in seen:
            seen.add(key)
            media.append({
                "path": _as_path(path),
                "name": path.name,
                "frames": int(shot.clip.frames),
                "fps": float(shot.clip.fps),
                "width": int(shot.clip.width),
                "height": int(shot.clip.height),
            })
        interp = getattr(shot, "interp", None)
        if isinstance(interp, dict) and interp.get("proxy"):
            proxy = Path(interp["proxy"])
            interp_proxies.append({
                "path": _as_path(proxy),
                "factor": interp.get("factor"),
                "fps": interp.get("fps"),
                "model": interp.get("model"),
            })
        fusion = fusion_name(shot.transition if i else "cut")
        cut = {
            "index": i,
            "start": int(shot.start),
            "end": int(shot.end),
            "transition": shot.transition if i else "cut",
            "fade": int(getattr(shot, "fade", 0) or 0),
            "fusion": fusion,
            "effect": getattr(shot, "effect", "none") or "none",
            "speed_preset": getattr(shot, "speed_preset", "normal") or "normal",
        }
        comp = getattr(shot, "composite", None)
        if isinstance(comp, dict) and comp.get("kind"):
            kind = str(comp["kind"])
            cut["composite"] = kind
            cut["composite_preset"] = COMPOSITE_PRESETS.get(kind, f"AEP {kind.replace('_', ' ').title()}")
        cuts.append(cut)

    manifest_markers = collect_markers(total, phrases, markers, drops, risers, look, framing)
    for cut in cuts:
        if cut["index"] and cut["fusion"] not in ("Hard Cut",):
            manifest_markers.append(_marker("fusion", cut["fusion"], cut["start"], cut["transition"]))
        if cut.get("composite_preset"):
            manifest_markers.append(_marker("set_piece", cut["composite_preset"], cut["start"], cut["composite"]))

    baked_out = []
    for bs in (baked_shots or ()):
        if not isinstance(bs, dict):
            continue
        f_lbl = fusion_name(bs.get("transition") or "cut") if bs.get("index", 0) else "Hard Cut"
        f_path = _fusion_setting_path(f_lbl)
        if not f_path and bs.get("effect") and bs.get("effect") != "none":
            eff_map = {
                "punch_in": "AEP Zoom Settle",
                "zoom_settle": "AEP Zoom Settle",
                "impact_shake": "AEP Impact Shake",
                "exposure_pop": "AEP Exposure Pop",
            }
            f_path = _fusion_setting_path(eff_map.get(str(bs.get("effect")), ""))
        baked_out.append({
            "index": int(bs.get("index", 0)),
            "path": _as_path(bs.get("path")),
            "codec": str(bs.get("codec") or "h264_rec709_mp4"),
            "frames": int(bs.get("frames", 0)),
            "graded": bool(bs.get("graded", False)),
            "text_burned": bool(bs.get("text_burned", False)),
            "transition": str(bs.get("transition") or "cut"),
            "effect": str(bs.get("effect") or "none"),
            "fusion": f_lbl,
            "fusion_comp_path": f_path,
        })

    lut_obj = {
        "name": look_key,
        "path": _as_path(lut_path) if lut_path else None,
        "resolve_name": f"AnimeEditorPlus/{look_key}.cube" if lut_path else None,
    }

    payload = {
        "schema": 2,
        "name": name or "AnimeEditorPlus",
        "fps": FPS,
        "duration_frames": total,
        "color_space": {
            "standard": "Rec.709",
            "gamma": "2.4",
            "fcpxml_tag": "1-1-1 (Rec. 709)",
        },
        "timeline": {
            "primary": "fcpxml" if fcpxml_path else "xml",
            "fcpxml": _as_path(fcpxml_path) if fcpxml_path else None,
            "xml": _as_path(xml_path),
            "otio": _as_path(otio_path),
        },
        "fcpxml": _as_path(fcpxml_path) if fcpxml_path else None,
        "xml": _as_path(xml_path),
        "otio": _as_path(otio_path),
        "music": _as_path(music),
        "media": media,
        "baked_shots": baked_out,
        "interp_proxies": interp_proxies,
        "lut": lut_obj,
        "titles": list(titles or ()),
        "sfx": {
            "transitions": _as_path(sfx_transitions) if sfx_transitions else None,
            "impacts": _as_path(sfx_impacts) if sfx_impacts else None,
        },
        "look": look_key,
        "look_preset": look_preset,
        "framing": framing_key,
        "bars": {
            "framing": framing_key,
            "preset": "AEP Dynamic Bars Pro",
            "enabled": framing_key in ("cinema_235", "dynamic"),
        },
        "markers": manifest_markers,
        "cuts": cuts,
        "v3": {
            "look_preset": look_preset or "AEP Cinema Halation Pro",
            "motion_blur": "AEP Vector Motion Blur",
            "bars_preset": "AEP Dynamic Bars Pro",
        },
        "lua": "AEP_Assemble_Edit.lua",
    }
    out = dest / "resolve_manifest.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
