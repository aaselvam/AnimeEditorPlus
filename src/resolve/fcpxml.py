"""Pure-stdlib FCPXML 1.10 exporter for DaVinci Resolve 18.6 Free.

Uses baked per-shot media (velocity, upscaling, and RIFE already applied) so
Resolve imports 100% frame-accurate cuts with zero speed-ramp XML drift and
explicit Rec.709 / Gamma 2.4 color tags.
"""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from src.editor.edit import FPS
from src.editor.looks import fusion_name

_FRAME_NUM = 100
_FRAME_DEN = 2400  # 100/2400s == 1/24s exact rational time


def _fcpxml_time(frames: int, fps: int = FPS) -> str:
    if int(fps) == 24:
        return f"{int(frames) * _FRAME_NUM}/{_FRAME_DEN}s"
    return f"{int(frames)}/{int(fps)}s"


def _frame_dur_str(fps: int = FPS) -> str:
    if int(fps) == 24:
        return f"{_FRAME_NUM}/{_FRAME_DEN}s"
    return f"1/{int(fps)}s"


def _file_uri(path: Path | str) -> str:
    p = Path(path)
    try:
        return p.resolve().as_uri()
    except OSError:
        return p.as_uri()


def _sec_to_frames(val, total_frames: int, fps: int = FPS) -> int:
    try:
        f = int(round(float(val) * float(fps)))
    except (TypeError, ValueError):
        return 0
    return max(0, min(max(0, int(total_frames) - 1), f))


def export_fcpxml(
    path: Path | str,
    baked_shots: list[dict],
    music: Path | str,
    name: str,
    look: str | None = None,
    framing: str = "full",
    phrases=None,
    drops=None,
    risers=None,
    sfx_transitions: Path | str | None = None,
    sfx_impacts: Path | str | None = None,
    sfx_voicelines: Path | str | None = None,
    voicelines_wav: Path | str | None = None,
    sfx_stems: dict | None = None,
    titles: list[dict] | None = None,
    width: int = 1920,
    height: int = 1080,
    fps: int = FPS,
) -> Path:
    """Write a Rec.709 FCPXML 1.10 timeline referencing baked per-shot clips."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fps_i = int(fps or FPS)
    fd_str = _frame_dur_str(fps_i)
    total_frames = sum(max(1, int(s.get("frames") or 1)) for s in (baked_shots or ()))
    total_str = _fcpxml_time(total_frames, fps_i)

    root = ET.Element("fcpxml", version="1.10")
    resources = ET.SubElement(root, "resources")
    ET.SubElement(
        resources, "format",
        id="r1",
        name=f"FFVideoFormat{int(height)}p{fps_i}",
        frameDuration=fd_str,
        width=str(int(width)),
        height=str(int(height)),
        colorSpace="1-1-1 (Rec. 709)",
    )

    # Video assets (one per baked shot clip)
    asset_ids: list[str] = []
    next_id = 2
    for idx, bs in enumerate(baked_shots or ()):
        aid = f"r{next_id}"
        next_id += 1
        asset_ids.append(aid)
        s_frames = max(1, int(bs.get("frames") or 1))
        s_path = Path(bs["path"])
        asset = ET.SubElement(
            resources, "asset",
            id=aid,
            name=s_path.name,
            src=_file_uri(s_path),
            start="0s",
            duration=_fcpxml_time(s_frames, fps_i),
            hasVideo="1",
            hasAudio="0",
            format="r1",
        )
        ET.SubElement(asset, "media-rep", kind="original-media", src=_file_uri(s_path))

    # Audio assets (A1 music, optional A2 transitions SFX, optional A3 impacts SFX)
    music_aid = f"r{next_id}"
    next_id += 1
    music_p = Path(music)
    m_asset = ET.SubElement(
        resources, "asset",
        id=music_aid, name=music_p.name, src=_file_uri(music_p),
        start="0s", duration=total_str, hasVideo="0", hasAudio="1",
        audioSources="1", audioChannels="2", audioRate="48000",
    )
    ET.SubElement(m_asset, "media-rep", kind="original-media", src=_file_uri(music_p))

    stems = sfx_stems if isinstance(sfx_stems, dict) else {}
    trans_aid = None
    trans_src = sfx_transitions or stems.get("transitions")
    trans_p = Path(trans_src) if trans_src else None
    if trans_p is not None and trans_p.is_file():
        trans_aid = f"r{next_id}"
        next_id += 1
        t_asset = ET.SubElement(
            resources, "asset",
            id=trans_aid, name=trans_p.name, src=_file_uri(trans_p),
            start="0s", duration=total_str, hasVideo="0", hasAudio="1",
            audioSources="1", audioChannels="2", audioRate="48000",
        )
        ET.SubElement(t_asset, "media-rep", kind="original-media", src=_file_uri(trans_p))

    impacts_aid = None
    imp_src = sfx_impacts or stems.get("impacts")
    imp_p = Path(imp_src) if imp_src else None
    if imp_p is not None and imp_p.is_file():
        impacts_aid = f"r{next_id}"
        next_id += 1
        i_asset = ET.SubElement(
            resources, "asset",
            id=impacts_aid, name=imp_p.name, src=_file_uri(imp_p),
            start="0s", duration=total_str, hasVideo="0", hasAudio="1",
            audioSources="1", audioChannels="2", audioRate="48000",
        )
        ET.SubElement(i_asset, "media-rep", kind="original-media", src=_file_uri(imp_p))

    voice_aid = None
    voice_src = sfx_voicelines or voicelines_wav or stems.get("voicelines")
    voice_p = Path(voice_src) if voice_src else None
    if voice_p is not None and voice_p.is_file():
        voice_aid = f"r{next_id}"
        next_id += 1
        v_asset = ET.SubElement(
            resources, "asset",
            id=voice_aid, name=voice_p.name, src=_file_uri(voice_p),
            start="0s", duration=total_str, hasVideo="0", hasAudio="1",
            audioSources="1", audioChannels="2", audioRate="48000",
        )
        ET.SubElement(v_asset, "media-rep", kind="original-media", src=_file_uri(voice_p))

    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", name=str(name or "AnimeEditorPlus"))
    project = ET.SubElement(event, "project", name=str(name or "AnimeEditorPlus"))
    sequence = ET.SubElement(
        project, "sequence",
        format="r1",
        duration=total_str,
        tcStart="0s",
        tcFormat="NDF",
        audioLayout="stereo",
        audioRate="48k",
    )
    look_key = str(look or "native").strip().lower()
    if look_key and look_key not in ("native", "none", "auto"):
        ET.SubElement(sequence, "note").text = f"look={look_key} | framing={framing} | colorSpace=Rec.709 Gamma 2.4"

    spine = ET.SubElement(sequence, "spine")
    cursor = 0
    first_clip_el = None
    for idx, bs in enumerate(baked_shots or ()):
        s_frames = max(1, int(bs.get("frames") or 1))
        s_path = Path(bs["path"])
        clip_el = ET.SubElement(
            spine, "asset-clip",
            ref=asset_ids[idx],
            offset=_fcpxml_time(cursor, fps_i),
            name=s_path.stem,
            start="0s",
            duration=_fcpxml_time(s_frames, fps_i),
            format="r1",
            tcFormat="NDF",
        )
        tr_name = str(bs.get("transition") or "cut")
        eff_name = str(bs.get("effect") or "none")
        note_bits = [fusion_name(tr_name if idx else "cut")]
        if eff_name and eff_name != "none":
            note_bits.append(f"effect={eff_name}")
        if bs.get("semantic_sfx"):
            note_bits.append(f"sfx={bs['semantic_sfx']}")
        ET.SubElement(clip_el, "note").text = " | ".join(note_bits)

        if idx == 0:
            first_clip_el = clip_el
            # Connect master music (lane -1) and optional SFX stems (lanes -2, -3)
            ET.SubElement(
                clip_el, "asset-clip",
                ref=music_aid, lane="-1", offset="0s", name=music_p.stem,
                start="0s", duration=total_str, audioRole="music",
            )
            if trans_aid is not None and trans_p is not None:
                ET.SubElement(
                    clip_el, "asset-clip",
                    ref=trans_aid, lane="-2", offset="0s", name=trans_p.stem,
                    start="0s", duration=total_str, audioRole="effects",
                )
            if impacts_aid is not None and imp_p is not None:
                ET.SubElement(
                    clip_el, "asset-clip",
                    ref=impacts_aid, lane="-3", offset="0s", name=imp_p.stem,
                    start="0s", duration=total_str, audioRole="effects",
                )
            if voice_aid is not None and voice_p is not None:
                ET.SubElement(
                    clip_el, "asset-clip",
                    ref=voice_aid, lane="-4", offset="0s", name=voice_p.stem,
                    start="0s", duration=total_str, audioRole="dialogue",
                )
        cursor += s_frames

    # Attach sequence-level editorial markers onto the first clip element
    if first_clip_el is not None and total_frames > 0:
        for d in drops or ():
            t = d.get("t", d.get("time")) if isinstance(d, dict) else (d[0] if isinstance(d, (list, tuple)) and d else d)
            mf = _sec_to_frames(t, total_frames, fps_i)
            ET.SubElement(first_clip_el, "marker", start=_fcpxml_time(mf, fps_i), duration=fd_str, value="Drop", note="drop")
        for r in risers or ():
            t = r.get("t", r.get("start", r.get("time"))) if isinstance(r, dict) else (r[0] if isinstance(r, (list, tuple)) and r else r)
            mf = _sec_to_frames(t, total_frames, fps_i)
            ET.SubElement(first_clip_el, "marker", start=_fcpxml_time(mf, fps_i), duration=fd_str, value="Riser", note="riser")
        for ph in phrases or ():
            if not isinstance(ph, dict) or ph.get("start") is None:
                continue
            mf = _sec_to_frames(ph["start"], total_frames, fps_i)
            role = str(ph.get("role") or ph.get("label") or "Phrase")
            ET.SubElement(first_clip_el, "marker", start=_fcpxml_time(mf, fps_i), duration=fd_str, value=role, note="phrase")
        for tl in titles or ():
            if not isinstance(tl, dict):
                continue
            mf = int(tl.get("start_frame") or _sec_to_frames(tl.get("start", 0.0), total_frames, fps_i))
            txt = str(tl.get("text") or "").strip()
            if txt:
                note_parts = ["lyric_title"]
                if tl.get("font"):
                    note_parts.append(f"font={tl['font']}")
                if tl.get("composite_mode"):
                    note_parts.append(f"comp={tl['composite_mode']}")
                if tl.get("layout"):
                    note_parts.append(f"layout={tl['layout']}")
                ET.SubElement(first_clip_el, "marker", start=_fcpxml_time(mf, fps_i), duration=fd_str, value=f"Lyric: {txt}", note=" | ".join(note_parts))

    ET.indent(root)
    payload = b'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + ET.tostring(root, encoding="utf-8")
    out_path.write_bytes(payload)
    return out_path
