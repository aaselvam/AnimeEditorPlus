"""Final Cut Pro 7 interchange for Resolve's File > Import > Timeline."""
from pathlib import Path
from xml.etree import ElementTree as ET

from src.editor.edit import FPS
from src.editor.looks import fusion_name, transition_spec
from src.editor.velocity import bounce_tail_curve, resolve_keyframes


def tag(parent, name, value=None, **attrs):
    child = ET.SubElement(parent, name, attrs)
    if value is not None:
        child.text = str(value)
    return child


def rate(parent, fps=FPS):
    node = tag(parent, "rate")
    tag(node, "timebase", round(fps))
    tag(node, "ntsc", "TRUE" if abs(fps - round(fps)) > .01 else "FALSE")


def video_format(parent, width, height, fps):
    info = tag(parent, "samplecharacteristics")
    rate(info, fps)
    tag(info, "width", width)
    tag(info, "height", height)
    tag(info, "anamorphic", "FALSE")
    tag(info, "pixelaspectratio", "square")
    tag(info, "fielddominance", "none")


def audio_format(parent):
    info = tag(parent, "samplecharacteristics")
    tag(info, "depth", 16)
    tag(info, "samplerate", 48000)


def item(track, uid, path, frames, fps, start, end, source_in, source_out):
    node = tag(track, "clipitem", id=uid)
    tag(node, "name", path.name)
    tag(node, "enabled", "TRUE")
    tag(node, "duration", frames)
    rate(node, fps)
    for k, v in (("start", start), ("end", end), ("in", source_in), ("out", source_out)):
        tag(node, k, v)
    return node


def reference(node, known, path, frames, fps):
    if path in known:
        tag(node, "file", id=known[path])
        return None
    known[path] = f"file-{len(known) + 1}"
    file = tag(node, "file", id=known[path])
    tag(file, "name", path.name)
    tag(file, "pathurl", path.resolve().as_uri().replace("file:///", "file://localhost/"))
    rate(file, fps)
    tag(file, "duration", frames)
    return tag(file, "media")


def punch_in(node, shot):
    effect_name = getattr(shot, "effect", "punch_in") or "punch_in"
    full_span = False
    if effect_name == "zoom_settle":
        start_val, end_val = 122, 100
    elif effect_name == "zoom_punch":
        start_val, end_val = 100, 114
    elif effect_name == "slow_push":
        start_val, end_val = 100, 107
        full_span = True
    elif effect_name == "slow_pull":
        start_val, end_val = 107, 100
        full_span = True
    elif effect_name == "punch_out":
        start_val, end_val = 112, 100
    else:
        start_val, end_val = 112, 100
    effect = tag(tag(node, "filter"), "effect")
    tag(effect, "name", "Basic Motion")
    tag(effect, "effectid", "basic")
    tag(effect, "effectcategory", "motion")
    tag(effect, "effecttype", "motion")
    tag(effect, "mediatype", "video")
    param = tag(effect, "parameter")
    tag(param, "parameterid", "scale")
    tag(param, "name", "Scale")
    tag(param, "valuemin", 0)
    tag(param, "valuemax", 1000)
    tag(param, "value", start_val)
    # FCP keyframe times are in the source clip's coordinate system.
    end_when = max(shot.source_in, shot.source_out - 1) if full_span else \
        min(shot.source_out - 1, shot.source_in + round(shot.clip.fps / 4))
    keyframes = _dedupe_keyframes(((shot.source_in, start_val), (end_when, end_val)))
    for when, value in keyframes:
        key = tag(param, "keyframe")
        tag(key, "when", when)
        tag(key, "value", value)


def _dedupe_keyframes(pairs):
    """Return keyframes sorted with strictly increasing integer `when` timestamps."""
    by_when = {}
    for when, value in pairs:
        by_when[int(when)] = value
    return [(w, by_when[w]) for w in sorted(by_when)]


def _add_flop_filter(node, horizontal=True):
    """Emit FCP7 Flop (Horizontal Flip / Vertical Flip) video filter."""
    effect = tag(tag(node, "filter"), "effect")
    tag(effect, "name", "Horizontal Flip" if horizontal else "Vertical Flip")
    tag(effect, "effectid", "flop")
    tag(effect, "effectcategory", "Perspective")
    tag(effect, "effecttype", "filter")
    tag(effect, "mediatype", "video")
    param = tag(effect, "parameter")
    tag(param, "parameterid", "flop")
    tag(param, "name", "Flop")
    tag(param, "value", "Horizontal" if horizontal else "Vertical")


def _add_reframe_motion(node, shot, tx):
    """Emit FCP7 Basic Motion scale + center keyframes for spatial reframe transforms."""
    s = max(1.0, min(1.38, float(tx.get("reframe_scale") or 1.0)))
    if s <= 1.001:
        return
    half = 0.5 / s
    rx = max(half, min(1.0 - half, float(tx.get("reframe_x", 0.5))))
    ry = max(half, min(1.0 - half, float(tx.get("reframe_y", 0.5))))
    horiz = round(rx - 0.5, 4)
    vert = round(ry - 0.5, 4)
    scale_start = round(s * 100.0, 2)
    src_in = int(shot.source_in)
    end_when = max(src_in, int(shot.source_out) - 1)
    slot_dur_s = (shot.end - shot.start) / FPS
    if slot_dur_s < 0.9:
        scale_kfs = _dedupe_keyframes(((src_in, scale_start), (end_when, scale_start)))
        center_kfs = _dedupe_keyframes(((src_in, (horiz, vert)), (end_when, (horiz, vert))))
    else:
        c_fps = float(getattr(shot.clip, "fps", FPS) or FPS)
        settle_when = min(end_when, src_in + max(1, round(0.45 * c_fps)))
        scale_kfs = _dedupe_keyframes(((src_in, scale_start), (settle_when, 100)))
        center_kfs = _dedupe_keyframes(((src_in, (horiz, vert)), (settle_when, (0, 0))))

    effect = tag(tag(node, "filter"), "effect")
    tag(effect, "name", "Basic Motion")
    tag(effect, "effectid", "basic")
    tag(effect, "effectcategory", "motion")
    tag(effect, "effecttype", "motion")
    tag(effect, "mediatype", "video")

    scale_param = tag(effect, "parameter")
    tag(scale_param, "parameterid", "scale")
    tag(scale_param, "name", "Scale")
    tag(scale_param, "valuemin", 0)
    tag(scale_param, "valuemax", 1000)
    tag(scale_param, "value", scale_start)
    for when, value in scale_kfs:
        key = tag(scale_param, "keyframe")
        tag(key, "when", when)
        tag(key, "value", value)

    center_param = tag(effect, "parameter")
    tag(center_param, "parameterid", "center")
    tag(center_param, "name", "Center")
    val = tag(center_param, "value")
    tag(val, "horiz", horiz)
    tag(val, "vert", vert)
    for when, (hx, vy) in center_kfs:
        key = tag(center_param, "keyframe")
        tag(key, "when", when)
        kval = tag(key, "value")
        tag(kval, "horiz", hx)
        tag(kval, "vert", vy)


def time_remap(node, shot):
    """Emit FCP7 XML Time Remap filter for speed scaling, ramps, reverse, or bounce_tail."""
    speed = float(getattr(shot, "speed", 1.0) or 1.0)
    tx = getattr(shot, "transform", None)
    is_reverse = bool(isinstance(tx, dict) and tx.get("reverse"))
    bounce_s = float(tx.get("bounce_tail_s") or 0.0) if isinstance(tx, dict) else 0.0
    raw_keyframes = tuple(getattr(shot, "speed_keyframes", ()) or ())
    if bounce_s > 0.0 and len(raw_keyframes) <= 2:
        c_fps = float(getattr(shot.clip, "fps", FPS) or FPS)
        slot_frames = max(2, int(shot.end - shot.start))
        b_curve = bounce_tail_curve(
            slot_dur=max(0.2, slot_frames / FPS),
            src_dur=max(0.2, (shot.source_out - shot.source_in) / max(1.0, c_fps)),
            bounce_s=bounce_s,
            fps=c_fps,
        )
        raw_keyframes = resolve_keyframes(b_curve, slot_frames, shot.source_in, c_fps, FPS)
    deduped = _dedupe_keyframes(
        (shot.source_in + int(round(tl_offset)), round(float(src_frame), 3))
        for tl_offset, src_frame in raw_keyframes
    )
    is_ramp = len(deduped) > 2
    if not is_ramp and abs(speed - 1.0) < 0.02 and not is_reverse:
        return
    effect = tag(tag(node, "filter"), "effect")
    tag(effect, "name", "Time Remap")
    tag(effect, "effectid", "timeremap")
    tag(effect, "effectcategory", "motion")
    tag(effect, "effecttype", "motion")
    tag(effect, "mediatype", "video")

    var = tag(effect, "parameter")
    tag(var, "parameterid", "variablespeed")
    tag(var, "name", "variablespeed")
    tag(var, "valuemin", 0)
    tag(var, "valuemax", 1)
    tag(var, "value", 1 if is_ramp else 0)

    spd = tag(effect, "parameter")
    tag(spd, "parameterid", "speed")
    tag(spd, "name", "speed")
    tag(spd, "valuemin", -100000)
    tag(spd, "valuemax", 100000)
    tag(spd, "value", round(speed * 100.0, 2))

    rev = tag(effect, "parameter")
    tag(rev, "parameterid", "reverse")
    tag(rev, "name", "reverse")
    tag(rev, "value", "TRUE" if is_reverse else "FALSE")

    blend = tag(effect, "parameter")
    tag(blend, "parameterid", "frameblending")
    tag(blend, "name", "frameblending")
    tag(blend, "value", "FALSE")

    if is_ramp:
        graph = tag(effect, "parameter")
        tag(graph, "parameterid", "graphdict")
        tag(graph, "name", "graphdict")
        for when, src_frame in deduped:
            key = tag(graph, "keyframe")
            tag(key, "when", when)
            tag(key, "value", src_frame)


CATEGORY = {"Cross Dissolve": "Dissolve", "Additive Dissolve": "Dissolve",
            "Dip to Color Dissolve": "Dissolve", "Edge Wipe": "Wipe"}


def transition(track, left, right):
    """Center a Resolve-importable transition on the cut if both sources have handles."""
    preset = transition_spec(right.transition)
    if not preset or right.fade < 2:
        return
    half = right.fade // 2
    if (left.source_out + round(half * left.clip.fps / FPS) > left.clip.frames
            or right.source_in - round(half * right.clip.fps / FPS) < 0):
        return
    name = preset["resolve"]
    node = tag(track, "transitionitem")
    rate(node)
    tag(node, "start", right.start - half)
    tag(node, "end", right.start + right.fade - half)
    tag(node, "alignment", "center")
    effect = tag(node, "effect")
    tag(effect, "name", name)
    tag(effect, "effectid", name)
    tag(effect, "effectcategory", CATEGORY[name])
    tag(effect, "effecttype", "transition")
    tag(effect, "mediatype", "video")
    if name == "Edge Wipe":
        tr = right.transition
        vertical = tr.endswith(("_up", "_down"))
        reverse = tr.endswith(("_right", "_down"))
        tag(effect, "wipecode", 1 if vertical else 0)
        tag(effect, "reverse", "TRUE" if reverse else "FALSE")


COMPOSITE_PRESETS = {
    "luma_portal_dark": "AEP Luma Portal Dark",
    "luma_portal_bright": "AEP Luma Portal Bright",
    "double_exposure": "AEP Double Exposure",
    "silhouette_wipe": "AEP Silhouette Wipe",
    "echo_burst": "AEP Echo Burst",
    "fg_carry_wipe": "AEP FG Carry Wipe",
    "split_sync": "AEP Split Sync",
}

LOOK_PRESETS = {
    "cyberpunk_neon": "AEP Cyberpunk Neon",
    "cinema_halation": "AEP Cinema Halation",
    "dark_trance": "AEP Dark Trance",
    "dream_romance": "AEP Dream Romance",
    "ember": "AEP Ember",
    "ink": "AEP Ink",
    "heat": "AEP Heat",
    "night": "AEP Night",
    "bloom": "AEP Bloom",
}


def _xml_composite_mode(kind, comp):
    if kind == "double_exposure":
        mode = str(comp.get("blend_mode") or "screen").lower()
        return "add" if mode in ("addition", "add") else "screen"
    mode = str(comp.get("blend_mode") or "normal").lower()
    if mode == "screen":
        return "screen"
    if mode in ("addition", "add"):
        return "add"
    return "normal"


def _add_portal_motion(node, src_in, src_out, comp):
    anchor = comp.get("anchor_xy") or (0.5, 0.5)
    try:
        ax, ay = float(anchor[0]), float(anchor[1])
    except (TypeError, ValueError, IndexError):
        ax, ay = 0.5, 0.5
    horiz = round(ax - 0.5, 4)
    vert = round(ay - 0.5, 4)
    z_end = max(1.0, float(comp.get("zoom_out_end") or 2.45))
    end_when = max(src_in, src_out - 1)

    effect = tag(tag(node, "filter"), "effect")
    tag(effect, "name", "Basic Motion")
    tag(effect, "effectid", "basic")
    tag(effect, "effectcategory", "motion")
    tag(effect, "effecttype", "motion")
    tag(effect, "mediatype", "video")

    scale_param = tag(effect, "parameter")
    tag(scale_param, "parameterid", "scale")
    tag(scale_param, "name", "Scale")
    tag(scale_param, "valuemin", 0)
    tag(scale_param, "valuemax", 1000)
    tag(scale_param, "value", 100)
    for when, value in _dedupe_keyframes(((src_in, 100), (end_when, round(z_end * 100.0, 1)))):
        key = tag(scale_param, "keyframe")
        tag(key, "when", when)
        tag(key, "value", value)

    center_param = tag(effect, "parameter")
    tag(center_param, "parameterid", "center")
    tag(center_param, "name", "Center")
    val = tag(center_param, "value")
    tag(val, "horiz", 0)
    tag(val, "vert", 0)
    for when, (hx, vy) in _dedupe_keyframes(((src_in, (0, 0)), (end_when, (horiz, vert)))):
        key = tag(center_param, "keyframe")
        tag(key, "when", when)
        kval = tag(key, "value")
        tag(kval, "horiz", hx)
        tag(kval, "vert", vy)


def _add_opacity_ramp(node, src_in, src_out, comp):
    peak = round(min(1.0, max(0.1, float(comp.get("opacity", 1.0)))) * 100.0, 1)
    mid = src_in + max(1, (src_out - src_in) // 2)
    end_when = max(src_in, src_out - 1)
    kfs = _dedupe_keyframes(((src_in, 0), (min(mid, end_when), peak), (end_when, 100)))

    effect = tag(tag(node, "filter"), "effect")
    tag(effect, "name", "Opacity")
    tag(effect, "effectid", "opacity")
    tag(effect, "effectcategory", "motion")
    tag(effect, "effecttype", "motion")
    tag(effect, "mediatype", "video")

    param = tag(effect, "parameter")
    tag(param, "parameterid", "opacity")
    tag(param, "name", "opacity")
    tag(param, "valuemin", 0)
    tag(param, "valuemax", 100)
    tag(param, "value", kfs[0][1])
    for when, value in kfs:
        key = tag(param, "keyframe")
        tag(key, "when", when)
        tag(key, "value", value)


def _add_marker(sequence, name, frame_in, frame_out=-1, comment=""):
    node = tag(sequence, "marker")
    tag(node, "comment", comment)
    tag(node, "name", name)
    tag(node, "in", max(0, int(frame_in)))
    tag(node, "out", int(frame_out))


def _collect_v2_entries(shots, total):
    entries = []
    for i, shot in enumerate(shots):
        comp = getattr(shot, "composite", None)
        if not isinstance(comp, dict) or not comp.get("kind"):
            continue
        kind = str(comp["kind"])
        if comp.get("overlap_frames") is not None:
            overlap_frames = max(2, int(comp["overlap_frames"]))
        elif comp.get("overlap_s") is not None:
            overlap_frames = max(2, round(float(comp["overlap_s"]) * FPS))
        else:
            overlap_frames = round(0.9 * FPS)
        if comp.get("take_r") is not None and comp.get("take_l") is not None:
            half_pre = max(0, int(comp["take_r"]))
            half_post = max(1, int(comp["take_l"]))
        else:
            half_pre = overlap_frames // 2
            half_post = overlap_frames - half_pre
        v2_start = max(0, shot.start - half_pre)
        v2_end = min(total, shot.start + half_post)
        if v2_end <= v2_start:
            continue
        entries.append((i, shot, comp, kind, v2_start, v2_end, half_pre, half_post))
    return entries


def _add_stereo_audio_tracks(audio, known, path, total, uid_prefix, group_index):
    """Emit a linked stereo pair of FCP7 audio tracks for one media file."""
    track_base = (int(group_index) - 1) * 2
    for channel in (1, 2):
        uid = f"{uid_prefix}{channel}"
        track = tag(audio, "track", premiereTrackType="Stereo")
        node = item(track, uid, path, total, FPS, 0, total, 0, total)
        source = reference(node, known, path, total, FPS)
        if source is not None:
            info = tag(source, "audio")
            audio_format(info)
            tag(info, "channelcount", 2)
        source_track = tag(node, "sourcetrack")
        tag(source_track, "mediatype", "audio")
        tag(source_track, "trackindex", channel)
        for index in (1, 2):
            link = tag(node, "link")
            tag(link, "linkclipref", f"{uid_prefix}{index}")
            tag(link, "mediatype", "audio")
            tag(link, "trackindex", track_base + index)
            tag(link, "clipindex", 1)
            tag(link, "groupindex", group_index)
        tag(track, "outputchannelindex", channel)


def export(path, shots, music, name, look=None, framing="full", phrases=None, markers=None,
           sfx_transitions=None, sfx_impacts=None):
    total = shots[-1].end
    root = ET.Element("xmeml", version="5")
    sequence = tag(root, "sequence", id="sequence-1")
    tag(sequence, "name", name)
    tag(sequence, "duration", total)
    rate(sequence)
    tc = tag(sequence, "timecode")
    rate(tc)
    tag(tc, "string", "00:00:00:00")
    tag(tc, "frame", 0)
    tag(tc, "displayformat", "NDF")

    # Sequence-level Phase 6 adjustment clip look / framing metadata & markers.
    look_key = str(look or "").strip().lower()
    has_look = bool(look_key and look_key not in ("native", "auto", "none"))
    framing_key = str(framing or "full").strip().lower()
    has_framing = framing_key in ("cinema_235", "dynamic")
    if has_look or has_framing:
        adj_parts = []
        if has_look:
            adj_parts.append(LOOK_PRESETS.get(look_key, f"AEP {look_key}"))
        if has_framing:
            adj_parts.append(f"framing: {framing_key}")
        adj_label = " | ".join(adj_parts)
        tag(sequence, "comments", adj_label)
        _add_marker(
            sequence,
            LOOK_PRESETS.get(look_key, "AEP Adjustment") if has_look else f"Framing: {framing_key}",
            0,
            total,
            adj_label,
        )

    if phrases:
        for idx, ph in enumerate(phrases):
            if not isinstance(ph, dict):
                continue
            start_s = ph.get("start")
            if start_s is None:
                continue
            frame_in = min(max(0, total - 1), max(0, round(float(start_s) * FPS)))
            role = str(ph.get("role") or ph.get("label") or ph.get("kind") or f"Phrase {idx + 1}")
            details = []
            if ph.get("has_riser"):
                details.append("riser")
            if has_framing:
                details.append(f"framing={framing_key}")
            if ph.get("energy") is not None:
                details.append(f"energy={float(ph['energy']):.2f}")
            _add_marker(sequence, role, frame_in, -1, " | ".join(details))

    if markers:
        for mk in markers:
            if not isinstance(mk, dict):
                continue
            if mk.get("frame") is not None:
                frame_in = int(mk["frame"])
            else:
                t_val = mk.get("t", mk.get("time"))
                if t_val is None:
                    continue
                frame_in = round(float(t_val) * FPS)
            frame_in = min(max(0, total - 1), max(0, frame_in))
            frame_out = int(mk.get("out", -1))
            _add_marker(sequence, str(mk.get("name") or "Marker"), frame_in, frame_out, str(mk.get("comment") or ""))

    media = tag(sequence, "media")
    video = tag(media, "video")
    video_format(tag(video, "format"), 1920, 1080, FPS)
    track = tag(video, "track")
    known = {}
    for i, shot in enumerate(shots):
        if i:
            transition(track, shots[i - 1], shot)
        c = shot.clip
        node = item(track, f"v{i}", c.path, c.frames, c.fps, shot.start, shot.end,
                    shot.source_in, shot.source_out)
        note_parts = [fusion_name(shot.transition if i else "cut")]
        anchor_xy = getattr(shot, "transition_anchor_xy", None)
        if (i and shot.transition in ("whip_zoom_in", "zoom_through", "glow_match")
                and isinstance(anchor_xy, (list, tuple)) and len(anchor_xy) == 2):
            try:
                note_parts.append(f"anchor=({float(anchor_xy[0]):.2f},{float(anchor_xy[1]):.2f})")
            except (TypeError, ValueError):
                pass
        speed_preset = getattr(shot, "speed_preset", "normal") or "normal"
        if speed_preset != "normal" or abs(float(getattr(shot, "speed", 1.0) or 1.0) - 1.0) >= 0.02:
            note_parts.append(f"speed: {speed_preset} ({float(shot.speed):.2f}x)")
        effect_name = getattr(shot, "effect", "none") or "none"
        if effect_name != "none":
            note_parts.append(f"effect: {effect_name}")
        interp_info = getattr(shot, "interp", None)
        if isinstance(interp_info, dict) and interp_info.get("fps"):
            model_lbl = interp_info.get("model") or "rife-ncnn"
            note_parts.append(f"interp: flowframes {round(float(interp_info['fps']))}fps ({model_lbl})")
        tx = getattr(shot, "transform", None)
        has_reframe = False
        if isinstance(tx, dict):
            if tx.get("hflip"):
                note_parts.append("hflip")
            if tx.get("vflip"):
                note_parts.append("vflip")
            if tx.get("reverse"):
                note_parts.append("reverse")
            if tx.get("bounce_tail_s"):
                note_parts.append(f"bounce_tail ({float(tx['bounce_tail_s']):.2f}s)")
            if float(tx.get("reframe_scale") or 1.0) > 1.001:
                has_reframe = True
                note_parts.append(f"reframe {float(tx['reframe_scale']):.2f}x")
        tag(node, "comment", " | ".join(note_parts))
        source = reference(node, known, c.path, c.frames, c.fps)
        if source is not None:
            video_format(tag(source, "video"), c.width, c.height, c.fps)
        if isinstance(tx, dict):
            if tx.get("hflip"):
                _add_flop_filter(node, horizontal=True)
            if tx.get("vflip"):
                _add_flop_filter(node, horizontal=False)
            if has_reframe:
                _add_reframe_motion(node, shot, tx)
        if (shot.punch or effect_name in ("slow_push", "slow_pull")) and not has_reframe:
            punch_in(node, shot)
        time_remap(node, shot)

    # Multi-track V2 composite overlay track (only emitted when real composites exist).
    v2_entries = _collect_v2_entries(shots, total)
    if v2_entries:
        v2_track = tag(video, "track")
        for idx, (i, shot, comp, kind, v2_start, v2_end, half_pre, half_post) in enumerate(v2_entries):
            outgoing_on_top = kind in ("luma_portal_dark", "luma_portal_bright", "silhouette_wipe") and i > 0
            owner = shots[i - 1] if outgoing_on_top else shot
            c = owner.clip
            src_len = max(1, round((v2_end - v2_start) * c.fps / FPS))
            if outgoing_on_top:
                src_out = min(c.frames, max(src_len, owner.source_out + round(half_post * c.fps / FPS)))
                src_in = max(0, src_out - src_len)
            else:
                src_in = max(0, owner.source_in - round(half_pre * c.fps / FPS))
                src_out = min(c.frames, src_in + src_len)
                if src_out <= src_in:
                    src_in = max(0, min(c.frames - 1, owner.source_in))
                    src_out = min(c.frames, src_in + max(1, src_len))

            v2_node = item(v2_track, f"v2_{idx}", c.path, c.frames, c.fps,
                           v2_start, v2_end, src_in, src_out)
            preset_label = COMPOSITE_PRESETS.get(kind, f"AEP {kind.replace('_', ' ').title()}")
            anchor = comp.get("anchor_xy") or (0.5, 0.5)
            try:
                ax, ay = float(anchor[0]), float(anchor[1])
            except (TypeError, ValueError, IndexError):
                ax, ay = 0.5, 0.5
            comment_parts = [preset_label, f"anchor=({ax:.2f},{ay:.2f})"]
            if kind in ("split_sync", "fg_carry_wipe", "silhouette_wipe") and comp.get("direction"):
                comment_parts.append(f"dir={comp['direction']}")
            if comp.get("reason"):
                comment_parts.append(str(comp["reason"]))
            tag(v2_node, "comment", " | ".join(comment_parts))
            tag(v2_node, "compositeMode", _xml_composite_mode(kind, comp))
            source = reference(v2_node, known, c.path, c.frames, c.fps)
            if source is not None:
                video_format(tag(source, "video"), c.width, c.height, c.fps)
            if kind in ("luma_portal_dark", "luma_portal_bright"):
                _add_portal_motion(v2_node, src_in, src_out, comp)
            elif kind in ("double_exposure", "fg_carry_wipe"):
                _add_opacity_ramp(v2_node, src_in, src_out, comp)

    audio = tag(media, "audio")
    tag(audio, "numOutputChannels", 2)
    audio_format(tag(audio, "format"))
    outputs = tag(audio, "outputs")
    group = tag(outputs, "group")
    tag(group, "index", 1)
    tag(group, "numchannels", 2)
    tag(group, "downmix", 0)
    for channel_index in (1, 2):
        channel = tag(group, "channel")
        tag(channel, "index", channel_index)
    _add_stereo_audio_tracks(audio, known, music, total, "a", 1)
    trans_path = Path(sfx_transitions) if sfx_transitions else None
    impact_path = Path(sfx_impacts) if sfx_impacts else None
    next_group = 2
    if trans_path is not None and trans_path.is_file():
        _add_stereo_audio_tracks(audio, known, trans_path, total, "a2c", next_group)
        next_group += 1
    if impact_path is not None and impact_path.is_file():
        _add_stereo_audio_tracks(audio, known, impact_path, total, "a3c", next_group)
    ET.indent(root)
    path.write_bytes(b'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n'
                     + ET.tostring(root, encoding="utf-8"))
