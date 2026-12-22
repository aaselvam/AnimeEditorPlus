"""Final Cut Pro 7 interchange for Resolve's File > Import > Timeline."""
from xml.etree import ElementTree as ET

from src.editor.edit import FPS
from src.editor.looks import fusion_name, transition_spec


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
    tag(param, "value", 112)
    # FCP keyframe times are in the source clip's coordinate system.
    for when, value in ((shot.source_in, 112),
                        (min(shot.source_out - 1, shot.source_in + round(shot.clip.fps / 4)), 100)):
        key = tag(param, "keyframe")
        tag(key, "when", when)
        tag(key, "value", value)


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
        tag(effect, "wipecode", {"swoosh_left": 0, "swoosh_right": 0,
                                 "swoosh_up": 1, "swoosh_down": 1}[right.transition])
        tag(effect, "reverse", "TRUE" if right.transition in ("swoosh_right", "swoosh_down") else "FALSE")


def export(path, shots, music, name):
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
        tag(node, "comment", fusion_name(shot.transition if i else "cut"))
        source = reference(node, known, c.path, c.frames, c.fps)
        if source is not None:
            video_format(tag(source, "video"), c.width, c.height, c.fps)
        if shot.punch:
            punch_in(node, shot)

    audio = tag(media, "audio")
    tag(audio, "numOutputChannels", 2)
    audio_format(tag(audio, "format"))
    for channel in (1, 2):
        track = tag(audio, "track", premiereTrackType="Stereo")
        node = item(track, f"a{channel}", music, total, FPS, 0, total, 0, total)
        source = reference(node, known, music, total, FPS)
        if source is not None:
            info = tag(source, "audio")
            audio_format(info)
            tag(info, "channelcount", 2)
        source_track = tag(node, "sourcetrack")
        tag(source_track, "mediatype", "audio")
        tag(source_track, "trackindex", channel)
        for index in (1, 2):
            link = tag(node, "link")
            tag(link, "linkclipref", f"a{index}")
            tag(link, "mediatype", "audio")
            tag(link, "trackindex", index)
            tag(link, "clipindex", 1)
            tag(link, "groupindex", 1)
        tag(track, "outputchannelindex", channel)
    ET.indent(root)
    path.write_bytes(b'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n'
                     + ET.tostring(root, encoding="utf-8"))
