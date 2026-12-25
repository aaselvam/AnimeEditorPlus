"""Remote director/vision brain (Google Gemini Interactions v1 or Cursor Grok)."""
import base64
import json
import math
import os
import re
import time
import urllib.request
from pathlib import Path
from urllib.error import HTTPError, URLError

from .looks import STYLE_NOTES
from .watch import CAMERA_AXES, MOTIF_VOCAB, PORTAL_HINTS

TREATMENT_LOOKS = {
    "cyberpunk_neon",
    "cinema_halation",
    "dark_trance",
    "dream_romance",
    "ember",
    "ink",
    "heat",
    "night",
    "bloom",
}
TREATMENT_FRAMINGS = {"auto", "full", "cinema_235", "dynamic"}
TREATMENT_VELOCITY_STYLES = {"expressive_u_curve", "dramatic_slowmo", "kinetic_burst", "balanced"}
TREATMENT_CAMERA_RIGS = {"handheld_drift", "beat_breathe", "locked"}
SET_PIECE_KINDS = {
    "luma_portal_dark",
    "luma_portal_bright",
    "double_exposure_bridge",
    "double_exposure",
    "silhouette_wipe",
    "motif_montage",
    "apex_beat_lock",
    "breath_before_drop",
    "metaphor_insert",
}
_CAMERA_AXIS_SET = set(CAMERA_AXES)
_PORTAL_HINT_SET = set(PORTAL_HINTS)

ROOT = Path(__file__).resolve().parents[2]
API = "https://api.cursor.com/v1"
# grok-4.6 is the stronger editor on this Cursor account without jumping to 4.7.
MODEL = "grok-4.6"
GEMINI_API = "https://generativelanguage.googleapis.com/v1/interactions"
GEMINI_MODEL = "gemini-helium"
OLLAMA_API = "http://127.0.0.1:11434/api/chat"
OLLAMA_VISION_MODEL = "qwen2.5vl:7b"

_TAG_CLEAN = re.compile(r"[^a-z0-9]+")


def _read_dotenv(key_names):
    """Read the first matching non-empty key from ROOT/.env in priority order."""
    path = ROOT / ".env"
    if not path.is_file():
        return ""
    if isinstance(key_names, str):
        key_names = (key_names,)
    wanted = set(key_names)
    found = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k not in wanted:
            continue
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1].strip()
        if v:
            found[k] = v
    for name in key_names:
        if name in found:
            return found[name]
    return ""


def gemini_api_key():
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(name, "").strip()
        if val:
            return val
    return _read_dotenv(("gemini_api_key", "GEMINI_API_KEY", "GOOGLE_API_KEY"))


def grok_api_key():
    val = os.environ.get("GROK_API_KEY", "").strip()
    if val:
        return val
    return _read_dotenv(("grok_api_key", "GROK_API_KEY"))


def gemini_model():
    val = os.environ.get("GEMINI_MODEL", "").strip()
    if val:
        return val
    return _read_dotenv(("gemini_model", "GEMINI_MODEL")) or GEMINI_MODEL


def ollama_model():
    val = os.environ.get("OLLAMA_VISION_MODEL", "").strip()
    if val:
        return val
    return _read_dotenv(("ollama_vision_model", "OLLAMA_VISION_MODEL")) or OLLAMA_VISION_MODEL


def ollama_url():
    val = os.environ.get("OLLAMA_URL", "").strip()
    if val:
        return val
    return _read_dotenv(("ollama_url", "OLLAMA_URL")) or OLLAMA_API


def provider():
    override = (
        os.environ.get("DIRECTOR_PROVIDER", "").strip()
        or _read_dotenv(("director_provider", "DIRECTOR_PROVIDER"))
    ).lower()
    if override == "ollama":
        return "ollama"
    if gemini_api_key() and override != "grok":
        return "gemini"
    if grok_api_key():
        return "grok"
    return ""


def api_key():
    if provider() == "ollama":
        return "local"
    if provider() == "gemini":
        return gemini_api_key()
    return grok_api_key()


def _text_items(items):
    out = []
    if not isinstance(items, list):
        return out
    for item in items:
        if isinstance(item, dict) and item.get("type") == "text":
            text = item.get("text")
            if isinstance(text, str):
                out.append(text)
    return out


def _extract_gemini_text(payload):
    """Extract joined text items from trailing model_output steps, or outputs fallback."""
    if not isinstance(payload, dict):
        return ""
    parts = []
    steps = payload.get("steps")
    if isinstance(steps, list) and steps:
        trailing = []
        for step in reversed(steps):
            if not isinstance(step, dict):
                continue
            if step.get("type") == "model_output":
                trailing.append(step)
            elif trailing:
                break
        for step in reversed(trailing):
            parts.extend(_text_items(step.get("content")))
    if not parts:
        outputs = payload.get("outputs")
        if isinstance(outputs, list):
            parts.extend(_text_items(outputs))
    return "".join(parts)


def _image_mime(data):
    raw = data or b""
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    return "image/jpeg"


def run_gemini_prompt(text, images=None, model=None):
    """Call Google Gemini Interactions v1 REST API using pure stdlib."""
    key = gemini_api_key()
    if not key:
        raise ValueError("Add gemini_api_key to .env.")
    model = model or gemini_model()
    if images:
        body_input = [
            {
                "type": "image",
                "data": base64.b64encode(image).decode("ascii"),
                "mime_type": _image_mime(image),
            }
            for image in images[:5]
        ]
        body_input.append({"type": "text", "text": text})
    else:
        body_input = text
    payload = {
        "model": model,
        "input": body_input,
        "store": False,
        "generation_config": {"thinking_level": "low"},
    }
    encoded = json.dumps(payload).encode("utf-8")
    data = None
    for attempt in range(2):
        request = urllib.request.Request(
            GEMINI_API,
            data=encoded,
            method="POST",
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                data = json.loads(response.read() or b"{}")
            break
        except HTTPError as exc:
            detail = exc.read()[:240].decode("utf-8", "replace")
            if exc.code in {429, 500, 503, 504} and attempt < 1:
                time.sleep(2.0)
                continue
            raise ValueError(f"Gemini ({exc.code}): {detail}") from exc
        except (TimeoutError, OSError, URLError) as exc:
            if attempt < 1:
                time.sleep(1.5)
                continue
            raise ValueError(f"Gemini request failed: {exc}") from exc
    if data.get("error"):
        raise ValueError(f"Gemini error: {data['error']}")
    status = str(data.get("status") or "").lower()
    if status in {"error", "failed", "cancelled", "expired"}:
        raise ValueError(f"Gemini interaction {status}.")
    return _extract_gemini_text(data), {
        "provider": "gemini",
        "model": model,
        "id": data.get("id", ""),
        "usage": data.get("usage") or {},
    }


def call(key, method, path, payload=None):
    request = urllib.request.Request(
        API + path,
        data=None if payload is None else json.dumps(payload).encode(),
        method=method,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                return json.loads(response.read() or b"{}")
        except HTTPError as exc:
            detail = exc.read()[:240].decode("utf-8", "replace")
            raise ValueError(f"Cursor ({exc.code}): {detail}") from exc
        except (TimeoutError, OSError, URLError) as exc:
            if attempt < 1:
                time.sleep(1.5)
                continue
            raise ValueError(f"Cursor request failed: {exc}") from exc


def _run_grok_prompt(text, images=None, name="AnimeEditor brief"):
    key = grok_api_key()
    if not key:
        raise ValueError("Add grok_api_key to .env.")
    prompt = {"text": text}
    if images:
        prompt["images"] = [{"data": base64.b64encode(image).decode("ascii"), "mimeType": _image_mime(image)}
                            for image in images[:5]]
    created = call(key, "POST", "/agents", {
        "name": name,
        "prompt": prompt,
        "model": {"id": MODEL, "params": [
            {"id": "effort", "value": "low"},
            {"id": "fast", "value": "true"},
        ]},
    })
    agent_id = created["agent"]["id"]
    run_id = created["run"]["id"]
    try:
        deadline = time.time() + 240
        while time.time() < deadline:
            run = call(key, "GET", f"/agents/{agent_id}/runs/{run_id}")
            status = run.get("status")
            if status == "FINISHED":
                return run.get("result") or "", {"provider": "grok", "model": MODEL, "agent": agent_id,
                                                 "run": run_id, "durationMs": run.get("durationMs")}
            if status in {"ERROR", "CANCELLED", "EXPIRED"}:
                raise ValueError(f"Cursor run {status}.")
            time.sleep(3)
        raise ValueError("Cursor run timed out.")
    finally:
        try:
            call(key, "POST", f"/agents/{agent_id}/archive")
        except ValueError:
            pass


def run_ollama_prompt(text, images=None, model=None, timeout=120, json_mode=False):
    """Call a local Ollama vision/chat model via pure-stdlib HTTP (zero API quota)."""
    model = model or ollama_model()
    msg = {"role": "user", "content": str(text)}
    if images:
        msg["images"] = [base64.b64encode(im).decode("ascii") for im in images[:5]]
    payload = {
        "model": model,
        "messages": [msg],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 256},
    }
    if json_mode:
        payload["format"] = "json"
    encoded = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        ollama_url(),
        data=encoded,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read() or b"{}")
    except HTTPError as exc:
        detail = exc.read()[:240].decode("utf-8", "replace")
        raise ValueError(f"Ollama ({exc.code}): {detail}") from exc
    except (TimeoutError, OSError, URLError) as exc:
        raise ValueError(f"Ollama request failed: {exc}") from exc
    if data.get("error"):
        raise ValueError(f"Ollama error: {data['error']}")
    content = str(((data.get("message") or {}).get("content")) or "")
    return content, {
        "provider": "ollama",
        "model": model,
        "eval_count": data.get("eval_count"),
        "total_duration_ms": round(float(data.get("total_duration") or 0) / 1e6, 1),
    }


def run_prompt(text, images=None, name="AnimeEditor brief"):
    prov = provider()
    if prov == "ollama":
        return run_ollama_prompt(text, images=images, model=ollama_model())
    if prov == "gemini":
        return run_gemini_prompt(text, images=images, model=gemini_model())
    if grok_api_key():
        return _run_grok_prompt(text, images=images, name=name)
    raise ValueError("Add gemini_api_key (or grok_api_key), or set DIRECTOR_PROVIDER=ollama.")


def _norm_tag(tag):
    return _TAG_CLEAN.sub("_", str(tag or "").strip().lower()).strip("_")[:40]


def _norm_tags(items):
    if isinstance(items, str):
        items = re.split(r"[,;/]+", items)
    if not isinstance(items, (list, tuple, set)):
        return []
    seen = set()
    out = []
    for item in items:
        clean = _norm_tag(item)
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def _clamp(value, low, high):
    return max(low, min(high, value))


def _norm_motifs(items, limit=6):
    return _norm_tags(items)[:limit]


def _norm_camera_axis(value, default="static"):
    clean = _norm_tag(value)
    return clean if clean in _CAMERA_AXIS_SET else default


def _norm_portal_hint(value, default="none"):
    clean = _norm_tag(value)
    return clean if clean in _PORTAL_HINT_SET else default


def _norm_apex_t(raw_apex, t, end):
    lo = float(t)
    hi = max(lo, float(end))
    if raw_apex is not None:
        try:
            val = float(raw_apex)
            if math.isfinite(val):
                return round(_clamp(val, lo, hi), 2)
        except (TypeError, ValueError):
            pass
    return round((lo + hi) * 0.5, 2)


def validate_treatment(data):
    """Validate optional director treatment JSON; return cleaned dict or None."""
    if not isinstance(data, dict) or not data:
        return None
    out = {}
    look = _norm_tag(data.get("look"))
    if look in TREATMENT_LOOKS:
        out["look"] = look
    framing = _norm_tag(data.get("framing"))
    if framing in TREATMENT_FRAMINGS:
        out["framing"] = framing
    velocity = _norm_tag(data.get("velocity_style"))
    if velocity in TREATMENT_VELOCITY_STYLES:
        out["velocity_style"] = velocity
    rig = _norm_tag(data.get("camera_rig"))
    if rig in TREATMENT_CAMERA_RIGS:
        out["camera_rig"] = rig

    raw_pieces = data.get("set_pieces")
    if isinstance(raw_pieces, (list, tuple)):
        pieces = []
        for item in raw_pieces:
            if not isinstance(item, dict):
                continue
            kind = _norm_tag(item.get("kind"))
            if kind not in SET_PIECE_KINDS:
                continue
            piece = {"kind": kind}
            for key in ("moment_key", "from_moment", "to_moment"):
                val = str(item.get(key) or "").strip()[:48]
                if val:
                    piece[key] = val
            for key in ("at_time", "target_beat"):
                raw_num = item.get(key)
                if raw_num is not None and not isinstance(raw_num, bool):
                    try:
                        num = float(raw_num)
                        if math.isfinite(num) and num >= 0.0:
                            piece[key] = round(num, 2)
                    except (TypeError, ValueError):
                        pass
            why = str(item.get("why") or "").strip()[:200]
            if why:
                piece["why"] = why
            pieces.append(piece)
            if len(pieces) >= 16:
                break
        if pieces:
            out["set_pieces"] = pieces

    raw_choreo = data.get("act_choreography")
    if isinstance(raw_choreo, (list, tuple)):
        choreo = []
        for item in raw_choreo:
            if not isinstance(item, dict):
                continue
            raw_act = item.get("act")
            if isinstance(raw_act, bool) or raw_act is None:
                continue
            try:
                act_idx = int(raw_act)
            except (TypeError, ValueError):
                continue
            if act_idx < 0:
                continue
            entry = {"act": act_idx}
            transitions = _norm_tags(item.get("transitions"))[:6]
            if transitions:
                entry["transitions"] = transitions
            speed_feel = _norm_tag(item.get("speed_feel"))[:32]
            if speed_feel:
                entry["speed_feel"] = speed_feel
            choreo.append(entry)
            if len(choreo) >= 16:
                break
        if choreo:
            out["act_choreography"] = choreo

    return out or None


def watch_prompt(labels):
    motif_list = ", ".join(MOTIF_VOCAB)
    axis_list = "|".join(CAMERA_AXES)
    portal_list = "|".join(PORTAL_HINTS)
    return {
        "task": (
            "Return ONLY JSON: {clips:[{clip:number, part?:number, about:string, cast:string, "
            "moments:[{from_idx:int, to_idx:int, t:seconds, end:seconds, apex_t:seconds, action:string, "
            "mood:string, tags:[string], motifs:[string], "
            f"camera_axis:'{axis_list}', portal_hint:'{portal_list}', "
            "role:'establishing'|'setup'|'build'|'climax'|'payoff'|'breather', "
            "importance:0-1, intensity:0-1}]}]}"
        ),
        "rules": [
            "Do not edit files, run commands, or use tools. Reply with JSON only.",
            "Each attached image is a contact sheet for one clip (or one part of a long clip). Tiles are separated by thin white borders, read left to right, then top to bottom.",
            "Match each tile using its idx, tile (R#C#), t, shot_start, and shot_end in clips[].frames. Echo part when present.",
            "This is a genre-agnostic AMV logger. Log EVERY distinct beat: romance/intimacy, emotion, character/establishing, scenery, AND action/violence.",
            "Use exact lowercase snake_case tags when visible — romance/intimacy: kiss, hug, embrace, hand_holding, eye_contact, blush, leaning_in, couple; emotion: smiling, crying, comforting, longing; character/establishing: portrait, close_up, walking, talking, talking_head, screaming_reaction, establishing, scenery; action/violence: gun, shooting, violence, blood, fighting, sword, explosion, chase, impact, dynamic_camera, energy_orb, debris_cubes, sakuga_burst.",
            "Always set from_idx and to_idx to the first and last tile idx covered by each moment, along with t, end, and apex_t (exact peak seconds inside [t, end], e.g. lips touching or fist connecting).",
            f"motifs is up to 6 lowercase snake_case visual motifs from: {motif_list}.",
            f"camera_axis is one of: {axis_list}. portal_hint is one of: {portal_list} (dark_cavity for open mouth/dark void/eyehole zoom-in, bright_blast for white flash/beam/explosion, foreground_wipe for silhouette pass-by, double_exposure_friendly for clean portrait/scenery blend).",
            "about is one concise sentence summarizing the whole clip (or part). cast names who is on screen if visible.",
            "CRITICAL: importance measures emotional/narrative/iconic significance (0 to 1). A kiss, embrace, or tearful smile is 0.90-1.0 even with ZERO motion! A generic establishing walk is 0.30-0.50.",
            "intensity measures kinetic/physical action energy (0 to 1). Reserve 0.75-1.0 for genuine physical/camera/effects action (sakuga_burst, dynamic_camera, energy_orb, debris_cubes, gunfire, explosion). Score talking_head and screaming_reaction with low intensity (0.15-0.35) even if the face shakes or flashes; a kiss or quiet stare is 0.15-0.30.",
            "mood is one concise word such as romantic, intimate, tender, warm, calm, nostalgic, longing, sad, joyful, dramatic, tense, violent, or energetic.",
            "role is establishing for scenery/intro shots, setup for waiting/approaching/talking, build for rising tension or lean-in, climax for the peak emotional or action moment (e.g. kiss, confession, finishing blow), payoff for impact/landing/reaction, breather for quiet calm aftermath.",
            "Do NOT skip calm or still romantic moments. Never merge a kiss or hug into a neighboring action shot.",
        ],
        "clips": labels,
    }


def see_clips(images, labels):
    text, _ = run_prompt(
        "You are a genre-agnostic AMV clip logger. Watch the contact sheets and log every romantic, emotional, establishing, and action moment accurately.\n"
        + json.dumps(watch_prompt(labels), separators=(",", ":")),
        images=images, name="AnimeEditor clip watch")
    return text


def _summarize_tracks(tracks):
    summary = []
    for idx, track in enumerate(tracks or [], 1):
        cnum = int(track.get("clip") or idx)
        moments = []
        for m_i, m in enumerate(track.get("moments") or [], 1):
            mid = str(m.get("id") or f"m{m_i}")
            mt = round(float(m.get("t") or 0), 2)
            mend = round(float(m.get("end") or 0), 2)
            moments.append({
                "key": f"c{cnum}:{mid}",
                "t": mt,
                "end": mend,
                "apex_t": _norm_apex_t(m.get("apex_t"), mt, mend),
                "action": str(m.get("action") or "")[:160],
                "mood": str(m.get("mood") or "neutral"),
                "tags": list(m.get("tags") or []),
                "motifs": _norm_motifs(m.get("motifs")),
                "camera_axis": _norm_camera_axis(m.get("camera_axis"), "static"),
                "portal_hint": _norm_portal_hint(m.get("portal_hint"), "none"),
                "role": str(m.get("role") or "build"),
                "importance": round(float(m.get("importance") or 0.5), 2),
                "intensity": round(float(m.get("intensity") or 0.5), 2),
            })
        item = {
            "clip": cnum,
            "seconds": round(float(track.get("seconds") or 0), 2),
            "about": str(track.get("about") or "")[:240],
            "cast": str(track.get("cast") or "")[:120],
            "moments": moments,
        }
        portals = (track.get("card") or {}).get("portals")
        if isinstance(portals, (list, tuple)) and portals:
            item["portals"] = list(portals)[:20]
        summary.append(item)
    return summary


def brief_prompt(note, tracks, phrases, climax, style="flow"):
    slim_phrases = []
    for idx, ph in enumerate(phrases or []):
        slim_phrases.append({
            "idx": idx,
            "start": round(float(ph.get("start") or 0), 2),
            "end": round(float(ph.get("end") or 0), 2),
            "energy": round(float(ph.get("energy") or 0), 3),
            "is_drop": bool(ph.get("is_drop")),
            "label": str(ph.get("label") or ph.get("name") or ""),
        })
    return {
        "director_note": clean_note(note),
        "style": style if style in STYLE_NOTES else "flow",
        "climax": climax or {},
        "phrases": slim_phrases,
        "clips": _summarize_tracks(tracks),
        "task": (
            "Return ONLY JSON with keys: {"
            "tone:string, pacing:'emotional'|'balanced'|'kinetic', "
            "prefer_tags:[string], avoid_tags:[string], "
            "allow_avoid_in_opening:boolean, max_avoid_ratio:0-1, "
            "climax:{start:sec, end:sec, peak_at:sec, target:string}, "
            "acts:[{start:sec, end:sec, goal:string, want_moods:[string], want_tags:[string], "
            "allow_avoid:boolean, prefer_moments:[string], must_include:[string], anchor_at:sec|null}], "
            "moment_scores:{'cX:mY':{fit:-1..1, role:string, why:string}}, "
            "missing_anchor:{query:string, suspect_clips:[int]}|null, "
            "treatment?:{look:'cyberpunk_neon'|'cinema_halation'|'dark_trance'|'dream_romance'|'ember'|'ink'|'heat'|'night'|'bloom', "
            "framing:'auto'|'full'|'cinema_235'|'dynamic', "
            "velocity_style:'expressive_u_curve'|'dramatic_slowmo'|'kinetic_burst'|'balanced', "
            "camera_rig:'handheld_drift'|'beat_breathe'|'locked', "
            "set_pieces:[{kind:'luma_portal_dark'|'luma_portal_bright'|'double_exposure_bridge'|'motif_montage'|'apex_beat_lock'|'breath_before_drop'|'metaphor_insert', "
            "moment_key?:string, from_moment?:string, to_moment?:string, at_time?:sec, target_beat?:sec, why?:string}], "
            "act_choreography:[{act:int, transitions:[string], speed_feel:string}]}}"
        ),
        "rules": [
            "Do not edit files, run commands, or use tools. Reply with JSON only.",
            "Plan a cohesive narrative arc across the song phrases using ONLY the moment keys listed in clips[].moments[].key.",
            "If the director asks for a romantic or emotional edit (especially with a climax like a kiss), put shooting, gun, violence, blood, and fighting in avoid_tags.",
            "Set allow_avoid_in_opening: true with a low max_avoid_ratio (~0.15) ONLY if brief character establishment using an action clip makes narrative sense; otherwise set allow_avoid_in_opening: false and max_avoid_ratio: 0.0.",
            "Set pacing to 'emotional' for romantic/tender/sad edits, 'kinetic' for action/hype edits, or 'balanced' otherwise.",
            "Reserve the best climax moment key(s) in the climax act's must_include list with anchor_at equal to climax.peak_at so the climax shot is NOT wasted early.",
            "Score every relevant moment in moment_scores with fit from -1.0 (off-theme/violent in romantic edit) to +1.0 (iconic on-theme).",
            "Optionally include a treatment object specifying look, framing, velocity_style, camera_rig, set_pieces (using portal_hint, motifs, apex_t, and clip portals), and act_choreography.",
            "CRITICAL: If the director explicitly requests a specific anchor moment (e.g., 'kiss') that does NOT appear in ANY logged moment yet, populate missing_anchor with {query: 'kiss', suspect_clips: [top 1-2 clip numbers most likely to contain it]}. Otherwise set missing_anchor to null.",
        ],
    }


def _validate_brief(data, climax, model_name="grok"):
    data = data if isinstance(data, dict) else {}
    pacing = str(data.get("pacing") or "balanced").strip().lower()
    if pacing not in {"emotional", "balanced", "kinetic"}:
        pacing = "balanced"
    tone = _norm_tag(data.get("tone")) or "balanced"
    allow_open = bool(data.get("allow_avoid_in_opening", False))
    try:
        max_avoid = _clamp(float(data.get("max_avoid_ratio", 0.15 if allow_open else 0.0)), 0.0, 1.0)
    except (TypeError, ValueError):
        max_avoid = 0.15 if allow_open else 0.0

    raw_climax = data.get("climax") if isinstance(data.get("climax"), dict) else {}
    base_climax = climax if isinstance(climax, dict) else {}
    merged_climax = {
        "start": round(float(raw_climax.get("start", base_climax.get("start", 0.0)) or 0.0), 2),
        "end": round(float(raw_climax.get("end", base_climax.get("end", 0.0)) or 0.0), 2),
        "peak_at": round(float(raw_climax.get("peak_at", base_climax.get("peak_at", 0.0)) or 0.0), 2),
    }
    if base_climax.get("phrase_index") is not None:
        merged_climax["phrase_index"] = base_climax["phrase_index"]
    if raw_climax.get("target"):
        merged_climax["target"] = str(raw_climax["target"])[:120]

    acts = []
    for raw_act in data.get("acts") or []:
        if not isinstance(raw_act, dict):
            continue
        try:
            astart = round(float(raw_act.get("start", 0.0) or 0.0), 2)
            aend = round(float(raw_act.get("end", astart) or astart), 2)
        except (TypeError, ValueError):
            continue
        anchor_raw = raw_act.get("anchor_at")
        anchor_at = None
        if anchor_raw is not None:
            try:
                anchor_at = round(float(anchor_raw), 2)
            except (TypeError, ValueError):
                anchor_at = None
        acts.append({
            "start": astart,
            "end": aend,
            "goal": str(raw_act.get("goal") or "")[:200],
            "want_moods": _norm_tags(raw_act.get("want_moods")),
            "want_tags": _norm_tags(raw_act.get("want_tags")),
            "allow_avoid": bool(raw_act.get("allow_avoid", False)),
            "prefer_moments": [str(k).strip() for k in (raw_act.get("prefer_moments") or []) if str(k).strip()],
            "must_include": [str(k).strip() for k in (raw_act.get("must_include") or []) if str(k).strip()],
            "anchor_at": anchor_at,
        })

    moment_scores = {}
    for key, val in (data.get("moment_scores") or {}).items():
        if not isinstance(val, dict):
            continue
        try:
            fit = round(_clamp(float(val.get("fit", 0.0) or 0.0), -1.0, 1.0), 3)
        except (TypeError, ValueError):
            fit = 0.0
        moment_scores[str(key).strip()] = {
            "fit": fit,
            "role": str(val.get("role") or "build")[:32],
            "why": str(val.get("why") or "")[:160],
        }

    missing = None
    raw_missing = data.get("missing_anchor")
    if isinstance(raw_missing, dict) and str(raw_missing.get("query") or "").strip():
        suspects = []
        for item in raw_missing.get("suspect_clips") or []:
            try:
                cnum = int(item)
            except (TypeError, ValueError):
                continue
            if cnum >= 1 and cnum not in suspects:
                suspects.append(cnum)
            if len(suspects) >= 2:
                break
        if suspects:
            missing = {"query": str(raw_missing["query"]).strip()[:120], "suspect_clips": suspects}

    return {
        "tone": tone,
        "pacing": pacing,
        "prefer_tags": _norm_tags(data.get("prefer_tags")),
        "avoid_tags": _norm_tags(data.get("avoid_tags")),
        "allow_avoid_in_opening": allow_open,
        "max_avoid_ratio": round(max_avoid, 3),
        "climax": merged_climax,
        "acts": acts,
        "moment_scores": moment_scores,
        "missing_anchor": missing,
        "treatment": validate_treatment(data.get("treatment")),
        "source": model_name,
    }


def plan_brief(note, tracks, phrases, climax, style="flow"):
    """Single text-only call producing the structured narrative/semantic brief."""
    payload = brief_prompt(note, tracks, phrases, climax, style=style)
    raw, usage = run_prompt(
        "You are an AMV story director. Read the user prompt, song phrases, and clip moment logs, then return a structured editing brief JSON.\n"
        + json.dumps(payload, separators=(",", ":")),
        images=None, name="AnimeEditor brief")
    data = read_json(raw) or {}
    brief = _validate_brief(data, climax, model_name=usage.get("model", "grok"))
    return brief, usage, raw


def find_moment_prompt(query, labels):
    motif_list = ", ".join(MOTIF_VOCAB)
    axis_list = "|".join(CAMERA_AXES)
    portal_list = "|".join(PORTAL_HINTS)
    return {
        "query": str(query or "").strip()[:120],
        "task": (
            "Return ONLY JSON: {hits:[{clip:number, from_idx:int, to_idx:int, t:seconds, end:seconds, "
            "apex_t:seconds, action:string, mood:string, tags:[string], motifs:[string], "
            f"camera_axis:'{axis_list}', portal_hint:'{portal_list}', "
            "role:'climax'|'payoff'|'build'|'setup', importance:0-1, intensity:0-1}]}"
        ),
        "rules": [
            "Do not edit files, run commands, or use tools. Reply with JSON only.",
            "Each attached image is a fine-grained contact sheet for one suspect clip. Tiles have thin white borders, read left to right, top to bottom.",
            "Find the exact moment matching query (for example a kiss, hug, or specific action). Do not guess if it is genuinely absent — return hits:[] instead.",
            "Set from_idx and to_idx to the exact first and last tile idx where the moment occurs, using clips[].frames for timestamps.",
            "Set apex_t to the exact peak seconds inside [t, end] (e.g. exact frame lips touch or fist connects).",
            f"Include up to 6 lowercase snake_case motifs from: {motif_list}.",
            f"camera_axis is one of: {axis_list}. portal_hint is one of: {portal_list}.",
            "For an iconic requested moment (like a kiss), set importance to 0.95-1.0 and intensity according to actual motion (e.g., 0.25 for a kiss).",
            "Include lowercase snake_case tags describing what is visible (e.g. kiss, embrace, close_up, couple).",
        ],
        "clips": labels,
    }


def find_moment(images, query, labels):
    """Targeted vision call to pinpoint exact start/end frames of a requested moment."""
    raw, usage = run_prompt(
        "You are an AMV moment scout. Locate the exact requested moment on the attached fine-grained contact sheets.\n"
        + json.dumps(find_moment_prompt(query, labels), separators=(",", ":")),
        images=images, name="AnimeEditor moment search")
    data = read_json(raw) or {}
    raw_hits = data.get("hits") or data.get("moments") or []
    hits = []
    for item in raw_hits:
        if not isinstance(item, dict):
            continue
        try:
            cnum = int(item.get("clip"))
            t = round(float(item.get("t", 0.0) or 0.0), 2)
            end = round(float(item.get("end", t + 0.5) or (t + 0.5)), 2)
        except (TypeError, ValueError):
            continue
        if end < t:
            end = t
        apex_t = _norm_apex_t(item.get("apex_t"), t, end)
        hit = {
            "clip": cnum,
            "t": t,
            "end": end,
            "apex_t": apex_t,
            "action": str(item.get("action") or query)[:200],
            "mood": _norm_tag(item.get("mood")) or "intimate",
            "tags": _norm_tags(item.get("tags")),
            "motifs": _norm_motifs(item.get("motifs")),
            "camera_axis": _norm_camera_axis(item.get("camera_axis"), "static"),
            "portal_hint": _norm_portal_hint(item.get("portal_hint"), "none"),
            "role": _norm_tag(item.get("role")) or "climax",
            "importance": round(_clamp(float(item.get("importance", 0.95) or 0.95), 0.0, 1.0), 2),
            "intensity": round(_clamp(float(item.get("intensity", 0.3) or 0.3), 0.0, 1.0), 2),
        }
        if item.get("from_idx") is not None:
            try:
                hit["from_idx"] = int(item["from_idx"])
            except (TypeError, ValueError):
                pass
        if item.get("to_idx") is not None:
            try:
                hit["to_idx"] = int(item["to_idx"])
            except (TypeError, ValueError):
                pass
        hits.append(hit)
    return hits, usage, raw


# What the house edits actually do. Short on purpose, so it primes the cut without a rulebook.
INSPIRATION = (
    "Hard-cut when a shape continues: an eye into an eye, a slash into a slash. "
    "When the frames do not match, a short directional blur creates the speed. "
    "A left-to-right smear into a body traveling right-to-left still reads as velocity. "
    "Hold a shot so the action can finish. A kick is a bonus, not a reason to chop the motion."
)


def clean_note(text):
    return " ".join(str(text or "").split())[:800]


def read_json(text):
    start, end = str(text or "").find("{"), str(text or "").rfind("}")
    if start < 0 or end < start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def sequence_payload(sequences, note="", style="flow", brief=None):
    slim = []
    for index, sequence in enumerate(sequences or []):
        cuts = []
        for shot in sequence.get("plan") or []:
            excerpt = shot.get("excerpt") or {}
            cut = {
                "clip": excerpt.get("clip"),
                "in": excerpt.get("start"),
                "out": round(float(excerpt.get("start") or 0) + float(excerpt.get("dur") or 0), 2),
                "at": shot.get("start"),
                "until": shot.get("end"),
                "phase": excerpt.get("phase") or shot.get("phase") or "",
                "flow": shot.get("flow"),
                "beat": shot.get("beat"),
                "preset": shot.get("preset") or shot.get("transition") or "cut",
                "reason": str(shot.get("reason") or "")[:180],
            }
            moment_text = shot.get("moment_action") or shot.get("moment")
            if moment_text:
                cut["moment"] = str(moment_text)[:120]
            if shot.get("mood"):
                cut["mood"] = str(shot["mood"])[:40]
            if shot.get("semantic_fit") is not None:
                cut["semantic_fit"] = shot["semantic_fit"]
            if shot.get("anchor"):
                cut["anchor"] = True
            cuts.append(cut)
        slim.append({"sequence": index, "cost": sequence.get("cost"), "cuts": cuts})

    rules = [
        "Reply with JSON only. Do not edit files or run commands.",
        "Pick a sequence index. Do not invent clips or timestamps.",
        "Flow comes first. A kick or a drop is a bonus. Skip weak beats so a strong action can finish.",
        "Choose the sequence that holds a moving shot instead of chopping it onto a weak beat.",
        "A hard cut is the right join when the frames do not flow.",
    ]
    payload = {
        "assignment": clean_note(note) or "Cut one flowing sequence from these candidates.",
        "inspiration": INSPIRATION,
        "task": "Return ONLY JSON: {sequence:number, why:string}. sequence is an index from the list.",
        "rules": rules,
        "style": style if style in STYLE_NOTES else "flow",
        "sequences": slim,
    }
    if isinstance(brief, dict) and brief:
        payload["brief"] = {
            "tone": brief.get("tone"),
            "pacing": brief.get("pacing"),
            "climax": brief.get("climax"),
            "prefer_tags": brief.get("prefer_tags") or [],
            "avoid_tags": brief.get("avoid_tags") or [],
            "acts": [
                {"start": a.get("start"), "end": a.get("end"), "goal": a.get("goal")}
                for a in (brief.get("acts") or [])
            ],
        }
        rules.append("Balance smooth visual flow WITH strict adherence to the brief's tone, avoided tags, and climax anchor.")
    return payload


def pick_sequence(sequences, note="", style="flow", images=None, brief=None):
    """The director chooses among ranked sequences. Frame times stay in the sequence."""
    payload = sequence_payload(sequences, note, style, brief=brief)
    raw, usage = run_prompt(
        "You are the editor. Pick the sequence whose motion flows and fits the director's brief.\n"
        + json.dumps(payload, separators=(",", ":")),
        images=images, name="AnimeEditor sequence")
    data = read_json(raw) or {}
    try:
        index = int(data.get("sequence", 0))
    except (TypeError, ValueError):
        index = 0
    why = str(data.get("why") or "")[:240]
    return index, why, usage, raw


def judge_prompt(plan, issues):
    return {
        "task": (
            "Return ONLY JSON: {ok:boolean, issues:[{at:seconds, kind:string, detail:string}], "
            "repair:boolean}"
        ),
        "rules": [
            "Do not edit files, run commands, or use tools. Reply with JSON only.",
            "You are watching the finished AMV. The attached image is a contact sheet of frames sampled across the cut.",
            "Flag a join that stays inside the same source clip, a transition with no new shot, repeated footage, a fully black picture, or a cut that makes no story sense.",
            "Cinema letterbox bars at the top and bottom are intentional. Do not treat those bars as black frames.",
            "repair is true when any of those problems are visible.",
        ],
        "plan": plan,
        "local_issues": issues,
    }


def judge_cut(images, plan, issues):
    text, usage = run_prompt(
        "You are an AMV judge. Watch the finished cut and list what is broken.\n"
        + json.dumps(judge_prompt(plan, issues), separators=(",", ":")),
        images=images, name="AnimeEditor judge")
    return text, usage
