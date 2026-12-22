"""Cursor chat brain. The model returns a short creative brief; local tools cut the edit."""
import base64
import json
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .looks import STYLE_NOTES

ROOT = Path(__file__).resolve().parents[2]
API = "https://api.cursor.com/v1"
# grok-4.6 is the stronger editor on this Cursor account without jumping to 4.7.
MODEL = "grok-4.6"


def api_key():
    path = ROOT / ".env"
    if not path.is_file():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("grok_api_key="):
            return line.split("=", 1)[1].strip().strip("\"'")
    return ""


def call(key, method, path, payload=None):
    request = Request(
        API + path,
        data=None if payload is None else json.dumps(payload).encode(),
        method=method,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=120) as response:
            return json.loads(response.read() or b"{}")
    except HTTPError as exc:
        detail = exc.read()[:240].decode("utf-8", "replace")
        raise ValueError(f"Cursor ({exc.code}): {detail}") from exc


def run_prompt(text, images=None, name="AnimeEditor brief"):
    key = api_key()
    if not key:
        raise ValueError("Add grok_api_key to .env.")
    prompt = {"text": text}
    if images:
        prompt["images"] = [{"data": base64.b64encode(image).decode("ascii"), "mimeType": "image/jpeg"}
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
                return run.get("result") or "", {"model": MODEL, "agent": agent_id, "run": run_id,
                                                 "durationMs": run.get("durationMs")}
            if status in {"ERROR", "CANCELLED", "EXPIRED"}:
                raise ValueError(f"Cursor run {status}.")
            time.sleep(3)
        raise ValueError("Cursor run timed out.")
    finally:
        try:
            call(key, "POST", f"/agents/{agent_id}/archive")
        except ValueError:
            pass


def watch_prompt(labels):
    return {
        "task": (
            "Return ONLY JSON: {clips:[{clip:number, about:string, cast:string, "
            "moments:[{t:seconds, end:seconds, action:string, role:'setup'|'build'|'payoff', intensity:0-1}]}]}"
        ),
        "rules": [
            "Do not edit files, run commands, or use tools. Reply with JSON only.",
            "Each attached image is a contact sheet for one clip, frames left to right, then top to bottom.",
            "The frames are cut-handle candidates, not evenly spaced stills. Read them in order.",
            "Read the frames in order. Describe what the character is doing, not color or crop.",
            "about is one sentence for the whole clip. cast names who is on screen if visible.",
            "moments must cover the clip with contiguous time ranges using the given sample times.",
            "Name the animation technique when it is obvious: chase, slash, impact, clash, hold, camera, or effects.",
            "Name the screen direction in action when the body or camera travels: left, right, toward camera, or away.",
            "role is setup for waiting, staring, drawing a weapon, or approaching; build for charging, swinging, or chasing; payoff for impact, clash, landing, or explosion.",
            "intensity is how hard the action hits, from 0 still to 1 maximum impact.",
        ],
        "clips": labels,
    }


def see_clips(images, labels):
    text, _ = run_prompt(
        "You are an AMV clip logger. Watch the contact sheets and log the action.\n"
        + json.dumps(watch_prompt(labels), separators=(",", ":")),
        images=images, name="AnimeEditor clip watch")
    return text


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


def sequence_payload(sequences, note="", style="flow"):
    slim = []
    for index, sequence in enumerate(sequences or []):
        cuts = []
        for shot in sequence.get("plan") or []:
            excerpt = shot.get("excerpt") or {}
            cuts.append({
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
            })
        slim.append({"sequence": index, "cost": sequence.get("cost"), "cuts": cuts})
    return {
        "assignment": clean_note(note) or "Cut one flowing sequence from these candidates.",
        "inspiration": INSPIRATION,
        "task": "Return ONLY JSON: {sequence:number, why:string}. sequence is an index from the list.",
        "rules": [
            "Reply with JSON only. Do not edit files or run commands.",
            "Pick a sequence index. Do not invent clips or timestamps.",
            "Flow comes first. A kick or a drop is a bonus. Skip weak beats so a strong action can finish.",
            "Choose the sequence that holds a moving shot instead of chopping it onto a weak beat.",
            "A hard cut is the right join when the frames do not flow.",
        ],
        "style": style if style in STYLE_NOTES else "flow",
        "sequences": slim,
    }


def pick_sequence(sequences, note="", style="flow", images=None):
    """The director chooses among ranked sequences. Frame times stay in the sequence."""
    payload = sequence_payload(sequences, note, style)
    raw, usage = run_prompt(
        "You are the editor. Pick the sequence whose motion flows. The beat is only a bonus.\n"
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
            "Flag a join that stays inside the same source clip, a transition with no new shot, repeated footage, black frames, or a cut that makes no story sense.",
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
