"""Cursor chat brain. The model returns a short creative brief; local tools cut the edit."""
import json
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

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
        with urlopen(request, timeout=60) as response:
            return json.loads(response.read() or b"{}")
    except HTTPError as exc:
        detail = exc.read()[:240].decode("utf-8", "replace")
        raise ValueError(f"Cursor ({exc.code}): {detail}") from exc


def brief(clips, pairs, beats, duration=60, start=0):
    key = api_key()
    if not key:
        raise ValueError("Add grok_api_key to .env.")
    prompt = {
        "task": (
            "Return ONLY JSON: "
            "{arc:[{phase:'setup'|'build'|'payoff',clips:[clip numbers],why:string}],"
            "order:[clip numbers],"
            "flow:[{from:clip,to:clip,continue:'left-to-right'|'right-to-left'|'upward'|'downward'|'holds'|'impact'}],"
            "note:string}"
        ),
        "rules": [
            "Do not edit files, run commands, or use tools. Reply with JSON only.",
            "You are the director. Plan story and clip-to-clip action. Do not choose transitions, flashes, zooms, or effects.",
            "Build a clear narrative arc of setup -> build -> payoff mini-stories instead of scrambling related clips.",
            "Keep causal order within a scene: tension, wind-up, or approach (setup/build) must come BEFORE explosion, clash, or resolution (payoff).",
            "Match the action across joins. If a clip exits left-to-right, the next clip should enter left-to-right so the movement continues.",
            "Carry a direction through a few clips, then land on a clip marked impact or a payoff beat.",
            "Prefer matching camera angle and shot scale when the action continues; change them when the story turns.",
            "Use clip names/numbers as chronological clues when clips come from the same episode or sequence.",
            "Read each clip description for shot scale, camera angle, subject side, enter/exit direction, and camera move.",
            "order is the full clip sequence following your arc from opening setup to climax payoff and closing.",
            "flow lists the intended action joins in that order. continue is the screen direction that should survive the cut.",
            "Time payoff clips to land on strong_beats; use setup/build clips leading into them.",
            "Ride a moving shot instead of cutting away early.",
        ],
        "duration": duration,
        "clips": clips,
        "best_flow": pairs[:8],
        "strong_beats": [round(t - start, 2) for t, _, accent in beats
                         if start <= t < start + duration and accent >= 0.75][:12],
    }
    created = call(key, "POST", "/agents", {
        "name": "AnimeEditor brief",
        "prompt": {"text": "You are a concise AMV editor.\n" + json.dumps(prompt, separators=(",", ":"))},
        "model": {"id": MODEL, "params": [
            {"id": "effort", "value": "low"},
            {"id": "fast", "value": "true"},
        ]},
    })
    agent_id = created["agent"]["id"]
    run_id = created["run"]["id"]
    try:
        deadline = time.time() + 180
        while time.time() < deadline:
            run = call(key, "GET", f"/agents/{agent_id}/runs/{run_id}")
            status = run.get("status")
            if status == "FINISHED":
                text = run.get("result") or ""
                return text, {"model": MODEL, "agent": agent_id, "run": run_id,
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
