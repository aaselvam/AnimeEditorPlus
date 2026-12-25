"use strict";

const $ = id => document.getElementById(id);
const config = document.documentElement.dataset;
const tools = config.tools === "yes";
const clips = new Map();
const collapsedFolders = new Set();
let busy = false, track = null, buffer = null, bars = [];
let duration = 30, start = 0, context, playing, playTime = 0, automaticStart = true;
let pendingDelete = [];
let lengthConfirmed = false, lockedDuration = 30, playhead = 0, playFrom = 0;
let userCuts = [], marking = false, waveDrag = null, zoomed = false;
let generatedEdits = [], interpCacheInfo = {count: 0, size_bytes: 0}, pendingEditDelete = null;
let subclipCatalog = [], subclipSummary = {total: 0, unique_flow_pool: 0, vitb16_count: 0, siglip_count: 0};
let activeSubclipRange = null;
let activeView = "editor";
const MARGIN = 2, MARGIN_STEP = 0.1;

/* ---------- Theme (Dark / Light) ---------- */
function applyTheme(theme) {
  const mode = theme === "light" ? "light" : "dark";
  if (document.documentElement.dataset) document.documentElement.dataset.theme = mode;
  if (typeof document.documentElement.setAttribute === "function") {
    document.documentElement.setAttribute("data-theme", mode);
  }
  const btn = $("themeToggle");
  if (btn) {
    const use = btn.querySelector("use");
    if (use) use.setAttribute("href", mode === "dark" ? "#sun" : "#moon");
  }
  if ($("themeLabel")) $("themeLabel").textContent = mode === "dark" ? "Light" : "Dark";
  try {
    if (typeof localStorage !== "undefined") localStorage.setItem("aep-theme", mode);
  } catch {}
}

(function initTheme() {
  let saved = "dark";
  try {
    if (typeof localStorage !== "undefined") {
      saved = localStorage.getItem("aep-theme") || "dark";
    }
  } catch {}
  applyTheme(saved);
})();

$("themeToggle").onclick = () => {
  const current = document.documentElement.dataset?.theme || "dark";
  applyTheme(current === "dark" ? "light" : "dark");
};

/* ---------- View Switcher (Editor / Sub-clips / Generated Edits) ---------- */
function setView(view) {
  activeView = (view === "edits" || view === "subclips") ? view : "editor";
  $("editorView").hidden = activeView !== "editor";
  $("subclipsView").hidden = activeView !== "subclips";
  $("editsView").hidden = activeView !== "edits";
  $("tabEditor").classList.toggle("active", activeView === "editor");
  $("tabSubclips").classList.toggle("active", activeView === "subclips");
  $("tabEdits").classList.toggle("active", activeView === "edits");
  $("tabEditor").setAttribute("aria-selected", activeView === "editor" ? "true" : "false");
  $("tabSubclips").setAttribute("aria-selected", activeView === "subclips" ? "true" : "false");
  $("tabEdits").setAttribute("aria-selected", activeView === "edits" ? "true" : "false");
  if (activeView === "edits") loadEdits();
  else if (activeView === "subclips") loadSubclips();
  else draw();
}
$("tabEditor").onclick = () => setView("editor");
$("tabSubclips").onclick = () => setView("subclips");
$("tabEdits").onclick = () => setView("edits");

/* ---------- API Helpers ---------- */
async function api(route, data, headers = {}) {
  const binary = data instanceof Blob || ArrayBuffer.isView(data);
  const response = await fetch(route, {
    method: "POST", headers: {"X-Session": config.session, ...headers},
    body: binary ? data : JSON.stringify(data)
  }).catch(() => { throw Error("Connection lost. Check that the launcher is still open."); });
  if (!response.headers.get("Content-Type")?.includes("application/json")) {
    throw Error("The local service stopped responding. Restart the launcher.");
  }
  const result = await response.json();
  if (!response.ok) throw Error(result.error);
  return result;
}

async function apiGet(route) {
  const response = await fetch(route).catch(() => {
    throw Error("Connection lost. Check that the launcher is still open.");
  });
  if (!response.headers.get("Content-Type")?.includes("application/json")) {
    throw Error("The local service stopped responding. Restart the launcher.");
  }
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "Request failed.");
  return result;
}

function notice(message = "", pending = false) {
  $("notice").hidden = !message;
  $("notice").classList.toggle("busy", pending);
  $("dismiss").hidden = pending;
  $("message").textContent = message;
}
$("dismiss").onclick = () => notice();

async function task(label, run) {
  if (busy) return;
  busy = true;
  const mainEl = document.querySelector("main");
  if (mainEl) mainEl.inert = true;
  $("helpBtn").disabled = true;
  notice(label, true);
  try {
    await run();
    notice();
  } catch (error) {
    notice(error.message);
  } finally {
    busy = false;
    if (mainEl) mainEl.inert = false;
    $("helpBtn").disabled = false;
    update();
  }
}

/* ---------- Formatting ---------- */
function time(seconds) {
  const s = Math.floor(Math.max(0, seconds || 0));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function clock(seconds) {
  const safe = Math.max(0, seconds || 0);
  const tenths = Math.round(safe * 10) / 10;
  const whole = Math.floor(tenths);
  const frac = Math.round((tenths - whole) * 10);
  const base = `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
  return frac ? `${base}.${frac}` : base;
}

function formatBytes(bytes) {
  const b = Math.max(0, Number(bytes) || 0);
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  if (b < 1024 ** 3) return `${(b / (1024 * 1024)).toFixed(1)} MB`;
  return `${(b / (1024 ** 3)).toFixed(2)} GB`;
}

function formatDate(epochSeconds) {
  if (!epochSeconds) return "";
  try {
    return new Date(epochSeconds * 1000).toLocaleString(undefined, {
      month: "short", day: "numeric", hour: "2-digit", minute: "2-digit"
    });
  } catch {
    return "";
  }
}

function viewRange() {
  if (!track) return {vStart: 0, vEnd: 1, span: 1};
  if (lengthConfirmed && zoomed) {
    const pad = Math.min(2.5, Math.max(1.0, duration * 0.12));
    const vStart = Math.max(0, start - pad);
    const vEnd = Math.min(track.length, start + duration + pad);
    return {vStart, vEnd, span: Math.max(0.1, vEnd - vStart)};
  }
  return {vStart: 0, vEnd: track.length, span: Math.max(0.1, track.length)};
}

function timeToX(t, w) {
  const {vStart, span} = viewRange();
  return (t - vStart) / span * w;
}

/* ---------- State Sync ---------- */
function updatePlayheadUI(now = null) {
  if (!track) return;
  const current = now == null ? currentPlayhead() : now;
  const {vStart, vEnd} = viewRange();
  $("playheadTime").textContent = clock(current);
  $("playheadScrub").min = Math.round(vStart * 100) / 100;
  $("playheadScrub").max = Math.round(vEnd * 100) / 100;
  $("playheadScrub").step = (lengthConfirmed && zoomed) ? "0.02" : "0.05";
  $("playheadScrub").value = Math.round(Math.max(vStart, Math.min(vEnd, current)) * 100) / 100;
}

function update() {
  const selected = [...clips.values()].filter(c => c.selected);
  const frames = selected.reduce((sum, c) => sum + Math.floor(c.seconds * 24 + 1e-6), 0);
  const readyCount = [...clips.values()].filter(c => c.ready_state === "ready" || c.embedded).length;
  $("count").textContent = selected.length;
  $("empty").hidden = clips.size > 0;
  $("clipTools").hidden = clips.size === 0;
  $("clipSummary").textContent = clips.size
    ? `${selected.length} of ${clips.size} selected · ${readyCount}/${clips.size} ready (sub-clips)`
    : "";
  $("deleteSelected").disabled = selected.length === 0;
  $("embedSelected").disabled = selected.length === 0;
  $("selectAll").disabled = clips.size === 0;
  $("selectNone").disabled = selected.length === 0;
  $("seconds").textContent = `${Number(duration.toFixed(2))} s`;
  $("total").textContent = `${Math.floor(frames / 2.4 + 1e-6) / 10} / ${Number(duration.toFixed(2))} s`;
  $("meter").max = duration;
  $("meter").value = frames / 24;
  $("start").disabled = !track;
  $("start").max = Math.max(0, Math.floor(((track?.length ?? 0) - duration) * 100) / 100);
  $("start").value = start;
  $("listen").disabled = $("suggest").disabled = !track;
  $("playheadBar").hidden = !track;
  $("playheadScrub").disabled = !track;
  $("snapStart").disabled = !track;
  $("interval").textContent = `${clock(start)} – ${clock(start + duration)}`;
  $("duration").max = Math.floor(Math.min(60, track?.length ?? 60));
  $("duration").disabled = lengthConfirmed || Number($("duration").max) === 15;
  $("duration").value = lengthConfirmed ? lockedDuration : duration;
  for (const btn of $("presets").children) {
    btn.setAttribute("aria-pressed", parseInt(btn.textContent) === (lengthConfirmed ? lockedDuration : duration));
    btn.disabled = lengthConfirmed || (!!track && parseInt(btn.textContent) > track.length);
  }
  $("confirmLength").disabled = !track || lengthConfirmed;
  $("confirmLength").hidden = lengthConfirmed;
  $("changeLength").hidden = !lengthConfirmed;
  $("sectionTools").hidden = !track;
  $("markCuts").disabled = !lengthConfirmed;
  $("markCuts").setAttribute("aria-pressed", marking ? "true" : "false");
  if ($("markNow")) $("markNow").disabled = !lengthConfirmed;
  $("toggleZoom").hidden = !lengthConfirmed;
  $("toggleZoom").textContent = zoomed ? "Full song" : "Zoom section";
  $("clearMarks").disabled = !lengthConfirmed || userCuts.length === 0;
  for (const id of ["startEarlier", "startLater", "endEarlier", "endLater"]) $(id).disabled = !lengthConfirmed;
  $("marginInfo").textContent = !lengthConfirmed ? "Confirm length to nudge the edges" :
    `${Number(duration.toFixed(2))} s  ·  ${userCuts.length} cut mark${userCuts.length === 1 ? "" : "s"}`;
  $("sectionNote").textContent = !lengthConfirmed
    ? "Drag the playhead or click the waveform to audition any part of the song. Confirm length to zoom in, mark cuts, and nudge edges."
    : marking ? "Click the selection to add or remove a transition mark, or drag any mark left/right to reposition it."
    : "Click inside the selection to jump and play, drag any cyan cut mark to move it, or drag the edges to adjust.";
  if (track) updatePlayheadUI();
  renderMarks();
  $("ready").textContent = !track ? "Choose a song to get started." :
    !lengthConfirmed ? "Confirm the AMV length to check the section and mark cuts." :
    frames < duration * 24 ? `Add ${Math.ceil(duration - frames / 24)}s more footage or shorten the edit.` :
    "Ready to build an editable timeline.";
  $("generate").disabled = !track || !lengthConfirmed || frames < duration * 24;
  draw();
}

/* ---------- Waveform + Movable Playhead ---------- */
function draw() {
  const canvas = $("waveform"), ctx = canvas.getContext("2d");
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const scale = window.devicePixelRatio || 1;
  canvas.width = w * scale;
  canvas.height = h * scale;
  ctx.scale(scale, scale);
  const {vStart, vEnd, span} = viewRange();
  const left = track ? timeToX(start, w) : 0;
  const right = track ? timeToX(start + duration, w) : w;
  if (track) {
    // Subtle top scrubber rail indicator
    ctx.fillStyle = "#ffffff0c";
    ctx.fillRect(0, 0, w, 16);
    // Selected window highlight
    const hlLeft = Math.max(0, left);
    const hlRight = Math.min(w, right);
    if (hlRight > hlLeft) {
      ctx.fillStyle = "#9e90ff24";
      ctx.fillRect(hlLeft, 0, hlRight - hlLeft, h);
    }
    ctx.fillStyle = "#bbb0ff";
    if (left >= -2 && left <= w + 2) ctx.fillRect(left, 0, 2, h);
    if (right >= -2 && right <= w + 2) ctx.fillRect(right - 2, 0, 2, h);
    for (const riser of track.risers || []) {
      const rStart = riser?.breath_start ?? riser?.start;
      const rEnd = riser?.breath_end ?? riser?.drop;
      if (rStart == null || rEnd == null || rEnd <= start || rStart >= start + duration) continue;
      const rx1 = Math.max(0, timeToX(Math.max(start, rStart), w));
      const rx2 = Math.min(w, timeToX(Math.min(start + duration, rEnd), w));
      if (rx2 > rx1) {
        ctx.fillStyle = "#b388ff88";
        ctx.fillRect(rx1, 0, Math.max(2, rx2 - rx1), 4);
      }
    }
    for (const [drop] of track.drops || []) {
      if (drop < vStart || drop > vEnd) continue;
      const dx = timeToX(drop, w);
      if (drop >= start && drop < start + duration) {
        ctx.fillStyle = "#ffb86c38";
        ctx.fillRect(dx - 0.5, 0, 2, h);
      }
    }
    ctx.fillStyle = "#90efd3";
    for (const [beat, , strength] of track.beats) {
      if (strength > .7 && beat >= start && beat < start + duration && beat >= vStart && beat <= vEnd) {
        ctx.fillRect(timeToX(beat, w), h - 5, 2, 5);
      }
    }
    for (let idx = 0; idx < userCuts.length; idx++) {
      const stamp = userCuts[idx];
      if (stamp >= start && stamp <= start + duration && stamp >= vStart && stamp <= vEnd) {
        const cx = timeToX(stamp, w);
        const active = waveDrag?.mode === "dragMark" && waveDrag.markIndex === idx;
        ctx.fillStyle = active ? "#ffffff" : "#7af0ff";
        ctx.fillRect(cx - 1, 0, active ? 3 : 2.5, h);
        // Draggable handle pill at bottom of each transition mark
        ctx.fillRect(cx - 5, h - 14, 11, 12);
      }
    }
    if (lengthConfirmed) {
      ctx.fillStyle = "#ffffffcc";
      if (left >= -6 && left <= w + 6) ctx.fillRect(left - 3, h / 2 - 12, 6, 24);
      if (right >= -6 && right <= w + 6) ctx.fillRect(right - 3, h / 2 - 12, 6, 24);
    }
    for (const [drop] of track.drops || []) {
      if (drop < vStart || drop > vEnd) continue;
      const dx = timeToX(drop, w);
      if (drop >= start && drop < start + duration) {
        ctx.fillStyle = "#ffb86c";
        ctx.fillRect(dx - 1, 0, 3, 8);
        ctx.fillRect(dx - 1, h - 8, 3, 8);
      } else {
        ctx.fillStyle = "#ffb86c66";
        ctx.fillRect(dx - 0.5, 0, 2, 5);
      }
    }
  }
  for (let x = 1; x < w; x += 4) {
    const placeholder = .05 + .45 * Math.abs(Math.sin(x * .035) * Math.cos(x * .12) * Math.sin(x * .93));
    let level = placeholder;
    if (track && bars.length) {
      const tAtX = vStart + (x / w) * span;
      const bin = Math.max(0, Math.min(bars.length - 1, Math.floor(tAtX / track.length * bars.length)));
      level = bars[bin];
    }
    const height = Math.max(2, level * (h - 24));
    ctx.fillStyle = !track ? "#8477cf66" : x < left || x > right ? "#61668a" : "#c5bdff";
    ctx.fillRect(x, 8 + (h - 8 - height) / 2, 2.5, height);
  }
  // Always draw the movable playhead whenever a song is loaded
  if (track) {
    const now = playing ? playFrom + (context.currentTime - playTime) : playhead;
    if (now >= vStart - 0.05 && now <= vEnd + 0.05) {
      const px = Math.max(1, Math.min(w - 2, timeToX(now, w)));
      ctx.fillStyle = "#7af0ff";
      ctx.fillRect(px - 5, 0, 11, 10);
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(px - 1, 0, 2, h);
    }
  }
}

function stop() {
  if (playing) {
    if (context) {
      playhead = Math.max(0, Math.min(track?.length ?? 0, playFrom + (context.currentTime - playTime)));
    }
    playing.onended = null;
    playing.stop();
    playing.disconnect();
    playing = null;
  }
  $("listen").querySelector("use").setAttribute("href", "#play");
  $("listen").setAttribute("aria-label", "Play selected section");
  if (track) updatePlayheadUI();
  draw();
}

function highlightStart(seconds = lengthConfirmed ? lockedDuration : duration) {
  if (!track) return 0;
  const key = Math.round(seconds);
  return track.starts[key] ?? track.starts[String(key)] ?? 0;
}

function keepSection(clampPlayhead = true) {
  userCuts = userCuts.filter(stamp => stamp >= start + 0.3 && stamp <= start + duration - 0.3);
  if (clampPlayhead) {
    playhead = Math.max(start, Math.min(start + duration, playhead || start));
  } else if (track) {
    playhead = Math.max(0, Math.min(track.length, playhead));
  }
}

function windowLimits() {
  const minDur = lengthConfirmed ? Math.max(15, lockedDuration - MARGIN) : duration;
  const maxDur = lengthConfirmed ? Math.min(60, lockedDuration + MARGIN, track?.length ?? 60) : duration;
  return {minDur, maxDur};
}

function position(value, automatic = false) {
  stop();
  automaticStart = automatic;
  const limit = track ? Math.floor((track.length - duration) * 100) / 100 : 0;
  start = Math.max(0, Math.min(limit, Math.round(value * 100) / 100));
  keepSection(true);
  update();
}

function setPlayhead(value, autoPlay = false) {
  if (!track) return;
  const clamped = Math.max(0, Math.min(track.length, Math.round(value * 100) / 100));
  playhead = clamped;
  updatePlayheadUI(playhead);
  draw();
  if (autoPlay) playFromPoint(playhead);
}

function setDuration(value) {
  if (lengthConfirmed) return;
  duration = Math.min(value, Math.floor(track?.length ?? 60));
  lockedDuration = duration;
  position(track && automaticStart ? highlightStart(duration) : start, automaticStart);
}

function setStartEdge(value) {
  if (!track || !lengthConfirmed) return;
  stop();
  automaticStart = false;
  const end = start + duration;
  const {minDur, maxDur} = windowLimits();
  let next = Math.round(value * 100) / 100;
  next = Math.max(0, Math.min(end - minDur, next));
  next = Math.max(end - maxDur, next);
  start = next;
  duration = Math.round((end - start) * 100) / 100;
  keepSection(true);
  update();
}

function setEndEdge(value) {
  if (!track || !lengthConfirmed) return;
  stop();
  automaticStart = false;
  const {minDur, maxDur} = windowLimits();
  let end = Math.round(value * 100) / 100;
  end = Math.min(track.length, Math.max(start + minDur, end));
  end = Math.min(start + maxDur, end);
  duration = Math.round((end - start) * 100) / 100;
  keepSection(true);
  update();
}

function nearestBeat(stamp) {
  if (!track?.beats?.length) return stamp;
  let best = stamp, gap = 0.09;
  for (const [beat] of track.beats) {
    const dist = Math.abs(beat - stamp);
    if (dist < gap) { best = beat; gap = dist; }
  }
  return best;
}

function toggleMark(stamp) {
  if (!lengthConfirmed) return;
  const at = Math.round(nearestBeat(stamp) * 100) / 100;
  if (at < start + 0.3 || at > start + duration - 0.3) return;
  const hit = userCuts.findIndex(item => Math.abs(item - at) <= 0.12);
  if (hit >= 0) userCuts.splice(hit, 1);
  else userCuts.push(at);
  userCuts.sort((a, b) => a - b);
  update();
}

function currentPlayhead() {
  if (!track) return 0;
  if (playing && context) {
    return Math.max(0, Math.min(track.length, playFrom + (context.currentTime - playTime)));
  }
  return Math.max(0, Math.min(track.length, playhead));
}

function markAtPlayhead() {
  if (!lengthConfirmed || !track) return;
  toggleMark(currentPlayhead());
}

function renderMarks() {
  const list = $("markList");
  if (!list || typeof list.replaceChildren !== "function" || typeof document.createElement !== "function") return;
  list.replaceChildren();
  for (const stamp of userCuts) {
    const item = document.createElement("li");
    item.textContent = `${clock(stamp)} ×`;
    item.title = "Click to remove transition mark";
    item.style.cursor = "pointer";
    item.onclick = () => {
      userCuts = userCuts.filter(t => t !== stamp);
      update();
    };
    list.append(item);
  }
}

function confirmLength() {
  if (!track) return;
  lockedDuration = duration;
  lengthConfirmed = true;
  zoomed = true;
  marking = false;
  if (playhead < start || playhead > start + duration) playhead = start;
  keepSection(true);
  update();
}

function changeLength() {
  stop();
  lengthConfirmed = false;
  zoomed = false;
  marking = false;
  userCuts = [];
  duration = Math.min(lockedDuration, Math.floor(track?.length ?? 60));
  position(start, automaticStart);
}

$("duration").oninput = e => setDuration(Number(e.target.value));
for (const btn of $("presets").children) btn.onclick = () => setDuration(parseInt(btn.textContent));
$("start").onchange = e => position(Number(e.target.value) || 0);
$("suggest").onclick = () => position(highlightStart(), true);
$("confirmLength").onclick = confirmLength;
$("changeLength").onclick = changeLength;
$("markCuts").onclick = () => { if (!lengthConfirmed) return; marking = !marking; update(); };
if ($("markNow")) $("markNow").onclick = markAtPlayhead;
$("toggleZoom").onclick = () => { if (!lengthConfirmed) return; zoomed = !zoomed; update(); };
$("clearMarks").onclick = () => { userCuts = []; update(); };

$("playheadScrub").oninput = e => {
  if (!track) return;
  const wasPlaying = !!playing;
  if (wasPlaying) stop();
  setPlayhead(Number(e.target.value) || 0, false);
};
$("playheadScrub").onchange = e => {
  if (!track) return;
  setPlayhead(Number(e.target.value) || 0, false);
};
$("snapStart").onclick = () => {
  if (!track) return;
  position(currentPlayhead(), false);
};

if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
  window.addEventListener("keydown", e => {
    const tag = (e.target?.tagName || "").toUpperCase();
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (activeView !== "editor" || !track) return;
    if ((e.key === "m" || e.key === "M") && lengthConfirmed) {
      e.preventDefault();
      markAtPlayhead();
    } else if (e.key === " " && tag !== "BUTTON") {
      e.preventDefault();
      $("listen").click();
    } else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      const step = e.shiftKey ? 1.0 : 0.25;
      const next = currentPlayhead() + (e.key === "ArrowRight" ? step : -step);
      const wasPlaying = !!playing;
      setPlayhead(next, wasPlaying);
    }
  });
}

$("startEarlier").onclick = () => setStartEdge(start - MARGIN_STEP);
$("startLater").onclick = () => setStartEdge(start + MARGIN_STEP);
$("endEarlier").onclick = () => setEndEdge(start + duration - MARGIN_STEP);
$("endLater").onclick = () => setEndEdge(start + duration + MARGIN_STEP);

new ResizeObserver(draw).observe($("waveform"));
const wave = $("waveform");
let grab = 0;

function pointerTime(e) {
  const rect = wave.getBoundingClientRect();
  const {vStart, span} = viewRange();
  const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  return Math.max(0, Math.min(track.length, vStart + ratio * span));
}

function hitEdge(e) {
  if (!lengthConfirmed || !track) return "";
  const rect = wave.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const left = timeToX(start, rect.width);
  const right = timeToX(start + duration, rect.width);
  if (Math.abs(x - left) <= 10) return "start";
  if (Math.abs(x - right) <= 10) return "end";
  return "";
}

function hitPlayhead(e) {
  if (!track) return false;
  const rect = wave.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  const px = timeToX(currentPlayhead(), rect.width);
  // Top 20px scrubber rail OR within 10px horizontally of the playhead needle
  return y <= 20 || Math.abs(x - px) <= 10;
}

function hitMark(e) {
  if (!lengthConfirmed || !track || !userCuts.length) return -1;
  const rect = wave.getBoundingClientRect();
  const x = e.clientX - rect.left;
  let best = -1, bestDist = 11;
  for (let i = 0; i < userCuts.length; i++) {
    const mx = timeToX(userCuts[i], rect.width);
    const dist = Math.abs(x - mx);
    if (dist < bestDist) { best = i; bestDist = dist; }
  }
  return best;
}

function moveMark(index, stamp, snap = false) {
  if (!lengthConfirmed || !track || index < 0 || index >= userCuts.length) return;
  const raw = snap ? nearestBeat(stamp) : stamp;
  const clamped = Math.max(start + 0.3, Math.min(start + duration - 0.3, Math.round(raw * 100) / 100));
  userCuts[index] = clamped;
  if (snap) {
    // Deduplicate if dropped directly onto another mark
    const deduped = [];
    for (const t of [...userCuts].sort((a, b) => a - b)) {
      if (!deduped.length || Math.abs(deduped[deduped.length - 1] - t) > 0.08) deduped.push(t);
    }
    userCuts = deduped;
  }
}

wave.onpointerdown = e => {
  if (!track) return;
  try { wave.setPointerCapture(e.pointerId); } catch {}
  const at = pointerTime(e);
  const edge = hitEdge(e);
  const markIdx = hitMark(e);
  const inWindow = at >= start && at <= start + duration;
  waveDrag = {x: e.clientX, moved: false, mode: "move", wasPlaying: !!playing, markIndex: -1};
  if (edge) {
    waveDrag.mode = edge;
  } else if (hitPlayhead(e)) {
    waveDrag.mode = "scrub";
    stop();
    setPlayhead(at, false);
  } else if (markIdx >= 0) {
    waveDrag.mode = "dragMark";
    waveDrag.markIndex = markIdx;
  } else if (lengthConfirmed && marking && inWindow) {
    waveDrag.mode = "mark";
  } else if (inWindow) {
    // Click seeks & plays (even before confirming length!), drag slides the selection window
    waveDrag.mode = "seek";
  } else {
    waveDrag.mode = "move";
  }
  grab = inWindow ? at - start : duration / 2;
  if (waveDrag.mode === "move") position(at - grab);
};

wave.onpointermove = e => {
  if (!wave.hasPointerCapture(e.pointerId) || !waveDrag) return;
  if (Math.abs(e.clientX - waveDrag.x) > 4) waveDrag.moved = true;
  const at = pointerTime(e);
  if (waveDrag.mode === "scrub") {
    setPlayhead(at, false);
    return;
  }
  if (!waveDrag.moved) return;
  if (waveDrag.mode === "dragMark") {
    moveMark(waveDrag.markIndex, at, false);
    $("marginInfo").textContent = `Moving cut mark → ${clock(userCuts[waveDrag.markIndex])}`;
    draw();
    return;
  }
  if (waveDrag.mode === "start") setStartEdge(at);
  else if (waveDrag.mode === "end") setEndEdge(at);
  else if (waveDrag.mode === "move" || waveDrag.mode === "seek") {
    waveDrag.mode = "move";
    position(at - grab);
  }
};

wave.onpointerup = e => {
  if (!waveDrag) return;
  const at = pointerTime(e);
  if (waveDrag.mode === "scrub") {
    setPlayhead(at, !waveDrag.moved || waveDrag.wasPlaying);
  } else if (waveDrag.mode === "dragMark") {
    if (waveDrag.moved) {
      moveMark(waveDrag.markIndex, at, true);
      update();
    } else if (marking) {
      userCuts.splice(waveDrag.markIndex, 1);
      update();
    } else {
      jumpPlay(userCuts[waveDrag.markIndex]);
    }
  } else if (!waveDrag.moved) {
    if (waveDrag.mode === "mark") toggleMark(at);
    else if (waveDrag.mode === "seek") jumpPlay(at);
  }
  waveDrag = null;
};
wave.onpointercancel = () => { waveDrag = null; };

async function playFromPoint(from) {
  if (!track || !buffer) return;
  stop();
  await context.resume();
  const inWindow = from >= start - 0.05 && from < start + duration - 0.05;
  const begin = Math.max(0, Math.min(track.length - 0.05, from));
  const stopAt = inWindow ? start + duration : track.length;
  const remain = Math.max(0.05, stopAt - begin);
  playing = context.createBufferSource();
  playing.buffer = buffer;
  playing.connect(context.destination);
  playing.onended = () => { playhead = stopAt; stop(); };
  playTime = context.currentTime;
  playFrom = begin;
  playhead = begin;
  playing.start(0, begin, remain);
  $("listen").querySelector("use").setAttribute("href", "#stop");
  $("listen").setAttribute("aria-label", "Stop playback");
  function tick() {
    if (playing) {
      updatePlayheadUI();
      draw();
      requestAnimationFrame(tick);
    }
  }
  tick();
}

async function jumpPlay(stamp) {
  playhead = Math.max(0, Math.min(track.length, stamp));
  await playFromPoint(playhead);
}

$("listen").onclick = async () => {
  if (playing) return stop();
  let from = currentPlayhead();
  if (from >= track.length - 0.08 || (from >= start + duration - 0.08 && from <= start + duration + 0.08)) {
    from = start;
  }
  await playFromPoint(from);
};

async function selectSong(file) {
  if (!file) return;
  stop();
  await task("Finding beats and highlights…", async () => {
    if (file.size > 250 * 1024 ** 2) throw Error("Choose a song smaller than 250 MB.");
    context ??= new AudioContext({sampleRate: 48000});
    const decoded = await context.decodeAudioData(await file.arrayBuffer())
      .catch(() => { throw Error("Could not decode the song. Try an MP3 or WAV file."); });
    if (decoded.duration < 15 || decoded.duration > 1200) throw Error("Choose a song between 15 seconds and 20 minutes.");
    const left = decoded.getChannelData(0);
    const right = decoded.getChannelData(decoded.numberOfChannels > 1 ? 1 : 0);
    const mono = new Float32Array(Math.floor(left.length / 4));
    const waveform = Array(4000).fill(0);
    for (let i = 0; i < mono.length; i++) {
      let sum = 0;
      for (let j = i * 4; j < i * 4 + 4; j++) sum += left[j] + right[j];
      mono[i] = sum / 8;
      const bin = Math.floor(i / mono.length * waveform.length);
      waveform[bin] = Math.max(waveform[bin], Math.abs(mono[i]));
    }
    const result = await api("/analyze", mono);
    track = result;
    buffer = decoded;
    const peak = Math.max(.001, ...waveform);
    bars = waveform.map(x => Math.sqrt(x / peak));
    $("trackName").textContent = file.name;
    const dropCount = (track.drops || []).length;
    const dropLabel = dropCount ? `  ·  ${dropCount} ${dropCount === 1 ? "drop" : "drops"}` : "";
    $("trackInfo").textContent = `${time(track.length)}  ·  ${track.bpm} BPM  ·  ${track.beats.length} beats${dropLabel}`;
    if ($("waveLegend")) $("waveLegend").hidden = false;
    $("songBtn").textContent = "Replace";
    $("wave").classList.add("active");
    lengthConfirmed = false;
    zoomed = false;
    marking = false;
    userCuts = [];
    duration = Math.min(duration, Math.floor(track.length));
    lockedDuration = duration;
    playhead = 0;
    position(highlightStart(duration), true);
  });
}

function pcmSection() {
  const channels = [buffer.getChannelData(0), buffer.getChannelData(buffer.numberOfChannels > 1 ? 1 : 0)];
  const frames = Math.round(duration * 48000);
  const output = new Int16Array(frames * 2);
  const first = Math.round(start * 48000);
  for (let i = 0; i < output.length; i++) {
    const sample = channels[i % 2][first + (i >> 1)] || 0;
    output[i] = Math.round(Math.max(-1, Math.min(1, sample)) * 32767);
  }
  return output;
}

/* ---------- Clip Measurement & Preview ---------- */
function eventOnce(video, type) {
  return new Promise((resolve, reject) => {
    const cleanup = () => {
      clearTimeout(timer);
      video.removeEventListener(type, done);
      video.removeEventListener("error", fail);
    };
    const done = () => { cleanup(); resolve(); };
    const fail = () => { cleanup(); reject(Error("Video preview unavailable.")); };
    const timer = setTimeout(fail, 5000);
    video.addEventListener(type, done);
    video.addEventListener("error", fail);
  });
}

async function measure(clip) {
  const video = document.createElement("video");
  video.muted = true;
  const canvas = document.createElement("canvas");
  canvas.width = 160; canvas.height = 90;
  const ctx = canvas.getContext("2d", {willReadFrequently: true});
  let last, delta = 0;
  try {
    video.src = `/media/${clip.id}`;
    await eventOnce(video, "loadeddata");
    for (let i = 0; i < 8; i++) {
      const at = (Math.floor(i / 2) + .35) * clip.seconds / 4 + (i % 2) * Math.min(.12, clip.seconds / 10);
      const ready = eventOnce(video, "seeked");
      video.currentTime = at;
      await ready;
      ctx.drawImage(video, 0, 0, 160, 90);
      if (i === 2) clip.thumbnail = canvas.toDataURL("image/jpeg", .78);
      const pixels = ctx.getImageData(0, 0, 160, 90).data;
      if (i % 2) {
        for (let j = 1; j < pixels.length; j += 16) delta += Math.abs(pixels[j] - last[j]);
      }
      last = pixels;
    }
    clip.motion = delta / (160 * 90);
  } catch {
    clip.motion = 0;
    clip.unavailable = true;
  } finally {
    video.removeAttribute("src");
    video.load();
  }
}

function element(type, text) {
  const el = document.createElement(type);
  if (text !== undefined) el.textContent = text;
  return el;
}

function preview(name, src) {
  stop();
  activeSubclipRange = null;
  $("videoTitle").textContent = name;
  $("videoMessage").textContent = "";
  $("video").src = src;
  $("player").showModal();
}
function previewSubclip(sc) {
  stop();
  activeSubclipRange = {in_t: Number(sc.in_t) || 0, out_t: Number(sc.out_t) || 0};
  $("videoTitle").textContent = `${sc.parent_name} (${sc.in_t.toFixed(2)}–${sc.out_t.toFixed(2)}s · ${sc.pattern_class})`;
  $("videoMessage").textContent = "";
  $("video").src = sc.video_url;
  $("player").showModal();
}
$("video").onloadedmetadata = () => {
  if (activeSubclipRange) {
    try { $("video").currentTime = activeSubclipRange.in_t; } catch {}
    try { $("video").play().catch(() => {}); } catch {}
  }
};
$("video").ontimeupdate = () => {
  if (activeSubclipRange && activeSubclipRange.out_t > activeSubclipRange.in_t) {
    if ($("video").currentTime >= activeSubclipRange.out_t - 0.03) {
      $("video").currentTime = activeSubclipRange.in_t;
    }
  }
};
$("video").onerror = () => {
  $("videoMessage").textContent = $("videoTitle").textContent === "Finished edit"
    ? "This edit could not be played. Open the file from the output folder."
    : "This preview is unavailable. Try a different clip.";
};
$("player").onclose = () => {
  activeSubclipRange = null;
  $("video").removeAttribute("src");
  $("video").load();
};

/* ---------- Footage Library & CLIP Embeddings ---------- */
function clipQuery() {
  return ($("clipFilter").value || "").trim().toLowerCase();
}

function clipVisible(clip) {
  const query = clipQuery();
  if (!query) return true;
  return `${clip.name} ${clip.folder || ""} ${clip.description || ""}`.toLowerCase().includes(query);
}

function groupedClips() {
  const groups = new Map();
  for (const clip of clips.values()) {
    if (!clipVisible(clip)) continue;
    const folder = clip.folder || "Clips";
    if (!groups.has(folder)) groups.set(folder, []);
    groups.get(folder).push(clip);
  }
  return [...groups.entries()].sort((a, b) => a[0].localeCompare(b[0]));
}

function clipBadgeMeta(clip) {
  const state = clip.ready_state || (clip.embedded ? "ready" : "unindexed");
  const flowN = Number(clip.subclip_flow_count || 0);
  if (state === "ready") {
    return {
      text: flowN > 0 ? `Ready · ${flowN} cut${flowN === 1 ? "" : "s"}` : "Ready",
      cls: "ok",
      title: `Indexed in flow pool (${flowN} unique flow sub-clips). ViT-B-16${clip.siglip_ready ? " + SigLIP" : ""} ready.`,
    };
  }
  if (state === "needs_embed") {
    return {
      text: `${flowN} cut${flowN === 1 ? "" : "s"} · Needs embed`,
      cls: "warn",
      title: "Flow sub-clips extracted, but ViT-B-16 / SigLIP embeddings are missing. Click Extract cuts to embed.",
    };
  }
  if (state === "no_flow") {
    return {
      text: "Static · 0 flow",
      cls: "missing",
      title: "Indexed, but no dynamic flow sub-clips were found in this clip.",
    };
  }
  return {
    text: "Needs sub-clips",
    cls: "missing",
    title: "Not yet indexed into subclips_index.json. Click Extract cuts to segment & embed.",
  };
}

async function indexSubclips(ids, label) {
  const valid = ids.filter(id => clips.has(id));
  if (!valid.length) return;
  let result = null;
  await task(`Extracting & embedding sub-clips for ${label}…`, async () => {
    result = await api("/subclips/index", {ids: valid});
    const upd = result.updated_clips || {};
    for (const [id, st] of Object.entries(upd)) {
      const c = clips.get(id);
      if (c && st) Object.assign(c, st);
    }
    renderClips();
    update();
    await loadSubclips();
  });
  if (result) {
    const ext = result.extract || {};
    notice(`Sub-clips ready: +${ext.added_flow_pool ?? 0} flow cuts indexed (${ext.flow_pool_unique_count ?? "?"} unique total).`);
  }
}

async function generateEmbeddings(ids, label, _force = false) {
  return indexSubclips(ids, label);
}

function clipRow(clip) {
  const row = element("div"), label = element("label"), info = element("div");
  row.className = "clip";
  const check = element("input");
  check.type = "checkbox";
  check.checked = clip.selected;
  check.value = clip.id;
  check.onchange = () => { clip.selected = check.checked; update(); renderClips(); };
  label.append(check);
  if (clip.thumbnail || clip.thumb) {
    const img = element("img");
    img.src = clip.thumbnail || clip.thumb; img.alt = "";
    label.append(img);
  }
  const details = `${clip.seconds.toFixed(1)}s · ${clip.width}×${clip.height} · ${clip.fps} fps${clip.unavailable ? " · No preview" : ""}`;
  const metaRow = element("div");
  metaRow.className = "clip-meta-row";
  const bmeta = clipBadgeMeta(clip);
  const badge = element("span", bmeta.text);
  badge.className = `clip-badge ${bmeta.cls}`;
  badge.title = bmeta.title;
  metaRow.append(element("p", details), badge);
  info.append(element("strong", clip.name), metaRow);
  if (clip.description) info.append(element("p", clip.description));
  info.title = `${clip.name}\n${details}${clip.description ? "\n" + clip.description : ""}`;
  label.append(info);

  const actions = element("div");
  actions.className = "clip-actions";
  const isReady = (clip.ready_state || (clip.embedded ? "ready" : "unindexed")) === "ready";
  const embedBtn = element("button", isReady ? "Re-index" : "Extract cuts");
  embedBtn.className = isReady ? "ghost" : "accent-outline";
  embedBtn.title = isReady ? "Re-extract and re-embed flow sub-clips for this clip" : "Extract 1-3.5s flow sub-clips and embed ViT-B-16 + SigLIP";
  embedBtn.onclick = () => indexSubclips([clip.id], `“${clip.name}”`);

  const play = element("button", "Preview");
  play.disabled = !!clip.unavailable;
  play.onclick = () => preview(clip.name, `/media/${clip.id}`);

  const remove = element("button", "Delete");
  remove.className = "danger";
  remove.onclick = () => askDelete([clip.id], `Delete “${clip.name}” and all of its saved data?`);

  actions.append(embedBtn, play, remove);
  row.append(label, actions);
  return row;
}

function folderBlock(name, items) {
  const block = element("section"), head = element("div"), body = element("div");
  const label = element("label"), check = element("input"), title = element("strong", name);
  const count = element("small");
  const readyInFolder = items.filter(c => (c.ready_state === "ready" || c.embedded)).length;
  const clipBadge = element("span", `${readyInFolder}/${items.length} ready`);
  clipBadge.className = `clip-badge ${readyInFolder === items.length && items.length > 0 ? "ok" : "missing"}`;

  const embedFolder = element("button", readyInFolder === items.length ? "Re-index folder" : "Extract sub-clips");
  embedFolder.className = readyInFolder === items.length ? "ghost" : "accent-outline";
  embedFolder.title = `Extract flow sub-clips and embed ViT-B-16 + SigLIP for all ${items.length} clips in ${name}`;
  embedFolder.onclick = () => indexSubclips(
    items.map(c => c.id),
    `folder “${name}” (${items.length} clips)`
  );

  const toggle = element("button", collapsedFolders.has(name) ? "Show" : "Hide");
  const remove = element("button", "Delete folder");
  block.className = "folder" + (collapsedFolders.has(name) ? " collapsed" : "");
  head.className = "folder-head";
  body.className = "folder-body";
  check.type = "checkbox";
  const selected = items.filter(clip => clip.selected).length;
  check.checked = selected === items.length && items.length > 0;
  check.indeterminate = selected > 0 && selected < items.length;
  check.onchange = () => {
    for (const clip of items) clip.selected = check.checked;
    update();
    renderClips();
  };
  count.textContent = `${selected}/${items.length}`;
  toggle.className = "ghost";
  toggle.onclick = () => {
    if (collapsedFolders.has(name)) collapsedFolders.delete(name);
    else collapsedFolders.add(name);
    renderClips();
  };
  remove.className = "danger";
  remove.onclick = () => askDelete(items.map(clip => clip.id),
    `Delete ${items.length} clip${items.length === 1 ? "" : "s"} in “${name}” and all of their saved data?`);
  label.append(check, title, count, clipBadge);
  head.append(label, embedFolder, toggle, remove);
  for (const clip of items) body.append(clipRow(clip));
  block.append(head, body);
  return block;
}

function renderClips() {
  const box = $("clips");
  if (!box || typeof box.replaceChildren !== "function") return;
  box.replaceChildren();
  for (const [name, items] of groupedClips()) box.append(folderBlock(name, items));
}

function askDelete(ids, summary) {
  pendingDelete = ids.filter(id => clips.has(id));
  if (!pendingDelete.length) return;
  $("deleteSummary").textContent = summary;
  $("confirmDelete").showModal();
}

async function deletePending() {
  const ids = pendingDelete.slice();
  pendingDelete = [];
  $("confirmDelete").close();
  if (!ids.length) return;
  let deleted = 0, kept = 0;
  await task(ids.length === 1 ? "Deleting clip and saved data…" : `Deleting ${ids.length} clips and saved data…`, async () => {
    const result = await api("/delete", {ids});
    for (const item of result.deleted || []) clips.delete(item.id);
    if ($("player").open) $("player").close();
    renderClips();
    deleted = (result.deleted || []).length;
    kept = (result.kept || []).length;
  });
  if (!deleted) return;
  if (kept) notice(`Deleted ${deleted} clip${deleted === 1 ? "" : "s"}. ${kept} original file${kept === 1 ? " was" : "s were"} outside the project and left in place.`);
  else notice(`Deleted ${deleted} clip${deleted === 1 ? "" : "s"} and saved data.`);
}

/* ---------- Sub-clips Browser ---------- */
function populateSubclipFilterOptions() {
  const patSel = $("subclipPatternFilter");
  const worldSel = $("subclipWorldFilter");
  if (!patSel || !worldSel || typeof document.createElement !== "function") return;
  const curPat = patSel.value || "";
  const curWorld = worldSel.value || "";
  patSel.replaceChildren();
  const patAll = element("option", "All patterns");
  patAll.value = "";
  patSel.append(patAll);
  for (const [pat, cnt] of Object.entries(subclipSummary.pattern_classes || {}).sort((a, b) => b[1] - a[1])) {
    const opt = element("option", `${pat} (${cnt})`);
    opt.value = pat;
    patSel.append(opt);
  }
  patSel.value = curPat;

  worldSel.replaceChildren();
  const wAll = element("option", "All palette worlds");
  wAll.value = "";
  worldSel.append(wAll);
  for (const [w, cnt] of Object.entries(subclipSummary.palette_worlds || {}).sort((a, b) => b[1] - a[1])) {
    const opt = element("option", `${w} (${cnt})`);
    opt.value = w;
    worldSel.append(opt);
  }
  worldSel.value = curWorld;
}

function renderSubclips() {
  const countPill = $("subclipsCount");
  if (countPill) countPill.textContent = String(subclipSummary.unique_flow_pool || 0);
  const stats = $("subclipsStats");
  if (stats) {
    stats.textContent = `${subclipSummary.unique_flow_pool || 0} unique flow cuts · ${subclipSummary.total || 0} total · ${subclipSummary.vitb16_count || 0} ViT-B-16 · ${subclipSummary.siglip_count || 0} SigLIP`;
  }
  const grid = $("subclipsGrid");
  if (!grid || typeof grid.replaceChildren !== "function") return;
  grid.replaceChildren();

  const q = ($("subclipSearch")?.value || "").trim().toLowerCase();
  const poolMode = $("subclipPoolFilter")?.value || "flow";
  const patFilter = $("subclipPatternFilter")?.value || "";
  const worldFilter = $("subclipWorldFilter")?.value || "";

  const filtered = subclipCatalog.filter(sc => {
    if (poolMode === "flow" && !(sc.is_flow_pool && !sc.is_dup)) return false;
    if (poolMode === "curated" && !sc.curated) return false;
    if (patFilter && sc.pattern_class !== patFilter) return false;
    if (worldFilter && sc.palette_world_name !== worldFilter) return false;
    if (q) {
      const hay = `${sc.parent_name} ${sc.parent_folder} ${sc.pattern_class} ${sc.palette_world_name} ${sc.role}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  $("subclipsEmpty").hidden = filtered.length > 0;
  for (const sc of filtered.slice(0, 240)) {
    const card = element("article");
    card.className = "subclip-card";

    const head = element("div");
    head.className = "subclip-card-head";
    const title = element("strong", sc.parent_name || sc.subclip_id);
    title.title = `${sc.parent_folder}/${sc.parent_name}`;
    const span = element("span", `${Number(sc.in_t).toFixed(2)}–${Number(sc.out_t).toFixed(2)}s`);
    span.className = "subclip-span";
    head.append(title, span);

    const pills = element("div");
    pills.className = "edit-pills";
    const addPill = (txt, cls = "") => {
      if (!txt) return;
      const p = element("span", txt);
      p.className = `edit-pill ${cls}`.trim();
      pills.append(p);
    };
    if (sc.curated) addPill("curated", "score");
    addPill(sc.pattern_class, "accent");
    if (sc.palette_world_name) addPill(sc.palette_world_name);
    if (sc.role) addPill(sc.role);
    addPill(`${Number(sc.duration).toFixed(2)}s`);
    if (sc.coolness_pct) addPill(`cool ${Math.round(sc.coolness_pct)}%`);

    const embText = sc.vitb16_ready
      ? `ViT-B-16 ✓${sc.siglip_ready ? " · SigLIP ✓" : ""}`
      : (sc.is_flow_pool ? "Needs embedding" : "Non-flow segment");
    const meta = element("div", `${sc.parent_folder || "footage"} · ${sc.width}×${sc.height} · ${embText}`);
    meta.className = "subclip-meta";

    const actions = element("div");
    actions.className = "subclip-actions";
    const playBtn = element("button", "Play segment");
    playBtn.className = "soft-btn";
    playBtn.disabled = !sc.exists;
    playBtn.onclick = () => previewSubclip(sc);
    actions.append(playBtn);

    card.append(head, pills, meta, actions);
    grid.append(card);
  }
}

async function loadSubclips() {
  if (typeof fetch !== "function") return;
  try {
    const data = await apiGet("/subclips");
    subclipCatalog = Array.isArray(data.subclips) ? data.subclips : [];
    subclipSummary = data.summary || {total: 0, unique_flow_pool: 0, vitb16_count: 0, siglip_count: 0};
    populateSubclipFilterOptions();
    renderSubclips();
  } catch (error) {
    if (activeView === "subclips") notice(error.message);
  }
}

$("refreshSubclips").onclick = () => loadSubclips();
$("subclipSearch").oninput = () => renderSubclips();
$("subclipPoolFilter").onchange = () => renderSubclips();
$("subclipPatternFilter").onchange = () => renderSubclips();
$("subclipWorldFilter").onchange = () => renderSubclips();

/* ---------- Generated Edits Gallery & Deep Cleanup ---------- */
function renderEdits() {
  $("editsCount").textContent = String(generatedEdits.length);
  const grid = $("editsGrid");
  if (!grid || typeof grid.replaceChildren !== "function") return;
  grid.replaceChildren();
  $("editsEmpty").hidden = generatedEdits.length > 0;

  const cacheCount = interpCacheInfo?.count || 0;
  const cacheBytes = interpCacheInfo?.size_bytes || 0;
  $("interpCacheBanner").hidden = cacheCount === 0;
  if (cacheCount > 0) {
    $("interpCacheInfo").textContent = `${cacheCount} cached Flowframes proxy file${cacheCount === 1 ? "" : "s"} (${formatBytes(cacheBytes)}) dynamically created in work/_interp_cache.`;
  }

  for (const edit of generatedEdits) {
    const card = element("article");
    card.className = "edit-card";

    const thumb = element("div");
    thumb.className = "edit-thumb";
    const vid = element("video");
    vid.src = edit.video_url;
    vid.muted = true;
    vid.preload = "metadata";
    vid.playsInline = true;
    const overlay = element("div");
    overlay.className = "edit-play-badge";
    const playCircle = element("span");
    playCircle.innerHTML = '<svg><use href="#play"/></svg>';
    overlay.append(playCircle);
    thumb.append(vid, overlay);
    thumb.onclick = () => preview(edit.name, edit.video_url);

    const body = element("div");
    body.className = "edit-body";

    const titleRow = element("div");
    titleRow.className = "edit-title-row";
    titleRow.append(element("strong", edit.name), element("span", formatDate(edit.created)));
    titleRow.lastChild.className = "edit-date";

    const pills = element("div");
    pills.className = "edit-pills";
    const addPill = (text, cls = "") => {
      if (!text) return;
      const p = element("span", text);
      p.className = `edit-pill ${cls}`.trim();
      pills.append(p);
    };
    if (edit.duration) addPill(`${Number(edit.duration).toFixed(1)}s`, "accent");
    if (edit.shots) addPill(`${edit.shots} shots`);
    if (edit.style) addPill(edit.style);
    if (edit.look) addPill(edit.look);
    if (edit.framing && edit.framing !== "auto") addPill(edit.framing);
    if (typeof edit.aesthetic === "number") addPill(`Aesthetic ${Math.round(edit.aesthetic)}/100`, "score");
    if (edit.interp_shots > 0) addPill(`${edit.interp_shots} interp`, "accent");

    body.append(titleRow, pills);

    if (edit.direction) {
      const note = element("p", `“${edit.direction}”`);
      note.className = "edit-note";
      note.title = edit.direction;
      body.append(note);
    }

    const storage = element("div");
    storage.className = "edit-storage";
    const sVideo = element("span");
    sVideo.innerHTML = `Video: <b>${formatBytes(edit.size_bytes)}</b>`;
    storage.append(sVideo);
    if (edit.work_dirs?.length) {
      const sWork = element("span");
      sWork.innerHTML = `Work: <b>${formatBytes(edit.work_size_bytes)}</b>`;
      storage.append(sWork);
    }
    if (edit.interp_files?.length) {
      const sInterp = element("span");
      sInterp.innerHTML = `Interp: <b>${formatBytes(edit.interp_size_bytes)}</b>`;
      storage.append(sInterp);
    }
    body.append(storage);

    const actions = element("div");
    actions.className = "edit-actions";
    const playBtn = element("button", "Play");
    playBtn.className = "soft-btn";
    playBtn.onclick = () => preview(edit.name, edit.video_url);
    actions.append(playBtn);

    if (edit.has_xml) {
      const xmlBtn = element("button", "XML folder");
      xmlBtn.className = "ghost";
      xmlBtn.onclick = () => task("Opening XML folder…", () => api("/edits/open", {name: edit.name, kind: "xml"}));
      actions.append(xmlBtn);
    }

    const delBtn = element("button", "Delete…");
    delBtn.className = "danger";
    delBtn.onclick = () => openEditDeleteModal(edit);
    actions.append(delBtn);

    body.append(actions);
    card.append(thumb, body);
    grid.append(card);
  }
}

async function loadEdits() {
  if (typeof fetch !== "function") return;
  try {
    const data = await apiGet("/edits");
    generatedEdits = Array.isArray(data.edits) ? data.edits : [];
    interpCacheInfo = data.interp_cache || {count: 0, size_bytes: 0};
    renderEdits();
  } catch (error) {
    if (activeView === "edits") notice(error.message);
  }
}

function updateEditDeleteSummary() {
  const edit = pendingEditDelete;
  if (!edit) return;
  const v = $("delEditVideo").checked;
  const w = !$("delEditWork").disabled && $("delEditWork").checked;
  const i = !$("delEditInterp").disabled && $("delEditInterp").checked;
  const freed = (v ? edit.size_bytes : 0) + (w ? edit.work_size_bytes : 0) + (i ? edit.interp_size_bytes : 0);
  $("delEditGo").disabled = !(v || w || i);
  $("delEditGo").textContent = (v || w || i) ? `Delete (${formatBytes(freed)})` : "Select an item";
}

function openEditDeleteModal(edit) {
  pendingEditDelete = edit;
  $("editDeleteTitle").textContent = `Choose what to remove for “${edit.name}”:`;
  $("delEditVideo").checked = true;
  $("delEditVideoInfo").textContent = `edits/${edit.name} · ${formatBytes(edit.size_bytes)}`;

  const hasWork = (edit.work_dirs?.length || 0) > 0;
  $("delEditWorkWrap").hidden = !hasWork;
  $("delEditWork").disabled = !hasWork;
  $("delEditWork").checked = hasWork;
  if (hasWork) {
    $("delEditWorkInfo").textContent = `${edit.work_dirs.length} work folder${edit.work_dirs.length === 1 ? "" : "s"} (XML, cuts.json, director.json, renders, audio scratch) · ${formatBytes(edit.work_size_bytes)}`;
  }

  const hasInterp = (edit.interp_files?.length || 0) > 0;
  $("delEditInterpWrap").hidden = !hasInterp;
  $("delEditInterp").disabled = !hasInterp;
  $("delEditInterp").checked = hasInterp;
  if (hasInterp) {
    $("delEditInterpInfo").textContent = `${edit.interp_files.length} interpolated proxy file${edit.interp_files.length === 1 ? "" : "s"} · ${formatBytes(edit.interp_size_bytes)}`;
  }

  updateEditDeleteSummary();
  $("confirmEditDelete").showModal();
}

$("delEditVideo").onchange = updateEditDeleteSummary;
$("delEditWork").onchange = updateEditDeleteSummary;
$("delEditInterp").onchange = updateEditDeleteSummary;
$("delEditCancel").onclick = () => { pendingEditDelete = null; $("confirmEditDelete").close(); };
$("delEditGo").onclick = async () => {
  const edit = pendingEditDelete;
  if (!edit) return;
  const payload = {
    name: edit.name,
    delete_video: $("delEditVideo").checked,
    delete_work: !$("delEditWork").disabled && $("delEditWork").checked,
    delete_interp: !$("delEditInterp").disabled && $("delEditInterp").checked,
  };
  pendingEditDelete = null;
  $("confirmEditDelete").close();
  let res = null;
  await task(`Deleting ${edit.name} and selected artifacts…`, async () => {
    res = await api("/edits/delete", payload);
    if ($("player").open) $("player").close();
    await loadEdits();
  });
  if (res) {
    notice(`Cleaned up ${res.name} · freed ${formatBytes(res.freed_bytes)} (raw clips untouched).`);
  }
};

$("refreshEdits").onclick = () => loadEdits();
$("openEditsDir").onclick = () => task("Opening edits folder…", () => api("/edits/open", {kind: "edits"}));
$("clearInterpCache").onclick = async () => {
  let res = null;
  await task("Clearing shared interpolation cache…", async () => {
    res = await api("/edits/clear-interp-cache", {});
    await loadEdits();
  });
  if (res) notice(`Cleared ${res.removed} cached interpolated file${res.removed === 1 ? "" : "s"} (${formatBytes(res.freed_bytes)} freed).`);
};

/* ---------- Footage Actions & Import ---------- */
function issue(text) {
  $("issues").parentElement.hidden = false;
  $("issues").append(element("li", text));
}

async function addClip(clip, progress) {
  if (!clip.cached && !clip.thumb) {
    notice(`Measuring motion · ${progress}…`, true);
    await measure(clip);
  }
  if (clip.motion == null) clip.motion = 0;
  clip.selected = !clip.unavailable;
  clip.folder = clip.folder || "Clips";
  clips.set(clip.id, clip);
  renderClips();
  update();
}

async function importClips(items) {
  const addedIds = [];
  await task("Preparing clips…", async () => {
    for (const [i, item] of items.entries()) {
      const progress = `${i + 1} of ${items.length}`;
      try {
        notice(`Checking clip ${progress}…`, true);
        if (item.size > 2 * 1024 ** 3) throw Error("Clip exceeds 2 GB.");
        const clip = await api("/clip", item, {"X-Name": encodeURIComponent(item.name),
                                               "X-Low": $("lowRes").checked ? "1" : "0"});
        await addClip(clip, progress);
        addedIds.push(clip.id);
      } catch (error) {
        issue(`${item.name}: ${error.message}`);
      }
    }
  });
  if ($("autoExtractImport")?.checked && addedIds.length) {
    await indexSubclips(addedIds, `${addedIds.length} imported clip${addedIds.length === 1 ? "" : "s"}`);
  }
}

async function loadReady() {
  let added = 0, skipped = 0;
  await task("Loading clips that already have descriptions…", async () => {
    const result = await api("/ready", {});
    result.issues.forEach(issue);
    skipped = result.skipped || 0;
    added = result.clips.length;
    if (added) $("folderPath").textContent = "Library";
    for (const [i, clip] of result.clips.entries()) {
      await addClip(clip, `${i + 1} of ${result.clips.length}`);
    }
  });
  if (!added && skipped) notice(`${skipped} clips already added.`);
  else if (added) notice(`Loaded ${added} ready clip${added === 1 ? "" : "s"}.`);
}

async function chooseFolder() {
  let added = 0, skipped = 0;
  const addedIds = [];
  await task("Choose a clip folder in the window that opened…", async () => {
    const result = await api("/pick", {low: $("lowRes").checked});
    if (!result.folder) return;
    $("folderPath").textContent = result.folder;
    result.issues.forEach(issue);
    skipped = result.skipped || 0;
    added = result.clips.length;
    for (const [i, clip] of result.clips.entries()) {
      await addClip(clip, `${i + 1} of ${result.clips.length}`);
      addedIds.push(clip.id);
    }
  });
  if ($("autoExtractImport")?.checked && addedIds.length) {
    await indexSubclips(addedIds, `${addedIds.length} new clip${addedIds.length === 1 ? "" : "s"}`);
  } else if (!added && skipped) notice(`${skipped} clips already added.`);
  else if (skipped) notice(`Added ${added} new clip${added === 1 ? "" : "s"}. ${skipped} already in the list.`);
}

async function chooseSong() {
  if (busy) return;
  busy = true;
  $("songBtn").disabled = true;
  let file = null;
  try {
    const picked = await api("/songpick", {});
    if (!picked.path) return;
    const response = await fetch("/songfile");
    if (!response.ok) throw Error("Could not read the song.");
    const blob = await response.blob();
    file = new File([blob], picked.name, {type: blob.type || "audio/*"});
  } catch (error) {
    notice(error.message);
    busy = false;
    $("songBtn").disabled = false;
    $("song").click();
    return;
  } finally {
    busy = false;
    $("songBtn").disabled = false;
  }
  if (file) await selectSong(file);
}

$("songBtn").onclick = () => chooseSong();
$("song").onchange = e => { selectSong(e.target.files[0]); e.target.value = ""; };
$("localBtn").onclick = () => $("local").click();
$("readyBtn").onclick = loadReady;
$("folderBtn").onclick = chooseFolder;
$("sakugaBtn").onclick = () => $("sakuga").showModal();
$("sakugaCancel").onclick = () => $("sakuga").close();
$("sakugaGo").onclick = () => {
  const tags = $("sakugaTags").value.trim();
  const count = Math.min(20, Math.max(1, parseInt($("sakugaCount").value, 10) || 1));
  const extractSubclips = $("sakugaExtractSubclips") ? !!$("sakugaExtractSubclips").checked : false;
  if (!tags) {
    notice("Enter at least one Sakugabooru tag.");
    return;
  }
  $("sakuga").close();
  let added = 0, skipped = 0, got = 0, indexed = null;
  task(extractSubclips ? `Downloading & indexing up to ${count} Sakugabooru clips…` : `Downloading up to ${count} Sakugabooru clips…`, async () => {
    const result = await api("/sakuga", {tags, count, extract_subclips: extractSubclips});
    if (result.folder) $("folderPath").textContent = result.folder;
    result.issues.forEach(issue);
    skipped = result.skipped || 0;
    added = result.clips.length;
    got = result.downloaded ?? added;
    indexed = result.subclip_index || null;
    for (const [i, clip] of result.clips.entries()) {
      await addClip(clip, `${i + 1} of ${result.clips.length}`);
    }
    if (indexed) await loadSubclips();
  }).then(() => {
    const cutNote = indexed?.extract ? ` · +${indexed.extract.added_flow_pool ?? 0} flow cuts` : "";
    if (got && got < count) notice(`Saved ${got} of ${count} clips${cutNote}. The rest were too long, too short, or already here.`);
    else if (!added && skipped) notice(`${skipped} clips already added.`);
    else if (added) notice(`Added ${added} Sakugabooru clip${added === 1 ? "" : "s"}${cutNote}.`);
  });
};

$("selectAll").onclick = () => {
  for (const clip of clips.values()) if (clipVisible(clip)) clip.selected = true;
  renderClips();
  update();
};
$("selectNone").onclick = () => {
  for (const clip of clips.values()) if (clipVisible(clip)) clip.selected = false;
  renderClips();
  update();
};
$("embedSelected").onclick = () => {
  const selected = [...clips.values()].filter(clip => clip.selected);
  if (!selected.length) return;
  const missing = selected.filter(c => !c.embedded);
  const target = missing.length ? missing : selected;
  const force = missing.length === 0;
  generateEmbeddings(target.map(c => c.id), `${target.length} selected clip${target.length === 1 ? "" : "s"}`, force);
};
$("deleteSelected").onclick = () => {
  const ids = [...clips.values()].filter(clip => clip.selected).map(clip => clip.id);
  askDelete(ids, `Delete ${ids.length} selected clip${ids.length === 1 ? "" : "s"} and all of their saved data?`);
};
$("clipFilter").oninput = () => renderClips();
$("deleteCancel").onclick = () => { pendingDelete = []; $("confirmDelete").close(); };
$("deleteGo").onclick = () => deletePending();
$("lowRes").onchange = () => {
  $("resNote").textContent = $("lowRes").checked ? "Low-res clips allowed · upscaled to 1080p" :
    "720p minimum · 1080p preferred";
};
$("lowRes").onchange();
$("local").onchange = e => { importClips([...e.target.files]); e.target.value = ""; };
$("clearIssues").onclick = () => {
  $("issues").replaceChildren();
  $("issues").parentElement.hidden = true;
};

for (const zone of [$("sound"), document.querySelector(".library")]) {
  if (!zone) continue;
  zone.ondragover = e => { e.preventDefault(); zone.classList.add("drag"); };
  zone.ondragleave = () => zone.classList.remove("drag");
  zone.ondrop = e => {
    e.preventDefault();
    zone.classList.remove("drag");
    const files = [...e.dataTransfer.files];
    if (!busy && files.length) zone === $("sound") ? selectSong(files[0]) : importClips(files);
  };
}
window.ondragover = window.ondrop = e => e.preventDefault();

$("helpBtn").onclick = () => $("help").showModal();
$("generate").onclick = () => {
  stop();
  const direction = ($("direction") && $("direction").value || "").trim();
  task(direction ? "Following the director note and cutting the timeline…" : "Building timeline and writing stereo audio…", async () => {
    const selected = [...clips.values()].filter(c => c.selected);
    const options = {duration, start,
                     style: ($("style") && $("style").value) || "flow",
                     look: ($("look") && $("look").value) || "auto",
                     framing: ($("framing") && $("framing").value) || "auto",
                     fx_intensity: ($("fxIntensity") && $("fxIntensity").value) || "balanced",
                     interp: ($("interp") && $("interp").value) || "off",
                     sfx_mode: ($("sfxMode") && $("sfxMode").value) || "auto",
                     lyrics_mode: ($("lyricsMode") && $("lyricsMode").value) || "off",
                     lyric_font: ($("lyricFont") && $("lyricFont").value) || "auto",
                     auto_reset_runtime_broker: $("featAutoResetBroker") ? !!$("featAutoResetBroker").checked : true,
                     sfx_variety: $("featSfxVariety") ? !!$("featSfxVariety").checked : true,
                     hero_breathing_shots: $("featHeroBreathing") ? !!$("featHeroBreathing").checked : true,
                     lyric_beat_mapping: $("featLyricBeatMap") ? !!$("featLyricBeatMap").checked : true,
                     resolve_baked_export: $("featResolveBaked") ? !!$("featResolveBaked").checked : true,
                     flow_engine_v2: $("featFlowV2") ? !!$("featFlowV2").checked : true,
                     motion_compositor: $("featMotionComp") ? !!$("featMotionComp").checked : true,
                     bridged_transitions: $("featMotionComp") ? !!$("featMotionComp").checked : true,
                     lut_3d: $("featLut3d") ? !!$("featLut3d").checked : true,
                     upscale_sd: $("featUpscaleSd") ? !!$("featUpscaleSd").checked : true,
                     non_indexed_output: $("featNonIndexed") ? !!$("featNonIndexed").checked : false,
                     direction: ($("direction") && $("direction").value || "").trim(), track: track.id,
                     markers: userCuts.slice(),
                     clips: Object.fromEntries(selected.map(c => [c.id, c.motion]))};
    const result = await api("/export", pcmSection(), {"X-Edit": JSON.stringify(options)});
    $("done").hidden = false;
    const joins = result.transitions?.length ? ` · ${result.transitions.join(", ")}` : "";
    const lookName = result.look ? ` · ${result.look}` : "";
    const score = typeof result.aesthetic === "number" ? result.aesthetic
      : result.aesthetic?.overall ?? result.aesthetic?.score ?? result.aesthetic?.total;
    const aesthetic = typeof score === "number" && Number.isFinite(score) ? ` · Aesthetic ${Math.round(score)}/100` : "";
    const pieces = Array.isArray(result.set_pieces) && result.set_pieces.length
      ? ` · ${result.set_pieces.map(p => typeof p === "string" ? p : (p?.name || p?.kind || "")).filter(Boolean).join(", ")}`
      : "";
    $("stats").textContent = `${duration}s · ${result.shots} shots · ${result.punches} accents${joins}${lookName}${aesthetic}${pieces}`;
    $("filePath").textContent = result.video ? `${result.path}\n${result.video}` : result.path;
    $("playEdit").hidden = !result.video;
    $("done").scrollIntoView({block: "nearest"});
    loadEdits();
  });
};
$("playEdit").onclick = () => preview("Finished edit", "/preview");
$("openFolder").onclick = () => task("Opening folder…", () => api("/folder", {}));
window.addEventListener("beforeunload", event => {
  if (busy || ((track || clips.size) && $("done").hidden)) {
    event.preventDefault();
    event.returnValue = true;
  }
});

async function loadFonts() {
  const sel = $("lyricFont");
  if (!sel || typeof fetch !== "function" || typeof document.createElement !== "function") return;
  try {
    const data = await apiGet("/fonts");
    const list = Array.isArray(data.fonts) ? data.fonts : [];
    const current = sel.value || "auto";
    sel.replaceChildren();
    const autoOpt = element("option", "Auto (pick by vibes)");
    autoOpt.value = "auto";
    sel.append(autoOpt);
    const userFonts = list.filter(f => f.source === "user");
    const sysFonts = list.filter(f => f.source !== "user");
    const appendGroup = (label, items) => {
      if (!items.length) return;
      const group = document.createElement("optgroup");
      group.label = label;
      for (const f of items) {
        const opt = element("option", `${f.label || f.family}${f.vibe && f.vibe !== "general" ? ` · ${f.vibe}` : ""}`);
        opt.value = f.id || f.family;
        group.append(opt);
      }
      sel.append(group);
    };
    appendGroup("Your installed fonts", userFonts);
    appendGroup("System AMV fonts", sysFonts);
    sel.value = current;
    if (!sel.value) sel.value = "auto";
  } catch {
    // Keep default Auto option when /fonts is unavailable.
  }
}

update();
loadFonts();
loadEdits();
loadSubclips();
