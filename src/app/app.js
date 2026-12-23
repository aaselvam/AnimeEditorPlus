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
let userCuts = [], marking = false, waveDrag = null;
const MARGIN = 2, MARGIN_STEP = 0.1;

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
  document.querySelector("main").inert = true;
  $("helpBtn").disabled = true;
  notice(label, true);
  try {
    await run();
    notice();
  } catch (error) {
    notice(error.message);
  } finally {
    busy = false;
    document.querySelector("main").inert = false;
    $("helpBtn").disabled = false;
    update();
  }
}

function time(seconds) {
  const s = Math.floor(seconds);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function clock(seconds) {
  const tenths = Math.round(seconds * 10) / 10;
  const whole = Math.floor(tenths);
  const frac = Math.round((tenths - whole) * 10);
  const base = `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
  return frac ? `${base}.${frac}` : base;
}

function update() {
  const selected = [...clips.values()].filter(c => c.selected);
  const frames = selected.reduce((sum, c) => sum + Math.floor(c.seconds * 24 + 1e-6), 0);
  $("count").textContent = selected.length;
  $("empty").hidden = clips.size > 0;
  $("clipTools").hidden = clips.size === 0;
  $("clipSummary").textContent = clips.size ? `${selected.length} of ${clips.size} selected` : "";
  $("deleteSelected").disabled = selected.length === 0;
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
  $("clearMarks").disabled = !lengthConfirmed || userCuts.length === 0;
  for (const id of ["startEarlier", "startLater", "endEarlier", "endLater"]) $(id).disabled = !lengthConfirmed;
  $("marginInfo").textContent = !lengthConfirmed ? "Confirm length to nudge the edges" :
    `${Number(duration.toFixed(2))} s  ·  ${userCuts.length} cut mark${userCuts.length === 1 ? "" : "s"}`;
  $("sectionNote").textContent = !lengthConfirmed
    ? "Confirm the AMV length, then place the section, jump through it, mark cuts, and nudge the edges."
    : marking ? "Click the selection to add or remove a transition mark."
    : "Click inside the selection to jump and play from that point. Drag the edges to cover a few more notes.";
  renderMarks();
  $("ready").textContent = !track ? "Choose a song to get started." :
    !lengthConfirmed ? "Confirm the AMV length to check the section and mark cuts." :
    frames < duration * 24 ? `Add ${Math.ceil(duration - frames / 24)}s more footage or shorten the edit.` :
    "Ready to build an editable timeline.";
  $("generate").disabled = !track || !lengthConfirmed || frames < duration * 24;
  draw();
}

function draw() {
  const canvas = $("waveform"), ctx = canvas.getContext("2d");
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const scale = window.devicePixelRatio || 1;
  canvas.width = w * scale;
  canvas.height = h * scale;
  ctx.scale(scale, scale);
  const left = track ? start / track.length * w : 0;
  const right = track ? (start + duration) / track.length * w : w;
  if (track) {
    ctx.fillStyle = "#9e90ff22";
    ctx.fillRect(left, 0, right - left, h);
    ctx.fillStyle = "#bbb0ff";
    ctx.fillRect(left, 0, 2, h);
    ctx.fillRect(right - 2, 0, 2, h);
    for (const riser of track.risers || []) {
      const rStart = riser?.breath_start ?? riser?.start;
      const rEnd = riser?.breath_end ?? riser?.drop;
      if (rStart == null || rEnd == null || rEnd <= start || rStart >= start + duration) continue;
      const rx1 = w * Math.max(start, rStart) / track.length;
      const rx2 = w * Math.min(start + duration, rEnd) / track.length;
      ctx.fillStyle = "#b388ff88";
      ctx.fillRect(rx1, 0, Math.max(2, rx2 - rx1), 4);
    }
    for (const [drop] of track.drops || []) {
      const dx = w * drop / track.length;
      if (drop >= start && drop < start + duration) {
        ctx.fillStyle = "#ffb86c38";
        ctx.fillRect(dx - 0.5, 0, 2, h);
      }
    }
    ctx.fillStyle = "#90efd3";
    for (const [beat, , strength] of track.beats) {
      if (strength > .7 && beat >= start && beat < start + duration) {
        ctx.fillRect(w * beat / track.length, h - 5, 2, 5);
      }
    }
    ctx.fillStyle = "#7af0ff";
    for (const stamp of userCuts) {
      if (stamp >= start && stamp <= start + duration) {
        const cx = w * stamp / track.length;
        ctx.fillRect(cx - 1, 0, 2.5, h);
      }
    }
    if (lengthConfirmed) {
      ctx.fillStyle = "#ffffffcc";
      ctx.fillRect(left - 3, h / 2 - 10, 6, 20);
      ctx.fillRect(right - 3, h / 2 - 10, 6, 20);
    }
    for (const [drop] of track.drops || []) {
      const dx = w * drop / track.length;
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
    const level = track ? bars[Math.floor(x / w * bars.length)] : placeholder;
    const height = Math.max(2, level * (h - 18));
    ctx.fillStyle = !track ? "#8477cf77" : x < left || x > right ? "#66688b" : "#c1b8ff";
    ctx.fillRect(x, (h - height) / 2, 2.5, height);
  }
  if (track && (playing || lengthConfirmed)) {
    const now = playing ? playFrom + (context.currentTime - playTime) : playhead;
    ctx.fillStyle = "white";
    ctx.fillRect(now / track.length * w, 0, 2, h);
  }
}

function stop() {
  if (playing) {
    if (context) {
      playhead = Math.max(start, Math.min(start + duration, playFrom + (context.currentTime - playTime)));
    }
    playing.onended = null;
    playing.stop();
    playing.disconnect();
    playing = null;
  }
  $("listen").querySelector("use").setAttribute("href", "#play");
  $("listen").setAttribute("aria-label", "Play selected section");
  draw();
}

function highlightStart(seconds = lengthConfirmed ? lockedDuration : duration) {
  if (!track) return 0;
  const key = Math.round(seconds);
  return track.starts[key] ?? track.starts[String(key)] ?? 0;
}

function keepSection() {
  userCuts = userCuts.filter(stamp => stamp >= start + 0.3 && stamp <= start + duration - 0.3);
  playhead = Math.max(start, Math.min(start + duration, playhead || start));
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
  keepSection();
  update();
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
  keepSection();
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
  keepSection();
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
    return Math.max(start, Math.min(start + duration, playFrom + (context.currentTime - playTime)));
  }
  return Math.max(start, Math.min(start + duration, playhead || start));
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
  marking = false;
  playhead = start;
  keepSection();
  update();
}

function changeLength() {
  stop();
  lengthConfirmed = false;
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
$("clearMarks").onclick = () => { userCuts = []; update(); };
if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
  window.addEventListener("keydown", e => {
    if (e.key !== "m" && e.key !== "M") return;
    const tag = (e.target?.tagName || "").toUpperCase();
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (lengthConfirmed && track) { e.preventDefault(); markAtPlayhead(); }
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
  return (e.clientX - rect.left) / rect.width * track.length;
}
function hitEdge(e) {
  if (!lengthConfirmed || !track) return "";
  const rect = wave.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const left = start / track.length * rect.width;
  const right = (start + duration) / track.length * rect.width;
  if (Math.abs(x - left) <= 10) return "start";
  if (Math.abs(x - right) <= 10) return "end";
  return "";
}
wave.onpointerdown = e => {
  if (!track) return;
  try { wave.setPointerCapture(e.pointerId); } catch {}
  const at = pointerTime(e);
  const edge = hitEdge(e);
  waveDrag = {x: e.clientX, moved: false, mode: "move"};
  if (edge) waveDrag.mode = edge;
  else if (lengthConfirmed && marking && at >= start && at <= start + duration) waveDrag.mode = "mark";
  else if (lengthConfirmed && at >= start && at <= start + duration) waveDrag.mode = "seek";
  grab = at >= start && at <= start + duration ? at - start : duration / 2;
  if (waveDrag.mode === "move") position(at - grab);
};
wave.onpointermove = e => {
  if (!wave.hasPointerCapture(e.pointerId) || !waveDrag) return;
  if (Math.abs(e.clientX - waveDrag.x) > 4) waveDrag.moved = true;
  if (!waveDrag.moved) return;
  const at = pointerTime(e);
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
  if (!waveDrag.moved) {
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
  const begin = Math.max(start, Math.min(start + duration - 0.05, from));
  const remain = Math.max(0.05, start + duration - begin);
  playing = context.createBufferSource();
  playing.buffer = buffer;
  playing.connect(context.destination);
  playing.onended = () => { playhead = start + duration; stop(); };
  playTime = context.currentTime;
  playFrom = begin;
  playhead = begin;
  playing.start(0, begin, remain);
  $("listen").querySelector("use").setAttribute("href", "#stop");
  $("listen").setAttribute("aria-label", "Stop playback");
  function tick() {
    if (playing) { draw(); requestAnimationFrame(tick); }
  }
  tick();
}

async function jumpPlay(stamp) {
  playhead = Math.max(start, Math.min(start + duration, stamp));
  await playFromPoint(playhead);
}

$("listen").onclick = async () => {
  if (playing) return stop();
  const from = playhead >= start + duration - 0.08 ? start : Math.max(start, playhead || start);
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
    const waveform = Array(1300).fill(0);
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
  $("videoTitle").textContent = name;
  $("videoMessage").textContent = "";
  $("video").src = src;
  $("player").showModal();
}
$("video").onerror = () => {
  $("videoMessage").textContent = $("videoTitle").textContent === "Finished edit"
    ? "This edit could not be played. Open the file from the output folder."
    : "This preview is unavailable. Try a different clip.";
};
$("player").onclose = () => {
  $("video").removeAttribute("src");
  $("video").load();
};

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
  info.append(element("strong", clip.name), element("p", details));
  if (clip.description) info.append(element("p", clip.description));
  info.title = `${clip.name}\n${details}${clip.description ? "\n" + clip.description : ""}`;
  label.append(info);
  const play = element("button", "Preview");
  play.disabled = !!clip.unavailable;
  play.onclick = () => preview(clip.name, `/media/${clip.id}`);
  const remove = element("button", "Delete");
  remove.className = "danger";
  remove.onclick = () => askDelete([clip.id], `Delete “${clip.name}” and all of its saved data?`);
  row.append(label, play, remove);
  return row;
}

function folderBlock(name, items) {
  const block = element("section"), head = element("div"), body = element("div");
  const label = element("label"), check = element("input"), title = element("strong", name);
  const count = element("small");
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
  label.append(check, title, count);
  head.append(label, toggle, remove);
  for (const clip of items) body.append(clipRow(clip));
  block.append(head, body);
  return block;
}

function renderClips() {
  const box = $("clips");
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
  // A readable container alone doesn't guarantee the frames can be decoded.
  // Keep unpreviewable footage opt-in so it cannot silently spoil the edit.
  clip.selected = !clip.unavailable;
  clip.folder = clip.folder || "Clips";
  clips.set(clip.id, clip);
  renderClips();
  update();
}

async function importClips(items) {
  await task("Preparing clips…", async () => {
    for (const [i, item] of items.entries()) {
      const progress = `${i + 1} of ${items.length}`;
      try {
        notice(`Checking clip ${progress}…`, true);
        if (item.size > 2 * 1024 ** 3) throw Error("Clip exceeds 2 GB.");
        const clip = await api("/clip", item, {"X-Name": encodeURIComponent(item.name),
                                               "X-Low": $("lowRes").checked ? "1" : "0"});
        await addClip(clip, progress);
      } catch (error) {
        issue(`${item.name}: ${error.message}`);
      }
    }
  });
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
  await task("Choose a clip folder in the window that opened…", async () => {
    const result = await api("/pick", {low: $("lowRes").checked});
    if (!result.folder) return;
    $("folderPath").textContent = result.folder;
    result.issues.forEach(issue);
    skipped = result.skipped || 0;
    added = result.clips.length;
    for (const [i, clip] of result.clips.entries()) {
      await addClip(clip, `${i + 1} of ${result.clips.length}`);
    }
  });
  if (!added && skipped) notice(`${skipped} clips already added.`);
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
  if (!tags) {
    notice("Enter at least one Sakugabooru tag.");
    return;
  }
  $("sakuga").close();
  let added = 0, skipped = 0, got = 0;
  task(`Downloading up to ${count} Sakugabooru clips…`, async () => {
    const result = await api("/sakuga", {tags, count});
    if (result.folder) $("folderPath").textContent = result.folder;
    result.issues.forEach(issue);
    skipped = result.skipped || 0;
    added = result.clips.length;
    got = result.downloaded ?? added;
    for (const [i, clip] of result.clips.entries()) {
      await addClip(clip, `${i + 1} of ${result.clips.length}`);
    }
  }).then(() => {
    if (got && got < count) notice(`Saved ${got} of ${count} clips. The rest were too long, too short, or already here.`);
    else if (!added && skipped) notice(`${skipped} clips already added.`);
    else if (added) notice(`Added ${added} Sakugabooru clip${added === 1 ? "" : "s"}.`);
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
update();
