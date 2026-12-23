// Dependency-free smoke test for the browser controller, without opening a browser.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");

const read = name => fs.readFileSync(path.join(__dirname, "../src/app", name), "utf8");

test("duration, highlight, editable start, footage gate and stereo selection", () => {
  const elements = new Map();
  const drawnFills = [];
  for (const [, id] of read("index.html").matchAll(/\bid="([^"]+)"/g)) {
    elements.set(id, {
      setAttribute() {}, classList: {toggle() {}},
      querySelector: () => ({setAttribute() {}}),
      getContext: () => ({
        scale() {},
        set fillStyle(v) { this._fill = v; },
        get fillStyle() { return this._fill; },
        fillRect(x, y, w, h) { drawnFills.push({fill: this._fill, x, y, w, h}); }
      })
    });
  }
  const get = id => elements.get(id);
  get("presets").children = [15, 30, 45, 60].map(n => ({textContent: `${n}s`, setAttribute() {}}));
  const sandbox = vm.createContext({
    document: {
      documentElement: {dataset: {tools: "no"}},
      getElementById: get, querySelector: () => ({})
    },
    window: {addEventListener() {}},
    ResizeObserver: class { observe() {} }
  });
  const evaluate = code => vm.runInContext(code, sandbox);
  evaluate(read("app.js"));
  assert.equal(get("generate").disabled, true);
  assert.equal(get("seconds").textContent, "30 s");
  assert.ok(read("index.html").includes('id="look"'));
  assert.ok(read("index.html").includes('id="framing"'));
  assert.ok(read("index.html").includes('id="fxIntensity"'));
  assert.ok(read("index.html").includes('id="interp"'));
  assert.ok(read("index.html").includes('id="markNow"'));
  assert.ok(read("index.html").includes('id="selectAll"'));
  assert.ok(read("index.html").includes('id="selectNone"'));
  assert.ok(read("index.html").includes('id="deleteSelected"'));
  assert.ok(read("index.html").includes('id="clipFilter"'));
  assert.ok(read("index.html").includes('id="lowRes" checked'));
  assert.ok(read("index.html").includes('id="themeToggle"'));
  assert.ok(read("index.html").includes('id="tabEdits"'));
  assert.ok(read("index.html").includes('id="playheadScrub"'));
  assert.ok(read("index.html").includes('id="snapStart"'));
  assert.ok(read("index.html").includes('id="embedSelected"'));
  assert.ok(read("index.html").includes('id="confirmEditDelete"'));
  assert.ok(read("app.js").includes("fx_intensity"));
  assert.ok(read("app.js").includes("/delete"));
  assert.ok(read("app.js").includes("/edits/delete"));
  assert.ok(read("app.js").includes("/embeddings"));
  assert.ok(read("app.js").includes("/songpick"));
  assert.ok(read("app.js").includes("/songfile"));

  // Theme toggle switches dark <-> light
  assert.equal(sandbox.document.documentElement.dataset.theme, "dark");
  get("themeToggle").onclick();
  assert.equal(sandbox.document.documentElement.dataset.theme, "light");
  get("themeToggle").onclick();
  assert.equal(sandbox.document.documentElement.dataset.theme, "dark");

  // View tab switcher
  get("tabEdits").onclick();
  assert.equal(get("editorView").hidden, true);
  assert.equal(get("editsView").hidden, false);
  get("tabEditor").onclick();
  assert.equal(get("editorView").hidden, false);
  assert.equal(get("editsView").hidden, true);

  evaluate(`
    track = {length: 50, beats: [[22, 0.4, 0.9]], drops: [[24, 1.0], [42, 0.8]], starts: {15: 20, 30: 10, 45: 5}};
    clips.set("a", {seconds: 20, selected: true});
    update();
  `);
  // Playhead is movable even BEFORE confirming length, and Snap Start moves selection to playhead
  get("playheadScrub").oninput({target: {value: 12.5}});
  assert.equal(evaluate("playhead"), 12.5);
  assert.equal(get("playheadTime").textContent, "0:12.5");
  assert.ok(drawnFills.some(item => item.fill === "#ffffff"), "Expected movable playhead needle before length confirm");

  assert.equal(get("generate").disabled, true);
  assert.equal(get("presets").children[3].disabled, true);
  get("presets").children[0].onclick();
  assert.equal(get("start").value, 20);
  get("playheadScrub").oninput({target: {value: 12.5}});
  get("snapStart").onclick();
  assert.equal(get("start").value, 12.5);
  get("suggest").onclick();
  assert.equal(get("start").value, 20);
  assert.equal(get("generate").disabled, true);
  get("confirmLength").onclick();
  assert.equal(get("generate").disabled, false);
  // Confirming length automatically zooms into the highlighted section
  assert.equal(evaluate("zoomed"), true);
  assert.ok(evaluate("viewRange().vStart") > 0, "Expected zoomed viewStart > 0");
  assert.ok(evaluate("viewRange().vEnd") < 50, "Expected zoomed viewEnd < full length");
  assert.equal(get("toggleZoom").hidden, false);
  get("toggleZoom").onclick();
  assert.equal(evaluate("zoomed"), false);
  assert.equal(evaluate("viewRange().vStart"), 0);
  get("toggleZoom").onclick();
  assert.equal(evaluate("zoomed"), true);

  get("startEarlier").onclick();
  assert.equal(get("start").value, 19.9);
  get("endLater").onclick();
  assert.ok(Math.abs(evaluate("duration") - 15.2) < 1e-6);
  evaluate("marking = true; toggleMark(24)");
  assert.deepEqual([...evaluate("userCuts")], [24]);
  evaluate("playhead = 26");
  assert.equal(evaluate("playhead"), 26);
  get("markNow").onclick();
  assert.deepEqual([...evaluate("userCuts")], [24, 26]);
  // Moving an existing transition mark updates its timestamp and keeps list sorted
  evaluate("moveMark(0, 27.4, true)");
  assert.deepEqual([...evaluate("userCuts")], [26, 27.4]);
  evaluate("moveMark(1, 24, true)");
  assert.deepEqual([...evaluate("userCuts")], [24, 26]);
  assert.ok(drawnFills.some(item => item.fill === "#7af0ff"), "Expected user cut marker fill");
  // Waveform renders both strong beat ticks (#90efd3) and detected beat drop markers (#ffb86c).
  assert.ok(drawnFills.some(item => item.fill === "#90efd3"), "Expected strong beat marker fill");
  assert.ok(drawnFills.some(item => item.fill === "#ffb86c"), "Expected in-window drop marker fill");
  assert.ok(drawnFills.some(item => item.fill === "#ffb86c66"), "Expected out-of-window drop marker fill");
  get("changeLength").onclick();
  get("presets").children[0].onclick();
  get("confirmLength").onclick();
  get("start").onchange({target: {value: 49}});
  assert.equal(get("start").value, 35);
  get("suggest").onclick();
  assert.equal(get("start").value, 20);
  const samples = evaluate(`
    const left = new Float32Array(50 * 48000);
    const right = new Float32Array(left.length);
    left[20 * 48000] = .5;
    right[20 * 48000] = -1;
    buffer = {numberOfChannels: 2, getChannelData: i => i ? right : left};
    pcmSection();
  `);
  assert.equal(samples.length, Math.round(evaluate("duration") * 48000) * 2);
  assert.deepEqual([...samples.slice(0, 4)], [16384, -32767, 0, 0]);
  evaluate(`clips.get("a").selected = false; update()`);
  assert.equal(get("generate").disabled, true);
});
