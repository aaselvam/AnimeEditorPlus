// Dependency-free smoke test for the browser controller, without opening a browser.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");

const read = name => fs.readFileSync(path.join(__dirname, "../src/app", name), "utf8");

test("duration, highlight, editable start, footage gate and stereo selection", () => {
  const elements = new Map();
  for (const [, id] of read("index.html").matchAll(/\bid="([^"]+)"/g)) {
    elements.set(id, {
      setAttribute() {}, classList: {toggle() {}},
      querySelector: () => ({setAttribute() {}}),
      getContext: () => ({scale() {}, fillRect() {}})
    });
  }
  const get = id => elements.get(id);
  get("presets").children = [15, 30, 45, 60].map(n => ({textContent: `${n}s`, setAttribute() {}}));
  get("effects").value = "xml";
  get("results").hidden = true;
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
  evaluate(`
    track = {length: 50, beats: [], starts: {15: 20, 30: 10, 45: 5}};
    clips.set("a", {seconds: 20, selected: true});
    update();
  `);
  assert.equal(get("generate").disabled, true);
  assert.equal(get("presets").children[3].disabled, true);
  get("presets").children[0].onclick();
  assert.equal(get("start").value, 20);
  assert.equal(get("generate").disabled, false);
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
  assert.equal(samples.length, 15 * 48000 * 2);
  assert.deepEqual([...samples.slice(0, 4)], [16384, -32767, 0, 0]);
  evaluate(`clips.get("a").selected = false; update()`);
  assert.equal(get("generate").disabled, true);
});
