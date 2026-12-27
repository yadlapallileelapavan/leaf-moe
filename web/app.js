"use strict";
const $ = (s) => document.querySelector(s);
const EXPERTS = "ABCD", COLOURS = ["#1b5fc4", "#f2b600", "#b8256f", "#6fd0c4"];
const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
const store = { get: (k) => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch {} } };
const state = { lang: store.get("lang") || "te", view: "attention", layer: 0, cell: null, photo: null, truth: null, out: null, message: null, slide: 1 };
const t = () => TEXT[state.lang];
const disease = (i) => DISEASES[i][state.lang];
let info, model, results;

ort.env.wasm.wasmPaths = new URL("vendor/", location.href).href;
ort.env.wasm.numThreads = 1;
const openModel = (file) => ort.InferenceSession.create("model/" + file, { executionProviders: ["wasm"] });
const getJSON = async (path) => { const r = await fetch(path); if (!r.ok) throw new Error(path + " " + r.status); return r.json(); };

// ------------------------------------------------------------ photo to numbers
/** Middle square of the photo, averaged down to 96 x 96, as in training. */
function prepare(source, w, h) {
  const n = info.size, big = n * 4, side = Math.min(w, h);
  const c = el("canvas", { width: big, height: big }), g = c.getContext("2d", { willReadFrequently: true });
  g.imageSmoothingQuality = "high";
  g.fillStyle = "#fff"; g.fillRect(0, 0, big, big);
  g.drawImage(source, (w - side) / 2, (h - side) / 2, side, side, 0, 0, big, big);
  const px = g.getImageData(0, 0, big, big).data, x = new Float32Array(3 * n * n);
  for (let r = 0; r < big; r++) for (let q = 0; q < big; q++) {
    const at = (r >> 2) * n + (q >> 2), i = 4 * (r * big + q);
    for (let k = 0; k < 3; k++) x[k * n * n + at] += px[i + k] / (255 * 16);
  }
  return x;
}

/** Share of the photo that is more green or yellow than blue, like a leaf. */
function leafShare(x) {
  const n = info.size ** 2;
  let hit = 0;
  for (let i = 0; i < n; i++) if (Math.max(x[i], x[n + i]) - x[2 * n + i] > info.leaf_colour) hit++;
  return hit / n;
}

const softmax = (v) => { const m = Math.max(...v), e = v.map((a) => Math.exp(a - m)), s = e.reduce((a, b) => a + b, 0); return e.map((a) => a / s); };

async function analyse(x) {
  const n = info.size, start = performance.now();
  const o = await model.run({ photo: new ort.Tensor("float32", x, [1, 3, n, n]) });
  const ms = performance.now() - start;
  const probs = softmax([...o.logits.data]), order = probs.map((_, i) => i).sort((a, b) => probs[b] - probs[a]);
  return { probs, order, ms, cam: o.cam.data, attention: o.attention.data, gates: o.gates.data, leaf: leafShare(x) };
}

// -------------------------------------------------------------------- drawing
/** 0..1 per patch, for the view that is on. */
function light() {
  const N = info.grid ** 2, top = state.out.order[0];
  const v = state.view === "cam" ? state.out.cam.slice(top * N, (top + 1) * N) : state.out.attention;
  // from the lowest patch to the 95th percentile, so a few extreme patches do not hide the rest
  const a = Array.from(v, (b) => (state.view === "cam" ? Math.max(0, b) : b)), s = [...a].sort((b, c) => b - c);
  const lo = s[0], hi = s[Math.floor(0.95 * (s.length - 1))];
  return a.map((b) => Math.min(1, (b - lo) / (hi - lo || 1)));
}

const gate = (layer, cell, e) => state.out.gates[(layer * info.grid ** 2 + cell) * info.experts + e];
const expertOf = (layer, cell) => [0, 1, 2, 3].reduce((b, e) => (gate(layer, cell, e) > gate(layer, cell, b) ? e : b), 0);

/** Middle of the 2 x 2 patches that got the most attention, 0..1 from the top left. The lens shows about that much. */
function spot() {
  const G = info.grid, a = state.out.attention;
  let best = -1, at = [0.5, 0.5];
  for (let r = 0; r < G - 1; r++) for (let q = 0; q < G - 1; q++) {
    const i = r * G + q, sum = a[i] + a[i + 1] + a[i + G] + a[i + G + 1];
    if (sum > best) { best = sum; at = [(q + 1) / G, (r + 1) / G]; }
  }
  return at;
}

/** A hand lens over that spot: the same photo, twice as large. */
function lens(g, S) {
  const R = 0.17 * S, half = R / 2, edge = 14, k = state.photo.width / S, near = (v, m) => Math.min(S - m, Math.max(m, v));
  const [x, y] = spot().map((v) => S * (0.5 + (v - 0.5) * state.slide));
  const cx = near(x, R + edge), cy = near(y, R + edge), sx = near(x, half), sy = near(y, half);
  const ring = () => { g.beginPath(); g.arc(cx, cy, R, 0, 2 * Math.PI); };
  g.save();
  g.shadowColor = "rgb(0 0 0 / .5)"; g.shadowBlur = 24; g.shadowOffsetY = 8;
  ring(); g.fillStyle = "#1b221d"; g.fill();
  g.restore();
  g.save();
  ring(); g.clip();
  g.drawImage(state.photo, (sx - half) * k, (sy - half) * k, R * k, R * k, cx - R, cy - R, 2 * R, 2 * R);
  g.restore();
  ring(); g.lineWidth = 9; g.strokeStyle = "#f5f6f3"; g.stroke();
  g.beginPath(); g.arc(cx, cy, R + 5, 0, 2 * Math.PI); g.lineWidth = 1.5; g.strokeStyle = "rgb(27 34 29 / .55)"; g.stroke();
}

/** The lens moves once, from the middle to the spot, when a new photo is checked. */
function slide() {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const mine = ticket, start = performance.now();
  state.slide = 0;
  const step = (now) => {
    if (mine !== ticket) return;
    const p = Math.min(1, Math.max(0, now - start) / 450);
    state.slide = 1 - (1 - p) ** 3;
    draw();
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function draw() {
  const c = $("#view"), g = c.getContext("2d"), S = c.width, G = info.grid, p = S / G;
  if (!state.photo) return;
  g.drawImage(state.photo, 0, 0, S, S);
  const blocked = !state.out || state.message;
  if (!blocked && (state.view === "cam" || state.view === "attention")) {
    // a spotlight: patches that did not matter are darkened, the rest keep their real colour
    const small = el("canvas", { width: G, height: G }), sg = small.getContext("2d"), d = sg.createImageData(G, G);
    light().forEach((v, i) => { d.data[4 * i + 1] = 18; d.data[4 * i + 2] = 10; d.data[4 * i + 3] = 135 * (1 - v); });
    sg.putImageData(d, 0, 0);
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
    g.drawImage(small, 0, 0, S, S);
    if (state.view === "attention") lens(g, S);
  }
  if (!blocked && state.view === "experts") {
    g.font = `600 ${p * 0.42}px "Anek Telugu", sans-serif`;
    g.textAlign = "center"; g.textBaseline = "middle";
    for (let i = 0; i < G * G; i++) {
      const e = expertOf(state.layer, i), x = (i % G) * p, y = Math.floor(i / G) * p;
      g.globalAlpha = 0.62; g.fillStyle = COLOURS[e]; g.fillRect(x + 1, y + 1, p - 2, p - 2);
      g.globalAlpha = 1; g.fillStyle = e % 2 ? "#17231b" : "#fff"; g.fillText(EXPERTS[e], x + p / 2, y + p / 2 + 1);
    }
    if (state.cell !== null) { g.lineWidth = 6; g.strokeStyle = "#fff"; g.strokeRect((state.cell % G) * p, Math.floor(state.cell / G) * p, p, p); g.lineWidth = 2; g.strokeStyle = "#17231b"; g.strokeRect((state.cell % G) * p, Math.floor(state.cell / G) * p, p, p); }
  }
  c.setAttribute("aria-label", state.out && !blocked ? disease(state.out.order[0])[0] : t().viewPhoto);
}

function explain() {
  const box = $("#explain");
  box.replaceChildren();
  $("#views").querySelectorAll("button").forEach((b) => { b.setAttribute("aria-checked", b.dataset.view === state.view); b.tabIndex = b.dataset.view === state.view ? 0 : -1; });
  $("#how").hidden = !state.out || !!state.message;
  $("#sample-tag").hidden = !state.out || state.truth === null || (state.view === "experts" && !state.message);   // it would cover patches
  if (!state.out || state.message) return;
  const name = disease(state.out.order[0])[0];
  box.append(el("p", { textContent: { photo: t().notePhoto, cam: t().noteCam(name), attention: t().noteAttention, experts: t().noteExperts }[state.view] }));
  if (state.view !== "experts") return;
  const N = info.grid ** 2, count = [0, 0, 0, 0];
  for (let i = 0; i < N; i++) count[expertOf(state.layer, i)]++;
  const key = el("div", { className: "key" });
  count.forEach((v, e) => key.append(el("span", {}, el("i", { className: "dot " + EXPERTS[e], textContent: EXPERTS[e], style: "font-style:normal" }), String(v))));
  const layers = el("div", { className: "layers" });
  for (let l = 0; l < info.depth; l++) {
    const b = el("button", { type: "button", textContent: `${t().layer} ${l + 1}`, onclick: () => { state.layer = l; draw(); explain(); $("#explain").querySelectorAll(".layers button")[l].focus(); } });
    b.setAttribute("aria-pressed", l === state.layer);
    layers.append(b);
  }
  box.append(key, layers);
  if (state.cell !== null) { const e = expertOf(state.layer, state.cell); box.append(el("p", { textContent: t().cell(EXPERTS[e], Math.round(100 * gate(state.layer, state.cell, e))) })); }
}

function result() {
  const box = $("#result"), o = state.out, pct = (v) => Math.min(99, Math.round(100 * v));
  box.replaceChildren();
  if (state.message) { box.append(el("h1", { textContent: t()[state.message + "Title"] || "" }), el("p", { textContent: t()[state.message] })); }
  if (!o) return;
  if (!state.message) {
    const [name, signs, steps, note] = disease(o.order[0]), todo = el("dd");
    if (note) todo.append(el("p", { textContent: note }));
    todo.append(steps.length > 1 ? el("ol", {}, ...steps.map((s) => el("li", { textContent: s }))) : el("p", { textContent: steps[0] }));
    if (o.order[0] !== 9) todo.append(el("p", { className: "officer", textContent: t().officer }));
    const dl = el("dl", {}, el("dt", { textContent: t().todo }), todo, el("dt", { textContent: t().signs }), el("dd", { textContent: signs }));
    box.append(el("h1", { textContent: name }), el("p", { className: "sure", textContent: t().sure(pct(o.probs[o.order[0]])) }), dl);
  } else if (state.message === "unsure") {
    box.append(el("p", { className: "other", textContent: `${t().maybe}: ${o.order.slice(0, 2).map((i) => `${disease(i)[0]} (${pct(o.probs[i])}%)`).join(", ")}` }));
  }
  if (state.truth !== null) box.append(el("p", { className: "other", textContent: t().truth(disease(state.truth)[0]) }));
  box.append(el("p", { className: "here", textContent: t().here(o.ms.toFixed(o.ms < 10 ? 1 : 0)) }));
}

const show = () => { draw(); explain(); result(); };

/** On a phone the maps are folded away. While they are open, the photo stays at the top of the screen. */
function unfold(open) {
  $("#check").classList.toggle("open", open);
  $("#how-open").setAttribute("aria-expanded", open);
}

/** Show a new answer from the top: photo first, then the name. */
function toAnswer() {
  unfold(false);
  if ($("#photo").getBoundingClientRect().top < 0) scrollTo(0, 0);
}

let ticket = 0;
async function check(source, w, h, truth = null) {
  const mine = ++ticket, side = Math.min(w, h);
  const size = Math.min(1440, Math.max(720, side));                // sharp enough for the lens
  const c = el("canvas", { width: size, height: size }), g = c.getContext("2d");
  g.imageSmoothingQuality = "high";
  g.fillStyle = "#fff"; g.fillRect(0, 0, size, size);
  g.drawImage(source, (w - side) / 2, (h - side) / 2, side, side, 0, 0, size, size);
  const out = await analyse(prepare(source, w, h));
  if (mine !== ticket) return;                                  // a newer photo was chosen meanwhile
  Object.assign(state, { photo: c, truth, out, cell: null });
  state.message = out.leaf < info.leaf_min ? "noLeaf" : out.probs[out.order[0]] < info.sure_min ? "unsure" : null;
  $("#wait").hidden = true;
  state.slide = 1;
  show();
  if (!state.message && state.view === "attention") slide();
}

async function fromFile(input) {
  const file = input.files[0];
  input.value = "";
  if (!file || !model) return;
  document.querySelectorAll("#samples button").forEach((b) => b.setAttribute("aria-pressed", false));
  try {
    const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
    await check(bmp, bmp.width, bmp.height);
    toAnswer();
  } catch { Object.assign(state, { out: null, truth: null, message: "badPhoto" }); show(); toAnswer(); }
}

// ----------------------------------------------------------------- speed page
let speedRows = null;
const agent = () => { const m = navigator.userAgent.match(/\(([^)]*)\)/); return m ? m[1] : navigator.userAgent; };

function speedTable() {
  const out = $("#speed-out");
  out.replaceChildren();
  $("#copy").hidden = !speedRows;
  if (!speedRows) return;
  const head = el("tr", {}, ...[t().model, t().typical, t().slow, t().file].map((x, i) => el("th", { textContent: x, className: i ? "n" : "" })));
  const body = speedRows.map((r) => el("tr", { className: r.key === "student" ? "ours" : "" }, el("td", { textContent: t().names[r.key] }), ...[`${r.p50.toFixed(1)} ms`, `${r.p95.toFixed(1)} ms`, `${r.mb.toFixed(1)} MB`].map((x) => el("td", { textContent: x, className: "n" }))));
  out.append(el("table", {}, el("thead", {}, head), el("tbody", {}, ...body)));
}

async function measure() {
  const run = $("#run"), note = $("#speed-note"), n = info.size, x = new Float32Array(3 * n * n).map(() => Math.random());
  run.disabled = true; speedRows = null; speedTable();
  try {
    const rows = [], open = {};
    for (const key of ["student", "dense", "teacher"]) {
      const bytes = await (await fetch(`model/${key}.onnx`)).arrayBuffer();
      open[key] = { s: await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] }), mb: bytes.byteLength / 1e6, times: [] };
    }
    const feed = { photo: new ort.Tensor("float32", x, [1, 3, n, n]) };
    // take turns, so that a phone slowing down affects all three the same way
    for (let round = -2; round < 10; round++) for (const [key, m] of Object.entries(open)) {
      note.textContent = t().speedBusy(t().names[key]);
      for (let i = 0; i < 10; i++) { const a = performance.now(); await m.s.run(feed); if (round >= 0) m.times.push(performance.now() - a); }
      await new Promise((r) => setTimeout(r));
    }
    for (const [key, m] of Object.entries(open)) { m.times.sort((a, b) => a - b); rows.push({ key, p50: m.times[50], p95: m.times[95], mb: m.mb }); m.s.release(); }
    speedRows = rows;
    note.textContent = t().speedDone;
  } catch { note.textContent = t().failed; }
  run.disabled = false;
  speedTable();
}

// --------------------------------------------------------------- project page
function project() {
  const box = $("#project-out");
  box.replaceChildren();
  if (results) box.innerHTML = PROJECT[state.lang](results, info);      // our own text only, never user input
}

// ----------------------------------------------------------------- page set-up
function page() {
  const id = ["check", "speed", "project"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "check";
  document.querySelectorAll("main > section").forEach((s) => (s.hidden = s.id !== id));
  document.querySelectorAll("nav a").forEach((a) => (a.hash.slice(1) === id ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
  scrollTo(0, 0);
}

function translate() {
  document.documentElement.lang = state.lang;
  document.querySelectorAll("[data-t]").forEach((n) => (n.textContent = t()[n.dataset.t]));
  $("#lang").textContent = t().other;
  $("#lang").lang = state.lang === "te" ? "en" : "te";
  if (info) { show(); speedTable(); project(); sampleNames(); }
}

const sampleNames = () => document.querySelectorAll("#samples button").forEach((b) => b.setAttribute("aria-label", disease(+b.dataset.label)[0]));

function sampleButton(s) {
  const img = el("img", { src: "samples/" + s.file, alt: "", width: 256, height: 256 });
  const b = el("button", { type: "button", onclick: async () => {
    document.querySelectorAll("#samples button").forEach((o) => o.setAttribute("aria-pressed", o === b));
    try { await img.decode(); } catch { return; }
    await check(img, img.naturalWidth, img.naturalHeight, s.label);
    toAnswer();
  } }, img);
  img.onerror = () => b.remove();
  b.dataset.label = s.label;
  b.setAttribute("aria-pressed", false);
  return b;
}

async function start() {
  translate(); page();
  addEventListener("hashchange", page);
  $("#lang").onclick = () => { state.lang = state.lang === "te" ? "en" : "te"; store.set("lang", state.lang); translate(); };
  $("#camera").onchange = (e) => fromFile(e.target);
  $("#gallery").onchange = (e) => fromFile(e.target);
  $("#how-open").onclick = () => {
    const open = $("#how-open").getAttribute("aria-expanded") !== "true";
    unfold(open);
    if (open) $("#how").scrollIntoView({ block: "start" });
  };
  $("#run").onclick = measure;
  $("#copy").onclick = async () => {
    const lines = [agent(), ...speedRows.map((r) => `${TEXT.en.names[r.key]}: median ${r.p50.toFixed(2)} ms, p95 ${r.p95.toFixed(2)} ms, ${r.mb.toFixed(2)} MB`)].join("\n");
    try { await navigator.clipboard.writeText(lines); $("#speed-note").textContent = t().copied; } catch { $("#speed-note").textContent = lines; }
  };
  const views = [...$("#views").children];
  views.forEach((b, i) => {
    b.onclick = () => { state.view = b.dataset.view; if (info) { draw(); explain(); } };
    b.onkeydown = (e) => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { const n = views[(i + d + 4) % 4]; n.click(); n.focus(); } };
  });
  $("#view").onclick = (e) => {
    if (state.view !== "experts" || !state.out || state.message) return;
    const r = e.target.getBoundingClientRect(), G = info.grid, at = (v) => Math.min(G - 1, Math.floor(v * G));
    state.cell = at((e.clientY - r.top) / r.height) * G + at((e.clientX - r.left) / r.width);
    draw(); explain();
  };
  try {
    info = await getJSON("model/info.json");
    const [m, list] = await Promise.all([openModel("leaf.onnx"), getJSON("samples/list.json")]);
    model = m;
    $("#samples").append(...list.map(sampleButton));
    sampleNames();
    if (document.fonts) document.fonts.ready.then(() => state.out && draw());
    results = await getJSON("model/results.json").catch(() => null);
    project();
    $("#samples button").click();
  } catch (err) { console.error(err); $("#wait").textContent = t().failed; }
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
}
start();
