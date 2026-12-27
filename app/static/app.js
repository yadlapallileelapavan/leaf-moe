"use strict";
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const EXPERTS = [["A", "#0072ce"], ["B", "#e4572e"], ["C", "#00935e"], ["D", "#8e3fa8"]];
const NS = "http://www.w3.org/2000/svg";
const pct = (v, d = 1) => (100 * v).toFixed(d) + "%";
const num = v => v.toLocaleString("en-US");
const best = a => a.indexOf(Math.max(...a));

function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) k === "className" || k === "type" ? (n[k] = v) : n.setAttribute(k, v);
  n.append(...kids);
  return n;
}
function svg(tag, attrs = {}, parent, text) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text != null) n.textContent = text;
  if (parent) parent.append(n);
  return n;
}
async function api(path, body) {
  let r;
  try {
    r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : undefined);
  } catch { throw new Error("The server is not answering. Start it with: python app/server.py"); }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The server could not handle this request.");
  return data;
}
const tip = $("#tip");
function hover(node, text) {
  node.addEventListener("pointermove", e => {
    tip.textContent = typeof text === "function" ? text() : text;
    tip.hidden = !tip.textContent;
    tip.style.left = Math.max(8, Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8)) + "px";
    tip.style.top = Math.max(8, e.clientY - tip.offsetHeight - 10) + "px";
  });
  node.addEventListener("pointerleave", () => (tip.hidden = true));
}

/* ---------- pages ---------- */
function openPage() {
  const wanted = location.hash.slice(1), id = ["route", "train", "results", "how"].includes(wanted) ? wanted : "route";
  $$(".page").forEach(p => (p.hidden = p.id !== id));
  $$("nav a").forEach(a => a.hash === "#" + id ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  scrollTo(0, 0);
  if (id === "results") loadResults();
}
addEventListener("hashchange", openPage);

/* ---------- drawing pad ---------- */
const pad = $("#pad"), ctx = pad.getContext("2d", { willReadFrequently: true });
let source = null, reply = null, inking = false, ticket = 0;
function wipe() { ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, 256, 256); }
function paintGrid(c, grid, size) {
  grid.forEach((row, r) => row.forEach((v, k) => {
    const s = Math.round(255 * (1 - v));
    c.fillStyle = `rgb(${s},${s},${s})`; c.fillRect(k * size, r * size, size, size);
  }));
}
function at(e) { const b = pad.getBoundingClientRect(); return [(e.clientX - b.left) * 256 / b.width, (e.clientY - b.top) * 256 / b.height]; }
pad.addEventListener("pointerdown", e => {
  if (!source || source.grid) wipe();
  press(null); inking = true; source = {};
  Object.assign(ctx, { lineWidth: 24, lineCap: "round", lineJoin: "round", strokeStyle: "#000" });
  ctx.beginPath(); ctx.moveTo(...at(e)); ctx.lineTo(...at(e)); ctx.stroke();
  pad.setPointerCapture(e.pointerId);
});
pad.addEventListener("pointermove", e => { if (inking) { ctx.lineTo(...at(e)); ctx.stroke(); } });
for (const ev of ["pointerup", "pointercancel"]) pad.addEventListener(ev, () => {
  if (!inking) return;
  inking = false;
  const px = ctx.getImageData(0, 0, 256, 256).data, g = [];
  for (let r = 0; r < 64; r++) {          // 256 -> 64 by averaging 4x4 blocks
    const row = [];
    for (let c = 0; c < 64; c++) {
      let s = 0;
      for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) s += px[4 * ((r * 4 + y) * 256 + c * 4 + x)];
      row.push(1 - s / 4080);
    }
    g.push(row);
  }
  source = { drawing: g }; predict();
});
$("#clear").onclick = () => { wipe(); press(null); source = reply = null; ticket++; draw(); };
function press(b) { $$("#samples button").forEach(x => x.setAttribute("aria-pressed", x === b)); }
async function loadSamples() {
  (await api("/api/samples")).forEach((s, i) => {
    const c = el("canvas", { width: 8, height: 8 });
    paintGrid(c.getContext("2d"), s.grid, 1);
    const b = el("button", { type: "button", "aria-label": `Test image ${i % 3 + 1} of a ${s.label}` }, c);
    b.onclick = () => { paintGrid(ctx, s.grid, 32); press(b); source = { grid: s.grid, label: s.label }; predict(); };
    $("#samples").append(b);
    if (i === 9) b.click();
  });
}

/* ---------- prediction ---------- */
async function predict() {
  if (!source) return;
  const t = ++ticket, body = { top_k: +$("[name=k]:checked").value, temperature: +$("#temp").value };
  source.grid ? (body.grid = source.grid) : (body.drawing = source.drawing);
  try {
    const r = await api("/api/predict", body);
    if (t !== ticket) return;
    const fresh = !reply || String(r.input) !== String(reply.input);
    reply = r; draw(fresh);
  } catch (e) {
    if (t === ticket) { reply = null; draw(); $("#map-note").textContent = e.message; }
  }
}
$$("[name=k]").forEach(r => (r.onchange = predict));
$$("[name=who]").forEach(r => (r.onchange = () => draw(true)));
$("#temp").oninput = e => { $("#temp-out").value = e.target.value; predict(); };

/* ---------- route map ---------- */
const ROW = i => 46 + i * 32, STATION = [280, 660], IN = 78, MID = 470, END = 850;
function bend(x0, y0, x1, y1, early) {     // horizontal, 45 degrees, horizontal
  const slant = Math.min(Math.abs(y1 - y0), x1 - x0 - 12), s = early ? x0 + 6 : x1 - slant - 6;
  return `M${x0} ${y0}H${s}L${s + slant} ${y1}H${x1}`;
}
function station(map, x, e, n) {
  const y = ROW(1.5 + e * 4), h = Math.max(40, Math.min(7, 112 / Math.max(1, n)) * n + 14), g = svg("g", {}, map);
  svg("rect", { x: x - 15, y: y - h / 2, width: 30, height: h, rx: 15, class: "station" + (n ? "" : " closed") }, g);
  svg("circle", { cx: x, cy: y, r: 13, fill: n ? EXPERTS[e][1] : "#8b99a6" }, g);
  svg("text", { x, y: y + 6, "text-anchor": "middle", class: "letter" }, g, EXPERTS[e][0]);
}
function draw(animate) {
  const map = $("#map"), teacher = $("[name=who]:checked").value === "teacher", k = +$("[name=k]:checked").value;
  map.replaceChildren(); map.classList.remove("focus"); $("#inspect").replaceChildren();
  $$("[name=k]").forEach(r => (r.disabled = teacher));
  if (!reply) {
    $("#map-title").textContent = "Where each patch went";
    $("#map-note").textContent = "Draw a digit or pick a test image to see its sixteen patches travel through the experts.";
    $("#answer").value = "–"; $("#agree").textContent = ""; $("#bars").replaceChildren(); $("#cost").replaceChildren();
    for (const x of STATION) for (let e = 0; e < 4; e++) station(map, x, e, 0);
    return;
  }
  const motion = animate && !matchMedia("(prefers-reduced-motion:reduce)").matches;
  const heads = teacher ? reply.teacher.layers.map(l => `Teacher layer ${l}`) : ["Student layer 1", "Student layer 2"];
  $("#map-title").textContent = teacher ? "The teacher's favourite expert for each patch" : "Where each patch went";
  $("#map-note").textContent = teacher
    ? "The teacher runs all four experts on every patch. The lines show the expert it weighted most, which is what the student copies."
    : k === 1 ? "Each patch visits one expert in each layer. The other three are skipped, and that saves work."
    : `Each patch visits ${k} experts in each layer. A thicker line means the router gave that expert more weight.`;
  svg("text", { x: 46, y: 20, class: "head", "text-anchor": "middle" }, map, "Patch");
  heads.forEach((n, l) => svg("text", { x: STATION[l], y: 20, class: "head", "text-anchor": "middle" }, map, n));
  svg("text", { x: END, y: 20, class: "head", "text-anchor": "middle" }, map, "Answer");

  const tracks = svg("g", {}, map);
  reply[teacher ? "teacher" : "student"].routes.forEach((r, l) => {
    const visits = [[], [], [], []], x = STATION[l];
    r.probs.forEach((p, i) => (teacher ? [best(p)] : r.chosen[i]).forEach(e => visits[e].push({ i, p: p[e] })));
    visits.forEach((list, e) => {
      const gap = Math.min(7, 112 / Math.max(1, list.length));
      list.forEach((v, n) => {
        const y = ROW(1.5 + e * 4) + (n - (list.length - 1) / 2) * gap, w = teacher || k === 1 ? 4.5 : 0.8 + 5 * v.p;
        for (const d of [bend(l ? MID : IN, ROW(v.i), x, y, false), bend(x, y, l ? END : MID, ROW(v.i), true)]) {
          const p = svg("path", { d, class: "track", "data-t": v.i, stroke: EXPERTS[e][1], "stroke-width": w }, tracks);
          if (!motion) continue;
          const len = p.getTotalLength();
          p.style.setProperty("--len", len); p.style.strokeDasharray = len; p.style.animationDelay = l * 0.45 + "s"; p.classList.add("arrive");
          p.addEventListener("animationend", () => { p.style.strokeDasharray = ""; p.classList.remove("arrive"); });
        }
      });
    });
    visits.forEach((list, e) => station(map, x, e, list.length));
  });

  for (let i = 0; i < 16; i++) {
    const y = ROW(i), g = svg("g", { class: "token", tabindex: 0, role: "button", "aria-label": `Patch ${i + 1}: show router weights` }, map);
    const r0 = 2 * Math.floor(i / 4), c0 = 2 * (i % 4);
    svg("text", { x: 22, y: y + 5, "text-anchor": "middle", class: "muted" }, g, i + 1);
    for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) {
      const s = Math.round(255 * (1 - reply.input[r0 + a][c0 + b]));
      svg("rect", { x: 40 + b * 13, y: y - 13 + a * 13, width: 13, height: 13, fill: `rgb(${s},${s},${s})` }, g);
    }
    svg("rect", { x: 40, y: y - 13, width: 26, height: 26, fill: "none", stroke: "#0c2238", "stroke-width": 1.5 }, g);
    svg("rect", { x: 8, y: y - 16, width: 860, height: 32, class: "hit", rx: 4 }, g);
    const on = () => { map.classList.add("focus"); $$(".track", map).forEach(p => p.classList.toggle("on", +p.dataset.t === i)); inspect(i); };
    for (const ev of ["pointerenter", "focus", "click"]) g.addEventListener(ev, on);
  }
  map.onpointerleave = () => { map.classList.remove("focus"); inspect(null); };
  svg("line", { x1: END, x2: END, y1: ROW(0) - 8, y2: ROW(15) + 8, stroke: "#0c2238", "stroke-width": 6, "stroke-linecap": "round", "pointer-events": "none" }, map);
  inspect(null); answer();
}
function inspect(i) {
  const box = $("#inspect"), S = reply.student.routes, T = reply.teacher.routes;
  if (i == null) {
    const same = S.map((r, l) => r.probs.filter((p, t) => best(p) === best(T[l].probs[t])).length);
    box.replaceChildren(el("p", {}, `Student and teacher prefer the same expert for ${same[0]} of 16 patches in the first layer and ${same[1]} of 16 in the second. Point at a patch to see its router weights.`));
    return;
  }
  box.replaceChildren(el("p", {}, `Patch ${i + 1}: how strongly each router prefers each expert`));
  S.forEach((r, l) => {
    const g = el("div", { className: "gates" }, el("b", {}, `Student layer ${l + 1} and teacher layer ${reply.teacher.layers[l]}`));
    for (const [name, p, used] of [["Student", r.probs[i], r.chosen[i]], ["Teacher", T[l].probs[i], [0, 1, 2, 3]]]) {
      g.append(el("span", {}, name), ...p.map((v, e) => el("span", { className: "gate" + (used.includes(e) ? "" : " off") },
        el("span", { className: "dot", style: `background:${EXPERTS[e][1]}` }, EXPERTS[e][0]), pct(v, 0))));
    }
    box.append(g);
  });
}
function answer() {
  const s = reply.student.probs, t = reply.teacher.soft, tb = best(reply.teacher.probs);
  $("#answer").value = best(s);
  $("#agree").textContent = (tb === best(s) ? "The teacher agrees." : `The teacher reads ${tb}.`) + (source?.label != null ? ` The true label is ${source.label}.` : "");
  const bars = $("#bars");
  bars.replaceChildren(el("div", { className: "key" },
    el("span", {}, el("i", { style: "background:var(--student)" }), "Student"),
    el("span", {}, el("i", { style: "background:var(--teacher)" }), "Teacher, softened")));
  s.forEach((v, d) => {
    const pair = el("div", { className: "pair" },
      el("div", { className: "bar", style: `width:${100 * v}%;background:var(--student)` }),
      el("div", { className: "bar", style: `width:${100 * t[d]}%;background:var(--teacher)` }));
    hover(pair, `Digit ${d}\nStudent ${pct(v)}\nTeacher, softened ${pct(t[d])}`);
    bars.append(el("span", {}, String(d)), pair, el("span", { className: "val" }, pct(v, 0)));
  });
  const a = reply.student.cost, b = reply.teacher.cost;
  $("#cost").replaceChildren(...[["Student weights", num(a.params)], ["Used for each patch", num(a.active_params)],
    ["Teacher weights", num(b.params)], ["Work, against teacher", pct(a.macs / b.macs)]].flatMap(([x, y]) => [el("dt", {}, x), el("dd", {}, y)]));
}

/* ---------- live training ---------- */
const form = $("#train-form"), runs = [];
function showValues() {
  $$(".slider input", form).forEach(i => ($("output", i.parentElement).value = i.name === "label_frac" ? pct(+i.value, 0) : i.value));
  $("#kd-only").hidden = form.distil.value === "0";
}
form.addEventListener("input", showValues); showValues();
form.onsubmit = async e => {
  e.preventDefault();
  const b = { distil: form.distil.value === "1" };
  $$(".slider input", form).forEach(i => (b[i.name] = +i.value));
  try { addRun(await api("/api/train", b)); poll(); } catch (err) { $("#train-msg").textContent = err.message; }
};
$("#train-stop").onclick = () => api("/api/train/stop", {}).catch(e => ($("#train-msg").textContent = e.message));
function addRun(job) {
  const used = runs.slice(-3).map(r => r.color);   // at most four runs stay on the chart
  runs.push({ id: runs.length + 1, color: EXPERTS.map(x => x[1]).find(c => !used.includes(c)), ...job });
  drawRuns();
}
async function poll() {
  let job;
  try { job = await api("/api/train"); } catch (e) { $("#train-msg").textContent = e.message; busy(false); return; }
  const run = Object.assign(runs.at(-1), job);
  drawRuns();
  if (job.state === "running") {
    busy(true);
    $("#train-msg").textContent = job.history.length ? `Run ${run.id}: epoch ${job.history.length} of ${job.settings.epochs}` : "Preparing the teacher's answers for the training images";
    return void setTimeout(poll, 400);
  }
  busy(false);
  $("#train-msg").textContent = job.state === "failed" ? `Training failed: ${job.error}`
    : `Run ${run.id} ${job.state === "stopped" ? "stopped early" : "finished"}. Test accuracy ${pct(job.test_acc)}.`;
}
function busy(b) { $("#train-go").disabled = b; $("#train-stop").hidden = !b; }
function drawRuns() {
  $("#runs-empty").hidden = runs.length > 0; $("#runs").hidden = !runs.length;
  $("#runs tbody").replaceChildren(...runs.map(r => el("tr", {}, ...[`Run ${r.id}`, r.settings.distil ? "Teacher and labels" : "Labels only",
    pct(r.settings.label_frac, 0), r.settings.top_k, r.history.length, r.test_acc != null ? pct(r.test_acc) : r.state === "failed" ? "Failed" : "Training"].map(c => el("td", {}, String(c))))));
  lineChart($("#train-chart"), runs.slice(-4).map(r => ({
    name: `Run ${r.id}, ${r.settings.distil ? "distilled" : "labels only"}`, color: r.color, planned: r.settings.epochs, points: r.history.map(h => [h.epoch, h.val_acc]) })));
}
function lineChart(box, series) {
  const W = 860, H = 340, L = 48, R = 12, T = 10, B = 42, maxX = Math.max(10, ...series.map(s => s.planned));
  const X = v => L + (v - 1) / (maxX - 1) * (W - L - R), Y = v => T + (1 - v) * (H - T - B);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Validation accuracy by epoch. The run table below lists final values." });
  for (const v of [0, .25, .5, .75, 1]) {
    svg("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: "grid" }, s);
    svg("text", { x: L - 8, y: Y(v) + 4, "text-anchor": "end" }, s, pct(v, 0));
  }
  for (let x = 1; x <= maxX; x += Math.ceil(maxX / 8)) svg("text", { x: X(x), y: H - 22, "text-anchor": "middle" }, s, x);
  svg("text", { x: (L + W) / 2, y: H - 2, "text-anchor": "middle" }, s, "Epoch");
  for (const q of series) {
    if (!q.points.length) continue;
    svg("polyline", { points: q.points.map(p => `${X(p[0])},${Y(p[1])}`).join(" "), fill: "none", stroke: q.color, "stroke-width": 2, "stroke-linejoin": "round" }, s);
    const z = q.points.at(-1);
    svg("circle", { cx: X(z[0]), cy: Y(z[1]), r: 4.5, fill: q.color, stroke: "#fff", "stroke-width": 2 }, s);
  }
  const cross = svg("line", { y1: T, y2: H - B, stroke: "#47596b", visibility: "hidden" }, s);
  const hit = svg("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" }, s);
  let ep = 1;
  hit.addEventListener("pointermove", e => {
    const b = s.getBoundingClientRect(), x = (e.clientX - b.left) * W / b.width;
    ep = Math.max(1, Math.min(maxX, Math.round((x - L) / (W - L - R) * (maxX - 1) + 1)));
    for (const a of ["x1", "x2"]) cross.setAttribute(a, X(ep));
    cross.setAttribute("visibility", "visible");
  });
  hit.addEventListener("pointerleave", () => cross.setAttribute("visibility", "hidden"));
  hover(hit, () => {
    const lines = series.flatMap(q => { const p = q.points.find(p => p[0] === ep); return p ? [`${q.name}: ${pct(p[1])}`] : []; });
    return lines.length ? `Epoch ${ep}\n${lines.join("\n")}` : "";
  });
  box.replaceChildren(el("div", { className: "legend" }, ...series.map(q => el("span", {}, el("i", { style: `background:${q.color}` }), q.name))), s);
}

/* ---------- results ---------- */
const NAMES = {
  teacher: "Teacher, all experts on", dense_small: "Dense student, same work", dense_small_kd: "Dense student, same work, distilled",
  dense_large: "Dense student, same size", moe: "Sparse student, labels only", moe_kd: "Sparse student, copies answers",
  moe_full: "Sparse student, copies answers and routing",
};
let resultsLoaded = false;
function dotPlot(rows) {
  const low = Math.floor(Math.min(...rows.flatMap(r => r[1].acc.folds)) * 50) / 50;
  const W = 1060, L = 340, R = 90, rh = 36, H = rows.length * rh + 34, X = v => L + (v - low) / (1 - low) * (W - L - R);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Test accuracy of each model" });
  for (let i = 0; i <= 4; i++) {
    const v = low + i * (1 - low) / 4;
    svg("line", { x1: X(v), x2: X(v), y1: 0, y2: H - 28, class: "grid" }, s);
    svg("text", { x: X(v), y: H - 8, "text-anchor": "middle" }, s, pct(v, 1));
  }
  rows.forEach(([name, m, strong], i) => {
    const y = i * rh + 18, f = m.acc.folds, g = svg("g", {}, s);
    svg("rect", { x: 0, y: y - rh / 2, width: W, height: rh, fill: "transparent" }, g);
    svg("text", { x: 0, y: y + 5, class: strong ? "strong" : "" }, g, name);
    f.forEach(v => svg("circle", { cx: X(v), cy: y, r: 4, fill: "#8fa3b5" }, g));
    svg("circle", { cx: X(m.acc.mean), cy: y, r: 8, fill: strong ? "#0072ce" : "#0b2f52", stroke: "#fff", "stroke-width": 2 }, g);
    svg("text", { x: W, y: y + 5, "text-anchor": "end", class: "strong" }, g, pct(m.acc.mean, 2));
    hover(g, `${name}\nMean ${pct(m.acc.mean, 2)}\nFolds ${f.map(v => pct(v)).join(", ")}`);
  });
  return el("div", { className: "chart" }, s);
}
function table(head, rows) {
  return el("div", { className: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, ...head.map(h => el("th", {}, h)))),
    el("tbody", {}, ...rows.map(r => el("tr", {}, ...r.map(c => el("td", {}, String(c))))))));
}
function heat(layer, l) {
  const h = el("div", { className: "heat", role: "img", "aria-label": `Expert share by digit, layer ${l + 1}` }, el("span"), ...EXPERTS.map(([n]) => el("b", {}, n)));
  layer.forEach((row, d) => h.append(el("b", {}, String(d)), ...row.map(v =>
    el("span", { style: `background:color-mix(in srgb,#0b2f52 ${Math.min(100, v * 160).toFixed(0)}%,#e9eff4);color:${v > .31 ? "#fff" : "#0c2238"}` }, pct(v, 0)))));
  return el("div", {}, el("h3", {}, `Layer ${l + 1}`), h);
}
async function loadResults() {
  if (resultsLoaded) return;
  const box = $("#results");
  let R;
  try { R = await api("/api/results"); } catch (e) { box.replaceChildren(el("p", { className: "error" }, e.message)); return; }
  resultsLoaded = true;
  const M = R.models, score = m => `${pct(m.acc.mean, 2)} ± ${(100 * m.acc.std).toFixed(2)}`;
  const few = [["few_moe", "Labels only"], ["few_moe_kd", "Copies answers"], ["few_moe_full", "Copies answers and routing"]];
  const copy = [["moe", "Labels only"], ["moe_kd", "Copies answers"], ["moe_full", "Copies answers and routing"], ["moe_full_nobal", "Copies both, no balance loss"]];
  box.replaceChildren(
    el("h2", {}, "Test accuracy"),
    el("p", {}, `Five-fold cross-validation over all ${num(R.n_images)} images. Small dots are single folds, large dots are the mean. The scale does not start at zero.`),
    dotPlot(Object.entries(NAMES).map(([k, n]) => [n, M[k], k === "moe_full"])),
    table(["Model", "Accuracy", "Weights", "Used per patch", "Multiply-adds per image", "Wrong images"],
      Object.entries(NAMES).map(([k, n]) => [n, score(M[k]), num(M[k].params), num(M[k].active_params), num(M[k].macs), M[k].errors])),
    el("h2", {}, "When only a tenth of the labels are available"),
    el("p", {}, "The student may use the true label of 10% of the training images. Distilled students also see the other images, but only with the teacher's answer. The teacher itself was trained with all labels."),
    dotPlot(few.map(([k, n]) => [n, M[k], k === "few_moe_full"])),
    el("h2", {}, "Does distillation need more training time?"),
    el("p", {}, "With every label available, the distilled students trail at 80 epochs. With 240 epochs the gap closes."),
    table(["Student", "80 epochs", "240 epochs"], copy.slice(0, 3).map(([k, n]) => [n, score(M[k]), score(M["long_" + k])])),
    el("h2", {}, "How many experts should a patch visit?"),
    el("p", {}, "Every row is a separately trained, fully distilled student."),
    table(["Experts per patch", "Accuracy", "Used per patch", "Multiply-adds per image", "Time for one image"],
      [["1", "moe_full"], ["2", "k2"], ["3", "k3"], ["4", "k4"]].map(([n, k]) => [n, score(M[k]), num(M[k].active_params), num(M[k].macs), M[k].latency_ms.batch1.toFixed(2) + " ms"])),
    el("h2", {}, "Does the student copy the routing?"),
    el("p", {}, "Share of patches where student and teacher prefer the same expert. Picking at random would give about 25%."),
    table(["Student", "Same expert as teacher", "Unevenness of load (0 is even)"], copy.map(([k, n]) => [n, pct(M[k].route_agree.mean), M[k].load_cv.mean.toFixed(2)])),
    el("h2", {}, "Which expert handles which digit?"),
    el("p", {}, "Share of each digit's patches sent to each expert by the fully distilled student in the first fold. A darker cell means more patches."),
    el("div", { className: "two" }, ...M.moe_full.class_share.map(heat)));
}

wipe(); openPage(); draw();
lineChart($("#train-chart"), []); $("#runs").hidden = true;
loadSamples().catch(e => ($("#map-note").textContent = e.message));
api("/api/train").then(j => { if (j.state === "running") { addRun(j); poll(); } }).catch(() => {});
