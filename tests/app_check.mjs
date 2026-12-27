// Opens the phone app in a real browser (Edge or Chrome), uses it, and saves screenshots.
//     node tests/app_check.mjs [folder of the app, or the address of the online app] [folder for screenshots]
import { spawn } from "node:child_process";
import { createServer } from "node:http";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { extname, join, resolve, sep } from "node:path";

const live = /^https?:/.test(process.argv[2] || "") ? process.argv[2].replace(/\/*$/, "/") : null;
const root = resolve(live ? "web" : process.argv[2] || "web"), shots = resolve(process.argv[3] || (live ? "results/app_check_online" : "results/app_check"));
const browser = [process.env.BROWSER_PATH, "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "/usr/bin/google-chrome", "/usr/bin/chromium"].find((p) => p && existsSync(p));
if (!browser) throw new Error("No Edge or Chrome found. Set BROWSER_PATH.");
mkdirSync(shots, { recursive: true });

const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json", ".wasm": "application/wasm", ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".webmanifest": "application/manifest+json" };
const server = createServer((q, r) => {
  const p = resolve(join(root, decodeURIComponent(new URL(q.url, "http://x").pathname)));
  const f = p === root ? join(root, "index.html") : p;
  if (!(f + sep).startsWith(root + sep) || !existsSync(f)) { r.writeHead(404).end(); return; }
  r.writeHead(200, { "content-type": types[extname(f)] || "application/octet-stream", "cache-control": "no-store" }).end(readFileSync(f));
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const site = live || `http://127.0.0.1:${server.address().port}/`;

const profile = mkdtempSync(join(tmpdir(), "leafcheck-"));
const app = spawn(browser, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run", "--hide-scrollbars", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const problems = [], notes = [];
let failed = 0;
const ok = (name, good, extra = "") => { console.log(`${good ? "ok  " : "FAIL"} ${name} ${extra}`); if (!good) failed++; };

try {
  const portFile = join(profile, "DevToolsActivePort");
  for (let i = 0; i < 100 && !existsSync(portFile); i++) await sleep(100);
  const port = readFileSync(portFile, "utf8").split("\n")[0];
  const page = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find((t) => t.type === "page");
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((done, bad) => { ws.onopen = done; ws.onerror = bad; });
  let id = 0;
  const waiting = new Map();
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.id) { waiting.get(m.id)(m); waiting.delete(m.id); }
    else if (m.method === "Runtime.exceptionThrown") problems.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
    else if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") problems.push(m.params.args.map((a) => a.value || a.description).join(" "));
    else if (m.method === "Network.requestWillBeSent" && !/^(data|blob):/.test(m.params.request.url)) notes.push(m.params.request);
  };
  const send = (method, params = {}) => new Promise((done) => { waiting.set(++id, done); ws.send(JSON.stringify({ id, method, params })); });
  const run = async (js) => { const r = await send("Runtime.evaluate", { expression: js, awaitPromise: true, returnByValue: true }); if (r.result.exceptionDetails) throw new Error(r.result.exceptionDetails.exception?.description); return r.result.result.value; };
  const until = async (js, ms = 20000) => { for (let t = 0; t < ms; t += 100) { if (await run(js)) return true; await sleep(100); } return false; };
  const size = (w, h, mobile) => send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: mobile ? 2 : 1, mobile });
  const shot = async (name, full = false) => {
    const box = full ? await run("({width: innerWidth, height: document.documentElement.scrollHeight})") : null;
    const r = await send("Page.captureScreenshot", { format: "png", ...(box ? { captureBeyondViewport: true, clip: { x: 0, y: 0, ...box, scale: 1 } } : {}) });
    writeFileSync(join(shots, name + ".png"), Buffer.from(r.result.data, "base64"));
  };
  const fits = () => run("document.documentElement.scrollWidth <= innerWidth");
  const view = (v) => run(`document.querySelector('[data-view=${v}]').click()`);

  await send("Runtime.enable"); await send("Page.enable"); await send("Network.enable"); await send("DOM.enable");
  await size(390, 844, true);
  await send("Page.navigate", { url: site });
  ok("model loads and answers", await until("typeof state !== 'undefined' && !!state.out && document.querySelector('#wait').hidden"), await run("state.out ? state.out.ms.toFixed(1) + ' ms' : document.querySelector('#wait').textContent"));
  ok("starts in Telugu", (await run("document.documentElement.lang")) === "te");
  ok("ten sample photos", (await run("document.querySelectorAll('#samples button').length")) === 10);
  await sleep(500); await shot("phone-te-answer"); await shot("phone-te-full", true);
  const seen = (q) => run(`(() => { const r = document.querySelector('${q}').getBoundingClientRect(); return r.height > 0 && r.top >= 0 && r.bottom <= document.querySelector('.take').getBoundingClientRect().top; })()`);
  ok("the answer and first step show without scrolling", (await seen("#result h1")) && (await seen("#result li")));
  ok("a sample is labelled as one", await seen("#sample-tag"));
  await run("document.querySelector('#how-open').click()"); await sleep(100);
  ok("the photo stays in view above the maps", (await seen("#photo")) && (await seen("#views")) && (await seen("#explain p")));
  for (const v of ["cam", "experts", "attention", "photo"]) { await view(v); await sleep(250); await shot("phone-te-" + v); }
  await view("experts");
  await run("(() => { const c = document.querySelector('#view'), r = c.getBoundingClientRect(); c.dispatchEvent(new MouseEvent('click', {clientX: r.left + r.width * 0.54, clientY: r.top + r.height * 0.54, bubbles: true})); document.querySelectorAll('.layers button')[2].click(); })()");
  ok("tapping a patch names its expert", (await run("state.cell")) === 78 && (await run("state.layer")) === 2);
  await run("document.querySelector('#lang').click()");
  ok("switches to English", (await run("document.documentElement.lang")) === "en" && !(await run("/[\\u0C00-\\u0C7F]/.test(document.querySelector('main').innerText)")));
  await shot("phone-en-experts", true);
  ok("no sideways scrolling on a 390 px phone", await fits());
  await size(320, 640, true);
  ok("no sideways scrolling on a 320 px phone", await fits());
  await shot("small-phone-en");
  await run("document.querySelector('#lang').click()");
  ok("same in Telugu at 320 px", await fits());
  await shot("small-phone-te");
  await size(360, 740, true);
  ok("no sideways scrolling on a 360 px phone", await fits());

  // the same photo through the file button must give the same answer as the sample button
  const list = JSON.parse(readFileSync(join(root, "samples/list.json"))), doc = await send("DOM.getDocument");
  const before = await run("state.out.probs");
  const node = await send("DOM.querySelector", { nodeId: doc.result.root.nodeId, selector: "#gallery" });
  await send("DOM.setFileInputFiles", { nodeId: node.result.nodeId, files: [join(root, "samples", list[0].file)] });
  await until("state.truth === null");
  const after = await run("state.out.probs");
  ok("own photo is not labelled as a sample", !(await seen("#sample-tag")) && (await seen("#result h1")));
  ok("own photo gives the same answer as the sample", Math.max(...before.map((v, i) => Math.abs(v - after[i]))) < 0.02);
  const bad = join(profile, "bad.jpg");
  writeFileSync(bad, "not a photo");
  await send("DOM.setFileInputFiles", { nodeId: node.result.nodeId, files: [bad] });
  ok("a broken file is explained", await until("state.message === 'badPhoto'"));

  await size(390, 844, true);
  await run("location.hash = 'project'"); await sleep(200); await shot("phone-te-project", true);
  ok("project page has its table", (await run("document.querySelectorAll('#project-out tr').length")) > 3 && (await fits()));
  await run("location.hash = 'speed'"); await sleep(100);
  await run("document.querySelector('#run').click()");
  ok("speed test finishes", await until("speedRows !== null", 90000), await run("speedRows && speedRows.map(r => r.key + ' ' + r.p50.toFixed(1) + ' ms').join(', ')"));
  await shot("phone-te-speed");
  await size(1280, 800, false);
  await run("document.querySelector('#lang').click(); location.hash = 'check'; document.querySelector('#samples button').click()"); await sleep(600);
  await view("attention"); await sleep(600); await shot("desktop-en");

  ok("nothing left this computer", notes.every((r) => r.url.startsWith(site) && r.method === "GET"), `${notes.length} requests, all to the app itself`);
  await until("navigator.serviceWorker.controller !== null || navigator.serviceWorker.ready.then(() => true)", 20000);
  await sleep(500);
  server.close(); server.closeAllConnections();
  if (live) {                                    // the online server cannot be stopped, so cut the page and its service worker off
    const offline = { offline: true, latency: 0, downloadThroughput: 0, uploadThroughput: 0 };
    await send("Network.emulateNetworkConditions", offline);
    const worker = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find((t) => t.type === "service_worker");
    if (!worker) throw new Error("no service worker");
    const w = new WebSocket(worker.webSocketDebuggerUrl);
    await new Promise((done, no) => { w.onopen = done; w.onerror = no; });
    for (const [i, m] of [["Network.enable", {}], ["Network.emulateNetworkConditions", offline]].entries()) {
      const answer = new Promise((done) => { w.onmessage = (e) => { if (JSON.parse(e.data).id === i + 1) done(); }; });
      w.send(JSON.stringify({ id: i + 1, method: m[0], params: m[1] })); await answer;
    }
    ok("the network really is off", await run("fetch('model/info.json?x=' + Date.now()).then(() => false, () => true)"));
  }
  await run("window.__old = true");
  await send("Page.reload");
  ok("works again with the server switched off", await until("typeof state !== 'undefined' && !window.__old && !!state.out", 20000));
  ok("no errors in the console", problems.length === 0, problems.join(" | "));
  await send("Browser.close");
} finally {
  app.kill(); server.close();
  await sleep(500);
  try { rmSync(profile, { recursive: true, force: true, maxRetries: 5 }); } catch { /* the browser may still be closing */ }
}
console.log(failed ? `${failed} check(s) failed` : "all checks passed");
process.exit(failed ? 1 : 0);
