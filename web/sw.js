// Keeps the app working without internet. Large files that never change come from the cache first.
const CACHE = "leafscope-2";
const CORE = ["./", "index.html", "style.css", "fonts/anek-telugu.woff", "text.js", "app.js", "manifest.webmanifest", "icon.svg", "icon-192.png",
  "vendor/ort.wasm.min.js", "vendor/ort-wasm-simd-threaded.mjs", "vendor/ort-wasm-simd-threaded.wasm",
  "model/leaf.onnx", "model/student.onnx", "model/dense.onnx", "model/teacher.onnx", "model/info.json", "model/results.json", "samples/list.json"];
self.addEventListener("install", (e) => e.waitUntil(caches.open(CACHE).then(async (c) => {
  await c.addAll(CORE);
  const list = await (await c.match("samples/list.json")).json();
  await c.addAll(list.map((s) => "samples/" + s.file));
}).then(() => self.skipWaiting())));
self.addEventListener("activate", (e) => e.waitUntil(caches.keys().then((k) => Promise.all(k.filter((n) => n !== CACHE).map((n) => caches.delete(n)))).then(() => self.clients.claim())));
self.addEventListener("fetch", (e) => {
  if (e.request.method !== "GET" || new URL(e.request.url).origin !== location.origin) return;
  e.respondWith(caches.open(CACHE).then(async (c) => {
    const old = await c.match(e.request);
    if (old && /\/(vendor|samples)\//.test(e.request.url) && !e.request.url.endsWith("list.json")) return old;
    try {
      const fresh = await fetch(e.request);
      if (fresh.ok) c.put(e.request, fresh.clone());
      return fresh;
    } catch (err) {
      if (old) return old;
      throw err;
    }
  }));
});
