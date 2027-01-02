// bd-load.js — Downloads editor.wasm and shows progress, or a way to retry, until the editor mounts.
// A classic deferred script, so it still reports a failure when the module graph can't load.
(() => {
  const root = document.getElementById("app"), el = document.getElementById("bd-load");
  if (!root || !el || !root.dataset.wasm || typeof WebAssembly !== "object" || typeof fetch !== "function") return;
  const url = root.dataset.wasm, total = Number(el.dataset.bytes) || 0;
  const SLOW_S = 10, STALL_S = 20, START_S = 30;
  const q = (s) => el.querySelector(s);
  const status = q(".bd-load-status"), title = q(".bd-empty-title"), text = q(".bd-empty-text");
  const bar = q(".bd-progress"), pct = q(".bd-load-pct"), hint = q(".bd-load-hint"), retry = q(".bd-btn");
  let got = 0, shown = -1, idle = 0, age = 0, phase = "fetch", state = "loading", timer = 0, claimed = false;

  const COPY = {
    loading: ["Loading Bleed", ""],
    slow: ["Loading Bleed", ""],
    stalled: ["Bleed stopped loading", "Check your connection and try again."],
    failed: ["Bleed couldn't load", "Check your connection and try again."],
  };
  const set = (next, detail) => {
    if (next === state && detail === undefined) return;
    state = next;
    const [t, d] = COPY[next];
    el.dataset.state = next;
    status.setAttribute("role", next === "failed" ? "alert" : "status");
    title.textContent = t;
    text.textContent = detail || d;
    text.hidden = !text.textContent;
    hint.hidden = next !== "slow";
  };
  const paint = () => {
    if (!total || !got) return;
    const p = Math.min(got >= total ? 100 : 99, Math.floor((got / total) * 100));
    if (p === shown) return;
    shown = p;
    el.dataset.known = "true";
    bar.style.setProperty("--p", (p / 100).toFixed(2));
    bar.setAttribute("aria-valuenow", String(p));
    pct.textContent = p + "%";
  };
  const moved = () => { idle = 0; if (state === "stalled") set("slow"); };
  const enter = (next) => { phase = next; moved(); };

  const tick = () => {
    if (root.firstElementChild) return finish();
    idle++; age++;
    if (state === "loading" && age >= SLOW_S && phase === "fetch") set("slow");
    if ((state === "loading" || state === "slow") && idle >= (phase === "fetch" ? STALL_S : START_S)) set("stalled");
  };
  const finish = () => { clearInterval(timer); el.remove(); delete window.__bdLoad; };
  const fail = (detail) => {
    clearInterval(timer);
    if (root.firstElementChild) return finish();
    set("failed", detail || "");
  };

  const netErr = (err, status) => Object.assign(new Error(err?.message || String(err)), { net: true, status: status || 0 });
  async function once() {
    got = 0; shown = -1; enter("fetch");
    let res;
    try { res = await fetch(url, { mode: "cors", credentials: "same-origin" }); } catch (err) { throw netErr(err); }
    if (!res.ok) throw netErr(`HTTP ${res.status}`, res.status);
    moved();
    const ct = res.headers.get("content-type") || "";
    const stream = typeof WebAssembly.compileStreaming === "function" && (!ct || ct.includes("wasm"));
    if (!res.body || typeof res.body.getReader !== "function") {
      enter("start");
      return stream ? WebAssembly.compileStreaming(res) : WebAssembly.compile(await res.arrayBuffer());
    }
    // Compile the untouched response so the browser can still cache compiled code for this URL.
    const reader = (stream ? res.clone() : res).body.getReader(), parts = [];
    const read = (async () => {
      for (;;) {
        let r;
        try { r = await reader.read(); } catch (err) { throw netErr(err); }
        if (r.done) break;
        got += r.value.byteLength;
        if (!stream) parts.push(r.value);
        moved(); paint();
      }
      enter("start");
    })();
    if (!stream) { await read; return WebAssembly.compile(await new Blob(parts).arrayBuffer()); }
    read.catch(() => {});
    try { return await WebAssembly.compileStreaming(res); } catch (err) {
      // Let the progress reader report a dropped connection as one.
      await Promise.race([read, new Promise((ok) => setTimeout(ok, 250))]);
      reader.cancel().catch(() => {});
      throw err;
    }
  }
  async function load() {
    try { return await once(); } catch (err) {
      if (err.net && err.status >= 400 && err.status < 500 && err.status !== 408 && err.status !== 429) throw err;
      delete el.dataset.known; bar.removeAttribute("aria-valuenow"); pct.textContent = "";
      enter("fetch");
      await new Promise((ok) => setTimeout(ok, 1500));
      return once();
    }
  }

  el.dataset.live = "true";
  retry.addEventListener("click", (e) => { e.preventDefault(); location.reload(); });
  const boot = document.querySelector('script[type="module"][src$="/bd-boot.js"]');
  boot?.addEventListener("error", () => { if (!claimed) fail(); });
  timer = setInterval(tick, 1000);

  const mod = load();
  mod.catch((err) => { if (err?.net) fail(); });
  window.__bdLoad = {
    url,
    take() { claimed = true; return mod; },
    fail,
    finish,
  };
})();
