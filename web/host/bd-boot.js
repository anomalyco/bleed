// bd-boot.js — Thin, zero-logic browser syscall glue for Bleed (/editor.wasm).
// All state, URL parsing, rendering, text, images, storage, sync, and RPC live in Blood.
import { mountWasm } from "./blood-dom.js";
import { applyCanvas2d } from "./blood-canvas2d.js";
import { createImgHost } from "./bd-img.js";
import { createTextShim } from "./bd-text-shim.js";
import { createNetShim } from "./bd-net-shim.js";
import { createStorageShim } from "./bd-storage-shim.js";
import {
  createWorkerPool, MOD_ID, HI_WORKER_MSG, WORKER_STATUS,
  decodeWorkerSubmit, decodeWorkerCancel, encodeWorkerMsg,
} from "./bd-worker-pool.js";
import { createScratchClient, SCRATCH_KIND, SCRATCH_OP, SCRATCH_STATUS } from "./bd-scratch-worker.js";
import {
  createFileHost, INLINE_READ_LIMIT, FILE_HANDLE_FLAG, FILE_STATUS,
  encodeFileHandle, decodeFileRead, encodeFileChunk, decodeStreamSave, encodeStreamSaveRes,
} from "./bd-files.js";

const HOST_FONTS_READY = 12, HOST_EXT = 21, HOST_EXT_BIN = 22, CMD_EXT = 28, CMD_EXT_BIN = 29;
const MAX_V2_FRAME_BYTES = 4 * 1024 * 1024;
const MAX_HOST_BUF_BYTES = 64 * 1024 * 1024;
// Legacy v1 inline frames (file drops, RGBA decodes, linked-folder reads, BDSP v2 bundles)
// can exceed blood-dom.js's 4 MiB default; blood-dom shrinks buffers back to 4 MiB when idle.
const LEGACY_MAX_IN_BYTES = 257 * 1024 * 1024;
// 256 MiB max legacy payload (.bleed export, linked-folder write, BDSP bundle) + 4 MiB headroom
// for framing headers (up to 20,480 paths), companion doc.json, and DOM diffs in the same batch.
const LEGACY_MAX_OUT_BYTES = 260 * 1024 * 1024;
const STO_READ_HEADROOM = 64 * 1024;
const LEGACY_INLINE_FILE_MAX_BYTES = LEGACY_MAX_IN_BYTES - 1024 * 1024;
const DIR_READ_MAX_FILE_BYTES = 64 * 1024 * 1024;
// Preserved v2 companion directories are not yet loaded by the editor on linked-folder open;
// skipping their bytes avoids failing dir.read on large RAW/source files while keeping them on disk.
const DIR_READ_SKIP_DIRS = Object.freeze(["icc", "patterns", "brushes", "sources", "raw", "passthrough"]);
const CAT_EVENT_CODE = Object.freeze({ checkpoint: 1, trapped: 2, reopened: 3 });
const HANDOFF_HEX32_RE = /^[0-9a-f]{32}$/;
const DOWNLOAD_TARGETS = new Set(["/download/macos-arm64", "/download/windows-x86_64", "/download/linux-x86_64"]);
// Exact allowlist matching cms.bundled_icc_profiles() in pkg/cms/writer.blood (lazy-fetched on first use only).
const BUNDLED_ICC_ALLOWLIST = Object.freeze({
  "/profiles/isocoated-v2-300-bas.b424c77f.icc": Object.freeze({ sha256: "b424c77f40c3423c925536f8ae08634985ccd0fe80eb253d5d229197ded7e886", bytes: 1052612 }),
  "/profiles/pso-uncoated-iso12647-bas.fb66b8ca.icc": Object.freeze({ sha256: "fb66b8ca8cb795575628e6fee8eee7b26e71084db882ef2b0b17329fa5127b49", bytes: 1879756 }),
  "/profiles/isonewspaper-v4-26-bas.208dcda9.icc": Object.freeze({ sha256: "208dcda9d4b35ba6c20733f19e6eeeeab657ab557474f46b17c9bd932869ba7e", bytes: 1018366 }),
  "/profiles/cgats001compat-v2-micro.73e1ba37.icc": Object.freeze({ sha256: "73e1ba37d2bad5bab2a964f40a9eed96209666efc067c3322626214bbef234a0", bytes: 8464 }),
});
const WASM_SIMD_PROBE = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11]);
const hasWasmSimd = () => { try { return typeof WebAssembly?.validate === "function" && WebAssembly.validate(WASM_SIMD_PROBE); } catch { return false; } };
const detectHostOsArch = (nav) => {
  const ua = String(nav?.userAgent || "");
  const plat = String(nav?.platform || "");
  const uaArch = String(nav?.userAgentData?.architecture || "").toLowerCase();
  const mtp = Number(nav?.maxTouchPoints || 0);
  let os = 0, arch = 0, isMobile = false;
  if (/iPad/i.test(ua) || (/Macintosh/i.test(ua) && mtp > 1)) { os = 6; arch = 1; isMobile = true; }
  else if (/iPhone|iPod/i.test(ua)) { os = 5; arch = 1; isMobile = true; }
  else if (/Android/i.test(ua)) { os = 7; arch = uaArch.includes("x86") ? 2 : 1; isMobile = true; }
  else if (/CrOS/i.test(ua)) { os = 8; arch = uaArch.includes("arm") ? 1 : uaArch.includes("x86") ? 2 : 0; }
  else if (/Mac/i.test(plat) || /Macintosh/i.test(ua)) {
    const isArm = uaArch === "arm" || uaArch === "arm64" || /arm64|aarch64/i.test(ua);
    const isX86 = uaArch === "x86" || uaArch === "x86_64";
    os = isX86 ? 2 : 1;
    arch = isX86 ? 2 : (isArm ? 1 : 0);
  } else if (/Win/i.test(plat) || /Windows/i.test(ua)) {
    os = 3; arch = /arm64|aarch64/i.test(ua) || uaArch.includes("arm") ? 1 : 2;
  } else if (/Linux/i.test(plat) || /Linux/i.test(ua)) {
    os = 4; arch = /arm64|aarch64/i.test(ua) || uaArch.includes("arm") ? 1 : (/x86_64|amd64/i.test(ua) ? 2 : 0);
  }
  return { os, arch, isMobile };
};
const fileErrStatus = (err) => {
  const c = err?.code || "";
  if (c === "BAD_FD") return FILE_STATUS.BAD_FD;
  if (c === "RANGE") return FILE_STATUS.RANGE;
  if (c === "QUOTA" || err?.name === "QuotaExceededError") return FILE_STATUS.QUOTA;
  if (c === "CANCELLED" || err?.name === "AbortError") return FILE_STATUS.CANCELLED;
  if (c === "TOO_LARGE" || c === "FILE_TOO_LARGE") return FILE_STATUS.TOO_LARGE;
  if (c === "UNSUPPORTED") return FILE_STATUS.UNSUPPORTED;
  return FILE_STATUS.IO;
};
const te = new TextEncoder(), td = new TextDecoder("utf-8");
const ROTATE_CUR = "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='24' height='24' viewBox='0 0 24 24'%3E%3Cpath d='M6.5 14.5a6.5 6.5 0 0 1 6.5-6.5h2.5M13.5 5l3.5 3-3.5 3M3.5 12.5l3 3.5 3-3.5' fill='none' stroke='%23fff' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'/%3E%3Cpath d='M6.5 14.5a6.5 6.5 0 0 1 6.5-6.5h2.5M13.5 5l3.5 3-3.5 3M3.5 12.5l3 3.5 3-3.5' fill='none' stroke='%23111' stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E\") 12 12, alias";
const COMMENT_CUR = "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='24' height='24' viewBox='0 0 24 24'%3E%3Cpath d='M2.75 11.5A8.75 8.75 0 1 1 11.5 20.25H4.25A1.5 1.5 0 0 1 2.75 18.75Z' fill='%23fff' stroke='%23fff' stroke-width='3.5' stroke-linejoin='round'/%3E%3Cpath d='M2.75 11.5A8.75 8.75 0 1 1 11.5 20.25H4.25A1.5 1.5 0 0 1 2.75 18.75Z' fill='%2318181a'/%3E%3Cpath d='M11.5 8v7M8 11.5h7' stroke='%23fff' stroke-width='1.6' stroke-linecap='round'/%3E%3C/svg%3E\") 2 21, crosshair";
const CURSORS = [
  "default", "crosshair", "grab", "grabbing", "move", "text", "pointer", "nwse-resize", "nesw-resize",
  "ew-resize", "ns-resize", "none", "copy", "zoom-in", "zoom-out", "not-allowed", "cell", ROTATE_CUR, COMMENT_CUR,
];
const modsOf = (e) => (e?.shiftKey ? 1 : 0) | (e?.ctrlKey ? 2 : 0) | (e?.altKey ? 4 : 0) | (e?.metaKey ? 8 : 0);
const ptypeOf = (t) => (t === "pen" ? 1 : t === "touch" ? 2 : 0);
// Matches std.f64.round (ties away from zero) and pkg/scene/abi.blood pack_stylus_ptype / pack_pointer_mods.
const roundAway = (x) => (x < 0 ? -Math.floor(-x + 0.5) : Math.floor(x + 0.5));
const packTilt = (deg) => {
  const d = Number.isFinite(deg) ? deg : 0;
  return Math.max(0, Math.min(180, roundAway(d) + 90)) >>> 0;
};
const packPtrPtype = (ev) => {
  if (ev.pointerType !== "pen") return ptypeOf(ev.pointerType);
  const tx = packTilt(ev.tiltX), ty = packTilt(ev.tiltY);
  const twIn = Number.isFinite(ev.twist) ? roundAway(ev.twist) : 0;
  const twMod = ((twIn % 360) + 360) % 360;
  const tw = twMod >= 360 || twMod < 0 ? 0 : (twMod >>> 0);
  const isEraser = ((ev.buttons >>> 0) & 32) !== 0 || ev.button === 5;
  return (1 | (1 << 2) | (tx << 3) | (ty << 11) | (tw << 19) | (isEraser ? (1 << 28) : 0)) >>> 0;
};
const packPtrMods = (ev) => {
  const m = modsOf(ev);
  if (ev.pointerType !== "pen") return m;
  const tp = Number.isFinite(ev.tangentialPressure) ? Math.max(-1, Math.min(1, ev.tangentialPressure)) : 0;
  const q = roundAway(tp * 32767);
  const bits = (q >= 0 ? q : 65536 + q) & 0xffff;
  return ((m & 0xff) | (bits << 16)) >>> 0;
};
const isEditable = (el) => !!(el && (/^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName) || el.isContentEditable));
const waitRafs = (n = 1) => new Promise((ok) => { const s = () => (--n <= 0 ? ok() : requestAnimationFrame(s)); requestAnimationFrame(s); });
const noop = () => {};

function packTag(tag, headLen, fill, tail) {
  const tl = tail ? tail.byteLength : 0, out = new Uint8Array(1 + headLen + tl);
  out[0] = tag;
  if (fill) fill(new DataView(out.buffer), out);
  if (tl) out.set(tail, 1 + headLen);
  return out;
}
const packId = (tag, id, u8) => packTag(tag, 4, (dv) => dv.setUint32(1, id >>> 0, true), u8);

function showFatal(root, title, detail) {
  root.textContent = "";
  const mk = (tag, css, txt) => { const el = document.createElement(tag); el.style.cssText = css; if (txt) el.textContent = txt; return el; };
  const card = mk("div", "max-width:440px;margin:18vh auto;padding:24px;border-radius:12px;background:#1c1c1e;color:#f5f5f7;border:1px solid #333;font:14px/1.5 system-ui,sans-serif");
  card.setAttribute("role", "alert");
  card.append(mk("h1", "margin:0 0 8px;font-size:16px;font-weight:600", title), mk("p", "margin:0;color:#a1a1aa;word-break:break-word", String(detail || "Unknown startup error")));
  root.appendChild(card);
}

export async function bootEditor(root = document.getElementById("app"), opts = {}) {
  if (!root) return null;
  const doc = root.ownerDocument || document, win = doc.defaultView || window;
  const wasmUrl = opts.wasmUrl || root.dataset.wasm || "/editor.wasm";
  const loader = win.__bdLoad?.url === wasmUrl ? win.__bdLoad : null, modP = loader ? loader.take() : null;
  const wantGl2 = new URLSearchParams(location.search).get("backend") === "webgl2";
  const gpuModP = !wantGl2 && navigator.gpu ? import("./bd-rhi-webgpu.js").then((m) => ({ m, pre: m.probeWebGpu() })).catch(() => null) : null;
  const destroyPre = () => { gpuModP?.then((g) => g?.pre?.then?.((p) => { try { p?.device?.destroy(); } catch {} }).catch(noop)); };
  const fontP = doc.fonts?.load ? Promise.race([doc.fonts.load('400 12px "Inter"').catch(noop), new Promise((r) => setTimeout(r, 150))]) : Promise.resolve();
  const memoryRef = { memory: null }, randBuf = new Uint8Array(8), randDv = new DataView(randBuf.buffer);
  const pendingIn = [], pendingQa = new Map(), pendingRpc = new Map(), exportMeta = new Map(), cleanups = [];
  let app = null, rhi = null, destroyed = false, inWasm = false, isReady = false, resolveReady;
  let canvasEl = null, overlayEl = null, stageEl = null, rxEl = null, ryEl = null, talksEl = null, talksObs = null, ro = null;
  let needStageSync = false, stageSyncQueued = false, stageRaf = 0;
  const stageTransitions = new Set();
  let rafId = 0, bgFrameTimer = 0, inBgFrame = false, rafChained = false, schedAt = 0, settleTimer = 0, forceNext = false, lastTs = 0, frameCount = 0, lastFrameMs = 0, lastCur = -1, wantCoalesce = false;
  let lastSizeKey = "", tickId = 0, dragCleanup = null, dropDepth = 0, reqSeq = 1, lastDownX = null, lastDownY = null, fontsP = null, fontsTimer = 0;
  const readyPromise = new Promise((ok) => { resolveReady = ok; });
  const u8At = (p, l) => new Uint8Array(memoryRef.memory.buffer, p >>> 0, Number(l));
  const strAt = (p, l) => (Number(l) ? td.decode(u8At(p, l)) : "");
  const on = (el, ev, fn, o) => { el.addEventListener(ev, fn, o); cleanups.push(() => el.removeEventListener(ev, fn, o)); };
  const withWasm = (fn) => {
    inWasm = true;
    try { return fn(); } catch (err) {
      if (err instanceof WebAssembly.RuntimeError) app?.retire(err);
      throw err;
    } finally { inWasm = false; }
  };

  let telemId = 0, memGrowFailed = false, quotaExceeded = false, gpuLost = false, persistedStorage = false;
  let scratchBytes = 0, scratchKind = (win.isSecureContext && navigator.storage?.getDirectory && typeof Worker !== "undefined")
    ? SCRATCH_KIND.OPFS_SYNC
    : (typeof indexedDB !== "undefined" ? SCRATCH_KIND.IDB : SCRATCH_KIND.RAM_ONLY);
  const frameSamples = [];
  const wasmAlive = () => !destroyed && !!app && !app.retired;
  function onWasmRetired() {
    pendingIn.length = 0;
    if (tickId) { win.clearInterval(tickId); tickId = 0; }
    if (telemId) { win.clearInterval(telemId); telemId = 0; }
    if (rafId) { win.cancelAnimationFrame(rafId); rafId = 0; }
    // Nothing can answer on these sockets now, so end their sessions instead of letting calls time out.
    net.destroy();
  }

  function flushIn() {
    if (app?.retired) { onWasmRetired(); return; }
    while (wasmAlive() && !inWasm && pendingIn.length) {
      const [kind, payload] = pendingIn.shift();
      withWasm(() => app.notify(kind, 0, payload));
      if (app?.retired) { onWasmRetired(); break; }
    }
  }
  const enqueue = (kind, payload) => {
    if (destroyed || app?.retired) return;
    pendingIn.push([kind, payload]);
    if (app && !inWasm) flushIn();
  };
  const sendExt = (obj) => enqueue(HOST_EXT, JSON.stringify(obj)), sendBin = (u8) => enqueue(HOST_EXT_BIN, u8);

  // Tabs of one paired browser share its policy and its end. Only the public pairing ID is sent.
  try { if (localStorage.getItem("bd-desktop-hint") === "1") doc.documentElement.dataset.desktopHint = "off"; } catch {}
  const pairBc = typeof BroadcastChannel === "function" ? new BroadcastChannel("bleed-browser-pair") : null;
  if (pairBc) pairBc.onmessage = (e) => { const d = e?.data; if (d && typeof d === "object" && typeof d.kind === "string") sendExt({ op: "pair.sync", kind: d.kind, bid: String(d.bid || ""), value: Boolean(d.value) }); };

  function callOutStr(invoke, flush) {
    if (!wasmAlive()) throw new Error("bd-boot: WASM instance unavailable");
    const ex = app.ex;
    let cap = 4096, ptr = ex.blood_alloc(cap, 16) >>> 0;
    if (!ptr) { memGrowFailed = true; throw new Error("bd-boot: WASM allocation failed (OOM)"); }
    try {
      let need = invoke(ptr, cap) >>> 0;
      if (need > cap) {
        if (need > LEGACY_MAX_OUT_BYTES) throw new RangeError(`bd-boot: outbound string exceeds ${LEGACY_MAX_OUT_BYTES} bytes`);
        ex.blood_free(ptr, cap);
        ptr = 0;
        cap = need;
        ptr = ex.blood_alloc(cap, 16) >>> 0;
        if (!ptr) { memGrowFailed = true; throw new Error("bd-boot: WASM allocation failed (OOM)"); }
        need = (flush || invoke)(ptr, cap) >>> 0;
      }
      const memLen = ex.memory.buffer.byteLength;
      if (ptr + need > memLen) throw new RangeError("bd-boot: outbound slice out of bounds");
      return td.decode(new Uint8Array(ex.memory.buffer, ptr, Math.min(need, cap)));
    } finally {
      if (ptr && !app?.retired) ex.blood_free(ptr, cap);
    }
  }

  function syncChrome() {
    if (!wasmAlive() || inWasm) return;
    const frame = withWasm(() => app.callOut((p, c) => app.ex.bd_sync_chrome(app.handle, p, c)));
    if (app?.retired) { onWasmRetired(); return; }
    if (frame?.byteLength) app.applyFrame(frame);
    flushIn();
  }

  function handleRet(bits, ev, allowZeroCur = false) {
    if (allowZeroCur) wantCoalesce = !!(bits & 16);
    if (!bits && !allowZeroCur) return;
    if ((bits & 4) && ev?.preventDefault) ev.preventDefault();
    const cid = (bits >>> 16) & 0xff;
    if (canvasEl && cid < CURSORS.length && (allowZeroCur || cid > 0) && cid !== lastCur) {
      lastCur = cid; canvasEl.style.cursor = CURSORS[cid];
    }
    if (bits & 2) syncChrome();
    if (bits & 9) scheduleFrame(false);
    if (bits & 32) {
      if (settleTimer) win.clearTimeout(settleTimer);
      settleTimer = win.setTimeout(() => { settleTimer = 0; lastTs = 0; scheduleFrame(false); }, 140);
    }
  }

  function clearBgFrame() { if (bgFrameTimer) { win.clearTimeout(bgFrameTimer); bgFrameTimer = 0; } }
  function armBgFrame() {
    if (bgFrameTimer || !doc.hidden || destroyed) return;
    // Browsers pause requestAnimationFrame in hidden tabs; flush one-shot agent/IO frames
    // via a timer without re-arming continuous shader animations while hidden.
    bgFrameTimer = win.setTimeout(() => {
      bgFrameTimer = 0;
      if (destroyed || !rafId) return;
      win.cancelAnimationFrame(rafId); rafId = 0;
      const f = forceNext;
      lastTs = 0; schedAt = 0; forceNext = false; rafChained = false;
      inBgFrame = true;
      try { runFrame(f, 100); } finally { inBgFrame = false; }
      rafChained = !!rafId;
    }, 100);
  }
  on(doc, "visibilitychange", () => { if (doc.hidden && rafId) armBgFrame(); else if (!doc.hidden) clearBgFrame(); });

  function scheduleFrame(force = false) {
    if (destroyed || app?.retired) return;
    if (force) forceNext = true;
    if (!rafId) {
      schedAt = performance.now();
      rafId = win.requestAnimationFrame((ts) => {
        rafId = 0; clearBgFrame();
        const now = performance.now();
        let dt = 16.67;
        if (rafChained && lastTs) {
          const raw = ts - lastTs;
          dt = raw >= 0 && raw < 1000 ? Math.min(100, raw) : 16.67;
        } else if (schedAt) {
          // Measure rAF/GPU-backpressure wait since scheduling, not idle gaps between discrete wheel ticks.
          const wait = now - schedAt;
          dt = wait >= 0 && wait < 1000 ? Math.min(100, Math.max(1, wait)) : 16.67;
        }
        const f = forceNext;
        lastTs = ts; schedAt = 0; forceNext = false; rafChained = false;
        runFrame(f, dt);
        rafChained = !!rafId;
      });
    }
    if (doc.hidden && (force || !inBgFrame)) armBgFrame();
  }

  function runFrame(force, dtMs) {
    if (!wasmAlive() || inWasm) return 0;
    if (needStageSync) syncResize(true);
    if (settleTimer) { win.clearTimeout(settleTimer); settleTimer = 0; }
    const flags = typeof force === "number" ? (force >>> 0) : (force ? 1 : 0);
    const t0 = performance.now();
    const bits = withWasm(() => app.ex.bd_frame(app.handle, Date.now(), dtMs, flags) >>> 0);
    lastFrameMs = performance.now() - t0; frameCount++;
    frameSamples.push(lastFrameMs); if (frameSamples.length > 120) frameSamples.shift();
    wantCoalesce = !!(bits & 16); handleRet(bits, null, true); flushIn();
    return bits;
  }

  function syncResize(force = false) {
    if (!wasmAlive() || inWasm) return;
    if (force) needStageSync = false;
    const ww = win.innerWidth || 1, wh = win.innerHeight || 1, dpr = win.devicePixelRatio || 1;
    const r = stageEl?.getBoundingClientRect?.() || { left: 0, top: 0, width: ww, height: wh };
    const key = `${ww},${wh},${r.left},${r.top},${r.width},${r.height},${dpr}`;
    if (!force && key === lastSizeKey) return;
    lastSizeKey = key;
    handleRet(withWasm(() => app.ex.bd_resize(app.handle, ww, wh, r.left, r.top, r.width, r.height, dpr) >>> 0));
  }

  function afterApply() {
    refreshRefs();
    syncSecretField();
    // notify() can apply a complete patch inside withWasm. Coalesce its layout reads
    // until the host can call bd_resize again, retaining any explicit stage.sync.
    if (!inWasm) syncResize(needStageSync);
    else if (!stageSyncQueued) {
      stageSyncQueued = true;
      queueMicrotask(() => { stageSyncQueued = false; syncResize(needStageSync); });
    }
  }

  // ResizeObserver misses changes of origin when both stage edges move together.
  const transitionEvents = ["transitionrun", "transitionend", "transitioncancel"];
  function trackStage() {
    stageRaf = 0;
    syncResize(false);
    if (stageTransitions.size && !stageRaf) stageRaf = win.requestAnimationFrame(trackStage);
  }
  function onStageTransition(e) {
    if (e.target !== stageEl || !/^(left|right|inset(?:-.+)?)$/.test(e.propertyName)) return;
    if (e.type === "transitionrun") {
      stageTransitions.add(e.propertyName);
      if (!stageRaf) stageRaf = win.requestAnimationFrame(trackStage);
    } else {
      stageTransitions.delete(e.propertyName);
      if (stageTransitions.size) return;
      if (stageRaf) win.cancelAnimationFrame(stageRaf);
      stageRaf = 0;
      syncResize(true);
    }
  }
  function unbindStage(el) {
    for (const ev of transitionEvents) el?.removeEventListener(ev, onStageTransition);
    if (stageRaf) win.cancelAnimationFrame(stageRaf);
    stageRaf = 0;
    stageTransitions.clear();
  }
  cleanups.push(() => unbindStage(stageEl));

  function refreshRefs() {
    const prevRx = rxEl, prevRy = ryEl, prevStage = stageEl;
    if (!canvasEl?.isConnected) canvasEl = root.querySelector("canvas.bd-canvas");
    if (!overlayEl?.isConnected) overlayEl = root.querySelector("canvas.bd-overlay-canvas");
    if (!stageEl?.isConnected) stageEl = root.querySelector(".bd-stage, .bd-dev-stage");
    if (!rxEl?.isConnected || !ryEl?.isConnected) {
      const hasR = !!root.querySelector(".bd-ruler");
      if (!rxEl?.isConnected) rxEl = hasR ? root.querySelector('.bd-ruler[data-axis="x"] > canvas') : null;
      if (!ryEl?.isConnected) ryEl = hasR ? root.querySelector('.bd-ruler[data-axis="y"] > canvas') : null;
    }
    if (stageEl !== prevStage) {
      unbindStage(prevStage);
      for (const ev of transitionEvents) stageEl?.addEventListener(ev, onStageTransition);
      if (prevStage) ro?.unobserve(prevStage);
      if (stageEl) ro?.observe(stageEl);
    }
    if ((rxEl && rxEl !== prevRx) || (ryEl && ryEl !== prevRy)) scheduleFrame(true);
    if (!talksEl?.isConnected && (talksEl = root.querySelector(".bd-comments"))) {
      talksObs?.disconnect();
      (talksObs ??= new MutationObserver(onTalkGone)).observe(talksEl, { childList: true });
    }
  }
  // A comment that closes leaves an inert copy for one beat, so its bubbles fold back into the pin.
  function onTalkGone(muts) {
    for (const m of muts) for (const n of m.removedNodes) {
      if (!n.matches?.(".bd-talk:not([data-state])") || n.isConnected || !m.target.isConnected) continue;
      const g = n.cloneNode(true);
      g.dataset.state = "closed"; g.inert = true; g.removeAttribute("role");
      for (const el of g.querySelectorAll("[id], [autofocus]")) { el.removeAttribute("id"); el.removeAttribute("autofocus"); }
      m.target.append(g);
      win.setTimeout(() => g.remove(), 170);
    }
  }

  const sendRgba = (reqId, w, h, u8) => sendBin(packTag(8, 12, (dv) => {
    dv.setUint32(1, reqId >>> 0, true); dv.setUint32(5, w >>> 0, true); dv.setUint32(9, h >>> 0, true);
  }, u8));

  async function sendFileHandleEntry(item, sx = 0, sy = 0, probeHead = true) {
    const isDir = item?.kind === "directory";
    const file = item?.file || (typeof item?.slice === "function" ? item : null);
    const handle = item?.handle || null;
    const regDesc = (file && handle) ? { file, handle, kind: isDir ? "directory" : "file", name: item?.name || file.name, mime: file.type || item?.mime || "" } : (handle || file || item);
    const reg = fileHost.register(regDesc, { kind: isDir ? "directory" : "file" });
    const fid = typeof reg === "number" ? reg : (reg?.fileId ?? 0);
    if (!fid) return;
    let head = new Uint8Array(0);
    let flags = (isDir ? FILE_HANDLE_FLAG.IS_DIR : 0) | (handle ? FILE_HANDLE_FLAG.HAS_FS_HANDLE : 0);
    const size = isDir ? 0 : Math.max(0, Number(file?.size ?? reg?.size ?? 0));
    if (!isDir && size > INLINE_READ_LIMIT) flags |= FILE_HANDLE_FLAG.STREAMING;
    if (!isDir && probeHead && file && size > 0) {
      try {
        head = new Uint8Array(await file.slice(0, Math.min(4096, size)).arrayBuffer());
        flags |= FILE_HANDLE_FLAG.PROBED;
      } catch {}
    }
    sendBin(encodeFileHandle({
      fileId: fid, sx, sy, size, flags,
      name: item?.name || file?.name || handle?.name || "file",
      mime: isDir ? "" : (file?.type || item?.mime || ""),
      head,
    }, true));
  }

  function reportFileError(err, fallbackMsg) {
    const msg = String(fallbackMsg || err?.message || "Could not read file").slice(0, 240);
    console.error("Bleed file:", msg, err || "");
    if (!destroyed && !app?.retired) sendExt({ op: "file.err", msg });
  }

  const WORKER_ROUTED_EXT_RE = /\.(?:psd|psb|pdf|ai|ait|eps|epsf|ps|dxf|svgz|tif|tiff|exr|hdr|abr|pat|asl|grd|aco|act|acv|alv|ahu|blw|cha|asv|axt|atn|csh|shc|cube|3dl|look|gpl|ase|acb|icc|icm|dng|cr2|cr3|nef|nrw|arw|srf|sr2|raf|orf|ori|rw2|pef|srw|3fr|fff|iiq|rwl|dcr|kdc|erf|mef|mos|mrw|x3f|heic|heif|xmp)$/i;

  // Routes 16-bit PNG, CMYK/YCCK JPEG (4-component SOF), and confirmed gain-map UltraHDR JPEG
  // (hdrgm: / ISO 21496 / jhgm — NOT bare MPF, which ordinary camera/phone JPEGs carry)
  // through HI_IB_FILE_HANDLE so codecs.wasm decodes them with OP_CODECS_RASTER_OPEN.
  function needsWorkerRasterDecode(u8) {
    if (!u8 || u8.byteLength < 26) return false;
    // PNG signature + IHDR bit depth byte at offset 24.
    if (u8[0] === 0x89 && u8[1] === 0x50 && u8[2] === 0x4e && u8[3] === 0x47
        && u8[4] === 0x0d && u8[5] === 0x0a && u8[6] === 0x1a && u8[7] === 0x0a
        && u8[12] === 0x49 && u8[13] === 0x48 && u8[14] === 0x44 && u8[15] === 0x52) {
      return u8[24] === 16;
    }
    // JPEG marker scan (bounded to first 256 KiB of header segments).
    if (u8[0] === 0xff && u8[1] === 0xd8) {
      const lim = Math.min(u8.byteLength, 262144);
      let p = 2;
      while (p + 4 <= lim) {
        if (u8[p] !== 0xff) break;
        while (p < lim && u8[p] === 0xff) p++;
        if (p >= lim) break;
        const mk = u8[p++];
        if (mk === 0xda || mk === 0xd9) break;
        if (mk === 0x01 || (mk >= 0xd0 && mk <= 0xd7)) continue;
        if (p + 2 > lim) break;
        const slen = (u8[p] << 8) | u8[p + 1];
        if (slen < 2 || p + slen > u8.byteLength) break;
        if ((mk >= 0xc0 && mk <= 0xc3) || (mk >= 0xc5 && mk <= 0xc7) || (mk >= 0xc9 && mk <= 0xcb) || (mk >= 0xcd && mk <= 0xcf)) {
          if (slen >= 8 && u8[p + 7] === 4) return true;
        } else if (mk === 0xe2 && slen >= 6) {
          const txt = td.decode(u8.subarray(p + 2, Math.min(p + slen, p + 256)));
          if (txt.includes("21496") || txt.includes("jhgm")) return true;
        } else if (mk === 0xe1 && slen >= 16) {
          const end = Math.min(p + slen, p + 8192);
          const txt = td.decode(u8.subarray(p + 2, end));
          if (txt.includes("hdrgm:") || txt.includes("21496") || txt.includes("jhgm")) return true;
        }
        p += slen;
      }
    }
    return false;
  }

  async function sendFiles(files, sx = 0, sy = 0, mods = 0) {
    const list = [];
    for (const item of files || []) { if (item) list.push(item); }
    if (!list.length || destroyed) return;
    let probed = 0;
    let handleCount = 0;
    let inlineOpen = false;
    try {
      for (const item of list) {
        if (destroyed) break;
        const isDir = item.kind === "directory";
        const f = item.file || (typeof item.slice === "function" ? item : null);
        const itemName = f?.name || item.name || item.handle?.name || "";
        const itemSize = isDir ? 0 : Math.max(0, Number(f?.size ?? item.size ?? 0) || 0);
        const useHandle = isDir || !f || itemSize > INLINE_READ_LIMIT || WORKER_ROUTED_EXT_RE.test(itemName);
        if (useHandle) {
          const doProbe = !isDir && probed < 64;
          if (doProbe) probed++;
          await sendFileHandleEntry(item, sx, sy, doProbe).then(() => { handleCount++; }).catch((err) => reportFileError(err, "Could not open dropped item"));
          continue;
        }
        const name = f.name || item.name || "file";
        const nb = te.encode(name), mb = te.encode(f.type || item.mime || "");
        const size = Math.max(0, Number(f.size) || 0);
        const headBytes = 13 + nb.length + mb.length;
        if (nb.length > 65535 || mb.length > 65535 || size > LEGACY_INLINE_FILE_MAX_BYTES || headBytes + size > LEGACY_MAX_IN_BYTES) {
          reportFileError(new RangeError(`file exceeds inline limit (${size} bytes)`), `Could not open ${name}: exceeds 256 MiB browser limit`);
          continue;
        }
        let bytes;
        try {
          bytes = new Uint8Array(await f.arrayBuffer());
        } catch (err) {
          reportFileError(err, `Could not read ${name}`);
          continue;
        }
        if (bytes.byteLength > LEGACY_INLINE_FILE_MAX_BYTES || headBytes + bytes.byteLength > LEGACY_MAX_IN_BYTES) {
          reportFileError(new RangeError(`file exceeds inline limit (${bytes.byteLength} bytes)`), `Could not open ${name}: exceeds 256 MiB browser limit`);
          continue;
        }
        if (needsWorkerRasterDecode(bytes)) {
          const doProbe = probed < 64;
          if (doProbe) probed++;
          await sendFileHandleEntry(item, sx, sy, doProbe).then(() => { handleCount++; }).catch((err) => reportFileError(err, "Could not open dropped item"));
          continue;
        }
        if (!inlineOpen && !app?.retired) {
          inlineOpen = true;
          sendExt({ op: "drop.begin", sx, sy, mods: mods >>> 0, count: list.length });
        }
        sendBin(packTag(9, 12 + nb.length + mb.length, (dv, out) => {
          dv.setFloat32(1, sx, true); dv.setFloat32(5, sy, true);
          dv.setUint16(9, nb.length, true); dv.setUint16(11, mb.length, true);
          out.set(nb, 13); out.set(mb, 13 + nb.length);
        }, bytes));
      }
    } finally {
      if (inlineOpen && !destroyed && !app?.retired) {
        sendExt({ op: "drop.end" });
      }
    }
    if (handleCount > 0 && !destroyed && !app?.retired) {
      sendExt({ op: "drop.batch", sx, sy, mods: mods >>> 0, count: handleCount });
    }
  }

  const fetchWasmData = (url) => fetch(url).then((r) => (r.ok ? r.arrayBuffer() : null)).catch(() => null);
  const applyWasmData = async (abP, getFn) => {
    const ab = await abP;
    if (!ab || !wasmAlive()) return;
    await new Promise((r) => setTimeout(r, 0));
    const fn = getFn();
    if (!wasmAlive() || typeof fn !== "function") return;
    const len = app.writeIn(new Uint8Array(ab));
    handleRet(withWasm(() => fn(app.handle, app.inPtr, len) >>> 0));
  };
  const ML_MODELS = ["auto", "fast", "hd", "ultra"];
  let mlP = null, mlInst = null;
  const getMl = () => (mlP ||= import("/js/bd-ml.js").then((m) => (mlInst = m.createBdMl({
    getDevice: () => rhi?.device || null,
    onProgress: (p) => sendExt({ op: "ml.progress", model: p.model || "", phase: p.phase || "", pct: Math.round(p.pct || 0), loaded: p.loaded || 0, total: p.total || 0 }),
  }))).catch(() => { mlP = null; return null; }));
  const readMlStatus = async () => {
    if (mlInst) {
      const s = await mlInst.status().catch(() => null);
      if (s) return { supported: !!s.supported, cachedFast: !!s.cached?.fast, cachedHd: !!s.cached?.hd, loadedFast: !!s.loaded?.fast, loadedHd: !!s.loaded?.hd };
    }
    let cachedFast = false, cachedHd = false;
    try {
      if (typeof caches !== "undefined" && caches?.open) {
        const ks = await (await caches.open("bleed-ml-v1")).keys();
        for (const k of ks) { if (k.url.includes("u2netp")) cachedFast = true; if (k.url.includes("birefnet")) cachedHd = true; }
      }
    } catch {}
    return { supported: !!(rhi?.device || navigator.gpu), cachedFast, cachedHd, loadedFast: false, loadedHd: false };
  };
  let fontsDone = false;
  const pendingFontOps = new Set();
  const trackFontOp = (p) => { const t = Promise.resolve(p).catch(noop).finally(() => pendingFontOps.delete(t)); pendingFontOps.add(t); return t; };
  const waitPendingFonts = async (budgetMs = 2500) => {
    const end = Date.now() + budgetMs;
    while (pendingFontOps.size > 0 && Date.now() < end) {
      const rem = Math.max(0, end - Date.now());
      await Promise.race([Promise.all([...pendingFontOps]), new Promise((ok) => setTimeout(ok, rem))]);
      // Allow a fetched font.css message to dispatch follow-up font.face commands before checking again.
      if (pendingFontOps.size === 0 && Date.now() + 20 < end) await new Promise((ok) => setTimeout(ok, 16));
    }
    const rem = Math.max(0, end - Date.now());
    if (rem > 0 && doc.fonts?.ready) await Promise.race([doc.fonts.ready, new Promise((ok) => setTimeout(ok, rem))]);
  };
  const ensureFonts = () => {
    if (!app || destroyed) return Promise.resolve();
    if (!fontsP) {
      if (fontsTimer) { win.clearTimeout(fontsTimer); fontsTimer = 0; }
      const catP = fetchWasmData("/data/fonts-catalog.json");
      const vibeP = fetchWasmData("/data/fonts-vibe.bin");
      fontsP = applyWasmData(catP, () => app?.ex?.bd_load_fonts_catalog).catch(noop)
        .then(() => applyWasmData(vibeP, () => app?.ex?.bd_load_fonts_vibe).catch(noop))
        .finally(() => { fontsDone = true; });
    }
    return fontsP;
  };

  async function runAgentEnv(env) {
    if (!wasmAlive()) return { ok: false, error: { code: "unavailable", message: "Editor closed" } };
    const b = env?.body, cmd = String(b?.cmd || ""), tool = String(b?.params?.name || ""), sub = String(b?.params?.arguments?.cmd || "");
    if (cmd.startsWith("fonts.") || sub.startsWith("fonts.") || /font/i.test(tool)) {
      await ensureFonts();
      if (!wasmAlive()) return { ok: false, error: { code: "unavailable", message: "Editor closed" } };
    }
    if (cmd.startsWith("render.") || sub.startsWith("render.") || tool.startsWith("render_")) {
      await waitPendingFonts(6000);
      if (!wasmAlive()) return { ok: false, error: { code: "unavailable", message: "Editor closed" } };
    }
    const len = app.writeIn(JSON.stringify(env));
    const raw = withWasm(() => callOutStr(
      (p, c) => app.ex.bd_agent_rpc(app.handle, app.inPtr, len, p, c),
      (p, c) => app.ex.bd_rpc_flush(app.handle, p, c),
    ));
    syncChrome();
    const res = JSON.parse(raw || "{}");
    return typeof res?.__bd_pending_req === "number" ? new Promise((ok) => pendingRpc.set(res.__bd_pending_req, ok)) : res;
  }

  const storage = createStorageShim({ onDirChanged: (id) => sendExt({ op: "dir.changed", id }) });
  const hostBufs = new Map();
  let nextHostBufId = 1;
  const allocHostBuf = (u8) => {
    if (!(u8 instanceof Uint8Array) || u8.byteLength > MAX_HOST_BUF_BYTES) return 0;
    let id = nextHostBufId;
    for (let tries = 0; tries < 1024 && (id === 0 || hostBufs.has(id)); tries++) {
      id = (id + 1) >>> 0 || 1;
    }
    if (id === 0 || hostBufs.has(id)) return 0;
    nextHostBufId = (id + 1) >>> 0 || 1;
    hostBufs.set(id, u8);
    rhi?.setHostBuf?.(id, u8);
    return id;
  };
  const freeHostBuf = (id) => {
    const k = id >>> 0;
    if (!k) return;
    hostBufs.delete(k);
    rhi?.freeHostBuf?.(k);
  };
  const secrets = new Map();
  let nextSecretId = 1;
  let activeSecretReqId = 0;
  let boundSecretEl = null;
  let boundSecretHasInput = false;
  const replySecret = (reqId, status, sid) => sendBin(packTag(24, 9, (d) => {
    d.setUint32(1, reqId >>> 0, true); d.setUint8(5, status & 0xff); d.setUint32(6, sid >>> 0, true);
  }));
  const wipeSecretId = (sid) => {
    const k = sid >>> 0;
    if (!k) return;
    const b = secrets.get(k);
    if (b) { b.fill(0); secrets.delete(k); }
  };
  const captureSecretField = (reqId) => {
    const rid = (reqId || activeSecretReqId) >>> 0;
    if (!rid) return;
    const inp = doc.getElementById?.("bd-pdf-secret");
    if (!inp || (inp.dataset?.req && (Number(inp.dataset.req) >>> 0) !== rid)) {
      replySecret(rid, FILE_STATUS.CANCELLED, 0);
      return;
    }
    const val = typeof inp.value === "string" ? inp.value : "";
    inp.value = "";
    boundSecretHasInput = false;
    if (!val || destroyed) {
      sendExt({ op: "secret.input", reqId: rid, hasInput: false });
      replySecret(rid, FILE_STATUS.BAD_FD, 0);
      return;
    }
    const bytes = te.encode(val);
    if (bytes.byteLength > 4096) {
      bytes.fill(0);
      sendExt({ op: "secret.input", reqId: rid, hasInput: false });
      replySecret(rid, FILE_STATUS.TOO_LARGE, 0);
      return;
    }
    const sid = nextSecretId; nextSecretId = (nextSecretId + 1) >>> 0 || 1;
    secrets.set(sid, bytes);
    if (activeSecretReqId === rid) activeSecretReqId = 0;
    replySecret(rid, FILE_STATUS.OK, sid);
  };
  const syncSecretField = () => {
    if (destroyed) return;
    const inp = doc.getElementById?.("bd-pdf-secret") || null;
    if (boundSecretEl && boundSecretEl !== inp) {
      try { boundSecretEl.value = ""; } catch {}
      boundSecretEl = null;
      boundSecretHasInput = false;
    }
    if (!inp || !activeSecretReqId) return;
    const elReq = Number(inp.dataset?.req || 0) >>> 0;
    if (elReq !== activeSecretReqId || boundSecretEl === inp) return;
    boundSecretEl = inp;
    boundSecretHasInput = Boolean(inp.value && inp.value.length > 0);
    inp.addEventListener("input", () => {
      if (destroyed || boundSecretEl !== inp) return;
      const has = Boolean(inp.value && inp.value.length > 0);
      if (has !== boundSecretHasInput) {
        boundSecretHasInput = has;
        sendExt({ op: "secret.input", reqId: elReq, hasInput: has });
      }
    });
    inp.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        inp.value = "";
        boundSecretHasInput = false;
        if (activeSecretReqId === elReq) activeSecretReqId = 0;
        replySecret(elReq, FILE_STATUS.CANCELLED, 0);
      } else if (e.key === "Enter" && !e.isComposing) {
        e.preventDefault();
        e.stopPropagation();
        if (inp.value && inp.value.length > 0) captureSecretField(elReq);
      }
    });
    if (boundSecretHasInput) sendExt({ op: "secret.input", reqId: elReq, hasInput: true });
    queueMicrotask(() => { if (inp.isConnected && !inp.disabled && doc.activeElement !== inp) { try { inp.focus(); } catch {} } });
  };
  const FONT_BYTES_HOSTS = new Set([
    "cdn.jsdelivr.net", "fonts.bunny.net", "fonts.gstatic.com", "cdn.fontshare.com", "fontlibrary.org",
  ]);
  const isAllowedFontBytesUrl = (raw) => {
    if (typeof raw !== "string" || !raw || raw.includes("#") || raw.includes("..") || raw.includes("\\")) return false;
    if (raw.startsWith("/fonts/") && !raw.startsWith("//")) return /\.(?:woff2|woff|ttf|otf)$/i.test(raw);
    try {
      const u = new URL(raw);
      return u.protocol === "https:" && !u.username && !u.password && !u.port && FONT_BYTES_HOSTS.has(u.hostname);
    } catch { return false; }
  };
  let scratch = null, workerPool = null, catalogShim = null, catalogShimP = null, libHost = null, libHostP = null;
  let nextJsJobId = 0x6000_0001, nextJsFileId = 0x6000_0001;
  const jsWorkerJobs = new Map();
  const iccInflight = new Set();
  const catalogJobs = new Set();
  const downloadIdsByFile = new Map(); // fileId -> downloadId[]
  const pendingStoWrites = new Map();  // path -> Promise<boolean>
  const failedStoWrites = new Set();   // paths whose latest sto.write failed
  const stoWriteSeq = new Map();       // path -> monotonic write count (guards delayed sto.remove)
  const waitStoWrites = (paths) => {
    // Snapshot in-flight promises synchronously before awaiting so a barrier
    // waits on the exact preceding writes and cannot miss an earlier failure.
    const snaps = [];
    for (const rawP of paths) {
      const k = String(rawP || "");
      if (!k) continue;
      const cur = pendingStoWrites.get(k);
      if (cur) snaps.push(cur);
      else if (failedStoWrites.has(k)) return Promise.resolve(false);
    }
    if (!snaps.length) return Promise.resolve(true);
    return Promise.all(snaps).then((rs) => rs.every(Boolean));
  };
  const enqueueStoWrite = (path, data, after = null, ackTag = null) => {
    const seq = (stoWriteSeq.get(path) || 0) + 1;
    stoWriteSeq.set(path, seq);
    failedStoWrites.delete(path);
    const prev = pendingStoWrites.get(path) || null;
    const depsP = after && after.length ? waitStoWrites(after) : Promise.resolve(true);
    const wp = (async () => {
      const depsOk = await depsP;
      if (prev) await prev.catch(() => false);
      if ((stoWriteSeq.get(path) || 0) !== seq) {
        // Superseded by a newer write to the same path; skip stale write.
        return false;
      }
      if (!depsOk) {
        if (pendingStoWrites.get(path) === wp) failedStoWrites.add(path);
        sendExt({ op: "sto.write_err", path, code: "DEP_FAILED", tag: ackTag || "" });
        return false;
      }
      try {
        await storage.write(path, data);
        if (ackTag !== null) sendExt({ op: "sto.write_ok", path, tag: ackTag });
        return true;
      } catch (err) {
        if (pendingStoWrites.get(path) === wp) failedStoWrites.add(path);
        if (err?.name === "QuotaExceededError") { quotaExceeded = true; void sendTelemetry(); }
        sendExt({ op: "sto.write_err", path, code: err?.name === "QuotaExceededError" ? "QUOTA" : String(err?.code || "IO"), tag: ackTag || "" });
        return false;
      }
    })().finally(() => {
      if (pendingStoWrites.get(path) === wp) pendingStoWrites.delete(path);
    });
    pendingStoWrites.set(path, wp);
    return wp;
  };
  const manifestUrl = opts.wasmManifestUrl || root.dataset.wasmManifest || "/wasm/manifest.json";
  const fileHost = createFileHost({ win, doc, closeWorkerFile: (fid) => workerPool?.closeFile?.(fid) });
  void fileHost.sweepDeadExports?.().catch(noop);
  if (navigator.storage?.persisted) {
    void navigator.storage.persisted().then((ok) => { persistedStorage = !!ok; }).catch(noop);
  }

  function encodeHostCapsFrame(gpuCaps = null) {
    const c = gpuCaps || rhi?.getCaps?.() || {};
    const { os, arch, isMobile } = detectHostOsArch(navigator);
    const isGl2 = rhi?.backendName === "webgl2";
    const gamut = win.matchMedia?.("(color-gamut: rec2020)").matches ? 2
      : (win.matchMedia?.("(color-gamut: p3)").matches ? 1 : 0);
    const hdrDisp = !!win.matchMedia?.("(dynamic-range: high)").matches;
    const dmRaw = Number(navigator.deviceMemory || 0);
    const dm = Number.isFinite(dmRaw) && dmRaw > 0 ? Math.min(255, Math.max(1, Math.round(dmRaw))) : 0;
    const hcRaw = Number(navigator.hardwareConcurrency || 0);
    const hc = Number.isFinite(hcRaw) && hcRaw > 0 ? Math.min(255, Math.max(1, Math.trunc(hcRaw))) : 1;
    let flags = 0;
    if (win.__bdDesktop) flags |= 1;
    if (isMobile) flags |= 2;
    if (scratchKind === SCRATCH_KIND.OPFS_SYNC) flags |= 4;
    if (storage.supportsFsaa()) flags |= 8;
    if (typeof win.showSaveFilePicker === "function") flags |= 16;
    if (hdrDisp) flags |= 64;
    if (persistedStorage) flags |= 128;
    if (typeof win.DataTransferItem !== "undefined" && typeof win.DataTransferItem.prototype?.getAsFileSystemHandle === "function") flags |= 256;
    if (hasWasmSimd()) flags |= 512;
    const out = new Uint8Array(65);
    const dv = new DataView(out.buffer);
    dv.setUint8(0, 20); // HI_IB_HOST_CAPS
    dv.setUint8(1, 1);  // HOST_CAPS_VERSION
    dv.setUint8(2, os);
    dv.setUint8(3, arch);
    dv.setUint8(4, isGl2 ? 1 : 0);
    dv.setUint8(5, scratchKind & 0xff);
    dv.setUint8(6, gamut);
    dv.setUint8(7, dm);
    dv.setUint8(8, hc);
    dv.setUint16(9, flags & 1023, true);
    dv.setUint16(11, hdrDisp ? 512 : 256, true); // Q8.8: 2.0 or 1.0
    dv.setUint32(13, (Number(c.features) >>> 0) & 0x3fff, true);
    dv.setUint32(17, Math.min(0xffffffff, Math.max(0, Number(c.maxTexDim ?? rhi?.maxTexDim ?? 8192))) >>> 0, true);
    dv.setUint16(21, Math.min(0xffff, Math.max(0, Number(c.maxTexDim3D ?? 2048))), true);
    dv.setUint16(23, Math.min(0xffff, Math.max(0, Number(c.maxArrayLayers ?? 256))), true);
    dv.setUint32(25, Math.min(0xffffffff, Math.max(0, Number(c.maxComputeWorkgroupsPerDimension ?? 0))) >>> 0, true);
    dv.setUint32(29, Math.min(0xffffffff, Math.max(0, Number(c.maxComputeWorkgroupStorageSize ?? 0))) >>> 0, true);
    dv.setUint16(33, Math.min(0xffff, Math.max(0, Number(c.maxComputeInvocationsPerWorkgroup ?? 0))), true);
    dv.setUint8(35, Math.min(255, Math.max(0, Number(c.maxStorageBuffersPerShaderStage ?? 0))));
    dv.setUint8(36, Math.min(255, Math.max(0, Number(c.maxStorageTexturesPerShaderStage ?? 0))));
    dv.setUint32(37, Math.min(0xffffffff, Math.max(0, Number(c.maxStorage ?? 0))) >>> 0, true);
    dv.setBigUint64(41, BigInt(Math.max(0, Math.trunc(Number(c.maxBufSize ?? 0)))), true);
    dv.setBigUint64(49, 0n, true);
    dv.setBigUint64(57, 0n, true);
    return out;
  }

  function applyCanvasHdrCss(extended) {
    if (!canvasEl) return;
    const want = extended ? "no-limit" : "standard";
    if (canvasEl.style.dynamicRangeLimit !== want) canvasEl.style.dynamicRangeLimit = want;
  }

  function sendHostCaps(gpuCaps = null) {
    if (!wasmAlive() || !rhi) return;
    const c = gpuCaps || rhi.getCaps?.() || null;
    sendBin(encodeHostCapsFrame(c));
    if (c && (c.canvasCs || c.swapFormat || c.toneMapping)) {
      const csMap = { "srgb": 0, "display-p3": 1, "srgb-linear": 2, "display-p3-linear": 3 };
      const cs = csMap[String(c.canvasCs || "srgb")] ?? 0;
      const swapFmt = c.swapFormat === "rgba16float" ? 1 : 0;
      const toneMap = c.toneMapping === "extended" ? 1 : 0;
      applyCanvasHdrCss(toneMap === 1);
      sendExt({ op: "gpu.swap", cs, swapFmt, toneMap });
    }
  }

  async function sendTelemetry() {
    if (!wasmAlive()) return;
    let usage = 0, quota = 0;
    if (navigator.storage?.estimate) {
      try {
        const est = await navigator.storage.estimate();
        usage = Math.max(0, Math.trunc(Number(est?.usage || 0)));
        quota = Math.max(0, Math.trunc(Number(est?.quota || 0)));
      } catch {}
    }
    if (!wasmAlive()) return;
    const wt = workerPool?.getTelemetry?.() || null;
    let maxWCommit = 0;
    if (wt?.workers) {
      for (const w of wt.workers) {
        const cb = Number(w?.committedBytes || 0);
        if (cb > maxWCommit) maxWCommit = cb;
      }
    }
    let p95 = 0;
    if (frameSamples.length) {
      const sorted = frameSamples.slice().sort((a, b) => a - b);
      p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))];
    }
    let flags = 0;
    if (memGrowFailed) flags |= 1;
    if (quotaExceeded) flags |= 2;
    if (gpuLost) flags |= 4;
    if ((wt?.pausedWorkers || 0) > 0) flags |= 8;
    if (persistedStorage) flags |= 16;
    const out = new Uint8Array(65);
    const dv = new DataView(out.buffer);
    dv.setUint8(0, 21); // HI_IB_TELEMETRY
    dv.setUint8(1, 1);  // TELEMETRY_VERSION
    dv.setUint8(2, scratchKind & 0xff);
    dv.setUint8(3, flags & 31);
    dv.setUint8(4, Math.min(255, (wt?.activeWorkers || 0) + (catalogShim?.workerReady ? 1 : 0)));
    dv.setFloat32(5, Number.isFinite(p95) && p95 >= 0 ? p95 : 0, true);
    dv.setBigUint64(9, BigInt(Math.max(0, memoryRef.memory?.buffer?.byteLength || 0)), true);
    dv.setBigUint64(17, BigInt(Math.max(0, Math.trunc(Number(wt?.totalLiveBytes || 0)))), true);
    dv.setBigUint64(25, BigInt(Math.max(0, Math.trunc(maxWCommit))), true);
    dv.setBigUint64(33, BigInt(Math.max(0, Math.trunc(Number(rhi?.getGpuBytes?.() || 0)))), true);
    dv.setBigUint64(41, BigInt(Math.max(0, Math.trunc(scratchBytes))), true);
    dv.setBigUint64(49, BigInt(usage), true);
    dv.setBigUint64(57, BigInt(quota), true);
    sendBin(out);
  }

  function getScratch() {
    if (destroyed) return null;
    if (!scratch) {
      scratch = createScratchClient({
        win,
        onTileRefs: (jobId, count, payload) => { workerPool?.notifyTileRefs(jobId, count, payload); },
        onPersistHint: () => { void fileHost.requestPersist().then((ok) => { if (ok) persistedStorage = true; }).catch(noop); },
        onQuotaError: () => { quotaExceeded = true; void sendTelemetry(); },
      });
      void scratch.ready.then((info) => {
        if (destroyed || !info) return;
        const next = Number(info.scratchKind ?? scratchKind);
        if (next !== scratchKind) { scratchKind = next; sendHostCaps(); }
      }).catch(noop);
    }
    return scratch;
  }

  function getWorkerPool() {
    if (destroyed) return null;
    if (!workerPool) {
      workerPool = createWorkerPool({
        manifestUrl,
        registerHostBuf: (bytes, jobId) => {
          const jr = jsWorkerJobs.get(jobId);
          if (jr) { jr.hostBufs.push(bytes); return 0xffff_fffe; }
          return allocHostBuf(bytes);
        },
        createScratchPort: (slotId) => getScratch()?.openWorkerPort(slotId),
        releaseScratchPort: (slotId) => scratch?.closeWorkerPort(slotId),
        onMessage: ({ jobId, kind, status, payload }) => {
          const jr = jsWorkerJobs.get(jobId);
          if (jr) {
            if (kind === HI_WORKER_MSG.HOST_BUF_READY) return;
            if (kind === HI_WORKER_MSG.DONE) {
              jsWorkerJobs.delete(jobId);
              jr.resolve({ payload: payload instanceof Uint8Array ? payload : new Uint8Array(0), hostBufs: jr.hostBufs });
            } else if (kind === HI_WORKER_MSG.ERR || kind === HI_WORKER_MSG.TRAPPED) {
              jsWorkerJobs.delete(jobId);
              const rawTxt = payload instanceof Uint8Array ? new TextDecoder().decode(payload) : "";
              const m = /^[A-Z_]+:\s*\[([a-z0-9_]+)\]\s*(.*)$/s.exec(rawTxt);
              const err = new Error(m ? m[2] : status === WORKER_STATUS.TIMEOUT ? "This photo took too long to process" : (rawTxt || `worker error (${status})`));
              err.code = m ? m[1] : (rawTxt.startsWith("UNSUPPORTED:") ? "unsupported" : "worker_err");
              err.status = status;
              jr.reject(err);
            }
            return;
          }
          if (destroyed || app?.retired) return;
          const u8 = payload instanceof Uint8Array ? payload : new Uint8Array(0);
          if (u8.byteLength + 8 > MAX_V2_FRAME_BYTES) {
            sendBin(encodeWorkerMsg(jobId, HI_WORKER_MSG.ERR, WORKER_STATUS.TOO_LARGE, te.encode("worker message exceeds 4 MiB frame cap"), true));
            return;
          }
          sendBin(encodeWorkerMsg(jobId, kind, status, u8, true));
        },
        onLog: (ev) => { if (ev?.text) console.debug(`[bleed-worker ${ev.modId}]`, ev.text); },
      });
    }
    return workerPool;
  }

  function getCatalogShim() {
    if (destroyed) return Promise.resolve(null);
    if (catalogShim) return Promise.resolve(catalogShim);
    if (!catalogShimP) {
      catalogShimP = (async () => {
        const [{ createCatalogShim }, mf] = await Promise.all([
          import("./bd-catalog-shim.js"),
          getWorkerPool()?.loadManifest?.().catch(() => null),
        ]);
        if (destroyed) return null;
        const entry = mf?.modules?.catalog ?? mf?.catalog;
        const catUrl = typeof entry === "string" ? entry : (entry?.url || "/wasm/catalog.wasm");
        catalogShim = createCatalogShim({
          wasmUrl: catUrl,
          window: win,
          document: doc,
          onRoleChange: (nextRole) => { if (!destroyed && !app?.retired) libHost?.onRoleChange?.(nextRole); },
          onEvent: (kind, data) => {
            if (destroyed || app?.retired) return;
            const code = (typeof kind === "number" ? kind : (CAT_EVENT_CODE[String(kind || "")] ?? 0)) & 0xffff;
            const pl = data instanceof Uint8Array
              ? data
              : (data?.payload instanceof Uint8Array
                ? data.payload
                : te.encode(JSON.stringify({ kind: String(kind ?? ""), data: data ?? null })));
            if (pl.byteLength + 8 <= MAX_V2_FRAME_BYTES) {
              sendBin(encodeWorkerMsg(0, HI_WORKER_MSG.EVENT, code, pl, true));
            }
          },
          onError: (err) => console.warn("Bleed catalog:", err?.message || err),
        });
        return catalogShim;
      })().catch((err) => { catalogShimP = null; throw err; });
    }
    return catalogShimP;
  }

  async function runJsWorkerOp({ modId, op, payload, files = null }) {
    const pool = getWorkerPool();
    if (!pool || destroyed) throw new Error("worker pool unavailable");
    const jobId = (nextJsJobId++) >>> 0;
    const fids = [];
    if (Array.isArray(files)) {
      for (const pair of files) if (Array.isArray(pair) && pair[0]) fids.push(pair[0] >>> 0);
    }
    try {
      return await new Promise((resolve, reject) => {
        jsWorkerJobs.set(jobId, { resolve, reject, hostBufs: [] });
        const ok = pool.submit({ modId, jobId, op, payload, files });
        if (!ok && jsWorkerJobs.has(jobId)) {
          jsWorkerJobs.delete(jobId);
          reject(new Error(`worker submit rejected (mod=${modId}, op=0x${op.toString(16)})`));
        }
      });
    } finally {
      for (const fid of fids) { try { await pool.closeFile(fid); } catch {} }
    }
  }

  function getLibHost() {
    if (destroyed) return Promise.resolve(null);
    if (libHost) return Promise.resolve(libHost);
    if (!libHostP) {
      libHostP = import("./bd-library.js").then(({ createLibraryHost }) => {
        if (destroyed) return null;
        libHost = createLibraryHost({
          win,
          doc,
          getCatalogShim,
          runWorkerOp: runJsWorkerOp,
          allocFileId: () => (nextJsFileId++) >>> 0,
          fileHost,
          img,
          storage,
          sendExt: (obj) => { if (!destroyed && !app?.retired) sendExt(obj); },
        });
        return libHost;
      }).catch((err) => { libHostP = null; throw err; });
    }
    return libHostP;
  }

  const sendScratchRes = (reqId, op, status, payload = null) => {
    sendBin(packTag(17, 6, (dv) => {
      dv.setUint32(1, reqId >>> 0, true);
      dv.setUint8(5, op & 0xff);
      dv.setUint8(6, status & 0xff);
    }, payload));
  };

  async function runScratchItem(reqId, op, payload) {
    const sc = getScratch();
    if (!sc) return sendScratchRes(reqId, op, SCRATCH_STATUS.CLOSED);
    try {
      await sc.ready;
      if (op === SCRATCH_OP.PUT) {
        const r = await sc.put(payload);
        const st = r?.status ?? SCRATCH_STATUS.ERR;
        if (st === SCRATCH_STATUS.QUOTA) quotaExceeded = true;
        if (st !== SCRATCH_STATUS.OK) return sendScratchRes(reqId, op, st);
        const out = new Uint8Array(12), odv = new DataView(out.buffer);
        odv.setBigUint64(0, BigInt(r.scratchId ?? 0n), true);
        odv.setUint32(8, (r.compBytes ?? payload.byteLength) >>> 0, true);
        return sendScratchRes(reqId, op, SCRATCH_STATUS.OK, out);
      }
      if (op === SCRATCH_OP.GET) {
        if (payload.byteLength !== 8) return sendScratchRes(reqId, op, SCRATCH_STATUS.BAD_ARG);
        const sid = new DataView(payload.buffer, payload.byteOffset, 8).getBigUint64(0, true);
        const r = await sc.get(sid);
        const st = r?.status ?? SCRATCH_STATUS.ERR;
        if (st !== SCRATCH_STATUS.OK || !r?.data) return sendScratchRes(reqId, op, st);
        const data = r.data instanceof Uint8Array ? r.data : new Uint8Array(r.data);
        if (data.byteLength + 7 > MAX_V2_FRAME_BYTES) return sendScratchRes(reqId, op, SCRATCH_STATUS.TOO_LARGE);
        return sendScratchRes(reqId, op, SCRATCH_STATUS.OK, data);
      }
      if (op === SCRATCH_OP.DEL) {
        if (payload.byteLength % 8 !== 0) return sendScratchRes(reqId, op, SCRATCH_STATUS.BAD_ARG);
        const pdv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
        const ids = [];
        for (let o = 0; o < payload.byteLength; o += 8) ids.push(pdv.getBigUint64(o, true));
        const r = await sc.del(ids);
        const out = new Uint8Array(4);
        new DataView(out.buffer).setUint32(0, (r?.removed ?? 0) >>> 0, true);
        return sendScratchRes(reqId, op, r?.status ?? SCRATCH_STATUS.OK, out);
      }
      if (op === SCRATCH_OP.TRIM) {
        const r = await sc.trim();
        if (r?.stats) scratchBytes = Math.max(0, Number(r.stats.usedBytes ?? r.stats.liveBytes ?? scratchBytes));
        const out = new Uint8Array(8);
        new DataView(out.buffer).setBigUint64(0, BigInt(Math.max(0, Math.trunc(Number(r?.freedBytes ?? 0)))), true);
        return sendScratchRes(reqId, op, r?.status ?? SCRATCH_STATUS.OK, out);
      }
      if (op === SCRATCH_OP.STAT) {
        const r = await sc.stat();
        const s = r?.stats || {};
        const used = Math.max(0, Math.trunc(Number(s.usedBytes ?? s.liveBytes ?? 0)));
        const cap = Math.max(0, Math.trunc(Number(s.fileBytes ?? s.capacityBytes ?? s.maxBytes ?? 0)));
        const recs = Math.max(0, Math.trunc(Number(s.entries ?? s.records ?? s.count ?? 0)));
        scratchBytes = used;
        const out = new Uint8Array(24), odv = new DataView(out.buffer);
        odv.setUint8(0, sc.scratchKind & 0xff);
        odv.setUint32(4, recs >>> 0, true);
        odv.setBigUint64(8, BigInt(used), true);
        odv.setBigUint64(16, BigInt(cap), true);
        return sendScratchRes(reqId, op, r?.status ?? SCRATCH_STATUS.OK, out);
      }
      sendScratchRes(reqId, op, SCRATCH_STATUS.BAD_ARG);
    } catch {
      sendScratchRes(reqId, op, SCRATCH_STATUS.IO);
    }
  }
  const peerP = storage.getPeerSlot();
  const img = createImgHost({
    onHeader: (hash, hdr, mime) => {
      const hb = te.encode(hash), mb = te.encode(mime || "");
      sendBin(packTag(7, 4 + hb.length + mb.length, (dv, out) => {
        dv.setUint16(1, hb.length, true); dv.setUint16(3, mb.length, true); out.set(hb, 5); out.set(mb, 5 + hb.length);
      }, hdr));
    },
    onDecoded: (reqId, bmpId, w, h) => {
      if (!wasmAlive()) { if (bmpId) img.freeBitmap(bmpId); return; }
      const go = () => { if (wasmAlive()) handleRet(withWasm(() => app.ex.bd_img_decoded(app.handle, reqId >>> 0, bmpId >>> 0, w >>> 0, h >>> 0) >>> 0)); else if (bmpId) img.freeBitmap(bmpId); };
      if (inWasm) queueMicrotask(go); else go();
    },
    onRgba: (reqId, _h, w, h, u8) => sendRgba(reqId, w, h, u8), onMissing: (hash) => sendExt({ op: "img.missing", hash }),
  });
  const text = createTextShim({
    hostEl: doc.body,
    onFontLoaded: (family, weight, style, ok) => sendExt({ op: "font.loaded", family, weight, style, ok }),
    onFontOp: trackFontOp,
    onTextEdit: (msg) => sendExt(msg),
  });
  const net = createNetShim({
    onBcMsg: (u8) => sendBin(packTag(1, 0, null, u8)),
    onWsOpen: (id) => sendExt({ op: "ws.open", id }),
    onWsMsg: (id, d) => {
      if (typeof d !== "string") return sendBin(packId(2, id, d));
      if (!fontsDone && (d.includes("fonts.") || d.includes("fonts_") || d.includes("font_"))) {
        let ft = 0;
        return void Promise.race([ensureFonts(), new Promise((ok) => { ft = win.setTimeout(ok, 10000); })])
          .finally(() => { if (ft) win.clearTimeout(ft); sendExt({ op: "ws.msg", id, text: d }); });
      }
      sendExt({ op: "ws.msg", id, text: d });
    },
    onWsClose: (id, code, reason) => sendExt({ op: "ws.close", id, code, reason }),
    onRtcOpen: (id) => sendExt({ op: "rtc.open", id }), onRtcClose: (id) => sendExt({ op: "rtc.close", id }),
    onRtcMsg: (id, u8) => sendBin(packId(3, id, u8)),
    onRtcCursor: (id, u8) => sendBin(packId(12, id, u8)),
    onLocalAgentRpc: (token, body) => runAgentEnv({ __bd_kind: body?.jsonrpc ? "mcp" : "rpc", __bd_local_qa: false, __bd_token: String(token || ""), body }),
  });

  function startDrag(cursor, sx, sy) {
    dragCleanup?.();
    let lx = typeof sx === "number" ? sx : lastDownX, ly = typeof sy === "number" ? sy : lastDownY;
    if (cursor && doc.body) doc.body.style.cursor = cursor;
    const emit = (op, e) => { const dx = lx === null ? 0 : e.clientX - lx, dy = ly === null ? 0 : e.clientY - ly; lx = e.clientX; ly = e.clientY; sendExt({ op, x: lx, y: ly, dx, dy, mods: modsOf(e) }); };
    const mv = (e) => emit("drag.move", e), up = (e) => { emit("drag.end", e); dragCleanup?.(); };
    for (const [ev, fn] of [["pointermove", mv], ["pointerup", up], ["pointercancel", up]]) win.addEventListener(ev, fn, true);
    dragCleanup = () => {
      dragCleanup = null; if (doc.body) doc.body.style.cursor = "";
      for (const [ev, fn] of [["pointermove", mv], ["pointerup", up], ["pointercancel", up]]) win.removeEventListener(ev, fn, true);
    };
  }

  function onExtBin(raw) {
    if (!raw.byteLength) return;
    const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength), tag = raw[0];
    const rd = (o, n) => td.decode(raw.subarray(o, o + n));
    if (tag === 1) return net.bcSend(raw.subarray(1));
    if (tag === 2 || tag === 3) return (tag === 2 ? net.wsSendBin : net.rtcSend)(dv.getUint32(1, true), raw.subarray(5));
    if (tag === 4) { const k = dv.getUint32(1, true); return void net.aesImport(k, raw.subarray(5)).then(() => sendExt({ op: "aes.ready", keyId: k })).catch(noop); }
    if (tag === 5 || tag === 6) {
      const rid = dv.getUint32(1, true), kid = dv.getUint32(5, true), al = dv.getUint32(9, true);
      const fn = tag === 5 ? net.aesEncrypt : net.aesDecrypt;
      return void fn(kid, raw.subarray(13, 25), raw.subarray(25, 25 + al), raw.subarray(25 + al)).then((o) => sendBin(packId(tag - 1, rid, o))).catch(() => sendExt({ op: "aes.err", reqId: rid }));
    }
    if (tag === 7) {
      const pl = dv.getUint16(1, true), path = rd(3, pl), data = raw.subarray(3 + pl).slice();
      enqueueStoWrite(path, data);
      return;
    }
    if (tag === 8 || tag === 10) {
      const al = dv.getUint16(1, true), bl = dv.getUint16(3, true), a = rd(5, al), b = rd(5 + al, bl), bytes = raw.subarray(5 + al + bl).slice();
      return tag === 8 ? img.putBlob(a, new Blob([bytes], { type: b })) : storage.download(a, bytes, b);
    }
    if (tag === 9) { const fl = dv.getUint16(1, true); return void trackFontOp(text.loadFontFace(rd(3, fl), raw.subarray(3 + fl).slice().buffer, "100 900", "normal")); }
    if (tag === 11) {
      let p = 1;
      const rs = () => { const n = dv.getUint16(p, true), s = rd(p + 2, n); p += 2 + n; return s; };
      const pid = rs(), wc = dv.getUint32(p, true), writes = [], deletes = []; p += 4;
      for (let i = 0; i < wc; i++) { const path = rs(); p++; const dl = dv.getUint32(p, true); p += 4; writes.push({ path, is_bin: true, bytes: raw.subarray(p, p + dl).slice() }); p += dl; }
      const dc = dv.getUint32(p, true); p += 4;
      for (let i = 0; i < dc; i++) deletes.push(rs());
      storage.dirWrite(pid, writes, deletes).catch((err) => {
        if (err?.name === "QuotaExceededError") quotaExceeded = true;
        sendExt({ op: "dir.write_err", id: pid, code: String(err?.code || "IO"), msg: String(err?.message || err || "Folder write failed").slice(0, 240) });
      });
      return;
    }
    if (tag === 12) return net.rtcSendCursor(dv.getUint32(1, true), raw.subarray(5));
    if (tag === 13) {
      const ul = dv.getUint16(1, true), cl = dv.getUint16(3, true), hl = dv.getUint16(5, true), o = 7 + ul + cl;
      const url = rd(7, ul), cap = rd(7 + ul, cl), hash = rd(o, hl), body = raw.subarray(o + hl).slice();
      return void fetch(url, { method: "PUT", headers: { Authorization: "Bearer " + cap, "Content-Type": "application/octet-stream" }, body })
        .then((r) => sendExt({ op: "blob.status", action: "put", hash, status: r.status, ok: r.ok }))
        .catch(() => sendExt({ op: "blob.status", action: "put", hash, status: 0, ok: false }));
    }
    if (tag === 14) {
      const rid = dv.getUint32(1, true), w = Math.max(1, dv.getUint32(5, true)), h = Math.max(1, dv.getUint32(9, true)), bwc2 = raw.subarray(13).slice();
      return void waitPendingFonts(2500).then(async () => {
        const oc = new OffscreenCanvas(w, h); applyCanvas2d(oc, bwc2);
        await rhiOpts.onExport(rid, await oc.convertToBlob({ type: "image/png" }), oc.width, oc.height, "image/png");
      }).catch(() => sendExt({ op: "export.done", reqId: rid, ok: false }));
    }
    if (tag === 15) {
      if (raw.byteLength < 14) return;
      const rid = dv.getUint32(1, true), mc = raw[5], w = dv.getUint32(6, true), h = dv.getUint32(10, true), rgba = raw.subarray(14).slice();
      const model = ML_MODELS[mc] || "auto", fail = (err) => {
        const msg = err ? String(err?.message || err).slice(0, 240) : "";
        sendBin(packTag(15, 14, (d) => d.setUint32(1, rid, true), msg ? new TextEncoder().encode(msg) : undefined));
      };
      if (!w || !h || rgba.byteLength < w * h * 4) return fail("invalid segmentation input");
      return void (async () => {
        const ml = await getMl();
        if (!ml || destroyed) return fail("WebGPU ML runtime unavailable");
        let lastErr = "";
        const run = (m) => ml.segment({ model: m, rgba, w, h, box: null }).catch((e) => { lastErr = String(e?.message || e || ""); return null; });
        let r = await run(model);
        if ((!r?.ok || !r.mask) && model !== "fast") r = await run("fast");
        if (!r?.ok || !r.mask || r.maskW > 65535 || r.maskH > 65535 || r.mask.byteLength !== r.maskW * r.maskH) return fail(lastErr || "segmentation failed");
        const uc = Math.max(1, ML_MODELS.indexOf(r.model));
        sendBin(packTag(15, 14, (d) => { d.setUint32(1, rid, true); d.setUint8(5, 1); d.setUint8(6, uc); d.setUint16(7, r.maskW, true); d.setUint16(9, r.maskH, true); d.setUint32(11, Math.max(0, Math.round(r.ms || 0)) >>> 0, true); }, r.mask));
      })().catch(fail);
    }
    if (tag === 16) {
      // HI_OB_WORKER_SUBMIT: route MOD_ID.CATALOG (4) through createCatalogShim singleton.
      const body = raw.subarray(1).slice();
      let req;
      try { req = decodeWorkerSubmit(body); } catch { return; }
      if (req.modId === MOD_ID.CATALOG) {
        const jid = req.jobId >>> 0;
        catalogJobs.add(jid);
        return void getCatalogShim().then(async (shim) => {
          if (!shim || !catalogJobs.has(jid)) return;
          const res = await shim.call(req.op, req.payload, { flags: req.flags });
          if (!catalogJobs.delete(jid)) return;
          const u8 = res instanceof Uint8Array ? res : new Uint8Array(res || 0);
          if (u8.byteLength + 8 > MAX_V2_FRAME_BYTES) {
            sendBin(encodeWorkerMsg(jid, HI_WORKER_MSG.ERR, WORKER_STATUS.TOO_LARGE, te.encode("catalog reply exceeds 4 MiB"), true));
          } else {
            sendBin(encodeWorkerMsg(jid, HI_WORKER_MSG.DONE, WORKER_STATUS.OK, u8, true));
          }
        }).catch((err) => {
          if (!catalogJobs.delete(jid)) return;
          const st = (Number(err?.status) >>> 0) || WORKER_STATUS.ERR;
          if (st === WORKER_STATUS.QUOTA) quotaExceeded = true;
          const msg = te.encode(String(err?.message || err || "catalog error").slice(0, 240));
          sendBin(encodeWorkerMsg(jid, HI_WORKER_MSG.ERR, st & 0xffff, msg, true));
        });
      }
      const pool = getWorkerPool();
      if (!pool) return;
      let secFrame = null;
      if (req.modId === 3 && (req.op === 0x00030401 || req.op === 0x00030402) && req.payload && req.payload.byteLength >= 21) {
        const pdv = new DataView(req.payload.buffer, req.payload.byteOffset, req.payload.byteLength);
        if (pdv.getUint16(0, true) === 0x3557 && req.payload[2] === 1 && req.payload[3] === 0x31) {
          const sid = pdv.getUint32(17, true);
          if (sid !== 0 && secrets.has(sid)) {
            const rawSec = secrets.get(sid);
            secrets.delete(sid);
            if (rawSec.byteLength <= 4096) {
              secFrame = new Uint8Array(4 + rawSec.byteLength);
              new DataView(secFrame.buffer).setUint32(0, sid, true);
              secFrame.set(rawSec, 4);
            }
            rawSec.fill(0);
          }
        }
      }
      try {
        const ok = pool.submitRaw(body, (fid) => fileHost.getWorkerDescriptor(fid), secFrame);
        if (!ok && secFrame && secFrame.byteLength > 0) secFrame.fill(0);
      } catch (err) {
        if (secFrame && secFrame.byteLength > 0) { try { secFrame.fill(0); } catch {} }
        sendBin(encodeWorkerMsg(req.jobId, HI_WORKER_MSG.ERR, WORKER_STATUS.BAD_ARG, te.encode(String(err?.message || err).slice(0, 240)), true));
      }
      return;
    }
    if (tag === 17) {
      // HI_OB_WORKER_CANCEL
      let c;
      try { c = decodeWorkerCancel(raw.subarray(1)); } catch { return; }
      if (catalogJobs.delete(c.jobId >>> 0)) {
        sendBin(encodeWorkerMsg(c.jobId, HI_WORKER_MSG.ERR, WORKER_STATUS.CANCELLED, te.encode("cancelled"), true));
        return;
      }
      workerPool?.cancel(c.jobId, c.hard);
      return;
    }
    if (tag === 18) {
      // HI_OB_SCRATCH_OP: [count:u16]([req_id:u32][op:u8][len:u32][payload])*
      if (raw.byteLength < 3) return;
      const count = dv.getUint16(1, true);
      let p = 3;
      const items = [];
      for (let i = 0; i < count; i++) {
        if (p + 9 > raw.byteLength) return;
        const reqId = dv.getUint32(p, true);
        const op = dv.getUint8(p + 4);
        const len = dv.getUint32(p + 5, true);
        p += 9;
        if (p + len > raw.byteLength) return;
        items.push([reqId, op, raw.subarray(p, p + len).slice()]);
        p += len;
      }
      if (p !== raw.byteLength) return;
      for (const [reqId, op, payload] of items) void runScratchItem(reqId, op, payload);
      return;
    }
    if (tag === 19) {
      // HI_OB_FILE_READ
      let r;
      try { r = decodeFileRead(raw.subarray(1)); } catch { return; }
      return void fileHost.readSlice(r.fileId, r.offset, r.len)
        .then((u8) => sendBin(encodeFileChunk(r.reqId, FILE_STATUS.OK, u8, true)))
        .catch((err) => sendBin(encodeFileChunk(r.reqId, fileErrStatus(err), undefined, true)));
    }
    if (tag === 20) {
      // HI_OB_FILE_CLOSE
      if (raw.byteLength < 5) return;
      return void fileHost.close(dv.getUint32(1, true)).catch(noop);
    }
    if (tag === 21) {
      // HI_OB_STREAM_SAVE
      let s;
      try { s = decodeStreamSave(raw.subarray(1)); } catch { return; }
      if (s.op === 1) {
        const dids = downloadIdsByFile.get(s.fileId) || [];
        downloadIdsByFile.delete(s.fileId);
        return void Promise.all(dids.map((did) => Promise.resolve(fileHost.dismissDownload(did))))
          .then(() => sendBin(encodeStreamSaveRes(s.reqId, FILE_STATUS.OK, undefined, true)))
          .catch((err) => sendBin(encodeStreamSaveRes(s.reqId, fileErrStatus(err), undefined, true)));
      }
      if (s.op !== 0) return sendBin(encodeStreamSaveRes(s.reqId, FILE_STATUS.UNSUPPORTED, undefined, true));
      return void fileHost.commitStreamSave({
        fileId: s.fileId,
        name: s.name,
        mime: s.mime || "application/octet-stream",
        closeSah: () => workerPool?.closeFile?.(s.fileId),
      }).then((res) => {
        if (res?.downloadId !== undefined && res?.downloadId !== null) {
          const list = downloadIdsByFile.get(s.fileId) || [];
          list.push(res.downloadId);
          downloadIdsByFile.set(s.fileId, list);
        }
        sendBin(encodeStreamSaveRes(s.reqId, res?.status ?? FILE_STATUS.OK, res?.sha256, true));
      })
        .catch((err) => {
          const st = fileErrStatus(err);
          if (st === FILE_STATUS.QUOTA) quotaExceeded = true;
          sendBin(encodeStreamSaveRes(s.reqId, st, undefined, true));
        });
    }
    if (tag === 22) {
      // HI_OB_HANDOFF_OPEN: [kind:u8][len:u16][url_or_leaf]
      if (raw.byteLength < 4) return;
      const kind = raw[1], tlen = dv.getUint16(2, true);
      if (4 + tlen > raw.byteLength) return;
      const target = rd(4, tlen).trim();
      if (/[\x00-\x20\x7f]/.test(target)) return;
      let href = "";
      if (kind === 0) href = "bleed://open";
      else if (kind === 1) href = HANDOFF_HEX32_RE.test(target) ? `bleed://open#file=${target}` : (/^bleed:\/\/open#file=[0-9a-f]{32}$/.test(target) ? target : "");
      else if (kind === 2) href = HANDOFF_HEX32_RE.test(target) ? `bleed://open#catalog=${target}` : (/^bleed:\/\/open#catalog=[0-9a-f]{32}$/.test(target) ? target : "");
      else if (kind === 3 && /^bleed:\/\/open#room=[A-Za-z0-9._~-]+&key=[A-Za-z0-9_-]+(?:&relay=[^\s#]+)?$/.test(target)) href = target;
      else if (kind === 4 && DOWNLOAD_TARGETS.has(target)) { win.open(target, "_blank", "noopener,noreferrer"); return; }
      if (href) {
        const a = doc.createElement("a");
        a.href = href; a.rel = "noopener"; a.style.display = "none";
        doc.body?.appendChild(a); a.click(); a.remove();
      }
      return;
    }
    if (tag === 23) {
      // HI_OB_HOST_BUF_FREE
      if (raw.byteLength < 5) return;
      return freeHostBuf(dv.getUint32(1, true));
    }
    if (tag === 24) {
      // HI_OB_SECRET_PROMPT: [req_id:u32][kind:u8][label_len:u16][label]
      if (raw.byteLength < 8) return;
      const reqId = dv.getUint32(1, true), kind = raw[5], llen = dv.getUint16(6, true);
      if (8 + llen > raw.byteLength) return;
      if (kind !== 1 || typeof doc.getElementById !== "function") return replySecret(reqId, FILE_STATUS.UNSUPPORTED, 0);
      activeSecretReqId = reqId >>> 0;
      syncSecretField();
      queueMicrotask(syncSecretField);
      return;
    }
  }

  let ownClip = null;
  const extOps = {
    frame: (m) => scheduleFrame(!!m.force),
    theme: (m) => { const t = m.dark ? "dark" : "light"; doc.documentElement.dataset.theme = t; try { localStorage.setItem("bd-theme", t); } catch {} },
    "peer.set": (m) => {
      try {
        if (typeof m.name === "string" && m.name.trim()) localStorage.setItem("bd-peer-name", m.name.trim().slice(0, 80));
        if (Number.isInteger(m.color) && m.color >= 0 && m.color < 8) localStorage.setItem("bd-peer-color", String(m.color));
      } catch {}
    },
    "desktop_hint.dismiss": () => { doc.documentElement.dataset.desktopHint = "off"; try { localStorage.setItem("bd-desktop-hint", "1"); } catch {} },
    "link.share": async () => {
      // Share only public sample/view links or explicit #s=/#room= links; never local ?doc= or pairing/drop secrets.
      let url = "https://bleed.build/";
      try {
        const cur = new URL(location.href);
        const h = cur.hash || "";
        const keepHash = h.startsWith("#s=") || h.startsWith("#room=") ? h : "";
        const sp = new URLSearchParams();
        const sample = cur.searchParams.get("sample");
        const view = cur.searchParams.get("view");
        if (sample && /^[a-z0-9_-]{1,24}$/i.test(sample)) sp.set("sample", sample);
        else if (view && (view === "home" || view === "ds")) sp.set("view", view);
        const qs = sp.toString();
        if (keepHash || qs) url = `https://bleed.build/app${qs ? `?${qs}` : ""}${keepHash}`;
      } catch {}
      if (typeof navigator.share === "function") {
        try { await navigator.share({ title: "Bleed", text: "Open Bleed on desktop", url }); return; }
        catch (err) { if (err && err.name === "AbortError") return; }
      }
      if (navigator.clipboard?.writeText) {
        try {
          await navigator.clipboard.writeText(url);
          const btn = root.querySelector(".bd-desktop-hint-send");
          if (btn) { btn.textContent = "Copied"; setTimeout(() => { if (btn.isConnected) btn.textContent = "Send link"; }, 2200); }
          return;
        } catch {}
      }
      location.href = `mailto:?subject=${encodeURIComponent("Open Bleed on desktop")}&body=${encodeURIComponent(url)}`;
    },
    "hash.set": (m) => {
      // Only room creation supplies these fields. Never persist the key or infer ownership from a URL.
      try { if (m.ownerDoc && m.room) localStorage.setItem("bd-owner-room:" + m.ownerDoc, m.room); } catch {}
      try { history.replaceState(null, "", location.pathname + location.search + (m.hash || "")); } catch {}
    },
    "room.forget": (m) => { try { localStorage.removeItem("bd-owner-room:" + m.id); } catch {} },
    "url.start": (m) => {
      try {
        const u = new URL(location.href);
        for (const k of ["doc", "sample", "new", "view", "page", "state", "mode", "overlay"]) u.searchParams.delete(k);
        if (m.sample) u.searchParams.set("sample", m.sample);
        else u.searchParams.set("view", "home");
        if (m.sample === "photo") u.searchParams.set("mode", "photo");
        history.replaceState(null, "", "/app" + u.search);
      } catch {}
    },
    "url.set_doc": (m) => { try { if (!m.id) return; const u = new URL(location.href); u.pathname = "/app"; u.searchParams.delete("sample"); u.searchParams.delete("new"); u.searchParams.delete("view"); u.searchParams.set("doc", String(m.id)); const next = u.pathname + u.search + u.hash; if (next !== location.pathname + location.search + location.hash) history.replaceState(null, "", next); } catch {} },
    "url.open": (m) => {
      try {
        const raw = typeof m.url === "string" ? m.url.trim() : "";
        const cleaned = raw.replace(/[\x00-\x20\x7f]/g, "").toLowerCase();
        if (!cleaned || cleaned.includes("&#")) return;
        let safe = false;
        if (cleaned.startsWith("#") || cleaned.startsWith("?")) {
          safe = true;
        } else if (cleaned.startsWith("/")) {
          safe = !cleaned.startsWith("//") && !cleaned.startsWith("/\\");
        } else {
          const cut = cleaned.search(/[/?#]/);
          const head = cut === -1 ? cleaned : cleaned.slice(0, cut);
          if (!head.includes("&") && !head.includes("\\")) {
            const ci = head.indexOf(":");
            safe = ci === -1 || ["https", "http", "mailto", "tel"].includes(head.slice(0, ci));
          }
        }
        if (safe) win.open(raw, "_blank", "noopener,noreferrer");
      } catch {}
    },
    "bc.open": (m) => net.bcOpen(m.name), "bc.close": () => net.bcClose(),
    "ws.open": (m) => net.wsOpen(m.id, m.url), "ws.send_text": (m) => net.wsSendText(m.id, m.text),
    "ws.close": (m) => net.wsClose(m.id, m.code || 1000, m.reason || ""), "aes.drop": (m) => net.aesDrop(m.keyId),
    "rtc.offer": (m) => net.rtcCreateOffer(m.id, { stun: !!m.stun, room: !!m.room }).then((sdp) => sendExt({ op: "rtc.offer", id: m.id, sdp })).catch(noop),
    "rtc.accept_offer": (m) => net.rtcAcceptOffer(m.id, m.sdp, { stun: !!m.stun, room: !!m.room }).then((sdp) => sendExt({ op: "rtc.answer", id: m.id, sdp })).catch(noop),
    "rtc.accept_answer": (m) => net.rtcAcceptAnswer(m.id, m.sdp).catch(noop), "rtc.close": (m) => net.rtcClose(m.id),
    "sto.read": (m) => {
      const maxB = LEGACY_MAX_IN_BYTES - STO_READ_HEADROOM;
      // Status byte at offset 5: 0 = not found, 1 = found, 2 = too large, 3 = I/O error.
      const reply = (status, data = null) => sendBin(packTag(6, 5, (dv) => {
        dv.setUint32(1, m.reqId >>> 0, true);
        dv.setUint8(5, status & 0xff);
      }, data));
      (async () => {
        let out = null;
        if (m.path) {
          const mem = m.hash ? img.getBlob(m.hash) : null;
          if (mem && mem.size > 0) {
            if (mem.size > maxB) return reply(2);
            out = new Uint8Array(await mem.arrayBuffer());
          }
          if (!out?.byteLength) {
            const u8 = await storage.read(m.path, { maxBytes: maxB });
            if (u8?.byteLength) out = u8;
          }
        } else if (m.url) {
          const r = await fetch(m.url, { credentials: "omit" });
          if (r?.ok) {
            const ab = await r.arrayBuffer();
            if (ab.byteLength > maxB) return reply(2);
            out = new Uint8Array(ab);
          } else if (r && r.status !== 404) {
            return reply(3);
          }
        }
        if (out && out.byteLength > maxB) return reply(2);
        reply(out ? 1 : 0, out);
      })().catch((err) => {
        const st = (err?.code === "FILE_TOO_LARGE" || err?.code === "TOO_LARGE") ? 2 : 3;
        console.warn("Bleed storage read failed:", m.path || m.url || "", err?.message || err);
        reply(st);
      });
    },
    "blob.get": (m) => fetch(m.url, { headers: { Authorization: "Bearer " + m.cap } }).then(async (r) => {
      if (!r.ok) return sendExt({ op: "blob.status", action: "get", hash: m.hash, status: r.status, ok: false, uploading: r.headers.get("X-Uploading") === "1" });
      const hb = te.encode(m.hash), u8 = new Uint8Array(await r.arrayBuffer());
      sendBin(packTag(13, 2 + hb.length, (dv, out) => { dv.setUint16(1, hb.length, true); out.set(hb, 3); }, u8));
    }).catch(() => sendExt({ op: "blob.status", action: "get", hash: m.hash, status: 0, ok: false })),
    "blob.head": (m) => fetch(m.url, { method: "HEAD", headers: { Authorization: "Bearer " + m.cap } })
      .then((r) => sendExt({ op: "blob.status", action: "head", hash: m.hash, status: r.status, ok: r.ok, size: Number(r.headers.get("Content-Length") || 0), uploading: r.headers.get("X-Uploading") === "1" }))
      .catch(() => sendExt({ op: "blob.status", action: "head", hash: m.hash, status: 0, ok: false })),
    "blob.claim": (m) => fetch(m.url, { method: "POST", headers: { Authorization: "Bearer " + m.cap } })
      .then(async (r) => { const j = await r.json().catch(() => null); sendExt({ op: "blob.status", action: "claim", hash: m.hash, status: r.status, ok: r.ok, state: j?.status || "" }); })
      .catch(() => sendExt({ op: "blob.status", action: "claim", hash: m.hash, status: 0, ok: false })),
    "pair.claim": (m) => fetch(m.url, { method: "POST", headers: { Authorization: "Bearer " + m.cap, "Content-Type": "application/json" }, body: JSON.stringify(m.body || {}) })
      .then((r) => sendExt({ op: "pair.claimed", pairId: m.pairId, ok: r.ok, status: r.status }))
      .catch(() => sendExt({ op: "pair.claimed", pairId: m.pairId, ok: false, status: 0 })),
    "pair.sync": (m) => { try { pairBc?.postMessage(m.msg); } catch {} },
    "browser.revoke": (m) => fetch(m.url, { method: "POST", headers: { Authorization: "Bearer " + m.owner, "Content-Type": "application/json" }, body: JSON.stringify({ token_sha256: m.tokenSha || "" }), signal: AbortSignal.timeout?.(10000) })
      .then((r) => sendExt({ op: "browser.revoked", bid: m.bid, ok: r.ok, status: r.status }))
      .catch(() => sendExt({ op: "browser.revoked", bid: m.bid, ok: false, status: 0 })),
    "feedback.send": (m) => fetch(m.url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(m.body || {}), signal: AbortSignal.timeout?.(10000) })
      .then((r) => sendExt({ op: "feedback.sent", ok: r.ok, status: r.status }))
      .catch(() => sendExt({ op: "feedback.sent", ok: false, status: 0 })),
    "font.pick_match_img": () => storage.pickFiles("image/*", false).then(async (fs) => {
      if (!fs?.[0]) return;
      const bmp = await createImageBitmap(fs[0]), s = Math.min(1, 256 / Math.max(1, bmp.width, bmp.height));
      const w = Math.max(1, Math.round(bmp.width * s)), h = Math.max(1, Math.round(bmp.height * s));
      const cx = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true });
      cx.drawImage(bmp, 0, 0, w, h); bmp.close();
      sendBin(packTag(14, 8, (dv) => { dv.setUint32(1, w, true); dv.setUint32(5, h, true); }, new Uint8Array(cx.getImageData(0, 0, w, h).data.buffer)));
    }).catch(noop),
    "sto.allowlist": (m) => { if (m?.table && typeof m.table === "object") storage.setAllowlist(m.table); },
    "sto.write_after": (m) => {
      const path = String(m?.path || "");
      if (!path) return;
      const after = Array.isArray(m?.after) ? m.after.filter(Boolean) : [];
      const data = te.encode(String(m?.text ?? ""));
      const ackTag = m?.ack ? String(m?.tag ?? "") : null;
      enqueueStoWrite(path, data, after, ackTag);
    },
    "sto.remove": (m) => {
      const path = String(m?.path || "");
      if (!path) return;
      const after = Array.isArray(m?.after) ? m.after.filter(Boolean) : [];
      if (!after.length) return void storage.remove(path).catch(noop);
      const seq = stoWriteSeq.get(path) || 0;
      void waitStoWrites(after).then((ok) => {
        if (ok && (stoWriteSeq.get(path) || 0) === seq) return storage.remove(path);
      }).catch(noop);
    },
    "dir.pick": (m) => { const reqId = (m.reqId || 0) >>> 0; storage.pickDir(m.id, reqId).then((r) => sendExt(r ? { op: "dir.picked", id: m.id, reqId, ...r } : { op: "dir.pick_cancel", reqId })).catch(() => sendExt({ op: "dir.pick_cancel", reqId })); },
    "dir.commit": (m) => { const reqId = (m.reqId || 0) >>> 0, replace = Boolean(m.replace); storage.commitDir(reqId, m.id, replace).then((r) => sendExt(r ? { op: "dir.committed", id: m.id, name: r.name, reqId, replace, stale: r.stale || [] } : { op: "dir.pick_cancel", reqId })).catch(() => sendExt({ op: "dir.pick_cancel", reqId })); },
    "dir.discard": (m) => storage.discardDir((m.reqId || 0) >>> 0),
    "dir.unlink": (m) => storage.unlinkDir(m.id).then(() => sendExt({ op: "dir.unlinked", id: m.id })).catch(noop),
    "dir.detach_all": () => storage.detachAllDirs(),
    "dir.read": (m) => {
      const reqId = (m.reqId || 0) >>> 0;
      storage.dirReadAll(m.id, { maxFileBytes: DIR_READ_MAX_FILE_BYTES, skipDirs: DIR_READ_SKIP_DIRS }).then((fs) => {
        const pb = te.encode(m.id), parts = fs.map((f) => [te.encode(f.path), f.bytes]);
        const total = 10 + pb.length + parts.reduce((s, [p, b]) => s + 6 + p.length + b.length, 0);
        if (1 + total > LEGACY_MAX_IN_BYTES) {
          throw new RangeError(`dir.read frame (${1 + total} bytes) exceeds ${LEGACY_MAX_IN_BYTES}-byte cap`);
        }
        sendBin(packTag(11, total, (dv, out) => {
          let o = 1; dv.setUint32(o, reqId, true); o += 4;
          dv.setUint16(o, pb.length, true); out.set(pb, o + 2); o += 2 + pb.length; dv.setUint32(o, parts.length, true); o += 4;
          for (const [p, b] of parts) { dv.setUint16(o, p.length, true); out.set(p, o + 2); o += 2 + p.length; dv.setUint32(o, b.length, true); out.set(b, o + 4); o += 4 + b.length; }
        }));
      }).catch(() => sendExt({ op: "dir.read_err", reqId }));
    },
    "pick.files": (m) => {
      const reqId = (m.reqId || 0) >>> 0;
      return storage.pickFiles(m.accept, m.multiple).then((fs) => {
        if ((!fs || fs.length === 0) && reqId) { sendExt({ op: "pick.cancel", reqId }); return; }
        return sendFiles(fs);
      }).catch((err) => {
        if (reqId) sendExt({ op: "pick.cancel", reqId });
        reportFileError(err, "Could not open selected file");
      });
    }, "download.text": (m) => storage.download(m.name, m.text, m.mime),
    "clip.rich": (m) => {
      const own = (m.html || "").includes("data-bd-clip=") ? (ownClip = { text: m.text || "", fresh: true, failed: false }) : null;
      if (!own && ownClip) ownClip.fresh = ownClip.failed = false;
      const items = {}, cp = navigator.clipboard, fail = () => { if (own) own.failed = true; queueMicrotask(() => sendExt({ op: "clip.err" })); };
      const fb = () => {
        if (typeof cp?.writeText !== "function") return fail();
        try { Promise.resolve(cp.writeText(m.text || m.svg || "")).catch(fail); } catch { fail(); }
      };
      for (const [k, v] of [["text/plain", m.text], ["text/html", m.html], ["image/svg+xml", m.svg]]) if (v) items[k] = new Blob([v], { type: k });
      if (cp?.write && typeof ClipboardItem === "function" && Object.keys(items).length) {
        try { Promise.resolve(cp.write([new ClipboardItem(items)])).catch(fb); } catch { fb(); }
      } else fb();
    },
    "clip.read": (m) => {
      const cp = navigator.clipboard, own = m.own ? ownClip : null;
      const done = (text = "", html = "", denied = false) => sendExt({ op: "paste", menu: true, text, html, denied });
      // Nothing else can have been copied while this window kept focus, so skip the permission prompt.
      if (own && (own.fresh || own.failed)) return done();
      if (typeof cp?.read !== "function") return done("", "", true);
      const norm = (s) => s.replace(/\r\n?/g, "\n").trim();
      (async () => {
        let items;
        try { items = await cp.read(); } catch { return done("", "", true); }
        const get = async (t) => { const it = items.find((i) => i.types.includes(t)); return it ? it.getType(t) : null; };
        const str = async (t) => { const b = await get(t); return b ? b.text() : ""; };
        const text = await str("text/plain"), html = await str("text/html");
        // Some browsers strip the layer data from the markup they hand back.
        if (own && own.text && norm(text) === norm(own.text)) { own.fresh = true; return done(); }
        if (!html.includes("data-bd-clip=")) {
          const files = [];
          for (const it of items) {
            const t = it.types.find((x) => x.startsWith("image/") && x !== "image/svg+xml");
            if (t) files.push(new File([await it.getType(t)], `image.${t.slice(6).replace(/[^a-z0-9]/g, "")}`, { type: t }));
          }
          if (files.length) { return sendFiles(files).catch((err) => reportFileError(err, "Could not read pasted file")); }
        }
        done(text || (html ? "" : await str("image/svg+xml")), html);
      })().catch(() => done("", "", true));
    },
    "img.ensure": (m) => void img.ensure(m.hash, m.url || ""), "img.decode": (m) => img.decode(m), "img.cancel": (m) => img.cancel(m.reqIds), "img.clear": () => img.clear(),
    "img.rgba": (m) => img.readRgba(m.reqId, m.hash, m.url || "", m.maxDim || 8192, Boolean(m.toSrgb)),
    "lib.call": (m) => {
      const reqId = (m?.reqId || 0) >>> 0;
      const fn = String(m?.fn || "");
      if (libHost) { void libHost.handleCall(m); return; }
      if (!libHostP && fn !== "open") {
        sendExt({ op: "lib.res", reqId, ok: false, code: "failed", msg: "Library is not open" });
        return;
      }
      void getLibHost().then((lh) => lh?.handleCall(m)).catch((err) => {
        if (!destroyed && !app?.retired) {
          sendExt({ op: "lib.res", reqId, ok: false, code: "failed", msg: String(err?.message || err || "Library failed to load").slice(0, 240) });
        }
      });
    },
    "font.face": (m) => void trackFontOp(text.loadFontFace(m.family, m.url, m.weight, m.style, m.range || "").then((ok) => { if (m.reqKey) sendExt({ op: "font.loaded", family: m.family, weight: String(m.weight || "400"), style: String(m.style || "normal"), reqKey: String(m.reqKey), ok: !!ok }); })),
    "font.warm": (m) => { const key = String(m.key || ""), info = text.ensureFeatureFont(m.family, m.ot || "", "", true, m.va || ""), done = () => { if (key) sendExt({ op: "font.alias", key, loading: false }); }; if (info?.status === "loading" && info.promise) trackFontOp(info.promise).finally(done); else done(); },
    "font.fetch_css": (m) => void trackFontOp(text.fetchText(m.url).then((css) => sendExt({ op: "font.css", reqId: m.reqId, url: m.url, css }))),
    "font.local": () => text.queryLocalFonts().then((fs) => sendExt({ op: "font.local_list", families: [...new Set(fs.map((f) => f.family).filter(Boolean))] })),
    "fonts.ensure": () => void ensureFonts(),
    "font.load_bytes": (m) => {
      const reqId = (m?.reqId || 0) >>> 0;
      const url = String(m?.url || "");
      const fail = (err) => { if (!destroyed && !app?.retired) sendExt({ op: "font.bytes_ready", reqId, ok: false, fileId: 0, size: 0, error: String(err || "fetch_failed").slice(0, 120) }); };
      if (!reqId || !isAllowedFontBytesUrl(url)) return fail("not_allowed");
      const isBundled = url.startsWith("/fonts/");
      void (async () => {
        try {
          const res = await fetch(url, { credentials: isBundled ? "same-origin" : "omit" });
          if (!res.ok) return fail(`http_${res.status}`);
          const u8 = new Uint8Array(await res.arrayBuffer());
          if (u8.byteLength < 12 || u8.byteLength > 33_554_432) return fail("size_invalid");
          if (destroyed || app?.retired) return;
          const leaf = (url.split("/").pop() || "font.woff2").split("?")[0] || "font.woff2";
          const blob = typeof File === "function" ? new File([u8], leaf, { type: "font/sfnt" }) : new Blob([u8], { type: "font/sfnt" });
          const reg = fileHost.register(blob, { kind: "file", name: leaf, mime: "font/sfnt" });
          const fid = typeof reg === "number" ? reg : (reg?.fileId ?? 0);
          if (!fid) return fail("register_failed");
          sendExt({ op: "font.bytes_ready", reqId, ok: true, fileId: fid >>> 0, size: u8.byteLength, bundled: isBundled });
        } catch (err) {
          fail(err?.message || "fetch_failed");
        }
      })();
    },
    "secret.capture": (m) => captureSecretField((m?.reqId || 0) >>> 0),
    "secret.cancel": (m) => {
      const rid = (m?.reqId || 0) >>> 0;
      if (!rid || activeSecretReqId === rid) activeSecretReqId = 0;
      if (m?.secretId) wipeSecretId(m.secretId);
      const inp = doc.getElementById?.("bd-pdf-secret");
      if (inp && (!rid || !inp.dataset?.req || (Number(inp.dataset.req) >>> 0) === rid)) inp.value = "";
      if (boundSecretEl) { try { boundSecretEl.value = ""; } catch {} }
      boundSecretHasInput = false;
    },
    "ml.status": (m) => void readMlStatus().then((s) => sendExt({ op: "ml.status", reqId: (m.reqId || 0) >>> 0, ...s })).catch(() => sendExt({ op: "ml.status", reqId: (m.reqId || 0) >>> 0, supported: false, cachedFast: false, cachedHd: false, loadedFast: false, loadedHd: false })),
    "ml.preload": (m) => { const model = ML_MODELS.includes(m.model) && m.model !== "auto" ? m.model : "fast", reqId = (m.reqId || 0) >>> 0; void getMl().then(async (ml) => { const ok = ml ? !!(await ml.preload(model).catch(() => false)) : false; const s = await readMlStatus(); sendExt({ op: "ml.preload", reqId, model, ok, ...s }); }).catch(() => sendExt({ op: "ml.preload", reqId, model, ok: false })); },
    "text_edit.open": text.openTextEdit,
    "text_edit.sync": text.syncTextEdit,
    "text_edit.caret": text.moveTextCaret,
    "text_edit.wake": text.wakeTextEdit,
    "text_edit.close": (m) => { if (text.closeTextEdit(m)) focusCanvasPtr(); },
    "stage.sync": () => { needStageSync = true; if (!inWasm) afterApply(); },
    "display.hdr": (m) => applyCanvasHdrCss(!!m.on),
    "icc.load": (m) => {
      const uid = (m?.id || 0) >>> 0;
      const url = String(m?.url || "");
      const spec = Object.hasOwn(BUNDLED_ICC_ALLOWLIST, url) ? BUNDLED_ICC_ALLOWLIST[url] : null;
      if (!uid || !spec || (m?.sha256 && String(m.sha256).toLowerCase() !== spec.sha256)) {
        sendExt({ op: "icc.err", id: uid, error: "not_allowed" });
        return;
      }
      if (iccInflight.has(uid)) return;
      iccInflight.add(uid);
      void (async () => {
        try {
          const res = await fetch(url, { credentials: "same-origin" });
          if (!res.ok) throw new Error(`http_${res.status}`);
          const buf = await res.arrayBuffer();
          const u8 = new Uint8Array(buf);
          if (u8.byteLength !== spec.bytes || u8.byteLength > 16 * 1024 * 1024) throw new Error("size_mismatch");
          let hex = spec.sha256;
          if (crypto?.subtle?.digest) {
            const dig = new Uint8Array(await crypto.subtle.digest("SHA-256", u8));
            hex = Array.from(dig, (b) => b.toString(16).padStart(2, "0")).join("");
            if (hex !== spec.sha256) throw new Error("sha256_mismatch");
          }
          if (destroyed || app?.retired) return;
          const sb = te.encode(hex);
          sendBin(packTag(25, 68, (dv, out) => {
            dv.setUint32(1, uid, true);
            out.set(sb, 5);
          }, u8));
          sendExt({ op: "icc.loaded", id: uid, sha256: hex, bytes_len: u8.byteLength, bundled: true });
        } catch (err) {
          if (!destroyed && !app?.retired) {
            sendExt({ op: "icc.err", id: uid, error: String(err?.message || "fetch_failed").slice(0, 120) });
          }
        } finally {
          iccInflight.delete(uid);
        }
      })();
    },
    "file.create_temp": (m) => {
      const reqId = (m.reqId || 0) >>> 0;
      const name = String(m.name || "export.bin");
      const mime = String(m.mime || "application/octet-stream");
      if (typeof m.dataBase64 === "string" && m.dataBase64.length > 0) {
        try {
          const maxInlineBytes = 16 * 1024 * 1024;
          if (m.dataBase64.length > 22_369_624) throw new RangeError("inline file exceeds 16 MiB limit");
          const bin = atob(m.dataBase64);
          if (bin.length > maxInlineBytes) throw new RangeError("inline file exceeds 16 MiB limit");
          const u8 = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
          const blob = typeof File === "function" ? new File([u8], name, { type: mime }) : new Blob([u8], { type: mime });
          const reg = fileHost.register(blob, { kind: "file", name, mime });
          const fid = typeof reg === "number" ? reg : (reg?.fileId ?? 0);
          sendExt({ op: "file.temp_ready", reqId, ok: fid > 0, fileId: fid >>> 0 });
        } catch (err) {
          sendExt({ op: "file.temp_ready", reqId, ok: false, fileId: 0, msg: String(err?.message || err || "temp file failed").slice(0, 180) });
        }
        return;
      }
      void fileHost.createTempSaveFile({
        name,
        mime,
        expectedBytes: Math.max(0, Number(m.expectedBytes || 0)),
      }).then((res) => {
        const fid = typeof res === "number" ? res : (res?.fileId ?? 0);
        sendExt({ op: "file.temp_ready", reqId, ok: fid > 0, fileId: fid >>> 0 });
      }).catch((err) => {
        if (err?.name === "QuotaExceededError") quotaExceeded = true;
        sendExt({ op: "file.temp_ready", reqId, ok: false, fileId: 0, msg: String(err?.message || err || "temp file failed").slice(0, 180) });
      });
    },
    "drag.start": (m) => startDrag(m.cursor, m.x, m.y), "drag.stop": () => dragCleanup?.(),
    "eyedrop.open": () => typeof win.EyeDropper === "function" ? new win.EyeDropper().open().then((r) => sendExt({ op: "eyedrop.color", hex: r.sRGBHex })).catch(noop) : sendExt({ op: "eyedrop.fallback" }),
    "shader.validate": (m) => { const reqId = (m.reqId || 0) >>> 0; void Promise.resolve().then(() => (rhi?.validateShader ? rhi.validateShader(m.code) : { ok: true, skipped: true, msg: "" })).then((r) => sendExt({ op: "shader.validate", reqId, ok: !!r?.ok, msg: String(r?.msg || "") })).catch(() => sendExt({ op: "shader.validate", reqId, ok: true, msg: "" })); },
    "export.expect": (m) => exportMeta.set(m.reqId, m),
    "qa.reply": (m) => { const r = pendingQa.get(m.reqId); if (r) { clearTimeout(r.t); pendingQa.delete(m.reqId); r.ok(m); } },
    "rpc.reply": (m) => { const ok = pendingRpc.get(m.reqId); if (ok) { pendingRpc.delete(m.reqId); ok(m.body); } },
    timer: (m) => { if (m.on && !tickId) tickId = win.setInterval(() => sendExt({ op: "tick" }), 1000); else if (!m.on && tickId) { win.clearInterval(tickId); tickId = 0; } },
    ready: () => { isReady = true; doc.documentElement.dataset.ready = "true"; resolveReady(true); },
  };
  const onExtCmd = (kind, _reqId, payload) => {
    if (kind === CMD_EXT_BIN) onExtBin(payload);
    else if (kind === CMD_EXT) { const m = JSON.parse(td.decode(payload)); extOps[m.op]?.(m); }
  };

  const env = {
    bd_rhi_submit: (cp, cl, up, ul) => rhi?.submit(u8At(cp, cl), u8At(up, ul)),
    bd_rhi_upload_buf: (slot, dp, dl) => rhi?.uploadBuf(slot >>> 0, u8At(dp, dl)),
    bd_rhi_upload_tex: (id, fmt, x, y, w, h, dp, dl) => rhi?.uploadTex(id >>> 0, fmt >>> 0, x >>> 0, y >>> 0, w >>> 0, h >>> 0, u8At(dp, dl)),
    bd_c2d_present: (tid, bp, bl) => { const c = tid === 0 ? overlayEl : tid === 1 ? rxEl : ryEl; if (c && Number(bl) >= 16) applyCanvas2d(c, u8At(bp, bl)); },
    bd_measure_run: (fp, fl, tp, tl, ls, op, ol) => {
      if (Number(ol) < 12) return 0;
      const m = text.measureRun(strAt(fp, fl), strAt(tp, tl), ls), dv = new DataView(memoryRef.memory.buffer, op >>> 0, 12);
      dv.setFloat32(0, m.width, true); dv.setFloat32(4, m.ascent, true); dv.setFloat32(8, m.descent, true);
      return 12;
    },
    bd_now_ms: () => Date.now(),
    bd_rand_u64: () => { crypto.getRandomValues(randBuf); return randDv.getBigUint64(0, true); },
  };

  const rhiOpts = {
    bitmaps: img.bitmaps,
    onShaderError: (pipeId, msg) => { if (pipeId < 256) console.error(`Bleed shader ${pipeId}:`, msg); sendExt({ op: "shader.err", pipeId, msg: String(msg || "") }); },
    onPipelineReady: (pipeId) => sendExt({ op: "pipe.ready", pipeId }),
    onReadPixel: (reqId, r, g, b, a) => sendExt({ op: "pixel.read", reqId, r, g, b, a }),
    onCapsChange: (caps) => sendHostCaps(caps),
    onReadback: (res) => {
      if (!res || destroyed || app?.retired) return;
      const bytes = res.bytes instanceof Uint8Array ? res.bytes : new Uint8Array(0);
      const toWorker = !!(res.flags & 2) && (res.jobId >>> 0) !== 0;
      if (toWorker && res.status === 0) {
        const fed = workerPool?.feed(res.jobId >>> 0, 2, bytes);
        const st = fed ? 0 : 1;
        sendBin(packTag(22, 15, (dv) => {
          dv.setUint32(1, res.reqId >>> 0, true); dv.setUint8(5, res.kind & 0xff); dv.setUint8(6, res.fmt & 0xff);
          dv.setUint8(7, st); dv.setUint32(8, st === 0 ? (res.w >>> 0) : 0, true); dv.setUint32(12, st === 0 ? (res.h >>> 0) : 0, true);
        }));
        return;
      }
      const tooBig = bytes.byteLength + 16 > MAX_V2_FRAME_BYTES;
      const st = tooBig ? 1 : (res.status & 0xff);
      sendBin(packTag(22, 15, (dv) => {
        dv.setUint32(1, res.reqId >>> 0, true); dv.setUint8(5, res.kind & 0xff); dv.setUint8(6, res.fmt & 0xff);
        dv.setUint8(7, st); dv.setUint32(8, st === 0 ? (res.w >>> 0) : 0, true); dv.setUint32(12, st === 0 ? (res.h >>> 0) : 0, true);
      }, st === 0 ? bytes : undefined));
    },
    onLost: () => { gpuLost = true; sendExt({ op: "gpu.lost" }); void sendTelemetry(); },
    onRestored: () => { gpuLost = false; sendExt({ op: "gpu.restored" }); sendHostCaps(); },
    onError: (err) => console.error("Bleed GPU:", err?.message || err),
    onExportError: (reqId) => { exportMeta.delete(reqId); sendExt({ op: "export.done", reqId, ok: false }); },
    async onExport(reqId, blob, w, h, mime) {
      const meta = exportMeta.get(reqId) || { mode: "wasm" };
      exportMeta.delete(reqId);
      if (meta.mode === "download") { storage.download(meta.name || "export.png", blob, mime); return sendExt({ op: "export.done", reqId }); }
      if (meta.mode === "clip") { let ok = false; if (ownClip) ownClip.fresh = ownClip.failed = false; try { if (navigator.clipboard?.write && typeof ClipboardItem === "function") { await navigator.clipboard.write([new ClipboardItem({ [mime]: blob })]); ok = true; } } catch {} return sendExt({ op: "export.done", reqId, ok }); }
      if (meta.mode === "rgba") {
        try {
          const bmp = await createImageBitmap(blob, { premultiplyAlpha: "premultiply" });
          const rw = bmp.width, rh = bmp.height;
          const ctx = new OffscreenCanvas(rw, rh).getContext("2d", { willReadFrequently: true });
          ctx.drawImage(bmp, 0, 0); bmp.close();
          return sendRgba(reqId, rw, rh, new Uint8Array(ctx.getImageData(0, 0, rw, rh).data.buffer));
        } catch {
          return sendExt({ op: "export.done", reqId, ok: false });
        }
      }
      try {
        const mb = te.encode(mime || "image/png"), bytes = new Uint8Array(await blob.arrayBuffer());
        sendBin(packTag(10, 14 + mb.length, (dv, out) => {
          dv.setUint32(1, reqId >>> 0, true); dv.setUint32(5, w >>> 0, true); dv.setUint32(9, h >>> 0, true); dv.setUint16(13, mb.length, true); out.set(mb, 15);
        }, bytes));
      } catch {
        sendExt({ op: "export.done", reqId, ok: false });
      }
    },
  };

  const origin = location.origin || "";
  const roomBinding = () => {
    if (!location.hash.startsWith("#room=")) return {};
    const ids = new URLSearchParams(location.search).getAll("doc");
    if (ids.length !== 1 || !ids[0]) return {};
    try { return { ownerDoc: ids[0], ownerRoom: localStorage.getItem("bd-owner-room:" + ids[0]) || "" }; }
    catch { return {}; }
  };
  const peerPrefs = () => {
    const out = {};
    try {
      const n = (localStorage.getItem("bd-peer-name") || "").trim();
      if (n) out.peerName = n.slice(0, 80);
      let c = localStorage.getItem("bd-peer-color");
      if (c === null || !/^[0-7]$/.test(c)) {
        c = String(crypto.getRandomValues(new Uint8Array(1))[0] & 7);
        localStorage.setItem("bd-peer-color", c);
      }
      out.peerColor = Number(c);
    } catch {}
    return out;
  };
  const init = {
    search: location.search || "", hash: location.hash || "", ...roomBinding(), ...peerPrefs(), peerHex: await peerP, origin,
    wsOrigin: origin.replace(/^http/, "ws"), winW: win.innerWidth, winH: win.innerHeight,
    dpr: win.devicePixelRatio || 1, theme: doc.documentElement.dataset.theme || "dark",
    reducedMotion: !!win.matchMedia?.("(prefers-reduced-motion: reduce)").matches,
    supportsFsaa: storage.supportsFsaa(), supportsEyeDropper: typeof win.EyeDropper === "function",
    supportsLocalFonts: typeof win.queryLocalFonts === "function",
  };
  on(root, "pointerdown", (e) => { lastDownX = e.clientX; lastDownY = e.clientY; if (e.target?.closest?.('[aria-label^="Font"]')) void ensureFonts(); }, true);
  try {
    app = await mountWasm(modP ? await modP : wasmUrl, root, {
      state: JSON.stringify(init), initialOutCap: 131072, imports: { env }, memoryRef, onExtCmd,
      maxInBytes: LEGACY_MAX_IN_BYTES, maxOutBytes: LEGACY_MAX_OUT_BYTES,
      onError: (err) => {
        if (err?.code === "OOM") { memGrowFailed = true; void sendTelemetry(); }
        if (err?.code === "WASM_RETIRED" || app?.retired) onWasmRetired();
        console.error("Bleed WASM:", err?.message || err);
      },
      onTrap: onWasmRetired,
      onAfterApply: afterApply,
      onClipboardError: () => sendExt({ op: "clip.err" }),
    });
  } catch (err) {
    destroyPre(); cleanups.forEach((fn) => fn()); text.destroy();
    console.error("Bleed WASM boot failed:", err);
    if (loader && err?.net) loader.fail();
    else showFatal(root, "Bleed could not start", err?.message || err);
    return null;
  }
  if (loader) loader.finish(); else doc.getElementById("bd-load")?.remove();
  refreshRefs();

  const want = wantGl2 ? "webgl2" : (root.querySelector(".bd-app")?.dataset.backend || "webgpu");
  if (want !== "webgl2" && navigator.gpu) {
    const gm = (await gpuModP) || await import("./bd-rhi-webgpu.js").then((m) => ({ m, pre: null })).catch(() => null);
    if (gm) rhi = await gm.m.createWebGpuRhi(canvasEl, { ...rhiOpts, hostBuffers: hostBufs, preloaded: gm.pre }).catch(() => null);
    if (!rhi) destroyPre();
  } else destroyPre();
  if (!rhi) {
    const { createWebGl2Rhi } = await import("./bd-rhi-webgl2.js").catch(() => ({}));
    if (createWebGl2Rhi) {
      rhi = await createWebGl2Rhi(canvasEl, rhiOpts).catch(() => null);
      if (!rhi && want !== "webgl2" && canvasEl) {
        const c2 = canvasEl.cloneNode(false); canvasEl.replaceWith(c2); canvasEl = c2;
        rhi = await createWebGl2Rhi(canvasEl, rhiOpts).catch(() => null);
      }
    }
  }
  if (!rhi) { cleanups.forEach((fn) => fn()); text.destroy(); showFatal(root, "Graphics unavailable", "Bleed requires WebGPU or WebGL2 to render the canvas."); app.close(); return null; }

  const sendPtr = (kind, e) => {
    if (!wasmAlive() || inWasm) return;
    const list = kind === 2 && e.buttons !== 0 && (wantCoalesce || e.pointerType === "pen") && e.getCoalescedEvents?.(), evs = list?.length ? list : [e];
    let flags = 0, cur = 0xff;
    withWasm(() => {
      for (const ev of evs) {
        const pr = ev.pointerType === "pen"
          ? (kind === 3 || !Number.isFinite(ev.pressure) ? 0 : Math.max(0, Math.min(1, ev.pressure)))
          : (ev.buttons ? 0.5 : 0);
        const r = app.ex.bd_pointer(app.handle, kind, ev.clientX, ev.clientY, pr, ev.button >>> 0, ev.buttons >>> 0, packPtrMods(ev), ev.pointerId >>> 0, packPtrPtype(ev)) >>> 0;
        flags |= r & 0xffff; cur = (r >>> 16) & 0xff;
      }
    });
    handleRet(flags | (cur << 16), e, true); flushIn();
  };
  function focusCanvasPtr() {
    if (!canvasEl || canvasEl.inert) return;
    canvasEl.dataset.ptrFocus = "1";
    canvasEl.focus({ preventScroll: true, focusVisible: false });
  }
  function keepTextFocus(e) {
    if (e.button !== 0 || !text.isTextEditOpen() || canvasEl.inert) return;
    e.preventDefault();
    text.focusTextEdit();
  }
  function canvasDown(e) {
    const editing = text.isTextEditOpen();
    if (!editing) focusCanvasPtr();
    // bd_pointer flushes open/close commands before returning, still in the gesture.
    sendPtr(1, e);
    if (text.isTextEditOpen()) keepTextFocus(e);
    else if (editing && doc.activeElement !== canvasEl) focusCanvasPtr();
  }
  on(canvasEl, "blur", () => { delete canvasEl.dataset.ptrFocus; });
  on(canvasEl, "mousedown", keepTextFocus);
  const rightDock = '.bd-dock[data-side="right"]';
  on(root, "mousedown", (e) => {
    // This trigger shows only while its field has focus, which Safari drops on press.
    if (e.target?.closest?.(".bd-cell-var")) { e.preventDefault(); return; }
    if (!text.isTextEditOpen() || e.button !== 0 || isEditable(e.target)) return;
    const button = e.target?.closest?.("button");
    if (button?.closest(`${rightDock}, .bd-popover, .bd-hud`) &&
        !e.target.closest('input, textarea, select, [contenteditable], [aria-modal="true"], .bd-dialog, dialog')) e.preventDefault();
  }, true);
  const openOverlaySel = ':is([aria-modal="true"], .bd-popover, .bd-talk, .bd-menu):not([data-state="closed"], [data-state="closed"] *)';
  const refocusTextAfterOverlay = () => win.setTimeout(() => {
    if (destroyed || !text.isTextEditOpen() || canvasEl?.inert) return;
    if (!root.querySelector(openOverlaySel)) text.focusTextEdit();
  }, 0);
  function returnFromInspector(e) {
    if (!text.isTextEditOpen() || e.isComposing || e.keyCode === 229 || (e.key !== "Enter" && e.key !== "Escape")) return;
    const field = e.target;
    if (!/^(INPUT|SELECT)$/.test(field?.tagName) || !field.closest(`${rightDock}, .bd-popover`) || field.closest('[aria-modal="true"], .bd-dialog, dialog')) return;
    // Prevent Enter's default action and defer refocus past the current key task so a
    // newline cannot leak into the hidden textarea and closing popovers settle first.
    if (e.key === "Enter" && field.tagName === "INPUT" && !field.closest("form")) e.preventDefault();
    refocusTextAfterOverlay();
  }
  // Return focus to the canvas (or active text edit) after a mouse pick from a native <select>
  // so tool shortcuts work, while leaving keyboard-driven selects and modal dialogs alone.
  let ptrSelect = null;
  on(root, "pointerdown", (e) => {
    const sel = e.target?.closest?.("select");
    ptrSelect = sel && !sel.multiple && !(sel.size > 1) ? sel : null;
  }, true);
  on(root, "keydown", (e) => {
    if (ptrSelect && e.target === ptrSelect && e.key !== "Enter") ptrSelect = null;
  }, true);
  on(root, "focusout", (e) => {
    if (ptrSelect && e.target === ptrSelect) ptrSelect = null;
  }, true);
  on(root, "change", (e) => {
    const sel = e.target;
    if (sel?.tagName !== "SELECT" || sel !== ptrSelect) return;
    ptrSelect = null;
    if (sel.closest('[aria-modal="true"], .bd-dialog, dialog')) return;
    win.setTimeout(() => {
      if (destroyed || doc.activeElement !== sel || !canvasEl?.isConnected || canvasEl.inert) return;
      if (text.isTextEditOpen()) text.focusTextEdit();
      else focusCanvasPtr();
    }, 0);
  }, true);
  on(root, "keydown", returnFromInspector);
  // The DOM host stops Escape on the root in capture after reverting a field.
  on(root, "keydown", (e) => { if (e.cancelBubble) returnFromInspector(e); }, true);
  // Also return focus to the active text edit when Escape dismisses a popover/menu from body (e.g. after reverting a dirty field).
  on(doc, "keydown", (e) => {
    if (e.target?.id === "bd-comment-input" && (e.key === "Enter" || e.key === "Escape")) {
      if (e.isComposing || e.keyCode === 229) { e.stopPropagation(); return; }
      // Posting or closing hands focus back to the canvas without its keyboard focus ring.
      canvasEl.dataset.ptrFocus = "1";
      win.setTimeout(() => { if (doc.activeElement !== canvasEl) delete canvasEl?.dataset.ptrFocus; }, 0);
    }
    if (e.key === "Escape" && !e.isComposing && e.keyCode !== 229 && text.isTextEditOpen() && root.querySelector(openOverlaySel)) {
      refocusTextAfterOverlay();
    }
  }, true);
  // iOS Safari still zooms the page for a pinch inside a scrolling panel, and a zoomed page can't
  // be pinched back out over the canvas. Mac trackpads send these events too and are left alone.
  const stopPageZoom = (e) => { if (win.navigator.maxTouchPoints > 0) e.preventDefault(); };
  for (const t of ["gesturestart", "gesturechange"]) on(doc, t, stopPageZoom, { passive: false });
  // Two-finger touch pan & pinch-zoom (routes through bd_wheel; cancels any 1-finger drag cleanly).
  const touches = new Map();
  let pinching = false, prevPinch = null, primaryTouch = null;
  const pinchState = () => {
    const [a, b] = touches.values();
    return { mx: (a.x + b.x) * 0.5, my: (a.y + b.y) * 0.5, dist: Math.hypot(b.x - a.x, b.y - a.y) };
  };
  const sendWheel = (x, y, dx, dy, mods, e) => {
    if (wasmAlive() && !inWasm) handleRet(withWasm(() => app.ex.bd_wheel(app.handle, x, y, dx, dy, 0, mods) >>> 0), e);
  };
  on(canvasEl, "pointerdown", (e) => {
    if (e.button !== 2) { try { canvasEl.setPointerCapture(e.pointerId); } catch {} }
    if (e.pointerType === "touch") {
      touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (touches.size >= 2) {
        if (!pinching && primaryTouch) sendPtr(4, primaryTouch);
        pinching = true; primaryTouch = null; prevPinch = pinchState();
        return;
      }
      if (pinching) return;
      primaryTouch = e;
    }
    canvasDown(e);
  });
  on(root, "pointerdown", (e) => {
    const rc = e.target?.closest?.('.bd-ruler[data-axis="x"] > canvas, .bd-ruler[data-axis="y"] > canvas');
    if (!rc || !canvasEl || e.button !== 0) return;
    e.preventDefault();
    let cap = false;
    try { canvasEl.setPointerCapture(e.pointerId); cap = true; } catch {}
    canvasDown(e);
    if (!cap) {
      const mv = (ev) => { if (ev.pointerId === e.pointerId) sendPtr(2, ev); };
      const up = (ev) => { if (ev.pointerId !== e.pointerId) return; win.removeEventListener("pointermove", mv); win.removeEventListener("pointerup", up); win.removeEventListener("pointercancel", up); sendPtr(ev.type === "pointercancel" ? 4 : 3, ev); };
      win.addEventListener("pointermove", mv); win.addEventListener("pointerup", up); win.addEventListener("pointercancel", up);
    }
  });
  const endTouch = (e, kind) => {
    if (e.pointerType !== "touch") { sendPtr(kind, e); return; }
    touches.delete(e.pointerId);
    if (pinching) {
      prevPinch = touches.size >= 2 ? pinchState() : null;
      if (touches.size === 0) pinching = false;
      return;
    }
    if (primaryTouch?.pointerId === e.pointerId) primaryTouch = null;
    sendPtr(kind, e);
  };
  on(canvasEl, "pointerup", (e) => { try { canvasEl.releasePointerCapture(e.pointerId); } catch {} endTouch(e, 3); });
  on(canvasEl, "pointercancel", (e) => endTouch(e, 4));
  on(canvasEl, "pointermove", (e) => {
    if (e.pointerType === "touch") {
      if (touches.has(e.pointerId)) touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pinching) {
        if (touches.size >= 2) {
          const cur = pinchState();
          if (prevPinch) {
            const dx = prevPinch.mx - cur.mx, dy = prevPinch.my - cur.my;
            if (dx || dy) sendWheel(cur.mx, cur.my, dx, dy, 0, e);
            if (prevPinch.dist > 4 && cur.dist > 4 && cur.dist !== prevPinch.dist) {
              // Matches handle_wheel: factor = exp(-dy * 0.006).
              sendWheel(cur.mx, cur.my, 0, -Math.log(cur.dist / prevPinch.dist) / 0.006, 2, e);
            }
          }
          prevPinch = cur;
        }
        return;
      }
    }
    sendPtr(2, e);
  });
  on(canvasEl, "pointerleave", (e) => { if (!pinching) sendPtr(5, e); });
  on(canvasEl, "dblclick", (e) => { if (!pinching) { sendPtr(6, e); keepTextFocus(e); } });
  on(canvasEl, "contextmenu", (e) => {
    e.preventDefault();
    const editing = text.isTextEditOpen();
    sendPtr(7, e);
    if (editing && !text.isTextEditOpen() && doc.activeElement !== canvasEl) focusCanvasPtr();
  });
  on(root, "contextmenu", (e) => {
    if (!isEditable(e.target) && e.target?.closest?.(".bd-menu, .bd-scrim-hit")) e.preventDefault();
  });
  const onWheel = (e) => {
    if (wasmAlive() && !inWasm) handleRet(withWasm(() => app.ex.bd_wheel(app.handle, e.clientX, e.clientY, e.deltaX, e.deltaY, e.deltaMode >>> 0, modsOf(e)) >>> 0), e);
  };
  on(canvasEl, "wheel", onWheel, { passive: false });
  // Comment bubbles ride on the canvas, so panning and pinching keep going when one slides under the pointer.
  on(root, "wheel", (e) => {
    if (!e.target?.closest?.(".bd-comments")) return;
    const pane = !e.ctrlKey && !e.metaKey && e.target.closest(".bd-talk-list, .bd-say-text, .bd-write > textarea");
    if (!pane || pane.scrollHeight <= pane.clientHeight + 1) onWheel(e);
  }, { passive: false });

  if (typeof ResizeObserver === "function") { ro = new ResizeObserver(() => syncResize(false)); ro.observe(root); if (stageEl) ro.observe(stageEl); }
  const onTip = (open) => (e) => {
    if (open && (e.pointerType === "touch" || (e.type === "focusin" && win.matchMedia?.("(hover: none)").matches))) return;
    const el = e.target?.closest?.("[data-tip]");
    if (!el || (!open && el.contains(e.relatedTarget))) return;
    const r = open ? el.getBoundingClientRect() : { left: 0, top: 0, width: 0, height: 0 };
    const zone = el.closest(".bd-belt") ? "belt" : el.closest(".bd-rail") ? "rail" : el.closest('[data-side="right"]') ? "right" : "";
    sendExt({ op: "tip", open, text: el.getAttribute("data-tip") || "", kbd: el.getAttribute("data-kbd") || "", x: r.left, y: r.top, w: r.width, h: r.height, zone });
  };
  on(root, "pointerover", onTip(true)); on(root, "pointerout", onTip(false));
  on(root, "focusin", onTip(true)); on(root, "focusout", onTip(false));
  on(win, "resize", () => syncResize(false));
  on(win, "focus", () => sendExt({ op: "win.focus" }));
  on(win, "blur", () => { if (ownClip) ownClip.fresh = false; });
  on(win, "hashchange", () => sendExt({ op: "hash.change", hash: location.hash || "", ...roomBinding() }));
  // Linux browsers paste the selected text when the middle button is released. That button
  // pans the canvas, so drop the paste it triggers. Form fields keep their native behavior.
  let midUpAt = -Infinity;
  on(win, "pointerup", (e) => { midUpAt = e.button === 1 ? performance.now() : -Infinity; }, true);
  for (const t of ["pointerdown", "keydown"]) on(win, t, () => { midUpAt = -Infinity; }, true);
  on(win, "paste", (e) => {
    if (performance.now() - midUpAt < 500 && (text.isTextEditFocused() || !isEditable(e.target))) {
      e.preventDefault(); e.stopImmediatePropagation();
    }
  }, true);
  on(win, "paste", (e) => {
    const cd = !text.isTextEditFocused() && !isEditable(e.target) && e.clipboardData;
    if (!cd) return;
    if (cd.files?.length) { e.preventDefault(); void sendFiles([...cd.files]).catch((err) => reportFileError(err, "Could not read pasted file")); return; }
    sendExt({ op: "paste", text: cd.getData("text/plain") || "", html: cd.getData("text/html") || "" });
  });
  let lastDropAlt = false;
  on(win, "dragenter", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) {
      e.preventDefault();
      if (++dropDepth === 1) {
        lastDropAlt = !!e.altKey;
        sendExt({ op: "drop.hover", on: true, alt: lastDropAlt, count: e.dataTransfer.items?.length || 0 });
      }
    }
  });
  on(win, "dragover", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) {
      e.preventDefault();
      const alt = !!e.altKey;
      if (alt !== lastDropAlt) {
        lastDropAlt = alt;
        sendExt({ op: "drop.hover", on: true, alt, count: e.dataTransfer.items?.length || 0 });
      }
    }
  });
  on(win, "dragleave", () => { if (dropDepth > 0 && --dropDepth === 0) { lastDropAlt = false; sendExt({ op: "drop.hover", on: false, alt: false }); } });
  on(win, "drop", (e) => {
    const dt = e.dataTransfer;
    if (!dt || (!dt.files?.length && !dt.items?.length)) return;
    e.preventDefault(); dropDepth = 0; lastDropAlt = false;
    // Capture FileSystemHandles synchronously inside the drop event before the first await.
    const captured = fileHost.captureDropSync(dt);
    const sx = e.clientX, sy = e.clientY, mods = modsOf(e);
    void Promise.resolve().then(() => captured.resolve()).then(async (items) => {
      if (!items?.length) { sendExt({ op: "drop.hover", on: false, alt: false }); return; }
      if (doc.querySelector?.(".bd-lib")) {
        sendExt({ op: "drop.hover", on: false, alt: false });
        const lh = libHost || (libHostP ? await libHostP : null);
        if (lh) { await lh.handleDrop(items); return; }
      }
      await sendFiles(items, sx, sy, mods);
    }).catch((err) => {
      sendExt({ op: "drop.hover", on: false, alt: false });
      reportFileError(err, "Could not read dropped file");
    });
  });

  const qaReq = (op, extra, ms = 8000) => new Promise((ok) => {
    const reqId = `qa_${reqSeq++}`, t = setTimeout(() => { pendingQa.delete(reqId); ok(null); }, ms);
    pendingQa.set(reqId, { ok, t }); sendExt({ op, reqId, ...extra });
  });
  const qaCmd = async (action, value = "") => { sendExt({ op: "qa.cmd", action, value: String(value ?? ""), reqId: "" }); scheduleFrame(false); await waitRafs(1); return true; };
  const ready = Object.assign(() => readyPromise, { then: (a, b) => readyPromise.then(a, b), catch: (a) => readyPromise.catch(a), finally: (a) => readyPromise.finally(a) });
  const readStats = () => (!wasmAlive() || inWasm ? {} : withWasm(() => JSON.parse(callOutStr((p, c) => app.ex.bd_stats_json(app.handle, p, c)) || "{}")));
  const debugApi = {
    ready, get isReady() { return isReady; },
    backend: () => rhi?.backendName ?? null,
    wasmMemoryBytes: () => memoryRef.memory?.buffer.byteLength ?? 0,
    wasmUsedBytes: () => (typeof app?.ex?.blood_heap_used === "function" ? Number(app.ex.blood_heap_used()) : null),
    frameStats: () => ({ ...readStats(), backend: rhi?.backendName ?? null, count: frameCount, frameCount, lastFrameMs, rhiGpuBytes: rhi?.getGpuBytes?.() ?? 0, wasmMemoryBytes: memoryRef.memory?.buffer.byteLength ?? 0 }),
    docDigest: async () => { const r = await qaReq("qa.cmd", { action: "digest", value: "" }); if (!r?.digest) throw new Error("docDigest unavailable"); return String(r.digest); },
    async loadSynthetic({ nodes, seed = 42, image8k } = {}) {
      if (Number(nodes) > 0) { sendExt({ op: "qa.stress", count: Math.trunc(Number(nodes)), seed: Math.trunc(Number(seed)) }); scheduleFrame(true); await waitRafs(2); }
      if (image8k) {
        const oc = new OffscreenCanvas(8192, 8192), cx = oc.getContext("2d"), g = cx.createLinearGradient(0, 0, 8192, 8192);
        g.addColorStop(0, "#1d4ed8"); g.addColorStop(0.5, "#e12631"); g.addColorStop(1, "#f59e0b");
        cx.fillStyle = g; cx.fillRect(0, 0, 8192, 8192);
        const blob = await oc.convertToBlob({ type: "image/jpeg", quality: 0.7 });
        await sendFiles([new File([blob], "synthetic-8k.jpg", { type: "image/jpeg" })]);
        scheduleFrame(true); await waitRafs(2);
      }
      return true;
    },
    clearDoc: async () => { await qaCmd("clear_doc"); scheduleFrame(true); await waitRafs(2); return true; },
    setTheme: (v) => qaCmd("set_theme", v === "light" ? "light" : "dark"),
    select: (id) => (id == null || id === "" ? qaCmd("clear_selection") : qaCmd("select", id)),
    clearSelection: () => qaCmd("clear_selection"),
    createAgentSession: ({ ttlMs = 60000, scope = "edit", name = "Agent" } = {}) => qaReq("qa.create_agent", { ttlMs, scope, name }),
    revokeAgentSession: async (sid) => !!(await qaReq("qa.revoke_agent", { sid: String(sid || "") }))?.ok,
    rpc: (cmd, params = {}, token = "") => runAgentEnv({
      __bd_kind: "rpc", __bd_local_qa: !token, __bd_token: String(token || ""),
      body: cmd && typeof cmd === "object" ? cmd : { v: 1, id: `qa_${reqSeq++}`, cmd: String(cmd || ""), params },
    }),
    waitFonts: (ms = 6000) => waitPendingFonts(Math.max(0, Math.min(15000, Number(ms) || 6000))),
    measureText: () => qaReq("qa.text_metrics", {}),
    renderNow: (force = true) => { runFrame(force ? 1 : 2, 16.67); return frameCount; },
    flushTelemetry: () => sendTelemetry(),
  };
  for (const [k, a] of Object.entries({ setMode: "set_mode", setTool: "set_tool", setRail: "set_rail", setTab: "set_tab", setView: "set_view", setPanels: "set_panels", setUi: "set_ui", setState: "set_state", loadSample: "load_sample", selectKind: "select_kind", openOverlay: "open_overlay", openAdjustment: "open_adjustment", createNamedNode: "create_named_node" })) debugApi[k] = (v) => qaCmd(a, v);
  const dbgHost = (win.location?.hostname || "").toLowerCase();
  const isLoopback = dbgHost === "127.0.0.1" || dbgHost === "localhost" || dbgHost === "[::1]" || dbgHost === "::1";
  const qaParam = (new URLSearchParams(win.location?.search || "").get("qa") || "").toLowerCase();
  const qaMode = qaParam === "1" || qaParam === "true";
  if (isLoopback) win.__bdDebug = debugApi;

  await Promise.race([Promise.all([fontP, doc.fonts?.ready ?? Promise.resolve()]), new Promise((r) => setTimeout(r, 160))]);
  for (const [hbid, u8] of hostBufs) rhi.setHostBuf?.(hbid, u8);
  const hdrMql = win.matchMedia?.("(dynamic-range: high)") || null;
  const onHdrMqlChange = () => { if (!destroyed && !app?.retired) sendHostCaps(); };
  hdrMql?.addEventListener?.("change", onHdrMqlChange);
  // Deliver HI_IB_HOST_CAPS (20) strictly before bd_init_gpu so caps are visible on frame 0.
  if (wasmAlive()) withWasm(() => app.notify(HOST_EXT_BIN, 0, encodeHostCapsFrame()));
  if (wasmAlive()) withWasm(() => app.ex.bd_init_gpu(app.handle, rhi.backend, rhi.maxTexDim));
  telemId = win.setInterval(() => { void sendTelemetry(); }, 5000);
  if (doc.fonts?.status === "loaded" && doc.fonts?.check?.('400 12px "Inter"') !== false) enqueue(HOST_FONTS_READY, "1");
  if (win.__bdDesktop) sendExt({ op: "host.env", desktop: true });
  if (doc.hasFocus?.()) sendExt({ op: "win.focus" });
  flushIn(); syncResize(true); runFrame(true, 16.67);
  fontsTimer = win.setTimeout(() => { fontsTimer = 0; void ensureFonts(); }, 0);
  const swDisabled = new URLSearchParams(win.location?.search || "").get("sw") === "0";
  let swTimer = 0;
  if (!qaMode && !swDisabled && !win.__bdDesktop && win.isSecureContext && "serviceWorker" in navigator) {
    const regSw = () => { if (!destroyed) navigator.serviceWorker.register("/sw.js", { scope: "/", updateViaCache: "none" }).catch(noop); };
    swTimer = win.setTimeout(() => { swTimer = 0; if (win.requestIdleCallback) win.requestIdleCallback(regSw, { timeout: 2000 }); else regSw(); }, 500);
  }

  return { destroy() {
    if (destroyed) return;
    destroyed = true;
    if (rafId) win.cancelAnimationFrame(rafId);
    clearBgFrame();
    if (settleTimer) win.clearTimeout(settleTimer);
    if (tickId) win.clearInterval(tickId);
    if (telemId) win.clearInterval(telemId);
    if (fontsTimer) win.clearTimeout(fontsTimer);
    if (swTimer) win.clearTimeout(swTimer);
    dragCleanup?.(); ro?.disconnect(); talksObs?.disconnect(); cleanups.forEach((fn) => fn());
    mlP?.then((m) => m?.dispose?.()).catch(noop);
    catalogJobs.clear();
    if (boundSecretEl) { try { boundSecretEl.value = ""; } catch {} boundSecretEl = null; }
    activeSecretReqId = 0;
    for (const buf of secrets.values()) buf.fill(0);
    secrets.clear();
    hostBufs.clear();
    for (const jr of jsWorkerJobs.values()) jr.reject(new Error("destroyed"));
    jsWorkerJobs.clear();
    void libHost?.destroy?.();
    void catalogShim?.destroy?.();
    void fileHost?.destroy?.();
    hdrMql?.removeEventListener?.("change", onHdrMqlChange);
    for (const s of [workerPool, scratch, rhi, img, text, net, storage]) s?.destroy?.();
    pairBc?.close();
    app?.close();
  } };
}

if (typeof document !== "undefined") {
  const start = () => {
    if (!document.getElementById("app")) return;
    const loader = window.__bdLoad;
    bootEditor().catch((err) => { loader?.fail(String(err?.message || err)); throw err; });
  };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start, { once: true }); else start();
}
