// Thin Web-API storage syscall wrapper for Bleed (OPFS -> IDB -> Map, FSAA, locks).
// All path safety, library JSON, hashing, and save planning live in pkg/codec/storage.blood.
const IDB_FILES = "bd-opfs-fallback-v1", IDB_FILES_STORE = "files";
const IDB_HANDLES = "bd-handles", IDB_HANDLES_STORE = "handles";
export const INLINE_READ_LIMIT = 16 * 1024 * 1024;    // 16 MiB (>16 MiB must use handle/slice reads)
export const MAX_DIR_FILE_BYTES = 64 * 1024 * 1024;   // 64 MiB (matches §1.6 BleedLimits.in_mem_web max_stored_entry_bytes)
export const MAX_DIR_READ_BYTES = 256 * 1024 * 1024;  // 256 MiB (matches §1.6 BleedLimits.in_mem_web)
export const MAX_DIR_ENTRIES = 20480;                 // 20,480 (matches §1.6 BleedLimits.in_mem_web)
export const MAX_STREAM_DIR_ENTRIES = 266240;         // 266,240 (matches §1.6 BleedLimits.stream_web)
export const MAX_MANIFEST_BYTES = 262144;

const enc = new TextEncoder();
const isWorker = () => typeof WorkerGlobalScope !== "undefined" && typeof self !== "undefined" && self instanceof WorkerGlobalScope;
const hasWin = () => !isWorker() && typeof window !== "undefined";
const hasDoc = () => !isWorker() && typeof document !== "undefined";
const hasIdb = () => { try { return typeof indexedDB !== "undefined" && !!indexedDB; } catch { return false; } };
const isMissing = (e) => e && (e.name === "NotFoundError" || e.name === "TypeMismatchError");
const isBlob = (v) => typeof Blob !== "undefined" && v instanceof Blob;
const split = (p) => { const a = String(p).split("/").filter(Boolean); return [a.slice(0, -1), a.at(-1)]; };
const toU8 = (v) => typeof v === "string"
  ? enc.encode(v)
  : v instanceof Uint8Array
    ? v
    : ArrayBuffer.isView(v)
      ? new Uint8Array(v.buffer, v.byteOffset, v.byteLength)
      : new Uint8Array(v);
const reqP = (r) => new Promise((ok, err) => { r.onsuccess = () => ok(r.result); r.onerror = () => err(r.error); });
const txP = (t) => new Promise((ok, err) => { t.oncomplete = () => ok(); t.onerror = () => err(t.error); t.onabort = () => err(t.error || new Error("IDB aborted")); });
const cmpPath = (a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0);

function makeErr(code, message, extra = null) {
  const err = new Error(message);
  err.code = code;
  if (extra) Object.assign(err, extra);
  return err;
}

function checkInlineSize(path, size, maxBytes) {
  if (maxBytes > 0 && size > maxBytes) {
    throw makeErr(
      "FILE_TOO_LARGE",
      `File exceeds ${maxBytes}-byte inline read limit: ${path} (${size} bytes); use handle/slice read`,
      { path, size, maxBytes },
    );
  }
}

function checkSliceArgs(offset, len, maxBytes = INLINE_READ_LIMIT) {
  const off = typeof offset === "bigint" ? Number(offset) : Number(offset);
  const n = Number(len);
  if (!Number.isSafeInteger(off) || off < 0 || !Number.isSafeInteger(n) || n < 0 || n > maxBytes) {
    throw makeErr("RANGE", `Invalid slice read (offset=${String(offset)}, len=${String(len)}, max=${maxBytes})`);
  }
  return [off, n];
}

const openIdb = (name, store, keyPath) => new Promise((ok, err) => {
  const r = indexedDB.open(name, 1);
  r.onupgradeneeded = () => { if (!r.result.objectStoreNames.contains(store)) r.result.createObjectStore(store, keyPath ? { keyPath } : undefined); };
  r.onsuccess = () => ok(r.result);
  r.onerror = () => err(r.error);
});

async function subdir(root, parts, create) {
  let d = root;
  for (const p of parts) d = await d.getDirectoryHandle(p, { create });
  return d;
}

async function writeHandle(root, relPath, data) {
  const [dirs, name] = split(relPath);
  const w = await (await (await subdir(root, dirs, true)).getFileHandle(name, { create: true })).createWritable({ keepExistingData: false });
  try { await w.write(data); await w.close(); } catch (e) { try { await w.abort(); } catch {} throw e; }
}

async function makeOpfs() {
  if (typeof navigator === "undefined" || !navigator.storage?.getDirectory) return null;
  const root = await navigator.storage.getDirectory();
  const probe = ".bd-probe-" + Math.random().toString(36).slice(2, 10);
  const ph = await root.getFileHandle(probe, { create: true });
  try {
    if (typeof ph.createWritable !== "function") throw new Error("no createWritable");
    const w = await ph.createWritable({ keepExistingData: false });
    await w.write(new Uint8Array([1])); await w.close();
  } finally { try { await root.removeEntry(probe); } catch {} }
  const tryOp = async (fn, fallback) => { try { return await fn(); } catch (e) { if (isMissing(e)) return fallback; throw e; } };
  const getFileHandle = async (p) => { const [d, n] = split(p); return (await subdir(root, d, false)).getFileHandle(n); };
  return {
    kind: "opfs",
    read: (p, maxBytes = INLINE_READ_LIMIT) => tryOp(async () => {
      const f = await (await getFileHandle(p)).getFile();
      checkInlineSize(p, f.size, maxBytes);
      return new Uint8Array(await f.slice(0, f.size).arrayBuffer());
    }, null),
    readFile: (p) => tryOp(async () => {
      const handle = await getFileHandle(p);
      const file = await handle.getFile();
      return { file, handle, size: file.size, mtime: file.lastModified };
    }, null),
    readSlice: (p, offset, len) => tryOp(async () => {
      const [off, n] = checkSliceArgs(offset, len);
      const f = await (await getFileHandle(p)).getFile();
      if (off >= f.size || n === 0) return new Uint8Array(0);
      return new Uint8Array(await f.slice(off, Math.min(f.size, off + n)).arrayBuffer());
    }, null),
    stat: (p) => tryOp(async () => {
      const f = await (await getFileHandle(p)).getFile();
      return { size: f.size, mtime: f.lastModified };
    }, null),
    write: (p, data) => writeHandle(root, p, data),
    remove: (p) => tryOp(async () => { const [d, n] = split(p); await (await subdir(root, d, false)).removeEntry(n, { recursive: true }); }, undefined),
    exists: (p) => tryOp(async () => { await getFileHandle(p); return true; }, false),
    list: (dir) => tryOp(async () => { const out = []; for await (const [k] of (await subdir(root, String(dir || "").split("/").filter(Boolean), false)).entries()) out.push(k); return out.sort(); }, []),
    close() {},
  };
}

function listPrefix(keys, dir) {
  const pre = dir ? String(dir).replace(/\/+$/, "") + "/" : "", out = new Set();
  for (const k of keys) if (typeof k === "string" && k.startsWith(pre)) { const r = k.slice(pre.length); if (r) out.add(r.split("/")[0]); }
  return [...out].sort();
}

async function makeIdb() {
  if (!hasIdb()) return null;
  const db = await openIdb(IDB_FILES, IDB_FILES_STORE);
  const run = (mode, fn) => { const tx = db.transaction(IDB_FILES_STORE, mode); return fn(tx.objectStore(IDB_FILES_STORE), tx); };
  const getRaw = (p) => run("readonly", (s) => reqP(s.get(p)));
  return {
    kind: "idb",
    async read(p, maxBytes = INLINE_READ_LIMIT) {
      const v = await getRaw(p);
      if (v == null) return null;
      if (isBlob(v)) {
        checkInlineSize(p, v.size, maxBytes);
        return new Uint8Array(await v.slice(0, v.size).arrayBuffer());
      }
      const len = v.byteLength || 0;
      checkInlineSize(p, len, maxBytes);
      return new Uint8Array(v instanceof ArrayBuffer ? v : v.buffer, v.byteOffset || 0, len).slice();
    },
    async readFile(p) {
      const v = await getRaw(p);
      if (v == null) return null;
      const blob = isBlob(v) ? v : new Blob([v]);
      return { file: blob, handle: null, size: blob.size, mtime: 0 };
    },
    async readSlice(p, offset, len) {
      const [off, n] = checkSliceArgs(offset, len);
      const v = await getRaw(p);
      if (v == null) return null;
      if (isBlob(v)) {
        if (off >= v.size || n === 0) return new Uint8Array(0);
        return new Uint8Array(await v.slice(off, Math.min(v.size, off + n)).arrayBuffer());
      }
      const u8 = new Uint8Array(v instanceof ArrayBuffer ? v : v.buffer, v.byteOffset || 0, v.byteLength);
      if (off >= u8.byteLength || n === 0) return new Uint8Array(0);
      return u8.subarray(off, Math.min(u8.byteLength, off + n)).slice();
    },
    async stat(p) {
      const v = await getRaw(p);
      if (v == null) return null;
      return { size: isBlob(v) ? v.size : (v.byteLength || 0), mtime: 0 };
    },
    write: (p, data) => run("readwrite", (s, tx) => { s.put(isBlob(data) ? data : data.slice(), p); return txP(tx); }),
    remove: (p) => run("readwrite", (s, tx) => { s.delete(p); return txP(tx); }),
    exists: async (p) => (await run("readonly", (s) => reqP(s.getKey(p)))) !== undefined,
    list: async (dir) => listPrefix(await run("readonly", (s) => reqP(s.getAllKeys())), dir),
    close() { try { db.close(); } catch {} },
  };
}

function makeMem() {
  const m = new Map();
  return {
    kind: "memory",
    async read(p, maxBytes = INLINE_READ_LIMIT) {
      if (!m.has(p)) return null;
      const v = m.get(p);
      const sz = isBlob(v) ? v.size : v.byteLength;
      checkInlineSize(p, sz, maxBytes);
      return isBlob(v) ? new Uint8Array(await v.slice(0, v.size).arrayBuffer()) : v.slice();
    },
    async readFile(p) {
      if (!m.has(p)) return null;
      const v = m.get(p);
      const blob = isBlob(v) ? v : new Blob([v]);
      return { file: blob, handle: null, size: blob.size, mtime: 0 };
    },
    async readSlice(p, offset, len) {
      const [off, n] = checkSliceArgs(offset, len);
      if (!m.has(p)) return null;
      const v = m.get(p);
      if (isBlob(v)) {
        if (off >= v.size || n === 0) return new Uint8Array(0);
        return new Uint8Array(await v.slice(off, Math.min(v.size, off + n)).arrayBuffer());
      }
      if (off >= v.byteLength || n === 0) return new Uint8Array(0);
      return v.subarray(off, Math.min(v.byteLength, off + n)).slice();
    },
    async stat(p) {
      if (!m.has(p)) return null;
      const v = m.get(p);
      return { size: isBlob(v) ? v.size : v.byteLength, mtime: 0 };
    },
    write: async (p, data) => { m.set(p, isBlob(data) ? data : data.slice()); },
    remove: async (p) => { m.delete(p); },
    exists: async (p) => m.has(p),
    list: async (dir) => listPrefix(m.keys(), dir),
    close() { m.clear(); },
  };
}

const SAFE_TILE_RE = /^[0-9A-Za-z_-]{1,120}$/;
const SAFE_TILE_PACK_RE = /^pack-[0-9]{4,8}\.bdtp$/;
const SAFE_MESH_KEY_RE = /^(?:0|[1-9a-f][0-9a-f]{0,15})-(?:0|[1-9a-f][0-9a-f]{0,15})\.bdm$/;
const SAFE_KEY_RE = /^[0-9A-Za-z_-][0-9A-Za-z._-]{0,119}$/;

// Canonical v1+v2 linked-folder allowlist synced with pkg/codec/storage.blood
// (`BLEED_OWNED_TOP_RULES`, `BLEED_OWNED_DIR_RULES`, `bleed_allowlist_json()`).
// At runtime, bd-boot.js also refreshes this via `setAllowlist(table)` from Blood.
// Note: luts, fonts, and history are archive-only (`linkedDir: false`) so a user's
// own `fonts/` directory inside a linked folder is never tracked or deleted.
export const DEFAULT_OWNED_TABLE = Object.freeze({
  version: 2,
  top: Object.freeze([
    "surfaces.idx", "surfaces.json", "channels.json", "develop.json",
    "resources.json", "metadata.json", "meta.xmp",
    "comments.jsonl", "design-styles.json", "styles.json", "tokens.json",
    "rules.json", "project.bd.json", "project.bleed.json",
  ]),
  dirs: Object.freeze({
    pages: Object.freeze({ stem: "page-jsonl", linkedDir: true, preserve: false, exts: Object.freeze(["jsonl"]) }),
    tiles: Object.freeze({ stem: "tile-or-pack", linkedDir: true, preserve: false, exts: Object.freeze(["bdt", "bdtp"]) }),
    meshes: Object.freeze({ stem: "mesh-key", linkedDir: true, preserve: false, exts: Object.freeze(["bdm"]) }),
    icc: Object.freeze({ stem: "safe-key", linkedDir: true, preserve: true, exts: Object.freeze(["icc", "dcp"]) }),
    patterns: Object.freeze({ stem: "safe-key", linkedDir: true, preserve: true, exts: Object.freeze(["bdt", "png", "bleed"]) }),
    brushes: Object.freeze({ stem: "safe-key", linkedDir: true, preserve: true, exts: Object.freeze(["bdt", "bleed"]) }),
    sources: Object.freeze({
      stem: "safe-key", linkedDir: true, preserve: true,
      exts: Object.freeze(["bleed", "psd", "psb", "ai", "ait", "eps", "pdf", "svg", "dxf", "png", "jpg", "jpeg", "webp", "tif", "tiff", "exr", "hdr", "jxl", "avif", "dng", "ora", "kra", "xcf"]),
    }),
    raw: Object.freeze({
      stem: "safe-key", linkedDir: true, preserve: true,
      exts: Object.freeze(["dng", "cr2", "cr3", "crw", "nef", "nrw", "arw", "srf", "sr2", "raf", "orf", "ori", "rw2", "pef", "srw", "x3f", "3fr", "fff", "iiq", "dcr", "kdc", "mrw", "erf", "rwl", "mos", "raw"]),
    }),
    passthrough: Object.freeze({ stem: "safe-key", linkedDir: true, preserve: true, exts: Object.freeze(["bin"]) }),
    assets: Object.freeze({
      stem: "safe-key", linkedDir: true, preserve: true,
      exts: Object.freeze(["png", "jpg", "jpeg", "webp", "gif", "avif", "svg", "bmp", "cube", "tif", "tiff", "exr", "jxl", "dng", "tga", "hdr", "ico", "icc", "dcp", "lcp", "bleed", "psd", "psb", "ai", "eps", "dxf", "pdf", "heic", "heif", "pnm", "pgm", "ppm", "pfm", "dds", "3dl", "look", "xmp"]),
    }),
  }),
  preserveDirs: Object.freeze(["icc", "patterns", "brushes", "sources", "raw", "passthrough", "assets"]),
});

export function createOwnedPathMatcher(table = DEFAULT_OWNED_TABLE) {
  const top = new Set(table?.top || []);
  const dirRules = new Map();
  const preserveDirs = new Set(Array.isArray(table?.preserveDirs) ? table.preserveDirs : []);
  for (const [dir, rule] of Object.entries(table?.dirs || {})) {
    if (!dir || !rule || rule.linkedDir === false) continue;
    if (rule.preserve === true) preserveDirs.add(dir);
    dirRules.set(dir, {
      stem: typeof rule.stem === "string" ? rule.stem : "",
      kind: rule.kind || "exts",
      suffix: rule.suffix || "",
      minLen: rule.minLen || 1,
      exts: rule.exts ? new Set(rule.exts) : null,
      stemRe: rule.stemRe instanceof RegExp ? rule.stemRe : SAFE_KEY_RE,
      nameRe: rule.nameRe instanceof RegExp ? rule.nameRe : null,
    });
  }
  if (!Array.isArray(table?.preserveDirs) && preserveDirs.size === 0) preserveDirs.add("assets");

  function isOwned(p) {
    if (typeof p !== "string" || !p || p.startsWith("/") || /^[A-Za-z]:/.test(p)) return false;
    for (let i = 0; i < p.length; i++) {
      const c = p.charCodeAt(i);
      if (c < 0x20 || c === 0x7f || c === 0x5c || c === 0x3a) return false;
    }
    if (top.has(p)) return true;
    const parts = p.split("/");
    if (parts.length !== 2) return false;
    const [dir, base] = parts;
    if (!base || base === "." || base === ".." || base.startsWith(".") || base.toLowerCase() === ".git") return false;
    const rule = dirRules.get(dir);
    if (!rule) return false;
    if (rule.stem === "page-jsonl") return base.length >= 7 && base.endsWith(".jsonl");
    if (rule.stem === "tile-or-pack") {
      if (base.endsWith(".bdtp")) return Boolean(rule.exts?.has("bdtp")) && SAFE_TILE_PACK_RE.test(base);
      if (base.endsWith(".bdt")) return Boolean(rule.exts?.has("bdt")) && SAFE_TILE_RE.test(base.slice(0, -4));
      return false;
    }
    if (rule.stem === "mesh-key") return Boolean(rule.exts?.has("bdm")) && SAFE_MESH_KEY_RE.test(base);
    if (rule.stem === "safe-key") {
      const dot = base.lastIndexOf(".");
      if (dot <= 0 || dot + 1 >= base.length) return false;
      return SAFE_KEY_RE.test(base.slice(0, dot)) && Boolean(rule.exts?.has(base.slice(dot + 1)));
    }
    if (rule.stem === "safe-rel") return false;
    if (rule.nameRe && !rule.nameRe.test(base)) return false;
    if (rule.kind === "suffix") return base.length >= rule.minLen && base.endsWith(rule.suffix);
    if (rule.kind === "regex") return Boolean(rule.nameRe && rule.nameRe.test(base));
    const dot = base.lastIndexOf(".");
    if (dot <= 0 || dot + 1 >= base.length) return false;
    return rule.stemRe.test(base.slice(0, dot)) && Boolean(rule.exts?.has(base.slice(dot + 1)));
  }

  function isReplaceable(p) {
    if (!isOwned(p)) return false;
    const slash = p.indexOf("/");
    return slash < 0 || !preserveDirs.has(p.slice(0, slash));
  }

  return {
    top,
    hasDir: (name) => dirRules.has(name),
    isOwned,
    isReplaceable,
  };
}

const defaultMatcher = createOwnedPathMatcher(DEFAULT_OWNED_TABLE);
export function isBleedOwnedRelPath(p) {
  return defaultMatcher.isOwned(p);
}

async function walkDir(handle, prefix, out, matcher, maxEntries) {
  for await (const [name, h] of handle.entries()) {
    if (!name || name === "." || name === ".." || name.startsWith(".")) continue;
    if (prefix === "") {
      if (h.kind === "directory") {
        if (matcher.hasDir(name)) await walkDir(h, name, out, matcher, maxEntries);
      } else if (h.kind === "file" && matcher.top.has(name)) {
        if (out.length >= maxEntries) {
          throw makeErr("TOO_MANY_ENTRIES", `Linked directory exceeds ${maxEntries} owned entries`, { maxEntries });
        }
        out.push([name, h]);
      }
    } else if (h.kind === "file") {
      const path = `${prefix}/${name}`;
      if (matcher.isOwned(path)) {
        if (out.length >= maxEntries) {
          throw makeErr("TOO_MANY_ENTRIES", `Linked directory exceeds ${maxEntries} owned entries`, { maxEntries });
        }
        out.push([path, h]);
      }
    }
  }
}

function mintHex() {
  const b = new Uint8Array(8);
  if (typeof crypto !== "undefined" && crypto.getRandomValues) crypto.getRandomValues(b);
  else for (let i = 0; i < 8; i++) b[i] = (Math.random() * 256) | 0;
  if ((b[0] & 0xf0) === 0) b[0] |= 0x10;
  return [...b].map((x) => x.toString(16).padStart(2, "0")).join("");
}

function makeDirEntry(handle) {
  return {
    handle,
    sig: null,
    writing: 0,
    writeGen: 0,
    pollQueued: false,
    queue: Promise.resolve(),
  };
}

// Serializes all per-folder operations (dirWrite, pollDirs, dirReadAll, dirStat,
// dirGetFile, dirReadSlice) so overlapping writes cannot clobber restored tiles
// and scans cannot observe a half-written save.
function enqueueDir(ent, fn) {
  const prev = ent.queue;
  const next = prev.catch(() => {}).then(fn);
  ent.queue = next.then(() => {}, () => {});
  return next;
}

export function createStorageShim({
  onDirChanged,
  onError,
  allowlist = DEFAULT_OWNED_TABLE,
  maxFileBytes = INLINE_READ_LIMIT,
  maxDirFileBytes = MAX_DIR_FILE_BYTES,
  maxTotalBytes = MAX_DIR_READ_BYTES,
  maxEntries = MAX_DIR_ENTRIES,
  maxStalePaths = MAX_DIR_ENTRIES,
} = {}) {
  let backend = null, backendP = null, handlesP = null, persisted = false;
  let watchTimer = null, releasePeer = null, peerP = null;
  let matcher = createOwnedPathMatcher(allowlist);
  const dirs = new Map();
  const stagedDirs = new Map(); // reqId -> { projectId, handle, name }

  const reportError = (err, ctx) => {
    if (typeof onError === "function") {
      try { onError(err, ctx); } catch {}
    }
  };

  async function inspectPickedDir(handle) {
    for (const mf of ["project.bd.json", "project.bleed.json"]) {
      try {
        const fh = await handle.getFileHandle(mf, { create: false });
        const f = await fh.getFile();
        if (f.size > MAX_MANIFEST_BYTES) return { hasProject: true, unreadable: true, hasOwnedFiles: true, projectJson: "" };
        return { hasProject: true, unreadable: false, hasOwnedFiles: true, projectJson: await f.text() };
      } catch (e) {
        if (e?.name === "NotFoundError") continue;
        return { hasProject: true, unreadable: true, hasOwnedFiles: true, projectJson: "" };
      }
    }
    const pairs = [];
    try {
      await walkDir(handle, "", pairs, matcher, maxEntries);
    } catch (e) {
      reportError(e, { op: "dir.inspect" });
      return { hasProject: true, unreadable: true, hasOwnedFiles: true, projectJson: "" };
    }
    const hasOwnedFiles = pairs.some(([p]) => matcher.isReplaceable(p));
    return { hasProject: false, unreadable: false, hasOwnedFiles, projectJson: "" };
  }

  const getBackend = () => backendP || (backendP = (async () => {
    try { backend = await makeOpfs(); } catch (e) { reportError(e, { op: "backend.opfs" }); }
    if (!backend) { try { backend = await makeIdb(); } catch (e) { reportError(e, { op: "backend.idb" }); } }
    return (backend ||= makeMem());
  })());

  const getHandlesDb = () => !hasIdb() ? Promise.resolve(null) : (handlesP ||= openIdb(IDB_HANDLES, IDB_HANDLES_STORE, "projectId").catch((e) => {
    reportError(e, { op: "handles.open" });
    return null;
  }));
  async function withHandles(mode, fn) {
    const db = await getHandlesDb();
    if (!db) return null;
    try {
      const tx = db.transaction(IDB_HANDLES_STORE, mode);
      return await fn(tx.objectStore(IDB_HANDLES_STORE), tx);
    } catch (e) {
      reportError(e, { op: `handles.${mode}` });
      return null;
    }
  }

  async function statHandle(handle, entryCap = maxEntries) {
    const pairs = [], out = [];
    await walkDir(handle, "", pairs, matcher, entryCap);
    for (const [path, fh] of pairs.sort(cmpPath)) {
      try { const f = await fh.getFile(); out.push({ path, mtime: f.lastModified, size: f.size }); }
      catch (e) { if (!isMissing(e)) throw e; }
    }
    return out;
  }
  const sigOf = (stats) => stats.map((s) => `${s.path}:${s.mtime}:${s.size}`).join("\n");

  function pollDirs() {
    if (!onDirChanged || (hasDoc() && document.visibilityState === "hidden")) return Promise.resolve();
    const tasks = [];
    for (const [id, ent] of dirs) {
      if (ent.writing > 0 || ent.pollQueued) continue;
      ent.pollQueued = true;
      const startGen = ent.writeGen;
      const p = enqueueDir(ent, async () => {
        try {
          if (dirs.get(id) !== ent || ent.writing > 0 || ent.writeGen !== startGen) return;
          const sig = sigOf(await statHandle(ent.handle));
          // Discard scan result if a dirWrite started or was queued while scanning.
          if (dirs.get(id) !== ent || ent.writing > 0 || ent.writeGen !== startGen) return;
          if (ent.sig !== null && sig !== ent.sig) onDirChanged(id);
          ent.sig = sig;
        } catch (e) {
          reportError(e, { op: "dir.poll", projectId: id });
        } finally {
          ent.pollQueued = false;
        }
      });
      tasks.push(p);
    }
    return Promise.all(tasks).then(() => {});
  }

  function syncWatcher() {
    const want = !!onDirChanged && dirs.size > 0;
    if (want && !watchTimer) {
      watchTimer = setInterval(() => { void pollDirs(); }, 3000); watchTimer.unref?.();
      if (hasWin()) window.addEventListener("focus", pollDirs);
      if (hasDoc()) document.addEventListener("visibilitychange", pollDirs);
    } else if (!want && watchTimer) {
      clearInterval(watchTimer); watchTimer = null;
      if (hasWin()) window.removeEventListener("focus", pollDirs);
      if (hasDoc()) document.removeEventListener("visibilitychange", pollDirs);
    }
  }

  const supportsFsaa = () => hasWin() && typeof window.showDirectoryPicker === "function";
  const tryLock = (id) => new Promise((ok) => {
    const locks = typeof navigator !== "undefined" ? navigator.locks : null;
    if (!locks?.request) return ok(true);
    let done = false;
    // Startup waits on this. The id is random, so carry on without the lock if it never answers.
    const late = setTimeout(() => { if (!done) { done = true; ok(true); } }, 3000);
    const settle = (v) => { done = true; clearTimeout(late); ok(v); };
    try {
      locks.request(`bd-peer-${id}`, { mode: "exclusive", ifAvailable: true }, (lock) => {
        if (done) return;
        if (!lock) return settle(false);
        return new Promise((rel) => { releasePeer = () => { releasePeer = null; rel(); }; settle(true); });
      }).catch(() => { if (!done) settle(false); });
    } catch { if (!done) settle(false); }
  });

  const pathQueue = new Map();
  const enqueuePath = (relPath, fn) => {
    const prev = pathQueue.get(relPath) || Promise.resolve();
    const next = prev.catch(() => {}).then(fn);
    const done = next.then(() => {}, () => {}).then(() => { if (pathQueue.get(relPath) === done) pathQueue.delete(relPath); });
    pathQueue.set(relPath, done);
    return next;
  };

  function validateOwnedWriteBatch(writes, deletes) {
    for (const w of writes) {
      if (!matcher.isOwned(w?.path)) {
        throw makeErr("NON_OWNED_PATH", `Refusing non-owned linked directory write: ${String(w?.path ?? "")}`, { path: w?.path });
      }
    }
    for (const p of deletes) {
      if (!matcher.isOwned(p)) {
        throw makeErr("NON_OWNED_PATH", `Refusing non-owned linked directory delete: ${String(p ?? "")}`, { path: p });
      }
    }
  }

  async function dirGetFile(projectId, relPath) {
    const ent = dirs.get(projectId);
    if (!ent) return null;
    if (!matcher.isOwned(relPath)) {
      throw makeErr("NON_OWNED_PATH", `Refusing non-owned linked directory read: ${String(relPath ?? "")}`, { path: relPath });
    }
    return enqueueDir(ent, async () => {
      if (dirs.get(projectId) !== ent) throw makeErr("DIR_CHANGED", "Linked directory changed during read", { projectId });
      try {
        const [ds, n] = split(relPath);
        const handle = await (await subdir(ent.handle, ds, false)).getFileHandle(n, { create: false });
        const file = await handle.getFile();
        return { path: relPath, file, handle, size: file.size, mtime: file.lastModified };
      } catch (e) {
        if (isMissing(e)) return null;
        throw e;
      }
    });
  }

  return {
    get kind() { return backend?.kind ?? null; },
    setAllowlist(table) { matcher = createOwnedPathMatcher(table || DEFAULT_OWNED_TABLE); },
    isOwnedPath: (p) => matcher.isOwned(p),
    read: (relPath, opts = {}) => enqueuePath(relPath, async () => (await getBackend()).read(relPath, opts?.maxBytes ?? maxFileBytes)),
    readFile: (relPath) => enqueuePath(relPath, async () => (await getBackend()).readFile(relPath)),
    readSlice: (relPath, offset, len) => enqueuePath(relPath, async () => (await getBackend()).readSlice(relPath, offset, len)),
    stat: (relPath) => enqueuePath(relPath, async () => (await getBackend()).stat(relPath)),
    write(relPath, u8OrStr) {
      // Main window only; never call navigator.storage.persist() from a worker.
      if (!persisted && hasWin()) {
        persisted = true;
        try { Promise.resolve(navigator?.storage?.persist?.()).catch(() => {}); } catch {}
      }
      const data = isBlob(u8OrStr) ? u8OrStr : toU8(u8OrStr);
      return enqueuePath(relPath, async () => (await getBackend()).write(relPath, data));
    },
    remove: (relPath) => enqueuePath(relPath, async () => (await getBackend()).remove(relPath)),
    exists: async (relPath) => (await getBackend()).exists(relPath),
    list: async (relDir) => (await getBackend()).list(relDir),
    supportsFsaa,
    async pickDir(projectId, reqId = 0) {
      if (!supportsFsaa()) return null;
      let handle;
      try { handle = await window.showDirectoryPicker({ mode: "readwrite", id: "blood-design-project" }); }
      catch (e) { if (e?.name === "AbortError") return null; throw e; }
      // Stage without persisting or replacing the active handle until Blood inspects
      // any existing project metadata and explicitly sends dir.commit.
      const name = handle.name || "";
      const info = await inspectPickedDir(handle);
      stagedDirs.set(reqId >>> 0, { projectId, handle, name });
      return { name, ...info };
    },
    async commitDir(reqId, projectId, replace = false) {
      const key = reqId >>> 0;
      const st = stagedDirs.get(key);
      if (!st) return null;
      stagedDirs.delete(key);
      if (st.projectId !== projectId) return null;
      const { handle, name } = st;
      let stale = [];
      if (replace) {
        const pairs = [];
        await walkDir(handle, "", pairs, matcher, Math.max(maxEntries, maxStalePaths));
        stale = pairs.map(([p]) => p).filter((p) => matcher.isReplaceable(p));
        // Never silently truncate stale paths on replace; fail loudly instead.
        if (stale.length > maxStalePaths) {
          throw makeErr(
            "TOO_MANY_ENTRIES",
            `Linked directory replace exceeds ${maxStalePaths} stale paths (${stale.length})`,
            { count: stale.length, maxStalePaths },
          );
        }
      }
      // Persist first and install right before resolving so an in-flight read/write of the
      // previous folder cannot cross into the new handle while IndexedDB settles.
      await withHandles("readwrite", (s, tx) => { s.put({ projectId, handle, name, linkedMs: Date.now() }); return txP(tx); });
      dirs.set(projectId, makeDirEntry(handle));
      syncWatcher();
      return { name, stale };
    },
    discardDir(reqId) { stagedDirs.delete(reqId >>> 0); },
    async reconnectDir(projectId, request = true) {
      const handle = dirs.get(projectId)?.handle || (await withHandles("readonly", (s) => reqP(s.get(projectId))))?.handle;
      if (!handle) return null;
      let perm = handle.queryPermission ? await handle.queryPermission({ mode: "readwrite" }).catch(() => "denied") : "granted";
      if (perm !== "granted" && request && handle.requestPermission) perm = await handle.requestPermission({ mode: "readwrite" }).catch(() => "denied");
      if (perm !== "granted") return null;
      if (!dirs.has(projectId)) dirs.set(projectId, makeDirEntry(handle));
      syncWatcher();
      return { name: handle.name || "" };
    },
    async unlinkDir(projectId) { dirs.delete(projectId); await withHandles("readwrite", (s, tx) => { s.delete(projectId); return txP(tx); }); syncWatcher(); },
    detachAllDirs() { dirs.clear(); stagedDirs.clear(); syncWatcher(); },
    async dirWrite(projectId, writes = [], deletes = []) {
      const ent = dirs.get(projectId);
      if (!ent) throw makeErr("NO_LINKED_DIR", `No linked directory for ${projectId}`, { projectId });
      // Upfront rejection of any non-owned write/delete path BEFORE queuing or mutating disk (8ba9346).
      validateOwnedWriteBatch(writes, deletes);
      // Bump generation and writing count synchronously when queued so any in-flight
      // pollDirs scan discards its result and subsequent writes serialize strictly in order.
      ent.writeGen++;
      ent.writing++;
      return enqueueDir(ent, async () => {
        try {
          if (dirs.get(projectId) !== ent) {
            throw makeErr("DIR_CHANGED", "Linked directory changed before write", { projectId });
          }
          // Re-check in case setAllowlist() tightened rules while queued.
          validateOwnedWriteBatch(writes, deletes);
          for (const w of writes) {
            const payload = isBlob(w.blob)
              ? w.blob
              : isBlob(w.bytes)
                ? w.bytes
                : toU8(w.is_bin ? w.bytes : (w.text ?? w.bytes ?? ""));
            await writeHandle(ent.handle, w.path, payload);
          }
          for (const p of deletes) {
            const [ds, n] = split(p);
            try { await (await subdir(ent.handle, ds, false)).removeEntry(n); } catch (e) { if (!isMissing(e)) throw e; }
          }
          if (dirs.get(projectId) === ent) {
            ent.sig = sigOf(await statHandle(ent.handle));
          }
        } catch (e) {
          reportError(e, { op: "dir.write", projectId });
          throw e;
        } finally {
          ent.writing--;
        }
      });
    },
    async dirReadAll(projectId, opts = {}) {
      const ent = dirs.get(projectId);
      if (!ent) return [];
      const fileCap = opts.maxFileBytes ?? maxDirFileBytes;
      const totalCap = opts.maxTotalBytes ?? maxTotalBytes;
      const entryCap = opts.maxEntries ?? maxEntries;
      const allowHandles = Boolean(opts.allowHandles);
      const onLargeFile = typeof opts.onLargeFile === "function" ? opts.onLargeFile : null;
      const skipDirs = opts.skipDirs ? new Set(opts.skipDirs) : null;
      return enqueueDir(ent, async () => {
        if (dirs.get(projectId) !== ent) throw makeErr("DIR_CHANGED", "Linked directory changed during read", { projectId });
        const startGen = ent.writeGen;
        const pairs = [], out = [], stats = [];
        let totalBytes = 0;
        await walkDir(ent.handle, "", pairs, matcher, entryCap);
        for (const [path, fh] of pairs.sort(cmpPath)) {
          try {
            const f = await fh.getFile();
            const slash = skipDirs ? path.indexOf("/") : -1;
            if (slash > 0 && skipDirs.has(path.slice(0, slash))) {
              // Keep metadata in stats so ent.sig matches statHandle without reading skipped bytes.
              stats.push({ path, mtime: f.lastModified, size: f.size });
              continue;
            }
            if (fileCap > 0 && f.size > fileCap) {
              if (onLargeFile) {
                const rec = await onLargeFile({ path, file: f, handle: fh, size: f.size, mtime: f.lastModified });
                if (rec !== undefined) out.push(rec);
              } else if (allowHandles) {
                out.push({ path, bytes: null, file: f, handle: fh, size: f.size, mtime: f.lastModified, isHandle: true });
              } else {
                checkInlineSize(path, f.size, fileCap);
              }
            } else {
              totalBytes += f.size;
              if (totalCap > 0 && totalBytes > totalCap) {
                throw makeErr(
                  "READ_LIMIT_EXCEEDED",
                  `Linked directory inline read exceeds ${totalCap}-byte limit (at ${path})`,
                  { path, totalBytes, maxTotalBytes: totalCap },
                );
              }
              const bytes = new Uint8Array(await f.slice(0, f.size).arrayBuffer());
              out.push({ path, bytes, size: f.size, mtime: f.lastModified });
            }
            stats.push({ path, mtime: f.lastModified, size: f.size });
          } catch (e) {
            if (!isMissing(e)) throw e;
          }
        }
        if (dirs.get(projectId) !== ent) throw makeErr("DIR_CHANGED", "Linked directory changed during read", { projectId });
        if (ent.writeGen === startGen) ent.sig = sigOf(stats);
        return out;
      });
    },
    async dirEntries(projectId, opts = {}) {
      const ent = dirs.get(projectId);
      if (!ent) return [];
      const entryCap = opts.maxEntries ?? MAX_STREAM_DIR_ENTRIES;
      return enqueueDir(ent, async () => {
        if (dirs.get(projectId) !== ent) throw makeErr("DIR_CHANGED", "Linked directory changed during scan", { projectId });
        const pairs = [], out = [];
        await walkDir(ent.handle, "", pairs, matcher, entryCap);
        for (const [path, fh] of pairs.sort(cmpPath)) {
          try {
            const f = await fh.getFile();
            out.push({ path, handle: fh, size: f.size, mtime: f.lastModified });
          } catch (e) {
            if (!isMissing(e)) throw e;
          }
        }
        return out;
      });
    },
    dirGetFile,
    async dirReadSlice(projectId, relPath, offset, len) {
      const [off, n] = checkSliceArgs(offset, len);
      const rec = await dirGetFile(projectId, relPath);
      if (!rec) return null;
      if (off >= rec.size || n === 0) return new Uint8Array(0);
      return new Uint8Array(await rec.file.slice(off, Math.min(rec.size, off + n)).arrayBuffer());
    },
    dirStat(projectId, opts = {}) {
      const ent = dirs.get(projectId);
      if (!ent) return Promise.resolve([]);
      const entryCap = opts.maxEntries ?? maxEntries;
      return enqueueDir(ent, () => (dirs.get(projectId) === ent ? statHandle(ent.handle, entryCap) : []));
    },
    pollNow: () => pollDirs(),
    pickFiles(accept = "", multiple = false, directory = false) {
      if (!hasDoc() || !document.body) return Promise.resolve([]);
      return new Promise((ok) => {
        const inp = Object.assign(document.createElement("input"), { type: "file", accept, multiple: !!(multiple || directory) });
        inp.style.display = "none";
        if (directory) { inp.webkitdirectory = true; inp.setAttribute("webkitdirectory", ""); }
        let done = false, t = null;
        const finish = (fs) => { if (done) return; done = true; clearTimeout(t); if (hasWin()) window.removeEventListener("focus", onF); inp.remove(); ok(fs); };
        const onF = () => { t = setTimeout(() => finish([...(inp.files || [])]), 500); };
        inp.addEventListener("change", () => finish([...(inp.files || [])]), { once: true });
        inp.addEventListener("cancel", () => finish([]), { once: true });
        if (hasWin()) window.addEventListener("focus", onF, { once: true });
        document.body.appendChild(inp); inp.click();
      });
    },
    download(name, bytesOrBlob, mime = "application/octet-stream", { revokeAfterMs = 30000 } = {}) {
      if (!hasDoc() || !document.body || typeof URL === "undefined") return null;
      const blob = isBlob(bytesOrBlob) ? bytesOrBlob : new Blob([bytesOrBlob], { type: mime });
      const url = URL.createObjectURL(blob);
      const a = Object.assign(document.createElement("a"), { href: url, download: String(name || "download") });
      a.style.display = "none"; document.body.appendChild(a); a.click(); a.remove();
      const revoke = () => { try { URL.revokeObjectURL(url); } catch {} };
      // Streaming OPFS-backed exports should use bd-files.js commitStreamSave (or revokeAfterMs: 0).
      if (revokeAfterMs && revokeAfterMs > 0) setTimeout(revoke, revokeAfterMs);
      return { url, revoke };
    },
    // Mint a fresh 64-bit peer ID per page load so CRDT local_seq (reset to 0 on reload)
    // can never collide with pre-reload sequences or require trusting remote self-watermarks.
    getPeerSlot: (randHex) => peerP || (peerP = (async () => {
      if (randHex && await tryLock(randHex)) return randHex;
      for (let i = 0; i < 16; i++) { const c = mintHex(); if (await tryLock(c) || i === 15) return c; }
      return mintHex();
    })()),
    destroy() { dirs.clear(); stagedDirs.clear(); syncWatcher(); releasePeer?.(); backend?.close(); handlesP?.then((db) => { try { db?.close(); } catch {} }); },
  };
}
