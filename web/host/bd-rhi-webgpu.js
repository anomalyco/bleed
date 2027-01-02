// bd-rhi-webgpu.js — thin WebGPU syscall executor for BDGP v1/v2 (pkg/render/rhi.blood).
// Zero rendering logic, layout, caching policy, or shader strings; all state lives in Blood.
//
// BDGP v2 additions (opcodes 21..43; opcodes 1..20, PK 0..11, BUF 0..4 stay byte-identical):
// - TEX_FMT 0..15, RHI_TARGET 0..7, PK 12..22, 6 typed/dimensioned dummy textures.
// - Explicit compute bind-group layouts (op 38):
//     entry = [binding:u8, kind:u8, dim:u8, sample_or_fmt:u8, flags:u8]
//     kind: 0=UBO_RING, 1=BUF, 2=TEX_VIEW, 3=STORAGE_TEX, 4=SAMPLER
//     dim:  0="2d", 1="3d", 2="2d-array"
//     sample_or_fmt:
//       TEX_VIEW:    0="float", 1="unfilterable-float", 2="uint", 3="sint", 4="depth"
//       STORAGE_TEX: TEX_FMT_* (0..14)
//       SAMPLER:     0="filtering", 1="non-filtering", 2="comparison"
//     flags:
//       bit 0 (1): HAS_DYNAMIC_OFFSET (UBO_RING/BUF) or MULTISAMPLED (TEX_VIEW)
//       bit 1 (2): READ_ONLY (BUF -> read-only-storage; STORAGE_TEX -> read-only)
//       bit 2 (4): READ_WRITE (STORAGE_TEX -> read-write; default 0 = write-only)
//       bit 3 (8): UNIFORM (BUF -> uniform)
// - View selection (ops 32, 42): mip=0xff selects full mip chain; otherwise 1 mip level.
//   For a 2d-array texture bound to a "2d" slot, `layer` selects that single layer;
//   bound to a "2d-array" slot, `layer=0` or `0xffff` selects all layers, else 1 layer.
// - Readbacks (ops 27, 28, 35) deliver exactly one `onReadback(res)` per `req_id`:
//     { reqId, kind, fmt, status, w, h, bytes, flags, jobId, error }
//     kind: 0=TEX (op 28), 1=BUF (op 27), 2=PIXEL_F32 (op 35, 16 B 4xf32, fmt=4)
//     status: 0=OK, 1=ERROR, 2=LOST, 3=DESTROYED
import { applyCanvas2d } from "./blood-canvas2d.js";

const BDGP_MAGIC = 0x50474442, UBO_FRAME = 80;
const EXP_MIMES = ["image/png", "image/jpeg", "image/webp"];
const CS_NAMES = ["srgb", "display-p3", "srgb-linear", "display-p3-linear"];
const DIM_NAMES = ["2d", "3d", "2d-array"];
const SAMPLE_TYPES = ["float", "unfilterable-float", "uint", "sint", "depth"];
const SAMPLER_TYPES = ["filtering", "non-filtering", "comparison"];
const dec = new TextDecoder("utf-8");
const PREMUL = { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" };
const PREMUL_BLEND = { color: PREMUL, alpha: PREMUL };
const TRIS_VB = {
  arrayStride: 24, stepMode: "vertex",
  attributes: [
    { shaderLocation: 0, offset: 0, format: "float32x2" },
    { shaderLocation: 1, offset: 8, format: "float32x2" },
    { shaderLocation: 2, offset: 16, format: "uint32" },
    { shaderLocation: 3, offset: 20, format: "float32" },
  ],
};

export const GPU_CAP = Object.freeze({
  SHADER_F16: 1 << 0,
  SUBGROUPS: 1 << 1,
  FLOAT32_FILTERABLE: 1 << 2,
  FLOAT32_BLENDABLE: 1 << 3,
  RG11B10UFLOAT_RENDERABLE: 1 << 4,
  HAS_COMPUTE: 1 << 5,
  HDR_SWAPCHAIN: 1 << 6,
  IS_FALLBACK_ADAPTER: 1 << 7,
  GL_CBF: 1 << 8,
  GL_CBHF: 1 << 9,
  GL_FBLEND: 1 << 10,
  GL_FLIN: 1 << 11,
  TEXTURE_FORMATS_TIER1: 1 << 12,
  DESKTOP_EDR: 1 << 13,
});

export const RB_KIND = Object.freeze({ TEX: 0, BUF: 1, PIXEL_F32: 2 });
export const RB_STATUS = Object.freeze({ OK: 0, ERROR: 1, LOST: 2, DESTROYED: 3 });

const OPT_FEATURES = [
  ["shader-f16", GPU_CAP.SHADER_F16],
  ["subgroups", GPU_CAP.SUBGROUPS],
  ["float32-filterable", GPU_CAP.FLOAT32_FILTERABLE],
  ["float32-blendable", GPU_CAP.FLOAT32_BLENDABLE],
  ["rg11b10ufloat-renderable", GPU_CAP.RG11B10UFLOAT_RENDERABLE],
  ["texture-formats-tier1", GPU_CAP.TEXTURE_FORMATS_TIER1],
];

const LIMIT_CAPS = [
  ["maxBufferSize", 1073741824],
  ["maxStorageBufferBindingSize", 536870912],
  ["maxTextureDimension2D", 16384],
  ["maxTextureDimension3D", 2048],
  ["maxTextureArrayLayers", 2048],
  ["maxComputeWorkgroupStorageSize", 32768],
  ["maxComputeInvocationsPerWorkgroup", 1024],
  ["maxStorageBuffersPerShaderStage", 10],
  ["maxStorageTexturesPerShaderStage", 8],
];

// TEX_FMT_* (0..15): st = base sampleType, stor: 0=no, 1=core, 2=tier1, rw: core read-write storage.
const TEX_FMTS = [
  { name: "rgba8unorm",     bpp: 4,  st: "float",  stor: 1, rw: 0, f32: 0, tier1: 0, rg11: 0, depth: 0 }, // 0: RGBA8
  { name: "r8unorm",        bpp: 1,  st: "float",  stor: 2, rw: 0, f32: 0, tier1: 0, rg11: 0, depth: 0 }, // 1: R8
  { name: "rgba8unorm",     bpp: 4,  st: "float",  stor: 0, rw: 0, f32: 0, tier1: 0, rg11: 0, depth: 0 }, // 2: RGBA8_RT
  { name: "rgba16float",    bpp: 8,  st: "float",  stor: 1, rw: 0, f32: 0, tier1: 0, rg11: 0, depth: 0 }, // 3: RGBA16F
  { name: "rgba32float",    bpp: 16, st: "unfilt", stor: 1, rw: 0, f32: 1, tier1: 0, rg11: 0, depth: 0 }, // 4: RGBA32F
  { name: "r16float",       bpp: 2,  st: "float",  stor: 2, rw: 0, f32: 0, tier1: 0, rg11: 0, depth: 0 }, // 5: R16F
  { name: "r16uint",        bpp: 2,  st: "uint",   stor: 2, rw: 0, f32: 0, tier1: 0, rg11: 0, depth: 0 }, // 6: R16U
  { name: "rgba16uint",     bpp: 8,  st: "uint",   stor: 1, rw: 0, f32: 0, tier1: 0, rg11: 0, depth: 0 }, // 7: RGBA16U
  { name: "r32float",       bpp: 4,  st: "unfilt", stor: 1, rw: 1, f32: 1, tier1: 0, rg11: 0, depth: 0 }, // 8: R32F
  { name: "rg11b10ufloat",  bpp: 4,  st: "float",  stor: 2, rw: 0, f32: 0, tier1: 0, rg11: 1, depth: 0 }, // 9: RG11B10F
  { name: "r32uint",        bpp: 4,  st: "uint",   stor: 1, rw: 1, f32: 0, tier1: 0, rg11: 0, depth: 0 }, // 10: R32U
  { name: "rg16float",      bpp: 4,  st: "float",  stor: 2, rw: 0, f32: 0, tier1: 0, rg11: 0, depth: 0 }, // 11: RG16F
  { name: "rg16sint",       bpp: 4,  st: "sint",   stor: 2, rw: 0, f32: 0, tier1: 0, rg11: 0, depth: 0 }, // 12: RG16S
  { name: "rg32float",      bpp: 8,  st: "unfilt", stor: 1, rw: 0, f32: 1, tier1: 0, rg11: 0, depth: 0 }, // 13: RG32F
  { name: "rgba16unorm",    bpp: 8,  st: "float",  stor: 2, rw: 0, f32: 0, tier1: 1, rg11: 0, depth: 0 }, // 14: RGBA16UNORM
  { name: "depth24plus",    bpp: 0,  st: "depth",  stor: 0, rw: 0, f32: 0, tier1: 0, rg11: 0, depth: 1 }, // 15: DEPTH24PLUS
];

const tf = (b, dim = "2d", st = "float") => ({ b, dim, st });
// [hasScene, uboSize, vertVis, texSlots, sampBinding, hasVb, hasDepth] indexed by PK_0..22.
// PK 0..11 are 100% unchanged from BDGP v1.
const PIPE_CUSTOM_BASE = 256;
const PK_SPEC = [
  [1, 0,   0, [], -1, 0, 0],                                                         // 0: PK_SHAPE
  [1, 16,  1, [], -1, 1, 0],                                                         // 1: PK_TRIS
  [1, 160, 1, [tf(1), tf(3)], 2, 0, 0],                                              // 2: PK_TEX
  [1, 0,   0, [], -1, 0, 0],                                                         // 3: PK_BG
  [1, 0,   0, [], -1, 0, 0],                                                         // 4: PK_GRID
  [0, 32,  0, [tf(1)], 2, 0, 0],                                                     // 5: PK_BLUR
  [1, 32,  1, [tf(1)], 2, 0, 0],                                                     // 6: PK_BACKDROP
  [0, 64,  0, [tf(1), tf(2), tf(3)], 4, 0, 0],                                       // 7: PK_BLEND
  [0, 112, 0, [tf(1), tf(2), tf(3)], 4, 0, 0],                                       // 8: PK_FX
  [1, 32,  0, [tf(1)], 2, 0, 0],                                                     // 9: PK_ANTS
  [0, 16,  0, [tf(1), tf(2)], 3, 0, 0],                                              // 10: PK_CHANNEL
  [1, 336, 1, [], -1, 0, 0],                                                         // 11: PK_SHADER
  [0, 112, 0, [tf(1), tf(2, "3d"), tf(3)], 4, 0, 0],                                 // 12: PK_FX_3D
  [1, 160, 1, [tf(1, "2d", "uint"), tf(2, "2d", "uint"), tf(3)], -1, 0, 0],          // 13: PK_TEX_U16
  [1, 160, 1, [tf(1, "2d", "unfilterable-float"), tf(2, "2d", "unfilterable-float")], -1, 0, 0], // 14: PK_TEX_F32
  [0, 128, 0, [tf(1), tf(2), tf(3), tf(4)], 5, 0, 0],                                // 15: PK_DISPLAY
  [0, 160, 0, [tf(1), tf(2), tf(3), tf(4)], 5, 0, 0],                                // 16: PK_BLEND_EX
  [0, 64,  0, [tf(1), tf(2), tf(3)], 4, 0, 0],                                       // 17: PK_CHANNEL_EX
  [1, 48,  0, [tf(1)], 2, 0, 0],                                                     // 18: PK_ANTS_EX
  [1, 64,  1, [tf(1), tf(2)], 3, 1, 0],                                              // 19: PK_TRIS_TEX
  [0, 160, 0, [tf(1, "2d", "unfilterable-float"), tf(2, "2d", "unfilterable-float"), tf(3, "2d", "unfilterable-float"), tf(4, "2d", "unfilterable-float"), tf(5, "2d", "unfilterable-float"), tf(6, "2d", "unfilterable-float")], -1, 0, 0], // 20: PK_CMYK_BLEND
  [0, 128, 0, [tf(1), tf(2)], 3, 0, 0],                                              // 21: PK_SPOT_ACCUM
  [1, 192, 1, [tf(1), tf(2)], 3, 0, 1],                                              // 22: PK_MESH3D
];

// Fixed operand byte lengths (after the 1-byte opcode); -1 = variable, -2 = unknown.
const OP_FIXED = [
  -2,
  9,  -1, 4,  13, -1, 10, -1, 4,  32, 4,  // 1..10
  21, 0,  16, 16, 8,  26, 16, 20, 16, 18, // 11..20
  20, -1, 12, 16, 4,  32, 25, 32, -1, 0,  // 21..30
  0,  -1, 12, 12, 19, 39, 39, -1, 28, 17, // 31..40
  4,  -1, 49,                             // 41..43
];

function skipOp(cmdsU8, dv, op, pos, end) {
  if (op < 1 || op >= OP_FIXED.length) return -1;
  const fx = OP_FIXED[op];
  if (fx >= 0) return pos + fx <= end ? pos + fx : -1;
  if (op === 2) {
    if (pos + 12 > end) return -1;
    const la = dv.getUint32(pos + 8, true);
    const p2 = pos + 12 + la;
    if (p2 + 4 > end) return -1;
    const lb = dv.getUint32(p2, true);
    return p2 + 4 + lb <= end ? p2 + 4 + lb : -1;
  }
  if (op === 5) {
    if (pos + 25 > end) return -1;
    const n = dv.getUint32(pos + 21, true);
    return pos + 25 + n <= end ? pos + 25 + n : -1;
  }
  if (op === 7) {
    if (pos + 16 > end) return -1;
    const n = dv.getUint32(pos + 12, true);
    return pos + 16 + n <= end ? pos + 16 + n : -1;
  }
  if (op === 22) {
    if (pos + 34 > end) return -1;
    const n = dv.getUint32(pos + 30, true);
    return pos + 34 + n <= end ? pos + 34 + n : -1;
  }
  if (op === 29) {
    if (pos + 8 > end) return -1;
    const el = dv.getUint16(pos + 6, true);
    const p2 = pos + 8 + el;
    if (p2 + 4 > end) return -1;
    const wl = dv.getUint32(p2, true);
    return p2 + 4 + wl <= end ? p2 + 4 + wl : -1;
  }
  if (op === 32) {
    if (pos + 5 > end) return -1;
    const n = cmdsU8[pos + 4];
    const p2 = pos + 5 + n * 18;
    return p2 <= end ? p2 : -1;
  }
  if (op === 38) {
    if (pos + 2 > end) return -1;
    const n = cmdsU8[pos + 1];
    const p2 = pos + 2 + n * 5;
    return p2 <= end ? p2 : -1;
  }
  if (op === 42) {
    if (pos + 13 > end) return -1;
    const n = cmdsU8[pos + 12];
    const p2 = pos + 16 + n * 7;
    return p2 <= end ? p2 : -1;
  }
  return -1;
}

const readU64 = (dv, pos) => {
  const lo = dv.getUint32(pos, true), hi = dv.getUint32(pos + 4, true);
  return hi > 0x1fffff ? -1 : hi * 4294967296 + lo;
};

const safe = (fn) => { try { return fn(); } catch { return null; } };
const nextPow2 = (n) => { let v = 1; while (v < n) v *= 2; return v; };
const alignUp = (n, a) => Math.ceil(n / a) * a;
const asU8 = (v) => {
  if (!v) return null;
  if (v instanceof Uint8Array) return v;
  if (ArrayBuffer.isView(v)) return new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
  if (v instanceof ArrayBuffer) return new Uint8Array(v);
  if (typeof SharedArrayBuffer !== "undefined" && v instanceof SharedArrayBuffer) return new Uint8Array(v);
  return null;
};
const isHdrDisplay = () => !!(typeof globalThis !== "undefined" && safe(() => globalThis.matchMedia?.("(dynamic-range: high)")?.matches));
const makeCanvas2d = (w, h) => typeof OffscreenCanvas !== "undefined"
  ? new OffscreenCanvas(w, h)
  : Object.assign(document.createElement("canvas"), { width: w, height: h });
const makeDomCanvas2d = (w, h) => (typeof document !== "undefined" && document.createElement)
  ? Object.assign(document.createElement("canvas"), { width: w, height: h })
  : makeCanvas2d(w, h);

const cvtBuf = new ArrayBuffer(4), cvtU32 = new Uint32Array(cvtBuf), cvtF32 = new Float32Array(cvtBuf);
function f16ToF32(h) {
  const s = (h & 0x8000) << 16, e = (h >>> 10) & 0x1f, m = h & 0x03ff;
  if (e === 0) return m === 0 ? (s ? -0 : 0) : (s ? -1 : 1) * m * 5.960464477539063e-8;
  if (e === 31) return m ? NaN : (s ? -Infinity : Infinity);
  cvtU32[0] = s | ((e + 112) << 23) | (m << 13);
  return cvtF32[0];
}
function f32ToF16(v) {
  cvtF32[0] = v;
  const x = cvtU32[0], s = (x >>> 16) & 0x8000, e = (x >>> 23) & 0xff, m = x & 0x7fffff;
  if (e === 0xff) return s | 0x7c00 | (m ? 0x0200 : 0);
  const he = e - 112;
  if (he <= 0) {
    if (he < -10) return s;
    const sm = (m | 0x800000) >>> (1 - he);
    const r = (sm + 0x0fff + ((sm >>> 13) & 1)) >>> 13;
    return s | r;
  }
  if (he >= 31) return s | 0x7bff;
  const r = ((he << 10) | (m >>> 13)) + ((m & 0x1fff) > 0x1000 || ((m & 0x1fff) === 0x1000 && ((m >>> 13) & 1)) ? 1 : 0);
  return s | (r >= 0x7c00 ? 0x7bff : r);
}
function ufToF32(bits, mBits) {
  const e = bits >>> mBits, m = bits & ((1 << mBits) - 1);
  if (e === 0) return m ? m * Math.pow(2, -14 - mBits) : 0;
  if (e === 31) return m ? NaN : Infinity;
  return (1 + m / (1 << mBits)) * Math.pow(2, e - 15);
}

function decodePixelF32(src, fmt) {
  const out = new Float32Array(4);
  const dv = new DataView(src.buffer, src.byteOffset, src.byteLength);
  out[3] = 1;
  switch (fmt) {
    case 0: case 2:
      out[0] = src[0] / 255; out[1] = src[1] / 255; out[2] = src[2] / 255; out[3] = src[3] / 255; break;
    case 1: out[0] = src[0] / 255; break;
    case 3:
      out[0] = f16ToF32(dv.getUint16(0, true)); out[1] = f16ToF32(dv.getUint16(2, true));
      out[2] = f16ToF32(dv.getUint16(4, true)); out[3] = f16ToF32(dv.getUint16(6, true)); break;
    case 4:
      out[0] = dv.getFloat32(0, true); out[1] = dv.getFloat32(4, true);
      out[2] = dv.getFloat32(8, true); out[3] = dv.getFloat32(12, true); break;
    case 5: out[0] = f16ToF32(dv.getUint16(0, true)); break;
    case 6: out[0] = dv.getUint16(0, true); break;
    case 7:
      out[0] = dv.getUint16(0, true); out[1] = dv.getUint16(2, true);
      out[2] = dv.getUint16(4, true); out[3] = dv.getUint16(6, true); break;
    case 8: out[0] = dv.getFloat32(0, true); break;
    case 9: {
      const u = dv.getUint32(0, true);
      out[0] = ufToF32(u & 0x7ff, 6); out[1] = ufToF32((u >>> 11) & 0x7ff, 6); out[2] = ufToF32((u >>> 22) & 0x3ff, 5);
      break;
    }
    case 10: out[0] = dv.getUint32(0, true); break;
    case 11: out[0] = f16ToF32(dv.getUint16(0, true)); out[1] = f16ToF32(dv.getUint16(2, true)); break;
    case 12: out[0] = dv.getInt16(0, true); out[1] = dv.getInt16(2, true); break;
    case 13: out[0] = dv.getFloat32(0, true); out[1] = dv.getFloat32(4, true); break;
    case 14:
      out[0] = dv.getUint16(0, true) / 65535; out[1] = dv.getUint16(2, true) / 65535;
      out[2] = dv.getUint16(4, true) / 65535; out[3] = dv.getUint16(6, true) / 65535; break;
  }
  return new Uint8Array(out.buffer);
}

function unpremulRawInPlace(u8, fmt) {
  if (fmt === 0 || fmt === 2) {
    for (let i = 0; i < u8.length; i += 4) {
      const a = u8[i + 3];
      if (a === 255) continue;
      if (!a) { u8[i] = u8[i + 1] = u8[i + 2] = 0; continue; }
      const k = 255 / a;
      u8[i] = Math.min(255, Math.round(u8[i] * k));
      u8[i + 1] = Math.min(255, Math.round(u8[i + 1] * k));
      u8[i + 2] = Math.min(255, Math.round(u8[i + 2] * k));
    }
  } else if (fmt === 3) {
    const v = new Uint16Array(u8.buffer, u8.byteOffset, u8.byteLength >>> 1);
    for (let i = 0; i < v.length; i += 4) {
      const a = f16ToF32(v[i + 3]);
      if (!(a > 0)) { v[i] = v[i + 1] = v[i + 2] = 0; continue; }
      if (a === 1) continue;
      const k = 1 / a;
      for (let c = 0; c < 3; c++) {
        const x = f16ToF32(v[i + c]) * k;
        v[i + c] = f32ToF16(Number.isFinite(x) ? Math.max(-65504, Math.min(65504, x)) : 0);
      }
    }
  } else if (fmt === 4) {
    const v = new Float32Array(u8.buffer, u8.byteOffset, u8.byteLength >>> 2);
    for (let i = 0; i < v.length; i += 4) {
      const a = v[i + 3];
      if (!(a > 0)) { v[i] = v[i + 1] = v[i + 2] = 0; continue; }
      if (a === 1) continue;
      const k = 1 / a;
      v[i] *= k; v[i + 1] *= k; v[i + 2] *= k;
    }
  } else if (fmt === 7 || fmt === 14) {
    const v = new Uint16Array(u8.buffer, u8.byteOffset, u8.byteLength >>> 1);
    for (let i = 0; i < v.length; i += 4) {
      const a = v[i + 3];
      if (a === 65535) continue;
      if (!a) { v[i] = v[i + 1] = v[i + 2] = 0; continue; }
      const k = 65535 / a;
      v[i] = Math.min(65535, Math.round(v[i] * k));
      v[i + 1] = Math.min(65535, Math.round(v[i + 1] * k));
      v[i + 2] = Math.min(65535, Math.round(v[i + 2] * k));
    }
  }
}

function unpremulRows(src, srcBpr, w, h) {
  const dst = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0, si = y * srcBpr, di = y * w * 4; x < w; x++, si += 4, di += 4) {
      const a = src[si + 3];
      if (!a) continue;
      const k = a === 255 ? 1 : 255 / a;
      dst[di] = Math.round(src[si] * k);
      dst[di + 1] = Math.round(src[si + 1] * k);
      dst[di + 2] = Math.round(src[si + 2] * k);
      dst[di + 3] = a;
    }
  }
  return dst;
}

function calcTexBytes(w, h, d, dim, mips, bpp) {
  const pxB = bpp || 4;
  let total = 0, mw = w, mh = h, md = d;
  for (let m = 0; m < mips; m++) {
    total += mw * mh * md * pxB;
    mw = Math.max(1, mw >>> 1);
    mh = Math.max(1, mh >>> 1);
    if (dim === 1) md = Math.max(1, md >>> 1);
  }
  return total;
}

async function encodeBlob(rgba, w, h, mime, quality, cs) {
  const c = makeCanvas2d(w, h), opts = cs === "display-p3" ? { colorSpace: cs } : null;
  const c2d = (opts && safe(() => c.getContext("2d", opts))) || c.getContext("2d");
  if (!c2d) throw new Error("bd-rhi-webgpu: 2D context unavailable for export");
  c2d.putImageData((opts && safe(() => new ImageData(rgba, w, h, opts))) || new ImageData(rgba, w, h), 0, 0);
  if (mime === "image/jpeg") { c2d.globalCompositeOperation = "destination-over"; c2d.fillStyle = "#fff"; c2d.fillRect(0, 0, w, h); }
  if (typeof c.convertToBlob === "function") return c.convertToBlob({ type: mime, quality });
  return new Promise((res, rej) => c.toBlob((b) => (b ? res(b) : rej(new Error(`export failed (${mime})`))), mime, quality));
}

function isLinuxDesktop() {
  if (typeof navigator === "undefined") return false;
  const plat = navigator.userAgentData?.platform || "";
  const ua = navigator.userAgent || "";
  return (plat === "Linux" || /Linux/i.test(ua)) && !/Android/i.test(ua);
}

const within = (p, ms, late) => {
  let t = 0;
  return Promise.race([p, new Promise((r) => { t = setTimeout(() => r(late), ms); })]).finally(() => clearTimeout(t));
};

// Some Linux Chrome configurations can't show a WebGPU canvas. When WebGPU runs on another GPU than
// the one drawing the window (hybrid laptops), or the shared image's layout disagrees, the canvas
// texture is invalid or the device is lost, and the canvas stays blank. Others silently scramble
// swapchain tiles across the SharedImage boundary with no WebGPU error.
// Returns "" when the canvas works or the check can't tell, else what went wrong.
async function checkCanvasInterop(device) {
  if (!isLinuxDesktop() || typeof GPUTextureUsage === "undefined") return "";
  const format = navigator.gpu.getPreferredCanvasFormat().replace(/-srgb$/, "");
  if (format !== "rgba8unorm" && format !== "bgra8unorm") return "";
  const w = 512, h = 256, bgra = format === "bgra8unorm";
  const TU = GPUTextureUsage;
  const srcCanvas = makeDomCanvas2d(w, h), dstCanvas = makeDomCanvas2d(w, h);
  // Only Chromium is known to fail this way; elsewhere an unclear result still keeps WebGPU.
  const strict = !!navigator.userAgentData || /Chrom(e|ium)\//.test(navigator.userAgent || "");
  let gpuCtx = null, scoped = 0, rb = null, gone = null, gpuSide = strict;
  device.lost?.then((info) => { gone = info; }).catch(() => {});
  const configure = (usage) => {
    const base = { device, format, usage, alphaMode: "premultiplied" };
    return safe(() => { gpuCtx.configure({ ...base, colorSpace: "srgb" }); return 1; })
      || safe(() => { gpuCtx.configure({ ...base, alphaMode: "opaque" }); return 1; });
  };
  const scope = () => { device.pushErrorScope("internal"); device.pushErrorScope("validation"); scoped = 2; };
  const unscoped = async () => {
    scoped = 0;
    const [v, i] = await Promise.all([device.popErrorScope().catch(() => null), device.popErrorScope().catch(() => null)]);
    return v || i;
  };
  const why = (e) => strict ? String(e?.message || e || "unknown error").split("\n")[0].slice(0, 160) : "";
  try {
    gpuCtx = safe(() => srcCanvas.getContext("webgpu"));
    if (!gpuCtx) return "";

    // Clear and read back one pixel on the GPU, at the size the editor will draw at.
    if (strict) {
      const dpr = globalThis.devicePixelRatio || 1, lim = Math.min(device.limits?.maxTextureDimension2D || 8192, 8192);
      const fit = (v, d) => Math.max(1, Math.min(lim, Math.round((v || d) * dpr)));
      srcCanvas.width = fit(globalThis.innerWidth, 1280); srcCanvas.height = fit(globalThis.innerHeight, 720);
      if (!configure(TU.RENDER_ATTACHMENT | TU.COPY_SRC)) return "";
      rb = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      scope();
      {
        const tex = gpuCtx.getCurrentTexture(), enc = device.createCommandEncoder();
        enc.beginRenderPass({ colorAttachments: [{ view: tex.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0.2, g: 0.4, b: 0.6, a: 1 } }] }).end();
        enc.copyTextureToBuffer({ texture: tex }, { buffer: rb, bytesPerRow: 256 }, [1, 1, 1]);
        device.queue.submit([enc.finish()]);
      }
      const mapped = rb.mapAsync(GPUMapMode.READ).then(() => "ok", (e) => e || "map failed");
      const err = await within(unscoped(), 3000, null);
      if (err) return why(err);
      const got = await within(mapped, 3000, "late");
      if (gone) return why(gone.message || "device lost");
      if (got === "late") return "";
      if (got !== "ok") return why(got);
      const px = new Uint8Array(rb.getMappedRange(0, 4));
      const seen = [px[bgra ? 2 : 0], px[1], px[bgra ? 0 : 2]];
      rb.unmap();
      if (Math.abs(seen[0] - 51) > 16 || Math.abs(seen[1] - 102) > 16 || Math.abs(seen[2] - 153) > 16) return `canvas read back ${seen.join(",")}`;
    }

    // Then read a position-unique pattern back through a 2D canvas, the way the compositor sees it.
    srcCanvas.width = w; srcCanvas.height = h;
    if (!configure(TU.RENDER_ATTACHMENT | TU.COPY_DST)) return "";
    gpuSide = false;
    const c2d = safe(() => dstCanvas.getContext("2d", { colorSpace: "srgb" })) || safe(() => dstCanvas.getContext("2d"));
    if (!c2d) return "";

    const pattern = new Uint8Array(w * h * 4);
    for (let y = 0, i = 0; y < h; y++) {
      for (let x = 0; x < w; x++, i += 4) {
        const r = x >> 1, g = y;
        const b = ((x >> 4) * 53 + (y >> 4) * 97 + (x & 15) * 11 + (y & 15) * 7) & 255;
        pattern[i] = bgra ? b : r;
        pattern[i + 1] = g;
        pattern[i + 2] = bgra ? r : b;
        pattern[i + 3] = 255;
      }
    }

    const writeAndSample = () => {
      const tex = gpuCtx.getCurrentTexture();
      device.queue.writeTexture({ texture: tex }, pattern, { bytesPerRow: w * 4, rowsPerImage: h }, [w, h, 1]);
      const enc = device.createCommandEncoder();
      enc.beginRenderPass({ colorAttachments: [{ view: tex.createView(), loadOp: "load", storeOp: "store" }] }).end();
      device.queue.submit([enc.finish()]);
      c2d.clearRect(0, 0, w, h);
      c2d.drawImage(srcCanvas, 0, 0);
      return c2d.getImageData(0, 0, w, h).data;
    };

    const score = (px) => {
      let opaque = 0, bad = 0, varied = 0, first = -1;
      // Strides coprime to power-of-two tile sizes so swaps at any tile scale are caught.
      for (let y = 2; y < h; y += 5) {
        for (let x = 3; x < w; x += 7) {
          const i = (y * w + x) * 4;
          if (px[i + 3] < 128) continue;
          opaque++;
          const pr = px[i], pg = px[i + 1], pb = px[i + 2];
          if (first < 0) first = i;
          else if (Math.abs(pr - px[first]) > 16 || Math.abs(pg - px[first + 1]) > 16 || Math.abs(pb - px[first + 2]) > 16) varied++;
          const er = x >> 1, eg = y;
          const eb = ((x >> 4) * 53 + (y >> 4) * 97 + (x & 15) * 11 + (y & 15) * 7) & 255;
          if (Math.abs(pr - er) > 16 || Math.abs(pg - eg) > 16 || Math.abs(pb - eb) > 16) bad++;
        }
      }
      return { opaque, bad, blank: varied === 0 };
    };

    scope();
    let res = score(writeAndSample());
    const err2 = await within(unscoped(), 3000, null);
    if (err2) return why(err2);
    if (gone) return why(gone.message || "device lost");
    if (res.blank) {
      await within(device.queue.onSubmittedWorkDone().catch(() => {}), 500, null);
      res = score(writeAndSample());
    }
    if (res.blank) {
      // A browser that hides canvas pixels for privacy hides a plain 2D fill too.
      c2d.fillStyle = "rgb(51,102,153)";
      c2d.fillRect(0, 0, 8, 8);
      const k = c2d.getImageData(2, 2, 1, 1).data;
      const honest = k[3] > 128 && Math.abs(k[0] - 51) <= 16 && Math.abs(k[1] - 102) <= 16 && Math.abs(k[2] - 153) <= 16;
      return honest ? why("canvas came back blank") : "";
    }
    return res.bad <= res.opaque * 0.02 ? "" : "canvas readback mismatch";
  } catch (e) {
    return gpuSide || gone ? why(e) : "";
  } finally {
    while (scoped-- > 0) device.popErrorScope().catch(() => {});
    if (rb) safe(() => rb.destroy());
    if (gpuCtx) safe(() => gpuCtx.unconfigure());
    srcCanvas.width = srcCanvas.height = 0;
    dstCanvas.width = dstCanvas.height = 0;
  }
}

function probeHdrSwapchain(device) {
  if (!isHdrDisplay()) return false;
  if (typeof OffscreenCanvas === "undefined" && (typeof document === "undefined" || !document.createElement)) return false;
  const cv = safe(() => makeCanvas2d(1, 1));
  const pctx = cv && safe(() => cv.getContext("webgpu"));
  if (!pctx) return false;
  let ok = false;
  try {
    for (const cs of ["display-p3", "srgb"]) {
      const configured = safe(() => {
        pctx.configure({ device, format: "rgba16float", alphaMode: "opaque", colorSpace: cs, toneMapping: { mode: "extended" } });
        return 1;
      });
      if (configured) {
        ok = safe(() => pctx.getConfiguration?.()?.toneMapping?.mode) === "extended";
        break;
      }
    }
  } finally {
    safe(() => pctx.unconfigure?.());
    if (cv) { cv.width = 0; cv.height = 0; }
  }
  return ok;
}

const adapterKey = (a) => {
  const i = a?.info || {};
  return [i.vendor, i.architecture, i.device, i.description, i.subgroupMinSize, i.subgroupMaxSize, a?.limits?.maxBufferSize, a?.features?.size].join("|");
};

export async function probeWebGpu() {
  if (typeof navigator === "undefined" || !navigator.gpu) return null;
  const first = await openWebGpu("high-performance");
  if (!first) return null;
  const bad = await checkCanvasInterop(first.device);
  if (!bad) return first;
  safe(() => first.device.destroy());
  // On a laptop with two GPUs the other one is often the one drawing the window.
  const second = await openWebGpu("low-power", adapterKey(first.adapter));
  if (second) {
    if (!(await checkCanvasInterop(second.device))) return second;
    safe(() => second.device.destroy());
  }
  console.warn(`bd-rhi-webgpu: WebGPU canvas unusable on Linux (${bad}); falling back to WebGL2`);
  return null;
}

async function openWebGpu(powerPreference, skipKey = "") {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference }).catch(() => null);
  if (!adapter || (skipKey && adapterKey(adapter) === skipKey)) return null;
  const al = adapter.limits || {}, requiredLimits = {};
  for (const [k, cap] of LIMIT_CAPS) {
    if (typeof al[k] === "number" && al[k] > 0) requiredLimits[k] = Math.min(al[k], cap);
  }
  const requiredFeatures = [];
  if (adapter.features && typeof adapter.features.has === "function") {
    for (const [name] of OPT_FEATURES) if (adapter.features.has(name)) requiredFeatures.push(name);
  }
  const label = "bd-rhi-webgpu";
  const tryReq = (desc) => adapter.requestDevice(desc).catch(() => null);
  let device = await tryReq({ label, requiredFeatures, requiredLimits });
  if (!device && requiredFeatures.length) device = await tryReq({ label, requiredLimits });
  if (!device && requiredFeatures.length) device = await tryReq({ label, requiredFeatures });
  if (!device) device = await tryReq({ label });
  if (!device) return null;
  return { adapter, device };
}

export async function createWebGpuRhi(
  canvas,
  {
    bitmaps,
    hostBuffers,
    onShaderError,
    onPipelineReady,
    onReadPixel,
    onReadback,
    onExport,
    onExportError,
    onLost,
    onRestored,
    onUnrecoverableLoss,
    onCapsChange,
    onError,
    preloaded,
    autoRecover = true,
  } = {},
) {
  if (!canvas || typeof navigator === "undefined" || !navigator.gpu) return null;
  const got = preloaded ? await Promise.resolve(preloaded).catch(() => null) : await probeWebGpu();
  const ctx = got?.device && safe(() => canvas.getContext("webgpu"));
  if (!ctx) { if (got?.device) safe(() => got.device.destroy()); return null; }

  const BU = GPUBufferUsage, TU = GPUTextureUsage;
  const FS = GPUShaderStage.FRAGMENT, VFS = GPUShaderStage.VERTEX | FS, CS = GPUShaderStage.COMPUTE;
  const prefSwapFormat = navigator.gpu.getPreferredCanvasFormat().replace(/-srgb$/, "");
  const hostBufs = hostBuffers || new Map();

  let adapter = null, device = null, queue = null;
  let maxTexDim = 8192, maxTexDim3D = 2048, maxArrayLayers = 256;
  let maxBufSize = 268435456, maxStorage = 134217728;
  let maxWgPerDim = 65535, maxWgStorage = 16384, maxWgInvoc = 256;
  let maxStorBufs = 8, maxStorTexs = 4, minUboAlign = 256, minStorAlign = 256;
  let hasF32Filt = false, hasF32Blend = false, hasRg11b10 = false, hasTier1 = false;
  let baseFeatures = 0, hdrSupported = false;
  let swapFormat = prefSwapFormat, curToneMap = "standard";
  let canvasCs = "srgb", uploadCs = "srgb", wantCsId = 0, wantSwapFmtId = 0, wantToneMapId = 0, lastHdrDisplay = false;
  let alphaMode = "premultiplied", noP3 = false;
  let destroyed = false, lost = false, recovering = false, recoverAttempts = 0, devEpoch = 0;
  const MAX_RECOVER_ATTEMPTS = 3;

  let samplers = [], compSampler = null, dummyTexs = [], dummies = null, dummyView = null;
  let sceneBgl = null, sceneOnlyPl = null, pkLayouts = [];
  let bufs = [], uboCap = 65536, uboBuf = null, C2D_STAGE_MAX = 2048;
  let sceneBg = null, texBytes = 0, dynBufBytes = 0, nextGen = 0, warmTimer = 0, warmBusy = false;
  let c2dCanvas = null, c2dCtx = null, c2dBigCanvas = null, c2dBigCtx = null;
  let c2dStageTex = null, c2dStageW = 0, c2dStageH = 0;
  const c2dBatch = [], c2dBatchIds = new Set();
  const bgCache = new Map(), texs = new Map(), dynBufs = new Map();
  const pipes = new Map(), pipeGen = new Map(), pendingPipes = new Map(), validatingPipes = new Map(), modCache = new Map();
  const computeLayouts = new Map(), computePipes = new Map(), computePipeGen = new Map();
  const pendingReadbacks = new Map(), pendingV1Pixels = new Map();
  const retiring = new Set(), opQueue = [];
  let draining = false, awaitingItem = null, submitChecks = null;
  const dynOff = new Uint32Array(1), tailPad = new Uint8Array(4);
  const exTid = new Uint32Array(6), exMip = new Uint8Array(6), exLayer = new Uint16Array(6);

  // Per-submit encoder state; flushed before queue writes to any already-referenced resource.
  let enc = null, pass = null, cpass = null, hasRec = false, usedSwap = false;
  let curPipe = null, boundPipe = null, lastSceneOff = -1, curCompPipe = null, compBound = false;
  let curW = 0, curH = 0, vbBound = false, ibBound = false;
  const usedTex = new Set(), usedBuf = new Set(), deferred = [];

  const report = (e) => onError && safe(() => onError(e instanceof Error ? e : new Error(String(e?.message || e))));
  const onUncaptured = (ev) => { if (!destroyed && !lost) report(ev?.error?.message || "WebGPU uncaptured error"); };
  const closeBmp = (id) => { const b = bitmaps?.get(id); if (b) { safe(() => b.close?.()); bitmaps.delete(id); } };

  let warmReadyAt = 0, warmIsIdle = false;
  const ric = (fn) => {
    warmIsIdle = false;
    const wait = warmReadyAt ? Math.max(40, warmReadyAt - performance.now()) : ((warmReadyAt = performance.now() + 400), 400);
    return setTimeout(() => {
      warmTimer = 0;
      if (destroyed || lost) return;
      if (typeof requestIdleCallback === "function") { warmIsIdle = true; warmTimer = requestIdleCallback(fn, { timeout: 2000 }); }
      else fn();
    }, wait);
  };
  const cic = (id) => { if (warmIsIdle) { warmIsIdle = false; cancelIdleCallback(id); } else clearTimeout(id); };

  function getCaps() {
    return {
      features: (baseFeatures | (hdrSupported ? GPU_CAP.HDR_SWAPCHAIN : 0)) >>> 0,
      maxTexDim,
      maxTexDim3D,
      maxArrayLayers,
      maxBufSize,
      maxStorage,
      maxComputeWorkgroupsPerDimension: maxWgPerDim,
      maxComputeWorkgroupStorageSize: maxWgStorage,
      maxComputeInvocationsPerWorkgroup: maxWgInvoc,
      maxStorageBuffersPerShaderStage: maxStorBufs,
      maxStorageTexturesPerShaderStage: maxStorTexs,
      swapFormat,
      canvasCs,
      uploadCs,
      toneMapping: curToneMap,
    };
  }

  // ---- Exactly-once readback tracking (ops 27, 28, 35) ----
  function registerReadback(reqId, kind, fmt, w, h, flags, jobId) {
    if (pendingReadbacks.has(reqId)) {
      report(`bd-rhi-webgpu: duplicate in-flight readback req_id ${reqId}`);
      return null;
    }
    const rec = { reqId, kind, fmt, w, h, flags, jobId, rb: null, done: false };
    pendingReadbacks.set(reqId, rec);
    return rec;
  }

  function settleReadback(rec, status, bytes, error = "") {
    if (!rec || rec.done) return;
    rec.done = true;
    if (pendingReadbacks.get(rec.reqId) === rec) pendingReadbacks.delete(rec.reqId);
    if (rec.rb) { const b = rec.rb; rec.rb = null; safe(() => b.destroy()); }
    const out = bytes instanceof Uint8Array ? bytes : new Uint8Array(0);
    safe(() => onReadback?.({
      reqId: rec.reqId,
      kind: rec.kind,
      fmt: rec.fmt,
      status,
      w: status === RB_STATUS.OK ? rec.w : 0,
      h: status === RB_STATUS.OK ? rec.h : 0,
      bytes: out,
      flags: rec.flags,
      jobId: rec.jobId,
      error: error || "",
    }));
  }

  function failReadbackAsync(reqId, kind, fmt, flags, jobId, status, msg) {
    if (msg) report(msg);
    const rec = registerReadback(reqId, kind, fmt, 0, 0, flags, jobId);
    if (!rec) return;
    queueMicrotask(() => settleReadback(rec, status, null, msg));
  }

  function failReadbacksInFrame(cmdsU8, dv, opCnt, end, status, msg, sync = false) {
    let pos = 16;
    for (let i = 0; i < opCnt && pos < end; i++) {
      const op = cmdsU8[pos++];
      const next = skipOp(cmdsU8, dv, op, pos, end);
      if (next < 0) break;
      if (op === 20) {
        if (status !== RB_STATUS.DESTROYED) failExport(dv.getUint32(pos + 14, true), new Error(msg));
      } else if (op === 27) {
        const flags = cmdsU8[pos + 16], jobId = dv.getUint32(pos + 17, true), reqId = dv.getUint32(pos + 21, true);
        const rec = registerReadback(reqId, RB_KIND.BUF, 0, 0, 0, flags, jobId);
        if (rec) { if (sync) settleReadback(rec, status, null, msg); else queueMicrotask(() => settleReadback(rec, status, null, msg)); }
      } else if (op === 28) {
        const flags = cmdsU8[pos + 23], jobId = dv.getUint32(pos + 24, true), reqId = dv.getUint32(pos + 28, true);
        const rec = registerReadback(reqId, RB_KIND.TEX, 0, 0, 0, flags, jobId);
        if (rec) { if (sync) settleReadback(rec, status, null, msg); else queueMicrotask(() => settleReadback(rec, status, null, msg)); }
      } else if (op === 35) {
        const reqId = dv.getUint32(pos + 15, true);
        const rec = registerReadback(reqId, RB_KIND.PIXEL_F32, 4, 0, 0, 0, 0);
        if (rec) { if (sync) settleReadback(rec, status, null, msg); else queueMicrotask(() => settleReadback(rec, status, null, msg)); }
      }
      pos = next;
    }
  }

  function failAllPendingReadbacks(status, msg) {
    const list = Array.from(pendingReadbacks.values());
    for (const rec of list) settleReadback(rec, status, null, msg);
    const v1List = Array.from(pendingV1Pixels.values());
    pendingV1Pixels.clear();
    for (const r of v1List) {
      if (r.done) continue;
      r.done = true;
      if (r.rb) safe(() => r.rb.destroy());
      if (status !== RB_STATUS.DESTROYED) safe(() => onReadPixel?.(r.reqId, 0, 0, 0, 0));
    }
    if (awaitingItem) {
      const item = awaitingItem; awaitingItem = null;
      if (item.k === "sub") {
        const dv = new DataView(item.cmds.buffer, item.cmds.byteOffset, item.cmds.byteLength);
        const opCnt = dv.getUint32(8, true), end = Math.min(item.cmds.byteLength, 16 + dv.getUint32(12, true));
        failReadbacksInFrame(item.cmds, dv, opCnt, end, status, msg, true);
      }
    }
    if (opQueue.length) {
      const queued = opQueue.splice(0);
      for (const item of queued) {
        if (item.k !== "sub") continue;
        const dv = new DataView(item.cmds.buffer, item.cmds.byteOffset, item.cmds.byteLength);
        const opCnt = dv.getUint32(8, true), end = Math.min(item.cmds.byteLength, 16 + dv.getUint32(12, true));
        failReadbacksInFrame(item.cmds, dv, opCnt, end, status, msg, true);
      }
    }
  }

  // ---- Pipeline target & swapchain management ----
  function resolveTargetFormats(target, blend) {
    let formats;
    switch (target) {
      case 0: formats = ["rgba8unorm"]; break;
      case 1: formats = [swapFormat]; break;
      case 2: formats = ["rgba16float"]; break;
      case 3:
        if (blend === 1 && !hasF32Blend) return { err: "RGBA32F blend requires float32-blendable" };
        formats = ["rgba32float"]; break;
      case 4: formats = ["r16float"]; break;
      case 5:
        if (blend === 1 && !hasF32Blend) return { err: "R32F blend requires float32-blendable" };
        formats = ["r32float"]; break;
      case 6:
        if (!hasRg11b10) return { err: "RG11B10F target requires rg11b10ufloat-renderable" };
        formats = ["rg11b10ufloat"]; break;
      case 7: formats = ["rgba16float", "r16float"]; break;
      default: return { err: `unknown RHI_TARGET ${target}` };
    }
    return { formats };
  }

  function invalidateSwapchainPipelines() {
    const newFormats = [swapFormat];
    if (curPipe?.target === 1) curPipe = null;
    if (boundPipe?.target === 1) boundPipe = null;
    const toRebuild = [];
    for (const [id, rec] of pipes) {
      if (rec.target === 1 && rec.formats[0] !== swapFormat) toRebuild.push([id, rec]);
    }
    for (const [id, rec] of toRebuild) {
      pipes.delete(id);
      const gen = ++nextGen;
      pipeGen.set(id, gen);
      if (id < PIPE_CUSTOM_BASE) pendingPipes.set(id, { kind: rec.kind, lay: rec.lay, blend: rec.blend, target: 1, formats: newFormats, wgsl: rec.wgsl, gen });
      else startCustomCompile(id, rec.kind, rec.lay, rec.blend, 1, newFormats, rec.wgsl, gen);
    }
    for (const [id, rec] of pendingPipes) {
      if (rec.target === 1 && rec.formats[0] !== swapFormat) {
        rec.formats = newFormats;
        rec.gen = ++nextGen;
        pipeGen.set(id, rec.gen);
      }
    }
    const valRebuild = [];
    for (const [id, rec] of validatingPipes) {
      if (rec.target === 1 && rec.formats[0] !== swapFormat) valRebuild.push([id, rec]);
    }
    for (const [id, rec] of valRebuild) {
      const gen = ++nextGen;
      pipeGen.set(id, gen);
      startCustomCompile(id, rec.kind, rec.lay, rec.blend, 1, newFormats, rec.wgsl, gen);
    }
  }

  function tryCtxConfigure(format, cs, tm, am) {
    const withTm = { device, format, alphaMode: am, colorSpace: cs, toneMapping: { mode: tm } };
    let ok = !!safe(() => { ctx.configure(withTm); return 1; });
    if (!ok && tm === "standard") {
      ok = !!safe(() => { ctx.configure({ device, format, alphaMode: am, colorSpace: cs }); return 1; });
    }
    if (!ok && tm === "standard" && cs === "srgb") {
      ok = !!safe(() => { ctx.configure({ device, format, alphaMode: am }); return 1; });
    }
    if (!ok) return null;
    const cfg = safe(() => ctx.getConfiguration?.());
    const effTm = tm === "extended" ? (cfg?.toneMapping?.mode === "extended" ? "extended" : "standard") : "standard";
    const effCs = typeof cfg?.colorSpace === "string" ? cfg.colorSpace : cs;
    return { format, cs: effCs, tm: effTm, am };
  }

  function configureSwapEx(csId, swapFmtId, toneMapId, notify = true) {
    const prevFmt = swapFormat, prevCs = canvasCs, prevUp = uploadCs, prevTm = curToneMap, prevHdr = hdrSupported;
    wantCsId = csId <= 3 ? csId : 0;
    wantSwapFmtId = swapFmtId === 1 ? 1 : 0;
    wantToneMapId = toneMapId === 1 ? 1 : 0;
    lastHdrDisplay = isHdrDisplay();

    const wantP3 = (wantCsId === 1 || wantCsId === 3) && !noP3;
    const wantLinear = wantCsId === 2 || wantCsId === 3;
    const fmtList = wantSwapFmtId === 1 ? ["rgba16float", prefSwapFormat] : [prefSwapFormat];
    const amList = alphaMode === "opaque" ? ["opaque"] : [alphaMode, "opaque"];
    let chosen = null;

    for (const fmt of fmtList) {
      const csList = [];
      if (wantLinear && fmt === "rgba16float") csList.push(wantP3 ? "display-p3-linear" : "srgb-linear");
      if (wantP3) csList.push("display-p3");
      csList.push("srgb");
      const wantExt = wantToneMapId === 1 && fmt === "rgba16float" && isHdrDisplay();
      const tmList = wantExt ? ["extended", "standard"] : ["standard"];
      for (const am of amList) {
        for (const cs of csList) {
          for (const tm of tmList) {
            const res = tryCtxConfigure(fmt, cs, tm, am);
            if (!res) continue;
            if (tm === "extended" && res.tm !== "extended") {
              hdrSupported = false;
              continue;
            }
            if (tm === "extended" && res.tm === "extended") hdrSupported = true;
            chosen = res;
            break;
          }
          if (chosen) break;
        }
        if (chosen) break;
      }
      if (chosen) break;
    }
    if (!chosen) return false;
    if (wantP3 && chosen.cs === "srgb" && !wantLinear && wantSwapFmtId === 0) noP3 = true;
    swapFormat = chosen.format;
    canvasCs = chosen.cs;
    // Keep uploadCs non-linear ("srgb" | "display-p3") so copyExternalImageToTexture and 8-bit exports
    // never receive a "-linear" canvas color space (A-m35).
    uploadCs = (chosen.cs === "display-p3" || chosen.cs === "display-p3-linear") ? "display-p3" : "srgb";
    curToneMap = chosen.tm;
    alphaMode = chosen.am;
    if (swapFormat !== prevFmt) invalidateSwapchainPipelines();
    if (notify && (swapFormat !== prevFmt || canvasCs !== prevCs || uploadCs !== prevUp || curToneMap !== prevTm || hdrSupported !== prevHdr)) {
      safe(() => onCapsChange?.(getCaps()));
    }
    return true;
  }

  function makeDummy(format, dimension, viewDim, initBytes) {
    const tex = device.createTexture({ size: [1, 1, 1], dimension, format, usage: TU.TEXTURE_BINDING | TU.COPY_DST });
    queue.writeTexture({ texture: tex }, new Uint8Array(initBytes), { bytesPerRow: initBytes, rowsPerImage: 1 }, [1, 1, 1]);
    dummyTexs.push(tex);
    return viewDim === "2d-array"
      ? tex.createView({ dimension: "2d-array", baseArrayLayer: 0, arrayLayerCount: 1 })
      : tex.createView({ dimension: viewDim });
  }

  function pickDummy(dim, st) {
    if (dim === "3d") return dummies.d3dF;
    if (dim === "2d-array") return dummies.d2dArrF;
    if (st === "uint") return dummies.d2dU;
    if (st === "sint") return dummies.d2dS;
    if (st === "unfilterable-float") return dummies.d2dUnfilt;
    return dummies.d2dF;
  }

  function initDeviceResources(newAdapter, newDevice) {
    adapter = newAdapter;
    device = newDevice;
    queue = device.queue;
    devEpoch++;
    const lim = device.limits || {};
    maxTexDim = lim.maxTextureDimension2D || 8192;
    maxTexDim3D = lim.maxTextureDimension3D || 2048;
    maxArrayLayers = lim.maxTextureArrayLayers || 256;
    maxBufSize = lim.maxBufferSize || 268435456;
    maxStorage = Math.min(maxBufSize, lim.maxStorageBufferBindingSize || 134217728);
    maxWgPerDim = lim.maxComputeWorkgroupsPerDimension || 65535;
    maxWgStorage = lim.maxComputeWorkgroupStorageSize || 16384;
    maxWgInvoc = lim.maxComputeInvocationsPerWorkgroup || 256;
    maxStorBufs = lim.maxStorageBuffersPerShaderStage || 8;
    maxStorTexs = lim.maxStorageTexturesPerShaderStage || 4;
    minUboAlign = lim.minUniformBufferOffsetAlignment || 256;
    minStorAlign = lim.minStorageBufferOffsetAlignment || 256;
    C2D_STAGE_MAX = Math.min(maxTexDim, 2048);

    const df = device.features;
    const hasFeat = (n) => !!(df && typeof df.has === "function" && df.has(n));
    baseFeatures = GPU_CAP.HAS_COMPUTE;
    for (const [name, bit] of OPT_FEATURES) if (hasFeat(name)) baseFeatures |= bit;
    if (adapter?.info?.isFallbackAdapter || adapter?.isFallbackAdapter) baseFeatures |= GPU_CAP.IS_FALLBACK_ADAPTER;
    hasF32Filt = !!(baseFeatures & GPU_CAP.FLOAT32_FILTERABLE);
    hasF32Blend = !!(baseFeatures & GPU_CAP.FLOAT32_BLENDABLE);
    hasRg11b10 = !!(baseFeatures & GPU_CAP.RG11B10UFLOAT_RENDERABLE);
    hasTier1 = !!(baseFeatures & GPU_CAP.TEXTURE_FORMATS_TIER1);
    hdrSupported = probeHdrSwapchain(device);

    samplers = [["linear", "clamp-to-edge"], ["nearest", "clamp-to-edge"], ["linear", "repeat"], ["nearest", "repeat"]]
      .map(([f, w]) => device.createSampler({ minFilter: f, magFilter: f, addressModeU: w, addressModeV: w, addressModeW: w }));

    dummyTexs = [];
    dummies = {
      d2dF: makeDummy("rgba8unorm", "2d", "2d", 4),
      d2dUnfilt: makeDummy("r32float", "2d", "2d", 4),
      d2dU: makeDummy("rgba16uint", "2d", "2d", 8),
      d2dS: makeDummy("rg16sint", "2d", "2d", 4),
      d3dF: makeDummy("rgba16float", "3d", "3d", 8),
      d2dArrF: makeDummy("rgba16float", "2d", "2d-array", 8),
    };
    dummyView = dummies.d2dF;

    const roBuf = (binding, visibility) => ({ binding, visibility, buffer: { type: "read-only-storage", minBindingSize: 16 } });
    sceneBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: VFS, buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: UBO_FRAME } },
        roBuf(1, VFS), roBuf(2, FS), roBuf(3, FS),
      ],
    });
    sceneOnlyPl = device.createPipelineLayout({ bindGroupLayouts: [sceneBgl] });
    pkLayouts = PK_SPEC.map(([hasScene, uboSize, vertVis, texSlots, sampBind, hasVb, hasDepth]) => {
      if (!uboSize) return { hasScene, uboSize, texSlots, sampBind, hasVb, hasDepth, bgl: null, pl: sceneOnlyPl, noTexBg: null };
      const entries = [{
        binding: 0, visibility: vertVis ? VFS : FS,
        buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: uboSize },
      }];
      for (const s of texSlots) {
        entries.push({ binding: s.b, visibility: FS, texture: { sampleType: s.st, viewDimension: s.dim } });
      }
      if (sampBind >= 0) entries.push({ binding: sampBind, visibility: FS, sampler: { type: "filtering" } });
      const bgl = device.createBindGroupLayout({ entries });
      const pl = device.createPipelineLayout({ bindGroupLayouts: hasScene ? [sceneBgl, bgl] : [bgl] });
      return { hasScene, uboSize, texSlots, sampBind, hasVb, hasDepth, bgl, pl, noTexBg: null };
    });

    bufs = [BU.STORAGE, BU.STORAGE, BU.STORAGE, BU.VERTEX, BU.INDEX].map((u) => ({
      buf: device.createBuffer({ size: 256, usage: u | BU.COPY_DST }), cap: 256, size: 256, usage: u | BU.COPY_DST,
    }));
    uboCap = 65536;
    uboBuf = device.createBuffer({ size: uboCap, usage: BU.UNIFORM | BU.COPY_DST });
    sceneBg = null;

    const attachedDev = device;
    attachedDev.addEventListener?.("uncapturederror", onUncaptured);
    attachedDev.lost?.then((info) => handleDeviceLost(attachedDev, info)).catch(() => {});
  }

  function clearDeviceState(destroyHandles) {
    if (warmTimer) { cic(warmTimer); warmTimer = 0; }
    warmBusy = false;
    if (destroyHandles) {
      for (const e of texs.values()) safe(() => e.tex.destroy());
      for (const b of dynBufs.values()) safe(() => b.buf.destroy());
      for (const t of deferred) safe(() => t.destroy());
      for (const r of retiring) safe(() => r.destroy());
      for (const b of bufs) safe(() => b.buf.destroy());
      if (c2dStageTex) safe(() => c2dStageTex.destroy());
      if (uboBuf) safe(() => uboBuf.destroy());
      for (const dt of dummyTexs) safe(() => dt.destroy());
    }
    texs.clear(); dynBufs.clear(); deferred.length = 0; retiring.clear();
    c2dBatch.length = 0; c2dBatchIds.clear(); c2dStageTex = null; c2dStageW = c2dStageH = 0;
    pipes.clear(); pipeGen.clear(); pendingPipes.clear(); validatingPipes.clear(); modCache.clear(); bgCache.clear();
    computeLayouts.clear(); computePipes.clear(); computePipeGen.clear();
    for (const lay of pkLayouts) lay.noTexBg = null;
    usedTex.clear(); usedBuf.clear();
    enc = pass = cpass = null; hasRec = usedSwap = false;
    curPipe = boundPipe = curCompPipe = null; compBound = false; lastSceneOff = -1;
    vbBound = ibBound = false;
    sceneBg = null; uboBuf = null; bufs = []; compSampler = null; dummyTexs = []; dummies = null; dummyView = null;
    texBytes = 0; dynBufBytes = 0;
  }

  async function recover(reasonInfo) {
    if (destroyed || recovering) return false;
    if (recoverAttempts >= MAX_RECOVER_ATTEMPTS) {
      const msg = "bd-rhi-webgpu: device lost and recovery limit reached; reload required";
      report(msg);
      safe(() => onUnrecoverableLoss?.(reasonInfo || { reason: "unknown", message: msg }));
      return false;
    }
    recovering = true;
    recoverAttempts++;
    const startEpoch = devEpoch;
    try {
      const next = await probeWebGpu();
      if (destroyed || devEpoch !== startEpoch) {
        if (next?.device) safe(() => next.device.destroy());
        return false;
      }
      if (!next?.device) throw new Error("no WebGPU adapter/device available");
      safe(() => ctx.unconfigure?.());
      initDeviceResources(next.adapter, next.device);
      if (!configureSwapEx(wantCsId, wantSwapFmtId, wantToneMapId, false)) {
        safe(() => next.device.destroy());
        clearDeviceState(false);
        throw new Error("swapchain reconfigure failed");
      }
      lost = false;
      const caps = getCaps();
      safe(() => onCapsChange?.(caps));
      safe(() => onRestored?.(caps));
      return true;
    } catch (err) {
      lost = true;
      const msg = `bd-rhi-webgpu: device recovery failed (${err?.message || err}); reload required`;
      if (!destroyed) {
        report(msg);
        safe(() => onUnrecoverableLoss?.(reasonInfo || { reason: "unknown", message: msg }));
      }
      return false;
    } finally {
      recovering = false;
    }
  }

  function handleDeviceLost(lostDev, info) {
    if (destroyed || lostDev !== device || info?.reason === "destroyed") return;
    lost = true;
    devEpoch++;
    safe(() => lostDev.removeEventListener?.("uncapturederror", onUncaptured));
    failAllPendingReadbacks(RB_STATUS.LOST, info?.message || "WebGPU device lost");
    clearDeviceState(false);
    safe(() => onLost?.(info));
    if (autoRecover && !destroyed) void recover(info);
  }

  try {
    initDeviceResources(got.adapter, got.device);
  } catch (err) {
    safe(() => got.device.destroy());
    report(err);
    return null;
  }
  if (!configureSwapEx(0, 0, 0, false)) {
    clearDeviceState(true);
    safe(() => device.removeEventListener?.("uncapturederror", onUncaptured));
    safe(() => device.destroy());
    return null;
  }

  const hdrMql = safe(() => globalThis.matchMedia?.("(dynamic-range: high)"));
  const onHdrChange = () => {
    if (destroyed || lost || !device) return;
    const next = probeHdrSwapchain(device);
    if (next !== hdrSupported) {
      hdrSupported = next;
      safe(() => onCapsChange?.(getCaps()));
    }
  };
  if (hdrMql?.addEventListener) safe(() => hdrMql.addEventListener("change", onHdrChange));

  // ---- Encoder & resource helpers ----
  const getEnc = () => (enc ||= device.createCommandEncoder());
  const endRenderPass = () => { if (pass) { pass.end(); pass = null; curPipe = null; boundPipe = null; lastSceneOff = -1; } };
  const endComputePass = () => { if (cpass) { cpass.end(); cpass = null; curCompPipe = null; compBound = false; } };
  const endPass = () => { endRenderPass(); endComputePass(); };

  function retireResources(batch, afterGpu) {
    if (!batch.length) return;
    if (afterGpu && !destroyed && !lost && typeof queue?.onSubmittedWorkDone === "function") {
      for (const r of batch) retiring.add(r);
      const release = () => { for (const r of batch) if (retiring.delete(r)) safe(() => r.destroy()); };
      queue.onSubmittedWorkDone().then(release, release);
    } else {
      for (const r of batch) safe(() => r.destroy());
    }
  }

  function copyExternalToTex(tex, source, w, h, premul) {
    const dst = { texture: tex, premultipliedAlpha: premul, colorSpace: uploadCs };
    if (safe(() => { queue.copyExternalImageToTexture({ source }, dst, [w, h]); return 1; })) return true;
    try { queue.copyExternalImageToTexture({ source }, { texture: tex, premultipliedAlpha: premul }, [w, h]); return true; }
    catch (err) { report(err); return false; }
  }

  function drawC2dSlot(cv, c2, bwc2, ox, oy, w, h) {
    if (c2) {
      c2.save();
      c2.setTransform(1, 0, 0, 1, 0, 0);
      c2.beginPath();
      c2.rect(ox, oy, w, h);
      c2.clip();
      c2.clearRect(ox, oy, w, h);
      c2.font = "10px sans-serif";
    }
    try {
      applyCanvas2d(cv, bwc2, true, ox, oy);
    } catch (err) {
      report(err);
    } finally {
      if (c2) { c2.restore(); c2.beginPath(); }
    }
  }

  // Batches RHI_TEX_FROM_C2D uploads with height-sorted shelf packing into one
  // copyExternalImageToTexture + N GPU-side copyTextureToTexture blits, avoiding per-label
  // Skia flush / SharedImage sync overhead and wasted shelf height from mixed headline/label rows.
  function emitC2dPage(placed, uw, uh) {
    if (!placed.length || uw <= 0 || uh <= 0) return;
    if (!c2dCanvas) {
      c2dCanvas = makeDomCanvas2d(C2D_STAGE_MAX, uh > 1024 ? C2D_STAGE_MAX : Math.min(C2D_STAGE_MAX, 1024));
      // willReadFrequently avoids Chromium OOP-R's ~7 ms sync SkStrikeServer flush on new font sizes during zoom.
      c2dCtx = c2dCanvas.getContext("2d", { willReadFrequently: true });
    } else if (c2dCanvas.height < uh) {
      c2dCanvas.height = C2D_STAGE_MAX;
    }
    for (let i = 0; i < placed.length; i++) {
      const it = placed[i];
      drawC2dSlot(c2dCanvas, c2dCtx, it.bwc2, it.x, it.y, it.w, it.h);
    }
    if (placed.length === 1 && placed[0].canRender) {
      const it = placed[0];
      copyExternalToTex(it.tex, c2dCanvas, it.w, it.h, true);
      return;
    }
    const needW = Math.min(C2D_STAGE_MAX, Math.max(256, nextPow2(uw)));
    const needH = Math.min(C2D_STAGE_MAX, Math.max(64, nextPow2(uh)));
    if (!c2dStageTex || c2dStageW < needW || c2dStageH < needH) {
      if (c2dStageTex) retireResources([c2dStageTex], true);
      c2dStageW = Math.max(c2dStageW, needW);
      c2dStageH = Math.max(c2dStageH, needH);
      c2dStageTex = device.createTexture({
        size: [c2dStageW, c2dStageH, 1],
        format: "rgba8unorm",
        usage: TU.COPY_DST | TU.COPY_SRC | TU.RENDER_ATTACHMENT,
      });
    }
    if (!copyExternalToTex(c2dStageTex, c2dCanvas, uw, uh, true)) return;
    const pre = device.createCommandEncoder();
    for (let i = 0; i < placed.length; i++) {
      const it = placed[i];
      pre.copyTextureToTexture(
        { texture: c2dStageTex, origin: [it.x, it.y, 0] },
        { texture: it.tex, origin: [0, 0, 0] },
        [it.w, it.h, 1],
      );
    }
    queue.submit([pre.finish()]);
  }

  function flushC2dBatch() {
    if (!c2dBatch.length) return;
    const items = c2dBatch.splice(0);
    c2dBatchIds.clear();
    if (destroyed || lost) return;
    if (items.length > 1) items.sort((a, b) => b.h - a.h);
    let placed = [], x = 0, y = 0, rowH = 0, uw = 0, uh = 0;
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      if (x > 0 && x + it.w > C2D_STAGE_MAX) { x = 0; y += rowH + 1; rowH = 0; }
      if (y + it.h > C2D_STAGE_MAX && placed.length) {
        emitC2dPage(placed, uw, uh);
        placed = []; x = 0; y = 0; rowH = 0; uw = 0; uh = 0;
      }
      it.x = x; it.y = y;
      placed.push(it);
      if (x + it.w > uw) uw = x + it.w;
      if (y + it.h > uh) uh = y + it.h;
      if (it.h > rowH) rowH = it.h;
      x += it.w + 1;
    }
    if (placed.length) emitC2dPage(placed, uw, uh);
  }

  function flushEnc() {
    endPass();
    if (c2dBatch.length) flushC2dBatch();
    let submitted = false;
    if (enc && hasRec && !destroyed && !lost) {
      try {
        queue.submit([enc.finish()]);
        submitted = true;
        recoverAttempts = 0;
      } catch (err) {
        report(err);
      }
    }
    enc = null; hasRec = false; usedSwap = false; usedTex.clear(); usedBuf.clear();
    if (deferred.length) retireResources(deferred.splice(0), submitted);
    return submitted;
  }

  function clearTex(e, id) {
    if (!e || !e.canRender || e.fmt === 15) return;
    endPass();
    const view = (e.dim === 0 && e.mips === 1) ? e.view : getTexView(e, "2d", 0, 0);
    if (!view) return;
    getEnc().beginRenderPass({
      colorAttachments: [{ view, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
    }).end();
    hasRec = true; e.inited = true;
    if (id) usedTex.add(id);
  }

  function writeBuf(buf, u8, dstOff = 0) {
    const len = u8.byteLength, aligned = len & ~3;
    if (aligned === len) { queue.writeBuffer(buf, dstOff, u8); return; }
    if (aligned > 0) queue.writeBuffer(buf, dstOff, u8.subarray(0, aligned));
    tailPad.fill(0); tailPad.set(u8.subarray(aligned));
    queue.writeBuffer(buf, dstOff + aligned, tailPad);
  }

  function clearBgCache(keepFast = false) {
    bgCache.clear();
    if (keepFast) {
      for (const e of texs.values()) {
        e.bgKeys = null;
        if (e.fastE1?.dead) { e.fastBg = null; e.fastE1 = null; }
      }
      return;
    }
    for (const lay of pkLayouts) lay.noTexBg = null;
    for (const e of texs.values()) { e.bgKeys = null; e.fastBg = null; e.fastE1 = null; }
  }

  function freeTex(id) {
    const e = texs.get(id);
    if (!e) return;
    texs.delete(id); texBytes -= e.bytes;
    e.dead = true;
    e.fastBg = null; e.fastE1 = null; e.views = null;
    if (e.bgKeys) { for (const k of e.bgKeys) bgCache.delete(k); e.bgKeys = null; }
    const inUse = hasRec && usedTex.has(id);
    if (c2dBatchIds.delete(id) && !inUse) {
      for (let i = c2dBatch.length - 1; i >= 0; i--) {
        if (c2dBatch[i].tex === e.tex) c2dBatch.splice(i, 1);
      }
    }
    if (inUse) { deferred.push(e.tex); usedTex.delete(id); }
    else safe(() => e.tex.destroy());
  }

  function allocTex(id, fmt, w, h, needRender = false, resetInit = false) {
    if (!id || w <= 0 || h <= 0) return null;
    if (fmt > 2) { report(`bd-rhi-webgpu: RHI_TEX_ALLOC invalid v1 fmt ${fmt} (use RHI_TEX_ALLOC_EX)`); return null; }
    if (w > maxTexDim || h > maxTexDim) { report(`bd-rhi-webgpu: tex ${id} ${w}x${h} > ${maxTexDim}`); return null; }
    const isR8 = fmt === 1, wantRender = !isR8 && (fmt === 2 || needRender), prev = texs.get(id);
    if (prev && !prev.isV2 && (prev.fmt === 1) === isR8 && prev.w === w && prev.h === h && (!wantRender || prev.canRender)) {
      if (resetInit && fmt === 2) prev.inited = false;
      return prev;
    }
    if (prev) freeTex(id);
    const usage = TU.TEXTURE_BINDING | TU.COPY_DST | TU.COPY_SRC | (wantRender ? TU.RENDER_ATTACHMENT : 0);
    const tex = device.createTexture({ size: [w, h, 1], format: isR8 ? "r8unorm" : "rgba8unorm", usage });
    const e = {
      tex, view: tex.createView(), views: null, fmt, dim: 0, mips: 1, w, h, d: 1,
      usageBits: 7 | (wantRender ? 16 : 0), bytes: w * h * (isR8 ? 1 : 4),
      canCopySrc: true, canCopyDst: true, canSample: true, canStorage: false, canRender: wantRender,
      isV2: false, inited: false,
    };
    texs.set(id, e); texBytes += e.bytes;
    return e;
  }

  function canFormatStorage(fi) {
    return fi.stor === 1 || (fi.stor === 2 && hasTier1);
  }

  function allocTexEx(id, fmt, dim, mips, usageBits, w, h, d) {
    const fi = TEX_FMTS[fmt];
    if (!id || !fi) { report(`bd-rhi-webgpu: allocTexEx bad id=${id} fmt=${fmt}`); return null; }
    if (dim > 2) { report(`bd-rhi-webgpu: allocTexEx ${id} bad dim=${dim}`); return null; }
    if (w <= 0 || h <= 0 || d <= 0 || mips === 0) { report(`bd-rhi-webgpu: allocTexEx ${id} bad size ${w}x${h}x${d} mips=${mips}`); return null; }
    if (!usageBits || (usageBits & ~31) !== 0) { report(`bd-rhi-webgpu: allocTexEx ${id} bad usage=${usageBits}`); return null; }
    if (fi.tier1 && !hasTier1) { report(`bd-rhi-webgpu: allocTexEx ${id} fmt ${fi.name} requires texture-formats-tier1`); return null; }
    if (dim === 0 && (w > maxTexDim || h > maxTexDim || d !== 1)) {
      report(`bd-rhi-webgpu: allocTexEx ${id} 2D ${w}x${h}x${d} exceeds limits (${maxTexDim})`); return null;
    }
    if (dim === 1 && (w > maxTexDim3D || h > maxTexDim3D || d > maxTexDim3D || fi.depth)) {
      report(`bd-rhi-webgpu: allocTexEx ${id} 3D ${w}x${h}x${d} invalid (max ${maxTexDim3D})`); return null;
    }
    if (dim === 2 && (w > maxTexDim || h > maxTexDim || d > maxArrayLayers)) {
      report(`bd-rhi-webgpu: allocTexEx ${id} 2DArray ${w}x${h}x${d} exceeds limits (${maxTexDim}/${maxArrayLayers})`); return null;
    }
    const maxMips = Math.floor(Math.log2(dim === 1 ? Math.max(w, h, d) : Math.max(w, h))) + 1;
    if (mips > maxMips) { report(`bd-rhi-webgpu: allocTexEx ${id} mips ${mips} > ${maxMips}`); return null; }
    const canCopySrc = !!(usageBits & 1), canCopyDst = !!(usageBits & 2), canSample = !!(usageBits & 4);
    const canStorage = !!(usageBits & 8), canRender = !!(usageBits & 16);
    if (canStorage && !canFormatStorage(fi)) {
      report(`bd-rhi-webgpu: allocTexEx ${id} fmt ${fi.name} does not support STORAGE`); return null;
    }
    if (canRender && fi.rg11 && !hasRg11b10) {
      report(`bd-rhi-webgpu: allocTexEx ${id} rg11b10ufloat RENDER_ATT requires rg11b10ufloat-renderable`); return null;
    }
    if (fi.depth && canCopyDst) {
      report(`bd-rhi-webgpu: allocTexEx ${id} depth24plus cannot have COPY_DST`); return null;
    }
    const prev = texs.get(id);
    if (prev && prev.isV2 && prev.fmt === fmt && prev.dim === dim && prev.mips === mips
      && prev.usageBits === usageBits && prev.w === w && prev.h === h && prev.d === d) {
      prev.inited = false;
      return prev;
    }
    if (prev) freeTex(id);
    let usage = 0;
    if (canCopySrc) usage |= TU.COPY_SRC;
    if (canCopyDst) usage |= TU.COPY_DST;
    if (canSample) usage |= TU.TEXTURE_BINDING;
    if (canStorage) usage |= TU.STORAGE_BINDING;
    if (canRender) usage |= TU.RENDER_ATTACHMENT;
    const gpuDim = dim === 1 ? "3d" : "2d";
    const viewDim = DIM_NAMES[dim];
    let tex;
    try {
      tex = device.createTexture({ size: [w, h, d], mipLevelCount: mips, dimension: gpuDim, format: fi.name, usage });
    } catch (err) {
      report(err);
      return null;
    }
    const view = dim === 2
      ? tex.createView({ dimension: "2d-array", baseArrayLayer: 0, arrayLayerCount: d, baseMipLevel: 0, mipLevelCount: mips })
      : tex.createView({ dimension: viewDim });
    const bytes = calcTexBytes(w, h, d, dim, mips, fi.bpp);
    const e = {
      tex, view, views: null, fmt, dim, mips, w, h, d, usageBits, bytes,
      canCopySrc, canCopyDst, canSample, canStorage, canRender, isV2: true, inited: false,
    };
    texs.set(id, e); texBytes += bytes;
    return e;
  }

  function effSampleType(fmt) {
    const fi = TEX_FMTS[fmt];
    if (!fi) return "";
    if (fi.st === "unfilt") return hasF32Filt ? "float" : "unfilterable-float";
    return fi.st;
  }

  function isSampleCompat(e, wantSt) {
    const got = effSampleType(e.fmt);
    if (got === wantSt) return true;
    return wantSt === "unfilterable-float" && got === "float";
  }

  function getTexView(e, wantDim, mip, layer) {
    if (!e) return null;
    const allMips = mip === 0xff;
    const baseMip = allMips ? 0 : mip;
    const mipCnt = allMips ? e.mips : 1;
    if (baseMip >= e.mips) return null;
    if (wantDim === "3d") {
      if (e.dim !== 1) return null;
      if (baseMip === 0 && mipCnt === e.mips) return e.view;
      const key = `3d:${baseMip}:${mipCnt}`;
      let v = e.views?.get(key);
      if (!v) { v = e.tex.createView({ dimension: "3d", baseMipLevel: baseMip, mipLevelCount: mipCnt }); (e.views ||= new Map()).set(key, v); }
      return v;
    }
    if (wantDim === "2d-array") {
      if (e.dim !== 2 && e.dim !== 0) return null;
      const allLayers = layer === 0xffff || layer === 0;
      const baseLayer = allLayers ? 0 : layer;
      const layerCnt = allLayers ? e.d : 1;
      if (baseLayer >= e.d) return null;
      if (e.dim === 2 && baseMip === 0 && mipCnt === e.mips && baseLayer === 0 && layerCnt === e.d) return e.view;
      const key = `2a:${baseMip}:${mipCnt}:${baseLayer}:${layerCnt}`;
      let v = e.views?.get(key);
      if (!v) {
        v = e.tex.createView({ dimension: "2d-array", baseMipLevel: baseMip, mipLevelCount: mipCnt, baseArrayLayer: baseLayer, arrayLayerCount: layerCnt });
        (e.views ||= new Map()).set(key, v);
      }
      return v;
    }
    // wantDim === "2d"
    if (e.dim === 1) return null;
    const baseLayer = layer === 0xffff ? 0 : layer;
    if (baseLayer >= e.d) return null;
    if (e.dim === 0 && baseMip === 0 && mipCnt === e.mips && baseLayer === 0) return e.view;
    const key = `2d:${baseMip}:${mipCnt}:${baseLayer}`;
    let v = e.views?.get(key);
    if (!v) {
      v = e.tex.createView({ dimension: "2d", baseMipLevel: baseMip, mipLevelCount: mipCnt, baseArrayLayer: baseLayer, arrayLayerCount: 1 });
      (e.views ||= new Map()).set(key, v);
    }
    return v;
  }

  function freeDynBuf(id) {
    const rec = dynBufs.get(id);
    if (!rec) return;
    dynBufs.delete(id);
    dynBufBytes -= rec.cap;
    usedBuf.delete(id);
    if (hasRec) deferred.push(rec.buf);
    else retireResources([rec.buf], true);
  }

  function allocDynBuf(id, usage, size) {
    if (id < 16) { report(`bd-rhi-webgpu: RHI_BUF_ALLOC id ${id} must be >= 16`); return null; }
    if (size <= 0 || !Number.isSafeInteger(size)) { report(`bd-rhi-webgpu: RHI_BUF_ALLOC ${id} invalid size ${size}`); return null; }
    if (!usage || (usage & ~0x03ff) !== 0) { report(`bd-rhi-webgpu: RHI_BUF_ALLOC ${id} invalid usage 0x${usage.toString(16)}`); return null; }
    if ((usage & BU.MAP_READ) && (usage & ~(BU.MAP_READ | BU.COPY_DST))) {
      report(`bd-rhi-webgpu: RHI_BUF_ALLOC ${id} invalid MAP_READ usage combination`); return null;
    }
    if ((usage & BU.MAP_WRITE) && (usage & ~(BU.MAP_WRITE | BU.COPY_SRC))) {
      report(`bd-rhi-webgpu: RHI_BUF_ALLOC ${id} invalid MAP_WRITE usage combination`); return null;
    }
    const cap = alignUp(size, 4);
    if (cap > maxBufSize) { report(`bd-rhi-webgpu: RHI_BUF_ALLOC ${id} ${cap}B > ${maxBufSize}`); return null; }
    if (dynBufs.has(id)) freeDynBuf(id);
    let buf;
    try {
      buf = device.createBuffer({ size: cap, usage });
    } catch (err) {
      report(err);
      return null;
    }
    const rec = {
      buf, size, cap, usage,
      canCopySrc: !!(usage & BU.COPY_SRC),
      canCopyDst: !!(usage & BU.COPY_DST),
      canIndirect: !!(usage & 0x0100),
    };
    dynBufs.set(id, rec);
    dynBufBytes += cap;
    return rec;
  }

  function copyExternal(id, source, w, h, premul) {
    if (hasRec && usedTex.has(id)) flushEnc();
    else if (c2dBatchIds.has(id)) flushC2dBatch();
    const e = allocTex(id, 0, w, h, true);
    if (!e) return;
    if (copyExternalToTex(e.tex, source, w, h, premul)) e.inited = true;
  }

  const getSceneBg = () => (sceneBg ||= device.createBindGroup({
    layout: sceneBgl,
    entries: [
      { binding: 0, resource: { buffer: uboBuf, offset: 0, size: UBO_FRAME } },
      { binding: 1, resource: { buffer: bufs[0].buf } },
      { binding: 2, resource: { buffer: bufs[1].buf } },
      { binding: 3, resource: { buffer: bufs[2].buf } },
    ],
  }));

  function resolveSlotView(slot, tid, e, mip, layer) {
    if (!e) return pickDummy(slot.dim, slot.st);
    if (!e.canSample || !isSampleCompat(e, slot.st)) {
      report(`bd-rhi-webgpu: tex ${tid} (fmt=${e.fmt}) incompatible with slot (${slot.dim}/${slot.st})`);
      return pickDummy(slot.dim, slot.st);
    }
    const v = getTexView(e, slot.dim, mip, layer);
    if (!v) {
      report(`bd-rhi-webgpu: tex ${tid} view (${slot.dim} mip=${mip} layer=${layer}) invalid`);
      return pickDummy(slot.dim, slot.st);
    }
    return v;
  }

  function getDrawBg(kind, lay, t0, t1, t2, sm) {
    // Zero-alloc fast path for PK_TEX (linear-clamp): caches directly on t0 keyed by t1 object
    // identity, avoiding per-draw string/array allocs and unbounded bgKeys growth on white_tex.
    if (kind === 2 && sm === 0 && t0) {
      const e0 = texs.get(t0);
      if (e0 && e0.dim === 0 && e0.canSample && isSampleCompat(e0, "float")) {
        const e1 = t1 ? (texs.get(t1) || null) : null;
        if (!e1 || (e1.dim === 0 && e1.canSample && isSampleCompat(e1, "float"))) {
          if (e0.fastBg && e0.fastE1 === e1) return e0.fastBg;
          if (!e0.fastBg || e0.fastE1?.dead) {
            const bg = device.createBindGroup({
              layout: lay.bgl,
              entries: [
                { binding: 0, resource: { buffer: uboBuf, offset: 0, size: lay.uboSize } },
                { binding: 1, resource: e0.view },
                { binding: 3, resource: e1 ? e1.view : dummyView },
                { binding: 2, resource: samplers[0] },
              ],
            });
            e0.fastBg = bg; e0.fastE1 = e1;
            return bg;
          }
        }
      }
    }
    const ts = lay.texSlots, n = ts.length;
    if (n === 0 && lay.sampBind < 0) {
      return (lay.noTexBg ||= device.createBindGroup({
        layout: lay.bgl,
        entries: [{ binding: 0, resource: { buffer: uboBuf, offset: 0, size: lay.uboSize } }],
      }));
    }
    const e0 = n > 0 && t0 ? texs.get(t0) : null;
    const e1 = n > 1 && t1 ? texs.get(t1) : null;
    const e2 = n > 2 && t2 ? texs.get(t2) : null;
    const ks = lay.sampBind >= 0 ? sm : 0;
    const key = `${kind}:${e0 ? t0 : 0}:${e1 ? t1 : 0}:${e2 ? t2 : 0}:${ks}`;
    let bg = bgCache.get(key);
    if (bg) return bg;
    const tids = [t0, t1, t2], es = [e0, e1, e2];
    const entries = [{ binding: 0, resource: { buffer: uboBuf, offset: 0, size: lay.uboSize } }];
    for (let i = 0; i < n; i++) {
      const slot = ts[i], e = i < 3 ? es[i] : null, tid = i < 3 ? tids[i] : 0;
      entries.push({ binding: slot.b, resource: resolveSlotView(slot, tid, e, 0xff, 0xffff) });
    }
    if (lay.sampBind >= 0) entries.push({ binding: lay.sampBind, resource: samplers[ks] });
    bg = device.createBindGroup({ layout: lay.bgl, entries });
    if (bgCache.size >= 4096) clearBgCache(true);
    bgCache.set(key, bg);
    for (let i = 0; i < 3 && i < n; i++) {
      const e = es[i];
      if (!e) continue;
      if (e.bgKeys && e.bgKeys.length > 4096) e.bgKeys = e.bgKeys.filter((k) => bgCache.has(k));
      (e.bgKeys ||= []).push(key);
    }
    return bg;
  }

  function getDrawBgEx(kind, lay, texCnt, tids, mips, layers, sm) {
    const ts = lay.texSlots, n = ts.length;
    if (n === 0 && lay.sampBind < 0) {
      return (lay.noTexBg ||= device.createBindGroup({
        layout: lay.bgl,
        entries: [{ binding: 0, resource: { buffer: uboBuf, offset: 0, size: lay.uboSize } }],
      }));
    }
    const ks = lay.sampBind >= 0 ? sm : 0;
    let key = `x${kind}:${ks}`;
    const es = new Array(n);
    for (let i = 0; i < n; i++) {
      const tid = i < texCnt ? tids[i] : 0;
      const e = tid ? (texs.get(tid) || null) : null;
      es[i] = e;
      key += e ? `:${tid}.${mips[i]}.${layers[i]}` : ":0";
    }
    let bg = bgCache.get(key);
    if (bg) return bg;
    const entries = [{ binding: 0, resource: { buffer: uboBuf, offset: 0, size: lay.uboSize } }];
    for (let i = 0; i < n; i++) {
      const slot = ts[i], e = es[i];
      const v = e ? resolveSlotView(slot, tids[i], e, mips[i], layers[i]) : pickDummy(slot.dim, slot.st);
      entries.push({ binding: slot.b, resource: v });
    }
    if (lay.sampBind >= 0) entries.push({ binding: lay.sampBind, resource: samplers[ks] });
    bg = device.createBindGroup({ layout: lay.bgl, entries });
    if (bgCache.size >= 4096) clearBgCache(true);
    bgCache.set(key, bg);
    for (let i = 0; i < n; i++) {
      const e = es[i];
      if (!e) continue;
      if (e.bgKeys && e.bgKeys.length > 4096) e.bgKeys = e.bgKeys.filter((k) => bgCache.has(k));
      (e.bgKeys ||= []).push(key);
    }
    return bg;
  }

  function makePipeDesc(lay, blend, formats, module) {
    const desc = {
      layout: lay.pl,
      vertex: lay.hasVb ? { module, entryPoint: "vs_main", buffers: [TRIS_VB] } : { module, entryPoint: "vs_main" },
      fragment: {
        module, entryPoint: "fs_main",
        targets: formats.map((format) => (blend === 1 ? { format, blend: PREMUL_BLEND } : { format })),
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
    };
    if (lay.hasDepth) {
      desc.depthStencil = { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" };
    }
    return desc;
  }

  const sameFormats = (a, b) => a && b && a.length === b.length && a.every((f, i) => f === b[i]);

  function getBuiltinMod(pipeId, wgsl) {
    if (pipeId < PIPE_CUSTOM_BASE) {
      let m = modCache.get(wgsl);
      if (!m) { m = device.createShaderModule({ code: wgsl }); modCache.set(wgsl, m); }
      return m;
    }
    return device.createShaderModule({ code: wgsl });
  }

  const fmtCompileErr = (info, fallback) => {
    const errs = info?.messages ? info.messages.filter((x) => x.type === "error") : [];
    if (errs.length) return errs.slice(0, 4).map((m) => `${m.lineNum}:${m.linePos}: ${m.message}`).join(" | ");
    return fallback || "";
  };

  function compilePendingSync(pipeId) {
    const rec = pendingPipes.get(pipeId);
    if (!rec) return null;
    pendingPipes.delete(pipeId);
    const { kind, lay, blend, target, formats, wgsl, gen } = rec;
    const epoch = devEpoch;
    const alive = () => !destroyed && !lost && devEpoch === epoch && pipeGen.get(pipeId) === gen;
    const fail = (msg) => { if (alive()) safe(() => onShaderError?.(pipeId, msg)); };
    device.pushErrorScope("validation");
    let out = null, mod = null;
    try {
      mod = getBuiltinMod(pipeId, wgsl);
      out = { pipe: device.createRenderPipeline(makePipeDesc(lay, blend, formats, mod)), kind, lay, blend, target, formats, wgsl };
      pipes.set(pipeId, out);
    } catch (err) {
      device.popErrorScope().catch(() => {});
      const p = Promise.resolve().then(() => fail(String(err?.message || err)));
      if (submitChecks && pipeId >= PIPE_CUSTOM_BASE) submitChecks.push(p);
      return null;
    }
    const errP = device.popErrorScope().catch(() => null);
    const infoP = pipeId >= PIPE_CUSTOM_BASE && mod?.getCompilationInfo ? mod.getCompilationInfo().catch(() => null) : Promise.resolve(null);
    const chk = Promise.all([infoP, errP]).then(([info, e]) => {
      if (!alive()) return;
      const msg = fmtCompileErr(info, e?.message);
      if (msg) { pipes.delete(pipeId); fail(msg); }
      else if (pipeId >= PIPE_CUSTOM_BASE) safe(() => onPipelineReady?.(pipeId));
    }).catch(() => {});
    if (submitChecks && pipeId >= PIPE_CUSTOM_BASE) submitChecks.push(chk);
    return out;
  }

  // Custom pipelines (id >= PIPE_CUSTOM_BASE) are NEVER compiled/returned synchronously before validation:
  // binding an invalid GPURenderPipeline poisons and drops the entire GPUCommandBuffer.
  const getPipe = (id) => {
    if (id === 0xffffffff) return null;
    const ready = pipes.get(id);
    if (ready) return ready;
    if (id >= PIPE_CUSTOM_BASE) return null;
    return pendingPipes.has(id) ? compilePendingSync(id) : null;
  };

  function startCustomCompile(pipeId, kind, lay, blend, target, formats, wgsl, gen) {
    pendingPipes.delete(pipeId);
    pipes.delete(pipeId);
    let settled = false;
    const dev = device, epoch = devEpoch;
    const alive = () => !destroyed && !lost && devEpoch === epoch && pipeGen.get(pipeId) === gen;
    const fail = (msg) => {
      settled = true;
      if (!alive()) return;
      validatingPipes.delete(pipeId);
      pipes.delete(pipeId);
      safe(() => onShaderError?.(pipeId, msg));
    };
    const promise = (async () => {
      let mod = null, modErrP = null;
      dev.pushErrorScope("validation");
      try {
        mod = dev.createShaderModule({ code: wgsl });
      } catch (err) {
        dev.popErrorScope().catch(() => {});
        fail(String(err?.message || err));
        return;
      }
      modErrP = dev.popErrorScope().catch(() => null);
      const infoP = mod?.getCompilationInfo ? mod.getCompilationInfo().catch(() => null) : Promise.resolve(null);
      const [info, modErr] = await Promise.all([infoP, modErrP]);
      if (!alive()) return;
      const msg = fmtCompileErr(info, modErr?.message);
      if (msg) { fail(msg); return; }
      dev.pushErrorScope("validation");
      let pipeP;
      try {
        pipeP = dev.createRenderPipelineAsync(makePipeDesc(lay, blend, formats, mod)).catch((e) => ({ __err: e }));
      } catch (err) {
        dev.popErrorScope().catch(() => {});
        fail(String(err?.message || err));
        return;
      }
      const [res, pipeErr] = await Promise.all([pipeP, dev.popErrorScope().catch(() => null)]);
      if (!alive()) return;
      if (pipeErr || res?.__err || !res) { fail(pipeErr?.message || res?.__err?.message || "pipeline failed"); return; }
      settled = true;
      validatingPipes.delete(pipeId);
      pipes.set(pipeId, { pipe: res, kind, lay, blend, target, formats, wgsl });
      safe(() => onPipelineReady?.(pipeId));
    })().catch((err) => fail(String(err?.message || err)));
    if (!settled) validatingPipes.set(pipeId, { gen, kind, lay, blend, target, formats, wgsl, promise });
    return settled ? null : promise;
  }

  function scheduleWarm() {
    if (destroyed || lost || warmTimer || warmBusy || !pendingPipes.size) return;
    warmTimer = ric(() => {
      warmTimer = 0;
      if (destroyed || lost || !pendingPipes.size) return;
      const [pipeId, rec] = pendingPipes.entries().next().value;
      const { kind, lay, blend, target, formats, wgsl, gen } = rec;
      const dev = device, epoch = devEpoch;
      const alive = () => !destroyed && !lost && devEpoch === epoch && pipeGen.get(pipeId) === gen && pendingPipes.has(pipeId);
      warmBusy = true;
      dev.pushErrorScope("validation");
      const mod = getBuiltinMod(pipeId, wgsl);
      const pipeP = dev.createRenderPipelineAsync(makePipeDesc(lay, blend, formats, mod)).catch((e) => ({ __err: e }));
      const infoP = pipeId >= PIPE_CUSTOM_BASE && mod?.getCompilationInfo ? mod.getCompilationInfo().catch(() => null) : Promise.resolve(null);
      Promise.all([pipeP, dev.popErrorScope(), infoP]).then(([res, err, info]) => {
        if (devEpoch === epoch) warmBusy = false;
        if (alive()) {
          pendingPipes.delete(pipeId);
          const msg = (err || res?.__err) ? fmtCompileErr(info, err?.message || res?.__err?.message || "pipeline failed") : "";
          if (msg) safe(() => onShaderError?.(pipeId, msg));
          else {
            pipes.set(pipeId, { pipe: res, kind, lay, blend, target, formats, wgsl });
            if (pipeId >= PIPE_CUSTOM_BASE) safe(() => onPipelineReady?.(pipeId));
          }
        }
        scheduleWarm();
      }).catch(() => { if (devEpoch === epoch) warmBusy = false; scheduleWarm(); });
    });
  }

  function createPipeline(pipeId, kind, blend, target, isAsync, wgsl) {
    const lay = pkLayouts[kind];
    if (!lay) { report(`bd-rhi-webgpu: unknown pipeline kind ${kind}`); return null; }
    const tfRes = resolveTargetFormats(target, blend);
    if (tfRes.err) {
      report(`bd-rhi-webgpu: pipe ${pipeId} ${tfRes.err}`);
      queueMicrotask(() => { if (!destroyed) safe(() => onShaderError?.(pipeId, tfRes.err)); });
      return null;
    }
    const formats = tfRes.formats;
    if (pipeId >= PIPE_CUSTOM_BASE) {
      // Reuse an identical in-flight or already-validated custom pipeline (e.g. export promotion).
      const cur = validatingPipes.get(pipeId);
      if (cur && cur.kind === kind && cur.blend === blend && cur.target === target && sameFormats(cur.formats, formats) && cur.wgsl === wgsl) return cur.promise;
      const ready = pipes.get(pipeId);
      if (ready && ready.kind === kind && ready.blend === blend && ready.target === target && sameFormats(ready.formats, formats) && ready.wgsl === wgsl) return null;
      const gen = ++nextGen;
      pipeGen.set(pipeId, gen);
      return startCustomCompile(pipeId, kind, lay, blend, target, formats, wgsl, gen);
    }
    const gen = ++nextGen;
    pipeGen.set(pipeId, gen);
    if (!isAsync) {
      // Defer compilation until first RHI_SET_PIPELINE; unused pipelines warm asynchronously when idle.
      pipes.delete(pipeId);
      pendingPipes.set(pipeId, { kind, lay, blend, target, formats, wgsl, gen });
      return null;
    }
    return startCustomCompile(pipeId, kind, lay, blend, target, formats, wgsl, gen);
  }

  // ---- Compute layouts & pipelines (ops 38, 29, 32) ----
  function createComputeLayout(layoutId, rawEntries) {
    const gpuEntries = [], byBinding = new Map(), dynBindings = [];
    for (const r of rawEntries) {
      const { binding, kind, dim, sof, flags } = r;
      if (byBinding.has(binding)) { report(`bd-rhi-webgpu: compute layout ${layoutId} duplicate binding ${binding}`); return; }
      let ge, meta;
      if (kind === 0) {
        if (flags & ~1) { report(`bd-rhi-webgpu: compute layout ${layoutId} unknown UBO_RING flags=${flags}`); return; }
        const dyn = !!(flags & 1);
        ge = { binding, visibility: CS, buffer: { type: "uniform", hasDynamicOffset: dyn } };
        meta = { binding, kind, dyn, bufType: "uniform" };
        if (dyn) dynBindings.push(binding);
      } else if (kind === 1) {
        if ((flags & ~11) || ((flags & 10) === 10)) {
          report(`bd-rhi-webgpu: compute layout ${layoutId} invalid BUF flags=${flags}`); return;
        }
        const dyn = !!(flags & 1);
        const bufType = (flags & 8) ? "uniform" : (flags & 2) ? "read-only-storage" : "storage";
        ge = { binding, visibility: CS, buffer: { type: bufType, hasDynamicOffset: dyn } };
        meta = { binding, kind, dyn, bufType };
        if (dyn) dynBindings.push(binding);
      } else if (kind === 2) {
        if (flags & ~1) { report(`bd-rhi-webgpu: compute layout ${layoutId} unknown TEX_VIEW flags=${flags}`); return; }
        const viewDim = DIM_NAMES[dim], st = SAMPLE_TYPES[sof];
        if (!viewDim || !st) { report(`bd-rhi-webgpu: compute layout ${layoutId} bad tex dim=${dim} st=${sof}`); return; }
        if ((flags & 1) && (dim !== 0 || sof === 0)) {
          report(`bd-rhi-webgpu: compute layout ${layoutId} invalid multisampled TEX_VIEW dim=${dim} st=${sof}`); return;
        }
        ge = { binding, visibility: CS, texture: { sampleType: st, viewDimension: viewDim, multisampled: !!(flags & 1) } };
        meta = { binding, kind, viewDim, st };
      } else if (kind === 3) {
        if ((flags & ~6) || ((flags & 6) === 6)) {
          report(`bd-rhi-webgpu: compute layout ${layoutId} invalid STORAGE_TEX flags=${flags}`); return;
        }
        const viewDim = DIM_NAMES[dim], fi = TEX_FMTS[sof];
        if (!viewDim || !fi || !canFormatStorage(fi)) {
          report(`bd-rhi-webgpu: compute layout ${layoutId} bad storage tex dim=${dim} fmt=${sof}`); return;
        }
        const access = (flags & 4) ? "read-write" : (flags & 2) ? "read-only" : "write-only";
        if (access === "read-write" && !fi.rw) {
          report(`bd-rhi-webgpu: compute layout ${layoutId} fmt ${fi.name} does not support read-write storage`); return;
        }
        ge = { binding, visibility: CS, storageTexture: { access, format: fi.name, viewDimension: viewDim } };
        meta = { binding, kind, viewDim, fmt: sof, access };
      } else if (kind === 4) {
        if (flags !== 0) { report(`bd-rhi-webgpu: compute layout ${layoutId} unknown SAMPLER flags=${flags}`); return; }
        const sType = SAMPLER_TYPES[sof];
        if (!sType) { report(`bd-rhi-webgpu: compute layout ${layoutId} bad sampler type=${sof}`); return; }
        ge = { binding, visibility: CS, sampler: { type: sType } };
        meta = { binding, kind, sType };
      } else {
        report(`bd-rhi-webgpu: compute layout ${layoutId} unknown kind=${kind}`); return;
      }
      gpuEntries.push(ge);
      byBinding.set(binding, meta);
    }
    dynBindings.sort((a, b) => a - b);
    try {
      const bgl = device.createBindGroupLayout({ entries: gpuEntries });
      const pl = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
      computeLayouts.set(layoutId, { bgl, pl, byBinding, dynBindings, count: gpuEntries.length });
    } catch (err) {
      report(err);
    }
  }

  function createComputePipeline(pipeId, layoutId, isAsync, entryPoint, wgsl) {
    const lay = computeLayouts.get(layoutId);
    if (!lay) {
      const msg = `bd-rhi-webgpu: compute pipe ${pipeId} missing explicit layout ${layoutId}`;
      report(msg);
      queueMicrotask(() => { if (!destroyed) safe(() => onShaderError?.(pipeId, msg)); });
      return;
    }
    const ep = entryPoint || "main";
    const gen = ++nextGen;
    computePipeGen.set(pipeId, gen);
    computePipes.delete(pipeId);
    const dev = device, epoch = devEpoch;
    const alive = () => !destroyed && !lost && devEpoch === epoch && computePipeGen.get(pipeId) === gen;
    if (!isAsync) {
      dev.pushErrorScope("validation");
      let mod = null;
      try {
        mod = dev.createShaderModule({ code: wgsl });
        const pipe = dev.createComputePipeline({ layout: lay.pl, compute: { module: mod, entryPoint: ep } });
        computePipes.set(pipeId, { pipe, lay, layoutId });
      } catch (err) {
        dev.popErrorScope().catch(() => {});
        const msg = String(err?.message || err);
        report(msg);
        queueMicrotask(() => { if (alive()) safe(() => onShaderError?.(pipeId, msg)); });
        return;
      }
      const errP = dev.popErrorScope().catch(() => null);
      const infoP = mod?.getCompilationInfo ? mod.getCompilationInfo().catch(() => null) : Promise.resolve(null);
      Promise.all([infoP, errP]).then(([info, e]) => {
        if (!alive()) return;
        const msg = fmtCompileErr(info, e?.message);
        if (msg) { computePipes.delete(pipeId); safe(() => onShaderError?.(pipeId, msg)); }
      }).catch(() => {});
      return;
    }
    (async () => {
      dev.pushErrorScope("validation");
      let mod = null, pipeP;
      try {
        mod = dev.createShaderModule({ code: wgsl });
        pipeP = dev.createComputePipelineAsync({ layout: lay.pl, compute: { module: mod, entryPoint: ep } }).catch((e) => ({ __err: e }));
      } catch (err) {
        dev.popErrorScope().catch(() => {});
        if (alive()) safe(() => onShaderError?.(pipeId, String(err?.message || err)));
        return;
      }
      const infoP = mod?.getCompilationInfo ? mod.getCompilationInfo().catch(() => null) : Promise.resolve(null);
      const [res, err, info] = await Promise.all([pipeP, dev.popErrorScope().catch(() => null), infoP]);
      if (!alive()) return;
      const msg = (err || res?.__err || !res) ? fmtCompileErr(info, err?.message || res?.__err?.message || "compute pipeline failed") : "";
      if (msg) safe(() => onShaderError?.(pipeId, msg));
      else { computePipes.set(pipeId, { pipe: res, lay, layoutId }); safe(() => onPipelineReady?.(pipeId)); }
    })().catch((err) => { if (alive()) safe(() => onShaderError?.(pipeId, String(err?.message || err))); });
  }

  // ---- Zero-copy buffer & texture uploads ----
  function uploadBufNow(slot, u8View) {
    if (destroyed || lost || !u8View?.byteLength) return;
    if (slot >= 16) {
      const rec = dynBufs.get(slot);
      if (!rec) { report(`bd-rhi-webgpu: uploadBuf unknown v2 buf ${slot} (alloc before upload)`); return; }
      if (!rec.canCopyDst) { report(`bd-rhi-webgpu: uploadBuf buf ${slot} lacks COPY_DST`); return; }
      if (u8View.byteLength > rec.size) { report(`bd-rhi-webgpu: uploadBuf buf ${slot} ${u8View.byteLength}B > ${rec.size}B`); return; }
      if (hasRec && usedBuf.has(slot)) flushEnc();
      writeBuf(rec.buf, u8View, 0);
      return;
    }
    if (slot < 0 || slot > 4) { report(`bd-rhi-webgpu: uploadBuf invalid reserved slot ${slot}`); return; }
    const need = alignUp(u8View.byteLength, 4), limit = slot <= 2 ? maxStorage : maxBufSize;
    if (need > limit) { report(`bd-rhi-webgpu: buf slot ${slot} ${need}B > ${limit}`); return; }
    const rec = bufs[slot];
    if (need > rec.cap) {
      rec.cap = Math.min(limit, Math.max(256, nextPow2(need)));
      rec.size = rec.cap;
      retireResources([rec.buf], true);
      rec.buf = device.createBuffer({ size: rec.cap, usage: rec.usage });
      if (slot <= 2) sceneBg = null;
    }
    writeBuf(rec.buf, u8View, 0);
  }

  function uploadBuf(slot, u8View) {
    if (destroyed || lost || !u8View?.byteLength) return;
    if (slot < 0 || (slot > 4 && slot < 16)) { report(`bd-rhi-webgpu: uploadBuf invalid reserved slot ${slot}`); return; }
    if (draining || opQueue.length) { opQueue.push({ k: "buf", slot, data: u8View.slice() }); return; }
    uploadBufNow(slot, u8View);
  }

  function writeTexSub(texId, fmt, mip, x, y, z, w, h, d, u8View, isV2) {
    if (destroyed || lost || !texId || !u8View || w <= 0 || h <= 0 || d <= 0) return;
    const fi = TEX_FMTS[fmt];
    if (!fi || fi.bpp === 0) { report(`bd-rhi-webgpu: uploadTex ${texId} unsupported fmt ${fmt}`); return; }
    const bpp = fi.bpp, need = w * h * d * bpp;
    if (u8View.byteLength < need) { report(`bd-rhi-webgpu: uploadTex ${texId} short (${u8View.byteLength} < ${need})`); return; }
    if (hasRec && usedTex.has(texId)) flushEnc();
    else if (c2dBatchIds.has(texId)) flushC2dBatch();
    let e = texs.get(texId);
    if (isV2) {
      if (!e) { report(`bd-rhi-webgpu: uploadTex unknown v2 tex ${texId} (alloc before upload)`); return; }
      const sameFmt = e.fmt === fmt || ((e.fmt === 0 || e.fmt === 2) && (fmt === 0 || fmt === 2));
      if (!sameFmt) { report(`bd-rhi-webgpu: uploadTex ${texId} fmt mismatch (${fmt} vs ${e.fmt})`); return; }
      if (!e.canCopyDst) { report(`bd-rhi-webgpu: uploadTex ${texId} lacks COPY_DST`); return; }
      if (mip >= e.mips) { report(`bd-rhi-webgpu: uploadTex ${texId} mip ${mip} >= ${e.mips}`); return; }
      const zLimit = e.dim === 1 ? maxTexDim3D : e.dim === 2 ? maxArrayLayers : 1;
      const mw = Math.max(1, e.w >>> mip), mh = Math.max(1, e.h >>> mip);
      const md = e.dim === 1 ? Math.max(1, e.d >>> mip) : e.d;
      if (z >= zLimit || z + d > zLimit || z + d > md || x + w > mw || y + h > mh) {
        report(`bd-rhi-webgpu: uploadTex ${texId} OOB (${x},${y},${z})+${w}x${h}x${d} vs ${mw}x${mh}x${md} (lim ${zLimit})`);
        return;
      }
      const src = u8View.byteLength === need ? u8View : u8View.subarray(0, need);
      queue.writeTexture({ texture: e.tex, mipLevel: mip, origin: [x, y, z] }, src, { bytesPerRow: w * bpp, rowsPerImage: h }, [w, h, d]);
      e.inited = true;
      return;
    }
    // Exact v1 2D path (fmt 0..2, mip=0, z=0, d=1).
    if (e && e.isV2) {
      writeTexSub(texId, fmt, 0, x, y, 0, w, h, 1, u8View, true);
      return;
    }
    if (x === 0 && y === 0 && (!e || (e.fmt === 1) !== (fmt === 1) || e.w < w || e.h < h)) {
      e = allocTex(texId, fmt, w, h, false, false);
    }
    if (!e || x + w > e.w || y + h > e.h) return;
    if (!e.inited && (x !== 0 || y !== 0 || w < e.w || h < e.h)) {
      queue.writeTexture({ texture: e.tex }, new Uint8Array(e.bytes), { bytesPerRow: e.w * bpp, rowsPerImage: e.h }, [e.w, e.h, 1]);
    }
    const src = u8View.byteLength === need ? u8View : u8View.subarray(0, need);
    queue.writeTexture({ texture: e.tex, origin: [x, y, 0] }, src, { bytesPerRow: w * bpp, rowsPerImage: h }, [w, h, 1]);
    e.inited = true;
  }

  function uploadTexNow(texId, fmtPacked, x, y, w, h, u8View) {
    const fp = fmtPacked >>> 0;
    const fmt = fp & 0xff;
    const mip = (fp >>> 8) & 0x0f;
    const z = (fp >>> 12) & 0x0fff;
    const d = ((fp >>> 24) & 0xff) + 1;
    const isV2 = (fp >>> 8) !== 0 || fmt > 2;
    writeTexSub(texId, fmt, mip, x, y, z, w, h, d, u8View, isV2);
  }

  function uploadTex(texId, fmtPacked, x, y, w, h, u8View) {
    if (destroyed || lost || !texId || !u8View || w <= 0 || h <= 0) return;
    if (draining || opQueue.length) {
      const fp = fmtPacked >>> 0, fmt = fp & 0xff, d = ((fp >>> 24) & 0xff) + 1;
      const fi = TEX_FMTS[fmt];
      if (!fi || fi.bpp === 0) { report(`bd-rhi-webgpu: uploadTex ${texId} unsupported fmt ${fmt}`); return; }
      const need = w * h * d * fi.bpp;
      const data = u8View.byteLength > need ? u8View.slice(0, need) : u8View.slice();
      opQueue.push({ k: "tex", texId, fmt: fp, x, y, w, h, data });
      return;
    }
    uploadTexNow(texId, fmtPacked, x, y, w, h, u8View);
  }

  // ---- Async readbacks ----
  function runReadbacks(reads, v2Reads, cs, checks) {
    const waitChecks = checks?.length ? Promise.allSettled(checks) : null;
    for (const r of reads) {
      if (r.done) continue;
      r.rb.mapAsync(GPUMapMode.READ).then(async () => {
        if (r.done) { safe(() => r.rb.destroy()); return; }
        if (destroyed) { r.done = true; safe(() => r.rb.destroy()); return; }
        const mapped = new Uint8Array(r.rb.getMappedRange());
        const rgba = r.isR8 ? [mapped[0], 0, 0, 255] : unpremulRows(mapped, r.bpr, r.w, r.h);
        r.rb.unmap(); r.rb.destroy();
        if (!r.mime) {
          r.done = true;
          pendingV1Pixels.delete(r.reqId);
          safe(() => onReadPixel?.(r.reqId, rgba[0], rgba[1], rgba[2], rgba[3]));
          return;
        }
        const blob = await encodeBlob(rgba, r.w, r.h, r.mime, r.quality, cs);
        if (waitChecks) await waitChecks;
        r.done = true;
        if (!destroyed) safe(() => onExport?.(r.reqId, blob, r.w, r.h, r.mime));
      }).catch((err) => {
        safe(() => r.rb.destroy());
        if (r.done) return;
        r.done = true;
        if (!r.mime) {
          pendingV1Pixels.delete(r.reqId);
          if (!destroyed) safe(() => onReadPixel?.(r.reqId, 0, 0, 0, 0));
        } else if (!destroyed) {
          safe(() => onExportError?.(r.reqId, err instanceof Error ? err : new Error(String(err?.message || err))));
        }
        if (!destroyed) report(err);
      });
    }
    for (const r of v2Reads) {
      const rec = r.rec;
      if (rec.done) continue;
      let mp;
      try {
        mp = Promise.resolve(rec.rb.mapAsync(GPUMapMode.READ));
      } catch (err) {
        const msg = String(err?.message || err);
        report(msg);
        queueMicrotask(() => settleReadback(rec, RB_STATUS.ERROR, null, msg));
        continue;
      }
      mp.then(() => {
        if (rec.done) return;
        if (destroyed) { settleReadback(rec, RB_STATUS.DESTROYED, null, "destroyed"); return; }
        if (lost) { settleReadback(rec, RB_STATUS.LOST, null, "device lost"); return; }
        const mapped = new Uint8Array(rec.rb.getMappedRange());
        let out;
        if (rec.kind === RB_KIND.BUF) {
          out = new Uint8Array(r.len);
          out.set(mapped.subarray(r.lead, r.lead + r.len));
        } else if (rec.kind === RB_KIND.PIXEL_F32) {
          out = decodePixelF32(mapped, r.srcFmt);
        } else {
          const rowBytes = r.rowBytes, h = rec.h;
          out = new Uint8Array(rowBytes * h);
          if (r.bpr === rowBytes) {
            out.set(mapped.subarray(0, rowBytes * h));
          } else {
            for (let y = 0; y < h; y++) out.set(mapped.subarray(y * r.bpr, y * r.bpr + rowBytes), y * rowBytes);
          }
          if (rec.flags & 1) unpremulRawInPlace(out, rec.fmt);
        }
        safe(() => rec.rb.unmap());
        settleReadback(rec, RB_STATUS.OK, out, "");
      }).catch((err) => {
        if (rec.done) return;
        const status = destroyed ? RB_STATUS.DESTROYED : lost ? RB_STATUS.LOST : RB_STATUS.ERROR;
        const msg = String(err?.message || err);
        if (status === RB_STATUS.ERROR) report(msg);
        settleReadback(rec, status, null, msg);
      });
    }
  }

  function failExport(reqId, err) {
    if (destroyed) return;
    const ex = err instanceof Error ? err : (err !== undefined ? new Error(String(err?.message || err)) : undefined);
    queueMicrotask(() => { if (!destroyed) safe(() => onExportError?.(reqId, ex)); });
  }

  function failExportsIn(cmdsU8, err) {
    if (destroyed || !onExportError || !cmdsU8 || cmdsU8.byteLength < 16) return;
    const dv = new DataView(cmdsU8.buffer, cmdsU8.byteOffset, cmdsU8.byteLength);
    const ver = dv.getUint16(4, true);
    if (dv.getUint32(0, true) !== BDGP_MAGIC || (ver !== 1 && ver !== 2)) return;
    const opCnt = dv.getUint32(8, true), end = Math.min(cmdsU8.byteLength, 16 + dv.getUint32(12, true));
    let pos = 16;
    for (let i = 0; i < opCnt && pos < end; i++) {
      const op = cmdsU8[pos++];
      const next = skipOp(cmdsU8, dv, op, pos, end);
      if (next < 0) break;
      if (op === 20) failExport(dv.getUint32(pos + 14, true), err);
      pos = next;
    }
  }

  // Pre-scans a BDGP buffer: when an export/readback frame uses any unvalidated custom pipeline
  // (id >= PIPE_CUSTOM_BASE), starts its async validation so we can await it before encoding the command buffer.
  // Invalid custom WGSL then reports onShaderError and falls back per-node instead of dropping the frame.
  function scanCustomWaits(cmdsU8, dv, opCnt, end) {
    let pos = 16, hasRead = false, created = null, freed = null, used = null;
    for (let i = 0; i < opCnt && pos < end; i++) {
      const op = cmdsU8[pos++];
      const next = skipOp(cmdsU8, dv, op, pos, end);
      if (next < 0) break;
      if (op === 15) {
        const id = dv.getUint32(pos, true), fb = dv.getUint32(pos + 4, true);
        if (id >= PIPE_CUSTOM_BASE && id !== 0xffffffff) (used ||= new Set()).add(id);
        if (fb >= PIPE_CUSTOM_BASE && fb !== 0xffffffff) (used ||= new Set()).add(fb);
      } else if (op === 2) {
        const id = dv.getUint32(pos, true), kind = cmdsU8[pos + 4], blend = cmdsU8[pos + 5], target = cmdsU8[pos + 6], isAsync = cmdsU8[pos + 7] === 1;
        const la = dv.getUint32(pos + 8, true), sa = pos + 12;
        if (id >= PIPE_CUSTOM_BASE) (created ||= new Map()).set(id, { opIdx: i, kind, blend, target, isAsync, sa, la, priorFree: freed?.get(id) });
      } else if (op === 3) {
        const id = dv.getUint32(pos, true);
        if (id >= PIPE_CUSTOM_BASE) (freed ||= new Map()).set(id, i);
      } else if (op === 19 || op === 20 || op === 27 || op === 28 || op === 35) {
        hasRead = true;
      }
      pos = next;
    }
    if (!hasRead || !used) return null;
    let needWait = false;
    for (const id of used) {
      if (created?.has(id) || validatingPipes.has(id)) { needWait = true; break; }
    }
    if (!needWait) return null;
    const waits = [], skipOps = new Set();
    for (const id of used) {
      const c = created?.get(id);
      if (c) {
        const wgsl = c.la ? dec.decode(cmdsU8.subarray(c.sa, c.sa + c.la)) : "";
        const p = createPipeline(id, c.kind, c.blend, c.target, c.isAsync, wgsl);
        skipOps.add(c.opIdx);
        if (c.priorFree !== undefined) skipOps.add(c.priorFree);
        if (p) waits.push(p);
      } else {
        const v = validatingPipes.get(id);
        if (v) waits.push(v.promise);
      }
    }
    return (waits.length || skipOps.size) ? { waits, skipOps } : null;
  }

  async function drainQueue() {
    if (draining) return;
    draining = true;
    let cur = null;
    try {
      while (opQueue.length && !destroyed && !lost) {
        const item = opQueue.shift();
        cur = item;
        if (item.k === "buf") { uploadBufNow(item.slot, item.data); cur = null; continue; }
        if (item.k === "tex") { uploadTexNow(item.texId, item.fmt, item.x, item.y, item.w, item.h, item.data); cur = null; continue; }
        const dv = new DataView(item.cmds.buffer, item.cmds.byteOffset, item.cmds.byteLength);
        const flags = dv.getUint16(6, true);
        const opCnt = dv.getUint32(8, true), end = 16 + dv.getUint32(12, true);
        const prep = item.prep || ((flags & 1) !== 0 ? scanCustomWaits(item.cmds, dv, opCnt, end) : null);
        if (prep?.waits.length) {
          const epoch = devEpoch;
          awaitingItem = item;
          // Bound shader-compile wait so a stalled driver never wedges subsequent exports.
          let wt = 0;
          await Promise.race([
            Promise.allSettled(prep.waits),
            new Promise((ok) => { wt = setTimeout(ok, 10000); }),
          ]);
          if (wt) clearTimeout(wt);
          const stillOwned = awaitingItem === item;
          if (stillOwned) awaitingItem = null;
          if (destroyed || lost || devEpoch !== epoch) {
            if (stillOwned) {
              const st = destroyed ? RB_STATUS.DESTROYED : RB_STATUS.LOST;
              failReadbacksInFrame(item.cmds, dv, opCnt, end, st, destroyed ? "destroyed" : "device lost", true);
            }
            cur = null;
            break;
          }
        }
        execSubmit(item.cmds, item.ubo, dv, opCnt, end, prep?.skipOps || null);
        cur = null;
      }
    } catch (err) {
      if (cur?.k === "sub") failExportsIn(cur.cmds, err);
      if (!destroyed) report(err);
    } finally {
      if (destroyed || lost) {
        failAllPendingReadbacks(destroyed ? RB_STATUS.DESTROYED : RB_STATUS.LOST, destroyed ? "destroyed" : "device lost");
      }
      draining = false;
      if (opQueue.length && !destroyed && !lost) void drainQueue();
    }
  }

  function submit(cmdsU8, uboU8) {
    if (!cmdsU8 || cmdsU8.byteLength < 16) return;
    const dv = new DataView(cmdsU8.buffer, cmdsU8.byteOffset, cmdsU8.byteLength);
    const magic = dv.getUint32(0, true), ver = dv.getUint16(4, true);
    if (magic !== BDGP_MAGIC || (ver !== 1 && ver !== 2)) {
      if (!destroyed) report(`bd-rhi-webgpu: bad BDGP header (magic=0x${magic.toString(16)} ver=${ver})`);
      return;
    }
    const flags = dv.getUint16(6, true);
    const opCnt = dv.getUint32(8, true), end = 16 + dv.getUint32(12, true);
    if (end > cmdsU8.byteLength) {
      if (!destroyed) report(`bd-rhi-webgpu: truncated BDGP frame (${end} > ${cmdsU8.byteLength})`);
      failReadbacksInFrame(cmdsU8, dv, opCnt, cmdsU8.byteLength, RB_STATUS.ERROR, "truncated BDGP frame", false);
      return;
    }
    if (destroyed || lost) {
      const st = destroyed ? RB_STATUS.DESTROYED : RB_STATUS.LOST;
      failReadbacksInFrame(cmdsU8, dv, opCnt, end, st, destroyed ? "destroyed" : "device lost", false);
      return;
    }
    if (draining || opQueue.length) {
      opQueue.push({ k: "sub", cmds: cmdsU8.slice(0, end), ubo: uboU8?.byteLength ? uboU8.slice() : null, prep: null });
      return;
    }
    const prep = (flags & 1) !== 0 ? scanCustomWaits(cmdsU8, dv, opCnt, end) : null;
    if (prep?.waits.length) {
      opQueue.push({ k: "sub", cmds: cmdsU8.slice(0, end), ubo: uboU8?.byteLength ? uboU8.slice() : null, prep });
      void drainQueue();
      return;
    }
    execSubmit(cmdsU8, uboU8, dv, opCnt, end, prep?.skipOps || null);
  }

  function execSubmit(cmdsU8, uboU8, dv, opCnt, end, skipOps) {
    const uLen = uboU8 ? uboU8.byteLength : 0, uNeed = Math.max(512, uLen + 512);
    if (uNeed > uboCap) {
      if (uNeed > maxBufSize) {
        report("bd-rhi-webgpu: UBO exceeds maxBufferSize");
        failReadbacksInFrame(cmdsU8, dv, opCnt, end, RB_STATUS.ERROR, "UBO exceeds maxBufferSize", false);
        return;
      }
      uboCap = Math.min(maxBufSize, nextPow2(uNeed));
      retireResources([uboBuf], true);
      uboBuf = device.createBuffer({ size: uboCap, usage: BU.UNIFORM | BU.COPY_DST });
      sceneBg = null; clearBgCache();
    }
    if (uLen > 0) writeBuf(uboBuf, uboU8, 0);

    let p = 16;
    const has = (n) => p + n <= end;
    const u8 = () => cmdsU8[p++];
    const u16 = () => { const v = dv.getUint16(p, true); p += 2; return v; };
    const u32 = () => { const v = dv.getUint32(p, true); p += 4; return v; };
    const u64 = () => { const v = readU64(dv, p); p += 8; return v; };
    const f32 = () => { const v = dv.getFloat32(p, true); p += 4; return v; };
    const reads = [], v2Reads = [], checks = [];
    submitChecks = checks;
    const trunc = (op) => { report(`bd-rhi-webgpu: truncated BDGP opcode ${op} at ${p}/${end}`); };

    loop: for (let i = 0; i < opCnt && p < end; i++) {
      const op = u8();
      switch (op) {
        case 1: { // RHI_CONFIGURE
          if (!has(9)) { trunc(op); break loop; }
          const w = Math.max(1, Math.min(maxTexDim, u32())), h = Math.max(1, Math.min(maxTexDim, u32()));
          const csId = u8() === 1 && !noP3 ? 1 : 0;
          const wantCs = csId === 1 ? "display-p3" : "srgb";
          const cfgChanged = canvasCs !== wantCs || swapFormat !== prefSwapFormat || curToneMap !== "standard";
          if (hasRec && usedSwap && (canvas.width !== w || canvas.height !== h || cfgChanged)) flushEnc();
          else if (uploadCs !== wantCs && c2dBatch.length) flushC2dBatch();
          if (canvas.width !== w) canvas.width = w;
          if (canvas.height !== h) canvas.height = h;
          if (cfgChanged) configureSwapEx(csId, 0, 0, true);
          break;
        }
        case 2: { // RHI_CREATE_PIPELINE
          if (!has(12)) { trunc(op); break loop; }
          const id = u32(), kind = u8(), blend = u8(), target = u8(), isAsync = u8() === 1;
          const la = u32(), skip = !!skipOps?.has(i);
          if (!has(la + 4)) { trunc(op); break loop; }
          const srcA = !skip && la ? dec.decode(cmdsU8.subarray(p, p + la)) : ""; p += la;
          const lb = u32();
          if (!has(lb)) { trunc(op); break loop; }
          p += lb;
          if (!skip) createPipeline(id, kind, blend, target, isAsync, srcA);
          break;
        }
        case 3: { // RHI_FREE_PIPELINE
          if (!has(4)) { trunc(op); break loop; }
          const id = u32();
          if (!skipOps?.has(i)) {
            pipeGen.delete(id); pendingPipes.delete(id); validatingPipes.delete(id); pipes.delete(id);
            computePipeGen.delete(id); computePipes.delete(id);
          }
          break;
        }
        case 4: { // RHI_TEX_ALLOC
          if (!has(13)) { trunc(op); break loop; }
          const id = u32(), fmt = u8(), w = u32(), h = u32();
          // Staged RHI_TEX_FROM_C2D uploads use copyTextureToTexture (COPY_DST only, no RENDER_ATTACHMENT).
          const stagedC2d = fmt === 0 && i + 1 < opCnt && p + 5 <= end && cmdsU8[p] === 7
            && dv.getUint32(p + 1, true) === id && w <= C2D_STAGE_MAX && h <= Math.min(C2D_STAGE_MAX, 1024);
          allocTex(id, fmt, w, h, !stagedC2d, true);
          break;
        }
        case 5: { // RHI_TEX_WRITE
          if (!has(25)) { trunc(op); break loop; }
          const id = u32(), fmt = u8(), x = u32(), y = u32(), w = u32(), h = u32(), len = u32();
          if (!has(len)) { trunc(op); break loop; }
          uploadTexNow(id, fmt, x, y, w, h, cmdsU8.subarray(p, p + len)); p += len;
          break;
        }
        case 6: { // RHI_TEX_FROM_BMP
          if (!has(10)) { trunc(op); break loop; }
          const id = u32(), bmpId = u32(), premul = u8() !== 0, freeBmp = u8() !== 0, bmp = bitmaps?.get(bmpId);
          if (bmp && bmp.width > 0 && bmp.height > 0) copyExternal(id, bmp, bmp.width, bmp.height, premul);
          if (freeBmp) closeBmp(bmpId);
          break;
        }
        case 7: { // RHI_TEX_FROM_C2D
          if (!has(16)) { trunc(op); break loop; }
          const id = u32(), w = u32(), h = u32(), len = u32();
          if (!has(len)) { trunc(op); break loop; }
          const bwc2 = cmdsU8.subarray(p, p + len); p += len;
          if (w <= 0 || h <= 0) break;
          if (hasRec && usedTex.has(id)) flushEnc();
          else if (c2dBatchIds.has(id)) flushC2dBatch();
          const staged = w <= C2D_STAGE_MAX && h <= Math.min(C2D_STAGE_MAX, 1024);
          const e = allocTex(id, 0, w, h, !staged);
          if (!e) break;
          if (staged) {
            c2dBatch.push({ id, tex: e.tex, x: 0, y: 0, w, h, bwc2, canRender: e.canRender });
            c2dBatchIds.add(id);
            e.inited = true;
          } else {
            const capW = Math.min(maxTexDim, Math.max(256, nextPow2(w)));
            const capH = Math.min(maxTexDim, Math.max(64, nextPow2(h)));
            if (!c2dBigCanvas) {
              c2dBigCanvas = makeDomCanvas2d(capW, capH);
              c2dBigCtx = c2dBigCanvas.getContext("2d", { willReadFrequently: true });
            } else {
              if (c2dBigCanvas.width < w) c2dBigCanvas.width = capW;
              if (c2dBigCanvas.height < h) c2dBigCanvas.height = capH;
            }
            drawC2dSlot(c2dBigCanvas, c2dBigCtx, bwc2, 0, 0, w, h);
            if (copyExternalToTex(e.tex, c2dBigCanvas, w, h, true)) e.inited = true;
          }
          break;
        }
        case 8: { if (!has(4)) { trunc(op); break loop; } freeTex(u32()); break; }
        case 9: { // RHI_TEX_COPY
          if (!has(32)) { trunc(op); break loop; }
          const sid = u32(), did = u32(), sx = u32(), sy = u32(), dx = u32(), dy = u32(), w = u32(), h = u32();
          const s = texs.get(sid), d = texs.get(did);
          if (!s || !d || !s.canCopySrc || !d.canCopyDst) break;
          const cw = Math.min(w, s.w - sx, d.w - dx), ch = Math.min(h, s.h - sy, d.h - dy);
          if (cw <= 0 || ch <= 0) break;
          endPass();
          if (s.canRender && !s.inited) clearTex(s, sid);
          if (d.canRender && !d.inited) clearTex(d, did);
          getEnc().copyTextureToTexture(
            { texture: s.tex, origin: [sx, sy, 0] }, { texture: d.tex, origin: [dx, dy, 0] }, [cw, ch, 1],
          );
          hasRec = true; d.inited = true; usedTex.add(sid); usedTex.add(did);
          break;
        }
        case 10: { if (!has(4)) { trunc(op); break loop; } closeBmp(u32()); break; }
        case 11: { // RHI_BEGIN_PASS
          if (!has(21)) { trunc(op); break loop; }
          const tid = u32(), clear = u8() !== 0, r = f32(), g = f32(), b = f32(), a = f32();
          endPass();
          const e = tid ? texs.get(tid) : null;
          if (tid && (!e || !e.canRender || e.fmt === 15)) {
            if (tid && e) report(`bd-rhi-webgpu: BEGIN_PASS tex ${tid} is not a color render target`);
            break;
          }
          const st = tid ? null : ctx.getCurrentTexture();
          const view = tid ? ((e.dim === 0 && e.mips === 1) ? e.view : getTexView(e, "2d", 0, 0)) : st.createView();
          if (!view) break;
          curW = tid ? e.w : st.width; curH = tid ? e.h : st.height;
          if (tid) usedTex.add(tid); else usedSwap = true;
          const doClear = clear || !!(e && !e.inited);
          const clearValue = clear ? { r, g, b, a } : { r: 0, g: 0, b: 0, a: 0 };
          if (e) e.inited = true;
          pass = getEnc().beginRenderPass({
            colorAttachments: [{ view, loadOp: doClear ? "clear" : "load", storeOp: "store", clearValue }],
          });
          hasRec = true; vbBound = false; ibBound = false; boundPipe = null; lastSceneOff = -1;
          break;
        }
        case 12: endRenderPass(); break;
        case 13: case 14: { // RHI_SET_VIEWPORT / RHI_SET_SCISSOR
          if (!has(16)) { trunc(op); break loop; }
          const x = u32(), y = u32(), w = u32(), h = u32();
          if (!pass) break;
          const cx = Math.min(x, curW), cy = Math.min(y, curH), cw = Math.min(w, curW - cx), ch = Math.min(h, curH - cy);
          if (op === 13) pass.setViewport(cx, cy, cw, ch, 0, 1); else pass.setScissorRect(cx, cy, cw, ch);
          break;
        }
        case 15: { // RHI_SET_PIPELINE
          if (!has(8)) { trunc(op); break loop; }
          const id = u32(), fb = u32();
          curPipe = getPipe(id) || getPipe(fb) || null;
          if (!pass || !curPipe) break;
          if (boundPipe !== curPipe) {
            if (!curPipe.lay.hasScene || !boundPipe?.lay.hasScene) lastSceneOff = -1;
            pass.setPipeline(curPipe.pipe);
            boundPipe = curPipe;
          }
          if (curPipe.lay.hasVb) {
            if (!vbBound) { pass.setVertexBuffer(0, bufs[3].buf); vbBound = true; }
            if (!ibBound) { pass.setIndexBuffer(bufs[4].buf, "uint32"); ibBound = true; }
          }
          break;
        }
        case 16: { // RHI_BIND
          if (!has(26)) { trunc(op); break loop; }
          const fOff = u32(), dOff = u32(); p += 4;
          const t0 = u32(), t1 = u32(), t2 = u32(), samp = u8(); p += 1;
          if (!pass || !curPipe) break;
          const lay = curPipe.lay;
          if (lay.hasScene && fOff !== lastSceneOff) { dynOff[0] = fOff; pass.setBindGroup(0, getSceneBg(), dynOff, 0, 1); lastSceneOff = fOff; }
          if (lay.bgl) {
            dynOff[0] = dOff;
            pass.setBindGroup(lay.hasScene ? 1 : 0, getDrawBg(curPipe.kind, lay, t0, t1, t2, samp & 3), dynOff, 0, 1);
            if (t0) usedTex.add(t0); if (t1) usedTex.add(t1); if (t2) usedTex.add(t2);
          }
          break;
        }
        case 17: { // RHI_DRAW
          if (!has(16)) { trunc(op); break loop; }
          const vc = u32(), ic = u32(), fv = u32(), fi = u32();
          if (pass && curPipe) pass.draw(vc, ic, fv, fi);
          break;
        }
        case 18: { // RHI_DRAW_INDEXED
          if (!has(20)) { trunc(op); break loop; }
          const ic = u32(), inst = u32(), fi = u32(), bv = dv.getInt32(p, true); p += 4; const fInst = u32();
          if (pass && curPipe) pass.drawIndexed(ic, inst, fi, bv, fInst);
          break;
        }
        case 19: { // RHI_READ_PIXEL
          if (!has(16)) { trunc(op); break loop; }
          const tid = u32(), x = u32(), y = u32(), reqId = u32(), e = texs.get(tid);
          if (!e || e.fmt > 2 || !e.canCopySrc) {
            if (e && e.fmt > 2) report(`bd-rhi-webgpu: RHI_READ_PIXEL on v2 fmt ${e.fmt} (use RHI_READ_PIXEL_F32)`);
            queueMicrotask(() => { if (!destroyed) safe(() => onReadPixel?.(reqId, 0, 0, 0, 0)); });
            break;
          }
          endPass();
          const rb = device.createBuffer({ size: 256, usage: BU.MAP_READ | BU.COPY_DST });
          const origin = [Math.min(x, e.w - 1), Math.min(y, e.h - 1), 0];
          getEnc().copyTextureToBuffer({ texture: e.tex, origin }, { buffer: rb, bytesPerRow: 256 }, [1, 1, 1]);
          hasRec = true; usedTex.add(tid);
          const item = { rb, reqId, bpr: 256, w: 1, h: 1, isR8: e.fmt === 1, done: false };
          pendingV1Pixels.set(reqId, item);
          reads.push(item);
          break;
        }
        case 20: { // RHI_EXPORT_TEX
          if (!has(18)) { trunc(op); break loop; }
          const tid = u32(), w = u32(), h = u32(), fmt = u8(), q = u8(), reqId = u32(), e = texs.get(tid);
          if (!e || (e.fmt !== 0 && e.fmt !== 2) || !e.canCopySrc) {
            const err = new Error(`bd-rhi-webgpu: RHI_EXPORT_TEX invalid tex ${tid}`);
            report(err);
            failExport(reqId, err);
            break;
          }
          const ew = Math.min(w || e.w, e.w), eh = Math.min(h || e.h, e.h), bpr = alignUp(ew * 4, 256);
          if (ew <= 0 || eh <= 0) { failExport(reqId); break; }
          endPass();
          let rb = null;
          try {
            rb = device.createBuffer({ size: bpr * eh, usage: BU.MAP_READ | BU.COPY_DST });
            getEnc().copyTextureToBuffer({ texture: e.tex }, { buffer: rb, bytesPerRow: bpr, rowsPerImage: eh }, [ew, eh, 1]);
          } catch (err) {
            if (rb) safe(() => rb.destroy());
            failExport(reqId, err);
            report(err);
            break;
          }
          hasRec = true; usedTex.add(tid);
          const mime = EXP_MIMES[fmt] || "image/png", quality = Math.max(0.01, Math.min(1, (q || 92) / 100));
          reads.push({ rb, reqId, bpr, w: ew, h: eh, mime, quality, done: false });
          break;
        }

        // ---- BDGP v2 opcodes (21..43) ----
        case 21: { // RHI_TEX_ALLOC_EX
          if (!has(20)) { trunc(op); break loop; }
          const id = u32(), fmt = u8(), dim = u8(), mips = u8(), usage = u8(), w = u32(), h = u32(), d = u32();
          allocTexEx(id, fmt, dim, mips, usage, w, h, d);
          break;
        }
        case 22: { // RHI_TEX_WRITE_3D
          if (!has(34)) { trunc(op); break loop; }
          const id = u32(), fmt = u8(), mip = u8();
          const x = u32(), y = u32(), z = u32(), w = u32(), h = u32(), d = u32(), len = u32();
          if (!has(len)) { trunc(op); break loop; }
          writeTexSub(id, fmt, mip, x, y, z, w, h, d, cmdsU8.subarray(p, p + len), true);
          p += len;
          break;
        }
        case 23: { // RHI_CONFIGURE_EX
          if (!has(12)) { trunc(op); break loop; }
          const w = Math.max(1, Math.min(maxTexDim, u32())), h = Math.max(1, Math.min(maxTexDim, u32()));
          const csId = u8(), swapFmtId = u8(), toneMapId = u8(); p += 1; // flags reserved
          if (csId >= CS_NAMES.length || swapFmtId > 1 || toneMapId > 1) {
            report(`bd-rhi-webgpu: RHI_CONFIGURE_EX invalid args cs=${csId} swap=${swapFmtId} tm=${toneMapId}`);
            break;
          }
          const hdrNow = isHdrDisplay();
          const wantUp = (csId === 1 || csId === 3) && !noP3 ? "display-p3" : "srgb";
          const cfgChanged = csId !== wantCsId || swapFmtId !== wantSwapFmtId || toneMapId !== wantToneMapId
            || (toneMapId === 1 && swapFmtId === 1 && hdrNow !== lastHdrDisplay);
          if (hasRec && usedSwap && (canvas.width !== w || canvas.height !== h || cfgChanged)) flushEnc();
          else if (uploadCs !== wantUp && c2dBatch.length) flushC2dBatch();
          if (canvas.width !== w) canvas.width = w;
          if (canvas.height !== h) canvas.height = h;
          if (cfgChanged) {
            if (!configureSwapEx(csId, swapFmtId, toneMapId, true)) {
              report("bd-rhi-webgpu: RHI_CONFIGURE_EX failed to configure swapchain");
            }
          }
          break;
        }
        case 24: { // RHI_BUF_ALLOC
          if (!has(16)) { trunc(op); break loop; }
          const id = u32(), usage = u32(), size = u64();
          allocDynBuf(id, usage, size);
          break;
        }
        case 25: { // RHI_BUF_FREE
          if (!has(4)) { trunc(op); break loop; }
          freeDynBuf(u32());
          break;
        }
        case 26: { // RHI_BUF_COPY
          if (!has(32)) { trunc(op); break loop; }
          const sid = u32(), did = u32(), sOff = u64(), dOff = u64(), size = u64();
          const s = dynBufs.get(sid), d = dynBufs.get(did);
          if (!s || !d) { report(`bd-rhi-webgpu: RHI_BUF_COPY unknown buf ${sid}->${did}`); break; }
          if (sid === did) { report(`bd-rhi-webgpu: RHI_BUF_COPY src === dst (${sid})`); break; }
          if (!s.canCopySrc || !d.canCopyDst) { report(`bd-rhi-webgpu: RHI_BUF_COPY missing COPY usage ${sid}->${did}`); break; }
          if (sOff < 0 || dOff < 0 || size < 0 || (sOff % 4) !== 0 || (dOff % 4) !== 0 || (size % 4) !== 0) {
            report(`bd-rhi-webgpu: RHI_BUF_COPY unaligned (${sOff}, ${dOff}, ${size})`); break;
          }
          if (sOff + size > s.size || dOff + size > d.size) {
            report(`bd-rhi-webgpu: RHI_BUF_COPY OOB ${sid}->${did}`); break;
          }
          if (size === 0) break;
          endPass();
          getEnc().copyBufferToBuffer(s.buf, sOff, d.buf, dOff, size);
          hasRec = true; usedBuf.add(sid); usedBuf.add(did);
          break;
        }
        case 27: { // RHI_BUF_READBACK
          if (!has(25)) { trunc(op); break loop; }
          const bid = u32(), off = u64(), len = u32(), flags = u8(), jobId = u32(), reqId = u32();
          const b = dynBufs.get(bid);
          if (!b) { failReadbackAsync(reqId, RB_KIND.BUF, 0, flags, jobId, RB_STATUS.ERROR, `bd-rhi-webgpu: BUF_READBACK unknown buf ${bid}`); break; }
          if (!b.canCopySrc) { failReadbackAsync(reqId, RB_KIND.BUF, 0, flags, jobId, RB_STATUS.ERROR, `bd-rhi-webgpu: BUF_READBACK buf ${bid} lacks COPY_SRC`); break; }
          if (off < 0 || len === 0 || off + len > b.size) {
            failReadbackAsync(reqId, RB_KIND.BUF, 0, flags, jobId, RB_STATUS.ERROR, `bd-rhi-webgpu: BUF_READBACK OOB buf ${bid} off=${off} len=${len}`); break;
          }
          const alignedOff = Math.floor(off / 4) * 4, lead = off - alignedOff, copyLen = alignUp(lead + len, 4);
          if (copyLen > maxBufSize || alignedOff + copyLen > b.cap) {
            failReadbackAsync(reqId, RB_KIND.BUF, 0, flags, jobId, RB_STATUS.ERROR, `bd-rhi-webgpu: BUF_READBACK size exceeds limit`); break;
          }
          const rec = registerReadback(reqId, RB_KIND.BUF, 0, len, 1, flags, jobId);
          if (!rec) break;
          try {
            endPass();
            rec.rb = device.createBuffer({ size: copyLen, usage: BU.MAP_READ | BU.COPY_DST });
            getEnc().copyBufferToBuffer(b.buf, alignedOff, rec.rb, 0, copyLen);
            hasRec = true; usedBuf.add(bid);
            v2Reads.push({ rec, lead, len });
          } catch (err) {
            const msg = String(err?.message || err);
            report(msg);
            queueMicrotask(() => settleReadback(rec, RB_STATUS.ERROR, null, msg));
          }
          break;
        }
        case 28: { // RHI_TEX_READBACK
          if (!has(32)) { trunc(op); break loop; }
          const tid = u32(), mip = u8(), layer = u16();
          const x = u32(), y = u32(), w = u32(), h = u32(), flags = u8(), jobId = u32(), reqId = u32();
          const e = texs.get(tid), fi = e ? TEX_FMTS[e.fmt] : null;
          if (!e || !fi || fi.bpp === 0) {
            failReadbackAsync(reqId, RB_KIND.TEX, e ? e.fmt : 0, flags, jobId, RB_STATUS.ERROR, `bd-rhi-webgpu: TEX_READBACK invalid tex ${tid}`); break;
          }
          if (!e.canCopySrc) {
            failReadbackAsync(reqId, RB_KIND.TEX, e.fmt, flags, jobId, RB_STATUS.ERROR, `bd-rhi-webgpu: TEX_READBACK tex ${tid} lacks COPY_SRC`); break;
          }
          const mw = Math.max(1, e.w >>> mip), mh = Math.max(1, e.h >>> mip);
          const md = e.dim === 1 ? Math.max(1, e.d >>> mip) : e.d;
          if (mip >= e.mips || layer >= md || w === 0 || h === 0 || x + w > mw || y + h > mh) {
            failReadbackAsync(reqId, RB_KIND.TEX, e.fmt, flags, jobId, RB_STATUS.ERROR, `bd-rhi-webgpu: TEX_READBACK OOB tex ${tid}`); break;
          }
          const rowBytes = w * fi.bpp, bpr = alignUp(rowBytes, 256), total = bpr * h;
          if (total > maxBufSize) {
            failReadbackAsync(reqId, RB_KIND.TEX, e.fmt, flags, jobId, RB_STATUS.ERROR, `bd-rhi-webgpu: TEX_READBACK ${total}B > ${maxBufSize}`); break;
          }
          const rec = registerReadback(reqId, RB_KIND.TEX, e.fmt, w, h, flags, jobId);
          if (!rec) break;
          try {
            endPass();
            rec.rb = device.createBuffer({ size: total, usage: BU.MAP_READ | BU.COPY_DST });
            getEnc().copyTextureToBuffer(
              { texture: e.tex, mipLevel: mip, origin: [x, y, layer] },
              { buffer: rec.rb, bytesPerRow: bpr, rowsPerImage: h },
              [w, h, 1],
            );
            hasRec = true; usedTex.add(tid);
            v2Reads.push({ rec, bpr, rowBytes });
          } catch (err) {
            const msg = String(err?.message || err);
            report(msg);
            queueMicrotask(() => settleReadback(rec, RB_STATUS.ERROR, null, msg));
          }
          break;
        }
        case 29: { // RHI_CREATE_COMPUTE
          if (!has(8)) { trunc(op); break loop; }
          const pipeId = u32(), layoutId = u8(), isAsync = u8() === 1, el = u16();
          if (!has(el + 4)) { trunc(op); break loop; }
          const entry = el ? dec.decode(cmdsU8.subarray(p, p + el)) : "main"; p += el;
          const wl = u32();
          if (!has(wl)) { trunc(op); break loop; }
          const wgsl = wl ? dec.decode(cmdsU8.subarray(p, p + wl)) : ""; p += wl;
          createComputePipeline(pipeId, layoutId, isAsync, entry, wgsl);
          break;
        }
        case 30: { // RHI_BEGIN_COMPUTE
          endPass();
          cpass = getEnc().beginComputePass();
          hasRec = true; curCompPipe = null; compBound = false;
          break;
        }
        case 31: { // RHI_END_COMPUTE
          endComputePass();
          break;
        }
        case 32: { // RHI_BIND_COMPUTE
          if (!has(5)) { trunc(op); break loop; }
          const pipeId = u32(), count = u8();
          if (!has(count * 18)) { trunc(op); break loop; }
          const start = p; p += count * 18;
          compBound = false;
          if (count > 16) { report(`bd-rhi-webgpu: RHI_BIND_COMPUTE count ${count} > 16`); break; }
          if (!cpass) { report("bd-rhi-webgpu: RHI_BIND_COMPUTE outside compute pass"); break; }
          const cp = computePipes.get(pipeId);
          if (!cp) { report(`bd-rhi-webgpu: RHI_BIND_COMPUTE unknown pipe ${pipeId}`); break; }
          const lay = cp.lay;
          if (count !== lay.count) {
            report(`bd-rhi-webgpu: RHI_BIND_COMPUTE pipe ${pipeId} count ${count} != layout ${lay.count}`); break;
          }
          const entries = [], dynMap = lay.dynBindings.length ? new Map() : null;
          const seen = new Set(), touchTex = [], touchBuf = [], markInit = [];
          let ok = true;
          for (let k = 0, q = start; k < count; k++, q += 18) {
            const binding = cmdsU8[q], kind = cmdsU8[q + 1];
            const id = dv.getUint32(q + 2, true), mip = cmdsU8[q + 6], layer = dv.getUint16(q + 7, true);
            // q + 9 is pad:u8
            const off = dv.getUint32(q + 10, true), len = dv.getUint32(q + 14, true);
            const meta = lay.byBinding.get(binding);
            if (!meta || seen.has(binding) || meta.kind !== kind) {
              report(`bd-rhi-webgpu: RHI_BIND_COMPUTE pipe ${pipeId} bad binding ${binding} kind=${kind}`);
              ok = false; break;
            }
            seen.add(binding);
            if (kind === 0) { // UBO_RING
              const size = len > 0 ? len : (uboCap - off);
              if (size <= 0 || off + size > uboCap || (off % minUboAlign) !== 0) {
                report(`bd-rhi-webgpu: RHI_BIND_COMPUTE UBO_RING invalid off=${off} len=${len}`);
                ok = false; break;
              }
              if (meta.dyn) { entries.push({ binding, resource: { buffer: uboBuf, offset: 0, size } }); dynMap.set(binding, off); }
              else entries.push({ binding, resource: { buffer: uboBuf, offset: off, size } });
            } else if (kind === 1) { // BUF
              const br = id >= 16 ? dynBufs.get(id) : (id <= 2 ? bufs[id] : null);
              if (!br) { report(`bd-rhi-webgpu: RHI_BIND_COMPUTE unknown buf ${id}`); ok = false; break; }
              const needUsage = meta.bufType === "uniform" ? BU.UNIFORM : BU.STORAGE;
              if (!(br.usage & needUsage)) { report(`bd-rhi-webgpu: RHI_BIND_COMPUTE buf ${id} lacks ${meta.bufType} usage`); ok = false; break; }
              const align = meta.bufType === "uniform" ? minUboAlign : minStorAlign;
              const size = len > 0 ? len : (br.size - off);
              if (size <= 0 || off + size > br.cap || (off % align) !== 0) {
                report(`bd-rhi-webgpu: RHI_BIND_COMPUTE buf ${id} invalid off=${off} len=${len}`);
                ok = false; break;
              }
              if (meta.dyn) { entries.push({ binding, resource: { buffer: br.buf, offset: 0, size } }); dynMap.set(binding, off); }
              else entries.push({ binding, resource: { buffer: br.buf, offset: off, size } });
              if (id >= 16) touchBuf.push(id);
            } else if (kind === 2) { // TEX_VIEW
              if (id === 0) {
                if (meta.st === "depth") { report("bd-rhi-webgpu: RHI_BIND_COMPUTE depth slot requires a valid tex"); ok = false; break; }
                entries.push({ binding, resource: pickDummy(meta.viewDim, meta.st) });
              } else {
                const e = texs.get(id);
                const v = (e && e.canSample && isSampleCompat(e, meta.st)) ? getTexView(e, meta.viewDim, mip, layer) : null;
                if (!v) { report(`bd-rhi-webgpu: RHI_BIND_COMPUTE invalid TEX_VIEW ${id} (${meta.viewDim}/${meta.st})`); ok = false; break; }
                entries.push({ binding, resource: v });
                touchTex.push(id);
              }
            } else if (kind === 3) { // STORAGE_TEX
              const e = texs.get(id);
              const useMip = mip === 0xff ? 0 : mip;
              const v = (e && e.canStorage && e.fmt === meta.fmt) ? getTexView(e, meta.viewDim, useMip, layer) : null;
              if (!v) { report(`bd-rhi-webgpu: RHI_BIND_COMPUTE invalid STORAGE_TEX ${id} (fmt=${meta.fmt})`); ok = false; break; }
              entries.push({ binding, resource: v });
              touchTex.push(id);
              if (meta.access !== "read-only") markInit.push(e);
            } else if (kind === 4) { // SAMPLER
              if (meta.sType === "comparison") {
                entries.push({ binding, resource: (compSampler ||= device.createSampler({ compare: "less" })) });
              } else {
                const si = meta.sType === "non-filtering" ? ((id & 3) | 1) : (id & 3);
                entries.push({ binding, resource: samplers[si] });
              }
            }
          }
          if (!ok) break;
          try {
            const bg = device.createBindGroup({ layout: lay.bgl, entries });
            if (curCompPipe !== cp) { cpass.setPipeline(cp.pipe); curCompPipe = cp; }
            if (dynMap) cpass.setBindGroup(0, bg, lay.dynBindings.map((b) => dynMap.get(b)));
            else cpass.setBindGroup(0, bg);
            for (const tid of touchTex) usedTex.add(tid);
            for (const bid of touchBuf) usedBuf.add(bid);
            for (const e of markInit) e.inited = true;
            compBound = true;
          } catch (err) {
            report(err);
          }
          break;
        }
        case 33: { // RHI_DISPATCH — reject OOB, NEVER silently clamp!
          if (!has(12)) { trunc(op); break loop; }
          const gx = u32(), gy = u32(), gz = u32();
          if (gx > maxWgPerDim || gy > maxWgPerDim || gz > maxWgPerDim) {
            report(`bd-rhi-webgpu: RHI_DISPATCH OOB (${gx},${gy},${gz}) > maxComputeWorkgroupsPerDimension (${maxWgPerDim})`);
            break;
          }
          if (!cpass || !compBound) { report("bd-rhi-webgpu: RHI_DISPATCH without active bound compute pass"); break; }
          cpass.dispatchWorkgroups(gx, gy, gz);
          break;
        }
        case 34: { // RHI_DISPATCH_INDIRECT
          if (!has(12)) { trunc(op); break loop; }
          const bid = u32(), off = u64();
          const b = dynBufs.get(bid);
          if (!b || !b.canIndirect) { report(`bd-rhi-webgpu: RHI_DISPATCH_INDIRECT buf ${bid} missing or lacks INDIRECT (0x0100)`); break; }
          if (off < 0 || (off % 4) !== 0 || off + 12 > b.size) {
            report(`bd-rhi-webgpu: RHI_DISPATCH_INDIRECT buf ${bid} invalid offset ${off}`); break;
          }
          if (!cpass || !compBound) { report("bd-rhi-webgpu: RHI_DISPATCH_INDIRECT without active bound compute pass"); break; }
          cpass.dispatchWorkgroupsIndirect(b.buf, off);
          usedBuf.add(bid);
          break;
        }
        case 35: { // RHI_READ_PIXEL_F32
          if (!has(19)) { trunc(op); break loop; }
          const tid = u32(), mip = u8(), layer = u16(), x = u32(), y = u32(), reqId = u32();
          const e = texs.get(tid), fi = e ? TEX_FMTS[e.fmt] : null;
          if (!e || !fi || fi.bpp === 0 || !e.canCopySrc) {
            failReadbackAsync(reqId, RB_KIND.PIXEL_F32, 4, 0, 0, RB_STATUS.ERROR, `bd-rhi-webgpu: READ_PIXEL_F32 invalid tex ${tid}`); break;
          }
          const mw = Math.max(1, e.w >>> mip), mh = Math.max(1, e.h >>> mip);
          const md = e.dim === 1 ? Math.max(1, e.d >>> mip) : e.d;
          if (mip >= e.mips || layer >= md || x >= mw || y >= mh) {
            failReadbackAsync(reqId, RB_KIND.PIXEL_F32, 4, 0, 0, RB_STATUS.ERROR, `bd-rhi-webgpu: READ_PIXEL_F32 OOB tex ${tid} (${x},${y})`); break;
          }
          const rec = registerReadback(reqId, RB_KIND.PIXEL_F32, 4, 1, 1, 0, 0);
          if (!rec) break;
          try {
            endPass();
            rec.rb = device.createBuffer({ size: 256, usage: BU.MAP_READ | BU.COPY_DST });
            getEnc().copyTextureToBuffer(
              { texture: e.tex, mipLevel: mip, origin: [x, y, layer] },
              { buffer: rec.rb, bytesPerRow: 256, rowsPerImage: 1 },
              [1, 1, 1],
            );
            hasRec = true; usedTex.add(tid);
            v2Reads.push({ rec, srcFmt: e.fmt });
          } catch (err) {
            const msg = String(err?.message || err);
            report(msg);
            queueMicrotask(() => settleReadback(rec, RB_STATUS.ERROR, null, msg));
          }
          break;
        }
        case 36: { // RHI_COPY_TEX_TO_BUF
          if (!has(39)) { trunc(op); break loop; }
          const tid = u32(), mip = u8(), layer = u16();
          const x = u32(), y = u32(), w = u32(), h = u32();
          const bid = u32(), off = u64(), bpr = u32();
          const e = texs.get(tid), fi = e ? TEX_FMTS[e.fmt] : null, b = dynBufs.get(bid);
          if (!e || !fi || fi.bpp === 0 || !b) { report(`bd-rhi-webgpu: COPY_TEX_TO_BUF invalid ${tid}->${bid}`); break; }
          if (!e.canCopySrc || !b.canCopyDst) { report(`bd-rhi-webgpu: COPY_TEX_TO_BUF missing COPY usage ${tid}->${bid}`); break; }
          const mw = Math.max(1, e.w >>> mip), mh = Math.max(1, e.h >>> mip);
          const md = e.dim === 1 ? Math.max(1, e.d >>> mip) : e.d;
          const rowBytes = w * fi.bpp;
          if (mip >= e.mips || layer >= md || w === 0 || h === 0 || x + w > mw || y + h > mh) {
            report(`bd-rhi-webgpu: COPY_TEX_TO_BUF tex OOB ${tid}`); break;
          }
          if ((bpr % 256) !== 0 || bpr < rowBytes || off < 0 || (off % fi.bpp) !== 0 || off + (h - 1) * bpr + rowBytes > b.size) {
            report(`bd-rhi-webgpu: COPY_TEX_TO_BUF invalid bpr=${bpr} off=${off}`); break;
          }
          endPass();
          getEnc().copyTextureToBuffer(
            { texture: e.tex, mipLevel: mip, origin: [x, y, layer] },
            { buffer: b.buf, offset: off, bytesPerRow: bpr, rowsPerImage: h },
            [w, h, 1],
          );
          hasRec = true; usedTex.add(tid); usedBuf.add(bid);
          break;
        }
        case 37: { // RHI_COPY_BUF_TO_TEX
          if (!has(39)) { trunc(op); break loop; }
          const bid = u32(), off = u64(), bpr = u32();
          const tid = u32(), mip = u8(), layer = u16();
          const x = u32(), y = u32(), w = u32(), h = u32();
          const b = dynBufs.get(bid), e = texs.get(tid), fi = e ? TEX_FMTS[e.fmt] : null;
          if (!b || !e || !fi || fi.bpp === 0) { report(`bd-rhi-webgpu: COPY_BUF_TO_TEX invalid ${bid}->${tid}`); break; }
          if (!b.canCopySrc || !e.canCopyDst) { report(`bd-rhi-webgpu: COPY_BUF_TO_TEX missing COPY usage ${bid}->${tid}`); break; }
          const mw = Math.max(1, e.w >>> mip), mh = Math.max(1, e.h >>> mip);
          const md = e.dim === 1 ? Math.max(1, e.d >>> mip) : e.d;
          const rowBytes = w * fi.bpp;
          if (mip >= e.mips || layer >= md || w === 0 || h === 0 || x + w > mw || y + h > mh) {
            report(`bd-rhi-webgpu: COPY_BUF_TO_TEX tex OOB ${tid}`); break;
          }
          if ((bpr % 256) !== 0 || bpr < rowBytes || off < 0 || (off % fi.bpp) !== 0 || off + (h - 1) * bpr + rowBytes > b.size) {
            report(`bd-rhi-webgpu: COPY_BUF_TO_TEX invalid bpr=${bpr} off=${off}`); break;
          }
          endPass();
          getEnc().copyBufferToTexture(
            { buffer: b.buf, offset: off, bytesPerRow: bpr, rowsPerImage: h },
            { texture: e.tex, mipLevel: mip, origin: [x, y, layer] },
            [w, h, 1],
          );
          hasRec = true; e.inited = true; usedBuf.add(bid); usedTex.add(tid);
          break;
        }
        case 38: { // RHI_CREATE_COMPUTE_LAYOUT
          if (!has(2)) { trunc(op); break loop; }
          const layoutId = u8(), count = u8();
          if (!has(count * 5)) { trunc(op); break loop; }
          const raw = new Array(count);
          for (let k = 0; k < count; k++) {
            raw[k] = { binding: u8(), kind: u8(), dim: u8(), sof: u8(), flags: u8() };
          }
          if (count > 16) { report(`bd-rhi-webgpu: RHI_CREATE_COMPUTE_LAYOUT ${layoutId} count ${count} > 16`); break; }
          createComputeLayout(layoutId, raw);
          break;
        }
        case 39: { // RHI_TEX_FROM_HOST_BUF
          if (!has(28)) { trunc(op); break loop; }
          const tid = u32(), hbid = u32(), mip = u8(), layer = u16();
          const x = u32(), y = u32(), w = u32(), h = u32(), freeFlag = u8() !== 0;
          const hb = asU8(hostBufs.get(hbid)), e = texs.get(tid);
          if (!hb) report(`bd-rhi-webgpu: TEX_FROM_HOST_BUF unknown host_buf ${hbid}`);
          else if (!e) report(`bd-rhi-webgpu: TEX_FROM_HOST_BUF unknown tex ${tid}`);
          else writeTexSub(tid, e.fmt, mip, x, y, layer, w, h, 1, hb, true);
          if (freeFlag) hostBufs.delete(hbid);
          break;
        }
        case 40: { // RHI_BUF_FROM_HOST_BUF
          if (!has(17)) { trunc(op); break loop; }
          const bid = u32(), hbid = u32(), dstOff = u64(), freeFlag = u8() !== 0;
          const hb = asU8(hostBufs.get(hbid)), rec = bid >= 16 ? dynBufs.get(bid) : null;
          if (!hb) report(`bd-rhi-webgpu: BUF_FROM_HOST_BUF unknown host_buf ${hbid}`);
          else if (!rec) report(`bd-rhi-webgpu: BUF_FROM_HOST_BUF unknown buf ${bid}`);
          else if (!rec.canCopyDst) report(`bd-rhi-webgpu: BUF_FROM_HOST_BUF buf ${bid} lacks COPY_DST`);
          else if (dstOff < 0 || (dstOff % 4) !== 0 || dstOff + hb.byteLength > rec.size) {
            report(`bd-rhi-webgpu: BUF_FROM_HOST_BUF invalid dst_off=${dstOff} len=${hb.byteLength} (size=${rec.size})`);
          } else if (hb.byteLength > 0) {
            if (hasRec && usedBuf.has(bid)) flushEnc();
            writeBuf(rec.buf, hb, dstOff);
          }
          if (freeFlag) hostBufs.delete(hbid);
          break;
        }
        case 41: { // RHI_FREE_HOST_BUF
          if (!has(4)) { trunc(op); break loop; }
          hostBufs.delete(u32());
          break;
        }
        case 42: { // RHI_BIND_EX
          if (!has(13)) { trunc(op); break loop; }
          const fOff = u32(), dOff = u32(); p += 4; // draw_ubo_len
          const texCnt = u8();
          if (!has(texCnt * 7 + 3)) { trunc(op); break loop; }
          if (texCnt > 6) {
            p += texCnt * 7 + 3;
            report(`bd-rhi-webgpu: RHI_BIND_EX tex_cnt ${texCnt} > 6`);
            break;
          }
          for (let k = 0; k < texCnt; k++) {
            exTid[k] = u32(); exMip[k] = u8(); exLayer[k] = u16();
          }
          const samp = u16(); p += 1; // y_flip
          if (!pass || !curPipe) break;
          const lay = curPipe.lay;
          if (lay.hasScene && fOff !== lastSceneOff) { dynOff[0] = fOff; pass.setBindGroup(0, getSceneBg(), dynOff, 0, 1); lastSceneOff = fOff; }
          if (lay.bgl) {
            dynOff[0] = dOff;
            pass.setBindGroup(lay.hasScene ? 1 : 0, getDrawBgEx(curPipe.kind, lay, texCnt, exTid, exMip, exLayer, samp & 3), dynOff, 0, 1);
            for (let k = 0; k < texCnt; k++) if (exTid[k]) usedTex.add(exTid[k]);
          }
          break;
        }
        case 43: { // RHI_BEGIN_PASS_MRT
          if (!has(49)) { trunc(op); break loop; }
          const c0Id = u32(), c1Id = u32(), dId = u32(), clearMask = u8();
          const c0r = f32(), c0g = f32(), c0b = f32(), c0a = f32();
          const c1r = f32(), c1g = f32(), c1b = f32(), c1a = f32();
          const dClear = f32();
          endPass();
          const e0 = c0Id ? texs.get(c0Id) : null;
          const e1 = c1Id ? texs.get(c1Id) : null;
          const ed = dId ? texs.get(dId) : null;
          if (c0Id && (!e0 || !e0.canRender || e0.fmt === 15)) { report(`bd-rhi-webgpu: BEGIN_PASS_MRT invalid c0 ${c0Id}`); break; }
          if (c1Id && (!e1 || !e1.canRender || e1.fmt === 15)) { report(`bd-rhi-webgpu: BEGIN_PASS_MRT invalid c1 ${c1Id}`); break; }
          if (dId && (!ed || !ed.canRender || ed.fmt !== 15)) { report(`bd-rhi-webgpu: BEGIN_PASS_MRT invalid depth ${dId}`); break; }
          const st = c0Id ? null : ctx.getCurrentTexture();
          const pw = c0Id ? e0.w : st.width, ph = c0Id ? e0.h : st.height;
          if ((e1 && (e1.w !== pw || e1.h !== ph)) || (ed && (ed.w !== pw || ed.h !== ph))) {
            report(`bd-rhi-webgpu: BEGIN_PASS_MRT attachment size mismatch (${pw}x${ph})`); break;
          }
          const v0 = c0Id ? ((e0.dim === 0 && e0.mips === 1) ? e0.view : getTexView(e0, "2d", 0, 0)) : st.createView();
          const v1 = e1 ? ((e1.dim === 0 && e1.mips === 1) ? e1.view : getTexView(e1, "2d", 0, 0)) : null;
          const vd = ed ? ((ed.dim === 0 && ed.mips === 1) ? ed.view : getTexView(ed, "2d", 0, 0)) : null;
          if (!v0 || (e1 && !v1) || (ed && !vd)) { report("bd-rhi-webgpu: BEGIN_PASS_MRT invalid attachment view"); break; }
          const clr0 = !!(clearMask & 1), do0 = clr0 || !!(e0 && !e0.inited);
          const colorAttachments = [{
            view: v0, loadOp: do0 ? "clear" : "load", storeOp: "store",
            clearValue: clr0 ? { r: c0r, g: c0g, b: c0b, a: c0a } : { r: 0, g: 0, b: 0, a: 0 },
          }];
          if (e1) {
            const clr1 = !!(clearMask & 2), do1 = clr1 || !e1.inited;
            colorAttachments.push({
              view: v1, loadOp: do1 ? "clear" : "load", storeOp: "store",
              clearValue: clr1 ? { r: c1r, g: c1g, b: c1b, a: c1a } : { r: 0, g: 0, b: 0, a: 0 },
            });
          }
          const desc = { colorAttachments };
          if (ed) {
            const clrD = !!(clearMask & 4), doD = clrD || !ed.inited;
            const dVal = Number.isFinite(dClear) ? Math.max(0, Math.min(1, dClear)) : 1;
            desc.depthStencilAttachment = {
              view: vd, depthLoadOp: doD ? "clear" : "load", depthStoreOp: "store",
              depthClearValue: clrD ? dVal : 1,
            };
          }
          curW = pw; curH = ph;
          if (c0Id) { usedTex.add(c0Id); e0.inited = true; } else usedSwap = true;
          if (e1) { usedTex.add(c1Id); e1.inited = true; }
          if (ed) { usedTex.add(dId); ed.inited = true; }
          pass = getEnc().beginRenderPass(desc);
          hasRec = true; vbBound = false; ibBound = false; boundPipe = null; lastSceneOff = -1;
          break;
        }
        default:
          report(`bd-rhi-webgpu: unknown BDGP opcode ${op}`);
          break loop;
      }
    }
    submitChecks = null;
    const hadRec = hasRec;
    const submitted = flushEnc();
    if (reads.length || v2Reads.length) {
      if (hadRec && !submitted) {
        const st = destroyed ? RB_STATUS.DESTROYED : lost ? RB_STATUS.LOST : RB_STATUS.ERROR;
        for (const r of v2Reads) queueMicrotask(() => settleReadback(r.rec, st, null, "queue.submit failed"));
        for (const r of reads) {
          if (r.done) continue;
          r.done = true; safe(() => r.rb.destroy());
          if (!r.mime) { pendingV1Pixels.delete(r.reqId); queueMicrotask(() => { if (!destroyed) safe(() => onReadPixel?.(r.reqId, 0, 0, 0, 0)); }); }
          else queueMicrotask(() => { if (!destroyed) safe(() => onExportError?.(r.reqId, new Error("queue.submit failed"))); });
        }
      } else {
        runReadbacks(reads, v2Reads, uploadCs, checks);
      }
    }
    if (pendingPipes.size) scheduleWarm();
  }

  async function validateShader(wgsl) {
    if (destroyed || lost || !device) return { ok: true, skipped: true, msg: "" };
    const dev = device;
    let mod = null;
    dev.pushErrorScope("validation");
    try {
      mod = dev.createShaderModule({ code: String(wgsl || "") });
    } catch (err) {
      dev.popErrorScope().catch(() => {});
      return { ok: false, msg: String(err?.message || err) };
    }
    const modErrP = dev.popErrorScope().catch(() => null);
    const infoP = mod?.getCompilationInfo ? mod.getCompilationInfo().catch(() => null) : Promise.resolve(null);
    const [info, modErr] = await Promise.all([infoP, modErrP]);
    if (destroyed || lost) return { ok: true, skipped: true, msg: "" };
    const msg = fmtCompileErr(info, modErr?.message);
    return msg ? { ok: false, msg } : { ok: true, msg: "" };
  }

  const getGpuBytes = () => (destroyed || lost ? 0 : bufs.reduce((s, b) => s + b.cap, texBytes + dynBufBytes + uboCap + c2dStageW * c2dStageH * 4));
  const setHostBuf = (id, buf) => { if (buf == null) hostBufs.delete(id >>> 0); else hostBufs.set(id >>> 0, buf); };
  const freeHostBuf = (id) => hostBufs.delete(id >>> 0);
  const hasHostBuf = (id) => hostBufs.has(id >>> 0);

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    devEpoch++;
    if (hdrMql?.removeEventListener) safe(() => hdrMql.removeEventListener("change", onHdrChange));
    failAllPendingReadbacks(RB_STATUS.DESTROYED, "bd-rhi-webgpu destroyed");
    const dev = device;
    if (dev) safe(() => dev.removeEventListener?.("uncapturederror", onUncaptured));
    clearDeviceState(true);
    safe(() => ctx.unconfigure?.());
    if (dev) safe(() => dev.destroy());
    device = null; adapter = null; queue = null;
    c2dCanvas = null; c2dCtx = null; c2dBigCanvas = null; c2dBigCtx = null;
  }

  return {
    backend: 1,
    backendName: "webgpu",
    get device() { return device; },
    get maxTexDim() { return maxTexDim; },
    get caps() { return getCaps(); },
    getCaps,
    hostBuffers: hostBufs,
    setHostBuf,
    freeHostBuf,
    hasHostBuf,
    uploadBuf,
    uploadTex,
    submit,
    recover,
    validateShader,
    getGpuBytes,
    destroy,
  };
}
