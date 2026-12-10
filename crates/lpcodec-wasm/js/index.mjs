/**
 * Zero-dependency WebAssembly bindings for the Verus-verified `LPCodec1` N-D array codec.
 * Works in modern browsers, Web Workers, Vite/Rollup/Webpack, Node.js (>=20), Deno, and Bun.
 */

export const LPCODEC_V3_NAME = "lpcodec";
export const LPCODEC_V3_URI = "https://github.com/OlliNiemitalo/LPCodec#lpcodec-v1";
export const MAGIC = "LPCodec1";
export const DEFAULT_MAX_ELEMENTS = 268_435_455; // (isize::MAX / 8) on 32-bit wasm32

const LPW_OK = 0;
const LPW_ERR_TRUNCATED = 2;

const ID_TO_DTYPE = [
  "int8",
  "uint8",
  "int16",
  "uint16",
  "int32",
  "uint32",
  "int64",
  "uint64",
  "float32",
  "float64",
  "float16",
  "bfloat16",
];

const DTYPE_TO_ID = new Map([
  ["int8", 0], ["i8", 0],
  ["uint8", 1], ["u8", 1],
  ["int16", 2], ["i16", 2],
  ["uint16", 3], ["u16", 3],
  ["int32", 4], ["i32", 4],
  ["uint32", 5], ["u32", 5],
  ["int64", 6], ["i64", 6],
  ["uint64", 7], ["u64", 7],
  ["float32", 8], ["f32", 8],
  ["float64", 9], ["f64", 9],
  ["float16", 10], ["f16", 10],
  ["bfloat16", 11], ["bf16", 11],
]);

const DTYPE_BYTE_WIDTH = [1, 1, 2, 2, 4, 4, 8, 8, 4, 8, 2, 2];

const HOST_IS_LE = (() => {
  const u16 = new Uint16Array([0x0102]);
  return new Uint8Array(u16.buffer)[0] === 0x02;
})();

const TEXT_DECODER = new TextDecoder();

/** @type {WebAssembly.Exports | null} */
let wasmExports = null;
/** @type {Promise<WebAssembly.Exports> | null} */
let initPromise = null;

function byteswapCopy(bytes, elemWidth) {
  if (elemWidth <= 1) return bytes.slice();
  const out = bytes.slice();
  for (let i = 0; i < out.length; i += elemWidth) {
    for (let j = 0; j < (elemWidth >> 1); j++) {
      const t = out[i + j];
      out[i + j] = out[i + elemWidth - 1 - j];
      out[i + elemWidth - 1 - j] = t;
    }
  }
  return out;
}

export function getCStrides(shape) {
  const ndim = shape.length;
  const stride = new Array(ndim);
  let s = 1;
  for (let d = ndim - 1; d >= 0; d--) {
    stride[d] = s;
    s *= shape[d];
  }
  return stride;
}

export function getTypedArrayConstructor(dtype) {
  switch (dtype) {
    case "int8": return Int8Array;
    case "uint8": return Uint8Array;
    case "int16": return Int16Array;
    case "uint16": return Uint16Array;
    case "int32": return Int32Array;
    case "uint32": return Uint32Array;
    case "int64": return BigInt64Array;
    case "uint64": return BigUint64Array;
    case "float16": return globalThis.Float16Array ?? Uint16Array;
    case "bfloat16": return Uint16Array;
    case "float32": return Float32Array;
    case "float64": return Float64Array;
    default:
      throw new Error(`Unsupported LPCodec dtype: ${dtype}`);
  }
}

export function leBytesToTypedArray(leBytes, dtype) {
  const dtypeId = DTYPE_TO_ID.get(dtype);
  if (dtypeId === undefined) throw new Error(`Unsupported LPCodec dtype: ${dtype}`);
  const bw = DTYPE_BYTE_WIDTH[dtypeId];
  const Ctr = getTypedArrayConstructor(dtype);
  const aligned = HOST_IS_LE
    ? (leBytes.byteOffset % bw === 0 && leBytes.byteLength === leBytes.buffer.byteLength
        ? leBytes
        : leBytes.slice())
    : byteswapCopy(leBytes, bw);
  return new Ctr(aligned.buffer, aligned.byteOffset, aligned.byteLength / bw);
}

export class TruncatedInputError extends Error {
  constructor(message = "truncated LPCodec1 bitstream") {
    super(message);
    this.name = "TruncatedInputError";
  }
}

async function instantiateDefaultWasm(wasmInput) {
  if (wasmInput instanceof WebAssembly.Module) {
    const inst = await WebAssembly.instantiate(wasmInput, {});
    return inst.exports;
  }
  if (wasmInput instanceof ArrayBuffer || ArrayBuffer.isView(wasmInput)) {
    const bytes = ArrayBuffer.isView(wasmInput)
      ? new Uint8Array(wasmInput.buffer, wasmInput.byteOffset, wasmInput.byteLength)
      : new Uint8Array(wasmInput);
    const { instance } = await WebAssembly.instantiate(bytes, {});
    return instance.exports;
  }

  const target = wasmInput ?? new URL("../pkg/lpcodec_wasm.wasm", import.meta.url);
  if (typeof Response !== "undefined" && target instanceof Response) {
    if (WebAssembly.instantiateStreaming) {
      const { instance } = await WebAssembly.instantiateStreaming(target, {});
      return instance.exports;
    }
    const { instance } = await WebAssembly.instantiate(await target.arrayBuffer(), {});
    return instance.exports;
  }

  const url = target instanceof URL ? target : new URL(String(target), import.meta.url);
  if (url.protocol === "file:") {
    const { readFile } = await import("node:fs/promises");
    const buf = await readFile(url);
    const { instance } = await WebAssembly.instantiate(buf, {});
    return instance.exports;
  }

  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch lpcodec_wasm.wasm (${resp.status} ${resp.statusText})`);
  }
  if (WebAssembly.instantiateStreaming) {
    try {
      const { instance } = await WebAssembly.instantiateStreaming(resp, {});
      return instance.exports;
    } catch {
      const retry = await fetch(url);
      const { instance } = await WebAssembly.instantiate(await retry.arrayBuffer(), {});
      return instance.exports;
    }
  }
  const { instance } = await WebAssembly.instantiate(await resp.arrayBuffer(), {});
  return instance.exports;
}

/**
 * Initialize the `LPCodec1` WebAssembly module (idempotent and safe to call concurrently).
 */
export async function initLpcodec(wasmInput) {
  if (wasmExports) return;
  if (!initPromise || wasmInput !== undefined) {
    initPromise = instantiateDefaultWasm(wasmInput).then((exp) => {
      wasmExports = exp;
      return exp;
    });
  }
  await initPromise;
}

function requireWasm() {
  if (!wasmExports) {
    throw new Error("LPCodec WASM module is not initialized; await initLpcodec() first.");
  }
  return wasmExports;
}

function readLastError(w, status) {
  const ptr = w.lpw_err_ptr() >>> 0;
  const len = w.lpw_err_len() >>> 0;
  const msg = len > 0
    ? TEXT_DECODER.decode(new Uint8Array(w.memory.buffer, ptr, len))
    : `LPCodec WASM error (status=${status})`;
  if (status === LPW_ERR_TRUNCATED) {
    return new TruncatedInputError(msg);
  }
  return new Error(msg);
}

function readLastOut(w) {
  const ptr = w.lpw_out_ptr() >>> 0;
  const len = w.lpw_out_len() >>> 0;
  const out = len > 0 ? new Uint8Array(w.memory.buffer, ptr, len).slice() : new Uint8Array(0);
  w.lpw_clear_out();
  return out;
}

function readLastMeta(w) {
  const dtypeId = w.lpw_meta_dtype() >>> 0;
  const dtype = ID_TO_DTYPE[dtypeId];
  const ndim = w.lpw_meta_ndim() >>> 0;
  const shape = new Array(ndim);
  const scShape = new Array(ndim);
  const gridDims = new Array(ndim);
  for (let d = 0; d < ndim; d++) {
    shape[d] = w.lpw_meta_shape_at(d) >>> 0;
    scShape[d] = w.lpw_meta_sc_shape_at(d) >>> 0;
    gridDims[d] = w.lpw_meta_grid_at(d) >>> 0;
  }
  const ndKind = w.lpw_meta_nodata_kind() >>> 0;
  const lo = BigInt(w.lpw_meta_nodata_bits_lo() >>> 0);
  const hi = BigInt(w.lpw_meta_nodata_bits_hi() >>> 0);
  return {
    dtype,
    byteWidth: DTYPE_BYTE_WIDTH[dtypeId],
    shape,
    scShape,
    gridDims,
    numElems: w.lpw_meta_num_elems() >>> 0,
    numSubchunks: w.lpw_meta_num_subchunks() >>> 0,
    dataOffset: w.lpw_meta_data_offset() >>> 0,
    nodataKind: ndKind === 0 ? "none" : ndKind === 1 ? "bits" : "float_nan",
    nodataBits: ndKind === 1 ? (lo | (hi << 32n)) : null,
  };
}

function withWasmBytes(w, u8, fn) {
  const len = u8.byteLength;
  const ptr = len > 0 ? (w.lpw_alloc(len) >>> 0) : 0;
  if (len > 0 && ptr === 0) throw new Error("WASM memory allocation failed");
  try {
    if (len > 0) {
      new Uint8Array(w.memory.buffer, ptr, len).set(u8);
    }
    return fn(ptr, len);
  } finally {
    if (len > 0) w.lpw_free(ptr, len);
  }
}

function withWasmU32(w, values, fn) {
  const arr = values instanceof Uint32Array ? values : Uint32Array.from(values);
  const u8 = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  return withWasmBytes(w, u8, (ptr) => fn(ptr, arr.length));
}

function ensureUint8Array(input) {
  if (input instanceof Uint8Array) return input;
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  throw new TypeError("Expected Uint8Array, ArrayBufferView, or ArrayBuffer");
}

/**
 * Synchronously decode an `LPCodec1` chunk (requires `await initLpcodec()` beforehand).
 */
export function decodeSync(encoded, options = {}) {
  const w = requireWasm();
  const u8 = ensureUint8Array(encoded);
  const maxElements = options.maxElements ?? DEFAULT_MAX_ELEMENTS;
  const rc = withWasmBytes(w, u8, (ptr, len) => w.lpw_decode(ptr, len, maxElements) >>> 0);
  if (rc !== LPW_OK) throw readLastError(w, rc);
  const meta = readLastMeta(w);
  const bytes = readLastOut(w);
  return {
    dtype: meta.dtype,
    shape: meta.shape,
    stride: getCStrides(meta.shape),
    bytes,
    data: leBytesToTypedArray(bytes, meta.dtype),
    meta,
  };
}

/**
 * Decode an `LPCodec1` chunk (auto-initializes WASM if needed).
 */
export async function decode(encoded, options = {}) {
  await initLpcodec();
  return decodeSync(encoded, options);
}

export function inspectChunkSync(encoded, options = {}) {
  const w = requireWasm();
  const u8 = ensureUint8Array(encoded);
  const maxElements = options.maxElements ?? DEFAULT_MAX_ELEMENTS;
  const rc = withWasmBytes(w, u8, (ptr, len) => w.lpw_inspect(ptr, len, maxElements) >>> 0);
  if (rc !== LPW_OK) throw readLastError(w, rc);
  return readLastMeta(w);
}

export async function inspectChunk(encoded, options = {}) {
  await initLpcodec();
  return inspectChunkSync(encoded, options);
}

export function inspectChunkPrefixSync(prefix, options = {}) {
  const w = requireWasm();
  const u8 = ensureUint8Array(prefix);
  const maxElements = options.maxElements ?? DEFAULT_MAX_ELEMENTS;
  const rc = withWasmBytes(w, u8, (ptr, len) => w.lpw_inspect_prefix(ptr, len, maxElements) >>> 0);
  if (rc !== LPW_OK) throw readLastError(w, rc);
  return readLastMeta(w);
}

export async function inspectChunkPrefix(prefix, options = {}) {
  await initLpcodec();
  return inspectChunkPrefixSync(prefix, options);
}

/**
 * Sub-chunk HTTP / object-store range partial decode for an axis-aligned box `[boxStart..+boxShape)`.
 *
 * Fetches an initial header prefix (default 16 KiB, widening automatically if the sub-chunk directory
 * is larger), computes the minimal intersecting sub-chunks via Verus-verified `plan_box_partial_decode`,
 * fetches only those byte ranges via `getRange(offset, length)`, and gathers the requested box.
 *
 * @param {(offset: number, length?: number) => Promise<Uint8Array | undefined> | Uint8Array | undefined} getRange
 *   Range-fetch callback (`length === undefined` means read from `offset` to EOF, used only for
 *   single-subchunk chunks without a length directory). Return `undefined` if the chunk does not exist.
 */
export async function readSubchunkBox(getRange, boxStart, boxShape, options = {}) {
  await initLpcodec();
  const w = requireWasm();
  const maxElements = options.maxElements ?? DEFAULT_MAX_ELEMENTS;
  const maxPrefixBytes = options.maxPrefixBytes ?? 64 * 1024 * 1024;
  let windowBytes = options.initialPrefixBytes ?? 16_384;

  let prefix;
  let handle = 0;
  try {
    while (true) {
      const chunkPrefix = await getRange(0, windowBytes);
      if (chunkPrefix === undefined) return undefined;
      prefix = ensureUint8Array(chunkPrefix);
      handle = withWasmBytes(w, prefix, (prePtr, preLen) =>
        withWasmU32(w, boxStart, (sPtr, ndim) =>
          withWasmU32(w, boxShape, (shPtr, shNdim) => {
            if (ndim !== shNdim) {
              throw new Error(`boxStart length (${ndim}) != boxShape length (${shNdim})`);
            }
            return w.lpw_box_plan_create(prePtr, preLen, maxElements, sPtr, shPtr, ndim) >>> 0;
          })
        )
      );
      if (handle !== 0) break;
      const status = w.lpw_last_status() >>> 0;
      if (status === LPW_ERR_TRUNCATED && prefix.byteLength >= windowBytes && windowBytes < maxPrefixBytes) {
        windowBytes = Math.min(windowBytes * 4, maxPrefixBytes);
        continue;
      }
      throw readLastError(w, status);
    }

    const dtypeId = w.lpw_box_plan_dtype(handle) >>> 0;
    const dtype = ID_TO_DTYPE[dtypeId];
    const numTiles = w.lpw_box_plan_num_tiles(handle) >>> 0;

    if (numTiles === 0) {
      const empty = new Uint8Array(0);
      return {
        dtype,
        shape: Array.from(boxShape),
        stride: getCStrides(boxShape),
        bytes: empty,
        data: leBytesToTypedArray(empty, dtype),
        tilesFetched: 0,
      };
    }

    const ranges = new Array(numTiles);
    for (let slot = 0; slot < numTiles; slot++) {
      const offset = w.lpw_box_plan_tile_offset_f64(handle, slot);
      const lenOrNeg = w.lpw_box_plan_tile_length_f64(handle, slot);
      ranges[slot] = { offset, length: lenOrNeg < 0 ? undefined : lenOrNeg };
    }

    const tileSlices = await Promise.all(
      ranges.map(async ({ offset, length }) => {
        if (length !== undefined && offset + length <= prefix.byteLength) {
          return prefix.subarray(offset, offset + length);
        }
        const part = await getRange(offset, length);
        if (part === undefined) {
          throw new TruncatedInputError("unexpected missing byte range in LPCodec1 chunk");
        }
        return ensureUint8Array(part);
      })
    );

    const tileLens = new Uint32Array(numTiles);
    let totalTileBytes = 0;
    for (let i = 0; i < numTiles; i++) {
      tileLens[i] = tileSlices[i].byteLength;
      totalTileBytes += tileSlices[i].byteLength;
    }
    const concat = new Uint8Array(totalTileBytes);
    let pos = 0;
    for (let i = 0; i < numTiles; i++) {
      concat.set(tileSlices[i], pos);
      pos += tileSlices[i].byteLength;
    }

    const gatherRc = withWasmBytes(w, concat, (cPtr, cLen) =>
      withWasmU32(w, tileLens, (lPtr, lNum) => w.lpw_box_plan_gather(handle, cPtr, cLen, lPtr, lNum) >>> 0)
    );
    if (gatherRc !== LPW_OK) throw readLastError(w, gatherRc);

    const bytes = readLastOut(w);
    const outShape = Array.from(boxShape);
    return {
      dtype,
      shape: outShape,
      stride: getCStrides(outShape),
      bytes,
      data: leBytesToTypedArray(bytes, dtype),
      tilesFetched: numTiles,
    };
  } finally {
    if (handle !== 0) w.lpw_box_plan_free(handle);
  }
}

let fallbackNonce = 1;

function randomKey4() {
  const key = new Uint32Array(4);
  if (globalThis.crypto?.getRandomValues) {
    globalThis.crypto.getRandomValues(key);
  } else {
    const n = fallbackNonce++;
    key[0] = (0x9e3779b9 ^ n) >>> 0;
    key[1] = (0x7f4a7c15 ^ Math.imul(n, 0x85ebca6b)) >>> 0;
    key[2] = 0xc2b2ae35;
    key[3] = 0x27d4eb2f;
  }
  return key;
}

function u128BigIntToKey4(seed) {
  const s = BigInt(seed);
  if (s < 0n || s >= (1n << 128n)) {
    throw new RangeError("dither seed must be in 0..2^128");
  }
  return new Uint32Array([
    Number(s & 0xffff_ffffn),
    Number((s >> 32n) & 0xffff_ffffn),
    Number((s >> 64n) & 0xffff_ffffn),
    Number((s >> 96n) & 0xffff_ffffn),
  ]);
}

function normalizeTolerance(tol, preserveSignedZero, isFloat) {
  if (!tol || tol.mode === "lossless") {
    return { mode: !preserveSignedZero && isFloat ? 1 : 0, a: 0, b: 0, kb: 0 };
  }
  switch (tol.mode) {
    case "lossless_unsigned_zero":
      return { mode: 1, a: 0, b: 0, kb: 0 };
    case "absolute":
      return { mode: 2, a: Number(tol.max_error ?? tol.maxError), b: 0, kb: 0 };
    case "relative_keepbits":
      return {
        mode: !preserveSignedZero && isFloat ? 4 : 3,
        a: 0,
        b: 0,
        kb: Number(tol.keepbits) >>> 0,
      };
    case "relative_max_error":
      return { mode: 5, a: Number(tol.max_rel_error ?? tol.maxRelError), b: 0, kb: 0 };
    case "relative_db":
      return { mode: 6, a: Number(tol.max_error_db ?? tol.maxErrorDb), b: 0, kb: 0 };
    case "cf_physical_error":
      return {
        mode: 7,
        a: Number(tol.phys_max_error ?? tol.physMaxError),
        b: Number(tol.scale_factor ?? tol.scaleFactor),
        kb: 0,
      };
    case "noise_sigma":
      return {
        mode: 8,
        a: Number(tol.noise_sigma ?? tol.noiseSigma),
        b: Number(tol.step_over_sigma ?? tol.stepOverSigma ?? tol.factor),
        kb: 0,
      };
    case "scale_offset_error":
      return {
        mode: 9,
        a: Number(tol.phys_max_error ?? tol.physMaxError),
        b: Number(tol.scale),
        kb: 0,
      };
    default:
      throw new Error(`Unsupported LPCodec tolerance mode: ${tol.mode}`);
  }
}

function normalizeDither(dither) {
  if (dither === undefined || dither === null || dither === "auto" || dither === true) {
    return { mode: 3, key: randomKey4() };
  }
  if (dither === false || dither === "none") {
    return { mode: 0, key: new Uint32Array(4) };
  }
  if (dither === "auto_with_relative") {
    return { mode: 4, key: randomKey4() };
  }
  if (typeof dither === "bigint" || typeof dither === "number") {
    return { mode: 3, key: u128BigIntToKey4(dither) };
  }
  if (typeof dither === "object") {
    const m = dither.mode;
    if (m === "none") return { mode: 0, key: new Uint32Array(4) };
    if (m === "auto") return { mode: 3, key: randomKey4() };
    if (m === "auto_with_relative") return { mode: 4, key: randomKey4() };
    if (m === "seeded" || m === "seeded_with_relative") {
      const k = Array.isArray(dither.key) || dither.key instanceof Uint32Array
        ? Uint32Array.from(dither.key)
        : u128BigIntToKey4(dither.key);
      if (k.length !== 4) throw new Error("seeded dither key must have 4 uint32 words");
      return { mode: m === "seeded" ? 3 : 4, key: k };
    }
  }
  throw new Error(`Invalid dither option: ${JSON.stringify(dither)}`);
}

function scalarToNodata(dtype, nodata) {
  if (nodata === undefined || nodata === null) return { kind: 0, bits: 0n };
  const isFloat = dtype === "float16" || dtype === "bfloat16" || dtype === "float32" || dtype === "float64";
  if (nodata === "nan" || (typeof nodata === "number" && Number.isNaN(nodata))) {
    if (!isFloat) throw new Error(`NaN nodata requires float dtype, got ${dtype}`);
    return { kind: 2, bits: 0n };
  }
  if (typeof nodata === "object" && nodata.kind) {
    if (nodata.kind === "none") return { kind: 0, bits: 0n };
    if (nodata.kind === "float_nan") return { kind: 2, bits: 0n };
    if (nodata.kind === "bits") return { kind: 1, bits: BigInt(nodata.bits) };
  }
  const buf = new ArrayBuffer(8);
  const dv = new DataView(buf);
  switch (dtype) {
    case "int8": dv.setInt8(0, Number(nodata)); return { kind: 1, bits: BigInt(dv.getUint8(0)) };
    case "uint8": dv.setUint8(0, Number(nodata)); return { kind: 1, bits: BigInt(dv.getUint8(0)) };
    case "int16": dv.setInt16(0, Number(nodata), true); return { kind: 1, bits: BigInt(dv.getUint16(0, true)) };
    case "uint16":
    case "bfloat16": dv.setUint16(0, Number(nodata), true); return { kind: 1, bits: BigInt(dv.getUint16(0, true)) };
    case "float16": {
      if (dv.setFloat16) {
        dv.setFloat16(0, Number(nodata), true);
        return { kind: 1, bits: BigInt(dv.getUint16(0, true)) };
      }
      dv.setUint16(0, Number(nodata), true);
      return { kind: 1, bits: BigInt(dv.getUint16(0, true)) };
    }
    case "int32": dv.setInt32(0, Number(nodata), true); return { kind: 1, bits: BigInt(dv.getUint32(0, true)) };
    case "uint32": dv.setUint32(0, Number(nodata), true); return { kind: 1, bits: BigInt(dv.getUint32(0, true)) };
    case "float32": dv.setFloat32(0, Number(nodata), true); return { kind: 1, bits: BigInt(dv.getUint32(0, true)) };
    case "int64": dv.setBigInt64(0, BigInt(nodata), true); return { kind: 1, bits: dv.getBigUint64(0, true) };
    case "uint64": dv.setBigUint64(0, BigInt(nodata), true); return { kind: 1, bits: dv.getBigUint64(0, true) };
    case "float64": dv.setFloat64(0, Number(nodata), true); return { kind: 1, bits: dv.getBigUint64(0, true) };
    default: throw new Error(`Unsupported dtype ${dtype}`);
  }
}

function toF64LeBytes(arrLike, expectedLen, label) {
  const f64 = arrLike instanceof Float64Array ? arrLike : Float64Array.from(arrLike);
  if (f64.length !== expectedLen) {
    throw new Error(`${label} length (${f64.length}) != expected element count (${expectedLen})`);
  }
  const raw = new Uint8Array(f64.buffer, f64.byteOffset, f64.byteLength);
  return HOST_IS_LE ? raw : byteswapCopy(raw, 8);
}

/**
 * Synchronously encode a TypedArray or little-endian byte buffer into an `LPCodec1` `Uint8Array`.
 */
export function encodeSync(data, dtype, shape, options = {}) {
  const w = requireWasm();
  const dtypeId = DTYPE_TO_ID.get(dtype);
  if (dtypeId === undefined) throw new Error(`Unsupported LPCodec dtype: ${dtype}`);
  const bw = DTYPE_BYTE_WIDTH[dtypeId];
  const isFloat = dtypeId >= 8;

  let rawBytes = ensureUint8Array(data);
  if (!HOST_IS_LE && !(data instanceof Uint8Array)) {
    rawBytes = byteswapCopy(rawBytes, bw);
  }

  const numElems = shape.reduce((a, b) => a * b, 1);
  const effortMap = { fast: 0, default: 1, best: 2 };
  const effortId = effortMap[options.effort ?? "default"];
  if (effortId === undefined) throw new Error(`Invalid effort: ${options.effort}`);

  const preserveSignedZero = options.preserveSignedZero ?? true;
  const preserveZeroInLossy = options.preserveZeroInLossy ?? true;
  const tol = normalizeTolerance(options.tolerance, preserveSignedZero, isFloat);
  const nd = scalarToNodata(dtype, options.nodata);
  const dither = normalizeDither(options.dither);
  const subchunkTargetElems = options.subchunkTargetElems ?? 16_384;
  const scShape = options.subchunkShape ?? null;
  const dimOrder = options.dimOrder ?? null;

  let mapKind = 0;
  let mapBytes = new Uint8Array(0);
  let paramA = tol.a;
  if (options.maxErrorMap !== undefined && options.noiseSigmaMap !== undefined) {
    throw new Error("Specify at most one of maxErrorMap or noiseSigmaMap");
  }
  if (options.maxErrorMap !== undefined) {
    if (options.tolerance) throw new Error("Cannot combine tolerance with maxErrorMap");
    mapKind = 1;
    mapBytes = toF64LeBytes(options.maxErrorMap, numElems, "maxErrorMap");
  } else if (options.noiseSigmaMap !== undefined) {
    if (options.tolerance) throw new Error("Cannot combine tolerance with noiseSigmaMap");
    mapKind = 2;
    paramA = Number(options.stepOverSigma ?? 1.0);
    mapBytes = toF64LeBytes(options.noiseSigmaMap, numElems, "noiseSigmaMap");
  }

  const hasExact = options.exactSpecialBits !== undefined && options.exactSpecialBits !== null ? 1 : 0;
  const exactBits = hasExact ? BigInt(options.exactSpecialBits) : 0n;

  const rc = withWasmBytes(w, rawBytes, (dataPtr, dataLen) =>
    withWasmU32(w, shape, (shPtr, ndim) =>
      withWasmU32(w, scShape ?? [], (scPtr, scNdim) =>
        withWasmU32(w, dimOrder ?? [], (ordPtr, ordNdim) =>
          withWasmU32(w, dither.key, (dkPtr) =>
            withWasmBytes(w, mapBytes, (mPtr, mLen) =>
              w.lpw_encode(
                dataPtr,
                dataLen,
                dtypeId,
                shPtr,
                ndim,
                effortId,
                tol.mode,
                paramA,
                tol.b,
                tol.kb,
                nd.kind,
                Number(nd.bits & 0xffff_ffffn),
                Number((nd.bits >> 32n) & 0xffff_ffffn),
                subchunkTargetElems,
                scNdim > 0 ? scPtr : 0,
                scNdim,
                ordNdim > 0 ? ordPtr : 0,
                ordNdim,
                dither.mode,
                dkPtr,
                preserveSignedZero ? 1 : 0,
                preserveZeroInLossy ? 1 : 0,
                hasExact,
                Number(exactBits & 0xffff_ffffn),
                Number((exactBits >> 32n) & 0xffff_ffffn),
                mapKind,
                mPtr,
                mLen
              ) >>> 0
            )
          )
        )
      )
    )
  );
  if (rc !== LPW_OK) throw readLastError(w, rc);
  return readLastOut(w);
}

/**
 * Encode a TypedArray or little-endian byte buffer into an `LPCodec1` `Uint8Array`.
 */
export async function encode(data, dtype, shape, options = {}) {
  await initLpcodec();
  return encodeSync(data, dtype, shape, options);
}

export async function deriveChunkKey(datasetSeed, chunkCoords) {
  await initLpcodec();
  const w = requireWasm();
  const seedKey = Array.isArray(datasetSeed) || datasetSeed instanceof Uint32Array
    ? Uint32Array.from(datasetSeed)
    : u128BigIntToKey4(datasetSeed);
  const pairs = new Uint32Array(chunkCoords.length * 2);
  for (let i = 0; i < chunkCoords.length; i++) {
    const c = BigInt(chunkCoords[i]);
    pairs[i * 2] = Number(c & 0xffff_ffffn);
    pairs[i * 2 + 1] = Number((c >> 32n) & 0xffff_ffffn);
  }
  const outPtr = w.lpw_alloc(16) >>> 0;
  if (outPtr === 0) throw new Error("WASM allocation failed");
  try {
    const rc = withWasmU32(w, seedKey, (sPtr) =>
      withWasmU32(w, pairs, (cPtr) => w.lpw_derive_chunk_key(sPtr, cPtr, chunkCoords.length, outPtr) >>> 0)
    );
    if (rc !== LPW_OK) throw readLastError(w, rc);
    return new Uint32Array(w.memory.buffer, outPtr, 4).slice();
  } finally {
    w.lpw_free(outPtr, 16);
  }
}
