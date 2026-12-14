/**
 * Zero-dependency WebAssembly bindings for the Verus-verified `LPCodec1` N-D array codec.
 * Works in modern browsers, Web Workers, Vite/Rollup/Webpack, Node.js (>=20), Deno, and Bun.
 */

import { readFileUrl } from "#file-loader";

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
/** @type {unknown} */
let defaultWasmInput = undefined;
/** @type {unknown} */
let activeWasmInput = undefined;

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
    const buf = await readFileUrl(url);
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
 * Set a default `wasmInput` (URL, `Response`, `BufferSource`, or `WebAssembly.Module`) used by
 * subsequent `initLpcodec()` / partial-read calls when no per-call `wasmInput` is passed.
 */
export function configureLpcodec(options = {}) {
  if (options && "wasmInput" in options) {
    defaultWasmInput = options.wasmInput;
  }
}

/**
 * Initialize the `LPCodec1` WebAssembly module (idempotent, concurrency-safe, and retryable on failure).
 */
export async function initLpcodec(wasmInput) {
  const targetInput = wasmInput !== undefined ? wasmInput : defaultWasmInput;
  if (wasmExports && (wasmInput === undefined || Object.is(wasmInput, activeWasmInput))) {
    return;
  }
  if (!initPromise || !Object.is(targetInput, activeWasmInput)) {
    activeWasmInput = targetInput;
    const attempt = instantiateDefaultWasm(targetInput).then(
      (exp) => {
        wasmExports = exp;
        return exp;
      },
      (err) => {
        if (initPromise === attempt) {
          initPromise = null;
          activeWasmInput = undefined;
        }
        throw err;
      }
    );
    initPromise = attempt;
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

function normalizeDecodeOptions(options = {}) {
  const rawOutDtype = options.outDtype ?? options.out_dtype ?? null;
  let outDtypeId = -1;
  if (rawOutDtype !== null && rawOutDtype !== undefined) {
    const mapped = DTYPE_TO_ID.get(rawOutDtype);
    if (mapped === undefined) {
      throw new Error(`Unsupported LPCodec outDtype: ${rawOutDtype}`);
    }
    outDtypeId = mapped;
  }
  const rawRounding = options.rounding ?? "nearest_even";
  let roundingName;
  let rawSeed = null;
  if (typeof rawRounding === "string") {
    roundingName = rawRounding;
  } else if (typeof rawRounding === "object" && rawRounding !== null) {
    roundingName = rawRounding.mode ?? "nearest_even";
    rawSeed = rawRounding.seed ?? null;
  } else {
    throw new Error(`Invalid rounding specification: ${JSON.stringify(rawRounding)}`);
  }

  let roundingId;
  if (roundingName === "nearest_even") roundingId = 0;
  else if (roundingName === "truncate") roundingId = 1;
  else if (roundingName === "stochastic") roundingId = 2;
  else throw new Error(`Invalid rounding mode: ${roundingName}`);

  let seedKey = null;
  if (rawSeed !== null && rawSeed !== undefined) {
    if (roundingId !== 2) {
      throw new Error("rounding seed is only valid when rounding mode === 'stochastic'");
    }
    seedKey = Array.isArray(rawSeed) || rawSeed instanceof Uint32Array
      ? Uint32Array.from(rawSeed)
      : u128BigIntToKey4(rawSeed);
    if (seedKey.length !== 4) {
      throw new Error("rounding seed key array must have 4 uint32 words");
    }
  } else if (roundingId === 2) {
    seedKey = randomKey4();
  }

  const saturateOverflow = (options.saturateOverflow ?? options.saturate_overflow ?? false) ? 1 : 0;
  const nodataToNan = (options.nodataToNan ?? options.nodata_to_nan ?? false) ? 1 : 0;
  const isDefault =
    outDtypeId === -1 && roundingId === 0 && saturateOverflow === 0 && nodataToNan === 0;
  return {
    outDtypeId,
    roundingId,
    seedKey,
    saturateOverflow,
    nodataToNan,
    isDefault,
  };
}

function readCurrentTile(w, copyData = false) {
  const dtypeId = w.lpw_tile_dtype() >>> 0;
  const dtype = ID_TO_DTYPE[dtypeId];
  const bw = DTYPE_BYTE_WIDTH[dtypeId];
  const tileId = w.lpw_tile_id() >>> 0;
  const ndim = w.lpw_tile_ndim() >>> 0;
  const tileCoords = new Array(ndim);
  const chunkOffset = new Array(ndim);
  const boxOffset = new Array(ndim);
  const shape = new Array(ndim);
  for (let d = 0; d < ndim; d++) {
    tileCoords[d] = w.lpw_tile_coord_at(d) >>> 0;
    chunkOffset[d] = w.lpw_tile_chunk_offset_at(d) >>> 0;
    boxOffset[d] = w.lpw_tile_box_offset_at(d) >>> 0;
    shape[d] = w.lpw_tile_shape_at(d) >>> 0;
  }
  const hasDither = (w.lpw_tile_has_dither_key() >>> 0) !== 0;
  let ditherKey = null;
  if (hasDither) {
    const k0 = BigInt(w.lpw_tile_dither_key_word(0) >>> 0);
    const k1 = BigInt(w.lpw_tile_dither_key_word(1) >>> 0);
    const k2 = BigInt(w.lpw_tile_dither_key_word(2) >>> 0);
    const k3 = BigInt(w.lpw_tile_dither_key_word(3) >>> 0);
    ditherKey = k0 | (k1 << 32n) | (k2 << 64n) | (k3 << 96n);
  }
  const ptr = w.lpw_tile_ptr() >>> 0;
  const byteLen = w.lpw_tile_len() >>> 0;
  const Ctr = getTypedArrayConstructor(dtype);
  let bytes;
  let data;
  if (byteLen === 0) {
    bytes = new Uint8Array(0);
    data = new Ctr(0);
  } else if (!copyData && HOST_IS_LE && ptr % bw === 0) {
    // Zero-copy view directly over WASM's reused single-tile buffer (valid during callback).
    bytes = new Uint8Array(w.memory.buffer, ptr, byteLen);
    data = new Ctr(w.memory.buffer, ptr, byteLen / bw);
  } else {
    const rawView = new Uint8Array(w.memory.buffer, ptr, byteLen);
    bytes = HOST_IS_LE ? rawView.slice() : byteswapCopy(rawView, bw);
    data = new Ctr(bytes.buffer, bytes.byteOffset, bytes.byteLength / bw);
  }
  return {
    tileId,
    tileCoords,
    chunkOffset,
    boxOffset,
    shape,
    stride: getCStrides(shape),
    dtype,
    bytes,
    data,
    ditherKey,
  };
}

/**
 * Convert a single scalar `fillValue` of `srcDtype` using the Verus-verified `cast_raw_element` rules.
 */
export function castScalarSync(srcDtype, fillValue, nodataSpec = null, options = {}) {
  const w = requireWasm();
  const srcId = DTYPE_TO_ID.get(srcDtype);
  if (srcId === undefined) throw new Error(`Unsupported LPCodec dtype: ${srcDtype}`);
  const decOpts = normalizeDecodeOptions(options);
  const outId = decOpts.outDtypeId < 0 ? srcId : decOpts.outDtypeId;
  const outDtype = ID_TO_DTYPE[outId];
  const outBw = DTYPE_BYTE_WIDTH[outId];

  const nd = scalarToNodata(srcDtype, nodataSpec);
  let rawBits = 0n;
  if (fillValue !== null && fillValue !== undefined) {
    const fvParsed = scalarToNodata(srcDtype, fillValue);
    if (fvParsed.kind === 2) {
      rawBits =
        srcDtype === "float16" ? 0x7e00n :
        srcDtype === "bfloat16" ? 0x7fc0n :
        srcDtype === "float32" ? 0x7fc00000n :
        0x7ff8000000000000n;
    } else {
      rawBits = fvParsed.bits;
    }
  }

  const outPtr = w.lpw_alloc(8) >>> 0;
  if (outPtr === 0) throw new Error("WASM memory allocation failed");
  try {
    const rc = withWasmU32(w, decOpts.seedKey ?? [], (seedPtr) =>
      w.lpw_cast_scalar(
        Number(rawBits & 0xffff_ffffn),
        Number((rawBits >> 32n) & 0xffff_ffffn),
        srcId,
        nd.kind,
        Number(nd.bits & 0xffff_ffffn),
        Number((nd.bits >> 32n) & 0xffff_ffffn),
        decOpts.outDtypeId,
        decOpts.roundingId,
        decOpts.roundingId === 2 ? seedPtr : 0,
        decOpts.saturateOverflow,
        decOpts.nodataToNan,
        outPtr
      ) >>> 0
    );
    if (rc !== LPW_OK) throw readLastError(w, rc);
    const outSlice = new Uint8Array(w.memory.buffer, outPtr, outBw).slice();
    return {
      dtype: outDtype,
      bytes: outSlice,
      data: leBytesToTypedArray(outSlice, outDtype),
    };
  } finally {
    w.lpw_free(outPtr, 8);
  }
}

/**
 * Synchronously decode an `LPCodec1` chunk (requires `await initLpcodec()` beforehand).
 */
export function decodeSync(encoded, options = {}) {
  const w = requireWasm();
  const u8 = ensureUint8Array(encoded);
  const maxElements = options.maxElements ?? DEFAULT_MAX_ELEMENTS;
  const decOpts = normalizeDecodeOptions(options);
  const rc = withWasmBytes(w, u8, (ptr, len) => {
    if (decOpts.isDefault) {
      return w.lpw_decode(ptr, len, maxElements) >>> 0;
    }
    return withWasmU32(w, decOpts.seedKey ?? [], (seedPtr) =>
      w.lpw_decode_ex(
        ptr,
        len,
        maxElements,
        decOpts.outDtypeId,
        decOpts.roundingId,
        decOpts.roundingId === 2 ? seedPtr : 0,
        decOpts.saturateOverflow,
        decOpts.nodataToNan
      ) >>> 0
    );
  });
  if (rc !== LPW_OK) throw readLastError(w, rc);
  const meta = readLastMeta(w);
  const outDtype = ID_TO_DTYPE[w.lpw_out_dtype() >>> 0];
  const bytes = readLastOut(w);
  return {
    dtype: outDtype,
    shape: meta.shape,
    stride: getCStrides(meta.shape),
    bytes,
    data: leBytesToTypedArray(bytes, outDtype),
    meta,
  };
}

/**
 * Decode an `LPCodec1` chunk (auto-initializes WASM if needed).
 */
export async function decode(encoded, options = {}) {
  await initLpcodec(options?.wasmInput);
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
  await initLpcodec(options?.wasmInput);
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
  await initLpcodec(options?.wasmInput);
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
function normalizePositiveSafeInt(value, name, defaultValue) {
  if (value === undefined || value === null) return defaultValue;
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 1) {
    throw new RangeError(`${name} must be a positive safe integer, got ${String(value)}`);
  }
  return value;
}

export async function readSubchunkBox(getRange, boxStart, boxShape, options = {}) {
  const batchSize = normalizePositiveSafeInt(options.fetchConcurrency, "fetchConcurrency", 8);
  const maxPrefixBytes = normalizePositiveSafeInt(
    options.maxPrefixBytes,
    "maxPrefixBytes",
    64 * 1024 * 1024
  );
  let windowBytes = normalizePositiveSafeInt(
    options.initialPrefixBytes,
    "initialPrefixBytes",
    16_384
  );
  await initLpcodec(options?.wasmInput);
  const w = requireWasm();
  const maxElements = normalizePositiveSafeInt(
    options.maxElements,
    "maxElements",
    DEFAULT_MAX_ELEMENTS
  );
  const decOpts = normalizeDecodeOptions(options);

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

    const storedDtypeId = w.lpw_box_plan_dtype(handle) >>> 0;
    const storedDtype = ID_TO_DTYPE[storedDtypeId];
    const numTiles = w.lpw_box_plan_num_tiles(handle) >>> 0;
    const planTotalRaw = w.lpw_box_plan_total_bytes_f64(handle);
    const totalBytes = planTotalRaw >= 0 ? planTotalRaw : null;

    if (numTiles === 0) {
      const check = castScalarSync(storedDtype, null, null, options);
      const empty = new Uint8Array(0);
      return {
        dtype: check.dtype,
        shape: Array.from(boxShape),
        stride: getCStrides(boxShape),
        bytes: empty,
        data: leBytesToTypedArray(empty, check.dtype),
        tilesFetched: 0,
        totalBytes: 0,
      };
    }

    const ranges = new Array(numTiles);
    for (let slot = 0; slot < numTiles; slot++) {
      const offset = w.lpw_box_plan_tile_offset_f64(handle, slot);
      const lenOrNeg = w.lpw_box_plan_tile_length_f64(handle, slot);
      ranges[slot] = { offset, length: lenOrNeg < 0 ? undefined : lenOrNeg };
    }

    const tileSlices = new Array(numTiles);
    for (let baseSlot = 0; baseSlot < numTiles; baseSlot += batchSize) {
      const batchEnd = Math.min(baseSlot + batchSize, numTiles);
      const batchPromises = [];
      for (let slot = baseSlot; slot < batchEnd; slot++) {
        const { offset, length } = ranges[slot];
        batchPromises.push(
          (async () => {
            if (length !== undefined && offset + length <= prefix.byteLength) {
              tileSlices[slot] = prefix.subarray(offset, offset + length);
              return;
            }
            const part = await getRange(offset, length);
            if (part === undefined) {
              throw new TruncatedInputError("unexpected missing byte range in LPCodec1 chunk");
            }
            tileSlices[slot] = ensureUint8Array(part);
          })()
        );
      }
      await Promise.all(batchPromises);
    }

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
      withWasmU32(w, tileLens, (lPtr, lNum) => {
        if (decOpts.isDefault) {
          return w.lpw_box_plan_gather(handle, cPtr, cLen, lPtr, lNum) >>> 0;
        }
        return withWasmU32(w, decOpts.seedKey ?? [], (seedPtr) =>
          w.lpw_box_plan_gather_ex(
            handle,
            cPtr,
            cLen,
            lPtr,
            lNum,
            decOpts.outDtypeId,
            decOpts.roundingId,
            decOpts.roundingId === 2 ? seedPtr : 0,
            decOpts.saturateOverflow,
            decOpts.nodataToNan
          ) >>> 0
        );
      })
    );
    if (gatherRc !== LPW_OK) throw readLastError(w, gatherRc);

    const outDtype = decOpts.isDefault ? storedDtype : ID_TO_DTYPE[w.lpw_out_dtype() >>> 0];
    const bytes = readLastOut(w);
    const outShape = Array.from(boxShape);
    return {
      dtype: outDtype,
      shape: outShape,
      stride: getCStrides(outShape),
      bytes,
      data: leBytesToTypedArray(bytes, outDtype),
      tilesFetched: numTiles,
      totalBytes,
    };
  } finally {
    if (handle !== 0) w.lpw_box_plan_free(handle);
  }
}

function openDirHandleFromBytes(w, u8, maxElements) {
  let windowBytes = Math.min(u8.byteLength, 65_536);
  if (windowBytes === 0) windowBytes = 0;
  while (true) {
    const slice = u8.subarray(0, windowBytes);
    const h = withWasmBytes(w, slice, (ptr, len) => w.lpw_dir_create(ptr, len, maxElements) >>> 0);
    if (h !== 0) return h;
    const status = w.lpw_last_status() >>> 0;
    if (status === LPW_ERR_TRUNCATED && windowBytes < u8.byteLength) {
      windowBytes = Math.min(u8.byteLength, Math.max(windowBytes * 4, 65_536));
      continue;
    }
    throw readLastError(w, status);
  }
}

/**
 * Synchronously stream every sub-chunk of `encoded` through `onSubchunk(sc)` using a single reused
 * WASM tile buffer (`O(sc_bytes)` peak memory). Returning `false` from `onSubchunk` stops early.
 */
export function decodeSubchunksSync(encoded, onSubchunk, options = {}) {
  if (typeof onSubchunk !== "function") {
    throw new TypeError("onSubchunk must be a function");
  }
  const w = requireWasm();
  const u8 = ensureUint8Array(encoded);
  const maxElements = options.maxElements ?? DEFAULT_MAX_ELEMENTS;
  const copyData = Boolean(options.copySubchunkData ?? false);
  const decOpts = normalizeDecodeOptions(options);

  const dirHandle = openDirHandleFromBytes(w, u8, maxElements);
  try {
    const meta = readLastMeta(w);
    if (meta.numSubchunks === 0) {
      castScalarSync(meta.dtype, null, null, options);
      return meta;
    }
    let visited = 0;
    for (let tileId = 0; tileId < meta.numSubchunks; tileId++) {
      const off = w.lpw_dir_tile_byte_offset_f64(dirHandle, tileId);
      const lenOrNeg = w.lpw_dir_tile_byte_len_f64(dirHandle, tileId);
      if (off < 0 || lenOrNeg < -1) {
        throw new Error(`Invalid sub-chunk directory entry at tile ${tileId}`);
      }
      const end = lenOrNeg < 0 ? u8.byteLength : off + lenOrNeg;
      if (end > u8.byteLength) {
        throw new TruncatedInputError("LPCodec1 sub-chunk extends past buffer end");
      }
      const scSlice = u8.subarray(off, end);
      const rc = withWasmBytes(w, scSlice, (scPtr, scLen) =>
        withWasmU32(w, decOpts.seedKey ?? [], (seedPtr) =>
          w.lpw_dir_decode_tile(
            dirHandle,
            scPtr,
            scLen,
            tileId,
            decOpts.outDtypeId,
            decOpts.roundingId,
            decOpts.roundingId === 2 ? seedPtr : 0,
            decOpts.saturateOverflow,
            decOpts.nodataToNan
          ) >>> 0
        )
      );
      if (rc !== LPW_OK) throw readLastError(w, rc);
      const sc = readCurrentTile(w, copyData);
      visited++;
      if (onSubchunk(sc) === false) break;
    }
    return { ...meta, tilesVisited: visited };
  } finally {
    w.lpw_dir_free(dirHandle);
  }
}

/**
 * Stream every sub-chunk of `encoded` through sync or async `onSubchunk(sc)` using a single reused
 * WASM tile buffer (`O(sc_bytes)` peak memory). Returning `false` from `onSubchunk` stops early.
 */
export async function decodeSubchunks(encoded, onSubchunk, options = {}) {
  if (typeof onSubchunk !== "function") {
    throw new TypeError("onSubchunk must be a function");
  }
  await initLpcodec(options?.wasmInput);
  const w = requireWasm();
  const u8 = ensureUint8Array(encoded);
  const maxElements = options.maxElements ?? DEFAULT_MAX_ELEMENTS;
  const copyData = Boolean(options.copySubchunkData ?? false);
  const decOpts = normalizeDecodeOptions(options);

  const dirHandle = openDirHandleFromBytes(w, u8, maxElements);
  try {
    const meta = readLastMeta(w);
    if (meta.numSubchunks === 0) {
      castScalarSync(meta.dtype, null, null, options);
      return { ...meta, tilesVisited: 0 };
    }
    let visited = 0;
    for (let tileId = 0; tileId < meta.numSubchunks; tileId++) {
      const off = w.lpw_dir_tile_byte_offset_f64(dirHandle, tileId);
      const lenOrNeg = w.lpw_dir_tile_byte_len_f64(dirHandle, tileId);
      const end = lenOrNeg < 0 ? u8.byteLength : off + lenOrNeg;
      if (off < 0 || lenOrNeg < -1 || end > u8.byteLength) {
        throw new TruncatedInputError("LPCodec1 sub-chunk extends past buffer end");
      }
      const scSlice = u8.subarray(off, end);
      const rc = withWasmBytes(w, scSlice, (scPtr, scLen) =>
        withWasmU32(w, decOpts.seedKey ?? [], (seedPtr) =>
          w.lpw_dir_decode_tile(
            dirHandle,
            scPtr,
            scLen,
            tileId,
            decOpts.outDtypeId,
            decOpts.roundingId,
            decOpts.roundingId === 2 ? seedPtr : 0,
            decOpts.saturateOverflow,
            decOpts.nodataToNan
          ) >>> 0
        )
      );
      if (rc !== LPW_OK) throw readLastError(w, rc);
      const sc = readCurrentTile(w, copyData);
      visited++;
      if ((await onSubchunk(sc)) === false) break;
    }
    return { ...meta, tilesVisited: visited };
  } finally {
    w.lpw_dir_free(dirHandle);
  }
}

/**
 * Fetch only the sub-chunks intersecting `[boxStart..+boxShape)` via `getRange`, decode each slot
 * into a single reused WASM tile buffer (clipped to its exact overlap with the box), and invoke
 * sync or async `onSubchunk(sc)`. Returns `undefined` if the chunk does not exist.
 */
export async function iterSubchunkBoxByRange(getRange, boxStart, boxShape, onSubchunk, options = {}) {
  if (typeof onSubchunk !== "function") {
    throw new TypeError("onSubchunk must be a function");
  }
  const batchSize = normalizePositiveSafeInt(options.fetchConcurrency, "fetchConcurrency", 8);
  const maxPrefixBytes = normalizePositiveSafeInt(
    options.maxPrefixBytes,
    "maxPrefixBytes",
    64 * 1024 * 1024
  );
  let windowBytes = normalizePositiveSafeInt(
    options.initialPrefixBytes,
    "initialPrefixBytes",
    16_384
  );
  const maxElements = normalizePositiveSafeInt(
    options.maxElements,
    "maxElements",
    DEFAULT_MAX_ELEMENTS
  );
  await initLpcodec(options?.wasmInput);
  const w = requireWasm();
  const copyData = Boolean(options.copySubchunkData ?? false);
  const decOpts = normalizeDecodeOptions(options);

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

    const storedDtypeId = w.lpw_box_plan_dtype(handle) >>> 0;
    const storedDtype = ID_TO_DTYPE[storedDtypeId];
    const check = castScalarSync(storedDtype, null, null, options);
    const numTiles = w.lpw_box_plan_num_tiles(handle) >>> 0;
    if (numTiles === 0) {
      return { dtype: check.dtype, tilesFetched: 0, tilesVisited: 0 };
    }

    let tilesFetched = 0;
    let tilesVisited = 0;
    for (let baseSlot = 0; baseSlot < numTiles; baseSlot += batchSize) {
      const batchEnd = Math.min(baseSlot + batchSize, numTiles);
      const batchRanges = [];
      for (let slot = baseSlot; slot < batchEnd; slot++) {
        const offset = w.lpw_box_plan_tile_offset_f64(handle, slot);
        const lenOrNeg = w.lpw_box_plan_tile_length_f64(handle, slot);
        batchRanges.push({ slot, offset, length: lenOrNeg < 0 ? undefined : lenOrNeg });
      }
      const batchSlices = await Promise.all(
        batchRanges.map(async ({ offset, length }) => {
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
      tilesFetched += batchSlices.length;

      let stopped = false;
      for (let i = 0; i < batchSlices.length; i++) {
        const slot = baseSlot + i;
        const scSlice = batchSlices[i];
        const rc = withWasmBytes(w, scSlice, (scPtr, scLen) =>
          withWasmU32(w, decOpts.seedKey ?? [], (seedPtr) =>
            w.lpw_box_plan_decode_slot(
              handle,
              slot,
              scPtr,
              scLen,
              decOpts.outDtypeId,
              decOpts.roundingId,
              decOpts.roundingId === 2 ? seedPtr : 0,
              decOpts.saturateOverflow,
              decOpts.nodataToNan
            ) >>> 0
          )
        );
        if (rc !== LPW_OK) throw readLastError(w, rc);
        const sc = readCurrentTile(w, copyData);
        sc.slot = slot;
        tilesVisited++;
        if ((await onSubchunk(sc)) === false) {
          stopped = true;
          break;
        }
      }
      if (stopped) break;
    }

    return {
      dtype: check.dtype,
      tilesFetched,
      tilesVisited,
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

function normalizeTolerance(tol, preserveSignedZero, isFloat, hasHeteroMap = false) {
  if (!tol || tol.mode === "lossless") {
    return { mode: !preserveSignedZero && isFloat ? 1 : 0, a: 0, b: 0, kb: 0, perAxis: null };
  }
  switch (tol.mode) {
    case "lossless_unsigned_zero":
      return { mode: 1, a: 0, b: 0, kb: 0, perAxis: null };
    case "absolute":
      return { mode: 2, a: Number(tol.max_error ?? tol.maxError), b: 0, kb: 0, perAxis: null };
    case "heteroscedastic_noise_sigma":
    case "heteroscedastic_max_error": {
      if (!hasHeteroMap) {
        throw new Error(
          `${tol.mode} tolerance requires supplying noiseSigmaMap or maxErrorMap when encoding`
        );
      }
      return {
        mode: !preserveSignedZero && isFloat ? 1 : 0,
        a: Number(tol.step_over_sigma ?? tol.stepOverSigma ?? tol.factor ?? 1.0),
        b: 0,
        kb: 0,
        perAxis: null,
      };
    }
    case "per_axis_absolute": {
      const axis = Number(tol.axis);
      const errs = tol.max_errors ?? tol.maxErrors;
      if (!Number.isInteger(axis) || axis < 0 || !errs || errs.length === 0) {
        throw new Error("per_axis_absolute requires non-negative integer axis and non-empty max_errors");
      }
      return {
        mode: !preserveSignedZero && isFloat ? 1 : 0,
        a: 0,
        b: 0,
        kb: 0,
        perAxis: { axis, maxErrors: Float64Array.from(errs) },
      };
    }
    case "relative_keepbits":
      return {
        mode: !preserveSignedZero && isFloat ? 4 : 3,
        a: 0,
        b: 0,
        kb: Number(tol.keepbits) >>> 0,
        perAxis: null,
      };
    case "relative_max_error":
      return { mode: 5, a: Number(tol.max_rel_error ?? tol.maxRelError), b: 0, kb: 0, perAxis: null };
    case "relative_db":
      return { mode: 6, a: Number(tol.max_error_db ?? tol.maxErrorDb), b: 0, kb: 0, perAxis: null };
    case "cf_physical_error":
      return {
        mode: 7,
        a: Number(tol.phys_max_error ?? tol.physMaxError),
        b: Number(tol.scale_factor ?? tol.scaleFactor),
        kb: 0,
        perAxis: null,
      };
    case "noise_sigma":
      return {
        mode: 8,
        a: Number(tol.noise_sigma ?? tol.noiseSigma),
        b: Number(tol.step_over_sigma ?? tol.stepOverSigma ?? tol.factor),
        kb: 0,
        perAxis: null,
      };
    case "scale_offset_error":
      return {
        mode: 9,
        a: Number(tol.phys_max_error ?? tol.physMaxError),
        b: Number(tol.scale),
        kb: 0,
        perAxis: null,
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
    if (m === "dataset_seeded" || m === "dataset_seeded_with_relative") {
      throw new Error(
        `${m} dither requires deriving per-chunk keys via deriveChunkKey(seed, chunkCoords)`
      );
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

function normalizeBroadcastMap(mapInput, explicitShape, targetShape, numElems, label) {
  let rawArr = mapInput;
  let mShape = explicitShape ?? null;
  if (
    typeof mapInput === "object" &&
    mapInput !== null &&
    !ArrayBuffer.isView(mapInput) &&
    !Array.isArray(mapInput) &&
    "data" in mapInput
  ) {
    rawArr = mapInput.data;
    mShape = mapInput.shape ?? mShape;
  }
  const f64 = rawArr instanceof Float64Array ? rawArr : Float64Array.from(rawArr);
  if (mShape === null || mShape === undefined) {
    mShape = f64.length === numElems ? Array.from(targetShape) : [f64.length];
  } else {
    mShape = Array.from(mShape, (d) => Number(d));
  }
  const expectedMapElems = mShape.reduce((a, b) => a * b, 1);
  if (f64.length !== expectedMapElems) {
    throw new Error(
      `${label} length (${f64.length}) != mapShape [${mShape}] element count (${expectedMapElems})`
    );
  }
  if (mShape.length > targetShape.length) {
    throw new Error(`${label} shape [${mShape}] has more axes than shape [${targetShape}]`);
  }
  const pad = targetShape.length - mShape.length;
  for (let d = 0; d < targetShape.length; d++) {
    const ms = d < pad ? 1 : mShape[d - pad];
    if (ms !== targetShape[d] && ms !== 1) {
      throw new Error(
        `${label} shape [${mShape}] is not broadcast-compatible with shape [${targetShape}]`
      );
    }
  }
  const raw = new Uint8Array(f64.buffer, f64.byteOffset, f64.byteLength);
  return {
    bytes: HOST_IS_LE ? raw : byteswapCopy(raw, 8),
    shape: mShape,
  };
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
  const hasHeteroMap = options.maxErrorMap !== undefined || options.noiseSigmaMap !== undefined;
  const tol = normalizeTolerance(options.tolerance, preserveSignedZero, isFloat, hasHeteroMap);
  const nd = scalarToNodata(dtype, options.nodata);
  const dither = normalizeDither(options.dither);
  const subchunkTargetElems = options.subchunkTargetElems ?? 16_384;
  const scShape = options.subchunkShape ?? null;
  const rawMaxSc = options.maxSubchunkShape ?? options.max_subchunk_shape ?? null;
  let maxScU32 = null;
  if (rawMaxSc !== null && rawMaxSc !== undefined) {
    if (!Array.isArray(rawMaxSc) && !ArrayBuffer.isView(rawMaxSc)) {
      throw new TypeError("maxSubchunkShape must be an array of integers/nulls or null");
    }
    const arrM = Array.from(rawMaxSc, (v) => {
      if (v === null || v === undefined || v === 0) return 0;
      const n = Number(v);
      if (!Number.isInteger(n) || n < 1) {
        throw new Error(`maxSubchunkShape entries must be >= 1 or null, got ${v}`);
      }
      return n >>> 0;
    });
    if (arrM.length !== shape.length) {
      throw new Error(
        `maxSubchunkShape length (${arrM.length}) != shape length (${shape.length})`
      );
    }
    maxScU32 = Uint32Array.from(arrM);
  }
  const rawMapPolicy = options.nanSigmaPolicy ?? options.nan_sigma_policy ?? "error";
  if (rawMapPolicy !== "error" && rawMapPolicy !== "lossless") {
    throw new Error(`Invalid nanSigmaPolicy: ${rawMapPolicy} (expected 'error' or 'lossless')`);
  }
  const mapPolicyId = rawMapPolicy === "lossless" ? 1 : 0;
  const dimOrder = options.dimOrder ?? null;

  let mapKind = 0;
  let mapBytes = new Uint8Array(0);
  let mapShape = [];
  let paramA = tol.a;
  if (options.maxErrorMap !== undefined && options.noiseSigmaMap !== undefined) {
    throw new Error("Specify at most one of maxErrorMap or noiseSigmaMap");
  }
  if (options.maxErrorMap !== undefined) {
    if (
      options.tolerance &&
      options.tolerance.mode !== "heteroscedastic_max_error" &&
      options.tolerance.mode !== "heteroscedastic_noise_sigma"
    ) {
      throw new Error("Cannot combine scalar tolerance with maxErrorMap");
    }
    mapKind = 1;
    const norm = normalizeBroadcastMap(
      options.maxErrorMap,
      options.maxErrorMapShape,
      shape,
      numElems,
      "maxErrorMap"
    );
    mapBytes = norm.bytes;
    mapShape = norm.shape;
  } else if (options.noiseSigmaMap !== undefined) {
    if (
      options.tolerance &&
      options.tolerance.mode !== "heteroscedastic_noise_sigma" &&
      options.tolerance.mode !== "heteroscedastic_max_error"
    ) {
      throw new Error("Cannot combine scalar tolerance with noiseSigmaMap");
    }
    mapKind = 2;
    paramA = Number(
      options.stepOverSigma ??
        (options.tolerance?.mode === "heteroscedastic_noise_sigma" ? tol.a : 1.0)
    );
    const norm = normalizeBroadcastMap(
      options.noiseSigmaMap,
      options.noiseSigmaMapShape,
      shape,
      numElems,
      "noiseSigmaMap"
    );
    mapBytes = norm.bytes;
    mapShape = norm.shape;
  } else if (tol.perAxis !== null) {
    const { axis, maxErrors } = tol.perAxis;
    if (axis >= shape.length) {
      throw new Error(`per_axis_absolute axis ${axis} out of bounds for shape [${shape}]`);
    }
    if (shape[axis] !== maxErrors.length) {
      throw new Error(
        `per_axis_absolute max_errors length ${maxErrors.length} != extent ${shape[axis]} on axis ${axis}`
      );
    }
    mapKind = 1;
    const raw = new Uint8Array(maxErrors.buffer, maxErrors.byteOffset, maxErrors.byteLength);
    mapBytes = HOST_IS_LE ? raw : byteswapCopy(raw, 8);
    mapShape = new Array(shape.length - axis).fill(1);
    mapShape[0] = maxErrors.length;
  }

  const hasExact = options.exactSpecialBits !== undefined && options.exactSpecialBits !== null ? 1 : 0;
  const exactBits = hasExact ? BigInt(options.exactSpecialBits) : 0n;

  if (maxScU32 !== null) {
    const mrc = withWasmU32(w, maxScU32, (mPtr, mNdim) =>
      w.lpw_set_encode_max_sc_shape(mPtr, mNdim) >>> 0
    );
    if (mrc !== LPW_OK) throw readLastError(w, mrc);
  } else {
    w.lpw_set_encode_max_sc_shape(0, 0);
  }
  w.lpw_set_encode_map_policy(mapPolicyId);

  const rc = withWasmBytes(w, rawBytes, (dataPtr, dataLen) =>
    withWasmU32(w, shape, (shPtr, ndim) =>
      withWasmU32(w, scShape ?? [], (scPtr, scNdim) =>
        withWasmU32(w, dimOrder ?? [], (ordPtr, ordNdim) =>
          withWasmU32(w, dither.key, (dkPtr) =>
            withWasmBytes(w, mapBytes, (mPtr, mLen) =>
              withWasmU32(w, mapShape, (msPtr, msNdim) =>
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
                  mLen,
                  msNdim > 0 ? msPtr : 0,
                  msNdim
                ) >>> 0
              )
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
  await initLpcodec(options?.wasmInput);
  return encodeSync(data, dtype, shape, options);
}

export async function deriveChunkKey(datasetSeed, chunkCoords, options = {}) {
  await initLpcodec(options?.wasmInput);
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
