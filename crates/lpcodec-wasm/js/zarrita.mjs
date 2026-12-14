/**
 * `zarrita` Zarr v3 `array_to_bytes` codec plugin and HTTP range-request sub-chunk box reader
 * for the Verus-verified `LPCodec1` codec.
 */

import {
  LPCODEC_V3_NAME,
  LPCODEC_V3_URI,
  castScalarSync,
  configureLpcodec,
  decodeSync,
  encodeSync,
  getCStrides,
  getTypedArrayConstructor,
  initLpcodec,
  iterSubchunkBoxByRange,
  readSubchunkBox,
} from "./index.mjs";

const FLOAT_DTYPES = new Set(["float16", "bfloat16", "float32", "float64"]);
const JSON_DECODER = new TextDecoder();
const SHARD_EMPTY_SENTINEL = 0xffff_ffff_ffff_ffffn;
const ARRAY_META_CACHE = new WeakMap();

let crc32cTable = null;
function getCrc32cTable() {
  if (crc32cTable) return crc32cTable;
  const tbl = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) ? (0x82f63b78 ^ (c >>> 1)) : (c >>> 1);
    }
    tbl[i] = c >>> 0;
  }
  crc32cTable = tbl;
  return tbl;
}

function computeCrc32c(bytes) {
  const tbl = getCrc32cTable();
  let crc = 0xffff_ffff;
  for (let i = 0; i < bytes.byteLength; i++) {
    crc = tbl[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffff_ffff) >>> 0;
}

function isFloatNanBits(dtype, bits) {
  if (dtype === "float16") return (bits & 0x7c00n) === 0x7c00n && (bits & 0x03ffn) !== 0n;
  if (dtype === "bfloat16") return (bits & 0x7f80n) === 0x7f80n && (bits & 0x007fn) !== 0n;
  if (dtype === "float32") return (bits & 0x7f800000n) === 0x7f800000n && (bits & 0x007fffffn) !== 0n;
  if (dtype === "float64") {
    return (
      (bits & 0x7ff0000000000000n) === 0x7ff0000000000000n &&
      (bits & 0x000fffffffffffffn) !== 0n
    );
  }
  return false;
}

function mapZarritaFillValueToNodata(dataType, fillValue, nodataMode = "fill_value") {
  if (nodataMode === "none") return null;
  if (nodataMode === "nan_only" || nodataMode === "nan") {
    return FLOAT_DTYPES.has(dataType) ? "nan" : null;
  }
  if (nodataMode !== "fill_value") {
    throw new Error(`Invalid LPCodec nodata_mode: ${nodataMode}`);
  }
  if (fillValue === null || fillValue === undefined) return null;
  if (typeof fillValue === "number" && Number.isNaN(fillValue)) return "nan";
  if (typeof fillValue === "string") {
    if (fillValue === "NaN") return "nan";
    if (fillValue === "Infinity") return Infinity;
    if (fillValue === "-Infinity") return -Infinity;
    if (/^0x[0-9a-fA-F]+$/.test(fillValue) && FLOAT_DTYPES.has(dataType)) {
      const bits = BigInt(fillValue);
      return isFloatNanBits(dataType, bits) ? "nan" : { kind: "bits", bits };
    }
  }
  return fillValue;
}

function isCContiguous(shape, stride) {
  let expected = 1;
  for (let d = shape.length - 1; d >= 0; d--) {
    if (shape[d] > 1 && stride[d] !== expected) return false;
    expected *= shape[d];
  }
  return true;
}

function packContiguousChunkData(chunk) {
  const { data, shape, stride } = chunk;
  const total = shape.reduce((a, b) => a * b, 1);
  if (isCContiguous(shape, stride)) {
    const exactBytes = total * data.BYTES_PER_ELEMENT;
    return new Uint8Array(data.buffer, data.byteOffset, exactBytes);
  }
  const Ctr = data.constructor;
  const out = new Ctr(total);
  const ndim = shape.length;
  const coord = new Array(ndim).fill(0);
  for (let flat = 0; flat < total; flat++) {
    let srcIdx = 0;
    for (let d = 0; d < ndim; d++) srcIdx += coord[d] * stride[d];
    out[flat] = data[srcIdx];
    for (let d = ndim - 1; d >= 0; d--) {
      coord[d]++;
      if (coord[d] < shape[d]) break;
      coord[d] = 0;
    }
  }
  return new Uint8Array(out.buffer, out.byteOffset, out.byteLength);
}

/**
 * `zarrita` Zarr v3 `array_to_bytes` codec matching `lpcodec-zarrs` and `lpcodec.LpcodecCodec` 1-to-1.
 */
export class LpcodecZarritaCodec {
  kind = "array_to_bytes";
  #cfg;
  #meta;
  #expectedElems;

  constructor(configuration = {}, meta) {
    this.#cfg = configuration ?? {};
    this.#meta = meta;
    this.#expectedElems = (meta?.shape ?? []).reduce((a, b) => a * b, 1);
  }

  static fromConfig(configuration, meta) {
    return new LpcodecZarritaCodec(configuration, meta);
  }

  async decode(bytes) {
    await initLpcodec();
    const res = decodeSync(bytes, { maxElements: this.#expectedElems });
    if (this.#meta?.dataType && res.dtype !== this.#meta.dataType) {
      throw new Error(
        `LPCodec chunk dtype ${res.dtype} does not match Zarr metadata ${this.#meta.dataType}`
      );
    }
    if (
      this.#meta?.shape &&
      (res.shape.length !== this.#meta.shape.length ||
        res.shape.some((s, i) => s !== this.#meta.shape[i]))
    ) {
      throw new Error(
        `LPCodec chunk shape [${res.shape}] does not match Zarr chunk shape [${this.#meta.shape}]`
      );
    }
    return {
      data: res.data,
      shape: res.shape,
      stride: res.stride,
    };
  }

  async encode(chunk) {
    await initLpcodec();
    const rawBytes = packContiguousChunkData(chunk);
    const cfg = this.#cfg;
    const dtype = this.#meta.dataType;
    const nodata = mapZarritaFillValueToNodata(
      dtype,
      this.#meta.fillValue,
      cfg.nodata_mode ?? "fill_value"
    );
    return encodeSync(rawBytes, dtype, chunk.shape, {
      effort: cfg.effort ?? "default",
      tolerance: cfg.tolerance,
      nodata,
      subchunkTargetElems: cfg.subchunk_target_elems ?? 16_384,
      subchunkShape: cfg.subchunk_shape ?? null,
      maxSubchunkShape: cfg.max_subchunk_shape ?? null,
      dimOrder: cfg.dim_order ?? null,
      dither: cfg.dither ?? "auto",
      preserveSignedZero: cfg.preserve_signed_zero ?? true,
      preserveZeroInLossy: cfg.preserve_zero_in_lossy ?? true,
      exactSpecialBits: cfg.exact_special_bits ?? null,
    });
  }
}

/**
 * Register `"lpcodec"` (plus its Zarr v3 URI alias and `"numcodecs.lpcodec"`) in `zarrita.registry`.
 *
 * ```ts
 * import * as zarr from "zarrita";
 * import { registerLpcodec } from "lpcodec-wasm/zarrita";
 *
 * registerLpcodec(zarr.registry);
 * const arr = await zarr.open(store, { kind: "array" });
 * ```
 */
function normalizeZarrCodecConfig(rawCfg = {}) {
  const out = {
    effort: rawCfg.effort ?? "default",
    tolerance: rawCfg.tolerance ?? { mode: "lossless" },
    nodata_mode: rawCfg.nodata_mode ?? "fill_value",
    subchunk_target_elems: rawCfg.subchunk_target_elems ?? 16_384,
    dither:
      rawCfg.dither === undefined
        ? { mode: "auto" }
        : typeof rawCfg.dither === "string"
          ? { mode: rawCfg.dither }
          : rawCfg.dither,
    preserve_signed_zero: rawCfg.preserve_signed_zero ?? true,
    preserve_zero_in_lossy: rawCfg.preserve_zero_in_lossy ?? true,
  };
  if (rawCfg.subchunk_shape !== undefined && rawCfg.subchunk_shape !== null) {
    out.subchunk_shape = Array.from(rawCfg.subchunk_shape);
  }
  if (rawCfg.max_subchunk_shape !== undefined && rawCfg.max_subchunk_shape !== null) {
    out.max_subchunk_shape = Array.from(rawCfg.max_subchunk_shape);
  }
  if (rawCfg.dim_order !== undefined && rawCfg.dim_order !== null) {
    out.dim_order = Array.from(rawCfg.dim_order);
  }
  if (rawCfg.exact_special_bits !== undefined && rawCfg.exact_special_bits !== null) {
    out.exact_special_bits = rawCfg.exact_special_bits;
  }
  return out;
}

/**
 * Construct a complete, self-describing Zarr v3 `"lpcodec"` codec metadata entry `{ name, configuration }`
 * for `zarrita.create(store, { codecs: [lpcodecCodecConfig(...)] })`.
 */
export function lpcodecCodecConfig(configuration = {}) {
  return {
    name: LPCODEC_V3_NAME,
    configuration: normalizeZarrCodecConfig(configuration),
  };
}

export function registerLpcodec(registry, options = {}) {
  if (options?.wasmInput !== undefined) {
    configureLpcodec({ wasmInput: options.wasmInput });
  }
  const regWasmInput = options?.wasmInput;
  const loader = async () => {
    await initLpcodec(regWasmInput);
    return LpcodecZarritaCodec;
  };
  registry.set(LPCODEC_V3_NAME, loader);
  registry.set(LPCODEC_V3_URI, loader);
  registry.set("numcodecs.lpcodec", loader);
  return registry;
}

/**
 * Read an axis-aligned box `[boxStart..+boxShape)` from a single Zarr chunk key inside any
 * `@zarrita/storage` `Readable` store (`FetchStore`, `FileSystemStore`, or custom store) using
 * HTTP / byte-range requests (`store.getRange`) so only the header prefix and intersecting
 * `LPCodec1` sub-chunks are downloaded and decoded.
 */
export async function readSubchunkBoxFromStore(
  store,
  chunkPath,
  boxStart,
  boxShape,
  options = {}
) {
  const normalizedPath = chunkPath.startsWith("/") ? chunkPath : `/${chunkPath}`;
  if (typeof store.getRange !== "function") {
    const full = await store.get(normalizedPath, options.storeOptions);
    if (!full) return undefined;
    return readSubchunkBox(
      (offset, length) =>
        length === undefined ? full.subarray(offset) : full.subarray(offset, offset + length),
      boxStart,
      boxShape,
      options
    );
  }

  let cachedFull = null;
  return readSubchunkBox(
    async (offset, length) => {
      if (length === undefined) {
        if (!cachedFull) {
          cachedFull = await store.get(normalizedPath, options.storeOptions);
        }
        return cachedFull ? cachedFull.subarray(offset) : undefined;
      }
      return store.getRange(normalizedPath, { offset, length }, options.storeOptions);
    },
    boxStart,
    boxShape,
    options
  );
}

function resolveChunkPath(arrPath, chunkCoords, separator = "/", v3Default = true) {
  const base = arrPath === "/" ? "" : arrPath.replace(/\/+$/, "");
  if (chunkCoords.length === 0) {
    return v3Default ? `${base}/c` : `${base}/0`;
  }
  const joined = chunkCoords.join(separator);
  return v3Default ? `${base}/c${separator}${joined}` : `${base}/${joined}`;
}

async function inspectZarrV3ArrayMeta(arr, storeOptions) {
  if (!arr || typeof arr !== "object" || !arr.store || typeof arr.store.get !== "function") {
    return null;
  }
  let cached = ARRAY_META_CACHE.get(arr);
  if (!cached) {
    const p = (async () => {
      const base = !arr.path || arr.path === "/" ? "" : arr.path.replace(/\/+$/, "");
      const metaKey = `${base}/zarr.json`;
      const raw = await arr.store.get(metaKey, storeOptions);
      if (!raw) return null;
      let parsed;
      try {
        parsed = JSON.parse(JSON_DECODER.decode(raw));
      } catch {
        return null;
      }
      if (!parsed || parsed.zarr_format !== 3 || parsed.node_type !== "array") {
        return null;
      }
      const cke = parsed.chunk_key_encoding;
      const separator = cke?.configuration?.separator ?? (cke?.name === "v2" ? "." : "/");
      const v3Default = (cke?.name ?? "default") === "default";
      const outerShape = parsed.chunk_grid?.configuration?.chunk_shape ?? arr.chunks ?? null;
      const codecs = Array.isArray(parsed.codecs) ? parsed.codecs : [];
      if (codecs.length === 1 && codecs[0]?.name === "sharding_indexed") {
        const scfg = codecs[0].configuration ?? {};
        const innerCodecs = Array.isArray(scfg.codecs) ? scfg.codecs : [];
        if (
          innerCodecs.length !== 1 ||
          (innerCodecs[0]?.name !== LPCODEC_V3_NAME && innerCodecs[0]?.name !== LPCODEC_V3_URI)
        ) {
          return {
            separator,
            v3Default,
            isLpcodec: false,
            nonLpSharded: true,
            nodataMode: "fill_value",
            sharding: null,
          };
        }
        const innerChunkShape = scfg.chunk_shape.map(Number);
        const outerChunkShape = outerShape.map(Number);
        const innerGrid = outerChunkShape.map((os, d) => os / innerChunkShape[d]);
        const numInner = innerGrid.reduce((a, b) => a * b, 1);
        const indexLocation = scfg.index_location ?? "end";
        const idxCodecs = Array.isArray(scfg.index_codecs) ? scfg.index_codecs : [];
        let littleEndian = true;
        let hasCrc32c = false;
        for (const ic of idxCodecs) {
          if (ic?.name === "bytes") {
            littleEndian = (ic.configuration?.endian ?? "little") === "little";
          } else if (ic?.name === "crc32c") {
            hasCrc32c = true;
          } else {
            return {
              separator,
              v3Default,
              isLpcodec: false,
              unsupportedShardIndexCodec: ic?.name ?? "unknown",
              nodataMode: innerCodecs[0]?.configuration?.nodata_mode ?? "fill_value",
              sharding: null,
            };
          }
        }
        return {
          separator,
          v3Default,
          isLpcodec: true,
          nodataMode: innerCodecs[0]?.configuration?.nodata_mode ?? "fill_value",
          codecConfiguration: normalizeZarrCodecConfig(innerCodecs[0]?.configuration ?? {}),
          sharding: {
            outerChunkShape,
            innerChunkShape,
            innerGrid,
            innerGridStrides: getCStrides(innerGrid),
            numInner,
            indexLocation,
            littleEndian,
            hasCrc32c,
            indexByteLength: numInner * 16 + (hasCrc32c ? 4 : 0),
          },
        };
      }
      const isDirectLpcodec =
        codecs.length === 1 &&
        (codecs[0]?.name === LPCODEC_V3_NAME || codecs[0]?.name === LPCODEC_V3_URI);
      const lpEntry = codecs.find(
        (c) => c?.name === LPCODEC_V3_NAME || c?.name === LPCODEC_V3_URI
      );
      return {
        separator,
        v3Default,
        isLpcodec: isDirectLpcodec,
        outerChunkShape: outerShape ? outerShape.map(Number) : null,
        nodataMode: lpEntry?.configuration?.nodata_mode ?? "fill_value",
        codecConfiguration: lpEntry ? normalizeZarrCodecConfig(lpEntry.configuration ?? {}) : null,
        sharding: null,
      };
    })().catch((err) => {
      if (ARRAY_META_CACHE.get(arr) === p) {
        ARRAY_META_CACHE.delete(arr);
      }
      throw err;
    });
    ARRAY_META_CACHE.set(arr, p);
    cached = p;
  }
  return cached;
}

/**
 * Read back the complete normalized `"lpcodec"` compression configuration stored in `zarr.json`
 * (automatically unwrapping `sharding_indexed` when sharded), or `null` if `arr` does not use `"lpcodec"`.
 */
export async function inspectZarrCodec(arr, options = {}) {
  const parsedMeta = await inspectZarrV3ArrayMeta(arr, options.storeOptions);
  if (!parsedMeta?.codecConfiguration) return null;
  if (parsedMeta.sharding) {
    return {
      configuration: parsedMeta.codecConfiguration,
      isSharded: true,
      outerChunkShape: parsedMeta.sharding.outerChunkShape.slice(),
      innerChunkShape: parsedMeta.sharding.innerChunkShape.slice(),
      indexLocation: parsedMeta.sharding.indexLocation,
    };
  }
  return {
    configuration: parsedMeta.codecConfiguration,
    isSharded: false,
    outerChunkShape: parsedMeta.outerChunkShape ? parsedMeta.outerChunkShape.slice() : null,
    innerChunkShape: null,
    indexLocation: null,
  };
}

async function fetchShardIndexTable(store, shardPath, sharding, storeOptions) {
  const normalizedPath = shardPath.startsWith("/") ? shardPath : `/${shardPath}`;
  let idxBytes;
  let fullShard = null;
  if (typeof store.getRange === "function") {
    const req =
      sharding.indexLocation === "start"
        ? { offset: 0, length: sharding.indexByteLength }
        : { suffixLength: sharding.indexByteLength };
    idxBytes = await store.getRange(normalizedPath, req, storeOptions);
  } else {
    fullShard = await store.get(normalizedPath, storeOptions);
    if (!fullShard) return null;
    idxBytes =
      sharding.indexLocation === "start"
        ? fullShard.subarray(0, sharding.indexByteLength)
        : fullShard.subarray(Math.max(0, fullShard.byteLength - sharding.indexByteLength));
  }
  if (!idxBytes) return null;
  if (idxBytes.byteLength < sharding.indexByteLength) {
    throw new Error(
      `Truncated Zarr v3 shard index at ${normalizedPath}: got ${idxBytes.byteLength} B, expected ${sharding.indexByteLength} B`
    );
  }
  const tableBytes = sharding.numInner * 16;
  if (sharding.hasCrc32c) {
    const payloadView = idxBytes.subarray(0, tableBytes);
    const crcDv = new DataView(idxBytes.buffer, idxBytes.byteOffset + tableBytes, 4);
    const expectedCrc = crcDv.getUint32(0, true);
    const actualCrc = computeCrc32c(payloadView);
    if (expectedCrc !== actualCrc) {
      throw new Error(
        `Zarr v3 shard index CRC32C mismatch at ${normalizedPath}: expected 0x${expectedCrc.toString(16)}, got 0x${actualCrc.toString(16)}`
      );
    }
  }
  const dv = new DataView(idxBytes.buffer, idxBytes.byteOffset, tableBytes);
  return { dv, fullShard, normalizedPath };
}

const DEFAULT_SINGLE_FETCH_THRESHOLD = 65_536; // 64 KiB single-RTT sharded inner-chunk fast path

function makeInnerRangeReader(
  store,
  normalizedPath,
  fullShard,
  innerOff,
  innerLen,
  storeOptions,
  singleFetchThreshold = DEFAULT_SINGLE_FETCH_THRESHOLD
) {
  if (fullShard) {
    const innerSlice = fullShard.subarray(innerOff, innerOff + innerLen);
    return (offset, length) =>
      length === undefined
        ? innerSlice.subarray(offset)
        : innerSlice.subarray(offset, Math.min(offset + length, innerLen));
  }
  if (innerLen <= singleFetchThreshold) {
    let cachedInner = null;
    return async (offset, length) => {
      if (innerLen === 0) return new Uint8Array(0);
      if (!cachedInner) {
        cachedInner = await store.getRange(
          normalizedPath,
          { offset: innerOff, length: innerLen },
          storeOptions
        );
      }
      if (!cachedInner) return undefined;
      const end = length === undefined ? cachedInner.byteLength : Math.min(offset + length, cachedInner.byteLength);
      return offset >= end ? new Uint8Array(0) : cachedInner.subarray(offset, end);
    };
  }
  return async (offset, length) => {
    const avail = Math.max(0, innerLen - offset);
    if (avail === 0) return new Uint8Array(0);
    const reqLen = length === undefined ? avail : Math.min(length, avail);
    return store.getRange(normalizedPath, { offset: innerOff + offset, length: reqLen }, storeOptions);
  };
}

function iterIntersectingInnerChunks(boxStart, boxShape, sharding) {
  const ndim = boxShape.length;
  if (boxShape.some((s) => s <= 0)) return [];
  const lo = new Array(ndim);
  const hi = new Array(ndim);
  for (let d = 0; d < ndim; d++) {
    const cs = sharding.innerChunkShape[d];
    lo[d] = Math.floor(boxStart[d] / cs);
    hi[d] = Math.floor((boxStart[d] + boxShape[d] - 1) / cs);
  }
  const items = [];
  const coord = lo.slice();
  while (true) {
    let slot = 0;
    const localStart = new Array(ndim);
    const localShape = new Array(ndim);
    const boxOffset = new Array(ndim);
    const shardInnerOrigin = new Array(ndim);
    for (let d = 0; d < ndim; d++) {
      slot += coord[d] * sharding.innerGridStrides[d];
      const cs = sharding.innerChunkShape[d];
      const origin = coord[d] * cs;
      shardInnerOrigin[d] = origin;
      const sLo = Math.max(origin, boxStart[d]);
      const sHi = Math.min(origin + cs, boxStart[d] + boxShape[d]);
      localStart[d] = sLo - origin;
      localShape[d] = sHi - sLo;
      boxOffset[d] = sLo - boxStart[d];
    }
    items.push({ slot, shardInnerOrigin, localStart, localShape, boxOffset });
    let d = ndim - 1;
    while (d >= 0) {
      coord[d]++;
      if (coord[d] <= hi[d]) break;
      coord[d] = lo[d];
      d--;
    }
    if (d < 0) break;
  }
  return items;
}

function copyPatchIntoNdBox(dst, dstStrides, boxOffset, patchShape, src) {
  const ndim = patchShape.length;
  const total = patchShape.reduce((a, b) => a * b, 1);
  if (total === 0) return;
  if (ndim === 0) {
    dst[0] = src[0];
    return;
  }
  const rowLen = patchShape[ndim - 1];
  const outerRows = total / rowLen;
  const coord = new Array(ndim).fill(0);
  for (let r = 0; r < outerRows; r++) {
    let dstOff = 0;
    for (let d = 0; d < ndim; d++) {
      dstOff += (boxOffset[d] + coord[d]) * dstStrides[d];
    }
    const srcOff = r * rowLen;
    dst.set(src.subarray(srcOff, srcOff + rowLen), dstOff);
    if (r + 1 < outerRows) {
      for (let d = ndim - 2; d >= 0; d--) {
        coord[d]++;
        if (coord[d] < patchShape[d]) break;
        coord[d] = 0;
      }
    }
  }
}

function buildFillBoxResult(arr, boxShape, nodataMode, options) {
  const total = boxShape.reduce((a, b) => a * b, 1);
  const nodata = mapZarritaFillValueToNodata(
    arr.dtype,
    arr.fillValue,
    options.nodataMode ?? nodataMode ?? "fill_value"
  );
  const castFill = castScalarSync(arr.dtype, arr.fillValue, nodata, options);
  const Ctr = getTypedArrayConstructor(castFill.dtype);
  const data = new Ctr(total);
  if (total > 0) {
    data.fill(castFill.data[0]);
  }
  return {
    dtype: castFill.dtype,
    shape: Array.from(boxShape),
    stride: getCStrides(boxShape),
    bytes: new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
    data,
    tilesFetched: 0,
    totalBytes: 0,
  };
}

/**
 * Fetch and decode only the intersecting ND sub-chunks of `[boxStart..+boxShape)` inside chunk
 * (or outer shard on `sharding_indexed` arrays!) `chunkCoords` of a `zarrita.Array`, filling
 * missing chunks or empty inner shard slots with `arr.fillValue`.
 */
function normalizeConcurrency(value) {
  if (value === undefined || value === null) return 8;
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 1) {
    throw new RangeError(`fetchConcurrency must be a positive safe integer, got ${String(value)}`);
  }
  return value;
}

function normalizeNonNegativeSafeInt(value, name, defaultValue) {
  if (value === undefined || value === null) return defaultValue;
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) {
    throw new RangeError(`${name} must be a non-negative safe integer, got ${String(value)}`);
  }
  return value;
}

export async function getSubchunkBox(
  arr,
  chunkCoords,
  boxStart,
  boxShape,
  options = {}
) {
  const concurrency = normalizeConcurrency(options.fetchConcurrency);
  const parsedMeta = await inspectZarrV3ArrayMeta(arr, options.storeOptions);
  if (parsedMeta?.nonLpSharded) {
    throw new Error(
      "LPCodec sharded partial reader requires sharding_indexed inner codec to be exclusively 'lpcodec'"
    );
  }
  if (parsedMeta?.unsupportedShardIndexCodec) {
    throw new Error(`Unsupported sharding_indexed index codec: ${parsedMeta.unsupportedShardIndexCodec}`);
  }
  const separator = options.chunkSeparator ?? parsedMeta?.separator ?? "/";
  const v3Default = options.v3DefaultChunkKey ?? parsedMeta?.v3Default ?? true;
  const chunkPath = resolveChunkPath(arr.path ?? "/", chunkCoords, separator, v3Default);

  if (parsedMeta?.sharding) {
    await initLpcodec(options?.wasmInput);
    const sh = parsedMeta.sharding;
    const singleFetchThreshold = normalizeNonNegativeSafeInt(
      options.singleFetchThreshold,
      "singleFetchThreshold",
      options.initialPrefixBytes !== undefined
        ? normalizeNonNegativeSafeInt(options.initialPrefixBytes, "initialPrefixBytes", DEFAULT_SINGLE_FETCH_THRESHOLD)
        : DEFAULT_SINGLE_FETCH_THRESHOLD
    );
    const outBox = buildFillBoxResult(arr, boxShape, parsedMeta.nodataMode, options);
    const total = boxShape.reduce((a, b) => a * b, 1);
    if (total === 0) return outBox;

    const shardIdx = await fetchShardIndexTable(arr.store, chunkPath, sh, options.storeOptions);
    if (!shardIdx) return outBox;

    const items = iterIntersectingInnerChunks(boxStart, boxShape, sh);
    const limiter = createRequestLimiter(concurrency);
    const throttledStore = wrapStoreWithLimiter(arr.store, limiter);
    const innerQ = makeBoundedQueue(concurrency);
    let tilesFetched = 0;
    let totalBytes = 0;
    let totalKnown = true;
    for (const { slot, localStart, localShape, boxOffset } of items) {
      innerQ.add(async () => {
        const offBig = shardIdx.dv.getBigUint64(slot * 16, sh.littleEndian);
        const lenBig = shardIdx.dv.getBigUint64(slot * 16 + 8, sh.littleEndian);
        if (offBig === SHARD_EMPTY_SENTINEL && lenBig === SHARD_EMPTY_SENTINEL) {
          return;
        }
        const getInnerRange = makeInnerRangeReader(
          throttledStore,
          shardIdx.normalizedPath,
          shardIdx.fullShard,
          Number(offBig),
          Number(lenBig),
          options.storeOptions,
          singleFetchThreshold
        );
        const subRes = await readSubchunkBox(getInnerRange, localStart, localShape, options);
        if (!subRes) return;
        tilesFetched += subRes.tilesFetched ?? 0;
        if (subRes.totalBytes === null || subRes.totalBytes === undefined) {
          totalKnown = false;
        } else {
          totalBytes += subRes.totalBytes;
        }
        copyPatchIntoNdBox(outBox.data, outBox.stride, boxOffset, localShape, subRes.data);
      });
    }
    await innerQ.onIdle();
    outBox.tilesFetched = tilesFetched;
    outBox.totalBytes = totalKnown ? totalBytes : null;
    return outBox;
  }

  const res = await readSubchunkBoxFromStore(
    arr.store,
    chunkPath,
    boxStart,
    boxShape,
    options
  );
  if (res !== undefined) return res;

  await initLpcodec(options?.wasmInput);
  return buildFillBoxResult(arr, boxShape, parsedMeta?.nodataMode, options);
}

/**
 * Stream only the intersecting ND sub-chunks of `[boxStart..+boxShape)` from `chunkPath` in a
 * `RangeReadableStore` through `onSubchunk(sc)` using a single reused WASM tile buffer.
 */
export async function iterSubchunkBoxFromStore(
  store,
  chunkPath,
  boxStart,
  boxShape,
  onSubchunk,
  options = {}
) {
  const normalizedPath = chunkPath.startsWith("/") ? chunkPath : `/${chunkPath}`;
  if (typeof store.getRange !== "function") {
    const full = await store.get(normalizedPath, options.storeOptions);
    if (!full) return undefined;
    return iterSubchunkBoxByRange(
      (offset, length) =>
        length === undefined ? full.subarray(offset) : full.subarray(offset, offset + length),
      boxStart,
      boxShape,
      onSubchunk,
      options
    );
  }

  let cachedFull = null;
  return iterSubchunkBoxByRange(
    async (offset, length) => {
      if (length === undefined) {
        if (!cachedFull) {
          cachedFull = await store.get(normalizedPath, options.storeOptions);
        }
        return cachedFull ? cachedFull.subarray(offset) : undefined;
      }
      return store.getRange(normalizedPath, { offset, length }, options.storeOptions);
    },
    boxStart,
    boxShape,
    onSubchunk,
    options
  );
}

/**
 * Stream only the intersecting ND sub-chunks of `[boxStart..+boxShape)` inside chunk `chunkCoords`
 * of a `zarrita.Array` through sync or async `onSubchunk(sc)` (e.g. WebGPU `writeBuffer` / WebGL2
 * `texSubImage2D` tile uploads) without allocating a full-chunk output buffer.
 */
export async function iterSubchunkBox(
  arr,
  chunkCoords,
  boxStart,
  boxShape,
  onSubchunk,
  options = {}
) {
  normalizeConcurrency(options.fetchConcurrency);
  const parsedMeta = await inspectZarrV3ArrayMeta(arr, options.storeOptions);
  if (parsedMeta?.nonLpSharded) {
    throw new Error(
      "LPCodec sharded partial reader requires sharding_indexed inner codec to be exclusively 'lpcodec'"
    );
  }
  if (parsedMeta?.unsupportedShardIndexCodec) {
    throw new Error(`Unsupported sharding_indexed index codec: ${parsedMeta.unsupportedShardIndexCodec}`);
  }
  const separator = options.chunkSeparator ?? parsedMeta?.separator ?? "/";
  const v3Default = options.v3DefaultChunkKey ?? parsedMeta?.v3Default ?? true;
  const chunkPath = resolveChunkPath(arr.path ?? "/", chunkCoords, separator, v3Default);

  if (parsedMeta?.sharding) {
    await initLpcodec(options?.wasmInput);
    const sh = parsedMeta.sharding;
    const singleFetchThreshold = normalizeNonNegativeSafeInt(
      options.singleFetchThreshold,
      "singleFetchThreshold",
      options.initialPrefixBytes !== undefined
        ? normalizeNonNegativeSafeInt(options.initialPrefixBytes, "initialPrefixBytes", DEFAULT_SINGLE_FETCH_THRESHOLD)
        : DEFAULT_SINGLE_FETCH_THRESHOLD
    );
    const shardIdx = await fetchShardIndexTable(arr.store, chunkPath, sh, options.storeOptions);
    if (!shardIdx) return undefined;

    const items = iterIntersectingInnerChunks(boxStart, boxShape, sh);
    let tilesFetched = 0;
    let tilesVisited = 0;
    let outDtype = null;
    for (const { slot, shardInnerOrigin, localStart, localShape, boxOffset } of items) {
      const offBig = shardIdx.dv.getBigUint64(slot * 16, sh.littleEndian);
      const lenBig = shardIdx.dv.getBigUint64(slot * 16 + 8, sh.littleEndian);
      if (offBig === SHARD_EMPTY_SENTINEL && lenBig === SHARD_EMPTY_SENTINEL) {
        continue;
      }
      const getInnerRange = makeInnerRangeReader(
        arr.store,
        shardIdx.normalizedPath,
        shardIdx.fullShard,
        Number(offBig),
        Number(lenBig),
        options.storeOptions,
        singleFetchThreshold
      );
      let aborted = false;
      const subSummary = await iterSubchunkBoxByRange(
        getInnerRange,
        localStart,
        localShape,
        async (sc) => {
          sc.chunkOffset = sc.chunkOffset.map((v, d) => shardInnerOrigin[d] + v);
          sc.boxOffset = sc.boxOffset.map((v, d) => boxOffset[d] + v);
          const cont = await onSubchunk(sc);
          if (cont === false) aborted = true;
          return cont;
        },
        options
      );
      if (subSummary) {
        outDtype = subSummary.dtype;
        tilesFetched += subSummary.tilesFetched;
        tilesVisited += subSummary.tilesVisited;
      }
      if (aborted) break;
    }
    if (outDtype === null) {
      const check = castScalarSync(arr.dtype ?? "float32", null, null, options);
      outDtype = check.dtype;
    }
    return { dtype: outDtype, tilesFetched, tilesVisited };
  }

  return iterSubchunkBoxFromStore(
    arr.store,
    chunkPath,
    boxStart,
    boxShape,
    onSubchunk,
    options
  );
}

function normalizeSliceInt(v, label) {
  if (v === null || v === undefined) return null;
  if (typeof v === "bigint") {
    if (v > BigInt(Number.MAX_SAFE_INTEGER) || v < BigInt(Number.MIN_SAFE_INTEGER)) {
      throw new RangeError(`Slice ${label} ${v} exceeds Number.MAX_SAFE_INTEGER`);
    }
    return Number(v);
  }
  if (typeof v !== "number" || !Number.isSafeInteger(v)) {
    throw new RangeError(`Slice ${label} must be null or a safe integer, got ${String(v)}`);
  }
  return v;
}

/**
 * Construct a Python-style `{ start, stop, step }` slice descriptor matching `zarrita.slice()`.
 */
export function slice(start, stop, step = null) {
  if (stop === undefined) {
    stop = start;
    start = null;
  }
  const normStep = normalizeSliceInt(step, "step");
  if (normStep === 0) {
    throw new RangeError("slice step cannot be zero");
  }
  return {
    start: normalizeSliceInt(start, "start"),
    stop: normalizeSliceInt(stop, "stop"),
    step: normStep,
  };
}

function computeSliceIndices(sel, length) {
  let start = normalizeSliceInt(sel.start, "start");
  let stop = normalizeSliceInt(sel.stop, "stop");
  let step = normalizeSliceInt(sel.step, "step");
  if (step === 0) {
    throw new RangeError("slice step cannot be zero");
  }
  step = step ?? 1;
  const neg = step < 0;
  const lower = neg ? -1 : 0;
  const upper = neg ? length - 1 : length;
  if (start === null) {
    start = neg ? upper : lower;
  } else {
    if (start < 0) {
      start += length;
      if (start < lower) start = lower;
    } else if (start > upper) {
      start = upper;
    }
  }
  if (stop === null) {
    stop = neg ? lower : upper;
  } else {
    if (stop < 0) {
      stop += length;
      if (stop < lower) stop = lower;
    } else if (stop > upper) {
      stop = upper;
    }
  }
  const outLen = neg
    ? Math.max(0, Math.ceil((start - stop) / -step))
    : Math.max(0, Math.ceil((stop - start) / step));
  return { start, stop, step, outLen };
}

function computeAxisChunkHits(ax, dimLen, chunkSize) {
  if (ax.isScalar) {
    const c = Math.floor(ax.start / chunkSize);
    const origin = c * chunkSize;
    return [
      {
        chunkIdx: c,
        localStart: ax.start - origin,
        localLen: 1,
        globalStart: ax.start,
      },
    ];
  }
  const hits = [];
  if (ax.step > 0) {
    let k = 0;
    while (k < ax.outLen) {
      const gMin = ax.start + k * ax.step;
      const c = Math.floor(gMin / chunkSize);
      const origin = c * chunkSize;
      const chunkEnd = Math.min(origin + chunkSize, dimLen);
      const kHi = Math.min(ax.outLen - 1, Math.floor((chunkEnd - 1 - ax.start) / ax.step));
      const gMax = ax.start + kHi * ax.step;
      hits.push({
        chunkIdx: c,
        localStart: gMin - origin,
        localLen: gMax - gMin + 1,
        globalStart: gMin,
      });
      k = kHi + 1;
    }
    return hits;
  }
  const negStep = -ax.step;
  let k = 0;
  while (k < ax.outLen) {
    const gMax = ax.start + k * ax.step;
    const c = Math.floor(gMax / chunkSize);
    const origin = c * chunkSize;
    const kHi = Math.min(ax.outLen - 1, Math.floor((ax.start - origin) / negStep));
    const gMin = ax.start + kHi * ax.step;
    hits.push({
      chunkIdx: c,
      localStart: gMin - origin,
      localLen: gMax - gMin + 1,
      globalStart: gMin,
    });
    k = kHi + 1;
  }
  hits.reverse();
  return hits;
}

function resolveMergedSignal(options) {
  const sigs = [options?.signal, options?.opts?.signal, options?.storeOptions?.signal].filter(Boolean);
  if (sigs.length === 0) return undefined;
  if (sigs.length === 1) return sigs[0];
  if (typeof AbortSignal !== "undefined" && typeof AbortSignal.any === "function") {
    return AbortSignal.any(sigs);
  }
  return sigs[0];
}

function createRequestLimiter(concurrency = 8) {
  const limit = normalizeConcurrency(concurrency);
  let active = 0;
  const waiters = [];
  return async function runLimited(fn) {
    if (active >= limit) {
      await new Promise((resolve) => waiters.push(resolve));
    }
    active++;
    try {
      return await fn();
    } finally {
      active--;
      if (waiters.length > 0) {
        const next = waiters.shift();
        next();
      }
    }
  };
}

function wrapStoreWithLimiter(store, runLimited) {
  if (!runLimited) return store;
  const wrapped = {
    get: (key, opts) => runLimited(() => store.get(key, opts)),
  };
  if (typeof store.getRange === "function") {
    wrapped.getRange = (key, range, opts) => runLimited(() => store.getRange(key, range, opts));
  }
  return wrapped;
}

function makeBoundedQueue(concurrency = 8) {
  const limit = normalizeConcurrency(concurrency);
  const tasks = [];
  return {
    add(fn) {
      tasks.push(fn);
    },
    async onIdle() {
      let idx = 0;
      const workers = Array.from({ length: Math.min(limit, tasks.length) }, async () => {
        while (idx < tasks.length) {
          const cur = idx++;
          await tasks[cur]();
        }
      });
      await Promise.all(workers);
    },
  };
}

function copyStridedSubBoxIntoOut(outData, outStride, axesMeta, chunkGlobalStart, localShape, srcData) {
  const srcStride = getCStrides(localShape);
  const perAxisPairs = [];
  let keptPos = 0;
  for (let d = 0; d < axesMeta.length; d++) {
    const ax = axesMeta[d];
    const gLo = chunkGlobalStart[d];
    const gHi = gLo + localShape[d];
    if (ax.isScalar) {
      if (ax.start < gLo || ax.start >= gHi) return;
      perAxisPairs.push({ isScalar: true, pairs: [[0, ax.start - gLo]] });
    } else {
      const pairs = [];
      const { start, step, outLen } = ax;
      if (step > 0) {
        const firstK = start >= gLo ? 0 : Math.ceil((gLo - start) / step);
        for (let k = firstK; k < outLen; k++) {
          const g = start + k * step;
          if (g >= gHi) break;
          pairs.push([k, g - gLo]);
        }
      } else {
        const negStep = -step;
        const hiIdx = gHi - 1;
        const firstK = start <= hiIdx ? 0 : Math.ceil((start - hiIdx) / negStep);
        for (let k = firstK; k < outLen; k++) {
          const g = start + k * step;
          if (g < gLo) break;
          pairs.push([k, g - gLo]);
        }
      }
      if (pairs.length === 0) return;
      perAxisPairs.push({ isScalar: false, outAxis: keptPos++, pairs });
    }
  }

  function walk(d, dstOff, srcOff) {
    if (d === perAxisPairs.length) {
      outData[dstOff] = srcData[srcOff];
      return;
    }
    const entry = perAxisPairs[d];
    const sSt = srcStride[d];
    if (entry.isScalar) {
      walk(d + 1, dstOff, srcOff + entry.pairs[0][1] * sSt);
    } else {
      const dSt = outStride[entry.outAxis];
      for (let i = 0; i < entry.pairs.length; i++) {
        const [outK, localIdx] = entry.pairs[i];
        walk(d + 1, dstOff + outK * dSt, srcOff + localIdx * sSt);
      }
    }
  }
  walk(0, 0, 0);
}

/**
 * Drop-in replacement for `zarrita.get(arr, selection, options)` with automatic `LPCodec1`
 * sub-chunk HTTP `Range` partial reads across unsharded and `sharding_indexed` Zarr v3 arrays.
 *
 * - When `arr` is backed by `"lpcodec"` (directly or inside `sharding_indexed`), splits `selection`
 *   across intersecting chunks / outer shards, fetches only intersecting `LPCodec1` sub-chunks
 *   (using the 64 KiB single-RTT inner-chunk fast path on sharded stores), squeezes integer-indexed
 *   axes, and returns `{ data, shape, stride }` (or a scalar when all axes are integer-indexed).
 * - When `arr` uses any other Zarr codec (e.g. `zstd` or `bytes` coordinate arrays in the same store),
 *   delegates transparently to `options.fallbackGet ?? (await import("zarrita")).get`.
 */
export async function get(arr, selection = null, options = {}) {
  const concurrency = normalizeConcurrency(options.fetchConcurrency);
  const signal = resolveMergedSignal(options);
  signal?.throwIfAborted();
  const storeOptions = signal ? { ...options.storeOptions, signal } : options.storeOptions;
  const parsedMeta = await inspectZarrV3ArrayMeta(arr, storeOptions);

  if (!parsedMeta?.isLpcodec) {
    const fb = options.fallbackGet ?? (await import("zarrita")).get;
    return fb(arr, selection, options);
  }

  const subOpts = {
    ...options,
    storeOptions,
  };
  const arrShape = arr.shape;
  const ndim = arrShape.length;

  // 0D scalar array (`shape: []`)
  if (ndim === 0) {
    if (selection !== null && selection !== undefined && (!Array.isArray(selection) || selection.length > 0)) {
      throw new RangeError("0D scalar array selection must be null or []");
    }
    const box = await getSubchunkBox(arr, [], [], [], subOpts);
    return box.data[0];
  }

  let normSel;
  if (selection === null || selection === undefined) {
    normSel = new Array(ndim).fill(null);
  } else if (Array.isArray(selection)) {
    if (selection.length > ndim) {
      throw new RangeError(
        `Selection has ${selection.length} axes, but array has ${ndim} dimensions`
      );
    }
    normSel = selection.length === ndim
      ? selection
      : [...selection, ...new Array(ndim - selection.length).fill(null)];
  } else {
    throw new TypeError("Selection must be null or an array of slice / number / null indexers");
  }

  const axesMeta = new Array(ndim);
  const outShape = [];
  const boxStart = new Array(ndim);
  const boxLen = new Array(ndim);
  let allUnitStep = true;

  for (let d = 0; d < ndim; d++) {
    const dimLen = arrShape[d];
    const sel = normSel[d];
    if (sel === null || sel === undefined) {
      axesMeta[d] = { isScalar: false, start: 0, step: 1, outLen: dimLen };
      outShape.push(dimLen);
      boxStart[d] = 0;
      boxLen[d] = dimLen;
    } else if (typeof sel === "number") {
      if (!Number.isSafeInteger(sel)) {
        throw new TypeError(`Axis ${d} scalar index must be a safe integer, got ${sel}`);
      }
      const idx = sel < 0 ? sel + dimLen : sel;
      if (idx < 0 || idx >= dimLen) {
        throw new RangeError(`Index ${sel} is out of bounds for axis ${d} with size ${dimLen}`);
      }
      axesMeta[d] = { isScalar: true, start: idx, step: 1, outLen: 1 };
      boxStart[d] = idx;
      boxLen[d] = 1;
    } else if (typeof sel === "object") {
      const { start, step, outLen } = computeSliceIndices(sel, dimLen);
      axesMeta[d] = { isScalar: false, start, step, outLen };
      outShape.push(outLen);
      if (outLen === 0) {
        boxStart[d] = 0;
        boxLen[d] = 0;
      } else if (step === 1) {
        boxStart[d] = start;
        boxLen[d] = outLen;
      } else {
        allUnitStep = false;
        const last = start + (outLen - 1) * step;
        const lo = Math.min(start, last);
        const hi = Math.max(start, last);
        boxStart[d] = lo;
        boxLen[d] = hi - lo + 1;
      }
    } else {
      throw new TypeError(`Unsupported selection item on axis ${d}: ${String(sel)}`);
    }
  }

  await initLpcodec(options?.wasmInput);
  const nodata = mapZarritaFillValueToNodata(
    arr.dtype,
    arr.fillValue,
    options.nodataMode ?? parsedMeta.nodataMode ?? "fill_value"
  );
  const castCheck = castScalarSync(arr.dtype, arr.fillValue, nodata, subOpts);
  const Ctr = getTypedArrayConstructor(castCheck.dtype);
  const outSize = outShape.reduce((a, b) => a * b, 1);
  let outData;
  if (options.useSharedArrayBuffer) {
    if (typeof SharedArrayBuffer === "undefined") {
      throw new Error("SharedArrayBuffer is not available in this environment");
    }
    const sab = new SharedArrayBuffer(outSize * Ctr.BYTES_PER_ELEMENT);
    outData = new Ctr(sab, 0, outSize);
  } else {
    outData = new Ctr(outSize);
  }
  const outStride = getCStrides(outShape);

  if (outSize === 0 || boxLen.some((l) => l === 0)) {
    return outShape.length === 0 ? outData[0] : { data: outData, shape: outShape, stride: outStride };
  }

  // Pre-fill `outData` with `castCheck.data[0]` (the converted `arr.fillValue`) up front so missing /
  // elided unsharded chunks and empty shard slots automatically retain `arr.fillValue` without
  // wrapping `arr` (preserving `zarrita.Array` prototype getters) or allocating fill boxes.
  if (!Object.is(castCheck.data[0], 0) && !Object.is(castCheck.data[0], 0n)) {
    outData.fill(castCheck.data[0]);
  }

  const limiter = options.createQueue ? null : createRequestLimiter(concurrency);
  const throttledStore = wrapStoreWithLimiter(arr.store, limiter);
  const workerSubOpts = options.createQueue ? { ...subOpts, fetchConcurrency: 1 } : subOpts;
  const queue = options.createQueue?.() ?? makeBoundedQueue(concurrency);
  const separator = options.chunkSeparator ?? parsedMeta.separator ?? "/";
  const v3Default = options.v3DefaultChunkKey ?? parsedMeta.v3Default ?? true;
  const sh = parsedMeta.sharding;

  // Unified sharded (`sharding_indexed`) path for both contiguous (`step === 1`) and sparse strided
  // selections: schedules EVERY hit inner chunk individually onto the shared `queue` (never bypassing
  // `fetchConcurrency` / `createQueue` with `Promise.all`) while memoizing each hit outer shard's
  // index table so it is fetched at most once.
  if (sh) {
    const singleFetchThreshold = normalizeNonNegativeSafeInt(
      options.singleFetchThreshold,
      "singleFetchThreshold",
      options.initialPrefixBytes !== undefined
        ? normalizeNonNegativeSafeInt(options.initialPrefixBytes, "initialPrefixBytes", DEFAULT_SINGLE_FETCH_THRESHOLD)
        : DEFAULT_SINGLE_FETCH_THRESHOLD
    );
    const innerHitsPerAxis = axesMeta.map((ax, d) =>
      computeAxisChunkHits(ax, arrShape[d], sh.innerChunkShape[d])
    );
    const shardIdxGetters = new Map();
    const getShardIdxFor = (outerCoords) => {
      const shardKey = outerCoords.join(",");
      let fn = shardIdxGetters.get(shardKey);
      if (!fn) {
        let p = null;
        const shardPath = resolveChunkPath(arr.path ?? "/", outerCoords, separator, v3Default);
        fn = () => {
          if (!p) {
            p = fetchShardIndexTable(throttledStore, shardPath, sh, storeOptions);
          }
          return p;
        };
        shardIdxGetters.set(shardKey, fn);
      }
      return fn;
    };

    const hitIdx = new Array(ndim).fill(0);
    while (true) {
      const outerCoords = new Array(ndim);
      let slot = 0;
      const chunkGlobalStart = new Array(ndim);
      const localStart = new Array(ndim);
      const localShape = new Array(ndim);
      for (let d = 0; d < ndim; d++) {
        const h = innerHitsPerAxis[d][hitIdx[d]];
        const outerIdx = Math.floor(h.chunkIdx / sh.innerGrid[d]);
        const innerOff = h.chunkIdx - outerIdx * sh.innerGrid[d];
        outerCoords[d] = outerIdx;
        slot += innerOff * sh.innerGridStrides[d];
        chunkGlobalStart[d] = h.globalStart;
        localStart[d] = h.localStart;
        localShape[d] = h.localLen;
      }
      const getShardIdx = getShardIdxFor(outerCoords);

      queue.add(async () => {
        signal?.throwIfAborted();
        const shardIdx = await getShardIdx();
        if (!shardIdx) return;
        signal?.throwIfAborted();
        const offBig = shardIdx.dv.getBigUint64(slot * 16, sh.littleEndian);
        const lenBig = shardIdx.dv.getBigUint64(slot * 16 + 8, sh.littleEndian);
        if (offBig === SHARD_EMPTY_SENTINEL && lenBig === SHARD_EMPTY_SENTINEL) {
          return;
        }
        const getInnerRange = makeInnerRangeReader(
          throttledStore,
          shardIdx.normalizedPath,
          shardIdx.fullShard,
          Number(offBig),
          Number(lenBig),
          storeOptions,
          singleFetchThreshold
        );
        const subRes = await readSubchunkBox(getInnerRange, localStart, localShape, workerSubOpts);
        if (!subRes) return;
        if (allUnitStep) {
          const squeezedOffset = [];
          const squeezedShape = [];
          for (let d = 0; d < ndim; d++) {
            if (!axesMeta[d].isScalar) {
              squeezedOffset.push(chunkGlobalStart[d] - boxStart[d]);
              squeezedShape.push(localShape[d]);
            }
          }
          copyPatchIntoNdBox(outData, outStride, squeezedOffset, squeezedShape, subRes.data);
        } else {
          copyStridedSubBoxIntoOut(
            outData,
            outStride,
            axesMeta,
            chunkGlobalStart,
            localShape,
            subRes.data
          );
        }
      });

      let d = ndim - 1;
      while (d >= 0) {
        hitIdx[d]++;
        if (hitIdx[d] < innerHitsPerAxis[d].length) break;
        hitIdx[d] = 0;
        d--;
      }
      if (d < 0) break;
    }

    await queue.onIdle();
    return outShape.length === 0 ? outData[0] : { data: outData, shape: outShape, stride: outStride };
  }

  const unitChunkShape = parsedMeta.outerChunkShape ?? arr.chunks;
  const axisHits = axesMeta.map((ax, d) =>
    computeAxisChunkHits(ax, arrShape[d], unitChunkShape[d])
  );
  const hitIdx = new Array(ndim).fill(0);
  while (true) {
    const chunkCoords = new Array(ndim);
    const localStart = new Array(ndim);
    const localShape = new Array(ndim);
    const chunkGlobalStart = new Array(ndim);
    for (let d = 0; d < ndim; d++) {
      const h = axisHits[d][hitIdx[d]];
      chunkCoords[d] = h.chunkIdx;
      chunkGlobalStart[d] = h.globalStart;
      localStart[d] = h.localStart;
      localShape[d] = h.localLen;
    }

    queue.add(async () => {
      signal?.throwIfAborted();
      const chunkPath = resolveChunkPath(arr.path ?? "/", chunkCoords, separator, v3Default);
      const sub = await readSubchunkBoxFromStore(
        throttledStore,
        chunkPath,
        localStart,
        localShape,
        workerSubOpts
      );
      if (!sub) return;
      if (allUnitStep) {
        const squeezedOffset = [];
        const squeezedShape = [];
        for (let d = 0; d < ndim; d++) {
          if (!axesMeta[d].isScalar) {
            squeezedOffset.push(chunkGlobalStart[d] - boxStart[d]);
            squeezedShape.push(localShape[d]);
          }
        }
        copyPatchIntoNdBox(outData, outStride, squeezedOffset, squeezedShape, sub.data);
      } else {
        copyStridedSubBoxIntoOut(
          outData,
          outStride,
          axesMeta,
          chunkGlobalStart,
          localShape,
          sub.data
        );
      }
    });

    let d = ndim - 1;
    while (d >= 0) {
      hitIdx[d]++;
      if (hitIdx[d] < axisHits[d].length) break;
      hitIdx[d] = 0;
      d--;
    }
    if (d < 0) break;
  }

  await queue.onIdle();
  return outShape.length === 0 ? outData[0] : { data: outData, shape: outShape, stride: outStride };
}

