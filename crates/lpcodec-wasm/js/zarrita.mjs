/**
 * `zarrita` Zarr v3 `array_to_bytes` codec plugin and HTTP range-request sub-chunk box reader
 * for the Verus-verified `LPCodec1` codec.
 */

import {
  LPCODEC_V3_NAME,
  LPCODEC_V3_URI,
  castScalarSync,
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
export function registerLpcodec(registry, options = {}) {
  const loader = async () => {
    await initLpcodec(options.wasmInput);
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
    cached = (async () => {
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
          throw new Error(
            "LPCodec sharded partial reader requires sharding_indexed inner codec to be exclusively 'lpcodec'"
          );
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
            throw new Error(`Unsupported sharding_indexed index codec: ${ic?.name}`);
          }
        }
        return {
          separator,
          v3Default,
          nodataMode: innerCodecs[0]?.configuration?.nodata_mode ?? "fill_value",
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
      const lpEntry = codecs.find(
        (c) => c?.name === LPCODEC_V3_NAME || c?.name === LPCODEC_V3_URI
      );
      return {
        separator,
        v3Default,
        nodataMode: lpEntry?.configuration?.nodata_mode ?? "fill_value",
        sharding: null,
      };
    })();
    ARRAY_META_CACHE.set(arr, cached);
  }
  return cached;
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

function makeInnerRangeReader(store, normalizedPath, fullShard, innerOff, innerLen, storeOptions) {
  if (fullShard) {
    const innerSlice = fullShard.subarray(innerOff, innerOff + innerLen);
    return (offset, length) =>
      length === undefined
        ? innerSlice.subarray(offset)
        : innerSlice.subarray(offset, Math.min(offset + length, innerLen));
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
export async function getSubchunkBox(
  arr,
  chunkCoords,
  boxStart,
  boxShape,
  options = {}
) {
  const parsedMeta = await inspectZarrV3ArrayMeta(arr, options.storeOptions);
  const separator = options.chunkSeparator ?? parsedMeta?.separator ?? "/";
  const v3Default = options.v3DefaultChunkKey ?? parsedMeta?.v3Default ?? true;
  const chunkPath = resolveChunkPath(arr.path ?? "/", chunkCoords, separator, v3Default);

  if (parsedMeta?.sharding) {
    await initLpcodec();
    const sh = parsedMeta.sharding;
    const outBox = buildFillBoxResult(arr, boxShape, parsedMeta.nodataMode, options);
    const total = boxShape.reduce((a, b) => a * b, 1);
    if (total === 0) return outBox;

    const shardIdx = await fetchShardIndexTable(arr.store, chunkPath, sh, options.storeOptions);
    if (!shardIdx) return outBox;

    const items = iterIntersectingInnerChunks(boxStart, boxShape, sh);
    let tilesFetched = 0;
    let totalBytes = 0;
    let totalKnown = true;
    await Promise.all(
      items.map(async ({ slot, localStart, localShape, boxOffset }) => {
        const offBig = shardIdx.dv.getBigUint64(slot * 16, sh.littleEndian);
        const lenBig = shardIdx.dv.getBigUint64(slot * 16 + 8, sh.littleEndian);
        if (offBig === SHARD_EMPTY_SENTINEL && lenBig === SHARD_EMPTY_SENTINEL) {
          return;
        }
        const getInnerRange = makeInnerRangeReader(
          arr.store,
          shardIdx.normalizedPath,
          shardIdx.fullShard,
          Number(offBig),
          Number(lenBig),
          options.storeOptions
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
      })
    );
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

  await initLpcodec();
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
  const parsedMeta = await inspectZarrV3ArrayMeta(arr, options.storeOptions);
  const separator = options.chunkSeparator ?? parsedMeta?.separator ?? "/";
  const v3Default = options.v3DefaultChunkKey ?? parsedMeta?.v3Default ?? true;
  const chunkPath = resolveChunkPath(arr.path ?? "/", chunkCoords, separator, v3Default);

  if (parsedMeta?.sharding) {
    await initLpcodec();
    const sh = parsedMeta.sharding;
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
        options.storeOptions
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
