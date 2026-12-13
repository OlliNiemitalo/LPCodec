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
  if (nodataMode === "nan_only") {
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

/**
 * Fetch and decode only the intersecting ND sub-chunks of `[boxStart..+boxShape)` inside chunk
 * `chunkCoords` of a `zarrita.Array` (filling with `arr.fillValue` if the chunk is absent).
 */
export async function getSubchunkBox(
  arr,
  chunkCoords,
  boxStart,
  boxShape,
  options = {}
) {
  const chunkPath = resolveChunkPath(
    arr.path ?? "/",
    chunkCoords,
    options.chunkSeparator ?? "/",
    options.v3DefaultChunkKey ?? true
  );
  const res = await readSubchunkBoxFromStore(
    arr.store,
    chunkPath,
    boxStart,
    boxShape,
    options
  );
  if (res !== undefined) return res;

  await initLpcodec();
  const total = boxShape.reduce((a, b) => a * b, 1);
  const nodata = mapZarritaFillValueToNodata(
    arr.dtype,
    arr.fillValue,
    options.nodataMode ?? "fill_value"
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
  };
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
  const chunkPath = resolveChunkPath(
    arr.path ?? "/",
    chunkCoords,
    options.chunkSeparator ?? "/",
    options.v3DefaultChunkKey ?? true
  );
  return iterSubchunkBoxFromStore(
    arr.store,
    chunkPath,
    boxStart,
    boxShape,
    onSubchunk,
    options
  );
}
