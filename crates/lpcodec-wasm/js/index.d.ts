/** Supported scalar element types in `LPCodec1`. */
export type LpcodecDtype =
  | "int8"
  | "uint8"
  | "int16"
  | "uint16"
  | "int32"
  | "uint32"
  | "int64"
  | "uint64"
  | "float16"
  | "bfloat16"
  | "float32"
  | "float64";

/** JavaScript TypedArray views returned for decoded scalar elements (`float16`/`bfloat16` return raw `Uint16Array` bit patterns). */
export type LpcodecTypedArray =
  | Int8Array
  | Uint8Array
  | Int16Array
  | Uint16Array
  | Int32Array
  | Uint32Array
  | BigInt64Array
  | BigUint64Array
  | Float32Array
  | Float64Array;

/** Parsed `LPCodec1` chunk header and sub-chunk directory metadata. */
export interface ChunkMetadata {
  dtype: LpcodecDtype;
  byteWidth: number;
  shape: number[];
  scShape: number[];
  gridDims: number[];
  numElems: number;
  numSubchunks: number;
  dataOffset: number;
  nodataKind: "none" | "bits" | "float_nan";
  nodataBits: bigint | null;
}

/** Rounding modes supported by reader-side `outDtype` conversion. */
export type LpcodecRoundingMode = "nearest_even" | "truncate" | "stochastic";

/** Structured or string rounding policy (mirrors `DitherSpec` & `ToleranceSpec`). */
export type RoundingSpec =
  | LpcodecRoundingMode
  | { mode: "nearest_even" | "truncate" }
  | { mode: "stochastic"; seed?: bigint | number | Uint32Array | readonly number[] | null };

/** Custom WebAssembly module source accepted by `initLpcodec`, `configureLpcodec`, `registerLpcodec`, and async reader/writer options. */
export type WasmInitInput = Response | BufferSource | WebAssembly.Module | URL | string;

/** Reader-side `outDtype` conversion and rounding options. */
export interface DecodeOptions {
  maxElements?: number;
  outDtype?: LpcodecDtype | "i8" | "u8" | "i16" | "u16" | "i32" | "u32" | "i64" | "u64" | "f16" | "bf16" | "f32" | "f64" | null;
  rounding?: RoundingSpec;
  saturateOverflow?: boolean;
  nodataToNan?: boolean;
  /** Optional custom `lpcodec_wasm.wasm` URL / `Response` / `BufferSource` / `WebAssembly.Module`. */
  wasmInput?: WasmInitInput;
}

/** One decoded ND sub-chunk passed to `decodeSubchunks` / `iterSubchunkBox` callbacks. */
export interface DecodedSubchunkTile {
  slot?: number;
  tileId: number;
  tileCoords: number[];
  chunkOffset: number[];
  boxOffset: number[];
  shape: number[];
  stride: number[];
  dtype: LpcodecDtype;
  /** View into WASM linear memory (valid during `onSubchunk` unless `copySubchunkData: true`). */
  bytes: Uint8Array;
  /** TypedArray view into WASM linear memory (valid during `onSubchunk` unless `copySubchunkData: true`). */
  data: LpcodecTypedArray;
  ditherKey: bigint | null;
}

/** Decoded ND chunk or partial box slice returned by `decode` and `readSubchunkBox`. */
export interface DecodedChunk {
  dtype: LpcodecDtype;
  shape: number[];
  stride: number[];
  bytes: Uint8Array;
  data: LpcodecTypedArray;
  meta?: ChunkMetadata;
  tilesFetched?: number;
  totalBytes?: number | null;
}

/** Pointwise error tolerance policy (`lossless`, `absolute`, `per_axis_absolute`, `relative_*`, CF/scale-offset, or `noise_sigma`). */
export type ToleranceSpec =
  | { mode: "lossless" }
  | { mode: "lossless_unsigned_zero" }
  | { mode: "absolute"; max_error?: number; maxError?: number }
  | { mode: "per_axis_absolute"; axis: number; max_errors?: readonly number[] | Float64Array; maxErrors?: readonly number[] | Float64Array }
  | { mode: "heteroscedastic_noise_sigma"; step_over_sigma?: number; stepOverSigma?: number; factor?: number; ancillary_variable?: string; nan_sigma_policy?: "error" | "lossless" }
  | { mode: "heteroscedastic_max_error"; ancillary_variable?: string; nan_sigma_policy?: "error" | "lossless" }
  | { mode: "relative_keepbits"; keepbits: number }
  | { mode: "relative_max_error"; max_rel_error?: number; maxRelError?: number }
  | { mode: "relative_db"; max_error_db?: number; maxErrorDb?: number }
  | { mode: "cf_physical_error"; phys_max_error?: number; physMaxError?: number; scale_factor?: number; scaleFactor?: number }
  | { mode: "scale_offset_error"; phys_max_error?: number; physMaxError?: number; scale: number }
  | { mode: "noise_sigma"; noise_sigma?: number; noiseSigma?: number; step_over_sigma?: number; stepOverSigma?: number; factor?: number };

/** Broadcastable heteroscedastic error or sigma map (`data` + optional explicit ND `shape`). */
export type BroadcastMapSpec =
  | Float64Array
  | ArrayLike<number>
  | { data: Float64Array | ArrayLike<number>; shape?: readonly number[] };

/** Pseudorandom `Threefry-4x32-12` subtractive dithering policy (`"none"`, `"auto"`, or deterministic `"seeded"`). */
export type DitherSpec =
  | "none"
  | "auto"
  | "auto_with_relative"
  | boolean
  | bigint
  | number
  | { mode: "none" | "auto" | "auto_with_relative" }
  | { mode: "seeded" | "seeded_with_relative"; key: Uint32Array | number[] | bigint };

/** Options controlling `LPCodec1` chunk compression (`effort`, `tolerance`, `nodata`, sub-chunking, and `dither`). */
export interface EncodeOptions {
  effort?: "fast" | "default" | "best";
  tolerance?: ToleranceSpec;
  maxErrorMap?: BroadcastMapSpec;
  maxErrorMapShape?: readonly number[];
  noiseSigmaMap?: BroadcastMapSpec;
  noiseSigmaMapShape?: readonly number[];
  stepOverSigma?: number;
  nanSigmaPolicy?: "error" | "lossless";
  nodata?: number | bigint | "nan" | { kind: "none" | "float_nan" } | { kind: "bits"; bits: bigint | number } | null;
  subchunkTargetElems?: number;
  subchunkShape?: number[] | null;
  maxSubchunkShape?: readonly (number | null | undefined)[] | null;
  dimOrder?: number[] | null;
  dither?: DitherSpec;
  preserveSignedZero?: boolean;
  preserveZeroInLossy?: boolean;
  exactSpecialBits?: bigint | number | null;
  wasmInput?: WasmInitInput;
}

/** Canonical Zarr v3 codec identifier (`"lpcodec"`). */
export declare const LPCODEC_V3_NAME: "lpcodec";
/** Canonical Zarr v3 extension URI (`"https://github.com/OlliNiemitalo/LPCodec#lpcodec-v1"`). */
export declare const LPCODEC_V3_URI: "https://github.com/OlliNiemitalo/LPCodec#lpcodec-v1";
/** 8-byte wire magic prefix (`"LPCodec1"`). */
export declare const MAGIC: "LPCodec1";
/** Default anti-zip-bomb element cap (`268_435_456` elements). */
export declare const DEFAULT_MAX_ELEMENTS: number;

/** Thrown by `inspectChunkPrefix*` when a byte prefix is shorter than the chunk header + sub-chunk directory. */
export declare class TruncatedInputError extends Error {}

/** Set a default `wasmInput` used by subsequent `initLpcodec()` / partial-read calls when no per-call `wasmInput` is passed. */
export declare function configureLpcodec(options?: { wasmInput?: WasmInitInput }): void;

/** Initialize and cache the WebAssembly module (called automatically by async functions). */
export declare function initLpcodec(
  wasmInput?: WasmInitInput
): Promise<void>;

/** Compute row-major (C-contiguous) element strides for `shape`. */
export declare function getCStrides(shape: readonly number[]): number[];
/** Convert little-endian bytes into the native JavaScript TypedArray corresponding to `dtype`. */
export declare function leBytesToTypedArray(leBytes: Uint8Array, dtype: LpcodecDtype): LpcodecTypedArray;

/** Asynchronously decode a full `LPCodec1` chunk (initializes WASM automatically if needed). */
export declare function decode(
  encoded: ArrayBufferView | ArrayBuffer,
  options?: DecodeOptions
): Promise<DecodedChunk>;

/** Synchronously decode a full `LPCodec1` chunk (requires prior `await initLpcodec()`). */
export declare function decodeSync(
  encoded: ArrayBufferView | ArrayBuffer,
  options?: DecodeOptions
): DecodedChunk;

/** Stream every sub-chunk of `encoded` through sync or async `onSubchunk(sc)` using a single reused WASM tile buffer. */
export declare function decodeSubchunks(
  encoded: ArrayBufferView | ArrayBuffer,
  onSubchunk: (sc: DecodedSubchunkTile) => boolean | void | Promise<boolean | void>,
  options?: DecodeOptions & { copySubchunkData?: boolean }
): Promise<ChunkMetadata & { tilesVisited: number }>;

/** Synchronously stream every sub-chunk of `encoded` through `onSubchunk(sc)` using a single reused WASM tile buffer. */
export declare function decodeSubchunksSync(
  encoded: ArrayBufferView | ArrayBuffer,
  onSubchunk: (sc: DecodedSubchunkTile) => boolean | void,
  options?: DecodeOptions & { copySubchunkData?: boolean }
): ChunkMetadata & { tilesVisited?: number };

/** Inspect chunk metadata and sub-chunk directory from a complete `LPCodec1` chunk without decoding payload bytes. */
export declare function inspectChunk(
  encoded: ArrayBufferView | ArrayBuffer,
  options?: { maxElements?: number; wasmInput?: WasmInitInput }
): Promise<ChunkMetadata>;

/** Synchronously inspect chunk metadata from a complete `LPCodec1` chunk. */
export declare function inspectChunkSync(
  encoded: ArrayBufferView | ArrayBuffer,
  options?: { maxElements?: number }
): ChunkMetadata;

/** Inspect chunk header and sub-chunk directory from an HTTP Range prefix (throws `TruncatedInputError` if prefix is too short). */
export declare function inspectChunkPrefix(
  prefix: ArrayBufferView | ArrayBuffer,
  options?: { maxElements?: number; wasmInput?: WasmInitInput }
): Promise<ChunkMetadata>;

/** Synchronously inspect chunk header and sub-chunk directory from a byte prefix. */
export declare function inspectChunkPrefixSync(
  prefix: ArrayBufferView | ArrayBuffer,
  options?: { maxElements?: number }
): ChunkMetadata;

/** Read and decode only the sub-chunks intersecting `[boxStart .. boxStart + boxShape)` via byte-range callback `getRange`. */
export declare function readSubchunkBox(
  getRange: (offset: number, length?: number) => Promise<Uint8Array | undefined> | Uint8Array | undefined,
  boxStart: readonly number[],
  boxShape: readonly number[],
  options?: DecodeOptions & {
    initialPrefixBytes?: number;
    maxPrefixBytes?: number;
    fetchConcurrency?: number;
  }
): Promise<DecodedChunk | undefined>;

/** Stream only the sub-chunks intersecting `[boxStart .. boxStart + boxShape)` via `getRange` into `onSubchunk(sc)`. */
export declare function iterSubchunkBoxByRange(
  getRange: (offset: number, length?: number) => Promise<Uint8Array | undefined> | Uint8Array | undefined,
  boxStart: readonly number[],
  boxShape: readonly number[],
  onSubchunk: (sc: DecodedSubchunkTile) => boolean | void | Promise<boolean | void>,
  options?: DecodeOptions & {
    initialPrefixBytes?: number;
    maxPrefixBytes?: number;
    copySubchunkData?: boolean;
    fetchConcurrency?: number;
  }
): Promise<{ dtype: LpcodecDtype; tilesFetched: number; tilesVisited: number } | undefined>;

/** Asynchronously encode a C-contiguous TypedArray or little-endian buffer into an `LPCodec1` chunk. */
export declare function encode(
  data: ArrayBufferView | ArrayBuffer,
  dtype: LpcodecDtype,
  shape: readonly number[],
  options?: EncodeOptions
): Promise<Uint8Array>;

/** Synchronously encode a C-contiguous TypedArray or little-endian buffer into an `LPCodec1` chunk. */
export declare function encodeSync(
  data: ArrayBufferView | ArrayBuffer,
  dtype: LpcodecDtype,
  shape: readonly number[],
  options?: EncodeOptions
): Uint8Array;

/** Deterministically derive a 128-bit `Uint32Array(4)` chunk dither key from a dataset seed and ND chunk coordinates. */
export declare function deriveChunkKey(
  datasetSeed: bigint | number | Uint32Array | readonly number[],
  chunkCoords: readonly (number | bigint)[],
  options?: { wasmInput?: WasmInitInput }
): Promise<Uint32Array>;
