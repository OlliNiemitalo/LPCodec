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

export interface DecodedChunk {
  dtype: LpcodecDtype;
  shape: number[];
  stride: number[];
  bytes: Uint8Array;
  data: LpcodecTypedArray;
  meta?: ChunkMetadata;
  tilesFetched?: number;
}

export type ToleranceSpec =
  | { mode: "lossless" }
  | { mode: "lossless_unsigned_zero" }
  | { mode: "absolute"; max_error?: number; maxError?: number }
  | { mode: "relative_keepbits"; keepbits: number }
  | { mode: "relative_max_error"; max_rel_error?: number; maxRelError?: number }
  | { mode: "relative_db"; max_error_db?: number; maxErrorDb?: number }
  | { mode: "cf_physical_error"; phys_max_error?: number; physMaxError?: number; scale_factor?: number; scaleFactor?: number }
  | { mode: "scale_offset_error"; phys_max_error?: number; physMaxError?: number; scale: number }
  | { mode: "noise_sigma"; noise_sigma?: number; noiseSigma?: number; step_over_sigma?: number; stepOverSigma?: number; factor?: number };

export type DitherSpec =
  | "none"
  | "auto"
  | "auto_with_relative"
  | boolean
  | bigint
  | number
  | { mode: "none" | "auto" | "auto_with_relative" }
  | { mode: "seeded" | "seeded_with_relative"; key: Uint32Array | number[] | bigint };

export interface EncodeOptions {
  effort?: "fast" | "default" | "best";
  tolerance?: ToleranceSpec;
  maxErrorMap?: Float64Array | ArrayLike<number>;
  noiseSigmaMap?: Float64Array | ArrayLike<number>;
  stepOverSigma?: number;
  nodata?: number | bigint | "nan" | { kind: "none" | "float_nan" } | { kind: "bits"; bits: bigint | number } | null;
  subchunkTargetElems?: number;
  subchunkShape?: number[] | null;
  dimOrder?: number[] | null;
  dither?: DitherSpec;
  preserveSignedZero?: boolean;
  preserveZeroInLossy?: boolean;
  exactSpecialBits?: bigint | number | null;
}

export declare const LPCODEC_V3_NAME: "lpcodec";
export declare const LPCODEC_V3_URI: "https://github.com/OlliNiemitalo/LPCodec#lpcodec-v1";
export declare const MAGIC: "LPCodec1";
export declare const DEFAULT_MAX_ELEMENTS: number;

export declare class TruncatedInputError extends Error {}

export declare function initLpcodec(
  wasmInput?: Response | BufferSource | WebAssembly.Module | URL | string
): Promise<void>;

export declare function getCStrides(shape: readonly number[]): number[];
export declare function leBytesToTypedArray(leBytes: Uint8Array, dtype: LpcodecDtype): LpcodecTypedArray;

export declare function decode(
  encoded: ArrayBufferView | ArrayBuffer,
  options?: { maxElements?: number }
): Promise<DecodedChunk>;

export declare function decodeSync(
  encoded: ArrayBufferView | ArrayBuffer,
  options?: { maxElements?: number }
): DecodedChunk;

export declare function inspectChunk(
  encoded: ArrayBufferView | ArrayBuffer,
  options?: { maxElements?: number }
): Promise<ChunkMetadata>;

export declare function inspectChunkSync(
  encoded: ArrayBufferView | ArrayBuffer,
  options?: { maxElements?: number }
): ChunkMetadata;

export declare function inspectChunkPrefix(
  prefix: ArrayBufferView | ArrayBuffer,
  options?: { maxElements?: number }
): Promise<ChunkMetadata>;

export declare function inspectChunkPrefixSync(
  prefix: ArrayBufferView | ArrayBuffer,
  options?: { maxElements?: number }
): ChunkMetadata;

export declare function readSubchunkBox(
  getRange: (offset: number, length?: number) => Promise<Uint8Array | undefined> | Uint8Array | undefined,
  boxStart: readonly number[],
  boxShape: readonly number[],
  options?: { maxElements?: number; initialPrefixBytes?: number; maxPrefixBytes?: number }
): Promise<DecodedChunk | undefined>;

export declare function encode(
  data: ArrayBufferView | ArrayBuffer,
  dtype: LpcodecDtype,
  shape: readonly number[],
  options?: EncodeOptions
): Promise<Uint8Array>;

export declare function encodeSync(
  data: ArrayBufferView | ArrayBuffer,
  dtype: LpcodecDtype,
  shape: readonly number[],
  options?: EncodeOptions
): Uint8Array;

export declare function deriveChunkKey(
  datasetSeed: bigint | number | Uint32Array | readonly number[],
  chunkCoords: readonly (number | bigint)[]
): Promise<Uint32Array>;
