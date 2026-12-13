import type { DecodeOptions, DecodedChunk, DecodedSubchunkTile, LpcodecDtype } from "./index.js";

/** Array metadata passed by `zarrita.js` to `array_to_bytes` codecs (`complex64`/`complex128` supported via trailing `(..., 2)` reshape). */
export interface ZarritaLikeChunkMeta {
  dataType: string;
  shape: number[];
  fillValue?: unknown;
}

/** Decoded or uncompressed ND chunk object compatible with `zarrita.js`. */
export interface ZarritaLikeChunk {
  data: ArrayBufferView & { readonly length: number; [index: number]: number | bigint };
  shape: number[];
  stride: number[];
}

/** Zarr v3 `array_to_bytes` codec adapter for `zarrita.js` backed by the Verus-verified `LPCodec1` WASM engine. */
export declare class LpcodecZarritaCodec {
  readonly kind = "array_to_bytes";
  constructor(configuration?: Record<string, unknown>, meta?: ZarritaLikeChunkMeta);
  static fromConfig(
    configuration: Record<string, unknown> | undefined,
    meta: ZarritaLikeChunkMeta
  ): LpcodecZarritaCodec;
  decode(bytes: Uint8Array): Promise<ZarritaLikeChunk>;
  encode(chunk: ZarritaLikeChunk): Promise<Uint8Array>;
}

/** Register `"lpcodec"` and its canonical extension URI in `zarrita`'s `registry` map. */
export declare function registerLpcodec<
  R extends Map<string, () => unknown>
>(
  registry: R,
  options?: { wasmInput?: Response | BufferSource | WebAssembly.Module | URL | string }
): R;

/** `zarrita`-compatible key-value store supporting optional HTTP `Range` (`getRange`) reads. */
export interface RangeReadableStore {
  get(key: `/${string}`, opts?: { signal?: AbortSignal }): Promise<Uint8Array | undefined> | Uint8Array | undefined;
  getRange?(
    key: `/${string}`,
    range: { offset: number; length: number } | { suffixLength: number },
    opts?: { signal?: AbortSignal }
  ): Promise<Uint8Array | undefined> | Uint8Array | undefined;
}

/** Fetch and decode an ND sub-chunk bounding box from a raw chunk path in a `RangeReadableStore` using HTTP Range requests. */
export declare function readSubchunkBoxFromStore(
  store: RangeReadableStore,
  chunkPath: string,
  boxStart: readonly number[],
  boxShape: readonly number[],
  options?: DecodeOptions & {
    initialPrefixBytes?: number;
    maxPrefixBytes?: number;
    storeOptions?: { signal?: AbortSignal };
  }
): Promise<DecodedChunk | undefined>;

/** Fetch and decode an ND sub-chunk bounding box `[boxStart .. boxStart + boxShape)` from a `zarrita.Array` chunk (`chunkCoords`), filling missing chunks with `arr.fillValue`. */
export declare function getSubchunkBox(
  arr: {
    readonly store: RangeReadableStore;
    readonly path: string;
    readonly dtype: string;
    readonly fillValue: unknown;
  },
  chunkCoords: readonly number[],
  boxStart: readonly number[],
  boxShape: readonly number[],
  options?: DecodeOptions & {
    initialPrefixBytes?: number;
    maxPrefixBytes?: number;
    chunkSeparator?: "/" | ".";
    v3DefaultChunkKey?: boolean;
    nodataMode?: "fill_value" | "nan_only" | "nan" | "none";
    storeOptions?: { signal?: AbortSignal };
  }
): Promise<DecodedChunk>;

/** Stream intersecting ND sub-chunks of `[boxStart .. boxStart + boxShape)` from `chunkPath` in `store` through `onSubchunk(sc)`. */
export declare function iterSubchunkBoxFromStore(
  store: RangeReadableStore,
  chunkPath: string,
  boxStart: readonly number[],
  boxShape: readonly number[],
  onSubchunk: (sc: DecodedSubchunkTile) => boolean | void | Promise<boolean | void>,
  options?: DecodeOptions & {
    initialPrefixBytes?: number;
    maxPrefixBytes?: number;
    copySubchunkData?: boolean;
    fetchConcurrency?: number;
    storeOptions?: { signal?: AbortSignal };
  }
): Promise<{ dtype: LpcodecDtype; tilesFetched: number; tilesVisited: number } | undefined>;

/** Stream intersecting ND sub-chunks of `[boxStart .. boxStart + boxShape)` from a `zarrita.Array` chunk (`chunkCoords`) through `onSubchunk(sc)`. */
export declare function iterSubchunkBox(
  arr: {
    readonly store: RangeReadableStore;
    readonly path: string;
    readonly dtype?: string;
    readonly fillValue?: unknown;
  },
  chunkCoords: readonly number[],
  boxStart: readonly number[],
  boxShape: readonly number[],
  onSubchunk: (sc: DecodedSubchunkTile) => boolean | void | Promise<boolean | void>,
  options?: DecodeOptions & {
    initialPrefixBytes?: number;
    maxPrefixBytes?: number;
    chunkSeparator?: "/" | ".";
    v3DefaultChunkKey?: boolean;
    copySubchunkData?: boolean;
    fetchConcurrency?: number;
    storeOptions?: { signal?: AbortSignal };
  }
): Promise<{ dtype: LpcodecDtype; tilesFetched: number; tilesVisited: number } | undefined>;
