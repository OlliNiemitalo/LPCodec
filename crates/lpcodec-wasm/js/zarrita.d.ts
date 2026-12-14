import type {
  DecodeOptions,
  DecodedChunk,
  DecodedSubchunkTile,
  LpcodecDtype,
  WasmInitInput,
} from "./index.js";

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

/** Construct a complete Zarr v3 `"lpcodec"` codec metadata entry `{ name, configuration }` for `zarrita.create(...)`. */
export declare function lpcodecCodecConfig(
  configuration?: Record<string, unknown>
): { name: "lpcodec"; configuration: Record<string, unknown> };

/** Parsed `"lpcodec"` compression metadata read from a Zarr v3 array's `zarr.json` (unsharded or `sharding_indexed`). */
export interface LpcodecZarrCodecInfo {
  configuration: Record<string, unknown>;
  isSharded: boolean;
  outerChunkShape: number[] | null;
  innerChunkShape: number[] | null;
  indexLocation: "start" | "end" | null;
}

/** Read back the normalized `"lpcodec"` compression options stored in `arr`'s `zarr.json` (unwrapping `sharding_indexed` automatically). */
export declare function inspectZarrCodec(
  arr: { readonly store: RangeReadableStore; readonly path: string; readonly chunks?: readonly number[] },
  options?: { storeOptions?: { signal?: AbortSignal } }
): Promise<LpcodecZarrCodecInfo | null>;

/** Register `"lpcodec"` and its canonical extension URI in `zarrita`'s `registry` map. */
export declare function registerLpcodec<
  R extends Map<string, () => unknown>
>(
  registry: R,
  options?: { wasmInput?: WasmInitInput }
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
    fetchConcurrency?: number;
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
    /** Fetch sharded inner chunks `<= singleFetchThreshold` bytes in a single HTTP Range read (default: `65536`). */
    singleFetchThreshold?: number;
    fetchConcurrency?: number;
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
    singleFetchThreshold?: number;
    chunkSeparator?: "/" | ".";
    v3DefaultChunkKey?: boolean;
    copySubchunkData?: boolean;
    fetchConcurrency?: number;
    storeOptions?: { signal?: AbortSignal };
  }
): Promise<{ dtype: LpcodecDtype; tilesFetched: number; tilesVisited: number } | undefined>;

/** Python-style slice descriptor compatible with `zarrita.Slice`. */
export interface ZarritaSlice {
  start: number | null;
  stop: number | null;
  step: number | null;
}

/** Construct a `{ start, stop, step }` slice descriptor compatible with `zarrita.slice()`. */
export declare function slice(
  start: number | bigint | null,
  stop?: number | bigint | null,
  step?: number | bigint | null
): ZarritaSlice;

/** Options accepted by array-level `get(arr, selection, options)` (superset of `zarrita` `GetOptions` + `DecodeOptions`). */
export interface LpcodecZarritaGetOptions extends DecodeOptions {
  signal?: AbortSignal;
  opts?: { signal?: AbortSignal };
  useSharedArrayBuffer?: boolean;
  createQueue?: () => { add(fn: () => Promise<void>): void; onIdle(): Promise<unknown> };
  fetchConcurrency?: number;
  initialPrefixBytes?: number;
  maxPrefixBytes?: number;
  /** Fetch sharded inner chunks `<= singleFetchThreshold` bytes in a single HTTP Range read (default: `65536`). */
  singleFetchThreshold?: number;
  chunkSeparator?: "/" | ".";
  v3DefaultChunkKey?: boolean;
  nodataMode?: "fill_value" | "nan_only" | "nan" | "none";
  storeOptions?: { signal?: AbortSignal };
  /** Optional explicit fallback `get(arr, selection, options)` for non-`"lpcodec"` arrays. */
  fallbackGet?: (arr: unknown, selection: unknown, options?: unknown) => Promise<unknown>;
}

type HasGuaranteedSliceSlot<Sel extends readonly unknown[]> = number extends Sel["length"]
  ? false
  : true extends {
      [K in keyof Sel]: K extends `${number}`
        ? [Extract<Sel[K], number>] extends [never]
          ? true
          : false
        : false;
    }[keyof Sel]
    ? true
    : false;

/**
 * Return type of `get(arr, selection, options)`, accounting for omitted / implicitly retained
 * trailing axes when `Sel` has fewer entries than `Shape`, dynamic `Shape` (`number[]`), and
 * dynamic index arrays (`indices: number[]`).
 */
export type LpcodecGetResult<
  Shape extends readonly number[],
  Sel
> = [Sel] extends [null | undefined]
  ? Shape extends readonly []
    ? number | bigint
    : ZarritaLikeChunk
  : Sel extends readonly (null | ZarritaSlice | number)[]
    ? HasGuaranteedSliceSlot<Sel> extends true
      ? ZarritaLikeChunk
      : number extends Shape["length"]
        ? [Sel[number]] extends [never]
          ? ZarritaLikeChunk | number | bigint
          : ZarritaLikeChunk | number | bigint
        : number extends Sel["length"]
          ? Shape extends readonly []
            ? number | bigint
            : ZarritaLikeChunk | number | bigint
          : [Extract<Sel[number], null | ZarritaSlice>] extends [never]
            ? Sel["length"] extends Shape["length"]
              ? Shape["length"] extends Sel["length"]
                ? number | bigint
                : ZarritaLikeChunk
              : ZarritaLikeChunk
            : Sel["length"] extends Shape["length"]
              ? Shape["length"] extends Sel["length"]
                ? ZarritaLikeChunk | number | bigint
                : ZarritaLikeChunk
              : ZarritaLikeChunk
    : ZarritaLikeChunk | number | bigint;

/**
 * Drop-in replacement for `zarrita.get(arr, selection, options)` that performs `LPCodec1`
 * sub-chunk HTTP `Range` partial reads across intersecting chunks / `sharding_indexed` shards
 * when `arr` uses `"lpcodec"`, and delegates to `zarrita.get` otherwise.
 */
export declare function get<
  Arr extends {
    readonly store: RangeReadableStore;
    readonly path: string;
    readonly shape: readonly number[];
    readonly chunks: readonly number[];
    readonly dtype: string;
    readonly fillValue: unknown;
  },
  const Sel extends readonly (null | ZarritaSlice | number)[] | null = null
>(
  arr: Arr,
  selection?: Sel,
  options?: LpcodecZarritaGetOptions
): Promise<LpcodecGetResult<Arr["shape"], Sel>>;

