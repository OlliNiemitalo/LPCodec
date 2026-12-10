import type { DecodedChunk } from "./index.js";

export interface ZarritaLikeChunkMeta {
  dataType: string;
  shape: number[];
  fillValue?: unknown;
}

export interface ZarritaLikeChunk {
  data: ArrayBufferView & { readonly length: number; [index: number]: number | bigint };
  shape: number[];
  stride: number[];
}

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

export declare function registerLpcodec<
  R extends Map<string, () => unknown>
>(
  registry: R,
  options?: { wasmInput?: Response | BufferSource | WebAssembly.Module | URL | string }
): R;

export interface RangeReadableStore {
  get(key: `/${string}`, opts?: { signal?: AbortSignal }): Promise<Uint8Array | undefined> | Uint8Array | undefined;
  getRange?(
    key: `/${string}`,
    range: { offset: number; length: number } | { suffixLength: number },
    opts?: { signal?: AbortSignal }
  ): Promise<Uint8Array | undefined> | Uint8Array | undefined;
}

export declare function readSubchunkBoxFromStore(
  store: RangeReadableStore,
  chunkPath: string,
  boxStart: readonly number[],
  boxShape: readonly number[],
  options?: {
    maxElements?: number;
    initialPrefixBytes?: number;
    maxPrefixBytes?: number;
    storeOptions?: { signal?: AbortSignal };
  }
): Promise<DecodedChunk | undefined>;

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
  options?: {
    maxElements?: number;
    initialPrefixBytes?: number;
    maxPrefixBytes?: number;
    chunkSeparator?: "/" | ".";
    v3DefaultChunkKey?: boolean;
    storeOptions?: { signal?: AbortSignal };
  }
): Promise<DecodedChunk>;
