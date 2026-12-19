# lpcodec-wasm

Zero-dependency WebAssembly (`wasm32-unknown-unknown`) package and [`zarrita`](https://github.com/manzt/zarrita.js) Zarr v3 plugin for **`LPCodec1`** — enabling browser-based scientific Zarr v3 viewers, Web Workers, and Node/Deno/Bun apps to decode (including HTTP range-request sub-chunk partial reads) and encode `LPCodec1` chunks.

> **Warning — Evaluation Only (Upcoming Format Deprecation):** The `LPCodec1` format (`b"LPCodec1"`) will be **deprecated in a future implementation version** due to projected significant lossy-mode improvements in a near-term **`LPCodec2`** format. `LPCodec1` can be used in **evaluation and benchmarking**, but **should not be used in production**.

## Quick Start with `zarrita` (Browser / Vite / Next.js / Node)

```sh
npm install lpcodec-wasm zarrita
```

```ts
import * as zarr from "zarrita";
import { registerLpcodec, get, getSubchunkBox, slice } from "lpcodec-wasm/zarrita";

// 1. Register "lpcodec" in zarrita's Zarr v3 codec registry (WASM loads lazily on first read)
registerLpcodec(zarr.registry);

const store = new zarr.FetchStore("https://example.org/tropomi_ch4.zarr");
const arr = await zarr.open(store, { kind: "array" });

// 2. Drop-in array-level `get(arr, selection, options)` — automatically splits selections across
//    chunks / `sharding_indexed` outer shards, uses sub-chunk HTTP Range reads (plus a 64 KiB
//    single-RTT fast path on small sharded inner chunks), squeezes integer-indexed axes, and
//    delegates non-"lpcodec" coordinate arrays transparently to `zarrita.get`:
const dayPatch = await get(arr, [120, slice(64, 128), slice(128, 256)]);

// 3. Lower-level single-chunk / single-shard sub-chunk box read (e.g. on `[16, 600, 900]` outer shards,
//    global day 120 = 7 * 16 + 8 lies in shard `[7, 0, 0]` at local offset `[8, 64, 128]`):
const box = await getSubchunkBox(arr, [7, 0, 0], [8, 64, 128], [1, 64, 128], {
  outDtype: "float16",
  saturateOverflow: true,
});
console.log(box.shape, box.tilesFetched, box.totalBytes, box.data);

// 4. Bounded-memory tile streaming (reuses a single WASM tile buffer across callbacks, e.g. for WebGPU/WebGL2):
import { iterSubchunkBox } from "lpcodec-wasm/zarrita";
await iterSubchunkBox(arr, [0, 0, 0], [0, 0, 0], [4, 128, 128], (sc) => {
  // sc.data is a TypedArray view of shape sc.shape at sc.boxOffset
}, { outDtype: "float32", nodataToNan: true });
```

Custom CSP / explicit WASM asset URLs are exported cleanly via `"lpcodec-wasm/lpcodec_wasm.wasm"` (e.g. `import wasmUrl from "lpcodec-wasm/lpcodec_wasm.wasm?url"; registerLpcodec(zarr.registry, { wasmInput: wasmUrl });`, or pass `{ wasmInput: wasmUrl }` directly to `get`, `getSubchunkBox`, or `readSubchunkBox`), with zero Node.js built-ins imported in browser or Web Worker bundles. Use `inspectZarrCodec(arr)` to read back the full `"lpcodec"` compression options stored in `zarr.json` (unsharded or `sharding_indexed`).

## Direct Buffer API

```ts
import { decode, encode } from "lpcodec-wasm";

const samples = new Float32Array(64 * 64);
samples.fill(Number.NaN, 0, 64);

const encoded = await encode(samples, "float32", [64, 64], {
  nodata: "nan",
  tolerance: { mode: "noise_sigma", noise_sigma: 0.8, step_over_sigma: 1.0 },
  subchunkShape: [16, 16],
});

const decoded = await decode(encoded);
// decoded.data -> Float32Array(4096), decoded.shape -> [64, 64]

// Pointwise relative error (e.g. 10 mantissa keepbits = float16 precision without 5-bit exponent overflow,
// or `{ mode: "relative_max_error", max_rel_error: 1e-3 }` / `{ mode: "relative_db", max_error_db: 0.05 }`):
const relEncoded = await encode(samples, "float32", [64, 64], {
  nodata: "nan",
  tolerance: { mode: "relative_keepbits", keepbits: 10 },
  dither: "auto_with_relative",
});
```

## Choosing `outDtype`, Rounding & Tile Streaming in Browsers

- **`outDtype` (`decode`, `readSubchunkBox`, `getSubchunkBox`):** Converts chunks inside WASM sub-chunk scratch without allocating full-chunk `float64`/`float32` buffers (`bfloat16` returns a `Uint16Array` of raw `BF16` bit patterns; `float16` returns `Float16Array` where supported or `Uint16Array`).
  - `rounding: "nearest_even"` *(default)* minimizes MSE; `rounding: { mode: "stochastic", seed }` (or `"stochastic"`) avoids rounding bias before spatial averaging; `saturateOverflow: true` clamps finite overflow to `±MAX_FINITE` (preserving stored `±Inf` sentinels); and `nodataToNan: true` maps integer sentinels directly to `NaN`.
- **`decodeSubchunks` / `iterSubchunkBox`:** Reuses a **single WASM tile buffer** across callbacks — use for WebGPU `writeBuffer`, WebGL2 `texSubImage2D`, or custom client-side reductions/search without hitting browser TypedArray/WASM heap limits.

## Building from Source

```sh
cargo build --release --locked --target wasm32-unknown-unknown -p lpcodec-wasm
cp target/wasm32-unknown-unknown/release/lpcodec_wasm.wasm crates/lpcodec-wasm/pkg/lpcodec_wasm.wasm
```

Prebuilt packages are published to npm (`npm install lpcodec-wasm`) and `lpcodec-wasm-<version>.tgz` tarballs are also attached to [GitHub Releases](https://github.com/OlliNiemitalo/LPCodec/releases).

## License

Licensed under [CC0 1.0 Universal](https://github.com/OlliNiemitalo/LPCodec/blob/main/LICENSE).
