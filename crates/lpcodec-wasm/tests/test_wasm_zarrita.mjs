import assert from "node:assert/strict";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { createRequire } from "node:module";

import {
  LPCODEC_V3_NAME,
  decode,
  decodeSubchunks,
  deriveChunkKey,
  encode,
  inspectChunk,
  iterSubchunkBoxByRange,
  readSubchunkBox,
} from "../js/index.mjs";
import {
  get,
  getSubchunkBox,
  iterSubchunkBox,
  readSubchunkBoxFromStore,
  registerLpcodec,
  slice,
} from "../js/zarrita.mjs";

// 1. Direct WASM encode / decode / heteroscedastic sigma map / box partial read
const f32 = new Float32Array(8 * 16 * 16);
const sigma = new Float64Array(8 * 16 * 16);
for (let z = 0; z < 8; z++) {
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) {
      const i = (z * 16 + y) * 16 + x;
      if (z < 2) {
        f32[i] = Number.NaN;
        sigma[i] = Number.NaN;
      } else {
        f32[i] = 1880.0 + z * 1.5 + y * 0.25 + x * 0.125;
        sigma[i] = x < 8 ? 0.8 : 8.0;
      }
    }
  }
}

const losslessBytes = await encode(f32, "float32", [8, 16, 16], {
  nodata: "nan",
  subchunkShape: [2, 8, 8],
});
const meta = await inspectChunk(losslessBytes);
assert.equal(meta.dtype, "float32");
assert.deepEqual(meta.shape, [8, 16, 16]);
assert.equal(meta.numSubchunks, 16);
assert.equal(meta.nodataKind, "float_nan");

const decLossless = await decode(losslessBytes);
assert.equal(decLossless.data.length, f32.length);
for (let i = 0; i < f32.length; i++) {
  if (Number.isNaN(f32[i])) {
    assert.ok(Number.isNaN(decLossless.data[i]));
  } else {
    assert.equal(decLossless.data[i], f32[i]);
  }
}

// Heteroscedastic sigma map encode in WASM + per-pixel error check
const key = await deriveChunkKey(0x1234_5678_9abc_def0n, [0, 1, 2]);
assert.equal(key.length, 4);
const hetBytes = await encode(f32, "float32", [8, 16, 16], {
  nodata: "nan",
  subchunkShape: [2, 8, 8],
  noiseSigmaMap: sigma,
  stepOverSigma: 1.0,
  dither: { mode: "seeded", key },
});
const decHet = await decode(hetBytes);
for (let i = 0; i < f32.length; i++) {
  if (Number.isNaN(f32[i])) {
    assert.ok(Number.isNaN(decHet.data[i]));
  } else {
    assert.ok(Math.abs(decHet.data[i] - f32[i]) <= 0.5 * sigma[i] + 1e-6);
  }
}

// Range-request partial read of [4..6, 0..8, 8..16] (touches ONLY 1 of the 16 sub-chunks!)
let rangeCalls = 0;
let bytesTransferred = 0;
const box = await readSubchunkBox(
  async (offset, length) => {
    rangeCalls++;
    const slice = length === undefined
      ? losslessBytes.subarray(offset)
      : losslessBytes.subarray(offset, offset + length);
    bytesTransferred += slice.byteLength;
    return slice;
  },
  [4, 0, 8],
  [2, 8, 8],
  { initialPrefixBytes: 64 } // tiny initial window to verify range-fetch beyond prefix!
);
assert.ok(box);
assert.equal(box.tilesFetched, 1, `expected 1 intersecting sub-chunk, got ${box.tilesFetched}`);
assert.ok(box.totalBytes > 0 && box.totalBytes < losslessBytes.byteLength);
assert.ok(rangeCalls <= 2, `expected <= 2 HTTP range calls (prefix + 1 tile), got ${rangeCalls}`);
assert.ok(bytesTransferred < losslessBytes.byteLength);

// Broadcast 1D channel maxErrorMap [16] and per_axis_absolute on [8, 16, 16]:
const chErrs = new Float64Array(16);
for (let c = 0; c < 16; c++) chErrs[c] = c < 8 ? 0.01 : 0.25;
const bcastBytes = await encode(f32, "float32", [8, 16, 16], {
  nodata: "nan",
  subchunkShape: [2, 8, 1],
  maxErrorMap: chErrs, // length 16 -> right-aligned broadcast [16] onto [8, 16, 16]!
  dither: { mode: "seeded", key },
});
const perAxisBytes = await encode(f32, "float32", [8, 16, 16], {
  nodata: "nan",
  subchunkShape: [2, 8, 1],
  tolerance: { mode: "per_axis_absolute", axis: 2, max_errors: chErrs },
  dither: { mode: "seeded", key },
});
assert.deepEqual(bcastBytes, perAxisBytes);
const decBcast = await decode(bcastBytes);
for (let i = 0; i < f32.length; i++) {
  if (!Number.isNaN(f32[i])) {
    assert.ok(Math.abs(decBcast.data[i] - f32[i]) <= chErrs[i % 16] + 1e-6);
  }
}
let k = 0;
for (let z = 4; z < 6; z++) {
  for (let y = 0; y < 8; y++) {
    for (let x = 8; x < 16; x++) {
      assert.equal(box.data[k++], f32[(z * 16 + y) * 16 + x]);
    }
  }
}

// 2. End-to-end zarrita Zarr v3 integration + Python Zarr v3 interop (if zarrita is available)
const zarritaPath = process.env.ZARRITA_MODULE_PATH;
if (zarritaPath) {
  const zarr = await import(zarritaPath);
  registerLpcodec(zarr.registry);

  // 2a. Create & write a Zarr v3 array in zarrita using "lpcodec", then reopen & slice
  const memMap = new Map();
  const rangeLog = [];
  const trackedStore = {
    get(k) {
      return memMap.get(k);
    },
    set(k, v) {
      memMap.set(k, v);
    },
    getRange(k, range) {
      const buf = memMap.get(k);
      if (!buf) return undefined;
      rangeLog.push({ k, range });
      if ("suffixLength" in range) {
        return buf.subarray(Math.max(0, buf.byteLength - range.suffixLength));
      }
      return buf.subarray(range.offset, range.offset + range.length);
    },
  };

  const arr = await zarr.create(trackedStore, {
    shape: [8, 16, 16],
    chunkShape: [8, 16, 16],
    dtype: "float32",
    fillValue: Number.NaN,
    codecs: [
      {
        name: LPCODEC_V3_NAME,
        configuration: {
          effort: "default",
          tolerance: { mode: "lossless" },
          nodata_mode: "fill_value",
          subchunk_shape: [2, 8, 8],
        },
      },
    ],
  });
  await zarr.set(arr, null, {
    data: f32,
    shape: [8, 16, 16],
    stride: [256, 16, 1],
  });

  const reopened = await zarr.open(trackedStore, { kind: "array" });
  const region = await zarr.get(reopened, [zarr.slice(2, 4), zarr.slice(0, 8), zarr.slice(0, 8)]);
  assert.deepEqual(region.shape, [2, 8, 8]);
  assert.equal(region.data[0], f32[2 * 256]);

  // Sub-chunk range read via getSubchunkBox on the zarrita Array (also exercises 48->192 prefix widening):
  rangeLog.length = 0;
  const subBox = await getSubchunkBox(reopened, [0, 0, 0], [4, 0, 8], [2, 8, 8], {
    initialPrefixBytes: 48,
  });
  assert.equal(subBox.tilesFetched, 1);
  assert.equal(rangeLog.length, 3, "expected 48B prefix + widened 192B prefix + 1 subchunk getRange");
  assert.equal(subBox.data[0], f32[(4 * 16 + 0) * 16 + 8]);

  rangeLog.length = 0;
  const subBoxDirect = await getSubchunkBox(reopened, [0, 0, 0], [4, 0, 8], [2, 8, 8], {
    initialPrefixBytes: 128,
  });
  assert.equal(subBoxDirect.tilesFetched, 1);
  assert.equal(rangeLog.length, 2, "expected 1 prefix getRange + 1 subchunk getRange");

  // 2b. Cross-language interop: read a Zarr v3 store written on disk by Python `zarr` + `lpcodec`!
  const pyBin = process.env.PYTHON_LP_BIN;
  if (pyBin) {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "lpcodec_py_zarrita_"));
    try {
      const storeDir = path.join(tmpDir, "tropomi.zarr");
      execFileSync(pyBin, [
        "-c",
        `
import numpy as np, zarr
from lpcodec import LpcodecCodec, Tolerance
arr_np = np.arange(4 * 12 * 12, dtype=np.float32).reshape(4, 12, 12) * 0.25 + 1800.0
arr_np[0, :4, :4] = np.nan
z = zarr.create_array(
    store=${JSON.stringify(storeDir)},
    shape=arr_np.shape,
    chunks=arr_np.shape,
    dtype="float32",
    fill_value=np.nan,
    serializer=LpcodecCodec(
        tolerance=Tolerance.from_noise_sigma(0.4, step_over_sigma=1.0),
        subchunk_shape=(2, 6, 6),
    ),
    compressors=None,
)
z[:] = arr_np
`,
      ]);

      const fsStore = {
        async get(k) {
          try {
            return new Uint8Array(await fs.readFile(path.join(storeDir, k)));
          } catch {
            return undefined;
          }
        },
        async getRange(k, range) {
          let fh;
          try {
            fh = await fs.open(path.join(storeDir, k), "r");
            const st = await fh.stat();
            const off = "suffixLength" in range ? Math.max(0, st.size - range.suffixLength) : range.offset;
            const len = "suffixLength" in range ? Math.min(st.size, range.suffixLength) : Math.min(range.length, Math.max(0, st.size - off));
            const buf = new Uint8Array(len);
            const { bytesRead } = await fh.read(buf, 0, len, off);
            return buf.subarray(0, bytesRead);
          } catch {
            return undefined;
          } finally {
            await fh?.close();
          }
        },
      };

      const pyArr = await zarr.open(fsStore, { kind: "array" });
      const fullView = await zarr.get(pyArr);
      assert.deepEqual(fullView.shape, [4, 12, 12]);
      assert.ok(Number.isNaN(fullView.data[0]));
      const expectedLast = (4 * 12 * 12 - 1) * 0.25 + 1800.0;
      assert.ok(Math.abs(fullView.data[4 * 12 * 12 - 1] - expectedLast) <= 0.2 + 1e-5);

      const pySub = await getSubchunkBox(pyArr, [0, 0, 0], [2, 6, 6], [2, 6, 6]);
      assert.equal(pySub.tilesFetched, 1);
      assert.ok(Math.abs(pySub.data[pySub.data.length - 1] - expectedLast) <= 0.2 + 1e-5);

      // 2b-sharded: Python `write_zarr` writes a sharded (`sharding_indexed` + CRC32C + elided inner chunks)
      // Zarr v3 store -> browser `zarrita` `getSubchunkBox` & `iterSubchunkBox` read via HTTP Range ONLY!
      const shardedDir = path.join(tmpDir, "sharded_tessera.zarr");
      execFileSync(pyBin, [
        "-c",
        `
import numpy as np, zarr
from zarr.codecs.sharding import ShardingCodec
from lpcodec import Dither, LpcodecCodec, Tolerance, write_zarr
arr_np = (np.arange(32 * 32 * 4, dtype=np.float32).reshape(32, 32, 4) * 0.01 - 5.0).astype(np.float32)
arr_np[16:, 16:, :] = np.nan  # inner chunk (1, 1, 0) is 100% NaN -> elided in shard index!
sz = zarr.create_array(
    store=${JSON.stringify(shardedDir)},
    shape=arr_np.shape,
    chunks=(32, 32, 4),
    dtype="float32",
    fill_value=np.nan,
    serializer=ShardingCodec(
        chunk_shape=(16, 16, 4),
        codecs=[
            LpcodecCodec(
                effort="fast",
                nodata_mode="nan",
                subchunk_shape=(8, 8, 2),
                tolerance=Tolerance.per_axis_absolute(2, [0.002, 0.01, 0.05, 0.2]),
                dither=Dither.dataset_seeded(42),
            )
        ],
    ),
    compressors=None,
)
write_zarr(sz, arr_np)
`,
      ]);
      let shardFullGets = 0;
      let shardRangeBytes = 0;
      const shardedFsStore = {
        async get(k) {
          if (!k.endsWith("zarr.json")) shardFullGets++;
          try {
            return new Uint8Array(await fs.readFile(path.join(shardedDir, k)));
          } catch {
            return undefined;
          }
        },
        async getRange(k, range) {
          let fh;
          try {
            fh = await fs.open(path.join(shardedDir, k), "r");
            const st = await fh.stat();
            const off = "suffixLength" in range ? Math.max(0, st.size - range.suffixLength) : range.offset;
            const len = "suffixLength" in range ? Math.min(st.size, range.suffixLength) : Math.min(range.length, Math.max(0, st.size - off));
            const buf = new Uint8Array(len);
            const { bytesRead } = await fh.read(buf, 0, len, off);
            shardRangeBytes += bytesRead;
            return buf.subarray(0, bytesRead);
          } catch {
            return undefined;
          } finally {
            await fh?.close();
          }
        },
      };
      const shArr = await zarr.open(shardedFsStore, { kind: "array" });
      const fullShardDiskSize = (await fs.stat(path.join(shardedDir, "c/0/0/0"))).size;
      shardFullGets = 0;
      shardRangeBytes = 0;
      // Cross-inner-chunk box [12..24, 12..24, 0..2] touches inner (0,0), (0,1), (1,0), and elided (1,1)!
      const shBox = await getSubchunkBox(shArr, [0, 0, 0], [12, 12, 0], [12, 12, 2], {
        initialPrefixBytes: 128,
      });
      assert.equal(shardFullGets, 0, "sharded getSubchunkBox must NOT fetch full shard");
      assert.ok(shardRangeBytes < fullShardDiskSize, `expected range bytes (${shardRangeBytes}) < full shard (${fullShardDiskSize})`);
      assert.equal(shBox.tilesFetched, 3, "expected 1 subchunk from each of 3 non-empty inner chunks");
      assert.deepEqual(shBox.shape, [12, 12, 2]);
      // Bottom-right [8..12, 8..12, :] came from elided inner chunk (1, 1) -> must be NaN!
      assert.ok(Number.isNaN(shBox.data[(10 * 12 + 10) * 2]));
      const expTopLeft = ((12 * 32 + 12) * 4 + 0) * 0.01 - 5.0;
      assert.ok(Math.abs(shBox.data[0] - expTopLeft) <= 0.002 + 1e-5);

      // Stream the same sharded box via iterSubchunkBox and verify patch reassembly!
      const shStreamed = new Float32Array(12 * 12 * 2);
      shStreamed.fill(Number.NaN);
      const shIter = await iterSubchunkBox(
        shArr,
        [0, 0, 0],
        [12, 12, 0],
        [12, 12, 2],
        (sc) => {
          const [by, bx, bc] = sc.boxOffset;
          const [sy, sx, scExt] = sc.shape;
          let p = 0;
          for (let y = 0; y < sy; y++) {
            for (let x = 0; x < sx; x++) {
              for (let c = 0; c < scExt; c++) {
                shStreamed[((by + y) * 12 + (bx + x)) * 2 + (bc + c)] = sc.data[p++];
              }
            }
          }
        },
        { initialPrefixBytes: 128 }
      );
      assert.equal(shIter.tilesFetched, 3);
      for (let i = 0; i < shStreamed.length; i++) {
        if (Number.isNaN(shBox.data[i])) assert.ok(Number.isNaN(shStreamed[i]));
        else assert.equal(shStreamed[i], shBox.data[i]);
      }

      // 2c. Reverse direction: `zarrita` writes Zarr v3 store (with `step_over_sigma`,
      //     `seeded_with_relative` dither, oversized TypedArray backing view, and hex NaN) -> Python reads!
      const jsStoreDir = path.join(tmpDir, "from_zarrita.zarr");
      await fs.mkdir(jsStoreDir, { recursive: true });
      const rwFsStore = {
        async get(k) {
          try {
            return new Uint8Array(await fs.readFile(path.join(jsStoreDir, k)));
          } catch {
            return undefined;
          }
        },
        async set(k, val) {
          const full = path.join(jsStoreDir, k);
          await fs.mkdir(path.dirname(full), { recursive: true });
          await fs.writeFile(full, val);
        },
      };
      const jsArr = await zarr.create(rwFsStore, {
        shape: [4, 8, 8],
        chunkShape: [4, 8, 8],
        dtype: "float32",
        fillValue: Number.NaN,
        codecs: [
          {
            name: LPCODEC_V3_NAME,
            configuration: {
              effort: "default",
              tolerance: { mode: "relative_keepbits", keepbits: 10 },
              dither: { mode: "seeded_with_relative", key: [11, 22, 33, 44] },
              subchunk_shape: [2, 4, 4],
            },
          },
        ],
      });
      // Oversized backing ArrayBuffer view (tests exact total*BYTES_PER_ELEMENT slicing!)
      const backing = new Float32Array(4 * 8 * 8 + 32);
      const view = backing.subarray(8, 8 + 4 * 8 * 8);
      for (let i = 0; i < view.length; i++) view[i] = i === 0 ? Number.NaN : 100.0 + i * 0.5;
      await zarr.set(jsArr, null, { data: view, shape: [4, 8, 8], stride: [64, 8, 1] });

      execFileSync(pyBin, [
        "-c",
        `
import numpy as np, zarr
arr = zarr.open_array(store=${JSON.stringify(jsStoreDir)}, mode="r")[:]
assert arr.shape == (4, 8, 8)
assert np.isnan(arr[0, 0, 0])
exp = (100.0 + np.arange(256, dtype=np.float32) * 0.5).reshape(4, 8, 8)
fin = np.isfinite(arr)
rel = np.max(np.abs(arr[fin] - exp[fin]) / np.abs(exp[fin]))
assert rel <= (1.0 / 2049.0) + 1e-6, f"rel err too high: {rel}"
`,
      ]);
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  }
}

console.log("lpcodec-wasm + zarrita Zarr v3 tests passed!");

// 3. Reader-side outDtype rounding, saturation, nodataToNan, decodeSubchunks & iterSubchunkBox
{
  const f64 = new Float64Array(8 * 12);
  for (let i = 0; i < f64.length; i++) {
    if (i === 0) f64[i] = 70000.0;
    else if (i === 1) f64[i] = -70000.0;
    else if (i === 2) f64[i] = Number.POSITIVE_INFINITY;
    else if (i === 3) f64[i] = Number.NEGATIVE_INFINITY;
    else if (i === 4) f64[i] = Number.NaN;
    else f64[i] = (i - 40) * 0.125 + 0.0009765625;
  }
  const encF64 = await encode(f64, "float64", [8, 12], {
    nodata: "nan",
    subchunkShape: [4, 6],
    tolerance: { mode: "lossless" },
  });

  // 3a. saturateOverflow clamps finite 70000 -> ±65504 (0x7bff / 0xfbff) while keeping ±Inf exact
  const satF16 = await decode(encF64, { outDtype: "float16", saturateOverflow: true });
  assert.equal(satF16.dtype, "float16");
  const satBits = new Uint16Array(satF16.bytes.buffer, satF16.bytes.byteOffset, f64.length);
  assert.equal(satBits[0], 0x7bff);
  assert.equal(satBits[1], 0xfbff);
  assert.equal(satBits[2], 0x7c00);
  assert.equal(satBits[3], 0xfc00);
  assert.equal(satBits[4] & 0x7c00, 0x7c00);
  assert.notEqual(satBits[4] & 0x03ff, 0);

  // 3b. int16 -> float32 with nodata=-9999 and nodataToNan=true
  const i16 = new Int16Array([10, -9999, 25, -30, -9999, 42]);
  const encI16 = await encode(i16, "int16", [2, 3], { nodata: -9999, subchunkShape: [2, 2] });
  const i16AsF32 = await decode(encI16, { outDtype: "float32", nodataToNan: true });
  assert.equal(i16AsF32.dtype, "float32");
  assert.equal(i16AsF32.data[0], 10.0);
  assert.ok(Number.isNaN(i16AsF32.data[1]));
  assert.equal(i16AsF32.data[2], 25.0);
  assert.ok(Number.isNaN(i16AsF32.data[4]));

  // Float -> Int is rejected cleanly
  await assert.rejects(() => decode(encF64, { outDtype: "int16" }));

  // 3c. Stochastic rounding parity between full decode, readSubchunkBox, decodeSubchunks & iterSubchunkBoxByRange
  const seed = 0xfeed_face_cafe_beef_1234n;
  const fullBf16 = await decode(hetBytes, {
    outDtype: "bfloat16",
    rounding: { mode: "stochastic", seed },
  });
  const fullU16 = new Uint16Array(fullBf16.bytes.buffer, fullBf16.bytes.byteOffset, f32.length);

  // Reassemble all 16 sub-chunks via streaming decodeSubchunks (verifying reused WASM tile buffer + ditherKey!)
  const reassembled = new Uint16Array(f32.length);
  let sawDitherKey = 0;
  let firstPtr = null;
  const scMeta = await decodeSubchunks(
    hetBytes,
    (sc) => {
      assert.equal(sc.dtype, "bfloat16");
      if (sc.ditherKey !== null) sawDitherKey++;
      if (firstPtr === null) firstPtr = sc.bytes.byteOffset;
      else assert.equal(sc.bytes.byteOffset, firstPtr, "expected single reused WASM tile buffer");
      const [oz, oy, ox] = sc.chunkOffset;
      const [sz, sy, sx] = sc.shape;
      let p = 0;
      for (let z = 0; z < sz; z++) {
        for (let y = 0; y < sy; y++) {
          for (let x = 0; x < sx; x++) {
            reassembled[((oz + z) * 16 + (oy + y)) * 16 + (ox + x)] = sc.data[p++];
          }
        }
      }
    },
    { outDtype: "bfloat16", rounding: { mode: "stochastic", seed } }
  );
  assert.equal(scMeta.tilesVisited, 16);
  assert.ok(sawDitherKey > 0);
  assert.deepEqual(reassembled, fullU16);

  // Early stop on returning false
  let earlyCount = 0;
  await decodeSubchunks(hetBytes, () => {
    earlyCount++;
    return earlyCount < 3;
  });
  assert.equal(earlyCount, 3);

  // Box partial decode + iterSubchunkBoxByRange parity in bfloat16 with stochastic rounding!
  const boxStart = [1, 3, 5];
  const boxShape = [5, 9, 8];
  const getHetRange = (off, len) =>
    len === undefined ? hetBytes.subarray(off) : hetBytes.subarray(off, off + len);
  const boxBf16 = await readSubchunkBox(getHetRange, boxStart, boxShape, {
    outDtype: "bfloat16",
    rounding: { mode: "stochastic", seed },
  });
  const streamedBox = new Uint16Array(5 * 9 * 8);
  const iterInfo = await iterSubchunkBoxByRange(
    getHetRange,
    boxStart,
    boxShape,
    (sc) => {
      const [bz, by, bx] = sc.boxOffset;
      const [sz, sy, sx] = sc.shape;
      let p = 0;
      for (let z = 0; z < sz; z++) {
        for (let y = 0; y < sy; y++) {
          for (let x = 0; x < sx; x++) {
            streamedBox[((bz + z) * 9 + (by + y)) * 8 + (bx + x)] = sc.data[p++];
          }
        }
      }
    },
    { outDtype: "bfloat16", rounding: { mode: "stochastic", seed }, fetchConcurrency: 2 }
  );
  assert.equal(iterInfo.tilesFetched, boxBf16.tilesFetched);
  assert.deepEqual(streamedBox, boxBf16.data);

  // Verify against sliced fullU16 bit-for-bit!
  let idx = 0;
  for (let z = 1; z < 6; z++) {
    for (let y = 3; y < 12; y++) {
      for (let x = 5; x < 13; x++) {
        assert.equal(boxBf16.data[idx++], fullU16[(z * 16 + y) * 16 + x]);
      }
    }
  }

  // Missing chunk via getSubchunkBox with int16 fillValue=-9999 -> float32 + nodataToNan=true
  const emptyStore = { get: () => undefined, getRange: () => undefined };
  const fakeArr = { store: emptyStore, path: "/var", dtype: "int16", fillValue: -9999 };
  const missingBox = await getSubchunkBox(fakeArr, [0, 0], [0, 0], [2, 2], {
    outDtype: "float32",
    nodataToNan: true,
  });
  assert.equal(missingBox.dtype, "float32");
  assert.equal(missingBox.data.length, 4);
  for (let i = 0; i < 4; i++) assert.ok(Number.isNaN(missingBox.data[i]));

  // Also exercise zarrita iterSubchunkBox wrapper on a populated store
  const oneStore = {
    get: () => hetBytes,
    getRange: (_k, r) =>
      "suffixLength" in r
        ? hetBytes.subarray(Math.max(0, hetBytes.byteLength - r.suffixLength))
        : hetBytes.subarray(r.offset, r.offset + r.length),
  };
  let zVisited = 0;
  await iterSubchunkBox(
    { store: oneStore, path: "/" },
    [0, 0, 0],
    [0, 0, 0],
    [2, 8, 8],
    () => {
      zVisited++;
    },
    { outDtype: "float16" }
  );
  assert.equal(zVisited, 1);

  // 4. v0.5.0 Observatory browser/bundler & zarrita improvements:
  // 4a. Zero literal "node:fs/promises" in index.mjs or _file_loader_web.mjs + package.json exports/imports check:
  const pkgDir = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
  const indexSrc = await fs.readFile(path.join(pkgDir, "js/index.mjs"), "utf8");
  const webLoaderSrc = await fs.readFile(path.join(pkgDir, "js/_file_loader_web.mjs"), "utf8");
  const pkgJson = JSON.parse(await fs.readFile(path.join(pkgDir, "package.json"), "utf8"));
  assert.ok(!indexSrc.includes("node:fs"), "index.mjs must not import node:fs directly");
  assert.ok(!webLoaderSrc.includes("node:fs"), "_file_loader_web.mjs must be 100% browser-pure");
  assert.equal(pkgJson.exports["./lpcodec_wasm.wasm"], "./pkg/lpcodec_wasm.wasm");
  assert.equal(pkgJson.imports["#file-loader"].browser, "./js/_file_loader_web.mjs");
  assert.equal(pkgJson.imports["#file-loader"].worker, "./js/_file_loader_web.mjs");
  assert.equal(pkgJson.imports["#file-loader"].node, "./js/_file_loader_node.mjs");

  // 4b. Retryable `initLpcodec()` AND custom `wasmInput` honored on direct partial reads
  //     (even when default `../pkg/lpcodec_wasm.wasm` does NOT exist in a relocated host/CSP setup!):
  execFileSync(process.execPath, [
    "--input-type=module",
    "-e",
    `
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { initLpcodec } from ${JSON.stringify(path.join(pkgDir, "js/index.mjs"))};

await assert.rejects(() => initLpcodec(new URL("file:///nonexistent_lpcodec_wasm_404.wasm")));
// Subsequent call with no arguments must NOT stay stuck on the rejected initPromise!
await initLpcodec();
`,
  ]);

  // Verify in two fresh isolated temp packages (where `pkg/lpcodec_wasm.wasm` is ABSENT!) that:
  //   (1) `registerLpcodec(registry, { wasmInput: customUrl })` -> immediate `get(arr, ...)` / `getSubchunkBox(...)`
  //       loads WASM from `customUrl` without ever needing `zarrita.get()` to trigger the registry loader first!
  //   (2) Direct `readSubchunkBox(..., { wasmInput: customUrl })` without `registerLpcodec` also loads from `customUrl`!
  {
    const isoDir = await fs.mkdtemp(path.join(os.tmpdir(), "lpcodec_custom_wasm_"));
    try {
      await fs.mkdir(path.join(isoDir, "js"), { recursive: true });
      for (const fname of ["index.mjs", "zarrita.mjs", "_file_loader_node.mjs", "_file_loader_web.mjs"]) {
        await fs.copyFile(path.join(pkgDir, "js", fname), path.join(isoDir, "js", fname));
      }
      await fs.copyFile(path.join(pkgDir, "package.json"), path.join(isoDir, "package.json"));
      // Deliberately place WASM binary OUTSIDE `pkg/lpcodec_wasm.wasm` (`pkg/` does not exist at all!):
      const customWasmPath = path.join(isoDir, "custom_cdn_asset_lpcodec.wasm");
      await fs.copyFile(path.join(pkgDir, "pkg/lpcodec_wasm.wasm"), customWasmPath);

      // Subprocess 1: `registerLpcodec(registry, { wasmInput })` followed directly by `get()` & `inspectZarrCodec()`:
      execFileSync(process.execPath, [
        "--input-type=module",
        "-e",
        `
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";
import { encode } from ${JSON.stringify(path.join(isoDir, "js/index.mjs"))};
import { get, inspectZarrCodec, lpcodecCodecConfig, registerLpcodec, slice } from ${JSON.stringify(path.join(isoDir, "js/zarrita.mjs"))};

const customUrl = pathToFileURL(${JSON.stringify(customWasmPath)});
const fakeRegistry = new Map();
registerLpcodec(fakeRegistry, { wasmInput: customUrl });

// Note: fakeRegistry loader was NEVER called yet! Direct encode + get() must use customUrl:
const enc = await encode(new Float32Array([10, 20, 30, 40]), "float32", [4], { subchunkShape: [2] });
const codecEntry = lpcodecCodecConfig({ effort: "fast", subchunk_shape: [2] });
assert.deepEqual(codecEntry.configuration.dither, { mode: "auto" });
assert.equal(codecEntry.configuration.preserve_signed_zero, true);
assert.equal(codecEntry.configuration.preserve_zero_in_lossy, true);
const metaBytes = new TextEncoder().encode(JSON.stringify({
  zarr_format: 3,
  node_type: "array",
  shape: [4],
  data_type: "float32",
  chunk_grid: { name: "regular", configuration: { chunk_shape: [4] } },
  chunk_key_encoding: { name: "default", configuration: { separator: "/" } },
  fill_value: 0,
  codecs: [codecEntry],
}));
const storeMap = new Map([["/zarr.json", metaBytes], ["/c/0", enc]]);
const arr = {
  store: {
    get: async (k) => storeMap.get(k),
    getRange: async (k, r) => {
      const b = storeMap.get(k);
      return b ? b.subarray(r.offset, Math.min(b.byteLength, r.offset + r.length)) : undefined;
    },
  },
  path: "/",
  shape: [4],
  chunks: [4],
  dtype: "float32",
  fillValue: 0,
};
const info = await inspectZarrCodec(arr);
assert.equal(info.isSharded, false);
assert.equal(info.configuration.effort, "fast");
assert.deepEqual(info.configuration.subchunk_shape, [2]);
assert.deepEqual(info.configuration.dither, { mode: "auto" });
const sub = await get(arr, [slice(1, 3)]);
assert.deepEqual(Array.from(sub.data), [20, 30]);
`,
      ]);

      // Subprocess 2: Direct `readSubchunkBox(..., { wasmInput })` without `registerLpcodec` or `initLpcodec`:
      execFileSync(process.execPath, [
        "--input-type=module",
        "-e",
        `
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";
import { encode, readSubchunkBox } from ${JSON.stringify(path.join(isoDir, "js/index.mjs"))};

const customUrl = pathToFileURL(${JSON.stringify(customWasmPath)});
// Bad per-call wasmInput must reject cleanly:
await assert.rejects(() => readSubchunkBox(() => new Uint8Array(0), [0], [1], {
  wasmInput: new URL("file:///missing_custom.wasm"),
}));
// Valid per-call wasmInput initializes and decodes partial box directly:
const enc = await encode(new Int32Array([5, 6, 7, 8]), "int32", [4], {
  subchunkShape: [2],
  wasmInput: customUrl,
});
const box = await readSubchunkBox(
  (off, len) => len === undefined ? enc.subarray(off) : enc.subarray(off, off + len),
  [2],
  [2],
  { wasmInput: customUrl }
);
assert.deepEqual(Array.from(box.data), [7, 8]);
`,
      ]);
    } finally {
      await fs.rm(isoDir, { recursive: true, force: true });
    }
  }

  // 4c. `maxSubchunkShape` caps axis 0 while auto-sizing spatial axes, + `FloatRel` octave-crossing dither check:
  const cappedBytes = await encode(f32, "float32", [8, 16, 16], {
    nodata: "nan",
    subchunkTargetElems: 16_384,
    maxSubchunkShape: [2, null, null],
  });
  const cappedMeta = await inspectChunk(cappedBytes);
  assert.ok(cappedMeta.scShape[0] <= 2, `expected scShape[0] <= 2, got ${cappedMeta.scShape}`);

  const octArr = new Float32Array(256).fill(2.0005);
  const octEnc = await encode(octArr, "float32", [256], {
    tolerance: { mode: "relative_max_error", max_rel_error: 0.01 },
    dither: { mode: "seeded_with_relative", key: [1, 0, 0, 0] },
  });
  let octDitheredTiles = 0;
  await decodeSubchunks(octEnc, (sc) => {
    if (sc.ditherKey !== null) octDitheredTiles++;
  });
  assert.equal(octDitheredTiles, 1, "2.0005 FloatRel subchunk must stay dithered, never fall back!");

  // 4c-bis. Unconditional regression tests for `get()`, `slice()`, sparse strided chunk skipping,
  //         fractional slice/index rejection, and transient `zarr.json` metadata cache eviction:
  {
    // (i) Fractional, zero-step, NaN, and unsafe-integer slice/scalar parameters must throw immediately:
    assert.throws(() => slice(0, 5, 1.5), RangeError);
    assert.throws(() => slice(0.5, 5, 1), RangeError);
    assert.throws(() => slice(0, 4.25, 1), RangeError);
    assert.throws(() => slice(0, 5, 0), RangeError);
    assert.throws(() => slice(0, Number.NaN, 1), RangeError);
    assert.throws(() => slice(0, Number.MAX_SAFE_INTEGER + 1, 1), RangeError);

    // Build an in-memory 100-element Zarr v3 `"lpcodec"` array with 10 chunks of 10 elements each:
    const zarrJsonBytes = new TextEncoder().encode(
      JSON.stringify({
        zarr_format: 3,
        node_type: "array",
        shape: [100],
        data_type: "float64",
        chunk_grid: { name: "regular", configuration: { chunk_shape: [10] } },
        chunk_key_encoding: { name: "default", configuration: { separator: "/" } },
        fill_value: 7.0,
        codecs: [{ name: LPCODEC_V3_NAME, configuration: {} }],
      })
    );
    const chunkMap = new Map([["/zarr.json", zarrJsonBytes]]);
    for (let c = 0; c < 10; c++) {
      const vals = new Float64Array(10);
      for (let i = 0; i < 10; i++) vals[i] = c * 100 + i;
      const encChunk = await encode(vals, "float64", [10], { subchunkShape: [5] });
      chunkMap.set(`/c/${c}`, encChunk);
    }

    const accessedChunks = [];
    let failNextMeta = true;
    let metaAttempts = 0;
    const trackedMemStore = {
      async get(k) {
        if (k === "/zarr.json") {
          metaAttempts++;
          if (failNextMeta) {
            failNextMeta = false;
            throw new Error("Transient 503 reading zarr.json");
          }
          return chunkMap.get(k);
        }
        accessedChunks.push(k);
        return chunkMap.get(k);
      },
      async getRange(k, r) {
        accessedChunks.push(k);
        const buf = chunkMap.get(k);
        if (!buf) return undefined;
        return "suffixLength" in r
          ? buf.subarray(Math.max(0, buf.byteLength - r.suffixLength))
          : buf.subarray(r.offset, Math.min(buf.byteLength, r.offset + r.length));
      },
    };
    const arr100 = {
      store: trackedMemStore,
      path: "/",
      shape: [100],
      chunks: [10],
      dtype: "float64",
      fillValue: 7.0,
    };

    // (ii) Transient `zarr.json` failure on first read must NOT permanently poison `arr100`:
    await assert.rejects(() => get(arr100, [slice(0, 100, 90)]), /Transient 503/);
    assert.equal(metaAttempts, 1);

    // Retry immediately succeeds (re-fetching `/zarr.json`) AND fetches ONLY chunks 0 and 9 (2 chunks, NOT 10!):
    accessedChunks.length = 0;
    const sparsePos = await get(arr100, [slice(0, 100, 90)]);
    assert.equal(metaAttempts, 2, "expected second read to retry /zarr.json after transient failure");
    assert.deepEqual(sparsePos.shape, [2]);
    assert.deepEqual(Array.from(sparsePos.data), [0, 900]);
    const uniqueFetchedPos = Array.from(new Set(accessedChunks)).sort();
    assert.deepEqual(
      uniqueFetchedPos,
      ["/c/0", "/c/9"],
      `expected sparse selection [0, 90] to touch only 2 chunks, touched: ${uniqueFetchedPos}`
    );

    // Negative sparse step `slice(95, 0, -90)` -> indices [95, 5], also touching ONLY chunks 0 and 9:
    accessedChunks.length = 0;
    const sparseNeg = await get(arr100, [slice(95, 0, -90)]);
    assert.deepEqual(sparseNeg.shape, [2]);
    assert.deepEqual(Array.from(sparseNeg.data), [905, 5]);
    assert.deepEqual(Array.from(new Set(accessedChunks)).sort(), ["/c/0", "/c/9"]);

    // Raw `{ start, stop, step }` object bypassing `slice()` must ALSO reject fractional bounds/steps:
    await assert.rejects(() => get(arr100, [{ start: 0, stop: 5, step: 1.5 }]), RangeError);
    await assert.rejects(() => get(arr100, [{ start: 0.25, stop: 5, step: 1 }]), RangeError);
    await assert.rejects(() => get(arr100, [1.5]), TypeError);
    await assert.rejects(() => get(arr100, [Number.MAX_SAFE_INTEGER + 1]), TypeError);

    // Partial selection `[1]` on a 3D array retains trailing 2 axes -> returns 2D chunk `{ data, shape: [4, 5], stride: [5, 1] }`:
    const zarr3dJson = new TextEncoder().encode(
      JSON.stringify({
        zarr_format: 3,
        node_type: "array",
        shape: [3, 4, 5],
        data_type: "int32",
        chunk_grid: { name: "regular", configuration: { chunk_shape: [3, 4, 5] } },
        chunk_key_encoding: { name: "default", configuration: { separator: "/" } },
        fill_value: 0,
        codecs: [{ name: LPCODEC_V3_NAME, configuration: {} }],
      })
    );
    const vals3d = new Int32Array(60);
    for (let i = 0; i < 60; i++) vals3d[i] = i + 1000;
    const enc3d = await encode(vals3d, "int32", [3, 4, 5], { subchunkShape: [1, 2, 5] });
    const map3d = new Map([
      ["/zarr.json", zarr3dJson],
      ["/c/0/0/0", enc3d],
    ]);
    const arr3d = {
      store: {
        async get(k) {
          return map3d.get(k);
        },
        async getRange(k, r) {
          const b = map3d.get(k);
          return b ? b.subarray(r.offset, Math.min(b.byteLength, r.offset + r.length)) : undefined;
        },
      },
      path: "/",
      shape: [3, 4, 5],
      chunks: [3, 4, 5],
      dtype: "int32",
      fillValue: 0,
    };
    const sub2d = await get(arr3d, [1]);
    assert.deepEqual(sub2d.shape, [4, 5]);
    assert.deepEqual(sub2d.stride, [5, 1]);
    assert.equal(sub2d.data[0], 1020);

    // Sharded (`sharding_indexed`, `index_location="start"`) 100-elem array (2 outer shards of 50,
    // 5 inner chunks of 10 per shard): `slice(0, 100, 90)` must read ONLY 2 shard indices + 2 inner chunks!
    const buildShardStart = (innerBlobs) => {
      const idxLen = innerBlobs.length * 16; // index_codecs: [bytes(little)], no crc32c
      const totalLen = idxLen + innerBlobs.reduce((s, b) => s + b.byteLength, 0);
      const out = new Uint8Array(totalLen);
      const dv = new DataView(out.buffer);
      let off = idxLen;
      for (let i = 0; i < innerBlobs.length; i++) {
        dv.setBigUint64(i * 16, BigInt(off), true);
        dv.setBigUint64(i * 16 + 8, BigInt(innerBlobs[i].byteLength), true);
        out.set(innerBlobs[i], off);
        off += innerBlobs[i].byteLength;
      }
      return out;
    };
    const shJson = new TextEncoder().encode(
      JSON.stringify({
        zarr_format: 3,
        node_type: "array",
        shape: [100],
        data_type: "float64",
        chunk_grid: { name: "regular", configuration: { chunk_shape: [50] } },
        chunk_key_encoding: { name: "default", configuration: { separator: "/" } },
        fill_value: -1.0,
        codecs: [
          {
            name: "sharding_indexed",
            configuration: {
              chunk_shape: [10],
              codecs: [{ name: LPCODEC_V3_NAME, configuration: {} }],
              index_codecs: [{ name: "bytes", configuration: { endian: "little" } }],
              index_location: "start",
            },
          },
        ],
      })
    );
    const shard0 = buildShardStart([0, 1, 2, 3, 4].map((c) => chunkMap.get(`/c/${c}`)));
    const shard1 = buildShardStart([5, 6, 7, 8, 9].map((c) => chunkMap.get(`/c/${c}`)));
    const shMap = new Map([
      ["/zarr.json", shJson],
      ["/c/0", shard0],
      ["/c/1", shard1],
    ]);
    let shRangeCalls = 0;
    const shArr100 = {
      store: {
        async get(k) {
          return shMap.get(k);
        },
        async getRange(k, r) {
          shRangeCalls++;
          const b = shMap.get(k);
          return b ? b.subarray(r.offset, Math.min(b.byteLength, r.offset + r.length)) : undefined;
        },
      },
      path: "/",
      shape: [100],
      chunks: [10],
      dtype: "float64",
      fillValue: -1.0,
    };
    const shSparse = await get(shArr100, [slice(0, 100, 90)]);
    assert.deepEqual(shSparse.shape, [2]);
    assert.deepEqual(Array.from(shSparse.data), [0, 900]);
    // 2 shard-index Range reads + 2 single-RTT inner-chunk Range reads = 4 total (NOT 2 + 10 = 12!)
    assert.equal(shRangeCalls, 4, `expected 4 Range reads (2 shard idx + 2 inner chunks), got ${shRangeCalls}`);

    // (iv) 10-slot single-shard concurrency cap (`step = 1`, `step = 10`, `getSubchunkBox`, & `createQueue`):
    const shard10Json = new TextEncoder().encode(
      JSON.stringify({
        zarr_format: 3,
        node_type: "array",
        shape: [100],
        data_type: "float64",
        chunk_grid: { name: "regular", configuration: { chunk_shape: [100] } },
        chunk_key_encoding: { name: "default", configuration: { separator: "/" } },
        fill_value: -1.0,
        codecs: [
          {
            name: "sharding_indexed",
            configuration: {
              chunk_shape: [10],
              codecs: [{ name: LPCODEC_V3_NAME, configuration: {} }],
              index_codecs: [{ name: "bytes", configuration: { endian: "little" } }],
              index_location: "start",
            },
          },
        ],
      })
    );
    const shard10Blob = buildShardStart([0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((c) => chunkMap.get(`/c/${c}`)));
    const shard10Map = new Map([
      ["/zarr.json", shard10Json],
      ["/c/0", shard10Blob],
    ]);
    let inFlight = 0;
    let peakInFlight = 0;
    const asyncShard10Store = {
      async get(k) {
        if (k === "/zarr.json") return shard10Map.get(k);
        inFlight++;
        if (inFlight > peakInFlight) peakInFlight = inFlight;
        try {
          await new Promise((r) => setTimeout(r, 4));
          return shard10Map.get(k);
        } finally {
          inFlight--;
        }
      },
      async getRange(k, r) {
        inFlight++;
        if (inFlight > peakInFlight) peakInFlight = inFlight;
        try {
          await new Promise((r) => setTimeout(r, 4));
          const b = shard10Map.get(k);
          return b ? b.subarray(r.offset, Math.min(b.byteLength, r.offset + r.length)) : undefined;
        } finally {
          inFlight--;
        }
      },
    };
    const sh10Arr = {
      store: asyncShard10Store,
      path: "/",
      shape: [100],
      chunks: [10],
      dtype: "float64",
      fillValue: -1.0,
    };

    for (const [sel, limit, expLen] of [
      [[slice(0, 100, 1)], 1, 100],
      [[slice(0, 100, 10)], 1, 10],
      [[slice(0, 100, 1)], 3, 100],
      [[slice(0, 100, 10)], 3, 10],
    ]) {
      peakInFlight = 0;
      const gotSh10 = await get(sh10Arr, sel, { fetchConcurrency: limit });
      assert.deepEqual(gotSh10.shape, [expLen]);
      assert.ok(
        peakInFlight <= limit,
        `sharded get() exceeded fetchConcurrency=${limit}: peakInFlight=${peakInFlight}`
      );
    }

    peakInFlight = 0;
    const boxSh10 = await getSubchunkBox(sh10Arr, [0], [0], [100], { fetchConcurrency: 1 });
    assert.equal(boxSh10.data.length, 100);
    assert.equal(peakInFlight, 1, `sharded getSubchunkBox exceeded fetchConcurrency=1: peak=${peakInFlight}`);

    // (v) Prototype-getter-only Array class instance (matching `zarrita.Array`, zero own enumerable
    //     properties!) with unwritten / elided unsharded chunks + fillValue = 7.0:
    const elidedMap = new Map([
      ["/zarr.json", zarrJsonBytes],
      ["/c/0", chunkMap.get("/c/0")], // chunks 1..9 are unwritten / elided!
    ]);
    class PrototypeOnlyZarrArray {
      get store() {
        return {
          async get(k) {
            return elidedMap.get(k);
          },
          async getRange(k, r) {
            const b = elidedMap.get(k);
            return b ? b.subarray(r.offset, Math.min(b.byteLength, r.offset + r.length)) : undefined;
          },
        };
      }
      get path() {
        return "/";
      }
      get shape() {
        return [100];
      }
      get chunks() {
        return [10];
      }
      get dtype() {
        return "float64";
      }
      get fillValue() {
        return 7.0;
      }
    }
    const protoArr = new PrototypeOnlyZarrArray();
    assert.deepEqual(Object.keys(protoArr), [], "test class must expose zero own enumerable properties");
    const protoGot = await get(protoArr, [slice(8, 15)]);
    assert.deepEqual(Array.from(protoGot.data), [8, 9, 7, 7, 7, 7, 7]);
    assert.equal(await get(protoArr, [12]), 7.0);

    // (vi) Invalid `fetchConcurrency` (`NaN`, `1.5`, `0`, `-1`, `Infinity`, `"4"`) must throw `RangeError`
    //      instead of silently returning zeros or internal `Array.from` errors:
    for (const badConc of [Number.NaN, 1.5, 0, -1, Number.POSITIVE_INFINITY, "4"]) {
      await assert.rejects(() => get(arr100, null, { fetchConcurrency: badConc }), RangeError);
      await assert.rejects(() => getSubchunkBox(arr100, [0], [0], [10], { fetchConcurrency: badConc }), RangeError);
      await assert.rejects(
        () => iterSubchunkBox(arr100, [0], [0], [10], () => {}, { fetchConcurrency: badConc }),
        RangeError
      );
      await assert.rejects(
        () => readSubchunkBox(() => chunkMap.get("/c/0"), [0], [10], { fetchConcurrency: badConc }),
        RangeError
      );
      await assert.rejects(
        () => iterSubchunkBoxByRange(() => chunkMap.get("/c/0"), [0], [10], () => {}, { fetchConcurrency: badConc }),
        RangeError
      );
    }
  }

  // 4d. Array-level `get(arr, selection, options)` drop-in + 64 KiB single-RTT sharded fast path:
  if (zarritaPath) {
    const zarr = await import(zarritaPath);
    registerLpcodec(zarr.registry);

    // Real `zarrita.Array` instance (`zarr.create` + `zarr.open`) with unwritten / elided chunk 1 (`fillValue: 7.0`):
    {
      const elidedStoreMap = new Map();
      const rwMemStore = {
        get: async (k) => elidedStoreMap.get(k),
        set: async (k, v) => {
          elidedStoreMap.set(k, v);
        },
        getRange: async (k, r) => {
          const b = elidedStoreMap.get(k);
          if (!b) return undefined;
          return "suffixLength" in r
            ? b.subarray(Math.max(0, b.byteLength - r.suffixLength))
            : b.subarray(r.offset, Math.min(b.byteLength, r.offset + r.length));
        },
      };
      const createdElided = await zarr.create(rwMemStore, {
        shape: [20],
        chunkShape: [10],
        dtype: "float32",
        fillValue: 7.0,
        codecs: [{ name: LPCODEC_V3_NAME, configuration: { subchunk_shape: [5] } }],
      });
      // Write ONLY chunk 0 (`0..10`), leaving chunk 1 (`10..20`) unwritten!
      const c0Data = new Float32Array(10);
      for (let i = 0; i < 10; i++) c0Data[i] = 100 + i;
      await zarr.set(createdElided, [zarr.slice(0, 10)], {
        data: c0Data,
        shape: [10],
        stride: [1],
      });
      const realOpened = await zarr.open(rwMemStore, { kind: "array" });
      const lpFull = await get(realOpened, null, { fallbackGet: zarr.get });
      const zrFull = await zarr.get(realOpened, null);
      assert.deepEqual(lpFull.shape, zrFull.shape);
      assert.deepEqual(lpFull.data, zrFull.data);
      assert.equal(lpFull.data[15], 7.0);
      assert.equal(await get(realOpened, [15], { fallbackGet: zarr.get }), 7.0);
      const lpStride = await get(realOpened, [slice(5, 20, 5)], { fallbackGet: zarr.get });
      assert.deepEqual(Array.from(lpStride.data), [105, 7, 7]);
    }
    const pyBin = process.env.PYTHON_LP_BIN;
    if (pyBin) {
      const tmpDir2 = await fs.mkdtemp(path.join(os.tmpdir(), "lpcodec_zarrita_get_"));
      try {
        const shStorePath = path.join(tmpDir2, "multi_shard.zarr");
        const nonLpPath = path.join(tmpDir2, "coords_raw.zarr");
        execFileSync(pyBin, [
          "-c",
          `
import numpy as np, zarr
import lpcodec
from lpcodec import Dither, Tolerance

# 2 shards along axis 0: shape (8, 24, 24), outer shard (4, 24, 24), inner chunk (4, 12, 12)
arr = (np.arange(8 * 24 * 24, dtype=np.float32).reshape(8, 24, 24) * 0.125 + 1800.0).astype(np.float32)
arr[0, :3, :3] = np.nan
sigma = np.full(arr.shape, 0.2, dtype=np.float32)
sigma[0, 4, 4] = np.nan  # exercises nan_sigma_policy="lossless"
sz = zarr.create_array(
    store=${JSON.stringify(shStorePath)},
    shape=arr.shape,
    chunks=(4, 24, 24),
    dtype="float32",
    fill_value=np.nan,
    serializer=lpcodec.sharded_codec(
        chunk_shape=(4, 12, 12),
        subchunk_shape=(2, 6, 6),
        tolerance=Tolerance.heteroscedastic_noise_sigma(
            1.0, ancillary_variable="sigma", nan_sigma_policy="lossless"
        ),
        dither=Dither.dataset_seeded(77),
    ),
    compressors=None,
)
lpcodec.write_zarr(sz, arr, noise_sigma_map=sigma)

# Also create a standard non-LPCodec (uncompressed bytes) coordinate array:
cz = zarr.create_array(
    store=${JSON.stringify(nonLpPath)},
    shape=(24,),
    chunks=(12,),
    dtype="float64",
    compressors=None,
)
cz[:] = np.linspace(60.0, 83.0, 24)
`,
        ]);

        let rangeCalls = 0;
        let fullGets = 0;
        const makeTrackedFsStore = (root) => ({
          async get(k) {
            if (!k.endsWith("zarr.json")) fullGets++;
            try {
              return new Uint8Array(await fs.readFile(path.join(root, k)));
            } catch {
              return undefined;
            }
          },
          async getRange(k, range) {
            rangeCalls++;
            let fh;
            try {
              fh = await fs.open(path.join(root, k), "r");
              const st = await fh.stat();
              const off = "suffixLength" in range ? Math.max(0, st.size - range.suffixLength) : range.offset;
              const len = "suffixLength" in range ? Math.min(st.size, range.suffixLength) : Math.min(range.length, Math.max(0, st.size - off));
              const buf = new Uint8Array(len);
              const { bytesRead } = await fh.read(buf, 0, len, off);
              return buf.subarray(0, bytesRead);
            } catch {
              return undefined;
            } finally {
              await fh?.close();
            }
          },
        });

        const shArr2 = await zarr.open(makeTrackedFsStore(shStorePath), { kind: "array" });

        // Verify 64 KiB single-RTT fast path on sharded getSubchunkBox even when initialPrefixBytes=32 < innerLen!
        rangeCalls = 0;
        fullGets = 0;
        const singleRttBox = await getSubchunkBox(shArr2, [0, 0, 0], [0, 0, 0], [2, 6, 6], {
          initialPrefixBytes: 32,
          singleFetchThreshold: 65_536,
        });
        assert.equal(fullGets, 0);
        assert.equal(rangeCalls, 2, `expected 1 shard-index getRange + 1 single-RTT inner-chunk getRange, got ${rangeCalls}`);
        assert.equal(singleRttBox.tilesFetched, 1);

        // Compare array-level `get(...)` against `zarr.get(...)` across shard boundaries, scalar axes, negative steps, and point queries!
        const refFull = await zarr.get(shArr2, null);
        fullGets = 0;
        rangeCalls = 0;

        // Cross-shard + scalar-axis squeeze `[slice(2, 6), 5, slice(4, 18)]` -> shape `[4, 14]`:
        const selCross = [slice(2, 6), 5, slice(4, 18)];
        const gotCross = await get(shArr2, selCross, {
          fallbackGet: zarr.get,
        });
        const refCross = await zarr.get(shArr2, selCross);
        assert.equal(fullGets, 0, "array-level get() must use Range reads, never full shard downloads");
        assert.deepEqual(gotCross.shape, refCross.shape);
        assert.deepEqual(gotCross.stride, refCross.stride);
        assert.deepEqual(gotCross.data, refCross.data);

        // Non-unit positive-step slice `[1, slice(3, 15, 2), slice(2, 20, 3)]` matches `zarr.get`:
        const selStep = [1, slice(3, 15, 2), slice(2, 20, 3)];
        const gotStep = await get(shArr2, selStep, { fallbackGet: zarr.get });
        const refStep = await zarr.get(shArr2, selStep);
        assert.deepEqual(gotStep.shape, refStep.shape);
        assert.deepEqual(gotStep.data, refStep.data);

        // Negative-step slice `[1, slice(15, 3, -2), 4]` (bonus capability beyond zarrita's step >= 1):
        const gotNeg = await get(shArr2, [1, slice(15, 3, -2), 4], { fallbackGet: zarr.get });
        const refPos = await zarr.get(shArr2, [1, slice(5, 16, 2), 4]);
        assert.deepEqual(gotNeg.shape, [6]);
        assert.deepEqual(Array.from(gotNeg.data), Array.from(refPos.data).reverse());

        // All-scalar point selection `[3, -2, 7]` returns scalar number matching `zarr.get`:
        const ptGot = await get(shArr2, [3, -2, 7], { fallbackGet: zarr.get });
        const ptRef = await zarr.get(shArr2, [3, -2, 7]);
        assert.equal(ptGot, ptRef);

        // Reader-side `outDtype: "float16"` on array-level `get()`:
        const gotF16 = await get(shArr2, [0, slice(0, 6), slice(0, 6)], {
          outDtype: "float16",
          fallbackGet: zarr.get,
        });
        assert.deepEqual(gotF16.shape, [6, 6]);
        assert.equal(gotF16.data.length, 36);

        // Non-LPCodec array delegates transparently to `fallbackGet` / `zarrita.get`:
        const coordArr = await zarr.open(makeTrackedFsStore(nonLpPath), { kind: "array" });
        const gotCoords = await get(coordArr, [slice(2, 15)], { fallbackGet: zarr.get });
        const refCoords = await zarr.get(coordArr, [slice(2, 15)]);
        assert.deepEqual(gotCoords.shape, [13]);
        assert.deepEqual(gotCoords.data, refCoords.data);
        assert.equal(refFull.shape[0], 8);
      } finally {
        await fs.rm(tmpDir2, { recursive: true, force: true });
      }
    }
  }
}
console.log("lpcodec-wasm outDtype & sub-chunk streaming tests passed!");

