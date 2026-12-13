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
  getSubchunkBox,
  iterSubchunkBox,
  readSubchunkBoxFromStore,
  registerLpcodec,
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
from lpcodec import LpcodecCodec, Tolerance, write_zarr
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
        codecs=[LpcodecCodec(effort="fast", nodata_mode="nan", subchunk_shape=(8, 8, 2), tolerance=Tolerance.per_axis_absolute(2, [0.002, 0.01, 0.05, 0.2]))],
    ),
    compressors=None,
)
write_zarr(sz, arr_np, dataset_seed=42)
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
}
console.log("lpcodec-wasm outDtype & sub-chunk streaming tests passed!");

