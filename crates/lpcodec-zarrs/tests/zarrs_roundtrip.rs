use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use lpcodec_zarrs::{
    LPCODEC_V3_NAME, LpcodecCodec, LpcodecCodecConfiguration, LpcodecEffortConfig,
    LpcodecNodataMode, LpcodecToleranceConfig,
};
use zarrs::array::{Array, ArrayBuilder, ArraySubset, DataType, FillValue, data_type};
use zarrs::storage::byte_range::ByteRangeIterator;
use zarrs::storage::store::MemoryStore;
use zarrs::storage::{
    Bytes, MaybeBytesIterator, ReadableStorageTraits, StorageError, StoreKey,
    WritableStorageTraits,
};

/// Counting wrapper around `MemoryStore` to prove `partial_decode` reads only intersecting sub-chunks.
#[derive(Debug)]
struct CountingStore {
    inner: MemoryStore,
    bytes_read: AtomicUsize,
    range_requests: AtomicUsize,
}

impl CountingStore {
    fn new() -> Self {
        Self {
            inner: MemoryStore::new(),
            bytes_read: AtomicUsize::new(0),
            range_requests: AtomicUsize::new(0),
        }
    }

    fn reset_counters(&self) {
        self.bytes_read.store(0, Ordering::SeqCst);
        self.range_requests.store(0, Ordering::SeqCst);
    }

    fn bytes_read(&self) -> usize {
        self.bytes_read.load(Ordering::SeqCst)
    }

    fn range_requests(&self) -> usize {
        self.range_requests.load(Ordering::SeqCst)
    }
}

impl ReadableStorageTraits for CountingStore {
    fn get(&self, key: &StoreKey) -> Result<Option<Bytes>, StorageError> {
        let res = self.inner.get(key)?;
        if let Some(ref b) = res {
            self.bytes_read.fetch_add(b.len(), Ordering::SeqCst);
        }
        Ok(res)
    }

    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<MaybeBytesIterator<'a>, StorageError> {
        self.range_requests.fetch_add(1, Ordering::SeqCst);
        let maybe = self.inner.get_partial_many(key, byte_ranges)?;
        match maybe {
            None => Ok(None),
            Some(iter) => {
                let mut collected = Vec::new();
                for item in iter {
                    let b = item?;
                    self.bytes_read.fetch_add(b.len(), Ordering::SeqCst);
                    collected.push(Ok(b));
                }
                Ok(Some(Box::new(collected.into_iter())))
            }
        }
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.inner.size_key(key)
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

impl WritableStorageTraits for CountingStore {
    fn set(&self, key: &StoreKey, value: Bytes) -> Result<(), StorageError> {
        self.inner.set(key, value)
    }

    fn set_partial_many(
        &self,
        key: &StoreKey,
        offset_values: zarrs::storage::OffsetBytesIterator<'_>,
    ) -> Result<(), StorageError> {
        self.inner.set_partial_many(key, offset_values)
    }

    fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        self.inner.erase(key)
    }

    fn erase_prefix(&self, prefix: &zarrs::storage::StorePrefix) -> Result<(), StorageError> {
        self.inner.erase_prefix(prefix)
    }

    fn supports_set_partial(&self) -> bool {
        self.inner.supports_set_partial()
    }
}

#[test]
fn zarrs_v3_all_12_dtypes_roundtrip_and_auto_open() {
    let cases: Vec<(DataType, FillValue, usize)> = vec![
        (data_type::int8(), FillValue::from(-128i8), 1),
        (data_type::uint8(), FillValue::from(255u8), 1),
        (data_type::int16(), FillValue::from(-9999i16), 2),
        (data_type::uint16(), FillValue::from(65535u16), 2),
        (data_type::int32(), FillValue::from(-99999i32), 4),
        (data_type::uint32(), FillValue::from(0u32), 4),
        (data_type::int64(), FillValue::from(-1i64), 8),
        (data_type::uint64(), FillValue::from(0u64), 8),
        (
            data_type::float16(),
            FillValue::from(0x7E00u16.to_ne_bytes()),
            2,
        ),
        (
            data_type::bfloat16(),
            FillValue::from(0x7FC0u16.to_ne_bytes()),
            2,
        ),
        (data_type::float32(), FillValue::from(f32::NAN), 4),
        (data_type::float64(), FillValue::from(f64::NAN), 8),
    ];

    for (idx, (dt, fv, bw)) in cases.into_iter().enumerate() {
        let store = Arc::new(MemoryStore::new());
        let path = format!("/arr_{idx}");
        let codec = Arc::new(LpcodecCodec::default());

        let array = ArrayBuilder::new(vec![12, 16], vec![12, 16], dt.clone(), fv.clone())
            .array_to_bytes_codec(codec)
            .build(store.clone(), &path)
            .expect("build Zarr v3 array");
        array.store_metadata().expect("store zarr.json");

        // Verify metadata JSON contains `"lpcodec.draft"`.
        let meta_json = serde_json::to_string(array.metadata()).unwrap();
        assert!(
            meta_json.contains(LPCODEC_V3_NAME),
            "metadata should reference {LPCODEC_V3_NAME}: {meta_json}"
        );

        let n = 12 * 16;
        let mut raw = vec![0u8; n * bw];
        for i in 0..n {
            if i % 13 == 0 {
                raw[i * bw..(i + 1) * bw].copy_from_slice(fv.as_ne_bytes());
            } else {
                match bw {
                    1 => raw[i] = ((i * 5 + 3) % 200) as u8,
                    2 => {
                        let v: u16 = if dt == data_type::float16() {
                            0x3C00u16 + (i as u16 % 64)
                        } else if dt == data_type::bfloat16() {
                            0x3F80u16 + (i as u16 % 64)
                        } else {
                            (1000i16 + (i as i16) * 7) as u16
                        };
                        raw[i * 2..(i + 1) * 2].copy_from_slice(&v.to_ne_bytes());
                    }
                    4 => {
                        let b = if dt == data_type::float32() {
                            (250.0f32 + (i as f32) * 0.125).to_ne_bytes()
                        } else {
                            (100_000i32 + (i as i32) * 19).to_ne_bytes()
                        };
                        raw[i * 4..(i + 1) * 4].copy_from_slice(&b);
                    }
                    8 => {
                        let b = if dt == data_type::float64() {
                            (-0.5f64 + (i as f64) * 1e-4).to_ne_bytes()
                        } else {
                            ((i as i64) * 1000 - 5000).to_ne_bytes()
                        };
                        raw[i * 8..(i + 1) * 8].copy_from_slice(&b);
                    }
                    _ => unreachable!(),
                }
            }
        }

        array
            .store_chunk(&[0, 0], zarrs::array::ArrayBytes::from(raw.clone()))
            .expect("store chunk");

        // Re-open solely from `zarr.json` via inventory plugin registration!
        let reopened = Array::open(store.clone(), &path).expect("reopen Zarr v3 array");
        let got = reopened
            .retrieve_chunk::<zarrs::array::ArrayBytes<'_>>(&[0, 0])
            .expect("retrieve chunk")
            .into_fixed()
            .unwrap();
        assert_eq!(got.as_ref(), raw.as_slice(), "mismatch on dtype {dt:?}");
    }
}

#[test]
fn zarrs_v3_partial_decode_reads_only_intersecting_subchunks() {
    let store = Arc::new(CountingStore::new());
    let cfg = LpcodecCodecConfiguration {
        effort: LpcodecEffortConfig::Fast,
        tolerance: LpcodecToleranceConfig::Lossless,
        nodata_mode: LpcodecNodataMode::FillValue,
        subchunk_target_elems: 4096,
        subchunk_shape: Some(vec![8, 16, 16]), // 2048 elems/subchunk -> 4 * 4 * 4 = 64 subchunks!
        dim_order: None,
    };
    let codec = Arc::new(LpcodecCodec::new_with_configuration(&cfg).unwrap());
    let array = ArrayBuilder::new(
        vec![32, 64, 64],
        vec![32, 64, 64],
        data_type::int16(),
        FillValue::from(-9999i16),
    )
    .array_to_bytes_codec(codec)
    .build(store.clone(), "/cube")
    .unwrap();
    array.store_metadata().unwrap();

    // Synthesize a smooth + slightly noisy 3D volume (256 KiB raw).
    let mut vol = Vec::with_capacity(32 * 64 * 64);
    for z in 0..32i32 {
        for y in 0..64i32 {
            for x in 0..64i32 {
                if x < 3 && y < 3 {
                    vol.push(-9999i16);
                } else {
                    let h = ((z * 131 + y * 37 + x * 17) ^ (z * y * 7)) & 31;
                    vol.push((z * 40 + y * 10 + x * 3 + h) as i16);
                }
            }
        }
    }
    array.store_chunk(&[0, 0, 0], &vol).unwrap();

    let chunk_key = StoreKey::new("cube/c/0/0/0").unwrap();
    let total_chunk_bytes = store.size_key(&chunk_key).unwrap().unwrap() as usize;
    assert!(total_chunk_bytes > 10_000);

    // Re-open and partially decode a tiny 2x4x4 subset lying inside ONE of the 64 subchunks!
    let reopened = Array::open(store.clone(), "/cube").unwrap();
    store.reset_counters();
    let subset = ArraySubset::new_with_ranges(&[10..12, 20..24, 36..40]);
    let got: Vec<i16> = reopened.retrieve_array_subset(&subset).unwrap();
    let bytes_fetched = store.bytes_read();
    let reqs = store.range_requests();

    // Verify exact values match the original volume.
    let mut expected = Vec::new();
    for z in 10..12usize {
        for y in 20..24usize {
            for x in 36..40usize {
                expected.push(vol[(z * 64 + y) * 64 + x]);
            }
        }
    }
    assert_eq!(got, expected);

    // Verify we read far less than the full chunk (directory prefix + 1 of 64 subchunks)!
    assert!(
        bytes_fetched < total_chunk_bytes / 3,
        "partial_decode read {bytes_fetched} bytes out of {total_chunk_bytes} total ({reqs} range requests) — expected < 1/3!"
    );
    assert!(
        reqs >= 2,
        "expected separate directory prefix + subchunk range requests, got {reqs}"
    );
}

#[test]
fn zarrs_v3_tolerance_modes_and_nan_preservation() {
    let configs = vec![
        (
            "abs",
            LpcodecToleranceConfig::Absolute { max_error: 0.005 },
            0.005f64,
            false,
        ),
        (
            "sigma",
            LpcodecToleranceConfig::NoiseSigma {
                noise_sigma: 0.01,
                factor: 0.5,
            },
            0.005f64,
            false,
        ),
        (
            "rel_db",
            LpcodecToleranceConfig::RelativeDb { max_error_db: 0.5 },
            10.0f64.powf(0.5 / 10.0) - 1.0, // 0.5 dB power ratio ~= 12.20%
            true,
        ),
    ];

    for (name, tol_cfg, bound, is_rel) in configs {
        let store = Arc::new(MemoryStore::new());
        let cfg = LpcodecCodecConfiguration {
            effort: LpcodecEffortConfig::Fast,
            tolerance: tol_cfg,
            nodata_mode: LpcodecNodataMode::FillValue,
            ..Default::default()
        };
        let codec = Arc::new(LpcodecCodec::new_with_configuration(&cfg).unwrap());
        let array = ArrayBuilder::new(
            vec![16, 32],
            vec![16, 32],
            data_type::float32(),
            FillValue::from(f32::NAN),
        )
        .array_to_bytes_codec(codec)
        .build(store.clone(), &format!("/{name}"))
        .unwrap();
        array.store_metadata().unwrap();

        let mut data = Vec::with_capacity(16 * 32);
        for i in 0..(16 * 32) {
            if i % 11 == 0 {
                data.push(f32::NAN);
            } else {
                data.push(280.0f32 + (i as f32) * 0.037 + ((i * 13) % 7) as f32 * 0.001);
            }
        }
        array.store_chunk(&[0, 0], &data).unwrap();

        let reopened = Array::open(store.clone(), &format!("/{name}")).unwrap();
        let got: Vec<f32> = reopened.retrieve_chunk(&[0, 0]).unwrap();
        assert_eq!(got.len(), data.len());
        for (a, b) in data.iter().zip(got.iter()) {
            if a.is_nan() {
                assert!(b.is_nan(), "{name}: NaN not preserved");
            } else {
                let err = (*a as f64 - *b as f64).abs();
                let limit = if is_rel {
                    bound * (*a as f64).abs()
                } else {
                    bound
                };
                assert!(
                    err <= limit + 1e-6,
                    "{name}: err {err} > limit {limit} (a={a}, b={b})"
                );
            }
        }
    }
}
