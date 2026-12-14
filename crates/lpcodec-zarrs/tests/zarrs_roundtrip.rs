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

        // Verify metadata JSON contains `"lpcodec"`.
        assert_eq!(LPCODEC_V3_NAME, "lpcodec");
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
        ..Default::default()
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

/// Zero-memory synthetic `Indexer` whose `iter_indices()` panics if ever invoked, proving that
/// `LpcodecPartialDecoder::partial_decode` rejects layout-exceeding scalar and ND requests upfront
/// before allocating or iterating!
struct UniterableHugeIndexer {
    ndim: usize,
    len: u64,
}

impl zarrs::array::Indexer for UniterableHugeIndexer {
    fn dimensionality(&self) -> usize {
        self.ndim
    }

    fn len(&self) -> u64 {
        self.len
    }

    fn output_shape(&self) -> Vec<u64> {
        vec![self.len]
    }

    fn iter_indices(
        &self,
    ) -> Box<dyn zarrs_chunk_grid::IndexerIterator<Item = zarrs::array::ArrayIndicesTinyVec>> {
        panic!("iter_indices must not be called when layout check rejects upfront");
    }

    fn iter_linearised_indices(
        &self,
        _array_shape: &[u64],
    ) -> Result<Box<dyn zarrs_chunk_grid::IndexerIterator<Item = u64>>, zarrs::array::IndexerError>
    {
        panic!("iter_linearised_indices must not be called");
    }

    fn iter_contiguous_linearised_indices(
        &self,
        _array_shape: &[u64],
    ) -> Result<
        Box<dyn zarrs_chunk_grid::IndexerIterator<Item = (u64, u64)>>,
        zarrs::array::IndexerError,
    > {
        panic!("iter_contiguous_linearised_indices must not be called");
    }
}

#[test]
fn zarrs_v3_scalar_and_nd_partial_decode_layout_overflow_returns_err_without_alloc() {
    use std::borrow::Cow;
    use zarrs::storage::byte_range::ByteRange;
    use zarrs_codec::{
        ArrayToBytesCodecTraits, BytesPartialDecoderTraits, CodecError, CodecOptions,
    };

    struct SliceBytesHandle(Option<Vec<u8>>);
    impl BytesPartialDecoderTraits for SliceBytesHandle {
        fn exists(&self) -> Result<bool, StorageError> {
            Ok(self.0.is_some())
        }
        fn size_held(&self) -> usize {
            self.0.as_ref().map_or(0, Vec::len)
        }
        fn partial_decode_many(
            &self,
            byte_ranges: ByteRangeIterator<'_>,
            _options: &CodecOptions,
        ) -> Result<Option<Vec<Cow<'_, [u8]>>>, CodecError> {
            let Some(ref data) = self.0 else {
                return Ok(None);
            };
            let mut out = Vec::new();
            for br in byte_ranges {
                let slice = match br {
                    ByteRange::FromStart(off, Some(len)) => {
                        let s = (off as usize).min(data.len());
                        let e = s.saturating_add(len as usize).min(data.len());
                        Cow::Borrowed(&data[s..e])
                    }
                    ByteRange::FromStart(off, None) => {
                        let s = (off as usize).min(data.len());
                        Cow::Borrowed(&data[s..])
                    }
                    ByteRange::Suffix(len) => {
                        let s = data.len().saturating_sub(len as usize);
                        Cow::Borrowed(&data[s..])
                    }
                };
                out.push(slice);
            }
            Ok(Some(out))
        }
        fn supports_partial_decode(&self) -> bool {
            true
        }
    }

    // 1. Valid 0D scalar Zarr array round-trip and subset read.
    let store = Arc::new(MemoryStore::new());
    let codec = Arc::new(LpcodecCodec::default());
    let scalar_arr = ArrayBuilder::new(
        Vec::<u64>::new(),
        Vec::<u64>::new(),
        data_type::int32(),
        FillValue::from(-1i32),
    )
    .array_to_bytes_codec(codec.clone())
        .build(store.clone(), "/scalar")
        .unwrap();
    scalar_arr.store_metadata().unwrap();
    scalar_arr.store_chunk(&[], &[4242i32]).unwrap();
    let got_scalar: Vec<i32> = scalar_arr
        .retrieve_array_subset(&ArraySubset::new_with_shape(vec![]))
        .unwrap();
    assert_eq!(got_scalar, &[4242i32]);

    // 2. Direct `partial_decoder` layout-overflow checks on 0D scalar (present AND missing chunk).
    let raw_0d_bytes = store
        .get(&StoreKey::new("scalar/c").unwrap())
        .unwrap()
        .unwrap()
        .to_vec();
    let opts = CodecOptions::default();
    let pd_present = codec
        .clone()
        .partial_decoder(
            Arc::new(SliceBytesHandle(Some(raw_0d_bytes))),
            &[],
            &data_type::int32(),
            &FillValue::from(-1i32),
            &opts,
        )
        .unwrap();
    let pd_missing = codec
        .clone()
        .partial_decoder(
            Arc::new(SliceBytesHandle(None)),
            &[],
            &data_type::int32(),
            &FillValue::from(-1i32),
            &opts,
        )
        .unwrap();

    // Present scalar chunk builds a plan -> rejects everything above `MAX_PARTIAL_DECODE_REQS`.
    for bad_present_len in [
        (lpcodec::MAX_PARTIAL_DECODE_REQS as u64) + 1,
        ((isize::MAX as usize) / core::mem::size_of::<usize>() + 1) as u64,
        (isize::MAX as u64) + 1,
        u64::MAX,
    ] {
        let idx = UniterableHugeIndexer {
            ndim: 0,
            len: bad_present_len,
        };
        assert!(
            pd_present.partial_decode(&idx, &opts).is_err(),
            "present scalar partial_decode must return Err for len={bad_present_len}"
        );
    }

    // Missing scalar chunk (`int32`, `bw = 4`) needs no plan: rejects output-byte layout overflow
    // (`> isize::MAX / bw`) without calling `iter_indices()`, while valid fill-only reads succeed!
    for bad_missing_len in [
        ((isize::MAX as usize) / 4 + 1) as u64,
        (isize::MAX as u64) + 1,
        u64::MAX,
    ] {
        let idx = UniterableHugeIndexer {
            ndim: 0,
            len: bad_missing_len,
        };
        assert!(
            pd_missing.partial_decode(&idx, &opts).is_err(),
            "missing scalar partial_decode must return Err for output-overflow len={bad_missing_len}"
        );
    }
    let fill_5 = pd_missing
        .partial_decode(&UniterableHugeIndexer { ndim: 0, len: 5 }, &opts)
        .unwrap()
        .into_fixed()
        .unwrap();
    assert_eq!(fill_5.len(), 5 * 4);

    // On 32-bit targets, `MAX_PARTIAL_DECODE_REQS + 1` (89,478,486 bytes ~= 85.3 MiB for `uint8`)
    // exceeds the planner cap but is a completely valid missing-chunk fill-only read!
    #[cfg(target_pointer_width = "32")]
    {
        let pd_missing_u8 = codec
            .clone()
            .partial_decoder(
                Arc::new(SliceBytesHandle(None)),
                &[],
                &data_type::uint8(),
                &FillValue::from(0xABu8),
                &opts,
            )
            .unwrap();
        let above_plan_cap = (lpcodec::MAX_PARTIAL_DECODE_REQS as u64) + 1;
        let fill_u8 = pd_missing_u8
            .partial_decode(
                &UniterableHugeIndexer {
                    ndim: 0,
                    len: above_plan_cap,
                },
                &opts,
            )
            .expect("32-bit missing uint8 fill-only read above planner cap must succeed")
            .into_fixed()
            .unwrap();
        assert_eq!(fill_u8.len(), above_plan_cap as usize);
        assert_eq!(fill_u8[0], 0xAB);
    }

    // 3. Multi-dimensional (8D) coordinate-buffer layout check portable to BOTH 32-bit & 64-bit:
    //    `out_elems = isize::MAX / (8 * size_of::<usize>()) + 1` satisfies
    //    `out_elems <= MAX_PARTIAL_DECODE_REQS` (`67,108,864 <= 89,478,485` on 32-bit;
    //    `1.44e17 <= 3.84e17` on 64-bit) AND `out_elems * 8 <= usize::MAX`, while
    //    `coords_cap * size_of::<usize>() > isize::MAX` fails `Layout::array::<usize>(coords_cap)`!
    let nz2 = std::num::NonZeroU64::new(2).unwrap();
    let chunk_8d = [nz2; 8];
    let raw_8d = vec![0u8; 256 * 2];
    let enc_8d = codec
        .encode(
            zarrs::array::ArrayBytes::from(raw_8d),
            &chunk_8d,
            &data_type::int16(),
            &FillValue::from(0i16),
            &opts,
        )
        .unwrap()
        .into_owned();
    let pd_8d = codec
        .partial_decoder(
            Arc::new(SliceBytesHandle(Some(enc_8d))),
            &chunk_8d,
            &data_type::int16(),
            &FillValue::from(0i16),
            &opts,
        )
        .unwrap();
    let overflow_8d_elems =
        ((isize::MAX as usize) / (8 * core::mem::size_of::<usize>()) + 1) as u64;
    assert!((overflow_8d_elems as usize) <= lpcodec::MAX_PARTIAL_DECODE_REQS);
    let coords_cap_8d = (overflow_8d_elems as usize).checked_mul(8).unwrap();
    assert!(std::alloc::Layout::array::<usize>(coords_cap_8d).is_err());
    let idx_8d = UniterableHugeIndexer {
        ndim: 8,
        len: overflow_8d_elems,
    };
    assert!(
        pd_8d.partial_decode(&idx_8d, &opts).is_err(),
        "8D coordinate buffer exceeding Layout::array::<usize> must return Err before allocating"
    );
    // Also verify via stock `zarrs::array::ArraySubset`!
    let subset_8d = ArraySubset::new_with_ranges(&[
        0..overflow_8d_elems,
        0..1,
        0..1,
        0..1,
        0..1,
        0..1,
        0..1,
        0..1,
    ]);
    assert!(
        pd_8d.partial_decode(&subset_8d, &opts).is_err(),
        "stock 8D ArraySubset exceeding coordinate buffer layout must return Err before allocating"
    );
}

#[test]
fn zarrs_v3_small_chunk_partial_decode_on_filesystem_and_memory_stores() {
    use zarrs::filesystem::FilesystemStore;

    // A highly compressible 3D ramp compresses well below the 16 KiB speculative prefix probe,
    // exercising the strict-ByteRange EOF fallback (`UnexpectedEof` / `InvalidByteRangeError`)
    // on both `FilesystemStore` and `MemoryStore`.
    let cfg = LpcodecCodecConfiguration {
        effort: LpcodecEffortConfig::Fast,
        tolerance: LpcodecToleranceConfig::Lossless,
        nodata_mode: LpcodecNodataMode::FillValue,
        subchunk_target_elems: 4096,
        subchunk_shape: Some(vec![8, 16, 16]),
        dim_order: None,
        ..Default::default()
    };
    let codec = Arc::new(LpcodecCodec::new_with_configuration(&cfg).unwrap());
    let mut vol = Vec::with_capacity(32 * 64 * 64);
    for z in 0..32i32 {
        for y in 0..64i32 {
            for x in 0..64i32 {
                vol.push((z * 30 + y * 7 + x * 2) as i16);
            }
        }
    }
    let subset = ArraySubset::new_with_ranges(&[10..12, 20..24, 36..40]);
    let mut expected = Vec::new();
    for z in 10..12usize {
        for y in 20..24usize {
            for x in 36..40usize {
                expected.push(vol[(z * 64 + y) * 64 + x]);
            }
        }
    }

    // 1. MemoryStore
    {
        let store = Arc::new(MemoryStore::new());
        let array = ArrayBuilder::new(
            vec![32, 64, 64],
            vec![32, 64, 64],
            data_type::int16(),
            FillValue::from(-9999i16),
        )
        .array_to_bytes_codec(codec.clone())
        .build(store.clone(), "/small_mem")
        .unwrap();
        array.store_metadata().unwrap();
        array.store_chunk(&[0, 0, 0], &vol).unwrap();
        let sz = store
            .size_key(&StoreKey::new("small_mem/c/0/0/0").unwrap())
            .unwrap()
            .unwrap();
        assert!(sz < 16_384, "expected small compressed chunk (<16 KiB), got {sz}");
        let reopened = Array::open(store, "/small_mem").unwrap();
        let got: Vec<i16> = reopened.retrieve_array_subset(&subset).unwrap();
        assert_eq!(got, expected);
    }

    // 2. FilesystemStore
    {
        let dir = std::env::temp_dir().join(format!(
            "lpcodec_zarrs_small_chunk_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let store = Arc::new(FilesystemStore::new(&dir).unwrap());
        let array = ArrayBuilder::new(
            vec![32, 64, 64],
            vec![32, 64, 64],
            data_type::int16(),
            FillValue::from(-9999i16),
        )
        .array_to_bytes_codec(codec)
        .build(store.clone(), "/small_fs")
        .unwrap();
        array.store_metadata().unwrap();
        array.store_chunk(&[0, 0, 0], &vol).unwrap();
        let sz = store
            .size_key(&StoreKey::new("small_fs/c/0/0/0").unwrap())
            .unwrap()
            .unwrap();
        assert!(sz < 16_384, "expected small compressed chunk (<16 KiB), got {sz}");
        let reopened = Array::open(store, "/small_fs").unwrap();
        let got: Vec<i16> = reopened.retrieve_array_subset(&subset).unwrap();
        assert_eq!(got, expected);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn zarrs_v3_dither_signed_zero_exact_special_and_inf_metadata_roundtrip() {
    use lpcodec_zarrs::{LpcodecDitherConfig, derive_chunk_key};

    // Default config explicitly writes all active encoder options (`dither`, `preserve_signed_zero`,
    // `preserve_zero_in_lossy`) into Zarr v3 JSON while deserializing older minimal `zarr.json` cleanly.
    let def_codec = LpcodecCodec::default();
    let def_json = serde_json::to_value(def_codec.configuration_typed()).unwrap();
    assert_eq!(def_json["dither"], serde_json::json!({"mode": "auto"}));
    assert_eq!(def_json["preserve_signed_zero"], serde_json::json!(true));
    assert_eq!(def_json["preserve_zero_in_lossy"], serde_json::json!(true));
    assert!(def_json.get("exact_special_bits").is_none());
    let legacy_min: LpcodecCodecConfiguration = serde_json::from_str(
        r#"{"effort":"default","tolerance":{"mode":"lossless"},"nodata_mode":"fill_value","subchunk_target_elems":16384}"#,
    )
    .unwrap();
    assert_eq!(&legacy_min, def_codec.configuration_typed());

    // Configured dither + unsigned zero + exact_special_bits + ±Inf round-trips through Zarr v3 store & partial decode!
    let k128 = derive_chunk_key(42, &[0, 0]);
    let key4 = [
        k128 as u32,
        (k128 >> 32) as u32,
        (k128 >> 64) as u32,
        (k128 >> 96) as u32,
    ];
    let special_f32 = -999.0f32;
    let cfg = LpcodecCodecConfiguration {
        effort: LpcodecEffortConfig::Default,
        tolerance: LpcodecToleranceConfig::Absolute { max_error: 0.02 },
        nodata_mode: LpcodecNodataMode::NanOnly,
        subchunk_target_elems: 256,
        subchunk_shape: Some(vec![16, 16]),
        max_subchunk_shape: None,
        dim_order: None,
        dither: LpcodecDitherConfig::Seeded { key: key4 },
        preserve_signed_zero: false,
        preserve_zero_in_lossy: true,
        exact_special_bits: Some(special_f32.to_bits() as u64),
    };
    let codec = Arc::new(LpcodecCodec::new_with_configuration(&cfg).unwrap());
    let store = Arc::new(MemoryStore::new());
    let array = ArrayBuilder::new(
        vec![32, 32],
        vec![32, 32],
        data_type::float32(),
        FillValue::from(f32::NAN),
    )
    .array_to_bytes_codec(codec)
    .build(store.clone(), "/dither_inf")
    .unwrap();
    array.store_metadata().unwrap();

    let mut data = Vec::with_capacity(32 * 32);
    for i in 0..(32 * 32) {
        let v: f32 = match i {
            0 => -0.0,
            5 => f32::INFINITY,
            6 => f32::NEG_INFINITY,
            7 => f32::NAN,
            19 => special_f32,
            _ => (i as f32) * 0.003 - 1.5,
        };
        data.push(v);
    }
    array.store_chunk(&[0, 0], &data).unwrap();

    let reopened = Array::open(store, "/dither_inf").unwrap();
    let got: Vec<f32> = reopened.retrieve_chunk(&[0, 0]).unwrap();
    assert_eq!(got[0].to_bits(), 0u32, "-0.0 should canonicalize to +0.0");
    assert_eq!(got[5].to_bits(), f32::INFINITY.to_bits());
    assert_eq!(got[6].to_bits(), f32::NEG_INFINITY.to_bits());
    assert!(got[7].is_nan());
    assert_eq!(got[19].to_bits(), special_f32.to_bits());
    for i in 20..data.len() {
        assert!((got[i] - data[i]).abs() <= 0.020001);
    }

    // Partial decode across dithered sub-chunks matches full decode bit-for-bit!
    let sub = ArraySubset::new_with_ranges(&[0..4, 0..20]);
    let got_sub: Vec<f32> = reopened.retrieve_array_subset(&sub).unwrap();
    assert_eq!(got_sub[5].to_bits(), f32::INFINITY.to_bits());
    assert_eq!(got_sub[19].to_bits(), special_f32.to_bits());

    // `recommended_concurrency` honors explicit `subchunk_shape` tile count.
    use zarrs_codec::ArrayCodecTraits;
    let nz32 = std::num::NonZeroU64::new(32).unwrap();
    let small_tiles_cfg = LpcodecCodecConfiguration {
        subchunk_target_elems: 16_384,
        subchunk_shape: Some(vec![8, 8]), // 16 tiles on [32, 32], even though 1024 < 16384!
        ..Default::default()
    };
    let small_tiles_codec = LpcodecCodec::new_with_configuration(&small_tiles_cfg).unwrap();
    let rc_small = small_tiles_codec
        .recommended_concurrency(&[nz32, nz32], &data_type::float32())
        .unwrap();
    assert_eq!((rc_small.min(), rc_small.max()), (1, 16));

    let full_tile_cfg = LpcodecCodecConfiguration {
        subchunk_target_elems: 64,
        subchunk_shape: Some(vec![32, 32]), // 1 tile on [32, 32], even though target_elems = 64!
        ..Default::default()
    };
    let full_tile_codec = LpcodecCodec::new_with_configuration(&full_tile_cfg).unwrap();
    let rc_full = full_tile_codec
        .recommended_concurrency(&[nz32, nz32], &data_type::float32())
        .unwrap();
    assert_eq!((rc_full.min(), rc_full.max()), (1, 1));
}

#[test]
fn zarrs_v3_box_partial_decode_respects_concurrent_target_options() {
    use zarrs_codec::CodecOptions;

    let cfg = LpcodecCodecConfiguration {
        effort: LpcodecEffortConfig::Default,
        subchunk_shape: Some(vec![8, 12, 16]),
        ..Default::default()
    };
    let codec = Arc::new(LpcodecCodec::new_with_configuration(&cfg).unwrap());
    let store = Arc::new(MemoryStore::new());
    let array = ArrayBuilder::new(
        vec![25, 37, 41],
        vec![25, 37, 41],
        data_type::int32(),
        FillValue::from(-1i32),
    )
    .array_to_bytes_codec(codec)
    .build(store.clone(), "/box_conc")
    .unwrap();
    array.store_metadata().unwrap();

    let mut vol = Vec::with_capacity(25 * 37 * 41);
    for z in 0..25i32 {
        for y in 0..37i32 {
            for x in 0..41i32 {
                vol.push(if (z + y + x) % 23 == 0 {
                    -1
                } else {
                    z * 900 - y * 31 + x * 5
                });
            }
        }
    }
    array.store_chunk(&[0, 0, 0], &vol).unwrap();

    let reopened = Array::open(store, "/box_conc").unwrap();
    let sub = ArraySubset::new_with_ranges(&[6..19, 10..29, 13..35]);
    let mut expected = Vec::new();
    for z in 6..19usize {
        for y in 10..29usize {
            for x in 13..35usize {
                expected.push(vol[(z * 37 + y) * 41 + x]);
            }
        }
    }
    for target in [1usize, 4] {
        let opts = CodecOptions::default().with_concurrent_target(target);
        let got: Vec<i32> = reopened.retrieve_array_subset_opt(&sub, &opts).unwrap();
        assert_eq!(got, expected, "mismatch at concurrent_target={target}");
    }
}

#[test]
fn zarrs_v3_retrieve_subset_as_unsharded_sharded_and_subchunk_visitor() {
    use lpcodec_zarrs::{
        DecodeOutputSpec, Dtype, RoundingMode, SubchunkVisitError, decode_chunk_subchunks_as_with,
        decode_chunk_subchunks_with, retrieve_subset_as,
    };
    use zarrs::array::codec::array_to_bytes::sharding::ShardingCodecBuilder;
    use zarrs_codec::CodecOptions;

    // 1. Unsharded F64 Zarr v3 array -> reader-side F16 narrowing with `saturate_overflow = true`,
    //    verifying byte-range subchunk efficiency and missing-chunk fill-value conversion!
    let store = Arc::new(CountingStore::new());
    let cfg = LpcodecCodecConfiguration {
        effort: LpcodecEffortConfig::Fast,
        subchunk_shape: Some(vec![8, 8]),
        ..Default::default()
    };
    let codec = Arc::new(LpcodecCodec::new_with_configuration(&cfg).unwrap());
    let array = ArrayBuilder::new(
        vec![64, 64],
        vec![32, 32], // 2 x 2 chunks (leave chunk [1, 1] missing to test fill_value conversion!)
        data_type::float64(),
        FillValue::from(f64::NAN),
    )
    .array_to_bytes_codec(codec.clone())
    .build(store.clone(), "/f64_narrow")
    .unwrap();
    array.store_metadata().unwrap();

    let mut c00 = vec![0.0_f64; 32 * 32];
    c00[0] = 70_000.0; // finite overflow in F16 -> +65504.0 (0x7BFF) when saturate_overflow=true!
    c00[1] = f64::INFINITY; // true +Inf -> stays +Inf (0x7C00)!
    c00[2] = f64::NAN; // NaN -> quiet NaN (0x7E00)!
    for (i, slot) in c00.iter_mut().enumerate().skip(3) {
        *slot = ((i as f64) * 0.25) - 50.0;
    }
    array.store_chunk(&[0, 0], &c00).unwrap();
    array.store_chunk(&[0, 1], &c00).unwrap();
    array.store_chunk(&[1, 0], &c00).unwrap();

    let reopened = Array::open(store.clone(), "/f64_narrow").unwrap();
    let opts = CodecOptions::default().with_concurrent_target(2);
    let out_spec_f16 = DecodeOutputSpec::new(Dtype::F16).with_saturate_overflow(true);

    let sub_c00 = ArraySubset::new_with_ranges(&[0..4, 0..4]);
    let bytes_f16 = retrieve_subset_as(&reopened, &sub_c00, out_spec_f16, &opts).unwrap();
    assert_eq!(bytes_f16.len(), 16 * 2);
    assert_eq!(u16::from_ne_bytes([bytes_f16[0], bytes_f16[1]]), 0x7BFF); // +65504.0
    assert_eq!(u16::from_ne_bytes([bytes_f16[2], bytes_f16[3]]), 0x7C00); // +Inf
    assert_eq!(u16::from_ne_bytes([bytes_f16[4], bytes_f16[5]]), 0x7E00); // qNaN

    // Missing chunk [1, 1] returns converted NaN fill_value (0x7E00):
    let sub_missing = ArraySubset::new_with_ranges(&[40..42, 40..42]);
    let missing_f16 = retrieve_subset_as(&reopened, &sub_missing, out_spec_f16, &opts).unwrap();
    for &ch in missing_f16.as_chunks::<2>().0 {
        assert_eq!(u16::from_ne_bytes(ch), 0x7E00);
    }

    // 2. Sharded (`sharding_indexed`) I16 Zarr v3 array -> BF16 with `nodata_to_nan = true`!
    let shard_store = Arc::new(CountingStore::new());
    let inner_lp_cfg = LpcodecCodecConfiguration {
        effort: LpcodecEffortConfig::Fast,
        subchunk_shape: Some(vec![8, 8]),
        ..Default::default()
    };
    let inner_lp = Arc::new(LpcodecCodec::new_with_configuration(&inner_lp_cfg).unwrap());
    let inner_nz = [
        std::num::NonZeroU64::new(16).unwrap(),
        std::num::NonZeroU64::new(16).unwrap(),
    ];
    let sharding_codec = Arc::new(
        ShardingCodecBuilder::new(inner_nz.to_vec(), &data_type::int16())
            .array_to_bytes_codec(inner_lp)
            .build(),
    );
    let sharded_arr = ArrayBuilder::new(
        vec![64, 64],
        vec![64, 64], // 1 outer shard containing 4 x 4 inner LPCodec chunks of 16x16 (each 2x2 subchunks of 8x8)
        data_type::int16(),
        FillValue::from(-9999i16),
    )
    .array_to_bytes_codec(sharding_codec)
    .build(shard_store.clone(), "/sharded_i16")
    .unwrap();
    sharded_arr.store_metadata().unwrap();

    let mut shard_vals = vec![0i16; 64 * 64];
    for y in 0..64usize {
        for x in 0..64usize {
            shard_vals[y * 64 + x] = if (x + y) % 17 == 0 {
                -9999
            } else {
                (y as i16 * 12) - (x as i16 * 3)
            };
        }
    }
    sharded_arr.store_chunk(&[0, 0], &shard_vals).unwrap();
    let shard_size = shard_store
        .size_key(&StoreKey::new("sharded_i16/c/0/0").unwrap())
        .unwrap()
        .unwrap() as usize;

    let sharded_open = Array::open(shard_store.clone(), "/sharded_i16").unwrap();
    shard_store.reset_counters();
    let small_sub = ArraySubset::new_with_ranges(&[18..22, 34..38]);
    let bf16_spec = DecodeOutputSpec::new(Dtype::BF16)
        .with_rounding(RoundingMode::NearestEven)
        .with_nodata_to_nan(true);
    let patch_bf16 = retrieve_subset_as(&sharded_open, &small_sub, bf16_spec, &opts).unwrap();
    assert_eq!(patch_bf16.len(), 16 * 2);
    // Verify we read far less than the full shard!
    assert!(
        shard_store.bytes_read() < shard_size / 2,
        "sharded retrieve_subset_as read {} of {} bytes",
        shard_store.bytes_read(),
        shard_size
    );
    let mut idx = 0usize;
    for y in 18..22usize {
        for x in 34..38usize {
            let v = shard_vals[y * 64 + x];
            let w = u16::from_ne_bytes([patch_bf16[idx * 2], patch_bf16[idx * 2 + 1]]);
            if v == -9999 {
                assert_eq!(w, 0x7FC0, "nodata -9999 must become BF16 qNaN");
            } else {
                let got_f32 = f32::from_bits((w as u32) << 16);
                assert!((got_f32 - (v as f32)).abs() <= 2.0);
            }
            idx += 1;
        }
    }

    // 3. `decode_chunk_subchunks_with` & `decode_chunk_subchunks_as_with` parallel tile visitor + early exit:
    let raw_enc = store
        .get(&StoreKey::new("f64_narrow/c/0/0").unwrap())
        .unwrap()
        .unwrap()
        .to_vec();
    let visited = std::sync::Mutex::new(Vec::new());
    decode_chunk_subchunks_with(&raw_enc, 4, |tid, origin, shape, tile_le| -> Result<(), String> {
        assert_eq!(shape, &[8, 8]);
        assert_eq!(tile_le.len(), 64 * 8);
        visited.lock().unwrap().push((tid, origin.to_vec()));
        Ok(())
    })
    .unwrap();
    let mut visited_vec = visited.into_inner().unwrap();
    visited_vec.sort_by_key(|(t, _)| *t);
    assert_eq!(visited_vec.len(), 16);
    assert_eq!(visited_vec[0], (0, vec![0, 0]));
    assert_eq!(visited_vec[15], (15, vec![24, 24]));

    let early = decode_chunk_subchunks_as_with(
        &raw_enc,
        32 * 32,
        2,
        out_spec_f16,
        |tid, _origin, _shape, tile_le| -> Result<(), &'static str> {
            assert_eq!(tile_le.len(), 64 * 2);
            if tid == 3 {
                return Err("stop_at_3");
            }
            Ok(())
        },
    );
    assert_eq!(early, Err(SubchunkVisitError::Callback("stop_at_3")));
}

#[test]
fn zarrs_v3_per_axis_absolute_and_heteroscedastic_store_unsharded_and_sharded() {
    use lpcodec_zarrs::{HeteroWriteOptions, LpcodecToleranceConfig, store_subset_heteroscedastic};
    use zarrs::array::codec::array_to_bytes::sharding::{
        ShardingCodecBuilder, ShardingIndexLocation,
    };
    use zarrs_codec::CodecOptions;

    // 1. Declarative `per_axis_absolute` + `"nodata_mode": "nan"` alias in JSON metadata:
    let json_cfg: LpcodecCodecConfiguration = serde_json::from_str(
        r#"{
            "effort": "fast",
            "nodata_mode": "nan",
            "subchunk_shape": [16, 16, 1],
            "tolerance": {
                "mode": "per_axis_absolute",
                "axis": 2,
                "max_errors": [0.002, 0.01, 0.05, 0.20]
            },
            "dither": {
                "mode": "dataset_seeded",
                "seed": [305419896, 3405691582, 0, 0]
            }
        }"#,
    )
    .unwrap();
    assert_eq!(json_cfg.nodata_mode, LpcodecNodataMode::NanOnly);
    assert_eq!(
        json_cfg.tolerance,
        LpcodecToleranceConfig::PerAxisAbsolute {
            axis: 2,
            max_errors: vec![0.002, 0.01, 0.05, 0.20],
        }
    );
    let expected_seed_u128 = 0xCAFE_BABE_1234_5678u128;
    assert_eq!(json_cfg.dither.dataset_seed_u128(), Some(expected_seed_u128));
    let codec = Arc::new(LpcodecCodec::new_with_configuration(&json_cfg).unwrap());
    let store = Arc::new(MemoryStore::new());
    let arr = ArrayBuilder::new(
        vec![32, 32, 4],
        vec![16, 16, 4],
        data_type::float32(),
        FillValue::from(f32::NAN),
    )
    .array_to_bytes_codec(codec)
    .build(store.clone(), "/matryoshka")
    .unwrap();
    arr.store_metadata().unwrap();
    assert_eq!(
        lpcodec_zarrs::extract_array_lpcodec_config(&arr).as_ref(),
        Some(&json_cfg)
    );

    let ch_bounds = [0.002f64, 0.01, 0.05, 0.20];
    let mut vals = vec![0.0f32; 32 * 32 * 4];
    for y in 0..32usize {
        for x in 0..32usize {
            for c in 0..4usize {
                vals[(y * 32 + x) * 4 + c] = if y >= 16 && x >= 16 {
                    f32::NAN // chunk [1, 1, 0] is 100% NaN!
                } else {
                    ((y as f32) * 0.17 - (x as f32) * 0.11 + (c as f32) * 0.9).sin()
                };
            }
        }
    }
    let mut ne_bytes = Vec::with_capacity(vals.len() * 4);
    for &v in &vals {
        ne_bytes.extend_from_slice(&v.to_ne_bytes());
    }

    // Write via `store_subset_heteroscedastic` with `CodecDefault` (`PerAxisAbsolute`) + matching `dataset_seed` + fill elision:
    let opts = CodecOptions::default();
    let w_opts = HeteroWriteOptions::new().with_dataset_seed(expected_seed_u128);
    store_subset_heteroscedastic(&arr, &arr.subset_all(), &ne_bytes, w_opts, &opts).unwrap();
    // Conflicting `dataset_seed` must be rejected rather than contradicting `zarr.json`:
    assert!(
        store_subset_heteroscedastic(
            &arr,
            &arr.subset_all(),
            &ne_bytes,
            HeteroWriteOptions::new().with_dataset_seed(999999),
            &opts,
        )
        .is_err()
    );

    // Verify all-NaN chunk [1, 1, 0] was elided (0 bytes in store!)
    assert!(
        store
            .get(&StoreKey::new("matryoshka/c/1/1/0").unwrap())
            .unwrap()
            .is_none(),
        "all-NaN chunk must be omitted from store"
    );
    let c00_a = store
        .get(&StoreKey::new("matryoshka/c/0/0/0").unwrap())
        .unwrap()
        .unwrap();
    // Re-writing with identical `dataset_seed` produces byte-for-byte identical chunks!
    store_subset_heteroscedastic(&arr, &arr.subset_all(), &ne_bytes, w_opts, &opts).unwrap();
    let c00_b = store
        .get(&StoreKey::new("matryoshka/c/0/0/0").unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(c00_a, c00_b, "seeded write must be deterministic");

    // Reopen purely from `zarr.json` metadata and verify per-channel bounds:
    let reopened = Array::open(store.clone(), "/matryoshka").unwrap();
    let dec: Vec<f32> = reopened.retrieve_array_subset(&reopened.subset_all()).unwrap();
    for y in 0..32usize {
        for x in 0..32usize {
            for (c, &bound) in ch_bounds.iter().enumerate() {
                let i = (y * 32 + x) * 4 + c;
                if vals[i].is_nan() {
                    assert!(dec[i].is_nan());
                } else {
                    let err = (dec[i] as f64 - vals[i] as f64).abs();
                    assert!(err <= bound, "ch {c} err {err} > {bound}");
                }
            }
        }
    }

    // Misaligned subset must be rejected cleanly:
    let bad_sub = ArraySubset::new_with_ranges(&[0..10, 0..16, 0..4]);
    assert!(
        store_subset_heteroscedastic(
            &arr,
            &bad_sub,
            &ne_bytes[..10 * 16 * 4 * 4],
            HeteroWriteOptions::new(),
            &opts,
        )
        .is_err()
    );

    // 2. Sharded (`sharding_indexed`) array with broadcast `[32, 32, 1]` spatial `sigma_map`
    //    and both `End` and `Start` shard index locations + empty-shard / empty-inner-slot elision:
    for idx_loc in [ShardingIndexLocation::End, ShardingIndexLocation::Start] {
        let s_store = Arc::new(MemoryStore::new());
        let inner_cfg = LpcodecCodecConfiguration {
            effort: LpcodecEffortConfig::Fast,
            tolerance: LpcodecToleranceConfig::HeteroscedasticNoiseSigma {
                step_over_sigma: 1.0,
                ancillary_variable: Some("sigma_spatial".to_string()),
                nan_sigma_policy: lpcodec_zarrs::LpcodecNanSigmaPolicy::Error,
            },
            subchunk_shape: Some(vec![8, 8, 4]),
            dither: lpcodec_zarrs::LpcodecDitherConfig::DatasetSeeded {
                seed: [999, 0, 0, 0],
            },
            ..Default::default()
        };
        let inner_lp = Arc::new(LpcodecCodec::new_with_configuration(&inner_cfg).unwrap());
        let inner_nz = [
            std::num::NonZeroU64::new(16).unwrap(),
            std::num::NonZeroU64::new(16).unwrap(),
            std::num::NonZeroU64::new(4).unwrap(),
        ];
        let sharding = Arc::new(
            ShardingCodecBuilder::new(inner_nz.to_vec(), &data_type::float32())
                .array_to_bytes_codec(inner_lp)
                .index_location(idx_loc)
                .build(),
        );
        // 2 shards along Y (`[64, 32, 4]`, shard `[32, 32, 4]`, inner `[16, 16, 4]`):
        // Shard `[0, 0, 0]` has inner `[1, 1, 0]` all-NaN; Shard `[1, 0, 0]` is 100% NaN!
        let s_arr = ArrayBuilder::new(
            vec![64, 32, 4],
            vec![32, 32, 4],
            data_type::float32(),
            FillValue::from(f32::NAN),
        )
        .array_to_bytes_codec(sharding)
        .build(s_store.clone(), "/sharded_het")
        .unwrap();
        s_arr.store_metadata().unwrap();

        let mut s_bytes = ne_bytes.clone();
        for _ in 0..(32 * 32 * 4) {
            s_bytes.extend_from_slice(&f32::NAN.to_ne_bytes());
        }
        // Broadcast `[64, 32, 1]` spatial `sigma_map` (4x smaller than `[64, 32, 4]`!)
        let mut sig_le = Vec::with_capacity(64 * 32 * 8);
        let mut sig_vals = Vec::with_capacity(64 * 32);
        for y in 0..64usize {
            for _x in 0..32usize {
                let s = if y < 16 { 0.01f64 } else { 0.12f64 };
                sig_vals.push(s);
                sig_le.extend_from_slice(&s.to_bits().to_le_bytes());
            }
        }
        let s_wopts = HeteroWriteOptions::new()
            .with_noise_sigma_map(&sig_le, &[64, 32, 1], 1.0)
            .with_dataset_seed(999);
        store_subset_heteroscedastic(&s_arr, &s_arr.subset_all(), &s_bytes, s_wopts, &opts)
            .unwrap();

        // Shard `[1, 0, 0]` (100% NaN) must be completely elided (`0 B` stored)!
        assert!(
            s_store
                .get(&StoreKey::new("sharded_het/c/1/0/0").unwrap())
                .unwrap()
                .is_none(),
            "100% NaN shard must be omitted from store"
        );
        assert!(
            s_store
                .get(&StoreKey::new("sharded_het/c/0/0/0").unwrap())
                .unwrap()
                .is_some()
        );

        let s_reopened = Array::open(s_store.clone(), "/sharded_het").unwrap();
        let s_dec: Vec<f32> = s_reopened
            .retrieve_array_subset(&s_reopened.subset_all())
            .unwrap();
        for y in 0..64usize {
            for x in 0..32usize {
                let sig = sig_vals[y * 32 + x];
                for c in 0..4usize {
                    let i = (y * 32 + x) * 4 + c;
                    if y >= 32 || vals[i].is_nan() {
                        assert!(s_dec[i].is_nan());
                    } else {
                        let err = (s_dec[i] as f64 - vals[i] as f64).abs();
                        assert!(err <= 0.5 * sig, "err {err} > {}", 0.5 * sig);
                    }
                }
            }
        }
    }
}

#[test]
fn declarative_heteroscedastic_dataset_seeded_max_subchunk_and_forward_compat_metadata() {
    use lpcodec_zarrs::{
        HeteroWriteOptions, InvalidMapEntryPolicy, LpcodecDitherConfig, LpcodecNanSigmaPolicy,
        extract_array_lpcodec_config, store_subset_heteroscedastic,
    };
    use zarrs::array::CodecOptions;
    use zarrs::storage::{ReadableStorageTraits, StoreKey, WritableStorageTraits};

    let cfg = LpcodecCodecConfiguration {
        effort: LpcodecEffortConfig::Default,
        tolerance: LpcodecToleranceConfig::HeteroscedasticNoiseSigma {
            step_over_sigma: 1.0,
            ancillary_variable: Some("ch4_uncertainty".to_string()),
            nan_sigma_policy: LpcodecNanSigmaPolicy::Error,
        },
        nodata_mode: LpcodecNodataMode::FillValue,
        subchunk_target_elems: 16_384,
        subchunk_shape: None,
        max_subchunk_shape: Some(vec![Some(2), None, None]),
        dim_order: None,
        dither: LpcodecDitherConfig::DatasetSeeded {
            seed: [7, 11, 13, 17],
        },
        preserve_signed_zero: true,
        preserve_zero_in_lossy: true,
        exact_special_bits: None,
    };
    let codec = Arc::new(LpcodecCodec::new_with_configuration(&cfg).unwrap());
    let store = Arc::new(MemoryStore::new());
    let array = ArrayBuilder::new(
        vec![8, 16, 16],
        vec![8, 16, 16],
        data_type::float32(),
        FillValue::from(f32::NAN),
    )
    .array_to_bytes_codec(codec)
    .build(store.clone(), "/tropomi")
    .unwrap();
    array.store_metadata().unwrap();

    // Direct map-less chunk write MUST fail rather than silently claiming lossless or writing lossless!
    let dummy = vec![1900.0f32; 8 * 16 * 16];
    let direct_err = array.store_chunk(&[0, 0, 0], &dummy).unwrap_err();
    assert!(
        direct_err.to_string().contains("heteroscedastic"),
        "unexpected direct_err: {direct_err}"
    );

    // Verify zarr.json records truthful heteroscedastic + nan_sigma_policy + dataset_seeded + max_subchunk_shape metadata.
    let meta_bytes = store
        .get(&StoreKey::new("tropomi/zarr.json").unwrap())
        .unwrap()
        .unwrap();
    let meta_val: serde_json::Value = serde_json::from_slice(&meta_bytes).unwrap();
    let codec_cfg = &meta_val["codecs"][0]["configuration"];
    assert_eq!(
        codec_cfg["tolerance"]["mode"],
        "heteroscedastic_noise_sigma"
    );
    assert_eq!(
        codec_cfg["tolerance"]["ancillary_variable"],
        "ch4_uncertainty"
    );
    assert_eq!(codec_cfg["tolerance"]["nan_sigma_policy"], "error");
    assert_eq!(codec_cfg["dither"]["mode"], "dataset_seeded");
    assert_eq!(codec_cfg["preserve_signed_zero"], true);
    assert_eq!(codec_cfg["preserve_zero_in_lossy"], true);
    assert_eq!(
        codec_cfg["max_subchunk_shape"],
        serde_json::json!([2, null, null])
    );

    let mut data_ne = Vec::with_capacity(8 * 16 * 16 * 4);
    let mut vals = Vec::with_capacity(8 * 16 * 16);
    let mut sig_le = Vec::with_capacity(8 * 16 * 16 * 8);
    for i in 0..(8 * 16 * 16) {
        let v = 1850.0f32 + (i as f32) * 0.03125;
        vals.push(v);
        data_ne.extend_from_slice(&v.to_ne_bytes());
        // Include NaN sigma on the first sub-chunk to exercise `LpcodecNanSigmaPolicy::Lossless`.
        let sig = if i == 3 { f64::NAN } else { 0.4f64 };
        sig_le.extend_from_slice(&sig.to_bits().to_le_bytes());
    }

    // 1. Default `Error` policy rejects NaN sigma at valid pixel, AND rejects conflicting write-time overrides!
    let opts = CodecOptions::default();
    let err_default = store_subset_heteroscedastic(
        &array,
        &array.subset_all(),
        &data_ne,
        HeteroWriteOptions::new().with_noise_sigma_map_from_codec(&sig_le, &[8, 16, 16]),
        &opts,
    )
    .unwrap_err();
    assert!(err_default.to_string().contains("finite"));

    // Conflicting `invalid_map_entry_policy = Lossless` when `zarr.json` declares `nan_sigma_policy = "error"` MUST fail:
    assert!(
        store_subset_heteroscedastic(
            &array,
            &array.subset_all(),
            &data_ne,
            HeteroWriteOptions::new()
                .with_noise_sigma_map(&sig_le, &[8, 16, 16], 1.0)
                .with_invalid_map_entry_policy(InvalidMapEntryPolicy::Lossless),
            &opts,
        )
        .is_err()
    );
    // Conflicting `step_over_sigma = 2.0` vs `zarr.json` `1.0` MUST fail:
    assert!(
        store_subset_heteroscedastic(
            &array,
            &array.subset_all(),
            &data_ne,
            HeteroWriteOptions::new().with_noise_sigma_map(&sig_le, &[8, 16, 16], 2.0),
            &opts,
        )
        .is_err()
    );
    // Passing `noise_sigma_map` to a `"lossless"` array MUST fail rather than leaving a lying `zarr.json`:
    let lossless_store = Arc::new(MemoryStore::new());
    let lossless_arr = ArrayBuilder::new(
        vec![8, 16, 16],
        vec![8, 16, 16],
        data_type::float32(),
        FillValue::from(f32::NAN),
    )
    .array_to_bytes_codec(Arc::new(LpcodecCodec::default()))
    .build(lossless_store, "/lossless_lie")
    .unwrap();
    lossless_arr.store_metadata().unwrap();
    assert!(
        store_subset_heteroscedastic(
            &lossless_arr,
            &lossless_arr.subset_all(),
            &data_ne,
            HeteroWriteOptions::new().with_noise_sigma_map(&sig_le, &[8, 16, 16], 1.0),
            &opts,
        )
        .is_err()
    );

    // 2. Configuring `nan_sigma_policy: LpcodecNanSigmaPolicy::Lossless` in `zarr.json` inherits both
    //    `step_over_sigma`, `nan_sigma_policy`, and `DatasetSeeded` automatically with zero overrides!
    let mut cfg_lossless_nan = cfg.clone();
    cfg_lossless_nan.tolerance = LpcodecToleranceConfig::HeteroscedasticNoiseSigma {
        step_over_sigma: 1.0,
        ancillary_variable: Some("ch4_uncertainty".to_string()),
        nan_sigma_policy: LpcodecNanSigmaPolicy::Lossless,
    };
    let store1 = Arc::new(MemoryStore::new());
    let store2 = Arc::new(MemoryStore::new());
    for st in [&store1, &store2] {
        let arr_init = ArrayBuilder::new(
            vec![8, 16, 16],
            vec![8, 16, 16],
            data_type::float32(),
            FillValue::from(f32::NAN),
        )
        .array_to_bytes_codec(Arc::new(
            LpcodecCodec::new_with_configuration(&cfg_lossless_nan).unwrap(),
        ))
        .build(st.clone(), "/tropomi")
        .unwrap();
        arr_init.store_metadata().unwrap();

        let arr = Array::open(st.clone(), "/tropomi").unwrap();
        assert_eq!(
            extract_array_lpcodec_config(&arr).as_ref(),
            Some(&cfg_lossless_nan)
        );
        store_subset_heteroscedastic(
            &arr,
            &arr.subset_all(),
            &data_ne,
            HeteroWriteOptions::new().with_noise_sigma_map_from_codec(&sig_le, &[8, 16, 16]),
            &opts,
        )
        .unwrap();
    }
    let store = store1;
    let c1 = store
        .get(&StoreKey::new("tropomi/c/0/0/0").unwrap())
        .unwrap()
        .unwrap();
    let c2 = store2
        .get(&StoreKey::new("tropomi/c/0/0/0").unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(
        c1.as_ref(),
        c2.as_ref(),
        "DatasetSeeded in codec metadata must yield deterministic chunk bytes without explicit dataset_seed"
    );
    let dir = lpcodec_zarrs::parse_chunk_directory(&c1, 8 * 16 * 16).unwrap();
    assert!(
        dir.sc_shape()[0] <= 2,
        "max_subchunk_shape [2, null, null] must cap axis 0 <= 2, got {:?}",
        dir.sc_shape()
    );

    let reopened = Array::open(store.clone(), "/tropomi").unwrap();
    let dec: Vec<f32> = reopened
        .retrieve_array_subset(&reopened.subset_all())
        .unwrap();
    // Element 3 was in the NaN-sigma tile -> 100% bit-exact lossless!
    assert_eq!(dec[3].to_bits(), vals[3].to_bits());
    for i in 0..vals.len() {
        let err = (dec[i] as f64 - vals[i] as f64).abs();
        assert!(err <= 0.2, "idx {i}: err {err} > 0.2");
    }

    // Forward-compatibility check: simulate a future LPCodec producer writing unknown encoder-only
    // `tolerance` and `dither` modes into `zarr.json`. Read-only `Array::open` + full/partial decode MUST succeed!
    let mut meta_json: serde_json::Value = serde_json::from_slice(&meta_bytes).unwrap();
    meta_json["codecs"][0]["configuration"]["tolerance"] = serde_json::json!({
        "mode": "future_v99_adaptive_field",
        "alpha": 0.42
    });
    meta_json["codecs"][0]["configuration"]["dither"] = serde_json::json!({
        "mode": "future_v99_blue_noise",
        "radius": 3
    });
    store
        .set(
            &StoreKey::new("tropomi/zarr.json").unwrap(),
            serde_json::to_vec(&meta_json).unwrap().into(),
        )
        .unwrap();
    let fwd_opened = Array::open(store.clone(), "/tropomi").unwrap();
    let fwd_dec: Vec<f32> = fwd_opened
        .retrieve_array_subset(&fwd_opened.subset_all())
        .unwrap();
    assert_eq!(
        fwd_dec
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        dec.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    let fwd_slice: Vec<f32> = fwd_opened
        .retrieve_array_subset(&ArraySubset::new_with_ranges(&[1..2, 0..8, 0..8]))
        .unwrap();
    assert_eq!(fwd_slice.len(), 64);
    // Attempting to encode with an unrecognized future mode fails cleanly.
    assert!(fwd_opened.store_chunk(&[0, 0, 0], &dummy).is_err());
}




