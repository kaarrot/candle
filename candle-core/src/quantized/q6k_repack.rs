use super::k_quants::{BlockQ6K, BlockQ8K, GgmlType, QK_K};
use super::q8k_repack::quantize_lhs_f32_into;
use super::{as_t_slice, GgmlDType, QTensor};
use crate::{backend::BackendStorage, CpuStorage, DType, Result, Shape, Storage, Tensor};
use half::f16;
use rayon::prelude::*;
use std::cell::RefCell;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

const X8: usize = 8;
const Q6K_SCALE_SIZE: usize = QK_K / 16;
const Q6K_SCALES_X8: usize = Q6K_SCALE_SIZE * X8;
const Q6K_QL_X8: usize = QK_K / 2 * X8;
const Q6K_QH_X8: usize = QK_K / 4 * X8;
const Q6K_QL_GROUP: usize = 16;
const Q6K_QH_GROUP: usize = 8;
const MIN_PAR_X8_DECODE_GROUPS: usize = 128;
const MIN_PAR_X8_GROUPS: usize = 512;
const PAR_X8_DECODE_CHUNK_GROUPS: usize = 128;

thread_local! {
    static Q8_SCRATCH: RefCell<Vec<BlockQ8K>> = const { RefCell::new(Vec::new()) };
}

#[derive(Default)]
struct ProfileStat {
    calls: usize,
    total: Duration,
}

static PROFILE_ENABLED: OnceLock<bool> = OnceLock::new();
static PROFILE_STATS: OnceLock<Mutex<std::collections::HashMap<String, ProfileStat>>> =
    OnceLock::new();

fn profile_enabled() -> bool {
    *PROFILE_ENABLED.get_or_init(|| std::env::var_os("CANDLE_DECODE_PROFILE").is_some())
}

fn profile_add(key: String, elapsed: Duration) {
    if !profile_enabled() {
        return;
    }
    let mut stats = PROFILE_STATS
        .get_or_init(|| Mutex::new(std::collections::HashMap::new()))
        .lock()
        .expect("q6k repack profile mutex poisoned");
    let stat = stats.entry(key).or_default();
    stat.calls += 1;
    stat.total += elapsed;
}

pub(super) fn dump_profile() {
    if !profile_enabled() {
        return;
    }
    let Some(stats) = PROFILE_STATS.get() else {
        eprintln!("\nq6k repack profile: no samples");
        return;
    };
    let stats = stats.lock().expect("q6k repack profile mutex poisoned");
    let mut rows = stats
        .iter()
        .map(|(name, stat)| (name.as_str(), stat.calls, stat.total))
        .collect::<Vec<_>>();
    rows.sort_by_key(|(_, _, total)| std::cmp::Reverse(total.as_nanos()));
    eprintln!("\nq6k repack profile:");
    eprintln!(
        "{:>10} {:>7} {:>10} operation",
        "total_ms", "calls", "avg_ms"
    );
    for (name, calls, total) in rows {
        let total_ms = total.as_secs_f64() * 1_000.0;
        let avg_ms = total_ms / calls as f64;
        eprintln!("{total_ms:10.3} {calls:7} {avg_ms:10.3} {name}");
    }
}

#[derive(Clone, Debug)]
#[repr(C)]
struct BlockQ6Kx8 {
    d: [f16; X8],
    ql: [u8; Q6K_QL_X8],
    qh: [u8; Q6K_QH_X8],
    scales: [i8; Q6K_SCALES_X8],
}

const _: () = assert!(
    std::mem::size_of::<BlockQ6Kx8>()
        == std::mem::size_of::<f16>() * X8 + Q6K_QL_X8 + Q6K_QH_X8 + Q6K_SCALES_X8
);

#[derive(Clone, Debug)]
pub(super) struct RepackedQ6Kx8 {
    n: usize,
    k: usize,
    k_blocks: usize,
    blocks: Vec<BlockQ6Kx8>,
}

impl RepackedQ6Kx8 {
    pub(super) fn maybe_from_qtensor(qtensor: &QTensor) -> Result<Option<Self>> {
        if qtensor.dtype() != GgmlDType::Q6K || !qtensor.device().is_cpu() {
            return Ok(None);
        }

        // QTensor stores the RHS transposed for QMatMul, so the shape is (n, k).
        let (n, k) = qtensor.shape().dims2()?;
        if n % X8 != 0 || k % QK_K != 0 {
            return Ok(None);
        }

        let k_blocks = k / QK_K;
        let data = qtensor.data()?;
        let src = as_t_slice::<BlockQ6K>(data);
        if src.len() != n * k_blocks {
            crate::bail!(
                "unexpected q6k storage length {}, expected {} for shape {:?}",
                src.len(),
                n * k_blocks,
                qtensor.shape()
            )
        }

        let mut blocks = Vec::with_capacity((n / X8) * k_blocks);
        for row_group in 0..n / X8 {
            let row_base = row_group * X8 * k_blocks;
            for k_block in 0..k_blocks {
                let input = [
                    &src[row_base + k_block],
                    &src[row_base + k_blocks + k_block],
                    &src[row_base + 2 * k_blocks + k_block],
                    &src[row_base + 3 * k_blocks + k_block],
                    &src[row_base + 4 * k_blocks + k_block],
                    &src[row_base + 5 * k_blocks + k_block],
                    &src[row_base + 6 * k_blocks + k_block],
                    &src[row_base + 7 * k_blocks + k_block],
                ];
                blocks.push(BlockQ6Kx8::from_q6k_blocks(input));
            }
        }

        Ok(Some(Self {
            n,
            k,
            k_blocks,
            blocks,
        }))
    }

    pub(super) fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (storage, layout) = xs.storage_and_layout();
        if !layout.is_contiguous() {
            crate::bail!("input tensor is not contiguous {layout:?}")
        }
        let src_shape = layout.shape();
        if src_shape.rank() < 2 {
            crate::bail!("input tensor has only one dimension {layout:?}")
        }

        let mut dst_shape = src_shape.dims().to_vec();
        let last_k = dst_shape.pop().unwrap();
        if last_k != self.k {
            crate::bail!(
                "input tensor {layout:?} incompatible with repacked q6k {:?}",
                Shape::from((self.n, self.k))
            )
        }
        dst_shape.push(self.n);
        let dst_shape = Shape::from(dst_shape);
        let m = dst_shape.elem_count() / self.n;

        let storage = match &*storage {
            Storage::Cpu(storage) => storage,
            _ => crate::bail!("Invalid storage"),
        };

        match storage.dtype() {
            DType::F32 => {
                let slice = storage.as_slice::<f32>()?;
                let slice =
                    &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
                let mut dst = vec![0f32; dst_shape.elem_count()];
                self.forward_f32_slice_into(slice, m, &mut dst)?;
                Ok(crate::tensor::from_storage(
                    Storage::Cpu(CpuStorage::F32(dst)),
                    dst_shape,
                    crate::op::BackpropOp::none(),
                    false,
                ))
            }
            _ => crate::bail!("Expected f32"),
        }
    }

    pub(super) fn forward_f32_slice_into(
        &self,
        lhs: &[f32],
        m: usize,
        dst: &mut [f32],
    ) -> Result<()> {
        if lhs.len() != m * self.k {
            crate::bail!(
                "input slice length {} incompatible with repacked q6k ({m}, {})",
                lhs.len(),
                self.k
            )
        }
        if dst.len() != m * self.n {
            crate::bail!(
                "output slice length {} incompatible with repacked q6k ({m}, {})",
                dst.len(),
                self.n
            )
        }
        let profile = profile_enabled() && m == 1;
        let total_start = profile.then(Instant::now);
        with_q8_scratch(m * self.k_blocks, |q8| {
            let quantize_start = profile.then(Instant::now);
            quantize_lhs_f32_into(lhs, m, self.k, self.k_blocks, q8);
            if let Some(start) = quantize_start {
                profile_add(
                    format!("q8_quantize_f32 m={m} k={} n={}", self.k, self.n),
                    start.elapsed(),
                );
            }
            let matmul_start = profile.then(Instant::now);
            self.matmul_q8(q8, m, dst);
            if let Some(start) = matmul_start {
                profile_add(
                    format!("q6k_x8_matmul_f32 m={m} k={} n={}", self.k, self.n),
                    start.elapsed(),
                );
            }
        });
        if let Some(start) = total_start {
            profile_add(
                format!("q6k_x8_total_f32 m={m} k={} n={}", self.k, self.n),
                start.elapsed(),
            );
        }
        Ok(())
    }

    pub(super) fn should_use_for_m(&self, _m: usize) -> bool {
        true
    }

    pub(super) fn should_use_for_shape(&self, shape: &Shape) -> bool {
        let Some(&last_dim) = shape.dims().last() else {
            return false;
        };
        last_dim == self.k && self.should_use_for_m(shape.elem_count() / self.k)
    }

    fn matmul_q8(&self, q8: &[BlockQ8K], m: usize, dst: &mut [f32]) {
        debug_assert_eq!(q8.len(), m * self.k_blocks);
        debug_assert_eq!(dst.len(), m * self.n);

        let groups_per_row = self.n / X8;
        if m == 1 {
            let q8_row = &q8[..self.k_blocks];
            if groups_per_row <= MIN_PAR_X8_DECODE_GROUPS {
                for (group_idx, dst) in dst.chunks_mut(X8).enumerate() {
                    let blocks =
                        &self.blocks[group_idx * self.k_blocks..(group_idx + 1) * self.k_blocks];
                    unsafe { dot_q6k_q8k_x8(blocks, q8_row, dst) };
                }
            } else {
                dst.par_chunks_mut(X8 * PAR_X8_DECODE_CHUNK_GROUPS)
                    .enumerate()
                    .for_each(|(chunk_idx, dst_chunk)| {
                        let group_base = chunk_idx * PAR_X8_DECODE_CHUNK_GROUPS;
                        for (group_offset, dst) in dst_chunk.chunks_mut(X8).enumerate() {
                            let group_idx = group_base + group_offset;
                            let blocks = &self.blocks
                                [group_idx * self.k_blocks..(group_idx + 1) * self.k_blocks];
                            unsafe { dot_q6k_q8k_x8(blocks, q8_row, dst) };
                        }
                    });
            }
            return;
        }

        if m * groups_per_row < MIN_PAR_X8_GROUPS {
            for (chunk_idx, dst) in dst.chunks_mut(X8).enumerate() {
                let row_idx = chunk_idx / groups_per_row;
                let group_idx = chunk_idx % groups_per_row;
                let q8_row = &q8[row_idx * self.k_blocks..(row_idx + 1) * self.k_blocks];
                let blocks =
                    &self.blocks[group_idx * self.k_blocks..(group_idx + 1) * self.k_blocks];
                unsafe { dot_q6k_q8k_x8(blocks, q8_row, dst) };
            }
            return;
        }

        dst.par_chunks_mut(X8)
            .enumerate()
            .with_min_len(16)
            .for_each(|(chunk_idx, dst)| {
                let row_idx = chunk_idx / groups_per_row;
                let group_idx = chunk_idx % groups_per_row;
                let q8_row = &q8[row_idx * self.k_blocks..(row_idx + 1) * self.k_blocks];
                let blocks =
                    &self.blocks[group_idx * self.k_blocks..(group_idx + 1) * self.k_blocks];
                unsafe { dot_q6k_q8k_x8(blocks, q8_row, dst) };
            });
    }
}

impl BlockQ6Kx8 {
    fn from_q6k_blocks(input: [&BlockQ6K; X8]) -> Self {
        let mut out = Self {
            d: [f16::ZERO; X8],
            ql: [0u8; Q6K_QL_X8],
            qh: [0u8; Q6K_QH_X8],
            scales: [0i8; Q6K_SCALES_X8],
        };

        for row in 0..X8 {
            out.d[row] = input[row].d;
            for sub_block in 0..Q6K_SCALE_SIZE {
                out.scales[q6k_x8_scale_offset(sub_block, row)] = input[row].scales[sub_block];
            }
        }

        for sub_block in 0..Q6K_SCALE_SIZE {
            for half in 0..2 {
                let elem_offset = sub_block * 16 + half * 8;
                for quad in 0..2 {
                    let ql_offset = q6k_x8_ql_offset(sub_block, half, quad);
                    let qh_offset = q6k_x8_qh_offset(sub_block, half, quad);
                    for row_in_quad in 0..4 {
                        let row = quad * 4 + row_in_quad;
                        let mut ql = [0u8; 4];
                        let mut qh = [0u8; 2];
                        for elem in 0..8 {
                            let q = q6k_value(input[row], elem_offset + elem);
                            ql[elem / 2] |= (q & 0x0f) << ((elem & 1) * 4);
                            qh[elem / 4] |= (q >> 4) << ((elem & 3) * 2);
                        }
                        out.ql[ql_offset + row_in_quad * 4..ql_offset + (row_in_quad + 1) * 4]
                            .copy_from_slice(&ql);
                        out.qh[qh_offset + row_in_quad * 2..qh_offset + (row_in_quad + 1) * 2]
                            .copy_from_slice(&qh);
                    }
                }
            }
        }

        out
    }
}

fn with_q8_scratch<T>(len: usize, f: impl FnOnce(&mut [BlockQ8K]) -> T) -> T {
    Q8_SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        scratch.resize(len, BlockQ8K::zeros());
        f(&mut scratch[..])
    })
}

unsafe fn dot_q6k_q8k_x8(blocks: &[BlockQ6Kx8], q8: &[BlockQ8K], dst: &mut [f32]) {
    debug_assert_eq!(blocks.len(), q8.len());
    debug_assert_eq!(dst.len(), X8);

    let ones = _mm256_set1_epi16(1);
    let m4b = _mm_set1_epi8(0x0f);
    let qh_lut_lo = _mm_loadu_si128(QH_LUT_LO.as_ptr() as *const __m128i);
    let qh_lut_hi = _mm_loadu_si128(QH_LUT_HI.as_ptr() as *const __m128i);
    let mut acc_lo = _mm256_setzero_ps();
    let mut acc_hi = _mm256_setzero_ps();

    for (b, a) in blocks.iter().zip(q8.iter()) {
        let mut sumi_lo = _mm256_setzero_si256();
        let mut sumi_hi = _mm256_setzero_si256();

        for sub_block in 0..Q6K_SCALE_SIZE {
            let (scale_lo, scale_sub_lo) = scale_vecs(&b.scales, 0, sub_block);
            let (scale_hi, scale_sub_hi) = scale_vecs(&b.scales, 4, sub_block);
            let q8_sum = _mm256_set1_epi32(32 * a.bsums[sub_block] as i32);

            let q8_0 = q8_half_repeated(a.qs.as_ptr().add(sub_block * 16));
            let q8_1 = q8_half_repeated(a.qs.as_ptr().add(sub_block * 16 + 8));

            let q_lo_0 = load_q6k_x8_group(b, sub_block, 0, 0, m4b, qh_lut_lo, qh_lut_hi);
            let q_lo_1 = load_q6k_x8_group(b, sub_block, 1, 0, m4b, qh_lut_lo, qh_lut_hi);
            let q_hi_0 = load_q6k_x8_group(b, sub_block, 0, 1, m4b, qh_lut_lo, qh_lut_hi);
            let q_hi_1 = load_q6k_x8_group(b, sub_block, 1, 1, m4b, qh_lut_lo, qh_lut_hi);

            let p_lo_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo_0, q8_0), ones);
            let p_lo_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo_1, q8_1), ones);
            let p_hi_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi_0, q8_0), ones);
            let p_hi_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi_1, q8_1), ones);

            let p_lo = _mm256_mullo_epi32(_mm256_add_epi32(p_lo_0, p_lo_1), scale_lo);
            let p_hi = _mm256_mullo_epi32(_mm256_add_epi32(p_hi_0, p_hi_1), scale_hi);
            let sub_lo = _mm256_mullo_epi32(q8_sum, scale_sub_lo);
            let sub_hi = _mm256_mullo_epi32(q8_sum, scale_sub_hi);

            sumi_lo = _mm256_add_epi32(sumi_lo, _mm256_sub_epi32(p_lo, sub_lo));
            sumi_hi = _mm256_add_epi32(sumi_hi, _mm256_sub_epi32(p_hi, sub_hi));
        }

        let d_lo = d_pair_vec(a.d, &b.d, 0);
        let d_hi = d_pair_vec(a.d, &b.d, 4);
        acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi_lo), d_lo, acc_lo);
        acc_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi_hi), d_hi, acc_hi);
    }

    let mut lo = [0f32; 8];
    let mut hi = [0f32; 8];
    _mm256_storeu_ps(lo.as_mut_ptr(), acc_lo);
    _mm256_storeu_ps(hi.as_mut_ptr(), acc_hi);
    for row in 0..4 {
        dst[row] = lo[row * 2] + lo[row * 2 + 1];
        dst[row + 4] = hi[row * 2] + hi[row * 2 + 1];
    }
}

#[inline(always)]
fn q6k_value(block: &BlockQ6K, elem: usize) -> u8 {
    debug_assert!(elem < QK_K);
    let group = elem / 128;
    let group_elem = elem % 128;
    let ql = &block.ql[group * 64..group * 64 + 64];
    let qh = &block.qh[group * 32..group * 32 + 32];
    match group_elem {
        0..=31 => (ql[group_elem] & 0x0f) | ((qh[group_elem] & 0x03) << 4),
        32..=63 => {
            let idx = group_elem - 32;
            (ql[idx + 32] & 0x0f) | (((qh[idx] >> 2) & 0x03) << 4)
        }
        64..=95 => {
            let idx = group_elem - 64;
            (ql[idx] >> 4) | (((qh[idx] >> 4) & 0x03) << 4)
        }
        _ => {
            let idx = group_elem - 96;
            (ql[idx + 32] >> 4) | (((qh[idx] >> 6) & 0x03) << 4)
        }
    }
}

#[inline(always)]
fn q6k_x8_group_index(sub_block: usize, half: usize, quad: usize) -> usize {
    (sub_block * 2 + half) * 2 + quad
}

#[inline(always)]
fn q6k_x8_ql_offset(sub_block: usize, half: usize, quad: usize) -> usize {
    q6k_x8_group_index(sub_block, half, quad) * Q6K_QL_GROUP
}

#[inline(always)]
fn q6k_x8_qh_offset(sub_block: usize, half: usize, quad: usize) -> usize {
    q6k_x8_group_index(sub_block, half, quad) * Q6K_QH_GROUP
}

#[inline(always)]
fn q6k_x8_scale_offset(sub_block: usize, row: usize) -> usize {
    sub_block * X8 + row
}

const QH_LUT_LO: [u8; 16] = [0, 16, 32, 48, 0, 16, 32, 48, 0, 16, 32, 48, 0, 16, 32, 48];
const QH_LUT_HI: [u8; 16] = [0, 0, 0, 0, 16, 16, 16, 16, 32, 32, 32, 32, 48, 48, 48, 48];

#[inline(always)]
unsafe fn load_q6k_x8_group(
    block: &BlockQ6Kx8,
    sub_block: usize,
    half: usize,
    quad: usize,
    m4b: __m128i,
    qh_lut_lo: __m128i,
    qh_lut_hi: __m128i,
) -> __m256i {
    let ql = block
        .ql
        .as_ptr()
        .add(q6k_x8_ql_offset(sub_block, half, quad));
    let qh = block
        .qh
        .as_ptr()
        .add(q6k_x8_qh_offset(sub_block, half, quad));
    unpack_q6k_x8_group(ql, qh, m4b, qh_lut_lo, qh_lut_hi)
}

#[inline(always)]
unsafe fn unpack_q6k_x8_group(
    ql: *const u8,
    qh: *const u8,
    m4b: __m128i,
    qh_lut_lo: __m128i,
    qh_lut_hi: __m128i,
) -> __m256i {
    let ql = _mm_loadu_si128(ql as *const __m128i);
    let ql_lo = _mm_and_si128(ql, m4b);
    let ql_hi = _mm_and_si128(_mm_srli_epi16::<4>(ql), m4b);
    let ql_lo_rows = _mm_unpacklo_epi8(ql_lo, ql_hi);
    let ql_hi_rows = _mm_unpackhi_epi8(ql_lo, ql_hi);
    let ql = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(ql_lo_rows), ql_hi_rows);
    _mm256_or_si256(ql, unpack_q6k_x8_high_bits(qh, m4b, qh_lut_lo, qh_lut_hi))
}

#[inline(always)]
unsafe fn unpack_q6k_x8_high_bits(
    qh: *const u8,
    m4b: __m128i,
    lut_lo: __m128i,
    lut_hi: __m128i,
) -> __m256i {
    let qh = _mm_loadl_epi64(qh as *const __m128i);
    let qh_lo = _mm_and_si128(qh, m4b);
    let qh_hi = _mm_and_si128(_mm_srli_epi16::<4>(qh), m4b);
    let qh_nibbles = _mm_unpacklo_epi8(qh_lo, qh_hi);

    let bits_lo = _mm_shuffle_epi8(lut_lo, qh_nibbles);
    let bits_hi = _mm_shuffle_epi8(lut_hi, qh_nibbles);
    let out_lo = _mm_unpacklo_epi8(bits_lo, bits_hi);
    let out_hi = _mm_unpackhi_epi8(bits_lo, bits_hi);
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(out_lo), out_hi)
}

#[inline(always)]
unsafe fn q8_half_repeated(q8: *const i8) -> __m256i {
    let half = _mm_loadl_epi64(q8 as *const __m128i);
    let repeated = _mm_unpacklo_epi64(half, half);
    _mm256_broadcastsi128_si256(repeated)
}

#[inline(always)]
unsafe fn scale_vecs(
    scales: &[i8; Q6K_SCALES_X8],
    row: usize,
    sub_block: usize,
) -> (__m256i, __m256i) {
    let ptr = scales.as_ptr().add(q6k_x8_scale_offset(sub_block, row)) as *const i32;
    let s = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(std::ptr::read_unaligned(ptr)));
    let zero = _mm_setzero_si128();
    let scale_lo = _mm_unpacklo_epi32(s, s);
    let scale_hi = _mm_unpackhi_epi32(s, s);
    let sub_lo = _mm_unpacklo_epi32(s, zero);
    let sub_hi = _mm_unpackhi_epi32(s, zero);
    (
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(scale_lo), scale_hi),
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(sub_lo), sub_hi),
    )
}

#[inline(always)]
unsafe fn d_pair_vec(q8_d: f32, d: &[f16; X8], row: usize) -> __m256 {
    _mm256_set_ps(
        q8_d * d[row + 3].to_f32(),
        q8_d * d[row + 3].to_f32(),
        q8_d * d[row + 2].to_f32(),
        q8_d * d[row + 2].to_f32(),
        q8_d * d[row + 1].to_f32(),
        q8_d * d[row + 1].to_f32(),
        q8_d * d[row].to_f32(),
        q8_d * d[row].to_f32(),
    )
}
