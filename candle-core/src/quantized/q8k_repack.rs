use super::k_quants::{BlockQ8K, GgmlType, QK_K};
use rayon::prelude::*;

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

pub(super) fn quantize_lhs_f32_into(
    lhs: &[f32],
    m: usize,
    k: usize,
    k_blocks: usize,
    q8: &mut [BlockQ8K],
) {
    debug_assert_eq!(lhs.len(), m * k);
    debug_assert_eq!(q8.len(), m * k_blocks);
    if m == 1 {
        unsafe { quantize_row_q8k_f32_avx2(lhs, q8) };
        return;
    }

    if m < 4 {
        for (row_idx, q8_row) in q8.chunks_mut(k_blocks).enumerate() {
            let lhs_row = &lhs[row_idx * k..(row_idx + 1) * k];
            BlockQ8K::from_float(lhs_row, q8_row);
        }
        return;
    }

    q8.par_chunks_mut(k_blocks)
        .enumerate()
        .for_each(|(row_idx, q8_row)| {
            let lhs_row = &lhs[row_idx * k..(row_idx + 1) * k];
            BlockQ8K::from_float(lhs_row, q8_row);
        });
}

unsafe fn quantize_row_q8k_f32_avx2(lhs: &[f32], q8: &mut [BlockQ8K]) {
    debug_assert_eq!(lhs.len(), q8.len() * QK_K);
    for (lhs_block, q8_block) in lhs.chunks_exact(QK_K).zip(q8.iter_mut()) {
        quantize_block_q8k_f32_avx2(lhs_block, q8_block);
    }
}

unsafe fn quantize_block_q8k_f32_avx2(xs: &[f32], y: &mut BlockQ8K) {
    debug_assert_eq!(xs.len(), QK_K);

    let sign_mask = _mm256_set1_ps(-0.0);
    let mut max_abs_v = _mm256_setzero_ps();
    for i in (0..QK_K).step_by(8) {
        let v = _mm256_loadu_ps(xs.as_ptr().add(i));
        let abs = _mm256_andnot_ps(sign_mask, v);
        max_abs_v = _mm256_max_ps(max_abs_v, abs);
    }

    let mut max_abs_lanes = [0f32; 8];
    _mm256_storeu_ps(max_abs_lanes.as_mut_ptr(), max_abs_v);
    let amax = max_abs_lanes.into_iter().fold(0f32, f32::max);
    if amax == 0f32 {
        y.d = 0f32;
        y.qs.fill(0);
        y.bsums.fill(0);
        return;
    }

    let mut max = 0f32;
    for &x in xs {
        if x.abs() == amax {
            max = x;
            break;
        }
    }

    let iscale = -128f32 / max;
    let scale = _mm256_set1_ps(iscale);
    for j in 0..QK_K / 16 {
        let offset = j * 16;
        let v0 = _mm256_loadu_ps(xs.as_ptr().add(offset));
        let v1 = _mm256_loadu_ps(xs.as_ptr().add(offset + 8));
        let q0 = quantize_f32x8_to_i32(v0, scale);
        let q1 = quantize_f32x8_to_i32(v1, scale);
        let packed = pack_i32x8_pair_to_i8x16(q0, q1);
        _mm_storeu_si128(y.qs.as_mut_ptr().add(offset) as *mut __m128i, packed);
        y.bsums[j] = hsum_i8x16(packed);
    }
    y.d = 1.0 / iscale;
}

#[inline(always)]
unsafe fn quantize_f32x8_to_i32(v: __m256, scale: __m256) -> __m256i {
    let sign_mask = _mm256_set1_ps(-0.0);
    let half = _mm256_set1_ps(0.5);
    let min_q = _mm256_set1_ps(-128.0);
    let max_q = _mm256_set1_ps(127.0);
    let scaled = _mm256_mul_ps(v, scale);
    let rounded_abs = _mm256_floor_ps(_mm256_add_ps(_mm256_andnot_ps(sign_mask, scaled), half));
    let rounded = _mm256_or_ps(_mm256_and_ps(sign_mask, scaled), rounded_abs);
    let rounded = _mm256_min_ps(_mm256_max_ps(rounded, min_q), max_q);
    _mm256_cvttps_epi32(rounded)
}

#[inline(always)]
unsafe fn pack_i32x8_pair_to_i8x16(a: __m256i, b: __m256i) -> __m128i {
    let a_lo = _mm256_castsi256_si128(a);
    let a_hi = _mm256_extracti128_si256::<1>(a);
    let b_lo = _mm256_castsi256_si128(b);
    let b_hi = _mm256_extracti128_si256::<1>(b);
    let a_i16 = _mm_packs_epi32(a_lo, a_hi);
    let b_i16 = _mm_packs_epi32(b_lo, b_hi);
    _mm_packs_epi16(a_i16, b_i16)
}

#[inline(always)]
unsafe fn hsum_i8x16(values: __m128i) -> i16 {
    let values = _mm256_cvtepi8_epi16(values);
    let pair_sums = _mm256_madd_epi16(values, _mm256_set1_epi16(1));
    let sum_128 = _mm_add_epi32(
        _mm256_castsi256_si128(pair_sums),
        _mm256_extracti128_si256::<1>(pair_sums),
    );
    let sum_128 = _mm_hadd_epi32(sum_128, sum_128);
    let sum_128 = _mm_hadd_epi32(sum_128, sum_128);
    _mm_cvtsi128_si32(sum_128) as i16
}
