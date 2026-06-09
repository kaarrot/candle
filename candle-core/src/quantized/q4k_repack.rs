use super::k_quants::{BlockQ4K, BlockQ8K, GgmlType, QK_K};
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
const X16: usize = 16;
const K_SCALE_SIZE_X8: usize = 128;
const Q4K_QS_X8: usize = QK_K * 4;
const Q4K_MLP_SUBBLOCKS: usize = QK_K / 64;
const Q4K_MLP_SCALE_BYTES: usize = Q4K_MLP_SUBBLOCKS * 2 * 16;
const Q4K_MLP_MIN_BYTES: usize = Q4K_MLP_SUBBLOCKS * 16;
// Attention projections (n=3072) produce 384 groups; lower cutoff enables 4-thread decode.
const MIN_PAR_X8_DECODE_GROUPS: usize = 192;
const MIN_PAR_X8_GROUPS: usize = 512;
const PAR_X8_DECODE_CHUNK_GROUPS: usize = 96;
const MIN_PAR_MLP_DECODE_GROUPS: usize = 256;
const PAR_MLP_DECODE_CHUNK_GROUPS: usize = 256;
// A paired gate/up task does twice the per-output-group work, so smaller chunks
// keep the per-task work close to the standalone MLP matvec path.
const PAR_MLP_PAIR_DECODE_CHUNK_GROUPS: usize = 128;
const MIN_PAR_MLP_DOWN_DECODE_GROUPS: usize = 96;
const PAR_MLP_DOWN_DECODE_CHUNK_GROUPS: usize = 96;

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
        .expect("q4k repack profile mutex poisoned");
    let stat = stats.entry(key).or_default();
    stat.calls += 1;
    stat.total += elapsed;
}

pub(super) fn dump_profile() {
    if !profile_enabled() {
        return;
    }
    let Some(stats) = PROFILE_STATS.get() else {
        eprintln!("\nq4k repack profile: no samples");
        return;
    };
    let stats = stats.lock().expect("q4k repack profile mutex poisoned");
    let mut rows = stats
        .iter()
        .map(|(name, stat)| (name.as_str(), stat.calls, stat.total))
        .collect::<Vec<_>>();
    rows.sort_by_key(|(_, _, total)| std::cmp::Reverse(total.as_nanos()));
    eprintln!("\nq4k repack profile:");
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
#[repr(C, align(64))]
struct BlockQ4Kx8 {
    d: [f16; X8],
    dmin: [f16; X8],
    // Pre-expanded: 8 Q4K sub-block chunks, each 16 bytes = [s0..s7, m0..m7].
    // Layout matches `_mm_loadu_si128` → `_mm_shuffle_epi8(..., scale_mask)` in the kernel.
    scales: [u8; K_SCALE_SIZE_X8],
    _pad: [u8; 32], // padding to keep size a multiple of 64 bytes
    qs: [u8; Q4K_QS_X8],
}

const _: () = assert!(std::mem::size_of::<BlockQ4Kx8>() % 64 == 0);

#[derive(Clone, Debug)]
#[repr(C, align(64))]
struct BlockQ4KMlpX8 {
    d: [f16; X8],
    dmin: [f16; X8],
    scales: [u8; Q4K_MLP_SCALE_BYTES],
    mins: [u8; Q4K_MLP_MIN_BYTES],
    qs: [u8; Q4K_QS_X8],
}

const _: () = assert!(std::mem::size_of::<BlockQ4KMlpX8>() % 64 == 0);

#[derive(Clone, Debug)]
pub(super) struct RepackedQ4Kx8 {
    n: usize,
    k: usize,
    k_blocks: usize,
    blocks: Vec<BlockQ4Kx8>,
}

#[derive(Clone, Debug)]
pub(super) struct RepackedQ4KMlp {
    n: usize,
    k: usize,
    k_blocks: usize,
    blocks: Vec<BlockQ4KMlpX8>,
}

impl RepackedQ4Kx8 {
    pub(super) fn maybe_from_qtensor(qtensor: &QTensor) -> Result<Option<Self>> {
        if qtensor.dtype() != GgmlDType::Q4K
            || !qtensor.device().is_cpu()
            || qtensor.shape().rank() != 2
        {
            return Ok(None);
        }

        // QTensor stores the RHS transposed for QMatMul, so the shape is (n, k).
        let (n, k) = qtensor.shape().dims2()?;
        if n % X8 != 0 || k % QK_K != 0 {
            return Ok(None);
        }

        let k_blocks = k / QK_K;
        let data = qtensor.data()?;
        let src = as_t_slice::<BlockQ4K>(data);
        if src.len() != n * k_blocks {
            crate::bail!(
                "unexpected q4k storage length {}, expected {} for shape {:?}",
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
                blocks.push(BlockQ4Kx8::from_q4k_blocks(input));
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
                "input tensor {layout:?} incompatible with repacked q4k {:?}",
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
            DType::F16 => {
                let slice = storage.as_slice::<f16>()?;
                let slice =
                    &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
                let mut dst = vec![0f32; dst_shape.elem_count()];
                let profile = profile_enabled() && m == 1;
                let total_start = profile.then(Instant::now);
                with_q8_scratch(m * self.k_blocks, |q8| {
                    let quantize_start = profile.then(Instant::now);
                    quantize_lhs_f16_into(slice, m, self.k, self.k_blocks, q8);
                    if let Some(start) = quantize_start {
                        profile_add(
                            format!("q8_quantize_f16 m={m} k={} n={}", self.k, self.n),
                            start.elapsed(),
                        );
                    }
                    let matmul_start = profile.then(Instant::now);
                    self.matmul_q8(q8, m, &mut dst);
                    if let Some(start) = matmul_start {
                        profile_add(
                            format!("q4k_x8_matmul_f16 m={m} k={} n={}", self.k, self.n),
                            start.elapsed(),
                        );
                    }
                });
                if let Some(start) = total_start {
                    profile_add(
                        format!("q4k_x8_total_f16 m={m} k={} n={}", self.k, self.n),
                        start.elapsed(),
                    );
                }
                let dst = dst.into_iter().map(f16::from_f32).collect::<Vec<_>>();
                Ok(crate::tensor::from_storage(
                    Storage::Cpu(CpuStorage::F16(dst)),
                    dst_shape,
                    crate::op::BackpropOp::none(),
                    false,
                ))
            }
            _ => crate::bail!("Expected f32/f16"),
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
                "input slice length {} incompatible with repacked q4k ({m}, {})",
                lhs.len(),
                self.k
            )
        }
        if dst.len() != m * self.n {
            crate::bail!(
                "output slice length {} incompatible with repacked q4k ({m}, {})",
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
                    format!("q4k_x8_matmul_f32 m={m} k={} n={}", self.k, self.n),
                    start.elapsed(),
                );
            }
        });
        if let Some(start) = total_start {
            profile_add(
                format!("q4k_x8_total_f32 m={m} k={} n={}", self.k, self.n),
                start.elapsed(),
            );
        }
        Ok(())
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
                    unsafe { dot_q4k_q8k_x8(blocks, q8_row, dst) };
                }
            } else if let Some(pool) = super::worker_pool::MatVecPool::global() {
                let blocks_ref: &[BlockQ4Kx8] = &self.blocks;
                let k_blocks = self.k_blocks;
                let dst_ptr = super::worker_pool::SyncMutPtr::new(dst.as_mut_ptr());
                pool.parallel(|wid, total| {
                    let (start, end) =
                        super::worker_pool::range_for(wid, total, groups_per_row);
                    for group_idx in start..end {
                        let dst_chunk = unsafe {
                            std::slice::from_raw_parts_mut(dst_ptr.get().add(group_idx * X8), X8)
                        };
                        let blocks = &blocks_ref
                            [group_idx * k_blocks..(group_idx + 1) * k_blocks];
                        unsafe { dot_q4k_q8k_x8(blocks, q8_row, dst_chunk) };
                    }
                });
            } else {
                dst.par_chunks_mut(X8 * PAR_X8_DECODE_CHUNK_GROUPS)
                    .enumerate()
                    .for_each(|(chunk_idx, dst_chunk)| {
                        let group_base = chunk_idx * PAR_X8_DECODE_CHUNK_GROUPS;
                        for (group_offset, dst) in dst_chunk.chunks_mut(X8).enumerate() {
                            let group_idx = group_base + group_offset;
                            let blocks = &self.blocks
                                [group_idx * self.k_blocks..(group_idx + 1) * self.k_blocks];
                            unsafe { dot_q4k_q8k_x8(blocks, q8_row, dst) };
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
                unsafe { dot_q4k_q8k_x8(blocks, q8_row, dst) };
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
                unsafe { dot_q4k_q8k_x8(blocks, q8_row, dst) };
            });
    }
}

impl RepackedQ4KMlp {
    pub(super) fn maybe_from_qtensor(qtensor: &QTensor) -> Result<Option<Self>> {
        if qtensor.dtype() != GgmlDType::Q4K || !qtensor.device().is_cpu() {
            return Ok(None);
        }

        // QTensor stores the RHS transposed for QMatMul, so the shape is (n, k).
        let (n, k) = qtensor.shape().dims2()?;
        if n % X16 != 0 || k % QK_K != 0 {
            return Ok(None);
        }

        let k_blocks = k / QK_K;
        let data = qtensor.data()?;
        let src = as_t_slice::<BlockQ4K>(data);
        if src.len() != n * k_blocks {
            crate::bail!(
                "unexpected q4k storage length {}, expected {} for shape {:?}",
                src.len(),
                n * k_blocks,
                qtensor.shape()
            )
        }

        let mut blocks = Vec::with_capacity((n / X16) * k_blocks * 2);
        for row_group in 0..n / X16 {
            let row_base = row_group * X16 * k_blocks;
            for half in 0..2 {
                let half_base = row_base + half * X8 * k_blocks;
                for k_block in 0..k_blocks {
                    let input = [
                        &src[half_base + k_block],
                        &src[half_base + k_blocks + k_block],
                        &src[half_base + 2 * k_blocks + k_block],
                        &src[half_base + 3 * k_blocks + k_block],
                        &src[half_base + 4 * k_blocks + k_block],
                        &src[half_base + 5 * k_blocks + k_block],
                        &src[half_base + 6 * k_blocks + k_block],
                        &src[half_base + 7 * k_blocks + k_block],
                    ];
                    blocks.push(BlockQ4KMlpX8::from_q4k_blocks(input));
                }
            }
        }

        Ok(Some(Self {
            n,
            k,
            k_blocks,
            blocks,
        }))
    }

    pub(super) fn should_use_for_m(&self, m: usize) -> bool {
        m == 1
    }

    pub(super) fn should_use_for_shape(&self, shape: &Shape) -> bool {
        let Some(&last_dim) = shape.dims().last() else {
            return false;
        };
        last_dim == self.k && self.should_use_for_m(shape.elem_count() / self.k)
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
                "input tensor {layout:?} incompatible with repacked q4k mlp {:?}",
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
        if !self.should_use_for_m(m) {
            crate::bail!("repacked q4k mlp only supports decode m=1, got {m}")
        }
        if lhs.len() != self.k {
            crate::bail!(
                "input slice length {} incompatible with repacked q4k mlp (1, {})",
                lhs.len(),
                self.k
            )
        }
        if dst.len() != self.n {
            crate::bail!(
                "output slice length {} incompatible with repacked q4k mlp (1, {})",
                dst.len(),
                self.n
            )
        }
        let profile = profile_enabled();
        let total_start = profile.then(Instant::now);
        with_q8_scratch(self.k_blocks, |q8| {
            let quantize_start = profile.then(Instant::now);
            quantize_lhs_f32_into(lhs, 1, self.k, self.k_blocks, q8);
            if let Some(start) = quantize_start {
                profile_add(
                    format!("q8_quantize_f32_mlp m=1 k={} n={}", self.k, self.n),
                    start.elapsed(),
                );
            }
            let matmul_start = profile.then(Instant::now);
            self.matmul_q8(q8, dst);
            if let Some(start) = matmul_start {
                profile_add(
                    format!("q4k_mlp_x16_matmul_f32 m=1 k={} n={}", self.k, self.n),
                    start.elapsed(),
                );
            }
        });
        if let Some(start) = total_start {
            profile_add(
                format!("q4k_mlp_x16_total_f32 m=1 k={} n={}", self.k, self.n),
                start.elapsed(),
            );
        }
        Ok(())
    }

    pub(super) fn forward_pair_f32_slice_into(
        &self,
        other: &Self,
        lhs: &[f32],
        m: usize,
        dst: &mut [f32],
        other_dst: &mut [f32],
    ) -> Result<()> {
        if !self.should_use_for_m(m) || !other.should_use_for_m(m) {
            crate::bail!("repacked q4k mlp pair only supports decode m=1, got {m}")
        }
        if self.n != other.n || self.k != other.k {
            crate::bail!(
                "repacked q4k mlp pair shape mismatch ({}, {}) vs ({}, {})",
                self.n,
                self.k,
                other.n,
                other.k
            )
        }
        if lhs.len() != self.k {
            crate::bail!(
                "input slice length {} incompatible with paired repacked q4k mlp (1, {})",
                lhs.len(),
                self.k
            )
        }
        if dst.len() != self.n || other_dst.len() != other.n {
            crate::bail!(
                "output slice lengths ({}, {}) incompatible with paired repacked q4k mlp (1, {})",
                dst.len(),
                other_dst.len(),
                self.n
            )
        }
        let profile = profile_enabled();
        let total_start = profile.then(Instant::now);
        with_q8_scratch(self.k_blocks, |q8| {
            let quantize_start = profile.then(Instant::now);
            quantize_lhs_f32_into(lhs, 1, self.k, self.k_blocks, q8);
            if let Some(start) = quantize_start {
                profile_add(
                    format!("q8_quantize_f32_mlp_pair m=1 k={} n={}", self.k, self.n),
                    start.elapsed(),
                );
            }
            let matmul_start = profile.then(Instant::now);
            self.matmul_pair_q8(other, q8, dst, other_dst);
            if let Some(start) = matmul_start {
                profile_add(
                    format!("q4k_mlp_x16_pair_matmul_f32 m=1 k={} n={}", self.k, self.n),
                    start.elapsed(),
                );
            }
        });
        if let Some(start) = total_start {
            profile_add(
                format!("q4k_mlp_x16_pair_total_f32 m=1 k={} n={}", self.k, self.n),
                start.elapsed(),
            );
        }
        Ok(())
    }

    fn matmul_q8(&self, q8: &[BlockQ8K], dst: &mut [f32]) {
        debug_assert_eq!(q8.len(), self.k_blocks);
        debug_assert_eq!(dst.len(), self.n);

        let groups_per_row = self.n / X16;
        let (min_par_groups, chunk_groups) = self.matmul_parallel_params();
        if groups_per_row <= min_par_groups {
            for (group_idx, dst) in dst.chunks_mut(X16).enumerate() {
                unsafe { self.matmul_group_q8(group_idx, q8, dst) };
            }
        } else if let Some(pool) = super::worker_pool::MatVecPool::global() {
            let dst_ptr = super::worker_pool::SyncMutPtr::new(dst.as_mut_ptr());
            pool.parallel(|wid, total| {
                let (start, end) =
                    super::worker_pool::range_for(wid, total, groups_per_row);
                for group_idx in start..end {
                    let dst_chunk = unsafe {
                        std::slice::from_raw_parts_mut(dst_ptr.get().add(group_idx * X16), X16)
                    };
                    unsafe { self.matmul_group_q8(group_idx, q8, dst_chunk) };
                }
            });
        } else {
            dst.par_chunks_mut(X16 * chunk_groups).enumerate().for_each(
                |(chunk_idx, dst_chunk)| {
                    let group_base = chunk_idx * chunk_groups;
                    for (group_offset, dst) in dst_chunk.chunks_mut(X16).enumerate() {
                        let group_idx = group_base + group_offset;
                        unsafe { self.matmul_group_q8(group_idx, q8, dst) };
                    }
                },
            );
        }
    }

    fn matmul_pair_q8(
        &self,
        other: &Self,
        q8: &[BlockQ8K],
        dst: &mut [f32],
        other_dst: &mut [f32],
    ) {
        debug_assert_eq!(self.n, other.n);
        debug_assert_eq!(self.k, other.k);
        debug_assert_eq!(self.k_blocks, other.k_blocks);
        debug_assert_eq!(q8.len(), self.k_blocks);
        debug_assert_eq!(dst.len(), self.n);
        debug_assert_eq!(other_dst.len(), other.n);

        let groups_per_row = self.n / X16;
        let (min_par_groups, _) = self.matmul_parallel_params();
        if groups_per_row <= min_par_groups {
            for (group_idx, (dst, other_dst)) in dst
                .chunks_mut(X16)
                .zip(other_dst.chunks_mut(X16))
                .enumerate()
            {
                unsafe {
                    self.matmul_group_q8(group_idx, q8, dst);
                    other.matmul_group_q8(group_idx, q8, other_dst);
                }
            }
        } else if let Some(pool) = super::worker_pool::MatVecPool::global() {
            let dst_ptr = super::worker_pool::SyncMutPtr::new(dst.as_mut_ptr());
            let other_dst_ptr = super::worker_pool::SyncMutPtr::new(other_dst.as_mut_ptr());
            pool.parallel(|wid, total| {
                let (start, end) =
                    super::worker_pool::range_for(wid, total, groups_per_row);
                for group_idx in start..end {
                    let dst_chunk = unsafe {
                        std::slice::from_raw_parts_mut(dst_ptr.get().add(group_idx * X16), X16)
                    };
                    let other_dst_chunk = unsafe {
                        std::slice::from_raw_parts_mut(
                            other_dst_ptr.get().add(group_idx * X16),
                            X16,
                        )
                    };
                    unsafe {
                        self.matmul_group_q8(group_idx, q8, dst_chunk);
                        other.matmul_group_q8(group_idx, q8, other_dst_chunk);
                    }
                }
            });
        } else {
            let chunk_groups = self.pair_matmul_chunk_groups();
            dst.par_chunks_mut(X16 * chunk_groups)
                .zip(other_dst.par_chunks_mut(X16 * chunk_groups))
                .enumerate()
                .for_each(|(chunk_idx, (dst_chunk, other_dst_chunk))| {
                    let group_base = chunk_idx * chunk_groups;
                    for (group_offset, (dst, other_dst)) in dst_chunk
                        .chunks_mut(X16)
                        .zip(other_dst_chunk.chunks_mut(X16))
                        .enumerate()
                    {
                        let group_idx = group_base + group_offset;
                        unsafe {
                            self.matmul_group_q8(group_idx, q8, dst);
                            other.matmul_group_q8(group_idx, q8, other_dst);
                        }
                    }
                });
        }
    }

    fn matmul_parallel_params(&self) -> (usize, usize) {
        if self.n == 3072 && self.k == 8192 {
            (
                MIN_PAR_MLP_DOWN_DECODE_GROUPS,
                PAR_MLP_DOWN_DECODE_CHUNK_GROUPS,
            )
        } else {
            (MIN_PAR_MLP_DECODE_GROUPS, PAR_MLP_DECODE_CHUNK_GROUPS)
        }
    }

    fn pair_matmul_chunk_groups(&self) -> usize {
        if self.n == 8192 && self.k == 3072 {
            PAR_MLP_PAIR_DECODE_CHUNK_GROUPS
        } else {
            self.matmul_parallel_params().1
        }
    }

    unsafe fn matmul_group_q8(&self, group_idx: usize, q8: &[BlockQ8K], dst: &mut [f32]) {
        debug_assert_eq!(dst.len(), X16);
        let block_base = group_idx * self.k_blocks * 2;
        let blocks = &self.blocks[block_base..block_base + self.k_blocks * 2];
        if self.use_pair_kernel_shape() {
            dot_q4k_q8k_mlp_pair_x16(blocks, q8, dst)
        } else {
            dot_q4k_q8k_mlp_x16(blocks, q8, dst)
        }
    }

    fn use_pair_kernel_shape(&self) -> bool {
        (self.n == 8192 && self.k == 3072) || (self.n == 3072 && self.k == 8192)
    }
}

impl BlockQ4Kx8 {
    // Layout is the q4_Kx8 block form used by llama.cpp's x86 repack kernels:
    // eight output rows grouped together, with Q4 nibbles interleaved in 8-byte
    // chunks and scales/mins grouped by sub-block.
    fn from_q4k_blocks(input: [&BlockQ4K; X8]) -> Self {
        let mut out = Self {
            d: [f16::ZERO; X8],
            dmin: [f16::ZERO; X8],
            scales: [0u8; K_SCALE_SIZE_X8],
            _pad: [0u8; 32],
            qs: [0u8; Q4K_QS_X8],
        };

        for i in 0..X8 {
            out.d[i] = input[i].d;
            out.dmin[i] = input[i].dmin;
        }

        let interleave = X8;
        let end = QK_K * 4 / interleave;
        for i in 0..end {
            let src_id = i % X8;
            let src_offset = (i / X8) * interleave;
            let dst_offset = i * interleave;
            out.qs[dst_offset..dst_offset + interleave]
                .copy_from_slice(&input[src_id].qs[src_offset..src_offset + interleave]);
        }

        let mut decoded_scales = [[0u8; QK_K / 32]; X8];
        let mut decoded_mins = [[0u8; QK_K / 32]; X8];
        for row in 0..X8 {
            let (sc, mn) = decode_q4k_scales(input[row]);
            decoded_scales[row] = sc;
            decoded_mins[row] = mn;
        }
        for qk_sb in 0..8 {
            let dst = &mut out.scales[qk_sb * 16..qk_sb * 16 + 16];
            for row in 0..X8 {
                dst[row] = decoded_scales[row][qk_sb];
                dst[row + 8] = decoded_mins[row][qk_sb];
            }
        }

        out
    }
}

impl BlockQ4KMlpX8 {
    fn from_q4k_blocks(input: [&BlockQ4K; X8]) -> Self {
        let mut out = Self {
            d: [f16::ZERO; X8],
            dmin: [f16::ZERO; X8],
            scales: [0u8; Q4K_MLP_SCALE_BYTES],
            mins: [0u8; Q4K_MLP_MIN_BYTES],
            qs: [0u8; Q4K_QS_X8],
        };

        let mut decoded_scales = [[0u8; QK_K / 32]; X8];
        let mut decoded_mins = [[0u8; QK_K / 32]; X8];
        for row in 0..X8 {
            out.d[row] = input[row].d;
            out.dmin[row] = input[row].dmin;
            let (scales, mins) = decode_q4k_scales(input[row]);
            decoded_scales[row] = scales;
            decoded_mins[row] = mins;
        }

        let interleave = X8;
        let end = QK_K * 4 / interleave;
        for i in 0..end {
            let src_id = i % X8;
            let src_offset = (i / X8) * interleave;
            let dst_offset = i * interleave;
            out.qs[dst_offset..dst_offset + interleave]
                .copy_from_slice(&input[src_id].qs[src_offset..src_offset + interleave]);
        }

        for sb in 0..Q4K_MLP_SUBBLOCKS {
            let scale_idx0 = sb * 2;
            let scale_idx1 = scale_idx0 + 1;
            encode_mlp_scale_vec(
                &mut out.scales[(scale_idx0 * 16)..(scale_idx0 + 1) * 16],
                &decoded_scales,
                scale_idx0,
            );
            encode_mlp_scale_vec(
                &mut out.scales[(scale_idx1 * 16)..(scale_idx1 + 1) * 16],
                &decoded_scales,
                scale_idx1,
            );
            encode_mlp_min_vec(
                &mut out.mins[(sb * 16)..(sb + 1) * 16],
                &decoded_mins,
                scale_idx0,
                scale_idx1,
            );
        }

        out
    }
}

fn decode_q4k_scales(block: &BlockQ4K) -> ([u8; QK_K / 32], [u8; QK_K / 32]) {
    let mut scales = [0u8; QK_K / 32];
    let mut mins = [0u8; QK_K / 32];
    for i in 0..4 {
        scales[i] = block.scales[i] & 63;
        mins[i] = block.scales[i + 4] & 63;
        scales[i + 4] = ((block.scales[i] & 192) >> 2) | (block.scales[i + 8] & 15);
        mins[i + 4] = ((block.scales[i + 4] & 192) >> 2) | ((block.scales[i + 8] & 240) >> 4);
    }
    (scales, mins)
}

fn encode_mlp_scale_vec(dst: &mut [u8], decoded_scales: &[[u8; QK_K / 32]; X8], scale_idx: usize) {
    debug_assert_eq!(dst.len(), 16);
    const ROW_ORDER: [usize; X8] = [0, 4, 1, 5, 2, 6, 3, 7];
    for (idx, row) in ROW_ORDER.into_iter().enumerate() {
        let scale = decoded_scales[row][scale_idx];
        dst[idx * 2] = scale;
        dst[idx * 2 + 1] = scale;
    }
}

fn encode_mlp_min_vec(
    dst: &mut [u8],
    decoded_mins: &[[u8; QK_K / 32]; X8],
    scale_idx0: usize,
    scale_idx1: usize,
) {
    debug_assert_eq!(dst.len(), 16);
    for row in 0..X8 {
        dst[row * 2] = decoded_mins[row][scale_idx0];
        dst[row * 2 + 1] = decoded_mins[row][scale_idx1];
    }
}


fn with_q8_scratch<T>(len: usize, f: impl FnOnce(&mut [BlockQ8K]) -> T) -> T {
    Q8_SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        scratch.resize(len, BlockQ8K::zeros());
        f(&mut scratch[..])
    })
}

fn quantize_lhs_f16_into(lhs: &[f16], m: usize, k: usize, k_blocks: usize, q8: &mut [BlockQ8K]) {
    debug_assert_eq!(lhs.len(), m * k);
    debug_assert_eq!(q8.len(), m * k_blocks);
    if m < 4 {
        for (row_idx, q8_row) in q8.chunks_mut(k_blocks).enumerate() {
            let lhs_row = &lhs[row_idx * k..(row_idx + 1) * k];
            quantize_lhs_f16_row_into(lhs_row, q8_row);
        }
        return;
    }

    q8.par_chunks_mut(k_blocks)
        .enumerate()
        .for_each(|(row_idx, q8_row)| {
            let lhs_row = &lhs[row_idx * k..(row_idx + 1) * k];
            quantize_lhs_f16_row_into(lhs_row, q8_row);
        });
}

fn quantize_lhs_f16_row_into(lhs: &[f16], q8: &mut [BlockQ8K]) {
    debug_assert_eq!(lhs.len(), q8.len() * QK_K);
    let mut block_f32 = [0f32; QK_K];
    for (lhs_block, q8_block) in lhs.chunks_exact(QK_K).zip(q8.iter_mut()) {
        for (dst, src) in block_f32.iter_mut().zip(lhs_block.iter()) {
            *dst = src.to_f32();
        }
        BlockQ8K::from_float(&block_f32, std::slice::from_mut(q8_block));
    }
}

unsafe fn dot_q4k_q8k_mlp_x16(blocks: &[BlockQ4KMlpX8], q8: &[BlockQ8K], dst: &mut [f32]) {
    debug_assert_eq!(blocks.len(), q8.len() * 2);
    debug_assert_eq!(dst.len(), X16);

    let (blocks0, blocks1) = blocks.split_at(q8.len());
    let m4b = _mm256_set1_epi8(0x0f);

    let mut acc_row0 = _mm256_setzero_ps();
    let mut acc_min0 = _mm256_setzero_ps();
    let mut acc_row1 = _mm256_setzero_ps();
    let mut acc_min1 = _mm256_setzero_ps();

    for ((b0, b1), a) in blocks0.iter().zip(blocks1.iter()).zip(q8.iter()) {
        let row_scale_f32 = _mm256_set1_ps(a.d);
        let col_scale0 = load_f16x8_rearranged(&b0.d);
        let col_dmin0 = load_f16x8(&b0.dmin);
        let col_scale1 = load_f16x8_rearranged(&b1.d);
        let col_dmin1 = load_f16x8(&b1.dmin);

        let mut iacc_b0 = _mm256_setzero_si256();
        let mut iacc_min_b0 = _mm256_setzero_si256();
        let mut iacc_b1 = _mm256_setzero_si256();
        let mut iacc_min_b1 = _mm256_setzero_si256();

        let mut q8s = q8_sums_start(a);
        for sb in 0..Q4K_MLP_SUBBLOCKS {
            let (lhs_vec_00, lhs_vec_01, lhs_vec_10, lhs_vec_11) = load_q8_lhs_vectors(a, sb);
            let q8s_sb = _mm256_shuffle_epi32::<0>(q8s);

            q4k_mlp_accumulate_sb(
                b0,
                sb,
                lhs_vec_00,
                lhs_vec_01,
                lhs_vec_10,
                lhs_vec_11,
                q8s_sb,
                m4b,
                &mut iacc_b0,
                &mut iacc_min_b0,
            );
            q4k_mlp_accumulate_sb(
                b1,
                sb,
                lhs_vec_00,
                lhs_vec_01,
                lhs_vec_10,
                lhs_vec_11,
                q8s_sb,
                m4b,
                &mut iacc_b1,
                &mut iacc_min_b1,
            );

            q8s = _mm256_bsrli_epi128::<4>(q8s);
        }

        acc_row0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(iacc_b0),
            _mm256_mul_ps(col_scale0, row_scale_f32),
            acc_row0,
        );
        acc_min0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(iacc_min_b0),
            _mm256_mul_ps(col_dmin0, row_scale_f32),
            acc_min0,
        );
        acc_row1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(iacc_b1),
            _mm256_mul_ps(col_scale1, row_scale_f32),
            acc_row1,
        );
        acc_min1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(iacc_min_b1),
            _mm256_mul_ps(col_dmin1, row_scale_f32),
            acc_min1,
        );
    }

    store_q4k_mlp_x8(acc_row0, acc_min0, &mut dst[..X8]);
    store_q4k_mlp_x8(acc_row1, acc_min1, &mut dst[X8..]);
}

unsafe fn dot_q4k_q8k_mlp_pair_x16(blocks: &[BlockQ4KMlpX8], q8: &[BlockQ8K], dst: &mut [f32]) {
    debug_assert_eq!(blocks.len(), q8.len() * 2);
    debug_assert_eq!(dst.len(), X16);

    let (blocks0, blocks1) = blocks.split_at(q8.len());
    let m4b = _mm256_set1_epi8(0x0f);

    let mut acc_row0 = _mm256_setzero_ps();
    let mut acc_min0 = _mm256_setzero_ps();
    let mut acc_row1 = _mm256_setzero_ps();
    let mut acc_min1 = _mm256_setzero_ps();

    for ((b0, b1), a) in blocks0.iter().zip(blocks1.iter()).zip(q8.iter()) {
        let row_scale_f32 = _mm256_set1_ps(a.d);
        let col_scale0 = load_f16x8_rearranged(&b0.d);
        let col_dmin0 = load_f16x8(&b0.dmin);
        let col_scale1 = load_f16x8_rearranged(&b1.d);
        let col_dmin1 = load_f16x8(&b1.dmin);

        let mut iacc_b0 = _mm256_setzero_si256();
        let mut iacc_min_b0 = _mm256_setzero_si256();
        let mut iacc_b1 = _mm256_setzero_si256();
        let mut iacc_min_b1 = _mm256_setzero_si256();

        let mut q8s = q8_sums_start(a);
        for sb in 0..Q4K_MLP_SUBBLOCKS {
            let (lhs_vec_00, lhs_vec_01, lhs_vec_10, lhs_vec_11) = load_q8_lhs_vectors(a, sb);
            let q8s_sb = _mm256_shuffle_epi32::<0>(q8s);

            q4k_mlp_accumulate_sb_pair(
                b0,
                b1,
                sb,
                lhs_vec_00,
                lhs_vec_01,
                lhs_vec_10,
                lhs_vec_11,
                q8s_sb,
                m4b,
                &mut iacc_b0,
                &mut iacc_min_b0,
                &mut iacc_b1,
                &mut iacc_min_b1,
            );

            q8s = _mm256_bsrli_epi128::<4>(q8s);
        }

        acc_row0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(iacc_b0),
            _mm256_mul_ps(col_scale0, row_scale_f32),
            acc_row0,
        );
        acc_min0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(iacc_min_b0),
            _mm256_mul_ps(col_dmin0, row_scale_f32),
            acc_min0,
        );
        acc_row1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(iacc_b1),
            _mm256_mul_ps(col_scale1, row_scale_f32),
            acc_row1,
        );
        acc_min1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(iacc_min_b1),
            _mm256_mul_ps(col_dmin1, row_scale_f32),
            acc_min1,
        );
    }

    store_q4k_mlp_x8(acc_row0, acc_min0, &mut dst[..X8]);
    store_q4k_mlp_x8(acc_row1, acc_min1, &mut dst[X8..]);
}

#[inline(always)]
unsafe fn q8_sums_start(a: &BlockQ8K) -> __m256i {
    let q8sums = _mm256_loadu_si256(a.bsums.as_ptr() as *const __m256i);
    let q8s = _mm256_castsi128_si256(_mm_hadd_epi16(
        _mm256_castsi256_si128(q8sums),
        _mm256_extracti128_si256::<1>(q8sums),
    ));
    _mm256_permute2f128_si256::<0>(q8s, q8s)
}

#[inline(always)]
unsafe fn load_q8_lhs_vectors(a: &BlockQ8K, sb: usize) -> (__m256i, __m256i, __m256i, __m256i) {
    let q8_ptr = a.qs.as_ptr().add(sb * 64);
    let mut lhs_vec_00 = _mm256_castsi128_si256(_mm_loadu_si128(q8_ptr as *const __m128i));
    let mut lhs_vec_01 = _mm256_castsi128_si256(_mm_loadu_si128(q8_ptr.add(16) as *const __m128i));
    let mut lhs_vec_10 = _mm256_castsi128_si256(_mm_loadu_si128(q8_ptr.add(32) as *const __m128i));
    let mut lhs_vec_11 = _mm256_castsi128_si256(_mm_loadu_si128(q8_ptr.add(48) as *const __m128i));

    lhs_vec_00 = _mm256_permute2f128_si256::<0>(lhs_vec_00, lhs_vec_00);
    lhs_vec_01 = _mm256_permute2f128_si256::<0>(lhs_vec_01, lhs_vec_01);
    lhs_vec_10 = _mm256_permute2f128_si256::<0>(lhs_vec_10, lhs_vec_10);
    lhs_vec_11 = _mm256_permute2f128_si256::<0>(lhs_vec_11, lhs_vec_11);
    (lhs_vec_00, lhs_vec_01, lhs_vec_10, lhs_vec_11)
}

#[inline(always)]
unsafe fn q4k_mlp_accumulate_sb(
    b: &BlockQ4KMlpX8,
    sb: usize,
    lhs_vec_00: __m256i,
    lhs_vec_01: __m256i,
    lhs_vec_10: __m256i,
    lhs_vec_11: __m256i,
    q8s_sb: __m256i,
    m4b: __m256i,
    iacc_b: &mut __m256i,
    iacc_min_b: &mut __m256i,
) {
    let qs = b.qs.as_ptr().add(sb * 256);
    let rhs_raw_vec_0123_0 = _mm256_loadu_si256(qs as *const __m256i);
    let rhs_raw_vec_4567_0 = _mm256_loadu_si256(qs.add(32) as *const __m256i);
    let rhs_raw_vec_0123_1 = _mm256_loadu_si256(qs.add(64) as *const __m256i);
    let rhs_raw_vec_4567_1 = _mm256_loadu_si256(qs.add(96) as *const __m256i);
    let rhs_raw_vec_0123_2 = _mm256_loadu_si256(qs.add(128) as *const __m256i);
    let rhs_raw_vec_4567_2 = _mm256_loadu_si256(qs.add(160) as *const __m256i);
    let rhs_raw_vec_0123_3 = _mm256_loadu_si256(qs.add(192) as *const __m256i);
    let rhs_raw_vec_4567_3 = _mm256_loadu_si256(qs.add(224) as *const __m256i);

    let rhs_vec_0123_00 = _mm256_and_si256(rhs_raw_vec_0123_0, m4b);
    let rhs_vec_4567_00 = _mm256_and_si256(rhs_raw_vec_4567_0, m4b);
    let rhs_vec_0123_01 = _mm256_and_si256(rhs_raw_vec_0123_1, m4b);
    let rhs_vec_4567_01 = _mm256_and_si256(rhs_raw_vec_4567_1, m4b);
    let rhs_vec_0123_02 = _mm256_and_si256(rhs_raw_vec_0123_2, m4b);
    let rhs_vec_4567_02 = _mm256_and_si256(rhs_raw_vec_4567_2, m4b);
    let rhs_vec_0123_03 = _mm256_and_si256(rhs_raw_vec_0123_3, m4b);
    let rhs_vec_4567_03 = _mm256_and_si256(rhs_raw_vec_4567_3, m4b);

    let rhs_vec_0123_10 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_0123_0), m4b);
    let rhs_vec_4567_10 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_4567_0), m4b);
    let rhs_vec_0123_11 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_0123_1), m4b);
    let rhs_vec_4567_11 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_4567_1), m4b);
    let rhs_vec_0123_12 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_0123_2), m4b);
    let rhs_vec_4567_12 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_4567_2), m4b);
    let rhs_vec_0123_13 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_0123_3), m4b);
    let rhs_vec_4567_13 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_4567_3), m4b);

    let scales_0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        b.scales.as_ptr().add(sb * 32) as *const __m128i
    ));
    let scales_1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        b.scales.as_ptr().add(sb * 32 + 16) as *const __m128i
    ));
    let mins_01 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        b.mins.as_ptr().add(sb * 16) as *const __m128i
    ));

    let mut iacc_0 = _mm256_setzero_si256();
    let mut iacc_1 = _mm256_setzero_si256();

    iacc_0 = maddubs_acc(
        iacc_0,
        blend_0_4(rhs_vec_0123_00, rhs_vec_4567_00),
        _mm256_shuffle_epi32::<0>(lhs_vec_00),
    );
    iacc_0 = maddubs_acc(
        iacc_0,
        blend_4_0(rhs_vec_0123_00, rhs_vec_4567_00),
        _mm256_shuffle_epi32::<85>(lhs_vec_00),
    );
    iacc_0 = maddubs_acc(
        iacc_0,
        blend_0_4(rhs_vec_0123_01, rhs_vec_4567_01),
        _mm256_shuffle_epi32::<170>(lhs_vec_00),
    );
    iacc_0 = maddubs_acc(
        iacc_0,
        blend_4_0(rhs_vec_0123_01, rhs_vec_4567_01),
        _mm256_shuffle_epi32::<255>(lhs_vec_00),
    );
    iacc_0 = maddubs_acc(
        iacc_0,
        blend_0_4(rhs_vec_0123_02, rhs_vec_4567_02),
        _mm256_shuffle_epi32::<0>(lhs_vec_01),
    );
    iacc_0 = maddubs_acc(
        iacc_0,
        blend_4_0(rhs_vec_0123_02, rhs_vec_4567_02),
        _mm256_shuffle_epi32::<85>(lhs_vec_01),
    );
    iacc_0 = maddubs_acc(
        iacc_0,
        blend_0_4(rhs_vec_0123_03, rhs_vec_4567_03),
        _mm256_shuffle_epi32::<170>(lhs_vec_01),
    );
    iacc_0 = maddubs_acc(
        iacc_0,
        blend_4_0(rhs_vec_0123_03, rhs_vec_4567_03),
        _mm256_shuffle_epi32::<255>(lhs_vec_01),
    );
    iacc_0 = _mm256_madd_epi16(iacc_0, scales_0);

    iacc_1 = maddubs_acc(
        iacc_1,
        blend_0_4(rhs_vec_0123_10, rhs_vec_4567_10),
        _mm256_shuffle_epi32::<0>(lhs_vec_10),
    );
    iacc_1 = maddubs_acc(
        iacc_1,
        blend_4_0(rhs_vec_0123_10, rhs_vec_4567_10),
        _mm256_shuffle_epi32::<85>(lhs_vec_10),
    );
    iacc_1 = maddubs_acc(
        iacc_1,
        blend_0_4(rhs_vec_0123_11, rhs_vec_4567_11),
        _mm256_shuffle_epi32::<170>(lhs_vec_10),
    );
    iacc_1 = maddubs_acc(
        iacc_1,
        blend_4_0(rhs_vec_0123_11, rhs_vec_4567_11),
        _mm256_shuffle_epi32::<255>(lhs_vec_10),
    );
    iacc_1 = maddubs_acc(
        iacc_1,
        blend_0_4(rhs_vec_0123_12, rhs_vec_4567_12),
        _mm256_shuffle_epi32::<0>(lhs_vec_11),
    );
    iacc_1 = maddubs_acc(
        iacc_1,
        blend_4_0(rhs_vec_0123_12, rhs_vec_4567_12),
        _mm256_shuffle_epi32::<85>(lhs_vec_11),
    );
    iacc_1 = maddubs_acc(
        iacc_1,
        blend_0_4(rhs_vec_0123_13, rhs_vec_4567_13),
        _mm256_shuffle_epi32::<170>(lhs_vec_11),
    );
    iacc_1 = maddubs_acc(
        iacc_1,
        blend_4_0(rhs_vec_0123_13, rhs_vec_4567_13),
        _mm256_shuffle_epi32::<255>(lhs_vec_11),
    );
    iacc_1 = _mm256_madd_epi16(iacc_1, scales_1);

    let iacc_sb = _mm256_add_epi32(iacc_0, iacc_1);
    let iacc_min_sb = _mm256_madd_epi16(q8s_sb, mins_01);

    *iacc_b = _mm256_add_epi32(*iacc_b, iacc_sb);
    *iacc_min_b = _mm256_add_epi32(*iacc_min_b, iacc_min_sb);
}

#[inline(always)]
unsafe fn q4k_mlp_accumulate_sb_pair(
    b0: &BlockQ4KMlpX8,
    b1: &BlockQ4KMlpX8,
    sb: usize,
    lhs_vec_00: __m256i,
    lhs_vec_01: __m256i,
    lhs_vec_10: __m256i,
    lhs_vec_11: __m256i,
    q8s_sb: __m256i,
    m4b: __m256i,
    iacc_b0: &mut __m256i,
    iacc_min_b0: &mut __m256i,
    iacc_b1: &mut __m256i,
    iacc_min_b1: &mut __m256i,
) {
    let qs0 = b0.qs.as_ptr().add(sb * 256);
    let qs1 = b1.qs.as_ptr().add(sb * 256);

    let mut iacc_0_b0 = _mm256_setzero_si256();
    let mut iacc_1_b0 = _mm256_setzero_si256();
    let mut iacc_0_b1 = _mm256_setzero_si256();
    let mut iacc_1_b1 = _mm256_setzero_si256();

    q4k_mlp_accumulate_qs_pair(
        _mm256_loadu_si256(qs0 as *const __m256i),
        _mm256_loadu_si256(qs0.add(32) as *const __m256i),
        _mm256_loadu_si256(qs1 as *const __m256i),
        _mm256_loadu_si256(qs1.add(32) as *const __m256i),
        _mm256_shuffle_epi32::<0>(lhs_vec_00),
        _mm256_shuffle_epi32::<85>(lhs_vec_00),
        _mm256_shuffle_epi32::<0>(lhs_vec_10),
        _mm256_shuffle_epi32::<85>(lhs_vec_10),
        m4b,
        &mut iacc_0_b0,
        &mut iacc_1_b0,
        &mut iacc_0_b1,
        &mut iacc_1_b1,
    );
    q4k_mlp_accumulate_qs_pair(
        _mm256_loadu_si256(qs0.add(64) as *const __m256i),
        _mm256_loadu_si256(qs0.add(96) as *const __m256i),
        _mm256_loadu_si256(qs1.add(64) as *const __m256i),
        _mm256_loadu_si256(qs1.add(96) as *const __m256i),
        _mm256_shuffle_epi32::<170>(lhs_vec_00),
        _mm256_shuffle_epi32::<255>(lhs_vec_00),
        _mm256_shuffle_epi32::<170>(lhs_vec_10),
        _mm256_shuffle_epi32::<255>(lhs_vec_10),
        m4b,
        &mut iacc_0_b0,
        &mut iacc_1_b0,
        &mut iacc_0_b1,
        &mut iacc_1_b1,
    );
    q4k_mlp_accumulate_qs_pair(
        _mm256_loadu_si256(qs0.add(128) as *const __m256i),
        _mm256_loadu_si256(qs0.add(160) as *const __m256i),
        _mm256_loadu_si256(qs1.add(128) as *const __m256i),
        _mm256_loadu_si256(qs1.add(160) as *const __m256i),
        _mm256_shuffle_epi32::<0>(lhs_vec_01),
        _mm256_shuffle_epi32::<85>(lhs_vec_01),
        _mm256_shuffle_epi32::<0>(lhs_vec_11),
        _mm256_shuffle_epi32::<85>(lhs_vec_11),
        m4b,
        &mut iacc_0_b0,
        &mut iacc_1_b0,
        &mut iacc_0_b1,
        &mut iacc_1_b1,
    );
    q4k_mlp_accumulate_qs_pair(
        _mm256_loadu_si256(qs0.add(192) as *const __m256i),
        _mm256_loadu_si256(qs0.add(224) as *const __m256i),
        _mm256_loadu_si256(qs1.add(192) as *const __m256i),
        _mm256_loadu_si256(qs1.add(224) as *const __m256i),
        _mm256_shuffle_epi32::<170>(lhs_vec_01),
        _mm256_shuffle_epi32::<255>(lhs_vec_01),
        _mm256_shuffle_epi32::<170>(lhs_vec_11),
        _mm256_shuffle_epi32::<255>(lhs_vec_11),
        m4b,
        &mut iacc_0_b0,
        &mut iacc_1_b0,
        &mut iacc_0_b1,
        &mut iacc_1_b1,
    );

    let scales_0_b0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        b0.scales.as_ptr().add(sb * 32) as *const __m128i
    ));
    let scales_1_b0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        b0.scales.as_ptr().add(sb * 32 + 16) as *const __m128i
    ));
    let scales_0_b1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        b1.scales.as_ptr().add(sb * 32) as *const __m128i
    ));
    let scales_1_b1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        b1.scales.as_ptr().add(sb * 32 + 16) as *const __m128i
    ));
    let mins_01_b0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        b0.mins.as_ptr().add(sb * 16) as *const __m128i
    ));
    let mins_01_b1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        b1.mins.as_ptr().add(sb * 16) as *const __m128i
    ));

    let iacc_sb_b0 = _mm256_add_epi32(
        _mm256_madd_epi16(iacc_0_b0, scales_0_b0),
        _mm256_madd_epi16(iacc_1_b0, scales_1_b0),
    );
    let iacc_sb_b1 = _mm256_add_epi32(
        _mm256_madd_epi16(iacc_0_b1, scales_0_b1),
        _mm256_madd_epi16(iacc_1_b1, scales_1_b1),
    );
    let iacc_min_sb_b0 = _mm256_madd_epi16(q8s_sb, mins_01_b0);
    let iacc_min_sb_b1 = _mm256_madd_epi16(q8s_sb, mins_01_b1);

    *iacc_b0 = _mm256_add_epi32(*iacc_b0, iacc_sb_b0);
    *iacc_min_b0 = _mm256_add_epi32(*iacc_min_b0, iacc_min_sb_b0);
    *iacc_b1 = _mm256_add_epi32(*iacc_b1, iacc_sb_b1);
    *iacc_min_b1 = _mm256_add_epi32(*iacc_min_b1, iacc_min_sb_b1);
}

#[inline(always)]
unsafe fn q4k_mlp_accumulate_qs_pair(
    rhs_raw_vec_0123_b0: __m256i,
    rhs_raw_vec_4567_b0: __m256i,
    rhs_raw_vec_0123_b1: __m256i,
    rhs_raw_vec_4567_b1: __m256i,
    lhs_low_0: __m256i,
    lhs_low_1: __m256i,
    lhs_high_0: __m256i,
    lhs_high_1: __m256i,
    m4b: __m256i,
    iacc_low_b0: &mut __m256i,
    iacc_high_b0: &mut __m256i,
    iacc_low_b1: &mut __m256i,
    iacc_high_b1: &mut __m256i,
) {
    let rhs_vec_0123_low_b0 = _mm256_and_si256(rhs_raw_vec_0123_b0, m4b);
    let rhs_vec_4567_low_b0 = _mm256_and_si256(rhs_raw_vec_4567_b0, m4b);
    let rhs_vec_0123_low_b1 = _mm256_and_si256(rhs_raw_vec_0123_b1, m4b);
    let rhs_vec_4567_low_b1 = _mm256_and_si256(rhs_raw_vec_4567_b1, m4b);

    *iacc_low_b0 = maddubs_acc(
        *iacc_low_b0,
        blend_0_4(rhs_vec_0123_low_b0, rhs_vec_4567_low_b0),
        lhs_low_0,
    );
    *iacc_low_b1 = maddubs_acc(
        *iacc_low_b1,
        blend_0_4(rhs_vec_0123_low_b1, rhs_vec_4567_low_b1),
        lhs_low_0,
    );
    *iacc_low_b0 = maddubs_acc(
        *iacc_low_b0,
        blend_4_0(rhs_vec_0123_low_b0, rhs_vec_4567_low_b0),
        lhs_low_1,
    );
    *iacc_low_b1 = maddubs_acc(
        *iacc_low_b1,
        blend_4_0(rhs_vec_0123_low_b1, rhs_vec_4567_low_b1),
        lhs_low_1,
    );

    let rhs_vec_0123_high_b0 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_0123_b0), m4b);
    let rhs_vec_4567_high_b0 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_4567_b0), m4b);
    let rhs_vec_0123_high_b1 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_0123_b1), m4b);
    let rhs_vec_4567_high_b1 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_4567_b1), m4b);

    *iacc_high_b0 = maddubs_acc(
        *iacc_high_b0,
        blend_0_4(rhs_vec_0123_high_b0, rhs_vec_4567_high_b0),
        lhs_high_0,
    );
    *iacc_high_b1 = maddubs_acc(
        *iacc_high_b1,
        blend_0_4(rhs_vec_0123_high_b1, rhs_vec_4567_high_b1),
        lhs_high_0,
    );
    *iacc_high_b0 = maddubs_acc(
        *iacc_high_b0,
        blend_4_0(rhs_vec_0123_high_b0, rhs_vec_4567_high_b0),
        lhs_high_1,
    );
    *iacc_high_b1 = maddubs_acc(
        *iacc_high_b1,
        blend_4_0(rhs_vec_0123_high_b1, rhs_vec_4567_high_b1),
        lhs_high_1,
    );
}

#[inline(always)]
unsafe fn store_q4k_mlp_x8(acc_row: __m256, acc_min: __m256, dst: &mut [f32]) {
    debug_assert_eq!(dst.len(), X8);
    let final_permute_mask = _mm256_set_epi32(7, 5, 3, 1, 6, 4, 2, 0);
    let acc_row = _mm256_permutevar8x32_ps(acc_row, final_permute_mask);
    _mm256_storeu_ps(dst.as_mut_ptr(), _mm256_sub_ps(acc_row, acc_min));
}

unsafe fn dot_q4k_q8k_x8(blocks: &[BlockQ4Kx8], q8: &[BlockQ8K], dst: &mut [f32]) {
    debug_assert_eq!(blocks.len(), q8.len());
    debug_assert_eq!(dst.len(), X8);

    let m4b = _mm256_set1_epi8(0x0f);
    let scale_mask = _mm_set_epi8(7, 7, 3, 3, 6, 6, 2, 2, 5, 5, 1, 1, 4, 4, 0, 0);
    let final_permute_mask = _mm256_set_epi32(7, 5, 3, 1, 6, 4, 2, 0);

    let mut acc_row = _mm256_setzero_ps();
    let mut acc_min_rows = _mm256_setzero_ps();

    for (b, a) in blocks.iter().zip(q8.iter()) {
        let row_scale_f32 = _mm256_set1_ps(a.d);
        let col_scale_f32 = load_f16x8_rearranged(&b.d);
        let col_dmin_f32 = load_f16x8(&b.dmin);

        let mut iacc_b = _mm256_setzero_si256();
        let mut iacc_min_b = _mm256_setzero_si256();

        let q8sums = _mm256_loadu_si256(a.bsums.as_ptr() as *const __m256i);
        let mut q8s = _mm256_castsi128_si256(_mm_hadd_epi16(
            _mm256_castsi256_si128(q8sums),
            _mm256_extracti128_si256::<1>(q8sums),
        ));
        q8s = _mm256_permute2f128_si256::<0>(q8s, q8s);

        for sb in 0..QK_K / 64 {
            let qs = b.qs.as_ptr().add(sb * 256);
            let rhs_raw_vec_0123_0 = _mm256_loadu_si256(qs as *const __m256i);
            let rhs_raw_vec_4567_0 = _mm256_loadu_si256(qs.add(32) as *const __m256i);
            let rhs_raw_vec_0123_1 = _mm256_loadu_si256(qs.add(64) as *const __m256i);
            let rhs_raw_vec_4567_1 = _mm256_loadu_si256(qs.add(96) as *const __m256i);
            let rhs_raw_vec_0123_2 = _mm256_loadu_si256(qs.add(128) as *const __m256i);
            let rhs_raw_vec_4567_2 = _mm256_loadu_si256(qs.add(160) as *const __m256i);
            let rhs_raw_vec_0123_3 = _mm256_loadu_si256(qs.add(192) as *const __m256i);
            let rhs_raw_vec_4567_3 = _mm256_loadu_si256(qs.add(224) as *const __m256i);

            let rhs_vec_0123_00 = _mm256_and_si256(rhs_raw_vec_0123_0, m4b);
            let rhs_vec_4567_00 = _mm256_and_si256(rhs_raw_vec_4567_0, m4b);
            let rhs_vec_0123_01 = _mm256_and_si256(rhs_raw_vec_0123_1, m4b);
            let rhs_vec_4567_01 = _mm256_and_si256(rhs_raw_vec_4567_1, m4b);
            let rhs_vec_0123_02 = _mm256_and_si256(rhs_raw_vec_0123_2, m4b);
            let rhs_vec_4567_02 = _mm256_and_si256(rhs_raw_vec_4567_2, m4b);
            let rhs_vec_0123_03 = _mm256_and_si256(rhs_raw_vec_0123_3, m4b);
            let rhs_vec_4567_03 = _mm256_and_si256(rhs_raw_vec_4567_3, m4b);

            let rhs_vec_0123_10 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_0123_0), m4b);
            let rhs_vec_4567_10 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_4567_0), m4b);
            let rhs_vec_0123_11 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_0123_1), m4b);
            let rhs_vec_4567_11 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_4567_1), m4b);
            let rhs_vec_0123_12 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_0123_2), m4b);
            let rhs_vec_4567_12 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_4567_2), m4b);
            let rhs_vec_0123_13 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_0123_3), m4b);
            let rhs_vec_4567_13 = _mm256_and_si256(_mm256_srli_epi16::<4>(rhs_raw_vec_4567_3), m4b);

            let mins_and_scales_0 =
                _mm_loadu_si128(b.scales.as_ptr().add(sb * 32) as *const __m128i);
            let scales_rearrange_0 = _mm_shuffle_epi8(mins_and_scales_0, scale_mask);
            let scales_0 = _mm256_cvtepu8_epi16(scales_rearrange_0);

            let mins_and_scales_1 =
                _mm_loadu_si128(b.scales.as_ptr().add(sb * 32 + 16) as *const __m128i);
            let scales_rearrange_1 = _mm_shuffle_epi8(mins_and_scales_1, scale_mask);
            let scales_1 = _mm256_cvtepu8_epi16(scales_rearrange_1);

            let mins_01 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(
                _mm_shuffle_epi32::<78>(mins_and_scales_0),
                _mm_shuffle_epi32::<78>(mins_and_scales_1),
            ));

            let q8_ptr = a.qs.as_ptr().add(sb * 64);
            let mut lhs_vec_00 = _mm256_castsi128_si256(_mm_loadu_si128(q8_ptr as *const __m128i));
            let mut lhs_vec_01 =
                _mm256_castsi128_si256(_mm_loadu_si128(q8_ptr.add(16) as *const __m128i));
            let mut lhs_vec_10 =
                _mm256_castsi128_si256(_mm_loadu_si128(q8_ptr.add(32) as *const __m128i));
            let mut lhs_vec_11 =
                _mm256_castsi128_si256(_mm_loadu_si128(q8_ptr.add(48) as *const __m128i));

            lhs_vec_00 = _mm256_permute2f128_si256::<0>(lhs_vec_00, lhs_vec_00);
            lhs_vec_01 = _mm256_permute2f128_si256::<0>(lhs_vec_01, lhs_vec_01);
            lhs_vec_10 = _mm256_permute2f128_si256::<0>(lhs_vec_10, lhs_vec_10);
            lhs_vec_11 = _mm256_permute2f128_si256::<0>(lhs_vec_11, lhs_vec_11);

            let mut iacc_0 = _mm256_setzero_si256();
            let mut iacc_1 = _mm256_setzero_si256();

            iacc_0 = maddubs_acc(
                iacc_0,
                blend_0_4(rhs_vec_0123_00, rhs_vec_4567_00),
                _mm256_shuffle_epi32::<0>(lhs_vec_00),
            );
            iacc_0 = maddubs_acc(
                iacc_0,
                blend_4_0(rhs_vec_0123_00, rhs_vec_4567_00),
                _mm256_shuffle_epi32::<85>(lhs_vec_00),
            );
            iacc_0 = maddubs_acc(
                iacc_0,
                blend_0_4(rhs_vec_0123_01, rhs_vec_4567_01),
                _mm256_shuffle_epi32::<170>(lhs_vec_00),
            );
            iacc_0 = maddubs_acc(
                iacc_0,
                blend_4_0(rhs_vec_0123_01, rhs_vec_4567_01),
                _mm256_shuffle_epi32::<255>(lhs_vec_00),
            );
            iacc_0 = maddubs_acc(
                iacc_0,
                blend_0_4(rhs_vec_0123_02, rhs_vec_4567_02),
                _mm256_shuffle_epi32::<0>(lhs_vec_01),
            );
            iacc_0 = maddubs_acc(
                iacc_0,
                blend_4_0(rhs_vec_0123_02, rhs_vec_4567_02),
                _mm256_shuffle_epi32::<85>(lhs_vec_01),
            );
            iacc_0 = maddubs_acc(
                iacc_0,
                blend_0_4(rhs_vec_0123_03, rhs_vec_4567_03),
                _mm256_shuffle_epi32::<170>(lhs_vec_01),
            );
            iacc_0 = maddubs_acc(
                iacc_0,
                blend_4_0(rhs_vec_0123_03, rhs_vec_4567_03),
                _mm256_shuffle_epi32::<255>(lhs_vec_01),
            );
            iacc_0 = _mm256_madd_epi16(iacc_0, scales_0);

            iacc_1 = maddubs_acc(
                iacc_1,
                blend_0_4(rhs_vec_0123_10, rhs_vec_4567_10),
                _mm256_shuffle_epi32::<0>(lhs_vec_10),
            );
            iacc_1 = maddubs_acc(
                iacc_1,
                blend_4_0(rhs_vec_0123_10, rhs_vec_4567_10),
                _mm256_shuffle_epi32::<85>(lhs_vec_10),
            );
            iacc_1 = maddubs_acc(
                iacc_1,
                blend_0_4(rhs_vec_0123_11, rhs_vec_4567_11),
                _mm256_shuffle_epi32::<170>(lhs_vec_10),
            );
            iacc_1 = maddubs_acc(
                iacc_1,
                blend_4_0(rhs_vec_0123_11, rhs_vec_4567_11),
                _mm256_shuffle_epi32::<255>(lhs_vec_10),
            );
            iacc_1 = maddubs_acc(
                iacc_1,
                blend_0_4(rhs_vec_0123_12, rhs_vec_4567_12),
                _mm256_shuffle_epi32::<0>(lhs_vec_11),
            );
            iacc_1 = maddubs_acc(
                iacc_1,
                blend_4_0(rhs_vec_0123_12, rhs_vec_4567_12),
                _mm256_shuffle_epi32::<85>(lhs_vec_11),
            );
            iacc_1 = maddubs_acc(
                iacc_1,
                blend_0_4(rhs_vec_0123_13, rhs_vec_4567_13),
                _mm256_shuffle_epi32::<170>(lhs_vec_11),
            );
            iacc_1 = maddubs_acc(
                iacc_1,
                blend_4_0(rhs_vec_0123_13, rhs_vec_4567_13),
                _mm256_shuffle_epi32::<255>(lhs_vec_11),
            );
            iacc_1 = _mm256_madd_epi16(iacc_1, scales_1);

            let iacc_sb = _mm256_add_epi32(iacc_0, iacc_1);
            let q8s_sb = _mm256_shuffle_epi32::<0>(q8s);
            let iacc_min_sb = _mm256_madd_epi16(q8s_sb, mins_01);
            q8s = _mm256_bsrli_epi128::<4>(q8s);

            iacc_b = _mm256_add_epi32(iacc_b, iacc_sb);
            iacc_min_b = _mm256_add_epi32(iacc_min_b, iacc_min_sb);
        }

        acc_row = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(iacc_b),
            _mm256_mul_ps(col_scale_f32, row_scale_f32),
            acc_row,
        );
        acc_min_rows = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(iacc_min_b),
            _mm256_mul_ps(col_dmin_f32, row_scale_f32),
            acc_min_rows,
        );
    }

    acc_row = _mm256_permutevar8x32_ps(acc_row, final_permute_mask);
    _mm256_storeu_ps(dst.as_mut_ptr(), _mm256_sub_ps(acc_row, acc_min_rows));
}

#[inline(always)]
unsafe fn maddubs_acc(acc: __m256i, x: __m256i, y: __m256i) -> __m256i {
    _mm256_add_epi16(acc, _mm256_maddubs_epi16(x, y))
}

#[inline(always)]
unsafe fn blend_0_4(a: __m256i, b: __m256i) -> __m256i {
    _mm256_blend_epi32::<170>(a, _mm256_shuffle_epi32::<177>(b))
}

#[inline(always)]
unsafe fn blend_4_0(a: __m256i, b: __m256i) -> __m256i {
    _mm256_blend_epi32::<170>(_mm256_shuffle_epi32::<177>(a), b)
}

#[inline(always)]
unsafe fn load_f16x8(values: &[f16; X8]) -> __m256 {
    let values = [
        values[0].to_f32(),
        values[1].to_f32(),
        values[2].to_f32(),
        values[3].to_f32(),
        values[4].to_f32(),
        values[5].to_f32(),
        values[6].to_f32(),
        values[7].to_f32(),
    ];
    _mm256_loadu_ps(values.as_ptr())
}

#[inline(always)]
unsafe fn load_f16x8_rearranged(values: &[f16; X8]) -> __m256 {
    let values = [
        values[0].to_f32(),
        values[4].to_f32(),
        values[1].to_f32(),
        values[5].to_f32(),
        values[2].to_f32(),
        values[6].to_f32(),
        values[3].to_f32(),
        values[7].to_f32(),
    ];
    _mm256_loadu_ps(values.as_ptr())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_bsums_match_qs(blocks: &[BlockQ8K]) {
        for block in blocks {
            for (idx, q) in block.qs.chunks_exact(16).enumerate() {
                let sum = q.iter().map(|&v| v as i16).sum::<i16>();
                assert_eq!(block.bsums[idx], sum);
            }
        }
    }

    fn assert_quantized_q8k_matches_scalar(row: &[f32]) {
        let k_blocks = row.len() / QK_K;
        let mut expected = vec![BlockQ8K::zeros(); k_blocks];
        BlockQ8K::from_float(row, &mut expected);

        let mut actual = vec![BlockQ8K::zeros(); k_blocks];
        for block in actual.iter_mut() {
            block.d = 1.25;
            block.qs.fill(17);
            block.bsums.fill(1234);
        }

        quantize_lhs_f32_into(row, 1, row.len(), k_blocks, &mut actual);
        assert_eq!(actual, expected);
        assert_bsums_match_qs(&actual);
    }

    fn next_random(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let value = (*seed >> 32) as u32;
        (value as f32 / u32::MAX as f32 - 0.5) * 19.0
    }

    #[test]
    fn quantized_q8k_avx2_row_quantizer_matches_scalar_random_rows() {
        let mut seed = 0x5eed_1234_abcd_9876;
        let mut row = vec![0f32; QK_K * 4];
        for value in row.iter_mut() {
            *value = next_random(&mut seed);
        }
        assert_quantized_q8k_matches_scalar(&row);
    }

    #[test]
    fn quantized_q8k_avx2_row_quantizer_clears_zero_rows() {
        let row = vec![0f32; QK_K * 2];
        assert_quantized_q8k_matches_scalar(&row);
    }

    #[test]
    fn quantized_q8k_avx2_row_quantizer_handles_positive_maximum() {
        let mut row = vec![0.125f32; QK_K];
        row[17] = -7.25;
        row[219] = 9.5;
        assert_quantized_q8k_matches_scalar(&row);
    }

    #[test]
    fn quantized_q8k_avx2_row_quantizer_handles_negative_maximum() {
        let mut row = vec![-0.125f32; QK_K];
        row[17] = 7.25;
        row[219] = -9.5;
        assert_quantized_q8k_matches_scalar(&row);
    }

    #[test]
    fn q4k_mlp_pair_kernel_matches_existing_x16_kernel() {
        let k_blocks = 3;
        let k = k_blocks * QK_K;
        let mut seed = 0x1234_5678_9abc_def0;
        let mut rhs_blocks = vec![BlockQ4K::zeros(); X16 * k_blocks];

        for row in 0..X16 {
            let mut values = vec![0f32; k];
            for value in values.iter_mut() {
                *value = next_random(&mut seed);
            }
            BlockQ4K::from_float(
                &values,
                &mut rhs_blocks[row * k_blocks..(row + 1) * k_blocks],
            );
        }

        let mut blocks = Vec::with_capacity(k_blocks * 2);
        for half in 0..2 {
            let half_base = half * X8 * k_blocks;
            for k_block in 0..k_blocks {
                let input = [
                    &rhs_blocks[half_base + k_block],
                    &rhs_blocks[half_base + k_blocks + k_block],
                    &rhs_blocks[half_base + 2 * k_blocks + k_block],
                    &rhs_blocks[half_base + 3 * k_blocks + k_block],
                    &rhs_blocks[half_base + 4 * k_blocks + k_block],
                    &rhs_blocks[half_base + 5 * k_blocks + k_block],
                    &rhs_blocks[half_base + 6 * k_blocks + k_block],
                    &rhs_blocks[half_base + 7 * k_blocks + k_block],
                ];
                blocks.push(BlockQ4KMlpX8::from_q4k_blocks(input));
            }
        }

        let mut lhs = vec![0f32; k];
        for value in lhs.iter_mut() {
            *value = next_random(&mut seed);
        }
        let mut q8 = vec![BlockQ8K::zeros(); k_blocks];
        quantize_lhs_f32_into(&lhs, 1, k, k_blocks, &mut q8);

        let mut expected = [0f32; X16];
        let mut actual = [0f32; X16];
        unsafe {
            dot_q4k_q8k_mlp_x16(&blocks, &q8, &mut expected);
            dot_q4k_q8k_mlp_pair_x16(&blocks, &q8, &mut actual);
        }

        let max_abs_diff = expected
            .iter()
            .zip(actual.iter())
            .map(|(expected, actual)| (expected - actual).abs())
            .fold(0f32, f32::max);
        assert!(
            max_abs_diff <= 1e-5,
            "pairwise Q4_K MLP kernel differed from existing x16 kernel by {max_abs_diff}"
        );
    }

    fn random_repacked_q4k_mlp(n: usize, k_blocks: usize, seed: &mut u64) -> RepackedQ4KMlp {
        assert_eq!(n % X16, 0);
        let k = k_blocks * QK_K;
        let mut rhs_blocks = vec![BlockQ4K::zeros(); n * k_blocks];
        for row in 0..n {
            let mut values = vec![0f32; k];
            for value in values.iter_mut() {
                *value = next_random(seed);
            }
            BlockQ4K::from_float(
                &values,
                &mut rhs_blocks[row * k_blocks..(row + 1) * k_blocks],
            );
        }

        let mut blocks = Vec::with_capacity((n / X16) * k_blocks * 2);
        for row_group in 0..n / X16 {
            let row_base = row_group * X16 * k_blocks;
            for half in 0..2 {
                let half_base = row_base + half * X8 * k_blocks;
                for k_block in 0..k_blocks {
                    let input = [
                        &rhs_blocks[half_base + k_block],
                        &rhs_blocks[half_base + k_blocks + k_block],
                        &rhs_blocks[half_base + 2 * k_blocks + k_block],
                        &rhs_blocks[half_base + 3 * k_blocks + k_block],
                        &rhs_blocks[half_base + 4 * k_blocks + k_block],
                        &rhs_blocks[half_base + 5 * k_blocks + k_block],
                        &rhs_blocks[half_base + 6 * k_blocks + k_block],
                        &rhs_blocks[half_base + 7 * k_blocks + k_block],
                    ];
                    blocks.push(BlockQ4KMlpX8::from_q4k_blocks(input));
                }
            }
        }

        RepackedQ4KMlp {
            n,
            k,
            k_blocks,
            blocks,
        }
    }

    #[test]
    fn q4k_mlp_pair_forward_matches_independent_matmuls() -> Result<()> {
        let n = X16 * 2;
        let k_blocks = 3;
        let k = k_blocks * QK_K;
        let mut seed = 0x0bad_f00d_1234_5678;
        let gate = random_repacked_q4k_mlp(n, k_blocks, &mut seed);
        let up = random_repacked_q4k_mlp(n, k_blocks, &mut seed);
        let mut lhs = vec![0f32; k];
        for value in lhs.iter_mut() {
            *value = next_random(&mut seed);
        }

        let mut expected_gate = vec![0f32; n];
        let mut expected_up = vec![0f32; n];
        let mut actual_gate = vec![0f32; n];
        let mut actual_up = vec![0f32; n];

        gate.forward_f32_slice_into(&lhs, 1, &mut expected_gate)?;
        up.forward_f32_slice_into(&lhs, 1, &mut expected_up)?;
        gate.forward_pair_f32_slice_into(&up, &lhs, 1, &mut actual_gate, &mut actual_up)?;

        let max_abs_diff = expected_gate
            .iter()
            .chain(expected_up.iter())
            .zip(actual_gate.iter().chain(actual_up.iter()))
            .map(|(expected, actual)| (expected - actual).abs())
            .fold(0f32, f32::max);
        assert!(
            max_abs_diff <= 1e-5,
            "paired Q4_K MLP forward differed from independent matmuls by {max_abs_diff}"
        );
        Ok(())
    }
}
