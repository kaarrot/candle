use crate::{
    backend::BackendStorage, CpuStorage, DType, Device, Result, Shape, Storage, Tensor, D,
};
use k_quants::*;
use std::borrow::Cow;

#[cfg(target_feature = "avx2")]
pub mod avx;
mod dummy_cuda;
mod dummy_metal;
pub mod ggml_file;
pub mod gguf_file;
pub mod imatrix_file;
pub mod k_quants;
#[cfg(feature = "metal")]
pub mod metal;
#[cfg(not(target_arch = "wasm32"))]
pub mod tokenizer;
#[cfg(not(feature = "metal"))]
mod metal {
    pub use super::dummy_metal::*;
}
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "cuda")]
pub mod fast_mmq;
#[cfg(feature = "cuda")]
pub mod fast_mmvq;
#[cfg(not(feature = "cuda"))]
mod cuda {
    pub use super::dummy_cuda::*;
}

#[cfg(target_feature = "neon")]
pub mod neon;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
mod q4k_repack;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
mod q6k_repack;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
mod q8k_repack;
#[cfg(target_feature = "simd128")]
pub mod simd128;
pub mod utils;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
mod worker_pool;
use half::{bf16, f16};

pub use k_quants::GgmlType;

pub fn dump_q4k_repack_profile() {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    q4k_repack::dump_profile();
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    q6k_repack::dump_profile();
}

fn as_t_slice<T>(data: Cow<'_, [u8]>) -> &[T] {
    let size = std::mem::size_of::<T>();
    assert_eq!(
        data.len() % size,
        0,
        "Data length must be a multiple of T's size"
    );
    let ptr = data.as_ptr();
    assert_eq!(
        (ptr as usize) % std::mem::align_of::<T>(),
        0,
        "Data pointer must be aligned to T's alignment"
    );
    unsafe { std::slice::from_raw_parts(ptr as *const T, data.len() / size) }
}

pub struct QTensor {
    storage: QStorage,
    shape: Shape,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    repacked_q4k_x8: Option<std::sync::Arc<q4k_repack::RepackedQ4Kx8>>,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    repacked_q4k_mlp: Option<std::sync::Arc<q4k_repack::RepackedQ4KMlp>>,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    repacked_q6k_x8: Option<std::sync::Arc<q6k_repack::RepackedQ6Kx8>>,
}

impl Device {
    fn qzeros(&self, elem_count: usize, dtype: GgmlDType) -> Result<QStorage> {
        match self {
            Device::Cpu => {
                let storage = dtype.cpu_zeros(elem_count);
                Ok(QStorage::Cpu(storage))
            }
            Device::Metal(metal) => {
                let storage = metal::QMetalStorage::zeros(metal, elem_count, dtype)?;
                Ok(QStorage::Metal(storage))
            }
            Device::Cuda(cuda) => {
                let storage = cuda::QCudaStorage::zeros(cuda, elem_count, dtype)?;
                Ok(QStorage::Cuda(storage))
            }
        }
    }
}

pub enum QStorage {
    Cpu(Box<dyn QuantizedType>),
    Metal(metal::QMetalStorage),
    Cuda(cuda::QCudaStorage),
}

impl QStorage {
    pub fn from_data(data: Cow<'_, [u8]>, device: &Device, dtype: GgmlDType) -> Result<Self> {
        match device {
            Device::Cpu => Ok(Self::Cpu(dtype.from_data(data))),
            Device::Metal(d) => match dtype {
                GgmlDType::F32 => metal::load_quantized(d, as_t_slice::<f32>(data)),
                GgmlDType::F16 => metal::load_quantized(d, as_t_slice::<f16>(data)),
                GgmlDType::Q4_0 => metal::load_quantized(d, as_t_slice::<BlockQ4_0>(data)),
                GgmlDType::Q4_1 => metal::load_quantized(d, as_t_slice::<BlockQ4_1>(data)),
                GgmlDType::Q5_0 => metal::load_quantized(d, as_t_slice::<BlockQ5_0>(data)),
                GgmlDType::Q5_1 => metal::load_quantized(d, as_t_slice::<BlockQ5_1>(data)),
                GgmlDType::Q8_0 => metal::load_quantized(d, as_t_slice::<BlockQ8_0>(data)),
                GgmlDType::Q8_1 => metal::load_quantized(d, as_t_slice::<BlockQ8_1>(data)),
                GgmlDType::Q2K => metal::load_quantized(d, as_t_slice::<BlockQ2K>(data)),
                GgmlDType::Q3K => metal::load_quantized(d, as_t_slice::<BlockQ3K>(data)),
                GgmlDType::Q4K => metal::load_quantized(d, as_t_slice::<BlockQ4K>(data)),
                GgmlDType::Q5K => metal::load_quantized(d, as_t_slice::<BlockQ5K>(data)),
                GgmlDType::Q6K => metal::load_quantized(d, as_t_slice::<BlockQ6K>(data)),
                GgmlDType::Q8K => metal::load_quantized(d, as_t_slice::<BlockQ8K>(data)),
                GgmlDType::BF16 => metal::load_quantized(d, as_t_slice::<bf16>(data)),
            },
            Device::Cuda(d) => match dtype {
                GgmlDType::F32 => cuda::load_quantized(d, as_t_slice::<f32>(data)),
                GgmlDType::F16 => cuda::load_quantized(d, as_t_slice::<f16>(data)),
                GgmlDType::Q4_0 => cuda::load_quantized(d, as_t_slice::<BlockQ4_0>(data)),
                GgmlDType::Q4_1 => cuda::load_quantized(d, as_t_slice::<BlockQ4_1>(data)),
                GgmlDType::Q5_0 => cuda::load_quantized(d, as_t_slice::<BlockQ5_0>(data)),
                GgmlDType::Q5_1 => cuda::load_quantized(d, as_t_slice::<BlockQ5_1>(data)),
                GgmlDType::Q8_0 => cuda::load_quantized(d, as_t_slice::<BlockQ8_0>(data)),
                GgmlDType::Q8_1 => cuda::load_quantized(d, as_t_slice::<BlockQ8_1>(data)),
                GgmlDType::Q2K => cuda::load_quantized(d, as_t_slice::<BlockQ2K>(data)),
                GgmlDType::Q3K => cuda::load_quantized(d, as_t_slice::<BlockQ3K>(data)),
                GgmlDType::Q4K => cuda::load_quantized(d, as_t_slice::<BlockQ4K>(data)),
                GgmlDType::Q5K => cuda::load_quantized(d, as_t_slice::<BlockQ5K>(data)),
                GgmlDType::Q6K => cuda::load_quantized(d, as_t_slice::<BlockQ6K>(data)),
                GgmlDType::Q8K => cuda::load_quantized(d, as_t_slice::<BlockQ8K>(data)),
                GgmlDType::BF16 => cuda::load_quantized(d, as_t_slice::<bf16>(data)),
            },
        }
    }

    fn block_size(&self) -> usize {
        match self {
            QStorage::Cpu(storage) => storage.block_size(),
            QStorage::Metal(storage) => storage.dtype().block_size(),
            QStorage::Cuda(storage) => storage.dtype().block_size(),
        }
    }

    fn dtype(&self) -> GgmlDType {
        match self {
            QStorage::Cpu(storage) => storage.dtype(),
            QStorage::Metal(storage) => storage.dtype(),
            QStorage::Cuda(storage) => storage.dtype(),
        }
    }

    fn device(&self) -> Device {
        match self {
            QStorage::Cpu(_storage) => Device::Cpu,
            QStorage::Metal(storage) => Device::Metal(storage.device().clone()),
            QStorage::Cuda(storage) => Device::Cuda(storage.device().clone()),
        }
    }

    fn size_in_bytes(&self) -> usize {
        match self {
            QStorage::Cpu(storage) => storage.storage_size_in_bytes(),
            QStorage::Metal(storage) => storage.storage_size_in_bytes(),
            QStorage::Cuda(storage) => storage.storage_size_in_bytes(),
        }
    }

    fn quantize(&mut self, src: &Storage) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float(src.as_slice::<f32>()?);
            }
            (QStorage::Metal(storage), Storage::Metal(src)) => storage.quantize(src)?,
            (QStorage::Cuda(storage), Storage::Cuda(src)) => storage.quantize(src)?,
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    fn quantize_imatrix(
        &mut self,
        src: &Storage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float_imatrix(src.as_slice::<f32>()?, imatrix_weights, n_per_row);
            }
            (QStorage::Metal(storage), Storage::Metal(src)) => {
                storage.quantize_imatrix(src, imatrix_weights, n_per_row)?
            }
            (QStorage::Cuda(storage), Storage::Cuda(src)) => {
                storage.quantize_imatrix(src, imatrix_weights, n_per_row)?
            }
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    fn quantize_onto(&mut self, src: &Storage) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float(src.as_slice::<f32>()?);
            }
            (QStorage::Metal(storage), Storage::Cpu(src)) => storage.quantize_onto(src)?,
            (QStorage::Cuda(storage), Storage::Cpu(src)) => storage.quantize_onto(src)?,
            _ => crate::bail!("Invalid quantize source storage locations: not on cpu"),
        }
        Ok(())
    }

    fn quantize_imatrix_onto(
        &mut self,
        src: &Storage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float_imatrix(src.as_slice::<f32>()?, imatrix_weights, n_per_row);
            }
            (QStorage::Metal(storage), Storage::Cpu(src)) => {
                storage.quantize_imatrix_onto(src, imatrix_weights, n_per_row)?
            }
            (QStorage::Cuda(storage), Storage::Cpu(src)) => {
                storage.quantize_imatrix_onto(src, imatrix_weights, n_per_row)?
            }
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    fn dequantize(&self, elem_count: usize) -> Result<Storage> {
        match self {
            QStorage::Cpu(storage) => Ok(Storage::Cpu(storage.dequantize(elem_count)?)),
            QStorage::Metal(storage) => Ok(Storage::Metal(storage.dequantize(elem_count)?)),
            QStorage::Cuda(storage) => Ok(Storage::Cuda(storage.dequantize(elem_count)?)),
        }
    }

    fn dequantize_blocks_into(
        &self,
        block_start: usize,
        block_count: usize,
        dst: &mut [f32],
    ) -> Result<()> {
        match self {
            QStorage::Cpu(storage) => {
                storage.dequantize_blocks_into(block_start, block_count, dst)
            }
            _ => crate::bail!("dequantize_blocks_into only supported for CPU storage"),
        }
    }

    fn data(&self) -> Result<Cow<'_, [u8]>> {
        match self {
            QStorage::Cpu(storage) => {
                let data_ptr = storage.as_ptr();
                let size_in_bytes = storage.storage_size_in_bytes();
                let data = unsafe { std::slice::from_raw_parts(data_ptr, size_in_bytes) };
                Ok(Cow::from(data))
            }
            QStorage::Cuda(storage) => Ok(Cow::from(storage.data()?)),
            QStorage::Metal(storage) => Ok(Cow::from(storage.data()?)),
        }
    }

    pub fn device_ptr(&self) -> Result<*const u8> {
        match self {
            QStorage::Cuda(storage) => storage.device_ptr(),
            QStorage::Metal(_) | QStorage::Cpu(_) => {
                crate::bail!("not implemented");
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub fn device_ptr_with_guard<'a>(
        &'a self,
        stream: &'a crate::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<(
        *const u8,
        crate::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
    )> {
        match self {
            QStorage::Cuda(storage) => storage.device_ptr_with_guard(stream),
            QStorage::Metal(_) | QStorage::Cpu(_) => {
                crate::bail!("not implemented");
            }
        }
    }

    /// Release the underlying quantized blocks of a CPU-resident QStorage.
    /// After this call, dispatch paths that read self.data() or invoke
    /// matmul_t on the original storage will see an empty buffer, so the
    /// caller must guarantee no such path is reachable (e.g. a repacked
    /// copy now owns every consumer). No-op for Metal / Cuda variants.
    #[doc(hidden)]
    pub fn release_blocks(&mut self) {
        if let QStorage::Cpu(storage) = self {
            storage.release_blocks();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlDType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
}

impl GgmlDType {
    pub(crate) fn from_u32(u: u32) -> Result<Self> {
        let dtype = match u {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            // https://github.com/ggerganov/ggml/blob/29d87fc6676e7ed0cdfdec0804b06001d9c2bb44/include/ggml.h#L389
            30 => Self::BF16,
            _ => crate::bail!("unknown dtype for tensor {u}"),
        };
        Ok(dtype)
    }

    pub(crate) fn to_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            // https://github.com/ggerganov/ggml/blob/29d87fc6676e7ed0cdfdec0804b06001d9c2bb44/include/ggml.h#L389
            Self::BF16 => 30,
        }
    }

    /// The block dtype
    pub fn cpu_zeros(&self, elem_count: usize) -> Box<dyn QuantizedType> {
        match self {
            Self::F32 => Box::new(vec![f32::zeros(); elem_count]),
            Self::F16 => Box::new(vec![f16::zeros(); elem_count]),
            Self::Q4_0 => Box::new(vec![BlockQ4_0::zeros(); elem_count / BlockQ4_0::BLCK_SIZE]),
            Self::Q4_1 => Box::new(vec![BlockQ4_1::zeros(); elem_count / BlockQ4_1::BLCK_SIZE]),
            Self::Q5_0 => Box::new(vec![BlockQ5_0::zeros(); elem_count / BlockQ5_0::BLCK_SIZE]),
            Self::Q5_1 => Box::new(vec![BlockQ5_1::zeros(); elem_count / BlockQ5_1::BLCK_SIZE]),
            Self::Q8_0 => Box::new(vec![BlockQ8_0::zeros(); elem_count / BlockQ8_0::BLCK_SIZE]),
            Self::Q8_1 => Box::new(vec![BlockQ8_1::zeros(); elem_count / BlockQ8_1::BLCK_SIZE]),
            Self::Q2K => Box::new(vec![BlockQ2K::zeros(); elem_count / BlockQ2K::BLCK_SIZE]),
            Self::Q3K => Box::new(vec![BlockQ3K::zeros(); elem_count / BlockQ3K::BLCK_SIZE]),
            Self::Q4K => Box::new(vec![BlockQ4K::zeros(); elem_count / BlockQ4K::BLCK_SIZE]),
            Self::Q5K => Box::new(vec![BlockQ5K::zeros(); elem_count / BlockQ5K::BLCK_SIZE]),
            Self::Q6K => Box::new(vec![BlockQ6K::zeros(); elem_count / BlockQ6K::BLCK_SIZE]),
            Self::Q8K => Box::new(vec![BlockQ8K::zeros(); elem_count / BlockQ8K::BLCK_SIZE]),
            Self::BF16 => Box::new(vec![bf16::zeros(); elem_count]),
        }
    }

    pub fn from_data(&self, data: Cow<'_, [u8]>) -> Box<dyn QuantizedType> {
        match self {
            Self::F32 => Box::new(as_t_slice::<f32>(data).to_vec()),
            Self::F16 => Box::new(as_t_slice::<f16>(data).to_vec()),
            Self::Q4_0 => Box::new(as_t_slice::<BlockQ4_0>(data).to_vec()),
            Self::Q4_1 => Box::new(as_t_slice::<BlockQ4_1>(data).to_vec()),
            Self::Q5_0 => Box::new(as_t_slice::<BlockQ5_0>(data).to_vec()),
            Self::Q5_1 => Box::new(as_t_slice::<BlockQ5_1>(data).to_vec()),
            Self::Q8_0 => Box::new(as_t_slice::<BlockQ8_0>(data).to_vec()),
            Self::Q8_1 => Box::new(as_t_slice::<BlockQ8_1>(data).to_vec()),
            Self::Q2K => Box::new(as_t_slice::<BlockQ2K>(data).to_vec()),
            Self::Q3K => Box::new(as_t_slice::<BlockQ3K>(data).to_vec()),
            Self::Q4K => Box::new(as_t_slice::<BlockQ4K>(data).to_vec()),
            Self::Q5K => Box::new(as_t_slice::<BlockQ5K>(data).to_vec()),
            Self::Q6K => Box::new(as_t_slice::<BlockQ6K>(data).to_vec()),
            Self::Q8K => Box::new(as_t_slice::<BlockQ8K>(data).to_vec()),
            Self::BF16 => Box::new(as_t_slice::<bf16>(data).to_vec()),
        }
    }

    /// The type size for blocks in bytes.
    pub fn type_size(&self) -> usize {
        use k_quants::*;
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => std::mem::size_of::<BlockQ4_0>(),
            Self::Q4_1 => std::mem::size_of::<BlockQ4_1>(),
            Self::Q5_0 => std::mem::size_of::<BlockQ5_0>(),
            Self::Q5_1 => std::mem::size_of::<BlockQ5_1>(),
            // https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/ggml.c#L932
            Self::Q8_0 => std::mem::size_of::<BlockQ8_0>(),
            Self::Q8_1 => std::mem::size_of::<BlockQ8_1>(),
            Self::Q2K => std::mem::size_of::<BlockQ2K>(),
            Self::Q3K => std::mem::size_of::<BlockQ3K>(),
            Self::Q4K => std::mem::size_of::<BlockQ4K>(),
            Self::Q5K => std::mem::size_of::<BlockQ5K>(),
            Self::Q6K => std::mem::size_of::<BlockQ6K>(),
            Self::Q8K => std::mem::size_of::<BlockQ8K>(),
        }
    }

    /// The block size, i.e. the number of elements stored in each block.
    pub fn block_size(&self) -> usize {
        match self {
            Self::F32 => 1,
            Self::F16 | Self::BF16 => 1,
            Self::Q4_0 => k_quants::QK4_0,
            Self::Q4_1 => k_quants::QK4_1,
            Self::Q5_0 => k_quants::QK5_0,
            Self::Q5_1 => k_quants::QK5_1,
            Self::Q8_0 => k_quants::QK8_0,
            Self::Q8_1 => k_quants::QK8_1,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K => k_quants::QK_K,
        }
    }
}

// A version of GgmlType without `vec_dot` so that it can be dyn boxed.
pub trait QuantizedType: Send + Sync {
    fn dtype(&self) -> GgmlDType;
    fn matmul_t(&self, mkn: (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()>;
    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()>;
    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage>;
    /// Dequantize a contiguous range of blocks into a caller-provided f32
    /// slice. `dst.len()` must equal `block_count * block_size()`.
    fn dequantize_blocks_into(
        &self,
        block_start: usize,
        block_count: usize,
        dst: &mut [f32],
    ) -> Result<()>;
    /// Drop the underlying quantized blocks, leaving the storage empty.
    /// Used to release the original Q-blocks once a faster repacked
    /// representation owns every dispatch path. After release, all
    /// dispatch methods that read from the original blocks
    /// (matmul_t, matmul_t_f16, dequantize, as_ptr) will return
    /// uninitialized/zero-sized results; callers must ensure no such
    /// path is reachable before invoking.
    fn release_blocks(&mut self);
    fn storage_size_in_bytes(&self) -> usize;
    fn as_ptr(&self) -> *const u8;
    fn block_size(&self) -> usize;
    #[allow(clippy::wrong_self_convention)]
    fn from_float(&mut self, xs: &[f32]);
    #[allow(clippy::wrong_self_convention)]
    fn from_float_imatrix(&mut self, xs: &[f32], imatrix_weights: &[f32], n_per_row: usize);
    fn size(&self) -> usize;
}

impl<T: k_quants::GgmlType + Send + Sync> QuantizedType for Vec<T> {
    fn matmul_t(&self, mkn: (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()> {
        k_quants::matmul(mkn, lhs, self.as_slice(), dst)
    }
    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()> {
        k_quants::matmul_f16(mkn, lhs, self.as_slice(), dst)
    }

    fn size(&self) -> usize {
        self.len() * core::mem::size_of::<T>()
    }

    fn from_float(&mut self, xs: &[f32]) {
        T::from_float(xs, self)
    }

    fn from_float_imatrix(&mut self, xs: &[f32], imatrix_weights: &[f32], n_per_row: usize) {
        T::from_float_imatrix(xs, self, imatrix_weights, n_per_row)
    }

    fn dtype(&self) -> GgmlDType {
        T::DTYPE
    }

    fn block_size(&self) -> usize {
        T::BLCK_SIZE
    }

    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage> {
        let mut ys = vec![0.0f32; elem_count];
        T::to_float(self.as_slice(), &mut ys);
        Ok(CpuStorage::F32(ys))
    }

    fn dequantize_blocks_into(
        &self,
        block_start: usize,
        block_count: usize,
        dst: &mut [f32],
    ) -> Result<()> {
        let expected = block_count.checked_mul(T::BLCK_SIZE).ok_or_else(|| {
            crate::Error::Msg("block count overflow in dequantize_blocks_into".to_string())
        })?;
        if dst.len() != expected {
            crate::bail!(
                "dst length {} mismatched with {} blocks * {} elems",
                dst.len(),
                block_count,
                T::BLCK_SIZE
            )
        }
        let end = block_start.checked_add(block_count).ok_or_else(|| {
            crate::Error::Msg("block range overflow in dequantize_blocks_into".to_string())
        })?;
        if end > self.len() {
            crate::bail!(
                "block range {block_start}..{end} out of bounds for {} blocks",
                self.len()
            )
        }
        T::to_float(&self.as_slice()[block_start..end], dst);
        Ok(())
    }

    fn release_blocks(&mut self) {
        self.clear();
        self.shrink_to_fit();
    }

    fn storage_size_in_bytes(&self) -> usize {
        self.len() * std::mem::size_of::<T>()
    }

    fn as_ptr(&self) -> *const u8 {
        self.as_ptr() as *const u8
    }
}

impl std::fmt::Debug for QTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "QTensor[{:?}; {:?}]", self.shape, self.dtype())
    }
}

fn check_shape(shape: &Shape, block_size: usize) -> Result<()> {
    let dims = shape.dims();
    if dims.is_empty() {
        crate::bail!("scalar tensor cannot be quantized {shape:?}")
    }
    if !dims[dims.len() - 1].is_multiple_of(block_size) {
        crate::bail!(
            "quantized tensor must have their last dim divisible by block size {shape:?} {}",
            block_size
        )
    }
    Ok(())
}

impl QTensor {
    pub fn new<S: Into<Shape>>(storage: QStorage, shape: S) -> Result<Self> {
        let shape = shape.into();
        check_shape(&shape, storage.block_size())?;
        let qtensor = Self {
            storage,
            shape,
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            ))]
            repacked_q4k_x8: None,
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            ))]
            repacked_q4k_mlp: None,
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            ))]
            repacked_q6k_x8: None,
        };
        qtensor.with_repacked_q4k_x8()
    }

    fn with_repacked_q4k_x8(self) -> Result<Self> {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        ))]
        {
            let mut qtensor = self;
            if std::env::var_os("CANDLE_DISABLE_Q4K_REPACK").is_none() {
                if q4k_mlp_repack_policy_enabled(&qtensor) {
                    qtensor.repacked_q4k_mlp =
                        q4k_repack::RepackedQ4KMlp::maybe_from_qtensor(&qtensor)?
                            .map(std::sync::Arc::new);
                }
                qtensor.repacked_q4k_x8 = q4k_repack::RepackedQ4Kx8::maybe_from_qtensor(&qtensor)?
                    .map(std::sync::Arc::new);
            }
            if std::env::var_os("CANDLE_DISABLE_Q6K_REPACK").is_none()
                && q6k_repack_policy_enabled(&qtensor)
            {
                qtensor.repacked_q6k_x8 = q6k_repack::RepackedQ6Kx8::maybe_from_qtensor(&qtensor)?
                    .map(std::sync::Arc::new);
            }
            // Optionally drop the original Q-blocks once a repack covers
            // the m=1 dispatch path. forward_f32_slice_into prefers the
            // repacks unconditionally for Q4_K x8 and Q6_K x8, and only
            // falls through to self.storage when no repack matched. For
            // Llama-style inference the originals become dead weight
            // (~half the model size for Q4_K-heavy models like Llama 3.2
            // 3B Q4_K_M).
            //
            // Disabled by default because QTensor::dequantize() and raw
            // data() still read from self.storage, and downstream code
            // (including this crate's imatrix tests) can rely on those
            // paths. Opt in with CANDLE_RELEASE_QSTORAGE=1 when the
            // memory saving matters more than the full-tensor dequant.
            if std::env::var_os("CANDLE_RELEASE_QSTORAGE").is_some()
                && (qtensor.repacked_q4k_mlp.is_some()
                    || qtensor.repacked_q4k_x8.is_some()
                    || qtensor.repacked_q6k_x8.is_some())
            {
                qtensor.storage.release_blocks();
            }
            Ok(qtensor)
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        )))]
        {
            Ok(self)
        }
    }

    pub fn quantize(src: &Tensor, dtype: GgmlDType) -> Result<Self> {
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = src.to_dtype(crate::DType::F32)?.flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        let mut storage = src.device().qzeros(elem_count, dtype)?;
        storage.quantize(&src.storage())?;
        Self::new(storage, shape.clone())
    }

    pub fn quantize_imatrix(
        src: &Tensor,
        imatrix_weights: &[f32],
        dtype: GgmlDType,
    ) -> Result<Self> {
        // (n_per_row/QK_K-1)*QK_K+(QK_K/32-1)*32+32=n_per_row
        // Size of imatrix == last dim of tensor
        let n_per_row = src.dim(D::Minus1)?;
        if imatrix_weights.len() != n_per_row {
            crate::bail!(
                "imatrix weights must have the same length {} as the last dim of src {}",
                imatrix_weights.len(),
                src.dim(D::Minus1)?
            );
        }

        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = src.to_dtype(crate::DType::F32)?.flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            );
        }
        let mut storage = src.device().qzeros(elem_count, dtype)?;
        storage.quantize_imatrix(&src.storage(), imatrix_weights, n_per_row)?;
        Self::new(storage, shape.clone())
    }

    /// Quantize `src` (currently on the CPU) to a QTensor on `dev`
    pub fn quantize_imatrix_onto(
        src: &Tensor,
        imatrix_weights: &[f32],
        dtype: GgmlDType,
        dev: &Device,
    ) -> Result<Self> {
        if !src.device().is_cpu() {
            crate::bail!(
                "`quantize_onto` expects a `src` to be on the cpu, got {:?}.",
                src.device()
            )
        }
        // (n_per_row/QK_K-1)*QK_K+(QK_K/32-1)*32+32=n_per_row
        // Size of imatrix == last dim of tensor
        let n_per_row = src.dim(D::Minus1)?;
        if imatrix_weights.len() != n_per_row {
            crate::bail!(
                "imatrix weights must have the same length {} as the last dim of src {}",
                imatrix_weights.len(),
                src.dim(D::Minus1)?
            );
        }
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = src.to_dtype(crate::DType::F32)?.flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        // storage is on the `dev`, src is on `cpu`
        let mut storage = dev.qzeros(elem_count, dtype)?;
        storage.quantize_imatrix_onto(&src.storage(), imatrix_weights, n_per_row)?;
        Self::new(storage, shape.clone())
    }

    /// Quantize `src` (currently on the CPU) to a QTensor on `dev`
    pub fn quantize_onto(src: &Tensor, dtype: GgmlDType, dev: &Device) -> Result<Self> {
        if !src.device().is_cpu() {
            crate::bail!(
                "`quantize_onto` expects a `src` to be on the cpu, got {:?}.",
                src.device()
            )
        }
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = src.to_dtype(crate::DType::F32)?.flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        // storage is on the `dev`, src is on `cpu`
        let mut storage = dev.qzeros(elem_count, dtype)?;
        storage.quantize_onto(&src.storage())?;
        Self::new(storage, shape.clone())
    }

    pub fn dtype(&self) -> GgmlDType {
        self.storage.dtype()
    }

    pub fn device(&self) -> Device {
        self.storage.device()
    }

    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Dequantize a single row of a 2D quantized tensor into `dst`. The row's
    /// width (the tensor's last dimension) must be a multiple of the dtype's
    /// block size and equal `dst.len()`. Lets callers (e.g. embedding lookup)
    /// avoid materialising the full dequantized matrix.
    pub fn dequantize_row_into_f32(&self, row: usize, dst: &mut [f32]) -> Result<()> {
        let (vocab_size, row_width) = self.shape.dims2()?;
        if row >= vocab_size {
            crate::bail!("row {row} out of bounds for {vocab_size} rows")
        }
        if dst.len() != row_width {
            crate::bail!(
                "dst length {} mismatched with row width {row_width}",
                dst.len()
            )
        }
        let block_size = self.dtype().block_size();
        if !row_width.is_multiple_of(block_size) {
            crate::bail!(
                "row width {row_width} is not a multiple of block size {block_size}"
            )
        }
        let blocks_per_row = row_width / block_size;
        self.storage
            .dequantize_blocks_into(row * blocks_per_row, blocks_per_row, dst)
    }

    pub fn dequantize(&self, device: &Device) -> Result<Tensor> {
        let storage = self.storage.dequantize(self.shape.elem_count())?;
        let none = crate::op::BackpropOp::none();
        crate::tensor::from_storage(storage, self.shape.clone(), none, false).to_device(device)
    }

    pub fn dequantize_f16(&self, device: &Device) -> Result<Tensor> {
        // In the CUDA case, we have a specialized kernel as this can be useful for volta
        // architectures. https://github.com/huggingface/candle/issues/2136
        match &self.storage {
            QStorage::Cuda(s) => {
                let s = s.dequantize_f16(self.shape.elem_count())?;
                let none = crate::op::BackpropOp::none();
                crate::tensor::from_storage(Storage::Cuda(s), self.shape.clone(), none, false)
                    .to_device(device)
            }
            _ => {
                let s = self.dequantize(device)?.to_dtype(crate::DType::F16)?;
                Ok(s)
            }
        }
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        self.storage.size_in_bytes()
    }

    pub fn data(&self) -> Result<Cow<'_, [u8]>> {
        self.storage.data()
    }

    pub fn indexed_moe_forward(&self, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
        match &self.storage {
            QStorage::Cuda(s) => match (&*x.storage(), &*ids.storage()) {
                (Storage::Cuda(x_storage), Storage::Cuda(ids_storage)) => {
                    let (storage, out_shape) = s.indexed_moe_forward(
                        self.shape(),
                        x_storage,
                        x.layout(),
                        ids_storage,
                        ids.layout(),
                    )?;
                    Ok(crate::tensor::from_storage(
                        Storage::Cuda(storage),
                        out_shape,
                        crate::op::BackpropOp::none(),
                        false,
                    ))
                }
                _ => {
                    panic!("Non-cuda indexed_moe_forward is not implemented!");
                }
            },
            _ => {
                panic!("indexed_moe_forward is not implemented in this platform!");
            }
        }
    }

    pub fn device_ptr(&self) -> Result<*const u8> {
        match &self.storage {
            QStorage::Cuda(storage) => storage.device_ptr(),
            QStorage::Metal(_) | QStorage::Cpu(_) => {
                crate::bail!("not implemented");
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub fn device_ptr_with_guard<'a>(
        &'a self,
        stream: &'a crate::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<(
        *const u8,
        crate::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
    )> {
        self.storage.device_ptr_with_guard(stream)
    }

    #[doc(hidden)]
    pub fn is_f32_slice_eligible(&self) -> bool {
        matches!(&self.storage, QStorage::Cpu(_)) && self.shape.rank() == 2
    }

    #[doc(hidden)]
    pub fn forward_f32_into(&self, xs: &Tensor, dst: &mut [f32]) -> Result<Shape> {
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
        let (n, k) = self.shape.dims2()?;
        if last_k != k {
            crate::bail!("input tensor {layout:?} incompatible with {:?}", self.shape)
        }
        dst_shape.push(n);
        let dst_shape = Shape::from(dst_shape);
        if dst.len() != dst_shape.elem_count() {
            crate::bail!(
                "output slice length {} incompatible with destination shape {dst_shape:?}",
                dst.len()
            )
        }

        let storage = match &*storage {
            Storage::Cpu(storage) => storage,
            _ => crate::bail!("forward_f32_into expects a CPU input tensor"),
        };
        if storage.dtype() != DType::F32 {
            crate::bail!("forward_f32_into expects an f32 input tensor")
        }
        let slice = storage.as_slice::<f32>()?;
        let slice = &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
        self.forward_f32_slice_into(slice, dst_shape.elem_count() / n, k, dst)?;
        Ok(dst_shape)
    }

    #[doc(hidden)]
    pub fn forward_f32_slice_into(
        &self,
        lhs: &[f32],
        m: usize,
        k: usize,
        dst: &mut [f32],
    ) -> Result<usize> {
        let (n, weight_k) = self.shape.dims2()?;
        if k != weight_k {
            crate::bail!(
                "input dim {k} incompatible with quantized weight {:?}",
                self.shape
            )
        }
        if lhs.len() != m * k {
            crate::bail!(
                "input slice length {} incompatible with ({m}, {k})",
                lhs.len()
            )
        }
        if dst.len() != m * n {
            crate::bail!(
                "output slice length {} incompatible with ({m}, {n})",
                dst.len()
            )
        }

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        ))]
        {
            if let Some(repacked) = self.repacked_q4k_mlp.as_ref() {
                if repacked.should_use_for_m(m) {
                    repacked.forward_f32_slice_into(lhs, m, dst)?;
                    return Ok(n);
                }
            }
            if let Some(repacked) = self.repacked_q6k_x8.as_ref() {
                if repacked.should_use_for_m(m) {
                    repacked.forward_f32_slice_into(lhs, m, dst)?;
                    return Ok(n);
                }
            }
            if let Some(repacked) = self.repacked_q4k_x8.as_ref() {
                repacked.forward_f32_slice_into(lhs, m, dst)?;
                return Ok(n);
            }
        }


        let self_storage = match &self.storage {
            QStorage::Cpu(storage) => storage,
            QStorage::Metal(_) | QStorage::Cuda(_) => {
                crate::bail!("forward_f32_slice_into expects CPU quantized storage")
            }
        };
        self_storage.matmul_t((m, k, n), lhs, dst)?;
        Ok(n)
    }

    #[doc(hidden)]
    pub fn forward_q4k_mlp_pair_f32_slice_into(
        &self,
        other: &Self,
        lhs: &[f32],
        m: usize,
        k: usize,
        dst: &mut [f32],
        other_dst: &mut [f32],
    ) -> Result<bool> {
        if lhs.len() != m * k {
            crate::bail!(
                "input slice length {} incompatible with paired ({m}, {k})",
                lhs.len()
            )
        }

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        ))]
        {
            let (n, weight_k) = self.shape.dims2()?;
            let (other_n, other_k) = other.shape.dims2()?;
            if m != 1 || k != weight_k || k != other_k || n != other_n || (n, k) != (8192, 3072) {
                return Ok(false);
            }
            if dst.len() != n || other_dst.len() != other_n {
                crate::bail!(
                    "output slice lengths ({}, {}) incompatible with paired ({m}, {n})",
                    dst.len(),
                    other_dst.len()
                )
            }
            let Some(repacked) = self.repacked_q4k_mlp.as_ref() else {
                return Ok(false);
            };
            let Some(other_repacked) = other.repacked_q4k_mlp.as_ref() else {
                return Ok(false);
            };
            repacked.forward_pair_f32_slice_into(other_repacked, lhs, m, dst, other_dst)?;
            Ok(true)
        }

        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        )))]
        {
            let _ = (other, dst, other_dst);
            Ok(false)
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
fn q6k_repack_policy_enabled(qtensor: &QTensor) -> bool {
    if qtensor.dtype() != GgmlDType::Q6K || !qtensor.device().is_cpu() {
        return false;
    }
    let Ok((n, k)) = qtensor.shape().dims2() else {
        return false;
    };
    q6k_repack_shape_policy_enabled(n, k)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
fn q4k_mlp_repack_policy_enabled(qtensor: &QTensor) -> bool {
    if qtensor.dtype() != GgmlDType::Q4K || !qtensor.device().is_cpu() {
        return false;
    }
    let Ok((n, k)) = qtensor.shape().dims2() else {
        return false;
    };
    q4k_mlp_repack_shape_policy_enabled(n, k)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
fn q4k_mlp_repack_shape_policy_enabled(n: usize, k: usize) -> bool {
    std::env::var_os("CANDLE_FORCE_Q4K_MLP_REPACK").is_some()
        || q4k_mlp_repack_default_eligible_shape(n, k)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
fn q4k_mlp_repack_default_eligible_shape(n: usize, k: usize) -> bool {
    // Default-enable the Llama 3.2 3B gate/up and ffn_down decode shapes.
    matches!((n, k), (8192, 3072) | (3072, 8192))
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
fn q6k_repack_shape_policy_enabled(n: usize, k: usize) -> bool {
    std::env::var_os("CANDLE_FORCE_Q6K_REPACK").is_some() || q6k_repack_default_eligible_shape(n, k)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
fn q6k_repack_default_eligible_shape(n: usize, k: usize) -> bool {
    n % 8 == 0 && k % 256 == 0 && n <= 8192
}

#[cfg(test)]
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
mod tests {
    use super::*;

    static Q6K_REPACK_TEST_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    static Q4K_MLP_REPACK_TEST_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct EnvGuard {
        old_force: Option<std::ffi::OsString>,
    }

    struct Q4KMlpEnvGuard {
        old_force: Option<std::ffi::OsString>,
        old_disable: Option<std::ffi::OsString>,
    }

    impl EnvGuard {
        fn force_q6k_repack(enabled: bool) -> Self {
            let old_force = std::env::var_os("CANDLE_FORCE_Q6K_REPACK");
            if enabled {
                std::env::set_var("CANDLE_FORCE_Q6K_REPACK", "1");
            } else {
                std::env::remove_var("CANDLE_FORCE_Q6K_REPACK");
            }
            Self { old_force }
        }
    }

    impl Q4KMlpEnvGuard {
        fn set(force: bool, disable_q4k_repack: bool) -> Self {
            let old_force = std::env::var_os("CANDLE_FORCE_Q4K_MLP_REPACK");
            let old_disable = std::env::var_os("CANDLE_DISABLE_Q4K_REPACK");
            if force {
                std::env::set_var("CANDLE_FORCE_Q4K_MLP_REPACK", "1");
            } else {
                std::env::remove_var("CANDLE_FORCE_Q4K_MLP_REPACK");
            }
            if disable_q4k_repack {
                std::env::set_var("CANDLE_DISABLE_Q4K_REPACK", "1");
            } else {
                std::env::remove_var("CANDLE_DISABLE_Q4K_REPACK");
            }
            Self {
                old_force,
                old_disable,
            }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            if let Some(old) = self.old_force.as_ref() {
                std::env::set_var("CANDLE_FORCE_Q6K_REPACK", old);
            } else {
                std::env::remove_var("CANDLE_FORCE_Q6K_REPACK");
            }
        }
    }

    impl Drop for Q4KMlpEnvGuard {
        fn drop(&mut self) {
            if let Some(old) = self.old_force.as_ref() {
                std::env::set_var("CANDLE_FORCE_Q4K_MLP_REPACK", old);
            } else {
                std::env::remove_var("CANDLE_FORCE_Q4K_MLP_REPACK");
            }
            if let Some(old) = self.old_disable.as_ref() {
                std::env::set_var("CANDLE_DISABLE_Q4K_REPACK", old);
            } else {
                std::env::remove_var("CANDLE_DISABLE_Q4K_REPACK");
            }
        }
    }

    fn q6k_qtensor(n: usize, k: usize) -> Result<QTensor> {
        let block = BlockQ6K::zeros();
        let storage = QStorage::Cpu(Box::new(vec![block; n * k / BlockQ6K::BLCK_SIZE]));
        QTensor::new(storage, (n, k))
    }

    fn q4k_qtensor(n: usize, k: usize) -> Result<QTensor> {
        let block = BlockQ4K::zeros();
        let storage = QStorage::Cpu(Box::new(vec![block; n * k / BlockQ4K::BLCK_SIZE]));
        QTensor::new(storage, (n, k))
    }

    #[test]
    fn q4k_mlp_repack_default_policy_only_enables_llama_mlp_decode_shapes() {
        let _lock = Q4K_MLP_REPACK_TEST_ENV_LOCK.lock().unwrap();
        let _env = Q4KMlpEnvGuard::set(false, false);
        assert!(q4k_mlp_repack_shape_policy_enabled(8192, 3072));
        assert!(q4k_mlp_repack_shape_policy_enabled(3072, 8192));
        for (n, k) in [(3072, 3072), (128256, 3072), (8192, 4096)] {
            assert!(
                !q4k_mlp_repack_shape_policy_enabled(n, k),
                "Q4_K MLP shape ({n}, {k}) should not be default-enabled"
            );
        }
    }

    #[test]
    fn q4k_mlp_repack_force_policy_enables_structural_shapes() {
        let _lock = Q4K_MLP_REPACK_TEST_ENV_LOCK.lock().unwrap();
        let _env = Q4KMlpEnvGuard::set(true, false);
        assert!(q4k_mlp_repack_shape_policy_enabled(16, 512));
        assert!(q4k_mlp_repack_shape_policy_enabled(10, 512));
    }

    #[test]
    fn q4k_mlp_repack_construction_respects_force_and_disable() -> Result<()> {
        let _lock = Q4K_MLP_REPACK_TEST_ENV_LOCK.lock().unwrap();
        let _env = Q4KMlpEnvGuard::set(true, false);
        let forced = q4k_qtensor(16, 512)?;
        assert!(forced.repacked_q4k_mlp.is_some());
        assert!(forced.repacked_q4k_x8.is_some());
        drop(_env);

        let _env = Q4KMlpEnvGuard::set(true, false);
        let fallback = q4k_qtensor(10, 512)?;
        assert!(fallback.repacked_q4k_mlp.is_none());
        assert!(fallback.repacked_q4k_x8.is_none());
        drop(_env);

        let _env = Q4KMlpEnvGuard::set(true, true);
        let disabled = q4k_qtensor(16, 512)?;
        assert!(disabled.repacked_q4k_mlp.is_none());
        assert!(disabled.repacked_q4k_x8.is_none());
        Ok(())
    }

    #[test]
    fn q4k_mlp_pair_forward_returns_false_for_unsupported_shape() -> Result<()> {
        let _lock = Q4K_MLP_REPACK_TEST_ENV_LOCK.lock().unwrap();
        let _env = Q4KMlpEnvGuard::set(true, false);
        let gate = QMatMul::from_qtensor(q4k_qtensor(16, 512)?)?;
        let up = QMatMul::from_qtensor(q4k_qtensor(16, 512)?)?;
        let lhs = vec![0f32; 512];
        let mut gate_dst = vec![0f32; 16];
        let mut up_dst = vec![0f32; 16];
        let used_pair = gate.forward_q4k_mlp_pair_f32_slice_into(
            &up,
            &lhs,
            1,
            512,
            &mut gate_dst,
            &mut up_dst,
        )?;
        assert!(!used_pair);
        Ok(())
    }

    #[test]
    fn q6k_repack_default_policy_enables_eligible_shapes() {
        let _lock = Q6K_REPACK_TEST_ENV_LOCK.lock().unwrap();
        let _env = EnvGuard::force_q6k_repack(false);
        for (n, k) in [(3072, 8192), (1024, 3072)] {
            assert!(
                q6k_repack_shape_policy_enabled(n, k),
                "Q6_K shape ({n}, {k}) should be enabled by default"
            );
        }
        // Large n exceeds the default cap of 8192
        assert!(
            !q6k_repack_shape_policy_enabled(128256, 3072),
            "Q6_K output projection (n=128256) should be generic by default"
        );
    }

    #[test]
    fn q6k_repack_force_policy_enables_decode_shapes() {
        let _lock = Q6K_REPACK_TEST_ENV_LOCK.lock().unwrap();
        let _env = EnvGuard::force_q6k_repack(true);
        for (n, k) in [(3072, 8192), (128256, 3072), (1024, 3072)] {
            assert!(
                q6k_repack_shape_policy_enabled(n, k),
                "Q6_K shape ({n}, {k}) should be force-enabled"
            );
        }
    }

    #[test]
    fn q6k_repack_construction_enabled_by_default_for_eligible_shapes() -> Result<()> {
        let _lock = Q6K_REPACK_TEST_ENV_LOCK.lock().unwrap();
        let _env = EnvGuard::force_q6k_repack(false);
        // n=16 % 8 == 0, k=512 % 256 == 0 → eligible by default
        let default_eligible = q6k_qtensor(16, 512)?;
        assert!(default_eligible.repacked_q6k_x8.is_some());

        // n=10 % 8 != 0 → not eligible
        let ineligible = q6k_qtensor(10, 512)?;
        assert!(ineligible.repacked_q6k_x8.is_none());
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub enum QMatMul {
    QTensor(std::sync::Arc<QTensor>),
    Tensor(Tensor),
    TensorF16(Tensor),
}

thread_local! {
    static DEQUANTIZE_ALL: bool = {
        match std::env::var("CANDLE_DEQUANTIZE_ALL") {
            Ok(s) => {
                !s.is_empty() && s != "0"
            },
            Err(_) => false,
        }
    }
}

thread_local! {
    static DEQUANTIZE_ALL_F16: bool = {
        match std::env::var("CANDLE_DEQUANTIZE_ALL_F16") {
            Ok(s) => {
                !s.is_empty() && s != "0"
            },
            Err(_) => false,
        }
    }
}

impl QMatMul {
    pub fn from_arc(qtensor: std::sync::Arc<QTensor>) -> Result<Self> {
        let dequantize = match qtensor.dtype() {
            GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16 => true,
            _ => DEQUANTIZE_ALL.with(|b| *b),
        };
        let t = if dequantize {
            let tensor = qtensor.dequantize(&qtensor.device())?;
            Self::Tensor(tensor)
        } else if DEQUANTIZE_ALL_F16.with(|b| *b) {
            let tensor = qtensor.dequantize_f16(&qtensor.device())?;
            Self::TensorF16(tensor)
        } else {
            Self::QTensor(qtensor)
        };
        Ok(t)
    }

    pub fn from_qtensor(qtensor: QTensor) -> Result<Self> {
        Self::from_arc(std::sync::Arc::new(qtensor))
    }

    pub fn dequantize_f16(&self) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => t.dequantize_f16(&t.device()),
            Self::Tensor(t) => t.to_dtype(DType::F16),
            Self::TensorF16(t) => Ok(t.clone()),
        }
    }

    pub fn forward_via_f16(&self, xs: &Tensor) -> Result<Tensor> {
        let w = self.dequantize_f16()?;
        let in_dtype = xs.dtype();
        let w = match *xs.dims() {
            [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
            [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
            _ => w.t()?,
        };
        xs.to_dtype(DType::F16)?.matmul(&w)?.to_dtype(in_dtype)
    }

    pub fn indexed_moe_forward(&self, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => t.indexed_moe_forward(x, ids),
            _ => {
                panic!("Not implemented!")
            }
        }
    }

    #[doc(hidden)]
    pub fn is_f32_slice_eligible(&self) -> bool {
        match self {
            Self::QTensor(t) => t.is_f32_slice_eligible(),
            Self::Tensor(_) | Self::TensorF16(_) => false,
        }
    }

    #[doc(hidden)]
    pub fn forward_f32_into(&self, xs: &Tensor, dst: &mut [f32]) -> Result<Shape> {
        match self {
            Self::QTensor(t) => t.forward_f32_into(xs, dst),
            Self::Tensor(_) | Self::TensorF16(_) => {
                crate::bail!("forward_f32_into only supports quantized CPU weights")
            }
        }
    }

    #[doc(hidden)]
    pub fn forward_f32_slice_into(
        &self,
        lhs: &[f32],
        m: usize,
        k: usize,
        dst: &mut [f32],
    ) -> Result<usize> {
        match self {
            Self::QTensor(t) => t.forward_f32_slice_into(lhs, m, k, dst),
            Self::Tensor(_) | Self::TensorF16(_) => {
                crate::bail!("forward_f32_slice_into only supports quantized CPU weights")
            }
        }
    }

    #[doc(hidden)]
    pub fn forward_q4k_mlp_pair_f32_slice_into(
        &self,
        other: &Self,
        lhs: &[f32],
        m: usize,
        k: usize,
        dst: &mut [f32],
        other_dst: &mut [f32],
    ) -> Result<bool> {
        match (self, other) {
            (Self::QTensor(t), Self::QTensor(other)) => {
                t.forward_q4k_mlp_pair_f32_slice_into(other, lhs, m, k, dst, other_dst)
            }
            _ => Ok(false),
        }
    }
}

impl crate::CustomOp1 for QTensor {
    fn name(&self) -> &'static str {
        "qmatmul"
    }

    fn cpu_fwd(
        &self,
        storage: &crate::CpuStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::CpuStorage, Shape)> {
        if !layout.is_contiguous() {
            crate::bail!("input tensor is not contiguous {layout:?}")
        }
        let src_shape = layout.shape();
        // self is transposed so n is first then k.
        let (n, k) = self.shape.dims2()?;
        if src_shape.rank() < 2 {
            crate::bail!("input tensor has only one dimension {layout:?}")
        }
        let mut dst_shape = src_shape.dims().to_vec();
        let last_k = dst_shape.pop().unwrap();
        if last_k != k {
            crate::bail!("input tensor {layout:?} incompatible with {:?}", self.shape)
        }
        dst_shape.push(n);
        let dst_shape = Shape::from(dst_shape);
        #[allow(clippy::infallible_destructuring_match)]
        let self_storage = match &self.storage {
            QStorage::Cpu(storage) => storage,
            QStorage::Metal(_) | QStorage::Cuda(_) => crate::bail!("Invalid storage"),
        };
        match storage.dtype() {
            DType::F32 => {
                let slice = storage.as_slice::<f32>()?;
                let slice =
                    &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
                let mut dst_storage = vec![0f32; dst_shape.elem_count()];
                self_storage.matmul_t(
                    (dst_shape.elem_count() / n, k, n),
                    slice,
                    &mut dst_storage,
                )?;
                Ok((crate::CpuStorage::F32(dst_storage), dst_shape))
            }
            DType::F16 => {
                let slice = storage.as_slice::<f16>()?;
                let slice =
                    &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
                let mut dst_storage = vec![f16::ZERO; dst_shape.elem_count()];
                self_storage.matmul_t_f16(
                    (dst_shape.elem_count() / n, k, n),
                    slice,
                    &mut dst_storage,
                )?;
                Ok((crate::CpuStorage::F16(dst_storage), dst_shape))
            }
            _ => crate::bail!("Expected f32/f16"),
        }
    }

    fn metal_fwd(
        &self,
        storage: &crate::MetalStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::MetalStorage, Shape)> {
        let self_storage = match &self.storage {
            QStorage::Metal(metal) => metal,
            _ => unreachable!("Cannot call metal matmul on non metal QTensor"),
        };
        self_storage.fwd(&self.shape, storage, layout)
    }

    fn cuda_fwd(
        &self,
        storage: &crate::CudaStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::CudaStorage, Shape)> {
        let self_storage = match &self.storage {
            QStorage::Cuda(cuda) => cuda,
            _ => unreachable!("Cannot call cuda matmul on non cuda QTensor"),
        };
        self_storage.fwd(&self.shape, storage, layout)
    }
}

impl crate::Module for QMatMul {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => {
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx2",
                    target_feature = "fma"
                ))]
                if xs.device().is_cpu() {
                    if xs.dtype() == DType::F32 {
                        if let Some(repacked) = t.repacked_q4k_mlp.as_ref() {
                            if repacked.should_use_for_shape(xs.shape()) {
                                return repacked.forward(xs);
                            }
                        }
                        if let Some(repacked) = t.repacked_q6k_x8.as_ref() {
                            if repacked.should_use_for_shape(xs.shape()) {
                                return repacked.forward(xs);
                            }
                        }
                    }
                    if let Some(repacked) = t.repacked_q4k_x8.as_ref() {
                        return repacked.forward(xs);
                    }
                }
                xs.apply_op1_no_bwd(t.as_ref())
            }
            Self::Tensor(w) => {
                let w = match *xs.dims() {
                    [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
                    [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
                    _ => w.t()?,
                };
                xs.matmul(&w)
            }
            Self::TensorF16(w) => {
                let in_dtype = xs.dtype();
                let w = match *xs.dims() {
                    [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
                    [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
                    _ => w.t()?,
                };
                xs.to_dtype(DType::F16)?.matmul(&w)?.to_dtype(in_dtype)
            }
        }
    }
}
