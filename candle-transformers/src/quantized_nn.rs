//! Utilities for quanitized network layers
//!
//! This module contains various implementations of standard neural network layers, modules and
//! utilities including embedding, linear layers, and various normalization techniques.
//! Most implementations provide quantized weights support.

use crate::models::with_tracing::QMatMul;
use crate::quantized_var_builder::VarBuilder;
use candle::quantized::QTensor;
use candle::{CpuStorage, DType, Module, Result, Storage, Tensor};
use std::sync::OnceLock;

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[derive(Debug, Clone)]
pub struct Embedding {
    inner: candle_nn::Embedding,
    span: tracing::Span,
}

impl Embedding {
    pub fn new(d1: usize, d2: usize, vb: VarBuilder) -> Result<Self> {
        let embeddings = vb.get((d1, d2), "weight")?.dequantize(vb.device())?;
        let inner = candle_nn::Embedding::new(embeddings, d2);
        let span = tracing::span!(tracing::Level::TRACE, "embedding");
        Ok(Self { inner, span })
    }

    pub fn embeddings(&self) -> &Tensor {
        self.inner.embeddings()
    }
}

impl Module for Embedding {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        self.inner.forward(xs)
    }
}

#[derive(Debug, Clone)]
pub struct Linear {
    weight: QMatMul,
    bias: Option<Tensor>,
}

impl Linear {
    pub fn from_arc(weight: std::sync::Arc<QTensor>, bias: Option<Tensor>) -> Result<Self> {
        let weight = QMatMul::from_weights(weight)?;
        Ok(Self { weight, bias })
    }

    pub fn from_weights(weight: QMatMul, bias: Option<Tensor>) -> Self {
        Self { weight, bias }
    }
}

impl Module for Linear {
    fn forward(&self, x: &Tensor) -> candle::Result<Tensor> {
        let x = x.apply(&self.weight)?;
        match &self.bias {
            None => Ok(x),
            Some(bias) => x.broadcast_add(bias),
        }
    }
}

pub fn linear_b(in_dim: usize, out_dim: usize, bias: bool, vb: VarBuilder) -> Result<Linear> {
    let bias = if bias {
        Some(vb.get(out_dim, "bias")?.dequantize(vb.device())?)
    } else {
        None
    };
    let weight = QMatMul::new(in_dim, out_dim, vb)?;
    Ok(Linear { weight, bias })
}

pub fn linear(in_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Linear> {
    let bias = vb.get(out_dim, "bias")?.dequantize(vb.device())?;
    let weight = QMatMul::new(in_dim, out_dim, vb)?;
    Ok(Linear {
        weight,
        bias: Some(bias),
    })
}

pub fn layer_norm(size: usize, eps: f64, vb: VarBuilder) -> Result<candle_nn::LayerNorm> {
    let weight = vb.get(size, "weight")?.dequantize(vb.device())?;
    let bias = vb.get(size, "bias")?.dequantize(vb.device())?;
    Ok(candle_nn::LayerNorm::new(weight, bias, eps))
}

pub fn layer_norm_no_bias(size: usize, eps: f64, vb: VarBuilder) -> Result<candle_nn::LayerNorm> {
    let weight = vb.get(size, "weight")?.dequantize(vb.device())?;
    Ok(candle_nn::LayerNorm::new_no_bias(weight, eps))
}

pub fn linear_no_bias(in_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Linear> {
    let weight = QMatMul::new(in_dim, out_dim, vb)?;
    Ok(Linear { weight, bias: None })
}

#[derive(Debug, Clone)]
pub struct RmsNorm {
    weight: Tensor,
    eps: f64,
    span: tracing::Span,
}

impl RmsNorm {
    pub fn new(size: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let span = tracing::span!(tracing::Level::TRACE, "rms-norm");
        let weight = vb.get(size, "weight")?.dequantize(vb.device())?;
        Ok(Self { weight, eps, span })
    }

    pub fn from_qtensor(weight: QTensor, eps: f64) -> Result<Self> {
        let span = tracing::span!(tracing::Level::TRACE, "rms-norm");
        let weight = weight.dequantize(&weight.device())?;
        Ok(Self { weight, eps, span })
    }

    #[doc(hidden)]
    pub(crate) fn is_f32_slice_eligible(&self, len: usize) -> bool {
        if self.weight.dtype() != DType::F32 || !self.weight.device().is_cpu() {
            return false;
        }
        let Ok(weight_len) = self.weight.dim(0) else {
            return false;
        };
        if self.weight.dims().len() != 1 || weight_len != len {
            return false;
        }
        let (_storage, layout) = self.weight.storage_and_layout();
        layout.is_contiguous()
    }

    #[doc(hidden)]
    pub(crate) fn forward_f32_slice_into(&self, input: &[f32], output: &mut [f32]) -> Result<()> {
        if input.len() != output.len() {
            candle::bail!(
                "rms-norm input length {} incompatible with output length {}",
                input.len(),
                output.len()
            )
        }
        if input.is_empty() {
            return Ok(());
        }

        let (storage, layout) = self.weight.storage_and_layout();
        let weight = match &*storage {
            Storage::Cpu(CpuStorage::F32(data)) => data.as_slice(),
            _ => candle::bail!("rms-norm slice path expects CPU f32 weights"),
        };
        let Some((start, end)) = layout.contiguous_offsets() else {
            candle::bail!("rms-norm slice path expects contiguous weights")
        };
        let weight = &weight[start..end];
        if weight.len() != input.len() {
            candle::bail!(
                "rms-norm weight length {} incompatible with input length {}",
                weight.len(),
                input.len()
            )
        }

        let ss = sum_squares_f32(input) / input.len() as f32;
        let scale = (ss + self.eps as f32).sqrt().recip();
        apply_rms_norm_f32(input, weight, scale, output);
        Ok(())
    }
}

fn sum_squares_f32(input: &[f32]) -> f32 {
    if x86_avx2_enabled() {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        unsafe {
            return sum_squares_f32_avx2(input);
        }
    }
    input.iter().map(|v| v * v).sum::<f32>()
}

fn apply_rms_norm_f32(input: &[f32], weight: &[f32], scale: f32, output: &mut [f32]) {
    if x86_avx2_enabled() {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        unsafe {
            apply_rms_norm_f32_avx2(input, weight, scale, output);
            return;
        }
    }
    for ((dst, src), weight) in output.iter_mut().zip(input.iter()).zip(weight.iter()) {
        *dst = *src * scale * *weight;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn x86_avx2_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::is_x86_feature_detected!("avx2"))
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
fn x86_avx2_enabled() -> bool {
    false
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn sum_squares_f32_avx2(input: &[f32]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mut idx = 0;
    while idx + 8 <= input.len() {
        let v = _mm256_loadu_ps(input.as_ptr().add(idx));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(v, v));
        idx += 8;
    }
    let mut tmp = [0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut sum = tmp.iter().sum::<f32>();
    while idx < input.len() {
        sum += input[idx] * input[idx];
        idx += 1;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn apply_rms_norm_f32_avx2(
    input: &[f32],
    weight: &[f32],
    scale: f32,
    output: &mut [f32],
) {
    let scale = _mm256_set1_ps(scale);
    let mut idx = 0;
    while idx + 8 <= input.len() {
        let src = _mm256_loadu_ps(input.as_ptr().add(idx));
        let weight = _mm256_loadu_ps(weight.as_ptr().add(idx));
        let out = _mm256_mul_ps(_mm256_mul_ps(src, scale), weight);
        _mm256_storeu_ps(output.as_mut_ptr().add(idx), out);
        idx += 8;
    }
    while idx < input.len() {
        output[idx] = input[idx] * _mm256_cvtss_f32(scale) * weight[idx];
        idx += 1;
    }
}

impl Module for RmsNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        candle_nn::ops::rms_norm(x, &self.weight, self.eps as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::RmsNorm;
    use candle::{Device, Module, Result, Tensor};

    fn assert_close(lhs: &[f32], rhs: &[f32], tolerance: f32) {
        let max_diff = lhs
            .iter()
            .zip(rhs.iter())
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0f32, f32::max);
        assert!(
            max_diff <= tolerance,
            "max diff {max_diff} exceeded tolerance {tolerance}"
        );
    }

    #[test]
    fn rms_norm_forward_f32_slice_into_matches_tensor_path() -> Result<()> {
        let device = Device::Cpu;
        let weight = Tensor::from_vec(vec![0.5f32, 1.25, -0.75, 2.0], 4, &device)?;
        let rms = RmsNorm {
            weight,
            eps: 1e-5,
            span: tracing::span!(tracing::Level::TRACE, "test-rms-norm"),
        };
        let input = vec![0.25f32, -1.5, 2.0, 0.75];
        let input_tensor = Tensor::from_vec(input.clone(), (1, 1, 4), &device)?;
        let expected = rms
            .forward(&input_tensor)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut actual = vec![0f32; input.len()];
        rms.forward_f32_slice_into(&input, &mut actual)?;
        assert_close(&actual, &expected, 1e-6);
        Ok(())
    }
}
