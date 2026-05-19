//! Quantized llama model implementation.
//!
//! This provides a quantized implementation of the llama language model architecture.
//! The model implements parameter efficient quantization for reduced memory usage
//! while maintaining model quality.
//!
//! Key characteristics:
//! - Transformer decoder architecture
//! - Support for 2/3/4/8-bit quantization
//! - Optimized memory usage through quantization
//! - Configurable model sizes and parameter counts
//!
//! - 💻 [GH Link](https://github.com/facebookresearch/llama)
//! - 📝 [Paper](https://arxiv.org/abs/2302.13971)
//!
//! ![](https://raw.githubusercontent.com/huggingface/candle/main/candle-examples/examples/quantized/assets/aoc.gif)
//!

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::quantized_nn::RmsNorm;
use candle::quantized::{ggml_file, gguf_file};
use candle::quantized::{GgmlDType, QTensor};
use candle::{CpuStorage, DType, Device, IndexOp, Result, Storage, Tensor};
use candle_nn::{Embedding, Module};

pub const MAX_SEQ_LEN: usize = 4096;
const KV_CACHE_MIN_CAPACITY: usize = 128;

// QMatMul wrapper adding some tracing.
#[derive(Debug, Clone)]
struct QMatMul {
    inner: candle::quantized::QMatMul,
    span: tracing::Span,
    profile_name: &'static str,
    dtype: GgmlDType,
    weight_shape: Vec<usize>,
}

impl QMatMul {
    fn from_qtensor_named(qtensor: QTensor, profile_name: &'static str) -> Result<Self> {
        let dtype = qtensor.dtype();
        let weight_shape = qtensor.shape().dims().to_vec();
        let inner = candle::quantized::QMatMul::from_qtensor(qtensor)?;
        let span = tracing::span!(tracing::Level::TRACE, "qmatmul");
        Ok(Self {
            inner,
            span,
            profile_name,
            dtype,
            weight_shape,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        decode_profile::record_qmatmul(
            self.profile_name,
            self.dtype,
            &self.weight_shape,
            xs.dims(),
            || self.inner.forward(xs),
        )
    }
}

mod decode_profile {
    use super::*;

    #[derive(Default)]
    struct Stat {
        calls: usize,
        total: Duration,
    }

    static ENABLED: OnceLock<bool> = OnceLock::new();
    static STATS: OnceLock<Mutex<HashMap<String, Stat>>> = OnceLock::new();

    thread_local! {
        static ACTIVE: Cell<bool> = const { Cell::new(false) };
    }

    pub struct Guard {
        prev: bool,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            ACTIVE.with(|active| active.set(self.prev));
        }
    }

    fn enabled() -> bool {
        *ENABLED.get_or_init(|| std::env::var_os("CANDLE_DECODE_PROFILE").is_some())
    }

    pub fn enter_decode(active: bool) -> Guard {
        let next = enabled() && active;
        let prev = ACTIVE.with(|active| {
            let prev = active.get();
            active.set(next);
            prev
        });
        Guard { prev }
    }

    fn active() -> bool {
        enabled() && ACTIVE.with(|active| active.get())
    }

    pub fn record<T>(name: &'static str, f: impl FnOnce() -> Result<T>) -> Result<T> {
        if !active() {
            return f();
        }
        let start = Instant::now();
        let result = f();
        add(name.to_string(), start.elapsed());
        result
    }

    pub fn record_qmatmul<T>(
        name: &'static str,
        dtype: GgmlDType,
        weight_shape: &[usize],
        input_shape: &[usize],
        f: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        if !active() {
            return f();
        }
        let start = Instant::now();
        let result = f();
        add(
            format!("qmatmul.{name} dtype={dtype:?} input={input_shape:?} weight={weight_shape:?}"),
            start.elapsed(),
        );
        result
    }

    fn add(key: String, elapsed: Duration) {
        let mut stats = STATS
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .expect("decode profile mutex poisoned");
        let stat = stats.entry(key).or_default();
        stat.calls += 1;
        stat.total += elapsed;
    }

    pub fn dump() {
        if !enabled() {
            return;
        }
        let Some(stats) = STATS.get() else {
            eprintln!("\ndecode profile: no samples");
            return;
        };
        let stats = stats.lock().expect("decode profile mutex poisoned");
        let mut rows = stats
            .iter()
            .map(|(name, stat)| (name.as_str(), stat.calls, stat.total))
            .collect::<Vec<_>>();
        rows.sort_by_key(|(_, _, total)| std::cmp::Reverse(total.as_nanos()));
        let root = rows
            .iter()
            .find(|(name, _, _)| *name == "model.forward")
            .map(|(_, _, total)| total.as_secs_f64())
            .unwrap_or_else(|| rows.iter().map(|(_, _, total)| total.as_secs_f64()).sum());

        eprintln!("\ndecode profile:");
        eprintln!(
            "{:>10} {:>7} {:>10} {:>7} operation",
            "total_ms", "calls", "avg_ms", "pct"
        );
        for (name, calls, total) in rows {
            let total_ms = total.as_secs_f64() * 1_000.0;
            let avg_ms = total_ms / calls as f64;
            let pct = if root > 0.0 {
                total.as_secs_f64() * 100.0 / root
            } else {
                0.0
            };
            eprintln!("{total_ms:10.3} {calls:7} {avg_ms:10.3} {pct:6.1}% {name}");
        }
    }
}

pub fn dump_decode_profile() {
    decode_profile::dump();
}

#[derive(Debug, Clone)]
struct Mlp {
    feed_forward_w1: QMatMul,
    feed_forward_w2: QMatMul,
    feed_forward_w3: QMatMul,
}

impl Module for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let w1 = self.feed_forward_w1.forward(xs)?;
        let w3 = self.feed_forward_w3.forward(xs)?;
        let hidden = decode_profile::record("mlp_silu_mul", || candle_nn::ops::silu(&w1)? * w3)?;
        self.feed_forward_w2.forward(&hidden)
    }
}

#[derive(Debug, Clone)]
enum MlpOrMoe {
    Mlp(Mlp),
    MoE {
        n_expert_used: usize,
        feed_forward_gate_inp: QMatMul,
        experts: Vec<Mlp>,
    },
}

impl Module for MlpOrMoe {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::MoE {
                feed_forward_gate_inp,
                experts,
                n_expert_used,
            } => {
                let (b_size, seq_len, hidden_dim) = xs.dims3()?;
                let xs = xs.reshape(((), hidden_dim))?;
                let router_logits = feed_forward_gate_inp.forward(&xs)?;
                let routing_weights = candle_nn::ops::softmax_last_dim(&router_logits)?;

                // In order to extract topk, we extract the data from the tensor and manipulate it
                // directly. Maybe we will want to use some custom ops instead at some point.
                let routing_weights = routing_weights.to_dtype(DType::F32)?.to_vec2::<f32>()?;

                // routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
                // top_x contains the row indexes to evaluate for each expert.
                let mut top_x = vec![vec![]; experts.len()];
                let mut selected_rws = vec![vec![]; experts.len()];
                for (row_idx, rw) in routing_weights.iter().enumerate() {
                    let mut dst = (0..rw.len() as u32).collect::<Vec<u32>>();
                    dst.sort_by(|&i, &j| rw[j as usize].total_cmp(&rw[i as usize]));
                    let mut sum_routing_weights = 0f32;
                    for &expert_idx in dst.iter().take(*n_expert_used) {
                        let expert_idx = expert_idx as usize;
                        let routing_weight = rw[expert_idx];
                        sum_routing_weights += routing_weight;
                        top_x[expert_idx].push(row_idx as u32);
                    }
                    for &expert_idx in dst.iter().take(*n_expert_used) {
                        let expert_idx = expert_idx as usize;
                        let routing_weight = rw[expert_idx];
                        selected_rws[expert_idx].push(routing_weight / sum_routing_weights)
                    }
                }

                // routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
                // expert_mask = torch.nn.functional.one_hot(selected_experts, num_classes=self.num_experts).permute(2, 1, 0)

                let mut ys = xs.zeros_like()?;
                for (expert_idx, expert_layer) in experts.iter().enumerate() {
                    let top_x = &top_x[expert_idx];
                    if top_x.is_empty() {
                        continue;
                    }
                    let top_x = Tensor::new(top_x.as_slice(), xs.device())?;
                    let selected_rws =
                        Tensor::new(selected_rws[expert_idx].as_slice(), xs.device())?
                            .reshape(((), 1))?;
                    // Index the correct hidden states and compute the expert hidden state for
                    // the current expert. We need to make sure to multiply the output hidden
                    // states by `routing_weights` on the corresponding tokens (top-1 and top-2)
                    let current_state = xs.index_select(&top_x, 0)?.reshape(((), hidden_dim))?;
                    // current_hidden_states = expert_layer(current_state, routing_weights[top_x_list, idx_list, None])
                    let current_hidden_states = expert_layer.forward(&current_state)?;
                    let current_hidden_states =
                        current_hidden_states.broadcast_mul(&selected_rws)?;
                    ys = ys.index_add(&top_x, &current_hidden_states, 0)?;
                }

                let ys = ys.reshape((b_size, seq_len, hidden_dim))?;
                Ok(ys)
            }
            Self::Mlp(mlp) => mlp.forward(xs),
        }
    }
}

#[derive(Debug, Clone)]
struct KvCache {
    k: Tensor,
    v: Tensor,
    len: usize,
}

impl KvCache {
    fn new(k: &Tensor, v: &Tensor, capacity: usize) -> Result<Self> {
        let (b_sz, n_kv_head, _seq_len, head_dim) = validate_kv_tensors(k, v)?;
        let dtype = kv_cache_dtype(k);
        let k = Tensor::zeros((b_sz, n_kv_head, capacity, head_dim), dtype, k.device())?;
        let v = Tensor::zeros((b_sz, n_kv_head, capacity, head_dim), dtype, v.device())?;
        Ok(Self { k, v, len: 0 })
    }

    fn capacity(&self) -> Result<usize> {
        self.k.dim(2)
    }

    fn current(&self) -> Result<(Tensor, Tensor)> {
        Ok((
            self.k.narrow(2, 0, self.len)?,
            self.v.narrow(2, 0, self.len)?,
        ))
    }

    fn matches(&self, k: &Tensor, v: &Tensor) -> Result<bool> {
        let (b_sz, n_kv_head, _seq_len, head_dim) = validate_kv_tensors(k, v)?;
        let cache_dtype = kv_cache_dtype(k);
        let k_dims = self.k.dims();
        let v_dims = self.v.dims();
        Ok(k_dims.len() == 4
            && v_dims.len() == 4
            && k_dims[0] == b_sz
            && k_dims[1] == n_kv_head
            && k_dims[3] == head_dim
            && v_dims[0] == b_sz
            && v_dims[1] == n_kv_head
            && v_dims[2] == k_dims[2]
            && v_dims[3] == head_dim
            && self.k.dtype() == cache_dtype
            && self.v.dtype() == cache_dtype
            && self.k.device().location() == k.device().location()
            && self.v.device().location() == v.device().location())
    }
}

#[derive(Debug, Clone)]
struct LayerWeights {
    attention_wq: QMatMul,
    attention_wk: QMatMul,
    attention_wv: QMatMul,
    attention_wo: QMatMul,
    attention_norm: RmsNorm,
    mlp_or_moe: MlpOrMoe,
    ffn_norm: RmsNorm,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    cos: Tensor,
    sin: Tensor,
    neg_inf: Tensor,
    kv_cache: Option<KvCache>,
    span_attn: tracing::Span,
    span_rot: tracing::Span,
    span_mlp: tracing::Span,
}

fn masked_fill(on_false: &Tensor, mask: &Tensor, on_true: &Tensor) -> Result<Tensor> {
    let shape = mask.shape();
    let m = mask.where_cond(&on_true.broadcast_as(shape.dims())?, on_false)?;
    Ok(m)
}

fn validate_kv_tensors(k: &Tensor, v: &Tensor) -> Result<(usize, usize, usize, usize)> {
    let (b_sz, n_kv_head, seq_len, head_dim) = k.dims4()?;
    let v_dims = v.dims4()?;
    if v_dims != (b_sz, n_kv_head, seq_len, head_dim) {
        candle::bail!(
            "k/v cache shape mismatch, k: {:?}, v: {:?}",
            k.dims(),
            v.dims()
        )
    }
    if k.dtype() != v.dtype() {
        candle::bail!(
            "k/v cache dtype mismatch, k: {:?}, v: {:?}",
            k.dtype(),
            v.dtype()
        )
    }
    if k.device().location() != v.device().location() {
        candle::bail!(
            "k/v cache device mismatch, k: {:?}, v: {:?}",
            k.device().location(),
            v.device().location()
        )
    }
    Ok((b_sz, n_kv_head, seq_len, head_dim))
}

fn cpu_f16_kv_cache_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("CANDLE_CPU_F16_KV_CACHE") {
        Ok(value) => !value.is_empty() && value != "0",
        Err(_) => false,
    })
}

fn kv_cache_dtype(k: &Tensor) -> DType {
    if cpu_f16_kv_cache_enabled() && k.device().is_cpu() && k.dtype() == DType::F32 {
        DType::F16
    } else {
        k.dtype()
    }
}

fn next_kv_cache_capacity(current: usize, required: usize) -> usize {
    let mut capacity = current.max(KV_CACHE_MIN_CAPACITY).max(1);
    while capacity < required {
        capacity = capacity.saturating_mul(2);
        if capacity == usize::MAX {
            return required;
        }
    }
    capacity
}

fn write_kv_cache(
    kv_cache: &mut Option<KvCache>,
    k: &Tensor,
    v: &Tensor,
    index_pos: usize,
) -> Result<()> {
    let (_b_sz, _n_kv_head, seq_len, _head_dim) = validate_kv_tensors(k, v)?;
    let required_len = index_pos + seq_len;

    let cache_matches = match kv_cache.as_ref() {
        Some(cache) => cache.matches(k, v)?,
        None => false,
    };

    if !cache_matches {
        if index_pos != 0 {
            candle::bail!(
                "cannot continue kv-cache at position {index_pos}: cache is empty or incompatible"
            )
        }
        *kv_cache = Some(KvCache::new(k, v, next_kv_cache_capacity(0, required_len))?);
    } else if let Some(cache) = kv_cache.as_ref() {
        if index_pos > cache.len {
            candle::bail!(
                "cannot continue kv-cache at position {index_pos}: cache length is {}",
                cache.len
            )
        }
        if required_len > cache.capacity()? {
            let old_cache = kv_cache
                .take()
                .expect("kv-cache present after cache_matches");
            let old_capacity = old_cache.capacity()?;
            let mut new_cache =
                KvCache::new(k, v, next_kv_cache_capacity(old_capacity, required_len))?;
            if index_pos > 0 {
                let old_k = old_cache.k.narrow(2, 0, index_pos)?.contiguous()?;
                let old_v = old_cache.v.narrow(2, 0, index_pos)?.contiguous()?;
                new_cache.k.slice_set(&old_k, 2, 0)?;
                new_cache.v.slice_set(&old_v, 2, 0)?;
                new_cache.len = index_pos;
            }
            *kv_cache = Some(new_cache);
        }
    }

    let cache = kv_cache
        .as_mut()
        .expect("kv-cache initialized before append");
    cache.len = index_pos;
    let cache_dtype = cache.k.dtype();
    let k = k.contiguous()?.to_dtype(cache_dtype)?;
    let v = v.contiguous()?.to_dtype(cache_dtype)?;
    cache.k.slice_set(&k, 2, index_pos)?;
    cache.v.slice_set(&v, 2, index_pos)?;
    cache.len = required_len;
    Ok(())
}

fn attention_with_repeat_kv(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    neg_inf: &Tensor,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
) -> Result<Tensor> {
    let k = crate::utils::repeat_kv(k.clone(), n_head / n_kv_head)?;
    let v = crate::utils::repeat_kv(v.clone(), n_head / n_kv_head)?;

    let att = (q.matmul(&k.t()?)? / (head_dim as f64).sqrt())?;
    let att = match mask {
        None => att,
        Some(mask) => {
            let mask = mask.broadcast_as(att.shape())?;
            masked_fill(&att, &mask, neg_inf)?
        }
    };
    let att = candle_nn::ops::softmax_last_dim(&att)?;
    att.matmul(&v.contiguous()?)
}

fn decode_attention_without_repeat_kv(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
) -> Result<Tensor> {
    let (b_sz, q_heads, seq_len, q_head_dim) = q.dims4()?;
    let (k_b_sz, kv_heads, kv_len, k_head_dim) = k.dims4()?;
    let v_dims = v.dims4()?;
    if b_sz != 1 || seq_len != 1 {
        candle::bail!(
            "decode attention without repeat_kv expects batch=1 and seq_len=1, got {:?}",
            q.dims()
        )
    }
    if k_b_sz != b_sz || kv_heads != n_kv_head || v_dims != (b_sz, n_kv_head, kv_len, head_dim) {
        candle::bail!(
            "decode attention k/v shape mismatch, q: {:?}, k: {:?}, v: {:?}",
            q.dims(),
            k.dims(),
            v.dims()
        )
    }
    if q_heads != n_head || q_head_dim != head_dim || k_head_dim != head_dim {
        candle::bail!(
            "decode attention head shape mismatch, q: {:?}, k: {:?}, n_head: {n_head}, n_kv_head: {n_kv_head}, head_dim: {head_dim}",
            q.dims(),
            k.dims()
        )
    }
    if n_head % n_kv_head != 0 {
        candle::bail!("n_head {n_head} is not divisible by n_kv_head {n_kv_head}")
    }

    let n_rep = n_head / n_kv_head;
    let mut ys = Vec::with_capacity(n_kv_head);
    for kv_head_idx in 0..n_kv_head {
        let q = q.narrow(1, kv_head_idx * n_rep, n_rep)?;
        let k = k
            .narrow(1, kv_head_idx, 1)?
            .broadcast_as((b_sz, n_rep, kv_len, head_dim))?;
        let v = v
            .narrow(1, kv_head_idx, 1)?
            .broadcast_as((b_sz, n_rep, kv_len, head_dim))?;
        let att = (q.matmul(&k.t()?)? / (head_dim as f64).sqrt())?;
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        ys.push(att.matmul(&v)?);
    }

    Tensor::cat(&ys, 1)
}

fn decode_attention_f32_q_f16_kv_cpu(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
) -> Result<Option<Tensor>> {
    if !q.device().is_cpu()
        || !k.device().is_cpu()
        || !v.device().is_cpu()
        || q.dtype() != DType::F32
        || k.dtype() != DType::F16
        || v.dtype() != DType::F16
    {
        return Ok(None);
    }

    let (b_sz, q_heads, seq_len, q_head_dim) = q.dims4()?;
    let (k_b_sz, kv_heads, kv_len, k_head_dim) = k.dims4()?;
    let v_dims = v.dims4()?;
    if b_sz != 1
        || k_b_sz != b_sz
        || seq_len != 1
        || q_heads != n_head
        || kv_heads != n_kv_head
        || q_head_dim != head_dim
        || k_head_dim != head_dim
        || v_dims != (b_sz, n_kv_head, kv_len, head_dim)
        || n_kv_head == 0
        || n_head % n_kv_head != 0
    {
        return Ok(None);
    }

    let (q_storage, q_layout) = q.storage_and_layout();
    let q_data = match &*q_storage {
        Storage::Cpu(CpuStorage::F32(data)) => data.as_slice(),
        _ => return Ok(None),
    };
    let (k_storage, k_layout) = k.storage_and_layout();
    let k_data = match &*k_storage {
        Storage::Cpu(CpuStorage::F16(data)) => data.as_slice(),
        _ => return Ok(None),
    };
    let (v_storage, v_layout) = v.storage_and_layout();
    let v_data = match &*v_storage {
        Storage::Cpu(CpuStorage::F16(data)) => data.as_slice(),
        _ => return Ok(None),
    };

    let q_stride = q_layout.stride();
    let k_stride = k_layout.stride();
    let v_stride = v_layout.stride();
    if q_stride.len() != 4 || k_stride.len() != 4 || v_stride.len() != 4 {
        return Ok(None);
    }

    let q_start = q_layout.start_offset();
    let k_start = k_layout.start_offset();
    let v_start = v_layout.start_offset();
    let scale = 1.0 / (head_dim as f32).sqrt();
    let n_rep = n_head / n_kv_head;
    let mut scores = vec![0f32; kv_len];
    let mut out = vec![0f32; n_head * head_dim];

    for q_head in 0..n_head {
        let kv_head = q_head / n_rep;
        let q_base = q_start + q_head * q_stride[1];
        let k_head_base = k_start + kv_head * k_stride[1];
        let v_head_base = v_start + kv_head * v_stride[1];

        let mut max_score = f32::NEG_INFINITY;
        for (pos, score) in scores.iter_mut().enumerate() {
            let k_base = k_head_base + pos * k_stride[2];
            let mut dot = 0f32;
            for dim in 0..head_dim {
                let qv = q_data[q_base + dim * q_stride[3]];
                let kv = k_data[k_base + dim * k_stride[3]].to_f32();
                dot += qv * kv;
            }
            let scaled = dot * scale;
            *score = scaled;
            max_score = max_score.max(scaled);
        }

        let mut denom = 0f32;
        for score in scores.iter_mut() {
            *score = (*score - max_score).exp();
            denom += *score;
        }
        if denom == 0.0 {
            continue;
        }

        let out_base = q_head * head_dim;
        for (pos, &score) in scores.iter().enumerate() {
            let weight = score / denom;
            let v_base = v_head_base + pos * v_stride[2];
            for dim in 0..head_dim {
                out[out_base + dim] += weight * v_data[v_base + dim * v_stride[3]].to_f32();
            }
        }
    }

    Ok(Some(Tensor::from_storage(
        Storage::Cpu(CpuStorage::F32(out)),
        (b_sz, n_head, seq_len, head_dim),
        candle::op::BackpropOp::none(),
        false,
    )))
}

fn rope_i_decode_f32_cpu(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    index_pos: usize,
) -> Result<Option<Tensor>> {
    if !x.device().is_cpu()
        || x.dtype() != DType::F32
        || cos.dtype() != DType::F32
        || sin.dtype() != DType::F32
    {
        return Ok(None);
    }

    let (b_sz, n_head, seq_len, head_dim) = x.dims4()?;
    if b_sz != 1 || seq_len != 1 || head_dim % 2 != 0 {
        return Ok(None);
    }

    let (cos_seq_len, cos_dim) = cos.dims2()?;
    let (sin_seq_len, sin_dim) = sin.dims2()?;
    if index_pos >= cos_seq_len
        || index_pos >= sin_seq_len
        || cos_dim != head_dim / 2
        || sin_dim != head_dim / 2
    {
        return Ok(None);
    }

    let (x_storage, x_layout) = x.storage_and_layout();
    let x_data = match &*x_storage {
        Storage::Cpu(CpuStorage::F32(data)) => data,
        _ => return Ok(None),
    };
    let Some((x_start, x_end)) = x_layout.contiguous_offsets() else {
        return Ok(None);
    };
    let x_data = &x_data[x_start..x_end];
    if x_data.len() != n_head * head_dim {
        return Ok(None);
    }

    let (cos_storage, cos_layout) = cos.storage_and_layout();
    let cos_data = match &*cos_storage {
        Storage::Cpu(CpuStorage::F32(data)) => data,
        _ => return Ok(None),
    };
    if cos_layout.stride() != [cos_dim, 1] {
        return Ok(None);
    }
    let cos_start = cos_layout.start_offset() + index_pos * cos_dim;
    let cos_row = &cos_data[cos_start..cos_start + cos_dim];

    let (sin_storage, sin_layout) = sin.storage_and_layout();
    let sin_data = match &*sin_storage {
        Storage::Cpu(CpuStorage::F32(data)) => data,
        _ => return Ok(None),
    };
    if sin_layout.stride() != [sin_dim, 1] {
        return Ok(None);
    }
    let sin_start = sin_layout.start_offset() + index_pos * sin_dim;
    let sin_row = &sin_data[sin_start..sin_start + sin_dim];

    let mut out = vec![0f32; n_head * head_dim];
    for head_idx in 0..n_head {
        let head_offset = head_idx * head_dim;
        for dim_idx in (0..head_dim).step_by(2) {
            let rope_idx = dim_idx / 2;
            let x0 = x_data[head_offset + dim_idx];
            let x1 = x_data[head_offset + dim_idx + 1];
            let cos = cos_row[rope_idx];
            let sin = sin_row[rope_idx];
            out[head_offset + dim_idx] = x0 * cos - x1 * sin;
            out[head_offset + dim_idx + 1] = x0 * sin + x1 * cos;
        }
    }

    Ok(Some(Tensor::from_storage(
        Storage::Cpu(CpuStorage::F32(out)),
        (b_sz, n_head, seq_len, head_dim),
        candle::op::BackpropOp::none(),
        false,
    )))
}

impl LayerWeights {
    fn apply_rotary_emb(&self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let _enter = self.span_rot.enter();
        let (_b_sz, _n_head, seq_len, _n_embd) = x.dims4()?;
        decode_profile::record("attn_rope", || {
            if seq_len == 1 {
                if let Some(rotated) = rope_i_decode_f32_cpu(x, &self.cos, &self.sin, index_pos)? {
                    return Ok(rotated);
                }
            }

            let cos = self.cos.narrow(0, index_pos, seq_len)?;
            let sin = self.sin.narrow(0, index_pos, seq_len)?;
            // The call to contiguous below is only necessary when processing the prompt.
            // When the seq_len is 1 in the inference loop, this is a no-op.
            candle_nn::rotary_emb::rope_i(&x.contiguous()?, &cos, &sin)
        })
    }

    fn forward_attn(
        &mut self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
    ) -> Result<Tensor> {
        let _enter = self.span_attn.enter();
        let (b_sz, seq_len, n_embd) = x.dims3()?;
        let q = self.attention_wq.forward(x)?;
        let k = self.attention_wk.forward(x)?;
        let v = self.attention_wv.forward(x)?;

        let q = q
            .reshape((b_sz, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?;
        let k = k
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?;
        let v = v
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            // This call to contiguous ensures that the fast kernel can be called below. It's
            // actually a no-op except when processing the initial prompt so has no significant
            // impact on performance.
            .contiguous()?;

        let q = self.apply_rotary_emb(&q, index_pos)?;
        let k = self.apply_rotary_emb(&k, index_pos)?;

        decode_profile::record("kv_cache_write", || {
            write_kv_cache(&mut self.kv_cache, &k, &v, index_pos)
        })?;
        let (k, v) = if index_pos == 0 {
            (k, v)
        } else {
            self.kv_cache
                .as_ref()
                .expect("kv-cache initialized before attention")
                .current()?
        };

        let y = decode_profile::record("attention_core", || {
            if q.device().is_cpu() && b_sz == 1 && seq_len == 1 {
                if let Some(y) = decode_attention_f32_q_f16_kv_cpu(
                    &q,
                    &k,
                    &v,
                    self.n_head,
                    self.n_kv_head,
                    self.head_dim,
                )? {
                    return Ok(y);
                }
            }
            let (k, v) = if k.dtype() != q.dtype() || v.dtype() != q.dtype() {
                (k.to_dtype(q.dtype())?, v.to_dtype(q.dtype())?)
            } else {
                (k, v)
            };
            if q.device().is_metal() && seq_len == 1 {
                // SDPA will do MQA for us
                candle_nn::ops::sdpa(
                    &q,
                    &k,
                    &v,
                    None,
                    false,
                    1. / (self.head_dim as f32).sqrt(),
                    1.,
                )
            } else if q.device().is_cpu()
                && b_sz == 1
                && seq_len == 1
                && self.n_head != self.n_kv_head
            {
                decode_attention_without_repeat_kv(
                    &q,
                    &k,
                    &v,
                    self.n_head,
                    self.n_kv_head,
                    self.head_dim,
                )
            } else {
                attention_with_repeat_kv(
                    &q,
                    &k,
                    &v,
                    mask,
                    &self.neg_inf,
                    self.n_head,
                    self.n_kv_head,
                    self.head_dim,
                )
            }
        })?;

        let y = decode_profile::record("attn_output_reshape", || {
            y.transpose(1, 2)?.reshape(&[b_sz, seq_len, n_embd])
        })?;
        let y = self.attention_wo.forward(&y)?;
        Ok(y)
    }
}

#[derive(Debug, Clone)]
pub struct ModelWeights {
    tok_embeddings: Embedding,
    layers: Vec<LayerWeights>,
    norm: RmsNorm,
    output: QMatMul,
    /// Mask cache keyed by (seq_len, kv_len).
    /// kv_len = index_pos + seq_len, so the mask is rectangular when prefix
    /// KV cache entries exist (index_pos > 0).
    masks: HashMap<(usize, usize), Tensor>,
    span: tracing::Span,
    span_output: tracing::Span,
}

fn precomput_freqs_cis(
    head_dim: usize,
    freq_base: f32,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let theta: Vec<_> = (0..head_dim)
        .step_by(2)
        .map(|i| 1f32 / freq_base.powf(i as f32 / head_dim as f32))
        .collect();
    let theta = Tensor::new(theta.as_slice(), device)?;
    let idx_theta = Tensor::arange(0, MAX_SEQ_LEN as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((MAX_SEQ_LEN, 1))?
        .matmul(&theta.reshape((1, theta.elem_count()))?)?;
    let cos = idx_theta.cos()?;
    let sin = idx_theta.sin()?;
    Ok((cos, sin))
}

impl ModelWeights {
    pub fn from_ggml(mut ct: ggml_file::Content, gqa: usize) -> Result<Self> {
        let head_dim = (ct.hparams.n_embd / ct.hparams.n_head) as usize;
        let (cos, sin) = precomput_freqs_cis(head_dim, 10000., &ct.device)?;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, &ct.device)?;
        let tok_embeddings = ct.remove("tok_embeddings.weight")?;
        let tok_embeddings = tok_embeddings.dequantize(&ct.device)?;
        let norm = RmsNorm::from_qtensor(ct.remove("norm.weight")?, 1e-5)?;
        let output = ct.remove("output.weight")?;
        let mut layers = Vec::with_capacity(ct.hparams.n_layer as usize);
        for layer_idx in 0..ct.hparams.n_layer {
            let prefix = format!("layers.{layer_idx}");
            let attention_wq = ct.remove(&format!("{prefix}.attention.wq.weight"))?;
            let attention_wk = ct.remove(&format!("{prefix}.attention.wk.weight"))?;
            let attention_wv = ct.remove(&format!("{prefix}.attention.wv.weight"))?;
            let attention_wo = ct.remove(&format!("{prefix}.attention.wo.weight"))?;
            let mlp_or_moe = {
                let feed_forward_w1 = ct.remove(&format!("{prefix}.feed_forward.w1.weight"))?;
                let feed_forward_w2 = ct.remove(&format!("{prefix}.feed_forward.w2.weight"))?;
                let feed_forward_w3 = ct.remove(&format!("{prefix}.feed_forward.w3.weight"))?;
                MlpOrMoe::Mlp(Mlp {
                    feed_forward_w1: QMatMul::from_qtensor_named(feed_forward_w1, "ffn_gate")?,
                    feed_forward_w2: QMatMul::from_qtensor_named(feed_forward_w2, "ffn_down")?,
                    feed_forward_w3: QMatMul::from_qtensor_named(feed_forward_w3, "ffn_up")?,
                })
            };
            let attention_norm = ct.remove(&format!("{prefix}.attention_norm.weight"))?;
            let ffn_norm = ct.remove(&format!("{prefix}.ffn_norm.weight"))?;
            let span_attn = tracing::span!(tracing::Level::TRACE, "attn");
            let span_rot = tracing::span!(tracing::Level::TRACE, "attn-rot");
            let span_mlp = tracing::span!(tracing::Level::TRACE, "attn-mlp");
            layers.push(LayerWeights {
                attention_wq: QMatMul::from_qtensor_named(attention_wq, "attn_q")?,
                attention_wk: QMatMul::from_qtensor_named(attention_wk, "attn_k")?,
                attention_wv: QMatMul::from_qtensor_named(attention_wv, "attn_v")?,
                attention_wo: QMatMul::from_qtensor_named(attention_wo, "attn_output")?,
                attention_norm: RmsNorm::from_qtensor(attention_norm, 1e-5)?,
                mlp_or_moe,
                ffn_norm: RmsNorm::from_qtensor(ffn_norm, 1e-5)?,
                n_head: ct.hparams.n_head as usize,
                n_kv_head: ct.hparams.n_head as usize / gqa,
                head_dim: (ct.hparams.n_embd / ct.hparams.n_head) as usize,
                cos: cos.clone(),
                sin: sin.clone(),
                neg_inf: neg_inf.clone(),
                kv_cache: None,
                span_attn,
                span_rot,
                span_mlp,
            })
        }
        let span = tracing::span!(tracing::Level::TRACE, "model");
        let span_output = tracing::span!(tracing::Level::TRACE, "output");
        Ok(Self {
            tok_embeddings: Embedding::new(tok_embeddings, ct.hparams.n_embd as usize),
            layers,
            norm,
            output: QMatMul::from_qtensor_named(output, "output")?,
            masks: HashMap::new(),
            span,
            span_output,
        })
    }

    pub fn from_gguf<R: std::io::Seek + std::io::Read>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
    ) -> Result<Self> {
        let md_get = |s: &str| match ct.metadata.get(s) {
            None => candle::bail!("cannot find {s} in metadata"),
            Some(v) => Ok(v),
        };

        // Parameter extraction from metadata.
        let n_expert = md_get("llama.expert_count")
            .and_then(|v| v.to_u32())
            .unwrap_or(0) as usize;
        let n_expert_used = md_get("llama.expert_used_count")
            .and_then(|v| v.to_u32())
            .unwrap_or(0) as usize;
        let head_count = md_get("llama.attention.head_count")?.to_u32()? as usize;
        let head_count_kv = md_get("llama.attention.head_count_kv")?.to_u32()? as usize;
        let block_count = md_get("llama.block_count")?.to_u32()? as usize;
        let embedding_length = md_get("llama.embedding_length")?.to_u32()? as usize;
        let rope_dim = md_get("llama.rope.dimension_count")?.to_u32()? as usize;
        // Strangely this value is generally 1e-6 in GGUF file but used to be 1e-5 by default.
        let rms_norm_eps = md_get("llama.attention.layer_norm_rms_epsilon")?.to_f32()? as f64;

        let rope_freq_base = md_get("llama.rope.freq_base")
            .and_then(|m| m.to_f32())
            .unwrap_or(10000f32);
        let (cos, sin) = precomput_freqs_cis(rope_dim, rope_freq_base, device)?;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, device)?;

        let tok_embeddings_q = ct.tensor(reader, "token_embd.weight", device)?;
        let tok_embeddings = tok_embeddings_q.dequantize(device)?;
        let norm = RmsNorm::from_qtensor(
            ct.tensor(reader, "output_norm.weight", device)?,
            rms_norm_eps,
        )?;
        let output = match ct.tensor(reader, "output.weight", device) {
            Ok(tensor) => tensor,
            Err(_) => tok_embeddings_q,
        };
        let mut layers = Vec::with_capacity(block_count);
        for layer_idx in 0..block_count {
            let prefix = format!("blk.{layer_idx}");
            let attention_wq = ct.tensor(reader, &format!("{prefix}.attn_q.weight"), device)?;
            let attention_wk = ct.tensor(reader, &format!("{prefix}.attn_k.weight"), device)?;
            let attention_wv = ct.tensor(reader, &format!("{prefix}.attn_v.weight"), device)?;
            let attention_wo =
                ct.tensor(reader, &format!("{prefix}.attn_output.weight"), device)?;
            let mlp_or_moe = if n_expert <= 1 {
                let feed_forward_w1 =
                    ct.tensor(reader, &format!("{prefix}.ffn_gate.weight"), device)?;
                let feed_forward_w2 =
                    ct.tensor(reader, &format!("{prefix}.ffn_down.weight"), device)?;
                let feed_forward_w3 =
                    ct.tensor(reader, &format!("{prefix}.ffn_up.weight"), device)?;
                MlpOrMoe::Mlp(Mlp {
                    feed_forward_w1: QMatMul::from_qtensor_named(feed_forward_w1, "ffn_gate")?,
                    feed_forward_w2: QMatMul::from_qtensor_named(feed_forward_w2, "ffn_down")?,
                    feed_forward_w3: QMatMul::from_qtensor_named(feed_forward_w3, "ffn_up")?,
                })
            } else {
                let feed_forward_gate_inp =
                    ct.tensor(reader, &format!("{prefix}.ffn_gate_inp.weight"), device)?;
                let mut experts = Vec::with_capacity(n_expert);
                for i in 0..n_expert {
                    let feed_forward_w1 =
                        ct.tensor(reader, &format!("{prefix}.ffn_gate.{i}.weight"), device)?;
                    let feed_forward_w2 =
                        ct.tensor(reader, &format!("{prefix}.ffn_down.{i}.weight"), device)?;
                    let feed_forward_w3 =
                        ct.tensor(reader, &format!("{prefix}.ffn_up.{i}.weight"), device)?;
                    experts.push(Mlp {
                        feed_forward_w1: QMatMul::from_qtensor_named(
                            feed_forward_w1,
                            "expert_ffn_gate",
                        )?,
                        feed_forward_w2: QMatMul::from_qtensor_named(
                            feed_forward_w2,
                            "expert_ffn_down",
                        )?,
                        feed_forward_w3: QMatMul::from_qtensor_named(
                            feed_forward_w3,
                            "expert_ffn_up",
                        )?,
                    })
                }
                MlpOrMoe::MoE {
                    n_expert_used,
                    feed_forward_gate_inp: QMatMul::from_qtensor_named(
                        feed_forward_gate_inp,
                        "ffn_gate_inp",
                    )?,
                    experts,
                }
            };
            let attention_norm =
                ct.tensor(reader, &format!("{prefix}.attn_norm.weight"), device)?;
            let ffn_norm = ct.tensor(reader, &format!("{prefix}.ffn_norm.weight"), device)?;
            let span_attn = tracing::span!(tracing::Level::TRACE, "attn");
            let span_rot = tracing::span!(tracing::Level::TRACE, "attn-rot");
            let span_mlp = tracing::span!(tracing::Level::TRACE, "attn-mlp");
            layers.push(LayerWeights {
                attention_wq: QMatMul::from_qtensor_named(attention_wq, "attn_q")?,
                attention_wk: QMatMul::from_qtensor_named(attention_wk, "attn_k")?,
                attention_wv: QMatMul::from_qtensor_named(attention_wv, "attn_v")?,
                attention_wo: QMatMul::from_qtensor_named(attention_wo, "attn_output")?,
                attention_norm: RmsNorm::from_qtensor(attention_norm, rms_norm_eps)?,
                mlp_or_moe,
                ffn_norm: RmsNorm::from_qtensor(ffn_norm, rms_norm_eps)?,
                n_head: head_count,
                n_kv_head: head_count_kv,
                head_dim: embedding_length / head_count,
                cos: cos.clone(),
                sin: sin.clone(),
                neg_inf: neg_inf.clone(),
                kv_cache: None,
                span_attn,
                span_rot,
                span_mlp,
            })
        }
        let span = tracing::span!(tracing::Level::TRACE, "model");
        let span_output = tracing::span!(tracing::Level::TRACE, "output");
        Ok(Self {
            tok_embeddings: Embedding::new(tok_embeddings, embedding_length),
            layers,
            norm,
            output: QMatMul::from_qtensor_named(output, "output")?,
            masks: HashMap::new(),
            span,
            span_output,
        })
    }

    /// Build a causal attention mask of shape `(seq_len, kv_len)` where
    /// `kv_len = index_pos + seq_len`.
    ///
    /// When `index_pos == 0` the mask is square `(seq_len, seq_len)` — the
    /// classic case with an empty KV cache.
    ///
    /// When `index_pos > 0` the KV cache already holds `index_pos` entries from
    /// a previously fed prefix.  The mask becomes rectangular: the first
    /// `index_pos` columns are all 0 (every query attends to every prefix key)
    /// and the remaining `seq_len` columns form the standard causal triangle
    /// (query at global position `index_pos + i` cannot attend to keys at global
    /// positions `> index_pos + i`).
    ///
    /// # Shape example  (index_pos=65, seq_len=4)
    /// ```text
    ///              kv 0..64 (prefix)   kv 65  kv 66  kv 67  kv 68
    /// query 65:       0  0 … 0           0      1      1      1
    /// query 66:       0  0 … 0           0      0      1      1
    /// query 67:       0  0 … 0           0      0      0      1
    /// query 68:       0  0 … 0           0      0      0      0
    /// ```
    fn mask(&mut self, seq_len: usize, index_pos: usize, device: &Device) -> Result<Tensor> {
        let kv_len = index_pos + seq_len;
        if let Some(mask) = self.masks.get(&(seq_len, kv_len)) {
            Ok(mask.clone())
        } else {
            let mask = crate::utils::build_causal_mask(seq_len, index_pos, device)?;
            self.masks.insert((seq_len, kv_len), mask.clone());
            Ok(mask)
        }
    }

    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (_b_sz, seq_len) = x.dims2()?;
        let _profile_guard = decode_profile::enter_decode(seq_len == 1 && index_pos > 0);
        decode_profile::record("model.forward", || {
            let mask = if seq_len == 1 {
                None
            } else {
                Some(self.mask(seq_len, index_pos, x.device())?)
            };
            let _enter = self.span.enter();
            let mut layer_in =
                decode_profile::record("tok_embeddings", || self.tok_embeddings.forward(x))?;
            for layer in self.layers.iter_mut() {
                let x = layer_in;
                let residual = &x;
                let x =
                    decode_profile::record("attention_norm", || layer.attention_norm.forward(&x))?;
                let attn = decode_profile::record("attn_total", || {
                    layer.forward_attn(&x, mask.as_ref(), index_pos)
                })?;
                let x = decode_profile::record("attn_residual_add", || attn + residual)?;

                // MLP
                let _enter = layer.span_mlp.enter();
                let residual = &x;
                let x = decode_profile::record("ffn_norm", || layer.ffn_norm.forward(&x))?;
                let x = decode_profile::record("mlp_total", || layer.mlp_or_moe.forward(&x))?;
                let x = decode_profile::record("mlp_residual_add", || x + residual)?;
                layer_in = x
            }
            let x = decode_profile::record("final_norm", || self.norm.forward(&layer_in))?;
            let x = decode_profile::record("final_token_slice", || x.i((.., seq_len - 1, ..)))?;
            let _enter = self.span_output.enter();
            self.output.forward(&x)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        attention_with_repeat_kv, decode_attention_f32_q_f16_kv_cpu,
        decode_attention_without_repeat_kv, rope_i_decode_f32_cpu, write_kv_cache,
        KV_CACHE_MIN_CAPACITY,
    };
    use crate::utils::build_causal_mask;
    use candle::{DType, Device, Result, Tensor};

    fn sequential_tensor(
        start: f32,
        shape: (usize, usize, usize, usize),
        device: &Device,
    ) -> Result<Tensor> {
        let elem_count = shape.0 * shape.1 * shape.2 * shape.3;
        let data = (0..elem_count)
            .map(|idx| start + idx as f32)
            .collect::<Vec<_>>();
        Tensor::from_vec(data, shape, device)
    }

    fn assert_close(lhs: &Tensor, rhs: &Tensor, tolerance: f32) -> Result<()> {
        assert_eq!(lhs.dims(), rhs.dims());
        let lhs = lhs.flatten_all()?.to_vec1::<f32>()?;
        let rhs = rhs.flatten_all()?.to_vec1::<f32>()?;
        let max_diff = lhs
            .iter()
            .zip(rhs.iter())
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0f32, f32::max);
        assert!(
            max_diff <= tolerance,
            "max diff {max_diff} exceeded tolerance {tolerance}"
        );
        Ok(())
    }

    #[test]
    fn decode_rope_fast_path_matches_generic_rope_i() -> Result<()> {
        let device = Device::Cpu;
        let index_pos = 3;
        let x = sequential_tensor(-1.25, (1, 1, 4, 8), &device)?.transpose(1, 2)?;
        assert_eq!(x.dims(), [1, 4, 1, 8]);

        let cos = Tensor::from_vec(
            (0..6 * 4)
                .map(|idx| 0.25 + idx as f32 * 0.01)
                .collect::<Vec<_>>(),
            (6, 4),
            &device,
        )?;
        let sin = Tensor::from_vec(
            (0..6 * 4)
                .map(|idx| -0.5 + idx as f32 * 0.02)
                .collect::<Vec<_>>(),
            (6, 4),
            &device,
        )?;

        let expected = candle_nn::rotary_emb::rope_i(
            &x.contiguous()?,
            &cos.narrow(0, index_pos, 1)?,
            &sin.narrow(0, index_pos, 1)?,
        )?;
        let actual =
            rope_i_decode_f32_cpu(&x, &cos, &sin, index_pos)?.expect("decode rope f32 fast path");
        assert_close(&actual, &expected, 1e-6)
    }

    #[test]
    fn kv_cache_prompt_fill_then_decode_tokens() -> Result<()> {
        let device = Device::Cpu;
        let mut cache = None;
        let prompt_k = sequential_tensor(0., (1, 2, 3, 2), &device)?;
        let prompt_v = sequential_tensor(100., (1, 2, 3, 2), &device)?;
        write_kv_cache(&mut cache, &prompt_k, &prompt_v, 0)?;

        let cache_ref = cache.as_ref().expect("cache initialized");
        assert_eq!(cache_ref.len, 3);
        let (cached_k, cached_v) = cache_ref.current()?;
        assert_eq!(cached_k.dims(), [1, 2, 3, 2]);
        assert_close(&cached_k, &prompt_k, 0.)?;
        assert_close(&cached_v, &prompt_v, 0.)?;

        for step in 0..3 {
            let pos = 3 + step;
            let k = sequential_tensor(1000. + step as f32 * 10., (1, 2, 1, 2), &device)?;
            let v = sequential_tensor(2000. + step as f32 * 10., (1, 2, 1, 2), &device)?;
            write_kv_cache(&mut cache, &k, &v, pos)?;
            assert_eq!(cache.as_ref().expect("cache initialized").len, pos + 1);
        }

        let (cached_k, cached_v) = cache.as_ref().expect("cache initialized").current()?;
        assert_eq!(cached_k.dims(), [1, 2, 6, 2]);
        assert_eq!(cached_v.dims(), [1, 2, 6, 2]);
        Ok(())
    }

    #[test]
    fn kv_cache_grows_preserving_prefix() -> Result<()> {
        let device = Device::Cpu;
        let mut cache = None;
        let prompt_k = sequential_tensor(0., (1, 1, KV_CACHE_MIN_CAPACITY, 2), &device)?;
        let prompt_v = sequential_tensor(1000., (1, 1, KV_CACHE_MIN_CAPACITY, 2), &device)?;
        write_kv_cache(&mut cache, &prompt_k, &prompt_v, 0)?;
        let original_capacity = cache.as_ref().expect("cache initialized").capacity()?;
        assert_eq!(original_capacity, KV_CACHE_MIN_CAPACITY);

        let decode_k = sequential_tensor(5000., (1, 1, 1, 2), &device)?;
        let decode_v = sequential_tensor(6000., (1, 1, 1, 2), &device)?;
        write_kv_cache(&mut cache, &decode_k, &decode_v, KV_CACHE_MIN_CAPACITY)?;

        let cache_ref = cache.as_ref().expect("cache initialized");
        assert_eq!(cache_ref.len, KV_CACHE_MIN_CAPACITY + 1);
        assert!(cache_ref.capacity()? > original_capacity);
        let (cached_k, cached_v) = cache_ref.current()?;
        assert_close(
            &cached_k.narrow(2, 0, KV_CACHE_MIN_CAPACITY)?,
            &prompt_k,
            0.,
        )?;
        assert_close(
            &cached_v.narrow(2, 0, KV_CACHE_MIN_CAPACITY)?,
            &prompt_v,
            0.,
        )?;
        assert_close(
            &cached_k.narrow(2, KV_CACHE_MIN_CAPACITY, 1)?,
            &decode_k,
            0.,
        )?;
        assert_close(
            &cached_v.narrow(2, KV_CACHE_MIN_CAPACITY, 1)?,
            &decode_v,
            0.,
        )?;
        Ok(())
    }

    #[test]
    fn decode_gqa_without_repeat_kv_matches_repeat_kv_attention() -> Result<()> {
        let device = Device::Cpu;
        let q = sequential_tensor(-0.5, (1, 4, 1, 2), &device)?;
        let k = sequential_tensor(0.25, (1, 2, 5, 2), &device)?;
        let v = sequential_tensor(2.0, (1, 2, 5, 2), &device)?;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, &device)?;

        let repeated = attention_with_repeat_kv(&q, &k, &v, None, &neg_inf, 4, 2, 2)?;
        let grouped = decode_attention_without_repeat_kv(&q, &k, &v, 4, 2, 2)?;
        assert_close(&grouped, &repeated, 1e-5)
    }

    #[test]
    fn decode_mqa_without_repeat_kv_matches_repeat_kv_attention_from_cache() -> Result<()> {
        let device = Device::Cpu;
        let mut cache = None;
        let k = sequential_tensor(0.1, (1, 1, 7, 2), &device)?;
        let v = sequential_tensor(1.1, (1, 1, 7, 2), &device)?;
        write_kv_cache(&mut cache, &k, &v, 0)?;
        let (cached_k, cached_v) = cache.as_ref().expect("cache initialized").current()?;
        let q = sequential_tensor(-1.0, (1, 3, 1, 2), &device)?;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, &device)?;

        let repeated = attention_with_repeat_kv(&q, &cached_k, &cached_v, None, &neg_inf, 3, 1, 2)?;
        let grouped = decode_attention_without_repeat_kv(&q, &cached_k, &cached_v, 3, 1, 2)?;
        assert_close(&grouped, &repeated, 1e-5)
    }

    #[test]
    fn decode_f16_kv_cache_attention_matches_f32_attention() -> Result<()> {
        let device = Device::Cpu;
        let q = sequential_tensor(-0.25, (1, 4, 1, 4), &device)?;
        let k = sequential_tensor(0.05, (1, 2, 5, 4), &device)?;
        let v = sequential_tensor(0.2, (1, 2, 5, 4), &device)?;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, &device)?;

        let mut cache = None;
        write_kv_cache(
            &mut cache,
            &k.to_dtype(DType::F16)?,
            &v.to_dtype(DType::F16)?,
            0,
        )?;
        let (cached_k, cached_v) = cache.as_ref().expect("cache initialized").current()?;
        let expected = attention_with_repeat_kv(
            &q,
            &cached_k.to_dtype(DType::F32)?,
            &cached_v.to_dtype(DType::F32)?,
            None,
            &neg_inf,
            4,
            2,
            4,
        )?;
        let actual = decode_attention_f32_q_f16_kv_cpu(&q, &cached_k, &cached_v, 4, 2, 4)?
            .expect("f16 kv-cache attention fast path");
        assert_close(&actual, &expected, 1e-5)
    }

    // ── Mask shape tests ──────────────────────────────────────────────────────

    /// Classic square mask: index_pos=0 produces (seq_len, seq_len).
    #[test]
    fn causal_mask_square_shape() -> Result<()> {
        let mask = build_causal_mask(4, 0, &Device::Cpu)?;
        assert_eq!(mask.dims(), [4, 4]);
        Ok(())
    }

    /// Rectangular mask: index_pos=N produces (seq_len, N + seq_len).
    #[test]
    fn causal_mask_rectangular_shape() -> Result<()> {
        let mask = build_causal_mask(4, 65, &Device::Cpu)?;
        assert_eq!(mask.dims(), [4, 69]);
        Ok(())
    }

    // ── Mask value tests ──────────────────────────────────────────────────────

    /// Square mask values: standard lower-triangular pattern (0=attend, 1=block).
    ///
    /// For seq_len=3, index_pos=0:
    ///   row 0 (global pos 0): attend to pos 0             → [0, 1, 1]
    ///   row 1 (global pos 1): attend to pos 0..1           → [0, 0, 1]
    ///   row 2 (global pos 2): attend to pos 0..2           → [0, 0, 0]
    #[test]
    fn causal_mask_square_values() -> Result<()> {
        let mask = build_causal_mask(3, 0, &Device::Cpu)?;
        let data: Vec<u8> = mask.flatten_all()?.to_vec1()?;
        assert_eq!(data, [0, 1, 1, 0, 0, 1, 0, 0, 0]);
        Ok(())
    }

    /// Rectangular mask values: prefix columns are all-zero, user columns
    /// form the causal triangle.
    ///
    /// For seq_len=3, index_pos=2 → kv_len=5:
    ///   row 0 (global pos 2): attend to kv 0..2  → [0,0, 0,1,1]
    ///   row 1 (global pos 3): attend to kv 0..3  → [0,0, 0,0,1]
    ///   row 2 (global pos 4): attend to kv 0..4  → [0,0, 0,0,0]
    #[test]
    fn causal_mask_rectangular_values() -> Result<()> {
        let mask = build_causal_mask(3, 2, &Device::Cpu)?;
        let data: Vec<u8> = mask.flatten_all()?.to_vec1()?;
        #[rustfmt::skip]
        assert_eq!(data, [
            0, 0,  0, 1, 1,
            0, 0,  0, 0, 1,
            0, 0,  0, 0, 0,
        ]);
        Ok(())
    }

    /// A single-token query (seq_len=1) with prefix produces a single row
    /// of all zeros — it can attend to every key including itself.
    #[test]
    fn causal_mask_single_query_with_prefix() -> Result<()> {
        let mask = build_causal_mask(1, 10, &Device::Cpu)?;
        assert_eq!(mask.dims(), [1, 11]);
        let data: Vec<u8> = mask.flatten_all()?.to_vec1()?;
        assert!(
            data.iter().all(|&v| v == 0),
            "single-query mask should be all-zero"
        );
        Ok(())
    }

    // ── Mask broadcast compatibility test ─────────────────────────────────────

    /// Verify the mask can be broadcast to (batch, heads, seq_len, kv_len) —
    /// the exact shape produced by `Q @ K^T` in forward_attn.
    /// This is the broadcast that previously panicked when index_pos > 0.
    #[test]
    fn causal_mask_broadcasts_to_attention_shape() -> Result<()> {
        let batch = 1usize;
        let heads = 8usize;
        let seq_len = 4usize;
        let index_pos = 10usize;

        let mask = build_causal_mask(seq_len, index_pos, &Device::Cpu)?;
        // Simulate the attention score shape Q @ K^T → (batch, heads, seq_len, kv_len)
        let kv_len = index_pos + seq_len;
        let att_shape = &[batch, heads, seq_len, kv_len];
        let broadcasted = mask.broadcast_as(att_shape.as_slice())?;
        assert_eq!(broadcasted.dims(), att_shape);
        Ok(())
    }
}
