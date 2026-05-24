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

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::quantized_nn::RmsNorm;
use candle::quantized::{ggml_file, gguf_file};
use candle::quantized::{GgmlDType, QTensor};
use candle::{CpuStorage, DType, Device, IndexOp, Result, Storage, Tensor};
use candle_nn::{Embedding, Module};
use half::f16;

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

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
        Self::from_arc_named(std::sync::Arc::new(qtensor), profile_name)
    }

    fn from_arc_named(
        qtensor: std::sync::Arc<QTensor>,
        profile_name: &'static str,
    ) -> Result<Self> {
        let dtype = qtensor.dtype();
        let weight_shape = qtensor.shape().dims().to_vec();
        let inner = candle::quantized::QMatMul::from_arc(qtensor)?;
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

    fn input_dim(&self) -> Option<usize> {
        self.weight_shape.get(1).copied()
    }

    fn output_dim(&self) -> Option<usize> {
        self.weight_shape.first().copied()
    }

    fn is_f32_slice_eligible(&self) -> bool {
        self.inner.is_f32_slice_eligible()
    }

    fn forward_f32_slice_into(
        &self,
        lhs: &[f32],
        m: usize,
        k: usize,
        dst: &mut [f32],
    ) -> Result<usize> {
        decode_profile::record_qmatmul(
            self.profile_name,
            self.dtype,
            &self.weight_shape,
            &[m, k],
            || self.inner.forward_f32_slice_into(lhs, m, k, dst),
        )
    }

    fn forward_q4k_mlp_pair_f32_slice_into(
        &self,
        other: &Self,
        lhs: &[f32],
        m: usize,
        k: usize,
        dst: &mut [f32],
        other_dst: &mut [f32],
    ) -> Result<bool> {
        if self.dtype != GgmlDType::Q4K
            || other.dtype != GgmlDType::Q4K
            || self.weight_shape != other.weight_shape
        {
            return Ok(false);
        }
        decode_profile::record_qmatmul(
            "ffn_gate_up_pair",
            self.dtype,
            &self.weight_shape,
            &[m, k],
            || {
                self.inner.forward_q4k_mlp_pair_f32_slice_into(
                    &other.inner,
                    lhs,
                    m,
                    k,
                    dst,
                    other_dst,
                )
            },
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

mod decode_fastpath {
    use super::*;

    static ENABLED: OnceLock<bool> = OnceLock::new();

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
        *ENABLED.get_or_init(
            || match std::env::var("CANDLE_ENABLE_LLAMA_DECODE_FASTPATH") {
                Ok(value) => !value.is_empty() && value != "0",
                Err(_) => false,
            },
        )
    }

    pub fn enter(active: bool) -> Guard {
        let next = enabled() && active;
        let prev = ACTIVE.with(|active| {
            let prev = active.get();
            active.set(next);
            prev
        });
        Guard { prev }
    }

    pub fn active() -> bool {
        enabled() && ACTIVE.with(|active| active.get())
    }
}

#[derive(Debug, Clone)]
struct Mlp {
    feed_forward_w1: QMatMul,
    feed_forward_w2: QMatMul,
    feed_forward_w3: QMatMul,
}

#[derive(Default)]
struct DecodeMlpScratch {
    gate: Vec<f32>,
    up: Vec<f32>,
    hidden: Vec<f32>,
    down: Vec<f32>,
}

thread_local! {
    static DECODE_MLP_SCRATCH: RefCell<DecodeMlpScratch> = RefCell::new(DecodeMlpScratch::default());
}

impl Module for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        if decode_fastpath::active() {
            if let Ok(Some(ys)) = self.forward_decode_fastpath(xs) {
                return Ok(ys);
            }
        }
        let w1 = self.feed_forward_w1.forward(xs)?;
        let w3 = self.feed_forward_w3.forward(xs)?;
        let hidden = decode_profile::record("mlp_silu_mul", || candle_nn::ops::silu(&w1)? * w3)?;
        self.feed_forward_w2.forward(&hidden)
    }
}

impl Mlp {
    fn forward_decode_fastpath(&self, xs: &Tensor) -> Result<Option<Tensor>> {
        if !xs.device().is_cpu() || xs.dtype() != DType::F32 {
            return Ok(None);
        }
        let (b_sz, seq_len, hidden_dim) = xs.dims3()?;
        if b_sz != 1 || seq_len != 1 {
            return Ok(None);
        }
        if self.feed_forward_w1.input_dim() != Some(hidden_dim)
            || self.feed_forward_w3.input_dim() != Some(hidden_dim)
        {
            return Ok(None);
        }
        let gate_dim = match self.feed_forward_w1.output_dim() {
            Some(dim) => dim,
            None => return Ok(None),
        };
        if self.feed_forward_w3.output_dim() != Some(gate_dim)
            || self.feed_forward_w2.input_dim() != Some(gate_dim)
        {
            return Ok(None);
        }
        let out_dim = match self.feed_forward_w2.output_dim() {
            Some(dim) => dim,
            None => return Ok(None),
        };

        let (storage, layout) = xs.storage_and_layout();
        let input = match &*storage {
            Storage::Cpu(CpuStorage::F32(data)) => data.as_slice(),
            _ => return Ok(None),
        };
        let Some((start, end)) = layout.contiguous_offsets() else {
            return Ok(None);
        };
        let input = &input[start..end];
        if input.len() != hidden_dim {
            return Ok(None);
        }

        let output = DECODE_MLP_SCRATCH.with(|scratch| -> Result<Option<Vec<f32>>> {
            let mut scratch = scratch.borrow_mut();
            scratch.gate.resize(gate_dim, 0.0);
            scratch.up.resize(gate_dim, 0.0);
            scratch.hidden.resize(gate_dim, 0.0);
            scratch.down.resize(out_dim, 0.0);

            self.feed_forward_w1
                .forward_f32_slice_into(input, 1, hidden_dim, &mut scratch.gate)?;
            self.feed_forward_w3
                .forward_f32_slice_into(input, 1, hidden_dim, &mut scratch.up)?;

            decode_profile::record("mlp_fastpath_silu_mul", || {
                for idx in 0..gate_dim {
                    let gate = scratch.gate[idx];
                    scratch.hidden[idx] = (gate / (1.0 + (-gate).exp())) * scratch.up[idx];
                }
                Ok(())
            })?;

            let DecodeMlpScratch { hidden, down, .. } = &mut *scratch;
            self.feed_forward_w2.forward_f32_slice_into(
                hidden.as_slice(),
                1,
                gate_dim,
                down.as_mut_slice(),
            )?;
            Ok(Some(std::mem::take(&mut scratch.down)))
        })?;

        let Some(output) = output else {
            return Ok(None);
        };
        Ok(Some(Tensor::from_storage(
            Storage::Cpu(CpuStorage::F32(output)),
            (b_sz, seq_len, out_dim),
            candle::op::BackpropOp::none(),
            false,
        )))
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

#[derive(Debug, Clone)]
struct CpuDecodeLayerKvCache {
    k: Vec<f16>,
    v: Vec<f16>,
    len: usize,
    capacity: usize,
    n_kv_head: usize,
    head_dim: usize,
    initialized: bool,
}

impl Default for CpuDecodeLayerKvCache {
    fn default() -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            len: 0,
            capacity: 0,
            n_kv_head: 0,
            head_dim: 0,
            initialized: false,
        }
    }
}

impl CpuDecodeLayerKvCache {
    fn reset(&mut self) {
        self.len = 0;
        self.initialized = false;
    }

    fn ensure_shape(&mut self, n_kv_head: usize, head_dim: usize) {
        if self.n_kv_head != n_kv_head || self.head_dim != head_dim {
            self.k.clear();
            self.v.clear();
            self.len = 0;
            self.capacity = 0;
            self.n_kv_head = n_kv_head;
            self.head_dim = head_dim;
            self.initialized = false;
        }
    }

    fn ensure_capacity(&mut self, required_len: usize) {
        if required_len <= self.capacity {
            return;
        }
        let new_capacity = next_kv_cache_capacity(self.capacity, required_len);
        let elem_count = new_capacity * self.n_kv_head * self.head_dim;
        self.k.resize(elem_count, f16::ZERO);
        self.v.resize(elem_count, f16::ZERO);
        self.capacity = new_capacity;
    }

    fn init_from_tensor_cache(
        &mut self,
        tensor_cache: &KvCache,
        len: usize,
        n_kv_head: usize,
        head_dim: usize,
    ) -> Result<()> {
        self.ensure_shape(n_kv_head, head_dim);
        if tensor_cache.len < len {
            candle::bail!(
                "cannot initialize CPU decode KV cache: tensor cache length {} is shorter than requested prefix {len}",
                tensor_cache.len
            )
        }
        self.ensure_capacity(len);
        copy_tensor_cache_to_cpu_f16(
            &tensor_cache.k,
            &mut self.k,
            len,
            n_kv_head,
            head_dim,
            self.capacity,
        )?;
        copy_tensor_cache_to_cpu_f16(
            &tensor_cache.v,
            &mut self.v,
            len,
            n_kv_head,
            head_dim,
            self.capacity,
        )?;
        self.len = len;
        self.initialized = true;
        Ok(())
    }

    fn prepare_for_append(
        &mut self,
        tensor_cache: Option<&KvCache>,
        index_pos: usize,
        n_kv_head: usize,
        head_dim: usize,
    ) -> Result<()> {
        self.ensure_shape(n_kv_head, head_dim);
        if !self.initialized {
            let Some(tensor_cache) = tensor_cache else {
                candle::bail!(
                    "cannot initialize CPU decode KV cache at position {index_pos}: tensor cache is empty"
                )
            };
            self.init_from_tensor_cache(tensor_cache, index_pos, n_kv_head, head_dim)?;
        } else if index_pos > self.len {
            candle::bail!(
                "cannot continue CPU decode KV cache at position {index_pos}: cache length is {}",
                self.len
            )
        } else {
            self.len = index_pos;
        }
        self.ensure_capacity(index_pos + 1);
        Ok(())
    }

    fn append_f32(&mut self, k: &[f32], v: &[f32], index_pos: usize) -> Result<()> {
        let kv_dim = self.n_kv_head * self.head_dim;
        if k.len() != kv_dim || v.len() != kv_dim {
            candle::bail!(
                "CPU decode KV append shape mismatch, got k={}, v={}, expected {kv_dim}",
                k.len(),
                v.len()
            )
        }
        if index_pos != self.len {
            candle::bail!(
                "CPU decode KV append expected position {}, got {index_pos}",
                self.len
            )
        }
        let dst_base = index_pos * kv_dim;
        for idx in 0..kv_dim {
            self.k[dst_base + idx] = f16::from_f32(k[idx]);
            self.v[dst_base + idx] = f16::from_f32(v[idx]);
        }
        self.len = index_pos + 1;
        Ok(())
    }
}

#[derive(Debug, Clone, Default)]
struct CpuDecodeScratch {
    hidden: Vec<f32>,
    norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_scores: Vec<f32>,
    attn: Vec<f32>,
    attn_out: Vec<f32>,
    mlp_gate: Vec<f32>,
    mlp_up: Vec<f32>,
    mlp_hidden: Vec<f32>,
    mlp_down: Vec<f32>,
    layer_kv: Vec<CpuDecodeLayerKvCache>,
    started: bool,
}

impl CpuDecodeScratch {
    fn reset(&mut self) {
        self.started = false;
        for layer in self.layer_kv.iter_mut() {
            layer.reset();
        }
    }

    fn ensure_layer_count(&mut self, layer_count: usize) {
        self.layer_kv
            .resize_with(layer_count, CpuDecodeLayerKvCache::default);
    }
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

fn copy_tensor_cache_to_cpu_f16(
    src: &Tensor,
    dst: &mut [f16],
    len: usize,
    n_kv_head: usize,
    head_dim: usize,
    dst_capacity: usize,
) -> Result<()> {
    let (b_sz, src_n_kv_head, src_len, src_head_dim) = src.dims4()?;
    if b_sz != 1 || src_n_kv_head != n_kv_head || src_len < len || src_head_dim != head_dim {
        candle::bail!(
            "CPU decode KV cache init shape mismatch, got {:?}, expected [1, {n_kv_head}, >= {len}, {head_dim}]",
            src.dims()
        )
    }
    if dst.len() < dst_capacity * n_kv_head * head_dim {
        candle::bail!(
            "CPU decode KV destination too short: {}, expected at least {}",
            dst.len(),
            dst_capacity * n_kv_head * head_dim
        )
    }
    let (storage, layout) = src.storage_and_layout();
    let stride = layout.stride();
    if stride.len() != 4 || !src.device().is_cpu() {
        candle::bail!("CPU decode KV cache init expects a CPU rank-4 tensor")
    }
    let start = layout.start_offset();
    match &*storage {
        Storage::Cpu(CpuStorage::F16(data)) => {
            for pos in 0..len {
                for head in 0..n_kv_head {
                    let src_base = start + head * stride[1] + pos * stride[2];
                    let dst_base = (pos * n_kv_head + head) * head_dim;
                    for dim in 0..head_dim {
                        dst[dst_base + dim] = data[src_base + dim * stride[3]];
                    }
                }
            }
        }
        Storage::Cpu(CpuStorage::F32(data)) => {
            for pos in 0..len {
                for head in 0..n_kv_head {
                    let src_base = start + head * stride[1] + pos * stride[2];
                    let dst_base = (pos * n_kv_head + head) * head_dim;
                    for dim in 0..head_dim {
                        dst[dst_base + dim] = f16::from_f32(data[src_base + dim * stride[3]]);
                    }
                }
            }
        }
        _ => candle::bail!("CPU decode KV cache init expects CPU f16/f32 storage"),
    }
    Ok(())
}

fn cpu_f16_kv_cache_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("CANDLE_DISABLE_CPU_F16_KV_CACHE") {
        Ok(value) => value.is_empty() || value == "0",
        Err(_) => true,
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

        let denom = softmax_inplace_sub_max_f32(&mut scores, max_score);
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

fn cpu_decode_executor_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("CANDLE_DISABLE_LLAMA_CPU_DECODE") {
        Ok(value) => value.is_empty() || value == "0",
        Err(_) => true,
    })
}

fn cpu_decode_token_id(x: &Tensor) -> Result<Option<usize>> {
    if !x.device().is_cpu() {
        return Ok(None);
    }
    let Ok((b_sz, seq_len)) = x.dims2() else {
        return Ok(None);
    };
    if b_sz != 1 || seq_len != 1 {
        return Ok(None);
    }
    let (storage, layout) = x.storage_and_layout();
    let offset = layout.start_offset();
    match &*storage {
        Storage::Cpu(CpuStorage::U32(data)) => Ok(Some(data[offset] as usize)),
        Storage::Cpu(CpuStorage::U8(data)) => Ok(Some(data[offset] as usize)),
        Storage::Cpu(CpuStorage::I64(data)) => {
            let token = data[offset];
            if token < 0 {
                candle::bail!("negative token id {token}")
            }
            Ok(Some(token as usize))
        }
        _ => Ok(None),
    }
}

fn embedding_cpu_f32_eligible(embedding: &Embedding) -> bool {
    let embeddings = embedding.embeddings();
    embeddings.device().is_cpu() && embeddings.dtype() == DType::F32 && embeddings.dims().len() == 2
}

/// Holds the token embedding table either lazily (as a quantized tensor with
/// per-row dequant on demand) or eagerly (as the dequantized f32 matrix).
/// The lazy variant skips materialising the ~1.5 GiB f32 matrix for
/// 128k-vocab × 3072-hidden models at load time; the eager variant exists
/// for the legacy ggml-file load path and for tied-embedding models where
/// the QTensor is moved into the output projection.
#[derive(Debug, Clone)]
pub(super) enum TokEmbeddings {
    Lazy(std::sync::Arc<QTensor>),
    Eager(Embedding),
}

impl TokEmbeddings {
    fn dims2(&self) -> Result<(usize, usize)> {
        match self {
            Self::Lazy(q) => q.shape().dims2(),
            Self::Eager(e) => e.embeddings().dims2(),
        }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Lazy(q) => embed_tokens_lazy(q, x),
            Self::Eager(e) => e.forward(x),
        }
    }

    fn copy_row_f32_into(&self, token_id: usize, dst: &mut [f32]) -> Result<()> {
        match self {
            Self::Lazy(q) => q.dequantize_row_into_f32(token_id, dst),
            Self::Eager(e) => copy_embedding_row_f32(e, token_id, dst),
        }
    }

    fn cpu_decode_eligible(&self) -> bool {
        match self {
            Self::Lazy(q) => q.device().is_cpu() && q.shape().dims2().is_ok(),
            Self::Eager(e) => embedding_cpu_f32_eligible(e),
        }
    }
}

fn embed_tokens_lazy(q: &QTensor, x: &Tensor) -> Result<Tensor> {
    let dims = x.dims();
    if dims.len() != 2 {
        candle::bail!("token id tensor must be 2D, got {dims:?}")
    }
    let (b_sz, seq_len) = (dims[0], dims[1]);
    let (_vocab, hidden_dim) = q.shape().dims2()?;
    let flat = x.flatten_all()?;
    let token_ids: Vec<usize> = match flat.dtype() {
        DType::U32 => flat.to_vec1::<u32>()?.into_iter().map(|v| v as usize).collect(),
        DType::U8 => flat.to_vec1::<u8>()?.into_iter().map(|v| v as usize).collect(),
        DType::I64 => flat
            .to_vec1::<i64>()?
            .into_iter()
            .map(|v| {
                if v < 0 {
                    candle::bail!("negative token id {v}")
                }
                Ok(v as usize)
            })
            .collect::<Result<Vec<_>>>()?,
        other => candle::bail!("unsupported token id dtype {other:?} for lazy embedding"),
    };
    let mut out = vec![0f32; b_sz * seq_len * hidden_dim];
    for (i, &tid) in token_ids.iter().enumerate() {
        let dst = &mut out[i * hidden_dim..(i + 1) * hidden_dim];
        q.dequantize_row_into_f32(tid, dst)?;
    }
    Tensor::from_vec(out, (b_sz, seq_len, hidden_dim), x.device())
}

fn copy_embedding_row_f32(embedding: &Embedding, token_id: usize, dst: &mut [f32]) -> Result<()> {
    let embeddings = embedding.embeddings();
    let (vocab_size, hidden_dim) = embeddings.dims2()?;
    if token_id >= vocab_size {
        candle::bail!("token id {token_id} outside embedding vocab size {vocab_size}")
    }
    if dst.len() != hidden_dim {
        candle::bail!(
            "embedding output length {} incompatible with hidden dim {hidden_dim}",
            dst.len()
        )
    }
    let (storage, layout) = embeddings.storage_and_layout();
    let stride = layout.stride();
    if stride.len() != 2 {
        candle::bail!("embedding table must be rank 2")
    }
    let data = match &*storage {
        Storage::Cpu(CpuStorage::F32(data)) => data.as_slice(),
        _ => candle::bail!("CPU decode embedding path expects CPU f32 embeddings"),
    };
    let row_base = layout.start_offset() + token_id * stride[0];
    for (dim, dst) in dst.iter_mut().enumerate() {
        *dst = data[row_base + dim * stride[1]];
    }
    Ok(())
}

fn rope_tables_f32_eligible(cos: &Tensor, sin: &Tensor, head_dim: usize) -> bool {
    if !cos.device().is_cpu()
        || !sin.device().is_cpu()
        || cos.dtype() != DType::F32
        || sin.dtype() != DType::F32
        || head_dim % 2 != 0
    {
        return false;
    }
    let Ok((_cos_seq_len, cos_dim)) = cos.dims2() else {
        return false;
    };
    let Ok((_sin_seq_len, sin_dim)) = sin.dims2() else {
        return false;
    };
    cos_dim == head_dim / 2 && sin_dim == head_dim / 2
}

fn apply_rope_f32_slice_in_place(
    x: &mut [f32],
    n_head: usize,
    head_dim: usize,
    cos: &Tensor,
    sin: &Tensor,
    index_pos: usize,
) -> Result<()> {
    if x.len() != n_head * head_dim {
        candle::bail!(
            "RoPE slice length {} incompatible with ({n_head}, {head_dim})",
            x.len()
        )
    }
    if head_dim % 2 != 0 {
        candle::bail!("RoPE head dimension {head_dim} is not even")
    }
    let (cos_seq_len, cos_dim) = cos.dims2()?;
    let (sin_seq_len, sin_dim) = sin.dims2()?;
    if index_pos >= cos_seq_len
        || index_pos >= sin_seq_len
        || cos_dim != head_dim / 2
        || sin_dim != head_dim / 2
    {
        candle::bail!(
            "RoPE table shape mismatch at position {index_pos}, cos={:?}, sin={:?}, head_dim={head_dim}",
            cos.dims(),
            sin.dims()
        )
    }
    let (cos_storage, cos_layout) = cos.storage_and_layout();
    let cos_data = match &*cos_storage {
        Storage::Cpu(CpuStorage::F32(data)) => data.as_slice(),
        _ => candle::bail!("CPU decode RoPE expects CPU f32 cos table"),
    };
    let (sin_storage, sin_layout) = sin.storage_and_layout();
    let sin_data = match &*sin_storage {
        Storage::Cpu(CpuStorage::F32(data)) => data.as_slice(),
        _ => candle::bail!("CPU decode RoPE expects CPU f32 sin table"),
    };
    let cos_stride = cos_layout.stride();
    let sin_stride = sin_layout.stride();
    if cos_stride.len() != 2 || sin_stride.len() != 2 {
        candle::bail!("CPU decode RoPE expects rank-2 tables")
    }
    let cos_start = cos_layout.start_offset() + index_pos * cos_stride[0];
    let sin_start = sin_layout.start_offset() + index_pos * sin_stride[0];

    if x86_avx2_fma_enabled() && cos_stride[1] == 1 && sin_stride[1] == 1 {
        let cos_row = &cos_data[cos_start..cos_start + head_dim / 2];
        let sin_row = &sin_data[sin_start..sin_start + head_dim / 2];
        unsafe {
            apply_rope_f32_slice_in_place_avx2(x, n_head, head_dim, cos_row, sin_row);
        }
        return Ok(());
    }

    for head_idx in 0..n_head {
        let head_offset = head_idx * head_dim;
        for dim_idx in (0..head_dim).step_by(2) {
            let rope_idx = dim_idx / 2;
            let x0 = x[head_offset + dim_idx];
            let x1 = x[head_offset + dim_idx + 1];
            let cos = cos_data[cos_start + rope_idx * cos_stride[1]];
            let sin = sin_data[sin_start + rope_idx * sin_stride[1]];
            x[head_offset + dim_idx] = x0 * cos - x1 * sin;
            x[head_offset + dim_idx + 1] = x0 * sin + x1 * cos;
        }
    }
    Ok(())
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn x86_avx2_fma_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    })
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
fn x86_avx2_fma_enabled() -> bool {
    false
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn x86_avx2_f16c_fma_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("f16c")
            && std::is_x86_feature_detected!("fma")
    })
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
fn x86_avx2_f16c_fma_enabled() -> bool {
    false
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_rope_f32_slice_in_place_avx2(
    x: &mut [f32],
    n_head: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let pairs = head_dim / 2;
    for head_idx in 0..n_head {
        let head_offset = head_idx * head_dim;
        let mut rope_idx = 0;
        while rope_idx + 8 <= pairs {
            let x_base = head_offset + rope_idx * 2;
            let x0 = _mm256_set_ps(
                x[x_base + 14],
                x[x_base + 12],
                x[x_base + 10],
                x[x_base + 8],
                x[x_base + 6],
                x[x_base + 4],
                x[x_base + 2],
                x[x_base],
            );
            let x1 = _mm256_set_ps(
                x[x_base + 15],
                x[x_base + 13],
                x[x_base + 11],
                x[x_base + 9],
                x[x_base + 7],
                x[x_base + 5],
                x[x_base + 3],
                x[x_base + 1],
            );
            let cos = _mm256_loadu_ps(cos.as_ptr().add(rope_idx));
            let sin = _mm256_loadu_ps(sin.as_ptr().add(rope_idx));
            let y0 = _mm256_fnmadd_ps(x1, sin, _mm256_mul_ps(x0, cos));
            let y1 = _mm256_fmadd_ps(x0, sin, _mm256_mul_ps(x1, cos));

            let mut y0_arr = [0f32; 8];
            let mut y1_arr = [0f32; 8];
            _mm256_storeu_ps(y0_arr.as_mut_ptr(), y0);
            _mm256_storeu_ps(y1_arr.as_mut_ptr(), y1);
            for lane in 0..8 {
                x[x_base + lane * 2] = y0_arr[lane];
                x[x_base + lane * 2 + 1] = y1_arr[lane];
            }
            rope_idx += 8;
        }

        while rope_idx < pairs {
            let dim_idx = rope_idx * 2;
            let x0 = x[head_offset + dim_idx];
            let x1 = x[head_offset + dim_idx + 1];
            let cos = cos[rope_idx];
            let sin = sin[rope_idx];
            x[head_offset + dim_idx] = x0 * cos - x1 * sin;
            x[head_offset + dim_idx + 1] = x0 * sin + x1 * cos;
            rope_idx += 1;
        }
    }
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
unsafe fn apply_rope_f32_slice_in_place_avx2(
    _x: &mut [f32],
    _n_head: usize,
    _head_dim: usize,
    _cos: &[f32],
    _sin: &[f32],
) {
}

fn dot_f32_f16(q: &[f32], k: &[f16], use_simd: bool) -> f32 {
    debug_assert_eq!(q.len(), k.len());
    if use_simd {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        unsafe {
            return dot_f32_f16_avx2(q, k);
        }
    }
    q.iter()
        .zip(k.iter())
        .map(|(q, k)| *q * k.to_f32())
        .sum::<f32>()
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn dot_f32_f16_avx2(q: &[f32], k: &[f16]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mut idx = 0;
    while idx + 8 <= q.len() {
        let qv = _mm256_loadu_ps(q.as_ptr().add(idx));
        let kv = _mm_loadu_si128(k.as_ptr().add(idx) as *const __m128i);
        let kv = _mm256_cvtph_ps(kv);
        acc = _mm256_fmadd_ps(qv, kv, acc);
        idx += 8;
    }

    let mut tmp = [0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut sum = tmp.iter().sum::<f32>();
    while idx < q.len() {
        sum += q[idx] * k[idx].to_f32();
        idx += 1;
    }
    sum
}

fn accumulate_weighted_f16(weight: f32, v: &[f16], out: &mut [f32], use_simd: bool) {
    debug_assert_eq!(v.len(), out.len());
    if use_simd {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        unsafe {
            accumulate_weighted_f16_avx2(weight, v, out);
            return;
        }
    }
    for (dst, v) in out.iter_mut().zip(v.iter()) {
        *dst += weight * v.to_f32();
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn accumulate_weighted_f16_avx2(weight: f32, v: &[f16], out: &mut [f32]) {
    let weight = _mm256_set1_ps(weight);
    let mut idx = 0;
    while idx + 8 <= v.len() {
        let vv = _mm_loadu_si128(v.as_ptr().add(idx) as *const __m128i);
        let vv = _mm256_cvtph_ps(vv);
        let dst = _mm256_loadu_ps(out.as_ptr().add(idx));
        let dst = _mm256_fmadd_ps(weight, vv, dst);
        _mm256_storeu_ps(out.as_mut_ptr().add(idx), dst);
        idx += 8;
    }
    while idx < v.len() {
        out[idx] += _mm256_cvtss_f32(weight) * v[idx].to_f32();
        idx += 1;
    }
}

// Cephes-style AVX2 exp(x), accurate to ~1 ULP for x in [-87, 88]. Inputs
// outside the safe range are clamped so the result is a normal float (0 or
// finite max), matching the behaviour we want for softmax and sigmoid.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_ps_avx2(x: __m256) -> __m256 {
    let exp_hi = _mm256_set1_ps(88.376_26);
    let exp_lo = _mm256_set1_ps(-88.376_26);
    let log2ef = _mm256_set1_ps(1.442_695_04);
    let exp_c1 = _mm256_set1_ps(0.693_359_4);
    let exp_c2 = _mm256_set1_ps(-2.121_944_4e-4);
    let one = _mm256_set1_ps(1.0);

    let x = _mm256_min_ps(x, exp_hi);
    let x = _mm256_max_ps(x, exp_lo);

    let fx = _mm256_mul_ps(x, log2ef);
    let n_int = _mm256_cvtps_epi32(fx);
    let n_f = _mm256_cvtepi32_ps(n_int);

    let tmp = _mm256_mul_ps(n_f, exp_c1);
    let z = _mm256_mul_ps(n_f, exp_c2);
    let r = _mm256_sub_ps(x, tmp);
    let r = _mm256_sub_ps(r, z);

    let p0 = _mm256_set1_ps(1.987_569_15e-4);
    let p1 = _mm256_set1_ps(1.398_199_95e-3);
    let p2 = _mm256_set1_ps(8.333_452e-3);
    let p3 = _mm256_set1_ps(4.166_579_6e-2);
    let p4 = _mm256_set1_ps(1.666_666_5e-1);
    let p5 = _mm256_set1_ps(5.000_000_1e-1);

    let y = _mm256_fmadd_ps(p0, r, p1);
    let y = _mm256_fmadd_ps(y, r, p2);
    let y = _mm256_fmadd_ps(y, r, p3);
    let y = _mm256_fmadd_ps(y, r, p4);
    let y = _mm256_fmadd_ps(y, r, p5);
    let rr = _mm256_mul_ps(r, r);
    let y = _mm256_fmadd_ps(y, rr, r);
    let y = _mm256_add_ps(y, one);

    let n_biased = _mm256_add_epi32(n_int, _mm256_set1_epi32(0x7f));
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(n_biased, 23));
    _mm256_mul_ps(y, pow2n)
}

fn silu_mul_f32(gate: &[f32], up: &[f32], out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    if x86_avx2_fma_enabled() {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        unsafe {
            silu_mul_f32_avx2(gate, up, out);
            return;
        }
    }
    for ((dst, &g), &u) in out.iter_mut().zip(gate.iter()).zip(up.iter()) {
        *dst = (g / (1.0 + (-g).exp())) * u;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_mul_f32_avx2(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let mut idx = 0;
    while idx + 8 <= gate.len() {
        let g = _mm256_loadu_ps(gate.as_ptr().add(idx));
        let u = _mm256_loadu_ps(up.as_ptr().add(idx));
        let neg_g = _mm256_sub_ps(zero, g);
        let exp_neg_g = exp_ps_avx2(neg_g);
        let denom = _mm256_add_ps(one, exp_neg_g);
        let silu = _mm256_div_ps(g, denom);
        _mm256_storeu_ps(out.as_mut_ptr().add(idx), _mm256_mul_ps(silu, u));
        idx += 8;
    }
    while idx < gate.len() {
        let g = gate[idx];
        out[idx] = (g / (1.0 + (-g).exp())) * up[idx];
        idx += 1;
    }
}

fn add_assign_f32(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    if x86_avx2_fma_enabled() {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        unsafe {
            add_assign_f32_avx2(dst, src);
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn add_assign_f32_avx2(dst: &mut [f32], src: &[f32]) {
    let mut idx = 0;
    while idx + 8 <= dst.len() {
        let d = _mm256_loadu_ps(dst.as_ptr().add(idx));
        let s = _mm256_loadu_ps(src.as_ptr().add(idx));
        _mm256_storeu_ps(dst.as_mut_ptr().add(idx), _mm256_add_ps(d, s));
        idx += 8;
    }
    while idx < dst.len() {
        dst[idx] += src[idx];
        idx += 1;
    }
}

// Writes `(score - max_score).exp()` back to `scores` and returns the sum of
// the exponentiated values (the softmax denominator).
fn softmax_inplace_sub_max_f32(scores: &mut [f32], max_score: f32) -> f32 {
    if x86_avx2_fma_enabled() {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        unsafe {
            return softmax_inplace_sub_max_f32_avx2(scores, max_score);
        }
    }
    let mut denom = 0f32;
    for score in scores.iter_mut() {
        let e = (*score - max_score).exp();
        *score = e;
        denom += e;
    }
    denom
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_inplace_sub_max_f32_avx2(scores: &mut [f32], max_score: f32) -> f32 {
    let max_v = _mm256_set1_ps(max_score);
    let mut acc = _mm256_setzero_ps();
    let mut idx = 0;
    while idx + 8 <= scores.len() {
        let s = _mm256_loadu_ps(scores.as_ptr().add(idx));
        let r = _mm256_sub_ps(s, max_v);
        let e = exp_ps_avx2(r);
        _mm256_storeu_ps(scores.as_mut_ptr().add(idx), e);
        acc = _mm256_add_ps(acc, e);
        idx += 8;
    }
    let mut tmp = [0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut denom = tmp.iter().sum::<f32>();
    while idx < scores.len() {
        let e = (scores[idx] - max_score).exp();
        scores[idx] = e;
        denom += e;
        idx += 1;
    }
    denom
}

fn decode_attention_f32_q_cpu_f16_kv_cache(
    q: &[f32],
    cache: &CpuDecodeLayerKvCache,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    scores: &mut Vec<f32>,
    out: &mut [f32],
) -> Result<()> {
    if n_kv_head == 0 || n_head == 0 || n_head % n_kv_head != 0 {
        candle::bail!(
            "invalid attention head configuration: n_head={n_head}, n_kv_head={n_kv_head}"
        )
    }
    if q.len() != n_head * head_dim || out.len() != n_head * head_dim {
        candle::bail!(
            "attention slice shape mismatch, q={}, out={}, expected {}",
            q.len(),
            out.len(),
            n_head * head_dim
        )
    }
    if cache.len == 0 {
        candle::bail!("CPU decode attention cache is empty")
    }
    scores.resize(cache.len, 0.0);
    out.fill(0.0);
    let n_rep = n_head / n_kv_head;
    let kv_dim = n_kv_head * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let use_simd = x86_avx2_f16c_fma_enabled();

    for q_head in 0..n_head {
        let kv_head = q_head / n_rep;
        let q_base = q_head * head_dim;
        let mut max_score = f32::NEG_INFINITY;
        for (pos, score) in scores.iter_mut().enumerate() {
            let kv_base = pos * kv_dim + kv_head * head_dim;
            let dot = dot_f32_f16(
                &q[q_base..q_base + head_dim],
                &cache.k[kv_base..kv_base + head_dim],
                use_simd,
            );
            let scaled = dot * scale;
            *score = scaled;
            max_score = max_score.max(scaled);
        }

        let denom = softmax_inplace_sub_max_f32(scores, max_score);
        if denom == 0.0 {
            continue;
        }

        let out_base = q_head * head_dim;
        for (pos, &score) in scores.iter().enumerate() {
            let weight = score / denom;
            let kv_base = pos * kv_dim + kv_head * head_dim;
            accumulate_weighted_f16(
                weight,
                &cache.v[kv_base..kv_base + head_dim],
                &mut out[out_base..out_base + head_dim],
                use_simd,
            );
        }
    }
    Ok(())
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
    tok_embeddings: TokEmbeddings,
    layers: Vec<LayerWeights>,
    norm: RmsNorm,
    output: QMatMul,
    /// Mask cache keyed by (seq_len, kv_len).
    /// kv_len = index_pos + seq_len, so the mask is rectangular when prefix
    /// KV cache entries exist (index_pos > 0).
    masks: HashMap<(usize, usize), Tensor>,
    cpu_decode: CpuDecodeScratch,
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
            tok_embeddings: TokEmbeddings::Eager(Embedding::new(
                tok_embeddings,
                ct.hparams.n_embd as usize,
            )),
            layers,
            norm,
            output: QMatMul::from_qtensor_named(output, "output")?,
            masks: HashMap::new(),
            cpu_decode: CpuDecodeScratch::default(),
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

        // Keep the token-embedding table quantized and dequantize one row
        // per token (or per prompt position) instead of materialising the
        // full ~1.5 GiB f32 matrix at load time. For tied-embedding models
        // (no separate `output.weight`) we share a single Arc<QTensor>
        // between the embedding table and the output projection, so the
        // 336 MiB of Q6_K weights only live in memory once.
        let _ = embedding_length;
        let has_output_weight = ct.tensor_infos.contains_key("output.weight");
        let tok_embeddings_arc = std::sync::Arc::new(
            ct.tensor(reader, "token_embd.weight", device)?,
        );
        let norm = RmsNorm::from_qtensor(
            ct.tensor(reader, "output_norm.weight", device)?,
            rms_norm_eps,
        )?;
        let output_qmatmul = if has_output_weight {
            let output = ct.tensor(reader, "output.weight", device)?;
            QMatMul::from_qtensor_named(output, "output")?
        } else {
            QMatMul::from_arc_named(tok_embeddings_arc.clone(), "output")?
        };
        let tok_embeddings = TokEmbeddings::Lazy(tok_embeddings_arc);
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
            tok_embeddings,
            layers,
            norm,
            output: output_qmatmul,
            masks: HashMap::new(),
            cpu_decode: CpuDecodeScratch::default(),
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

    fn qmatmul_f32_slice_eligible(qmatmul: &QMatMul, input_dim: usize, output_dim: usize) -> bool {
        qmatmul.is_f32_slice_eligible()
            && qmatmul.input_dim() == Some(input_dim)
            && qmatmul.output_dim() == Some(output_dim)
    }

    fn cpu_decode_eligible(&self, x: &Tensor, index_pos: usize) -> Result<bool> {
        if !cpu_decode_executor_enabled() || index_pos == 0 || !x.device().is_cpu() {
            return Ok(false);
        }
        let Some(token_id) = cpu_decode_token_id(x)? else {
            return Ok(false);
        };
        self.cpu_decode_token_eligible(token_id, index_pos)
    }

    fn cpu_decode_token_eligible(&self, token_id: usize, index_pos: usize) -> Result<bool> {
        if !cpu_decode_executor_enabled() || index_pos == 0 {
            return Ok(false);
        }
        if !self.tok_embeddings.cpu_decode_eligible() {
            return Ok(false);
        }
        let (vocab_size, hidden_dim) = self.tok_embeddings.dims2()?;
        if token_id >= vocab_size {
            return Ok(false);
        }
        if !self.norm.is_f32_slice_eligible(hidden_dim)
            || !Self::qmatmul_f32_slice_eligible(
                &self.output,
                hidden_dim,
                self.output.output_dim().unwrap_or(0),
            )
        {
            return Ok(false);
        }

        for layer in self.layers.iter() {
            let q_dim = layer.n_head * layer.head_dim;
            let kv_dim = layer.n_kv_head * layer.head_dim;
            if q_dim != hidden_dim
                || layer.n_head == 0
                || layer.n_kv_head == 0
                || layer.n_head % layer.n_kv_head != 0
                || !rope_tables_f32_eligible(&layer.cos, &layer.sin, layer.head_dim)
                || index_pos >= layer.cos.dim(0)?
                || index_pos >= layer.sin.dim(0)?
                || !layer.attention_norm.is_f32_slice_eligible(hidden_dim)
                || !layer.ffn_norm.is_f32_slice_eligible(hidden_dim)
                || !Self::qmatmul_f32_slice_eligible(&layer.attention_wq, hidden_dim, q_dim)
                || !Self::qmatmul_f32_slice_eligible(&layer.attention_wk, hidden_dim, kv_dim)
                || !Self::qmatmul_f32_slice_eligible(&layer.attention_wv, hidden_dim, kv_dim)
                || !Self::qmatmul_f32_slice_eligible(&layer.attention_wo, q_dim, hidden_dim)
            {
                return Ok(false);
            }

            let MlpOrMoe::Mlp(mlp) = &layer.mlp_or_moe else {
                return Ok(false);
            };
            let Some(intermediate_dim) = mlp.feed_forward_w1.output_dim() else {
                return Ok(false);
            };
            if !Self::qmatmul_f32_slice_eligible(&mlp.feed_forward_w1, hidden_dim, intermediate_dim)
                || !Self::qmatmul_f32_slice_eligible(
                    &mlp.feed_forward_w3,
                    hidden_dim,
                    intermediate_dim,
                )
                || !Self::qmatmul_f32_slice_eligible(
                    &mlp.feed_forward_w2,
                    intermediate_dim,
                    hidden_dim,
                )
            {
                return Ok(false);
            }

            if !self.cpu_decode.started {
                let Some(kv_cache) = layer.kv_cache.as_ref() else {
                    return Ok(false);
                };
                if kv_cache.len < index_pos {
                    return Ok(false);
                }
            }
        }

        Ok(true)
    }

    fn forward_decode_cpu(&mut self, x: &Tensor, index_pos: usize) -> Result<Option<Tensor>> {
        if !self.cpu_decode_eligible(x, index_pos)? {
            if self.cpu_decode.started && index_pos > 0 {
                candle::bail!(
                    "CPU decode executor has already updated its KV cache; refusing to fall back to the stale tensor KV cache"
                )
            }
            return Ok(None);
        }
        let token_id = cpu_decode_token_id(x)?.expect("eligibility checked token id");
        decode_profile::record("cpu_decode_total", || {
            self.forward_decode_cpu_impl(token_id, index_pos).map(Some)
        })
    }

    fn forward_decode_cpu_impl(&mut self, token_id: usize, index_pos: usize) -> Result<Tensor> {
        let vocab_out = self
            .output
            .output_dim()
            .expect("eligibility checked output dim");
        let mut logits = Vec::with_capacity(vocab_out);
        self.forward_decode_cpu_impl_into(token_id, index_pos, &mut logits)?;
        Ok(Tensor::from_storage(
            Storage::Cpu(CpuStorage::F32(logits)),
            (1, vocab_out),
            candle::op::BackpropOp::none(),
            false,
        ))
    }

    fn forward_decode_cpu_impl_into(
        &mut self,
        token_id: usize,
        index_pos: usize,
        logits: &mut Vec<f32>,
    ) -> Result<()> {
        let (_vocab_size, hidden_dim) = self.tok_embeddings.dims2()?;
        let vocab_out = self
            .output
            .output_dim()
            .expect("eligibility checked output dim");

        let scratch = &mut self.cpu_decode;
        scratch.ensure_layer_count(self.layers.len());
        scratch.hidden.resize(hidden_dim, 0.0);
        self.tok_embeddings
            .copy_row_f32_into(token_id, &mut scratch.hidden)?;
        scratch.started = true;

        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            let q_dim = layer.n_head * layer.head_dim;
            let kv_dim = layer.n_kv_head * layer.head_dim;

            decode_profile::record("cpu_decode_attention_norm", || {
                scratch.norm.resize(hidden_dim, 0.0);
                layer
                    .attention_norm
                    .forward_f32_slice_into(&scratch.hidden, &mut scratch.norm)
            })?;

            scratch.q.resize(q_dim, 0.0);
            scratch.k.resize(kv_dim, 0.0);
            scratch.v.resize(kv_dim, 0.0);
            layer.attention_wq.forward_f32_slice_into(
                &scratch.norm,
                1,
                hidden_dim,
                &mut scratch.q,
            )?;
            layer.attention_wk.forward_f32_slice_into(
                &scratch.norm,
                1,
                hidden_dim,
                &mut scratch.k,
            )?;
            layer.attention_wv.forward_f32_slice_into(
                &scratch.norm,
                1,
                hidden_dim,
                &mut scratch.v,
            )?;

            decode_profile::record("cpu_decode_rope", || {
                apply_rope_f32_slice_in_place(
                    &mut scratch.q,
                    layer.n_head,
                    layer.head_dim,
                    &layer.cos,
                    &layer.sin,
                    index_pos,
                )?;
                apply_rope_f32_slice_in_place(
                    &mut scratch.k,
                    layer.n_kv_head,
                    layer.head_dim,
                    &layer.cos,
                    &layer.sin,
                    index_pos,
                )
            })?;

            let layer_cache = &mut scratch.layer_kv[layer_idx];
            decode_profile::record("cpu_decode_kv_cache", || {
                layer_cache.prepare_for_append(
                    layer.kv_cache.as_ref(),
                    index_pos,
                    layer.n_kv_head,
                    layer.head_dim,
                )?;
                layer_cache.append_f32(&scratch.k, &scratch.v, index_pos)
            })?;

            scratch.attn.resize(q_dim, 0.0);
            decode_profile::record("cpu_decode_attention_core", || {
                decode_attention_f32_q_cpu_f16_kv_cache(
                    &scratch.q,
                    layer_cache,
                    layer.n_head,
                    layer.n_kv_head,
                    layer.head_dim,
                    &mut scratch.attn_scores,
                    &mut scratch.attn,
                )
            })?;

            scratch.attn_out.resize(hidden_dim, 0.0);
            layer.attention_wo.forward_f32_slice_into(
                &scratch.attn,
                1,
                q_dim,
                &mut scratch.attn_out,
            )?;
            decode_profile::record("cpu_decode_attn_residual_add", || {
                add_assign_f32(&mut scratch.hidden, &scratch.attn_out);
                Ok(())
            })?;

            decode_profile::record("cpu_decode_ffn_norm", || {
                scratch.norm.resize(hidden_dim, 0.0);
                layer
                    .ffn_norm
                    .forward_f32_slice_into(&scratch.hidden, &mut scratch.norm)
            })?;

            let MlpOrMoe::Mlp(mlp) = &layer.mlp_or_moe else {
                candle::bail!("CPU decode executor does not support MoE layers")
            };
            let intermediate_dim = mlp
                .feed_forward_w1
                .output_dim()
                .expect("eligibility checked MLP dim");
            scratch.mlp_gate.resize(intermediate_dim, 0.0);
            scratch.mlp_up.resize(intermediate_dim, 0.0);
            scratch.mlp_hidden.resize(intermediate_dim, 0.0);
            let used_gate_up_pair = mlp.feed_forward_w1.forward_q4k_mlp_pair_f32_slice_into(
                &mlp.feed_forward_w3,
                &scratch.norm,
                1,
                hidden_dim,
                &mut scratch.mlp_gate,
                &mut scratch.mlp_up,
            )?;
            if !used_gate_up_pair {
                mlp.feed_forward_w1.forward_f32_slice_into(
                    &scratch.norm,
                    1,
                    hidden_dim,
                    &mut scratch.mlp_gate,
                )?;
                mlp.feed_forward_w3.forward_f32_slice_into(
                    &scratch.norm,
                    1,
                    hidden_dim,
                    &mut scratch.mlp_up,
                )?;
            }
            decode_profile::record("cpu_decode_mlp_silu_mul", || {
                silu_mul_f32(&scratch.mlp_gate, &scratch.mlp_up, &mut scratch.mlp_hidden);
                Ok(())
            })?;
            scratch.mlp_down.resize(hidden_dim, 0.0);
            mlp.feed_forward_w2.forward_f32_slice_into(
                &scratch.mlp_hidden,
                1,
                intermediate_dim,
                &mut scratch.mlp_down,
            )?;
            decode_profile::record("cpu_decode_mlp_residual_add", || {
                add_assign_f32(&mut scratch.hidden, &scratch.mlp_down);
                Ok(())
            })?;
        }

        decode_profile::record("cpu_decode_final_norm", || {
            scratch.norm.resize(hidden_dim, 0.0);
            self.norm
                .forward_f32_slice_into(&scratch.hidden, &mut scratch.norm)
        })?;
        logits.resize(vocab_out, 0.0);
        self.output
            .forward_f32_slice_into(&scratch.norm, 1, hidden_dim, logits)?;
        Ok(())
    }

    fn forward_tensor(&mut self, x: &Tensor, index_pos: usize, seq_len: usize) -> Result<Tensor> {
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

    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (_b_sz, seq_len) = x.dims2()?;
        let _profile_guard = decode_profile::enter_decode(seq_len == 1 && index_pos > 0);
        let _fastpath_guard = decode_fastpath::enter(seq_len == 1 && index_pos > 0);
        if index_pos == 0 {
            self.cpu_decode.reset();
        }
        if let Some(logits) = self.forward_decode_cpu(x, index_pos)? {
            return Ok(logits);
        }
        self.forward_tensor(x, index_pos, seq_len)
    }

    #[doc(hidden)]
    pub fn forward_decode_token_into(
        &mut self,
        token_id: u32,
        index_pos: usize,
        logits: &mut Vec<f32>,
    ) -> Result<bool> {
        let _profile_guard = decode_profile::enter_decode(index_pos > 0);
        let _fastpath_guard = decode_fastpath::enter(index_pos > 0);
        let token_id = token_id as usize;
        if !self.cpu_decode_token_eligible(token_id, index_pos)? {
            if self.cpu_decode.started && index_pos > 0 {
                candle::bail!(
                    "CPU decode executor has already updated its KV cache; refusing to fall back to the stale tensor KV cache"
                )
            }
            return Ok(false);
        }
        decode_profile::record("cpu_decode_total", || {
            self.forward_decode_cpu_impl_into(token_id, index_pos, logits)?;
            Ok(true)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        add_assign_f32, attention_with_repeat_kv, copy_embedding_row_f32,
        decode_attention_f32_q_cpu_f16_kv_cache, decode_attention_f32_q_f16_kv_cpu,
        decode_attention_without_repeat_kv, decode_fastpath, precomput_freqs_cis,
        rope_i_decode_f32_cpu, silu_mul_f32, softmax_inplace_sub_max_f32, write_kv_cache,
        CpuDecodeLayerKvCache, CpuDecodeScratch, LayerWeights, Mlp, MlpOrMoe, ModelWeights,
        QMatMul, KV_CACHE_MIN_CAPACITY,
    };
    use crate::quantized_nn::RmsNorm;
    use crate::utils::build_causal_mask;
    use candle::quantized::{GgmlDType, QTensor};
    use candle::{DType, Device, Module, Result, Tensor};
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use std::collections::HashMap;

    static LLAMA_FASTPATH_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct LlamaFastpathEnvGuard {
        old: Option<std::ffi::OsString>,
    }

    impl LlamaFastpathEnvGuard {
        fn set_enabled() -> Self {
            let old = std::env::var_os("CANDLE_ENABLE_LLAMA_DECODE_FASTPATH");
            std::env::set_var("CANDLE_ENABLE_LLAMA_DECODE_FASTPATH", "1");
            Self { old }
        }
    }

    impl Drop for LlamaFastpathEnvGuard {
        fn drop(&mut self) {
            if let Some(old) = self.old.as_ref() {
                std::env::set_var("CANDLE_ENABLE_LLAMA_DECODE_FASTPATH", old);
            } else {
                std::env::remove_var("CANDLE_ENABLE_LLAMA_DECODE_FASTPATH");
            }
        }
    }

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
        let lhs = lhs.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let rhs = rhs.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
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

    fn random_qmatmul(
        rng: &mut StdRng,
        out_dim: usize,
        in_dim: usize,
        device: &Device,
    ) -> Result<QMatMul> {
        let values = (0..out_dim * in_dim)
            .map(|_| rng.random::<f32>() - 0.5)
            .collect::<Vec<_>>();
        let tensor = Tensor::from_vec(values, (out_dim, in_dim), device)?;
        let qtensor = QTensor::quantize(&tensor, GgmlDType::Q4_0)?;
        QMatMul::from_qtensor_named(qtensor, "test")
    }

    fn random_rms_norm(rng: &mut StdRng, size: usize, device: &Device) -> Result<RmsNorm> {
        let values = (0..size)
            .map(|_| 0.75 + rng.random::<f32>() * 0.5)
            .collect::<Vec<_>>();
        let tensor = Tensor::from_vec(values, size, device)?;
        let qtensor = QTensor::quantize(&tensor, GgmlDType::F32)?;
        RmsNorm::from_qtensor(qtensor, 1e-5)
    }

    fn build_synthetic_model(device: &Device) -> Result<ModelWeights> {
        let hidden_dim = 32;
        let n_head = 4;
        let n_kv_head = 2;
        let head_dim = 8;
        let intermediate_dim = 64;
        let vocab_size = 64;
        let layer_count = 2;
        let mut rng = StdRng::seed_from_u64(2718281828459045);
        let (cos, sin) = precomput_freqs_cis(head_dim, 10000., device)?;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, device)?;
        let embedding_values = (0..vocab_size * hidden_dim)
            .map(|_| rng.random::<f32>() - 0.5)
            .collect::<Vec<_>>();
        let tok_embeddings = TokEmbeddings::Eager(candle_nn::Embedding::new(
            Tensor::from_vec(embedding_values, (vocab_size, hidden_dim), device)?,
            hidden_dim,
        ));

        let mut layers = Vec::with_capacity(layer_count);
        for _ in 0..layer_count {
            let mlp = Mlp {
                feed_forward_w1: random_qmatmul(&mut rng, intermediate_dim, hidden_dim, device)?,
                feed_forward_w2: random_qmatmul(&mut rng, hidden_dim, intermediate_dim, device)?,
                feed_forward_w3: random_qmatmul(&mut rng, intermediate_dim, hidden_dim, device)?,
            };
            layers.push(LayerWeights {
                attention_wq: random_qmatmul(&mut rng, hidden_dim, hidden_dim, device)?,
                attention_wk: random_qmatmul(&mut rng, n_kv_head * head_dim, hidden_dim, device)?,
                attention_wv: random_qmatmul(&mut rng, n_kv_head * head_dim, hidden_dim, device)?,
                attention_wo: random_qmatmul(&mut rng, hidden_dim, hidden_dim, device)?,
                attention_norm: random_rms_norm(&mut rng, hidden_dim, device)?,
                mlp_or_moe: MlpOrMoe::Mlp(mlp),
                ffn_norm: random_rms_norm(&mut rng, hidden_dim, device)?,
                n_head,
                n_kv_head,
                head_dim,
                cos: cos.clone(),
                sin: sin.clone(),
                neg_inf: neg_inf.clone(),
                kv_cache: None,
                span_attn: tracing::span!(tracing::Level::TRACE, "test-attn"),
                span_rot: tracing::span!(tracing::Level::TRACE, "test-rot"),
                span_mlp: tracing::span!(tracing::Level::TRACE, "test-mlp"),
            });
        }

        Ok(ModelWeights {
            tok_embeddings,
            layers,
            norm: random_rms_norm(&mut rng, hidden_dim, device)?,
            output: random_qmatmul(&mut rng, vocab_size, hidden_dim, device)?,
            masks: HashMap::new(),
            cpu_decode: CpuDecodeScratch::default(),
            span: tracing::span!(tracing::Level::TRACE, "test-model"),
            span_output: tracing::span!(tracing::Level::TRACE, "test-output"),
        })
    }

    #[test]
    fn cpu_decode_embedding_row_matches_embedding_forward() -> Result<()> {
        let device = Device::Cpu;
        let vocab_size = 5;
        let hidden_dim = 4;
        let weights = Tensor::from_vec(
            (0..vocab_size * hidden_dim)
                .map(|idx| idx as f32 * 0.25 - 1.0)
                .collect::<Vec<_>>(),
            (vocab_size, hidden_dim),
            &device,
        )?;
        let embedding = candle_nn::Embedding::new(weights, hidden_dim);
        let tokens = Tensor::new(&[3u32], &device)?.unsqueeze(0)?;
        let expected = embedding.forward(&tokens)?;
        let mut actual = vec![0f32; hidden_dim];
        copy_embedding_row_f32(&embedding, 3, &mut actual)?;
        let actual = Tensor::from_vec(actual, (1, 1, hidden_dim), &device)?;
        assert_close(&actual, &expected, 0.0)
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
    fn decode_mlp_fastpath_matches_tensor_path() -> Result<()> {
        let _lock = LLAMA_FASTPATH_ENV_LOCK.lock().unwrap();
        let _env = LlamaFastpathEnvGuard::set_enabled();
        let device = Device::Cpu;
        let hidden_dim = 32;
        let intermediate_dim = 64;
        let mut rng = StdRng::seed_from_u64(1618033988749895);
        let mlp = Mlp {
            feed_forward_w1: random_qmatmul(&mut rng, intermediate_dim, hidden_dim, &device)?,
            feed_forward_w2: random_qmatmul(&mut rng, hidden_dim, intermediate_dim, &device)?,
            feed_forward_w3: random_qmatmul(&mut rng, intermediate_dim, hidden_dim, &device)?,
        };
        let input = (0..hidden_dim)
            .map(|_| rng.random::<f32>() - 0.5)
            .collect::<Vec<_>>();
        let input = Tensor::from_vec(input, (1, 1, hidden_dim), &device)?;

        let _guard = decode_fastpath::enter(false);
        let expected = mlp.forward(&input)?;
        drop(_guard);

        let _guard = decode_fastpath::enter(true);
        let actual = mlp.forward(&input)?;
        assert_close(&actual, &expected, 1e-4)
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
            &decode_k.to_dtype(cached_k.dtype())?,
            0.,
        )?;
        assert_close(
            &cached_v.narrow(2, KV_CACHE_MIN_CAPACITY, 1)?,
            &decode_v.to_dtype(cached_v.dtype())?,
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
        let cached_k = cached_k.to_dtype(DType::F32)?;
        let cached_v = cached_v.to_dtype(DType::F32)?;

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

    #[test]
    fn cpu_decode_attention_over_layer_f16_cache_matches_tensor_attention() -> Result<()> {
        let device = Device::Cpu;
        let q = sequential_tensor(-0.25, (1, 4, 1, 4), &device)?;
        let k = sequential_tensor(0.05, (1, 2, 5, 4), &device)?;
        let v = sequential_tensor(0.2, (1, 2, 5, 4), &device)?;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, &device)?;

        let mut tensor_cache = None;
        write_kv_cache(&mut tensor_cache, &k, &v, 0)?;
        let tensor_cache = tensor_cache.expect("cache initialized");
        let (cached_k, cached_v) = tensor_cache.current()?;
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

        let mut layer_cache = CpuDecodeLayerKvCache::default();
        layer_cache.init_from_tensor_cache(&tensor_cache, 5, 2, 4)?;
        let q_flat = q.flatten_all()?.to_vec1::<f32>()?;
        let mut scores = Vec::new();
        let mut actual = vec![0f32; 4 * 4];
        decode_attention_f32_q_cpu_f16_kv_cache(
            &q_flat,
            &layer_cache,
            4,
            2,
            4,
            &mut scores,
            &mut actual,
        )?;
        let actual = Tensor::from_vec(actual, (1, 4, 1, 4), &device)?;
        assert_close(&actual, &expected, 1e-5)
    }

    #[test]
    fn cpu_decode_executor_matches_tensor_path_on_synthetic_model() -> Result<()> {
        let device = Device::Cpu;
        let mut tensor_model = build_synthetic_model(&device)?;
        let mut decode_model = tensor_model.clone();

        let prompt = Tensor::new(&[1u32, 2, 3], &device)?.unsqueeze(0)?;
        let _ = tensor_model.forward_tensor(&prompt, 0, 3)?;
        let _ = decode_model.forward(&prompt, 0)?;

        for (step, token) in [4u32, 5, 6].into_iter().enumerate() {
            let index_pos = 3 + step;
            let input = Tensor::new(&[token], &device)?.unsqueeze(0)?;
            let expected = tensor_model.forward_tensor(&input, index_pos, 1)?;
            let actual = decode_model.forward(&input, index_pos)?;
            assert_close(&actual, &expected, 2e-3)?;
        }
        Ok(())
    }

    #[test]
    fn cpu_decode_executor_into_matches_tensor_path_on_synthetic_model() -> Result<()> {
        let device = Device::Cpu;
        let mut tensor_model = build_synthetic_model(&device)?;
        let mut decode_model = tensor_model.clone();

        let prompt = Tensor::new(&[1u32, 2, 3], &device)?.unsqueeze(0)?;
        let _ = tensor_model.forward_tensor(&prompt, 0, 3)?;
        let _ = decode_model.forward(&prompt, 0)?;

        let mut logits = Vec::new();
        for (step, token) in [4u32, 5, 6].into_iter().enumerate() {
            let index_pos = 3 + step;
            let input = Tensor::new(&[token], &device)?.unsqueeze(0)?;
            let expected = tensor_model.forward_tensor(&input, index_pos, 1)?;
            let used_no_copy =
                decode_model.forward_decode_token_into(token, index_pos, &mut logits)?;
            assert!(used_no_copy);
            let actual = Tensor::from_vec(logits.clone(), expected.dims2()?, &device)?;
            assert_close(&actual, &expected, 2e-3)?;
        }
        Ok(())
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

    fn silu_mul_reference(gate: &[f32], up: &[f32]) -> Vec<f32> {
        gate.iter()
            .zip(up.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect()
    }

    #[test]
    fn silu_mul_f32_matches_scalar_reference() {
        // Use lengths that exercise both the 8-lane main loop and the scalar tail.
        let lengths = [8usize, 16, 31, 1024, 8192, 8195];
        for len in lengths {
            let mut rng = StdRng::seed_from_u64(1729 + len as u64);
            let gate: Vec<f32> = (0..len).map(|_| rng.random::<f32>() * 20.0 - 10.0).collect();
            let up: Vec<f32> = (0..len).map(|_| rng.random::<f32>() * 4.0 - 2.0).collect();
            let expected = silu_mul_reference(&gate, &up);
            let mut actual = vec![0f32; len];
            silu_mul_f32(&gate, &up, &mut actual);
            let max_abs_diff = actual
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let max_rel_diff = actual
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| {
                    let denom = b.abs().max(1e-6);
                    (a - b).abs() / denom
                })
                .fold(0f32, f32::max);
            assert!(
                max_abs_diff < 1e-4 || max_rel_diff < 1e-4,
                "silu_mul len={len}: max_abs={max_abs_diff} max_rel={max_rel_diff}"
            );
        }
    }

    #[test]
    fn silu_mul_f32_handles_extreme_inputs() {
        let gate = vec![-100.0f32, -20.0, -0.5, 0.0, 0.5, 20.0, 100.0, 7.5];
        let up = vec![1.0f32; gate.len()];
        let mut actual = vec![0f32; gate.len()];
        silu_mul_f32(&gate, &up, &mut actual);
        // Far negative: ≈ 0. Far positive: ≈ gate. Zero: 0.
        assert!(actual[0].abs() < 1e-6, "silu(-100) ≈ 0, got {}", actual[0]);
        assert!((actual[1]).abs() < 1e-6, "silu(-20) ≈ 0, got {}", actual[1]);
        assert!(actual[3].abs() < 1e-6, "silu(0) = 0, got {}", actual[3]);
        assert!(
            (actual[6] - 100.0).abs() < 1e-3,
            "silu(100) ≈ 100, got {}",
            actual[6]
        );
    }

    #[test]
    fn add_assign_f32_matches_scalar_reference() {
        for len in [8usize, 17, 31, 3072, 3079] {
            let mut rng = StdRng::seed_from_u64(99 + len as u64);
            let src: Vec<f32> = (0..len).map(|_| rng.random::<f32>() - 0.5).collect();
            let initial: Vec<f32> = (0..len).map(|_| rng.random::<f32>() - 0.5).collect();
            let expected: Vec<f32> = initial.iter().zip(&src).map(|(a, b)| a + b).collect();
            let mut actual = initial.clone();
            add_assign_f32(&mut actual, &src);
            for (a, b) in actual.iter().zip(expected.iter()) {
                assert!((a - b).abs() < 1e-6, "add_assign len={len}: {a} vs {b}");
            }
        }
    }

    fn softmax_reference(scores: &[f32], max_score: f32) -> (Vec<f32>, f32) {
        let exps: Vec<f32> = scores.iter().map(|s| (s - max_score).exp()).collect();
        let denom: f32 = exps.iter().sum();
        (exps, denom)
    }

    #[test]
    fn softmax_inplace_sub_max_f32_matches_scalar_reference() {
        for len in [8usize, 17, 33, 200, 1024] {
            let mut rng = StdRng::seed_from_u64(31 + len as u64);
            let scores: Vec<f32> = (0..len).map(|_| rng.random::<f32>() * 20.0 - 10.0).collect();
            let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let (expected, expected_denom) = softmax_reference(&scores, max_score);
            let mut actual = scores.clone();
            let actual_denom = softmax_inplace_sub_max_f32(&mut actual, max_score);
            for (a, b) in actual.iter().zip(expected.iter()) {
                let rel = (a - b).abs() / b.abs().max(1e-6);
                assert!(
                    rel < 1e-4,
                    "softmax len={len}: a={a} b={b} rel={rel}"
                );
            }
            let denom_rel = (actual_denom - expected_denom).abs() / expected_denom.abs().max(1e-6);
            assert!(
                denom_rel < 1e-4,
                "softmax denom len={len}: actual={actual_denom} expected={expected_denom}"
            );
        }
    }
}
