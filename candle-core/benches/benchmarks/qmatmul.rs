use crate::benchmarks::{BenchDevice, BenchDeviceHandler};
use candle_core::{
    quantized::{self, k_quants, GgmlDType, GgmlType, QMatMul, QStorage},
    Device, Module, Tensor,
};
use criterion::{criterion_group, Criterion, Throughput};
use std::hint::black_box;
use std::time::Instant;

fn run(matmul: &QMatMul, x: &Tensor) {
    matmul.forward(x).unwrap();
}

fn run_bench(c: &mut Criterion, device: &Device, dtype: GgmlDType) {
    let b = 1;
    let m = 1;
    let n = 1024;
    let k = 1024;

    let lhs = (0..(m * k))
        .map(|v| v as f32 / (m * k) as f32)
        .collect::<Vec<_>>();
    let rhs = (0..(k * n))
        .map(|v| v as f32 / (n * k) as f32)
        .collect::<Vec<_>>();

    let lhs = Tensor::from_slice(&lhs, (m, k), device).unwrap();
    let rhs = Tensor::from_slice(&rhs, (k, n), device).unwrap();

    let qtensor = quantized::QTensor::quantize(&rhs.t().unwrap(), dtype).unwrap();
    let matmul = quantized::QMatMul::from_qtensor(qtensor).unwrap();

    let flops = b * m * n * k;

    let mut group = c.benchmark_group(device.bench_name(format!("qmatmul_{dtype:?}")));
    group.sample_size(200);
    group.throughput(Throughput::Bytes(flops as u64));
    group.bench_function("iter", move |b| {
        b.iter_custom(|iters| {
            let start = Instant::now();
            for _i in 0..iters {
                run(black_box(&matmul), black_box(&lhs));
            }
            device.sync().unwrap();
            start.elapsed()
        })
    });
    group.finish();
}

fn run_llama_q4k_bench(c: &mut Criterion, device: &Device, n: usize, k: usize) {
    run_llama_k_bench::<k_quants::BlockQ4K>(c, device, GgmlDType::Q4K, n, k)
}

fn run_llama_q6k_bench(c: &mut Criterion, device: &Device, n: usize, k: usize) {
    run_llama_k_bench::<k_quants::BlockQ6K>(c, device, GgmlDType::Q6K, n, k)
}

fn run_llama_k_bench<T: GgmlType + Clone + Send + Sync + 'static>(
    c: &mut Criterion,
    device: &Device,
    dtype: GgmlDType,
    n: usize,
    k: usize,
) {
    let m = 1;
    let lhs = (0..(m * k))
        .map(|v| v as f32 / (m * k) as f32)
        .collect::<Vec<_>>();
    let lhs = Tensor::from_slice(&lhs, (m, k), device).unwrap();

    let mut block = T::zeros();
    T::from_float(
        &(0..k_quants::QK_K)
            .map(|v| v as f32 / k_quants::QK_K as f32 - 0.5)
            .collect::<Vec<_>>(),
        std::slice::from_mut(&mut block),
    );
    let rhs = vec![block; n * k / k_quants::QK_K];
    let qtensor = quantized::QTensor::new(QStorage::Cpu(Box::new(rhs)), (n, k)).unwrap();
    let matmul = quantized::QMatMul::from_qtensor(qtensor).unwrap();

    let flops = m * n * k;
    let mut group =
        c.benchmark_group(device.bench_name(format!("qmatmul_{dtype:?}_llama_{n}x{k}")));
    group.sample_size(20);
    group.throughput(Throughput::Bytes(flops as u64));
    group.bench_function("decode_m1", move |b| {
        b.iter_custom(|iters| {
            let start = Instant::now();
            for _i in 0..iters {
                run(black_box(&matmul), black_box(&lhs));
            }
            device.sync().unwrap();
            start.elapsed()
        })
    });
    group.finish();
}

fn criterion_benchmark(c: &mut Criterion) {
    let handler = BenchDeviceHandler::new().unwrap();
    for device in handler.devices {
        for dtype in [
            GgmlDType::F32,
            GgmlDType::F16,
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_0,
            GgmlDType::Q5_1,
            GgmlDType::Q8_0,
            GgmlDType::Q2K,
            GgmlDType::Q3K,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
        ] {
            run_bench(c, &device, dtype);
        }
        if device.is_cpu() {
            for (n, k) in [(3072, 3072), (8192, 3072), (3072, 8192), (128256, 3072)] {
                run_llama_q4k_bench(c, &device, n, k);
            }
            for (n, k) in [(1024, 3072), (3072, 8192), (128256, 3072)] {
                run_llama_q6k_bench(c, &device, n, k);
            }
        }
    }
}

criterion_group!(benches, criterion_benchmark);
