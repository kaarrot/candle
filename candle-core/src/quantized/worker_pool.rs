//! Persistent worker pool for fine-grained matvec parallelism.
//!
//! Rayon's `par_chunks_mut().for_each(...)` opens a fresh work-stealing scope
//! on every call. For decode matvecs (~0.2–1.5 ms each, ~200 per token), the
//! fork-join cost and worker wake latency together leave the 4-core 5700U at
//! only ~1.5× the single-thread throughput. This pool keeps a fixed set of
//! workers spinning on a per-worker epoch atomic, so the submitter just writes
//! a job pointer, bumps the epoch, and joins on a per-worker done counter.
//!
//! Enabled by default; opt out with `CANDLE_DISABLE_MATVEC_POOL=1` to fall
//! back to Rayon. Thread count comes from `CANDLE_MATVEC_THREADS` (or falls
//! back to `RAYON_NUM_THREADS`, then 4).

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

const CACHE_LINE: usize = 64;
const SPIN_BUDGET: u32 = 1 << 14;

type JobFn = unsafe fn(ctx: *const (), worker_id: usize, total_workers: usize);

/// Send/Sync wrapper around a raw mutable pointer for closures that hand
/// disjoint slices to workers. Caller is responsible for ensuring the ranges
/// each worker derives from this pointer don't overlap.
///
/// Access the raw pointer through [`SyncMutPtr::get`]; that method's `&self`
/// receiver forces Rust 2021 disjoint-capture analysis to capture the whole
/// wrapper (which is `Sync`) rather than the inner `*mut T` (which isn't).
#[derive(Clone, Copy)]
pub(super) struct SyncMutPtr<T>(*mut T);
unsafe impl<T: Send> Send for SyncMutPtr<T> {}
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

impl<T> SyncMutPtr<T> {
    #[inline]
    pub(super) fn new(ptr: *mut T) -> Self {
        Self(ptr)
    }

    #[inline]
    pub(super) fn get(&self) -> *mut T {
        self.0
    }
}

/// Half-open range `[start, end)` of `total_items` for `worker_id` of
/// `total_workers`. Items are split as evenly as possible (off-by-one at the
/// tail).
#[inline]
pub(super) fn range_for(worker_id: usize, total_workers: usize, total_items: usize) -> (usize, usize) {
    let start = worker_id * total_items / total_workers;
    let end = (worker_id + 1) * total_items / total_workers;
    (start, end)
}

#[repr(C, align(64))]
struct Worker {
    func: AtomicPtr<()>,
    ctx: AtomicPtr<()>,
    epoch: AtomicUsize,
    done_epoch: AtomicUsize,
    _pad: [u8; CACHE_LINE - 4 * std::mem::size_of::<usize>()],
}

pub(super) struct MatVecPool {
    workers: Vec<Arc<Worker>>,
    shutdown: Arc<AtomicBool>,
}

impl MatVecPool {
    fn new(num_workers: usize) -> Self {
        let shutdown = Arc::new(AtomicBool::new(false));
        let mut workers = Vec::with_capacity(num_workers);
        for worker_id in 0..num_workers {
            let worker = Arc::new(Worker {
                func: AtomicPtr::new(std::ptr::null_mut()),
                ctx: AtomicPtr::new(std::ptr::null_mut()),
                epoch: AtomicUsize::new(0),
                done_epoch: AtomicUsize::new(0),
                _pad: [0; CACHE_LINE - 4 * std::mem::size_of::<usize>()],
            });
            workers.push(worker.clone());

            let shutdown = shutdown.clone();
            let total_workers = num_workers + 1;
            thread::Builder::new()
                .name(format!("candle-matvec-{worker_id}"))
                .spawn(move || worker_loop(worker, shutdown, worker_id + 1, total_workers))
                .expect("spawn matvec worker thread");
        }
        Self { workers, shutdown }
    }

    pub(super) fn global() -> Option<&'static MatVecPool> {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ENABLED
            .get_or_init(|| std::env::var_os("CANDLE_DISABLE_MATVEC_POOL").is_none());
        if !enabled {
            return None;
        }
        static POOL: std::sync::OnceLock<MatVecPool> = std::sync::OnceLock::new();
        Some(POOL.get_or_init(|| {
            let total = std::env::var("CANDLE_MATVEC_THREADS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .or_else(|| {
                    std::env::var("RAYON_NUM_THREADS")
                        .ok()
                        .and_then(|s| s.parse::<usize>().ok())
                })
                .unwrap_or(4)
                .max(1);
            // The submitting thread also runs work, so we spawn `total - 1` workers.
            MatVecPool::new(total - 1)
        }))
    }

    /// Run `work(worker_id, total_workers)` once per worker (and once on the
    /// submitting thread). Workers receive ids in `1..total_workers`; the
    /// submitter is id 0. Blocks until every invocation returns.
    pub(super) fn parallel<F: Fn(usize, usize) + Sync>(&self, work: F) {
        let total = self.workers.len() + 1;
        if total == 1 {
            work(0, 1);
            return;
        }
        let func: JobFn = invoke_fn::<F>;
        let ctx_ptr = (&work as *const F) as *mut ();

        // Publish the job to every worker. The epoch bump is Release; the
        // worker's Acquire load of the same epoch synchronises the ctx/func
        // writes.
        for worker in &self.workers {
            worker.ctx.store(ctx_ptr, Ordering::Relaxed);
            worker.func.store(func as *mut (), Ordering::Relaxed);
            let next = worker.epoch.load(Ordering::Relaxed).wrapping_add(1);
            worker.epoch.store(next, Ordering::Release);
        }

        // Submitter runs worker 0's share in parallel with the workers.
        unsafe { func(ctx_ptr, 0, total) };

        // Wait for every worker to finish their job (done_epoch == epoch).
        for worker in &self.workers {
            let target = worker.epoch.load(Ordering::Relaxed);
            while worker.done_epoch.load(Ordering::Acquire) != target {
                std::hint::spin_loop();
            }
        }
    }
}

impl Drop for MatVecPool {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        // Bump every epoch to wake spinning workers, which will see shutdown.
        for worker in &self.workers {
            let next = worker.epoch.load(Ordering::Relaxed).wrapping_add(1);
            worker.epoch.store(next, Ordering::Release);
        }
    }
}

unsafe fn invoke_fn<F: Fn(usize, usize) + Sync>(
    ctx: *const (),
    worker_id: usize,
    total_workers: usize,
) {
    let f: &F = &*(ctx as *const F);
    f(worker_id, total_workers);
}

fn worker_loop(
    worker: Arc<Worker>,
    shutdown: Arc<AtomicBool>,
    worker_id: usize,
    total_workers: usize,
) {
    let mut last_epoch: usize = 0;
    let mut spins: u32 = 0;
    loop {
        let current = worker.epoch.load(Ordering::Acquire);
        if current == last_epoch {
            if shutdown.load(Ordering::Acquire) {
                return;
            }
            if spins < SPIN_BUDGET {
                std::hint::spin_loop();
                spins += 1;
            } else {
                // Yield to the OS after a long idle stretch so we don't burn a
                // full core during sampling/tokenization gaps between tokens.
                std::thread::yield_now();
            }
            continue;
        }
        spins = 0;
        if shutdown.load(Ordering::Acquire) {
            return;
        }
        let func_ptr = worker.func.load(Ordering::Relaxed);
        let ctx = worker.ctx.load(Ordering::Relaxed) as *const ();
        let func: JobFn = unsafe { std::mem::transmute::<*mut (), JobFn>(func_ptr) };
        unsafe { func(ctx, worker_id, total_workers) };
        worker.done_epoch.store(current, Ordering::Release);
        last_epoch = current;
    }
}
