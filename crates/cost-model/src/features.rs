//! Ansor-style features extracted from a lowered kernel: the work it does
//! and the bytes it moves, per memory scope, over every thread it
//! launches, and the occupancy its launch allows.

use crate::to_f64;
use crate::traffic::thread_totals;
use ptxc_loop::{LoweredKernel, MemScope};
use ptxc_target::Limits;

/// The registers a thread needs besides the arrays codegen holds in them:
/// its indices, addresses and loop counters, as a rough floor.
const BASE_REGISTERS: u64 = 24;

/// The bytes of one 32-bit register.
const REGISTER_BYTES: u64 = 4;

/// What a kernel does, summed over every thread it launches.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct KernelFeatures {
    /// Arithmetic on CUDA cores: one per operation, two per fused
    /// multiply-add.
    pub flops: f64,
    /// Arithmetic on tensor cores: two per multiply-add an `mma` makes.
    pub tensor_flops: f64,
    /// Bytes loaded from and stored to global memory.
    pub global_bytes: f64,
    /// Bytes loaded from and stored to shared memory.
    pub shared_bytes: f64,
    /// Bytes loaded from and stored to local arrays.
    pub local_bytes: f64,
    /// Global and shared bytes moved by vector accesses, vectorized loops'
    /// and multi-element asynchronous copies', as a fraction of all they
    /// move.
    pub vectorized: f64,
    /// The threads in a block.
    pub threads_per_block: f64,
    /// The blocks launched.
    pub blocks: f64,
    /// The shared memory a block takes, in bytes.
    pub smem_bytes: f64,
    /// An estimate of the registers a thread takes.
    pub registers_per_thread: f64,
    /// The blocks one SM holds at once, by its threads, blocks, registers
    /// and shared memory.
    pub blocks_per_sm: f64,
}

impl KernelFeatures {
    /// The features of `kernel` on a target with `limits`.
    pub fn of(kernel: &LoweredKernel, limits: &Limits) -> Self {
        let launch = kernel.launch();
        let threads: u64 = launch.block.iter().map(|&count| u64::from(count.get())).product();
        let blocks: u64 = launch.grid.iter().map(|&count| u64::from(count.get())).product();
        let totals = thread_totals(kernel).scaled(to_f64(threads) * to_f64(blocks));
        // Never zero: every kernel stores its output to global memory.
        let moved = totals.global + totals.shared;
        let registers = registers_per_thread(kernel);
        Self {
            flops: totals.flops,
            tensor_flops: totals.tensor_flops,
            global_bytes: totals.global,
            shared_bytes: totals.shared,
            local_bytes: totals.local,
            vectorized: totals.vector / moved,
            threads_per_block: to_f64(threads),
            blocks: to_f64(blocks),
            smem_bytes: f64::from(kernel.smem().get()),
            registers_per_thread: to_f64(registers),
            blocks_per_sm: to_f64(blocks_per_sm(limits, threads, kernel.smem().get(), registers)),
        }
    }

    /// The features as a vector, in a fixed order, for a learned model.
    pub fn to_vec(&self) -> Vec<f64> {
        vec![
            self.flops,
            self.tensor_flops,
            self.global_bytes,
            self.shared_bytes,
            self.local_bytes,
            self.vectorized,
            self.threads_per_block,
            self.blocks,
            self.smem_bytes,
            self.registers_per_thread,
            self.blocks_per_sm,
        ]
    }
}

/// The blocks an SM with `limits` holds at once of `threads` threads,
/// `smem` bytes of shared memory and `registers` registers a thread each.
fn blocks_per_sm(limits: &Limits, threads: u64, smem: u32, registers: u64) -> u64 {
    let sm = limits.sm;
    let by_threads = u64::from(sm.threads.get()) / threads.max(1);
    let by_blocks = u64::from(sm.blocks.get());
    let reserved = u64::from(limits.block.smem_reserved.get());
    let by_smem = u64::from(sm.smem.get()) / (u64::from(smem) + reserved).max(1);
    let by_registers = u64::from(sm.registers.get()) / (registers * threads).max(1);
    by_threads.min(by_blocks).min(by_smem).min(by_registers)
}

/// The registers a thread of `kernel` is estimated to take: its local
/// arrays and its share of its fragments, a register each 4 bytes, over
/// `BASE_REGISTERS`.
fn registers_per_thread(kernel: &LoweredKernel) -> u64 {
    let words: u64 = kernel
        .buffers()
        .iter()
        .map(|buffer| {
            let bytes = buffer.size.get() * buffer.dtype.element_size().get();
            match buffer.scope {
                MemScope::Local => bytes.div_ceil(REGISTER_BYTES),
                MemScope::Fragment(_) => bytes.div_ceil(REGISTER_BYTES * 32),
                MemScope::Global | MemScope::Shared { .. } => 0,
            }
        })
        .sum();
    BASE_REGISTERS + words
}
