//! `SmThroughput`: what one SM of an architecture does each clock at most,
//! which with a device's SM count and clock gives its peak rates.

/// One SM's peak work and traffic each clock.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SmThroughput {
    /// Arithmetic on CUDA cores: two operations a fused multiply-add lane.
    pub fp32_flops_per_clock: u32,
    /// Arithmetic on tensor cores, f16 multiplicands summed in f32: two
    /// operations a multiply-add.
    pub tensor_flops_per_clock: u32,
    /// Shared memory's bandwidth: a bank's word for each of its banks.
    pub shared_bytes_per_clock: u32,
}
