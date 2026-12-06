//! An analytical roofline model: a kernel takes as long as its slowest
//! resource, arithmetic or memory, at the device's peak rates, slowed by
//! the SMs its grid leaves idle and the warps too few to hide latency.

use crate::dataset::MeasuredRecord;
use crate::features::KernelFeatures;
use crate::model::{CostModel, PredictedLatency};
use ptxc_core::Microseconds;
use ptxc_loop::LoweredKernel;
use ptxc_target::Limits;

/// The resident warps an SM needs to hide its latencies, a rough figure
/// for recent NVIDIA SMs: fewer leave its pipes idle in proportion.
const HIDING_WARPS: f64 = 16.0;

/// The threads of a warp.
const WARP_THREADS: f64 = 32.0;

/// What a device does at most, from its datasheet or measured.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct DeviceRates {
    /// Its SMs.
    pub sms: u32,
    /// Arithmetic on CUDA cores, operations a microsecond.
    pub cuda_flops_per_us: f64,
    /// Arithmetic on tensor cores, operations a microsecond.
    pub tensor_flops_per_us: f64,
    /// Global memory's bandwidth, bytes a microsecond.
    pub global_bytes_per_us: f64,
    /// All SMs' shared memory together, bytes a microsecond.
    pub shared_bytes_per_us: f64,
    /// What launching any kernel costs.
    pub launch: Microseconds,
}

/// The roofline model for a device with `rates` and `limits`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Roofline {
    rates: DeviceRates,
    limits: Limits,
}

impl Roofline {
    /// The model of a device with `rates` and `limits`.
    pub const fn new(rates: DeviceRates, limits: Limits) -> Self {
        Self { rates, limits }
    }

    /// `features`' predicted time: the slowest resource's, over the share
    /// of the device its grid and its warps keep busy, plus the launch.
    fn time(&self, features: &KernelFeatures) -> Microseconds {
        if features.blocks_per_sm == 0.0 {
            return Microseconds::new(f64::INFINITY);
        }
        let rates = self.rates;
        let slowest = [
            features.flops / rates.cuda_flops_per_us,
            features.tensor_flops / rates.tensor_flops_per_us,
            features.global_bytes / rates.global_bytes_per_us,
            features.shared_bytes / rates.shared_bytes_per_us,
        ]
        .into_iter()
        .fold(0.0, f64::max);
        let busy = busy_share(features, f64::from(rates.sms));
        Microseconds::new(rates.launch.get() + slowest / busy)
    }
}

/// The share of the device's peak a kernel with `features` reaches on
/// `sms` SMs: the SMs its grid keeps busy, or over several waves of
/// resident blocks the slots its last leaves empty, times how fully its
/// resident warps hide latency.
fn busy_share(features: &KernelFeatures, sms: f64) -> f64 {
    let resident = features.blocks_per_sm * sms;
    let waves = (features.blocks / resident).ceil();
    let filled = if waves <= 1.0 {
        (features.blocks / sms).min(1.0)
    } else {
        features.blocks / (waves * resident)
    };
    let resident_blocks = features.blocks_per_sm.min(features.blocks / sms).max(1.0);
    let warps = resident_blocks * (features.threads_per_block / WARP_THREADS).ceil();
    let hidden = (warps / HIDING_WARPS).min(1.0);
    (filled * hidden).max(f64::MIN_POSITIVE)
}

impl CostModel for Roofline {
    fn predict(&self, kernels: &[LoweredKernel]) -> Vec<PredictedLatency> {
        kernels
            .iter()
            .map(|kernel| {
                PredictedLatency::new(self.time(&KernelFeatures::of(kernel, &self.limits)))
            })
            .collect()
    }

    /// The roofline learns nothing: its rates are the device's.
    fn update(&mut self, _records: &[MeasuredRecord]) {}
}

#[cfg(test)]
mod tests {
    use super::{DeviceRates, KernelFeatures, Roofline, busy_share};
    use ptxc_core::Microseconds;
    use ptxc_target::{SmVersion, preset};

    /// A device whose rates make the arithmetic easy to check by hand.
    const RATES: DeviceRates = DeviceRates {
        sms: 4,
        cuda_flops_per_us: 1_000.0,
        tensor_flops_per_us: 100_000.0,
        global_bytes_per_us: 1_000.0,
        shared_bytes_per_us: 1_000_000.0,
        launch: Microseconds::new(2.0),
    };

    /// A launch that keeps all 4 SMs busy: 2 blocks of 16 warps on each.
    const BUSY: KernelFeatures = KernelFeatures {
        flops: 0.0,
        tensor_flops: 0.0,
        global_bytes: 0.0,
        shared_bytes: 0.0,
        local_bytes: 0.0,
        vectorized: 0.0,
        threads_per_block: 512.0,
        blocks: 8.0,
        smem_bytes: 0.0,
        registers_per_thread: 24.0,
        blocks_per_sm: 2.0,
    };

    fn time(features: &KernelFeatures) -> f64 {
        let roofline = Roofline::new(RATES, *preset(SmVersion::SM_89).unwrap().limits());
        roofline.time(features).get()
    }

    #[test]
    fn each_resource_bounds_the_time_when_it_is_the_slowest() {
        let bound = [
            KernelFeatures { flops: 10_000.0, ..BUSY },
            KernelFeatures { tensor_flops: 1_000_000.0, ..BUSY },
            KernelFeatures { global_bytes: 10_000.0, ..BUSY },
            KernelFeatures { shared_bytes: 10_000_000.0, ..BUSY },
        ];

        for features in bound {
            assert_eq!(time(&features), 2.0 + 10.0, "{features:?}");
        }
    }

    #[test]
    fn a_grid_smaller_than_the_device_leaves_its_other_sms_idle() {
        let few = KernelFeatures { blocks: 2.0, ..BUSY };

        assert_eq!(busy_share(&few, 4.0), 0.5);
    }

    #[test]
    fn a_last_wave_of_few_blocks_leaves_its_slots_idle() {
        // One block an SM at once: 10 blocks take 3 waves of 4 slots.
        let waves = KernelFeatures { blocks: 10.0, blocks_per_sm: 1.0, ..BUSY };

        assert_eq!(busy_share(&waves, 4.0), 10.0 / 12.0);
    }

    #[test]
    fn too_few_resident_warps_hide_latency_in_proportion() {
        // 10 blocks of 4 warps fit in one wave, 2.5 an SM: 10 of 16 warps.
        let thin =
            KernelFeatures { blocks: 10.0, blocks_per_sm: 3.0, threads_per_block: 128.0, ..BUSY };

        assert_eq!(busy_share(&thin, 4.0), 10.0 / 16.0);
    }
}
