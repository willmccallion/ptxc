//! A device's peak rates for the roofline model: its SMs' throughput each
//! clock, from its target, times its SM count and clocks, from its
//! attributes.

use ptxc_core::Microseconds;
use ptxc_cost_model::DeviceRates;
use ptxc_cuda::DeviceSpecs;
use ptxc_target::SmThroughput;

/// What launching a kernel costs, roughly, as the driver's launch latency
/// is a few microseconds; every kernel pays it, so it orders none.
const LAUNCH: Microseconds = Microseconds::new(3.0);

/// The peak rates of a device of `specs` whose SMs do `throughput` each
/// clock.
pub fn device_rates(specs: DeviceSpecs, throughput: SmThroughput) -> DeviceRates {
    let sms = f64::from(specs.sms);
    // kHz is cycles a millisecond: a thousandth of it, cycles a microsecond.
    let sm_clocks_per_us = f64::from(specs.sm_clock_khz) / 1000.0;
    let per_device = |per_clock: u32| sms * f64::from(per_clock) * sm_clocks_per_us;
    // Two transfers a memory clock, each the bus's width in bytes.
    let memory_transfers_per_us = 2.0 * f64::from(specs.memory_clock_khz) / 1000.0;
    DeviceRates {
        sms: specs.sms,
        cuda_flops_per_us: per_device(throughput.fp32_flops_per_clock),
        tensor_flops_per_us: per_device(throughput.tensor_flops_per_clock),
        global_bytes_per_us: memory_transfers_per_us * f64::from(specs.memory_bus_bits) / 8.0,
        shared_bytes_per_us: per_device(throughput.shared_bytes_per_clock),
        launch: LAUNCH,
    }
}

#[cfg(test)]
mod tests {
    use super::device_rates;
    use ptxc_cuda::DeviceSpecs;
    use ptxc_target::{SmVersion, preset};

    #[test]
    fn an_rtx_4060_ti_peaks_at_22_tflops_and_288_gb_a_second() {
        // Its datasheet: 34 SMs, 2535 MHz boost, 18 Gbps on a 128-bit bus.
        let specs = DeviceSpecs {
            sms: 34,
            sm_clock_khz: 2_535_000,
            memory_clock_khz: 9_000_000,
            memory_bus_bits: 128,
        };

        let rates = device_rates(specs, preset(SmVersion::SM_89).unwrap().throughput());

        assert_eq!(rates.cuda_flops_per_us, 34.0 * 256.0 * 2535.0);
        assert_eq!(rates.tensor_flops_per_us, 34.0 * 512.0 * 2535.0);
        assert_eq!(rates.global_bytes_per_us, 288_000.0);
        assert_eq!(rates.shared_bytes_per_us, 34.0 * 128.0 * 2535.0);
        assert_eq!(rates.sms, 34);
    }
}
