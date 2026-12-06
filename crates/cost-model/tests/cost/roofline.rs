//! The roofline's predictions: the slowest resource's time over the busy
//! share of the device, plus the launch.

use crate::{add, lowered, matmul, target};
use ptxc_core::{DType, Microseconds};
use ptxc_cost_model::{CostModel, DeviceRates, Roofline};

/// A device whose rates make the arithmetic easy to check by hand.
const RATES: DeviceRates = DeviceRates {
    sms: 4,
    cuda_flops_per_us: 1_000.0,
    tensor_flops_per_us: 100_000.0,
    global_bytes_per_us: 1_000.0,
    shared_bytes_per_us: 1_000_000.0,
    launch: Microseconds::new(2.0),
};

fn roofline() -> Roofline {
    Roofline::new(RATES, *target().limits())
}

fn predicted(kernel: &ptxc_loop::LoweredKernel) -> f64 {
    roofline().predict(std::slice::from_ref(kernel))[0].get().get()
}

#[test]
fn a_memory_bound_kernel_takes_its_bytes_over_the_bandwidth() {
    // 4 blocks of 256 threads, one per SM, 8 warps: half the 16 that hide
    // latency, so half the peak; 12 KiB at 1000 bytes a microsecond.
    let time = predicted(&lowered(&add(1024)));

    assert!((time - (2.0 + 12.288 / 0.5)).abs() < 1e-9, "{time}");
}

#[test]
fn twice_the_work_on_a_busy_device_takes_about_twice_as_long() {
    let small = predicted(&lowered(&add(1 << 16)));
    let large = predicted(&lowered(&add(1 << 17)));

    let ratio = (large - 2.0) / (small - 2.0);
    assert!((ratio - 2.0).abs() < 1e-9, "{ratio}");
}

#[test]
fn a_product_is_predicted_slower_than_a_smaller_one() {
    let kernels = [
        lowered(&matmul(DType::F32, [512, 512, 512])),
        lowered(&matmul(DType::F32, [256, 256, 256])),
    ];

    let times = roofline().predict(&kernels);

    assert!(times[0] > times[1], "{times:?}");
}
