//! The learned model: trained on some workloads' records, it ranks the
//! kernels of workloads it has not seen.

use crate::{matmul, target};
use ptxc_core::{DType, Microseconds};
use ptxc_cost_model::{
    Boosting, CostModel, DeviceRates, LearnedModel, MeasuredRecord, Roofline, WorkloadSplit,
    workload_tau,
};
use ptxc_loop::{LoweredKernel, WorkloadKey};
use ptxc_schedule::{Point, default_sketch};
use std::num::NonZeroUsize;

/// An RTX 4060 Ti's rates, roughly: the stand-in for measurements.
const RATES: DeviceRates = DeviceRates {
    sms: 34,
    cuda_flops_per_us: 2.2e7,
    tensor_flops_per_us: 8.8e7,
    global_bytes_per_us: 2.88e5,
    shared_bytes_per_us: 4.4e6,
    launch: Microseconds::new(3.0),
};

/// The products records are made for: every pair of these sizes, with a
/// depth of 256.
const SIZES: [u64; 4] = [64, 192, 512, 1024];

/// Kernels a workload is scheduled as, at points spread over its space.
const POINTS: u64 = 40;

/// Kernels of `workload` at points spread over its CUDA-core sketch's space;
/// those that do not schedule are left out.
fn kernels(rows: u64, columns: u64) -> (WorkloadKey, Vec<LoweredKernel>) {
    let workload = matmul(DType::F32, [rows, columns, 256]);
    let sketch = default_sketch(&workload, &target());
    let knobs = sketch.space().knobs().to_vec();
    let kernels = (0..POINTS)
        .filter_map(|n| {
            let values = knobs.iter().zip([1, 3, 5, 7, 11, 13]).map(|(knob, stride)| {
                let at = usize::try_from(n * stride).unwrap() % knob.values.len();
                knob.values[at]
            });
            sketch.schedule(&Point::new(values.collect()), &target()).ok()
        })
        .map(|schedule| schedule.lower())
        .collect();
    (WorkloadKey::of(&workload), kernels)
}

/// Records of every workload, each kernel's latency the roofline's
/// prediction for it.
fn records() -> Vec<MeasuredRecord> {
    let roofline = Roofline::new(RATES, *target().limits());
    let shapes = SIZES.iter().flat_map(|&rows| SIZES.iter().map(move |&columns| (rows, columns)));
    shapes
        .flat_map(|(rows, columns)| {
            let (workload, kernels) = kernels(rows, columns);
            let latencies = roofline.predict(&kernels);
            kernels.into_iter().zip(latencies).map(move |(kernel, latency)| MeasuredRecord {
                workload,
                kernel,
                latency: latency.get(),
            })
        })
        .collect()
}

#[test]
fn a_model_trained_on_some_workloads_ranks_the_others_kernels() {
    let split = WorkloadSplit::every(records(), NonZeroUsize::new(4).unwrap());
    let mut model = LearnedModel::new(*target().limits(), Boosting::DEFAULT);
    let held_out: Vec<LoweredKernel> =
        split.held_out.iter().map(|record| record.kernel.clone()).collect();

    model.update(&split.training);
    let tau = workload_tau(&model.predict(&held_out), &split.held_out).unwrap();

    assert!(tau > 0.8, "{tau}");
}

#[test]
fn an_untrained_model_predicts_every_kernel_alike() {
    let model = LearnedModel::new(*target().limits(), Boosting::DEFAULT);
    let (_, kernels) = kernels(64, 64);

    let predicted = model.predict(&kernels);

    assert!(predicted.iter().all(|latency| latency.get().get().total_cmp(&1.0).is_eq()));
}
