//! Measuring without a GPU: a cost model's predictions as the
//! measurements, in the candidates' order.

#![allow(clippy::unwrap_used, clippy::panic, reason = "test code: a panic is a test failure")]

use ptxc_autotune::{Candidate, MeasureError, Measurer, ModelOnly};
use ptxc_core::{DType, Dim, Microseconds, Shape};
use ptxc_cost_model::{CostModel, DeviceRates, PredictedLatency, Roofline};
use ptxc_loop::{ComputeBuilder, ComputeDef, ComputeName, TensorExpr, TensorName, VarName};
use ptxc_schedule::Workload;
use ptxc_target::{SmVersion, preset};
use std::sync::Arc;

/// `y[i] = x[i]` over `length` f32 elements.
fn copy(length: u64) -> Arc<ComputeDef> {
    let mut compute = ComputeBuilder::new(ComputeName::new("copy"));
    let shape = Shape::new(vec![Dim::new(length)]).unwrap();
    let x = compute.input(TensorName::new("x"), DType::F32, shape);
    let (_, i) = compute.spatial(VarName::new("i"), Dim::new(length));
    compute.output(TensorName::new("y"), TensorExpr::load(x, vec![i]));
    Arc::new(compute.finish().unwrap())
}

#[test]
fn a_model_only_measurer_reports_the_model_s_predictions_in_order() {
    let target = preset(SmVersion::SM_89).unwrap();
    let rates = DeviceRates {
        sms: 34,
        cuda_flops_per_us: 2.0e7,
        tensor_flops_per_us: 8.0e7,
        global_bytes_per_us: 2.88e5,
        shared_bytes_per_us: 3.0e6,
        launch: Microseconds::new(3.0),
    };
    let model = Roofline::new(rates, *target.limits());
    let candidates: Vec<Candidate> = [1 << 20, 1 << 10]
        .map(|length| {
            let workload = copy(length);
            let kernel =
                ptxc_schedule::default_schedule(Arc::clone(&workload), &target).unwrap().lower();
            Candidate { workload: Workload::Stage(workload), kernel }
        })
        .into();
    let expected: Vec<f64> = model
        .predict(&candidates.iter().map(|c| c.kernel.clone()).collect::<Vec<_>>())
        .iter()
        .map(|latency| latency.get().get())
        .collect();

    let measured = ModelOnly::new(model).measure(&candidates);

    let measured: Vec<f64> = measured.into_iter().map(|latency| latency.unwrap().get()).collect();
    assert_eq!(measured, expected);
    assert!(measured[0] > measured[1]);
}

/// A model that predicts every kernel takes forever.
struct Forever;

impl CostModel for Forever {
    fn predict(&self, kernels: &[ptxc_loop::LoweredKernel]) -> Vec<PredictedLatency> {
        kernels.iter().map(|_| PredictedLatency::new(Microseconds::new(f64::INFINITY))).collect()
    }

    fn update(&mut self, _records: &[ptxc_cost_model::MeasuredRecord]) {}
}

#[test]
fn a_kernel_predicted_to_take_forever_fails_as_its_launch_would() {
    let target = preset(SmVersion::SM_89).unwrap();
    let workload = copy(64);
    let kernel = ptxc_schedule::default_schedule(Arc::clone(&workload), &target).unwrap().lower();

    let candidate = Candidate { workload: Workload::Stage(workload), kernel };
    let measured = ModelOnly::new(Forever).measure(&[candidate]);

    assert!(matches!(measured.as_slice(), [Err(MeasureError::DoesNotFit)]), "{measured:?}");
}
