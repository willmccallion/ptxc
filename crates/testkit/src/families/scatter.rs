//! `TensorScatter` of updates that fit the cache, wrapping only where the
//! mode lets them, on every element type.

use super::values::{Domain, axis_dims, tensor, written_types};
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;
use ptxc_core::{Axis, HostTensor};
use ptxc_graph::{Op, ScatterMode, TensorScatterAttrs};

/// The most samples a case scatters into.
const MOST_SAMPLES: u64 = 3;

/// `TensorScatter` along any axis but the batch.
pub fn tensor_scatter_cases() -> impl Strategy<Value = (Op, Vec<HostTensor>)> {
    scatter_cases(vec![ScatterMode::Linear, ScatterMode::Circular])
}

/// `TensorScatter` as `tensor_scatter_cases`, never wrapping: the updates a
/// cache kept between runs takes in place.
pub fn linear_scatter_cases() -> impl Strategy<Value = (Op, Vec<HostTensor>)> {
    scatter_cases(vec![ScatterMode::Linear])
}

fn scatter_cases(modes: Vec<ScatterMode>) -> impl Strategy<Value = (Op, Vec<HostTensor>)> {
    (select(written_types().collect::<Vec<_>>()), select(modes), 1..=MOST_SAMPLES, axis_dims())
        .prop_flat_map(|(dtype, mode, batch, rest)| {
            let axes = 1..=rest.len();
            let dims = [vec![batch], rest].concat();
            axes.prop_flat_map(move |axis| {
                let dims = dims.clone();
                (0..=dims[axis]).prop_flat_map(move |length| {
                    let mut written = dims.clone();
                    written[axis] = length;
                    let last = match mode {
                        ScatterMode::Linear => dims[axis] - length,
                        ScatterMode::Circular => dims[axis].saturating_sub(1),
                    };
                    let samples = usize::try_from(batch).unwrap();
                    let starts = vec(0..=i64::try_from(last).unwrap(), samples);
                    let attrs = TensorScatterAttrs { axis: Axis::new(axis), mode };
                    let cache = tensor(dtype, dims.clone(), Domain::Any);
                    (Just(attrs), cache, tensor(dtype, written, Domain::Any), starts)
                })
            })
        })
        .prop_map(|(attrs, cache, update, starts)| {
            let starts = HostTensor::vector(starts.into());
            (Op::TensorScatter(attrs), vec![cache, update, starts])
        })
}
