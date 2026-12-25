//! Int8 grids for the inputs of a model's weight matrices, balanced against
//! the weights as `SmoothQuant` (Xiao et al., 2022) balances them.

use crate::error::QuantizeError;
use crate::input_peaks::{InputPeaks, ValuePeaks};
use crate::qdq::read_initializer;
use crate::threshold::Threshold;
use crate::weight_matrices::{ROWS, WeightMatrix, weight_matrices};
use crate::weights::{floats, representable};
use ptxc_core::{DType, HostTensor, Scale, TensorData};
use ptxc_graph::ValueName;
use ptxc_onnx_proto::ModelProto;
use std::collections::HashMap;
use std::path::Path;

/// How much of an input's range its weights take on: 0 leaves the inputs as
/// they are, and 1 gives them all one range (D182).
const SMOOTHING: f32 = 0.8;

/// The least magnitude an input or its weights are taken to reach, as
/// `SmoothQuant`'s, so that no factor is 0 or infinite.
const LEAST_PEAK: f32 = 1e-5;

/// The int8 grid of a value that weight matrices multiply: a scale for each
/// of its inputs, and the one all are read back on, once the weights of each
/// have taken on the ratio of the two.
// NOTE: SmoothQuant divides each input by its factor and rounds the quotient
// on one scale. An input's own scale is the two together, so it is rounded
// once.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct InputGrid {
    scales: Vec<Scale>,
    read_back: Scale,
}

/// The grids of values that int8 holds for products, by name.
pub type InputGrids = HashMap<ValueName, InputGrid>;

impl InputGrid {
    /// The grid of inputs that reach `peaks`, each multiplied by `weights`,
    /// its scales ones that the weights' type holds.
    fn balancing(peaks: &InputPeaks, weights: &WeightPeaks) -> Result<Self, QuantizeError> {
        peaks.check_as_many(&weights.peaks)?;
        let (peaks, dtype) = (peaks.magnitudes(), weights.dtype);
        let factors: Vec<f32> =
            peaks.iter().zip(weights.peaks.magnitudes()).map(|(&x, &w)| factor(x, w)).collect();
        let smoothed = peaks.iter().zip(&factors).map(|(peak, factor)| peak / factor);
        let widest = Threshold::new(smoothed.fold(0.0, f32::max)).ok_or(QuantizeError::Peaks)?;
        let read_back = representable(widest.int8_scale(), dtype);
        let own_scale = |factor: &f32| representable(Scale::new(factor * read_back.get()), dtype);
        Ok(Self { scales: factors.iter().map(own_scale).collect(), read_back })
    }

    /// Each input's scale.
    pub(crate) fn scales(&self) -> &[Scale] {
        &self.scales
    }

    /// The scale all inputs are read back on.
    pub(crate) const fn read_back(&self) -> Scale {
        self.read_back
    }

    /// The `weights` of `matrix`, in f32, each times what its input is
    /// divided by.
    pub(crate) fn smoothed(
        &self,
        weights: &HostTensor,
        matrix: &WeightMatrix,
    ) -> Result<HostTensor, QuantizeError> {
        let mut values = floats(weights)?;
        let is_input_a_row = matrix.inputs_axis() == ROWS;
        let run = if is_input_a_row { values.len() / self.scales.len() } else { 1 };
        for (weights, scale) in values.chunks_mut(run).zip(self.scales.iter().cycle()) {
            let ratio = scale.get() / self.read_back.get();
            for weight in weights {
                *weight *= ratio;
            }
        }
        Ok(HostTensor::new(weights.shape().clone(), TensorData::F32(values))?)
    }
}

/// What `SmoothQuant` divides an input that reaches `peak` by, and multiplies
/// its weights, which reach `weights`, by.
fn factor(peak: f32, weights: f32) -> f32 {
    peak.max(LEAST_PEAK).powf(SMOOTHING) / weights.max(LEAST_PEAK).powf(1.0 - SMOOTHING)
}

/// The values of `model` that int8 may hold for the products reading them,
/// each once: those multiplied by matrices that multiply nothing else.
pub fn smoothable_values(model: &ModelProto) -> Result<Vec<ValueName>, QuantizeError> {
    let graph = model.graph.as_ref().ok_or(QuantizeError::NoGraph)?;
    let mut values = Vec::new();
    for matrix in weight_matrices(graph) {
        if let Some(value) = matrix.only_input()
            && !values.contains(value)
        {
            values.push(value.clone());
        }
    }
    Ok(values)
}

/// The grid of each of `model`'s [`smoothable_values`], whose inputs reach
/// `peaks`, balanced against all the matrices that multiply it. Constants
/// kept in files are read from `model_dir`.
// NOTE: SmoothQuant folds its factors into the layer before, so layers that
// read one value share them. Here each value is quantized where it is
// computed, and for the same reason: its readers then read one int8 copy.
pub fn input_grids(
    model: &ModelProto,
    peaks: &ValuePeaks,
    model_dir: Option<&Path>,
) -> Result<InputGrids, QuantizeError> {
    let graph = model.graph.as_ref().ok_or(QuantizeError::NoGraph)?;
    let mut weights_of: HashMap<ValueName, WeightPeaks> = HashMap::new();
    for matrix in weight_matrices(graph) {
        let Some(value) = matrix.only_input() else { continue };
        let weights = read_initializer(graph, &matrix.name, model_dir)?;
        let of_matrix = WeightPeaks {
            peaks: InputPeaks::of_weights(&weights, matrix.inputs_axis())?,
            dtype: weights.dtype(),
        };
        match weights_of.get_mut(value) {
            Some(so_far) => so_far.peaks.raise(&of_matrix.peaks)?,
            None => drop(weights_of.insert(value.clone(), of_matrix)),
        }
    }
    weights_of
        .into_iter()
        .map(|(value, weights)| {
            let unseen = || QuantizeError::UnseenInputs(value.clone());
            let grid = InputGrid::balancing(peaks.get(&value).ok_or_else(unseen)?, &weights)?;
            Ok((value, grid))
        })
        .collect()
}

/// The largest magnitudes of the weights that multiply each input of a value,
/// and the type they are in.
struct WeightPeaks {
    peaks: InputPeaks,
    dtype: DType,
}
