//! Post-training quantization: calibrators that pick each activation's
//! threshold from the values it takes on calibration data, and the QDQ
//! model they produce, as ONNX Runtime's `quantize_static` writes it.

mod added;
mod bias;
mod block_rounding;
mod calibrator;
mod entropy;
mod error;
mod error_factor;
mod external;
mod gathered;
mod gptq;
mod histogram;
mod input_peaks;
mod least_error;
mod min_max;
mod moments;
mod percentile;
mod qdq;
mod rounding_errors;
mod sites;
mod smooth_quant;
mod threshold;
mod weight_matrices;
mod weights;
mod weights_only;

pub use calibrator::Calibrator;
pub use entropy::Entropy;
pub use error::QuantizeError;
pub use gathered::{multiplied_values, output_moments, output_peaks, output_rounding_errors};
pub use input_peaks::{InputPeaks, ValuePeaks};
pub use least_error::LeastError;
pub use min_max::MinMax;
pub use moments::InputMoments;
pub use percentile::Percentile;
pub use qdq::{Thresholds, quantized_model};
pub use rounding_errors::RoundingErrors;
pub use sites::Sites;
pub use smooth_quant::{InputGrid, InputGrids, input_grids, smoothable_values};
pub use threshold::Threshold;
pub use weights_only::{WeightGrids, smoothed_model, weights_only_model};
