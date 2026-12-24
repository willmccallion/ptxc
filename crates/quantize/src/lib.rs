//! Post-training quantization: calibrators that pick each activation's
//! threshold from the values it takes on calibration data, and the QDQ
//! model they produce, as ONNX Runtime's `quantize_static` writes it.

mod added;
mod bias;
mod calibrator;
mod entropy;
mod error;
mod external;
mod histogram;
mod least_error;
mod min_max;
mod percentile;
mod qdq;
mod sites;
mod threshold;
mod weight_matrices;
mod weights;
mod weights_only;

pub use calibrator::Calibrator;
pub use entropy::Entropy;
pub use error::QuantizeError;
pub use least_error::LeastError;
pub use min_max::MinMax;
pub use percentile::Percentile;
pub use qdq::{Thresholds, quantized_model};
pub use sites::Sites;
pub use threshold::Threshold;
pub use weights_only::weights_only_model;
