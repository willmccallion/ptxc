//! A quantized model's accuracy: no worse than ONNX Runtime's on the same
//! QDQ file, each measured against the f32 model's outputs (D121).
//!
//! Two compilers quantize the same model with different rounding, so their
//! outputs differ by a few quantization steps; what the check holds them
//! to is how far each strays from the model it approximates.

use crate::models::{
    BERT_BASE, BERT_BASE_FP8, BERT_BASE_INT8, ModelCheck, RESNET50, RESNET50_FP8, RESNET50_INT8,
    ReferenceRun,
};
use crate::reference::ReferenceError;
use ptxc_core::{HostTensor, TensorData};
use std::fmt;
use thiserror::Error;

/// How far ptxc's error against f32 may exceed ORT's: by a quarter.
const MARGIN: f64 = 1.25;

/// A quantized model and the f32 model it was quantized from, on the same
/// input set.
#[derive(Clone, Debug)]
pub struct QuantizedCheck {
    /// The quantized model, against ONNX Runtime running it.
    pub quantized: ModelCheck,
    /// The f32 model, against its reference.
    pub float: ModelCheck,
}

/// ResNet-50 in int8 QDQ against its f32 export.
pub const RESNET50_INT8_ACCURACY: QuantizedCheck =
    QuantizedCheck { quantized: RESNET50_INT8, float: RESNET50 };

/// BERT-base in int8 QDQ against its f32 export.
pub const BERT_BASE_INT8_ACCURACY: QuantizedCheck =
    QuantizedCheck { quantized: BERT_BASE_INT8, float: BERT_BASE };

/// ResNet-50 in FP8 E4M3 QDQ against its f32 export.
pub const RESNET50_FP8_ACCURACY: QuantizedCheck =
    QuantizedCheck { quantized: RESNET50_FP8, float: RESNET50 };

/// BERT-base in FP8 E4M3 QDQ against its f32 export.
pub const BERT_BASE_FP8_ACCURACY: QuantizedCheck =
    QuantizedCheck { quantized: BERT_BASE_FP8, float: BERT_BASE };

/// The median and 99th percentile of an output's absolute errors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErrorSpread {
    /// The median error.
    pub median: f64,
    /// The 99th-percentile error.
    pub p99: f64,
}

impl fmt::Display for ErrorSpread {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "median {:.4}, p99 {:.4}", self.median, self.p99)
    }
}

/// Why a quantized model's outputs fail its check.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum QuantizedMismatch {
    /// The outputs are not f32 tensors of one shape each.
    #[error("output {0} is not an f32 tensor of the f32 model's shape")]
    Shape(usize),
    /// ptxc strays further from f32 than ONNX Runtime does, past the
    /// margin.
    #[error("output {output} strays from f32 by {ptxc}, ONNX Runtime by {ort}")]
    Worse {
        /// The output.
        output: usize,
        /// ptxc's error against f32.
        ptxc: ErrorSpread,
        /// ONNX Runtime's.
        ort: ErrorSpread,
    },
}

impl QuantizedCheck {
    /// The input set with ONNX Runtime's outputs of the quantized model, and
    /// the f32 model's reference outputs on the same inputs.
    pub fn reference_runs(&self) -> Result<(ReferenceRun, Vec<HostTensor>), ReferenceError> {
        let quantized = self.quantized.reference_run()?;
        let float = self.float.reference_run()?;
        Ok((quantized, float.outputs))
    }

    /// Checks each of `actual`'s outputs strays from `float`'s no more than
    /// `ort`'s do, by `MARGIN`, at the median and the 99th percentile.
    pub fn compare(
        actual: &[HostTensor],
        ort: &[HostTensor],
        float: &[HostTensor],
    ) -> Result<(), QuantizedMismatch> {
        for (output, ((actual, ort), float)) in actual.iter().zip(ort).zip(float).enumerate() {
            let spread_of = |tensor: &HostTensor| {
                error_spread(tensor, float).ok_or(QuantizedMismatch::Shape(output))
            };
            let (ptxc, ort) = (spread_of(actual)?, spread_of(ort)?);
            let within = |mine: f64, theirs: f64| mine <= theirs * MARGIN;
            if !(within(ptxc.median, ort.median) && within(ptxc.p99, ort.p99)) {
                return Err(QuantizedMismatch::Worse { output, ptxc, ort });
            }
        }
        Ok(())
    }
}

/// The spread of `tensor`'s absolute errors against `float`, both f32
/// tensors of one shape.
fn error_spread(tensor: &HostTensor, float: &HostTensor) -> Option<ErrorSpread> {
    let (TensorData::F32(values), TensorData::F32(expected)) = (tensor.data(), float.data()) else {
        return None;
    };
    if tensor.shape() != float.shape() || values.is_empty() {
        return None;
    }
    let mut errors: Vec<f64> =
        values.iter().zip(expected).map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs()).collect();
    errors.sort_by(f64::total_cmp);
    let at = |fraction_percent: usize| errors[(errors.len() - 1) * fraction_percent / 100];
    Some(ErrorSpread { median: at(50), p99: at(99) })
}

#[cfg(test)]
mod tests {
    use super::{ErrorSpread, QuantizedCheck, QuantizedMismatch};
    use ptxc_core::{Dim, HostTensor, Shape, TensorData};

    fn vector(values: &[f32]) -> HostTensor {
        let length = u64::try_from(values.len()).unwrap();
        let shape = Shape::new(vec![Dim::new(length)]).unwrap();
        HostTensor::new(shape, TensorData::F32(values.to_vec())).unwrap()
    }

    #[test]
    fn a_model_no_further_from_f32_than_ort_passes_and_one_further_fails() {
        let float = [vector(&[0.0; 4])];
        let ort = [vector(&[0.1, -0.1, 0.1, -0.1])];
        let close = [vector(&[-0.12, 0.12, -0.1, 0.1])];
        let far = [vector(&[0.5, -0.5, 0.5, -0.5])];

        assert_eq!(QuantizedCheck::compare(&close, &ort, &float), Ok(()));
        assert!(matches!(
            QuantizedCheck::compare(&far, &ort, &float),
            Err(QuantizedMismatch::Worse { output: 0, .. })
        ));
    }

    #[test]
    fn a_model_as_close_at_the_median_but_further_at_the_99th_percentile_fails() {
        let float = [vector(&[0.0; 100])];
        let ort = [vector(&[0.1; 100])];
        let mut errors = vec![0.1; 100];
        errors[98..].fill(0.5);
        let outlier = [vector(&errors)];

        let compared = QuantizedCheck::compare(&outlier, &ort, &float);

        assert!(
            matches!(compared, Err(QuantizedMismatch::Worse { output: 0, .. })),
            "{compared:?}"
        );
    }

    #[test]
    fn the_spread_is_the_median_and_99th_percentile_of_the_errors_from_f32() {
        let float = [vector(&[1.0; 100])];
        let errors: Vec<f32> = (0..100_u8).map(|step| 1.0 + f32::from(step) / 64.0).collect();
        let none = [vector(&[1.0; 100])];

        let compared = QuantizedCheck::compare(&[vector(&errors)], &none, &float);

        let Err(QuantizedMismatch::Worse { ptxc, ort, .. }) = compared else {
            panic!("{compared:?}")
        };
        assert_eq!(ptxc, ErrorSpread { median: 49.0 / 64.0, p99: 98.0 / 64.0 });
        assert_eq!(ort, ErrorSpread { median: 0.0, p99: 0.0 });
    }

    #[test]
    fn a_spread_reads_as_its_median_and_99th_percentile() {
        let spread = ErrorSpread { median: 0.05, p99: 0.25 };

        assert_eq!(spread.to_string(), "median 0.0500, p99 0.2500");
    }

    #[test]
    fn outputs_of_another_shape_fail() {
        let float = [vector(&[0.0; 4])];

        let shorter = QuantizedCheck::compare(&[vector(&[0.0; 3])], &float, &float);

        assert_eq!(shorter, Err(QuantizedMismatch::Shape(0)));
    }
}
