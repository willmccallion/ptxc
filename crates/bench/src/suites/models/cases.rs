//! The suite's cases, from `bench/models.json`, and the inputs each runs on.

use ptxc_core::float::F16;
use ptxc_core::{DType, Dim, HostTensor, TensorData};
use ptxc_onnx::ImportOptions;
use ptxc_program::Program;
use ptxc_testkit::data::{Export, Precision};
use serde::{Deserialize, Serialize};

/// The suite's definition, which the baseline shares.
const DEFINITION: &str = include_str!("../../../../../bench/models.json");

/// `bench/models.json`: the precisions, and each model's batch sizes.
#[derive(Deserialize)]
struct Definition {
    dtypes: Vec<ModelPrecision>,
    models: Vec<Model>,
}

/// A precision the models are exported in.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum ModelPrecision {
    F32,
    F16,
}

/// A target model and the batch sizes it is timed at.
#[derive(Deserialize)]
struct Model {
    name: String,
    batches: Vec<u64>,
    /// The sequence length, for a model of sequences.
    sequence: Option<u64>,
}

/// One case: an exported model at one batch size.
#[derive(Clone, Debug)]
pub(super) struct ModelCase {
    /// The export.
    pub(super) export: Export,
    /// The batch size.
    pub(super) batch: Dim,
    /// The sequence length, for a model of sequences.
    pub(super) sequence: Option<Dim>,
}

/// A case's parameters, as its results record them.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct ModelParams {
    model: String,
    dtype: &'static str,
    batch: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    sequence: Option<u64>,
}

impl ModelCase {
    /// The case's id, such as `models/resnet50/f16/b8`.
    pub(super) fn id(&self) -> String {
        let Export { model, precision } = self.export;
        format!("models/{model}/{}/b{}", precision.name(), self.batch.get())
    }

    /// The case's parameters.
    pub(super) fn params(&self) -> ModelParams {
        ModelParams {
            model: self.export.model.to_owned(),
            dtype: self.export.precision.name(),
            batch: self.batch.get(),
            sequence: self.sequence.map(Dim::get),
        }
    }

    /// Import options binding the model's `batch` and `sequence`.
    pub(super) fn import_options(&self) -> ImportOptions {
        let sequence = self.sequence.map(|sequence| ("sequence", sequence));
        let dims = std::iter::once(("batch", self.batch)).chain(sequence);
        let symbolic_dims = dims.map(|(name, dim)| (name.to_owned(), dim)).collect();
        ImportOptions { symbolic_dims, ..ImportOptions::default() }
    }
}

/// Every case `bench/models.json` lists: each model, in each precision, at
/// each of its batch sizes.
pub(super) fn cases() -> Result<Vec<ModelCase>, serde_json::Error> {
    let definition: Definition = serde_json::from_str(DEFINITION)?;
    let mut cases = Vec::new();
    for model in &definition.models {
        let name: &'static str = match model.name.as_str() {
            "resnet50" => "resnet50",
            "bert-base" => "bert-base",
            other => return Err(serde::de::Error::custom(format!("no target model {other}"))),
        };
        for &dtype in &definition.dtypes {
            let precision = match dtype {
                ModelPrecision::F32 => Precision::F32,
                ModelPrecision::F16 => Precision::F16,
            };
            for &batch in &model.batches {
                let export = Export { model: name, precision };
                let sequence = model.sequence.map(Dim::new);
                cases.push(ModelCase { export, batch: Dim::new(batch), sequence });
            }
        }
    }
    Ok(cases)
}

/// Inputs for `program`, one per binding: float inputs a fixed pattern of
/// values in [-1, 1), integer inputs zeros (for BERT, padding tokens under a
/// zero mask), which run the same kernels as any data does. `None` if an
/// input is of another type.
pub(super) fn inputs(program: &Program) -> Option<Vec<HostTensor>> {
    program
        .inputs()
        .iter()
        .map(|binding| {
            let dtype = program.buffers()[binding.buffer].dtype;
            let length = usize::try_from(binding.shape.element_count().get()).ok()?;
            let data: TensorData = match dtype {
                DType::F32 => (0..length).map(pattern).collect::<Vec<f32>>().into(),
                DType::F16 => {
                    (0..length).map(|k| F16::from_f32(pattern(k))).collect::<Vec<F16>>().into()
                }
                DType::I64 => vec![0_i64; length].into(),
                _ => return None,
            };
            HostTensor::new(binding.shape.clone(), data).ok()
        })
        .collect()
}

/// The `k`th value of the float pattern: steps of 0.01 through [-1, 1),
/// every 37th apart, so neighbours differ.
fn pattern(k: usize) -> f32 {
    let step = u16::try_from(k % 200 * 37 % 200).unwrap_or(0);
    f32::from(step) / 100.0 - 1.0
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]
mod tests {
    use super::{ModelCase, cases, pattern};
    use ptxc_core::Dim;
    use ptxc_testkit::data::{Export, Precision};

    #[test]
    fn every_model_is_timed_in_each_precision_at_each_of_its_batches() {
        let ids: Vec<String> = cases().unwrap().iter().map(ModelCase::id).collect();

        assert_eq!(ids.len(), 14);
        assert_eq!(ids[0], "models/resnet50/f32/b1");
        assert!(ids.contains(&"models/resnet50/f16/b64".to_owned()), "{ids:?}");
        assert!(ids.contains(&"models/bert-base/f16/b32".to_owned()), "{ids:?}");
    }

    #[test]
    fn a_model_of_sequences_binds_its_sequence_length_and_records_it() {
        let case = ModelCase {
            export: Export { model: "bert-base", precision: Precision::F16 },
            batch: Dim::new(8),
            sequence: Some(Dim::new(128)),
        };

        let options = case.import_options();
        let params = serde_json::to_value(case.params()).unwrap();

        assert_eq!(options.symbolic_dims.get("batch"), Some(&Dim::new(8)));
        assert_eq!(options.symbolic_dims.get("sequence"), Some(&Dim::new(128)));
        assert_eq!(params["sequence"], 128);
        assert_eq!(params["dtype"], "f16");
    }

    #[test]
    fn an_image_model_records_no_sequence() {
        let case = ModelCase {
            export: Export { model: "resnet50", precision: Precision::F32 },
            batch: Dim::new(1),
            sequence: None,
        };

        let params = serde_json::to_value(case.params()).unwrap();

        assert!(params.get("sequence").is_none(), "{params}");
        assert_eq!(case.import_options().symbolic_dims.len(), 1);
    }

    #[test]
    fn the_pattern_steps_through_minus_one_to_one() {
        let values: Vec<f32> = (0..200).map(pattern).collect();

        assert!(values.iter().all(|v| (-1.0..1.0).contains(v)), "{values:?}");
        let first = [pattern(0), pattern(1), pattern(2)];
        assert!(
            first.iter().zip([-1.0, -0.63, -0.26]).all(|(v, e)| (v - e).abs() < 1e-6),
            "{first:?}"
        );
        assert_eq!(pattern(200).to_bits(), pattern(0).to_bits());
    }
}
