//! The suite's cases, from `bench/models.json`.

use super::inputs::IntegerInputs;
use ptxc_core::Dim;
use ptxc_onnx::ImportOptions;
use ptxc_testkit::data::{Export, Precision};
use serde::{Deserialize, Serialize};

/// The suite's definition, which the baseline shares.
const DEFINITION: &str = include_str!("../../../../../bench/models.json");

/// `bench/models.json`: the models and how each is timed.
#[derive(Deserialize)]
struct Definition {
    models: Vec<Model>,
}

/// A precision the models are exported in.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum ModelPrecision {
    F32,
    F16,
    Int8,
    Fp8,
}

/// A target model, the precisions it is timed in, and its batch sizes
/// and, for a model of sequences, sequence lengths.
#[derive(Deserialize)]
struct Model {
    name: String,
    dtypes: Vec<ModelPrecision>,
    batches: Vec<u64>,
    #[serde(default)]
    sequences: Vec<u64>,
    /// What each integer input holds, by its name.
    #[serde(default)]
    integer_inputs: IntegerInputs,
}

impl Model {
    /// The sequence lengths a case takes: none for a model of images.
    fn sequence_lengths(&self) -> Vec<Option<Dim>> {
        if self.sequences.is_empty() {
            return vec![None];
        }
        self.sequences.iter().copied().map(Dim::new).map(Some).collect()
    }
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
    /// What each integer input holds, by its name.
    pub(super) integer_inputs: IntegerInputs,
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
    /// The case's id, such as `models/resnet50/f16/b8`, or
    /// `models/gpt2/f16/b8/s512` for a model of sequences.
    pub(super) fn id(&self) -> String {
        let Export { model, precision } = self.export;
        let id = format!("models/{model}/{}/b{}", precision.name(), self.batch.get());
        match self.sequence {
            Some(sequence) => format!("{id}/s{}", sequence.get()),
            None => id,
        }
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

/// Every case `bench/models.json` lists: each model, in each of its
/// precisions, at each of its batch sizes and sequence lengths.
pub(super) fn cases() -> Result<Vec<ModelCase>, serde_json::Error> {
    let definition: Definition = serde_json::from_str(DEFINITION)?;
    let mut cases = Vec::new();
    for model in &definition.models {
        let name = target_model(&model.name)?;
        for &dtype in &model.dtypes {
            let export = Export { model: name, precision: dtype.into() };
            for &batch in &model.batches {
                for sequence in model.sequence_lengths() {
                    cases.push(ModelCase {
                        export,
                        batch: Dim::new(batch),
                        sequence,
                        integer_inputs: model.integer_inputs.clone(),
                    });
                }
            }
        }
    }
    Ok(cases)
}

/// The target model `name` names, as the testkit's exports name it.
fn target_model(name: &str) -> Result<&'static str, serde_json::Error> {
    ["mlp", "resnet50", "bert-base", "gpt2"]
        .into_iter()
        .find(|model| *model == name)
        .ok_or_else(|| serde::de::Error::custom(format!("no target model {name}")))
}

impl From<ModelPrecision> for Precision {
    fn from(precision: ModelPrecision) -> Self {
        match precision {
            ModelPrecision::F32 => Self::F32,
            ModelPrecision::F16 => Self::F16,
            ModelPrecision::Int8 => Self::Int8,
            ModelPrecision::Fp8 => Self::Fp8,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]
mod tests {
    use super::{IntegerInputs, ModelCase, cases};
    use ptxc_core::Dim;
    use ptxc_testkit::data::{Export, Precision};

    #[test]
    fn every_model_is_timed_in_each_precision_at_each_batch_and_sequence_length() {
        let ids: Vec<String> = cases().unwrap().iter().map(ModelCase::id).collect();

        assert_eq!(ids.len(), 42);
        assert_eq!(ids[0], "models/mlp/f32/b1");
        assert!(ids.contains(&"models/resnet50/f16/b64".to_owned()), "{ids:?}");
        assert!(ids.contains(&"models/bert-base/f16/b32/s128".to_owned()), "{ids:?}");
        assert!(ids.contains(&"models/resnet50/int8/b64".to_owned()), "{ids:?}");
        assert!(ids.contains(&"models/bert-base/fp8/b1/s128".to_owned()), "{ids:?}");
        assert_eq!(ids[ids.len() - 2..], ["models/gpt2/f16/b8/s128", "models/gpt2/f16/b8/s512"]);
    }

    #[test]
    fn a_model_of_sequences_binds_its_sequence_length_and_records_it() {
        let case = ModelCase {
            export: Export { model: "bert-base", precision: Precision::F16 },
            batch: Dim::new(8),
            sequence: Some(Dim::new(128)),
            integer_inputs: IntegerInputs::default(),
        };

        let options = case.import_options();
        let params = serde_json::to_value(case.params()).unwrap();

        assert_eq!(options.symbolic_dims.get("batch"), Some(&Dim::new(8)));
        assert_eq!(options.symbolic_dims.get("sequence"), Some(&Dim::new(128)));
        assert_eq!(params["sequence"], 128);
        assert_eq!(params["dtype"], "f16");
    }

    #[test]
    fn a_model_of_sequences_has_its_sequence_length_in_its_id() {
        let case = ModelCase {
            export: Export { model: "gpt2", precision: Precision::F16 },
            batch: Dim::new(8),
            sequence: Some(Dim::new(512)),
            integer_inputs: IntegerInputs::default(),
        };

        assert_eq!(case.id(), "models/gpt2/f16/b8/s512");
    }

    #[test]
    fn an_image_model_records_no_sequence() {
        let case = ModelCase {
            export: Export { model: "resnet50", precision: Precision::F32 },
            batch: Dim::new(1),
            sequence: None,
            integer_inputs: IntegerInputs::default(),
        };

        let params = serde_json::to_value(case.params()).unwrap();

        assert!(params.get("sequence").is_none(), "{params}");
        assert_eq!(case.import_options().symbolic_dims.len(), 1);
    }
}
