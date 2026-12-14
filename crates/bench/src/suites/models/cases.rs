//! The suite's cases, from `bench/models.json`, and the inputs each runs on.

use ptxc_core::float::F16;
use ptxc_core::{DType, Dim, HostTensor, TensorData};
use ptxc_onnx::ImportOptions;
use ptxc_program::Program;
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
    /// The token ids' vocabulary, for a model whose integer inputs are
    /// token ids.
    vocabulary: Option<u64>,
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
    /// The token ids' vocabulary, for a model whose integer inputs are
    /// token ids.
    pub(super) vocabulary: Option<u64>,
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
                    let (batch, vocabulary) = (Dim::new(batch), model.vocabulary);
                    cases.push(ModelCase { export, batch, sequence, vocabulary });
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
        }
    }
}

impl ModelCase {
    /// Inputs for `program`, one per binding: float inputs a fixed pattern
    /// of values in [-1, 1); integer inputs, for a model with a vocabulary,
    /// a pattern of token ids in it, and otherwise zeros (for BERT, padding
    /// tokens under a zero mask); which run the same kernels as any data
    /// does. `None` if an input is of another type.
    pub(super) fn inputs(&self, program: &Program) -> Option<Vec<HostTensor>> {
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
                    DType::I64 => self.integers(length)?.into(),
                    _ => return None,
                };
                HostTensor::new(binding.shape.clone(), data).ok()
            })
            .collect()
    }

    /// `length` integer inputs: token ids for a model with a vocabulary,
    /// zeros otherwise.
    fn integers(&self, length: usize) -> Option<Vec<i64>> {
        let Some(vocabulary) = self.vocabulary else { return Some(vec![0; length]) };
        let positions = 0..u64::try_from(length).ok()?;
        positions.map(|k| i64::try_from(k * TOKEN_STEP % vocabulary).ok()).collect()
    }
}

/// The step between neighbouring token ids, a prime, so a sequence's
/// tokens spread across the vocabulary. GPT-2 given one token repeated
/// grows logits of 300 and more, where f16's steps are coarse.
const TOKEN_STEP: u64 = 7919;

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
    fn every_model_is_timed_in_each_precision_at_each_batch_and_sequence_length() {
        let ids: Vec<String> = cases().unwrap().iter().map(ModelCase::id).collect();

        assert_eq!(ids.len(), 28);
        assert_eq!(ids[0], "models/mlp/f32/b1");
        assert!(ids.contains(&"models/resnet50/f16/b64".to_owned()), "{ids:?}");
        assert!(ids.contains(&"models/bert-base/f16/b32/s128".to_owned()), "{ids:?}");
        assert_eq!(ids[ids.len() - 2..], ["models/gpt2/f16/b8/s128", "models/gpt2/f16/b8/s512"]);
    }

    #[test]
    fn a_model_of_sequences_binds_its_sequence_length_and_records_it() {
        let case = ModelCase {
            export: Export { model: "bert-base", precision: Precision::F16 },
            batch: Dim::new(8),
            sequence: Some(Dim::new(128)),
            vocabulary: None,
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
            vocabulary: None,
        };

        assert_eq!(case.id(), "models/gpt2/f16/b8/s512");
    }

    #[test]
    fn an_image_model_records_no_sequence() {
        let case = ModelCase {
            export: Export { model: "resnet50", precision: Precision::F32 },
            batch: Dim::new(1),
            sequence: None,
            vocabulary: None,
        };

        let params = serde_json::to_value(case.params()).unwrap();

        assert!(params.get("sequence").is_none(), "{params}");
        assert_eq!(case.import_options().symbolic_dims.len(), 1);
    }

    #[test]
    fn a_model_with_a_vocabulary_takes_token_ids_spread_across_it() {
        let case = ModelCase {
            export: Export { model: "gpt2", precision: Precision::F16 },
            batch: Dim::new(1),
            sequence: Some(Dim::new(4)),
            vocabulary: Some(50_257),
        };

        assert_eq!(case.integers(4), Some(vec![0, 7919, 15_838, 23_757]));
        assert!(case.integers(512).unwrap().iter().all(|&id| (0..50_257).contains(&id)));
    }

    #[test]
    fn a_model_without_a_vocabulary_takes_zeros() {
        let case = ModelCase {
            export: Export { model: "bert-base", precision: Precision::F32 },
            batch: Dim::new(1),
            sequence: Some(Dim::new(4)),
            vocabulary: None,
        };

        assert_eq!(case.integers(3), Some(vec![0; 3]));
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
