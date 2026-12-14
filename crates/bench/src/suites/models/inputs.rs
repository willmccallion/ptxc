//! The inputs a case runs on, the same data `ptxc-baselines bench-models`
//! makes: float inputs a fixed pattern, integer inputs as
//! `bench/models.json` describes them.

use ptxc_core::float::F16;
use ptxc_core::{DType, HostTensor, TensorData};
use ptxc_program::Program;
use serde::Deserialize;
use std::collections::BTreeMap;

/// What each of a model's integer inputs holds, by its name.
pub(super) type IntegerInputs = BTreeMap<String, IntegerFill>;

/// What an integer input holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum IntegerFill {
    /// Token ids `TOKEN_STEP` apart, wrapping around a vocabulary of this
    /// many tokens.
    Tokens(u64),
    /// Every element 1, as a mask attending to every token.
    Ones,
    /// Every element 0.
    Zeros,
}

/// The step between neighbouring token ids, a prime, so a sequence's
/// tokens spread across the vocabulary. GPT-2 given one token repeated
/// grows logits of 300 and more, where f16's steps are coarse.
const TOKEN_STEP: u64 = 7919;

/// Inputs for `program`, one per binding: float inputs a fixed pattern of
/// values in [-1, 1), integer inputs as `integers` says, which run the
/// same kernels as any data does. `None` if an input is of another type,
/// or an integer input `integers` does not name.
pub(super) fn inputs(program: &Program, integers: &IntegerInputs) -> Option<Vec<HostTensor>> {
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
                DType::I64 => filled(*integers.get(&binding.name)?, length)?.into(),
                _ => return None,
            };
            HostTensor::new(binding.shape.clone(), data).ok()
        })
        .collect()
}

/// `length` integers as `fill` says.
fn filled(fill: IntegerFill, length: usize) -> Option<Vec<i64>> {
    match fill {
        IntegerFill::Tokens(vocabulary) => {
            let positions = 0..u64::try_from(length).ok()?;
            positions.map(|k| i64::try_from(k * TOKEN_STEP % vocabulary).ok()).collect()
        }
        IntegerFill::Ones => Some(vec![1; length]),
        IntegerFill::Zeros => Some(vec![0; length]),
    }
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
    use super::{IntegerFill, IntegerInputs, filled, pattern};

    #[test]
    fn token_ids_step_through_the_vocabulary_and_wrap_around_it() {
        let ids = filled(IntegerFill::Tokens(50_257), 512).unwrap();

        assert_eq!(ids[..4], [0, 7919, 15_838, 23_757]);
        assert!(ids.iter().all(|id| (0..50_257).contains(id)));
    }

    #[test]
    fn a_mask_of_ones_attends_to_every_token_and_zeros_fill_the_rest() {
        assert_eq!(filled(IntegerFill::Ones, 3), Some(vec![1; 3]));
        assert_eq!(filled(IntegerFill::Zeros, 3), Some(vec![0; 3]));
    }

    #[test]
    fn each_integer_input_reads_its_fill_from_the_definition() {
        let text = r#"{"input_ids": {"tokens": 30522}, "attention_mask": "ones"}"#;

        let integers: IntegerInputs = serde_json::from_str(text).unwrap();

        assert_eq!(integers["input_ids"], IntegerFill::Tokens(30_522));
        assert_eq!(integers["attention_mask"], IntegerFill::Ones);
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
