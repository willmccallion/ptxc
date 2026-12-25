//! A language model's perplexity on WikiText-2's test split, against
//! PyTorch's of its float export on the same windows (D123, D173).

use super::likelihood::{
    CrossEntropy, LogProb, Perplexity, RelativeDifference, cached_log_probs, next_token_log_probs,
};
use crate::ui;
use anyhow::{Context, bail};
use ptxc_core::HostTensor;
use ptxc_runtime::{Eager, Executor};
use ptxc_testkit::data::{Export, Precision, model};
use ptxc_testkit::reference::{LanguageModel, TextWindows, Tool, inputs, reference};
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};

/// M6's and M9's bound: ptxc's perplexity within 0.5% of PyTorch's.
const BOUND: RelativeDifference = RelativeDifference::percent(0.5);

/// The bound of a model whose weights are in int8, which PyTorch's float one
/// does not share: what rounding them, and what they multiply, may cost.
const INT8_WEIGHTS_BOUND: RelativeDifference = RelativeDifference::percent(1.0);

/// The bound of one whose weights are in int4, a third of what rounding
/// each to its nearest step costs (D181).
const INT4_WEIGHTS_BOUND: RelativeDifference = RelativeDifference::percent(5.0);

/// 4 windows a part: a batch whose logits, 823 MB of GPT-2's in f32 and
/// 1.2 GB of Qwen3's in bf16, fit an 8 GB GPU beside the model.
const BATCH: NonZeroU64 = NonZeroU64::MIN.saturating_add(3);

/// The export checked, its ONNX file and that of the float export PyTorch
/// runs, and the windows they read.
struct Check {
    export: Export,
    model: PathBuf,
    float: PathBuf,
    windows: TextWindows,
}

/// ptxc's and PyTorch's cross-entropy over the windows scored so far.
#[derive(Default)]
struct Scores {
    ptxc: CrossEntropy,
    pytorch: CrossEntropy,
}

/// Whether `language_model` in `precision` scores a perplexity within its
/// bound of PyTorch's, scoring part by part as it goes.
pub(super) fn check(language_model: LanguageModel, precision: Precision) -> anyhow::Result<bool> {
    let export = Export { model: language_model.name(), precision };
    let windows = TextWindows { model: language_model, batch: BATCH };
    let check = Check { model: model(export)?, float: model(export.float())?, export, windows };
    ui::header("Model", &export.name());
    ui::header("Windows", &check.windows.name());
    let parts = check.windows.parts()?;
    let executor = super::executor(&check.model, check.windows.import_options())?;
    let mut scores = Scores::default();
    for part in &parts {
        score_part(&check, &executor, part, &mut scores)
            .with_context(|| format!("scoring {}", part.display()))?;
        progress(part, &scores);
    }
    report(&scores, bound(precision))
}

/// How far from PyTorch's float model a model in `precision` may score.
const fn bound(precision: Precision) -> RelativeDifference {
    match precision {
        Precision::F32Int8 | Precision::Bf16Int8 | Precision::Bf16SmoothInt8 => INT8_WEIGHTS_BOUND,
        Precision::Bf16Int4 => INT4_WEIGHTS_BOUND,
        _ => BOUND,
    }
}

/// Adds ptxc's and PyTorch's log-probabilities of the tokens in `part`.
fn score_part(
    check: &Check,
    executor: &Executor<Eager>,
    part: &Path,
    scores: &mut Scores,
) -> anyhow::Result<()> {
    let ids = inputs(part)?;
    let outputs = executor.run(&ids)?;
    let expected = reference(Tool::PyTorchLogProbs(check.export.float()), &check.float, part)?;
    let ours =
        next_token_log_probs(only(&outputs, "the model's logits")?, only(&ids, "token ids")?)?;
    let theirs = cached_log_probs(only(&expected, "PyTorch's log-probabilities")?)?;
    same_tokens(&ours, &theirs)?;
    scores.ptxc.add(&ours);
    scores.pytorch.add(&theirs);
    Ok(())
}

/// Fails unless ptxc and PyTorch scored as many tokens.
fn same_tokens(ours: &[LogProb], theirs: &[LogProb]) -> anyhow::Result<()> {
    if ours.len() != theirs.len() {
        bail!("ptxc scored {} tokens where PyTorch scored {}", ours.len(), theirs.len());
    }
    Ok(())
}

/// The one tensor of `tensors`, which are `what`.
fn only<'a>(tensors: &'a [HostTensor], what: &str) -> anyhow::Result<&'a HostTensor> {
    match tensors {
        [tensor] => Ok(tensor),
        _ => bail!("{} tensors of {what}, where there is one", tensors.len()),
    }
}

/// Both perplexities, if any token has been scored.
fn perplexities(scores: &Scores) -> Option<(Perplexity, Perplexity)> {
    scores.ptxc.perplexity().zip(scores.pytorch.perplexity())
}

/// The running perplexities after `part`.
fn progress(part: &Path, scores: &Scores) {
    let Some((ptxc, pytorch)) = perplexities(scores) else { return };
    let name =
        part.file_name().map_or_else(String::new, |name| name.to_string_lossy().into_owned());
    let difference = ptxc.relative_to(pytorch);
    let line = format!("ptxc {ptxc}   PyTorch {pytorch}   difference {difference}");
    ui::stat(&name, &format!("{:>7} tokens   {line}", scores.ptxc.tokens()));
}

/// Reports the final perplexities; whether they are within `bound`.
fn report(scores: &Scores, bound: RelativeDifference) -> anyhow::Result<bool> {
    let Some((ptxc, pytorch)) = perplexities(scores) else {
        bail!("no tokens were scored");
    };
    let difference = ptxc.relative_to(pytorch);
    ui::stat("ptxc perplexity", &ptxc.to_string());
    ui::stat("PyTorch perplexity", &pytorch.to_string());
    ui::stat("Difference", &format!("{difference}, within {bound:#} either way to pass"));
    Ok(difference.within(bound))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::{BOUND, Scores, bound, only, report, same_tokens};
    use crate::commands::check_model::likelihood::{RelativeDifference, cached_log_probs};
    use ptxc_core::{Dim, HostTensor, Shape, TensorData};
    use ptxc_testkit::data::Precision;

    /// Scores of 1,000 tokens each, ptxc's every token at probability
    /// `1 / ptxc` and PyTorch's at `1 / pytorch`.
    fn scores_of(ptxc: f32, pytorch: f32) -> Scores {
        let uniform = |perplexity: f32| {
            let shape = Shape::new(vec![Dim::new(1000)]).unwrap();
            let values = vec![-perplexity.ln(); 1000];
            cached_log_probs(&HostTensor::new(shape, TensorData::F32(values)).unwrap()).unwrap()
        };
        let mut scores = Scores::default();
        scores.ptxc.add(&uniform(ptxc));
        scores.pytorch.add(&uniform(pytorch));
        scores
    }

    #[test]
    fn the_report_passes_within_half_a_percent_and_fails_beyond_it() {
        assert!(report(&scores_of(30.14, 30.0), BOUND).unwrap());
        assert!(report(&scores_of(29.86, 30.0), BOUND).unwrap());
        assert!(!report(&scores_of(30.16, 30.0), BOUND).unwrap());
    }

    #[test]
    fn a_model_may_stray_further_the_fewer_bits_its_weights_have() {
        let floats = [Precision::F32, Precision::F16, Precision::Bf16].map(bound);
        let int8_weights =
            [Precision::F32Int8, Precision::Bf16Int8, Precision::Bf16SmoothInt8].map(bound);

        assert_eq!(floats, [RelativeDifference::percent(0.5); 3]);
        assert_eq!(int8_weights, [RelativeDifference::percent(1.0); 3]);
        assert_eq!(bound(Precision::Bf16Int4), RelativeDifference::percent(5.0));
    }

    #[test]
    fn a_run_that_scored_no_tokens_is_an_error() {
        let error = report(&Scores::default(), BOUND).unwrap_err();

        assert_eq!(error.to_string(), "no tokens were scored");
    }

    #[test]
    fn a_model_has_exactly_one_tensor_of_logits() {
        let logits = HostTensor::vector(vec![1.0_f32].into());

        assert!(only(std::slice::from_ref(&logits), "logits").is_ok());
        let two = only(&[logits.clone(), logits], "logits").unwrap_err();
        assert_eq!(two.to_string(), "2 tensors of logits, where there is one");
    }

    #[test]
    fn scores_of_as_many_tokens_agree_and_of_fewer_fail() {
        let tokens = |count: usize| {
            let shape = Shape::new(vec![Dim::new(u64::try_from(count).unwrap())]).unwrap();
            let values = HostTensor::new(shape, TensorData::F32(vec![-1.0; count])).unwrap();
            cached_log_probs(&values).unwrap()
        };

        assert!(same_tokens(&tokens(3), &tokens(3)).is_ok());
        let error = same_tokens(&tokens(3), &tokens(2)).unwrap_err();
        assert_eq!(error.to_string(), "ptxc scored 3 tokens where PyTorch scored 2");
    }
}
