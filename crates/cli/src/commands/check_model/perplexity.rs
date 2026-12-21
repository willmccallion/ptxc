//! GPT-2's perplexity on WikiText-2's test split, against PyTorch's on the
//! same windows (D123).

use super::likelihood::{
    CrossEntropy, LogProb, Perplexity, RelativeDifference, cached_log_probs, next_token_log_probs,
};
use crate::ui;
use anyhow::{Context, bail};
use ptxc_core::HostTensor;
use ptxc_runtime::{Eager, Executor};
use ptxc_testkit::data::{Export, Precision, model};
use ptxc_testkit::reference::{TextWindows, Tool, inputs, reference};
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};

/// M6's bound: ptxc's perplexity within 0.5% of PyTorch's.
const BOUND: RelativeDifference = RelativeDifference::percent(0.5);

/// 4 windows a part: a batch whose logits, 823 MB in f32, fit an 8 GB GPU
/// beside GPT-2's working memory.
const BATCH: NonZeroU64 = NonZeroU64::MIN.saturating_add(3);

/// The export checked, its ONNX file, and the windows it runs on.
struct Check {
    export: Export,
    model: PathBuf,
    windows: TextWindows,
}

/// ptxc's and PyTorch's cross-entropy over the windows scored so far.
#[derive(Default)]
struct Scores {
    ptxc: CrossEntropy,
    pytorch: CrossEntropy,
}

/// Whether GPT-2 in `precision` scores a perplexity within [`BOUND`] of
/// PyTorch's, scoring part by part as it goes.
pub(super) fn check(precision: Precision) -> anyhow::Result<bool> {
    let export = Export { model: "gpt2", precision };
    let check = Check { export, model: model(export)?, windows: TextWindows { batch: BATCH } };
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
    report(&scores)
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
    let expected = reference(Tool::PyTorchLogProbs(check.export), &check.model, part)?;
    let ours = next_token_log_probs(only(&outputs, "GPT-2's logits")?, only(&ids, "token ids")?)?;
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

/// Reports the final perplexities; whether they are within [`BOUND`].
fn report(scores: &Scores) -> anyhow::Result<bool> {
    let Some((ptxc, pytorch)) = perplexities(scores) else {
        bail!("no tokens were scored");
    };
    let difference = ptxc.relative_to(pytorch);
    ui::stat("ptxc perplexity", &ptxc.to_string());
    ui::stat("PyTorch perplexity", &pytorch.to_string());
    ui::stat("Difference", &format!("{difference}, within {BOUND:#} either way to pass"));
    Ok(difference.within(BOUND))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::{Scores, only, report, same_tokens};
    use crate::commands::check_model::likelihood::cached_log_probs;
    use ptxc_core::{Dim, HostTensor, Shape, TensorData};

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
        assert!(report(&scores_of(30.14, 30.0)).unwrap());
        assert!(report(&scores_of(29.86, 30.0)).unwrap());
        assert!(!report(&scores_of(30.16, 30.0)).unwrap());
    }

    #[test]
    fn a_run_that_scored_no_tokens_is_an_error() {
        let error = report(&Scores::default()).unwrap_err();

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
