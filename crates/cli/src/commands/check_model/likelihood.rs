//! A language model's likelihood of a text: the log-probability its logits
//! give each next token, and the perplexity those make (D123).

use ptxc_core::float::{Bf16, F16};
use ptxc_core::{DType, HostTensor, TensorData};
use std::fmt;
use std::num::NonZeroUsize;
use std::thread;

/// The natural log of the probability a model gives a token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LogProb(f64);

/// The negative log-probabilities summed over the tokens scored so far.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct CrossEntropy {
    nats: f64,
    tokens: u64,
}

impl CrossEntropy {
    /// Adds each of `log_probs`.
    pub(crate) fn add(&mut self, log_probs: &[LogProb]) {
        for log_prob in log_probs {
            self.nats -= log_prob.0;
            self.tokens += 1;
        }
    }

    /// How many tokens have been scored.
    pub(crate) const fn tokens(self) -> u64 {
        self.tokens
    }

    /// The exponential of the mean negative log-probability, if any token
    /// has been scored.
    pub(crate) fn perplexity(self) -> Option<Perplexity> {
        // Through u32, which f64 holds exactly: a text's tokens number fewer.
        let tokens = u32::try_from(self.tokens).map(f64::from).ok()?;
        (self.tokens > 0).then(|| Perplexity((self.nats / tokens).exp()))
    }
}

/// How many tokens, on average, a model's predictions are as unsure as a
/// uniform choice among.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub(crate) struct Perplexity(f64);

impl Perplexity {
    /// How far `self` is from `reference`, as a fraction of it.
    pub(crate) fn relative_to(self, reference: Self) -> RelativeDifference {
        RelativeDifference(self.0 / reference.0 - 1.0)
    }
}

impl fmt::Display for Perplexity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.4}", self.0)
    }
}

/// A difference as a fraction of the value it is measured against.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub(crate) struct RelativeDifference(f64);

impl RelativeDifference {
    /// The difference `percent` per cent.
    pub(crate) const fn percent(percent: f64) -> Self {
        Self(percent / 100.0)
    }

    /// Whether the difference, either way, is at most `bound`; a NaN never
    /// is.
    pub(crate) fn within(self, bound: Self) -> bool {
        self.0.abs() <= bound.0
    }
}

/// Signed, as `+0.006%`; with `{:#}`, its size alone, as a bound reads.
impl fmt::Display for RelativeDifference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let percent = self.0 * 100.0;
        if f.alternate() { write!(f, "{:.1}%", percent.abs()) } else { write!(f, "{percent:+.3}%") }
    }
}

/// Why log-probabilities cannot be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum LikelihoodError {
    /// The logits are not `[windows, tokens, vocabulary]`, or the token ids
    /// not `[windows, tokens]` of the same windows and tokens.
    Shapes {
        /// The logits' extents.
        logits: Vec<u64>,
        /// The token ids' extents.
        ids: Vec<u64>,
    },
    /// The logits or log-probabilities are not floats.
    NotFloat(DType),
    /// The token ids are not `i64`.
    NotTokens(DType),
    /// A token id is outside the vocabulary.
    NotAToken {
        /// The id.
        id: i64,
        /// The vocabulary's size.
        vocabulary: usize,
    },
}

impl fmt::Display for LikelihoodError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shapes { logits, ids } => {
                write!(f, "logits of extents {logits:?} do not score token ids of extents {ids:?}")
            }
            Self::NotFloat(dtype) => write!(f, "values of type {dtype:?} are not floats"),
            Self::NotTokens(dtype) => write!(f, "token ids of type {dtype:?} are not i64"),
            Self::NotAToken { id, vocabulary } => {
                write!(f, "token id {id} is outside the vocabulary of {vocabulary}")
            }
        }
    }
}

impl std::error::Error for LikelihoodError {}

/// The log-probability `logits`, `[windows, tokens, vocabulary]`, give each
/// window's every next token in `ids`, `[windows, tokens]`: the last token
/// of each window has none. Each row's log-softmax is taken in f64.
pub(crate) fn next_token_log_probs(
    logits: &HostTensor,
    ids: &HostTensor,
) -> Result<Vec<LogProb>, LikelihoodError> {
    let TensorData::I64(tokens) = ids.data() else {
        return Err(LikelihoodError::NotTokens(ids.dtype()));
    };
    let (length, vocabulary) = window_extents(logits, ids)?;
    match logits.data() {
        TensorData::F32(values) => scored(values, tokens, (length, vocabulary), f64::from),
        TensorData::F16(values) => scored(values, tokens, (length, vocabulary), F16::to_f64),
        TensorData::Bf16(values) => {
            scored(values, tokens, (length, vocabulary), |value: Bf16| f64::from(value.to_f32()))
        }
        other => Err(LikelihoodError::NotFloat(other.dtype())),
    }
}

/// The log-probabilities a reference caches, one per scored token.
pub(crate) fn cached_log_probs(cached: &HostTensor) -> Result<Vec<LogProb>, LikelihoodError> {
    let TensorData::F32(values) = cached.data() else {
        return Err(LikelihoodError::NotFloat(cached.dtype()));
    };
    Ok(values.iter().map(|&value| LogProb(f64::from(value))).collect())
}

/// The tokens of each window and the vocabulary's size, where `logits` and
/// `ids` agree on the windows and tokens.
fn window_extents(
    logits: &HostTensor,
    ids: &HostTensor,
) -> Result<(usize, usize), LikelihoodError> {
    let extents = |tensor: &HostTensor| -> Vec<u64> {
        tensor.shape().dims().iter().map(|dim| dim.get()).collect()
    };
    let (logits, ids) = (extents(logits), extents(ids));
    let agreed = match (logits.as_slice(), ids.as_slice()) {
        ([windows, length, vocabulary], [id_windows, id_length])
            if windows == id_windows && length == id_length =>
        {
            usize::try_from(*length).ok().zip(usize::try_from(*vocabulary).ok())
        }
        _ => None,
    };
    agreed
        .filter(|&(length, vocabulary)| length > 0 && vocabulary > 0)
        .ok_or(LikelihoodError::Shapes { logits, ids })
}

/// A token's logits and the token that follows it.
struct Prediction<'l, T> {
    logits: &'l [T],
    next: usize,
}

/// Each next token's log-probability from `logits`, rows of `vocabulary`
/// scores for each of a window's `length` tokens, widened by `widen`.
fn scored<T: Copy + Sync>(
    logits: &[T],
    tokens: &[i64],
    (length, vocabulary): (usize, usize),
    widen: impl Fn(T) -> f64 + Sync,
) -> Result<Vec<LogProb>, LikelihoodError> {
    let rows = logits.chunks_exact(vocabulary).enumerate();
    let predicting = rows.filter(|(position, _)| (position + 1) % length != 0);
    let predictions = predicting
        .map(|(position, logits)| {
            let id = tokens[position + 1];
            let next = usize::try_from(id)
                .ok()
                .filter(|&next| next < vocabulary)
                .ok_or(LikelihoodError::NotAToken { id, vocabulary })?;
            Ok(Prediction { logits, next })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(log_probs(&predictions, &widen))
}

/// Each of `predictions`' log-probability, in their order, on as many
/// threads as the machine runs at once.
fn log_probs<T: Copy + Sync>(
    predictions: &[Prediction<'_, T>],
    widen: &(impl Fn(T) -> f64 + Sync),
) -> Vec<LogProb> {
    let threads = thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let share = predictions.len().div_ceil(threads).max(1);
    let mut log_probs = vec![LogProb(0.0); predictions.len()];
    thread::scope(|scope| {
        for (predictions, log_probs) in predictions.chunks(share).zip(log_probs.chunks_mut(share)) {
            let _ = scope.spawn(move || {
                for (prediction, log_prob) in predictions.iter().zip(log_probs) {
                    *log_prob = log_softmax_at(prediction.logits, prediction.next, widen);
                }
            });
        }
    });
    log_probs
}

/// `row`'s log-softmax at `target`, in f64, its maximum subtracted first so
/// no exponential overflows.
fn log_softmax_at<T: Copy>(row: &[T], target: usize, widen: &impl Fn(T) -> f64) -> LogProb {
    let max = row.iter().map(|&value| widen(value)).fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = row.iter().map(|&value| (widen(value) - max).exp()).sum();
    LogProb(widen(row[target]) - max - sum.ln())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

    use super::{
        CrossEntropy, LikelihoodError, LogProb, RelativeDifference, cached_log_probs,
        next_token_log_probs,
    };
    use ptxc_core::float::{Bf16, F16};
    use ptxc_core::{DType, Dim, HostTensor, Shape, TensorData};

    fn tensor(dims: &[u64], data: TensorData) -> HostTensor {
        let shape = Shape::new(dims.iter().map(|&dim| Dim::new(dim)).collect()).unwrap();
        HostTensor::new(shape, data).unwrap()
    }

    /// One window of three tokens over a vocabulary of two, where each
    /// position's logits favour token 1 by `ln 3`.
    fn favouring_one() -> (Vec<f32>, HostTensor) {
        let favour = 3.0_f32.ln();
        let logits = [0.0, favour].repeat(3);
        (logits, tensor(&[1, 3], TensorData::I64(vec![0, 1, 0])))
    }

    fn values(log_probs: &[LogProb]) -> Vec<f64> {
        log_probs.iter().map(|log_prob| log_prob.0).collect()
    }

    fn assert_close(actual: &[f64], expected: &[f64], tolerance: f64) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() <= tolerance, "{actual} != {expected}");
        }
    }

    #[test]
    fn each_token_but_the_last_of_a_window_predicts_the_next() {
        let (logits, ids) = favouring_one();
        let logits = tensor(&[1, 3, 2], TensorData::F32(logits));

        let log_probs = next_token_log_probs(&logits, &ids).unwrap();

        assert_close(&values(&log_probs), &[0.75_f64.ln(), 0.25_f64.ln()], 1e-7);
    }

    #[test]
    fn half_precision_logits_are_widened_before_the_log_softmax() {
        let (logits, ids) = favouring_one();
        let f16s = logits.iter().map(|&value| F16::from_f32(value)).collect();
        let bf16s = logits.iter().map(|&value| Bf16::from_f32(value)).collect();

        for (halves, tolerance) in [(TensorData::F16(f16s), 1e-3), (TensorData::Bf16(bf16s), 1e-2)]
        {
            let log_probs = next_token_log_probs(&tensor(&[1, 3, 2], halves), &ids).unwrap();

            assert_close(&values(&log_probs), &[0.75_f64.ln(), 0.25_f64.ln()], tolerance);
        }
    }

    #[test]
    fn large_logits_do_not_overflow_the_exponentials() {
        let logits = tensor(&[1, 2, 2], TensorData::F32(vec![1000.0, 1000.0, 0.0, 0.0]));
        let ids = tensor(&[1, 2], TensorData::I64(vec![0, 1]));

        let log_probs = next_token_log_probs(&logits, &ids).unwrap();

        assert_close(&values(&log_probs), &[0.5_f64.ln()], 1e-12);
    }

    /// Position `n` favours token 1, the one that follows, by `ln(n + 1)`.
    #[test]
    fn a_long_window_is_scored_in_the_order_of_its_tokens() {
        let favour = |position: u16| f32::from(position + 1).ln();
        let logits = (0..1000).flat_map(|position| [0.0, favour(position)]).collect();
        let logits = tensor(&[1, 1000, 2], TensorData::F32(logits));
        let ids = tensor(&[1, 1000], TensorData::I64(vec![1; 1000]));

        let log_probs = next_token_log_probs(&logits, &ids).unwrap();

        let odds = (1..1000_u16).map(f64::from);
        let expected: Vec<f64> = odds.map(|odds| (odds / (odds + 1.0)).ln()).collect();
        assert_close(&values(&log_probs), &expected, 1e-6);
    }

    #[test]
    fn a_window_of_one_token_predicts_none() {
        let logits = tensor(&[1, 1, 2], TensorData::F32(vec![0.0; 2]));
        let ids = tensor(&[1, 1], TensorData::I64(vec![0]));

        assert_eq!(next_token_log_probs(&logits, &ids), Ok(Vec::new()));
    }

    #[test]
    fn windows_are_scored_apart() {
        let logits = tensor(&[2, 2, 2], TensorData::F32(vec![0.0; 8]));
        let ids = tensor(&[2, 2], TensorData::I64(vec![0, 1, 1, 0]));

        let log_probs = next_token_log_probs(&logits, &ids).unwrap();

        assert_eq!(log_probs.len(), 2);
    }

    #[test]
    fn logits_of_other_windows_than_the_ids_are_refused() {
        let logits = tensor(&[2, 3, 2], TensorData::F32(vec![0.0; 12]));
        let ids = tensor(&[1, 3], TensorData::I64(vec![0; 3]));

        let error = next_token_log_probs(&logits, &ids).unwrap_err();

        assert_eq!(error, LikelihoodError::Shapes { logits: vec![2, 3, 2], ids: vec![1, 3] });
    }

    #[test]
    fn windows_of_no_tokens_or_a_vocabulary_of_none_are_refused() {
        for (logits, ids) in [([1, 0, 2], [1, 0]), ([1, 2, 0], [1, 2])] {
            let logits = tensor(&logits, TensorData::F32(Vec::new()));
            let tokens = usize::try_from(ids[1]).unwrap();
            let ids = tensor(&ids, TensorData::I64(vec![0; tokens]));

            let error = next_token_log_probs(&logits, &ids).unwrap_err();

            assert!(matches!(error, LikelihoodError::Shapes { .. }), "{error}");
        }
    }

    #[test]
    fn errors_say_what_could_not_be_scored() {
        let errors = [
            LikelihoodError::Shapes { logits: vec![1, 2, 3], ids: vec![2, 2] },
            LikelihoodError::NotFloat(DType::I32),
            LikelihoodError::NotTokens(DType::F32),
            LikelihoodError::NotAToken { id: 7, vocabulary: 5 },
        ];

        let messages: Vec<String> = errors.iter().map(ToString::to_string).collect();

        assert_eq!(
            messages,
            [
                "logits of extents [1, 2, 3] do not score token ids of extents [2, 2]",
                "values of type I32 are not floats",
                "token ids of type F32 are not i64",
                "token id 7 is outside the vocabulary of 5",
            ]
        );
    }

    #[test]
    fn a_perplexity_reads_to_four_places() {
        let scored = cached_log_probs(&tensor(&[2], TensorData::F32(vec![-1.0, -1.0]))).unwrap();
        let mut entropy = CrossEntropy::default();
        entropy.add(&scored);

        assert_eq!(entropy.perplexity().unwrap().to_string(), "2.7183");
    }

    #[test]
    fn a_token_outside_the_vocabulary_is_refused() {
        let logits = tensor(&[1, 2, 2], TensorData::F32(vec![0.0; 4]));
        let ids = tensor(&[1, 2], TensorData::I64(vec![0, 2]));

        let error = next_token_log_probs(&logits, &ids).unwrap_err();

        assert_eq!(error, LikelihoodError::NotAToken { id: 2, vocabulary: 2 });
    }

    #[test]
    fn ids_that_are_not_i64_are_refused() {
        let logits = tensor(&[1, 2, 2], TensorData::F32(vec![0.0; 4]));
        let ids = tensor(&[1, 2], TensorData::I32(vec![0, 1]));

        let error = next_token_log_probs(&logits, &ids).unwrap_err();

        assert_eq!(error, LikelihoodError::NotTokens(ptxc_core::DType::I32));
    }

    #[test]
    fn perplexity_is_the_exponential_of_the_mean_cross_entropy() {
        let cached = tensor(&[1, 2], TensorData::F32(vec![0.25_f32.ln(), 0.25_f32.ln()]));
        let mut entropy = CrossEntropy::default();

        entropy.add(&cached_log_probs(&cached).unwrap());

        let perplexity = entropy.perplexity().unwrap();
        assert_eq!(entropy.tokens(), 2);
        assert_close(&[perplexity.0], &[4.0], 1e-6);
    }

    #[test]
    fn nothing_scored_has_no_perplexity() {
        assert_eq!(CrossEntropy::default().perplexity(), None);
    }

    #[test]
    fn a_difference_is_within_its_bound_either_way_and_a_nan_never_is() {
        let bound = RelativeDifference::percent(0.5);
        let (low, high) = (super::Perplexity(99.6), super::Perplexity(100.6));
        let reference = super::Perplexity(100.0);

        assert!(low.relative_to(reference).within(bound));
        assert!(!high.relative_to(reference).within(bound));
        assert!(!super::Perplexity(f64::NAN).relative_to(reference).within(bound));
    }

    #[test]
    fn a_difference_reads_signed_and_a_bound_by_its_size() {
        let difference = super::Perplexity(29.9613).relative_to(super::Perplexity(29.9595));

        assert_eq!(difference.to_string(), "+0.006%");
        assert_eq!(format!("{:#}", RelativeDifference::percent(0.5)), "0.5%");
    }
}
