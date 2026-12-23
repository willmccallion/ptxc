//! Entropy calibration, as TensorRT's: of the thresholds that clip an
//! activation's histogram of magnitudes, the one whose int8 quantization
//! loses the least information, measured as the KL divergence of the
//! quantized distribution from the clipped one. The arithmetic follows
//! NVIDIA's reference, ModelOpt's `_compute_amax_entropy`.
//!
//! Divergence counts how many values a clip moves, not how far, so it
//! discards the few large values layer norms give a transformer. A clip
//! that errs more than the whole range would is not taken.

use crate::calibrator::Calibrator;
use crate::histogram::{BinCount, Histogram};
use crate::threshold::Threshold;
use ptxc_core::convert::count_to_f64;

/// TensorRT's bins of magnitudes.
const BINS: BinCount = BinCount::new(2048);

/// The levels a symmetric int8 grid gives each sign: the candidate
/// distributions are squeezed into this many, and the smallest clip tried
/// keeps this many bins.
const LEVELS: usize = 128;

/// The magnitudes of an activation in 2048 bins over its range.
#[derive(Clone, Debug)]
pub struct Entropy {
    histogram: Histogram,
}

impl Entropy {
    /// An entropy calibrator for an activation whose magnitudes reach
    /// `range`, its min-max threshold.
    ///
    // NOTE: ONNX Runtime's `quantize_static` gives its entropy calibrator
    // 128 bins and 128 levels, which leave one candidate, the whole range,
    // so it calibrates as min-max does; ptxc follows TensorRT's 2048 bins.
    pub fn new(range: Threshold) -> Self {
        Self { histogram: Histogram::new(range, BINS) }
    }
}

impl Calibrator for Entropy {
    fn observe(&mut self, values: &[f32]) {
        self.histogram.observe(values);
    }

    /// The upper edge of the clip of least divergence, the larger clip
    /// where two tie; the range if nothing was observed, as every clip then
    /// diverges by nothing.
    // NOTE: ModelOpt takes the clip whatever it costs. ptxc keeps the range
    // where the clip's squared error is the larger: BERT-base on SST-2
    // loses ten points to such clips (D157).
    fn threshold(&self) -> Option<Threshold> {
        let mut bins: Vec<f64> =
            self.histogram.counts().iter().map(|&count| count_to_f64(count)).collect();
        // As ModelOpt does, so the zeros a ReLU makes do not swamp the rest.
        bins[0] = bins.get(1).copied().unwrap_or(bins[0]);
        let mut best = (f64::INFINITY, bins.len());
        for clip in LEVELS.min(bins.len())..=bins.len() {
            let divergence = divergence(&bins, clip);
            if divergence <= best.0 {
                best = (divergence, clip);
            }
        }
        let (clip, range) = (self.histogram.edge(best.1), self.histogram.edge(bins.len()));
        let is_nearer = self.histogram.squared_error(clip) <= self.histogram.squared_error(range);
        Some(if is_nearer { clip } else { range })
    }
}

/// The KL divergence of the histogram clipped to its first `clip` bins,
/// quantized to `LEVELS` levels, from the clipped histogram, whose last bin
/// takes every count past the clip.
fn divergence(bins: &[f64], clip: usize) -> f64 {
    let mut reference = bins[..clip].to_vec();
    reference[clip - 1] += bins[clip..].iter().sum::<f64>();
    kl_divergence(&reference, &quantized(&bins[..clip]))
}

/// `clipped` squeezed into `LEVELS` levels of equal width and expanded back,
/// each level's count shared among its nonzero bins; empty bins stay empty.
fn quantized(clipped: &[f64]) -> Vec<f64> {
    let level_of = |bin: usize| bin * LEVELS / clipped.len();
    let mut sums = [0.0; LEVELS];
    let mut nonzero = [0_usize; LEVELS];
    for (bin, &count) in clipped.iter().enumerate().filter(|&(_, &count)| count != 0.0) {
        sums[level_of(bin)] += count;
        nonzero[level_of(bin)] += 1;
    }
    clipped
        .iter()
        .enumerate()
        .map(|(bin, &count)| {
            let level = level_of(bin);
            if count == 0.0 { 0.0 } else { sums[level] / count_to_f64(nonzero[level]) }
        })
        .collect()
}

/// `KL(p ‖ q)` of the two histograms, each normalised, as SciPy's
/// `entropy(p, q)`: infinite where `q` is empty and `p` is not.
fn kl_divergence(p: &[f64], q: &[f64]) -> f64 {
    let (p_total, q_total) = (p.iter().sum::<f64>(), q.iter().sum::<f64>());
    p.iter()
        .zip(q)
        .filter(|&(&p, _)| p > 0.0)
        .map(|(&p, &q)| {
            let (p, q) = (p / p_total, q / q_total);
            p * (p / q).ln()
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::kl_divergence;

    #[test]
    fn kl_divergence_is_scipys_entropy_of_the_normalised_histograms() {
        // scipy.stats.entropy([1, 2, 3], [3, 2, 1]) = ln(3) / 3.
        let divergence = kl_divergence(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]);

        assert!((divergence - 3.0_f64.ln() / 3.0).abs() < 1e-12, "{divergence}");
    }

    #[test]
    fn kl_divergence_normalises_each_histogram_by_its_own_total() {
        let scaled = kl_divergence(&[20.0, 40.0, 60.0], &[3.0, 2.0, 1.0]);

        assert!((scaled - 3.0_f64.ln() / 3.0).abs() < 1e-12, "{scaled}");
    }

    #[test]
    fn kl_divergence_is_infinite_where_q_is_empty_and_p_is_not() {
        assert_eq!(kl_divergence(&[1.0, 1.0], &[1.0, 0.0]), f64::INFINITY);
        assert_eq!(kl_divergence(&[1.0, 0.0], &[1.0, 1.0]), 2.0_f64.ln());
    }
}
