//! A histogram of an activation's magnitudes over a range fixed in
//! advance, the statistic percentile, entropy and least-error calibration
//! read.

use crate::threshold::Threshold;
use ptxc_core::convert::{count_to_f64, truncate};

/// The largest level of a symmetric int8 grid.
const LARGEST_LEVEL: f64 = 127.0;

/// How many bins a histogram has.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct BinCount(usize);

impl BinCount {
    /// `count` bins, at least one.
    pub(crate) const fn new(count: usize) -> Self {
        Self(if count == 0 { 1 } else { count })
    }

    pub(crate) const fn get(self) -> usize {
        self.0
    }
}

/// Counts of magnitudes in equal bins spanning `[0, range]`, the last bin
/// closed, as NumPy's `histogram` bins them.
#[derive(Clone, Debug)]
pub(crate) struct Histogram {
    range: Threshold,
    counts: Vec<usize>,
}

impl Histogram {
    /// An empty histogram of `bins` over `[0, range]`.
    pub(crate) fn new(range: Threshold, bins: BinCount) -> Self {
        Self { range, counts: vec![0; bins.get()] }
    }

    /// Counts each value's magnitude; NaNs are skipped, and magnitudes past
    /// the range, which a range from all the data never leaves, fall in the
    /// last bin.
    pub(crate) fn observe(&mut self, values: &[f32]) {
        let last = self.counts.len() - 1;
        let per_unit = count_to_f64(self.counts.len()) / f64::from(self.range.get());
        for value in values.iter().filter(|value| !value.is_nan()) {
            let position = f64::from(value.abs()) * per_unit;
            let bin = usize::try_from(truncate(position)).map_or(last, |bin| bin.min(last));
            self.counts[bin] += 1;
        }
    }

    pub(crate) fn counts(&self) -> &[usize] {
        &self.counts
    }

    /// The lower edge of `bin`, or the range for the end of the last bin.
    pub(crate) fn edge(&self, bin: usize) -> Threshold {
        self.range.times(count_to_f64(bin) / count_to_f64(self.counts.len()))
    }

    /// The squared error of quantizing every magnitude counted to the
    /// symmetric int8 grid of `threshold`, each taken at its bin's centre:
    /// the rounding of those on the grid and the clipping of those past it.
    pub(crate) fn squared_error(&self, threshold: Threshold) -> f64 {
        let width = f64::from(self.range.get()) / count_to_f64(self.counts.len());
        let step = f64::from(threshold.int8_scale().get());
        self.counts
            .iter()
            .enumerate()
            .map(|(bin, &count)| {
                let centre = (count_to_f64(bin) + 0.5) * width;
                let level = (centre / step).round_ties_even().min(LARGEST_LEVEL);
                count_to_f64(count) * level.mul_add(-step, centre).powi(2)
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::{BinCount, Histogram};
    use crate::threshold::Threshold;

    #[test]
    fn squared_error_rounds_and_clips_each_bin_s_centre() {
        // Two bins over [0, 254], centred on 63.5 and 190.5; the grid of 127
        // has steps of one.
        let threshold = |magnitude| Threshold::new(magnitude).unwrap();
        let mut histogram = Histogram::new(threshold(254.0), BinCount::new(2));

        histogram.observe(&[10.0, -200.0, 150.0]);

        // 63.5 rounds to 64, and both 190.5s clip to 127: 0.5² + 2 · 63.5².
        assert_eq!(histogram.squared_error(threshold(127.0)), 8064.75);
    }
}
