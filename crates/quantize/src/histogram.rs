//! A histogram of an activation's magnitudes over a range fixed in
//! advance, the statistic percentile and entropy calibration read.

use crate::threshold::Threshold;
use ptxc_core::convert::{count_to_f64, truncate};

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
}
