//! Picking each activation's threshold: a min-max pass over the batches,
//! and for histogram methods a second pass binning the values over the
//! range the first found.

use super::observe::{Observer, read_batch};
use crate::args::ThresholdMethod;
use anyhow::Context;
use ptxc_quantize::{Calibrator, Entropy, LeastError, MinMax, Percentile, Threshold, Thresholds};
use std::path::PathBuf;

/// Each observed activation's threshold over every batch, by `method`.
pub(super) fn calibrate(
    observer: &Observer,
    batches: &[PathBuf],
    method: ThresholdMethod,
) -> anyhow::Result<Thresholds> {
    let count = observer.activations().len();
    let ranges = pass(observer, batches, vec![MinMax::default(); count])?;
    let thresholds = match method {
        ThresholdMethod::MinMax => ranges,
        ThresholdMethod::Percentile => {
            pass(observer, batches, ranges.into_iter().map(Percentile::new).collect())?
        }
        ThresholdMethod::Entropy => {
            pass(observer, batches, ranges.into_iter().map(Entropy::new).collect())?
        }
        ThresholdMethod::Mse => {
            pass(observer, batches, ranges.into_iter().map(LeastError::new).collect())?
        }
    };
    Ok(observer.activations().iter().cloned().zip(thresholds).collect())
}

/// Every batch observed into `calibrators`, one per activation, and the
/// thresholds they then pick.
fn pass<C: Calibrator>(
    observer: &Observer,
    batches: &[PathBuf],
    mut calibrators: Vec<C>,
) -> anyhow::Result<Vec<Threshold>> {
    for batch in batches {
        observer.observe(&read_batch(batch)?, &mut calibrators)?;
    }
    observer
        .activations()
        .iter()
        .zip(&calibrators)
        .map(|(name, calibrator)| {
            calibrator
                .threshold()
                .with_context(|| format!("{} took non-finite values", name.as_str()))
        })
        .collect()
}
