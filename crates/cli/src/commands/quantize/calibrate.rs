//! Picking each activation's threshold: a min-max pass over the batches,
//! and for histogram methods a second pass binning the values over the
//! range the first found.

use super::observe::Observer;
use crate::args::Method;
use anyhow::Context;
use ptxc_quantize::{Calibrator, Entropy, LeastError, MinMax, Percentile, Threshold, Thresholds};
use std::path::PathBuf;

/// Each observed activation's threshold over every batch, by `method`.
pub(super) fn calibrate(
    observer: &Observer,
    batches: &[PathBuf],
    method: Method,
) -> anyhow::Result<Thresholds> {
    let count = observer.activations().len();
    let ranges = pass(observer, batches, vec![MinMax::default(); count])?;
    let thresholds = match method {
        Method::MinMax => ranges,
        Method::Percentile => {
            pass(observer, batches, ranges.into_iter().map(Percentile::new).collect())?
        }
        Method::Entropy => pass(observer, batches, ranges.into_iter().map(Entropy::new).collect())?,
        Method::Mse => pass(observer, batches, ranges.into_iter().map(LeastError::new).collect())?,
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
        let inputs = ptxc_testkit::reference::inputs(batch)
            .with_context(|| format!("reading {}", batch.display()))?;
        observer.observe(&inputs, &mut calibrators)?;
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
