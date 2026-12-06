//! Measured records as a training set, and how well a model ranks them.

use crate::to_f64;
use ptxc_core::Microseconds;
use ptxc_loop::LoweredKernel;
use std::cmp::Ordering;

/// A kernel and the latency measured for it.
#[derive(Clone, Debug)]
pub struct MeasuredRecord {
    /// The kernel.
    pub kernel: LoweredKernel,
    /// Its measured latency.
    pub latency: Microseconds,
}

/// Kendall's τ-b between `predicted` and `measured`, paired by position.
///
/// 1 where they order every pair alike, -1 where every pair oppositely,
/// ties in either counted as neither. None for fewer than two pairs, or
/// where every value of either is tied.
pub fn kendall_tau(predicted: &[f64], measured: &[f64]) -> Option<f64> {
    let pairs: Vec<(f64, f64)> = predicted.iter().copied().zip(measured.iter().copied()).collect();
    let (mut concordant, mut discordant) = (0_u64, 0_u64);
    let (mut tied_predicted, mut tied_measured) = (0_u64, 0_u64);
    for (at, &(predicted_here, measured_here)) in pairs.iter().enumerate() {
        for &(predicted_before, measured_before) in &pairs[..at] {
            let predicted_order = predicted_here.total_cmp(&predicted_before);
            let measured_order = measured_here.total_cmp(&measured_before);
            match (predicted_order, measured_order) {
                (Ordering::Equal, Ordering::Equal) => {}
                (Ordering::Equal, _) => tied_predicted += 1,
                (_, Ordering::Equal) => tied_measured += 1,
                (predicted, measured) if predicted == measured => concordant += 1,
                _ => discordant += 1,
            }
        }
    }
    let ordered = to_f64(concordant + discordant);
    let denominator =
        ((ordered + to_f64(tied_predicted)) * (ordered + to_f64(tied_measured))).sqrt();
    (denominator > 0.0).then(|| (to_f64(concordant) - to_f64(discordant)) / denominator)
}

#[cfg(test)]
mod tests {
    use super::kendall_tau;

    #[test]
    fn tau_is_one_for_the_same_order_and_minus_one_for_the_reverse() {
        let measured = [1.0, 2.0, 3.0, 4.0];

        assert_eq!(kendall_tau(&[10.0, 20.0, 30.0, 40.0], &measured), Some(1.0));
        assert_eq!(kendall_tau(&[4.0, 3.0, 2.0, 1.0], &measured), Some(-1.0));
    }

    #[test]
    fn tau_counts_concordant_less_discordant_pairs_over_the_untied() {
        // Pairs: (1,2) concordant, (1,3) concordant, (2,3) discordant.
        let tau = kendall_tau(&[1.0, 3.0, 2.0], &[1.0, 2.0, 3.0]).unwrap();

        assert!((tau - 1.0 / 3.0).abs() < 1e-12, "{tau}");
    }

    #[test]
    fn ties_shrink_tau_and_all_ties_leave_none() {
        // Pairs: (1,2) concordant, (1,3) concordant, (2,3) tied in the
        // prediction: tau-b = 2 / sqrt(2 * 3).
        let tau = kendall_tau(&[1.0, 2.0, 2.0], &[1.0, 2.0, 3.0]).unwrap();

        assert!((tau - 2.0 / 6.0_f64.sqrt()).abs() < 1e-12, "{tau}");
        assert_eq!(kendall_tau(&[5.0, 5.0], &[1.0, 2.0]), None);
        assert_eq!(kendall_tau(&[1.0], &[1.0]), None);
    }

    #[test]
    fn a_tie_in_the_measurements_alone_shrinks_tau_alike() {
        // Pairs: (1,2) tied in the measurements, (1,3) and (2,3) concordant.
        let tau = kendall_tau(&[1.0, 2.0, 3.0], &[1.0, 1.0, 2.0]).unwrap();

        assert!((tau - 2.0 / 6.0_f64.sqrt()).abs() < 1e-12, "{tau}");
    }

    #[test]
    fn a_pair_tied_in_both_counts_in_neither() {
        assert_eq!(kendall_tau(&[1.0, 1.0, 2.0], &[1.0, 1.0, 2.0]), Some(1.0));
    }
}
