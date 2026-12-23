use ptxc_quantize::{Calibrator, MinMax, Percentile, Threshold};

#[test]
fn a_threshold_scales_its_magnitude_over_127_steps() {
    let threshold = Threshold::new(12.7).unwrap();

    assert_eq!(threshold.int8_scale().get(), 0.1);
}

#[test]
fn a_zero_threshold_gets_a_scale_of_one() {
    assert_eq!(Threshold::new(0.0).unwrap().int8_scale().get(), 1.0);
}

#[test]
fn a_negative_or_non_finite_magnitude_is_no_threshold() {
    for magnitude in [-1.0, f32::INFINITY, f32::NAN] {
        assert_eq!(Threshold::new(magnitude), None, "{magnitude}");
    }
}

#[test]
fn min_max_picks_the_largest_magnitude_over_every_batch() {
    let mut calibrator = MinMax::default();

    calibrator.observe(&[1.0, -3.0]);
    calibrator.observe(&[2.0]);

    assert_eq!(calibrator.threshold(), Threshold::new(3.0));
}

#[test]
fn min_max_skips_nans() {
    let mut calibrator = MinMax::default();

    calibrator.observe(&[f32::NAN, -0.5, f32::NAN]);

    assert_eq!(calibrator.threshold(), Threshold::new(0.5));
}

#[test]
fn min_max_that_saw_an_infinity_has_no_threshold() {
    let mut calibrator = MinMax::default();

    calibrator.observe(&[1.0, f32::NEG_INFINITY]);

    assert_eq!(calibrator.threshold(), None);
}

#[test]
fn min_max_that_saw_nothing_has_a_zero_threshold() {
    assert_eq!(MinMax::default().threshold(), Threshold::new(0.0));
}

#[test]
fn the_smallest_normal_scale_is_kept_and_any_below_becomes_one() {
    let smallest = f32::MIN_POSITIVE * 127.0;
    let below = Threshold::new(smallest / 2.0).unwrap();

    assert_eq!(Threshold::new(smallest).unwrap().int8_scale().get(), f32::MIN_POSITIVE);
    assert_eq!(below.int8_scale().get(), 1.0);
}

/// A percentile calibrator over `[0, 1000]` that saw `ones` values of one
/// and `outliers` of minus 1000.
fn percentile_of(ones: usize, outliers: usize) -> Option<Threshold> {
    let mut calibrator = Percentile::new(Threshold::new(1000.0).unwrap());
    calibrator.observe(&vec![1.0; ones]);
    calibrator.observe(&vec![-1000.0; outliers]);
    calibrator.threshold()
}

#[test]
fn percentile_clips_one_outlier_in_100000_to_the_bin_below_it() {
    // 99,999 ones are 99.999%: one lies in bin 2 of 2048, from 1000 * 2 / 2048.
    assert_eq!(percentile_of(99_999, 1), Threshold::new(0.976_562_5));
}

#[test]
fn percentile_keeps_outliers_more_than_one_in_100000() {
    assert_eq!(percentile_of(99_998, 2), Threshold::new(1000.0 * 2047.0 / 2048.0));
}

#[test]
fn percentile_skips_nans() {
    let mut calibrator = Percentile::new(Threshold::new(1000.0).unwrap());

    calibrator.observe(&[f32::NAN; 10]);
    calibrator.observe(&[-1000.0]);

    assert_eq!(calibrator.threshold(), Threshold::new(1000.0 * 2047.0 / 2048.0));
}

#[test]
fn percentile_over_a_zero_range_or_no_values_is_zero() {
    let mut zeros = Percentile::new(Threshold::new(0.0).unwrap());
    zeros.observe(&[0.0, -0.0]);

    assert_eq!(zeros.threshold(), Threshold::new(0.0));
    assert_eq!(Percentile::new(Threshold::new(5.0).unwrap()).threshold(), Threshold::new(0.0));
}
