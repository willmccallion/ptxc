use ptxc_core::{
    Affine, Axis, BlockMaps, BlockSize, DType, Dim, Granularity, QuantDType, QuantError,
    QuantParams, Rank, Scale, Shape, ZeroPoint,
};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

const fn affine(zero_point: i32) -> Affine {
    Affine { scale: Scale::new(0.5), zero_point: ZeroPoint::new(zero_point) }
}

fn per_tensor(dtype: QuantDType, zero_point: i32) -> Result<QuantParams, QuantError> {
    QuantParams::new(dtype, Granularity::PerTensor(affine(zero_point)))
}

const fn out_of_range(dtype: QuantDType, zero_point: i32) -> QuantError {
    QuantError::ZeroPointOutOfRange { zero_point: ZeroPoint::new(zero_point), dtype }
}

#[test]
fn zero_points_at_the_ends_of_each_integer_range_are_accepted() {
    let bounds = [
        (QuantDType::I4, -8, 7),
        (QuantDType::I8, -128, 127),
        (QuantDType::U8, 0, 255),
        (QuantDType::I32, i32::MIN, i32::MAX),
    ];

    for (dtype, low, high) in bounds {
        assert!(per_tensor(dtype, low).is_ok(), "{dtype:?} {low}");
        assert!(per_tensor(dtype, high).is_ok(), "{dtype:?} {high}");
    }
}

#[test]
fn zero_points_just_outside_each_integer_range_are_rejected() {
    let outside = [
        (QuantDType::I4, -9),
        (QuantDType::I4, 8),
        (QuantDType::I8, -129),
        (QuantDType::I8, 128),
        (QuantDType::U8, -1),
        (QuantDType::U8, 256),
    ];

    for (dtype, zero_point) in outside {
        assert_eq!(per_tensor(dtype, zero_point), Err(out_of_range(dtype, zero_point)));
    }
}

#[test]
fn fp8_accepts_only_a_zero_zero_point() {
    for dtype in [QuantDType::F8E4M3Fn, QuantDType::F8E5M2] {
        assert!(per_tensor(dtype, 0).is_ok());
        assert_eq!(per_tensor(dtype, 1), Err(out_of_range(dtype, 1)));
        assert_eq!(per_tensor(dtype, -1), Err(out_of_range(dtype, -1)));
    }
}

#[test]
fn per_axis_rejects_any_out_of_range_zero_point() {
    let axis = Axis::from_signed(0, Rank::new(2)).unwrap();
    let maps = vec![affine(0), affine(300), affine(5)];

    let error = QuantParams::new(QuantDType::U8, Granularity::PerAxis { axis, maps }).unwrap_err();

    assert_eq!(error, out_of_range(QuantDType::U8, 300));
}

#[test]
fn per_axis_keeps_its_maps_in_order() {
    let axis = Axis::from_signed(-1, Rank::new(2)).unwrap();
    let granularity = Granularity::PerAxis { axis, maps: vec![affine(1), affine(2)] };

    let params = QuantParams::new(QuantDType::I8, granularity.clone()).unwrap();

    assert_eq!((params.dtype(), params.granularity()), (QuantDType::I8, &granularity));
}

#[test]
fn scales_compare_by_bits() {
    assert_eq!(Scale::new(f32::NAN), Scale::new(f32::NAN));
    assert_ne!(Scale::new(0.0), Scale::new(-0.0));
    assert_eq!(Scale::new(0.25), Scale::new(0.25));
}

#[test]
fn scale_get_returns_the_wrapped_scale() {
    assert_eq!(Scale::new(0.375).get(), 0.375);
}

#[test]
fn a_scale_is_exact_in_the_floats_that_hold_it() {
    let exact_in = |scale: f32| {
        [DType::F32, DType::F16, DType::Bf16, DType::I8]
            .map(|dtype| Scale::new(scale).is_exact_in(dtype))
    };

    assert_eq!(exact_in(0.5), [true, true, true, false]);
    assert_eq!(exact_in(1.0 + 2.0_f32.powi(-10)), [true, true, false, false]);
    assert_eq!(exact_in(2.0_f32.powi(100)), [true, false, true, false]);
    assert_eq!(exact_in(0.1), [true, false, false, false]);
}

#[test]
fn zero_point_get_returns_the_wrapped_value() {
    assert_eq!(ZeroPoint::new(-7).get(), -7);
}

/// Ops holding scales are keyed in hash maps (CSE), so the hash must depend
/// on the scale, not just agree with equality.
#[test]
fn different_scales_hash_differently() {
    let hash = |scale: Scale| {
        let mut hasher = std::hash::DefaultHasher::new();
        scale.hash(&mut hasher);
        hasher.finish()
    };

    assert_ne!(hash(Scale::new(0.25)), hash(Scale::new(0.5)));
    assert_eq!(hash(Scale::new(0.25)), hash(Scale::new(0.25)));
}

#[test]
fn params_are_symmetric_only_if_every_zero_point_is_0() {
    let per_axis = |zero_points: [i32; 2]| {
        let maps = zero_points.map(affine).to_vec();
        QuantParams::new(QuantDType::I8, Granularity::PerAxis { axis: Axis::new(0), maps }).unwrap()
    };

    assert!(per_tensor(QuantDType::U8, 0).unwrap().is_symmetric());
    assert!(!per_tensor(QuantDType::U8, 128).unwrap().is_symmetric());
    assert!(per_axis([0, 0]).is_symmetric());
    assert!(!per_axis([0, 1]).is_symmetric());
}

fn per_block(axis: usize, block: u64, zero_points: &[i32]) -> Granularity {
    let maps = zero_points.iter().map(|&zero_point| affine(zero_point)).collect();
    let block = BlockSize::new(block).unwrap();
    Granularity::PerBlock(Arc::new(BlockMaps { axis: Axis::new(axis), block, maps }))
}

#[test]
fn a_block_is_not_empty_and_the_last_of_an_axis_may_be_short() {
    let blocks = |extent| BlockSize::new(32).unwrap().blocks_in(Dim::new(extent)).get();

    assert_eq!(BlockSize::new(0), None);
    assert_eq!(BlockSize::new(32).map(BlockSize::get), Some(32));
    assert_eq!([0, 1, 32, 33, 64].map(blocks), [0, 1, 1, 2, 2]);
}

#[test]
fn per_block_rejects_any_out_of_range_zero_point() {
    let params =
        |zero_points: &[i32]| QuantParams::new(QuantDType::I4, per_block(0, 2, zero_points));

    assert!(params(&[0, 7]).is_ok());
    assert_eq!(params(&[0, 8]), Err(out_of_range(QuantDType::I4, 8)));
}

#[test]
fn maps_fill_the_shape_onnx_gives_a_scale() {
    let shape = |dims: &[u64]| Shape::new(dims.iter().copied().map(Dim::new).collect()).unwrap();
    let tensor = shape(&[3, 65]);
    let per_axis = |axis| Granularity::PerAxis { axis: Axis::new(axis), maps: vec![affine(0)] };

    assert_eq!(Granularity::PerTensor(affine(0)).maps_shape(&tensor), Some(Shape::scalar()));
    assert_eq!(per_axis(1).maps_shape(&tensor), Some(shape(&[65])));
    assert_eq!(per_axis(2).maps_shape(&tensor), None);
    assert_eq!(per_block(1, 32, &[]).maps_shape(&tensor), Some(shape(&[3, 3])));
    assert_eq!(per_block(0, 2, &[]).maps_shape(&tensor), Some(shape(&[2, 65])));
    assert_eq!(per_block(2, 2, &[]).maps_shape(&tensor), None);
}

#[test]
fn a_transpose_moves_each_map_with_its_elements() {
    let tensor = Shape::new([2, 3, 4].map(Dim::new).to_vec()).unwrap();
    let last_first = [2, 0, 1].map(Axis::new);
    let per_axis =
        |axis| Granularity::PerAxis { axis: Axis::new(axis), maps: [1, 2, 3].map(affine).to_vec() };
    let transposed = |maps: &Granularity| maps.transposed(&tensor, &last_first);

    let whole = Granularity::PerTensor(affine(1));
    assert_eq!(transposed(&whole), Some(whole));
    assert_eq!(transposed(&per_axis(1)), Some(per_axis(2)));
    assert_eq!(transposed(&per_axis(3)), None);
    // Maps [2, 2, 4], blocks of 2 along the axis of 3, become [4, 2, 2].
    let blocks = per_block(1, 2, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
    let moved = per_block(2, 2, &[0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]);
    assert_eq!(transposed(&blocks), Some(moved));
}

#[test]
fn a_transpose_needs_a_map_for_every_block() {
    let matrix = Shape::new([4, 3].map(Dim::new).to_vec()).unwrap();
    let swapped = [1, 0].map(Axis::new);
    let transposed = |maps: &[i32]| per_block(0, 2, maps).transposed(&matrix, &swapped);

    assert!(transposed(&[0; 6]).is_some());
    assert_eq!(transposed(&[0; 5]), None);
    assert_eq!(transposed(&[0; 7]), None);
    assert_eq!(per_block(2, 2, &[0; 6]).transposed(&matrix, &swapped), None);
}

#[test]
fn transposed_params_keep_their_type() {
    let matrix = Shape::new([2, 3].map(Dim::new).to_vec()).unwrap();
    let on = |axis, maps: &[i32]| QuantParams::new(QuantDType::I4, per_block(axis, 2, maps));

    let transposed = on(0, &[1, 2, 3]).unwrap().transposed(&matrix, &[1, 0].map(Axis::new));

    assert_eq!(transposed, on(1, &[1, 2, 3]).ok());
}
