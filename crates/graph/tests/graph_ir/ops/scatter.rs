use crate::common::{f32_type, tensor_type};
use ptxc_core::{Axis, DType, Dim, Rank};
use ptxc_graph::{Op, ScatterMode, TensorScatterAttrs, TensorType, TypeError, TypeRule};

/// The type of a scatter along `axis` into an f32 cache of `[2, 9, 4]`.
fn scatter(
    axis: usize,
    update: &TensorType,
    starts: &TensorType,
) -> Result<Vec<TensorType>, TypeError> {
    let attrs = TensorScatterAttrs { axis: Axis::new(axis), mode: ScatterMode::Linear };
    Op::TensorScatter(attrs).infer(&[&f32_type(&[2, 9, 4]), update, starts])
}

fn starts() -> TensorType {
    tensor_type(DType::I64, &[2])
}

#[test]
fn a_scatter_keeps_the_cache_s_type_for_any_update_up_to_its_length() {
    for length in [0, 3, 9] {
        let found = scatter(1, &f32_type(&[2, length, 4]), &starts());

        assert_eq!(found, Ok(vec![f32_type(&[2, 9, 4])]), "{length}");
    }
}

#[test]
fn an_update_longer_than_the_cache_or_of_other_dims_is_refused() {
    let mismatch = |axis, expected, actual| {
        let (expected, actual) = (Dim::new(expected), Dim::new(actual));
        Err(TypeError::DimMismatch { axis: Axis::new(axis), expected, actual })
    };

    assert_eq!(scatter(1, &f32_type(&[2, 10, 4]), &starts()), mismatch(1, 9, 10));
    assert_eq!(scatter(1, &f32_type(&[2, 3, 3]), &starts()), mismatch(2, 4, 3));
    let update = f32_type(&[2, 3, 4]);
    assert_eq!(scatter(1, &update, &tensor_type(DType::I64, &[3])), mismatch(0, 2, 3));
}

#[test]
fn a_scatter_along_the_batch_or_a_missing_axis_is_refused() {
    let update = f32_type(&[2, 3, 4]);

    assert_eq!(scatter(0, &update, &starts()), Err(TypeError::ScatteredBatch));
    assert!(matches!(scatter(3, &update, &starts()), Err(TypeError::AxisOutOfRange { .. })));
}

#[test]
fn a_scatter_needs_one_element_type_one_rank_and_a_vector_of_i64_indices() {
    let update = f32_type(&[2, 3, 4]);
    let rank = |expected, actual| {
        Err(TypeError::Rank { expected: Rank::new(expected), actual: Rank::new(actual) })
    };

    assert!(scatter(1, &tensor_type(DType::F16, &[2, 3, 4]), &starts()).is_err());
    assert_eq!(scatter(1, &f32_type(&[2, 3]), &starts()), rank(3, 2));
    assert!(scatter(1, &update, &tensor_type(DType::I32, &[2])).is_err());
    assert_eq!(scatter(1, &update, &tensor_type(DType::I64, &[2, 1])), rank(1, 2));
}
