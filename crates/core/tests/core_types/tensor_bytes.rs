use ptxc_core::float::{Bf16, F8E4M3Fn, F8E5M2, F16, Overflow};
use ptxc_core::{BytesError, DType, ElementCount, I4, TensorData, with_tensor_data};

fn i4s(values: &[i8]) -> Vec<I4> {
    values.iter().map(|&value| I4::new(value).unwrap()).collect()
}

fn round_trip(data: &TensorData) -> TensorData {
    let length = with_tensor_data!(data, elements => elements.len());
    let count = ElementCount::new(u64::try_from(length).unwrap());
    TensorData::from_le_bytes(data.dtype(), count, &data.to_le_bytes()).unwrap()
}

/// Elements of every type.
fn of_every_type() -> Vec<TensorData> {
    vec![
        vec![1.5_f32, -0.0, f32::INFINITY].into(),
        vec![F16::from_f32(-2.5), F16::from_f32(65504.0)].into(),
        vec![Bf16::from_f32(3.0), Bf16::from_f32(-1e30)].into(),
        vec![F8E4M3Fn::from_f32(-448.0, Overflow::Saturate)].into(),
        vec![F8E5M2::from_f32(0.25, Overflow::Saturate)].into(),
        i4s(&[-8, 7, -1]).into(),
        i4s(&[3, -4]).into(),
        vec![-128_i8, 127].into(),
        vec![0_u8, 255].into(),
        vec![i32::MIN, 7].into(),
        vec![i64::MAX, -3].into(),
        vec![true, false].into(),
    ]
}

#[test]
fn every_type_round_trips_through_its_bytes() {
    for data in of_every_type() {
        assert_eq!(format!("{:?}", round_trip(&data)), format!("{data:?}"));
    }
}

#[test]
fn elements_have_the_same_bits_as_themselves_and_no_others() {
    let cases = of_every_type();
    for (at, data) in cases.iter().enumerate() {
        for (other_at, other) in cases.iter().enumerate() {
            assert_eq!(data.same_bits(other), at == other_at, "{data:?}, {other:?}");
        }
    }
}

#[test]
fn floats_are_the_same_by_their_bits_and_not_their_values() {
    let floats = |values: &[f32]| TensorData::from(values.to_vec());

    assert!(floats(&[f32::NAN, 1.0]).same_bits(&floats(&[f32::NAN, 1.0])));
    assert!(!floats(&[0.0]).same_bits(&floats(&[-0.0])));
    assert!(!floats(&[1.0, 2.0]).same_bits(&floats(&[1.0])));
}

#[test]
fn elements_are_little_endian_and_booleans_one_byte() {
    assert_eq!(TensorData::from(vec![0x0102_0304_i32]).to_le_bytes(), [4, 3, 2, 1]);
    assert_eq!(TensorData::from(vec![1.0_f32]).to_le_bytes(), [0, 0, 0x80, 0x3F]);
    assert_eq!(TensorData::from(vec![true, false]).to_le_bytes(), [1, 0]);
}

#[test]
fn elements_are_added_after_the_bytes_already_there() {
    let mut bytes = vec![9];

    TensorData::from(vec![0x0102_i32]).append_le_bytes(&mut bytes);
    TensorData::from(i4s(&[1, 2])).append_le_bytes(&mut bytes);
    TensorData::from(vec![7_u8]).append_le_bytes(&mut bytes);

    assert_eq!(bytes, [9, 2, 1, 0, 0, 0x21, 7]);
}

#[test]
fn bytes_that_are_not_whole_elements_are_rejected() {
    let count = ElementCount::new(1);
    let error = TensorData::from_le_bytes(DType::I32, count, &[1, 2, 3, 4, 5]).unwrap_err();
    assert_eq!(error, BytesError::Length { dtype: DType::I32, count, length: 5 });
    assert_eq!(error.to_string(), "5 bytes do not hold 1 I32 elements");
}

#[test]
fn four_bit_integers_pack_two_a_byte_the_first_in_the_low_half() {
    assert_eq!(TensorData::from(i4s(&[1, 2, -1])).to_le_bytes(), [0x21, 0x0F]);
}

#[test]
fn a_4_bit_integer_is_from_minus_8_to_7() {
    assert_eq!(
        [-9, -8, 7, 8].map(|value| I4::new(value).map(I4::get)),
        [None, Some(-8), Some(7), None]
    );
    assert_eq!([I4::MIN, I4::MAX].map(I4::get), [-8, 7]);
}

#[test]
fn a_wider_integer_wraps_to_its_low_4_bits() {
    assert_eq!([8, 23, -9, -1].map(|value| I4::wrapping(value).get()), [-8, 7, 7, -1]);
}

#[test]
fn a_boolean_byte_other_than_zero_or_one_is_rejected() {
    let error =
        TensorData::from_le_bytes(DType::Bool, ElementCount::new(3), &[1, 0, 2]).unwrap_err();
    assert_eq!(error, BytesError::Bool { index: 2, byte: 2 });
}
