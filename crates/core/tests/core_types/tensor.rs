use ptxc_core::float::{Bf16, F16};
use ptxc_core::{DType, Dim, ElementCount, HostTensor, Shape, TensorData, TensorError};

fn shape(extents: &[u64]) -> Shape {
    Shape::new(extents.iter().copied().map(Dim::new).collect()).unwrap()
}

#[test]
fn data_dtype_follows_the_element_type() {
    let cases = [
        (TensorData::from(vec![0.0_f32]), DType::F32),
        (TensorData::from(vec![F16::from_f32(1.0)]), DType::F16),
        (TensorData::from(vec![0_u8]), DType::U8),
        (TensorData::from(vec![0_i64]), DType::I64),
        (TensorData::from(vec![true]), DType::Bool),
    ];

    for (data, dtype) in cases {
        assert_eq!(data.dtype(), dtype);
    }
}

#[test]
fn floats_round_to_the_nearest_a_type_holds() {
    let third = 1.0_f32 / 3.0;
    let rounded = |dtype| format!("{:?}", TensorData::rounded(dtype, vec![third, 2.0]));

    let f16s = TensorData::from(vec![F16::from_f32(third), F16::from_f32(2.0)]);
    let bf16s = TensorData::from(vec![Bf16::from_f32(third), Bf16::from_f32(2.0)]);
    assert_eq!(rounded(DType::F32), format!("{:?}", Some(TensorData::from(vec![third, 2.0]))));
    assert_eq!(rounded(DType::F16), format!("{:?}", Some(f16s)));
    assert_eq!(rounded(DType::Bf16), format!("{:?}", Some(bf16s)));
    assert_eq!(rounded(DType::I8), "None");
}

#[test]
fn tensor_keeps_its_shape_and_elements() {
    let tensor = HostTensor::new(shape(&[2, 3]), vec![1_i32, 2, 3, 4, 5, 6].into()).unwrap();

    assert_eq!((tensor.shape(), tensor.dtype()), (&shape(&[2, 3]), DType::I32));
    let TensorData::I32(elements) = tensor.data() else { panic!("expected i32 data") };
    assert_eq!(elements, &[1, 2, 3, 4, 5, 6]);
}

#[test]
fn scalar_tensor_holds_one_element() {
    assert!(HostTensor::new(Shape::scalar(), vec![7.0_f32].into()).is_ok());
}

#[test]
fn empty_tensor_holds_no_elements() {
    assert!(HostTensor::new(shape(&[3, 0]), Vec::<f32>::new().into()).is_ok());
}

#[test]
fn data_shorter_or_longer_than_the_shape_is_rejected() {
    for data_len in [5, 7] {
        let data = TensorData::from(vec![0_u8; data_len]);

        let error = HostTensor::new(shape(&[2, 3]), data).unwrap_err();

        let expected =
            TensorError::LengthMismatch { shape_elements: ElementCount::new(6), data_len };
        assert_eq!(error, expected);
    }
}

#[test]
fn into_parts_returns_the_shape_and_data() {
    let tensor = HostTensor::new(shape(&[2]), vec![false, true].into()).unwrap();

    let (parts_shape, data) = tensor.into_parts();

    assert_eq!(parts_shape, shape(&[2]));
    assert!(matches!(data, TensorData::Bool(elements) if elements == [false, true]));
}

#[test]
fn a_vector_is_as_long_as_its_data() {
    let tensor = HostTensor::vector(vec![1_i32, 2, 3].into());

    assert_eq!(tensor.shape(), &Shape::vector(Dim::new(3)));
    assert_eq!(tensor.shape().dims(), [Dim::new(3)]);
    assert_eq!(tensor.shape().element_count().get(), 3);
    assert_eq!(tensor.dtype(), ptxc_core::DType::I32);
}

#[test]
fn a_zero_is_a_scalar_of_every_dtype() {
    for dtype in DType::ALL {
        let zero = HostTensor::zero(dtype);

        assert_eq!((zero.shape(), zero.dtype()), (&Shape::scalar(), dtype));
    }
}

#[test]
fn a_zero_holds_positive_zero() {
    let TensorData::F16(halves) = HostTensor::zero(DType::F16).data().clone() else {
        panic!("expected f16 data")
    };
    let TensorData::I8(bytes) = HostTensor::zero(DType::I8).data().clone() else {
        panic!("expected i8 data")
    };

    let bits: Vec<u16> = halves.iter().map(|half| half.to_bits()).collect();
    assert_eq!(bits, [0]);
    assert_eq!(bytes, [0]);
}
