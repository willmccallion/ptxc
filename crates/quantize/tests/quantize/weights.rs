use crate::models::{Model, initializer, node, value_info, with_int};
use crate::qdq::{initializer_of, quantize_with_unit_thresholds, thresholds};
use ptxc_core::{HostTensor, TensorData};
use ptxc_onnx_proto::ModelProto;
use ptxc_quantize::{QuantizeError, Sites, quantized_model};

pub(crate) fn f32s(tensor: HostTensor) -> Vec<f32> {
    match tensor.into_parts().1 {
        TensorData::F32(values) => values,
        other => panic!("not f32: {other:?}"),
    }
}

pub(crate) fn int8s(tensor: HostTensor) -> Vec<i8> {
    match tensor.into_parts().1 {
        TensorData::I8(values) => values,
        other => panic!("not int8: {other:?}"),
    }
}

/// A 1x1 convolution of `r = relu(x)` with two output channels of three
/// input channels each, and `bias`.
fn convolution(weights: Vec<f32>, bias: Vec<f32>) -> ModelProto {
    Model {
        inputs: vec![value_info("x", &[1, 3, 1, 1])],
        nodes: vec![node("Relu", &["x"], "r"), node("Conv", &["r", "w", "b"], "y")],
        initializers: vec![initializer("w", &[2, 3, 1, 1], weights), initializer("b", &[2], bias)],
        outputs: vec![value_info("y", &[1, 2, 1, 1])],
    }
    .proto()
}

#[test]
fn each_output_channel_gets_its_own_scale_and_rounds_ties_to_even() {
    let model = convolution(vec![127.0, -63.5, 0.5, 254.0, 3.0, -5.0], vec![0.0, 0.0]);

    let quantized = quantize_with_unit_thresholds(&model);

    assert_eq!(f32s(initializer_of(&quantized, "w_scale").unwrap()), [1.0, 2.0]);
    assert_eq!(
        int8s(initializer_of(&quantized, "w_quantized").unwrap()),
        [127, -64, 0, 127, 2, -2]
    );
}

#[test]
fn a_gemm_quantizes_its_weights_along_their_output_channels() {
    for (transposed, scales) in [(false, [1.0, 2.0]), (true, [1.0, 2.0])] {
        let gemm = node("Gemm", &["x", "w"], "y");
        let (gemm, values) = if transposed {
            (with_int(gemm, "transB", 1), vec![127.0, 1.0, 1.0, 254.0, 1.0, 1.0])
        } else {
            (gemm, vec![127.0, 254.0, 1.0, 1.0, 1.0, 1.0])
        };
        let model = Model {
            inputs: vec![value_info("x", &[1, 3])],
            nodes: vec![gemm],
            initializers: vec![initializer(
                "w",
                if transposed { &[2, 3] } else { &[3, 2] },
                values,
            )],
            outputs: vec![value_info("y", &[1, 2])],
        }
        .proto();

        let quantized = quantize_with_unit_thresholds(&model);

        assert_eq!(f32s(initializer_of(&quantized, "w_scale").unwrap()), scales, "{transposed}");
    }
}

#[test]
fn a_dead_channel_scale_is_raised_until_its_bias_fits_int32() {
    let model = convolution(vec![1e-14, 0.0, 0.0, 127.0, 0.0, 0.0], vec![0.5, 0.5]);

    let quantized = quantize_with_unit_thresholds(&model);

    // On input scale one, a bias of 0.5 needs a scale of at least
    // 1.0001 * 2 * 0.5 / (2^32 - 2); channel 1's scale of one holds it.
    let scales = f32s(initializer_of(&quantized, "w_scale").unwrap());
    let smallest = 1.0001_f64 / 4_294_967_294.0;
    assert!((f64::from(scales[0]) - smallest).abs() <= smallest * 1e-6, "{scales:?}");
    assert_eq!(scales[1], 1.0);
}

#[test]
fn non_finite_weights_are_rejected() {
    for value in [f32::INFINITY, f32::NAN] {
        let model = convolution(vec![1.0, value, 0.0, 1.0, 0.0, 0.0], vec![0.0, 0.0]);

        let error =
            quantized_model(&model, &Sites::of(&model).unwrap(), &thresholds(&model, 1.0), None)
                .unwrap_err();

        assert!(matches!(error, QuantizeError::NonFiniteWeights), "{value}: {error}");
    }
}
