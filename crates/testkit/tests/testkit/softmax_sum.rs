use ptxc_core::{DType, HostTensor, TensorData};
use ptxc_testkit::softmax_sum::{
    Attention, AttentionInputs, HalfLayout, Hiding, attention, half_attention, typed_attention,
};

const EXTENTS: Attention = Attention { rows: 4, keys: 8, depth: 4, width: 4 };

/// `tensor`'s elements as f32, which f16 and f32 convert to exactly.
fn as_f32(tensor: &HostTensor) -> Vec<f32> {
    match tensor.data() {
        TensorData::F32(values) => values.clone(),
        TensorData::F16(values) => values.iter().map(|value| value.to_f32()).collect(),
        other => panic!("not a float tensor: {:?}", other.dtype()),
    }
}

/// Whether every one of `values` is a multiple of `1 / steps` in `[-limit, limit)`.
fn on_grid(values: &[f32], steps: f32, limit: f32) -> bool {
    values.iter().all(|&value| (value * steps).fract() == 0.0 && (-limit..limit).contains(&value))
}

#[test]
fn attention_inputs_are_fixed_multiples_of_a_256th_within_two() {
    let inputs = AttentionInputs::new(EXTENTS, None);

    for values in [&inputs.q, &inputs.k, &inputs.v] {
        assert!(on_grid(values, 256.0, 2.0), "{values:?}");
    }
    let steps = |values: &[f32]| values[..4].iter().map(|value| value * 256.0).collect::<Vec<_>>();
    assert_eq!(steps(&inputs.q), [-270.0, -134.0, 4.0, 209.0]);
    assert_eq!(steps(&inputs.k), [-270.0, -41.0, -319.0, 247.0]);
    assert_eq!(steps(&inputs.v), [-270.0, 51.0, 382.0, 285.0]);
}

#[test]
fn attention_inputs_hold_the_same_values_as_f32_and_as_f16() {
    let inputs = AttentionInputs::new(EXTENTS, None);

    for (tensors, dtype) in
        [(inputs.tensors(EXTENTS), DType::F32), (inputs.half_tensors(EXTENTS), DType::F16)]
    {
        let dtypes: Vec<DType> = tensors.iter().map(HostTensor::dtype).collect();
        assert_eq!(dtypes, [dtype; 3]);
        let values: Vec<Vec<f32>> = tensors.iter().map(as_f32).collect();
        assert_eq!(values, [inputs.q.clone(), inputs.k.clone(), inputs.v.clone()]);
    }
}

#[test]
fn a_mask_follows_the_attention_inputs() {
    let hidden = [false, true].repeat(16);
    let inputs = AttentionInputs::new(EXTENTS, Some(hidden.clone()));

    let tensors = inputs.half_tensors(EXTENTS);

    let TensorData::Bool(mask) = tensors[3].data() else { panic!("expected a bool mask") };
    assert_eq!(mask, &hidden);
}

#[test]
fn half_attention_inputs_are_fixed_multiples_of_a_32nd_within_one() {
    let (_, (_, inputs)) = half_attention(Hiding::Causal, HalfLayout::Heads);

    let values: Vec<Vec<f32>> = inputs.iter().map(as_f32).collect();
    for operand in &values {
        assert!(on_grid(operand, 32.0, 1.0));
    }
    assert_eq!(values[0][..5], [-1.0, 0.156_25, -0.687_5, 0.468_75, -0.375]);
    assert_eq!(values[1][..5], [-0.656_25, 0.5, -0.343_75, 0.812_5, -0.031_25]);
    assert_eq!(values[2][..5], [-0.312_5, 0.843_75, 0.0, -0.843_75, 0.312_5]);
}

#[test]
fn a_masked_half_attention_hides_every_13th_key() {
    let (_, (_, inputs)) = half_attention(Hiding::Mask, HalfLayout::Heads);

    let mask = as_f32(&inputs[3]);
    for (key, &value) in mask.iter().enumerate() {
        let expected = if key % 13 == 0 { -10_000.0 } else { 0.0 };
        assert_eq!(value, expected, "key {key}");
    }
}

#[test]
fn f32_attention_reads_its_operands_as_they_are_and_f16_widens_them_to_f32() {
    let f32_definition = ptxc_loop::print_compute(&attention(EXTENTS, false));
    let f16_definition = ptxc_loop::print_compute(&typed_attention(EXTENTS, false, DType::F16));

    assert!(!f32_definition.contains("cast<"), "{f32_definition}");
    assert!(f16_definition.contains("cast<f32>(%q["), "{f16_definition}");
    assert!(f16_definition.contains("= cast<f16>("), "{f16_definition}");
}
