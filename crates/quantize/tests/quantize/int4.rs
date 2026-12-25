use crate::models::{Model, f32_tensor, initializer, node, value_info};
use crate::qdq::{dequantize_axis, initializer_of};
use crate::weights::f32s;
use ptxc_core::float::Bf16;
use ptxc_core::{Axis, DType, Dim, Evaluate, HostTensor, Shape, TensorData};
use ptxc_graph::ValueName;
use ptxc_interp::Interpreter;
use ptxc_onnx::{ImportOptions, import_model_proto, tensor_to_proto};
use ptxc_onnx_proto::{ModelProto, NodeProto};
use ptxc_quantize::{InputMoments, QuantizeError, WeightGrids, weights_only_model};
use std::collections::HashMap;

/// `y = x · w` for `w` of `[inputs, channels]`, its columns in `channels`.
fn product(channels: &[Vec<f32>]) -> ModelProto {
    let (inputs, outputs) = (channels[0].len(), channels.len());
    let rows = (0..inputs).flat_map(|input| channels.iter().map(move |channel| channel[input]));
    reading("w", &[inputs, outputs], rows.collect(), vec![node("MatMul", &["x", "w"], "y")])
}

/// `nodes`, which read `x` and the constant matrix `name` and write `y`.
fn reading(name: &str, dims: &[usize], values: Vec<f32>, nodes: Vec<NodeProto>) -> ModelProto {
    let dims: Vec<u64> = dims.iter().map(|&dim| u64::try_from(dim).unwrap()).collect();
    let signed = |dim: u64| i64::try_from(dim).unwrap();
    Model {
        inputs: vec![value_info("x", &[1, signed(dims[0])])],
        nodes,
        initializers: vec![initializer(name, &dims, values)],
        outputs: vec![value_info("y", &[1, signed(dims[1])])],
    }
    .proto()
}

/// The moments of `rows`, an input vector each.
fn moments(rows: &[Vec<f32>]) -> InputMoments {
    let inputs = rows[0].len();
    let sum = |i: usize, j: usize| rows.iter().map(|row| row[i] * row[j]).sum::<f32>();
    let sums = (0..inputs).flat_map(|i| (0..inputs).map(move |j| (i, j)));
    let extent = u64::try_from(inputs).unwrap();
    let sums = f32_tensor(&[extent, extent], sums.map(|(i, j)| sum(i, j)).collect());
    InputMoments::new(sums).unwrap()
}

/// Inputs that never go together: one at a time is one.
fn independent(inputs: usize) -> InputMoments {
    let row = |one: usize| (0..inputs).map(|input| f32::from(u8::from(input == one))).collect();
    moments(&(0..inputs).map(row).collect::<Vec<_>>())
}

fn quantize(model: &ModelProto, x: InputMoments) -> Result<ModelProto, QuantizeError> {
    let moments = HashMap::from([(ValueName::new("x".to_owned()), x)]);
    weights_only_model(model, WeightGrids::Int4(&moments), None)
}

/// The scales of `w` and its values on them, both `[_, channels]`.
fn grids(quantized: &ModelProto) -> (Vec<f32>, Vec<f32>) {
    let TensorData::I4(levels) = initializer_of(quantized, "w_quantized").unwrap().into_parts().1
    else {
        panic!("the weights are int4")
    };
    let levels = levels.iter().map(|level| f32::from(level.get())).collect();
    (f32s(initializer_of(quantized, "w_scale").unwrap()), levels)
}

/// What a quantized model gives for the input `x`.
fn evaluate(model: &ModelProto, x: &[f32]) -> Vec<f32> {
    let graph = import_model_proto(model, &ImportOptions::default()).unwrap();
    let x = f32_tensor(&[1, u64::try_from(x.len()).unwrap()], x.to_vec());
    f32s(Interpreter::new(&graph).evaluate(&[x]).unwrap().remove(0))
}

/// `count` weights in no order, between -1 and 1.
fn scattered(count: u32) -> Vec<f32> {
    let halves = |step: u32| step.wrapping_mul(2_654_435_769).to_be_bytes();
    let between = |[high, low, ..]: [u8; 4]| f32::from(i16::from_be_bytes([high, low])) / 32_768.0;
    (1..=count).map(|step| between(halves(step.wrapping_mul(step)))).collect()
}

/// `row` with each input close to the sum of a few before it.
fn correlated(row: &[f32]) -> Vec<f32> {
    let near = |input: usize| row[input.saturating_sub(5)..=input].iter().sum();
    (0..row.len()).map(near).collect()
}

/// The difference that quantizing `channel` makes to its product with `x`.
fn miss(channel: &[f32], moments: InputMoments, x: &[f32]) -> f32 {
    let model = product(&[channel.to_vec()]);
    let quantized = quantize(&model, moments).unwrap();
    (evaluate(&model, x)[0] - evaluate(&quantized, x)[0]).abs()
}

#[test]
fn weights_an_int4_grid_holds_are_kept_exactly() {
    let channels = [vec![-8.0, 7.0, 0.0, 3.0], vec![3.5, -0.5, 1.0, -4.0]];

    let quantized = quantize(&product(&channels), independent(4)).unwrap();

    let (scales, levels) = grids(&quantized);
    assert_eq!(scales, [1.0, 0.5]);
    assert_eq!(levels, [-8.0, 7.0, 7.0, -1.0, 0.0, 2.0, 3.0, -8.0]);
}

#[test]
fn each_32_inputs_of_an_output_channel_have_a_scale() {
    let mut channel = vec![7.0; 32];
    channel.extend([14.0; 8]);

    let quantized = quantize(&product(&[channel]), independent(40)).unwrap();

    let (scales, levels) = grids(&quantized);
    assert_eq!(scales, [1.0, 2.0]);
    assert_eq!(levels, [7.0; 40]);
    assert_eq!(initializer_of(&quantized, "w_zero_point").unwrap().dtype(), DType::I4);
    assert_eq!(dequantize_axis(&quantized, "w"), Some(Axis::new(0)));
}

#[test]
fn weights_make_up_for_the_misses_of_inputs_that_go_with_theirs() {
    let channel = [7.0, 0.4, 0.4, 0.4];
    let together = [1.0; 4];

    let apart = miss(&channel, independent(4), &together);
    let made_up_for = miss(&channel, moments(&[together.to_vec()]), &together);

    // The weights add up to 8.2, and nine steps of 0.9 to 8.1.
    assert!(apart > 0.5, "{apart}");
    assert!((made_up_for - 0.1).abs() < 1e-5, "{made_up_for}");
}

#[test]
fn a_block_makes_up_for_the_misses_of_the_blocks_before_it() {
    // On any scale tried for the first block, its small weights round to 0.
    let mut channel = vec![0.03; 32];
    channel[0] = 7.0;
    channel.extend([0.7, 0.0]);
    let mut together = vec![1.0; 34];
    together[0] = 0.0;

    let apart = miss(&channel, independent(34), &together);
    let made_up_for = miss(&channel, moments(&[together.clone()]), &together);

    assert!(apart > 0.8, "{apart}");
    assert!(made_up_for < 0.1, "{made_up_for}");
}

/// The errors of the weights left, those before having been rounded with
/// the errors `made`, that make `eᵀ H e` least: `H_ll e_l = -H_lm e_m`, by
/// Gauss-Jordan elimination.
fn least_errors_left(moments: &[Vec<f64>], made: &[f64]) -> Vec<f64> {
    let left = made.len()..moments.len();
    let mut system: Vec<Vec<f64>> = left
        .clone()
        .map(|row| {
            let pulled: f64 = made.iter().zip(&moments[row]).map(|(e, h)| e * h).sum();
            [&moments[row][left.clone()], &[-pulled]].concat()
        })
        .collect();
    for pivot in 0..system.len() {
        let scale = system[pivot][pivot];
        system[pivot].iter_mut().for_each(|element| *element /= scale);
        let pivot_row = system[pivot].clone();
        for (_, elements) in system.iter_mut().enumerate().filter(|&(row, _)| row != pivot) {
            let factor = elements[pivot];
            elements.iter_mut().zip(&pivot_row).for_each(|(e, p)| *e -= factor * p);
        }
    }
    system.iter().map(|row| *row.last().unwrap()).collect()
}

/// Checks that each weight of `channel` is rounded to the nearest value to
/// its best, given those rounded before it, for inputs of moments `sums`
/// with 1% of their mean diagonal added. Gives how many end up past the
/// nearest value to what they were.
fn assert_rounded_to_best(channel: &[f32], sums: &[Vec<f32>]) -> usize {
    let inputs = u32::try_from(sums.len()).unwrap();
    let extent = u64::from(inputs);
    let gathered = InputMoments::new(f32_tensor(&[extent, extent], sums.concat())).unwrap();
    let (scales, levels) = grids(&quantize(&product(&[channel.to_vec()]), gathered).unwrap());
    let mut damped: Vec<Vec<f64>> =
        sums.iter().map(|row| row.iter().map(|&sum| f64::from(sum)).collect()).collect();
    let trace: f64 = (0..sums.len()).map(|input| damped[input][input]).sum();
    (0..sums.len()).for_each(|input| damped[input][input] += 0.01 * trace / f64::from(inputs));

    let mut made: Vec<f64> = Vec::new();
    for (index, (&weight, &level)) in channel.iter().zip(&levels).enumerate() {
        let (weight, scale) = (f64::from(weight), f64::from(scales[index / 32]));
        let best = weight - least_errors_left(&damped, &made)[0];
        let nearest = best.clamp(-8.0 * scale, 7.0 * scale);
        let rounded = f64::from(level) * scale;
        assert!((rounded - nearest).abs() <= 0.501 * scale, "{index}: {rounded} for {best}");
        made.push(weight - rounded);
    }
    let is_moved = |(index, miss): (usize, &f64)| miss.abs() > 0.51 * f64::from(scales[index / 32]);
    made.iter().enumerate().filter(|&miss| is_moved(miss)).count()
}

#[test]
fn each_weight_is_rounded_to_the_nearest_of_its_best_value_after_those_before() {
    let rows: Vec<Vec<f32>> = scattered(70 * 90).chunks(70).map(correlated).collect();
    let sum = |i: usize, j: usize| rows.iter().map(|row| row[i] * row[j]).sum();
    let sums: Vec<Vec<f32>> = (0..70).map(|i| (0..70).map(|j| sum(i, j)).collect()).collect();

    let moved = assert_rounded_to_best(&scattered(70), &sums);

    assert!(moved > 10, "only {moved} weights made up for others");
}

#[test]
fn inputs_that_go_together_make_up_for_half_a_miss_if_damped_by_as_much_as_they_are() {
    // Fifteen pairs of equal inputs, and one so large that the damping is one.
    let mut sums = vec![vec![0.0; 31]; 31];
    for (i, j) in (0..30).flat_map(|i| [(i, i), (i, i ^ 1)]) {
        sums[i][j] = 1.0;
    }
    sums[30][30] = 3070.0;

    let _ = assert_rounded_to_best(&scattered(31), &sums);
}

#[test]
fn a_weight_is_not_moved_for_inputs_that_never_go_with_its_own() {
    let channel = scattered(70);

    let quantized = quantize(&product(std::slice::from_ref(&channel)), independent(70)).unwrap();

    let (scales, levels) = grids(&quantized);
    for (index, (weight, level)) in channel.iter().zip(levels).enumerate() {
        let scale = scales[index / 32];
        assert_eq!(level, (weight / scale).round_ties_even().clamp(-8.0, 7.0), "{index}");
    }
}

#[test]
fn a_grid_clips_a_large_weight_whose_input_is_small() {
    // The other weights are 6 on a scale of 0.95.
    let mut channel = vec![5.7; 32];
    channel[0] = 7.0;
    let rows: Vec<Vec<f32>> = (1..32)
        .map(|one| (0..32).map(|input| if input == one { 1.0 } else { 0.0 }).collect())
        .collect();

    let quantized = quantize(&product(&[channel]), moments(&rows)).unwrap();

    let (scales, levels) = grids(&quantized);
    assert!((scales[0] - 0.95).abs() < 1e-6, "{scales:?}");
    assert_eq!(levels[..2], [7.0, 6.0]);
}

#[test]
fn a_matrix_multiplied_through_a_transpose_has_its_blocks_along_its_columns() {
    let channels: Vec<Vec<f32>> = scattered(3 * 40).chunks(40).map(<[f32]>::to_vec).collect();
    let nodes = vec![node("Transpose", &["w"], "t"), node("MatMul", &["x", "t"], "y")];
    let mut transposed = reading("w", &[3, 40], channels.concat(), nodes);
    let graph = transposed.graph.as_mut().unwrap();
    graph.input = vec![value_info("x", &[1, 40])];
    graph.output = vec![value_info("y", &[1, 3])];
    let rows = [scattered(40), vec![1.0; 40]];

    let straight = quantize(&product(&channels), moments(&rows)).unwrap();
    let transposed = quantize(&transposed, moments(&rows)).unwrap();

    let x = &rows[0];
    assert_eq!(dequantize_axis(&transposed, "w"), Some(Axis::new(1)));
    assert_eq!(grids(&transposed).0.len(), 3 * 2);
    assert_eq!(evaluate(&straight, x), evaluate(&transposed, x));
}

#[test]
fn every_channel_is_rounded_whatever_the_number_of_threads() {
    let channels: Vec<Vec<f32>> = scattered(4 * 300).chunks(4).map(<[f32]>::to_vec).collect();
    let rows = [vec![1.0, 2.0, 0.0, 1.0], vec![0.0, 1.0, 1.0, 1.0]];

    let together = grids(&quantize(&product(&channels), moments(&rows)).unwrap());

    for (index, channel) in channels.iter().enumerate() {
        let alone =
            grids(&quantize(&product(std::slice::from_ref(channel)), moments(&rows)).unwrap());
        let levels: Vec<f32> = together.1.iter().skip(index).step_by(300).copied().collect();
        assert_eq!((together.0[index], levels), (alone.0[0], alone.1), "{index}");
    }
}

#[test]
fn a_scale_is_as_small_as_a_normal_f32() {
    let least = f32::MIN_POSITIVE;
    let quantized = quantize(&product(&[vec![7.0 * least, 0.0]]), independent(2)).unwrap();

    assert_eq!(grids(&quantized), (vec![least], vec![7.0, 0.0]));
}

#[test]
fn weights_that_are_all_zero_stay_zero() {
    let quantized = quantize(&product(&[vec![0.0; 3]]), independent(3)).unwrap();

    assert_eq!(grids(&quantized), (vec![1.0], vec![0.0; 3]));
}

#[test]
fn bf16_weights_are_on_scales_bf16_holds() {
    let mut model = product(&[vec![0.0; 3]]);
    let weights = [1.0, 0.3, -0.9].map(Bf16::from_f32).to_vec();
    let shape = Shape::new(vec![Dim::new(3), Dim::new(1)]).unwrap();
    let weights = HostTensor::new(shape, TensorData::Bf16(weights)).unwrap();
    model.graph.as_mut().unwrap().initializer = vec![tensor_to_proto(&weights, "w").unwrap()];

    let quantized = quantize(&model, independent(3)).unwrap();

    let TensorData::Bf16(scales) = initializer_of(&quantized, "w_scale").unwrap().into_parts().1
    else {
        panic!("scales are of the weights' type")
    };
    let TensorData::I4(levels) = initializer_of(&quantized, "w_quantized").unwrap().into_parts().1
    else {
        panic!("the weights are int4")
    };
    for (level, weight) in levels.iter().zip([1.0_f32, 0.3, -0.9]) {
        let expected = (weight / scales[0].to_f32()).round_ties_even().clamp(-8.0, 7.0);
        assert_eq!(f32::from(level.get()), expected);
    }
}

#[test]
fn an_embedding_stays_in_int8_even_if_it_is_also_the_output_layer() {
    let tables = [
        vec![node("Gather", &["w", "i"], "y")],
        vec![
            node("Gather", &["w", "i"], "e"),
            node("Transpose", &["w"], "t"),
            node("MatMul", &["e", "t"], "y"),
        ],
        vec![
            node("Transpose", &["w"], "t"),
            node("MatMul", &["x", "t"], "e"),
            node("Gather", &["w", "e"], "y"),
        ],
    ];
    for nodes in tables {
        let model = reading("w", &[2, 2], vec![127.0, 1.0, 2.0, 254.0], nodes);

        let quantized = quantize(&model, independent(2)).unwrap();

        let table = initializer_of(&quantized, "w_quantized").unwrap();
        assert_eq!(table.dtype(), DType::I8);
        assert_eq!(f32s(initializer_of(&quantized, "w_scale").unwrap()), [1.0, 2.0]);
    }
}

#[test]
fn a_matrix_several_products_read_is_rounded_for_all_their_inputs() {
    let channel = vec![7.0, 0.4, 0.4, 0.4];
    let nodes = |second: &str| {
        let products = [node("MatMul", &["x", "w"], "p"), node("MatMul", &[second, "w"], "q")];
        [products.as_slice(), &[node("Add", &["p", "q"], "y")]].concat()
    };
    let rows = [vec![1.0, 1.0, 0.0, 0.0], vec![0.0, 0.0, 1.0, 1.0]];
    let named = |name: &str| ValueName::new(name.to_owned());
    let of_each =
        HashMap::from([(named("x"), moments(&rows[..1])), (named("z"), moments(&rows[1..]))]);
    let of_both = HashMap::from([(named("x"), moments(&rows))]);
    let quantize = |second, moments| {
        let model = reading("w", &[4, 1], channel.clone(), nodes(second));
        grids(&weights_only_model(&model, WeightGrids::Int4(moments), None).unwrap())
    };

    assert_eq!(quantize("z", &of_each), quantize("x", &of_both));
}

#[test]
fn a_matrix_whose_inputs_were_not_seen_is_rejected() {
    let model = product(&[vec![1.0, 2.0]]);

    let error = weights_only_model(&model, WeightGrids::Int4(&HashMap::new()), None).unwrap_err();

    assert!(matches!(&error, QuantizeError::UnseenInputs(x) if x.as_str() == "x"), "{error}");
}

#[test]
fn moments_of_another_number_of_inputs_are_rejected() {
    let error = quantize(&product(&[vec![1.0, 2.0]]), independent(3)).unwrap_err();

    assert!(
        matches!(error, QuantizeError::InputCount { moments, inputs }
            if moments == Dim::new(3) && inputs == Dim::new(2)),
        "{error}"
    );
}

#[test]
fn a_tensor_that_is_no_square_matrix_of_finite_f32_is_no_moments() {
    let matrix = |rows, columns| Shape::new(vec![Dim::new(rows), Dim::new(columns)]).unwrap();
    let tensors = [
        f32_tensor(&[4], vec![1.0; 4]),
        f32_tensor(&[2, 1], vec![1.0; 2]),
        f32_tensor(&[2, 2], vec![1.0, 0.0, 0.0, f32::NAN]),
        f32_tensor(&[2, 2], vec![1.0, 0.0, 0.0, f32::INFINITY]),
        HostTensor::new(matrix(2, 2), TensorData::I32(vec![1; 4])).unwrap(),
    ];
    for tensor in tensors {
        let error = InputMoments::new(tensor.clone()).unwrap_err();

        assert!(matches!(error, QuantizeError::Moments), "{tensor:?}: {error}");
    }
}

#[test]
fn moments_no_inputs_could_have_are_rejected() {
    let of_zeros = [0.0, 0.0, 0.0, 0.0];
    let negative = [1.0, 0.0, 0.0, -1.0];
    let more_together_than_alone = [1.0, 2.0, 2.0, 1.0];
    for sums in [of_zeros, negative, more_together_than_alone] {
        let moments = InputMoments::new(f32_tensor(&[2, 2], sums.to_vec())).unwrap();

        let error = quantize(&product(&[vec![1.0, 2.0]]), moments).unwrap_err();

        assert!(matches!(error, QuantizeError::Moments), "{sums:?}: {error}");
    }
}

#[test]
fn an_opset_without_int4_is_rejected() {
    let mut model = product(&[vec![1.0, 2.0]]);
    model.opset_import[0].version = Some(20);

    let error = quantize(&model, independent(2)).unwrap_err();

    assert!(
        matches!(
            error,
            QuantizeError::Opset { opset: 20, needed: 21, weights: DType::F32, grid: DType::I4 }
        ),
        "{error}"
    );
}
