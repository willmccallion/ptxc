use crate::elementwise::lowered;
use crate::{stages, tensor_type};
use ptxc_core::float::Overflow;
use ptxc_core::{
    Affine, Axis, BlockMaps, BlockSize, DType, Granularity, QuantDType, QuantParams, Scale,
    ZeroPoint,
};
use ptxc_graph::{
    ConvAttrs, DequantizeAttrs, Dilation, GraphBuilder, Groups, Op, Padding, QConvAttrs,
    QMatMulAttrs, QuantizeAttrs, QuantizedOutput, Stride, WindowAxis,
};
use ptxc_loop::print_compute;
use ptxc_testkit::golden;
use std::sync::Arc;

const fn affine(scale: f32, zero_point: i32) -> Affine {
    Affine { scale: Scale::new(scale), zero_point: ZeroPoint::new(zero_point) }
}

fn per_tensor(dtype: QuantDType, scale: f32, zero_point: i32) -> QuantParams {
    QuantParams::new(dtype, Granularity::PerTensor(affine(scale, zero_point))).unwrap()
}

#[test]
fn quantizing_divides_rounds_shifts_and_saturates() {
    let per_axis = QuantParams::new(
        QuantDType::I8,
        Granularity::PerAxis { axis: Axis::new(1), maps: vec![affine(0.5, -3), affine(2.0, 4)] },
    )
    .unwrap();
    let fp8 = per_tensor(QuantDType::F8E5M2, 0.25, 0);
    let definitions = [
        lowered(
            Op::Quantize(QuantizeAttrs::new(
                per_tensor(QuantDType::U8, 0.5, 7),
                Overflow::Saturate,
            )),
            &[(DType::F16, &[3])],
        ),
        lowered(
            Op::Quantize(QuantizeAttrs::new(per_axis, Overflow::Saturate)),
            &[(DType::F32, &[3, 2])],
        ),
        lowered(Op::Quantize(QuantizeAttrs::new(fp8, Overflow::NonFinite)), &[(DType::F32, &[3])]),
        lowered(
            Op::Dequantize(DequantizeAttrs {
                params: per_tensor(QuantDType::I32, 0.5, 0),
                output: DType::Bf16,
            }),
            &[(DType::I32, &[3])],
        ),
    ];

    golden::check("quant/quantize.txt", &definitions.join("\n")).unwrap();
}

/// Int4 grids for each 32 elements along a last axis of two blocks.
fn per_block(maps: Vec<Affine>) -> QuantParams {
    let block = BlockSize::new(32).unwrap();
    let blocks = Granularity::PerBlock(Arc::new(BlockMaps { axis: Axis::new(1), block, maps }));
    QuantParams::new(QuantDType::I4, blocks).unwrap()
}

#[test]
fn per_block_maps_become_tables_read_by_block() {
    let read_on = |maps: [Affine; 2]| {
        let attrs = DequantizeAttrs { params: per_block(maps.repeat(3)), output: DType::Bf16 };
        lowered(Op::Dequantize(attrs), &[(DType::I4, &[3, 40])])
    };

    let shifted = read_on([affine(0.5, 1), affine(0.25, 2)]);
    let symmetric = read_on([affine(0.5, 0), affine(0.25, 0)]);

    golden::check("quant/per_block.txt", &[shifted, symmetric].join("\n")).unwrap();
}

/// The tables a stage reading a value of `shape` back from `params` loads.
fn dequantize_tables(params: QuantParams, shape: &[u64]) -> Vec<String> {
    let mut builder = GraphBuilder::new();
    let x = builder.add_input(tensor_type(params.dtype().dtype(), shape));
    let attrs = DequantizeAttrs { params, output: DType::F32 };
    let out = builder.add_node(Op::Dequantize(attrs), vec![x]).unwrap();
    let graph = builder.finish(out).unwrap();
    let partitioned = ptxc_graph::Partitioned::one_node_per_group(graph).unwrap();
    let groups = ptxc_lower::lower(&partitioned).unwrap();
    groups
        .iter()
        .flat_map(|group| group.tables().iter().map(|table| format!("{:?}", table.data())))
        .collect()
}

#[test]
fn per_axis_maps_become_tables() {
    let shifted = per_axis(QuantDType::U8, 0, vec![affine(0.5, 1), affine(0.25, 2)]);
    let symmetric = per_axis(QuantDType::I8, 0, vec![affine(0.5, 0), affine(0.25, 0)]);

    assert_eq!(dequantize_tables(shifted, &[2, 3]), ["F32([0.5, 0.25])", "I32([1, 2])"]);
    assert_eq!(dequantize_tables(symmetric, &[2, 3]), ["F32([0.5, 0.25])"]);
}

#[test]
fn block_scales_take_the_narrowest_float_that_holds_them_all() {
    let table_dtype = |second: f32| {
        let params = per_block(vec![affine(0.5, 0), affine(second, 0)]);
        let tables = dequantize_tables(params, &[1, 64]);
        tables.iter().map(|table| table.split('(').next().unwrap().to_owned()).collect::<Vec<_>>()
    };

    let past_f16s_range = 2.0_f32.powi(100);
    let past_bf16s_precision = 1.0 + 2.0_f32.powi(-10);
    let past_both = 1.0 + 2.0_f32.powi(-20);
    assert_eq!(table_dtype(past_f16s_range), ["Bf16"]);
    assert_eq!(table_dtype(past_bf16s_precision), ["F16"]);
    assert_eq!(table_dtype(past_both), ["F32"]);
}

fn per_axis(dtype: QuantDType, axis: usize, maps: Vec<Affine>) -> QuantParams {
    QuantParams::new(dtype, Granularity::PerAxis { axis: Axis::new(axis), maps }).unwrap()
}

fn qmatmul_groups(attrs: QMatMulAttrs) -> Vec<ptxc_lower::LoweredGroup> {
    let mut builder = GraphBuilder::new();
    let lhs = builder.add_input(tensor_type(DType::U8, &[2, 3]));
    let rhs = builder.add_input(tensor_type(DType::I8, &[3, 2]));
    let out = builder.add_node(Op::QMatMul(attrs), vec![lhs, rhs]).unwrap();
    let graph = builder.finish(out).unwrap();
    let partitioned = ptxc_graph::Partitioned::one_node_per_group(graph).unwrap();
    ptxc_lower::lower(&partitioned).unwrap().into_iter().collect()
}

/// The host computes each column's `a * b / y` in f32, the order the
/// epilogue would, so the table holds the very multipliers it would divide.
#[test]
fn requantize_multipliers_varying_along_one_operand_become_a_table() {
    let (a, y) = (0.1_f32, 0.3_f32);
    let b = [0.7_f32, 0.9];
    let attrs = QMatMulAttrs {
        a: per_tensor(QuantDType::U8, a, 3),
        b: per_axis(QuantDType::I8, 1, b.iter().map(|&b| affine(b, 0)).collect()),
        output: QuantizedOutput::Quantized(per_tensor(QuantDType::I8, y, 0)),
    };

    let groups = qmatmul_groups(attrs);

    let multipliers = format!("F32({:?})", b.map(|b| a * b / y));
    let tables: Vec<String> = groups
        .iter()
        .flat_map(|group| group.tables().iter().map(|table| format!("{:?}", table.data())))
        .collect();
    assert!(tables.contains(&multipliers), "{tables:?} lacks {multipliers}");
}

#[test]
fn requantize_multipliers_varying_along_both_operands_are_computed_per_element() {
    let attrs = QMatMulAttrs {
        a: per_axis(QuantDType::U8, 0, vec![affine(0.5, 0), affine(0.25, 0)]),
        b: per_axis(QuantDType::I8, 1, vec![affine(2.0, 0), affine(4.0, 0)]),
        output: QuantizedOutput::Quantized(per_tensor(QuantDType::I8, 3.0, 0)),
    };

    let groups = qmatmul_groups(attrs);

    let computes: String = groups
        .iter()
        .flat_map(|group| group.stages().iter().map(|stage| print_compute(stage.compute())))
        .collect();
    assert!(computes.contains("div(mul("), "{computes}");
}

#[test]
fn quantized_matmul_rescales_an_exact_integer_sum() {
    let attrs = QMatMulAttrs {
        a: per_tensor(QuantDType::U8, 0.5, 3),
        b: per_tensor(QuantDType::I8, 0.25, -1),
        output: QuantizedOutput::Quantized(per_tensor(QuantDType::I8, 2.0, 5)),
    };
    let mut builder = GraphBuilder::new();
    let lhs = builder.add_input(tensor_type(DType::U8, &[2, 3]));
    let rhs = builder.add_input(tensor_type(DType::I8, &[3, 4]));
    let out = builder.add_node(Op::QMatMul(attrs), vec![lhs, rhs]).unwrap();
    let graph = builder.finish(out).unwrap();

    let definitions: String =
        stages(graph).unwrap().iter().map(|stage| print_compute(stage.compute())).collect();

    golden::check("quant/qmatmul.txt", &definitions).unwrap();
}

#[test]
fn a_float_result_dequantizes_a_sum_of_fp8_products_or_an_exact_integer_one() {
    let lowered = |[a, b]: [QuantParams; 2], [a_dtype, b_dtype]: [DType; 2], output: DType| {
        let attrs = QMatMulAttrs { a, b, output: QuantizedOutput::Float(output) };
        let mut builder = GraphBuilder::new();
        let lhs = builder.add_input(tensor_type(a_dtype, &[2, 3]));
        let rhs = builder.add_input(tensor_type(b_dtype, &[3, 4]));
        let out = builder.add_node(Op::QMatMul(attrs), vec![lhs, rhs]).unwrap();
        let graph = builder.finish(out).unwrap();
        stages(graph)
            .unwrap()
            .iter()
            .map(|stage| print_compute(stage.compute()))
            .collect::<String>()
    };
    let fp8 = [per_tensor(QuantDType::F8E4M3Fn, 0.5, 0), per_tensor(QuantDType::F8E4M3Fn, 2.0, 0)];
    let integer = [per_tensor(QuantDType::U8, 0.5, 3), per_tensor(QuantDType::I8, 0.25, -1)];

    let definitions = [
        lowered(fp8, [DType::F8E4M3Fn; 2], DType::F32),
        lowered(integer, [DType::U8, DType::I8], DType::F16),
    ];

    golden::check("quant/qmatmul_float.txt", &definitions.join("\n")).unwrap();
}

/// An FP8 convolution's products sum in f32, padded by 0, then take both
/// scales and the float bias into its float result.
#[test]
fn an_fp8_convolution_sums_in_f32_and_scales_into_its_float_result() {
    let window = WindowAxis {
        stride: Stride::new(1).unwrap(),
        dilation: Dilation::new(1).unwrap(),
        pad_begin: Padding::new(1),
        pad_end: Padding::new(0),
    };
    let attrs = QConvAttrs {
        conv: ConvAttrs { axes: vec![window], groups: Groups::new(1).unwrap() },
        input: per_tensor(QuantDType::F8E4M3Fn, 0.5, 0),
        weights: per_tensor(QuantDType::F8E4M3Fn, 0.25, 0),
        output: QuantizedOutput::Float(DType::F16),
    };
    let mut builder = GraphBuilder::new();
    let x = builder.add_input(tensor_type(DType::F8E4M3Fn, &[1, 1, 4]));
    let w = builder.add_input(tensor_type(DType::F8E4M3Fn, &[2, 1, 2]));
    let bias = builder.add_input(tensor_type(DType::F16, &[2]));
    let out = builder.add_node(Op::QConv(attrs), vec![x, w, bias]).unwrap();
    let graph = builder.finish(out).unwrap();

    let definitions: String =
        stages(graph).unwrap().iter().map(|stage| print_compute(stage.compute())).collect();

    golden::check("quant/qconv_fp8.txt", &definitions).unwrap();
}

#[test]
fn quantized_convolution_adds_its_bias_before_rescaling_per_channel() {
    let weights = QuantParams::new(
        QuantDType::I8,
        Granularity::PerAxis { axis: Axis::new(0), maps: vec![affine(0.5, 0), affine(0.25, 0)] },
    )
    .unwrap();
    let window = WindowAxis {
        stride: Stride::new(1).unwrap(),
        dilation: Dilation::new(1).unwrap(),
        pad_begin: Padding::new(1),
        pad_end: Padding::new(0),
    };
    let attrs = QConvAttrs {
        conv: ConvAttrs { axes: vec![window], groups: Groups::new(1).unwrap() },
        input: per_tensor(QuantDType::U8, 0.5, 128),
        weights,
        output: QuantizedOutput::Quantized(per_tensor(QuantDType::U8, 1.0, 10)),
    };
    let mut builder = GraphBuilder::new();
    let x = builder.add_input(tensor_type(DType::U8, &[1, 1, 4]));
    let w = builder.add_input(tensor_type(DType::I8, &[2, 1, 2]));
    let bias = builder.add_input(tensor_type(DType::I32, &[2]));
    let out = builder.add_node(Op::QConv(attrs.clone()), vec![x, w, bias]).unwrap();
    let graph = builder.finish(out).unwrap();

    let biased: String =
        stages(graph).unwrap().iter().map(|stage| print_compute(stage.compute())).collect();
    let unbiased = lowered(Op::QConv(attrs), &[(DType::U8, &[1, 1, 4]), (DType::I8, &[2, 1, 2])]);

    golden::check("quant/qconv.txt", &[biased, unbiased].join("\n")).unwrap();
}
