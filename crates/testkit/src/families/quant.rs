//! Quantization onto every grid type, per tensor, axis and block, and the
//! quantized products.
//!
//! A product of integer operands sums exactly and compares within one step,
//! its rescaling f32 where the reference's is f64. One of FP8 operands sums
//! in f32 and is held to that sum's error bound (D81).

use super::values::{Domain, axis_dims, tensor};
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;
use ptxc_core::float::Overflow;
use ptxc_core::{
    Affine, Axis, BlockMaps, BlockSize, DType, Dim, Granularity, HostTensor, QuantDType,
    QuantParams, Scale, ZeroPoint,
};
use ptxc_graph::{
    ConvAttrs, DequantizeAttrs, Dilation, Groups, Op, Padding, QConvAttrs, QMatMulAttrs,
    QuantizeAttrs, QuantizedOutput, Stride, WindowAxis,
};
use std::sync::Arc;

/// The grids a kernel can quantize onto: 4-bit ones it only reads (D174).
const GRIDS: [QuantDType; 4] =
    [QuantDType::I8, QuantDType::U8, QuantDType::F8E4M3Fn, QuantDType::F8E5M2];
const FLOATS: [DType; 3] = [DType::F32, DType::F16, DType::Bf16];

/// A map onto `dtype`'s grid: a scale from a few magnitudes, and a zero
/// point anywhere in the grid (0 for FP8 and `i32`, as ONNX requires).
fn affine(dtype: QuantDType) -> impl Strategy<Value = Affine> {
    let zero_point = match dtype {
        QuantDType::I4 => (-8_i32..=7).boxed(),
        QuantDType::I8 => (-128_i32..=127).boxed(),
        QuantDType::U8 => (0_i32..=255).boxed(),
        _ => Just(0).boxed(),
    };
    (select(vec![0.05_f32, 0.5, 1.0, 3.0]), zero_point).prop_map(|(scale, zero_point)| Affine {
        scale: Scale::new(scale),
        zero_point: ZeroPoint::new(zero_point),
    })
}

/// Parameters on `dtype`'s grid: one map, or one per index along `axis`
/// if given, with `extent` indices.
fn params(dtype: QuantDType, along: Option<(usize, u64)>) -> BoxedStrategy<QuantParams> {
    match along {
        None => affine(dtype)
            .prop_map(move |map| QuantParams::new(dtype, Granularity::PerTensor(map)).unwrap())
            .boxed(),
        Some((axis, extent)) => vec(affine(dtype), usize::try_from(extent).unwrap())
            .prop_map(move |maps| {
                let granularity = Granularity::PerAxis { axis: Axis::new(axis), maps };
                QuantParams::new(dtype, granularity).unwrap()
            })
            .boxed(),
    }
}

/// A map for each block of `block` along `axis` of `dims`, and for each index
/// along the others.
fn block_params(
    dtype: QuantDType,
    dims: &[u64],
    (axis, block): (usize, u64),
) -> impl Strategy<Value = QuantParams> + use<> {
    let block = BlockSize::new(block).unwrap();
    let mut blocks = dims.to_vec();
    blocks[axis] = block.blocks_in(Dim::new(dims[axis])).get();
    let count = usize::try_from(blocks.iter().product::<u64>()).unwrap();
    vec(affine(dtype), count).prop_map(move |maps| {
        let granularity =
            Granularity::PerBlock(Arc::new(BlockMaps { axis: Axis::new(axis), block, maps }));
        QuantParams::new(dtype, granularity).unwrap()
    })
}

/// Per tensor, or along a random axis of `dims` per element or per block of
/// up to four.
fn params_for(dtype: QuantDType, dims: &[u64]) -> BoxedStrategy<QuantParams> {
    let rank = dims.len();
    let (by_axis, by_block) = (dims.to_vec(), dims.to_vec());
    prop_oneof![
        params(dtype, None),
        (0..rank).prop_flat_map(move |axis| params(dtype, Some((axis, by_axis[axis])))),
        (0..rank, 1_u64..=4).prop_flat_map(move |place| block_params(dtype, &by_block, place)),
    ]
    .boxed()
}

fn overflow() -> impl Strategy<Value = Overflow> {
    prop_oneof![Just(Overflow::Saturate), Just(Overflow::NonFinite)]
}

/// `QuantizeLinear` to every quantized type a kernel writes, per tensor, axis and
/// block.
pub fn quantize_cases() -> impl Strategy<Value = (Op, Vec<HostTensor>)> {
    (select(GRIDS.to_vec()), select(FLOATS.to_vec()), axis_dims(), overflow())
        .prop_flat_map(|(grid, dtype, dims, overflow)| {
            let input = tensor(dtype, dims.clone(), Domain::Any);
            (params_for(grid, &dims), input, Just(overflow))
        })
        .prop_map(|(params, input, overflow)| {
            (Op::Quantize(QuantizeAttrs::new(params, overflow)), vec![input])
        })
}

/// `DequantizeLinear` from every quantized type, per tensor, axis and block.
pub fn dequantize_cases() -> impl Strategy<Value = (Op, Vec<HostTensor>)> {
    let grids = [GRIDS.to_vec(), vec![QuantDType::I4, QuantDType::I32]].concat();
    (select(grids), select(FLOATS.to_vec()), axis_dims())
        .prop_flat_map(|(grid, output, dims)| {
            let input = tensor(grid.dtype(), dims.clone(), Domain::Any);
            (params_for(grid, &dims), Just(output), input)
        })
        .prop_map(|(params, output, input)| {
            (Op::Dequantize(DequantizeAttrs { params, output }), vec![input])
        })
}

fn integer_grid() -> impl Strategy<Value = QuantDType> {
    prop_oneof![Just(QuantDType::I8), Just(QuantDType::U8)]
}

fn fp8_grid() -> impl Strategy<Value = QuantDType> {
    prop_oneof![Just(QuantDType::F8E4M3Fn), Just(QuantDType::F8E5M2)]
}

/// The grids a quantized product's operands are on, and what it gives:
/// integer operands requantized onto an integer grid or dequantized to a
/// float type, or FP8 operands dequantized (D72).
fn product_grids() -> impl Strategy<Value = (QuantDType, QuantDType, Result<QuantDType, DType>)> {
    let floats = || select(FLOATS.to_vec());
    prop_oneof![
        (integer_grid(), integer_grid(), integer_grid()).prop_map(|(a, b, y)| (a, b, Ok(y))),
        (integer_grid(), integer_grid(), floats()).prop_map(|(a, b, y)| (a, b, Err(y))),
        (fp8_grid(), fp8_grid(), floats()).prop_map(|(a, b, y)| (a, b, Err(y))),
    ]
}

/// `[rows, inner] x [inner, columns]`, `a`'s maps maybe per row and `b`'s
/// maybe per column, requantized or dequantized.
pub fn qmatmul_cases() -> impl Strategy<Value = (Op, Vec<HostTensor>)> {
    let extent = 0_u64..=3;
    (product_grids(), [extent.clone(), extent.clone(), extent], any::<[bool; 2]>())
        .prop_flat_map(|((a, b, y), [rows, inner, columns], per_axis)| {
            let a_params = params(a, per_axis[0].then_some((0, rows)));
            let b_params = params(b, per_axis[1].then_some((1, columns)));
            let output = match y {
                Ok(grid) => params(grid, None).prop_map(QuantizedOutput::Quantized).boxed(),
                Err(dtype) => Just(QuantizedOutput::Float(dtype)).boxed(),
            };
            let lhs = tensor(a.dtype(), vec![rows, inner], Domain::Any);
            let rhs = tensor(b.dtype(), vec![inner, columns], Domain::Any);
            (a_params, b_params, output, lhs, rhs)
        })
        .prop_map(|(a, b, output, lhs, rhs)| {
            (Op::QMatMul(QMatMulAttrs { a, b, output }), vec![lhs, rhs])
        })
}

/// A window axis with `stride` and `pad` on both sides.
pub const fn window(stride: u64, pad: u64) -> WindowAxis {
    WindowAxis {
        stride: Stride::new(stride).unwrap(),
        dilation: Dilation::new(1).unwrap(),
        pad_begin: Padding::new(pad),
        pad_end: Padding::new(pad),
    }
}

/// A 1-D convolution of 1 or 2 channels, weights maybe per output channel,
/// requantized or dequantized as a product is (D72), and an optional bias:
/// `i32` on a quantized result, of its type on a float one.
pub fn qconv_cases() -> impl Strategy<Value = (Op, Vec<HostTensor>)> {
    let shape = (1_u64..=2, 1_u64..=2, 2_u64..=5, 1_u64..=2, 1_u64..=2, 0_u64..=1);
    (product_grids(), shape, any::<[bool; 2]>())
        .prop_flat_map(|((x, w, y), (channels, features, length, kernel, stride, pad), flags)| {
            let conv =
                ConvAttrs { axes: vec![window(stride, pad)], groups: Groups::new(1).unwrap() };
            let weights_params = params(w, flags[0].then_some((0, features)));
            let (output, bias_dtype) = match y {
                Ok(grid) => {
                    (params(grid, None).prop_map(QuantizedOutput::Quantized).boxed(), DType::I32)
                }
                Err(dtype) => (Just(QuantizedOutput::Float(dtype)).boxed(), dtype),
            };
            let bias =
                vec(tensor(bias_dtype, vec![features], Domain::Moderate), usize::from(flags[1]));
            (
                Just(conv),
                params(x, None),
                weights_params,
                output,
                tensor(x.dtype(), vec![1, channels, length], Domain::Any),
                tensor(w.dtype(), vec![features, channels, kernel], Domain::Any),
                bias,
            )
        })
        .prop_map(|(conv, input, weights, output, x, w, bias)| {
            let attrs = QConvAttrs { conv, input, weights, output };
            (Op::QConv(attrs), [vec![x, w], bias].concat())
        })
}
