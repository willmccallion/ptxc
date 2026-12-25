//! Text for quantization ops. Parameters are `[u8, [scale, zero_point]]`
//! per tensor, `[i8, axis, [[scale, zero_point], ...]]` per axis, or
//! `[i4, axis, block, [[scale, zero_point], ...]]` per block.

use super::window::{conv_attrs, decode_conv};
use super::{AttrText, OpText};
use crate::ops::{DequantizeAttrs, Op, QConvAttrs, QMatMulAttrs, QuantizeAttrs, QuantizedOutput};
use crate::text::attr::{Attr, AttrValue, Attrs, TextWord, text_words};
use crate::text::error::ParseError;
use ptxc_core::float::Overflow;
use ptxc_core::{
    Affine, BlockMaps, BlockSize, Granularity, QuantDType, QuantParams, Scale, ZeroPoint,
};
use std::sync::Arc;

text_words! {
    QuantDType {
        QuantDType::I4 => "i4",
        QuantDType::I8 => "i8",
        QuantDType::U8 => "u8",
        QuantDType::I32 => "i32",
        QuantDType::F8E4M3Fn => "f8e4m3fn",
        QuantDType::F8E5M2 => "f8e5m2",
    }
}

fn affine_value(map: Affine) -> AttrValue {
    AttrValue::List(vec![AttrValue::float(map.scale.get()), AttrValue::int(map.zero_point.get())])
}

fn params_value(params: &QuantParams) -> AttrValue {
    let dtype = AttrValue::word(params.dtype().word());
    match params.granularity() {
        Granularity::PerTensor(map) => AttrValue::List(vec![dtype, affine_value(*map)]),
        Granularity::PerAxis { axis, maps } => AttrValue::List(vec![
            dtype,
            AttrValue::int(axis.index()),
            AttrValue::list(maps.iter().copied(), affine_value),
        ]),
        Granularity::PerBlock(blocks) => AttrValue::List(vec![
            dtype,
            AttrValue::int(blocks.axis.index()),
            AttrValue::int(blocks.block.get()),
            AttrValue::list(blocks.maps.iter().copied(), affine_value),
        ]),
    }
}

pub(super) fn encode_quantize(attrs: &QuantizeAttrs) -> OpText<'_> {
    OpText::new("quantize", move || {
        let mut fields = vec![("params", params_value(attrs.params()))];
        if matches!(attrs.params().dtype(), QuantDType::F8E4M3Fn | QuantDType::F8E5M2) {
            fields.push(("overflow", AttrValue::word(attrs.overflow().word())));
        }
        fields
    })
}

pub(super) fn encode_dequantize(attrs: &DequantizeAttrs) -> OpText<'_> {
    OpText::new("dequantize", || {
        vec![
            ("params", params_value(&attrs.params)),
            ("output", AttrValue::word(attrs.output.word())),
        ]
    })
}

/// A quantized result is written as `output=` its grid; a float one as
/// `result=` its type.
pub(super) fn encode_qmatmul(attrs: &QMatMulAttrs) -> OpText<'_> {
    OpText::new("qmatmul", || {
        vec![
            ("a", params_value(&attrs.a)),
            ("b", params_value(&attrs.b)),
            output_field(&attrs.output),
        ]
    })
}

pub(super) fn encode_qconv(attrs: &QConvAttrs) -> OpText<'_> {
    OpText::new("qconv", move || {
        let mut fields = conv_attrs(&attrs.conv);
        fields.extend([
            ("input", params_value(&attrs.input)),
            ("weights", params_value(&attrs.weights)),
            output_field(&attrs.output),
        ]);
        fields
    })
}

/// A quantized op's output: its grid as `output`, or its float type as
/// `result`.
fn output_field(output: &QuantizedOutput) -> AttrText {
    match output {
        QuantizedOutput::Quantized(params) => ("output", params_value(params)),
        QuantizedOutput::Float(dtype) => ("result", AttrValue::word(dtype.word())),
    }
}

pub(super) fn decode(name: &str, attrs: &mut Attrs) -> Option<Result<Op, ParseError>> {
    Some(match name {
        "quantize" => decode_quantize(attrs),
        "dequantize" => decode_dequantize(attrs),
        "qmatmul" => decode_qmatmul(attrs),
        "qconv" => decode_qconv(attrs),
        _ => return None,
    })
}

/// `overflow` is written only for FP8 grids, where it matters.
fn decode_quantize(attrs: &mut Attrs) -> Result<Op, ParseError> {
    let params = decode_params(&attrs.take("params")?)?;
    let overflow = match attrs.take_optional("overflow") {
        Some(overflow) => overflow.enumerated()?,
        None => Overflow::Saturate,
    };
    Ok(Op::Quantize(QuantizeAttrs::new(params, overflow)))
}

fn decode_dequantize(attrs: &mut Attrs) -> Result<Op, ParseError> {
    let params = decode_params(&attrs.take("params")?)?;
    let output = attrs.take("output")?.enumerated()?;
    Ok(Op::Dequantize(DequantizeAttrs { params, output }))
}

fn decode_qmatmul(attrs: &mut Attrs) -> Result<Op, ParseError> {
    let (a, b) = (decode_params(&attrs.take("a")?)?, decode_params(&attrs.take("b")?)?);
    let output = decode_output(attrs)?;
    Ok(Op::QMatMul(QMatMulAttrs { a, b, output }))
}

fn decode_qconv(attrs: &mut Attrs) -> Result<Op, ParseError> {
    Ok(Op::QConv(QConvAttrs {
        conv: decode_conv(attrs)?,
        input: decode_params(&attrs.take("input")?)?,
        weights: decode_params(&attrs.take("weights")?)?,
        output: decode_output(attrs)?,
    }))
}

/// A quantized op's output: a grid under `output`, or a float type under
/// `result`.
fn decode_output(attrs: &mut Attrs) -> Result<QuantizedOutput, ParseError> {
    Ok(match attrs.take_optional("output") {
        Some(params) => QuantizedOutput::Quantized(decode_params(&params)?),
        None => QuantizedOutput::Float(attrs.take("result")?.enumerated()?),
    })
}

fn decode_params(attr: &Attr) -> Result<QuantParams, ParseError> {
    let items = attr.items()?;
    let granularity = match items.as_slice() {
        [_, map] => Granularity::PerTensor(decode_affine(map)?),
        [_, axis, maps] => Granularity::PerAxis { axis: axis.axis()?, maps: decode_maps(maps)? },
        [_, axis, block, maps] => Granularity::PerBlock(Arc::new(BlockMaps {
            axis: axis.axis()?,
            block: BlockSize::new(block.u64()?).ok_or_else(|| block.bad("a block is not empty"))?,
            maps: decode_maps(maps)?,
        })),
        _ => {
            let forms = "expected [dtype, map], [dtype, axis, maps] or [dtype, axis, block, maps]";
            return Err(attr.bad(forms));
        }
    };
    let dtype = items[0].enumerated()?;
    QuantParams::new(dtype, granularity).map_err(|_| attr.bad("a zero point is out of range"))
}

fn decode_maps(maps: &Attr) -> Result<Vec<Affine>, ParseError> {
    maps.items()?.iter().map(decode_affine).collect()
}

fn decode_affine(map: &Attr) -> Result<Affine, ParseError> {
    let [scale, zero_point] = map.tuple::<2>()?;
    let zero_point = i32::try_from(zero_point.i64()?)
        .map_err(|_| zero_point.bad("a zero point must fit in i32"))?;
    Ok(Affine { scale: Scale::new(scale.f32()?), zero_point: ZeroPoint::new(zero_point) })
}
