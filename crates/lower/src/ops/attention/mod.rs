//! ONNX `Attention`: `Y` is one stage, the softmax sum over the keys of the
//! values by the scores `softcap(scale * Q K^T) + bias`, computed in one pass
//! as FlashAttention-2 does (D113). Present keys and values and the QK
//! intermediate are stages of their own, built only when read; the QK
//! softmax alone takes the scores and each row's maximum and sum of
//! exponentials as f32 intermediates first (D48).

mod geometry;
mod reads;

use super::NodeContext;
use crate::builder::{GroupBuilder, StageBuilder};
use crate::compose::{add, div, f32, mul, sub, unary};
use crate::error::LowerError;
use crate::ops::shape::shifted;
use crate::precision::convert;
use crate::stage::{Binding, IntermediateId, LoweredGroup};
use geometry::Geometry;
use ptxc_core::{DType, Dim, Shape};
use ptxc_graph::{AttentionAttrs, Causality, F32Attr, Presence, QkOutput, ValueId};
use ptxc_loop::{ExprId, ReduceOp, TensorExpr, UnaryOp};
use reads::{Point, bias, key_or_value, query};

/// `dims` as a shape; past `u64` the error `ComputeBuilder` would give.
fn shape(cx: &NodeContext<'_>, dims: &[Dim]) -> Result<Shape, LowerError> {
    Shape::new(dims.to_vec()).map_err(|source| cx.ill_formed(source.into()))
}

/// The `(batch, head, query, key)` spatial point of a stage over scores.
fn score_point(cx: &NodeContext<'_>, stage: &StageBuilder<'_>) -> Result<Point, LowerError> {
    match *stage.spatial() {
        [batch, head, at, key] => Ok([batch, head, at, key]),
        _ => Err(LowerError::Operands(cx.id)),
    }
}

/// `scale * sum over d of q * k` for score `[batch, head, query, key]`,
/// softcapped if `capped` and a cap is set.
fn scaled_scores(
    cx: &NodeContext<'_>,
    stage: &mut StageBuilder<'_>,
    (geometry, attrs): (&Geometry, &AttentionAttrs),
    [batch, head, at, key]: Point,
    capped: bool,
) -> Result<TensorExpr, LowerError> {
    let (d_axis, d) = stage.reduce_axis(geometry.head_size);
    let kv_head = geometry.kv_head(cx, stage, head)?;
    let q = query(cx, stage, geometry, [batch, head, at, d])?;
    let keys = (geometry.k, geometry.past_key, geometry.head_size);
    let k = key_or_value(cx, stage, geometry, keys, [batch, kv_head, key, d])?;
    let dot =
        TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![d_axis], body: Box::new(mul(q, k)) };
    let scaled = mul(f32(attrs.scale.get()), dot);
    let cap = attrs.softcap.map(F32Attr::get).filter(|&cap| capped && cap > 0.0);
    Ok(match cap {
        Some(cap) => mul(f32(cap), unary(UnaryOp::Tanh, div(scaled, f32(cap)))),
        None => scaled,
    })
}

/// The score at `point`: `softcap(scale * Q K^T)` plus the bias the mask,
/// causality and non-pad lengths give.
fn masked_scores(
    cx: &NodeContext<'_>,
    stage: &mut StageBuilder<'_>,
    (geometry, attrs): (&Geometry, &AttentionAttrs),
    point: Point,
) -> Result<TensorExpr, LowerError> {
    let scaled = scaled_scores(cx, stage, (geometry, attrs), point, true)?;
    Ok(match bias(cx, stage, geometry, point)? {
        Some(bias) => add(scaled, bias),
        None => scaled,
    })
}

/// The scores and each row's maximum and sum of exponentials.
struct Softmax {
    scores: IntermediateId,
    max: IntermediateId,
    sum: IntermediateId,
}

fn softmax(
    cx: &NodeContext<'_>,
    group: &mut GroupBuilder<'_>,
    geometry: &Geometry,
    attrs: &AttentionAttrs,
) -> Result<Softmax, LowerError> {
    let score_shape = shape(cx, &geometry.score_dims())?;
    let scores = group.intermediate(&score_shape);
    let mut stage = group.stage(cx.named("scores"), &score_shape);
    let point = score_point(cx, &stage)?;
    let biased = masked_scores(cx, &mut stage, (geometry, attrs), point)?;
    stage.output(Binding::Intermediate(scores), biased);
    let stage = cx.finish(stage)?;
    group.push(stage);
    let max = row_reduction(cx, group, geometry, (scores, None))?;
    let sum = row_reduction(cx, group, geometry, (scores, Some(max)))?;
    Ok(Softmax { scores, max, sum })
}

/// A stage reducing each row of `scores`: its maximum, or with the row's
/// maximum given, its sum of `exp(score - max)`.
fn row_reduction(
    cx: &NodeContext<'_>,
    group: &mut GroupBuilder<'_>,
    geometry: &Geometry,
    (scores, max): (IntermediateId, Option<IntermediateId>),
) -> Result<IntermediateId, LowerError> {
    let row_shape = shape(cx, &geometry.row_dims())?;
    let row = group.intermediate(&row_shape);
    let name = if max.is_some() { "sum" } else { "max" };
    let mut stage = group.stage(cx.named(name), &row_shape);
    let [batch, head, at, zero] = score_point(cx, &stage)?;
    let (key_axis, key) = stage.reduce_axis(geometry.total());
    let score = stage.load(Binding::Intermediate(scores), vec![batch, head, at, key]).expr;
    let (op, body) = match max {
        None => (ReduceOp::Max, score),
        Some(max) => {
            let max = stage.load(Binding::Intermediate(max), vec![batch, head, at, zero]).expr;
            (ReduceOp::Sum, unary(UnaryOp::Exp, sub(score, max)))
        }
    };
    stage.output(
        Binding::Intermediate(row),
        TensorExpr::Reduce { op, axes: vec![key_axis], body: Box::new(body) },
    );
    let stage = cx.finish(stage)?;
    group.push(stage);
    Ok(row)
}

/// `exp(score - max) / sum` at score `[batch, head, at, key]`.
fn probability(
    stage: &mut StageBuilder<'_>,
    softmax: &Softmax,
    [batch, head, at, key]: Point,
) -> TensorExpr {
    let zero = stage.constant(0);
    let score = stage.load(Binding::Intermediate(softmax.scores), vec![batch, head, at, key]).expr;
    let max = stage.load(Binding::Intermediate(softmax.max), vec![batch, head, at, zero]).expr;
    let sum = stage.load(Binding::Intermediate(softmax.sum), vec![batch, head, at, zero]).expr;
    div(unary(UnaryOp::Exp, sub(score, max)), sum)
}

/// The last key query `at` of `batch` sees, if causality or the non-pad
/// lengths say, and `geometry` without what that limit then carries.
fn limited(
    cx: &NodeContext<'_>,
    stage: &mut StageBuilder<'_>,
    geometry: &Geometry,
    [batch, at]: [ExprId; 2],
) -> Result<(Geometry, Option<ExprId>), LowerError> {
    let (lengths, offset) = match (geometry.causality, geometry.lengths) {
        (Causality::Causal, _) => {
            let own = shifted(stage.exprs(), at, cx.signed(geometry.past)?);
            return Ok((geometry.without_causality(), Some(own)));
        }
        (_, None) => return Ok((geometry.clone(), None)),
        (Causality::Full, Some(lengths)) => (lengths, stage.constant(-1)),
        (Causality::Trailing, Some(lengths)) => {
            (lengths, shifted(stage.exprs(), at, -cx.signed(geometry.q_sequence)?))
        }
    };
    let length = stage.loaded("length", Binding::Value(lengths), vec![batch]);
    let last = stage.exprs().add(length, offset);
    Ok((geometry.without_lengths(), Some(last)))
}

/// `Y`, laid out as `Y` is: the softmax sum over the keys of the values
/// by the masked scores (D113), each query seeing the keys up to its own
/// where attention is causal (D119), or to its batch's length.
fn output_stage(
    cx: &NodeContext<'_>,
    group: &mut GroupBuilder<'_>,
    (geometry, attrs): (&Geometry, &AttentionAttrs),
    y: ValueId,
) -> Result<(), LowerError> {
    let ty = cx.graph.value(y).ty();
    let mut stage = group.stage(cx.name(), ty.shape());
    let [batch, head, at, element] = geometry.y_point(cx, &mut stage)?;
    let (key_axis, key) = stage.reduce_axis(geometry.total());
    let (scored, visible) = limited(cx, &mut stage, geometry, [batch, at])?;
    let logit = masked_scores(cx, &mut stage, (&scored, attrs), [batch, head, at, key])?;
    let kv_head = geometry.kv_head(cx, &mut stage, head)?;
    let values = (geometry.v, geometry.past_value, geometry.v_head_size);
    let value = key_or_value(cx, &mut stage, geometry, values, [batch, kv_head, key, element])?;
    let weighted = TensorExpr::SoftmaxSum {
        axis: key_axis,
        logit: Box::new(logit),
        value: Box::new(value),
        visible,
    };
    stage.output(Binding::Value(y), convert(weighted, DType::F32, ty.dtype()));
    let stage = cx.finish(stage)?;
    group.push(stage);
    Ok(())
}

/// The past and current keys or values, `(batch, kv_head, total, size)`.
fn present_stage(
    cx: &NodeContext<'_>,
    group: &mut GroupBuilder<'_>,
    geometry: &Geometry,
    (output, source): (ValueId, (ValueId, Option<ValueId>, Dim)),
) -> Result<(), LowerError> {
    let ty = cx.graph.value(output).ty();
    let mut stage = group.stage(cx.named("present"), ty.shape());
    let point = score_point(cx, &stage)?;
    let read = key_or_value(cx, &mut stage, geometry, source, point)?;
    stage.output(Binding::Value(output), convert(read, DType::F32, ty.dtype()));
    let stage = cx.finish(stage)?;
    group.push(stage);
    Ok(())
}

/// The QK intermediate at the stage `kind` names. The softmax reads the
/// scores and row statistics `softmax` builds first; the others recompute
/// the scores.
fn qk_output(
    cx: &NodeContext<'_>,
    group: &mut GroupBuilder<'_>,
    (geometry, attrs): (&Geometry, &AttentionAttrs),
    (output, kind): (ValueId, QkOutput),
) -> Result<(), LowerError> {
    let scores = (geometry, attrs);
    match kind {
        QkOutput::MatMul => qk_stage(cx, group, output, |stage, point| {
            scaled_scores(cx, stage, scores, point, false)
        }),
        QkOutput::Softcapped => qk_stage(cx, group, output, |stage, point| {
            scaled_scores(cx, stage, scores, point, true)
        }),
        QkOutput::Masked => {
            qk_stage(cx, group, output, |stage, point| masked_scores(cx, stage, scores, point))
        }
        QkOutput::Softmax => {
            let statistics = softmax(cx, group, geometry, attrs)?;
            qk_stage(cx, group, output, |stage, point| Ok(probability(stage, &statistics, point)))
        }
    }
}

/// A stage writing `output`, `(batch, head, query, key)`, from the f32
/// value `score` gives at each point.
fn qk_stage(
    cx: &NodeContext<'_>,
    group: &mut GroupBuilder<'_>,
    output: ValueId,
    score: impl FnOnce(&mut StageBuilder<'_>, Point) -> Result<TensorExpr, LowerError>,
) -> Result<(), LowerError> {
    let ty = cx.graph.value(output).ty();
    let mut stage = group.stage(cx.named("qk"), ty.shape());
    let point = score_point(cx, &stage)?;
    let value = score(&mut stage, point)?;
    stage.output(Binding::Value(output), convert(value, DType::F32, ty.dtype()));
    let stage = cx.finish(stage)?;
    group.push(stage);
    Ok(())
}

/// `Attention`'s outputs: `Y`, then the present key and value if asked
/// for, then the QK intermediate if asked for; each built only if read.
pub(in crate::ops) fn attention(
    cx: &NodeContext<'_>,
    attrs: &AttentionAttrs,
) -> Result<LoweredGroup, LowerError> {
    let geometry = Geometry::of(cx, attrs)?;
    let outputs: Vec<ValueId> = cx.node.outputs().iter().copied().collect();
    let needed = |value: &&ValueId| cx.needed.contains(value);
    let mut group = cx.group();
    let mut rest = outputs.iter();
    if let Some(&y) = rest.next().filter(needed) {
        output_stage(cx, &mut group, (&geometry, attrs), y)?;
    }
    if attrs.present == Presence::Present {
        let keys = (geometry.k, geometry.past_key, geometry.head_size);
        let values = (geometry.v, geometry.past_value, geometry.v_head_size);
        for (output, source) in rest.by_ref().take(2).zip([keys, values]) {
            if needed(&output) {
                present_stage(cx, &mut group, &geometry, (*output, source))?;
            }
        }
    }
    if let (Some(kind), Some(&qk)) = (attrs.qk_output, rest.next().filter(needed)) {
        qk_output(cx, &mut group, (&geometry, attrs), (qk, kind))?;
    }
    Ok(group.finish())
}
