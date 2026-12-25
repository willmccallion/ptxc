//! Causal attention from its mask: an exported decoder computes its causal
//! mask from constants, which this pass evaluates and recognises.

use crate::known::constant_value;
use crate::pass::{Pass, PassError, PassReport};
use ptxc_core::{DType, HostTensor, TensorData};
use ptxc_graph::{
    AttentionAttrs, AttentionLayout, AttentionMask, Causality, Graph, NodeId, Op, Presence,
    RewriteError, ValueId,
};
use std::collections::HashMap;
use std::num::FpCategory;

/// Makes each fused `Attention` whose additive mask is causal causal
/// attention without a mask (D118).
///
/// ONNX Runtime's attention fusion recognises GPT-2's mask so too, and
/// the kernel can then skip the keys every row hides. The mask must be computed from constants alone, as GPT-2's export
/// computes it from the input's shape, which import makes a constant; this
/// pass evaluates it with the reference interpreter. It is causal where,
/// over every query and key of a square attention without a past, it adds 0
/// to a key at or before the query and the type's lowest value, or negative
/// infinity, to one after. Adding that hides the key exactly as causality
/// does: every row sees at least its own key, so its exponential underflows
/// to 0 against the row's maximum.
#[derive(Clone, Copy, Debug)]
pub struct CausalAttention;

impl Pass for CausalAttention {
    fn name(&self) -> &'static str {
        "causal-attention"
    }

    fn run(&self, graph: &mut Graph) -> Result<PassReport, PassError> {
        let mut changed = false;
        let mut masks = Masks::default();
        for node in graph.topological_order()? {
            let Some((attrs, operands)) = masked_attention(graph, node) else { continue };
            let [query, key, value, mask] = operands;
            if !masks.is_causal(graph, mask, sequences(graph, [query, key]))? {
                continue;
            }
            let causal =
                AttentionAttrs { mask: AttentionMask::None, causality: Causality::Causal, ..attrs };
            replace(graph, node, (causal, vec![query, key, value]))?;
            changed = true;
        }
        graph.rewriter().compact();
        Ok(PassReport { changed })
    }
}

/// The masks seen so far. A decoder's layers share one, whose elements are
/// the square of its context.
#[derive(Default)]
struct Masks {
    evaluated: HashMap<ValueId, HostTensor>,
    /// Whether each is causal over so many queries and keys.
    judged: HashMap<(ValueId, [u64; 2]), bool>,
}

impl Masks {
    /// Whether `mask` is computed from constants alone and causal over
    /// `lengths` queries and keys.
    fn is_causal(
        &mut self,
        graph: &Graph,
        mask: ValueId,
        lengths: [u64; 2],
    ) -> Result<bool, PassError> {
        if let Some(&judged) = self.judged.get(&(mask, lengths)) {
            return Ok(judged);
        }
        let known = constant_value(graph, mask, &mut self.evaluated)?;
        let causal = known.is_some_and(|mask| is_causal(&mask, lengths));
        let _new = self.judged.insert((mask, lengths), causal);
        Ok(causal)
    }
}

/// `node`'s attributes and operands, if it is attention in the heads
/// layout with an additive mask and no cache or extra outputs.
fn masked_attention(graph: &Graph, node: NodeId) -> Option<(AttentionAttrs, [ValueId; 4])> {
    let found = graph.node(node)?;
    let Op::Attention(attrs) = found.op() else { return None };
    let plain = attrs.layout == AttentionLayout::Heads
        && attrs.mask == AttentionMask::Additive
        && attrs.causality == Causality::Full
        && [attrs.past, attrs.present, attrs.nonpad_lengths].iter().all(|p| *p == Presence::Absent)
        && attrs.qk_output.is_none();
    let operands: Vec<ValueId> = found.operands().iter().copied().collect();
    let operands = <[ValueId; 4]>::try_from(operands).ok()?;
    plain.then_some((*attrs, operands))
}

/// The query and key sequences' lengths, of `[batch, heads, sequence,
/// size]` operands.
fn sequences(graph: &Graph, [query, key]: [ValueId; 2]) -> [u64; 2] {
    let length = |value: ValueId| {
        let dims = graph.value(value).ty().shape().dims();
        dims.get(2).map_or(0, |dim| dim.get())
    };
    [length(query), length(key)]
}

/// Whether `mask`, broadcast over the leading axes, adds 0 to each key at
/// or before its query and hides each key after, over `queries` queries and
/// as many keys.
fn is_causal(mask: &HostTensor, [queries, keys]: [u64; 2]) -> bool {
    let dims: Vec<u64> = mask.shape().dims().iter().map(|dim| dim.get()).collect();
    let square = queries == keys && dims.ends_with(&[queries, keys]);
    let Some(values) = floats(mask.data()).filter(|_| square) else { return false };
    let hidden = lowest(mask.dtype());
    let width = usize::try_from(keys).unwrap_or(usize::MAX);
    values.chunks(width.max(1)).enumerate().all(|(row, columns)| {
        let query = row % width.max(1);
        columns
            .iter()
            .enumerate()
            .all(|(key, &value)| if key <= query { is_zero(value) } else { hides(value, hidden) })
    })
}

fn is_zero(value: f64) -> bool {
    value.classify() == FpCategory::Zero
}

/// Whether `value` is exactly `hidden` or negative infinity.
fn hides(value: f64, hidden: f64) -> bool {
    value.total_cmp(&hidden).is_eq() || value.total_cmp(&f64::NEG_INFINITY).is_eq()
}

/// A float tensor's elements as f64; `None` for other types.
fn floats(data: &TensorData) -> Option<Vec<f64>> {
    match data {
        TensorData::F32(values) => Some(values.iter().map(|&value| f64::from(value)).collect()),
        TensorData::F16(values) => Some(values.iter().map(|value| value.to_f64()).collect()),
        TensorData::Bf16(values) => Some(values.iter().map(|value| value.to_f64()).collect()),
        _ => None,
    }
}

/// The lowest finite f16, `torch.finfo(torch.float16).min`.
const F16_LOWEST: f64 = -65_504.0;

/// The lowest finite bf16, `torch.finfo(torch.bfloat16).min`: the largest
/// exponent with all seven mantissa bits set.
const BF16_LOWEST: f64 = -3.389_531_389_251_535_5e38;

/// The lowest finite value of a float type, which exporters add to hide a
/// key, as `torch.finfo(dtype).min`.
fn lowest(dtype: DType) -> f64 {
    match dtype {
        DType::F16 => F16_LOWEST,
        DType::Bf16 => BF16_LOWEST,
        _ => f64::from(f32::MIN),
    }
}

/// `node` replaced by causal attention over its first three operands.
fn replace(
    graph: &mut Graph,
    node: NodeId,
    (attrs, operands): (AttentionAttrs, Vec<ValueId>),
) -> Result<(), PassError> {
    let old = graph.node(node).map(|found| found.outputs().iter().copied().collect::<Vec<_>>());
    let mut rewriter = graph.rewriter();
    let new = rewriter.add_node(Op::Attention(attrs), operands).map_err(RewriteError::from)?;
    for (old, new) in old.unwrap_or_default().into_iter().zip(new) {
        rewriter.replace_all_uses(old, new)?;
    }
    rewriter.erase_node(node)?;
    Ok(())
}
