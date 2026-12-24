//! Matches attention subgraphs and replaces them with the fused attention op.

use ptxc_core::{DType, TensorData};
use ptxc_graph::{
    AttentionAttrs, AttentionLayout, AttentionMask, Causality, F32Attr, Graph, Presence, ValueDef,
    ValueId,
};

/// The fused op a matched chain becomes: heads laid out `(batch, heads,
/// sequence, head size)`, no cache or extra outputs, and the softmax in
/// f32, as ptxc computes every softmax (D43).
pub(crate) const fn fused_attention(scale: F32Attr, mask: AttentionMask) -> AttentionAttrs {
    AttentionAttrs {
        layout: AttentionLayout::Heads,
        mask,
        causality: Causality::Full,
        past: Presence::Absent,
        present: Presence::Absent,
        nonpad_lengths: Presence::Absent,
        qk_output: None,
        scale,
        softcap: None,
        softmax_precision: DType::F32,
    }
}

/// The value of `factor` if it is a constant holding one float element (f32,
/// f16 or bf16), of any shape that holds one, such as `[]` or `[1, 1, 1,
/// 1]`, as exports broadcast a scalar; else `None`.
///
/// BERT's export scales `Q * K^T` by `1/√64` this way, and the fused op
/// takes the factor as its `scale`; an RMS norm's epsilon is one too.
pub(crate) fn constant_scalar(graph: &Graph, factor: ValueId) -> Option<F32Attr> {
    let ValueDef::Constant(constant) = graph.value(factor).def() else { return None };
    let value = match graph.constant(constant).data() {
        TensorData::F32(values) => only(values)?,
        TensorData::F16(values) => only(values)?.to_f32(),
        TensorData::Bf16(values) => only(values)?.to_f32(),
        _ => return None,
    };
    Some(F32Attr::new(value))
}

/// The one element of `values`, if it has exactly one.
const fn only<T: Copy>(values: &[T]) -> Option<T> {
    match values {
        [value] => Some(*value),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::constant_scalar;
    use ptxc_graph::text::parse;
    use ptxc_graph::{F32Attr, Graph, ValueId};

    /// The graph `text`, and the second operand of its one `mul`.
    fn factor_of(text: &str) -> (Graph, ValueId) {
        let graph = parse(text, &[]).unwrap();
        let output = graph.outputs().iter().copied().next().unwrap();
        let node = graph.node(graph.producer(output).unwrap()).unwrap();
        let factor = node.operands().iter().copied().nth(1).unwrap();
        (graph, factor)
    }

    /// A graph scaling `%x: f32[2, 2]` by `%0`, given as `factor`.
    fn scaled_by(factor: &str, dtype: &str) -> String {
        format!(
            "graph(%x: {dtype}[2, 2]) {{\n  %0 = {factor}\n  %1 = mul %x, %0 : {dtype}[2, 2]\n  return %1\n}}\n"
        )
    }

    #[test]
    fn a_scalar_f32_constant_is_the_scale() {
        let (graph, factor) = factor_of(&scaled_by("const f32[] [0.125]", "f32"));

        assert_eq!(constant_scalar(&graph, factor), Some(F32Attr::new(0.125)));
    }

    #[test]
    fn a_constant_of_one_element_in_any_shape_is_the_scale() {
        let (graph, factor) = factor_of(&scaled_by("const f32[1, 1] [0.125]", "f32"));

        assert_eq!(constant_scalar(&graph, factor), Some(F32Attr::new(0.125)));
    }

    #[test]
    fn half_precision_constants_are_read_as_f32() {
        for dtype in ["f16", "bf16"] {
            let (graph, factor) = factor_of(&scaled_by(&format!("const {dtype}[] [0.125]"), dtype));

            assert_eq!(constant_scalar(&graph, factor), Some(F32Attr::new(0.125)), "{dtype}");
        }
    }

    #[test]
    fn a_constant_of_several_elements_is_no_scale() {
        let (graph, factor) = factor_of(&scaled_by("const f32[2] [0.125, 0.125]", "f32"));

        assert_eq!(constant_scalar(&graph, factor), None);
    }

    #[test]
    fn a_value_computed_at_run_time_is_no_scale() {
        let (graph, factor) = factor_of(
            "graph(%x: f32[2, 2], %s: f32[]) {\n  %0 = mul %x, %s : f32[2, 2]\n  return %0\n}\n",
        );

        assert_eq!(constant_scalar(&graph, factor), None);
    }
}
