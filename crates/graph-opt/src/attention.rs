//! Matches attention subgraphs and replaces them with the fused attention op.

use ptxc_graph::{F32Attr, Graph, ValueId};

/// The factor a `Mul` scales attention's scores by: the value of `factor`
/// if it is a constant holding one float element (f32, f16 or bf16), of any
/// shape that holds one, such as `[]` or `[1, 1, 1, 1]`, as exports
/// broadcast a scalar; else `None`.
///
/// BERT's export scales `Q * K^T` by `1/√64` this way, and the fused op
/// takes the factor as its `scale`.
pub(crate) fn score_scale(graph: &Graph, factor: ValueId) -> Option<F32Attr> {
    let _ = (graph, factor);
    todo!("exercise: #288")
}

#[cfg(test)]
mod tests {
    use super::score_scale;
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

        assert_eq!(score_scale(&graph, factor), Some(F32Attr::new(0.125)));
    }

    #[test]
    fn a_constant_of_one_element_in_any_shape_is_the_scale() {
        let (graph, factor) = factor_of(&scaled_by("const f32[1, 1] [0.125]", "f32"));

        assert_eq!(score_scale(&graph, factor), Some(F32Attr::new(0.125)));
    }

    #[test]
    fn half_precision_constants_are_read_as_f32() {
        for dtype in ["f16", "bf16"] {
            let (graph, factor) = factor_of(&scaled_by(&format!("const {dtype}[] [0.125]"), dtype));

            assert_eq!(score_scale(&graph, factor), Some(F32Attr::new(0.125)), "{dtype}");
        }
    }

    #[test]
    fn a_constant_of_several_elements_is_no_scale() {
        let (graph, factor) = factor_of(&scaled_by("const f32[2] [0.125, 0.125]", "f32"));

        assert_eq!(score_scale(&graph, factor), None);
    }

    #[test]
    fn a_value_computed_at_run_time_is_no_scale() {
        let (graph, factor) = factor_of(
            "graph(%x: f32[2, 2], %s: f32[]) {\n  %0 = mul %x, %s : f32[2, 2]\n  return %0\n}\n",
        );

        assert_eq!(score_scale(&graph, factor), None);
    }
}
