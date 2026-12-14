//! `Pattern`: the left-hand side of a rule, matched against the graph.

use ptxc_graph::{Graph, Node, NodeId, ValueDef, ValueId};
use std::collections::HashMap;

/// A name a pattern binds a value to, for the guard and template to read.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Capture(pub(crate) &'static str);

/// A tree of ops over captured values, as MLIR's declarative rewrite
/// patterns are.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum Pattern {
    /// Any value.
    Any(Capture),
    /// A constant.
    Constant(Capture),
    /// The only output of a node whose op has the mnemonic `op`, reading
    /// operands that match `operands` in order.
    Op {
        /// The op's mnemonic in the text format, such as `reshape`.
        op: &'static str,
        /// One pattern per operand.
        operands: Vec<Self>,
        /// The name the output is bound to.
        capture: Capture,
    },
    /// The only output of a node whose op has the mnemonic `op`, reading
    /// two operands that match `operands` in either order, as e-graph
    /// matchers treat commutative ops.
    // NOTE: an e-graph matcher, as egg's, backtracks over every choice of
    // order in the whole pattern. Here each commutative node keeps the
    // first order whose operands match, and its siblings do not revisit
    // it; patterns give each pair operands that only one order matches,
    // such as an op and a constant, so the first order is the only one.
    Commutative {
        /// The op's mnemonic in the text format, such as `mul`.
        op: &'static str,
        /// The patterns of the two operands, in either order.
        operands: Box<[Self; 2]>,
        /// The name the output is bound to.
        capture: Capture,
    },
}

/// The values a match bound, by capture.
pub(crate) type Bindings = HashMap<Capture, ValueId>;

impl Pattern {
    /// The bindings under which `self` matches `value` in `graph`, if it
    /// does. A capture appearing twice must bind the same value both times.
    pub(crate) fn matches(&self, graph: &Graph, value: ValueId) -> Option<Bindings> {
        let mut bindings = Bindings::new();
        self.bind(graph, value, &mut bindings).then_some(bindings)
    }

    /// The nodes a match with `bindings` covers, each before the nodes it
    /// reads.
    pub(crate) fn nodes(&self, graph: &Graph, bindings: &Bindings) -> Vec<NodeId> {
        let mut nodes = Vec::new();
        self.collect_nodes(graph, bindings, &mut nodes);
        nodes
    }

    fn collect_nodes(&self, graph: &Graph, bindings: &Bindings, nodes: &mut Vec<NodeId>) {
        let (operands, capture): (&[Self], _) = match self {
            Self::Any(_) | Self::Constant(_) => return,
            Self::Op { operands, capture, .. } => (operands, capture),
            Self::Commutative { operands, capture, .. } => (operands.as_slice(), capture),
        };
        nodes.extend(bindings.get(capture).and_then(|&value| graph.producer(value)));
        for operand in operands {
            operand.collect_nodes(graph, bindings, nodes);
        }
    }

    fn bind(&self, graph: &Graph, value: ValueId, bindings: &mut Bindings) -> bool {
        match self {
            Self::Any(capture) => bound(bindings, *capture, value),
            Self::Constant(capture) => {
                matches!(graph.value(value).def(), ValueDef::Constant(_))
                    && bound(bindings, *capture, value)
            }
            Self::Op { op, operands, capture } => {
                let Some(node) = sole_output_of(graph, value, op) else { return false };
                operands.len() == node.operands().len()
                    && operands
                        .iter()
                        .zip(node.operands().iter())
                        .all(|(pattern, &operand)| pattern.bind(graph, operand, bindings))
                    && bound(bindings, *capture, value)
            }
            Self::Commutative { op, operands, capture } => {
                let Some(node) = sole_output_of(graph, value, op) else { return false };
                let operand_values: Vec<ValueId> = node.operands().iter().copied().collect();
                let [a, b] = operand_values[..] else { return false };
                let [first, second] = operands.as_ref();
                [(a, b), (b, a)].into_iter().any(|(lhs, rhs)| {
                    let mut attempt = bindings.clone();
                    let matched = first.bind(graph, lhs, &mut attempt)
                        && second.bind(graph, rhs, &mut attempt)
                        && bound(&mut attempt, *capture, value);
                    if matched {
                        *bindings = attempt;
                    }
                    matched
                })
            }
        }
    }
}

/// The node producing `value`, if `value` is its only output and its op has
/// the mnemonic `op`.
fn sole_output_of<'g>(graph: &'g Graph, value: ValueId, op: &str) -> Option<&'g Node> {
    let node = graph.producer(value).and_then(|node| graph.node(node))?;
    (node.outputs().len() == 1 && node.op().mnemonic() == op).then_some(node)
}

/// Binds `capture` to `value` unless it is bound to another value already.
fn bound(bindings: &mut Bindings, capture: Capture, value: ValueId) -> bool {
    *bindings.entry(capture).or_insert(value) == value
}

#[cfg(test)]
mod tests {
    use super::{Capture, Pattern};
    use ptxc_graph::text::parse;
    use ptxc_graph::{Graph, ValueId};

    fn graph(text: &str) -> Graph {
        parse(text, &[]).unwrap()
    }

    fn output(graph: &Graph) -> ValueId {
        graph.outputs().iter().copied().next().unwrap()
    }

    fn any(name: &'static str) -> Pattern {
        Pattern::Any(Capture(name))
    }

    fn op(op: &'static str, operands: Vec<Pattern>, capture: &'static str) -> Pattern {
        Pattern::Op { op, operands, capture: Capture(capture) }
    }

    #[test]
    fn a_nested_pattern_binds_every_value_it_names() {
        let graph = graph(
            "graph(%x: f32[4]) {\n  %0 = neg %x : f32[4]\n  %1 = abs %0 : f32[4]\n  return %1\n}\n",
        );
        let pattern = op("abs", vec![op("neg", vec![any("x")], "negated")], "y");

        let bindings = pattern.matches(&graph, output(&graph)).unwrap();

        assert_eq!(bindings[&Capture("x")], graph.inputs().iter().copied().next().unwrap());
        assert_eq!(bindings[&Capture("y")], output(&graph));
        assert_eq!(bindings.len(), 3);
        assert!(
            op("abs", vec![op("exp", vec![any("x")], "e")], "y")
                .matches(&graph, output(&graph))
                .is_none()
        );
    }

    #[test]
    fn a_capture_named_twice_must_bind_one_value() {
        let same = graph("graph(%a: f32[4]) {\n  %0 = add %a, %a : f32[4]\n  return %0\n}\n");
        let different =
            graph("graph(%a: f32[4], %b: f32[4]) {\n  %0 = add %a, %b : f32[4]\n  return %0\n}\n");
        let doubled = op("add", vec![any("x"), any("x")], "y");

        assert!(doubled.matches(&same, output(&same)).is_some());
        assert!(doubled.matches(&different, output(&different)).is_none());
    }

    fn commutative(op: &'static str, operands: [Pattern; 2], capture: &'static str) -> Pattern {
        Pattern::Commutative { op, operands: Box::new(operands), capture: Capture(capture) }
    }

    #[test]
    fn a_commutative_op_matches_its_operands_in_either_order() {
        let pattern = commutative("mul", [any("x"), Pattern::Constant(Capture("c"))], "y");
        for text in [
            "graph(%x: f32[4]) {\n  %0 = const f32[] [0.5]\n  %1 = mul %x, %0 : f32[4]\n  return %1\n}\n",
            "graph(%x: f32[4]) {\n  %0 = const f32[] [0.5]\n  %1 = mul %0, %x : f32[4]\n  return %1\n}\n",
        ] {
            let graph = graph(text);

            let bindings = pattern.matches(&graph, output(&graph)).unwrap();

            assert_eq!(bindings[&Capture("x")], graph.inputs().iter().copied().next().unwrap());
        }
    }

    #[test]
    fn a_failed_order_leaves_no_bindings_behind() {
        let graph = graph(
            "graph(%a: f32[4], %b: f32[4]) {\n  %0 = neg %b : f32[4]\n  %1 = add %0, %a : f32[4]\n  return %1\n}\n",
        );
        let pattern = commutative("add", [any("x"), op("neg", vec![any("z")], "n")], "y");

        let bindings = pattern.matches(&graph, output(&graph)).unwrap();

        let a = graph.inputs().iter().copied().next().unwrap();
        assert_eq!(bindings[&Capture("x")], a);
        assert_eq!(bindings.len(), 4);
    }

    #[test]
    fn a_constant_pattern_matches_only_constants() {
        let graph = graph("graph(%x: f32[4]) {\n  %0 = neg %x : f32[4]\n  return %0\n}\n");

        assert!(
            op("neg", vec![Pattern::Constant(Capture("c"))], "y")
                .matches(&graph, output(&graph))
                .is_none()
        );
    }

    #[test]
    fn an_op_matches_only_with_one_output_and_as_many_operands() {
        let split = graph(
            "graph(%x: f32[4]) {\n  %0, %1 = split<axis=0, sizes=[2, 2]> %x : f32[2], f32[2]\n  return %0\n}\n",
        );
        let negated = graph("graph(%x: f32[4]) {\n  %0 = neg %x : f32[4]\n  return %0\n}\n");

        assert!(op("split", vec![any("x")], "y").matches(&split, output(&split)).is_none());
        assert!(op("neg", vec![], "y").matches(&negated, output(&negated)).is_none());
        assert!(
            op("neg", vec![any("x"), any("z")], "y").matches(&negated, output(&negated)).is_none()
        );
        assert!(op("neg", vec![any("x")], "y").matches(&negated, output(&negated)).is_some());
    }
}
