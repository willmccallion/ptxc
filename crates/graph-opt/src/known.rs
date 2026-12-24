//! The values known before the graph runs: constants, and what is computed
//! from constants alone.

use crate::pass::PassError;
use ptxc_core::HostTensor;
use ptxc_graph::{Graph, TensorType, ValueDef, ValueId};
use ptxc_interp::evaluate_op;
use std::collections::HashMap;

/// `value`'s elements, if it is a constant or computed from constants
/// alone, each node evaluated once into `evaluated`.
pub(crate) fn constant_value(
    graph: &Graph,
    value: ValueId,
    evaluated: &mut HashMap<ValueId, HostTensor>,
) -> Result<Option<HostTensor>, PassError> {
    if let Some(known) = evaluated.get(&value) {
        return Ok(Some(known.clone()));
    }
    let node = match graph.value(value).def() {
        ValueDef::Constant(constant) => return Ok(Some(graph.constant(constant).clone())),
        ValueDef::Input(_) => return Ok(None),
        ValueDef::Output { node, .. } => node,
    };
    let Some(found) = graph.node(node) else { return Ok(None) };
    let mut operands = Vec::new();
    for &operand in found.operands() {
        let Some(tensor) = constant_value(graph, operand, evaluated)? else { return Ok(None) };
        operands.push(tensor);
    }
    let outputs: Vec<ValueId> = found.outputs().iter().copied().collect();
    let types: Vec<&TensorType> = outputs.iter().map(|&output| graph.value(output).ty()).collect();
    let operands: Vec<&HostTensor> = operands.iter().collect();
    let results = evaluate_op(found.op(), &operands, &types)?;
    for (output, tensor) in outputs.into_iter().zip(results) {
        let _previous = evaluated.insert(output, tensor);
    }
    Ok(evaluated.get(&value).cloned())
}
