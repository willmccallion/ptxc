//! `State`: an input and an output that are one tensor, kept between runs.

use crate::graph::Graph;
use crate::node::NodeId;
use crate::ops::{Op, ScatterMode};
use crate::value::{GraphInputIndex, GraphOutputIndex, Use};
use thiserror::Error;

/// A tensor kept between runs, such as a cache of keys.
///
/// `input` is what the last run left, and `output` what this one leaves, in
/// the same memory, as XLA's `input_output_alias` donates an input's buffer
/// to an output.
///
/// The graph itself stays a function from one to the other, so whatever
/// interprets it needs to know nothing of states.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct State {
    /// The tensor before a run.
    pub input: GraphInputIndex,
    /// The tensor after it.
    pub output: GraphOutputIndex,
}

/// An input and output that cannot be one tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum StateError {
    /// The graph has no such input or output.
    #[error("the graph does not have both {:?} and {:?}", .0.input, .0.output)]
    Missing(State),
    /// The input and output differ in type.
    #[error("{:?} and {:?} differ in type, so they are not one tensor", .0.input, .0.output)]
    Type(State),
    /// The input or the output already belongs to a state.
    #[error("{:?} or {:?} is already kept between runs", .0.input, .0.output)]
    Taken(State),
    /// The input is read by something besides the update, which would find
    /// the elements the update had already replaced.
    #[error("{0:?} is read by more than the one update of it")]
    ReadElsewhere(GraphInputIndex),
    /// The output is not the input with some elements written over by a
    /// linear `TensorScatter`, which is all that can be done in place.
    #[error("{0:?} is not updated by one linear TensorScatter")]
    NotUpdated(GraphInputIndex),
}

impl Graph {
    /// The tensors kept between runs.
    pub fn states(&self) -> &[State] {
        &self.states
    }

    /// Makes `state`'s input and output one tensor, kept between runs.
    pub fn keep(&mut self, state: State) -> Result<(), StateError> {
        self.check_ends(state)?;
        let shares = |kept: &State| kept.input == state.input || kept.output == state.output;
        if self.states.iter().any(shares) {
            return Err(StateError::Taken(state));
        }
        self.states.push(state);
        Ok(())
    }

    /// Fails unless `state`'s input and output exist and have one type,
    /// stored in one layout.
    pub(crate) fn check_ends(&self, state: State) -> Result<(), StateError> {
        let ends = (self.inputs.get(state.input), self.outputs.get(state.output));
        let (Some(&input), Some(&output)) = ends else { return Err(StateError::Missing(state)) };
        if self.values[input].ty == self.values[output].ty {
            Ok(())
        } else {
            Err(StateError::Type(state))
        }
    }

    /// The node updating `state`, one of this graph's, in place: a linear
    /// `TensorScatter` that alone reads its input and makes its output.
    pub fn update_of(&self, state: State) -> Result<NodeId, StateError> {
        let not_updated = StateError::NotUpdated(state.input);
        let input = self.inputs[state.input];
        let node = match self.uses(input) {
            [Use::Operand { node, .. }] => *node,
            [] | [Use::GraphOutput(_)] => return Err(not_updated),
            _ => return Err(StateError::ReadElsewhere(state.input)),
        };
        let contents = self.node(node).ok_or(not_updated)?;
        let linear =
            matches!(contents.op(), Op::TensorScatter(attrs) if attrs.mode == ScatterMode::Linear);
        let from_input = contents.operands().iter().next() == Some(&input);
        let to_output = self.producer(self.outputs[state.output]) == Some(node);
        if linear && from_input && to_output { Ok(node) } else { Err(not_updated) }
    }

    /// Whether `node` updates one of the graph's states in place.
    pub fn updates_state(&self, node: NodeId) -> bool {
        self.states.iter().any(|&state| self.update_of(state) == Ok(node))
    }
}
