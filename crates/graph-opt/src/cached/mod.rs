//! `cached`: a decoder that reads its whole context, made into one that
//! reads the next few tokens and keeps the keys and values of the rest.

mod attention;
mod build;
mod demand;
mod rows;

use crate::pass::PassError;
use build::Derivation;
use demand::Demands;
use ptxc_core::{Axis, Dim, ShapeError, TensorError};
use ptxc_graph::{Graph, NodeError, Op, StateError, ValueId};
use rows::Rows;
use thiserror::Error;

/// The axis of a decoder's output that its positions run along, as in
/// `[batch, position, vocabulary]`.
const OUTPUT_POSITIONS: Axis = Axis::new(1);

/// Why a graph has no cached form.
#[derive(Debug, Error)]
pub enum CacheError {
    /// The graph does not return one tensor with a row for each position.
    #[error("a decoder returns one tensor of [batch, position, ...]; this graph does not")]
    NotDecoder,
    /// A run of no tokens, or of more than the context holds.
    #[error("a run cannot read {} tokens of a context of {}", .chunk.get(), .context.get())]
    Chunk {
        /// The tokens a run would read.
        chunk: Dim,
        /// The positions the graph was given.
        context: Dim,
    },
    /// Nothing in the graph has keys and values to keep.
    #[error("the graph has no attention to keep the keys and values of")]
    NoAttention,
    /// An op that computes positions from each other, or is not known not to.
    #[error("{value} cannot be computed for some positions alone, being {op:?}")]
    Together {
        /// The op's output.
        value: String,
        /// The op, boxed so the error stays small.
        op: Box<Op>,
    },
    /// A value whose every position needs all of another's.
    #[error("each position of {value} needs {operand} at every position")]
    EveryPosition {
        /// The value.
        value: String,
        /// What it reads all of.
        operand: String,
    },
    /// Attention other than of a sequence to itself and what precedes it.
    #[error(
        "{0} is not causal attention of a sequence to itself, with neither a mask nor a cache \
         of its own"
    )]
    Attention(String),
    /// An input whose positions run along two of its axes.
    #[error("the positions run along more than one axis of the input {0}")]
    InputTwice(String),
    /// A value computed from constants could not be evaluated.
    #[error(transparent)]
    Evaluate(#[from] PassError),
    /// A node of the cached graph its type rule rejects.
    #[error(transparent)]
    Node(#[from] NodeError),
    /// A cache that cannot be kept.
    #[error(transparent)]
    State(#[from] StateError),
    /// A constant whose elements do not fill its shape.
    #[error(transparent)]
    Tensor(#[from] TensorError),
    /// A shape whose size overflows.
    #[error(transparent)]
    Shape(#[from] ShapeError),
}

/// The decoder `graph` as one run over `chunk` tokens: its logits after the
/// last of them, given the tokens and how many came before.
///
/// `graph` reads a whole context, as a model exports without a cache. Its
/// inputs are followed here by `start`, the position of the run's first
/// token, then, if a run reads several, by `last`, which of them the output
/// is wanted after, so a run may read fewer than `chunk`. Every attention's
/// keys and values are states, each of the whole context, so graphs of
/// different chunks take turns on one set of them. `start + chunk` may not
/// pass the context's end.
///
/// The output's rows are traced back to the inputs, op by op, each giving
/// which rows of its operands its own need, as `Halide`'s bounds inference
/// does for a region of a loop nest. An op that computes a position from
/// others has no such answer, and the graph is refused: only causal
/// attention may, whose keys and values come from the cache.
// NOTE: exporters write this form themselves, with past keys and values as
// inputs and present ones as outputs that grow with each token. ptxc derives
// it, because one export then gives every chunk length with fixed shapes,
// and a cache written in place (D161).
pub fn cached(graph: &Graph, chunk: Dim) -> Result<Graph, CacheError> {
    let window = Window::of(graph, chunk)?;
    let demands = Demands::of(graph, &window)?;
    Derivation::new(graph, &window, &demands)?.run()
}

/// The positions of `graph`'s context, a decoder that reads it whole.
pub fn decoder_context(graph: &Graph) -> Result<Dim, CacheError> {
    let Whole { context, .. } = Whole::of(graph)?;
    Ok(context)
}

/// What a decoder computes when it reads its whole context.
#[derive(Clone, Copy, Debug)]
struct Whole {
    /// The logits, `[batch, context, ...]`.
    output: ValueId,
    batch: Dim,
    context: Dim,
}

impl Whole {
    fn of(graph: &Graph) -> Result<Self, CacheError> {
        let outputs: Vec<ValueId> = graph.outputs().iter().copied().collect();
        let [output] = outputs[..] else { return Err(CacheError::NotDecoder) };
        let &[batch, context, ..] = graph.value(output).ty().shape().dims() else {
            return Err(CacheError::NotDecoder);
        };
        // Along an axis of 1, a position could not be told from a broadcast.
        if context.get() < 2 {
            return Err(CacheError::NotDecoder);
        }
        Ok(Self { output, batch, context })
    }
}

/// What a run computes of the graph.
#[derive(Clone, Copy, Debug)]
struct Window {
    /// The value whose rows are wanted.
    output: ValueId,
    /// The sequences run together.
    batch: Dim,
    /// The tokens a run reads.
    chunk: Dim,
}

impl Window {
    fn of(graph: &Graph, chunk: Dim) -> Result<Self, CacheError> {
        let Whole { output, batch, context } = Whole::of(graph)?;
        if chunk.get() == 0 || chunk > context {
            return Err(CacheError::Chunk { chunk, context });
        }
        Ok(Self { output, batch, chunk })
    }

    /// The rows the output is wanted at: the last token's.
    const fn output_rows(&self) -> Rows {
        if self.chunk.get() == 1 { Rows::Chunk } else { Rows::Last }
    }

    /// How many `rows` there are.
    const fn count(&self, rows: Rows) -> Dim {
        match rows {
            Rows::Chunk => self.chunk,
            Rows::Last => Dim::new(1),
        }
    }
}

/// `value` as an error names it: by the source model's name, or its id.
fn label(graph: &Graph, value: ValueId) -> String {
    let name = graph.value(value).name();
    name.map_or_else(|| format!("{value:?}"), |name| format!("%{}", name.as_str()))
}
