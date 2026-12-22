//! Graph passes.

mod byte_weights;
mod canonicalize;
mod causal_attention;
mod const_fold;
mod cse;
mod dce;
mod fold_qdq;
mod fuse_attention;
mod layout;
mod pad_channels;
mod simplify;

pub use byte_weights::StoreByteWeightsDepthInnermost;
pub use canonicalize::Canonicalize;
pub use causal_attention::CausalAttention;
pub use const_fold::ConstFold;
pub use cse::Cse;
pub use dce::Dce;
pub use fold_qdq::FoldQdq;
pub use fuse_attention::FuseAttention;
pub use layout::ChooseLayouts;
pub use pad_channels::PadConvChannels;
pub use simplify::Simplify;

use crate::pass::{PassError, PassReport};
use crate::rewrite::{GreedyEngine, RewriteEngine, RewriteRule};
use ptxc_graph::Graph;

/// Applies `rules` with the greedy engine, reporting whether any applied.
fn rewrite_greedily(graph: &mut Graph, rules: &[RewriteRule]) -> Result<PassReport, PassError> {
    let applied = GreedyEngine.apply(graph, rules)?;
    Ok(PassReport { changed: !applied.is_empty() })
}

/// The byte runs a tile's fill copies asynchronously (D63), shortest first.
const RUN_BYTES: [u64; 3] = [4, 8, 16];

/// The operand a convolution reads its input at, and its weights.
const INPUT_OPERAND: usize = 0;
const WEIGHTS_OPERAND: usize = 1;
