//! Graph passes.

mod canonicalize;
mod causal_attention;
mod const_fold;
mod cse;
mod dce;
mod fold_qdq;
mod fuse_attention;
mod layout;
mod simplify;

pub use canonicalize::Canonicalize;
pub use causal_attention::CausalAttention;
pub use const_fold::ConstFold;
pub use cse::Cse;
pub use dce::Dce;
pub use fold_qdq::FoldQdq;
pub use fuse_attention::FuseAttention;
pub use layout::ChooseLayouts;
pub use simplify::Simplify;

use crate::pass::{PassError, PassReport};
use crate::rewrite::{GreedyEngine, RewriteEngine, RewriteRule};
use ptxc_graph::Graph;

/// Applies `rules` with the greedy engine, reporting whether any applied.
fn rewrite_greedily(graph: &mut Graph, rules: &[RewriteRule]) -> Result<PassReport, PassError> {
    let applied = GreedyEngine.apply(graph, rules)?;
    Ok(PassReport { changed: !applied.is_empty() })
}
