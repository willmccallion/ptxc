//! Attention fusion: the chain an export writes attention as, one node.

use super::rewrite_greedily;
use crate::pass::{Pass, PassError, PassReport};
use crate::rewrite::attention;
use ptxc_graph::Graph;

/// Replaces each scaled dot-product attention chain with one `Attention`
/// node, as TensorRT and ONNX Runtime fuse it, so lowering sees attention
/// whole.
///
/// It runs before simplification, which merges the transpose it puts on K
/// into the one the export wrote. The compiler runs it once the tiled rule
/// (#290) schedules `Attention`'s one stage on tensor cores; until then a
/// thread a query row takes longer than the unfused chain's products
/// (D113).
#[derive(Clone, Copy, Debug)]
pub struct FuseAttention;

impl Pass for FuseAttention {
    fn name(&self) -> &'static str {
        "fuse-attention"
    }

    fn run(&self, graph: &mut Graph) -> Result<PassReport, PassError> {
        rewrite_greedily(graph, &attention())
    }
}
