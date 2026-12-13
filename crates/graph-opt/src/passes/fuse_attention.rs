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
/// into the one the export wrote. The compiler runs it once `Attention`
/// lowers as one stage (#289); until then its four stages lose the
/// epilogues the partitioner fuses into the unfused chain (D110).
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
