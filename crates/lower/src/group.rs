//! Lowers each group of a partitioned graph to its stages.

use crate::error::LowerError;
use crate::fuse::lower_group;
use crate::stage::LoweredGroup;
use ptxc_core::IndexVec;
use ptxc_graph::{GroupId, NodeId, Partitioned};

/// Every group lowered, in the partition's order: each group reads only
/// graph values computed by earlier groups. Each of the graph's states is
/// updated in place by one node, or refused.
pub fn lower(partitioned: &Partitioned) -> Result<IndexVec<GroupId, LoweredGroup>, LowerError> {
    let graph = partitioned.graph();
    for &state in graph.states() {
        let _updated: NodeId = graph.update_of(state)?;
    }
    partitioned
        .groups()
        .iter_enumerated()
        .map(|(id, group)| lower_group(graph, id, group))
        .collect()
}
