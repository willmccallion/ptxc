//! A stage's loop tree renumbered after the loops of the trees before it,
//! so one kernel numbers every stage's loops apart, as TVM's stages share
//! one function's variables once `compute_at` places them.

use super::loop_tree::{CacheRead, Guard, LocalCache, Loop, LoopId, LoopTree, Reindexed};
use crate::expr::{ExprArena, ExprId, VarId};
use ptxc_core::{Idx, IndexVec};
use std::convert::Infallible;

impl LoopTree {
    /// `self` with `before`'s loops first and its own after them, loop `l`
    /// becoming `l + before.len()`, and its indices built in `exprs`, an
    /// arena extending the one `before`'s indices are in, which the tree
    /// then holds a copy of.
    pub(crate) fn appended(&self, before: &IndexVec<LoopId, Loop>, exprs: &mut ExprArena) -> Self {
        let offset = before.len();
        let renumber = |id: LoopId| LoopId::new(id.index() + offset);
        let vars: IndexVec<LoopId, ExprId> =
            self.loops.ids().map(|id| exprs.var(Self::var_of(renumber(id)))).collect();
        let mut import = |id: ExprId| {
            let loop_var = |var: VarId| Ok::<_, Infallible>(vars[LoopId::new(var.index())]);
            let Ok(imported) = exprs.import(&self.exprs, id, &loop_var);
            imported
        };
        let axes = self.axes.iter().map(|&index| import(index)).collect();
        let guards = self
            .guards
            .iter()
            .map(|guard| Guard { index: import(guard.index), extent: guard.extent })
            .collect();
        let reindexed = self
            .reindexed
            .iter()
            .map(|found| Reindexed {
                coordinates: found.coordinates.iter().map(|&id| import(id)).collect(),
                ..found.clone()
            })
            .collect();
        Self {
            loops: before.iter().chain(&self.loops).cloned().collect(),
            nest: self.nest.iter().map(|&id| renumber(id)).collect(),
            exprs: exprs.clone(),
            axes,
            guards,
            caches: self
                .caches
                .iter()
                .map(|cache| CacheRead { at: renumber(cache.at), ..cache.clone() })
                .collect(),
            local_caches: self
                .local_caches
                .iter()
                .map(|local| LocalCache { at: renumber(local.at), ..*local })
                .collect(),
            reindexed,
            tensorized: self.tensorized.map(|mut tile| {
                tile.loops = tile.loops.map(renumber);
                tile
            }),
        }
    }
}
