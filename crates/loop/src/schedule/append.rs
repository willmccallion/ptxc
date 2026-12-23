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
            output_write: self.output_write,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::compute::{
        BinaryOp, ComputeBuilder, ComputeName, ReduceOp, TensorExpr, TensorName, TensorParamId,
        VarName,
    };
    use crate::expr::VarId;
    use crate::schedule::{LoopId, LoopTree, Primitive, Schedule, SplitFactor};
    use ptxc_core::{DType, Dim, Idx, Shape};
    use std::sync::Arc;

    /// `out[i, j] = sum over k of a[i, k] * b[k, j]` on 4 by 4 by 4, its
    /// depth split in steps of 2, `a` staged at each step and held in
    /// registers at each element of it, and `b` reindexed.
    fn staged_matmul() -> LoopTree {
        let mut compute = ComputeBuilder::new(ComputeName::new("matmul"));
        let square = || Shape::new(vec![Dim::new(4); 2]).unwrap();
        let left = compute.input(TensorName::new("a"), DType::F32, square());
        let right = compute.input(TensorName::new("b"), DType::F32, square());
        let (_, row) = compute.spatial(VarName::new("i"), Dim::new(4));
        let (column_axis, column) = compute.spatial(VarName::new("j"), Dim::new(4));
        let (depth_axis, depth) = compute.reduce_axis(VarName::new("k"), Dim::new(4));
        let product = TensorExpr::Binary(
            BinaryOp::Mul,
            Box::new(TensorExpr::load(left, vec![row, depth])),
            Box::new(TensorExpr::load(right, vec![depth, column])),
        );
        let body = Box::new(product);
        compute.output(
            TensorName::new("out"),
            TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![depth_axis], body },
        );
        let mut schedule = Schedule::new(Arc::new(compute.finish().unwrap()));
        let depth_loop = schedule.loops().nest()[2];
        let steps = schedule.split(depth_loop, vec![SplitFactor::new(2).unwrap()]).unwrap();
        let (left, right) = (TensorParamId::new(0), TensorParamId::new(1));
        let staging = [
            Primitive::CacheRead { tensor: left, at: steps[0] },
            Primitive::CacheLocal { tensor: left, at: steps[1] },
            Primitive::Reindex { tensor: right, groups: vec![vec![depth_axis, column_axis]] },
        ];
        for step in staging {
            schedule.apply(step).unwrap();
        }
        schedule.loops().clone()
    }

    #[test]
    fn a_staged_tree_appended_after_others_keeps_its_stages_at_its_own_loops() {
        let tree = staged_matmul();
        let before = staged_matmul();
        let mut exprs = before.exprs().clone();

        let appended = tree.appended(before.loops(), &mut exprs);

        let offset = before.loops().len();
        let moved = |id: LoopId| LoopId::new(id.index() + offset);
        assert_eq!(appended.caches()[0].at, moved(tree.caches()[0].at));
        assert_eq!(appended.local_caches()[0].at, moved(tree.local_caches()[0].at));
        let vars = |tree: &LoopTree, id| tree.exprs().vars(id);
        let shifted: Vec<_> = vars(&tree, tree.reindexed()[0].coordinates[0])
            .into_iter()
            .map(|var| VarId::new(var.index() + offset))
            .collect();
        assert_eq!(vars(&appended, appended.reindexed()[0].coordinates[0]), shifted);
    }
}
