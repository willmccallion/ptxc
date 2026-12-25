//! A reindexed tile, a box in the iteration space as MetaSchedule's
//! `ReIndex` stages a read: that its coordinates cover every axis varying
//! across it, the input element each of its elements holds, and whether a
//! run of its elements is adjacent in the input.

use super::cache::{TileContents, tile_size};
use super::context::Lowerer;
use crate::compute::{IndexVar, IterVarId, TensorParamId};
use crate::expr::{ExprId, VarId};
use crate::schedule::ScheduleError;
use ptxc_core::{Dim, Rank};
use std::collections::HashMap;

/// The space a tile is a box in.
#[derive(Clone, Debug)]
pub(super) enum TileSpace {
    /// The input's: a coordinate per input axis, its index, at compute
    /// level `index`.
    Input { index: Vec<ExprId> },
    /// The iteration space: a coordinate per group of axes, fused
    /// row-major, placing the input element the compute-level `index`
    /// reads.
    Iteration { groups: Vec<Vec<IterVarId>>, index: Vec<ExprId> },
}

impl Lowerer<'_, '_> {
    /// Every axis a reindexed tile's index reads that varies across it,
    /// reading one of the `spanned` loops, is in one of its groups, so its
    /// coordinates place each element a load of `tensor` reads.
    pub(super) fn check_covered(
        &self,
        tensor: TensorParamId,
        space: &TileSpace,
        spanned: &[(VarId, Dim)],
    ) -> Result<(), ScheduleError> {
        let TileSpace::Iteration { groups, index } = space else { return Ok(()) };
        let compute = self.compute;
        let grouped = |axis: IterVarId| groups.iter().flatten().any(|&grouped| grouped == axis);
        let varies = |axis: IterVarId| {
            let read = self.kernel.exprs.vars(self.tree.axis_index(axis));
            read.into_iter().any(|var| spanned.iter().any(|&(spanned, _)| spanned == var))
        };
        for var in index.iter().flat_map(|&part| compute.exprs().vars(part)) {
            if let IndexVar::Iter(axis) = compute.vars()[var]
                && !grouped(axis)
                && varies(axis)
            {
                let tensor = compute.inputs()[tensor].name.clone();
                let axis = compute.iter_vars()[axis].name.clone();
                return Err(ScheduleError::ReindexUncovered { tensor, axis });
            }
        }
        Ok(())
    }

    /// The input's index of the element of a tile of `contents` at
    /// `coordinates`: the coordinates themselves, or, reindexed, the input's
    /// index with each group's axes at their places in its coordinate.
    pub(super) fn tile_read(
        &mut self,
        contents: &TileContents,
        coordinates: &[ExprId],
    ) -> Vec<ExprId> {
        let TileSpace::Iteration { index, .. } = &contents.space else {
            return coordinates.to_vec();
        };
        let axes = self.axes_at(contents, coordinates);
        index
            .iter()
            .map(|&part| {
                let read = self.translate_with(part, &axes);
                self.simplify(read)
            })
            .collect()
    }

    /// The axes the element of a tile of `contents` at `coordinates` places,
    /// at the values it gives them: those that alone index the input, or,
    /// reindexed, those of the groups.
    pub(super) fn axes_at(
        &mut self,
        contents: &TileContents,
        coordinates: &[ExprId],
    ) -> HashMap<IterVarId, ExprId> {
        let mut axes = HashMap::new();
        match &contents.space {
            TileSpace::Input { index } => {
                for (&part, &coordinate) in index.iter().zip(coordinates) {
                    axes.extend(self.compute.lone_axis(part).map(|axis| (axis, coordinate)));
                }
            }
            TileSpace::Iteration { groups, .. } => {
                for (group, &coordinate) in groups.iter().zip(coordinates) {
                    let extents = self.axis_extents(group);
                    let places = self.delinearize(coordinate, &extents);
                    axes.extend(group.iter().copied().zip(places));
                }
            }
        }
        axes
    }

    /// The values that lie in `[0, bound)` where the element of `contents`'
    /// tile at `coordinates`, which reads the input at `read`, is in the
    /// input: each part of `read` within its axis, and, reindexed, each
    /// coordinate within its group.
    pub(super) fn read_ranges(
        &self,
        contents: &TileContents,
        coordinates: &[ExprId],
        read: &[ExprId],
    ) -> Vec<(ExprId, Dim)> {
        let mut ranges = Vec::new();
        if let TileSpace::Iteration { groups, .. } = &contents.space {
            let totals = groups.iter().map(|group| Dim::new(tile_size(&self.axis_extents(group))));
            ranges.extend(coordinates.iter().copied().zip(totals));
        }
        let dims = self.compute.inputs()[contents.tensor].shape.dims();
        ranges.extend(read.iter().copied().zip(dims.iter().copied()));
        ranges
    }

    /// Whether `run` elements of a tile of `contents` adjacent along its
    /// innermost coordinate, from a multiple of `run`, are adjacent in the
    /// input's memory, from a multiple of `run`. A box of the input's axes
    /// runs along its last axis, which only row-major stores innermost.
    /// Reindexed, the innermost group's innermost axis then steps by one
    /// through a whole run, and must step the index of the axis stored
    /// innermost alike, and no other index: in channels-last, the channels
    /// (D92).
    pub(super) fn runs_in_input(&self, contents: &TileContents, run: u64) -> bool {
        let compute = self.compute;
        let dims = compute.inputs()[contents.tensor].shape.dims();
        let Some(innermost) = self.stored_innermost(contents.tensor) else { return false };
        if !dims[innermost].get().is_multiple_of(run) {
            return false;
        }
        let TileSpace::Iteration { groups, index } = &contents.space else {
            return innermost + 1 == dims.len();
        };
        let Some(group) = groups.last() else { return false };
        let whole_runs = group
            .last()
            .is_some_and(|&axis| compute.iter_vars()[axis].extent.get().is_multiple_of(run));
        whole_runs && self.steps_alone(group, (index, innermost), run)
    }

    /// The innermost coordinate of a tile of `contents` along which its input
    /// stores elements adjacent: for a box of the input's axes, the axis
    /// stored innermost; reindexed, the last group whose innermost axis steps
    /// that axis's index by one, and no other index.
    pub(super) fn input_adjacent_coordinate(&self, contents: &TileContents) -> Option<usize> {
        let innermost = self.stored_innermost(contents.tensor)?;
        let TileSpace::Iteration { groups, index } = &contents.space else {
            return Some(innermost);
        };
        groups.iter().rposition(|group| self.steps_alone(group, (index, innermost), 1))
    }

    /// The axis of `tensor` its layout stores innermost.
    fn stored_innermost(&self, tensor: TensorParamId) -> Option<usize> {
        let param = &self.compute.inputs()[tensor];
        let order = param.layout.memory_order(Rank::new(param.shape.dims().len()));
        order.last().map(|axis| axis.index())
    }

    /// Whether `group`'s innermost axis steps `index[innermost]` by `step`,
    /// and reads no other part of `index`.
    fn steps_alone(
        &self,
        group: &[IterVarId],
        (index, innermost): (&[ExprId], usize),
        step: u64,
    ) -> bool {
        let compute = self.compute;
        let Some(var) = group.last().and_then(|&axis| compute.axis_var(axis)) else {
            return false;
        };
        let reads_var = |part: ExprId| compute.exprs().vars(part).contains(&var);
        compute.exprs().steps_with(index[innermost], var, step)
            && index.iter().enumerate().all(|(at, &part)| at == innermost || !reads_var(part))
    }
}
