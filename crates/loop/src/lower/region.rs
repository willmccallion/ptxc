//! The region of a stage computed at a loop of its chain's root: the box of
//! its output its readers read in one iteration of the loop, as Halide's
//! bound inference and TVM's `InferBound` find it. It is the box a tile
//! staged at the loop would hold (`cache.rs`), so it is measured the same
//! way.

use super::context::Lowerer;
use super::parts::KernelParts;
use crate::compute::{
    ChainStageId, ComputeChain, ComputeDef, IndexVar, IterKind, TensorName, TensorParamId,
};
use crate::expr::{ExprArena, ExprId, Interval, VarId};
use crate::schedule::{AttachError, LoopId, LoopTree, ScheduleError, shared_read};
use crate::stmt::KernelVar;
use ptxc_core::Dim;
use std::collections::HashMap;

/// A box of a stage's output: where it starts and how far it extends along
/// each of the output's coordinates.
#[derive(Clone, Debug, Default)]
pub(crate) struct Region {
    pub(crate) origin: Vec<ExprId>,
    pub(crate) extents: Vec<Dim>,
}

/// A read of a stage's output: its coordinates over the kernel's
/// variables, and the loops, with their extents, one iteration of the
/// attach loop runs, over which the coordinates span a box.
struct Read {
    coordinates: Vec<ExprId>,
    spanned: Vec<(VarId, Dim)>,
}

/// A stage computed at a loop of its chain's root.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct AttachedAt {
    pub(crate) stage: ChainStageId,
    pub(crate) at: LoopId,
}

/// Each of `attached`'s regions, in order, over the root's loops `tree`,
/// and the arena their origins are in: `tree`'s, extended. An origin reads
/// only the root's loops outside its stage's loop, which every iteration
/// inside it shares.
pub(crate) fn infer_regions(
    chain: &ComputeChain,
    tree: &LoopTree,
    attached: &[AttachedAt],
) -> Result<(ExprArena, Vec<Region>), AttachError> {
    let root = chain.stages()[chain.root()].compute();
    let mut parts = KernelParts::of(tree);
    let regions = Lowerer::measuring(&mut parts, root, tree).regions(chain, attached)?;
    Ok((parts.exprs, regions))
}

impl Lowerer<'_, '_> {
    /// Each of `attached`'s regions, in order, the lowerer the root's: the
    /// box its readers read, the root's over the loops one iteration of the
    /// stage's loop runs, an attached reader's over its own region.
    pub(super) fn regions(
        &mut self,
        chain: &ComputeChain,
        attached: &[AttachedAt],
    ) -> Result<Vec<Region>, AttachError> {
        let mut regions = Vec::new();
        for (position, found) in attached.iter().enumerate() {
            let region = self.region(chain, *found, (&attached[..position], &regions))?;
            regions.push(region);
        }
        Ok(regions)
    }

    /// `found`'s region: the one box every reader reads, inside its domain.
    fn region(
        &mut self,
        chain: &ComputeChain,
        found: AttachedAt,
        (earlier, regions): (&[AttachedAt], &[Region]),
    ) -> Result<Region, AttachError> {
        let compute = chain.stages()[found.stage].compute();
        // A stage other than the root gives one output (`ComputeChain::new`).
        let name = compute.outputs()[0].name.clone();
        let mut boxes = Vec::new();
        for (reader, input) in chain.readers(found.stage) {
            let read = if reader == chain.root() {
                self.root_read(input, found.at, &name)?
            } else {
                let place = earlier
                    .iter()
                    .position(|other| other.stage == reader)
                    .ok_or(AttachError::ReaderNotAttached { stage: found.stage, reader })?;
                if earlier[place].at != found.at {
                    return Err(AttachError::AtDiffers(name));
                }
                let read = (reader, input, &regions[place]);
                self.attached_read(chain, read, found.at, &name)?
            };
            boxes.push(self.read_box(&read, &name)?);
        }
        let (first, rest) = boxes.split_first().ok_or_else(|| AttachError::Unread(name.clone()))?;
        let same = |other: &Region| other.origin == first.origin && other.extents == first.extents;
        if !rest.iter().all(same) {
            return Err(AttachError::RegionsDiffer(name));
        }
        self.check_inside(first, compute.output_shape().dims(), &name)?;
        Ok(first.clone())
    }

    /// The root's read of its input `input` at `at`: its coordinates over
    /// the kernel's loops and the loops one iteration of `at` runs.
    fn root_read(
        &mut self,
        input: TensorParamId,
        at: LoopId,
        name: &TensorName,
    ) -> Result<Read, AttachError> {
        let index = one_index(self.compute, input, name)?;
        let coordinates = index
            .iter()
            .map(|&part| {
                let translated = self.translate(part);
                self.simplify(translated)
            })
            .collect();
        Ok(Read { coordinates, spanned: self.spanned(at) })
    }

    /// An attached reader's read of its input: its spatial axes over its
    /// own region, from its origin, and its reductions whole, each a new
    /// variable the loops one iteration of `at` runs add to.
    fn attached_read(
        &mut self,
        chain: &ComputeChain,
        (reader, input, region): (ChainStageId, TensorParamId, &Region),
        at: LoopId,
        name: &TensorName,
    ) -> Result<Read, AttachError> {
        let compute = chain.stages()[reader].compute();
        let index = one_index(compute, input, name)?;
        let mut spanned = self.spanned(at);
        let mut axes = HashMap::new();
        let mut spatial = region.origin.iter().zip(&region.extents);
        for (axis, iter) in compute.iter_vars().iter_enumerated() {
            let along = if iter.kind == IterKind::Spatial { spatial.next() } else { None };
            let (origin, extent) =
                along.map_or((None, iter.extent), |(&origin, &extent)| (Some(origin), extent));
            let var = self.kernel.vars.push(KernelVar::Loop(iter.name.clone()));
            if let Some(range) = Interval::of_loop(extent) {
                self.kernel.ranges.insert(var, range);
            }
            spanned.push((var, extent));
            let local = self.kernel.exprs.var(var);
            let coordinate = origin.map_or(local, |origin| self.kernel.exprs.add(origin, local));
            let _previous = axes.insert(axis, coordinate);
        }
        let mut coordinates = Vec::new();
        for &part in &index {
            let gathered = || AttachError::Gathered(name.clone());
            let found = |var: VarId| match compute.vars()[var] {
                IndexVar::Iter(axis) => axes.get(&axis).copied().ok_or_else(gathered),
                IndexVar::Loaded { .. } => Err(gathered()),
            };
            let imported = self.kernel.exprs.import(compute.exprs(), part, &found)?;
            coordinates.push(self.simplify(imported));
        }
        Ok(Read { coordinates, spanned })
    }

    /// The box `read`'s coordinates span over its loops: each coordinate's
    /// growth over them, from its value where they are all 0.
    fn read_box(&mut self, read: &Read, name: &TensorName) -> Result<Region, AttachError> {
        let mut region = Region { origin: Vec::new(), extents: Vec::new() };
        for &coordinate in &read.coordinates {
            let extent = self.tile_extent(coordinate, &read.spanned, name);
            region.extents.push(extent.map_err(|_| AttachError::NotAffine(name.clone()))?);
            region.origin.push(self.first_point(coordinate, &read.spanned));
        }
        Ok(region)
    }

    /// Fails unless `region` lies inside `dims` for every value of the loops
    /// outside it, where the stage's loads are proven in bounds (D40).
    fn check_inside(
        &self,
        region: &Region,
        dims: &[Dim],
        name: &TensorName,
    ) -> Result<(), AttachError> {
        let starts = region.origin.iter().map(|&origin| self.bounds(origin));
        let inside = starts
            .zip(&region.extents)
            .zip(dims)
            .all(|((start, &extent), &dim)| start.is_some_and(|start| fits(start, extent, dim)));
        if inside { Ok(()) } else { Err(AttachError::Overhangs(name.clone())) }
    }
}

/// Whether a box `extent` long from any start in `start` lies in `[0, dim)`.
fn fits(start: Interval, extent: Dim, dim: Dim) -> bool {
    let reach = i64::try_from(extent.get()).ok().and_then(|extent| start.max().checked_add(extent));
    let end = i64::try_from(dim.get()).ok();
    start.min() >= 0 && reach.zip(end).is_some_and(|(reach, end)| reach <= end)
}

/// The one unpadded index every load of `input` in `compute` reads.
fn one_index(
    compute: &ComputeDef,
    input: TensorParamId,
    name: &TensorName,
) -> Result<Vec<ExprId>, AttachError> {
    match shared_read(compute, input) {
        Ok((index, None)) => Ok(index),
        Err(ScheduleError::CacheGathered(_)) => Err(AttachError::Gathered(name.clone())),
        Ok((_, Some(_))) | Err(_) => Err(AttachError::Loads(name.clone())),
    }
}
