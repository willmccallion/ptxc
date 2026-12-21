//! Where a stage's inputs come from and where its output goes: a kernel's
//! global tensors, or, in a chain, a region of an earlier stage's output
//! held in shared memory, as TVM's stages computed at a consumer's loop
//! keep their realized region in a local buffer.

use super::context::Lowerer;
use super::region::Region;
use crate::compute::{ComputeDef, IterKind, IterVarId};
use crate::expr::ExprId;
use crate::stmt::BufferId;
use std::collections::HashMap;

/// The buffer an input of a stage is read from.
#[derive(Clone, Debug)]
pub(super) enum InputSource {
    /// A global tensor, a kernel parameter.
    Global(BufferId),
    /// An earlier stage's region, stored row-major over its coordinates
    /// from its origin.
    Region {
        /// The shared buffer holding it.
        buffer: BufferId,
        /// Where it starts and how far it extends.
        region: Region,
    },
}

impl InputSource {
    /// The buffer read.
    pub(super) const fn buffer(&self) -> BufferId {
        match self {
            Self::Global(buffer) | Self::Region { buffer, .. } => *buffer,
        }
    }
}

/// Where a stage's points sit in its kernel.
#[derive(Clone, Debug)]
pub(super) enum Placement {
    /// The kernel's own: its loops index the whole output.
    Root,
    /// Computed at a loop of a chain's root: its spatial loops index its
    /// region, offset by the region's origin along each spatial axis.
    Attached {
        /// Each spatial axis's origin.
        origins: HashMap<IterVarId, ExprId>,
        /// The region it fills.
        region: Region,
    },
}

impl Placement {
    /// The placement of `compute`'s points in `region`.
    pub(super) fn attached(compute: &ComputeDef, region: Region) -> Self {
        let spatial = compute
            .iter_vars()
            .iter_enumerated()
            .filter(|(_, iter)| iter.kind == IterKind::Spatial)
            .map(|(axis, _)| axis);
        let origins = spatial.zip(region.origin.iter().copied()).collect();
        Self::Attached { origins, region }
    }
}

impl Lowerer<'_, '_> {
    /// The flat position in `region`, stored row-major from its origin, of
    /// the element at `coordinates`, over the kernel's loops.
    pub(super) fn region_position(&mut self, region: &Region, coordinates: &[ExprId]) -> ExprId {
        let minus_one = self.constant(-1);
        let offsets: Vec<ExprId> = coordinates
            .iter()
            .zip(&region.origin)
            .map(|(&coordinate, &origin)| {
                let back = self.kernel.exprs.mul(origin, minus_one);
                self.kernel.exprs.add(coordinate, back)
            })
            .collect();
        self.linearize(&offsets, &region.extents)
    }
}
