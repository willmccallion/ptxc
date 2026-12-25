//! The parts of a kernel every stage of it adds to: its index arena,
//! variables and their ranges, buffers and parameters.

use super::packed::in_memory;
use crate::compute::TensorName;
use crate::expr::{ExprArena, Interval, VarId, VarRanges};
use crate::schedule::{LoopAnnotation, LoopTree};
use crate::stmt::{Access, Buffer, BufferId, KernelParam, KernelVar, MemScope};
use ptxc_core::{ByteDType, DType, ElementCount, IndexVec, Shape};
use std::collections::HashMap;

/// What every stage of a kernel adds to: its expressions, variables,
/// buffers, parameters and the variables' ranges. Its arena starts as a
/// copy of the loop tree's, so axis indices and guards keep their ids;
/// kernel variable `v` is loop `v` for every loop the tree made.
pub(super) struct KernelParts {
    pub(super) exprs: ExprArena,
    pub(super) vars: IndexVec<VarId, KernelVar>,
    pub(super) buffers: IndexVec<BufferId, Buffer>,
    pub(super) params: Vec<KernelParam>,
    pub(super) ranges: VarRanges,
    /// Each shared buffer that reuses an earlier one's bytes, and that one.
    pub(super) reuses: HashMap<BufferId, BufferId>,
}

impl KernelParts {
    /// The parts of a kernel over `tree`'s loops: a variable for each loop
    /// it made, ranging over the loop's extent, a thread index where an
    /// axis binds it, and no buffers yet. A loop split or fused away has a
    /// variable no index reads.
    pub(super) fn of(tree: &LoopTree) -> Self {
        let mut vars = IndexVec::new();
        let mut ranges = VarRanges::new();
        for found in tree.loops() {
            let var = match found.annotation {
                LoopAnnotation::Bound(axis) => KernelVar::Thread { name: found.name.clone(), axis },
                _ => KernelVar::Loop(found.name.clone()),
            };
            let id: VarId = vars.push(var);
            if let Some(range) = Interval::of_loop(found.extent) {
                ranges.insert(id, range);
            }
        }
        Self {
            exprs: tree.exprs().clone(),
            vars,
            buffers: IndexVec::new(),
            params: Vec::new(),
            ranges,
            reuses: HashMap::new(),
        }
    }

    /// A new shared or local buffer.
    pub(super) fn scratch(
        &mut self,
        name: &str,
        dtype: DType,
        scope: MemScope,
        size: u64,
    ) -> BufferId {
        let name = TensorName::new(name);
        self.buffers.push(Buffer {
            name,
            dtype: ByteDType::holding(dtype),
            scope,
            size: ElementCount::new(size),
        })
    }

    /// A new global buffer, a kernel parameter `access` reads or writes: of
    /// `dtype`'s elements, or of the bytes they are packed in.
    pub(super) fn global(
        &mut self,
        name: TensorName,
        dtype: DType,
        shape: &Shape,
        access: Access,
    ) -> BufferId {
        let (dtype, size) = in_memory(dtype, shape.element_count());
        let buffer = self.buffers.push(Buffer { name, dtype, scope: MemScope::Global, size });
        self.params.push(KernelParam { buffer, access });
        buffer
    }
}
