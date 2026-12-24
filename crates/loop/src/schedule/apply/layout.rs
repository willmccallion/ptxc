//! Applies `swizzle` and `pad_rows`, which place a staged tile's elements,
//! and `widen`, which picks the type it holds them in.

use crate::compute::{ComputeDef, TensorParamId};
use crate::schedule::error::ScheduleError;
use crate::schedule::loop_tree::{CacheRead, LoopTree};
use crate::schedule::primitive::RowPadding;
use crate::stmt::Swizzle;
use ptxc_core::ByteDType;

impl LoopTree {
    /// Places the bytes of `tensor`'s staged tile by `swizzle`.
    pub(crate) fn swizzle(
        &mut self,
        compute: &ComputeDef,
        tensor: TensorParamId,
        swizzle: Swizzle,
    ) -> Result<(), ScheduleError> {
        let input = compute.inputs().get(tensor).ok_or(ScheduleError::UnknownTensor(tensor))?;
        let cache = self
            .staged_mut(tensor)
            .ok_or_else(|| ScheduleError::SwizzleUnstaged(input.name.clone()))?;
        if cache.swizzle.is_some() {
            return Err(ScheduleError::AlreadySwizzled(input.name.clone()));
        }
        cache.swizzle = Some(swizzle);
        Ok(())
    }

    /// Follows each row of `tensor`'s staged tile with `padding` unused
    /// elements.
    pub(crate) fn pad_rows(
        &mut self,
        compute: &ComputeDef,
        tensor: TensorParamId,
        padding: RowPadding,
    ) -> Result<(), ScheduleError> {
        let input = compute.inputs().get(tensor).ok_or(ScheduleError::UnknownTensor(tensor))?;
        let cache = self
            .staged_mut(tensor)
            .ok_or_else(|| ScheduleError::PadUnstaged(input.name.clone()))?;
        if cache.row_padding.is_some() {
            return Err(ScheduleError::AlreadyPadded(input.name.clone()));
        }
        cache.row_padding = Some(padding);
        Ok(())
    }

    /// Holds `tensor`'s staged tile in the float type its loads are cast to.
    pub(crate) fn widen(
        &mut self,
        compute: &ComputeDef,
        tensor: TensorParamId,
    ) -> Result<(), ScheduleError> {
        let input = compute.inputs().get(tensor).ok_or(ScheduleError::UnknownTensor(tensor))?;
        let widened = compute
            .widened_dtype(tensor)
            .map(ByteDType::holding)
            .ok_or_else(|| ScheduleError::WidenRead(input.name.clone()))?;
        let cache = self
            .staged_mut(tensor)
            .ok_or_else(|| ScheduleError::WidenUnstaged(input.name.clone()))?;
        if cache.held == widened {
            return Err(ScheduleError::AlreadyWidened(input.name.clone()));
        }
        cache.held = widened;
        Ok(())
    }

    /// The stage of `tensor`, if it is staged.
    fn staged_mut(&mut self, tensor: TensorParamId) -> Option<&mut CacheRead> {
        self.caches.iter_mut().find(|cache| cache.tensor == tensor)
    }
}
