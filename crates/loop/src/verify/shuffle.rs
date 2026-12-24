//! Checks a shuffle: every lane of its warp reaches it, and it copies an
//! element of a local buffer into another of the same type.

use super::{Scope, VerifyError, same_type};
use crate::expr::ExprId;
use crate::stmt::{BufferId, MemScope};

impl Scope<'_> {
    /// `target[target_index] <- shuffle_down source[source_index]`.
    pub(super) fn shuffle(
        &self,
        target: (BufferId, ExprId),
        source: (BufferId, ExprId),
    ) -> Result<(), VerifyError> {
        self.whole_warps()?;
        for (buffer, index) in [target, source] {
            let found = &self.kernel.buffers()[buffer];
            if found.scope != MemScope::Local {
                return Err(VerifyError::ShuffleNotLocal(found.name.clone()));
            }
            self.access(buffer, index)?;
        }
        let dtype = |buffer: BufferId| self.kernel.buffers()[buffer].dtype.get();
        same_type("a shuffle", dtype(target.0), dtype(source.0))
    }
}
