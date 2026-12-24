//! Attention over kept keys and values: the caches it reads, and how far.

use super::CacheError;
use super::build::Derivation;
use super::rows::{Part, Rows};
use ptxc_core::{Axis, Dim, Shape};
use ptxc_graph::{
    AttentionAttrs, Causality, Layout, Op, Presence, ScatterMode, TensorScatterAttrs, TensorType,
    ValueId, ValueName,
};

/// The two tensors attention reads by position.
#[derive(Clone, Copy, Debug)]
enum Kept {
    Key,
    Value,
}

impl Kept {
    const fn name(self) -> &'static str {
        match self {
            Self::Key => "key",
            Self::Value => "value",
        }
    }
}

impl Derivation<'_> {
    /// Attention of the queries' rows `rows` along `axis` to the keys kept,
    /// this run's among them.
    pub(super) fn attention(
        &mut self,
        attrs: AttentionAttrs,
        read: Vec<(ValueId, Part)>,
        (axis, rows): (Axis, Rows),
    ) -> Result<(Op, Vec<ValueId>), CacheError> {
        let layer = self.caches.len() / 2;
        let mut operands = Vec::new();
        for (kept, (value, part)) in
            [None, Some(Kept::Key), Some(Kept::Value)].into_iter().zip(read)
        {
            let own = self.part(value, part)?;
            operands.push(match kept {
                Some(kept) => self.keep(own, (value, axis), (layer, kept))?,
                None => own,
            });
        }
        operands.push(self.visible(rows)?);
        let causality =
            if self.window.count(rows).get() == 1 { Causality::Full } else { Causality::Trailing };
        let attrs = AttentionAttrs { causality, nonpad_lengths: Presence::Present, ..attrs };
        Ok((Op::Attention(attrs), operands))
    }

    /// The cache of the source's `value` along `axis` once `rows`, this
    /// run's, are written into it.
    fn keep(
        &mut self,
        rows: ValueId,
        (value, axis): (ValueId, Axis),
        (layer, kept): (usize, Kept),
    ) -> Result<ValueId, CacheError> {
        let source = self.source.value(value).ty();
        let whole = TensorType::new(source.dtype(), source.shape().clone(), Layout::RowMajor);
        let before = self.builder.add_input(whole);
        let starts = self.per_sequence(self.start)?;
        let write = TensorScatterAttrs { axis, mode: ScatterMode::Linear };
        let after = self.add(Op::TensorScatter(write), &[before, rows, starts])?;
        for (value, when) in [(before, "past_key_values"), (after, "present")] {
            let name = format!("{when}.{layer}.{}", kept.name());
            self.builder.set_name(value, ValueName::new(name));
        }
        self.caches.push(after);
        Ok(after)
    }

    /// How many keys the last of `rows` sees, for each sequence.
    fn visible(&mut self, rows: Rows) -> Result<ValueId, CacheError> {
        let (first, more) = match (rows, self.last) {
            (Rows::Last, Some(last)) => (self.sum(self.start, last)?, Dim::new(1)),
            _ => (self.start, self.window.chunk),
        };
        let more = i64::try_from(more.get()).unwrap_or(i64::MAX);
        let more = self.add_integers(vec![more])?;
        let visible = self.sum(first, more)?;
        self.per_sequence(visible)
    }

    /// The one element of `scalar`, for each sequence of the batch.
    fn per_sequence(&mut self, scalar: ValueId) -> Result<ValueId, CacheError> {
        if self.window.batch.get() == 1 {
            return Ok(scalar);
        }
        self.add(Op::Expand(Shape::vector(self.window.batch)), &[scalar])
    }
}
