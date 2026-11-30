//! `TensorType`: data type, shape and layout of a value.

pub use ptxc_core::Layout;
use ptxc_core::{DType, Shape};

/// The type of a value: element type, static shape and layout.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct TensorType {
    dtype: DType,
    shape: Shape,
    layout: Layout,
}

impl TensorType {
    /// A tensor type.
    pub const fn new(dtype: DType, shape: Shape, layout: Layout) -> Self {
        Self { dtype, shape, layout }
    }

    /// The element type.
    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    /// The dimensions.
    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The memory order.
    pub const fn layout(&self) -> Layout {
        self.layout
    }

    /// The same type in `layout`.
    #[must_use]
    pub fn with_layout(self, layout: Layout) -> Self {
        Self { layout, ..self }
    }

    /// Whether `other` has this element type and shape, in any layout: what
    /// an op's type rule fixes, its outputs' layouts being the layout pass's
    /// to choose (D92).
    pub fn matches(&self, other: &Self) -> bool {
        self.dtype == other.dtype && self.shape == other.shape
    }
}

/// Whether `these` and `those` pair off one for one, each pair matching in
/// [`TensorType::matches`]'s sense.
pub(crate) fn types_match(these: &[TensorType], those: &[TensorType]) -> bool {
    these.len() == those.len() && these.iter().zip(those).all(|(this, that)| this.matches(that))
}
