//! The rules on computing in fragments, each broken by hand: an update's
//! type, a pack's shapes, and which tiles an update reads beside it.

#![allow(clippy::unwrap_used, reason = "test code: a panic is a test failure")]

use super::{VerifyError, verify};
use crate::compute::{Scalar, TensorName, VarName};
use crate::stmt::{
    Buffer, FragmentShape, FragmentTile, KernelVar, LoweredKernel, MemScope, Stmt, ValueExpr,
};
use crate::test_kernels::warp_kernel;
use ptxc_core::{ByteDType, DType, Dim, ElementCount};

/// A one-warp kernel and its fragments, each allocated around the body.
struct Fragments {
    kernel: LoweredKernel,
    allocated: Vec<FragmentTile>,
}

impl Fragments {
    fn new() -> Self {
        Self { kernel: warp_kernel(), allocated: Vec::new() }
    }

    /// A fragment of `tiles` tiles of `rows × columns` elements of `dtype`.
    fn fragment(&mut self, dtype: DType, [rows, columns, tiles]: [u64; 3]) -> FragmentTile {
        let shape = FragmentShape { rows: Dim::new(rows), columns: Dim::new(columns) };
        let size = ElementCount::new(rows * columns * tiles);
        let name = TensorName::new(format!("f{}", self.allocated.len()));
        let scope = MemScope::Fragment(shape);
        let buffer = self.kernel.buffers.push(Buffer {
            name,
            dtype: ByteDType::holding(dtype),
            scope,
            size,
        });
        let tile = FragmentTile { buffer, tile: self.kernel.exprs.constant(0) };
        self.allocated.push(tile);
        tile
    }

    /// An update of each element of `fragment` to `value`.
    fn update(&mut self, fragment: FragmentTile, value: ValueExpr) -> Stmt {
        let row = self.kernel.vars.push(KernelVar::Loop(VarName::new("row")));
        let column = self.kernel.vars.push(KernelVar::Loop(VarName::new("column")));
        Stmt::FragmentUpdate { fragment, row, column, value }
    }

    /// The verifier's verdict on the kernel running `body`.
    fn verify(mut self, body: Stmt) -> Result<(), VerifyError> {
        self.kernel.body = self
            .allocated
            .iter()
            .fold(body, |body, tile| Stmt::Alloc { buffer: tile.buffer, body: Box::new(body) });
        verify(&self.kernel)
    }
}

#[test]
fn an_update_sets_its_fragment_to_a_value_of_its_type() {
    let typed = |constant: Scalar| {
        let mut fragments = Fragments::new();
        let scores = fragments.fragment(DType::F32, [16, 8, 1]);
        let update = fragments.update(scores, ValueExpr::Const(constant));
        fragments.verify(update)
    };

    assert_eq!(typed(Scalar::f32(0.5)), Ok(()));
    let refused = typed(Scalar::zero(DType::F16));
    assert!(matches!(refused, Err(VerifyError::WrongType { .. })), "{refused:?}");
}

/// A pack of two 16 × 8 f32 tiles into a fragment of `rows × columns`.
fn packed_into(rows: u64, columns: u64) -> Result<(), VerifyError> {
    let mut fragments = Fragments::new();
    let source = fragments.fragment(DType::F32, [16, 8, 2]);
    let target = fragments.fragment(DType::F16, [rows, columns, 1]);
    fragments.verify(Stmt::FragmentPack { source, target })
}

#[test]
fn a_pack_fills_as_many_rows_with_whole_source_tiles() {
    assert_eq!(packed_into(16, 16), Ok(()));
    assert!(matches!(packed_into(8, 16), Err(VerifyError::FragmentShape { .. })));
    assert!(matches!(packed_into(16, 12), Err(VerifyError::FragmentShape { .. })));
}

/// An update of a 16 × 8 f32 fragment to the element beside it in a
/// fragment of `rows × columns`.
fn reading_beside(rows: u64, columns: u64) -> Result<(), VerifyError> {
    let mut fragments = Fragments::new();
    let scores = fragments.fragment(DType::F32, [16, 8, 1]);
    let beside = fragments.fragment(DType::F32, [rows, columns, 1]);
    let update = fragments.update(scores, ValueExpr::Aligned(beside));
    fragments.verify(update)
}

#[test]
fn an_update_reads_beside_it_a_tile_of_as_many_rows_and_columns_or_one() {
    assert_eq!(reading_beside(16, 8), Ok(()));
    assert_eq!(reading_beside(16, 1), Ok(()));
    assert!(matches!(reading_beside(16, 16), Err(VerifyError::FragmentShape { .. })));
    assert!(matches!(reading_beside(8, 1), Err(VerifyError::FragmentShape { .. })));
}
