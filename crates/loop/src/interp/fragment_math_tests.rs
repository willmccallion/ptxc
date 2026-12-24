//! Computing on fragments in registers: row reductions, element-wise
//! updates reading aligned fragments, and packs of accumulators into a
//! multiplicand, against values computed by hand, and the forms the
//! verifier refuses.

#![allow(clippy::unwrap_used, clippy::panic, reason = "test code: a panic is a test failure")]

use super::fragment_tests::{INSTRUCTIONS, as_values, entry, instruction, matrix, tensor};
use super::run;
use super::tensors::values;
use crate::compute::{BinaryOp, ReduceOp, Scalar, TensorName, VarName};
use crate::expr::VarId;
use crate::stmt::{
    Access, Buffer, BufferId, ForKind, FragmentShape, FragmentTile, KernelParam, KernelVar,
    LoweredKernel, MemScope, Stmt, TileAccess, TileOrder, ValueExpr,
};
use crate::test_kernels::{mma_kernel_storing, store_each, warp_kernel};
use crate::text::print_kernel;
use crate::verify::{VerifyError, verify};
use ptxc_core::{ByteDType, DType, Dim, ElementCount, HostTensor};

/// The product's rows: one m16n8 accumulator tile's.
const ROWS: u64 = 16;

/// The product's columns.
const COLUMNS: u64 = 8;

/// A fragment buffer of `tiles` tiles of `rows × columns`.
fn fragment_buffer(
    kernel: &mut LoweredKernel,
    (name, dtype): (&str, DType),
    [rows, columns]: [u64; 2],
    tiles: u64,
) -> BufferId {
    let shape = FragmentShape { rows: Dim::new(rows), columns: Dim::new(columns) };
    kernel.buffers.push(Buffer {
        name: TensorName::new(name),
        dtype: ByteDType::holding(dtype),
        scope: MemScope::Fragment(shape),
        size: ElementCount::new(rows * columns * tiles),
    })
}

fn first_tile(kernel: &mut LoweredKernel, buffer: BufferId) -> FragmentTile {
    FragmentTile { buffer, tile: kernel.exprs.constant(0) }
}

fn element_vars(kernel: &mut LoweredKernel) -> [VarId; 2] {
    ["row", "column"].map(|name| kernel.vars.push(KernelVar::Loop(VarName::new(name))))
}

fn float(value: f64) -> Scalar {
    Scalar::float(DType::F32, value).unwrap()
}

/// Stores each row's value of `rows` to every column of that row of `c`,
/// the product's shape.
fn store_rows(kernel: &mut LoweredKernel, rows: FragmentTile, c: BufferId) -> Stmt {
    let [row, _] = element_vars(kernel);
    let column = kernel.vars.push(KernelVar::Loop(VarName::new("across")));
    let exprs = &mut kernel.exprs;
    let (row_expr, column_expr) = (exprs.var(row), exprs.var(column));
    let width = exprs.constant(8);
    let start = exprs.mul(row_expr, width);
    let index = exprs.add(start, column_expr);
    let store = Stmt::Store { buffer: c, index, value: ValueExpr::Element(rows.buffer) };
    let across = Stmt::For {
        var: column,
        extent: Dim::new(COLUMNS),
        kind: ForKind::Serial,
        body: Box::new(store),
    };
    let unused = kernel.vars.push(KernelVar::Loop(VarName::new("unused")));
    Stmt::FragmentEach { fragment: rows, row, column: unused, body: Box::new(across) }
}

/// The f16 operands `mma_kernel_storing` multiplies, and their product.
fn product() -> ([HostTensor; 2], Vec<i64>) {
    let lhs = matrix(16, 16, |row, step| entry(DType::F16, row, step, 0));
    let rhs = matrix(16, 8, |step, column| entry(DType::F16, step, column, 4));
    let inputs = [tensor(DType::F16, [16, 16], &lhs), tensor(DType::F16, [16, 8], &rhs)];
    let product = matrix(ROWS, COLUMNS, |row, column| {
        (0..16)
            .map(|step| entry(DType::F16, row, step, 0) * entry(DType::F16, step, column, 4))
            .sum()
    });
    (inputs, product)
}

/// The product's rows reduced by `op` from `start` into a rows fragment,
/// stored across each row of the output.
fn reduced_rows(op: ReduceOp, start: f64) -> LoweredKernel {
    mma_kernel_storing(instruction(INSTRUCTIONS[0]), TileOrder::RowMajor, |kernel, scores, c| {
        let buffer = fragment_buffer(kernel, ("rows", DType::F32), [ROWS, 1], 1);
        let rows = first_tile(kernel, buffer);
        let body = Stmt::Seq(vec![
            Stmt::FragmentFill { fragment: rows, value: float(start) },
            Stmt::FragmentReduceRows { op, source: scores, rows },
            store_rows(kernel, rows, c),
        ]);
        Stmt::Alloc { buffer, body: Box::new(body) }
    })
}

#[test]
fn a_row_reduction_combines_each_row_into_its_running_value() {
    let (inputs, product) = product();
    for (op, start) in [(ReduceOp::Max, -100.0), (ReduceOp::Sum, 0.5)] {
        let expected: Vec<f64> = product
            .chunks(8)
            .flat_map(|row| {
                let row = row.iter().map(|&value| ptxc_core::convert::int_to_f64(value));
                let combined = match op {
                    ReduceOp::Max => row.fold(start, f64::max),
                    _ => start + row.sum::<f64>(),
                };
                [combined; 8]
            })
            .collect();

        let outputs = run(&reduced_rows(op, start), &inputs).unwrap();

        let floats: Vec<f64> =
            values(outputs[0].data()).iter().map(|value| value.float()).collect();
        assert_eq!(floats, expected, "{op:?}");
    }
}

#[test]
fn an_update_reads_its_element_and_the_aligned_row_value() {
    let (inputs, product) = product();
    let kernel = mma_kernel_storing(
        instruction(INSTRUCTIONS[0]),
        TileOrder::RowMajor,
        |kernel, scores, c| {
            let buffer = fragment_buffer(kernel, ("max", DType::F32), [ROWS, 1], 1);
            let rows = first_tile(kernel, buffer);
            let [row, column] = element_vars(kernel);
            let shifted = ValueExpr::Binary(
                BinaryOp::Sub,
                Box::new(ValueExpr::Element(scores.buffer)),
                Box::new(ValueExpr::Aligned(rows)),
            );
            let origin = kernel.exprs.constant(0);
            let at = TileAccess { origin, stride: Dim::new(COLUMNS), order: TileOrder::RowMajor };
            let body = Stmt::Seq(vec![
                Stmt::FragmentFill { fragment: rows, value: float(-100.0) },
                Stmt::FragmentReduceRows { op: ReduceOp::Max, source: scores, rows },
                Stmt::FragmentUpdate { fragment: scores, row, column, value: shifted },
                store_each(kernel, scores, (c, at)),
            ]);
            Stmt::Alloc { buffer, body: Box::new(body) }
        },
    );
    let below_max: Vec<i64> = product
        .chunks(8)
        .flat_map(|row| {
            let max = *row.iter().max().unwrap();
            row.iter().map(move |value| value - max)
        })
        .collect();

    let outputs = run(&kernel, &inputs).unwrap();

    assert_eq!(values(outputs[0].data()), as_values(DType::F32, &below_max));
}

/// Two f32 accumulator tiles, the first all 1.5 and the second each
/// element its column, packed into one f16 tile twice as wide and stored
/// to a global.
fn packed_kernel(target_columns: u64, source_tiles: u64) -> LoweredKernel {
    let mut kernel = warp_kernel();
    let source =
        fragment_buffer(&mut kernel, ("scores", DType::F32), [ROWS, COLUMNS], source_tiles);
    let target =
        fragment_buffer(&mut kernel, ("probabilities", DType::F16), [ROWS, target_columns], 1);
    let out = kernel.buffers.push(Buffer {
        name: TensorName::new("out"),
        dtype: ByteDType::holding(DType::F16),
        scope: MemScope::Global,
        size: ElementCount::new(ROWS * target_columns),
    });
    kernel.params = vec![KernelParam { buffer: out, access: Access::Write }];
    let first = first_tile(&mut kernel, source);
    let second = FragmentTile { buffer: source, tile: kernel.exprs.constant(1) };
    let [row, column] = element_vars(&mut kernel);
    let column_value = ValueExpr::Cast {
        to: DType::F32,
        overflow: ptxc_core::float::Overflow::NonFinite,
        value: Box::new(ValueExpr::Index { index: kernel.exprs.var(column), dtype: DType::I32 }),
    };
    let target_tile = first_tile(&mut kernel, target);
    let origin = kernel.exprs.constant(0);
    let at = TileAccess { origin, stride: Dim::new(target_columns), order: TileOrder::RowMajor };
    let fills = if source_tiles > 1 {
        vec![
            Stmt::FragmentFill { fragment: first, value: float(1.5) },
            Stmt::FragmentFill { fragment: second, value: float(0.0) },
            Stmt::FragmentUpdate { fragment: second, row, column, value: column_value },
        ]
    } else {
        vec![Stmt::FragmentFill { fragment: first, value: float(1.5) }]
    };
    let body = Stmt::Seq(
        fills
            .into_iter()
            .chain([
                Stmt::FragmentPack { source: first, target: target_tile },
                store_each(&mut kernel, target_tile, (out, at)),
            ])
            .collect(),
    );
    let body = Stmt::Alloc { buffer: target, body: Box::new(body) };
    kernel.body = Stmt::Alloc { buffer: source, body: Box::new(body) };
    kernel
}

#[test]
fn a_pack_lays_accumulator_tiles_side_by_side_in_the_multiplicands_type() {
    let row: Vec<f64> = (0..2 * COLUMNS)
        .map(|column| {
            column
                .checked_sub(COLUMNS)
                .map_or(1.5, |offset| f64::from(u32::try_from(offset).unwrap()))
        })
        .collect();
    let expected = row.repeat(16);

    let outputs = run(&packed_kernel(16, 2), &[]).unwrap();

    let floats: Vec<f64> = values(outputs[0].data()).iter().map(|value| value.float()).collect();
    assert_eq!(floats, expected);
}

#[test]
fn the_verifier_refuses_misshapen_fragment_arithmetic() {
    let narrow = packed_kernel(12, 2);
    let short = packed_kernel(16, 1);
    let rows_too_wide = mma_kernel_storing(
        instruction(INSTRUCTIONS[0]),
        TileOrder::RowMajor,
        |kernel, scores, _| {
            let buffer = fragment_buffer(kernel, ("rows", DType::F32), [ROWS, 2], 1);
            let rows = first_tile(kernel, buffer);
            let reduce = Stmt::FragmentReduceRows { op: ReduceOp::Max, source: scores, rows };
            Stmt::Alloc { buffer, body: Box::new(reduce) }
        },
    );
    let outside = mma_kernel_storing(
        instruction(INSTRUCTIONS[0]),
        TileOrder::RowMajor,
        |kernel, scores, c| {
            let index = kernel.exprs.constant(0);
            Stmt::Store { buffer: c, index, value: ValueExpr::Aligned(scores) }
        },
    );

    assert!(matches!(verify(&narrow), Err(VerifyError::FragmentShape { .. })));
    assert!(matches!(verify(&short), Err(VerifyError::OutOfBounds(_))));
    assert!(matches!(verify(&rows_too_wide), Err(VerifyError::FragmentShape { .. })));
    assert!(matches!(verify(&outside), Err(VerifyError::ElementOutsideEach(_))));
}

#[test]
fn fragment_arithmetic_prints_as_its_operations() {
    let text =
        [print_kernel(&reduced_rows(ReduceOp::Max, 0.0)), print_kernel(&packed_kernel(16, 2))]
            .concat();

    for expected in [
        "= reduce_rows<reduce_max>(%c_fragment[0], %rows[0])",
        "= update (%row, %column) ",
        "%probabilities[0] = pack(%scores[0])",
    ] {
        assert!(text.contains(expected), "{expected}\n{text}");
    }
}
