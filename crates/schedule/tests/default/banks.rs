//! The shared-memory accesses of the CUDA-core product kernel, counted in
//! wavefronts for the block's first warp.

use crate::launch_dims;
use crate::matmul::{Layout, PLAIN, product};
use ptxc_core::{ByteOffset, DType, Dim};
use ptxc_loop::{BufferId, ExprId, ForKind, KernelVar, LoweredKernel, Stmt, ThreadAxis, ValueExpr};
use ptxc_schedule::default_schedule;
use ptxc_target::{SmVersion, preset};
use ptxc_testkit::banks::{AccessWidth, WARP_LANES, Wavefronts, wavefronts};

/// The bytes of an f32.
const F32_BYTES: u64 = 4;

/// The default kernel of an f32 product of 64 by 64 by 16, laid out as
/// `layout` says.
fn kernel(layout: Layout) -> LoweredKernel {
    let target = preset(SmVersion::SM_89).unwrap();
    default_schedule(product(DType::F32, [1, 64, 64, 16], layout), &target).unwrap().lower()
}

/// The tile index and run of the first asynchronous copy from `input` in
/// `stmt`.
fn copy_from(stmt: &Stmt, input: BufferId) -> Option<(ExprId, Dim)> {
    match stmt {
        Stmt::AsyncCopy { target_index, source, run, .. } if *source == input => {
            Some((*target_index, *run))
        }
        Stmt::Seq(steps) => steps.iter().find_map(|step| copy_from(step, input)),
        Stmt::For { body, .. } | Stmt::Alloc { body, .. } => copy_from(body, input),
        Stmt::If { then, .. } => copy_from(then, input),
        _ => None,
    }
}

/// The first index and run of the first vectorized loop in `stmt` that
/// copies from `tile`.
fn vector_read_from(stmt: &Stmt, tile: BufferId) -> Option<(ExprId, Dim)> {
    match stmt {
        Stmt::For { kind: ForKind::Vectorized, extent, body, .. } => match body.as_ref() {
            Stmt::Store { value: ValueExpr::Load { buffer, index }, .. } if *buffer == tile => {
                Some((*index, *extent))
            }
            _ => None,
        },
        Stmt::Seq(steps) => steps.iter().find_map(|step| vector_read_from(step, tile)),
        Stmt::For { body, .. } | Stmt::Alloc { body, .. } | Stmt::Let { body, .. } => {
            vector_read_from(body, tile)
        }
        Stmt::If { then, otherwise, .. } => vector_read_from(then, tile)
            .or_else(|| otherwise.as_ref().and_then(|other| vector_read_from(other, tile))),
        _ => None,
    }
}

/// The buffer of `input`'s staged tile.
fn tile_of(kernel: &LoweredKernel, input: &str) -> BufferId {
    let name = format!("{input}_tile");
    kernel.buffers().iter_enumerated().find(|(_, buffer)| buffer.name.as_str() == name).unwrap().0
}

/// The byte of an f32 tile at `index` for each lane of the block's first
/// warp, with every variable but the thread's 0.
fn first_warp(kernel: &LoweredKernel, index: ExprId) -> [ByteOffset; WARP_LANES] {
    let [columns, ..] = launch_dims(kernel.launch()).1.map(i64::from);
    std::array::from_fn(|lane| {
        let lane = i64::try_from(lane).unwrap();
        let values = |var| {
            Some(match kernel.vars()[var] {
                KernelVar::Thread { axis: ThreadAxis::ThreadX, .. } => lane % columns,
                KernelVar::Thread { axis: ThreadAxis::ThreadY, .. } => lane / columns,
                _ => 0,
            })
        };
        let element = kernel.exprs().evaluate(index, &values).unwrap();
        ByteOffset::new(F32_BYTES * u64::try_from(element).unwrap())
    })
}

/// The width of a copy of `run` f32 elements.
fn copied(run: Dim) -> AccessWidth {
    match run.get() * F32_BYTES {
        4 => AccessWidth::Four,
        8 => AccessWidth::Eight,
        16 => AccessWidth::Sixteen,
        bytes => panic!("no shared-memory access copies {bytes} bytes"),
    }
}

/// The wavefronts the first warp's first copies into `b`'s tile take, in
/// `layout`, and the fewest their width needs.
fn b_fill_wavefronts(layout: Layout) -> [Wavefronts; 2] {
    let kernel = kernel(layout);
    let (index, run) = copy_from(kernel.body(), kernel.params()[1].buffer).unwrap();
    let width = copied(run);
    [wavefronts(&first_warp(&kernel, index), width), width.fewest_wavefronts()]
}

#[test]
fn the_fill_of_a_transposed_right_operand_writes_without_bank_conflicts() {
    let [taken, fewest] = b_fill_wavefronts(Layout { b_transposed: true, ..PLAIN });

    assert_eq!(taken, fewest);
}

#[test]
fn the_fill_of_a_plain_right_operand_writes_without_bank_conflicts() {
    let [taken, fewest] = b_fill_wavefronts(PLAIN);

    assert_eq!(taken, fewest);
}

/// The wavefronts the first warp's first vector read of `input`'s tile
/// takes, in `layout`, and the fewest its width needs.
fn read_wavefronts(layout: Layout, input: &str) -> [Wavefronts; 2] {
    let kernel = kernel(layout);
    let (index, run) = vector_read_from(kernel.body(), tile_of(&kernel, input)).unwrap();
    let width = copied(run);
    [wavefronts(&first_warp(&kernel, index), width), width.fewest_wavefronts()]
}

/// A thread reads its fragments of both operands with 16-byte loads that
/// take the fewest wavefronts they can, in every layout (#246).
#[test]
fn a_thread_reads_its_fragments_in_16_byte_loads_without_bank_conflicts() {
    let layouts =
        [PLAIN, Layout { b_transposed: true, ..PLAIN }, Layout { a_transposed: true, ..PLAIN }];
    for layout in layouts {
        for input in ["a", "b"] {
            let [taken, fewest] = read_wavefronts(layout, input);

            assert_eq!(taken, fewest, "{input} in {layout:?}");
            assert_eq!(fewest, AccessWidth::Sixteen.fewest_wavefronts());
        }
    }
}
