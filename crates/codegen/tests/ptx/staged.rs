//! A staged output's drain (D151): each run's accumulators, residual and
//! column values loaded by vector accesses into registers, and the run
//! stored from them by one, with no array in local memory.

use crate::ptxas::assemble;
use crate::target;
use ptxc_codegen::generate;
use ptxc_core::{DType, Dim};
use ptxc_loop::Primitive;
use ptxc_target::MmaShape;
use ptxc_testkit::golden;
use ptxc_testkit::tensorized::{Blocks, Epilogue, Layout, TileLoops, epilogue_product, tensorized};

#[test]
fn a_staged_epilogue_loads_and_stores_each_run_from_registers_by_vector_accesses() {
    let shape = MmaShape { m: Dim::new(16), n: Dim::new(8), k: Dim::new(32) };
    let instruction = target().mma_instruction(shape, DType::I8, DType::I32).unwrap();
    // Two chunks of 64 runs for 64 threads, so no guard sets them apart:
    // the second loads its run into registers of its own.
    let compute = epilogue_product(instruction, [64, 32, 64], Epilogue::Biased);
    let layout =
        Layout { tiles: [2, 4], warps: 2, blocks: Blocks::Bound, tile_loops: TileLoops::Unrolled };
    let mut schedule = tensorized(&compute, layout, instruction);
    schedule.apply(Primitive::StageOutput).unwrap();
    let kernel = schedule.validate(&target()).unwrap().lower();

    let module = generate(&kernel, &target()).unwrap();

    assemble(&module);
    let text = module.to_string();
    let count = |pattern: &str| text.matches(pattern).count();
    // Per chunk: 4 of the 16 accumulators' words, the residual's 16 bytes,
    // 4 of the 16 column values' and the 16 output bytes.
    assert_eq!(count("ld.shared.v4.b32"), 2 * 4, "{text}");
    assert_eq!(count("ld.global.v4.b32"), 2 * (1 + 4), "{text}");
    assert_eq!(count("st.global.v4.b32"), 2, "{text}");
    assert_eq!(count(".local"), 0, "{text}");
    golden::check("staged_epilogue.ptx", &text).unwrap();
}
