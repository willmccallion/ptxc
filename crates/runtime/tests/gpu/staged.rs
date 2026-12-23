//! A staged output's drain on the GPU (D151): each chunk's runs computed
//! from that chunk's registers.

use crate::device::{match_interpreter_exactly, target};
use ptxc_core::{DType, Dim};
use ptxc_loop::Primitive;
use ptxc_target::MmaShape;
use ptxc_testkit::tensorized::{
    Blocks, Epilogue, Layout, TileLoops, epilogue_product, exact_inputs, tensorized,
};

#[test]
fn each_chunk_of_a_staged_epilogue_is_computed_from_its_own_registers() {
    // Two warps of 2 by 4 tiles over 64 rows of 32 columns: two chunks, each
    // of 64 runs for 64 threads, so no guard sets the chunks' runs apart and
    // the second declares its run's registers again after the first.
    let shape = MmaShape { m: Dim::new(16), n: Dim::new(8), k: Dim::new(32) };
    let instruction = target().mma_instruction(shape, DType::I8, DType::I32).unwrap();
    let compute = epilogue_product(instruction, [64, 32, 64], Epilogue::Biased);
    let layout =
        Layout { tiles: [2, 4], warps: 2, blocks: Blocks::Bound, tile_loops: TileLoops::Unrolled };
    let mut schedule = tensorized(&compute, layout, instruction);
    schedule.apply(Primitive::StageOutput).unwrap();
    let kernel = schedule.validate(&target()).unwrap().lower();

    let _outputs = match_interpreter_exactly(&kernel, &exact_inputs(&compute), "staged").unwrap();
}
