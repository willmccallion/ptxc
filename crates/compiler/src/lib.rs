//! Compiler driver: runs the pipeline from ONNX bytes to a Program, including static memory planning.

mod compilation;
mod decoder;
mod emit;
mod error;
mod levels;
mod memory_plan;
mod options;
mod tuning_db;

pub use compilation::{Compilation, Imported, Lowered, Optimized, Partitioned, Scheduled};
pub use error::CompileError;
pub use memory_plan::{ArenaError, ArenaUse, arena_use, verify_arena};
pub use ptxc_loop::WorkloadKey;
pub use ptxc_schedule::{RecordError, StaleRecord, TuningRecord, TuningRecords};
