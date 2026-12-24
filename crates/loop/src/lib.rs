//! Loop IR: compute definitions, schedules as replayable traces, lowered loop nests and a CPU interpreter for them.

mod compute;
mod expr;
mod interp;
mod lower;
pub mod math;
mod schedule;
mod stmt;
mod text;
mod unroll;
mod verify;

#[cfg(test)]
mod test_kernels;

pub use compute::{
    ArgKind, BinaryOp, ChainError, ChainInput, ChainParamId, ChainStage, ChainStageId,
    CombineInput, ComputeBuilder, ComputeChain, ComputeDef, ComputeError, ComputeName, Constant,
    Destination, IndexVar, InfSign, InlineError, Inlined, InlinedInput, IterKind, IterVar,
    IterVarId, OutputDef, ReduceOp, RfactorError, Rfactored, Scalar, Slices, TensorExpr,
    TensorName, TensorParam, TensorParamId, TieBreak, UnaryOp, VarName, WorkloadKey, inline,
    rfactor,
};
pub use expr::{Expr, ExprArena, ExprId, Interval, Simplifier, VarId, VarRanges};
pub use interp::{RunError, run, run_over};
pub use schedule::{
    AttachError, Attached, CacheRead, ChainSchedule, ChainScheduleError, Guard, LocalCache, Loop,
    LoopAnnotation, LoopId, LoopKind, LoopTree, Open, OutputWrite, Primitive, Reindexed,
    RowPadding, Schedule, ScheduleError, SoftmaxSumError, SplitFactor, StageCount, StagingError,
    Tensorized, ThreadAxis, Trace, Validated,
};
pub use stmt::{
    Access, Buffer, BufferId, Condition, Fold, ForKind, FragmentShape, FragmentTile, KernelParam,
    KernelVar, LaneOffset, LanePartner, LaunchShape, LoweredKernel, MemScope, Stmt, Swizzle,
    TileAccess, TileOrder, ValueExpr, WARP_LANES,
};
pub use text::{
    TraceError, TraceErrorKind, parse_chain_trace, parse_trace, print_chain_trace, print_compute,
    print_kernel, print_schedule, print_trace,
};
pub use unroll::unrolled;
pub use verify::{VerifyError, verify};
