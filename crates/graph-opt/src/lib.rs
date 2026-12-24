//! Graph optimisation: pass manager, declarative rewrite rules, constant folding, layout selection, fusion partitioning.

mod attention;
mod cached;
mod fusion;
mod known;
mod pass;
mod passes;
mod rewrite;

pub use cached::{CacheError, cached, decoder_context};
pub use fusion::{GreedyPartitioner, OneNodePerGroup, Partitioner};
pub use pass::{Pass, PassError, PassManager, PassReport, PipelineError};
pub use passes::{
    Canonicalize, CausalAttention, ChooseLayouts, ConstFold, Cse, Dce, FoldQdq, FuseAttention,
    PadConvChannels, Simplify, StoreWeightsDepthInnermost,
};
