//! GPU scheduling rules: tiling, thread mapping, shared-memory layout, tensor cores and software pipelining.

mod default;
mod pipeline;
mod record;
mod rule;
mod rules;
mod smem;
mod space;
mod split_k;
mod tiling;

pub use default::{default_schedule, default_sketch, sketches};
pub use record::{RecordError, StaleReason, StaleRecord, TuningRecord, TuningRecords};
pub use rule::{RuleError, Sketch};
pub use rules::row_chain::{ChainRuleError, default_chain_schedule};
pub use space::{Knob, Point, SearchSpace};
pub use split_k::split_k;
