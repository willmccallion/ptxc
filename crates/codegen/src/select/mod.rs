//! Instruction selection from lowered loop IR.

mod alignment;
mod async_copy;
mod bits;
mod cast;
mod control;
mod expr;
mod fp8;
mod fragment;
mod fragment_math;
mod hoist;
mod hoist_addresses;
mod int4;
mod known;
mod lanes;
mod math;
mod memory;
mod mma;
mod ops;
mod position;
mod registers;
mod roles;
mod rows;
mod shuffle;
mod swizzle;
mod values;
mod vector;

use crate::ast::{B16, B64, F32, FunctionBuilder, PtxModule, Reg};
use fragment::{Fragment, Lane};
use fragment_math::ElementPlace;
use known::Known;
use memory::Storage;
use ptxc_loop::{BufferId, LoweredKernel, VarId, VarRanges};
use ptxc_target::Target;
use roles::fragments;
use std::collections::{HashMap, HashSet};
use thiserror::Error;
use values::{Held, Narrow};

/// A kernel codegen cannot emit.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum CodegenError {
    /// An operation with no PTX selection yet.
    #[error("`{op}` cannot be emitted yet")]
    Unsupported {
        /// The operation's name.
        op: &'static str,
    },
    /// A variable read outside the statement binding it, or a buffer
    /// outside its allocation, which `ptxc_loop::verify` rejects.
    #[error("the kernel reads a variable or buffer outside its scope")]
    Unbound,
    /// An extent, offset or array too large for 64-bit index arithmetic.
    #[error("an extent or buffer is too large for 64-bit addressing")]
    TooLarge,
}

/// The PTX module holding `kernel`, for `target`, with its unrolled loops
/// expanded first.
pub fn generate(kernel: &LoweredKernel, target: &Target) -> Result<PtxModule, CodegenError> {
    let kernel = ptxc_loop::unrolled(kernel);
    let mut selector = Selector::new(&kernel, fragments(&kernel, target)?);
    selector.parameters();
    selector.thread_indices();
    if !selector.fragments.is_empty() {
        selector.lane_indices()?;
    }
    for invariant in hoist::invariant_indices(&kernel, kernel.body()) {
        let _held = selector.index(invariant)?;
    }
    selector.statement(kernel.body())?;
    let function = selector.builder.finish();
    Ok(PtxModule { version: target.ptx_isa(), target: target.sm(), functions: vec![function] })
}

/// The state of selection: the function being built, what each kernel
/// variable and buffer is bound to, and what registers already hold.
struct Selector<'k> {
    builder: FunctionBuilder,
    kernel: &'k LoweredKernel,
    vars: HashMap<VarId, Reg<B64>>,
    storage: HashMap<BufferId, Storage>,
    known: Known,
    /// Each f32 register widened from a narrow float's memory form, with
    /// that form, which a store of the register reuses.
    narrow_forms: HashMap<Reg<F32>, (Reg<B16>, Narrow)>,
    /// Each fragment's role in the kernel's `mma`s.
    fragments: HashMap<BufferId, Fragment>,
    /// The element of each fragment a `FragmentEach` or `FragmentUpdate`
    /// is at.
    elements: HashMap<BufferId, Held>,
    /// Where the element the innermost `FragmentEach` or `FragmentUpdate`
    /// is at sits in its lane, for the elements aligned with it.
    places: Vec<ElementPlace>,
    /// The lane's position in its warp, read where the kernel has
    /// fragments.
    lane: Option<Lane>,
    /// The values each variable bound so far takes.
    ranges: VarRanges,
    /// The depth of each serial loop being selected, by its variable, the
    /// outermost 1.
    loop_depths: HashMap<VarId, u32>,
    /// The local and fragment arrays held in registers.
    registers: HashSet<BufferId>,
}

impl<'k> Selector<'k> {
    fn new(kernel: &'k LoweredKernel, fragments: HashMap<BufferId, Fragment>) -> Self {
        Self {
            builder: FunctionBuilder::new(kernel.name().as_str()),
            kernel,
            vars: HashMap::new(),
            storage: HashMap::new(),
            known: Known::default(),
            narrow_forms: HashMap::new(),
            fragments,
            elements: HashMap::new(),
            places: Vec::new(),
            lane: None,
            ranges: kernel.thread_ranges(),
            loop_depths: HashMap::new(),
            registers: registers::register_arrays(kernel),
        }
    }
}
