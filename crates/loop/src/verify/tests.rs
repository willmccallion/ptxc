//! Each rule the verifier enforces, broken by hand in a lowered kernel.

#![allow(clippy::unwrap_used, clippy::panic, reason = "test code: a panic is a test failure")]

use super::*;
use crate::compute::{BinaryOp, Scalar, TensorName};
use crate::stmt::{Condition, LoweredKernel};
use crate::test_kernels::kernel;
use ptxc_core::{ByteDType, Dim, Idx};

const X: usize = 0;
const Y: usize = 1;

fn with_body(kernel: &LoweredKernel, body: Stmt) -> LoweredKernel {
    LoweredKernel { body, ..kernel.clone() }
}

fn scratch(kernel: &mut LoweredKernel, scope: MemScope, dtype: DType, size: u64) -> BufferId {
    kernel.buffers.push(crate::stmt::Buffer {
        name: TensorName::new("scratch"),
        dtype: ByteDType::holding(dtype),
        scope,
        size: ptxc_core::ElementCount::new(size),
    })
}

fn thread_var(kernel: &LoweredKernel) -> ExprId {
    let (var, _) = kernel
        .vars
        .iter_enumerated()
        .find(|(_, var)| matches!(var, KernelVar::Thread { .. }))
        .unwrap();
    kernel.exprs.clone().var(var)
}

fn float(value: f64) -> ValueExpr {
    ValueExpr::Const(Scalar::float(DType::F32, value).unwrap())
}

#[test]
fn a_lowered_kernel_verifies() {
    assert_eq!(verify(&kernel()), Ok(()));
}

#[test]
fn a_barrier_under_a_thread_dependent_condition_is_rejected() {
    let mut base = kernel();
    let thread = thread_var(&base);
    let one = base.exprs.constant(1);
    let body = Stmt::If {
        condition: Condition { index: thread, bound: one },
        then: Box::new(Stmt::Barrier),
        otherwise: None,
    };

    assert_eq!(verify(&with_body(&base, body)), Err(VerifyError::DivergentBarrier));
    assert_eq!(verify(&with_body(&base, Stmt::Barrier)), Ok(()));
}

#[test]
fn a_barrier_where_a_thread_dependent_condition_fails_is_rejected() {
    let mut base = kernel();
    let thread = thread_var(&base);
    let one = base.exprs.constant(1);
    let body = Stmt::If {
        condition: Condition { index: thread, bound: one },
        then: Box::new(Stmt::Seq(Vec::new())),
        otherwise: Some(Box::new(Stmt::Barrier)),
    };

    assert_eq!(verify(&with_body(&base, body)), Err(VerifyError::DivergentBarrier));
}

#[test]
fn a_let_bounds_its_variable_by_its_value() {
    let mut base = kernel();
    let shared = scratch(&mut base, MemScope::Shared { swizzle: None }, DType::F32, 4);
    let bound = base.vars.push(KernelVar::Loop(VarName::new("v")));
    let index = base.exprs.var(bound);
    let store = Stmt::Store { buffer: shared, index, value: float(0.0) };
    let bind = |value: i64, base: &mut LoweredKernel| {
        let value = base.exprs.constant(value);
        let body = Stmt::Let { var: bound, value, body: Box::new(store.clone()) };
        with_body(base, Stmt::Alloc { buffer: shared, body: Box::new(body) })
    };

    assert_eq!(verify(&bind(3, &mut base)), Ok(()));
    assert_eq!(
        verify(&bind(4, &mut base)),
        Err(VerifyError::OutOfBounds(TensorName::new("scratch")))
    );
    assert_eq!(
        verify(&with_body(&base, store.clone())),
        Err(VerifyError::UnboundVar(VarName::new("v")))
    );
}

#[test]
fn a_condition_tightens_no_range_where_it_fails() {
    let mut base = kernel();
    let shared = scratch(&mut base, MemScope::Shared { swizzle: None }, DType::F32, 4);
    let thread = thread_var(&base);
    let (two, four) = (base.exprs.constant(2), base.exprs.constant(4));
    let partner = base.exprs.add(thread, two);
    let store = Stmt::Store { buffer: shared, index: partner, value: float(0.0) };
    let branches = |then: Stmt, otherwise: Stmt| Stmt::If {
        condition: Condition { index: partner, bound: four },
        then: Box::new(then),
        otherwise: Some(Box::new(otherwise)),
    };
    let alloc = |body| with_body(&base, Stmt::Alloc { buffer: shared, body: Box::new(body) });

    assert_eq!(verify(&alloc(branches(store.clone(), Stmt::Seq(Vec::new())))), Ok(()));
    assert_eq!(
        verify(&alloc(branches(Stmt::Seq(Vec::new()), store))),
        Err(VerifyError::OutOfBounds(TensorName::new("scratch")))
    );
}

#[test]
fn inputs_are_only_read_and_outputs_only_written() {
    let mut base = kernel();
    let zero = base.exprs.constant(0);
    let store = Stmt::Store { buffer: BufferId::new(X), index: zero, value: float(0.0) };
    let load = Stmt::Store {
        buffer: BufferId::new(Y),
        index: zero,
        value: ValueExpr::Load { buffer: BufferId::new(Y), index: zero },
    };

    assert_eq!(
        verify(&with_body(&base, store)),
        Err(VerifyError::StoreToInput(TensorName::new("x")))
    );
    assert_eq!(
        verify(&with_body(&base, load)),
        Err(VerifyError::LoadFromOutput(TensorName::new("y")))
    );
}

#[test]
fn scratch_buffers_are_used_inside_their_allocation_and_in_bounds() {
    let mut base = kernel();
    let local = scratch(&mut base, MemScope::Local, DType::F32, 2);
    let (zero, two) = (base.exprs.constant(0), base.exprs.constant(2));
    let store = |index| Stmt::Store { buffer: local, index, value: float(1.0) };
    let alloc = |body| Stmt::Alloc { buffer: local, body: Box::new(body) };

    assert_eq!(
        verify(&with_body(&base, store(zero))),
        Err(VerifyError::NotAllocated(TensorName::new("scratch")))
    );
    assert_eq!(
        verify(&with_body(&base, alloc(store(two)))),
        Err(VerifyError::OutOfBounds(TensorName::new("scratch")))
    );
    assert_eq!(verify(&with_body(&base, alloc(store(zero)))), Ok(()));
    let global = Stmt::Alloc { buffer: BufferId::new(Y), body: Box::new(Stmt::Seq(Vec::new())) };
    assert_eq!(
        verify(&with_body(&base, global)),
        Err(VerifyError::GlobalAllocated(TensorName::new("y")))
    );
}

#[test]
fn an_access_under_a_condition_that_never_holds_is_never_out_of_bounds() {
    let mut base = kernel();
    let shared = scratch(&mut base, MemScope::Shared { swizzle: None }, DType::F32, 4);
    let thread = thread_var(&base);
    let (four, five) = (base.exprs.constant(4), base.exprs.constant(5));
    let past = base.exprs.add(thread, four);
    let store = Stmt::Store { buffer: shared, index: past, value: float(0.0) };
    let guarded = |bound| Stmt::If {
        condition: Condition { index: past, bound },
        then: Box::new(store.clone()),
        otherwise: None,
    };
    let alloc = |body| with_body(&base, Stmt::Alloc { buffer: shared, body: Box::new(body) });

    // The thread is below 4, so `thread + 4 < 4` never holds; `< 5` does.
    assert_eq!(verify(&alloc(guarded(four))), Ok(()));
    assert_eq!(
        verify(&alloc(guarded(five))),
        Err(VerifyError::OutOfBounds(TensorName::new("scratch")))
    );
}

#[test]
fn a_condition_on_a_variable_tightens_its_range() {
    let mut base = kernel();
    let shared = scratch(&mut base, MemScope::Shared { swizzle: None }, DType::F32, 4);
    let thread = thread_var(&base);
    let (two, four) = (base.exprs.constant(2), base.exprs.constant(4));
    let partner = base.exprs.add(thread, two);
    let reversed = base.exprs.add(two, thread);
    let guarded = |index, bound| Stmt::If {
        condition: Condition { index, bound },
        then: Box::new(Stmt::Store { buffer: shared, index: partner, value: float(0.0) }),
        otherwise: None,
    };
    let alloc = |body| with_body(&base, Stmt::Alloc { buffer: shared, body: Box::new(body) });

    assert_eq!(verify(&alloc(guarded(partner, four))), Ok(()));
    assert_eq!(verify(&alloc(guarded(reversed, four))), Ok(()));
    assert_eq!(
        verify(&alloc(guarded(thread, four))),
        Err(VerifyError::OutOfBounds(TensorName::new("scratch")))
    );
}

#[test]
fn a_condition_on_an_expression_bounds_larger_indices_built_on_it() {
    let mut base = kernel();
    let shared = scratch(&mut base, MemScope::Shared { swizzle: None }, DType::F32, 8);
    let thread = thread_var(&base);
    let run = base.vars.push(KernelVar::Loop(crate::compute::VarName::new("run")));
    let (two, three) = (base.exprs.constant(2), base.exprs.constant(3));
    let scaled = base.exprs.mul(thread, three);
    let first = base.exprs.mul(scaled, two);
    let step = base.exprs.var(run);
    let index = base.exprs.add(first, step);
    let store = Stmt::Store { buffer: shared, index, value: float(0.0) };
    let copy = Stmt::For {
        var: run,
        extent: Dim::new(2),
        kind: crate::stmt::ForKind::Vectorized,
        body: Box::new(store),
    };
    let mut guarded = |bound| {
        let bound = base.exprs.constant(bound);
        let condition = Condition { index: scaled, bound };
        let body = Stmt::If { condition, then: Box::new(copy.clone()), otherwise: None };
        with_body(&base, Stmt::Alloc { buffer: shared, body: Box::new(body) })
    };

    let (within, past) = (guarded(4), guarded(5));

    assert_eq!(verify(&within), Ok(()));
    assert_eq!(verify(&past), Err(VerifyError::OutOfBounds(TensorName::new("scratch"))));
}

#[test]
fn a_variable_is_read_only_where_it_is_bound() {
    let mut base = kernel();
    let stray = base.vars.push(KernelVar::Loop(VarName::new("stray")));
    let index = base.exprs.var(stray);
    let store = Stmt::Store { buffer: BufferId::new(Y), index, value: float(0.0) };

    assert_eq!(
        verify(&with_body(&base, store)),
        Err(VerifyError::UnboundVar(VarName::new("stray")))
    );
}

#[test]
fn values_have_the_types_they_are_used_at() {
    let mut base = kernel();
    let zero = base.exprs.constant(0);
    let int = ValueExpr::Const(Scalar::int(DType::I64, 1).unwrap());
    let wrong_store = Stmt::Store { buffer: BufferId::new(Y), index: zero, value: int.clone() };
    let mixed = ValueExpr::Binary(BinaryOp::Add, Box::new(float(1.0)), Box::new(int.clone()));
    let mixed_store = Stmt::Store { buffer: BufferId::new(Y), index: zero, value: mixed };
    let bad_select = ValueExpr::Select {
        condition: Box::new(float(1.0)),
        then: Box::new(float(1.0)),
        otherwise: Box::new(float(0.0)),
    };
    let select_store = Stmt::Store { buffer: BufferId::new(Y), index: zero, value: bad_select };
    let branches = ValueExpr::Select {
        condition: Box::new(ValueExpr::Const(Scalar::bool(true))),
        then: Box::new(float(1.0)),
        otherwise: Box::new(int),
    };
    let branch_store = Stmt::Store { buffer: BufferId::new(Y), index: zero, value: branches };
    let float_index = Stmt::LoadIndex {
        var: base.vars.push(KernelVar::Loaded(VarName::new("g"))),
        buffer: BufferId::new(X),
        index: zero,
        body: Box::new(Stmt::Seq(Vec::new())),
    };

    assert!(matches!(
        verify(&with_body(&base, wrong_store)),
        Err(VerifyError::WrongType { expected: DType::F32, actual: DType::I64, .. })
    ));
    assert!(matches!(verify(&with_body(&base, mixed_store)), Err(VerifyError::Operation(_))));
    assert!(matches!(
        verify(&with_body(&base, select_store)),
        Err(VerifyError::WrongType { expected: DType::Bool, .. })
    ));
    assert!(matches!(
        verify(&with_body(&base, branch_store)),
        Err(VerifyError::WrongType { actual: DType::I64, .. })
    ));
    assert!(matches!(
        verify(&with_body(&base, float_index)),
        Err(VerifyError::WrongType { actual: DType::F32, .. })
    ));
}

#[test]
fn a_barrier_under_a_condition_on_a_loop_is_allowed() {
    let mut base = kernel();
    let looped = base.vars.push(KernelVar::Loop(VarName::new("l")));
    let (var, two) = (base.exprs.var(looped), base.exprs.constant(2));
    let guarded = Stmt::If {
        condition: Condition { index: var, bound: two },
        then: Box::new(Stmt::Barrier),
        otherwise: None,
    };
    let body = Stmt::For {
        var: looped,
        extent: Dim::new(4),
        kind: crate::stmt::ForKind::Serial,
        body: Box::new(guarded),
    };

    assert_eq!(verify(&with_body(&base, body)), Ok(()));
}

#[test]
fn a_condition_on_a_bare_variable_tightens_its_range() {
    let mut base = kernel();
    let shared = scratch(&mut base, MemScope::Shared { swizzle: None }, DType::F32, 3);
    let thread = thread_var(&base);
    let (one, two) = (base.exprs.constant(1), base.exprs.constant(2));
    let next = base.exprs.add(thread, one);
    let store = Stmt::Store { buffer: shared, index: next, value: float(0.0) };
    let guarded = Stmt::If {
        condition: Condition { index: thread, bound: two },
        then: Box::new(store.clone()),
        otherwise: None,
    };
    let alloc = |body| with_body(&base, Stmt::Alloc { buffer: shared, body: Box::new(body) });

    assert_eq!(verify(&alloc(guarded)), Ok(()));
    assert_eq!(verify(&alloc(store)), Err(VerifyError::OutOfBounds(TensorName::new("scratch"))));
}

#[test]
fn a_condition_on_a_whole_index_caps_an_access_at_that_same_index() {
    let mut base = kernel();
    let shared = scratch(&mut base, MemScope::Shared { swizzle: None }, DType::F32, 3);
    let thread = thread_var(&base);
    let looped = base.vars.push(KernelVar::Loop(VarName::new("l")));
    let (var, eight, three) =
        (base.exprs.var(looped), base.exprs.constant(8), base.exprs.constant(3));
    let scaled = base.exprs.mul(var, eight);
    let sum = base.exprs.add(scaled, thread);
    let guarded_store = |index| Stmt::For {
        var: looped,
        extent: Dim::new(2),
        kind: crate::stmt::ForKind::Serial,
        body: Box::new(Stmt::If {
            condition: Condition { index: sum, bound: three },
            then: Box::new(Stmt::Store { buffer: shared, index, value: float(0.0) }),
            otherwise: None,
        }),
    };
    let alloc = |body| with_body(&base, Stmt::Alloc { buffer: shared, body: Box::new(body) });

    assert_eq!(verify(&alloc(guarded_store(sum))), Ok(()));
    assert_eq!(
        verify(&alloc(guarded_store(scaled))),
        Err(VerifyError::OutOfBounds(TensorName::new("scratch")))
    );
}

#[test]
fn a_multiply_add_takes_f32_operands() {
    let mut base = kernel();
    let zero = base.exprs.constant(0);
    let int = ValueExpr::Const(Scalar::int(DType::I32, 2).unwrap());
    let fused = |addend: ValueExpr| Stmt::Store {
        buffer: BufferId::new(Y),
        index: zero,
        value: ValueExpr::MulAdd {
            lhs: Box::new(float(2.0)),
            rhs: Box::new(float(3.0)),
            addend: Box::new(addend),
        },
    };

    assert_eq!(verify(&with_body(&base, fused(float(1.0)))), Ok(()));
    assert!(matches!(
        verify(&with_body(&base, fused(int))),
        Err(VerifyError::WrongType { expected: DType::F32, actual: DType::I32, .. })
    ));
}

#[test]
fn a_swizzled_buffer_holds_whole_blocks_of_its_swizzle() {
    let swizzle = crate::stmt::Swizzle::for_rows(64).unwrap();
    let mut base = kernel();
    let shared = MemScope::Shared { swizzle: Some(swizzle) };
    let blocks = scratch(&mut base, shared, DType::F32, 64);
    let partial = scratch(&mut base, shared, DType::F32, 40);
    let allocated = |buffer| Stmt::Alloc { buffer, body: Box::new(Stmt::Seq(Vec::new())) };

    let whole = verify(&with_body(&base, allocated(blocks)));
    let short = verify(&with_body(&base, allocated(partial)));

    assert_eq!(whole, Ok(()));
    assert_eq!(short, Err(VerifyError::SwizzleLayout(TensorName::new("scratch"))));
}

#[test]
fn a_barrier_under_a_condition_on_the_block_index_is_allowed() {
    let mut base = kernel();
    let name = VarName::new("block");
    let block =
        base.vars.push(KernelVar::Thread { name, axis: crate::schedule::ThreadAxis::BlockX });
    let (index, one) = (base.exprs.var(block), base.exprs.constant(1));
    let body = Stmt::If {
        condition: Condition { index, bound: one },
        then: Box::new(Stmt::Barrier),
        otherwise: None,
    };

    assert_eq!(verify(&with_body(&base, body)), Ok(()));
}

#[test]
fn a_buffer_reusing_another_s_bytes_needs_room_a_barrier_and_its_host_freed() {
    let mut base = kernel();
    let host = scratch(&mut base, MemScope::Shared { swizzle: None }, DType::F32, 4);
    let guest = scratch(&mut base, MemScope::Shared { swizzle: None }, DType::F32, 4);
    let large = scratch(&mut base, MemScope::Shared { swizzle: None }, DType::F32, 8);
    let _new = base.reuses.insert(guest, host);
    let _new = base.reuses.insert(large, host);
    let zero = base.exprs.constant(0);
    let touch = |buffer| Stmt::Store { buffer, index: zero, value: float(0.0) };
    let alloc = |buffer, body: Stmt| Stmt::Alloc { buffer, body: Box::new(body) };
    let fenced = |buffer| {
        Stmt::Seq(vec![alloc(host, touch(host)), Stmt::Barrier, alloc(buffer, touch(buffer))])
    };
    let unfenced = Stmt::Seq(vec![alloc(host, touch(host)), alloc(guest, touch(guest))]);
    let inside = alloc(host, Stmt::Seq(vec![Stmt::Barrier, alloc(guest, touch(guest))]));
    let name = || TensorName::new("scratch");

    assert_eq!(verify(&with_body(&base, fenced(guest))), Ok(()));
    assert_eq!(verify(&with_body(&base, unfenced)), Err(VerifyError::ReuseUnfenced(name())));
    assert_eq!(verify(&with_body(&base, fenced(large))), Err(VerifyError::ReuseTooLarge(name())));
    assert_eq!(verify(&with_body(&base, inside)), Err(VerifyError::ReuseInsideHost(name())));
}

#[test]
fn a_4_bit_integer_is_one_half_of_an_i8() {
    let mut base = kernel();
    let local = scratch(&mut base, MemScope::Local, DType::I8, 1);
    let unbound = base.vars.push(KernelVar::Loop(VarName::new("v")));
    let thread = thread_var(&base);
    let unbound = base.exprs.var(unbound);
    let [below, zero, one, two] = [-1, 0, 1, 2].map(|value| base.exprs.constant(value));
    let byte = ValueExpr::Const(Scalar::int(DType::I8, 0x21).unwrap());
    let verified = |pair: &ValueExpr, half| {
        let value = ValueExpr::Int4 { pair: Box::new(pair.clone()), half };
        let store = Stmt::Store { buffer: local, index: zero, value };
        verify(&with_body(&base, Stmt::Alloc { buffer: local, body: Box::new(store) }))
    };

    assert_eq!([zero, one].map(|half| verified(&byte, half)), [Ok(()), Ok(())]);
    assert_eq!(
        [below, two, thread].map(|half| verified(&byte, half)),
        [(); 3].map(|()| Err(VerifyError::Int4Half))
    );
    assert_eq!(verified(&byte, unbound), Err(VerifyError::UnboundVar(VarName::new("v"))));
    let wrong_type = VerifyError::WrongType {
        place: "a pair of 4-bit integers".to_owned(),
        expected: DType::I8,
        actual: DType::F32,
    };
    assert_eq!(verified(&float(1.0), zero), Err(wrong_type));
}
