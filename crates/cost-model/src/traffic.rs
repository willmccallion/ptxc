//! One thread's work and traffic through a kernel's statements, every
//! loop's iterations counted and the larger branch of each `If` taken.

use crate::to_f64;
use ptxc_loop::{BufferId, ForKind, FragmentTile, LoweredKernel, MemScope, Stmt, ValueExpr};

/// The lanes of a warp, which run a fragment statement together.
const WARP_LANES: f64 = 32.0;

/// The work and traffic of one thread of `kernel`.
pub(crate) fn thread_totals(kernel: &LoweredKernel) -> Totals {
    let mut counter = Counter { kernel, totals: Totals::default() };
    counter.statement(kernel.body(), 1.0);
    counter.totals
}

/// Work and bytes, for one thread or for all.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub(crate) struct Totals {
    pub(crate) flops: f64,
    pub(crate) tensor_flops: f64,
    pub(crate) global: f64,
    pub(crate) shared: f64,
    pub(crate) local: f64,
    /// Global and shared bytes moved by vector accesses.
    pub(crate) vector: f64,
}

impl Totals {
    pub(crate) fn scaled(self, by: f64) -> Self {
        Self {
            flops: self.flops * by,
            tensor_flops: self.tensor_flops * by,
            global: self.global * by,
            shared: self.shared * by,
            local: self.local * by,
            vector: self.vector * by,
        }
    }

    fn add(&mut self, other: Self) {
        self.flops += other.flops;
        self.tensor_flops += other.tensor_flops;
        self.global += other.global;
        self.shared += other.shared;
        self.local += other.local;
        self.vector += other.vector;
    }

    /// The larger, by bytes moved and work done, of two branches' totals;
    /// the first of equals.
    fn larger(self, other: Self) -> Self {
        if other.total() > self.total() { other } else { self }
    }

    /// The work done and bytes moved, summed.
    fn total(self) -> f64 {
        self.flops + self.tensor_flops + self.global + self.shared + self.local
    }
}

/// The shuffles and combines a lane adds to its part of a row reduction:
/// one each with the lanes 1 and 2 apart.
const ROW_SHUFFLES: f64 = 2.0;

/// Counts one thread's work through a kernel's statements.
struct Counter<'k> {
    kernel: &'k LoweredKernel,
    totals: Totals,
}

impl Counter<'_> {
    /// Adds `stmt`'s work, run `times` times.
    fn statement(&mut self, stmt: &Stmt, times: f64) {
        match stmt {
            Stmt::Seq(stmts) => stmts.iter().for_each(|stmt| self.statement(stmt, times)),
            Stmt::For { extent, kind, body, .. } => {
                let iterations = to_f64(extent.get());
                if *kind == ForKind::Vectorized {
                    self.vector_copy(body, times * iterations);
                }
                self.statement(body, times * iterations);
            }
            Stmt::If { then, otherwise, .. } => self.branches(then, otherwise.as_deref(), times),
            Stmt::Let { body, .. } | Stmt::Alloc { body, .. } => self.statement(body, times),
            Stmt::LoadIndex { buffer, body, .. } => {
                self.access(*buffer, times);
                self.statement(body, times);
            }
            Stmt::Store { buffer, value, .. } => {
                self.access(*buffer, times);
                self.value(value, times);
            }
            Stmt::Shuffle { target, source, .. } => {
                self.access(*target, times);
                self.access(*source, times);
            }
            Stmt::AsyncCopy { target, source, run, .. } => {
                let elements = times * to_f64(run.get());
                self.access(*target, elements);
                self.access(*source, elements);
                if run.get() > 1 {
                    let bytes = self.wide_bytes(*target) + self.wide_bytes(*source);
                    self.totals.vector = bytes.mul_add(elements, self.totals.vector);
                }
            }
            Stmt::FragmentLoad { fragment, source, .. } => {
                let elements = self.fragment_elements(*fragment) / WARP_LANES;
                self.access(*source, times * elements);
            }
            Stmt::Mma { instruction, .. } => {
                let shape = instruction.shape;
                let products = to_f64(shape.m.get() * shape.n.get() * shape.k.get());
                self.totals.tensor_flops += 2.0 * products * times / WARP_LANES;
            }
            Stmt::FragmentEach { fragment, body, .. } => {
                let elements = self.fragment_elements(*fragment) / WARP_LANES;
                self.statement(body, times * elements);
            }
            Stmt::FragmentUpdate { fragment, value, .. } => {
                let elements = self.fragment_elements(*fragment) / WARP_LANES;
                self.value(value, times * elements);
            }
            Stmt::FragmentPack { target, .. } => self.per_element(*target, 0.0, times),
            Stmt::FragmentReduceRows { source, .. } => {
                self.per_element(*source, ROW_SHUFFLES, times);
            }
            Stmt::Barrier
            | Stmt::AsyncCommit
            | Stmt::AsyncWait { .. }
            | Stmt::FragmentFill { .. } => {}
        }
    }

    /// Adds one operation for each of a lane's elements of `tile`, and
    /// `extra` more, as a pack converts and a row reduction combines.
    fn per_element(&mut self, tile: FragmentTile, extra: f64, times: f64) {
        let elements = self.fragment_elements(tile) / WARP_LANES;
        self.totals.flops = (elements + extra).mul_add(times, self.totals.flops);
    }

    /// Adds the larger of an `If`'s two branches: one of them runs.
    fn branches(&mut self, then: &Stmt, otherwise: Option<&Stmt>, times: f64) {
        let taken = |stmt: &Stmt| {
            let mut branch = Counter { kernel: self.kernel, totals: Totals::default() };
            branch.statement(stmt, times);
            branch.totals
        };
        let larger = taken(then).larger(otherwise.map_or_else(Totals::default, taken));
        self.totals.add(larger);
    }

    /// Adds the bytes of `times` elements of `buffer`, by its scope.
    fn access(&mut self, buffer: BufferId, times: f64) {
        let found = &self.kernel.buffers()[buffer];
        let bytes = times * to_f64(found.dtype.element_size().get());
        match found.scope {
            MemScope::Global => self.totals.global += bytes,
            MemScope::Shared { .. } => self.totals.shared += bytes,
            MemScope::Local | MemScope::Fragment(_) => self.totals.local += bytes,
        }
    }

    /// Adds the arithmetic and loads of `value`, computed `times` times.
    fn value(&mut self, value: &ValueExpr, times: f64) {
        for (buffer, _) in value.loads() {
            self.access(buffer, times);
        }
        self.totals.flops = operations(value).mul_add(times, self.totals.flops);
    }

    /// Adds the global and shared bytes of a vectorized loop's copy, run
    /// `times` times in all.
    fn vector_copy(&mut self, body: &Stmt, times: f64) {
        let Stmt::Store { buffer, value, .. } = body else { return };
        let loaded: f64 = value.loads().into_iter().map(|(read, _)| self.wide_bytes(read)).sum();
        self.totals.vector = (self.wide_bytes(*buffer) + loaded).mul_add(times, self.totals.vector);
    }

    /// The bytes of an element of `buffer` where a vector access to it
    /// moves global or shared memory, and none where it stays in registers.
    fn wide_bytes(&self, buffer: BufferId) -> f64 {
        let found = &self.kernel.buffers()[buffer];
        match found.scope {
            MemScope::Global | MemScope::Shared { .. } => to_f64(found.dtype.element_size().get()),
            MemScope::Local | MemScope::Fragment(_) => 0.0,
        }
    }

    /// The elements of `fragment`'s tile.
    fn fragment_elements(&self, fragment: FragmentTile) -> f64 {
        match self.kernel.buffers()[fragment.buffer].scope {
            MemScope::Fragment(shape) => to_f64(shape.rows.get() * shape.columns.get()),
            _ => 0.0,
        }
    }
}

/// The arithmetic operations `value` computes: one each, two for a fused
/// multiply-add, none for a load, constant or cast.
fn operations(value: &ValueExpr) -> f64 {
    match value {
        ValueExpr::Load { .. }
        | ValueExpr::Const(_)
        | ValueExpr::Element(_)
        | ValueExpr::Aligned(_)
        | ValueExpr::Index { .. } => 0.0,
        ValueExpr::Cast { value, .. } | ValueExpr::Int4 { pair: value, .. } => operations(value),
        ValueExpr::Unary(_, operand) => 1.0 + operations(operand),
        ValueExpr::Binary(_, lhs, rhs) => 1.0 + operations(lhs) + operations(rhs),
        ValueExpr::MulAdd { lhs, rhs, addend } => {
            2.0 + operations(lhs) + operations(rhs) + operations(addend)
        }
        ValueExpr::Select { condition, then, otherwise } => {
            1.0 + operations(condition) + operations(then) + operations(otherwise)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Totals, operations};
    use ptxc_loop::{BinaryOp, Scalar, UnaryOp, ValueExpr};

    /// A value of `depth` negations of a constant: `depth` operations.
    fn negations(depth: u32) -> ValueExpr {
        let constant = ValueExpr::Const(Scalar::f32(1.0));
        (0..depth).fold(constant, |value, _| ValueExpr::Unary(UnaryOp::Neg, Box::new(value)))
    }

    #[test]
    fn an_expression_counts_its_own_operation_and_its_operands() {
        let binary =
            ValueExpr::Binary(BinaryOp::Add, Box::new(negations(2)), Box::new(negations(3)));
        let fused = ValueExpr::MulAdd {
            lhs: Box::new(negations(3)),
            rhs: Box::new(negations(4)),
            addend: Box::new(negations(5)),
        };
        let select = ValueExpr::Select {
            condition: Box::new(negations(3)),
            then: Box::new(negations(4)),
            otherwise: Box::new(negations(5)),
        };

        assert_eq!(operations(&binary), 1.0 + 2.0 + 3.0);
        assert_eq!(operations(&fused), 2.0 + 3.0 + 4.0 + 5.0);
        assert_eq!(operations(&select), 1.0 + 3.0 + 4.0 + 5.0);
    }

    #[test]
    fn adding_totals_sums_each_field() {
        let mut sum = Totals {
            flops: 1.0,
            tensor_flops: 2.0,
            global: 3.0,
            shared: 4.0,
            local: 5.0,
            vector: 6.0,
        };

        sum.add(Totals {
            flops: 10.0,
            tensor_flops: 20.0,
            global: 30.0,
            shared: 40.0,
            local: 50.0,
            vector: 60.0,
        });

        let expected = Totals {
            flops: 11.0,
            tensor_flops: 22.0,
            global: 33.0,
            shared: 44.0,
            local: 55.0,
            vector: 66.0,
        };
        assert_eq!(sum, expected);
    }

    #[test]
    fn the_larger_branch_counts_every_kind_of_work_and_traffic() {
        let small = Totals { flops: 1.0, ..Totals::default() };
        let larger = [
            Totals { tensor_flops: 2.0, ..Totals::default() },
            Totals { global: 2.0, ..Totals::default() },
            Totals { shared: 2.0, ..Totals::default() },
            Totals { local: 2.0, ..Totals::default() },
            Totals { flops: 1.0, local: 1.0, ..Totals::default() },
        ];

        for large in larger {
            assert_eq!(small.larger(large), large);
            assert_eq!(large.larger(small), large);
        }
    }

    #[test]
    fn branches_of_equal_size_count_the_first() {
        let first = Totals { global: 1.0, ..Totals::default() };
        let second = Totals { shared: 1.0, ..Totals::default() };

        assert_eq!(first.larger(second), first);
    }
}
