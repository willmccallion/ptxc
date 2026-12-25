//! Lowered kernels as text: parameters, launch shape, thread indices and the
//! statement tree.

use super::cast::cast_name;
use super::index::write_index;
use crate::compute::UnaryOp;
use crate::expr::{ExprId, VarId};
use crate::stmt::{
    Access, BufferId, Condition, ForKind, KernelVar, LanePartner, LoweredKernel, MemScope, Stmt,
    ValueExpr,
};
use std::fmt::Write;

/// The text of `kernel`:
///
/// ```text
/// kernel add(%x: f32[1000] read, %sum: f32[1000] write)
///   grid(4, 1, 1) block(256, 1, 1) smem 0
///   %i.0 = blockIdx.x
///   %i.1 = threadIdx.x
///   if %i.1 + %i.0 * 256 < 1000 {
///     %sum[%i.1 + %i.0 * 256] = ...
///   }
/// ```
pub fn print_kernel(kernel: &LoweredKernel) -> String {
    let printer = KernelPrinter { kernel };
    let params: Vec<String> = kernel
        .params()
        .iter()
        .map(|param| {
            let access = match param.access {
                Access::Read => "read",
                Access::Write => "write",
            };
            format!("{} {access}", printer.buffer_type(param.buffer))
        })
        .collect();
    let launch = kernel.launch();
    let mut out = format!("kernel {}({})\n", kernel.name(), params.join(", "));
    let _infallible = writeln!(
        out,
        "  grid({}, {}, {}) block({}, {}, {}) smem {}",
        launch.grid[0].get(),
        launch.grid[1].get(),
        launch.grid[2].get(),
        launch.block[0].get(),
        launch.block[1].get(),
        launch.block[2].get(),
        kernel.smem().get()
    );
    for definition in kernel.vars() {
        if let KernelVar::Thread { name, axis } = definition {
            let _infallible = writeln!(out, "  %{name} = {}", axis.name());
        }
    }
    printer.write_stmt(&mut out, kernel.body(), 1);
    out
}

pub(super) struct KernelPrinter<'k> {
    pub(super) kernel: &'k LoweredKernel,
}

impl KernelPrinter<'_> {
    pub(super) fn name(&self, var: VarId) -> String {
        self.kernel.vars()[var].name().to_string()
    }

    pub(super) fn index(&self, out: &mut String, index: ExprId) {
        write_index(out, self.kernel.exprs(), index, &|var| self.name(var));
    }

    /// `%x: f32[1000]`.
    fn buffer_type(&self, buffer: BufferId) -> String {
        let found = &self.kernel.buffers()[buffer];
        format!("%{}: {}[{}]", found.name, found.dtype.get().name(), found.size.get())
    }

    pub(super) fn access(&self, out: &mut String, buffer: BufferId, index: ExprId) {
        let _infallible = write!(out, "%{}[", self.kernel.buffers()[buffer].name);
        self.index(out, index);
        out.push(']');
    }

    /// `buffer[index] = value`.
    fn store(
        &self,
        out: &mut String,
        pad: &str,
        (buffer, index): (BufferId, ExprId),
        value: &ValueExpr,
    ) {
        out.push_str(pad);
        self.access(out, buffer, index);
        out.push_str(" = ");
        self.value(out, value);
        out.push('\n');
    }

    /// `target <- shuffle_down source by offset`, or `shuffle_across`.
    fn shuffle(
        &self,
        out: &mut String,
        pad: &str,
        [(target, target_index), (source, source_index)]: [(BufferId, ExprId); 2],
        partner: LanePartner,
    ) {
        out.push_str(pad);
        self.access(out, target, target_index);
        let (name, offset) = match partner {
            LanePartner::Above(offset) => ("shuffle_down", offset),
            LanePartner::Across(offset) => ("shuffle_across", offset),
        };
        let _infallible = write!(out, " <- {name} ");
        self.access(out, source, source_index);
        let _infallible = writeln!(out, " by {}", offset.get());
    }

    fn write_stmt(&self, out: &mut String, stmt: &Stmt, depth: usize) {
        let pad = "  ".repeat(depth);
        match stmt {
            Stmt::Seq(stmts) => stmts.iter().for_each(|stmt| self.write_stmt(out, stmt, depth)),
            Stmt::For { var, extent, kind, body } => {
                let kind = kind_suffix(*kind);
                let _infallible =
                    writeln!(out, "{pad}for %{} in {}{kind} {{", self.name(*var), extent.get());
                self.close(out, body, depth);
            }
            Stmt::If { condition, then, otherwise } => {
                self.write_if(out, *condition, (then, otherwise.as_deref()), depth);
            }
            Stmt::Alloc { buffer, body } => {
                let (typed, scope) = (self.buffer_type(*buffer), self.scope(*buffer));
                let _infallible = writeln!(out, "{pad}alloc {typed} {scope} {{");
                self.close(out, body, depth);
            }
            Stmt::Let { var, value, body } => self.binding(out, (*var, None, *value), body, depth),
            Stmt::LoadIndex { var, buffer, index, body } => {
                self.binding(out, (*var, Some(*buffer), *index), body, depth);
            }
            Stmt::Store { buffer, index, value } => self.store(out, &pad, (*buffer, *index), value),
            Stmt::Barrier => {
                let _infallible = writeln!(out, "{pad}barrier");
            }
            Stmt::Shuffle { target, target_index, source, source_index, partner } => {
                let ends = [(*target, *target_index), (*source, *source_index)];
                self.shuffle(out, &pad, ends, *partner);
            }
            Stmt::AsyncCopy { target, target_index, source, source_index, run, bounds } => {
                let ends = [(*target, *target_index), (*source, *source_index)];
                self.async_copy(out, &pad, ends, (*run, bounds));
            }
            Stmt::AsyncCommit => {
                let _infallible = writeln!(out, "{pad}async commit");
            }
            Stmt::AsyncWait { pending } => {
                let _infallible = writeln!(out, "{pad}async wait {pending}");
            }
            Stmt::FragmentFill { fragment, value } => self.fill(out, &pad, *fragment, *value),
            Stmt::FragmentLoad { fragment, source, at } => {
                self.load_tile(out, &pad, *fragment, (*source, *at));
            }
            Stmt::Mma { instruction, a, b, accumulator } => {
                self.mma(out, &pad, *instruction, [*a, *b, *accumulator]);
            }
            Stmt::FragmentEach { fragment, row, column, body } => {
                self.each(out, depth, (*fragment, [*row, *column]), body);
            }
            Stmt::FragmentReduceRows { op, source, rows } => {
                self.reduce_rows(out, &pad, *op, [*source, *rows]);
            }
            Stmt::FragmentUpdate { fragment, row, column, value } => {
                self.update(out, &pad, (*fragment, [*row, *column]), value);
            }
            Stmt::FragmentPack { source, target } => self.pack(out, &pad, [*source, *target]),
        }
    }

    /// `let %var = index { body }`, or `let %var = %buffer[index] { body }`
    /// for an index loaded from `buffer`.
    fn binding(
        &self,
        out: &mut String,
        (var, buffer, index): (VarId, Option<BufferId>, ExprId),
        body: &Stmt,
        depth: usize,
    ) {
        let pad = "  ".repeat(depth);
        let _infallible = write!(out, "{pad}let %{} = ", self.name(var));
        match buffer {
            Some(buffer) => self.access(out, buffer, index),
            None => self.index(out, index),
        }
        out.push_str(" {\n");
        self.close(out, body, depth);
    }

    /// Where `buffer` lives, with a shared buffer's swizzle and a
    /// fragment's tile shape.
    fn scope(&self, buffer: BufferId) -> String {
        match self.kernel.buffers()[buffer].scope {
            MemScope::Global => "global".to_owned(),
            MemScope::Shared { swizzle: None } => "shared".to_owned(),
            MemScope::Shared { swizzle: Some(swizzle) } => {
                let (bits, unit, shift) = (swizzle.bits(), swizzle.unit(), swizzle.shift());
                format!("shared swizzle<{bits},{unit},{shift}>")
            }
            MemScope::Local => "local".to_owned(),
            MemScope::Fragment(shape) => {
                format!("fragment<{}x{}>", shape.rows.get(), shape.columns.get())
            }
        }
    }

    /// Writes `body` one level in, then the closing brace.
    /// `if index < bound { then } else { otherwise }`, the `else` only where
    /// there is an `otherwise`.
    fn write_if(
        &self,
        out: &mut String,
        condition: Condition,
        (then, otherwise): (&Stmt, Option<&Stmt>),
        depth: usize,
    ) {
        let pad = "  ".repeat(depth);
        out.push_str(&pad);
        out.push_str("if ");
        self.index(out, condition.index);
        out.push_str(" < ");
        self.index(out, condition.bound);
        out.push_str(" {\n");
        self.write_stmt(out, then, depth + 1);
        if let Some(otherwise) = otherwise {
            let _infallible = writeln!(out, "{pad}}} else {{");
            self.write_stmt(out, otherwise, depth + 1);
        }
        let _infallible = writeln!(out, "{pad}}}");
    }

    pub(super) fn close(&self, out: &mut String, body: &Stmt, depth: usize) {
        self.write_stmt(out, body, depth + 1);
        let _infallible = writeln!(out, "{}}}", "  ".repeat(depth));
    }

    pub(super) fn value(&self, out: &mut String, value: &ValueExpr) {
        match value {
            ValueExpr::Load { buffer, index } => self.access(out, *buffer, *index),
            ValueExpr::Int4 { pair, half } => {
                out.push_str("int4(");
                self.value(out, pair);
                out.push_str(", ");
                self.index(out, *half);
                out.push(')');
            }
            ValueExpr::Element(fragment) => {
                let _infallible =
                    write!(out, "element(%{})", self.kernel.buffers()[*fragment].name);
            }
            ValueExpr::Aligned(tile) => {
                out.push_str("aligned(");
                self.access(out, tile.buffer, tile.tile);
                out.push(')');
            }
            ValueExpr::Const(scalar) => {
                let _infallible = write!(out, "{scalar}");
            }
            ValueExpr::Index { index, dtype } => {
                let _infallible = write!(out, "index<{}>(", dtype.name());
                self.index(out, *index);
                out.push(')');
            }
            ValueExpr::Unary(op, operand) => {
                out.push_str(op.name());
                if let UnaryOp::IsInf(sign) = op {
                    let _infallible = write!(out, "<{}>", sign.name());
                }
                self.args(out, &[operand]);
            }
            ValueExpr::Binary(op, lhs, rhs) => {
                out.push_str(op.name());
                self.args(out, &[lhs, rhs]);
            }
            ValueExpr::Cast { to, overflow, value } => {
                out.push_str(&cast_name(*to, *overflow));
                self.args(out, &[value]);
            }
            ValueExpr::Select { condition, then, otherwise } => {
                out.push_str("select");
                self.args(out, &[condition, then, otherwise]);
            }
            ValueExpr::MulAdd { lhs, rhs, addend } => {
                out.push_str("fma");
                self.args(out, &[lhs, rhs, addend]);
            }
        }
    }

    fn args(&self, out: &mut String, args: &[&ValueExpr]) {
        out.push('(');
        for (position, arg) in args.iter().enumerate() {
            if position > 0 {
                out.push_str(", ");
            }
            self.value(out, arg);
        }
        out.push(')');
    }
}

/// How a `for` line marks its loop's kind.
const fn kind_suffix(kind: ForKind) -> &'static str {
    match kind {
        ForKind::Serial => "",
        ForKind::Unrolled => " unroll",
        ForKind::Vectorized => " vectorize",
    }
}
