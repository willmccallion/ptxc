//! Prints compute definitions, schedules and lowered kernels.

use super::cast::cast_name;
use super::index::write_index;
use crate::compute::{
    ComputeDef, Destination, IndexVar, IterKind, IterVarId, TensorExpr, TensorParamId, UnaryOp,
};
use crate::expr::{ExprId, VarId};
use ptxc_core::{Dim, Layout, Shape};
use std::fmt::Write;

/// The text of `def`:
///
/// ```text
/// compute matmul(%A: f32[64, 32], %B: f32[32, 16]) {
///   %i = spatial 64
///   %k = reduce 32
///   %C: f32[64, 16] = sum[%k](mul(%A[%i, %k], %B[%k, %j]))
/// }
/// ```
pub fn print_compute(def: &ComputeDef) -> String {
    let printer = ComputePrinter { def };
    let mut out = format!("compute {}(", def.name());
    for (index, param) in def.inputs().iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        let ty = type_text(param.dtype.name(), &param.shape, param.layout);
        let _infallible = write!(out, "%{}: {ty}", param.name);
    }
    out.push_str(") {\n");
    for (var, definition) in def.vars().iter_enumerated() {
        printer.write_var(&mut out, var, definition);
    }
    for output in def.outputs() {
        let ty = type_text(output.dtype.get().name(), def.stored_shape(output), output.layout);
        let _infallible = write!(out, "  %{}", output.name);
        if let Some(destination) = &output.destination {
            printer.write_destination(&mut out, destination);
        }
        let _infallible = write!(out, ": {ty} = ");
        printer.write_expr(&mut out, &output.expr);
        out.push('\n');
    }
    out.push_str("}\n");
    out
}

/// `f32[2, 3]`, or `f16[1, 8, 4, 4] channels_last` in that layout, as the
/// graph IR prints types.
fn type_text(dtype: &str, shape: &Shape, layout: Layout) -> String {
    let dims: Vec<String> = shape.dims().iter().map(|dim: &Dim| dim.get().to_string()).collect();
    let suffix = match layout {
        Layout::RowMajor => "",
        Layout::ChannelsLast => " channels_last",
    };
    format!("{dtype}[{}]{suffix}", dims.join(", "))
}

struct ComputePrinter<'d> {
    def: &'d ComputeDef,
}

impl ComputePrinter<'_> {
    fn var_name(&self, var: VarId) -> String {
        self.def.var_name(var).to_string()
    }

    fn write_var(&self, out: &mut String, var: VarId, definition: &IndexVar) {
        let _infallible = write!(out, "  %{} = ", self.var_name(var));
        match definition {
            IndexVar::Iter(axis) => {
                let iter = &self.def.iter_vars()[*axis];
                let kind = match iter.kind {
                    IterKind::Spatial => "spatial",
                    IterKind::Reduce => "reduce",
                };
                let _infallible = write!(out, "{kind} {}", iter.extent.get());
            }
            IndexVar::Loaded { tensor, index, .. } => {
                out.push_str("load ");
                self.write_load(out, *tensor, index);
            }
        }
        out.push('\n');
    }

    /// `[axis 2 from %start]`, after the name of an output written into
    /// `destination`.
    fn write_destination(&self, out: &mut String, destination: &Destination) {
        let _infallible = write!(out, "[axis {} from ", destination.axis.index());
        write_index(out, self.def.exprs(), destination.start, &|var| self.var_name(var));
        out.push(']');
    }

    fn write_load(&self, out: &mut String, tensor: TensorParamId, index: &[ExprId]) {
        let _infallible = write!(out, "%{}[", self.def.inputs()[tensor].name);
        for (position, &expr) in index.iter().enumerate() {
            if position > 0 {
                out.push_str(", ");
            }
            write_index(out, self.def.exprs(), expr, &|var| self.var_name(var));
        }
        out.push(']');
    }

    fn write_expr(&self, out: &mut String, expr: &TensorExpr) {
        match expr {
            TensorExpr::Load { tensor, index, padding } => {
                self.write_load(out, *tensor, index);
                if let Some(padding) = padding {
                    let _infallible = write!(out, " pad {padding}");
                }
            }
            TensorExpr::Const(scalar) => {
                let _infallible = write!(out, "{scalar}");
            }
            TensorExpr::Index { index, dtype } => {
                let _infallible = write!(out, "index<{}>(", dtype.name());
                write_index(out, self.def.exprs(), *index, &|var| self.var_name(var));
                out.push(')');
            }
            TensorExpr::Unary(op, value) => {
                out.push_str(op.name());
                if let UnaryOp::IsInf(sign) = op {
                    let _infallible = write!(out, "<{}>", sign.name());
                }
                self.write_args(out, &[value]);
            }
            TensorExpr::Binary(op, lhs, rhs) => {
                out.push_str(op.name());
                self.write_args(out, &[lhs, rhs]);
            }
            TensorExpr::Cast { to, overflow, value } => {
                out.push_str(&cast_name(*to, *overflow));
                self.write_args(out, &[value]);
            }
            TensorExpr::Select { condition, then, otherwise } => {
                out.push_str("select");
                self.write_args(out, &[condition, then, otherwise]);
            }
            TensorExpr::Reduce { op, axes, body } => {
                out.push_str(op.name());
                self.write_axes(out, axes);
                self.write_args(out, &[body]);
            }
            TensorExpr::ArgReduce { kind, tie, axis, body } => {
                let _infallible = write!(out, "{}<{}>", kind.name(), tie.name());
                self.write_axes(out, &[*axis]);
                self.write_args(out, &[body]);
            }
            TensorExpr::SoftmaxSum { axis, logit, value, visible } => {
                out.push_str("softmax_sum");
                self.write_axes(out, &[*axis]);
                if let Some(visible) = visible {
                    out.push_str("<to ");
                    write_index(out, self.def.exprs(), *visible, &|var| self.var_name(var));
                    out.push('>');
                }
                self.write_args(out, &[logit, value]);
            }
        }
    }

    fn write_args(&self, out: &mut String, args: &[&TensorExpr]) {
        out.push('(');
        for (position, arg) in args.iter().enumerate() {
            if position > 0 {
                out.push_str(", ");
            }
            self.write_expr(out, arg);
        }
        out.push(')');
    }

    fn write_axes(&self, out: &mut String, axes: &[IterVarId]) {
        let names: Vec<String> =
            axes.iter().map(|&axis| format!("%{}", self.def.iter_vars()[axis].name)).collect();
        let _infallible = write!(out, "[{}]", names.join(", "));
    }
}
