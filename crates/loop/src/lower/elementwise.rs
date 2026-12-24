//! Lowers a definition without a reduction: every output stored at each
//! spatial point, under every guard.

use super::context::Lowerer;
use crate::compute::{Destination, Scalar};
use crate::expr::ExprId;
use crate::stmt::{BufferId, Condition, Stmt, ValueExpr};
use ptxc_core::{Dim, Layout};

impl Lowerer<'_, '_> {
    /// The loops over every point, storing each output there.
    pub(super) fn elementwise(&mut self) -> Stmt {
        let unused = ValueExpr::Const(Scalar::bool(false));
        let mut stores = Vec::new();
        for (index, (output, &buffer)) in
            self.compute.outputs().iter().zip(&self.outputs.clone()).enumerate()
        {
            let store = match &output.destination {
                None => {
                    let index = self.output_position(index);
                    Stmt::Store { buffer, index, value: self.value(&output.expr, &unused) }
                }
                Some(into) => {
                    let value = self.value(&output.expr, &unused);
                    self.store_into(into, output.layout, (buffer, value))
                }
            };
            stores.push(self.wrap_loaded(&output.expr, store));
        }
        let guards = self.tree.guards().to_vec();
        let guarded = self.wrap_guards(&guards, Stmt::Seq(stores));
        self.wrap_loops(&self.serial_loops(), guarded)
    }

    /// `value` stored in `buffer`, which holds `into` in `layout`, at the
    /// current point moved by `into`'s start, where that lies inside it.
    fn store_into(
        &mut self,
        into: &Destination,
        layout: Layout,
        (buffer, value): (BufferId, ValueExpr),
    ) -> Stmt {
        let start = self.translate(into.start);
        let mut point = self.spatial_point();
        let along = into.axis.index();
        let moved = self.kernel.exprs.add(start, point[along]);
        point[along] = moved;
        let dims = into.shape.dims();
        let index = self.global_position(&point, dims, layout);
        let store = Stmt::Store { buffer, index, value };
        let inside = self.wrap_inside(moved, dims[along], store);
        self.wrap_index_loads(into.start, inside)
    }

    /// `body` where `index` is in `[0, extent)`.
    fn wrap_inside(&mut self, index: ExprId, extent: Dim, body: Stmt) -> Stmt {
        let bounds = [(self.constant(-1), index), (index, self.extent(extent))];
        bounds.into_iter().rev().fold(body, |body, (index, bound)| Stmt::If {
            condition: Condition { index, bound },
            then: Box::new(body),
            otherwise: None,
        })
    }
}
