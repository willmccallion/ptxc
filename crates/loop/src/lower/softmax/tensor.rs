//! Lowers a softmax sum tensorized as FlashAttention-2 computes it (D115).
//! Each warp holds its rows' running maximum and sum and its output tiles
//! in registers. For each tile of keys it multiplies Q by Kᵀ into score
//! tiles, applies the logit's epilogue to them, updates the maximum,
//! rescales the sum and the output, exponentiates the scores, adds their
//! sums, packs them into the probabilities' multiplicand, and multiplies it
//! by V into the output tiles. Where the innermost step over the keys is
//! unrolled, its steps' scores are all computed before one update, as
//! FlashAttention-2 updates once per block of keys (D136). The output is
//! each tile over its row's sum.

mod online;

use crate::compute::{BinaryOp, IterVarId, Scalar, TensorExpr, VarName};
use crate::expr::{ExprId, VarId};
use crate::lower::context::Lowerer;
use crate::lower::guards::largest_at;
use crate::schedule::{CacheId, LoopAnnotation, LoopId, LoopKind, TensorizedSoftmax, ThreadAxis};
use crate::stmt::{BufferId, Condition, FragmentTile, KernelVar, Stmt, ValueExpr};
use ptxc_core::{DType, Idx};
use ptxc_target::MmaShape;

/// The serial loops outside a tensorized softmax sum's tile, by role.
struct Steps {
    /// Over the keys, outermost, but for `block`.
    keys: Vec<LoopId>,
    /// The innermost step over the keys, where it is unrolled: its steps
    /// fold into one online-softmax update.
    block: Option<LoopId>,
    /// Over the first product's depth.
    depth: Vec<LoopId>,
    /// Over the output's elements: the output tiles a warp holds.
    elements: Vec<LoopId>,
}

/// A tensorized softmax sum's fragments, other than its rows' values.
struct Fragments {
    queries: FragmentTile,
    keys: FragmentTile,
    /// The score tiles, side by side across the tile's keys.
    scores: Vec<FragmentTile>,
    probabilities: FragmentTile,
    values: FragmentTile,
    /// The output tile for the current point of the element steps.
    output: FragmentTile,
}

impl Fragments {
    fn buffers(&self) -> [BufferId; 6] {
        let scores = self.scores[0].buffer;
        let tiles = [self.queries, self.keys, self.probabilities, self.values, self.output];
        let [queries, keys, probabilities, values, output] = tiles.map(|tile| tile.buffer);
        [queries, keys, scores, probabilities, values, output]
    }
}

impl Lowerer<'_, '_> {
    /// The loops computing the one output, a softmax sum over `axis` by
    /// `logit` up to `visible`, tensorized as `tile` describes.
    pub(in crate::lower) fn tensorized_softmax(
        &mut self,
        tile: &TensorizedSoftmax,
        (axis, logit, visible): (IterVarId, &TensorExpr, Option<ExprId>),
    ) -> Stmt {
        let steps = self.steps(tile, axis);
        let once = self.queries_staged_once(tile, &steps);
        let fragments = self.softmax_fragments(tile, &steps, once.is_some());
        let rows = self.warp_rows(tile);
        let init = self.initial_state(&rows, &fragments, &steps);
        let visible = visible.map(|visible| self.key_visible(axis, visible));
        let block: Vec<LoopId> = steps.block.into_iter().collect();
        let scored = Stmt::Seq(vec![
            self.scores(tile, &fragments, &steps, once.is_none()),
            self.logits(tile, (logit, visible), &fragments),
        ]);
        let weighted = self.weighted_values(tile, &fragments, &steps);
        let per_key = Stmt::Seq(vec![
            self.wrap_loops(&block, scored),
            self.online_softmax(&rows, &fragments, &steps),
            self.wrap_loops(&block, weighted),
        ]);
        let seen = visible.and_then(|visible| self.seen_by_warp(tile, visible, steps.block));
        let per_key = match seen {
            Some(condition) => Stmt::If { condition, then: Box::new(per_key), otherwise: None },
            None => per_key,
        };
        if let Some((staged_at, needed)) =
            visible.and_then(|visible| self.seen_by_block(visible, &steps))
        {
            let _first = self.fill_guards.insert(staged_at, needed);
        }
        let keys = match once {
            Some(split) => {
                let (outer, inner) = steps.keys.split_at(split + 1);
                let loaded = self.query_fragments(tile, &fragments, &steps);
                let inner = self.wrap_loops(inner, per_key);
                self.wrap_loops(outer, Stmt::Seq(vec![loaded, inner]))
            }
            None => self.wrap_loops(&steps.keys, per_key),
        };
        let write_back = self.tensor_write_back(tile, &rows, &fragments, &steps);
        let buffers = fragments.buffers().into_iter().chain(rows.buffers());
        let body = Stmt::Seq(vec![init, keys, write_back]);
        buffers.rev().fold(body, |body, buffer| Stmt::Alloc { buffer, body: Box::new(body) })
    }

    /// The serial loops outside the tile and its depth loop, by role.
    fn steps(&self, tile: &TensorizedSoftmax, axis: IterVarId) -> Steps {
        let [m, n, k] = tile.tile.loops;
        let inside = [m, n, k, tile.depth];
        let head: Vec<LoopId> =
            self.serial_loops().into_iter().filter(|id| !inside.contains(id)).collect();
        let key_index = self.tree.exprs().vars(self.tree.axis_index(axis));
        let (keys, rest): (Vec<LoopId>, Vec<LoopId>) =
            head.iter().partition(|id| key_index.contains(&VarId::new(id.index())));
        let (depth, elements) =
            rest.iter().partition(|&&id| self.tree.loops()[id].kind == LoopKind::Reduce);
        let mut keys = keys;
        let unrolled = |id: &LoopId| self.tree.loops()[*id].annotation == LoopAnnotation::Unrolled;
        let block = keys.last().filter(|id| unrolled(id)).copied();
        if block.is_some() {
            let _block = keys.pop();
        }
        Steps { keys, block, depth, elements }
    }

    /// Where Q is staged at a loop over the keys outside the one K is, so
    /// one fill serves every step: that loop's position among the key
    /// steps, after which a warp loads its Q fragments once.
    fn queries_staged_once(&self, tile: &TensorizedSoftmax, steps: &Steps) -> Option<usize> {
        let at = |cache: CacheId| self.tree.caches()[cache.index()].at;
        let (queries, keys) = (at(tile.queries.cache), at(tile.keys.cache));
        let outside = steps.keys.iter().position(|&id| id == queries)?;
        let inside = steps.keys.iter().position(|&id| id == keys)?;
        (outside < inside).then_some(outside)
    }

    /// A warp's Q fragments, one per step of the depth, loaded from Q's
    /// tile.
    fn query_fragments(
        &mut self,
        tile: &TensorizedSoftmax,
        fragments: &Fragments,
        steps: &Steps,
    ) -> Stmt {
        let [m, _, _] = tile.tile.loops.map(|id| VarId::new(id.index()));
        let depth = VarId::new(tile.depth.index());
        let (source, at) = self.operand_access_at(&tile.queries, [m, depth], [0, 0]);
        let load = Stmt::FragmentLoad { fragment: fragments.queries, source, at };
        self.wrap_loops(&steps.depth, load)
    }

    fn softmax_fragments(
        &mut self,
        tile: &TensorizedSoftmax,
        steps: &Steps,
        held: bool,
    ) -> Fragments {
        let instruction = tile.tile.instruction;
        let MmaShape { m, n, k } = instruction.shape;
        let (half, float) = (instruction.multiplicands, DType::F32);
        let score_tiles = k.get() / n.get();
        let blocked = steps.block.map_or(1, |id| self.tree.loops()[id].extent.get());
        let buffer = self.fragment_buffer(("scores", float), [m, n], score_tiles * blocked);
        let scores = (0..score_tiles)
            .map(|tile| self.score_tile(buffer, (tile, score_tiles), steps))
            .collect();
        Fragments {
            queries: self.fragment_array(
                ("queries", half),
                [m, k],
                if held { &steps.depth } else { &[] },
            ),
            keys: self.fragment_array(("keys", half), [k, n], &[]),
            scores,
            probabilities: self.fragment_array(("probabilities", half), [m, k], &[]),
            values: self.fragment_array(("values", half), [k, n], &[]),
            output: self.fragment_array(("output", float), [m, n], &steps.elements),
        }
    }

    /// Score tile `tile` of the `per_step` the current step of the keys
    /// holds, in `buffer`: within a block, the tiles of its steps side by
    /// side, the block's step first.
    fn score_tile(
        &mut self,
        buffer: BufferId,
        (tile, per_step): (u64, u64),
        steps: &Steps,
    ) -> FragmentTile {
        let tile = self.constant(i64::try_from(tile).unwrap_or(i64::MAX));
        let Some(block) = steps.block else { return FragmentTile { buffer, tile } };
        let per_step = self.constant(i64::try_from(per_step).unwrap_or(i64::MAX));
        let step = self.kernel.exprs.var(VarId::new(block.index()));
        let first = self.kernel.exprs.mul(step, per_step);
        let index = self.kernel.exprs.add(first, tile);
        FragmentTile { buffer, tile: self.simplify(index) }
    }

    /// The scores of the current keys: each score tile zeroed, then for each
    /// step of the depth, the queries' tile and each keys' tile loaded and
    /// multiplied.
    fn scores(
        &mut self,
        tile: &TensorizedSoftmax,
        fragments: &Fragments,
        steps: &Steps,
        load_queries: bool,
    ) -> Stmt {
        let instruction = tile.tile.instruction;
        let [m, _, k] = tile.tile.loops.map(|id| VarId::new(id.index()));
        let depth = VarId::new(tile.depth.index());
        let zero = Scalar::zero(DType::F32);
        let fills =
            fragments.scores.iter().map(|&fragment| Stmt::FragmentFill { fragment, value: zero });
        let mut product = Vec::new();
        if load_queries {
            let (source, at) = self.operand_access_at(&tile.queries, [m, depth], [0, 0]);
            product.push(Stmt::FragmentLoad { fragment: fragments.queries, source, at });
        }
        let width = i64::try_from(instruction.shape.n.get()).unwrap_or(i64::MAX);
        for (index, &scores) in fragments.scores.iter().enumerate() {
            let start = width * i64::try_from(index).unwrap_or(i64::MAX);
            let (source, at) = self.operand_access_at(&tile.keys, [depth, k], [0, start]);
            product.push(Stmt::FragmentLoad { fragment: fragments.keys, source, at });
            let (a, b) = (fragments.queries, fragments.keys);
            product.push(Stmt::Mma { instruction, a, b, accumulator: scores });
        }
        let product = self.wrap_loops(&steps.depth, Stmt::Seq(product));
        Stmt::Seq(fills.chain([product]).collect())
    }

    /// Each score tile's elements set to the logit: the logit's expression
    /// with its product the score, at the score's row and key, and negative
    /// infinity at a key past the row's `visible` limit.
    fn logits(
        &mut self,
        tile: &TensorizedSoftmax,
        (logit, visible): (&TensorExpr, Option<Condition>),
        fragments: &Fragments,
    ) -> Stmt {
        let [m, _, k] = tile.tile.loops.map(|id| VarId::new(id.index()));
        let width = i64::try_from(tile.tile.instruction.shape.n.get()).unwrap_or(i64::MAX);
        let mut updates = Vec::new();
        for (index, &scores) in fragments.scores.iter().enumerate() {
            let column = self.kernel.vars.push(KernelVar::Loop(VarName::new("key")));
            let value = self.value(logit, &ValueExpr::Element(scores.buffer));
            let value = match visible {
                Some(visible) => hidden_past(visible, value),
                None => value,
            };
            let start = self.constant(width * i64::try_from(index).unwrap_or(i64::MAX));
            let column_expr = self.kernel.exprs.var(column);
            let key = self.kernel.exprs.add(start, column_expr);
            let value = self.substituted(&value, k, key);
            updates.push(Stmt::FragmentUpdate { fragment: scores, row: m, column, value });
        }
        Stmt::Seq(updates)
    }

    /// That the current keys, 16 or a `block` of steps of them, hold one the
    /// warp's last row sees: their first at or before that row's limit,
    /// where `visible` limits each row's keys and the limit grows with the
    /// row; `None` where it does not provably grow, and every step runs.
    fn seen_by_warp(
        &mut self,
        tile: &TensorizedSoftmax,
        visible: Condition,
        block: Option<LoopId>,
    ) -> Option<Condition> {
        let [m, _, k] = tile.tile.loops.map(|id| VarId::new(id.index()));
        let last_row = i64::try_from(tile.tile.instruction.shape.m.get()).ok()? - 1;
        let bound = largest_at(&mut self.kernel.exprs, visible.bound, &[(m, last_row)])?;
        let zero = self.constant(0);
        let mut first_key = self.kernel.exprs.substitute(visible.index, k, zero);
        if let Some(block) = block {
            first_key = self.kernel.exprs.substitute(first_key, VarId::new(block.index()), zero);
        }
        Some(Condition { index: self.simplify(first_key), bound: self.simplify(bound) })
    }

    /// The loop Q, K and V are staged at, and the condition over it under
    /// which a step's first key is visible to some row of the block: its
    /// last warp's last row, where the limit provably grows with the row,
    /// sees it. Every warp skips a step the block does not see, so its
    /// tiles need not be filled (D145).
    fn seen_by_block(&mut self, visible: Condition, steps: &Steps) -> Option<(LoopId, Condition)> {
        let position = |id: LoopId| self.tree.nest().iter().position(|&nested| nested == id);
        let staged_at =
            self.tree.caches().iter().map(|cache| cache.at).max_by_key(|&at| position(at))?;
        let rows: Vec<(VarId, i64)> = self
            .tree
            .nest()
            .iter()
            .filter(|&&id| self.is_block_row(id))
            .map(|&id| {
                Some((
                    VarId::new(id.index()),
                    i64::try_from(self.tree.loops()[id].extent.get()).ok()? - 1,
                ))
            })
            .collect::<Option<_>>()?;
        let bound = largest_at(&mut self.kernel.exprs, visible.bound, &rows)?;
        let zero = self.constant(0);
        let inner = steps.keys.iter().copied().chain(steps.block).filter(|&id| id != staged_at);
        let key_tile = self.tree.tensorized().map(|tile| tile.loops[2]);
        let mut first_key = visible.index;
        for id in inner.chain(key_tile) {
            first_key = self.kernel.exprs.substitute(first_key, VarId::new(id.index()), zero);
        }
        Some((
            staged_at,
            Condition { index: self.simplify(first_key), bound: self.simplify(bound) },
        ))
    }

    /// Whether loop `id` numbers a block's query rows: a warp's rows, the
    /// tile's `m`, or its warps, on `threadIdx.y`.
    fn is_block_row(&self, id: LoopId) -> bool {
        let found = &self.tree.loops()[id];
        let tile_rows = self.tree.tensorized().is_some_and(|tile| tile.loops[0] == id);
        tile_rows || found.annotation == LoopAnnotation::Bound(ThreadAxis::ThreadY)
    }

    /// The probabilities packed into a multiplicand, then for each output
    /// tile, the values' tile loaded and multiplied by them.
    fn weighted_values(
        &mut self,
        tile: &TensorizedSoftmax,
        fragments: &Fragments,
        steps: &Steps,
    ) -> Stmt {
        let [_, n, k] = tile.tile.loops.map(|id| VarId::new(id.index()));
        let pack =
            Stmt::FragmentPack { source: fragments.scores[0], target: fragments.probabilities };
        let (source, at) = self.operand_access_at(&tile.values, [k, n], [0, 0]);
        let product = Stmt::Seq(vec![
            Stmt::FragmentLoad { fragment: fragments.values, source, at },
            Stmt::Mma {
                instruction: tile.tile.instruction,
                a: fragments.probabilities,
                b: fragments.values,
                accumulator: fragments.output,
            },
        ]);
        Stmt::Seq(vec![pack, self.wrap_loops(&steps.elements, product)])
    }

    /// `value` with `var` replaced by `replacement` in every index it reads.
    fn substituted(&mut self, value: &ValueExpr, var: VarId, replacement: ExprId) -> ValueExpr {
        let index = |this: &mut Self, index: ExprId| {
            let substituted = this.kernel.exprs.substitute(index, var, replacement);
            this.simplify(substituted)
        };
        let sub = |this: &mut Self, operand: &ValueExpr| {
            Box::new(this.substituted(operand, var, replacement))
        };
        match value {
            ValueExpr::Load { buffer, index: at } => {
                ValueExpr::Load { buffer: *buffer, index: index(self, *at) }
            }
            ValueExpr::Index { index: at, dtype } => {
                ValueExpr::Index { index: index(self, *at), dtype: *dtype }
            }
            ValueExpr::Aligned(tile) => {
                ValueExpr::Aligned(FragmentTile { tile: index(self, tile.tile), ..*tile })
            }
            ValueExpr::Const(_) | ValueExpr::Element(_) => value.clone(),
            ValueExpr::Unary(op, operand) => ValueExpr::Unary(*op, sub(self, operand)),
            ValueExpr::Binary(op, lhs, rhs) => {
                ValueExpr::Binary(*op, sub(self, lhs), sub(self, rhs))
            }
            ValueExpr::Cast { to, overflow, value } => {
                ValueExpr::Cast { to: *to, overflow: *overflow, value: sub(self, value) }
            }
            ValueExpr::Select { condition, then, otherwise } => ValueExpr::Select {
                condition: sub(self, condition),
                then: sub(self, then),
                otherwise: sub(self, otherwise),
            },
            ValueExpr::MulAdd { lhs, rhs, addend } => ValueExpr::MulAdd {
                lhs: sub(self, lhs),
                rhs: sub(self, rhs),
                addend: sub(self, addend),
            },
        }
    }
}

/// `value`, or negative infinity where `visible` fails: a key the row does
/// not see.
fn hidden_past(visible: Condition, value: ValueExpr) -> ValueExpr {
    let index = |index| Box::new(ValueExpr::Index { index, dtype: DType::I64 });
    let seen = ValueExpr::Binary(BinaryOp::Less, index(visible.index), index(visible.bound));
    ValueExpr::Select {
        condition: Box::new(seen),
        then: Box::new(value),
        otherwise: Box::new(ValueExpr::Const(Scalar::lowest(DType::F32))),
    }
}
