//! Each fragment's role: an operand of an `mma`, from the `mma`s that use
//! it, or a one-column fragment of per-row values beside an accumulator.

use super::CodegenError;
use super::fragment::Fragment;
use super::lanes::Role;
use ptxc_loop::{BufferId, FragmentTile, LoweredKernel, MemScope, Stmt};
use ptxc_target::{MmaInstruction, Target};
use std::collections::HashMap;

/// What a fragment statement makes a fragment: an operand of an `mma`, or
/// the rows a row reduction combines an accumulator's tile into.
enum FragmentUse {
    Mma(MmaInstruction, [FragmentTile; 3]),
    Rows { source: FragmentTile, rows: FragmentTile },
}

/// Every fragment of `kernel` by its role: each operand of an `mma` the
/// target supports, and each one-column fragment the rows of an `mma`'s
/// tiles of as many rows. A row reduction must reduce an accumulator into
/// such rows.
pub(super) fn fragments(
    kernel: &LoweredKernel,
    target: &Target,
) -> Result<HashMap<BufferId, Fragment>, CodegenError> {
    let mut uses = Vec::new();
    collect_uses(kernel.body(), &mut uses);
    let mut found = HashMap::new();
    let mut instructions = Vec::new();
    for found_use in &uses {
        let FragmentUse::Mma(instruction, operands) = found_use else { continue };
        let shape = instruction.shape;
        if target
            .mma_instruction(shape, instruction.multiplicands, instruction.accumulator)
            .is_none()
        {
            return Err(CodegenError::Unsupported { op: "an mma the target lacks" });
        }
        instructions.push(*instruction);
        for (tile, role) in operands.iter().zip([Role::Lhs, Role::Rhs, Role::Accumulator]) {
            assign(&mut found, tile.buffer, Fragment { role, instruction: *instruction })?;
        }
    }
    for (buffer, found_buffer) in kernel.buffers().iter_enumerated() {
        let MemScope::Fragment(shape) = found_buffer.scope else { continue };
        if shape.columns.get() != 1 || found.contains_key(&buffer) {
            continue;
        }
        let of_rows = instructions.iter().find(|instruction| instruction.shape.m == shape.rows);
        if let Some(&instruction) = of_rows {
            assign(&mut found, buffer, Fragment { role: Role::Rows, instruction })?;
        }
    }
    for found_use in &uses {
        let FragmentUse::Rows { source, rows } = found_use else { continue };
        let role = |tile: &FragmentTile| found.get(&tile.buffer).map(|fragment| fragment.role);
        if role(source) != Some(Role::Accumulator) || role(rows) != Some(Role::Rows) {
            return Err(CodegenError::Unsupported { op: "a row reduction of no accumulator" });
        }
    }
    Ok(found)
}

/// Records `buffer` as `fragment`, unless another use gave it another role.
fn assign(
    found: &mut HashMap<BufferId, Fragment>,
    buffer: BufferId,
    fragment: Fragment,
) -> Result<(), CodegenError> {
    if found.insert(buffer, fragment).is_some_and(|previous| previous != fragment) {
        return Err(CodegenError::Unsupported { op: "a fragment in two roles" });
    }
    Ok(())
}

fn collect_uses(stmt: &Stmt, uses: &mut Vec<FragmentUse>) {
    match stmt {
        Stmt::Seq(stmts) => stmts.iter().for_each(|stmt| collect_uses(stmt, uses)),
        Stmt::For { body, .. }
        | Stmt::Let { body, .. }
        | Stmt::Alloc { body, .. }
        | Stmt::LoadIndex { body, .. }
        | Stmt::FragmentEach { body, .. } => collect_uses(body, uses),
        Stmt::If { then, otherwise, .. } => {
            collect_uses(then, uses);
            if let Some(otherwise) = otherwise {
                collect_uses(otherwise, uses);
            }
        }
        Stmt::Mma { instruction, a, b, accumulator } => {
            uses.push(FragmentUse::Mma(*instruction, [*a, *b, *accumulator]));
        }
        Stmt::FragmentReduceRows { source, rows, .. } => {
            uses.push(FragmentUse::Rows { source: *source, rows: *rows });
        }
        Stmt::Store { .. }
        | Stmt::Barrier
        | Stmt::ShuffleDown { .. }
        | Stmt::AsyncCopy { .. }
        | Stmt::AsyncCommit
        | Stmt::AsyncWait { .. }
        | Stmt::FragmentFill { .. }
        | Stmt::FragmentLoad { .. }
        | Stmt::FragmentUpdate { .. }
        | Stmt::FragmentPack { .. } => {}
    }
}
