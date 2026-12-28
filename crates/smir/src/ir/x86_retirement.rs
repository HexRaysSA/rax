//! Admission of observable x86 instruction retirement boundaries.

use super::{SmirFunction, ops::OpKind, types::BlockId};
use std::collections::HashMap;

/// Validate the complete graph before emitting any executable code. One
/// source encoding belongs to each executable block, including zero-op NOPs.
/// Complexity: O(B + I + O) time, O(B) auxiliary space.
pub fn validate_x86_retirement(
    function: &SmirFunction,
    exits: &HashMap<BlockId, u64>,
) -> Result<(), &'static str> {
    if !function.attrs.x86_instruction_retirement {
        return Ok(());
    }
    let mut sources = HashMap::new();
    for (&(block, pc), instruction) in &function.x86_instruction_bytes {
        if sources.insert(block, (pc, instruction)).is_some() {
            return Err("multiple x86 instructions in one retirement block");
        }
    }
    for block in &function.blocks {
        if exits.contains_key(&block.id) {
            continue;
        }
        let Some(&(pc, instruction)) = sources.get(&block.id) else {
            return Err("missing x86 retirement source instruction");
        };
        let next = pc
            .checked_add(instruction.guest_len() as u64)
            .ok_or("x86 retirement PC overflow")?;
        if pc != block.guest_pc
            || block.ops.iter().any(|op| {
                op.guest_pc != pc
                    && !(op.guest_pc == next && matches!(op.kind, OpKind::TestCondition { .. }))
            })
        {
            return Err("x86 retirement operations cross an instruction boundary");
        }
    }
    Ok(())
}

/// Restore instruction boundaries after ordinary O2 optimization. The original
/// single-instruction CFG supplies the execution order, including instructions
/// with no surviving semantic ops. Follow merged unconditional edges rather
/// than sorting PCs: a merged chain can jump backward in the address space.
/// Cross-instruction constant/copy optimization is retained. Complexity is
/// O(B + I + O) time and space; no guest execution or byte-distance inference.
pub fn split_x86_retirement(
    function: &mut SmirFunction,
    original: &SmirFunction,
) -> Result<(), &'static str> {
    use super::{SmirBlock, Terminator};
    use std::collections::HashSet;
    let originals: HashMap<_, _> = original.blocks.iter().map(|b| (b.id, b)).collect();
    let live: HashSet<_> = function.blocks.iter().map(|b| b.id).collect();
    let mut seen = HashSet::new();
    let mut result = Vec::new();
    let mut provenance = HashMap::new();
    for optimized in &function.blocks {
        if !optimized.phis.is_empty() {
            return Err("x86 retirement phi nodes");
        }
        let mut chain = Vec::new();
        let mut id = optimized.id;
        loop {
            let block = originals.get(&id).ok_or("unknown optimized x86 block")?;
            if !seen.insert(id) {
                return Err("overlapping/cyclic merged retirement chain");
            }
            chain.push(*block);
            let next = match block.terminator {
                Terminator::Branch { target } => Some(target),
                Terminator::CondBranch {
                    true_target,
                    false_target,
                    ..
                } if true_target == false_target => Some(true_target),
                _ => None,
            };
            if let Some(next) = next.filter(|next| !live.contains(next)) {
                id = next;
            } else {
                break;
            }
        }
        let mut operations: HashMap<_, Vec<_>> = HashMap::new();
        for op in &optimized.ops {
            operations.entry(op.guest_pc).or_default().push(op.clone());
        }
        for (index, original_block) in chain.iter().enumerate() {
            let mut block = SmirBlock::new(original_block.id, original_block.guest_pc);
            block.extent = original_block.extent;
            block.ops = operations.remove(&block.guest_pc).unwrap_or_default();
            let key = (block.id, block.guest_pc);
            if let Some(instruction) = original.x86_instruction_bytes.get(&key) {
                provenance.insert(key, *instruction);
            } else if chain.len() != 1 || !block.ops.is_empty() {
                return Err("missing original x86 instruction boundary");
            }
            block.terminator = if let Some(next) = chain.get(index + 1) {
                Terminator::Branch { target: next.id }
            } else {
                optimized.terminator.clone()
            };
            result.push(block);
        }
        if !operations.is_empty() {
            return Err("optimized operation has no original instruction");
        }
    }
    function.blocks = result;
    function.x86_instruction_bytes = provenance;
    function.attrs.x86_instruction_retirement = true;
    Ok(())
}
