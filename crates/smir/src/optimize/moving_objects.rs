//! Accesses to an object that is another one whenever control enters a region.
//!
//! A function like `memcpy` gets other pointers from each call. Its accesses seldom
//! find their page where the last call has left it, so they should not look there
//! first. The CPU knows these pointers before it compiles the function: it has seen
//! the registers at many arrivals. [`accesses_through`] follows them from the entry
//! to the addresses that contain them.
//!
//! The entry can be the head of a loop. A register then has the value from the last
//! iteration there, so what the CPU has seen also tells about the operation that
//! computes this value.
//!
//! Accesses in a loop behind the entry are left out. Most of them stay in one page
//! for several iterations.
//!
//! The result is a guess that decides about the speed of the code only.

use std::cmp::Ordering;

use super::analysis::graph::{EntryKind, Graph, Structure};
use crate::hash::{FastHashMap, FastHashSet};
use crate::ir::SmirFunction;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{Address, SrcOperand, VReg};

/// An operand of `AND` with a bit from here on leaves several pages.
const PAGE_BYTES: i64 = 1 << 12;

/// Guest PCs of the accesses that use an address from one of the registers
/// `changing`. These hold an address in another page at most arrivals at the entry.
pub fn accesses_through(function: &SmirFunction, changing: &[VReg]) -> FastHashSet<u64> {
    let mut found = FastHashSet::default();
    let graph = Graph::new(function);
    let Some(entry) = graph.position(function.entry) else {
        return found;
    };
    if changing.is_empty() {
        return found;
    }
    let structure = Structure::new(&graph, entry);
    let mut in_loop = vec![false; graph.len()];
    let order = &structure.order[..structure.reachable];
    for &head in order {
        let head = head as usize;
        if head != entry && structure.entry_kind(head) == EntryKind::LoopHead {
            for block in structure.loop_body(&graph, head) {
                in_loop[block as usize] = true;
            }
        }
    }

    // The registers at the entry are those that the CPU has seen, also after a jump
    // back. A jump back to the head of another loop adds nothing that matters.
    let returning = returning_registers(function, &graph, &structure, entry, changing);
    let mut moving_at: FastHashMap<usize, FastHashSet<VReg>> = FastHashMap::default();
    moving_at.insert(entry, changing.iter().copied().collect());
    for &position in order {
        let position = position as usize;
        let mut moving = moving_at.remove(&position).unwrap_or_default();
        let block = &function.blocks[position];
        for (index, op) in block.ops.iter().enumerate() {
            let is_moving = |register: VReg| moving.contains(&register);
            if !in_loop[position] && operand(&op.kind).is_some_and(|at| depends(at, is_moving)) {
                found.insert(op.guest_pc);
            }
            let still_moves = keeps_page_bits(&op.kind, is_moving);
            for dest in op.kind.dests() {
                let returns =
                    returning[position].contains(&dest) && !defines(&block.ops[index + 1..], dest);
                if still_moves || returns {
                    moving.insert(dest);
                } else {
                    moving.remove(&dest);
                }
            }
        }
        moving.retain(|register| matches!(register, VReg::Arch(_)));
        for &next in graph.successors(position) {
            if structure.precedes(position, next as usize) {
                moving_at.entry(next as usize).or_default().extend(&moving);
            }
        }
    }
    found
}

/// Which of the registers `changing` have the same value at the next arrival at `head`
/// as at the end of each block, on one path at least.
fn returning_registers(
    function: &SmirFunction,
    graph: &Graph,
    structure: &Structure,
    head: usize,
    changing: &[VReg],
) -> Vec<Vec<VReg>> {
    let mut returning = vec![Vec::new(); graph.len()];
    if structure.entry_kind(head) != EntryKind::LoopHead {
        return returning;
    }
    let mut body = structure.loop_body(graph, head);
    body.sort_unstable_by(|&first, &second| {
        let is_later = structure.precedes(second as usize, first as usize);
        if is_later {
            Ordering::Less
        } else {
            Ordering::Greater
        }
    });
    let mut changed = true;
    while changed {
        changed = false;
        for &position in &body {
            let position = position as usize;
            for &register in changing {
                if returning[position].contains(&register) {
                    continue;
                }
                let returns = graph.successors(position).iter().any(|&next| {
                    let next = next as usize;
                    next == head
                        || returning[next].contains(&register)
                            && !defines(&function.blocks[next].ops, register)
                });
                if returns {
                    returning[position].push(register);
                    changed = true;
                }
            }
        }
    }
    returning
}

fn defines(ops: &[SmirOp], register: VReg) -> bool {
    ops.iter().any(|op| op.kind.dests().contains(&register))
}

fn operand(kind: &OpKind) -> Option<&Address> {
    match kind {
        OpKind::Load { addr, .. }
        | OpKind::Store { addr, .. }
        | OpKind::VLoad { addr, .. }
        | OpKind::VStore { addr, .. } => Some(addr),
        _ => None,
    }
}

fn depends(address: &Address, is_moving: impl Fn(VReg) -> bool) -> bool {
    address.registers().any(is_moving)
}

/// Whether the result is in another page whenever an operand in a moving register
/// is.
fn keeps_page_bits(kind: &OpKind, is_moving: impl Fn(VReg) -> bool) -> bool {
    let is_moving_operand = |operand: &SrcOperand| match operand {
        SrcOperand::Reg(register) => is_moving(*register),
        _ => false,
    };
    match kind {
        OpKind::Mov { src, .. } => is_moving_operand(src),
        OpKind::Add { src1, src2, .. } | OpKind::Sub { src1, src2, .. } => {
            is_moving(*src1) || is_moving_operand(src2)
        }
        OpKind::And {
            src1,
            src2: SrcOperand::Imm(mask),
            ..
        } => is_moving(*src1) && mask & !(PAGE_BYTES - 1) != 0,
        OpKind::Lea { addr, .. } | OpKind::X86Lea { addr, .. } => depends(addr, is_moving),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::flags::FlagUpdate;
    use crate::ir::types::{
        ArchReg, BlockId, FunctionId, MemWidth, OpId, OpWidth, SignExtend, X86Reg,
    };
    use crate::ir::{SmirBlock, Terminator};

    const RAX: VReg = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    const RCX: VReg = VReg::Arch(ArchReg::X86(X86Reg::Rcx));
    const RSI: VReg = VReg::Arch(ArchReg::X86(X86Reg::Rsi));
    const RDI: VReg = VReg::Arch(ArchReg::X86(X86Reg::Rdi));

    fn load(base: VReg) -> OpKind {
        OpKind::Load {
            dst: RAX,
            addr: Address::Direct(base),
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        }
    }

    fn copy(dst: VReg, src: VReg) -> OpKind {
        OpKind::Mov {
            dst,
            src: SrcOperand::Reg(src),
            width: OpWidth::W64,
        }
    }

    fn and(dst: VReg, src1: VReg, mask: i64) -> OpKind {
        OpKind::And {
            dst,
            src1,
            src2: SrcOperand::Imm(mask),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        }
    }

    /// The found accesses of blocks at 0, 1 and so on with their successors.
    fn found(blocks: Vec<(Vec<OpKind>, &[u32])>, changing: &[VReg]) -> Vec<u64> {
        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0);
        for (index, (kinds, targets)) in blocks.into_iter().enumerate() {
            let pc = index as u64;
            let mut block = SmirBlock::new(BlockId(index as u32), pc);
            for (position, kind) in kinds.into_iter().enumerate() {
                block.push_op(SmirOp::new(OpId(position as u16), pc, kind));
            }
            block.terminator = match *targets {
                [] => Terminator::Return { values: Vec::new() },
                [target] => Terminator::Branch {
                    target: BlockId(target),
                },
                [first, second] => Terminator::CondBranch {
                    cond: VReg::virt(0),
                    true_target: BlockId(first),
                    false_target: BlockId(second),
                },
                _ => unreachable!("a test block has at most two successors"),
            };
            function.add_block(block);
        }
        let mut found: Vec<u64> = accesses_through(&function, changing).into_iter().collect();
        found.sort_unstable();
        found
    }

    #[test]
    fn copies_and_sums_of_a_pointer_are_followed() {
        let blocks = || {
            vec![
                (vec![copy(RCX, RDI)], &[1u32] as &[u32]),
                (vec![load(RCX)], &[2]),
                (vec![load(RSI)], &[3]),
                (vec![load(RAX)], &[4]),
                (vec![and(RCX, RCX, -16), load(RCX)], &[5]),
                (vec![and(RCX, RCX, 15), load(RCX)], &[]),
            ]
        };
        assert_eq!(found(blocks(), &[RDI]), [1, 4]);
        assert_eq!(found(blocks(), &[RSI]), [2]);
        assert!(found(blocks(), &[]).is_empty());
    }

    #[test]
    fn either_path_to_an_access_counts() {
        let blocks = vec![
            (vec![], &[1u32, 2] as &[u32]),
            (vec![copy(RCX, RDI)], &[3]),
            (vec![copy(RCX, RSI)], &[3]),
            (vec![load(RCX)], &[]),
        ];
        assert_eq!(found(blocks, &[RDI]), [3]);
    }

    #[test]
    fn a_value_for_the_next_iteration_is_known_from_the_entry() {
        let hash = || OpKind::Not {
            dst: RCX,
            src: RAX,
            width: OpWidth::W64,
        };
        let blocks = |last: &'static [u32]| {
            vec![
                (vec![hash()], &[1u32] as &[u32]),
                (vec![load(RCX)], &[2]),
                (vec![hash()], &[3, 4]),
                (vec![load(RCX)], last),
                (vec![load(RCX)], &[]),
            ]
        };
        // The value of the first block does not get to the next iteration.
        assert_eq!(found(blocks(&[0, 4]), &[RCX]), [3, 4]);
        assert!(found(blocks(&[4]), &[RCX]).is_empty());
        assert!(found(blocks(&[0, 4]), &[RSI]).is_empty());
    }

    #[test]
    fn only_the_loop_at_the_entry_counts() {
        let blocks = |back: &'static [u32]| {
            vec![
                (vec![load(RDI)], &[1u32] as &[u32]),
                (vec![load(RDI)], &[2]),
                (vec![load(RDI)], back),
                (vec![load(RDI)], &[]),
            ]
        };
        assert_eq!(found(blocks(&[3]), &[RDI]), [0, 1, 2, 3]);
        assert_eq!(found(blocks(&[0, 3]), &[RDI]), [0, 1, 2, 3]);
        assert_eq!(found(blocks(&[1, 3]), &[RDI]), [0, 3]);
    }
}
