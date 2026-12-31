//! Loads that decide a conditional branch close behind them.
//!
//! The branch predictor of the host guesses the direction of a branch that
//! depends on loaded data, for example in a search. A wrong guess costs the time
//! until the load has completed. So these loads gain from an address that is
//! known early, and most others do not, because the host executes the code behind
//! them in the meantime.
//!
//! [`deciding_loads`] follows the operands of each condition backwards, through
//! the operations of its block and of the blocks that lead to it. It goes on
//! through the address of a load, whose value then depends on two loads.

use std::collections::VecDeque;

use crate::hash::{FastHashMap, FastHashSet};
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{BlockId, SrcOperand, VReg};
use crate::ir::{SmirBlock, SmirFunction, Terminator};

/// Operations behind a load up to the branch. The host has found the value of an
/// earlier load when it reaches the branch.
const DISTANCE: usize = 16;

/// The positions of the loads that decide a branch, by block and operation.
pub fn deciding_loads(function: &SmirFunction) -> FastHashSet<(BlockId, usize)> {
    let blocks: FastHashMap<BlockId, &SmirBlock> = function
        .blocks
        .iter()
        .map(|block| (block.id, block))
        .collect();
    // A computed jump with several targets does not count: the branch behind one of
    // them says little about the other ones, for example the callers of a
    // comparison.
    let mut previous: FastHashMap<BlockId, Vec<BlockId>> = FastHashMap::default();
    for block in &function.blocks {
        let targets = block.successors();
        let is_direct = matches!(
            block.terminator,
            Terminator::Branch { .. } | Terminator::CondBranch { .. }
        );
        if is_direct || targets.len() == 1 {
            for target in targets {
                previous.entry(target).or_default().push(block.id);
            }
        }
    }

    let mut found = FastHashSet::default();
    for block in &function.blocks {
        let Terminator::CondBranch { cond, .. } = block.terminator else {
            continue;
        };
        // The first arrival at a block has the shortest way to the branch.
        let mut reached = FastHashSet::default();
        let mut searches = VecDeque::from([(block, Search::new(cond))]);
        while let Some((block, mut search)) = searches.pop_front() {
            for (position, op) in block.ops.iter().enumerate().rev() {
                if search.is_done() {
                    break;
                }
                if search.visit(&op.kind) && !has_constant_address(&block.ops[..position], op) {
                    found.insert((block.id, position));
                }
            }
            search.distance += 1;
            if search.is_done() {
                continue;
            }
            for id in previous.get(&block.id).into_iter().flatten() {
                if reached.insert(*id) {
                    searches.push_back((blocks[id], search.clone()));
                }
            }
        }
    }
    found
}

/// Whether the operations in front of a load in its block give its address as a
/// constant. The host then knows it early, and the register often holds the
/// addresses of different objects in turn.
fn has_constant_address(before: &[SmirOp], load: &SmirOp) -> bool {
    let (OpKind::Load { addr, .. } | OpKind::LoadPair { addr, .. }) = &load.kind else {
        return false;
    };
    addr.registers().all(|register| {
        let mut writers = before.iter().rev();
        let writer = writers.find(|op| op.kind.dests().contains(&register));
        writer.is_some_and(|op| {
            matches!(
                op.kind,
                OpKind::Mov {
                    src: SrcOperand::Imm(_) | SrcOperand::Imm64(_),
                    ..
                }
            )
        })
    })
}

/// The registers and flags that decide a branch at a position in front of it.
#[derive(Clone)]
struct Search {
    registers: Vec<VReg>,
    flags: bool,
    distance: usize,
}

impl Search {
    fn new(condition: VReg) -> Self {
        Self {
            registers: vec![condition],
            flags: false,
            distance: 0,
        }
    }

    fn is_done(&self) -> bool {
        self.distance >= DISTANCE || (self.registers.is_empty() && !self.flags)
    }

    /// Continue in front of an operation. Returns whether it is a load that decides
    /// the branch.
    fn visit(&mut self, kind: &OpKind) -> bool {
        self.distance += 1;
        let writes_flags = !kind.flags_written().is_empty();
        let mut decides = self.flags && writes_flags;
        for register in kind.dests() {
            let before = self.registers.len();
            self.registers.retain(|wanted| *wanted != register);
            decides |= self.registers.len() != before;
        }
        if !decides {
            return false;
        }
        if writes_flags {
            self.flags = false;
        }
        self.flags |= !kind.flags_read().is_empty();
        self.registers.extend(kind.source_vregs());
        matches!(kind, OpKind::Load { .. } | OpKind::LoadPair { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::flags::FlagUpdate;
    use crate::ir::types::{
        Address, ArchReg, Condition, DispSize, FunctionId, MemWidth, OpId, OpWidth, SignExtend,
        VirtualId, X86Reg,
    };
    use X86Reg::{Rax, Rbx, Rcx, Rdi, Rdx, Rsi};

    fn reg(register: X86Reg) -> VReg {
        VReg::Arch(ArchReg::X86(register))
    }

    fn load(dst: X86Reg, base: X86Reg) -> OpKind {
        OpKind::Load {
            dst: reg(dst),
            addr: Address::BaseOffset {
                base: reg(base),
                offset: 8,
                disp_size: DispSize::Auto,
            },
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        }
    }

    /// An addition that writes the flags or not.
    fn add(dst: X86Reg, src: X86Reg, flags: FlagUpdate) -> OpKind {
        OpKind::Add {
            dst: reg(dst),
            src1: reg(dst),
            src2: SrcOperand::Reg(reg(src)),
            width: OpWidth::W64,
            flags,
        }
    }

    fn compare(one: X86Reg, other: X86Reg) -> OpKind {
        OpKind::Cmp {
            src1: reg(one),
            src2: SrcOperand::Reg(reg(other)),
            width: OpWidth::W64,
        }
    }

    const CONDITION: VReg = VReg::Virtual(VirtualId(0));

    fn jump(target: u32) -> Terminator {
        Terminator::Branch {
            target: BlockId(target),
        }
    }

    /// The blocks with their numbers as identifiers. One without a terminator
    /// branches to block `to.0` or `to.1`.
    fn found(blocks: Vec<(Vec<OpKind>, Result<Terminator, (u32, u32)>)>) -> Vec<(u32, usize)> {
        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
        for (number, (mut ops, terminator)) in (0..).zip(blocks) {
            let mut block = SmirBlock::new(BlockId(number), 0x1000);
            let terminator = terminator.unwrap_or_else(|(taken, other)| {
                ops.push(OpKind::SetCC {
                    dst: CONDITION,
                    cond: Condition::Ne,
                    width: OpWidth::W64,
                });
                Terminator::CondBranch {
                    cond: CONDITION,
                    true_target: BlockId(taken),
                    false_target: BlockId(other),
                }
            });
            for (index, kind) in (0..).zip(ops) {
                block.push_op(SmirOp::new(OpId(index), 0x1000, kind));
            }
            block.set_terminator(terminator);
            function.add_block(block);
        }
        let mut found: Vec<_> = deciding_loads(&function)
            .into_iter()
            .map(|(block, position)| (block.0, position))
            .collect();
        found.sort_unstable();
        found
    }

    fn end() -> (Vec<OpKind>, Result<Terminator, (u32, u32)>) {
        (Vec::new(), Ok(Terminator::Unreachable))
    }

    #[test]
    fn a_load_decides_through_operations_and_other_loads() {
        let path = vec![
            load(Rdi, Rsi), // the address of the next load
            load(Rax, Rdi),
            load(Rdx, Rsi), // not a part of the comparison
            add(Rax, Rcx, FlagUpdate::None),
            compare(Rax, Rbx),
        ];
        let blocks = vec![(path, Err((1, 2))), end(), end()];
        assert_eq!(found(blocks), [(0, 0), (0, 1)]);
    }

    #[test]
    fn the_last_operation_with_flags_decides() {
        let path = vec![
            load(Rax, Rsi),
            compare(Rax, Rbx),
            load(Rdx, Rsi),
            add(Rdx, Rcx, FlagUpdate::All),
        ];
        let blocks = vec![(path, Err((1, 2))), end(), end()];
        assert_eq!(found(blocks), [(0, 2)]);
        // A register that is written again does not decide either.
        let path = vec![load(Rax, Rsi), load(Rax, Rdi), compare(Rax, Rbx)];
        let blocks = vec![(path, Err((1, 2))), end(), end()];
        assert_eq!(found(blocks), [(0, 1)]);
    }

    #[test]
    fn a_constant_address_needs_no_guess() {
        let constant = |dst| OpKind::Mov {
            dst: reg(dst),
            src: SrcOperand::Imm(0x4_0000),
            width: OpWidth::W64,
        };
        let path = |last: OpKind| {
            let path = vec![constant(Rsi), last, load(Rax, Rsi), compare(Rax, Rbx)];
            vec![(path, Err((1, 2))), end(), end()]
        };
        assert_eq!(found(path(constant(Rdx))), []);
        // Only the last value of the register counts.
        assert_eq!(found(path(add(Rsi, Rcx, FlagUpdate::None))), [(0, 2)]);
    }

    /// The value can come from other blocks, also over the back edge of a loop.
    #[test]
    fn the_search_goes_back_on_every_way() {
        let blocks = || {
            vec![
                (vec![load(Rax, Rsi)], Ok(jump(1))),
                (vec![compare(Rax, Rbx)], Err((2, 3))),
                (vec![load(Rcx, Rsi), load(Rax, Rdi)], Ok(jump(1))),
                end(),
            ]
        };
        assert_eq!(found(blocks()), [(0, 0), (2, 1)]);
        // A function of several callers does not know what they do with its result.
        let computed = |targets: &[u32]| {
            let mut blocks = blocks();
            blocks[0].1 = Ok(Terminator::IndirectBranch {
                target: reg(Rcx),
                possible_targets: targets.iter().copied().map(BlockId).collect(),
            });
            found(blocks)
        };
        assert_eq!(computed(&[1, 3]), [(2, 1)]);
        assert_eq!(computed(&[1]), [(0, 0), (2, 1)]);
        // The value that the only block of a loop compares is the one that it has
        // loaded in the iteration before.
        let path = vec![compare(Rax, Rbx), load(Rax, Rdi)];
        assert_eq!(found(vec![(path, Err((0, 1))), end()]), [(0, 1)]);
    }

    #[test]
    fn a_load_far_in_front_does_not_decide() {
        for (others, expected) in [(DISTANCE - 3, true), (DISTANCE - 2, false)] {
            let mut path = vec![load(Rax, Rsi)];
            path.resize(1 + others, add(Rcx, Rdx, FlagUpdate::None));
            path.push(compare(Rax, Rbx));
            let blocks = vec![(path, Err((1, 2))), end(), end()];
            assert_eq!(!found(blocks).is_empty(), expected, "{others} operations");
        }
    }

    /// The search ends although it never finds the condition.
    #[test]
    fn a_cycle_of_empty_blocks_has_no_loads() {
        let branch = Terminator::CondBranch {
            cond: CONDITION,
            true_target: BlockId(2),
            false_target: BlockId(1),
        };
        let blocks = vec![end(), (Vec::new(), Ok(jump(2))), (Vec::new(), Ok(branch))];
        assert_eq!(found(blocks), []);
    }
}
