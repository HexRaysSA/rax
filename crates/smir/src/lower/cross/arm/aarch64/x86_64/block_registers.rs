//! The registers that the operations of a block name.
//!
//! Several analyses and the lowering ask for them. An operation returns them in
//! a new vector each time, so they are collected once.

use crate::ir::types::VReg;
use crate::ir::{SmirBlock, Terminator};

#[derive(Debug, Default)]
pub(super) struct BlockRegisters {
    /// Destinations and sources of the first operation, then of the next one.
    registers: Vec<VReg>,
    /// Where the destinations and the sources of each operation end.
    ends: Vec<(usize, usize)>,
    /// Registers that the terminator reads.
    pub(super) terminator: Vec<VReg>,
}

impl BlockRegisters {
    pub(super) fn new(block: &SmirBlock) -> Self {
        let mut registers = Vec::with_capacity(3 * block.ops.len());
        let ends = block
            .ops
            .iter()
            .map(|op| {
                registers.extend(op.kind.dests());
                let dests = registers.len();
                registers.extend(op.kind.source_vregs());
                (dests, registers.len())
            })
            .collect();
        Self {
            registers,
            ends,
            terminator: terminator_sources(&block.terminator),
        }
    }

    /// Registers that operation `index` writes.
    pub(super) fn dests(&self, index: usize) -> &[VReg] {
        let start = index
            .checked_sub(1)
            .map_or(0, |previous| self.ends[previous].1);
        &self.registers[start..self.ends[index].0]
    }

    /// Registers that operation `index` reads.
    pub(super) fn sources(&self, index: usize) -> &[VReg] {
        let (start, end) = self.ends[index];
        &self.registers[start..end]
    }

    /// Every register that the block names, some of them more than once.
    pub(super) fn all(&self) -> impl Iterator<Item = VReg> {
        self.registers.iter().chain(&self.terminator).copied()
    }
}

/// Registers that the terminator reads.
fn terminator_sources(terminator: &Terminator) -> Vec<VReg> {
    match terminator {
        Terminator::CondBranch { cond, .. }
        | Terminator::IndirectBranch { target: cond, .. }
        | Terminator::Switch { index: cond, .. } => vec![*cond],
        Terminator::Call { target, args, .. } | Terminator::TailCall { target, args } => {
            let mut sources: Vec<VReg> = target.regs().into_iter().collect();
            sources.extend(args);
            sources
        }
        Terminator::Return { values } => values.clone(),
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::FunctionBuilder;
    use crate::ir::flags::FlagUpdate;
    use crate::ir::ops::OpKind;
    use crate::ir::types::{ArchReg, ArmReg, FunctionId, OpWidth, SrcOperand};

    #[test]
    fn registers_belong_to_their_operation() {
        let x = |number| VReg::Arch(ArchReg::Arm(ArmReg::X(number)));
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        builder.push_op(
            0x1000,
            OpKind::Add {
                dst: x(0),
                src1: x(1),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        builder.push_op(0x1004, OpKind::Nop);
        builder.push_op(
            0x1008,
            OpKind::Mov {
                dst: x(3),
                src: SrcOperand::Imm(1),
                width: OpWidth::W64,
            },
        );
        builder.set_terminator(Terminator::Return { values: vec![x(4)] });
        let function = builder.finish();
        let registers = BlockRegisters::new(&function.blocks[0]);

        assert_eq!(registers.dests(0), [x(0)]);
        assert_eq!(registers.sources(0), [x(1), x(2)]);
        assert!(registers.dests(1).is_empty() && registers.sources(1).is_empty());
        assert_eq!(registers.dests(2), [x(3)]);
        assert!(registers.sources(2).is_empty());
        assert_eq!(registers.terminator, [x(4)]);
        assert_eq!(registers.all().count(), 5);
    }
}
