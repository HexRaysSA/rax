//! The registers that the operations of a function name, collected once for the
//! analyses before lowering.

use crate::ir::SmirFunction;
use crate::ir::ops::{ArmRuntimeOp, OpKind, SmirOp};
use crate::ir::types::VReg;

use super::pauth::RecordedPauth;

/// A register that an operation names, with whether the operation writes it.
pub(super) type Operand = (VReg, bool);

/// The registers that `op` names. An instruction that a callback executes uses
/// the register file, except for its target and for the operands of the results
/// that native code looks up.
pub(super) fn operands(op: &SmirOp) -> Vec<Operand> {
    let mut operands = Vec::new();
    append_operands(&mut operands, op);
    operands
}

fn append_operands(operands: &mut Vec<Operand>, op: &SmirOp) {
    if let OpKind::ArmRuntime(ArmRuntimeOp::Execute { raw, target }) = op.kind {
        if let Some(recorded) = RecordedPauth::of(raw, target) {
            operands.extend(recorded.operands());
        } else {
            operands.extend(target.map(|target| (target, true)));
        }
        return;
    }
    let reads = op.kind.source_vregs().into_iter().map(|read| (read, false));
    let writes = op.kind.dests().into_iter().map(|write| (write, true));
    operands.extend(reads.chain(writes));
}

/// [`operands`] of all operations of a function.
pub(super) struct OperandTable {
    operands: Vec<Operand>,
    /// End of each operation in `operands`, after a 0. The operations are in the
    /// order of the blocks of the function.
    ends: Vec<u32>,
    /// Number of operations before each block.
    blocks: Vec<u32>,
}

impl OperandTable {
    pub(super) fn of(function: &SmirFunction) -> Self {
        let operations: usize = function.blocks.iter().map(|block| block.ops.len()).sum();
        let mut table = Self {
            operands: Vec::with_capacity(3 * operations),
            ends: Vec::with_capacity(operations + 1),
            blocks: Vec::with_capacity(function.blocks.len()),
        };
        table.ends.push(0);
        for block in &function.blocks {
            table.blocks.push(table.ends.len() as u32 - 1);
            for op in &block.ops {
                append_operands(&mut table.operands, op);
                table.ends.push(table.operands.len() as u32);
            }
        }
        table
    }

    /// The registers that the operation at `position` of the block at index
    /// `block` of the function names.
    pub(super) fn get(&self, block: usize, position: usize) -> &[Operand] {
        let index = self.blocks[block] as usize + position;
        &self.operands[self.ends[index] as usize..self.ends[index + 1] as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::flags::FlagUpdate;
    use crate::ir::types::{
        ArchReg, ArmReg, BlockId, FunctionId, OpId, OpWidth, SrcOperand, VirtualId,
    };
    use crate::ir::{SmirBlock, Terminator};

    #[test]
    fn a_table_has_the_operands_of_every_operation() {
        let x = |number| VReg::Arch(ArchReg::Arm(ArmReg::X(number)));
        let temporary = VReg::Virtual(VirtualId(7));
        let add = |dst, src1, src2| OpKind::Add {
            dst,
            src1,
            src2,
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        };
        let blocks = [
            vec![
                add(x(0), x(1), SrcOperand::Reg(x(2))),
                OpKind::Nop,
                add(temporary, x(0), SrcOperand::Imm(1)),
            ],
            vec![],
            vec![
                OpKind::ArmRuntime(ArmRuntimeOp::Execute {
                    raw: 0xd63f_081f, // BLRAAZ X0
                    target: Some(temporary),
                }),
                OpKind::ArmRuntime(ArmRuntimeOp::Execute {
                    raw: 0xd61f_0000, // BR X0
                    target: Some(temporary),
                }),
            ],
        ];
        let expected: [&[&[Operand]]; 3] = [
            &[
                &[(x(1), false), (x(2), false), (x(0), true)],
                &[],
                &[(x(0), false), (temporary, true)],
            ],
            &[],
            &[
                &[(x(0), false), (temporary, true), (x(30), true)],
                &[(temporary, true)],
            ],
        ];

        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
        for (index, kinds) in blocks.into_iter().enumerate() {
            let mut block = SmirBlock::new(BlockId(index as u32), 0x1000);
            let ops = kinds.into_iter().enumerate();
            block.ops = ops
                .map(|(id, kind)| SmirOp::new(OpId(id as u16), 0x1000, kind))
                .collect();
            block.terminator = Terminator::Return { values: vec![] };
            function.add_block(block);
        }
        let table = OperandTable::of(&function);
        for (index, block) in expected.iter().enumerate() {
            for (position, &operands) in block.iter().enumerate() {
                assert_eq!(table.get(index, position), operands, "{index}, {position}");
                let op = &function.blocks[index].ops[position];
                assert_eq!(super::operands(op), operands, "{index}, {position}");
            }
        }
        assert_eq!(table.operands.len(), 9);
        assert_eq!(table.blocks, [0, 3, 3]);
    }
}
