//! Intel APX paired-stack instruction lifting.

use super::*;

impl X86_64Lifter {
    pub(crate) fn lift_apx_push2(
        &self,
        prefix: ApxEvexPrefix,
        modrm: u8,
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        const GROUP: u8 = 6;
        let reg1 = (modrm & 0x07) | prefix.rm_ext();
        let reg2 = prefix.vvvv_reg();
        if !is_register_pair(&prefix, modrm, GROUP) || reg1 == 4 || reg2 == 4 {
            return Ok(Self::apx_modrm_invalid_opcode(prefix));
        }
        let tmp1 = ctx.alloc_vreg();
        let tmp2 = ctx.alloc_vreg();
        let rsp = self.rsp();
        let kinds = [
            require_aligned_stack(rsp),
            OpKind::Mov {
                dst: tmp1,
                src: SrcOperand::Reg(self.gpr(reg1)),
                width: OpWidth::W64,
            },
            OpKind::Mov {
                dst: tmp2,
                src: SrcOperand::Reg(self.gpr(reg2)),
                width: OpWidth::W64,
            },
            OpKind::Sub {
                dst: rsp,
                src1: rsp,
                src2: SrcOperand::Imm(16),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            OpKind::Store {
                src: tmp1,
                addr: Address::Direct(rsp),
                width: MemWidth::B8,
            },
            OpKind::Store {
                src: tmp2,
                addr: Address::base_off(rsp, 8),
                width: MemWidth::B8,
            },
        ];
        Ok(LiftResult::fallthrough(
            number_ops(pc, kinds),
            prefix.bytes + 2,
        ))
    }

    pub(crate) fn lift_apx_pop2(
        &self,
        prefix: ApxEvexPrefix,
        modrm: u8,
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        const GROUP: u8 = 0;
        let reg1 = (modrm & 0x07) | prefix.rm_ext();
        let reg2 = prefix.vvvv_reg();
        if !is_register_pair(&prefix, modrm, GROUP) || reg1 == 4 || reg2 == 4 || reg1 == reg2 {
            return Ok(Self::apx_modrm_invalid_opcode(prefix));
        }
        let tmp1 = ctx.alloc_vreg();
        let tmp2 = ctx.alloc_vreg();
        let rsp = self.rsp();
        let kinds = [
            require_aligned_stack(rsp),
            OpKind::Load {
                dst: tmp1,
                addr: Address::Direct(rsp),
                width: MemWidth::B8,
                sign: SignExtend::Zero,
            },
            OpKind::Load {
                dst: tmp2,
                addr: Address::base_off(rsp, 8),
                width: MemWidth::B8,
                sign: SignExtend::Zero,
            },
            OpKind::Add {
                dst: rsp,
                src1: rsp,
                src2: SrcOperand::Imm(16),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            OpKind::Mov {
                dst: self.gpr(reg2),
                src: SrcOperand::Reg(tmp1),
                width: OpWidth::W64,
            },
            OpKind::Mov {
                dst: self.gpr(reg1),
                src: SrcOperand::Reg(tmp2),
                width: OpWidth::W64,
            },
        ];
        Ok(LiftResult::fallthrough(
            number_ops(pc, kinds),
            prefix.bytes + 2,
        ))
    }
}

/// Whether the prefix and ModR/M belong to the register form of PUSH2 or POP2,
/// whose number in the opcode group is `group`.
fn is_register_pair(prefix: &ApxEvexPrefix, modrm: u8, group: u8) -> bool {
    let has_valid_prefix = prefix.nd
        && !prefix.nf
        && !prefix.z
        && prefix.ll == 0
        && prefix.aaa == 0
        && prefix.pp == 0
        && prefix.x4;
    has_valid_prefix && modrm >> 6 == 3 && (modrm >> 3) & 0x07 == group
}

/// Raise #GP(0) unless RSP is a multiple of 16 (Intel APX specification 7.0,
/// Section 9.1). The values of both registers are then in one page.
fn require_aligned_stack(rsp: VReg) -> OpKind {
    OpKind::X86CheckAlignment {
        addr: Address::Direct(rsp),
        alignment: 16,
    }
}

fn number_ops<const N: usize>(pc: u64, kinds: [OpKind; N]) -> Vec<SmirOp> {
    let numbered = kinds.into_iter().zip(0..);
    numbered
        .map(|(kind, id)| SmirOp::new(OpId(id), pc, kind))
        .collect()
}
