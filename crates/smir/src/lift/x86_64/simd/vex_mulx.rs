//! VEX BMI2 `MULX` lifting.

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp, X86OpHint, X86SsePrefix};
use crate::ir::types::{MemWidth, OpId, OpWidth, SignExtend, SrcOperand, VecWidth};
use crate::lift::x86_64::{ModRm, VecEncodingKind, VecPrefix, X86_64Lifter, X86LiftMode};
use crate::lift::{LiftContext, LiftError, LiftResult};

impl X86_64Lifter {
    pub(crate) fn lift_vex_mulx_0f38(
        &self,
        prefix: VecPrefix,
        modrm: ModRm,
        bytes: &[u8],
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        if prefix.encoding != VecEncodingKind::Vex
            || prefix.width != VecWidth::V128
            || prefix.pp != X86SsePrefix::Repne
        {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: bytes.to_vec(),
            });
        }

        // VEX.W is ignored outside 64-bit mode.
        let is_w64 = prefix.w && prefix.mode == X86LiftMode::Mode64;
        let (width, mem_width) = if is_w64 {
            (OpWidth::W64, MemWidth::B8)
        } else {
            (OpWidth::W32, MemWidth::B4)
        };
        let next_pc = pc + prefix.bytes as u64 + 1 + modrm.bytes_consumed as u64;
        let mut ops = Vec::new();
        let src2 = if modrm.is_memory {
            let x86_addr = modrm.addr.as_ref().unwrap();
            let (addr, pre_ops) = self.x86_addr_to_smir(x86_addr, next_pc, ctx);
            ops.extend(pre_ops);

            let tmp = ctx.alloc_vreg();
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::Load {
                    dst: tmp,
                    addr,
                    width: mem_width,
                    sign: SignExtend::Zero,
                },
            ));
            tmp
        } else {
            self.gpr(modrm.rm)
        };

        ops.push(SmirOp::with_hint(
            OpId(ops.len() as u16),
            pc,
            OpKind::MulU {
                dst_lo: self.gpr(prefix.vvvv),
                dst_hi: Some(self.gpr(modrm.reg)),
                src1: self.gpr(2),
                src2: SrcOperand::Reg(src2),
                width,
                flags: FlagUpdate::None,
            },
            X86OpHint::Mulx,
        ));

        Ok(LiftResult::fallthrough(
            ops,
            prefix.bytes + 1 + modrm.bytes_consumed,
        ))
    }
}
