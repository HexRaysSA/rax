//! Treat memd as a single typed access. Memory order belongs to the
//! 64-bit scalar. Register order always puts bits 31..0 in the even GPR.
use super::*;

impl HexagonLifter {
    pub(super) fn emit_doubleword_load(
        &self,
        ops: &mut Vec<SmirOp>,
        id: &mut u16,
        pc: GuestAddr,
        ctx: &mut LiftContext,
        address: Address,
        predicate: Option<VReg>,
    ) -> VReg {
        let dst = ctx.alloc_vreg();
        let kind = if let Some(cond) = predicate {
            OpKind::PredLoad {
                dst,
                cond,
                addr: address,
                width: MemWidth::B8,
                signed: SignExtend::Zero,
            }
        } else {
            OpKind::Load {
                dst,
                addr: address,
                width: MemWidth::B8,
                sign: SignExtend::Zero,
            }
        };
        ops.push(SmirOp::new(OpId(*id), pc, kind));
        *id += 1;
        dst
    }

    /// Issue the address update before writing either half of the result.
    /// This also handles a destination overlapping its post-increment base.
    pub(super) fn emit_loaded_pair(
        &self,
        ops: &mut Vec<SmirOp>,
        id: &mut u16,
        pc: GuestAddr,
        ctx: &mut LiftContext,
        dst: u8,
        value: VReg,
        predicate: Option<VReg>,
    ) {
        let high = ctx.alloc_vreg();
        let mut push = |kind| {
            ops.push(SmirOp::new(OpId(*id), pc, kind));
            *id += 1;
        };
        push(OpKind::Shr {
            dst: high,
            src: value,
            amount: SrcOperand::Imm(32),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
        let even = dst & !1;
        for (reg, src) in [(even, value), (even + 1, high)] {
            let dst = self.hex_reg(reg);
            push(if let Some(cond) = predicate {
                OpKind::Select {
                    dst,
                    cond,
                    src_true: src,
                    src_false: dst,
                    width: OpWidth::W32,
                }
            } else {
                OpKind::Mov {
                    dst,
                    src: SrcOperand::Reg(src),
                    width: OpWidth::W32,
                }
            });
        }
    }
}
