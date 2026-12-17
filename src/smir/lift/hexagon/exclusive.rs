//! V69 memory operations which share the locked and release encodings.
//! Only SC consumes the reservation or writes a predicate.
use super::*;

impl HexagonLifter {
    pub(super) fn lift_locked_load(
        &self,
        ops: &mut Vec<SmirOp>,
        id: &mut u16,
        pc: GuestAddr,
        ctx: &mut LiftContext,
        dst: u8,
        base: u8,
        width: HexMemWidth,
    ) {
        // Keep one reservation at the full access width, even for a pair.
        let pair = width == HexMemWidth::Double;
        let result = if pair {
            ctx.alloc_vreg()
        } else {
            self.hex_reg(dst)
        };
        ops.push(SmirOp::new(
            OpId(*id),
            pc,
            OpKind::LoadExclusive {
                dst: result,
                addr: Address::Direct(self.hex_reg(base)),
                width: self.hex_mem_width(width),
                order: MemoryOrder::Acquire,
            },
        ));
        *id += 1;
        if pair {
            self.emit_loaded_pair(ops, id, pc, ctx, dst, result, None);
        }
    }

    pub(super) fn lift_conditional_or_release(
        &self,
        ops: &mut Vec<SmirOp>,
        id: &mut u16,
        pc: GuestAddr,
        ctx: &mut LiftContext,
        src: u8,
        base: u8,
        width: HexMemWidth,
        success_pred: Option<u8>,
    ) {
        let addr = Address::Direct(self.hex_reg(base));
        let src = if width == HexMemWidth::Double {
            self.emit_combine_pair(ops, id, pc, ctx, src & !1)
        } else {
            self.hex_reg(src)
        };
        let width = self.hex_mem_width(width);
        let Some(pd) = success_pred else {
            // V69 pp.286,303. Both :at and :st serialize preceding
            // operations on this single-thread machine. Preserve release
            // semantics through translation to exclude device addresses.
            ops.push(SmirOp::new(
                OpId(*id),
                pc,
                OpKind::AtomicStore {
                    src,
                    addr,
                    width,
                    order: MemoryOrder::Release,
                },
            ));
            *id += 1;
            return;
        };
        let status = ctx.alloc_vreg();
        ops.push(SmirOp::new(
            OpId(*id),
            pc,
            OpKind::StoreExclusive {
                status,
                src,
                addr,
                width,
                order: MemoryOrder::Release,
            },
        ));
        *id += 1;
        let success = ctx.alloc_vreg();
        ops.push(SmirOp::new(
            OpId(*id),
            pc,
            OpKind::Xor {
                dst: success,
                src1: status,
                src2: SrcOperand::Imm(1),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        ));
        *id += 1;
        self.emit_pred_full(ops, id, pc, ctx, pd, success);
    }
}
