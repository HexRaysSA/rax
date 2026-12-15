//! MEMBH and MEMUBH (V69 PRM p.254). Load the byte sequence once, then
//! extend each byte independently into the corresponding halfword.
use super::*;

impl HexagonLifter {
    pub(super) fn lift_unpack(
        &self,
        ops: &mut Vec<SmirOp>,
        pc: GuestAddr,
        ctx: &mut LiftContext,
        mode: &AddrMode,
        dst: u8,
        count: u8,
        sign: MemSign,
    ) -> Result<(), LiftError> {
        let width = match count {
            2 => MemWidth::B2,
            4 => MemWidth::B4,
            _ => {
                return Err(LiftError::Unsupported {
                    addr: pc,
                    mnemonic: "invalid byte unpack width".into(),
                });
            }
        };
        let mut id = ops.len() as u16;
        let addr = self
            .emit_postinc_load_ea(ops, &mut id, pc, ctx, mode)
            .unwrap_or_else(|| self.hex_addr(mode, ctx));
        let update = self.emit_postinc_update_value(ops, &mut id, pc, ctx, mode);
        let packed = ctx.alloc_vreg();
        ops.push(SmirOp::new(
            OpId(id),
            pc,
            OpKind::HexagonLoadBytes {
                dst: packed,
                addr,
                width,
            },
        ));
        id += 1;
        self.emit_commit_postinc_update(ops, &mut id, pc, update);
        let mut push = |kind| {
            ops.push(SmirOp::new(OpId(id), pc, kind));
            id += 1;
        };
        if let AddrMode::AbsSet { areg, addr } = mode {
            push(OpKind::Mov {
                dst: self.hex_reg(*areg),
                src: SrcOperand::Imm(i64::from(*addr)),
                width: OpWidth::W32,
            });
        }
        let base = if count == 4 { dst & !1 } else { dst };
        for word in 0..count / 2 {
            let low = ctx.alloc_vreg();
            let high = ctx.alloc_vreg();
            for (lane, tmp) in [(0, low), (1, high)] {
                push(OpKind::Bfx {
                    dst: tmp,
                    src: packed,
                    lsb: 16 * word + 8 * lane,
                    width_bits: 8,
                    sign_extend: matches!(sign, MemSign::Signed),
                    op_width: OpWidth::W32,
                });
            }
            // Inserting bits 15:0 of the high lane also replaces all
            // sign bits above the low halfword.
            push(OpKind::Bfi {
                dst: self.hex_reg(base + word),
                dst_in: low,
                src: high,
                lsb: 16,
                width_bits: 16,
                op_width: OpWidth::W32,
            });
        }
        Ok(())
    }
}
