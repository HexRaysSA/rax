//! Guest addresses of memory accesses.

use crate::ir::types::{Address, DispSize, OpWidth};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;

use super::{ACC, ADDR, Aarch64X86_64Lowerer};

impl Aarch64X86_64Lowerer {
    /// The host register that holds the guest address of an access: the home of
    /// a plain base register, or `ADDR` after a computation that uses `ACC`.
    pub(super) fn guest_address(
        &mut self,
        addr: &Address,
        guest_pc: u64,
    ) -> Result<PhysReg, LowerError> {
        match addr {
            Address::Direct(base) => self.read_gpr(*base, ADDR),
            Address::BaseOffset { base, offset, .. } => {
                let base = self.read_gpr(*base, ADDR)?;
                if *offset == 0 {
                    return Ok(base);
                }
                self.emit_displaced(base, *offset);
                Ok(ADDR)
            }
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                ..
            } => {
                if !matches!(scale, 1 | 2 | 4 | 8) {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch64 memory scale {scale}"),
                    });
                }
                let base = match base {
                    Some(base) => Some(self.read_gpr(*base, ADDR)?),
                    None => None,
                };
                let index = self.read_gpr(*index, ACC)?;
                self.asm()
                    .emit_lea_sib_disp(ADDR, base, index, *scale, *disp, DispSize::Auto);
                Ok(ADDR)
            }
            Address::Absolute(addr) => {
                self.emit_mov_imm(ADDR, *addr as i64, OpWidth::W64);
                Ok(ADDR)
            }
            Address::PcRel { offset, base, .. } => {
                // The lifter names the instruction's own PC as the base of a
                // literal load. Without a base it is the PC of the operation.
                let addr = base.unwrap_or(guest_pc).wrapping_add(*offset as u64);
                self.emit_mov_imm(ADDR, addr as i64, OpWidth::W64);
                Ok(ADDR)
            }
            Address::X86Addr16(_)
            | Address::X86Addr32(_)
            | Address::GpRel { .. }
            | Address::SegmentRel { .. } => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 memory address {addr:?}"),
            }),
        }
    }

    /// Set `ADDR` to `base + offset`. Uses `ACC`.
    pub(super) fn emit_displaced(&mut self, base: PhysReg, offset: i64) {
        if let Ok(offset) = i32::try_from(offset) {
            self.asm().emit_lea_disp(ADDR, base, offset, DispSize::Auto);
        } else {
            self.emit_mov_imm(ACC, offset, OpWidth::W64);
            self.asm().emit_lea_sib(ADDR, Some(base), ACC, 1, 0);
        }
    }
}
