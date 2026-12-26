//! Access to guest registers and temporaries, wherever they are.
//!
//! A value has a host register for the whole function or block (`homes`), or a
//! slot in the guest state or the frame. The `read` functions return the host
//! register itself, so a lowering must not change it. The `load` functions copy
//! into a scratch register. Neither changes RFLAGS, except for shifted and
//! extended operands and for NZCV, which only an operation reads that leaves no
//! NZCV in RFLAGS.

use super::asm::{ANDPS, INSERTPS, MOVQ, Mem, XORPS};
use super::*;
use crate::ir::types::DispSize;

const NZCV: VReg = VReg::Arch(ArchReg::Arm(ArmReg::Nzcv));

impl Aarch64X86_64Lowerer {
    pub(super) fn arm_offset(reg: ArmReg) -> Result<i32, LowerError> {
        match reg {
            ArmReg::X(n) if n < 31 => Ok(A64_X0_OFFSET + i32::from(n) * 8),
            ArmReg::X(_) => Err(LowerError::InvalidRegister(
                "x31 must be encoded as XZR".into(),
            )),
            ArmReg::Sp => Ok(A64_SP_OFFSET),
            ArmReg::Pc => Ok(A64_PC_OFFSET),
            ArmReg::Nzcv => Ok(A64_NZCV_OFFSET),
            ArmReg::Fpcr => Ok(A64_FPCR_OFFSET),
            ArmReg::Fpsr => Ok(A64_FPSR_OFFSET),
            ArmReg::V(n) if n < 32 => Ok(A64_V_OFFSET + i32::from(n) * 16),
            ArmReg::Pstate | ArmReg::SpEl(_) => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 full system register {reg:?}"),
            }),
            ArmReg::V(_) | ArmReg::SysReg(_) => {
                Err(LowerError::InvalidRegister(format!("{reg:?}")))
            }
        }
    }

    /// Frame slot of a temporary that has no register, or whose register is
    /// spilled. The slot has room for a vector.
    pub(super) fn virtual_slot(&mut self, id: VirtualId) -> Result<i32, LowerError> {
        if let Some(&slot) = self.virtual_slots.get(&id) {
            return Ok(slot);
        }
        if self.omit_frame {
            return Err(LowerError::RegisterAllocationFailed {
                reason: format!("no frame for virtual {id:?}"),
            });
        }
        let slot = self.frame_slot(16);
        self.virtual_slots.insert(id, slot);
        Ok(slot)
    }

    /// Whether a result has no reader.
    pub(super) fn is_unread(&self, vreg: VReg) -> bool {
        match vreg {
            VReg::Imm(_) => true,
            VReg::Virtual(id) => self.block_plan().is_some_and(|plan| {
                plan.temporaries
                    .get(&id)
                    .is_some_and(|range| range.last_use == range.defined)
            }),
            VReg::Arch(_) => false,
        }
    }

    /// The memory slot of a guest register or temporary without a home.
    fn slot_mem(&mut self, vreg: VReg) -> Result<Mem, LowerError> {
        match self.renamed(vreg) {
            VReg::Virtual(id) => Ok(Mem::at(PhysReg::Rbp, self.virtual_slot(id)?)),
            VReg::Arch(ArchReg::Arm(reg)) => Ok(Mem::at(STATE, Self::arm_offset(reg)?)),
            other => Err(LowerError::InvalidRegister(format!(
                "no AArch64 register or temporary: {other:?}"
            ))),
        }
    }

    /// The slot of a vector operand without a home.
    pub(super) fn vector_slot_mem(&mut self, vreg: VReg) -> Result<Mem, LowerError> {
        match vreg {
            VReg::Arch(ArchReg::Arm(ArmReg::V(n))) if n < 32 => self.slot_mem(vreg),
            VReg::Virtual(_) => self.slot_mem(vreg),
            other => Err(LowerError::InvalidRegister(format!(
                "invalid AArch64 vector register: {other:?}"
            ))),
        }
    }

    pub(super) fn emit_mov_imm(&mut self, dst: PhysReg, imm: i64, width: OpWidth) {
        let mut e = self.asm();
        // A 32-bit move clears the upper half.
        if width == OpWidth::W64 && u32::try_from(imm).is_err() {
            e.emit_mov_ri(dst, imm, OpWidth::W64);
        } else {
            e.emit_mov_ri(dst, imm & 0xffff_ffff, OpWidth::W32);
        }
    }

    pub(super) fn emit_normalize_gpr_width(
        &mut self,
        reg: PhysReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let mut e = self.asm();
        match width {
            OpWidth::W8 | OpWidth::W16 => e.emit_movzx(reg, reg, width, OpWidth::W64),
            OpWidth::W32 => e.emit_mov_rr(reg, reg, OpWidth::W32),
            OpWidth::W64 => {}
            OpWidth::W128 => {
                return Err(LowerError::UnsupportedOp {
                    op: "AArch64 scalar store width W128".into(),
                });
            }
        }
        Ok(())
    }

    /// The register that holds the low 64 bits of `vreg`: its home, or `scratch`
    /// after a load.
    pub(super) fn read_gpr(&mut self, vreg: VReg, scratch: PhysReg) -> Result<PhysReg, LowerError> {
        if let Some(home) = self.home(vreg)
            && !home.is_xmm()
        {
            return Ok(home);
        }
        self.load_vreg_to(vreg, scratch, OpWidth::W64)?;
        Ok(scratch)
    }

    /// The register in which to compute `dst`: its home, or `scratch`. Follow the
    /// computation with [`Self::write_gpr`].
    pub(super) fn dst_gpr(&self, dst: VReg, scratch: PhysReg) -> PhysReg {
        self.home(dst)
            .filter(|home| !home.is_xmm())
            .unwrap_or(scratch)
    }

    /// Publish a result computed in `src`, which is zero-extended to 64 bits. A
    /// V register or temporary is zero-extended to 128 bits.
    pub(super) fn write_gpr(&mut self, dst: VReg, src: PhysReg) -> Result<(), LowerError> {
        if self.is_unread(dst) {
            return Ok(());
        }
        if let Some(home) = self.home(dst) {
            if home.is_xmm() {
                self.gpr_to_vector(home, src);
            } else if home != src {
                self.asm().emit_mov_rr(home, src, OpWidth::W64);
            }
            return Ok(());
        }
        if dst == NZCV {
            self.emit_copy(ACC, src, OpWidth::W32);
            self.emit_store_nzcv(ACC);
            return Ok(());
        }
        let slot = self.slot_mem(dst)?;
        let vector = !matches!(dst, VReg::Arch(ArchReg::Arm(reg)) if !matches!(reg, ArmReg::V(_)));
        let mut e = self.asm();
        e.emit_mov_mr(slot.base, slot.disp, src, OpWidth::W64);
        if vector {
            e.emit_mov_mi_disp(slot.base, slot.disp + 8, DispSize::Auto, 0, OpWidth::W64);
        }
        Ok(())
    }

    /// Copy the low 64 bits of `vreg` to `dst`. Only the low `width` bits of an
    /// immediate are defined.
    pub(super) fn load_vreg_to(
        &mut self,
        vreg: VReg,
        dst: PhysReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if let VReg::Imm(value) = vreg {
            self.emit_mov_imm(dst, value, width);
            return Ok(());
        }
        if let Some(home) = self.home(vreg) {
            if home.is_xmm() {
                self.vector_to_gpr(dst, home);
            } else if home != dst {
                self.asm().emit_mov_rr(dst, home, OpWidth::W64);
            }
            return Ok(());
        }
        if vreg == NZCV {
            self.emit_load_nzcv(dst);
            return Ok(());
        }
        let slot = self.slot_mem(vreg)?;
        self.asm()
            .emit_mov_rm(dst, slot.base, slot.disp, OpWidth::W64);
        Ok(())
    }

    pub(super) fn load_src_to(
        &mut self,
        src: &SrcOperand,
        dst: PhysReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        match src {
            SrcOperand::Reg(v) => self.load_vreg_to(*v, dst, width),
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => {
                self.emit_mov_imm(dst, *value, width);
                Ok(())
            }
            SrcOperand::Shifted { reg, shift, amount } => {
                self.load_vreg_to(*reg, dst, width)?;
                self.emit_shift_imm(dst, *shift, *amount, width)
            }
            SrcOperand::Extended { reg, extend, shift } => {
                let source = self.read_gpr(*reg, dst)?;
                self.emit_extend(dst, source, *extend, width);
                if *shift != 0 {
                    self.asm().emit_shl_ri(dst, *shift, width);
                }
                Ok(())
            }
        }
    }

    /// The register that holds a source operand: the home of a plain register,
    /// or `scratch`.
    pub(super) fn read_src(
        &mut self,
        src: &SrcOperand,
        scratch: PhysReg,
        width: OpWidth,
    ) -> Result<PhysReg, LowerError> {
        if let SrcOperand::Reg(vreg) = src {
            return self.read_gpr(*vreg, scratch);
        }
        self.load_src_to(src, scratch, width)?;
        Ok(scratch)
    }

    /// Zero-extend the low `width` bits of `src` and publish them.
    pub(super) fn store_reg_to(
        &mut self,
        dst: VReg,
        src: PhysReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if self.is_unread(dst) {
            return Ok(());
        }
        // `src` can be the home of a guest register, which has to keep its upper
        // bits.
        let scratch = if SCRATCH.contains(&src) { src } else { ACC };
        let work = self.dst_gpr(dst, scratch);
        match width {
            OpWidth::W8 | OpWidth::W16 => {
                self.asm().emit_movzx(work, src, width, OpWidth::W32);
                self.write_gpr(dst, work)
            }
            OpWidth::W32 => {
                self.asm().emit_mov_rr(work, src, OpWidth::W32);
                self.write_gpr(dst, work)
            }
            OpWidth::W64 => self.write_gpr(dst, src),
            OpWidth::W128 => Err(LowerError::UnsupportedOp {
                op: "AArch64 scalar store width W128".into(),
            }),
        }
    }

    /// Whether `vreg` is a guest register of 64 bits.
    fn is_general_register(vreg: VReg) -> bool {
        matches!(vreg, VReg::Arch(ArchReg::Arm(ArmReg::X(_) | ArmReg::Sp)))
    }

    /// The register that holds the 128 bits of `vreg`: its home, or `scratch`
    /// after a load. An immediate and a general register are zero-extended from
    /// 64 bits.
    pub(super) fn read_vector(
        &mut self,
        vreg: VReg,
        scratch: PhysReg,
    ) -> Result<PhysReg, LowerError> {
        if let VReg::Imm(value) = vreg {
            self.load_constant(scratch, u128::from(value as u64));
            return Ok(scratch);
        }
        match self.home(vreg) {
            Some(home) if home.is_xmm() => return Ok(home),
            Some(home) => self.gpr_to_vector(scratch, home),
            None if Self::is_general_register(vreg) => {
                let slot = self.slot_mem(vreg)?;
                self.load_vector64(scratch, slot);
            }
            None => {
                let slot = self.vector_slot_mem(vreg)?;
                self.load_vector128(scratch, slot);
            }
        }
        Ok(scratch)
    }

    /// Copy the 128 bits of `vreg` to `dst`.
    pub(super) fn load_vector(&mut self, vreg: VReg, dst: PhysReg) -> Result<(), LowerError> {
        let src = self.read_vector(vreg, dst)?;
        self.copy_vector(dst, src);
        Ok(())
    }

    /// The register in which to compute the vector `dst`: its home, or `scratch`.
    /// Follow the computation with [`Self::write_vector`].
    pub(super) fn dst_vector(&self, dst: VReg, scratch: PhysReg) -> PhysReg {
        self.home(dst)
            .filter(|home| home.is_xmm())
            .unwrap_or(scratch)
    }

    /// Publish the 128 bits of `src`.
    pub(super) fn write_vector(&mut self, dst: VReg, src: PhysReg) -> Result<(), LowerError> {
        if self.is_unread(dst) {
            return Ok(());
        }
        match self.home(dst) {
            Some(home) if home.is_xmm() => self.copy_vector(home, src),
            Some(home) => self.vector_to_gpr(home, src),
            None if Self::is_general_register(dst) => {
                let slot = self.slot_mem(dst)?;
                self.store_vector64(slot, src);
            }
            None => {
                let slot = self.vector_slot_mem(dst)?;
                self.store_vector128(slot, src);
            }
        }
        Ok(())
    }

    /// Publish the low 64 bits of `src`, zero-extended to 128 bits.
    pub(super) fn write_vector_low(&mut self, dst: VReg, src: PhysReg) -> Result<(), LowerError> {
        if self.is_unread(dst) {
            return Ok(());
        }
        match self.home(dst) {
            Some(home) if home.is_xmm() => self.sse(MOVQ, home, src),
            Some(home) => self.vector_to_gpr(home, src),
            None if Self::is_general_register(dst) => {
                let slot = self.slot_mem(dst)?;
                self.store_vector64(slot, src);
            }
            None => {
                let slot = self.vector_slot_mem(dst)?;
                self.store_vector64(slot, src);
                self.asm().emit_mov_mi_disp(
                    slot.base,
                    slot.disp + 8,
                    DispSize::Auto,
                    0,
                    OpWidth::W64,
                );
            }
        }
        Ok(())
    }

    /// Publish `src` as a vector of 8 or 16 bytes. The upper half of an 8-byte
    /// result is zero.
    pub(super) fn write_vector_bytes(
        &mut self,
        dst: VReg,
        src: PhysReg,
        bytes: usize,
    ) -> Result<(), LowerError> {
        if bytes == 16 {
            self.write_vector(dst, src)
        } else {
            self.write_vector_low(dst, src)
        }
    }

    /// Publish the low `width` bits of `src`, zero-extended to 128 bits.
    /// `scratch` differs from `src`.
    pub(super) fn write_vector_scalar(
        &mut self,
        dst: VReg,
        src: PhysReg,
        width: OpWidth,
        scratch: PhysReg,
    ) -> Result<(), LowerError> {
        if self.is_unread(dst) {
            return Ok(());
        }
        if width == OpWidth::W64 {
            return self.write_vector_low(dst, src);
        }
        let work = match self.home(dst) {
            Some(home) if home.is_xmm() && home != src => home,
            _ => scratch,
        };
        if width == OpWidth::W32 && self.host.sse42 {
            // Copies element 0 and clears elements 1 to 3.
            self.sse_imm(INSERTPS, work, src, 0b1110);
        } else if width == OpWidth::W32 {
            self.sse(XORPS, work, work);
            self.asm().emit_sse_mov_rr(Some(0xF3), 0x10, work, src); // MOVSS
        } else {
            self.load_constant(work, u128::from(width.mask()));
            self.sse(ANDPS, work, src);
        }
        self.write_vector(dst, work)
    }
}
