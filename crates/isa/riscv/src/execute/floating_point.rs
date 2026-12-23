//! Scalar floating-point instructions and NaN-boxed register access.

use rax_model_riscv::{Insn, Op, RiscVExit, RoundingMode, Trap};

use crate::cpu::RiscVCpu;

/// Flip the sign bit of a single-precision bit pattern.
#[inline]
fn neg32(bits: u64) -> u64 {
    bits ^ 0x8000_0000
}
/// Flip the sign bit of a double-precision bit pattern.
#[inline]
fn neg64(bits: u64) -> u64 {
    bits ^ 0x8000_0000_0000_0000
}
/// Flip the sign bit of a half-precision bit pattern.
#[inline]
fn neg16(bits: u64) -> u64 {
    bits ^ 0x8000
}

impl RiscVCpu {
    /// Dynamic rounding mode field (`fcsr.frm`).
    #[inline]
    pub(super) fn frm(&self) -> u8 {
        ((self.fcsr >> 5) & 0x7) as u8
    }

    /// Resolve an instruction `rm` field to a concrete rounding mode, honoring
    /// the dynamic (`Dyn`) selection. Returns `None` for reserved encodings.
    fn eff_rm(&self, rm_field: u8) -> Option<RoundingMode> {
        let m = RoundingMode::from_bits(rm_field)?;
        let m = if m == RoundingMode::Dyn {
            RoundingMode::from_bits(self.frm())?
        } else {
            m
        };
        if m == RoundingMode::Dyn {
            None // dynamic field itself selecting dynamic is illegal
        } else {
            Some(m)
        }
    }

    /// OR new exception flags into `fcsr.fflags`.
    #[inline]
    pub(super) fn accrue(&mut self, flags: u32) {
        self.fcsr |= flags & 0x1f;
    }

    /// Read a single-precision operand, applying NaN-unboxing.
    #[inline]
    fn rf32(&self, i: u8) -> f32 {
        let bits = self.f(i);
        if (bits >> 32) == 0xffff_ffff {
            f32::from_bits(bits as u32)
        } else {
            f32::from_bits(rax_model_riscv::float::CANONICAL_NAN_F32)
        }
    }
    #[inline]
    fn rf64(&self, i: u8) -> f64 {
        f64::from_bits(self.f(i))
    }
    /// Unboxed single-precision operand as raw 32-bit pattern (in a u64).
    #[inline]
    pub(super) fn s32(&self, i: u8) -> u64 {
        self.rf32(i).to_bits() as u64
    }
    /// Read a half-precision operand, applying NaN-unboxing (upper 48 bits == 1).
    #[inline]
    fn rf16(&self, i: u8) -> u16 {
        let bits = self.f(i);
        if (bits >> 16) == 0xffff_ffff_ffff {
            bits as u16
        } else {
            0x7e00 // canonical half qNaN
        }
    }
    /// Write a half-precision result, NaN-boxing into the 64-bit register.
    #[inline]
    pub(super) fn wf16(&mut self, rd: u8, bits: u16) {
        self.set_f(rd, 0xffff_ffff_ffff_0000 | bits as u64);
    }
    /// Unboxed half-precision operand as a raw 16-bit pattern (in a u64).
    #[inline]
    pub(super) fn h(&self, i: u8) -> u64 {
        self.rf16(i) as u64
    }
    /// Write a single-precision result, NaN-boxing into the 64-bit register.
    #[inline]
    pub(super) fn wf32(&mut self, rd: u8, bits: u32) {
        self.set_f(rd, 0xffff_ffff_0000_0000 | bits as u64);
    }
    #[inline]
    pub(super) fn wf64(&mut self, rd: u8, bits: u64) {
        self.set_f(rd, bits);
    }

    pub(super) fn exec_fp(&mut self, insn: &Insn, _pc: u64) -> Result<RiscVExit, Trap> {
        use rax_model_riscv::float as ff;
        let rd = insn.rd;
        let rs1 = insn.rs1;
        let rs2 = insn.rs2;
        let rs3 = insn.rs3;
        let mut flags = 0u32;

        // Q currently has decode/disassembly parity only; the FP register file
        // is still 64-bit, so executing binary128 instructions is illegal.
        if matches!(
            insn.op,
            Op::Flq
                | Op::Fsq
                | Op::FmaddQ
                | Op::FmsubQ
                | Op::FnmsubQ
                | Op::FnmaddQ
                | Op::FaddQ
                | Op::FsubQ
                | Op::FmulQ
                | Op::FdivQ
                | Op::FsqrtQ
                | Op::FsgnjQ
                | Op::FsgnjnQ
                | Op::FsgnjxQ
                | Op::FminQ
                | Op::FmaxQ
                | Op::FcvtSQ
                | Op::FcvtQS
                | Op::FcvtDQ
                | Op::FcvtQD
                | Op::FcvtHQ
                | Op::FcvtQH
                | Op::FeqQ
                | Op::FltQ
                | Op::FleQ
                | Op::FclassQ
                | Op::FcvtWQ
                | Op::FcvtWuQ
                | Op::FcvtLQ
                | Op::FcvtLuQ
                | Op::FcvtQW
                | Op::FcvtQWu
                | Op::FcvtQL
                | Op::FcvtQLu
        ) {
            return Err(Trap::illegal(insn.raw));
        }

        // Operations whose funct3 encodes a rounding mode.
        let needs_rm = !matches!(
            insn.op,
            Op::Flw
                | Op::Fsw
                | Op::Fld
                | Op::Fsd
                | Op::FsgnjS | Op::FsgnjnS | Op::FsgnjxS
                | Op::FsgnjD | Op::FsgnjnD | Op::FsgnjxD
                | Op::FminS | Op::FmaxS | Op::FminD | Op::FmaxD
                | Op::FeqS | Op::FltS | Op::FleS | Op::FeqD | Op::FltD | Op::FleD
                | Op::FclassS | Op::FclassD
                | Op::FmvXW | Op::FmvWX | Op::FmvXD | Op::FmvDX | Op::FmvhXD | Op::FmvpDX
                // Zfa sub-op encodings (funct3 selects the op, not a rounding mode)
                | Op::FliS | Op::FliD
                | Op::FminmS | Op::FmaxmS | Op::FminmD | Op::FmaxmD
                | Op::FleqS | Op::FltqS | Op::FleqD | Op::FltqD
                | Op::FcvtmodWD
                // Zfh sub-op / non-rounding encodings
                | Op::Flh | Op::Fsh
                | Op::FsgnjH | Op::FsgnjnH | Op::FsgnjxH | Op::FminH | Op::FmaxH
                | Op::FeqH | Op::FltH | Op::FleH | Op::FclassH | Op::FmvXH | Op::FmvHX
                | Op::FliH | Op::FminmH | Op::FmaxmH | Op::FleqH | Op::FltqH
        );
        let rm = if needs_rm {
            match self.eff_rm(insn.rm()) {
                Some(m) => m,
                None => return Err(Trap::illegal(insn.raw)),
            }
        } else {
            RoundingMode::Rne
        };

        match insn.op {
            // ---- loads / stores ----
            Op::Flw => {
                let addr = self.x(rs1).wrapping_add(insn.imm as u64) & self.xmask();
                let v = self.load_value(addr, 4)? as u32;
                self.wf32(rd, v);
            }
            Op::Fld => {
                let addr = self.x(rs1).wrapping_add(insn.imm as u64) & self.xmask();
                let v = self.load_value(addr, 8)?;
                self.wf64(rd, v);
            }
            Op::Fsw => {
                let addr = self.x(rs1).wrapping_add(insn.imm as u64) & self.xmask();
                self.store_bytes(addr, &(self.f(rs2) as u32).to_le_bytes())?;
            }
            Op::Fsd => {
                let addr = self.x(rs1).wrapping_add(insn.imm as u64) & self.xmask();
                self.store_bytes(addr, &self.f(rs2).to_le_bytes())?;
            }

            // ---- single-precision arithmetic ----
            Op::FaddS => {
                let r = ff::add(self.rf32(rs1), self.rf32(rs2), rm, &mut flags);
                self.wf32(rd, r.to_bits());
            }
            Op::FsubS => {
                let r = ff::sub(self.rf32(rs1), self.rf32(rs2), rm, &mut flags);
                self.wf32(rd, r.to_bits());
            }
            Op::FmulS => {
                let r = ff::sf_mul(ff::F32, self.s32(rs1), self.s32(rs2), rm, &mut flags);
                self.wf32(rd, r as u32);
            }
            Op::FdivS => {
                let r = ff::sf_div(ff::F32, self.s32(rs1), self.s32(rs2), rm, &mut flags);
                self.wf32(rd, r as u32);
            }
            Op::FsqrtS => {
                let r = ff::sf_sqrt(ff::F32, self.s32(rs1), rm, &mut flags);
                self.wf32(rd, r as u32);
            }
            Op::FmaddS => {
                let r = ff::sf_fma(
                    ff::F32,
                    self.s32(rs1),
                    self.s32(rs2),
                    self.s32(rs3),
                    rm,
                    &mut flags,
                );
                self.wf32(rd, r as u32);
            }
            Op::FmsubS => {
                let r = ff::sf_fma(
                    ff::F32,
                    self.s32(rs1),
                    self.s32(rs2),
                    neg32(self.s32(rs3)),
                    rm,
                    &mut flags,
                );
                self.wf32(rd, r as u32);
            }
            Op::FnmsubS => {
                let r = ff::sf_fma(
                    ff::F32,
                    neg32(self.s32(rs1)),
                    self.s32(rs2),
                    self.s32(rs3),
                    rm,
                    &mut flags,
                );
                self.wf32(rd, r as u32);
            }
            Op::FnmaddS => {
                let r = ff::sf_fma(
                    ff::F32,
                    neg32(self.s32(rs1)),
                    self.s32(rs2),
                    neg32(self.s32(rs3)),
                    rm,
                    &mut flags,
                );
                self.wf32(rd, r as u32);
            }

            // ---- double-precision arithmetic ----
            Op::FaddD => {
                let r = ff::add(self.rf64(rs1), self.rf64(rs2), rm, &mut flags);
                self.wf64(rd, r.to_bits());
            }
            Op::FsubD => {
                let r = ff::sub(self.rf64(rs1), self.rf64(rs2), rm, &mut flags);
                self.wf64(rd, r.to_bits());
            }
            Op::FmulD => {
                let r = ff::sf_mul(ff::F64, self.f(rs1), self.f(rs2), rm, &mut flags);
                self.wf64(rd, r);
            }
            Op::FdivD => {
                let r = ff::sf_div(ff::F64, self.f(rs1), self.f(rs2), rm, &mut flags);
                self.wf64(rd, r);
            }
            Op::FsqrtD => {
                let r = ff::sf_sqrt(ff::F64, self.f(rs1), rm, &mut flags);
                self.wf64(rd, r);
            }
            Op::FmaddD => {
                let r = ff::sf_fma(
                    ff::F64,
                    self.f(rs1),
                    self.f(rs2),
                    self.f(rs3),
                    rm,
                    &mut flags,
                );
                self.wf64(rd, r);
            }
            Op::FmsubD => {
                let r = ff::sf_fma(
                    ff::F64,
                    self.f(rs1),
                    self.f(rs2),
                    neg64(self.f(rs3)),
                    rm,
                    &mut flags,
                );
                self.wf64(rd, r);
            }
            Op::FnmsubD => {
                let r = ff::sf_fma(
                    ff::F64,
                    neg64(self.f(rs1)),
                    self.f(rs2),
                    self.f(rs3),
                    rm,
                    &mut flags,
                );
                self.wf64(rd, r);
            }
            Op::FnmaddD => {
                let r = ff::sf_fma(
                    ff::F64,
                    neg64(self.f(rs1)),
                    self.f(rs2),
                    neg64(self.f(rs3)),
                    rm,
                    &mut flags,
                );
                self.wf64(rd, r);
            }

            // ---- sign injection ----
            Op::FsgnjS | Op::FsgnjnS | Op::FsgnjxS => {
                let a = self.rf32(rs1).to_bits();
                let b = self.rf32(rs2).to_bits();
                let sign = match insn.op {
                    Op::FsgnjS => b & 0x8000_0000,
                    Op::FsgnjnS => !b & 0x8000_0000,
                    _ => (a ^ b) & 0x8000_0000,
                };
                self.wf32(rd, (a & 0x7fff_ffff) | sign);
            }
            Op::FsgnjD | Op::FsgnjnD | Op::FsgnjxD => {
                let a = self.f(rs1);
                let b = self.f(rs2);
                let sign = match insn.op {
                    Op::FsgnjD => b & 0x8000_0000_0000_0000,
                    Op::FsgnjnD => !b & 0x8000_0000_0000_0000,
                    _ => (a ^ b) & 0x8000_0000_0000_0000,
                };
                self.wf64(rd, (a & 0x7fff_ffff_ffff_ffff) | sign);
            }

            // ---- min / max ----
            Op::FminS => {
                let r = ff::fmin(self.rf32(rs1), self.rf32(rs2), &mut flags);
                self.wf32(rd, r.to_bits());
            }
            Op::FmaxS => {
                let r = ff::fmax(self.rf32(rs1), self.rf32(rs2), &mut flags);
                self.wf32(rd, r.to_bits());
            }
            Op::FminD => {
                let r = ff::fmin(self.rf64(rs1), self.rf64(rs2), &mut flags);
                self.wf64(rd, r.to_bits());
            }
            Op::FmaxD => {
                let r = ff::fmax(self.rf64(rs1), self.rf64(rs2), &mut flags);
                self.wf64(rd, r.to_bits());
            }

            // ---- comparisons ----
            Op::FeqS => {
                let v = ff::feq(self.rf32(rs1), self.rf32(rs2), &mut flags);
                self.set_x(rd, v as u64);
            }
            Op::FltS => {
                let v = ff::flt(self.rf32(rs1), self.rf32(rs2), &mut flags);
                self.set_x(rd, v as u64);
            }
            Op::FleS => {
                let v = ff::fle(self.rf32(rs1), self.rf32(rs2), &mut flags);
                self.set_x(rd, v as u64);
            }
            Op::FeqD => {
                let v = ff::feq(self.rf64(rs1), self.rf64(rs2), &mut flags);
                self.set_x(rd, v as u64);
            }
            Op::FltD => {
                let v = ff::flt(self.rf64(rs1), self.rf64(rs2), &mut flags);
                self.set_x(rd, v as u64);
            }
            Op::FleD => {
                let v = ff::fle(self.rf64(rs1), self.rf64(rs2), &mut flags);
                self.set_x(rd, v as u64);
            }

            // ---- classify ----
            Op::FclassS => self.set_x(rd, ff::fclass(self.rf32(rs1))),
            Op::FclassD => self.set_x(rd, ff::fclass(self.rf64(rs1))),

            // ---- moves between FP and integer registers ----
            Op::FmvXW
            | Op::FmvWX
            | Op::FmvXD
            | Op::FmvDX
            | Op::FmvhXD
            | Op::FmvpDX
            | Op::FmvXH
            | Op::FmvHX => self.exec_fp_move(insn),

            // ---- float -> integer conversions ----
            Op::FcvtWS => self.set_x(rd, ff::ftoi(self.rf32(rs1), true, 32, rm, &mut flags)),
            Op::FcvtWuS => self.set_x(rd, ff::ftoi(self.rf32(rs1), false, 32, rm, &mut flags)),
            Op::FcvtLS => self.set_x(rd, ff::ftoi(self.rf32(rs1), true, 64, rm, &mut flags)),
            Op::FcvtLuS => self.set_x(rd, ff::ftoi(self.rf32(rs1), false, 64, rm, &mut flags)),
            Op::FcvtWD => self.set_x(rd, ff::ftoi(self.rf64(rs1), true, 32, rm, &mut flags)),
            Op::FcvtWuD => self.set_x(rd, ff::ftoi(self.rf64(rs1), false, 32, rm, &mut flags)),
            Op::FcvtLD => self.set_x(rd, ff::ftoi(self.rf64(rs1), true, 64, rm, &mut flags)),
            Op::FcvtLuD => self.set_x(rd, ff::ftoi(self.rf64(rs1), false, 64, rm, &mut flags)),

            // ---- integer -> float conversions ----
            Op::FcvtSW => {
                let v = self.x(rs1) as i32 as i128;
                let r: f32 = ff::itof(v, rm, &mut flags);
                self.wf32(rd, r.to_bits());
            }
            Op::FcvtSWu => {
                let v = self.x(rs1) as u32 as i128;
                let r: f32 = ff::itof(v, rm, &mut flags);
                self.wf32(rd, r.to_bits());
            }
            Op::FcvtSL => {
                let v = self.x(rs1) as i64 as i128;
                let r: f32 = ff::itof(v, rm, &mut flags);
                self.wf32(rd, r.to_bits());
            }
            Op::FcvtSLu => {
                let v = self.x(rs1) as i128; // u64 zero-extended
                let r: f32 = ff::itof(v, rm, &mut flags);
                self.wf32(rd, r.to_bits());
            }
            Op::FcvtDW => {
                let v = self.x(rs1) as i32 as i128;
                let r: f64 = ff::itof(v, rm, &mut flags);
                self.wf64(rd, r.to_bits());
            }
            Op::FcvtDWu => {
                let v = self.x(rs1) as u32 as i128;
                let r: f64 = ff::itof(v, rm, &mut flags);
                self.wf64(rd, r.to_bits());
            }
            Op::FcvtDL => {
                let v = self.x(rs1) as i64 as i128;
                let r: f64 = ff::itof(v, rm, &mut flags);
                self.wf64(rd, r.to_bits());
            }
            Op::FcvtDLu => {
                let v = self.x(rs1) as i128;
                let r: f64 = ff::itof(v, rm, &mut flags);
                self.wf64(rd, r.to_bits());
            }

            // ---- float <-> float conversions ----
            Op::FcvtSD => {
                let bits = ff::f64_to_f32(self.rf64(rs1), rm, &mut flags);
                self.wf32(rd, bits);
            }
            Op::FcvtDS => {
                let bits = ff::f32_to_f64(self.rf32(rs1), &mut flags);
                self.wf64(rd, bits);
            }

            // ---- Zfa ----
            Op::FliS => self.wf32(rd, ff::fli(ff::F32, rs1) as u32),
            Op::FliD => self.wf64(rd, ff::fli(ff::F64, rs1)),
            Op::FminmS => {
                let r = ff::fminm(self.rf32(rs1), self.rf32(rs2), &mut flags);
                self.wf32(rd, r.to_bits());
            }
            Op::FmaxmS => {
                let r = ff::fmaxm(self.rf32(rs1), self.rf32(rs2), &mut flags);
                self.wf32(rd, r.to_bits());
            }
            Op::FminmD => {
                let r = ff::fminm(self.rf64(rs1), self.rf64(rs2), &mut flags);
                self.wf64(rd, r.to_bits());
            }
            Op::FmaxmD => {
                let r = ff::fmaxm(self.rf64(rs1), self.rf64(rs2), &mut flags);
                self.wf64(rd, r.to_bits());
            }
            Op::FroundS => {
                let r = ff::fround(self.rf32(rs1), rm, false, &mut flags);
                self.wf32(rd, r.to_bits());
            }
            Op::FroundnxS => {
                let r = ff::fround(self.rf32(rs1), rm, true, &mut flags);
                self.wf32(rd, r.to_bits());
            }
            Op::FroundD => {
                let r = ff::fround(self.rf64(rs1), rm, false, &mut flags);
                self.wf64(rd, r.to_bits());
            }
            Op::FroundnxD => {
                let r = ff::fround(self.rf64(rs1), rm, true, &mut flags);
                self.wf64(rd, r.to_bits());
            }
            Op::FleqS => {
                let v = ff::fleq(self.rf32(rs1), self.rf32(rs2), &mut flags);
                self.set_x(rd, v as u64);
            }
            Op::FltqS => {
                let v = ff::fltq(self.rf32(rs1), self.rf32(rs2), &mut flags);
                self.set_x(rd, v as u64);
            }
            Op::FleqD => {
                let v = ff::fleq(self.rf64(rs1), self.rf64(rs2), &mut flags);
                self.set_x(rd, v as u64);
            }
            Op::FltqD => {
                let v = ff::fltq(self.rf64(rs1), self.rf64(rs2), &mut flags);
                self.set_x(rd, v as u64);
            }
            Op::FcvtmodWD => self.set_x(rd, ff::fcvtmod_w_d(self.rf64(rs1), &mut flags)),

            // ---- Zfh half-precision ----
            Op::Flh => {
                let addr = self.x(rs1).wrapping_add(insn.imm as u64) & self.xmask();
                let v = self.load_value(addr, 2)? as u16;
                self.wf16(rd, v);
            }
            Op::Fsh => {
                let addr = self.x(rs1).wrapping_add(insn.imm as u64) & self.xmask();
                self.store_bytes(addr, &(self.f(rs2) as u16).to_le_bytes())?;
            }
            Op::FaddH => {
                let r = ff::sf_add(ff::F16, self.h(rs1), self.h(rs2), rm, &mut flags);
                self.wf16(rd, r as u16);
            }
            Op::FsubH => {
                let r = ff::sf_sub(ff::F16, self.h(rs1), self.h(rs2), rm, &mut flags);
                self.wf16(rd, r as u16);
            }
            Op::FmulH => {
                let r = ff::sf_mul(ff::F16, self.h(rs1), self.h(rs2), rm, &mut flags);
                self.wf16(rd, r as u16);
            }
            Op::FdivH => {
                let r = ff::sf_div(ff::F16, self.h(rs1), self.h(rs2), rm, &mut flags);
                self.wf16(rd, r as u16);
            }
            Op::FsqrtH => {
                let r = ff::sf_sqrt(ff::F16, self.h(rs1), rm, &mut flags);
                self.wf16(rd, r as u16);
            }
            Op::FmaddH => {
                let r = ff::sf_fma(
                    ff::F16,
                    self.h(rs1),
                    self.h(rs2),
                    self.h(rs3),
                    rm,
                    &mut flags,
                );
                self.wf16(rd, r as u16);
            }
            Op::FmsubH => {
                let r = ff::sf_fma(
                    ff::F16,
                    self.h(rs1),
                    self.h(rs2),
                    neg16(self.h(rs3)),
                    rm,
                    &mut flags,
                );
                self.wf16(rd, r as u16);
            }
            Op::FnmsubH => {
                let r = ff::sf_fma(
                    ff::F16,
                    neg16(self.h(rs1)),
                    self.h(rs2),
                    self.h(rs3),
                    rm,
                    &mut flags,
                );
                self.wf16(rd, r as u16);
            }
            Op::FnmaddH => {
                let r = ff::sf_fma(
                    ff::F16,
                    neg16(self.h(rs1)),
                    self.h(rs2),
                    neg16(self.h(rs3)),
                    rm,
                    &mut flags,
                );
                self.wf16(rd, r as u16);
            }
            Op::FsgnjH | Op::FsgnjnH | Op::FsgnjxH => {
                let a = self.rf16(rs1);
                let b = self.rf16(rs2);
                let sign = match insn.op {
                    Op::FsgnjH => b & 0x8000,
                    Op::FsgnjnH => !b & 0x8000,
                    _ => (a ^ b) & 0x8000,
                };
                self.wf16(rd, (a & 0x7fff) | sign);
            }
            Op::FminH => {
                let r = ff::fmin_h(self.rf16(rs1), self.rf16(rs2), &mut flags);
                self.wf16(rd, r);
            }
            Op::FmaxH => {
                let r = ff::fmax_h(self.rf16(rs1), self.rf16(rs2), &mut flags);
                self.wf16(rd, r);
            }
            Op::FminmH => {
                let r = ff::fminm_h(self.rf16(rs1), self.rf16(rs2), &mut flags);
                self.wf16(rd, r);
            }
            Op::FmaxmH => {
                let r = ff::fmaxm_h(self.rf16(rs1), self.rf16(rs2), &mut flags);
                self.wf16(rd, r);
            }
            Op::FeqH => self.set_x(
                rd,
                ff::feq_h(self.rf16(rs1), self.rf16(rs2), &mut flags) as u64,
            ),
            Op::FltH => self.set_x(
                rd,
                ff::flt_h(self.rf16(rs1), self.rf16(rs2), &mut flags) as u64,
            ),
            Op::FleH => self.set_x(
                rd,
                ff::fle_h(self.rf16(rs1), self.rf16(rs2), &mut flags) as u64,
            ),
            Op::FleqH => self.set_x(
                rd,
                ff::fleq_h(self.rf16(rs1), self.rf16(rs2), &mut flags) as u64,
            ),
            Op::FltqH => self.set_x(
                rd,
                ff::fltq_h(self.rf16(rs1), self.rf16(rs2), &mut flags) as u64,
            ),
            Op::FclassH => self.set_x(rd, ff::fclass_bits(ff::F16, self.h(rs1))),
            Op::FroundH => {
                let r = ff::fround_h(self.rf16(rs1), rm, false, &mut flags);
                self.wf16(rd, r);
            }
            Op::FroundnxH => {
                let r = ff::fround_h(self.rf16(rs1), rm, true, &mut flags);
                self.wf16(rd, r);
            }
            Op::FliH => self.wf16(rd, ff::fli(ff::F16, rs1) as u16),
            // half <-> single/double
            Op::FcvtSH => {
                let r = ff::fcvt_round(ff::F16, ff::F32, self.h(rs1), rm, &mut flags);
                self.wf32(rd, r as u32);
            }
            Op::FcvtHS => {
                let r = ff::fcvt_round(ff::F32, ff::F16, self.s32(rs1), rm, &mut flags);
                self.wf16(rd, r as u16);
            }
            Op::FcvtDH => {
                let r = ff::fcvt_round(ff::F16, ff::F64, self.h(rs1), rm, &mut flags);
                self.wf64(rd, r);
            }
            Op::FcvtHD => {
                let r = ff::fcvt_round(ff::F64, ff::F16, self.f(rs1), rm, &mut flags);
                self.wf16(rd, r as u16);
            }
            // half <-> integer
            Op::FcvtWH => {
                let w = ff::h_widen(self.rf16(rs1));
                self.set_x(rd, ff::ftoi(w, true, 32, rm, &mut flags));
            }
            Op::FcvtWuH => {
                let w = ff::h_widen(self.rf16(rs1));
                self.set_x(rd, ff::ftoi(w, false, 32, rm, &mut flags));
            }
            Op::FcvtLH => {
                let w = ff::h_widen(self.rf16(rs1));
                self.set_x(rd, ff::ftoi(w, true, 64, rm, &mut flags));
            }
            Op::FcvtLuH => {
                let w = ff::h_widen(self.rf16(rs1));
                self.set_x(rd, ff::ftoi(w, false, 64, rm, &mut flags));
            }
            Op::FcvtHW => {
                let r = ff::itof_fmt(ff::F16, self.x(rs1) as i32 as i128, rm, &mut flags);
                self.wf16(rd, r as u16);
            }
            Op::FcvtHWu => {
                let r = ff::itof_fmt(ff::F16, self.x(rs1) as u32 as i128, rm, &mut flags);
                self.wf16(rd, r as u16);
            }
            Op::FcvtHL => {
                let r = ff::itof_fmt(ff::F16, self.x(rs1) as i64 as i128, rm, &mut flags);
                self.wf16(rd, r as u16);
            }
            Op::FcvtHLu => {
                let r = ff::itof_fmt(ff::F16, self.x(rs1) as i128, rm, &mut flags);
                self.wf16(rd, r as u16);
            }

            _ => return Err(Trap::illegal(insn.raw)),
        }

        self.accrue(flags);
        Ok(RiscVExit::Continue)
    }
}
