//! RVV execution over borrowed register files and a caller-provided memory interface.

mod arithmetic;
mod config;
mod conversion;
mod mask;
mod memory;
mod multiply_add;
mod permute;
#[cfg(all(test, feature = "decoder"))]
mod tests;
mod validation;

use crate::{Insn, Op, RoundingMode, Trap, Xlen};
pub use validation::is_vector_fp_encoding;

/// Vector register length in bits (matches the qemu-riscv64 default).
pub const VLEN: u64 = 128;
/// Vector register length in bytes.
pub const VLENB: u64 = VLEN / 8;

/// Accesses may fault after earlier elements of a vector operation have committed.
pub trait VectorMemory {
    fn load(&mut self, address: u64, data: &mut [u8]) -> Result<(), Trap>;
    fn store(&mut self, address: u64, data: &[u8]) -> Result<(), Trap>;
}

/// One instruction's architectural operands. Callers publish the CSR fields
/// after execution, including the restart index on a partial memory fault.
pub struct VectorUnit<'a> {
    pub xlen: Xlen,
    pub x: &'a mut [u64; 32],
    pub f: &'a mut [u64; 32],
    pub v: &'a mut [u8; 32 * VLENB as usize],
    pub fcsr: u32,
    pub vl: u64,
    pub vtype: u64,
    pub vstart: u64,
    pub vxrm: u64,
    pub vxsat: u64,
    pub memory: &'a mut dyn VectorMemory,
}

/// Application vector length source for `vsetvl*`.
enum Avl {
    /// `rs1 == x0 && rd == x0`: keep the current `vl`.
    Keep,
    /// `rs1 == x0 && rd != x0`: set `vl` to `VLMAX`.
    Max,
    /// AVL from a register or immediate.
    Reg(u64),
}

/// Sign-extend the five-bit immediate shared by OPIVI and indexed memory operations.
#[inline]
pub fn sext5(field: u8) -> u64 {
    (((field << 3) as i8) >> 3) as i64 as u64
}

impl VectorUnit<'_> {
    /// Apply one decoded vector instruction, including vector configuration.
    pub fn execute(&mut self, insn: &Insn) -> Result<(), Trap> {
        let avl = match insn.op {
            Op::Vsetivli => Avl::Reg(u64::from(insn.rs1)),
            Op::Vsetvli | Op::Vsetvl if insn.rs1 != 0 => Avl::Reg(self.x(insn.rs1)),
            Op::Vsetvli | Op::Vsetvl if insn.rd == 0 => Avl::Keep,
            Op::Vsetvli | Op::Vsetvl => Avl::Max,
            _ => return self.exec_vector(insn),
        };
        let vtype = if insn.op == Op::Vsetvl {
            self.x(insn.rs2)
        } else {
            insn.imm as u64
        };

        let vl = self.set_vtype(vtype, avl);
        self.set_x(insn.rd, vl);
        Ok(())
    }

    pub fn validate(&self, insn: &Insn, unmasked: bool) -> Result<(), Trap> {
        validation::validate(self, insn, unmasked)
    }

    fn xbits(&self) -> u32 {
        self.xlen.bits()
    }

    fn xmask(&self) -> u64 {
        self.xlen.mask()
    }

    fn x(&self, index: u8) -> u64 {
        self.x[usize::from(index & 31)]
    }

    /// Scalar operand of an element operation. RV32 sign-extends it when an
    /// element is wider than the register.
    fn scalar(&self, index: u8) -> u64 {
        let value = self.x(index);
        match self.xlen {
            Xlen::Rv32 => value as u32 as i32 as i64 as u64,
            Xlen::Rv64 => value,
        }
    }

    fn set_x(&mut self, index: u8, value: u64) {
        let index = usize::from(index & 31);
        if index != 0 {
            self.x[index] = value & self.xmask();
        }
    }

    fn f(&self, index: u8) -> u64 {
        self.f[usize::from(index & 31)]
    }

    fn frm(&self) -> u8 {
        ((self.fcsr >> 5) & 7) as u8
    }

    fn accrue(&mut self, flags: u32) {
        self.fcsr |= flags & 0x1f;
    }

    fn h(&self, index: u8) -> u64 {
        let bits = self.f(index);
        if bits >> 16 == 0xffff_ffff_ffff {
            bits & 0xffff
        } else {
            0x7e00
        }
    }

    fn s32(&self, index: u8) -> u64 {
        let bits = self.f(index);
        if bits >> 32 == 0xffff_ffff {
            bits & 0xffff_ffff
        } else {
            u64::from(crate::float::CANONICAL_NAN_F32)
        }
    }

    /// Scalar operand of an OPFVF instruction with elements of `bytes` bytes.
    /// A narrow value that is not NaN-boxed reads as the canonical NaN.
    fn fp_scalar(&self, index: u8, bytes: usize) -> u64 {
        match bytes {
            2 => self.h(index),
            4 => self.s32(index),
            _ => self.f(index),
        }
    }

    fn wf16(&mut self, index: u8, bits: u16) {
        self.wf64(index, 0xffff_ffff_ffff_0000 | u64::from(bits));
    }

    fn wf32(&mut self, index: u8, bits: u32) {
        self.wf64(index, 0xffff_ffff_0000_0000 | u64::from(bits));
    }

    fn wf64(&mut self, index: u8, bits: u64) {
        self.f[usize::from(index & 31)] = bits;
    }
}
