//! Exchanges between registers and selections by a register.

use crate::ir::ops::{OpKind, SmirOp, X86CmpxchgOp, X86GprOperand, X86XaddOp};
use crate::ir::types::{ArchReg, OpWidth, VReg, X86Reg};
use crate::lower::LowerError;

use super::alu::Operand;
use super::{RegionEmitter, S0, S1, scalar_bits};

const ACCUMULATOR: X86GprOperand = X86GprOperand::low(X86Reg::Rax);

fn register(operand: X86GprOperand) -> VReg {
    VReg::Arch(ArchReg::X86(operand.reg))
}

impl RegionEmitter<'_> {
    pub(super) fn emit_exchange(&mut self, op: &SmirOp) -> Result<bool, LowerError> {
        match &op.kind {
            OpKind::Xchg { reg1, reg2, width } => self.emit_xchg(*reg1, *reg2, *width)?,
            OpKind::X86Xadd(xadd) => self.emit_xadd(xadd)?,
            OpKind::X86Cmpxchg(cmpxchg) => self.emit_cmpxchg(cmpxchg)?,
            OpKind::Select {
                dst,
                cond,
                src_true,
                src_false,
                width,
            } => self.emit_select(*dst, *cond, (*src_true, *src_false), *width)?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn emit_xchg(&mut self, first: VReg, second: VReg, width: OpWidth) -> Result<(), LowerError> {
        let bits = scalar_bits(width)?;
        let a = self.read(first, S0)?;
        self.asm.mov(true, S1, a);
        let b = self.read(second, S0)?;
        self.write_value(first, b, bits)?;
        self.write_value(second, S1, bits)?;
        Ok(())
    }

    /// Copy an operand, zero-extended, to a new temporary.
    fn copy_operand(&mut self, operand: X86GprOperand, bits: u32) -> Result<u8, LowerError> {
        let reg = self.read(register(operand), S0)?;
        let copy = self.alloc_temp()?;
        if operand.high_byte {
            self.asm.ubfx(true, copy, reg, 8, 8);
        } else {
            self.asm.zext(copy, reg, bits);
        }
        Ok(copy)
    }

    fn write_operand(
        &mut self,
        operand: X86GprOperand,
        value: u8,
        bits: u32,
    ) -> Result<(), LowerError> {
        if operand.high_byte {
            let reg = self.write_partial(register(operand))?;
            self.asm.bfi(true, reg, value, 8, 8);
        } else {
            self.write_value(register(operand), value, bits)?;
        }
        Ok(())
    }

    /// XADD of registers. The sum is written last, so it prevails if both
    /// operands are the same register.
    fn emit_xadd(&mut self, op: &X86XaddOp) -> Result<(), LowerError> {
        let bits = scalar_bits(op.width)?;
        let old = self.copy_operand(op.dst, bits)?;
        let addend = self.copy_operand(op.src, bits)?;
        self.write_operand(op.src, old, bits)?;
        self.asm.add(true, S0, old, addend);
        self.write_operand(op.dst, S0, bits)?;
        self.emit_sum_of(false, None, old, Operand::Reg(addend), bits, &op.flags)?;
        self.free_temp(old);
        self.free_temp(addend);
        Ok(())
    }

    /// CMPXCHG of registers. The accumulator or the destination changes, and
    /// the other one keeps all of its 64 bits.
    fn emit_cmpxchg(&mut self, op: &X86CmpxchgOp) -> Result<(), LowerError> {
        let bits = scalar_bits(op.width)?;
        let expected = self.copy_operand(ACCUMULATOR, bits)?;
        let old = self.copy_operand(op.dst, bits)?;
        self.emit_sum_of(true, None, expected, Operand::Reg(old), bits, &op.flags)?;
        // Reach the same static state on both paths.
        for operand in [ACCUMULATOR, op.dst] {
            self.write_partial(register(operand))?;
        }
        let mismatch = self.asm.label();
        let done = self.asm.label();
        self.asm.eor(true, S0, expected, old);
        self.asm.cbnz(true, S0, mismatch);
        let source = self.read(register(op.src), S0)?;
        let source = if op.src.high_byte {
            self.asm.ubfx(true, S1, source, 8, 8);
            S1
        } else {
            source
        };
        self.write_operand(op.dst, source, bits)?;
        self.asm.b(done);
        self.asm.bind(mismatch);
        self.write_operand(ACCUMULATOR, old, bits)?;
        self.asm.bind(done);
        self.free_temp(expected);
        self.free_temp(old);
        Ok(())
    }

    /// `dst = cond ? taken : other`, where any bit of `cond` counts.
    fn emit_select(
        &mut self,
        dst: VReg,
        cond: VReg,
        (taken, other): (VReg, VReg),
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let bits = scalar_bits(width)?;
        let cond = self.read(cond, S0)?;
        let skip = self.asm.label();
        let other = self.read(other, S1)?;
        if other != S1 {
            self.asm.mov(true, S1, other);
        }
        self.asm.cbz(true, cond, skip);
        let taken = self.read(taken, S0)?;
        self.asm.mov(true, S1, taken);
        self.asm.bind(skip);
        self.write_value(dst, S1, bits)?;
        Ok(())
    }
}
