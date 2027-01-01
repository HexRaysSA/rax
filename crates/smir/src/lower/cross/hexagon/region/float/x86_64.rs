//! Scalar floating point on x86-64. XMM0 to XMM2 hold the operands, and the
//! checks read the result in RAX.
use super::super::machine::Machine;
use super::super::x86_64::{Emitter, reg};
use super::*;
use crate::ir::types::Condition;
use crate::ir::types::OpWidth::{self, W8, W32, W64};
use crate::lower::regalloc::PhysReg::{self, *};
use crate::lower::x86_64::X86Cond;
use crate::lower::x86_64::older_hosts::steps::insn;
use crate::lower::x86_64::older_hosts::{Source, VexInstruction, replace};
use rax_core::extensions::x86_64::{self as extensions, Extensions};

const XMM0: PhysReg = PhysReg::Xmm(0);
const XMM1: PhysReg = PhysReg::Xmm(1);
const XMM2: PhysReg = PhysReg::Xmm(2);

/// Prefix of a scalar instruction for the format.
fn precision(double: bool) -> u8 {
    if double { 0xf2 } else { 0xf3 }
}

fn width(wide: bool) -> OpWidth {
    if wide { W64 } else { W32 }
}

/// Instructions up to SSE4.2 for a fused operation of FMA on XMM2, XMM0 and XMM1, if the
/// host needs them.
fn fused_without_fma(opcode: u8) -> Option<Vec<u8>> {
    let host = extensions::host();
    if host.contains(Extensions::FMA) || !host.contains(Extensions::SSE42) {
        return None;
    }
    let replacement = replace(VexInstruction {
        insn: insn(2, 1, opcode),
        register: 2,
        first: 0,
        source: Source::Register(1),
        immediate: None,
    })?;
    debug_assert!(replacement.memory.is_none());
    Some(replacement.before)
}

impl Emitter<'_> {
    fn to_vector(&mut self, vector: PhysReg, register: PhysReg, double: bool) {
        self.x
            .emit_sse_movd_q_rr(0x6e, vector, register, width(double));
    }

    fn from_vector(&mut self, vector: PhysReg, double: bool) {
        self.x.emit_sse_movd_q_rr(0x7e, vector, Rax, width(double));
    }

    /// Move the exponent field of a number to RCX.
    fn exponent(&mut self, number: PhysReg, double: bool, signed: bool) {
        self.x.emit_mov_rr(Rcx, number, width(double));
        self.x
            .emit_shr_ri(Rcx, format(double).0 as u8, width(double));
        if signed {
            let mask = if double { 0x7ff } else { 0xff };
            self.x.emit_and_ri(Rcx, mask, W32);
        }
    }

    /// Leave for a subnormal, an infinity, a NaN, a zero or the smallest
    /// normal exponent, where a value can have been too small before rounding.
    fn check_result(&mut self, vector: PhysReg, double: bool, special: Label) {
        self.from_vector(vector, double);
        self.exponent(Rax, double, true);
        self.x.emit_sub_ri(Rcx, 2, W32);
        let largest = format(double).1;
        self.x.emit_cmp_ri(Rcx, i64::from(largest - 2), W32);
        self.jcc(X86Cond::A, special);
    }

    /// Compare XMM0 with XMM1 or with itself. Leave if one of them is a NaN.
    fn compare_vectors(&mut self, double: bool, other: PhysReg, unordered: Label) {
        self.x
            .emit_sse_mov_rr(double.then_some(0x66), 0x2e, XMM0, other); // UCOMISS
        self.jcc(X86Cond::P, unordered);
    }

    /// Replace XMM0 by an operation on it and another register.
    fn combine(&mut self, double: bool, opcode: u8, other: PhysReg) {
        let prefix = Some(precision(double));
        self.x.emit_sse_mov_rr(prefix, opcode, XMM0, other);
    }

    /// Conversion with an integer register of the given width.
    fn convert(&mut self, double: bool, opcode: u8, dst: PhysReg, src: PhysReg, integer: OpWidth) {
        self.x
            .emit_sse_fp_to_int_rr(precision(double), opcode, dst, src, integer);
    }

    pub(in super::super) fn emit_float(&mut self, dst: Phys, code: &FloatCode) {
        let (kind, double) = code.op.shape();
        let [a, b, c] = code.operands.map(reg);
        if let Some(status) = code.status {
            self.x.emit_cmp_ri(reg(status), USR_FPINPF.into(), W32);
            self.jcc(X86Cond::Ne, code.slow);
        }
        if code.op.wide() && code.op.raises() {
            self.x.emit_xor_rr(Rax, Rax, W32);
            self.store_cell(FLOAT_FLAGS, Self::SCRATCH);
        }
        match kind {
            Kind::Add | Kind::Subtract | Kind::Multiply => {
                self.to_vector(XMM0, a, double);
                self.to_vector(XMM1, b, double);
                let opcode = match kind {
                    Kind::Add => 0x58,
                    Kind::Subtract => 0x5c,
                    _ => 0x59,
                };
                self.combine(double, opcode, XMM1);
                self.check_result(XMM0, double, code.special);
            }
            Kind::Fused { subtract } => {
                self.to_vector(XMM0, a, false);
                self.to_vector(XMM1, b, false);
                self.to_vector(XMM2, c, false);
                // VFMADD231SS or VFNMADD231SS XMM2,XMM0,XMM1
                let opcode = if subtract { 0xbd } else { 0xb9 };
                match fused_without_fma(opcode) {
                    Some(steps) => self.x.code.emit_bytes(&steps),
                    None => self.x.code.emit_bytes(&[0xc4, 0xe2, 0x79, opcode, 0xd1]),
                }
                self.check_result(XMM2, false, code.special);
            }
            Kind::Compare(condition) => {
                self.to_vector(XMM0, a, double);
                self.to_vector(XMM1, b, double);
                self.compare_vectors(double, XMM1, code.special);
                // The flags are those of a comparison without signs.
                let condition = match condition {
                    Condition::Eq => X86Cond::E,
                    Condition::Sge => X86Cond::Ae,
                    Condition::Sgt => X86Cond::A,
                    _ => unreachable!("one of the conditions of `shape`"),
                };
                self.x.emit_setcc(condition, Rax);
                self.x.emit_movzx(Rax, Rax, W8, W32);
            }
            Kind::Extremum { minimum } => {
                // Equal numbers with different bits are zeros. The smaller
                // one has the sign.
                let operands = width(double);
                self.x.emit_mov_rr(Rax, a, operands);
                if minimum {
                    self.x.emit_or_rr(Rax, b, operands);
                } else {
                    self.x.emit_and_rr(Rax, b, operands);
                }
                self.to_vector(XMM0, a, double);
                self.to_vector(XMM1, b, double);
                self.compare_vectors(double, XMM1, code.special);
                let (below, above) = if minimum { (a, b) } else { (b, a) };
                self.x.emit_cmovcc(X86Cond::B, Rax, below, operands);
                self.x.emit_cmovcc(X86Cond::A, Rax, above, operands);
            }
            Kind::Resize => {
                self.to_vector(XMM0, a, double);
                if double {
                    self.combine(true, 0x5a, XMM0); // CVTSD2SS
                    self.check_result(XMM0, false, code.special);
                } else {
                    self.compare_vectors(false, XMM0, code.special);
                    self.combine(false, 0x5a, XMM0); // CVTSS2SD
                    self.from_vector(XMM0, true);
                }
            }
            Kind::FromInteger { signed, wide } => {
                let mut source = a;
                if !signed {
                    // The conversion of 64 bits also takes unsigned words.
                    self.x.emit_mov_rr(Rax, a, width(wide));
                    source = Rax;
                    if wide {
                        self.x.emit_test_rr(Rax, Rax, W64);
                        self.jcc(X86Cond::S, code.special);
                    }
                }
                // The instruction keeps the upper bits, so clear them first.
                self.x.emit_sse_mov_rr(None, 0x57, XMM0, XMM0); // XORPS
                self.convert(double, 0x2a, XMM0, source, width(wide || !signed));
                self.from_vector(XMM0, double);
            }
            Kind::ToInteger { signed, wide, chop } => {
                // The field of an unsigned conversion includes the sign.
                self.exponent(a, double, signed);
                let limit = first_large_exponent(double, signed, wide, chop);
                self.x.emit_cmp_ri(Rcx, limit.into(), W32);
                self.jcc(X86Cond::Ae, code.special);
                self.to_vector(XMM0, a, double);
                let opcode = if chop { 0x2c } else { 0x2d };
                self.convert(double, opcode, Rax, XMM0, width(wide || !signed));
            }
        }
        self.bind(code.done);
        self.copy(dst, Self::SCRATCH);
    }

    /// Jump if a number is zero, or if it is not.
    fn branch_zero(&mut self, number: PhysReg, double: bool, sense: bool, label: Label) {
        self.x.emit_mov_rr(Rcx, number, width(double));
        self.x.emit_add_rr(Rcx, Rcx, width(double));
        let condition = if sense { X86Cond::E } else { X86Cond::Ne };
        self.jcc(condition, label);
    }

    pub(in super::super) fn emit_float_slow(&mut self, code: &FloatCode, function: Label) {
        let double = code.op.shape().1;
        self.bind(code.special);
        match zero(code.op) {
            Zero::Never => {}
            Zero::Always => self.branch_zero(Rax, double, true, code.done),
            Zero::Operands(count) => {
                self.branch_zero(Rax, code.op.wide(), false, code.slow);
                for &operand in &code.operands[..count] {
                    self.branch_zero(reg(operand), double, true, code.done);
                }
            }
        }
        self.bind(code.slow);
        for (cell, &operand) in (FLOAT..).zip(&code.operands[..code.op.operands()]) {
            self.store_cell(cell, operand);
        }
        if let Some(status) = code.status {
            self.store_cell(FLOAT_FLAGS, status);
        }
        self.emit_call(code.op.number().expect("operation of a region"), function);
        self.jump(code.done);
    }

    /// Call a function of `emit_function`, which leaves its result in RAX.
    pub(in super::super) fn emit_call(&mut self, number: u32, function: Label) {
        self.x.emit_mov_ri(Rax, number.into(), W32);
        self.x.emit_call_rel32(0);
        self.labels.branch(self.x.code.position() - 4, function);
    }

    /// A function that calls `callee` with the number in RAX, where the
    /// result returns. The XMM registers hold no values between the steps of
    /// a packet, and the callee keeps the other registers.
    pub(in super::super) fn emit_function(&mut self, arguments: usize, callee: *const ()) {
        const SAVED: [PhysReg; 7] = [Rdi, Rsi, Rdx, R8, R9, R10, R11];
        for register in SAVED {
            self.x.emit_push(register);
        }
        // Region code runs with six pushed registers and a return address,
        // and this call has another one. Together with the seven registers
        // above, one more cell aligns the stack to 16 bytes.
        self.x.emit_sub_ri(Rsp, 8, W64);
        self.x.emit_add_ri(Rdi, (arguments * 8) as i64, W64);
        self.x.emit_mov_rr(Rsi, Rax, W32);
        self.x.emit_mov_ri(Rax, callee as usize as i64, W64);
        self.x.emit_call_reg(Rax);
        self.x.emit_add_ri(Rsp, 8, W64);
        for register in SAVED.into_iter().rev() {
            self.x.emit_pop(register);
        }
        self.x.emit_ret();
    }
}
