//! Scalar floating point on AArch64. V0 to V2 hold the operands and V0 the
//! result, which the checks read in X16.
use super::super::TABLE;
use super::super::aarch64::{Emitter, FRAME, TABLE_REGISTER, X16, X17, ZERO_REGISTER};
use super::super::machine::Machine;
use super::*;
use crate::ir::types::Condition::{Eq, Sge, Sgt};

/// Format field of a scalar floating point instruction.
fn precision(double: bool) -> u32 {
    u32::from(double) << 22
}

impl Emitter<'_> {
    /// FMOV Vd,Wn or Xn.
    fn to_vector(&mut self, vector: u32, register: u32, double: bool) {
        let base = if double { 0x9e67_0000 } else { 0x1e27_0000 };
        self.word(base | register << 5 | vector);
    }

    /// FMOV X16,V0.
    fn from_vector(&mut self, double: bool) {
        self.word(if double { 0x9e66_0000 } else { 0x1e26_0000 } | X16);
    }

    /// Leave for a subnormal, an infinity, a NaN, a zero or the smallest
    /// normal exponent, where a value can have been too small before rounding.
    fn check_result(&mut self, double: bool, special: Label) {
        self.from_vector(double);
        let (fraction, largest) = format(double);
        self.bitfield(X17, X16, fraction, if double { 62 } else { 30 }, false);
        self.word(0x5100_0800 | X17 << 5 | X17); // SUB W17,W17,#2
        self.word(0x7100_001f | (largest - 2) << 10 | X17 << 5); // CMP W17,#imm
        self.branch(0x5400_0008, special); // B.HI
    }

    /// FCMP of V0 with V1 or with itself. Leave if one of them is a NaN.
    fn compare_vectors(&mut self, double: bool, other: u32, unordered: Label) {
        self.word(0x1e20_2000 | precision(double) | other << 16);
        self.branch(0x5400_0006, unordered); // B.VS
    }

    pub(in super::super) fn emit_float(&mut self, dst: Phys, code: &FloatCode) {
        let (kind, double) = code.op.shape();
        let format = precision(double);
        let [a, b, c] = code.operands.map(u32::from);
        if let Some(status) = code.status {
            // CMP Wstatus,#FPINPF
            self.word(0x7100_001f | USR_FPINPF << 10 | u32::from(status) << 5);
            self.branch(0x5400_0001, code.slow);
        }
        if code.op.wide() && code.op.raises() {
            self.store_cell(FLOAT_FLAGS, ZERO_REGISTER as Phys);
        }
        match kind {
            Kind::Add | Kind::Subtract | Kind::Multiply => {
                self.to_vector(0, a, double);
                self.to_vector(1, b, double);
                let base = match kind {
                    Kind::Add => 0x1e21_2800,
                    Kind::Subtract => 0x1e21_3800,
                    _ => 0x1e21_0800,
                };
                self.word(base | format);
                self.check_result(double, code.special);
            }
            Kind::Fused { subtract } => {
                self.to_vector(0, a, false);
                self.to_vector(1, b, false);
                self.to_vector(2, c, false);
                // FMADD or FMSUB S0,S0,S1,S2
                self.word(0x1f01_0800 | u32::from(subtract) << 15);
                self.check_result(false, code.special);
            }
            Kind::Compare(condition) => {
                self.to_vector(0, a, double);
                self.to_vector(1, b, double);
                self.compare_vectors(double, 1, code.special);
                let condition = match condition {
                    Eq => 0,
                    Sge => 10,
                    Sgt => 12,
                    _ => unreachable!("one of the conditions of `shape`"),
                };
                self.word(0x1a9f_07e0 | (condition ^ 1) << 12 | X16); // CSET
            }
            Kind::Extremum { minimum } => {
                self.to_vector(0, a, double);
                self.to_vector(1, b, double);
                self.compare_vectors(double, 1, code.special);
                // FMIN and FMAX order -0 in front of +0, like Hexagon.
                let base = if minimum { 0x1e21_5800 } else { 0x1e21_4800 };
                self.word(base | format);
                self.from_vector(double);
            }
            Kind::Resize => {
                self.to_vector(0, a, double);
                if double {
                    self.word(0x1e62_4000); // FCVT S0,D0
                    self.check_result(false, code.special);
                } else {
                    self.compare_vectors(false, 0, code.special);
                    self.word(0x1e22_c000); // FCVT D0,S0
                    self.from_vector(true);
                }
            }
            Kind::FromInteger { signed, wide } => {
                let form = u32::from(wide) << 31 | u32::from(!signed) << 16;
                self.word(0x1e22_0000 | form | format | a << 5); // SCVTF, UCVTF
                self.from_vector(double);
            }
            Kind::ToInteger { signed, wide, chop } => {
                // The field of an unsigned conversion includes the sign.
                let first = super::format(double).0;
                let sign = if double { 63 } else { 31 };
                self.bitfield(X17, a, first, sign - u32::from(signed), false);
                let limit = first_large_exponent(double, signed, wide, chop);
                self.word(0x7100_001f | limit << 10 | X17 << 5); // CMP W17,#limit
                self.branch(0x5400_0002, code.special); // B.HS
                self.to_vector(0, a, double);
                let rounding = if chop { 3 << 19 } else { 0 };
                let form = u32::from(wide) << 31 | u32::from(!signed) << 16 | rounding;
                self.word(0x1e20_0000 | form | format | X16); // FCVT[NZ][SU]
            }
        }
        self.bind(code.done);
        self.copy(dst, X16 as Phys);
    }

    /// Jump if a number is zero.
    fn branch_zero(&mut self, register: u32, double: bool, sense: bool, label: Label) {
        // LSL X17,Xn,#1 without the bits above the format
        let (immr, imms) = if double { (63, 62) } else { (31, 30) };
        let base = if double { 0xd340_0000 } else { 0x5300_0000 };
        self.word(base | immr << 16 | imms << 10 | register << 5 | X17);
        let base = if sense { 0xb400_0000 } else { 0xb500_0000 };
        self.branch(base | X17, label);
    }

    pub(in super::super) fn emit_float_slow(&mut self, code: &FloatCode, function: Label) {
        let double = code.op.shape().1;
        self.bind(code.special);
        match zero(code.op) {
            Zero::Never => {}
            Zero::Always => self.branch_zero(X16, double, true, code.done),
            Zero::Operands(count) => {
                self.branch_zero(X16, code.op.wide(), false, code.slow);
                for &operand in &code.operands[..count] {
                    self.branch_zero(operand.into(), double, true, code.done);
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

    /// Call a function of `emit_function`, which leaves its result in X16.
    pub(in super::super) fn emit_call(&mut self, number: u32, function: Label) {
        self.immediate(X16, number.into());
        self.branch(0x9400_0000, function); // BL
    }

    /// A function that calls `callee` with the number in X16, where the
    /// result returns. The vector registers hold no values between the steps
    /// of a packet, and the callee keeps X18 and above.
    pub(in super::super) fn emit_function(&mut self, arguments: usize, callee: *const ()) {
        const FRAME_BYTES: u32 = 144;
        for first in (0..16).step_by(2) {
            // STP Xt,Xt+1,[SP,#offset], the first one with writeback
            let (base, offset) = if first == 0 {
                (0xa980_0000, 0x80 - FRAME_BYTES / 8)
            } else {
                (0xa900_0000, first)
            };
            self.word(base | offset << 15 | (first + 1) << 10 | 31 << 5 | first);
        }
        self.word(0xf900_43fe); // STR X30,[SP,#128]
        self.word(0xaa10_03e1); // MOV X1,X16
        self.immediate(X17, (arguments * 8) as u64);
        self.word(0x8b00_0000 | X17 << 16 | FRAME << 5); // ADD X0,X0,X17
        self.immediate(X16, callee as u64);
        self.word(0xd63f_0200); // BLR X16
        self.word(0xaa00_03f0); // MOV X16,X0
        self.word(0xf940_43f1); // LDR X17,[SP,#128]
        for first in (0..16).step_by(2).rev() {
            let (base, offset) = if first == 0 {
                (0xa8c0_0000, FRAME_BYTES / 8)
            } else {
                (0xa940_0000, first)
            };
            self.word(base | offset << 15 | (first + 1) << 10 | 31 << 5 | first);
        }
        // The call replaced the address of the table, which is ADD X30,X0.
        self.word(0x9140_0000 | ((TABLE * 8 / 4096) as u32) << 10 | FRAME << 5 | TABLE_REGISTER);
        self.word(0xd61f_0220); // BR X17
    }
}
