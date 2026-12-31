//! MXCSR: the rounding mode and the sticky flags.
//!
//! MXCSR detects tininess after rounding, so all its flags are those of RISC-V.
//! It is only accessible through memory. The private bytes of the frame hold
//! the value while a sequence changes it.

use super::encoding::*;
use super::{A, Assembler, LEA};
use crate::abi::riscv::{MXCSR_FLAGS, fflags_of_mxcsr};
use crate::lower::cross::riscv::engine::masm::{Alu, Cc, Gpr, Masm, Shift};

/// Value the ABI specifies for function calls: exceptions masked, round to
/// nearest. It has no sticky flag.
const DEFAULT: u32 = 0x1f80;
/// `MXCSR.RC`
const ROUNDING: i32 = 3 << ROUNDING_SHIFT;
const ROUNDING_SHIFT: u32 = 13;

/// `fflags` for every combination of sticky flags.
const FFLAGS: [u8; 64] = {
    let mut table = [0; 64];
    let mut flags = 0;
    while flags < table.len() {
        table[flags] = fflags_of_mxcsr(flags as u32);
        flags += 1;
    }
    table
};

impl Assembler {
    /// `A` = the current value, which stays in the private bytes.
    fn read_mxcsr(&mut self) {
        self.store_mxcsr(self.private);
        self.load(A, RSP, self.private, 4, false);
    }

    /// Replace the value by `A`.
    fn write_mxcsr(&mut self) {
        self.store(A, RSP, self.private, 4);
        self.load_mxcsr(Rm::At(RSP, self.private));
    }

    /// Round to nearest and clear the sticky flags.
    pub(super) fn reset_mxcsr(&mut self) {
        let default = self.repeated(u64::from(DEFAULT));
        self.load_mxcsr(default);
    }

    /// Select rounding mode `frm`, which names one of the first four modes.
    pub(super) fn select_rounding(&mut self, frm: Gpr) {
        // RISC-V orders the modes RNE, RTZ, RDN, RUP and MXCSR.RC encodes them
        // as 0, 3, 1, 2.
        const MODES: u32 = 0b10_01_11_00;
        self.code.legacy(LEA, RCX, Rm::Indexed(frm, frm, 0, 0), &[]);
        self.imm(RDX, u64::from(MODES));
        self.shift_by_count(Shift::Shr, false, RDX);
        self.group_one(4, false, Rm::Reg(RDX), 3);
        self.shift_by_immediate(Shift::Shl, false, RDX, RDX, ROUNDING_SHIFT);
        self.read_mxcsr();
        self.group_one(4, false, Rm::Reg(A), !ROUNDING);
        self.alu(Alu::Or, false, A, A, RDX);
        self.write_mxcsr();
    }

    /// Select the mode of host code. The sticky flags remain.
    pub(super) fn round_to_nearest(&mut self) {
        self.read_mxcsr();
        self.group_one(4, false, Rm::Reg(A), !ROUNDING);
        self.write_mxcsr();
    }

    /// Emit `body` for rounding toward zero. It may use the upper half of the
    /// private bytes.
    pub(super) fn truncating(&mut self, body: impl FnOnce(&mut Self)) {
        self.read_mxcsr();
        self.group_one(1, false, Rm::Reg(A), ROUNDING);
        self.store(A, RSP, self.private + 4, 4);
        self.load_mxcsr(Rm::At(RSP, self.private + 4));
        body(self);
        self.store_mxcsr(self.private + 4);
        self.load(A, RSP, self.private + 4, 4, false);
        self.group_one(4, false, Rm::Reg(A), MXCSR_FLAGS as i32);
        // OR to memory
        self.code
            .legacy(basic(0x09), A, Rm::At(RSP, self.private), &[]);
        self.load_mxcsr(Rm::At(RSP, self.private));
    }

    /// Add the sticky flags to the `fflags` in `dst`.
    pub(super) fn merge_flags(&mut self, dst: Gpr) {
        self.read_mxcsr();
        self.group_one(4, false, Rm::Reg(A), MXCSR_FLAGS as i32);
        // The address of the table needs a second register.
        let base = RAX;
        self.store(base, RSP, self.private + 8, 8);
        let table = self.code.constant(&FFLAGS);
        self.code.legacy(LEA, base, table, &[]);
        self.load_operand(A, Rm::Indexed(base, A, 0, 0), 1, false);
        self.load(base, RSP, self.private + 8, 8, false);
        self.alu(Alu::Or, true, dst, dst, A);
    }

    /// Clear the sticky flags. The rounding mode remains.
    pub(super) fn drop_flags(&mut self) {
        let done = self.new_label();
        self.read_mxcsr();
        self.test_imm(A, u64::from(MXCSR_FLAGS));
        self.jump_if(Cc::Eq, done);
        self.group_one(4, false, Rm::Reg(A), !(MXCSR_FLAGS as i32));
        self.write_mxcsr();
        self.bind(done);
    }
}
