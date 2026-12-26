//! Transfers of the CPSR and the SPSR.

use super::super::emit::HostEmitter;
use super::super::op::Value;
use super::super::{STATUS_F, STATUS_I};
use super::{
    Arith, C, Cond, Emitter, GE_MASK, N, RAX, RCX, RDX, Rm, SATURATED, ShiftOp, V, Z, guest, state,
};
use crate::abi::aarch32::region::A32NativeState;

const STATUS: Rm = state(A32NativeState::STATUS_OFFSET);
const SAVED_STATUS: Rm = state(A32NativeState::SAVED_STATUS_OFFSET);
const PENDING_INTERRUPTS: Rm = state(A32NativeState::PENDING_INTERRUPTS_OFFSET);

impl Emitter {
    /// MRS of the CPSR in A32 or T32 state outside an IT block.
    pub(super) fn read_status(&mut self, rd: u8) {
        self.asm.mov(RAX, STATUS);
        for (flag, bit) in [(N, 31), (Z, 30), (C, 29), (V, 28), (SATURATED, 27)] {
            self.asm.zero_extend_8(RCX, flag);
            self.asm.shift_imm(ShiftOp::Shl, Rm::Reg(RCX), bit);
            self.asm.arith(Arith::Or, RAX, Rm::Reg(RCX));
        }
        // Gather the low bit of each byte of the mask in bits 31:28.
        self.asm.mov(RCX, GE_MASK);
        self.asm.arith_imm(Arith::And, Rm::Reg(RCX), 0x0101_0101);
        self.asm.imul_imm(RCX, Rm::Reg(RCX), 0x1020_4080);
        self.asm.shift_imm(ShiftOp::Shr, Rm::Reg(RCX), 28);
        self.asm.shift_imm(ShiftOp::Shl, Rm::Reg(RCX), 16);
        self.asm.arith(Arith::Or, RAX, Rm::Reg(RCX));
        self.asm.store(guest(rd), RAX);
    }

    pub(super) fn write_flags(&mut self, source: Value, nzcvq: bool, ge: bool) {
        self.load_value(RAX, source);
        if ge {
            // Spread bits 19:16 to the low bit of each byte, then to all
            // bits of the byte.
            self.asm.mov(RCX, Rm::Reg(RAX));
            self.asm.shift_imm(ShiftOp::Shr, Rm::Reg(RCX), 16);
            self.asm.arith_imm(Arith::And, Rm::Reg(RCX), 15);
            self.asm.imul_imm(RCX, Rm::Reg(RCX), 0x0020_4081);
            self.asm.arith_imm(Arith::And, Rm::Reg(RCX), 0x0101_0101);
            self.asm.imul_imm(RCX, Rm::Reg(RCX), 0xff);
            self.asm.store(GE_MASK, RCX);
        }
        if nzcvq {
            for (flag, bit) in [(N, 31), (Z, 30), (C, 29), (V, 28), (SATURATED, 27)] {
                self.asm.bit_test(Rm::Reg(RAX), bit);
                self.asm.setcc(Cond::Below, flag);
            }
        }
    }

    /// Writes the CPSR bits in `masks` and then the flags. The runtime
    /// handles a source that differs from the CPSR in `fixed`, and an
    /// interrupt that this unmasks.
    pub(super) fn write_status(
        &mut self,
        source: Value,
        (nzcvq, ge): (bool, bool),
        (masks, fixed): (u32, u32),
        site: u32,
    ) {
        let service = self.service_stub(site);
        self.bind(service.retry);
        self.asm.mov(RDX, STATUS);
        if fixed != 0 {
            self.load_value(RAX, source);
            self.asm.arith(Arith::Xor, RAX, Rm::Reg(RDX));
            self.asm.test_imm(Rm::Reg(RAX), fixed);
            self.asm.jcc(Cond::NotEqual, service.slow);
        }
        if masks != 0 {
            self.load_value(RAX, source);
            self.asm.arith_imm(Arith::And, Rm::Reg(RAX), masks);
            self.asm.arith_imm(Arith::And, Rm::Reg(RDX), !masks);
            self.asm.arith(Arith::Or, RDX, Rm::Reg(RAX));
            if source.can_clear(masks & (STATUS_I | STATUS_F)) {
                self.asm.mov(RCX, Rm::Reg(RDX));
                self.asm.not(Rm::Reg(RCX));
                self.asm.test(PENDING_INTERRUPTS, RCX);
                self.asm.jcc(Cond::NotEqual, service.slow);
            }
            self.asm.store(STATUS, RDX);
        }
        if nzcvq || ge {
            self.write_flags(source, nzcvq, ge);
        }
        self.bind(service.resume);
    }

    pub(super) fn read_saved_status(&mut self, rd: u8, readable: u32) {
        self.asm.mov(RAX, SAVED_STATUS);
        self.asm.arith_imm(Arith::And, Rm::Reg(RAX), readable);
        self.asm.store(guest(rd), RAX);
    }

    pub(super) fn write_saved_status(&mut self, source: Value, mask: u32) {
        self.load_value(RAX, source);
        if mask != u32::MAX {
            self.asm.mov(RDX, SAVED_STATUS);
            self.asm.arith_imm(Arith::And, Rm::Reg(RAX), mask);
            self.asm.arith_imm(Arith::And, Rm::Reg(RDX), !mask);
            self.asm.arith(Arith::Or, RAX, Rm::Reg(RDX));
        }
        self.asm.store(SAVED_STATUS, RAX);
    }
}
