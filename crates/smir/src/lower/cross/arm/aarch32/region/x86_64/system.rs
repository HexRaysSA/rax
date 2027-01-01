//! Transfers of the CPSR, the SPSR and the registers of the CPU that only the
//! runtime knows.

use super::super::emit::HostEmitter;
use super::super::op::{SystemValue, Value};
use super::super::{STATUS_F, STATUS_I};
use super::asm::mem;
use super::{
    Arith, Assembler, C, Cond, Emitter, GE_MASK, N, RAX, RCX, RDX, Reg, Rm, SATURATED, ShiftOp, V,
    Z, state,
};
use crate::abi::aarch32::region::A32NativeState;

const STATUS: Rm = state(A32NativeState::STATUS_OFFSET);
const SAVED_STATUS: Rm = state(A32NativeState::SAVED_STATUS_OFFSET);
const PENDING_INTERRUPTS: Rm = state(A32NativeState::PENDING_INTERRUPTS_OFFSET);
/// The flags in the state and their bits in the CPSR.
const FLAGS: [(Rm, u8); 5] = [(N, 31), (Z, 30), (C, 29), (V, 28), (SATURATED, 27)];

/// Collects the CPSR, except for the T bit and the state of an IT block. Uses
/// ECX.
pub(super) fn read_status(asm: &mut Assembler, rd: Reg) {
    asm.mov(rd, STATUS);
    for (flag, bit) in FLAGS {
        asm.zero_extend_8(RCX, flag);
        asm.shift_imm(ShiftOp::Shl, Rm::Reg(RCX), bit);
        asm.arith(Arith::Or, rd, Rm::Reg(RCX));
    }
    // Gather the low bit of each byte of the mask in bits 31:28.
    asm.mov(RCX, GE_MASK);
    asm.arith_imm(Arith::And, Rm::Reg(RCX), 0x0101_0101);
    asm.imul_imm(RCX, Rm::Reg(RCX), 0x1020_4080);
    asm.shift_imm(ShiftOp::Shr, Rm::Reg(RCX), 28);
    asm.shift_imm(ShiftOp::Shl, Rm::Reg(RCX), 16);
    asm.arith(Arith::Or, rd, Rm::Reg(RCX));
}

/// Sets NZCVQ and GE from the CPSR bits in `source`. Uses ECX.
pub(super) fn write_flags(asm: &mut Assembler, source: Reg, nzcvq: bool, ge: bool) {
    if ge {
        // Spread bits 19:16 to the low bit of each byte, then to all bits of
        // the byte.
        asm.mov(RCX, Rm::Reg(source));
        asm.shift_imm(ShiftOp::Shr, Rm::Reg(RCX), 16);
        asm.arith_imm(Arith::And, Rm::Reg(RCX), 15);
        asm.imul_imm(RCX, Rm::Reg(RCX), 0x0020_4081);
        asm.arith_imm(Arith::And, Rm::Reg(RCX), 0x0101_0101);
        asm.imul_imm(RCX, Rm::Reg(RCX), 0xff);
        asm.store(GE_MASK, RCX);
    }
    if nzcvq {
        for (flag, bit) in FLAGS {
            asm.bit_test(Rm::Reg(source), bit);
            asm.setcc(Cond::Below, flag);
        }
    }
}

impl Emitter {
    /// MRS of the CPSR.
    pub(super) fn read_status(&mut self, rd: u8) {
        read_status(&mut self.asm, RAX);
        self.asm.store(self.guest(rd), RAX);
    }

    pub(super) fn write_flags(&mut self, source: Value, nzcvq: bool, ge: bool) {
        self.load_value(RAX, source);
        write_flags(&mut self.asm, RAX, nzcvq, ge);
    }

    /// MRC and VMRS of a register that the CPU has or whose value is known.
    pub(super) fn read_system_register(&mut self, rd: Option<u8>, source: SystemValue) {
        match source {
            SystemValue::Constant(constant) => self.asm.mov_imm(Rm::Reg(RAX), constant),
            SystemValue::Register { offset, mask, ones } => {
                self.asm.mov_64(RAX, state(A32NativeState::CPU_OFFSET));
                self.asm.mov(RAX, mem(RAX, offset));
                if mask != u32::MAX {
                    self.asm.arith_imm(Arith::And, Rm::Reg(RAX), mask);
                }
                if ones != 0 {
                    self.asm.arith_imm(Arith::Or, Rm::Reg(RAX), ones);
                }
            }
        }
        if let Some(rd) = rd {
            self.asm.store(self.guest(rd), RAX);
            return;
        }
        for (flag, bit) in &FLAGS[..4] {
            self.asm.bit_test(Rm::Reg(RAX), *bit);
            self.asm.setcc(Cond::Below, *flag);
        }
    }

    /// MCR of the bits in `mask` to the word at `offset` in the CPU.
    pub(super) fn write_system_register(&mut self, rt: u8, offset: u32, mask: u32) {
        self.asm.mov(RAX, self.guest(rt));
        if mask != u32::MAX {
            self.asm.arith_imm(Arith::And, Rm::Reg(RAX), mask);
        }
        self.asm.mov_64(RCX, state(A32NativeState::CPU_OFFSET));
        self.asm.store(mem(RCX, offset), RAX);
    }

    /// Calls the runtime for the site if an MCR changes the word at `offset` in
    /// the CPU. It takes the bits of `rt` in `mask`, has those in `ones` and
    /// keeps those in `kept`.
    pub(super) fn keep_system_register(
        &mut self,
        rt: u8,
        offset: u32,
        (mask, ones, kept): (u32, u32, u32),
        site: u32,
    ) {
        let service = self.service_stub(site);
        self.bind(service.retry);
        self.asm.mov(RAX, self.guest(rt));
        self.asm.arith_imm(Arith::And, Rm::Reg(RAX), mask);
        self.asm.arith_imm(Arith::Or, Rm::Reg(RAX), ones);
        self.asm.mov_64(RCX, state(A32NativeState::CPU_OFFSET));
        self.asm.arith(Arith::Xor, RAX, mem(RCX, offset));
        self.asm.test_imm(Rm::Reg(RAX), !kept);
        self.asm.jcc(Cond::NotEqual, service.slow);
        self.bind(service.resume);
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
        self.asm.store(self.guest(rd), RAX);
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
