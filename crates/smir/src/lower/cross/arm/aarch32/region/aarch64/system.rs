//! Transfers of the CPSR, the SPSR and the registers of the CPU that only the
//! runtime knows.

use super::super::op::{SystemValue, Value};
use super::super::{STATUS_F, STATUS_I};
use super::asm::{LogicalImmediate, Multiply};
use super::{Assembler, Emitter, Reg, STATE, Shift, Shifted, System, T0, T1, T2, T3, Transfer, ZR};
use crate::abi::aarch32::region::A32NativeState;

/// Collects the CPSR, except for the T bit and the state of an IT block. Uses
/// `scratch`.
pub(super) fn read_status(asm: &mut Assembler, rd: Reg, scratch: [Reg; 3]) {
    let [status, field, factor] = scratch;
    asm.mrs(status, System::Nzcv);
    asm.transfer(Transfer::Ldr, field, STATE, A32NativeState::STATUS_OFFSET);
    asm.rrr(Shifted::Orr, status, status, field);
    asm.transfer(
        Transfer::Ldr,
        field,
        STATE,
        A32NativeState::SATURATED_OFFSET,
    );
    asm.shifted(Shifted::Orr, status, status, field, Shift::Lsl, 27);
    // The top bit of each byte of the mask is one GE flag; gather them with a
    // multiply into bits 31:28.
    asm.transfer(Transfer::Ldr, field, STATE, A32NativeState::GE_MASK_OFFSET);
    asm.logical_constant(LogicalImmediate::And, field, field, 0x0101_0101);
    asm.constant(factor, 0x1020_4080);
    asm.multiply(Multiply::Madd, field, field, factor, ZR);
    asm.ubfx(field, field, 28, 4);
    asm.shifted(Shifted::Orr, rd, status, field, Shift::Lsl, 16);
}

/// Sets NZCVQ and GE from the CPSR bits in `source`. Uses `scratch`.
pub(super) fn write_flags(
    asm: &mut Assembler,
    source: Reg,
    scratch: [Reg; 2],
    nzcvq: bool,
    ge: bool,
) {
    let [field, factor] = scratch;
    if ge {
        // Spread bits 19:16 to the low bit of each byte, then to all bits of
        // the byte.
        asm.ubfx(field, source, 16, 4);
        asm.constant(factor, 0x0020_4081);
        asm.multiply(Multiply::Madd, field, field, factor, ZR);
        asm.logical_constant(LogicalImmediate::And, field, field, 0x0101_0101);
        asm.expand_byte_mask(field, factor);
        asm.transfer(Transfer::Str, field, STATE, A32NativeState::GE_MASK_OFFSET);
    }
    if nzcvq {
        asm.ubfx(field, source, 27, 1);
        asm.transfer(
            Transfer::Str,
            field,
            STATE,
            A32NativeState::SATURATED_OFFSET,
        );
        // MSR ignores the bits below NZCV.
        asm.msr(System::Nzcv, source);
    }
}

impl Emitter {
    /// MRS of the CPSR.
    pub(super) fn read_status(&mut self, rd: Reg) {
        read_status(&mut self.asm, rd, [T0, T1, T2]);
    }

    pub(super) fn write_flags(&mut self, source: Value, nzcvq: bool, ge: bool) {
        let source = self.read(source, T1);
        write_flags(&mut self.asm, source, [T0, T2], nzcvq, ge);
    }

    /// MRC and VMRS of a register that the CPU has or whose value is known.
    pub(super) fn read_system_register(&mut self, rd: Option<Reg>, source: SystemValue) {
        let value = rd.unwrap_or(T0);
        match source {
            SystemValue::Constant(constant) => self.asm.constant(value, constant),
            SystemValue::Register { offset, mask, ones } => {
                self.asm
                    .transfer(Transfer::LdrX, T0, STATE, A32NativeState::CPU_OFFSET);
                self.asm.transfer(Transfer::Ldr, value, T0, offset);
                if mask != u32::MAX {
                    self.masked(value, value, mask);
                }
                if ones != 0 {
                    self.asm.constant(T1, ones);
                    self.asm.rrr(Shifted::Orr, value, value, T1);
                }
            }
        }
        if rd.is_none() {
            self.asm.msr(System::Nzcv, value);
        }
    }

    /// MCR of the bits in `mask` to the word at `offset` in the CPU.
    pub(super) fn write_system_register(&mut self, rt: Reg, offset: u32, mask: u32) {
        self.masked(T0, rt, mask);
        self.asm
            .transfer(Transfer::LdrX, T1, STATE, A32NativeState::CPU_OFFSET);
        self.asm.transfer(Transfer::Str, T0, T1, offset);
    }

    /// Calls the runtime for the site if an MCR changes the word at `offset` in
    /// the CPU. It takes the bits of `rt` in `mask`, has those in `ones` and
    /// keeps those in `kept`.
    pub(super) fn keep_system_register(
        &mut self,
        rt: Reg,
        offset: u32,
        (mask, ones, kept): (u32, u32, u32),
        site: u32,
    ) {
        let service = self.service_stub(site);
        self.bind_service(service.retry);
        self.masked(T0, rt, mask);
        if ones != 0 {
            self.asm.constant(T1, ones);
            self.asm.rrr(Shifted::Orr, T0, T0, T1);
        }
        self.asm
            .transfer(Transfer::LdrX, T1, STATE, A32NativeState::CPU_OFFSET);
        self.asm.transfer(Transfer::Ldr, T1, T1, offset);
        self.asm.rrr(Shifted::Eor, T0, T0, T1);
        self.masked(T0, T0, !kept);
        self.asm.cbnz(T0, service.slow);
        self.bind_service(service.resume);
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
        self.bind_service(service.retry);
        let register = self.read(source, T1);
        self.asm
            .transfer(Transfer::Ldr, T0, STATE, A32NativeState::STATUS_OFFSET);
        if fixed != 0 {
            self.asm.rrr(Shifted::Eor, T3, register, T0);
            self.asm.constant(T2, fixed);
            self.asm.rrr(Shifted::And, T3, T3, T2);
            self.asm.cbnz(T3, service.slow);
        }
        if masks != 0 {
            self.asm.constant(T2, masks);
            self.asm.rrr(Shifted::And, T3, register, T2);
            self.asm.rrr(Shifted::Bic, T0, T0, T2);
            self.asm.rrr(Shifted::Orr, T0, T0, T3);
            if source.can_clear(masks & (STATUS_I | STATUS_F)) {
                self.asm.transfer(
                    Transfer::Ldr,
                    T2,
                    STATE,
                    A32NativeState::PENDING_INTERRUPTS_OFFSET,
                );
                self.asm.rrr(Shifted::Bic, T2, T2, T0);
                self.asm.cbnz(T2, service.slow);
            }
            self.asm
                .transfer(Transfer::Str, T0, STATE, A32NativeState::STATUS_OFFSET);
        }
        self.write_flags(source, nzcvq, ge);
        self.bind_service(service.resume);
    }

    pub(super) fn read_saved_status(&mut self, rd: Reg, readable: u32) {
        self.asm.transfer(
            Transfer::Ldr,
            rd,
            STATE,
            A32NativeState::SAVED_STATUS_OFFSET,
        );
        if readable != u32::MAX {
            self.asm.constant(T0, readable);
            self.asm.rrr(Shifted::And, rd, rd, T0);
        }
    }

    pub(super) fn write_saved_status(&mut self, source: Value, mask: u32) {
        let mut result = self.read(source, T1);
        if mask != u32::MAX {
            self.asm.transfer(
                Transfer::Ldr,
                T0,
                STATE,
                A32NativeState::SAVED_STATUS_OFFSET,
            );
            self.asm.constant(T2, mask);
            self.asm.rrr(Shifted::And, T3, result, T2);
            self.asm.rrr(Shifted::Bic, T0, T0, T2);
            self.asm.rrr(Shifted::Orr, T0, T0, T3);
            result = T0;
        }
        self.asm.transfer(
            Transfer::Str,
            result,
            STATE,
            A32NativeState::SAVED_STATUS_OFFSET,
        );
    }
}
