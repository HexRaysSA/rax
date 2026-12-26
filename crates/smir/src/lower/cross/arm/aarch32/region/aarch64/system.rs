//! Transfers of the CPSR and the SPSR.

use super::super::op::Value;
use super::super::{STATUS_F, STATUS_I};
use super::asm::{LogicalImmediate, Multiply};
use super::{Emitter, Reg, STATE, Shift, Shifted, System, T0, T1, T2, T3, Transfer, ZR};
use crate::abi::aarch32::region::A32NativeState;

impl Emitter {
    /// MRS of the CPSR in A32 or T32 state outside an IT block.
    pub(super) fn read_status(&mut self, rd: Reg) {
        self.asm.mrs(T0, System::Nzcv);
        self.asm
            .transfer(Transfer::Ldr, T1, STATE, A32NativeState::STATUS_OFFSET);
        self.asm.rrr(Shifted::Orr, T0, T0, T1);
        self.asm
            .transfer(Transfer::Ldr, T1, STATE, A32NativeState::SATURATED_OFFSET);
        self.asm.shifted(Shifted::Orr, T0, T0, T1, Shift::Lsl, 27);
        // The top bit of each byte of the mask is one GE flag; gather them
        // with a multiply into bits 31:28.
        self.asm
            .transfer(Transfer::Ldr, T1, STATE, A32NativeState::GE_MASK_OFFSET);
        self.logical_constant(LogicalImmediate::And, T1, T1, 0x0101_0101);
        self.asm.constant(T2, 0x1020_4080);
        self.asm.multiply(Multiply::Madd, T1, T1, T2, ZR);
        self.asm.ubfx(T1, T1, 28, 4);
        self.asm.shifted(Shifted::Orr, rd, T0, T1, Shift::Lsl, 16);
    }

    pub(super) fn write_flags(&mut self, source: Value, nzcvq: bool, ge: bool) {
        let source = self.read(source, T1);
        if ge {
            // Spread bits 19:16 to the low bit of each byte, then to all
            // bits of the byte.
            self.asm.ubfx(T0, source, 16, 4);
            self.asm.constant(T2, 0x0020_4081);
            self.asm.multiply(Multiply::Madd, T0, T0, T2, ZR);
            self.logical_constant(LogicalImmediate::And, T0, T0, 0x0101_0101);
            self.expand_byte_mask(T0, T2);
            self.asm
                .transfer(Transfer::Str, T0, STATE, A32NativeState::GE_MASK_OFFSET);
        }
        if nzcvq {
            self.asm.ubfx(T0, source, 27, 1);
            self.asm
                .transfer(Transfer::Str, T0, STATE, A32NativeState::SATURATED_OFFSET);
            // MSR ignores the bits below NZCV.
            self.asm.msr(System::Nzcv, source);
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
