//! Instructions of 16-bit and 32-bit code that the lifter describes by more
//! operations than this host has registers for: PUSHA, POPA and the adjustments
//! of BCD digits.
//!
//! None of them has an explicit operand, so the emitter recognizes them by their
//! opcode and emits them as a whole.

use crate::ir::SmirBlock;
use crate::ir::ops::OpKind;
use crate::ir::types::MemWidth;
use crate::lower::LowerError;

use super::asm::{Logic, Shift, nzcv_bit};
use super::memory::{HostAddress, Source, access_size};
use super::state::{Auxiliary, CF, PF, Parity, SF, ZF};
use super::system::RSP;
use super::{AF_HOME, PF_HOME, RegionEmitter, S0, S1, S2, unsupported};

const RAX: u8 = 0;

/// Number of registers that PUSHA and POPA transfer, and log2 of it.
const REGISTERS: u32 = 8;
const REGISTERS_SHIFT: u32 = REGISTERS.trailing_zeros();

/// Bits of an offset in a stack with a 16-bit stack pointer.
const STACK16_BITS: u32 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LegacyInstruction {
    /// PUSHA with registers of `1 << size` bytes.
    PushAll { size: u32 },
    /// POPA with registers of `1 << size` bytes.
    PopAll { size: u32 },
    /// DAA, or DAS if `subtracted` is set.
    DecimalAdjust { subtracted: bool },
    /// AAA, or AAS if `subtracted` is set.
    AsciiAdjust { subtracted: bool },
}

impl RegionEmitter<'_> {
    /// The instruction of `block`, if this module emits it.
    pub(super) fn legacy_instruction(&self, block: &SmirBlock) -> Option<LegacyInstruction> {
        if !self.options.mode32 {
            return None;
        }
        let key = (block.id, block.guest_pc);
        let source = self.function.x86_instruction_bytes.get(&key)?;
        let (opcode, prefixes) = source.as_slice().split_last()?;
        // LOCK makes them invalid.
        let is_prefix = |byte: &u8| {
            matches!(
                byte,
                0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x66 | 0x67 | 0xF2 | 0xF3
            )
        };
        if !prefixes.iter().all(is_prefix) {
            return None;
        }
        let size = |width: MemWidth| access_size(width).ok();
        match (opcode, &block.ops.first()?.kind) {
            (0x27 | 0x2F, _) => Some(LegacyInstruction::DecimalAdjust {
                subtracted: *opcode == 0x2F,
            }),
            (0x37 | 0x3F, _) => Some(LegacyInstruction::AsciiAdjust {
                subtracted: *opcode == 0x3F,
            }),
            (0x60, OpKind::Store { width, .. }) => Some(LegacyInstruction::PushAll {
                size: size(*width)?,
            }),
            (0x61, OpKind::Load { width, .. }) => Some(LegacyInstruction::PopAll {
                size: size(*width)?,
            }),
            _ => None,
        }
    }

    pub(super) fn emit_legacy_instruction(
        &mut self,
        instruction: LegacyInstruction,
    ) -> Result<(), LowerError> {
        match instruction {
            LegacyInstruction::PushAll { size } => self.emit_push_all(size),
            LegacyInstruction::PopAll { size } => self.emit_pop_all(size),
            LegacyInstruction::DecimalAdjust { subtracted } => self.emit_decimal_adjust(subtracted),
            LegacyInstruction::AsciiAdjust { subtracted } => {
                self.emit_ascii_adjust(subtracted);
                Ok(())
            }
        }
    }

    /// Host address of the operands of PUSHA or POPA at the stack offset
    /// `lowest`, in a new temporary. The interpreter runs the instruction if they
    /// are not all in one page of the inline TLB. Then nothing can fault after
    /// the first of them.
    fn emit_stack_range(&mut self, lowest: u8, size: u32, write: bool) -> Result<u8, LowerError> {
        if self.function.attrs.x86_stack16 {
            // The offset of each operand wraps on its own.
            let last = (REGISTERS << size) - 1;
            self.asm.add_imm(false, S0, lowest, i64::from(last), S1);
            self.asm.ubfx(false, S0, S0, STACK16_BITS, 1);
            let wraps = self.cold_callout(None);
            self.asm.cbnz(false, S0, wraps);
        }
        let base = self.alloc_temp()?;
        let address = self.stack_address(lowest);
        self.emit_range_address(&address, size + REGISTERS_SHIFT, write, base)?;
        Ok(base)
    }

    /// PUSHA stores EAX first, at the highest address. The numbers of the
    /// registers are in the order of the stores, and ESP has its old value.
    fn emit_push_all(&mut self, size: u32) -> Result<(), LowerError> {
        let bytes = i64::from(1u32 << size);
        let bottom = self.stack_offset(RSP, -i64::from(REGISTERS) * bytes)?;
        let base = self.emit_stack_range(bottom, size, true)?;
        for register in 0..REGISTERS as u8 {
            let slot = i64::from(REGISTERS) - 1 - i64::from(register);
            let host = HostAddress::displaced(base, slot * bytes);
            self.emit_host_store(host, size, Source::Reg(register), None);
        }
        self.set_stack_pointer(bottom);
        self.free_temp(base);
        self.free_temp(bottom);
        Ok(())
    }

    /// POPA loads EDI first, from the lowest address, and skips ESP.
    fn emit_pop_all(&mut self, size: u32) -> Result<(), LowerError> {
        let bytes = i64::from(1u32 << size);
        let offset = self.stack_offset(RSP, 0)?;
        let base = self.emit_stack_range(offset, size, false)?;
        for register in (0..REGISTERS as u8).rev().filter(|&reg| reg != RSP) {
            let slot = i64::from(REGISTERS) - 1 - i64::from(register);
            self.touch(register);
            // A 16-bit register keeps its other bits.
            let target = if size == 1 { S0 } else { register };
            self.emit_range_load(HostAddress::displaced(base, slot * bytes), size, target);
            if target != register {
                self.asm.bfxil(true, register, target, 0, 16);
            }
        }
        self.emit_stack_offset(offset, offset, i64::from(REGISTERS) * bytes);
        self.set_stack_pointer(offset);
        self.free_temp(base);
        self.free_temp(offset);
        Ok(())
    }

    /// AF becomes set if the low digit of AL needs a correction: it is above 9,
    /// or AF was set.
    fn emit_low_digit_test(&mut self) {
        self.settle_auxiliary();
        self.asm.ubfx(false, S0, RAX, 0, 4);
        self.asm.add_imm(false, S0, S0, 6, S1);
        self.asm.orr(false, AF_HOME, AF_HOME, S0);
        self.state.auxiliary = Auxiliary::Home;
        self.insn.auxiliary_defined = true;
    }

    /// DAA and DAS (Intel SDM Vol. 2A). CF becomes set if the high digit needs a
    /// correction, because AL was above 99h or CF was set, and after DAS also if
    /// the correction of the low digit has borrowed. OF is undefined and stays.
    fn emit_decimal_adjust(&mut self, subtracted: bool) -> Result<(), LowerError> {
        let carry = self.alloc_temp()?;
        self.emit_carry_value(carry);
        self.emit_low_digit_test();

        // Bit 8 of AL + 66h is set if AL is above 99h.
        self.asm.ubfx(false, S1, RAX, 0, 8);
        self.asm.add_imm(false, S0, S1, 0x66, S2);
        self.asm
            .logic(false, Logic::Orr, false, S0, S0, carry, Shift::Lsl, 8);
        self.asm.ubfx(false, S2, S0, 8, 1);

        // 3 * 2 for the low and 3 * 32 for the high digit.
        self.asm.ubfx(false, S0, AF_HOME, 4, 1);
        self.asm.addsub(false, false, false, S0, S0, S0, 1);
        self.asm.addsub(false, subtracted, false, S1, S1, S0, 1);
        if subtracted {
            self.asm
                .logic(false, Logic::Orr, false, carry, S2, S1, Shift::Lsr, 31);
        } else {
            self.asm.mov(false, carry, S2);
        }
        self.asm.addsub(false, false, false, S0, S2, S2, 1);
        self.asm.addsub(false, subtracted, false, S1, S1, S0, 5);
        self.asm.ubfx(false, S1, S1, 0, 8);

        // The instruction replaces the parity flag, whatever it follows from.
        self.state.parity = Parity::Home;
        self.asm.bfxil(true, RAX, S1, 0, 8);
        if self.wants(PF) {
            self.asm.mov(false, PF_HOME, S1);
            self.insn.parity_defined = true;
        }
        if self.wants(SF) {
            self.asm.set_flag(nzcv_bit::N, S1, 7, S2);
        }
        if self.wants(ZF) {
            // Only 0 - 1 is negative.
            self.asm.add_imm(false, S0, S1, -1, S2);
            self.set_zf(S0, 31);
        }
        if self.wants(CF) {
            self.set_cf(carry, 0);
        }
        self.free_temp(carry);
        Ok(())
    }

    /// AAA and AAS (Intel SDM Vol. 2A). The other flags are undefined and stay.
    fn emit_ascii_adjust(&mut self, subtracted: bool) {
        /// Six for the digit in AL and one for the digit in AH.
        const CORRECTION: u64 = 0x106;
        /// Everything in AX but the high digit of AL.
        const DIGITS: u64 = 0xFFFF_FF0F;
        self.emit_low_digit_test();
        self.asm.ubfx(false, S0, AF_HOME, 4, 1);
        self.asm.movi(S1, CORRECTION);
        if subtracted {
            self.asm.msub(false, S1, S0, S1, RAX);
        } else {
            self.asm.madd(false, S1, S0, S1, RAX);
        }
        let encoded = self.asm.try_logic_imm(false, Logic::And, S1, S1, DIGITS);
        debug_assert!(encoded);
        self.touch(RAX);
        self.asm.bfxil(true, RAX, S1, 0, 16);
        if self.wants(CF) {
            self.set_cf(S0, 0);
        }
    }
}
