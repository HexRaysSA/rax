//! Vector registers that the operating system has to make available.
//!
//! CR0.EM, CR0.TS, CR4.OSFXSR, CR4.OSXSAVE and XCR0 decide whether an
//! instruction with vector operands runs, raises #UD or raises #NM (Intel SDM
//! Vol. 2A §§2.4 and 2.8, Vol. 3A tables 14-1, 15-1 and 15-2, Vol. 3B tables 24-4
//! to 24-9). An operating system that switches the registers lazily depends on
//! the #NM.

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::execute::simd::lifted;

const CR0_EM: u64 = 1 << 2;
const CR0_TS: u64 = 1 << 3;
const CR0_NE: u64 = 1 << 5;
const CR4_OSFXSR: u64 = 1 << 9;
const CR4_OSXSAVE: u64 = 1 << 18;
const XCR0_AVX: u64 = 0b110;
const XCR0_AVX512: u64 = 0b1110_0110;
const FSW_ES: u16 = 1 << 7;

const INVALID_OPCODE: u8 = 6;
const DEVICE_NOT_AVAILABLE: u8 = 7;
const FLOATING_POINT_ERROR: u8 = 16;

/// Registers of an instruction, ordered by the state that it needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Registers {
    Mmx,
    /// Both MMX and XMM registers.
    MmxXmm,
    Xmm,
    /// Registers of a VEX or XOP instruction.
    Ymm,
    /// Registers of an EVEX instruction, and opmasks.
    Zmm,
}

/// Registers of the legacy instruction `opcode`. `map` is 1 for 0F, 2 for 0F38
/// and 3 for 0F3A.
///
/// FXSAVE, FXRSTOR and the XSAVE instructions have conditions of their own.
pub(crate) fn legacy_registers(
    map: u8,
    opcode: u8,
    operand_size: bool,
    repeat: Option<u8>,
    modrm: u8,
) -> Option<Registers> {
    let has_prefix = operand_size || repeat.is_some();
    let integer = if has_prefix {
        Registers::Xmm
    } else {
        Registers::Mmx
    };
    let registers = match (map, opcode) {
        // CVTPI2PD from memory has no MMX register.
        (1, 0x2A) if operand_size && modrm < 0xC0 => Registers::Xmm,
        (1, 0x2A | 0x2C | 0x2D) if repeat.is_none() => Registers::MmxXmm,
        (1, 0xD6) if repeat.is_some() => Registers::MmxXmm,
        // EMMS ignores its prefixes.
        (1, 0x77) => Registers::Mmx,
        (1, 0x10..=0x17 | 0x28..=0x2F | 0x50..=0x5F | 0x7C | 0x7D) => Registers::Xmm,
        (1, 0xC2 | 0xC6 | 0xD0 | 0xD6 | 0xE6 | 0xF0) => Registers::Xmm,
        (1, 0x60..=0x76 | 0x7E | 0x7F | 0xC4 | 0xC5 | 0xD1..=0xFE) => integer,
        // EXTRQ and INSERTQ.
        (1, 0x78 | 0x79) if has_prefix => Registers::Xmm,
        // LDMXCSR and STMXCSR, which ignore their prefixes.
        (1, 0xAE) if modrm < 0xC0 && matches!(modrm >> 3 & 7, 2 | 3) => Registers::Xmm,
        (2, 0x00..=0x0B | 0x1C..=0x1E) | (3, 0x0F) => integer,
        (2, 0x10 | 0x14 | 0x15 | 0x17 | 0x20..=0x2B | 0x30..=0x41) => Registers::Xmm,
        (2, 0xC8..=0xCF | 0xDB..=0xDF) => Registers::Xmm,
        (3, 0x08..=0x0E | 0x14..=0x22 | 0x40..=0x44 | 0x60..=0x63) => Registers::Xmm,
        (3, 0xCC..=0xCF | 0xDF) => Registers::Xmm,
        _ => return None,
    };
    Some(registers)
}

/// Registers of the VEX instruction `opcode`. The instructions with general or
/// tile registers have none.
pub(crate) fn vex_registers(map: u8, opcode: u8) -> Option<Registers> {
    match (map, opcode) {
        (1, 0x41..=0x4B | 0x90..=0x99) | (3, 0x30..=0x33) => Some(Registers::Zmm),
        (2, 0x48..=0x4B | 0x5C..=0x5F | 0x6B..=0x6E | 0xE0..=0xFF) | (3, 0xF0) => None,
        (1..=3, _) => Some(Registers::Ymm),
        _ => None,
    }
}

/// Registers of the EVEX instruction `opcode`. The promoted instructions with
/// general or tile registers have none.
pub(crate) fn evex_registers(map: u8, opcode: u8) -> Option<Registers> {
    match (map, opcode) {
        (2, 0x48..=0x4B | 0xE0..=0xFF) | (3, 0xF0) => None,
        (1..=3 | 5 | 6, _) => Some(Registers::Zmm),
        _ => None,
    }
}

/// Registers that the control registers make available to instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Availability {
    /// MMX registers and the x87 stack.
    pub(crate) mmx: bool,
    pub(crate) xmm: bool,
    pub(crate) ymm: bool,
    pub(crate) zmm: bool,
}

impl Availability {
    #[inline]
    pub(crate) fn of(cpu: &X86_64Vcpu) -> Self {
        if !cpu.limits_vectors() {
            return Self {
                mmx: true,
                xmm: true,
                ymm: true,
                zmm: true,
            };
        }
        let has = |registers| cpu.vector_fault(registers).is_none();
        Self {
            // A pending x87 error is not a property of a region.
            mmx: cpu.sregs.cr0 & (CR0_EM | CR0_TS) == 0,
            xmm: has(Registers::Xmm),
            ymm: has(Registers::Ymm),
            zmm: has(Registers::Zmm),
        }
    }

    pub(crate) fn permits(self, registers: Registers) -> bool {
        match registers {
            Registers::Mmx => self.mmx,
            Registers::MmxXmm => self.mmx && self.xmm,
            Registers::Xmm => self.xmm,
            Registers::Ymm => self.ymm,
            Registers::Zmm => self.zmm,
        }
    }
}

impl X86_64Vcpu {
    /// Require that the guest enables vector registers in CR4 and XCR0 before
    /// it uses them, as a processor does. A CPU without this check runs vector
    /// instructions in front of any operating system. CR0.EM and CR0.TS always
    /// apply.
    pub fn set_vector_enable_checks(&mut self, enabled: bool) {
        self.checks_vector_enables = enabled;
    }

    /// The exception of an instruction with `registers` that the control
    /// registers do not make available.
    fn vector_fault(&self, registers: Registers) -> Option<u8> {
        let (cr0, cr4) = (self.sregs.cr0, self.sregs.cr4);
        let is_enabled = |cr4_bit, components| {
            !self.checks_vector_enables
                || (cr4 & cr4_bit != 0 && self.xcr0 & components == components)
        };
        let is_undefined = match registers {
            Registers::Mmx => cr0 & CR0_EM != 0,
            Registers::MmxXmm | Registers::Xmm => cr0 & CR0_EM != 0 || !is_enabled(CR4_OSFXSR, 0),
            Registers::Ymm => !is_enabled(CR4_OSXSAVE, XCR0_AVX),
            Registers::Zmm => !is_enabled(CR4_OSXSAVE, XCR0_AVX512),
        };
        if is_undefined {
            Some(INVALID_OPCODE)
        } else if cr0 & CR0_TS != 0 {
            Some(DEVICE_NOT_AVAILABLE)
        } else if matches!(registers, Registers::Mmx | Registers::MmxXmm)
            && cr0 & CR0_NE != 0
            && self.fpu.status_word & FSW_ES != 0
        {
            Some(FLOATING_POINT_ERROR)
        } else {
            None
        }
    }

    /// Whether some vector instruction raises an exception for its registers.
    #[inline(always)]
    fn limits_vectors(&self) -> bool {
        const ENABLED: u64 = CR4_OSFXSR | CR4_OSXSAVE;
        self.sregs.cr0 & (CR0_EM | CR0_TS) != 0
            || self.fpu.status_word & FSW_ES != 0
            || (self.checks_vector_enables
                && (self.sregs.cr4 & ENABLED != ENABLED || self.xcr0 & XCR0_AVX512 != XCR0_AVX512))
    }

    /// Raise the exception of the instruction in `ctx` for registers that are
    /// not available. Returns `None` if the instruction can execute, and for an
    /// encoding without an instruction, whose handler raises #UD.
    #[inline(always)]
    pub(crate) fn refuse_vector_registers(
        &mut self,
        ctx: &InsnContext,
        registers: impl FnOnce() -> Option<Registers>,
    ) -> Option<Result<Option<VcpuExit>>> {
        if !self.limits_vectors() {
            return None;
        }
        self.raise_vector_fault(ctx, registers()?)
    }

    /// [`Self::refuse_vector_registers`] for a legacy instruction whose ModR/M
    /// byte is next. The handlers of SSE4A check the control registers.
    #[inline(always)]
    pub(crate) fn refuse_legacy_vector_registers(
        &mut self,
        ctx: &InsnContext,
        map: u8,
        opcode: u8,
    ) -> Option<Result<Option<VcpuExit>>> {
        self.refuse_vector_registers(ctx, || {
            if map == 1
                && (matches!(opcode, 0x78 | 0x79) || opcode == 0x2B && ctx.rep_prefix.is_some())
            {
                return None;
            }
            let modrm = ctx.peek_u8().unwrap_or(0);
            legacy_registers(
                map,
                opcode,
                ctx.operand_size_override,
                ctx.rep_prefix,
                modrm,
            )
        })
    }

    #[cold]
    fn raise_vector_fault(
        &mut self,
        ctx: &InsnContext,
        registers: Registers,
    ) -> Option<Result<Option<VcpuExit>>> {
        let vector = self.vector_fault(registers)?;
        if vector != INVALID_OPCODE && !lifted::is_instruction(self, ctx) {
            return None;
        }
        Some(self.inject_exception(vector, None).map(|()| None))
    }
}

#[cfg(test)]
mod tests;
