//! Current privilege level and virtual-8086 mode.
//!
//! The segment registers alone tell the privilege level, so that the memory
//! system needs no other state. In real mode and in virtual-8086 mode a selector
//! is a paragraph number without a privilege level. The hidden part of CS has the
//! type of a data segment there, and its DPL is the privilege level: 0 in real
//! mode and 3 in virtual-8086 mode (Intel SDM 086 Vol. 3C, 28.3.1.2, "Checks on
//! Guest Segment Registers").

use std::borrow::Cow;

use rax_state::snapshot::SystemRegisters;

use crate::cpu::X86_64Vcpu;
use crate::flags;

/// Type of CS in real mode and in virtual-8086 mode: accessed, writable data.
/// Protected mode has only code segments in CS.
const REAL_MODE_CODE_TYPE: u8 = 0x3;

const CR0_PE: u64 = 1 << 0;
pub(crate) const CR0_AM: u64 = 1 << 18;

/// Current privilege level. The value has no meaning without CR0.PE.
#[inline(always)]
pub(crate) fn cpl(sregs: &SystemRegisters) -> u8 {
    if sregs.cs.type_ == REAL_MODE_CODE_TYPE {
        sregs.cs.dpl
    } else {
        (sregs.cs.selector & 3) as u8
    }
}

/// Whether the CPU runs at CPL 3.
#[inline(always)]
pub(crate) fn is_user(sregs: &SystemRegisters) -> bool {
    cpl(sregs) == 3
}

/// Whether EFLAGS.AC turns on alignment checks: CR0.AM is set and the CPU runs at
/// CPL 3 (Intel SDM 086 Vol. 3A, 7.15, "Interrupt 17--Alignment Check Exception
/// (#AC)").
#[inline(always)]
pub(crate) fn checks_alignment(sregs: &SystemRegisters) -> bool {
    const REQUIRED: u64 = CR0_AM | CR0_PE;
    sregs.cr0 & REQUIRED == REQUIRED && is_user(sregs)
}

/// Give `sregs` the privilege level `level`, for an access that does not use the
/// one of the running code.
#[inline]
pub(crate) fn set_cpl(sregs: &mut SystemRegisters, level: u8) {
    sregs.cs.selector = (sregs.cs.selector & !3) | u16::from(level);
    if sregs.cs.type_ == REAL_MODE_CODE_TYPE {
        sregs.cs.dpl = level;
    }
}

/// `sregs` for an implicit access of the processor to a system structure, which
/// has supervisor privilege at every CPL. This is a copy unless the CPL is 0. A
/// caller with several accesses passes one copy to all of them.
#[inline]
pub(crate) fn supervisor(sregs: &SystemRegisters) -> Cow<'_, SystemRegisters> {
    if cpl(sregs) == 0 {
        return Cow::Borrowed(sregs);
    }
    let mut sregs = sregs.clone();
    set_cpl(&mut sregs, 0);
    Cow::Owned(sregs)
}

impl X86_64Vcpu {
    /// Whether the CPU is in virtual-8086 mode (CR0.PE = 1 and RFLAGS.VM = 1).
    #[inline(always)]
    pub(crate) fn in_virtual_8086_mode(&self) -> bool {
        self.regs.rflags & flags::bits::VM != 0 && self.sregs.cr0 & CR0_PE != 0
    }

    /// Whether a selector is a paragraph number and names no descriptor: real
    /// mode and virtual-8086 mode.
    #[inline(always)]
    pub(crate) fn has_real_mode_segments(&self) -> bool {
        self.sregs.cr0 & CR0_PE == 0 || self.regs.rflags & flags::bits::VM != 0
    }

    /// Whether the VEX and EVEX prefixes exist. Every instruction with one raises
    /// #UD in real mode and in virtual-8086 mode (Intel SDM 086 Vol. 2A, Tables
    /// 2-18 and 2-46 and the tables of the other exception classes).
    #[inline(always)]
    pub(crate) fn has_vector_prefixes(&self) -> bool {
        self.sregs.cs.l || !self.has_real_mode_segments()
    }

    /// Current privilege level: 0 in real mode and 3 in virtual-8086 mode.
    #[inline(always)]
    pub(crate) fn cpl(&self) -> u8 {
        if self.sregs.cr0 & CR0_PE == 0 {
            0
        } else if self.regs.rflags & flags::bits::VM != 0 {
            3
        } else {
            cpl(&self.sregs)
        }
    }

    /// Whether an unaligned data access raises #AC.
    #[inline(always)]
    pub(crate) fn alignment_checks_enabled(&self) -> bool {
        self.regs.rflags & flags::bits::AC != 0 && checks_alignment(&self.sregs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_model_x86_64::system::descriptor::x86_real_mode_segment;

    #[test]
    fn the_code_segment_tells_the_privilege_level() {
        let mut sregs = SystemRegisters::default();
        sregs.cs.type_ = 0xB;
        for level in 0..4 {
            sregs.cs.selector = 0x18 | u16::from(level);
            assert_eq!(cpl(&sregs), level);
            assert_eq!(cpl(&supervisor(&sregs)), 0);
        }
        // The low bits of a paragraph number are no privilege level.
        for selector in [0x1000, 0x1001, 0x1002, 0x1003] {
            sregs.cs = x86_real_mode_segment(selector, false);
            assert_eq!(cpl(&sregs), 0, "{selector:#x} in real mode");
            sregs.cs = x86_real_mode_segment(selector, true);
            assert_eq!(cpl(&sregs), 3, "{selector:#x} in virtual-8086 mode");
            assert_eq!(cpl(&supervisor(&sregs)), 0);
        }
    }
}
