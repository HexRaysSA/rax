use super::*;

impl X86_64Vcpu {
    #[inline(always)]
    pub(in crate::isa::x86_64) fn get_reg(&self, reg: u8, size: u8) -> u64 {
        // Branchless GPR read: index the precomputed field-offset table (which
        // respects the actual struct layout via `offset_of!`, so it is sound for
        // any `repr`) instead of a 32-arm match that the profiler showed as a
        // hot jump table inside every ALU handler.
        let off = GPR_OFFSETS[(reg & 0x1F) as usize];
        // SAFETY: `off` is the real byte offset of a `u64` GPR field within
        // `Registers`; the struct and each `u64` field are 8-byte aligned, so
        // the access is in-bounds and aligned. `&self.regs` is a valid base.
        let val =
            unsafe { *((&self.regs as *const Registers as *const u8).add(off) as *const u64) };
        match size {
            1 => val & 0xFF,
            2 => val & 0xFFFF,
            4 => val & 0xFFFF_FFFF,
            _ => val,
        }
    }

    /// Set an 8-bit register value, correctly handling AH/CH/DH/BH when no REX prefix
    #[inline(always)]
    pub(in crate::isa::x86_64) fn set_reg8(&mut self, reg: u8, value: u64, has_rex: bool) {
        // In 64-bit mode, without REX prefix, reg 4-7 are AH/CH/DH/BH
        // With REX prefix, reg 4-7 are SPL/BPL/SIL/DIL
        if !has_rex {
            match reg & 0x07 {
                4 => {
                    self.regs.rax = (self.regs.rax & !0xFF00) | ((value & 0xFF) << 8);
                    return;
                }
                5 => {
                    self.regs.rcx = (self.regs.rcx & !0xFF00) | ((value & 0xFF) << 8);
                    return;
                }
                6 => {
                    self.regs.rdx = (self.regs.rdx & !0xFF00) | ((value & 0xFF) << 8);
                    return;
                }
                7 => {
                    self.regs.rbx = (self.regs.rbx & !0xFF00) | ((value & 0xFF) << 8);
                    return;
                }
                _ => {}
            }
        }
        self.set_reg(reg, value, 1);
    }

    /// Get an 8-bit register value, correctly handling AH/CH/DH/BH when no REX prefix
    #[inline(always)]
    pub(in crate::isa::x86_64) fn get_reg8(&self, reg: u8, has_rex: bool) -> u64 {
        // In 64-bit mode, without REX prefix, reg 4-7 are AH/CH/DH/BH
        // With REX prefix, reg 4-7 are SPL/BPL/SIL/DIL
        if !has_rex {
            match reg & 0x07 {
                4 => return (self.regs.rax >> 8) & 0xFF,
                5 => return (self.regs.rcx >> 8) & 0xFF,
                6 => return (self.regs.rdx >> 8) & 0xFF,
                7 => return (self.regs.rbx >> 8) & 0xFF,
                _ => {}
            }
        }
        self.get_reg(reg, 1)
    }

    #[inline(always)]
    pub(in crate::isa::x86_64) fn set_reg(&mut self, reg: u8, value: u64, size: u8) {
        // Branchless GPR write via the `offset_of!` table (see GPR_OFFSETS /
        // get_reg). Partial-width semantics are preserved exactly: 8/16-bit
        // writes merge into the low bits, 32-bit writes zero-extend, 64-bit
        // writes replace the register.
        let off = GPR_OFFSETS[(reg & 0x1F) as usize];
        // SAFETY: `off` is the real byte offset of a `u64` GPR field within
        // `Registers`; the field is 8-byte aligned and in-bounds, and `&mut
        // self.regs` grants exclusive access for the duration of the write.
        let reg_ref =
            unsafe { &mut *((&mut self.regs as *mut Registers as *mut u8).add(off) as *mut u64) };
        match size {
            1 => *reg_ref = (*reg_ref & !0xFF) | (value & 0xFF),
            2 => *reg_ref = (*reg_ref & !0xFFFF) | (value & 0xFFFF),
            4 => *reg_ref = value & 0xFFFF_FFFF, // 32-bit ops zero-extend
            8 => *reg_ref = value,
            _ => {}
        }
    }
}
