//! Instruction fetch, translated data accesses and address tagging.

use crate::aarch64::cpu::AArch64Cpu;
use crate::aarch64::memory::mmu::AddressDescriptor;
use rax_model_arm::common::cpu::{ArmError, MemoryFaultInfo, MemoryFaultType};

/// Bits [63:56] of an address: the tag top-byte-ignore leaves out of
/// translation.
const TOP_BYTE: u64 = 0xFF00_0000_0000_0000;

impl AArch64Cpu {
    // =========================================================================
    // Memory Access
    // =========================================================================

    /// Fetch an aligned A64 instruction independently of data byte order.
    pub(crate) fn read_instruction_word(&self, va: u64) -> Result<u32, ArmError> {
        self.read_instruction_word_with_pa(va).map(|(word, _)| word)
    }

    pub(in crate::aarch64) fn read_instruction_word_with_pa(
        &self,
        va: u64,
    ) -> Result<(u32, u64), ArmError> {
        let pa = self.translate_address(va, false, true)?;
        let word = self.memory.fetch_u32(pa).map_err(|error| {
            self.physical_memory_error(
                error,
                va,
                pa,
                4,
                rax_model_arm::common::cpu::AccessType::InstructionFetch,
            )
        })?;
        Ok((word, pa))
    }

    /// Read byte from memory (with MMU translation).
    pub fn mem_read_u8(&self, va: u64) -> Result<u8, ArmError> {
        self.read_data_value(va, 1, self.current_el > 0)
            .map(|value| value as u8)
    }

    /// Read halfword from memory.
    pub fn mem_read_u16(&self, va: u64) -> Result<u16, ArmError> {
        self.read_data_value(va, 2, self.current_el > 0)
            .map(|value| value as u16)
    }

    /// Read word from memory.
    pub fn mem_read_u32(&self, va: u64) -> Result<u32, ArmError> {
        self.read_data_value(va, 4, self.current_el > 0)
            .map(|value| value as u32)
    }

    /// Read doubleword from memory.
    pub fn mem_read_u64(&self, va: u64) -> Result<u64, ArmError> {
        self.read_data_value(va, 8, self.current_el > 0)
    }

    /// Write byte to memory.
    pub fn mem_write_u8(&mut self, va: u64, value: u8) -> Result<(), ArmError> {
        self.write_data_value(va, value as u64, 1, self.current_el > 0)
    }

    /// Write halfword to memory.
    pub fn mem_write_u16(&mut self, va: u64, value: u16) -> Result<(), ArmError> {
        self.write_data_value(va, value as u64, 2, self.current_el > 0)
    }

    /// Write word to memory.
    pub fn mem_write_u32(&mut self, va: u64, value: u32) -> Result<(), ArmError> {
        self.write_data_value(va, value as u64, 4, self.current_el > 0)
    }

    /// Write doubleword to memory.
    pub fn mem_write_u64(&mut self, va: u64, value: u64) -> Result<(), ArmError> {
        self.write_data_value(va, value, 8, self.current_el > 0)
    }

    /// Translate virtual address to physical address, using the privilege level
    /// implied by the current EL (EL0 ⇒ unprivileged, EL1+ ⇒ privileged).
    pub(crate) fn translate_address(
        &self,
        va: u64,
        is_write: bool,
        is_execute: bool,
    ) -> Result<u64, ArmError> {
        self.translate_address_at(va, is_write, is_execute, self.current_el > 0)
    }

    /// Translate as an unprivileged access. PSTATE.UAO lets EL1+ unprivileged
    /// load/store instructions use privileged permissions instead.
    /// Used by LDTR/STTR and the FEAT_LRCPC3 unprivileged pairs
    /// LDTP/STTP/LDTNP/STTNP. (#39)
    pub(crate) fn translate_address_unprivileged(
        &self,
        va: u64,
        is_write: bool,
        is_execute: bool,
    ) -> Result<u64, ArmError> {
        self.translate_address_at(
            va,
            is_write,
            is_execute,
            self.current_el > 0 && self.uao && self.has_uao_ext(),
        )
    }

    /// Whether the top byte of `va` takes no part in a data access in the
    /// translation regime of `el` (`AddrTop` returning 55; `EffectiveTBI`
    /// with `IsInstr` false, `docs/architecture/arm/asl/arm_defs.asl`): the
    /// regime's `TCR_ELx.TBI` for `va`'s half (TBI0 or TBI1 by bit 55 where
    /// the regime has two halves). `TBID` narrows TBI to data accesses, so
    /// it does not matter for this data-address query.
    pub(crate) fn top_byte_ignored(&self, va: u64, el: u8) -> bool {
        let mut controls = self.pauth_controls();
        controls.current_el = el;
        controls.top_byte_ignored(va, true)
    }

    /// The address a data access to `va` translates: with top-byte-ignore
    /// in effect, bits [63:56] follow the regime's sign/zero extension, and
    /// the original tag is kept for
    /// [`Self::retag_fault_address`].
    fn data_address(&self, va: u64) -> u64 {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.top_byte_ignored(va, self.current_el) {
            self.tbi_tag.store(0, Relaxed);
            return va;
        }
        self.tbi_tag.store((va & TOP_BYTE) | 1, Relaxed);
        self.pauth_controls().effective_address(va, true)
    }

    /// The address a data access to `va` in the translation regime of `el`
    /// translates, without remembering the tag.
    pub(crate) fn effective_data_address(&self, va: u64, el: u8) -> u64 {
        let mut controls = self.pauth_controls();
        controls.current_el = el;
        controls.effective_address(va, true)
    }

    /// Restores the tag of a data address whose top byte translation
    /// ignored to the address its fault reports: `FAR_ELx` holds the
    /// address as the instruction formed it.
    pub(crate) fn retag_fault_address(&self, info: &mut MemoryFaultInfo) {
        use rax_model_arm::common::cpu::AccessType;
        let tag = self.tbi_tag.load(std::sync::atomic::Ordering::Relaxed);
        if tag != 0 && info.access != AccessType::InstructionFetch {
            info.address = (info.address & !TOP_BYTE) | (tag & TOP_BYTE);
        }
    }

    pub(crate) fn translate_address_at(
        &self,
        va: u64,
        is_write: bool,
        is_execute: bool,
        privileged: bool,
    ) -> Result<u64, ArmError> {
        self.translate_address_span(va, is_write, is_execute, privileged)
            .map(|(descriptor, _)| {
                if is_execute {
                    self.instruction_guarded
                        .store(descriptor.gp, std::sync::atomic::Ordering::Relaxed);
                }
                descriptor.pa
            })
    }

    pub(in crate::aarch64) fn translate_address_span(
        &self,
        va: u64,
        is_write: bool,
        is_execute: bool,
        privileged: bool,
    ) -> Result<(AddressDescriptor, u64), ArmError> {
        // Check alignment for execute
        let instruction_mask = if self.aarch32.is_some_and(|state| state.t) {
            1
        } else {
            3
        };
        if is_execute && (va & instruction_mask) != 0 {
            return Err(ArmError::MemoryError(MemoryFaultInfo {
                address: va,
                access: if is_write {
                    rax_model_arm::common::cpu::AccessType::Write
                } else if is_execute {
                    rax_model_arm::common::cpu::AccessType::InstructionFetch
                } else {
                    rax_model_arm::common::cpu::AccessType::Read
                },
                fault_type: MemoryFaultType::Alignment,
                stage2: false,
            }));
        }

        let controls = self.pauth_controls();
        let va = if is_execute {
            controls.branch_address(va)
        } else {
            self.data_address(va)
        };
        // Single-range EL2/EL3 regimes have no sign-extended TTBR1 range.
        // Validate before the generic two-range walker can select TTBR1.
        if self.mmu.is_enabled()
            && !controls.two_ranges()
            && va >> (64 - self.mmu.config().t0sz) != 0
        {
            // The fault precedes the walk. An earlier one may have left a level.
            self.last_fault_level
                .store(0, std::sync::atomic::Ordering::Relaxed);
            return Err(ArmError::MemoryError(MemoryFaultInfo {
                address: va,
                access: if is_execute {
                    rax_model_arm::common::cpu::AccessType::InstructionFetch
                } else if is_write {
                    rax_model_arm::common::cpu::AccessType::Write
                } else {
                    rax_model_arm::common::cpu::AccessType::Read
                },
                fault_type: MemoryFaultType::AddressSize,
                stage2: false,
            }));
        }

        // Use MMU if enabled
        match self.mmu.translate_with_span(
            va,
            self.memory.as_ref(),
            is_write,
            is_execute,
            privileged,
            self.current_el,
        ) {
            Ok(mapping) => Ok(mapping),
            Err(fault) => {
                let access = if is_execute {
                    rax_model_arm::common::cpu::AccessType::InstructionFetch
                } else if is_write {
                    rax_model_arm::common::cpu::AccessType::Write
                } else {
                    rax_model_arm::common::cpu::AccessType::Read
                };
                Err(self.translation_fault_to_error(fault, access))
            }
        }
    }

    /// Read a doubleword through unprivileged access translation. See
    /// [`Self::translate_address_unprivileged`]. (#39)
    pub(crate) fn mem_read_u64_unprivileged(&self, va: u64) -> Result<u64, ArmError> {
        self.read_data_value(va, 8, self.current_el > 0 && self.uao && self.has_uao_ext())
    }

    pub(crate) fn mem_read_u8_unprivileged(&self, va: u64) -> Result<u8, ArmError> {
        self.read_data_value(va, 1, self.current_el > 0 && self.uao && self.has_uao_ext())
            .map(|value| value as u8)
    }

    pub(crate) fn mem_read_u16_unprivileged(&self, va: u64) -> Result<u16, ArmError> {
        self.read_data_value(va, 2, self.current_el > 0 && self.uao && self.has_uao_ext())
            .map(|value| value as u16)
    }

    pub(crate) fn mem_read_u32_unprivileged(&self, va: u64) -> Result<u32, ArmError> {
        self.read_data_value(va, 4, self.current_el > 0 && self.uao && self.has_uao_ext())
            .map(|value| value as u32)
    }

    /// Write a doubleword through unprivileged access translation. See
    /// [`Self::translate_address_unprivileged`]. (#39)
    pub(crate) fn mem_write_u64_unprivileged(
        &mut self,
        va: u64,
        value: u64,
    ) -> Result<(), ArmError> {
        self.write_data_value(
            va,
            value,
            8,
            self.current_el > 0 && self.uao && self.has_uao_ext(),
        )
    }

    pub(crate) fn mem_write_u8_unprivileged(&mut self, va: u64, value: u8) -> Result<(), ArmError> {
        self.write_data_value(
            va,
            value as u64,
            1,
            self.current_el > 0 && self.uao && self.has_uao_ext(),
        )
    }

    pub(crate) fn mem_write_u16_unprivileged(
        &mut self,
        va: u64,
        value: u16,
    ) -> Result<(), ArmError> {
        self.write_data_value(
            va,
            value as u64,
            2,
            self.current_el > 0 && self.uao && self.has_uao_ext(),
        )
    }

    pub(crate) fn mem_write_u32_unprivileged(
        &mut self,
        va: u64,
        value: u32,
    ) -> Result<(), ArmError> {
        self.write_data_value(
            va,
            value as u64,
            4,
            self.current_el > 0 && self.uao && self.has_uao_ext(),
        )
    }
}
