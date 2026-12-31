//! Atomic and exclusive accesses, and loads and stores with acquire or release
//! semantics.
//!
//! The interpreter and the callbacks of native code use the same functions, so
//! both have the same alignment faults and access guest RAM in the same way.
//! Comparing the allocation tags is the last check of each access.
//!
//! The rules for misaligned addresses are those of
//! `AArch64_UnalignedAccessFaults()` in
//! `docs/specifications/arm/pauth/shared_pseudocode-2025-12.xml`. Unlike the
//! older `AArch64.ExclusiveMonitorsPass()` in
//! `docs/architecture/arm/asl/arm_defs.asl`, it treats a store-exclusive like
//! other atomic accesses.

use std::sync::atomic::{Ordering, fence};

use rax_memory::atomic_ram::RamAtomicOp;
use rax_model_arm::aarch64::control::sctlr;
use rax_model_arm::common::cpu::{AccessType, ArmError, MemoryFaultInfo, MemoryFaultType};
use rax_model_arm::common::features::ArmFeatures;

use crate::aarch64::cpu::AArch64Cpu;
use crate::aarch64::memory::mmu::MemoryType;

/// `FEAT_LSE2` makes a misaligned access single-copy atomic if it stays within
/// an aligned block of this many bytes.
const ATOMIC_BLOCK: u64 = 16;

/// What an access of this module promises to other observers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Guarantee {
    /// The access is one operation, with the read and the write of an atomic
    /// instruction or with the other access of an exclusive pair.
    Atomic,
    /// Acquire or release semantics (`AccType_ORDERED`). `SCTLR_ELx.nAA` permits
    /// such an access to leave the block, and it is not atomic then.
    Ordered,
}

fn is_aligned(va: u64, width: usize) -> bool {
    va & (width as u64 - 1) == 0
}

/// Whether the bytes from `va` are not all in one block of [`ATOMIC_BLOCK`].
fn leaves_block(va: u64, width: usize) -> bool {
    va % ATOMIC_BLOCK + width as u64 > ATOMIC_BLOCK
}

fn alignment_fault(va: u64, access: AccessType) -> ArmError {
    ArmError::MemoryError(MemoryFaultInfo {
        address: va,
        access,
        fault_type: MemoryFaultType::Alignment,
        stage2: false,
    })
}

impl AArch64Cpu {
    /// The alignment that an access needs before its translation
    /// (`AArch64.CheckAlignment`).
    fn check_guaranteed_alignment(
        &self,
        va: u64,
        width: usize,
        access: AccessType,
        guarantee: Guarantee,
    ) -> Result<(), ArmError> {
        if is_aligned(va, width) {
            return Ok(());
        }
        let is_write = access == AccessType::Write;
        self.check_data_alignment(va, width, false, is_write)?;
        let controls = self.pauth_controls();
        let may_leave_block = guarantee == Guarantee::Ordered
            && controls.sctlr[controls.regime_el()] & sctlr::NAA != 0;
        let permitted = self.config.features.contains(ArmFeatures::LSE2)
            && (may_leave_block || !leaves_block(va, width));
        if permitted {
            Ok(())
        } else {
            Err(alignment_fault(va, access))
        }
    }

    /// The faults of two loads or stores of `width` bytes with acquire or release
    /// semantics, from `va` on, that precede both of them.
    pub(in crate::aarch64) fn check_ordered_pair(
        &self,
        va: u64,
        width: usize,
        access: AccessType,
    ) -> Result<(), ArmError> {
        let second = va.wrapping_add(width as u64);
        let checked = [va, second].map(|address| {
            self.check_guaranteed_alignment(address, width, access, Guarantee::Ordered)
        });
        if checked.iter().any(Result::is_err) {
            return Err(alignment_fault(va, access));
        }
        Ok(())
    }

    /// The faults of a load or store of a quadword with acquire or release
    /// semantics that precede it. It is one access to 16 bytes.
    pub(in crate::aarch64) fn check_ordered_quadword(
        &self,
        va: u64,
        access: AccessType,
    ) -> Result<(), ArmError> {
        const QUADWORD: usize = 16;

        self.check_guaranteed_alignment(va, QUADWORD, access, Guarantee::Ordered)?;
        if !is_aligned(va, QUADWORD) {
            self.translate_ordered(va, QUADWORD, access == AccessType::Write)?;
        }
        Ok(())
    }

    /// The faults of a load-exclusive of `width` bytes.
    pub(in crate::aarch64) fn check_exclusive_load(
        &self,
        va: u64,
        width: usize,
    ) -> Result<(), ArmError> {
        self.check_guaranteed_alignment(va, width, AccessType::Read, Guarantee::Atomic)?;
        // The caller translates the address as well, so that this is only for an
        // access that has to be aligned in some memory or needs a tag.
        if self.compares_tags() || !is_aligned(va, width) {
            let pa = self.translate_ordered(va, width, false)?;
            self.check_tags(va, pa, width, false)?;
        }
        Ok(())
    }

    /// The physical address of a store-exclusive of `width` bytes. As permitted,
    /// its faults do not depend on the monitor.
    pub(in crate::aarch64) fn translate_exclusive_store(
        &self,
        va: u64,
        width: usize,
    ) -> Result<u64, ArmError> {
        self.check_guaranteed_alignment(va, width, AccessType::Write, Guarantee::Atomic)?;
        let pa = self.translate_ordered(va, width, true)?;
        self.check_tags(va, pa, width, true)?;
        Ok(pa)
    }

    /// The physical address of a single access, which device memory needs to be
    /// aligned.
    fn translate_ordered(&self, va: u64, width: usize, is_write: bool) -> Result<u64, ArmError> {
        let privileged = self.current_el > 0;
        let (mapping, _) = self.translate_address_span(va, is_write, false, privileged)?;
        let is_device = matches!(mapping.attributes.mem_type, MemoryType::Device(_));
        self.check_data_alignment(va, width, is_device, is_write)?;
        Ok(mapping.pa)
    }

    /// The physical address of an atomic read-modify-write.
    ///
    /// It reads first. A fault that the read alone would have is reported as the
    /// fault of a read, and the fault of a write needs a page that is readable
    /// (`failedread` in `AArch64.CheckPermission`). A wrong tag is a fault of the
    /// read as well (`AArch64_CheckTag()`).
    fn translate_atomic(&self, va: u64, width: usize) -> Result<u64, ArmError> {
        let mut write = self.translate_ordered(va, width, true);
        if write.is_err() {
            self.translate_ordered(va, width, false)?;
            // Translate again, because the read has replaced the recorded fault
            // level.
            write = self.translate_ordered(va, width, true);
        }
        let pa = write?;
        self.check_tags(va, pa, width, false)?;
        Ok(pa)
    }

    /// Load `width` bytes with acquire semantics.
    pub(in crate::aarch64) fn read_ordered(&self, va: u64, width: usize) -> Result<u64, ArmError> {
        self.check_guaranteed_alignment(va, width, AccessType::Read, Guarantee::Ordered)?;
        if self.memory.is_big_endian() || !is_aligned(va, width) && leaves_block(va, width) {
            let value = match width {
                1 => self.mem_read_u8(va)?.into(),
                2 => self.mem_read_u16(va)?.into(),
                4 => self.mem_read_u32(va)?.into(),
                _ => self.mem_read_u64(va)?,
            };
            fence(Ordering::Acquire);
            return Ok(value);
        }
        let pa = self.translate_ordered(va, width, false)?;
        self.check_tags(va, pa, width, false)?;
        let value = self
            .memory
            .atomic_load_le(pa, width, Ordering::Acquire)
            .map_err(|error| self.physical_memory_error(error, va, pa, width, AccessType::Read))?;
        self.log_value(false, va, width, value);
        Ok(value)
    }

    /// Store `width` bytes with release semantics. A later load with acquire
    /// semantics stays behind the store, on hosts with total store order too.
    pub(in crate::aarch64) fn write_ordered(
        &mut self,
        va: u64,
        width: usize,
        value: u64,
    ) -> Result<(), ArmError> {
        self.check_guaranteed_alignment(va, width, AccessType::Write, Guarantee::Ordered)?;
        if self.memory.is_big_endian() || !is_aligned(va, width) && leaves_block(va, width) {
            fence(Ordering::Release);
            match width {
                1 => self.mem_write_u8(va, value as u8)?,
                2 => self.mem_write_u16(va, value as u16)?,
                4 => self.mem_write_u32(va, value as u32)?,
                _ => self.mem_write_u64(va, value)?,
            }
            fence(Ordering::SeqCst);
            return Ok(());
        }
        let pa = self.translate_ordered(va, width, true)?;
        self.check_tags(va, pa, width, true)?;
        self.memory
            .atomic_store_le(pa, width, value, Ordering::SeqCst)
            .map_err(|error| self.physical_memory_error(error, va, pa, width, AccessType::Write))?;
        self.note_physical_write(pa, width);
        self.log_value(true, va, width, value);
        Ok(())
    }

    /// Log a read of `old` that is one operation with a write of `new`, if it
    /// writes.
    fn log_update(&self, va: u64, width: usize, old: u64, new: Option<u64>) {
        self.log_value(false, va, width, old);
        if let Some(new) = new {
            self.log_value(true, va, width, new);
        }
    }

    /// Replace the `width` bytes at `va` by `operation` of them and `operand`.
    /// Returns the old value.
    pub(in crate::aarch64) fn atomic_update(
        &mut self,
        va: u64,
        width: usize,
        operation: RamAtomicOp,
        operand: u64,
        order: Ordering,
    ) -> Result<u64, ArmError> {
        self.check_guaranteed_alignment(va, width, AccessType::Read, Guarantee::Atomic)?;
        let pa = self.translate_atomic(va, width)?;
        if self.memory.is_big_endian() {
            let old = self.read_scalar(va, pa, width)?;
            let new = operation.apply(old, operand, width);
            self.write_scalar(va, pa, width, new)?;
            self.log_update(va, width, old, Some(new));
            fence(Ordering::SeqCst);
            return Ok(old);
        }
        let old = self
            .memory
            .atomic_rmw_le(pa, width, operation, operand, order)
            .map_err(|error| self.physical_memory_error(error, va, pa, width, AccessType::Read))?;
        self.note_physical_write(pa, width);
        self.log_update(va, width, old, Some(operation.apply(old, operand, width)));
        Ok(old)
    }

    /// Replace the `width` bytes at `va` by `replacement` if they are `expected`.
    /// Returns the old value.
    pub(in crate::aarch64) fn compare_and_swap(
        &mut self,
        va: u64,
        width: usize,
        expected: u64,
        replacement: u64,
        order: Ordering,
    ) -> Result<u64, ArmError> {
        self.check_guaranteed_alignment(va, width, AccessType::Read, Guarantee::Atomic)?;
        let pa = self.translate_atomic(va, width)?;
        if self.memory.is_big_endian() {
            let old = self.read_scalar(va, pa, width)?;
            if old == expected {
                self.write_scalar(va, pa, width, replacement)?;
            }
            self.log_update(va, width, old, (old == expected).then_some(replacement));
            fence(Ordering::SeqCst);
            return Ok(old);
        }
        let (old, matched) = self
            .memory
            .atomic_cas_le(pa, width, expected, replacement, order)
            .map_err(|error| self.physical_memory_error(error, va, pa, width, AccessType::Read))?;
        if matched {
            self.note_physical_write(pa, width);
        }
        self.log_update(va, width, old, matched.then_some(replacement));
        Ok(old)
    }

    /// As [`Self::compare_and_swap`] for two adjacent elements of `element` bytes.
    /// The bits above an element do not matter.
    pub(in crate::aarch64) fn compare_and_swap_pair(
        &mut self,
        va: u64,
        element: usize,
        expected: (u64, u64),
        replacement: (u64, u64),
        order: Ordering,
    ) -> Result<(u64, u64), ArmError> {
        let width = 2 * element;
        self.check_guaranteed_alignment(va, width, AccessType::Read, Guarantee::Atomic)?;
        let pa = self.translate_atomic(va, width)?;
        if self.memory.is_big_endian() {
            let unused = 64 - 8 * element as u32;
            let (second_va, second_pa) = (va.wrapping_add(element as u64), pa + element as u64);
            let old = (
                self.read_scalar(va, pa, element)?,
                self.read_scalar(second_va, second_pa, element)?,
            );
            let differs = (old.0 ^ expected.0) << unused | (old.1 ^ expected.1) << unused;
            if differs == 0 {
                self.write_scalar(va, pa, element, replacement.0)?;
                self.write_scalar(second_va, second_pa, element, replacement.1)?;
            }
            self.log_pair(va, element, old, (differs == 0).then_some(replacement));
            fence(Ordering::SeqCst);
            return Ok(old);
        }
        let (old, matched) = self
            .memory
            .atomic_cas_pair_le(pa, element, expected, replacement, order)
            .map_err(|error| self.physical_memory_error(error, va, pa, width, AccessType::Read))?;
        if matched {
            self.note_physical_write(pa, width);
        }
        self.log_pair(va, element, old, matched.then_some(replacement));
        Ok(old)
    }

    /// [`Self::log_update`] for two adjacent elements.
    fn log_pair(&self, va: u64, element: usize, old: (u64, u64), new: Option<(u64, u64)>) {
        let second = va.wrapping_add(element as u64);
        let mut log = |write, pair: (u64, u64)| {
            self.log_value(write, va, element, pair.0);
            self.log_value(write, second, element, pair.1);
        };
        log(false, old);
        if let Some(new) = new {
            log(true, new);
        }
    }
}
