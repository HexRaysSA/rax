//! Loads and stores of allocation tags (`FEAT_MTE2`), and which instructions
//! compare the tag of an address with them.
//!
//! An allocation tag belongs to a granule of 16 bytes. A memory without tags
//! loads zero and loses the tags that are stored. A tag has the faults of data at
//! its granule, and storing one needs the address of a granule (`MemTag[]`,
//! `docs/architecture/arm/asl/arm_defs.asl`). `STZG`, `STZ2G` and `STGP` store
//! their data before the tags. None of these instructions compares tags.

use rax_model_arm::common::cpu::{AccessType, ArmError, CpuExit, MemoryFaultInfo, MemoryFaultType};

use crate::aarch64::cpu::AArch64Cpu;

const GRANULE: u64 = 16;
const TAG_SHIFT: u32 = 56;
const TAG_MASK: u64 = 0xf;
/// `GMID_EL1.BS`: `LDGM` and `STGM` access the tags of 4 << 6 bytes, which is
/// the largest size. A register then holds one tag in each four bits.
pub(in crate::aarch64) const TAG_BLOCK_SIZE: u64 = 6;

/// Position in the register of `LDGM` and `STGM` of the tag for `va`.
fn block_shift(va: u64) -> u64 {
    va / GRANULE % 16 * 4
}

/// Whether `word` loads or stores allocation tags.
pub(in crate::aarch64) fn is_tag_access(word: u32) -> bool {
    word & 0xff20_0000 == 0xd920_0000
}

/// Whether `word` is `STGP`.
pub(in crate::aarch64) fn is_tagged_pair(word: u32) -> bool {
    word & 0xfe40_0000 == 0x6800_0000 && word >> 23 & 3 != 0
}

/// Whether the SVE load or store `word` has SP as its base and an offset in
/// vectors or predicates.
fn is_sve_stack_access(word: u32) -> bool {
    let form = word >> 13 & 7;
    let has_offset = match word >> 25 {
        // LDR of a predicate and of a vector. LD1R* compares tags.
        0b100_0010 => word >> 22 & 7 == 0b110 && matches!(form, 0b000 | 0b010),
        // LD1RQ*, LD1* and LDNF1*, then LDNT1* and LD2* to LD4*.
        0b101_0010 => matches!(form, 0b001 | 0b101 | 0b111),
        // STR as LDR, and ST1*, STNT1* and ST2* to ST4*.
        0b111_0010 => word >> 22 & 7 == 0b110 && matches!(form, 0b000 | 0b010) || form == 0b111,
        _ => false,
    };
    has_offset && word >> 5 & 31 == 31
}

/// Whether the accesses of the load or store `word` compare the tag of their
/// address with allocation tags, if the system does that. Those with a constant
/// offset from the PC or from SP do not, except if they write SP back
/// (`tag_checked` in `docs/architecture/arm/asl/arm_instrs.asl`).
pub(in crate::aarch64) fn is_tag_checked(word: u32) -> bool {
    const SVE: u32 = 0b0010;
    if word >> 25 & 15 == SVE {
        return !is_sve_stack_access(word);
    }
    if is_tag_access(word) || is_tagged_pair(word) {
        return false;
    }
    let is_literal = word & 0x3b00_0000 == 0x1800_0000;
    if is_literal {
        return false;
    }
    if word >> 5 & 31 != 31 {
        return true;
    }
    let bit = |position: u32| word >> position & 1 != 0;
    match word >> 27 & 7 {
        // Structures of vectors, unlike exclusive and ordered accesses.
        0b001 if bit(26) => bit(23),
        // LDAPR, STLR, LDIAPP and STILP with writeback. The other accesses with
        // acquire or release semantics have none.
        0b011 => word & 0x3f20_0c00 == 0x1900_0800 && !bit(12),
        // Pairs with a pre-index or a post-index.
        0b101 => bit(23),
        0b111 if bit(24) => false,
        // A register as the offset, or LDRAA and LDRAB with writeback.
        0b111 if bit(21) => bit(11),
        // The forms with an index, not LDUR and LDTR.
        0b111 => bit(10),
        _ => false,
    }
}

impl AArch64Cpu {
    /// Execute the load or store `word`. Its accesses compare tags if the
    /// instruction does that.
    pub(in crate::aarch64) fn with_tag_checks_of<R>(
        &mut self,
        word: u32,
        execute: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.skips_tag_checks = !is_tag_checked(word);
        let result = execute(self);
        self.skips_tag_checks = false;
        result
    }

    /// Whether the accesses of the current instruction compare no tags. Those in
    /// AArch32 state never do (`AArch64.AccessIsTagChecked`).
    #[inline]
    fn has_unchecked_tags(&self) -> bool {
        self.skips_tag_checks || self.aarch32.is_some()
    }

    /// Have the memory system compare the tag of `va` with those of the `width`
    /// bytes at the physical address `pa`, which the access may reach. This is the
    /// last check of an access (`AArch64.MemSingle[]`).
    #[inline]
    pub(in crate::aarch64) fn check_tags(
        &self,
        va: u64,
        pa: u64,
        width: usize,
        is_write: bool,
    ) -> Result<(), ArmError> {
        if self.has_unchecked_tags() {
            return Ok(());
        }
        self.memory.check_tags(va, pa, width, is_write)
    }

    /// Whether [`Self::check_tags`] may find a wrong tag.
    #[inline]
    pub(in crate::aarch64) fn compares_tags(&self) -> bool {
        !self.has_unchecked_tags() && self.memory.has_allocation_tags()
    }

    fn load_tag(&self, pa: u64) -> Result<u64, ArmError> {
        Ok(u64::from(self.memory.allocation_tag(pa)?) & TAG_MASK)
    }

    fn store_tag(&mut self, pa: u64, tag: u64) -> Result<(), ArmError> {
        self.memory.set_allocation_tag(pa, (tag & TAG_MASK) as u8)
    }

    /// Store the tag of `va` for the `bytes` bytes at the physical address `pa`.
    pub(in crate::aarch64) fn store_block_tags(
        &mut self,
        va: u64,
        pa: u64,
        bytes: u64,
    ) -> Result<(), ArmError> {
        for offset in (0..bytes).step_by(GRANULE as usize) {
            self.store_tag(pa + offset, va >> TAG_SHIFT)?;
        }
        Ok(())
    }

    /// The base address in the register `rn`, or in SP if it is 31.
    fn tag_access_base(&self, rn: u8, access: AccessType) -> Result<u64, ArmError> {
        if rn == 31 {
            self.checked_sp(access)
        } else {
            Ok(self.get_x(rn))
        }
    }

    /// Fault if a tag cannot be stored for `va` because no granule starts there.
    /// `SCTLR_ELx.A` does not matter for this.
    fn check_granule_alignment(&self, va: u64) -> Result<(), ArmError> {
        if va % GRANULE == 0 {
            return Ok(());
        }
        Err(ArmError::MemoryError(MemoryFaultInfo {
            address: va,
            access: AccessType::Write,
            fault_type: MemoryFaultType::Alignment,
            stage2: false,
        }))
    }

    /// Store `tag` for the granule at `va` with the faults of a store of data.
    fn store_granule_tag(&mut self, va: u64, tag: u64) -> Result<(), ArmError> {
        let pa = self.translate_address(va, true, false)?;
        self.store_tag(pa, tag)
    }

    /// `LDG`, `STG`, `STZG`, `ST2G`, `STZ2G`, `LDGM`, `STGM` and `STZGM`.
    pub(in crate::aarch64) fn exec_tag_access(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        self.with_tag_checks_of(insn, |cpu| cpu.access_tags(insn))
    }

    fn access_tags(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let (mode, operation) = (insn >> 10 & 3, insn >> 22 & 3);
        if mode == 0 && operation != 0b01 {
            return self.exec_tag_block(insn, operation);
        }
        let (rn, rt) = ((insn >> 5 & 31) as u8, (insn & 31) as u8);
        let offset = (i64::from((insn << 11) as i32 >> 23) * GRANULE as i64) as u64;

        if mode == 0 {
            // LDG
            let base = self.tag_access_base(rn, AccessType::Read)?;
            let va = base.wrapping_add(offset) & !(GRANULE - 1);
            let pa = self.translate_address(va, false, false)?;
            let tag = self.load_tag(pa)?;
            let address = self.get_x(rt) & !(TAG_MASK << TAG_SHIFT);
            self.set_x(rt, address | tag << TAG_SHIFT);
            return Ok(CpuExit::Continue);
        }

        // The index forms are post-index, signed offset and pre-index.
        let base = self.tag_access_base(rn, AccessType::Write)?;
        let is_post_index = mode == 0b01;
        let start = if is_post_index {
            base
        } else {
            base.wrapping_add(offset)
        };
        let source = if rt == 31 {
            self.current_sp()
        } else {
            self.get_x(rt)
        };
        let zeroes_data = operation & 0b01 != 0;
        let granules = 1 + u64::from(operation >> 1);
        self.check_granule_alignment(start)?;
        if zeroes_data {
            for offset in (0..granules * GRANULE).step_by(8) {
                self.mem_write_u64(start.wrapping_add(offset), 0)?;
            }
        }
        for index in 0..granules {
            let va = start.wrapping_add(index * GRANULE);
            self.store_granule_tag(va, source >> TAG_SHIFT)?;
        }
        if mode != 0b10 {
            self.set_gpr_or_sp(rn, base.wrapping_add(offset));
        }
        Ok(CpuExit::Continue)
    }

    /// `LDGM`, `STGM` and `STZGM`, which do not change their base register.
    fn exec_tag_block(&mut self, insn: u32, operation: u32) -> Result<CpuExit, ArmError> {
        const LDGM: u32 = 0b11;
        const STZGM: u32 = 0b00;
        let field = insn >> 12 & 0x1ff;
        if field != 0 || self.current_el == 0 {
            return Err(ArmError::UndefinedInstruction(insn));
        }
        let (rn, rt) = ((insn >> 5 & 31) as u8, (insn & 31) as u8);
        let access = if operation == LDGM {
            AccessType::Read
        } else {
            AccessType::Write
        };
        let base = self.tag_access_base(rn, access)?;
        let words = if operation == STZGM {
            self.sysregs.dczid_el0 & 0xf
        } else {
            TAG_BLOCK_SIZE
        };
        let bytes = (4_u64 << words).max(GRANULE);
        let start = base & !(bytes - 1);
        // A block is part of one page.
        let pa = self.translate_address(start, operation != LDGM, false)?;
        let granules = (0..bytes).step_by(GRANULE as usize);
        let data = self.get_x(rt);
        match operation {
            LDGM => {
                let mut tags = 0;
                for offset in granules {
                    tags |= self.load_tag(pa + offset)? << block_shift(start + offset);
                }
                self.set_x(rt, tags);
            }
            STZGM => {
                for offset in granules {
                    let (va, pa) = (start + offset, pa + offset);
                    self.store_tag(pa, data)?;
                    self.write_scalar(va, pa, 8, 0)?;
                    self.write_scalar(va + 8, pa + 8, 8, 0)?;
                    self.log_bytes(true, va, &[0; GRANULE as usize]);
                }
            }
            _ => {
                for offset in granules {
                    self.store_tag(pa + offset, data >> block_shift(start + offset))?;
                }
            }
        }
        Ok(CpuExit::Continue)
    }

    /// `STGP`, which stores the tag of its address.
    pub(in crate::aarch64) fn exec_tagged_pair(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        self.with_tag_checks_of(insn, |cpu| cpu.store_tagged_pair(insn))
    }

    fn store_tagged_pair(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let mode = insn >> 23 & 3;
        let (rt2, rn, rt) = (
            (insn >> 10 & 31) as u8,
            (insn >> 5 & 31) as u8,
            (insn & 31) as u8,
        );
        let offset = (i64::from((insn << 10) as i32 >> 25) * GRANULE as i64) as u64;
        let base = self.tag_access_base(rn, AccessType::Write)?;
        let va = if mode == 0b01 {
            base
        } else {
            base.wrapping_add(offset)
        };
        self.check_granule_alignment(va)?;
        self.mem_write_u64(va, self.get_x(rt))?;
        self.mem_write_u64(va.wrapping_add(8), self.get_x(rt2))?;
        self.store_granule_tag(va, va >> TAG_SHIFT)?;
        if mode != 0b10 {
            self.set_gpr_or_sp(rn, base.wrapping_add(offset));
        }
        Ok(CpuExit::Continue)
    }
}

#[cfg(test)]
mod tests {
    use super::is_tag_checked;

    #[test]
    fn constant_offsets_from_sp_and_pc_need_no_tag() {
        for (word, checked, name) in [
            (0xf940_0020_u32, true, "ldr x0, [x1]"),
            (0xf940_07e0, false, "ldr x0, [sp, #8]"),
            (0x5800_0040, false, "ldr x0, .+8"),
            (0x9c00_0040, false, "ldr q0, .+8"),
            (0xf841_0fe0, true, "ldr x0, [sp, #16]!"),
            (0xf841_07e0, true, "ldr x0, [sp], #16"),
            (0xf840_83e0, false, "ldur x0, [sp, #8]"),
            (0xf840_8be0, false, "ldtr x0, [sp, #8]"),
            (0xf861_6be0, true, "ldr x0, [sp, x1]"),
            (0xf820_27e0, false, "ldraa x0, [sp, #16]"),
            (0xf820_2fe0, true, "ldraa x0, [sp, #16]!"),
            (0xf821_03e0, false, "ldadd x1, x0, [sp]"),
            (0xf8bf_c3e0, false, "ldapr x0, [sp]"),
            (0xd940_83e0, false, "ldapur x0, [sp, #8]"),
            (0xd9c0_0be0, true, "ldapr x0, [sp], #8"),
            (0xd940_1be0, false, "ldiapp x0, x0, [sp]"),
            (0xd940_0be0, true, "ldiapp x0, x0, [sp], #16"),
            (0xc8df_ffe0, false, "ldar x0, [sp]"),
            (0xc85f_7fe0, false, "ldxr x0, [sp]"),
            (0xc85f_7c20, true, "ldxr x0, [x1]"),
            (0xc8e1_7fe0, false, "casa x1, x0, [sp]"),
            (0xa940_07e0, false, "ldp x0, x1, [sp]"),
            (0xa840_07e0, false, "ldnp x0, x1, [sp]"),
            (0xa9bf_07e0, true, "stp x0, x1, [sp, #-16]!"),
            (0xa8c1_07e0, true, "ldp x0, x1, [sp], #16"),
            (0xad40_07e0, false, "ldp q0, q1, [sp]"),
            (0x4c40_7be0, false, "ld1 {v0.4s}, [sp]"),
            (0x4cdf_7be0, true, "ld1 {v0.4s}, [sp], #16"),
            (0x0d40_83e0, false, "ld1 {v0.s}[0], [sp]"),
            (0x0ddf_83e0, true, "ld1 {v0.s}[0], [sp], #4"),
            (0xd920_0820, false, "stg x0, [x1]"),
            (0x6900_0820, false, "stgp x0, x2, [x1]"),
            (0x8580_43e0, false, "ldr z0, [sp]"),
            (0x8580_03e0, false, "ldr p0, [sp]"),
            (0x8580_4020, true, "ldr z0, [x1]"),
            (0xe580_43e0, false, "str z0, [sp]"),
            (0xa400_a3e0, false, "ld1b {z0.b}, p0/z, [sp]"),
            (0xa400_43e0, true, "ld1b {z0.b}, p0/z, [sp, x0]"),
            (0xa400_23e0, false, "ld1rqb {z0.b}, p0/z, [sp]"),
            (0xa410_a3e0, false, "ldnf1b {z0.b}, p0/z, [sp]"),
            (0xa400_e3e0, false, "ldnt1b {z0.b}, p0/z, [sp]"),
            (0x8440_83e0, true, "ld1rb {z0.b}, p0/z, [sp]"),
            (0xe400_e3e0, false, "st1b {z0.b}, p0, [sp]"),
            (0xe400_43e0, true, "st1b {z0.b}, p0, [sp, x0]"),
        ] {
            assert_eq!(is_tag_checked(word), checked, "{name}");
        }
    }
}
