//! Loads and stores of allocation tags (`FEAT_MTE2`).
//!
//! An allocation tag belongs to a granule of 16 bytes. A memory without tags
//! loads zero and loses the tags that are stored. `LDG`, `STG` and `ST2G` do not
//! access data, so they do not translate their address. `STZG`, `STZ2G` and
//! `STGP` store the tag of a granule before its data. The instructions for whole
//! blocks fault like accesses to data (`MemTag[]`).

use rax_model_arm::common::cpu::{AccessType, ArmError, CpuExit};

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

impl AArch64Cpu {
    fn load_tag(&self, va: u64) -> Result<u64, ArmError> {
        Ok(u64::from(self.memory.allocation_tag(va)?) & TAG_MASK)
    }

    fn store_tag(&mut self, va: u64, tag: u64) -> Result<(), ArmError> {
        self.memory.set_allocation_tag(va, (tag & TAG_MASK) as u8)
    }

    /// The base address in the register `rn`, or in SP if it is 31.
    fn tag_access_base(&self, rn: u8, access: AccessType) -> Result<u64, ArmError> {
        if rn == 31 {
            self.checked_sp(access)
        } else {
            Ok(self.get_x(rn))
        }
    }

    /// `LDG`, `STG`, `STZG`, `ST2G`, `STZ2G`, `LDGM`, `STGM` and `STZGM`.
    pub(super) fn exec_tag_access(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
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
            let tag = self.load_tag(va)?;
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
        for index in 0..granules {
            let va = start.wrapping_add(index * GRANULE);
            self.store_tag(va, source >> TAG_SHIFT)?;
            if zeroes_data {
                let granule = va & !(GRANULE - 1);
                self.mem_write_u64(granule, 0)?;
                self.mem_write_u64(granule + 8, 0)?;
            }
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
                for va in granules.map(|offset| start + offset) {
                    tags |= self.load_tag(va)? << block_shift(va);
                }
                self.set_x(rt, tags);
            }
            STZGM => {
                for offset in granules {
                    let (va, pa) = (start + offset, pa + offset);
                    self.store_tag(va, data)?;
                    self.write_scalar(va, pa, 8, 0)?;
                    self.write_scalar(va + 8, pa + 8, 8, 0)?;
                    self.log_bytes(true, va, &[0; GRANULE as usize]);
                }
            }
            _ => {
                for va in granules.map(|offset| start + offset) {
                    self.store_tag(va, data >> block_shift(va))?;
                }
            }
        }
        Ok(CpuExit::Continue)
    }

    /// `STGP`, which stores the tag of its address.
    pub(super) fn exec_tagged_pair(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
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
        self.store_tag(va, va >> TAG_SHIFT)?;
        self.mem_write_u64(va, self.get_x(rt))?;
        self.mem_write_u64(va.wrapping_add(8), self.get_x(rt2))?;
        if mode != 0b10 {
            self.set_gpr_or_sp(rn, base.wrapping_add(offset));
        }
        Ok(CpuExit::Continue)
    }
}
