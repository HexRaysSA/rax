//! Scattered loads that expect the host address of their operand.
//!
//! An access that changes its page most of the time waits for its entry of the
//! fast TLB, see [`super::recent_pages`]. If a branch depends on the value, each
//! wrong guess of the host costs this time as well. Most pages of a program can
//! still have the same distance between guest and host addresses. Such a load
//! therefore uses the last distance of its base register from
//! [`Aarch64GuestRegs::distances`], and compares it with the one of the entry.
//!
//! The comparison precedes the load, so a wrong distance has no effect. The code
//! out of line replaces it. Accesses to the same page often follow, for example
//! to another field of an object, and find the right one.

use crate::abi::aarch64::{A64_FAST_TLB_BITS, Aarch64GuestRegs};
use crate::hash::FastHashSet;
use crate::ir::SmirFunction;
use crate::ir::types::{Address, ArchReg, ArmReg, OpWidth, VReg};
use crate::lower::LowerError;
use crate::optimize::deciding_loads::deciding_loads;

use super::Aarch64Lowerer;
use super::fast_tlb::{FastTlbProbe, SlowBranchKind};

const PAGE_MASK: i64 = !0xFFF;

/// The loads of a function that expect a distance.
#[derive(Default)]
pub(super) struct ExpectingLoads {
    /// Guest PCs of the loads.
    loads: FastHashSet<u64>,
    /// Those that need code out of line.
    others: Vec<OtherDistance>,
}

/// A load that found another distance than it expected.
struct OtherDistance {
    /// The branch, which is taken unless the register is 0.
    site: (usize, u8),
    /// Where the load continues with the right distance in `expected`.
    resume: usize,
    /// Offset of the distance in the state.
    slot: u32,
    expected: u8,
    /// The distance in the entry.
    found: u8,
}

/// The host registers and the constant that make an address.
struct Parts {
    base: u8,
    index: Option<u8>,
    index_is_scaled: bool,
    /// In units of the size of the access.
    offset: u32,
}

impl Aarch64Lowerer {
    /// Find the loads of `func` that expect their host address.
    pub(super) fn find_expecting_loads(&mut self, func: &SmirFunction) {
        let ExpectingLoads { loads, others } = &mut self.expecting;
        loads.clear();
        others.clear();
        if !self.recent_pages
            || self.linked.is_none()
            || self.scattered_accesses.is_empty()
            || self.tagged_memory.is_some()
        {
            return;
        }
        let deciding = deciding_loads(func);
        for block in &func.blocks {
            let ops = block.ops.iter().enumerate();
            let found = ops.filter(|(position, op)| {
                self.scattered_accesses.contains(&op.guest_pc)
                    && deciding.contains(&(block.id, *position))
            });
            loads.extend(found.map(|(_, op)| op.guest_pc));
        }
    }

    /// The parts of an address whose base register can have an expected distance,
    /// and the offset of that distance in the state.
    fn expected_parts(&self, addr: &Address, bytes: u32) -> Option<(Parts, u32)> {
        let (base, index, scale, offset) = match *addr {
            Address::Direct(base) => (base, None, 1, 0),
            Address::BaseOffset { base, offset, .. } => (base, None, 1, offset),
            Address::BaseIndexScale {
                base: Some(base),
                index,
                scale,
                disp: 0,
                ..
            } => (base, Some(index), scale, 0),
            _ => return None,
        };
        let VReg::Arch(ArchReg::Arm(ArmReg::X(number @ 0..=30))) = base else {
            return None;
        };
        let offset = u32::try_from(offset).ok()?;
        if offset % bytes != 0 || offset / bytes >= 1 << 12 {
            return None;
        }
        let scale = u32::from(scale);
        if scale != 1 && scale != bytes {
            return None;
        }
        let index = match index {
            Some(index) => Some(self.host_register(index)?),
            None => None,
        };
        let parts = Parts {
            base: self.host_register(base)?,
            index,
            index_is_scaled: scale != 1,
            offset: offset / bytes,
        };
        let slot = usize::from(number) % Aarch64GuestRegs::DISTANCES;
        Some((
            parts,
            Aarch64GuestRegs::DISTANCES_OFFSET as u32 + 8 * slot as u32,
        ))
    }

    /// Probe the TLB at `table` of the state for a load of `bytes` bytes at
    /// `addr`, like `emit_range_probe`, with the expected host address. Returns
    /// `None` if the load does not expect one.
    pub(super) fn try_emit_expecting_probe(
        &mut self,
        guest_pc: u64,
        table: i32,
        addr: &Address,
        operands: &[VReg],
        bytes: u32,
    ) -> Result<Option<FastTlbProbe>, LowerError> {
        if !self.expecting.loads.contains(&guest_pc) || !matches!(bytes, 1 | 2 | 4 | 8) {
            return Ok(None);
        }
        let Some((parts, slot)) = self.expected_parts(addr, bytes) else {
            return Ok(None);
        };

        let avoid = self.access_registers(addr, operands);
        let scratches = self.take_scratches(&avoid, 3, true)?;
        let [own, found, tag] = [0, 1, 2].map(|index| scratches.registers[index]);
        let held = self.held_address_register(addr);
        if held.is_none() {
            self.emit_fast_tlb_addr(addr, own, tag, scratches.stack_bytes())?;
        }
        let va = held.unwrap_or(own);

        let pointer = self.emit_slot_value(table as u32, found);
        let last_bit = 12 + A64_FAST_TLB_BITS - 1;
        self.emit_bitfield(tag, va, 0b10, 12, last_bit, OpWidth::W64)?;
        self.emit_addsub_shifted(found, pointer, tag, false, false, 0, 4, OpWidth::W64)?;
        self.emit_page_entry(tag, found, found, 0, true);
        // The entry of the first byte has to belong to the page of the last one.
        let mut last = va;
        if bytes > 1 {
            let beyond = i64::from(bytes - 1);
            self.emit_addsub_imm(own, va, beyond, false, false, OpWidth::W64)?;
            last = own;
        }
        self.emit_logic_imm_mask(own, last, 0b00, PAGE_MASK, OpWidth::W64)?;
        self.emit_logic_reg_n(tag, tag, own, 0b10, false, OpWidth::W64)?; // eor
        let absent = self.code.position();
        self.emit(0xb500_0000 | u32::from(tag)); // cbnz tag, <slow>

        let expected = own;
        self.emit_state_access(expected, slot, true);
        self.emit_logic_reg_n(tag, found, expected, 0b10, false, OpWidth::W64)?; // eor
        let site = self.code.position();
        self.emit(0xb500_0000 | u32::from(tag)); // cbnz tag, <other distance>
        self.expecting.others.push(OtherDistance {
            site: (site, tag),
            resume: self.code.position(),
            slot,
            expected,
            found,
        });

        let index = if parts.index.is_none() && parts.offset == 0 {
            Some(parts.base)
        } else {
            self.emit_addsub_reg(expected, parts.base, expected, false, false, OpWidth::W64)?;
            parts.index
        };
        Ok(Some(FastTlbProbe {
            scratches,
            host_addr: expected,
            index,
            index_is_scaled: parts.index_is_scaled,
            offset: parts.offset,
            free: [tag, found],
            branch_sites: vec![(absent, SlowBranchKind::Cbnz(tag))],
            shared: None,
            recent: None,
            lookup: None,
        }))
    }

    /// Emit the code for loads that found another distance.
    pub(super) fn emit_other_distances(&mut self) -> Result<(), LowerError> {
        for other in std::mem::take(&mut self.expecting.others) {
            let (site, difference) = other.site;
            self.patch_compare_branch_to_current(site, difference, true)?;
            self.emit_mov_reg(other.expected, other.found, OpWidth::W64)?;
            self.emit_state_access(other.found, other.slot, false);
            self.emit_branch_to_offset(other.resume)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::recent_pages::tests::{at, load, lower_block, x};
    use super::*;
    use crate::ir::Terminator;
    use crate::ir::types::{BlockId, DispSize, MemWidth};

    /// The PC of the first load.
    const LOAD_PC: u64 = 0x1000;

    /// Whether a load from `addr` expects a distance if the block ends with
    /// `terminator` and the accesses at the PCs `scattered` often change their page.
    fn expects_distance(addr: &Address, terminator: Terminator, scattered: &[u64]) -> bool {
        let loads = [load(addr.clone(), MemWidth::B8)];
        let [words, behind] = lower_block(&loads, terminator, |lowerer| {
            lowerer.set_recent_pages(true);
            lowerer.set_scattered_accesses(scattered.iter().copied().collect());
        });
        let first = Aarch64GuestRegs::DISTANCES_OFFSET as u32 / 8;
        let slots = first..first + Aarch64GuestRegs::DISTANCES as u32;
        // LDR and STR X<t>, [X28, #offset]
        let uses = |words: &[u32], access: u32| {
            (words.iter())
                .filter(|&&word| word & 0xffc0_03e0 == access)
                .any(|word| slots.contains(&(word >> 10 & 0xfff)))
        };
        let expects = uses(&words, 0xf940_0380);
        assert!(!uses(&words, 0xf900_0380), "a hit changes the distance");
        assert_eq!(uses(&behind, 0xf900_0380), expects);
        expects
    }

    /// A branch that depends on the loaded value.
    fn branch() -> Terminator {
        Terminator::CondBranch {
            cond: x(0),
            true_target: BlockId(1),
            false_target: BlockId(1),
        }
    }

    #[test]
    fn a_scattered_load_that_decides_a_branch_expects_its_distance() {
        let indexed = |scale| Address::BaseIndexScale {
            base: Some(x(1)),
            index: x(2),
            scale,
            disp: 0,
            disp_size: DispSize::Auto,
        };
        for addr in [
            Address::Direct(x(1)),
            at(x(1), 0),
            at(x(17), 24),
            indexed(1),
            indexed(8),
        ] {
            assert!(expects_distance(&addr, branch(), &[LOAD_PC]), "{addr:?}");
            assert!(!expects_distance(&addr, branch(), &[]), "{addr:?}");
        }
        // An address that no host instruction makes from its parts.
        let sp = VReg::Arch(ArchReg::Arm(ArmReg::Sp));
        for addr in [at(x(1), 4), at(x(1), -8), at(sp, 8), indexed(4)] {
            assert!(!expects_distance(&addr, branch(), &[LOAD_PC]), "{addr:?}");
        }
    }

    #[test]
    fn other_loads_expect_nothing() {
        let end = Terminator::Branch { target: BlockId(1) };
        assert!(!expects_distance(&at(x(1), 0), end, &[LOAD_PC]));
    }
}
