//! Comparison of an address with the last page that its base register accessed.
//!
//! An inline probe of the fast TLB in a linked region starts with the entry of
//! the base register in [`A64RecentPages`], if the runtime maintains these. A
//! processor finds that entry without the address, so the access of a hit does
//! not wait for a load that depends on it. An access to another page probes the
//! whole table out of line and makes its page the recent one.
//!
//! The comparison changes no flags. It either requires an aligned address, for
//! which one mask covers the page number and the alignment, or compares the page
//! numbers of the first and the last byte as well. A misaligned access that the
//! first form refuses finds its entry in the table.
//!
//! The code out of line also counts how often it runs. An access that needs it
//! most of the time is faster if it probes the table in the first place, see
//! [`Aarch64Lowerer::set_scattered_accesses`].

use crate::abi::aarch64::recent_pages::{A64FastTlbTable, A64RecentPages};
use crate::abi::aarch64::{A64_FAST_TLB_BITS, Aarch64GuestRegs};
use crate::hash::FastHashSet;
use crate::ir::types::{Address, ArchReg, ArmReg, OpWidth, VReg};
use crate::lower::LowerError;

use super::Aarch64Lowerer;
use super::fast_tlb::FastTlbProbe;

const PAGE_BYTES: u32 = 4096;
const PAGE_MASK: i64 = !(PAGE_BYTES as i64 - 1);

/// A probe that continues out of line if the page is not the recent one.
pub(super) struct RecentMiss {
    /// The branch, which is taken unless `difference` is 0.
    site: usize,
    difference: u8,
    /// Where the access continues with the entry of its page.
    resume: usize,
    /// Guest PC of the access, or of the first one of a run.
    guest_pc: u64,
    /// Offset of the pointer to the table in the state.
    table: i32,
    /// Offset of the recent page from the table.
    page: i32,
    addr: Address,
    bytes: u32,
    /// The register that holds the guest address, if there is one.
    held: Option<u8>,
    /// The register for the host address. The access adds the two parts itself
    /// if there is none.
    host_addr: Option<u8>,
    /// The scratch registers and the bytes on the stack.
    scratches: [u8; 3],
    stack_bytes: u32,
}

/// How a probe finds out that all bytes of an access are in the recent page.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Check {
    Aligned,
    BothEnds,
}

/// Number of the base register of `addr` among the recent pages, and the
/// constant distance of the address from its registers.
fn base_register(addr: &Address) -> Option<(u8, i64)> {
    let (base, offset) = match *addr {
        Address::Direct(base) => (base, 0),
        Address::BaseOffset { base, offset, .. } => (base, offset),
        Address::BaseIndexScale {
            base: Some(base),
            disp,
            ..
        } => (base, disp.into()),
        _ => return None,
    };
    match base {
        VReg::Arch(ArchReg::Arm(ArmReg::X(number @ 0..=30))) => Some((number, offset)),
        VReg::Arch(ArchReg::Arm(ArmReg::Sp)) => Some((31, offset)),
        _ => None,
    }
}

impl Aarch64Lowerer {
    /// Compare addresses with [`A64RecentPages`] first. The TLB pointers of the
    /// state then have to be those of [`A64FastTlbTable`]. Only linked regions
    /// use this, and not for a memory with allocation tags.
    pub fn set_recent_pages(&mut self, enable: bool) {
        self.recent_pages = enable;
    }

    /// The accesses at these guest PCs change their page most of the time, so
    /// they probe the whole table at once.
    pub fn set_scattered_accesses(&mut self, accesses: FastHashSet<u64>) {
        self.scattered_accesses = accesses;
    }

    /// Probe the TLB at `table` of the state for `bytes` bytes at `addr`, like
    /// `emit_range_probe`, with the recent page of the base register first.
    /// Returns `None` if this probe has no such form.
    ///
    /// Without `result`, the access of a single element has to look at
    /// [`FastTlbProbe::index`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_emit_recent_probe(
        &mut self,
        guest_pc: u64,
        table: i32,
        addr: &Address,
        operands: &[VReg],
        bytes: u32,
        elements: u32,
        result: Option<u8>,
    ) -> Result<Option<FastTlbProbe>, LowerError> {
        let is_in_block = self
            .linked
            .as_ref()
            .is_some_and(|linked| linked.probes.is_in_block());
        if !self.recent_pages
            || !is_in_block
            || self.mem_helper_addr_width != OpWidth::W64
            || self.scattered_accesses.contains(&guest_pc)
        {
            return Ok(None);
        }
        let Some((base, offset)) = base_register(addr) else {
            return Ok(None);
        };
        let held = self.held_address_register(addr);
        let is_single = result.is_none() && elements == 1;
        let check = if is_single && held.is_some() && matches!(bytes, 1 | 2 | 4 | 8) {
            Check::Aligned
        } else if held.is_some() || result.is_some() {
            Check::BothEnds
        } else if bytes.is_power_of_two()
            && offset % i64::from(bytes) == 0
            && (is_single || bytes >= 16)
        {
            // There is no register for the other form. The address is probably
            // aligned: 8 bytes in two elements are not, but the slots that
            // larger pairs usually access are.
            Check::Aligned
        } else {
            return Ok(None);
        };

        let avoid = self.access_registers(addr, operands);
        let scratches = self.take_scratches(&avoid, 3, true)?;
        let stack_bytes = scratches.stack_bytes();
        let registers = [0, 1, 2].map(|index| scratches.registers[index]);
        let [own, addend, tag] = registers;
        if held.is_none() {
            self.emit_fast_tlb_addr(addr, own, tag, stack_bytes)?;
        }
        let va = held.unwrap_or(own);
        let page = A64FastTlbTable::RECENT_OFFSET + A64RecentPages::page_offset(base);
        let pointer = self.emit_slot_value(table as u32, addend);
        self.emit_page_entry(tag, addend, pointer, page, true);

        // Without `result`, a register that holds the address is free until the
        // comparison needs it.
        let host_addr = match (result, held) {
            (Some(result), _) => Some(result),
            (None, Some(_)) if is_single => None,
            (None, _) => Some(addend),
        };
        let adds_first = held.is_none();
        if adds_first && let Some(host_addr) = host_addr {
            self.emit_addsub_reg(host_addr, va, addend, false, false, OpWidth::W64)?;
        }
        // This register holds nothing that is needed again. With the second form,
        // the host address is in `result`.
        let free = match (held, check) {
            (Some(_), _) | (None, Check::Aligned) => own,
            (None, Check::BothEnds) => addend,
        };
        let mask = match check {
            Check::Aligned => !i64::from(PAGE_BYTES - bytes),
            Check::BothEnds => PAGE_MASK,
        };
        self.emit_logic_imm_mask(free, va, 0b00, mask, OpWidth::W64)?;
        self.emit_logic_reg_n(tag, tag, free, 0b10, false, OpWidth::W64)?; // eor
        if check == Check::BothEnds && bytes > 1 {
            let beyond = i64::from(bytes - 1);
            self.emit_addsub_imm(free, va, beyond, false, false, OpWidth::W64)?;
            self.emit_logic_reg_n(free, free, va, 0b10, false, OpWidth::W64)?; // eor
            // orr tag, tag, free, lsr #12
            self.emit_logic_shifted(tag, tag, free, 0b01, false, 0b01, 12, OpWidth::W64)?;
        }
        let site = self.code.position();
        self.emit(0xb500_0000 | u32::from(tag)); // cbnz tag, <miss>
        if !adds_first && let Some(host_addr) = host_addr {
            self.emit_addsub_reg(host_addr, va, addend, false, false, OpWidth::W64)?;
        }

        let miss = RecentMiss {
            site,
            difference: tag,
            resume: self.code.position(),
            guest_pc,
            table,
            page,
            addr: addr.clone(),
            bytes,
            held,
            host_addr,
            scratches: registers,
            stack_bytes,
        };
        Ok(Some(FastTlbProbe {
            scratches,
            host_addr: host_addr.unwrap_or(addend),
            index: host_addr.is_none().then_some(va),
            index_is_scaled: false,
            offset: 0,
            free: [tag, own],
            branch_sites: Vec::new(),
            shared: None,
            recent: Some(miss),
        }))
    }

    /// Probe the whole table for an access whose page was not the recent one.
    /// Returns the branch for an access that misses here as well, which is taken
    /// unless the returned register is 0.
    pub(super) fn emit_recent_miss(
        &mut self,
        miss: &RecentMiss,
    ) -> Result<(usize, u8), LowerError> {
        let [own, addend, tag] = miss.scratches;
        self.patch_compare_branch_to_current(miss.site, miss.difference, true)?;
        if miss.held.is_none() {
            self.emit_fast_tlb_addr(&miss.addr, own, tag, miss.stack_bytes)?;
        }
        let va = miss.held.unwrap_or(own);

        // The entry for the first byte has to belong to the page of the last one.
        let table = self.emit_slot_value(miss.table as u32, addend);
        let last_bit = 12 + A64_FAST_TLB_BITS - 1;
        self.emit_bitfield(tag, va, 0b10, 12, last_bit, OpWidth::W64)?;
        self.emit_addsub_shifted(addend, table, tag, false, false, 0, 4, OpWidth::W64)?;
        self.emit_page_entry(tag, addend, addend, 0, true);
        let beyond = i64::from(miss.bytes - 1);
        self.emit_addsub_imm(own, va, beyond, false, false, OpWidth::W64)?;
        self.emit_logic_imm_mask(own, own, 0b00, PAGE_MASK, OpWidth::W64)?;
        self.emit_logic_reg_n(own, own, tag, 0b10, false, OpWidth::W64)?; // eor
        let absent = self.code.position();
        self.emit(0xb500_0000 | u32::from(own)); // cbnz own, <absent>

        let table = self.emit_slot_value(miss.table as u32, own);
        self.emit_page_entry(tag, addend, table, miss.page, false);
        if let Some(host_addr) = miss.host_addr {
            if miss.held.is_none() {
                self.emit_fast_tlb_addr(&miss.addr, own, tag, miss.stack_bytes)?;
            }
            self.emit_addsub_reg(host_addr, va, addend, false, false, OpWidth::W64)?;
        }

        // Count the change of the page. The access that reaches 0 leaves its PC.
        let left = Aarch64GuestRegs::PAGE_CHANGES_LEFT_OFFSET as u32;
        self.emit_state_access(tag, left, true);
        self.emit_addsub_imm(tag, tag, 1, true, false, OpWidth::W64)?;
        self.emit_state_access(tag, left, false);
        let distance = Self::branch_scaled_imm(self.code.position(), miss.resume, 19)?;
        self.emit(0xb500_0000 | distance << 5 | u32::from(tag)); // cbnz tag, <resume>
        self.emit_mov_imm(tag, miss.guest_pc as i64, OpWidth::W64)?;
        let pc = Aarch64GuestRegs::PAGE_CHANGE_PC_OFFSET as u32;
        self.emit_state_access(tag, pc, false);
        self.emit_branch_to_offset(miss.resume)?;
        Ok((absent, own))
    }

    /// Load or store the entry of a page at `offset` bytes from `base`.
    pub(super) fn emit_page_entry(
        &mut self,
        tag: u8,
        addend: u8,
        base: u8,
        offset: i32,
        load: bool,
    ) {
        debug_assert!((-512..=504).contains(&offset) && offset % 8 == 0);
        // LDP/STP (signed offset) of X registers.
        let opcode: u32 = if load { 0xa940_0000 } else { 0xa900_0000 };
        let scaled = (offset / 8) as u32 & 0x7f;
        self.emit(
            opcode | scaled << 15 | u32::from(addend) << 10 | u32::from(base) << 5 | u32::from(tag),
        );
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::ir::ops::{OpKind, SmirOp};
    use crate::ir::types::{
        BlockId, DispSize, FunctionId, MemWidth, OpId, SignExtend, VecWidth, VirtualId,
    };
    use crate::ir::{SmirBlock, SmirFunction, Terminator};
    use crate::lower::SmirLowerer;
    use crate::lower::aarch64::A64LinkedRegion;

    pub(in crate::lower::aarch64) fn x(number: u8) -> VReg {
        VReg::Arch(ArchReg::Arm(ArmReg::X(number)))
    }

    pub(in crate::lower::aarch64) fn at(base: VReg, offset: i64) -> Address {
        Address::BaseOffset {
            base,
            offset,
            disp_size: DispSize::Auto,
        }
    }

    pub(in crate::lower::aarch64) fn load(addr: Address, width: MemWidth) -> OpKind {
        OpKind::Load {
            dst: x(0),
            addr,
            width,
            sign: SignExtend::Zero,
        }
    }

    /// The words of a block with these operations, and those behind the blocks.
    fn lower(operations: &[OpKind], recent_pages: bool) -> [Vec<u32>; 2] {
        lower_with(operations, |lowerer| lowerer.set_recent_pages(recent_pages))
    }

    fn lower_with(
        operations: &[OpKind],
        configure: impl FnOnce(&mut Aarch64Lowerer),
    ) -> [Vec<u32>; 2] {
        let end = Terminator::Branch { target: BlockId(1) };
        lower_block(operations, end, configure)
    }

    /// Lower a block that ends with `terminator` and is followed by `BlockId(1)`.
    pub(in crate::lower::aarch64) fn lower_block(
        operations: &[OpKind],
        terminator: Terminator,
        configure: impl FnOnce(&mut Aarch64Lowerer),
    ) -> [Vec<u32>; 2] {
        let mut block = SmirBlock::new(BlockId(0), 0x1000);
        for (index, kind) in operations.iter().enumerate() {
            let pc = 0x1000 + 4 * index as u64;
            block.push_op(SmirOp::new(OpId(index as u16), pc, kind.clone()));
        }
        block.set_terminator(terminator);
        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
        function.blocks = vec![block, SmirBlock::new(BlockId(1), 0x2000)];

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.set_hybrid_state_regs(true);
        lowerer.set_mem_helpers(true);
        lowerer.set_atomic_pair_helpers(true);
        lowerer.set_fast_tlb(true);
        configure(&mut lowerer);
        lowerer.set_native_exits([(BlockId(1), 0x2000)].into());
        lowerer.set_linked_region(A64LinkedRegion {
            entry_pc: 0x1000,
            longest_pass: 100,
            ..Default::default()
        });
        let result = lowerer.lower_function(&function).expect("lower the block");
        let code = lowerer.finalize().expect("finalize the code");
        let [start, end] = [0, 1].map(|block| result.block_offsets[&BlockId(block)]);
        [&code[start..end], &code[end..]].map(|bytes| {
            bytes
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect()
        })
    }

    /// `ubfx x, x, #12, #10`, which makes the number of a table entry.
    fn selects_entry(word: &u32) -> bool {
        word & 0xffff_fc00 == 0xd34c_5400
    }

    #[test]
    fn a_hit_needs_no_entry_that_depends_on_the_address() {
        let sp = VReg::Arch(ArchReg::Arm(ArmReg::Sp));
        let indexed = Address::BaseIndexScale {
            base: Some(x(1)),
            index: x(2),
            scale: 8,
            disp: 0,
            disp_size: DispSize::Auto,
        };
        let vector = OpKind::VLoad {
            dst: VReg::Arch(ArchReg::Arm(ArmReg::V(3))),
            addr: at(x(1), 0),
            width: VecWidth::V128,
        };
        let pair = |addr| OpKind::LoadPair {
            dst1: x(3),
            dst2: x(4),
            addr,
            width: MemWidth::B8,
        };
        for (name, operations) in [
            ("byte", vec![load(at(x(1), 0), MemWidth::B1)]),
            ("doubleword", vec![load(at(x(1), 0), MemWidth::B8)]),
            ("offset", vec![load(at(x(1), 24), MemWidth::B8)]),
            ("index", vec![load(indexed, MemWidth::B8)]),
            ("vector", vec![vector]),
            ("stack", vec![pair(at(sp, 16))]),
            (
                "run",
                [0, 8, 16]
                    .map(|offset| load(at(x(1), offset), MemWidth::B8))
                    .to_vec(),
            ),
        ] {
            let [table, _] = lower(&operations, false);
            assert_eq!(
                table.iter().filter(|word| selects_entry(word)).count(),
                1,
                "{name}"
            );
            let [recent, behind] = lower(&operations, true);
            assert!(!recent.iter().any(|word| selects_entry(word)), "{name}");
            assert!(behind.iter().any(selects_entry), "{name}");
            assert!(
                recent.len() <= table.len(),
                "{name}: {} words",
                recent.len()
            );
        }
    }

    #[test]
    fn an_aligned_access_is_compared_in_two_instructions() {
        let [words, _] = lower(&[load(at(x(1), 0), MemWidth::B8)], true);
        let expected = [
            0xf941_f391, // ldr x17, [x28, #992]
            0xa961_4630, // ldp x16, x17, [x17, #-496]
            0x9274_d83e, // and x30, x1, #0xfffffffffffff007
            0xca1e_0210, // eor x16, x16, x30
            words[4],    // cbnz x16, <miss>
            0xf861_6a20, // ldr x0, [x17, x1]
        ];
        assert_eq!(words, expected);
        assert_eq!(words[4] & 0xff80_001f, 0xb500_0010);
    }

    #[test]
    fn a_change_of_the_page_is_counted() {
        let [words, behind] = lower(&[load(at(x(1), 0), MemWidth::B8)], true);
        let slots = [
            Aarch64GuestRegs::PAGE_CHANGES_LEFT_OFFSET,
            Aarch64GuestRegs::PAGE_CHANGE_PC_OFFSET,
        ];
        // The unsigned offset of LDR and STR is in units of 8 bytes, and X28
        // points to the state.
        let [left, pc] = slots.map(|offset| (offset as u32 / 8) << 10 | 28 << 5);
        let count = |words: &[u32], access: u32| {
            let accesses = words.iter().filter(|&&word| word & !0x1f == access);
            accesses.count()
        };
        for access in [0xf940_0000 | left, 0xf900_0000 | left, 0xf900_0000 | pc] {
            assert_eq!(count(&words, access), 0, "{access:#x}");
            assert_eq!(count(&behind, access), 1, "{access:#x}");
        }
        let counted = behind
            .iter()
            .position(|word| word & !0x1f == 0xf900_0000 | left);
        let at = counted.expect("the store of the count");
        let register = behind[at] & 0x1f;
        // sub register, register, #1
        assert_eq!(behind[at - 1], 0xd100_0400 | register << 5 | register);
        // cbnz register, <resume>
        assert_eq!(behind[at + 1] & 0xff00_001f, 0xb500_0000 | register);
        // movz register, #0x1000
        assert_eq!(behind[at + 2], 0xd282_0000 | register);
    }

    #[test]
    fn a_scattered_access_uses_the_table_at_once() {
        let loads = [1, 2].map(|base| load(at(x(base), 0), MemWidth::B8));
        let scattered = |accesses: &[u64]| {
            lower_with(&loads, |lowerer| {
                lowerer.set_recent_pages(true);
                lowerer.set_scattered_accesses(accesses.iter().copied().collect());
            })
        };
        let entries = |words: &[u32]| words.iter().filter(|word| selects_entry(word)).count();
        let [words, behind] = scattered(&[0x1004]);
        assert_eq!([entries(&words), entries(&behind)], [1, 1]);
        assert_eq!(scattered(&[0x1000, 0x1004]), lower(&loads, false));
        assert_eq!(scattered(&[0x1008]), lower(&loads, true));
    }

    #[test]
    fn accesses_that_are_probably_misaligned_use_the_table() {
        for operation in [
            load(at(x(1), 4), MemWidth::B8),
            load(at(VReg::Virtual(VirtualId(0)), 0), MemWidth::B8),
        ] {
            let [words, _] = lower(&[operation], true);
            assert_eq!(words.iter().filter(|word| selects_entry(word)).count(), 1);
        }
    }
}
