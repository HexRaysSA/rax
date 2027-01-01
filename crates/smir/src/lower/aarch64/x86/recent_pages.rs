//! Accesses that look at the last page of their base register first.
//!
//! The [`RecentPages`] in front of each fast TLB have an entry for every base
//! register. An access loads its entry without knowing its address, so that the
//! host learns the host address of the operand as soon as the guest address is
//! there. It then needs neither the index of a table entry nor a wait for that
//! entry.
//!
//! The entry is right as long as the register stays in one page. Otherwise cold
//! code looks into the fast TLB and puts the page that it finds there into the
//! entry. It counts these changes, and
//! [`page_changes`](crate::runtime::page_changes) tells which instructions change
//! their page too often. They are in [`X86A64RegionOptions::scattered`] when their
//! region is compiled again and look into the fast TLB at once. The accesses to
//! [`moving_objects`](crate::optimize::moving_objects) are there from the start.
//!
//! The access itself is the same with every lookup. A page that is not in the fast
//! TLB leads to the runtime, so that each access faults and each write to code is
//! seen where it would be without a recent page.
//!
//! [`X86A64RegionOptions::scattered`]: super::X86A64RegionOptions::scattered

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::recent_pages::RecentPages;
use crate::ir::SmirBlock;
use crate::ir::types::{Address, VReg};
use crate::optimize::page_loops::single_operand;

use super::super::ResolvedTsoStrategy;
use super::super::x86_simd::RecentPage;
use super::asm::{Asm, Label, Logic, Shift};
use super::memory::{EffectiveAddress, HostAddress, PAGE_MASK, SegmentBase};
use super::state::guest_gpr;
use super::windows::Range;
use super::{ColdKind, READ_TLB, RegionEmitter, S0, S1, S2, STATE, WRITE_TLB};

/// Entries from here on belong to temporaries of an instruction and to registers of
/// Intel APX.
const OTHER_REGISTERS: usize = 16;
/// Entries of FS and GS without another register.
const SEGMENTS: usize = 22;
/// Entries from here on belong to pages that the instruction names.
const CONSTANTS: usize = 24;

/// Displacements from here on select the object, so that the register only is an
/// index in it.
const FAR: u64 = 1 << 16;

/// Entry for an address from these parts. `register` is the base, or the index if
/// there is no base.
pub(super) fn place(
    register: Option<usize>,
    segment: Option<SegmentBase>,
    displacement: i64,
) -> usize {
    let register = register.filter(|_| displacement.unsigned_abs() < FAR);
    match (register, segment) {
        (Some(register), _) if register < OTHER_REGISTERS => register,
        (Some(register), _) => {
            OTHER_REGISTERS + (register - OTHER_REGISTERS) % (SEGMENTS - OTHER_REGISTERS)
        }
        (None, Some(SegmentBase::FS)) => SEGMENTS,
        (None, Some(SegmentBase::GS)) => SEGMENTS + 1,
        _ => CONSTANTS + (displacement >> 12) as usize % (RecentPages::COUNT - CONSTANTS),
    }
}

/// Entry for the operand of an instruction that reads its address by itself.
fn place_of(address: &Address) -> Option<usize> {
    let number = |register: &VReg| match register {
        VReg::Virtual(id) => Some(OTHER_REGISTERS + id.0 as usize),
        register => guest_gpr(*register).map(usize::from),
    };
    Some(match address {
        Address::X86Addr32(address) | Address::X86Addr16(address) => place_of(address)?,
        Address::Direct(base) => place(Some(number(base)?), None, 0),
        Address::BaseOffset { base, offset, .. } => place(Some(number(base)?), None, *offset),
        Address::BaseIndexScale {
            base, index, disp, ..
        } => {
            let register = number(base.as_ref().unwrap_or(index))?;
            place(Some(register), None, i64::from(*disp))
        }
        Address::PcRel {
            offset,
            base: Some(base),
            ..
        } => place(None, None, base.wrapping_add(*offset as u64) as i64),
        Address::Absolute(address) => place(None, None, *address as i64),
        Address::SegmentRel {
            segment,
            base,
            index,
            disp,
            ..
        } => {
            let register = match base.as_ref().or(index.as_ref()) {
                Some(register) => Some(number(register)?),
                None => None,
            };
            place(register, SegmentBase::of(*segment).ok(), *disp)
        }
        _ => return None,
    })
}

/// A window whose range is not in the recent page of its base register.
#[derive(Clone, Copy, Debug)]
pub(super) struct ColdWindow {
    pub record: usize,
    /// Address of the range.
    pub address: EffectiveAddress,
    pub range: Range,
    /// Register that gets the host address.
    pub pointer: u8,
    /// Index of the entry.
    pub place: usize,
    /// Where each access of the window gets a lookup of its own.
    pub separate: Label,
    pub resume: Label,
}

impl Asm {
    /// Branch to `other` unless `bytes` bytes from `linear` are in the page of a recent
    /// entry with the guest page in `S1` and the distance in `distance`. Writes `S1`
    /// and `S2`.
    fn unless_recent_range(&mut self, linear: u8, distance: u8, bytes: u32, other: Label) {
        // The offset of the first byte in the page, with other bits above it if the
        // page is another one. An unused entry has them in its distance.
        let (kind, shift) = (Shift::Lsl, 64 - 12);
        self.eor(true, S1, S1, linear);
        self.logic(true, Logic::Orr, false, S1, S1, distance, kind, shift);
        // The sum does not have these bits if it wraps around.
        let encoded = self.try_addsub_imm(true, false, false, S2, S1, u64::from(bytes) - 1);
        debug_assert!(encoded);
        self.orr(true, S1, S1, S2);
        self.lsr_imm(true, S1, S1, 12);
        self.cbnz(true, S1, other);
    }
}

impl RegionEmitter<'_> {
    /// Index of the entry in which the current instruction looks for the page of
    /// `address`, if it does. The result of the region then names the instruction.
    pub(super) fn recent_place(&mut self, address: &EffectiveAddress) -> Option<usize> {
        self.uses_recent_page().then(|| address.recent_place())
    }

    /// The same for the memory operand of a vector instruction.
    pub(super) fn recent_page_of(&mut self, block: &SmirBlock) -> Option<RecentPage> {
        let place = single_operand(block).and_then(place_of)?;
        self.uses_recent_page().then_some(RecentPage {
            offset: RecentPages::offset(place),
            guest_pc: block.guest_pc,
        })
    }

    fn uses_recent_page(&mut self) -> bool {
        // Software that orders accesses looks at the alignment of each one, and its
        // barriers take longer than a lookup.
        let is_plain = matches!(
            self.options.tso,
            ResolvedTsoStrategy::Relaxed | ResolvedTsoStrategy::HardwareAppleTso
        );
        let guest_pc = self.records[self.insn.record].guest_pc;
        let is_used =
            self.options.recent_pages && is_plain && !self.options.scattered.contains(&guest_pc);
        if is_used {
            self.compared_pages.insert(guest_pc);
        }
        is_used
    }

    fn table(write: bool) -> u8 {
        if write { WRITE_TLB } else { READ_TLB }
    }

    /// Translate an operand of `1 << size` bytes with natural alignment in the recent
    /// page at `place`, or branch to `other`. The result uses `S2` and one of `S0` and
    /// the register that holds the address. `S1` is free afterwards.
    pub(super) fn emit_recent_translation(
        &mut self,
        address: &EffectiveAddress,
        size: u32,
        write: bool,
        place: usize,
        other: Label,
    ) -> HostAddress {
        let idle = self.idle_temp();
        let linear = self.emit_address(address, S0);
        let asm = &mut self.asm;
        asm.ldp_signed(S1, S2, Self::table(write), RecentPages::offset(place));
        let mut host = HostAddress::sum(S2, linear);
        let page = match idle {
            _ if linear != S0 => S0,
            Some(temp) => temp,
            None => {
                asm.add(true, S2, S2, S0);
                host = HostAddress::register(S2);
                S0
            }
        };
        // The entry has no bits below the number of the page unless it is unused.
        // Those of the address there have to go before the comparison, because an
        // unused entry is no page but could equal an unaligned address.
        let mask = PAGE_MASK | ((1 << size) - 1);
        let encoded = asm.try_logic_imm(true, Logic::And, page, linear, mask);
        debug_assert!(encoded);
        asm.eor(true, S1, S1, page);
        asm.cbnz(true, S1, other);
        host
    }

    /// Translate an operand of `1 << size` bytes of any alignment that is not in the
    /// recent page at `place`. That becomes its page. The branch to `miss` leaves the
    /// entry alone. The result uses `S2` only, and the other scratch registers are
    /// free afterwards.
    pub(super) fn emit_other_page(
        &mut self,
        record: usize,
        address: &EffectiveAddress,
        size: u32,
        write: bool,
        place: usize,
        miss: Label,
    ) -> HostAddress {
        let linear = self.emit_address(address, S0);
        self.emit_entry(linear, write, S2);
        self.emit_page_test(linear, 1 << size, miss);
        self.emit_new_page(record, write, S2, place);
        self.asm.mov(true, S1, S2);
        let linear = self.emit_address(address, S0);
        self.asm.add(true, S2, S1, linear);
        HostAddress::register(S2)
    }

    /// Put the page in `S0` and its distance into the entry at `place`, and count the
    /// change for the instruction of `record`. Writes `S1`.
    fn emit_new_page(&mut self, record: usize, write: bool, distance: u8, place: usize) {
        const LEFT: usize = Aarch64GuestRegs::PAGE_CHANGES_LEFT_OFFSET as usize;
        const LAST: usize = Aarch64GuestRegs::PAGE_CHANGE_PC_OFFSET as usize;
        let guest_pc = self.records[record].guest_pc;
        let asm = &mut self.asm;
        let entry = RecentPages::offset(place);
        asm.stp_signed(S0, distance, Self::table(write), entry);
        asm.ldr(3, S1, STATE, LEFT);
        asm.add_imm(true, S1, S1, -1, S1);
        asm.str(3, S1, STATE, LEFT);
        let go_on = asm.label();
        asm.cbnz(true, S1, go_on);
        asm.movi(S1, guest_pc);
        asm.str(3, S1, STATE, LAST);
        asm.bind(go_on);
    }

    /// Open a window of `range` at `address` with the recent page at `place`. Its
    /// accesses get lookups of their own at `separate` if the range is not in one page
    /// of the fast TLB. The scratch registers are free afterwards.
    pub(super) fn emit_recent_window(
        &mut self,
        address: &EffectiveAddress,
        range: Range,
        pointer: u8,
        place: usize,
        separate: Label,
    ) {
        let resume = self.asm.label();
        let window = ColdWindow {
            record: self.insn.record,
            address: *address,
            range,
            pointer,
            place,
            separate,
            resume,
        };
        let other = self.cold_stub(ColdKind::OtherWindowPage(window));
        let linear = self.emit_address(address, S0);
        let asm = &mut self.asm;
        let entry = RecentPages::offset(place);
        asm.ldp_signed(S1, pointer, Self::table(range.writes), entry);
        asm.unless_recent_range(linear, pointer, range.bytes, other);
        asm.add(true, pointer, pointer, linear);
        asm.bind(resume);
    }

    /// Open a window whose range is not in the recent page.
    pub(super) fn emit_other_window_page(&mut self, window: ColdWindow) {
        let ColdWindow {
            record,
            address,
            range,
            pointer,
            place,
            separate,
            resume,
        } = window;
        let linear = self.emit_address(&address, S0);
        self.emit_entry(linear, range.writes, pointer);
        self.emit_page_test(linear, range.bytes, separate);
        self.emit_new_page(record, range.writes, pointer, place);
        let linear = self.emit_address(&address, S0);
        self.asm.add(true, pointer, pointer, linear);
        self.asm.b(resume);
    }
}
