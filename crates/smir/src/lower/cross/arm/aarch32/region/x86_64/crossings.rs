//! [Accesses to two pages](super::super::crossings) on x86-64 hosts.

use super::super::crossings::Apart;
use super::super::emit::Label;
use super::asm::{Arith, Assembler, Cond, RAX, RCX, RDI, RDX, RSI, Reg, Rm, ShiftOp};
use super::memory::{ENTRY_ADDEND, ENTRY_PAGE, ENTRY_SHIFT};
use super::recent_pages::Span;
use super::{Emitter, STATE, Stub, state};
use crate::abi::aarch32::region::{A32_PAGE_SHIFT, A32_TLB_ENTRIES, A32NativeState};

// The fields of `crossing_kept`.
const ADDRESS: Rm = state(A32NativeState::CROSSING_KEPT_OFFSET);
/// What turns an address in the first page into its host address.
const FIRST_DISTANCE: Rm = state(A32NativeState::CROSSING_KEPT_OFFSET + 8);
const SECOND_DISTANCE: Rm = state(A32NativeState::CROSSING_KEPT_OFFSET + 16);

/// An access that has missed the inline probe.
pub(super) struct Crossing {
    entry: Label,
    /// The code behind the probe.
    resume: Label,
    slow: Label,
    lookup: Label,
    size: u32,
    apart: Apart,
}

/// The code of a region that looks for two pages in a table, for the tables that need
/// it.
#[derive(Default)]
pub(super) struct Lookups(Vec<(u32, Label)>);

impl Emitter {
    /// Like [`Self::probe`] for an access that can lie in two pages. Uses the same
    /// registers.
    pub(super) fn probe_pages(&mut self, span: Span, table: u32, slow: Label) {
        let Span {
            size, align_mask, ..
        } = span;
        let tables = [
            A32NativeState::READ_TABLE_OFFSET,
            A32NativeState::WRITE_TABLE_OFFSET,
        ];
        if !Self::can_cross(size, align_mask) || !tables.contains(&table) {
            self.probe(size, align_mask, table, slow);
            return;
        }
        let entry = self.asm.new_label();
        let resume = self.asm.new_label();
        self.check_alignment(align_mask, slow);
        self.find_page(size, table, entry);
        self.asm.bind(resume);
        let crossing = self.crossing(entry, resume, slow, span, table);
        self.stubs.push(Stub::Crossing(crossing));
    }

    /// Whether an access can lie in two pages.
    pub(super) fn can_cross(size: u32, align_mask: u32) -> bool {
        size - 1 > align_mask
    }

    /// The code at `entry` for an access that `table` has no entry for, unless it lies in
    /// two pages. `resume` is behind the probe.
    pub(super) fn crossing(
        &mut self,
        entry: Label,
        resume: Label,
        slow: Label,
        span: Span,
        table: u32,
    ) -> Crossing {
        Crossing {
            entry,
            resume,
            slow,
            lookup: self.lookup_of(table),
            size: span.size,
            apart: span.apart,
        }
    }

    fn lookup_of(&mut self, table: u32) -> Label {
        let known = self.lookups.0.iter().find(|(known, _)| *known == table);
        if let Some(&(_, label)) = known {
            return label;
        }
        let label = self.asm.new_label();
        self.lookups.0.push((table, label));
        label
    }

    /// Emits the code out of line for one access.
    pub(super) fn cross(&mut self, crossing: Crossing) {
        let Crossing {
            entry,
            resume,
            slow,
            lookup,
            size,
            apart,
        } = crossing;
        self.asm.bind(entry);
        self.asm.call(lookup);
        // A store that has a branch stays with the runtime.
        let store = match apart {
            Apart::Store { end } => self.asm.code_between(resume, end).map(|code| (code, end)),
            Apart::Serve | Apart::Load => None,
        };
        if store.is_none() && !matches!(apart, Apart::Load) {
            self.asm.jcc(Cond::NotEqual, slow);
            self.asm.arith_64(Arith::Add, RAX, FIRST_DISTANCE);
            self.asm.jmp(resume);
            return;
        }
        let contiguous = self.asm.new_label();
        self.asm.jcc(Cond::Equal, contiguous);
        self.asm.test(Rm::Reg(RDX), RDX);
        self.asm.jcc(Cond::Equal, slow);
        if let Some((code, end)) = store {
            load_buffer(&mut self.asm, RAX);
            self.asm.repeat(&code);
            self.copy_pages(size, A32NativeState::STORE_CROSSING_OFFSET);
            self.asm.jmp(end);
        } else {
            self.copy_pages(size, A32NativeState::LOAD_CROSSING_OFFSET);
            self.asm.jmp(resume);
        }
        self.asm.bind(contiguous);
        self.asm.arith_64(Arith::Add, RAX, FIRST_DISTANCE);
        self.asm.jmp(resume);
    }

    /// Calls the code of [`compile_copy`] whose address is at `routine` in the state.
    fn copy_pages(&mut self, size: u32, routine: u32) {
        self.asm.mov_imm(Rm::Reg(RCX), size);
        self.asm.call_indirect(state(routine));
    }

    /// Emits the code that looks for the page of the address in EAX and the next one.
    /// ZF tells whether both have the same distance. If it is clear, EDX is zero if the
    /// table does not have both. The fields of the state have what [`compile_copy`]
    /// needs. Uses RCX.
    pub(super) fn emit_lookups(&mut self) {
        const PAGE: Rm = Rm::Reg(RDX);
        for (table, label) in std::mem::take(&mut self.lookups).0 {
            let missing = self.asm.new_label();
            self.asm.bind(label);
            self.asm.store_64(ADDRESS, RAX);
            self.asm.mov(RDX, Rm::Reg(RAX));
            self.asm.shift_imm(ShiftOp::Shr, PAGE, A32_PAGE_SHIFT as u8);
            self.compare_tag(table);
            self.asm.jcc(Cond::NotEqual, missing);
            self.asm.mov_64(RCX, ENTRY_ADDEND);
            self.asm.store_64(FIRST_DISTANCE, RCX);
            // No entry has the page behind the last one.
            self.asm.arith_imm_64(Arith::Add, PAGE, 1);
            self.compare_tag(table);
            self.asm.jcc(Cond::NotEqual, missing);
            self.asm.mov_64(RCX, ENTRY_ADDEND);
            self.asm.store_64(SECOND_DISTANCE, RCX);
            self.asm.arith_64(Arith::Cmp, RCX, FIRST_DISTANCE);
            self.asm.ret();
            self.asm.bind(missing);
            // Keeps ZF clear.
            self.asm.mov_imm(PAGE, 0);
            self.asm.ret();
        }
    }

    /// Points RCX to the entry for the page in RDX and compares its tag.
    fn compare_tag(&mut self, table: u32) {
        const SLOT: Rm = Rm::Reg(RCX);
        self.asm.mov(RCX, Rm::Reg(RDX));
        self.asm
            .arith_imm(Arith::And, SLOT, A32_TLB_ENTRIES as u32 - 1);
        self.asm.shift_imm(ShiftOp::Shl, SLOT, ENTRY_SHIFT);
        self.asm.arith_64(Arith::Add, RCX, state(table));
        self.asm.cmp_mem_64(ENTRY_PAGE, RDX);
    }
}

/// Sets `register` to the address of the bytes of an access to two pages.
fn load_buffer(asm: &mut Assembler, register: Reg) {
    let offset = A32NativeState::CROSSING_BYTES_OFFSET as i32;
    asm.mov_64(register, Rm::Reg(STATE));
    asm.arith_imm_64(Arith::Add, Rm::Reg(register), offset);
}

/// Emits the code that copies as many bytes as ECX says between two pages and the buffer
/// in the state. After a load, RAX is the address of the buffer. Uses RDX, and keeps the
/// guest registers. Returns the position of the code.
pub(super) fn compile_copy(asm: &mut Assembler, is_store: bool) -> usize {
    // The registers of the string instructions, which the host has set to go up.
    const SOURCE: Reg = RSI;
    const DESTINATION: Reg = RDI;
    const PAGE_MASK: u32 = (1 << A32_PAGE_SHIFT) - 1;
    /// The bytes that are left in the first page, times minus one.
    const LEFT: Rm = Rm::Reg(RDX);
    let (guest, buffer) = if is_store {
        (DESTINATION, SOURCE)
    } else {
        (SOURCE, DESTINATION)
    };
    let start = asm.position();
    let [words, halves, bytes, done] = std::array::from_fn(|_| asm.new_label());
    asm.push(SOURCE);
    asm.push(DESTINATION);
    asm.mov_64(guest, ADDRESS);
    asm.mov(RDX, Rm::Reg(guest));
    asm.arith_imm(Arith::Or, LEFT, !PAGE_MASK);
    asm.mov(RAX, Rm::Reg(guest));
    asm.arith(Arith::Or, RAX, Rm::Reg(RCX));
    // ECX has the bytes in the second page from here.
    asm.arith(Arith::Add, RCX, LEFT);
    asm.arith_64(Arith::Add, guest, FIRST_DISTANCE);
    load_buffer(asm, buffer);
    asm.test_imm_8(Rm::Reg(RAX), 1);
    asm.jcc(Cond::NotEqual, bytes);
    asm.test_imm_8(Rm::Reg(RAX), 2);
    asm.jcc(Cond::NotEqual, halves);
    for (unit, entry) in [(4, words), (2, halves), (1, bytes)] {
        let second = asm.new_label();
        asm.bind(entry);
        asm.move_string(unit);
        asm.arith_imm(Arith::Add, LEFT, unit);
        asm.jcc(Cond::NotEqual, entry);
        asm.arith_64(Arith::Sub, guest, FIRST_DISTANCE);
        asm.arith_64(Arith::Add, guest, SECOND_DISTANCE);
        asm.bind(second);
        asm.move_string(unit);
        asm.arith_imm(Arith::Sub, Rm::Reg(RCX), unit);
        asm.jcc(Cond::NotEqual, second);
        asm.jmp(done);
    }
    asm.bind(done);
    asm.pop(DESTINATION);
    asm.pop(SOURCE);
    if !is_store {
        load_buffer(asm, RAX);
    }
    asm.ret();
    start
}
