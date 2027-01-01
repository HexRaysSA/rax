//! [Accesses to two pages](super::super::crossings) on AArch64 hosts.

use super::super::crossings::Apart;
use super::super::emit::Label;
use super::asm::{Assembler, LogicalImmediate, Pair, Reg, Shift, Shifted, Transfer};
use super::recent_pages::Span;
use super::{
    AddImmediate, Emitter, READ_TABLE, STATE, Stub, T0, T1, T2, T3, T5, WRITE_TABLE, add_immediate,
};
use crate::abi::aarch32::region::{
    A32_PAGE_SHIFT, A32_TLB_ENTRIES, A32NativeState, A32TranslationTable,
};

/// The register that a call changes. It has the host address of a window.
const LINK: Reg = 30;

// The fields of `crossing_kept`.
const ADDRESS: u32 = A32NativeState::CROSSING_KEPT_OFFSET;
/// What turns an address in the first page into its host address.
const FIRST_DISTANCE: u32 = ADDRESS + 8;
const SECOND_DISTANCE: u32 = ADDRESS + 16;
const GUEST_REGISTER: u32 = ADDRESS + 24;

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
pub(super) struct Lookups(Vec<(Reg, Label)>);

impl Emitter {
    /// Like [`Self::probe`] for an access that can lie in two pages. Also uses [`T3`]
    /// and [`T5`].
    pub(super) fn probe_pages(&mut self, span: Span, table: Reg, slow: Label) {
        let Span {
            size, align_mask, ..
        } = span;
        if !Self::can_cross(size, align_mask) || ![READ_TABLE, WRITE_TABLE].contains(&table) {
            self.probe(size, align_mask, table, slow);
            return;
        }
        let entry = self.asm.new_label();
        let resume = self.asm.new_label();
        self.check_alignment(align_mask, slow);
        self.find_page(size, table, entry);
        self.asm.bind(resume);
        let crossing = self.crossing(entry, resume, slow, span, table);
        self.push_stub(Stub::Crossing(crossing));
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
        table: Reg,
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

    fn lookup_of(&mut self, table: Reg) -> Label {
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
        self.asm.mov_x(T5, LINK);
        self.asm.bl(lookup);
        self.asm.mov_x(LINK, T5);
        self.asm.cbnz_x(T0, slow);
        // A store that has a branch stays with the runtime.
        let store = match apart {
            Apart::Store { end } => self.asm.code_between(resume, end).map(|code| (code, end)),
            Apart::Serve | Apart::Load => None,
        };
        if let Some((code, end)) = store {
            self.asm.cbz_x(T3, resume);
            point_at_buffer(&mut self.asm);
            self.asm.repeat(&code);
            self.copy_pages(size, A32NativeState::STORE_CROSSING_OFFSET);
            self.asm.b(end);
            return;
        }
        if matches!(apart, Apart::Load) {
            self.asm.cbz_x(T3, resume);
            self.copy_pages(size, A32NativeState::LOAD_CROSSING_OFFSET);
        } else {
            self.asm.cbnz_x(T3, slow);
        }
        self.asm.b(resume);
    }

    /// Calls the code of [`compile_copy`] whose address is at `routine` in the state.
    fn copy_pages(&mut self, size: u32, routine: u32) {
        self.asm.constant(T0, size);
        self.asm.mov_x(T5, LINK);
        self.asm.transfer(Transfer::LdrX, LINK, STATE, routine);
        self.asm.blr(LINK);
        self.asm.mov_x(LINK, T5);
    }

    /// Emits the code that looks for the page of the address in [`T1`] and the next
    /// one. [`T0`] is zero if the table has both. Then [`T2`] is the distance of the first
    /// one, and [`T3`] is zero if the other one has the same. The fields of the state have
    /// what [`compile_copy`] needs.
    pub(super) fn emit_lookups(&mut self) {
        let page_bytes = add_immediate(1 << A32_PAGE_SHIFT).expect("the size of a page fits");
        for (table, label) in std::mem::take(&mut self.lookups).0 {
            let done = self.asm.new_label();
            self.asm.bind(label);
            self.load_entry(T2, T1, table);
            self.compare_tag();
            self.asm.cbnz_x(T0, done);
            self.asm
                .add_immediate(AddImmediate::Add, T0, T1, page_bytes);
            self.load_entry(T3, T0, table);
            // The page behind the last one is not the first one.
            self.asm.add_immediate_x(AddImmediate::Sub, T0, T0, 1);
            self.compare_tag();
            self.asm.transfer(Transfer::StrX, T1, STATE, ADDRESS);
            self.asm.transfer(Transfer::StrX, T2, STATE, FIRST_DISTANCE);
            self.asm
                .transfer(Transfer::StrX, T3, STATE, SECOND_DISTANCE);
            self.asm.shifted_x(Shifted::Eor, T3, T3, T2, Shift::Lsl, 0);
            self.asm.bind(done);
            self.asm.ret();
        }
    }

    /// Loads the entry for the page of `address`: its tag into [`T0`] and its
    /// distance into `distance`.
    fn load_entry(&mut self, distance: Reg, address: Reg, table: Reg) {
        self.asm
            .ubfx(T0, address, A32_PAGE_SHIFT, A32_TLB_ENTRIES.ilog2());
        self.asm
            .shifted_x(Shifted::Add, T0, table, T0, Shift::Lsl, 4);
        let entries = A32TranslationTable::ENTRIES_OFFSET as i32;
        self.asm.pair(Pair::LdpX, T0, distance, T0, entries);
    }

    /// Makes [`T0`] zero if it is the number of the page of [`T1`].
    fn compare_tag(&mut self) {
        self.asm
            .shifted_x(Shifted::Eor, T0, T0, T1, Shift::Lsr, A32_PAGE_SHIFT as u8);
    }
}

/// Sets `register` to the address of the bytes of an access to two pages.
fn load_buffer(asm: &mut Assembler, register: Reg) {
    let offset = add_immediate(A32NativeState::CROSSING_BYTES_OFFSET).expect("the offset fits");
    asm.add_immediate_x(AddImmediate::Add, register, STATE, offset);
}

/// Sets [`T2`] to what turns the address in [`T1`] into the one of the buffer.
fn point_at_buffer(asm: &mut Assembler) {
    load_buffer(asm, T2);
    asm.shifted_x(Shifted::Sub, T2, T2, T1, Shift::Lsl, 0);
}

/// Emits the code that copies as many bytes as [`T0`] says between two pages and the
/// buffer in the state. After a load, [`T1`] is the address of the access, and [`T2`]
/// turns it into the one of the buffer. Uses [`T3`], and keeps the guest registers, the
/// flags and [`T4`](super::T4), which can have a new base. Returns the position of the
/// code.
pub(super) fn compile_copy(asm: &mut Assembler, is_store: bool) -> usize {
    /// The host register of R0.
    const DATA: Reg = 0;
    const BUFFER: Reg = T3;
    let start = asm.position();
    let [words, halves, bytes, done] = std::array::from_fn(|_| asm.new_label());
    asm.transfer(Transfer::StrX, DATA, STATE, GUEST_REGISTER);
    asm.transfer(Transfer::LdrX, T1, STATE, ADDRESS);
    asm.transfer(Transfer::LdrX, T2, STATE, FIRST_DISTANCE);
    load_buffer(asm, BUFFER);
    asm.rrr(Shifted::Orr, DATA, T1, T0);
    asm.tbnz(DATA, 0, bytes);
    asm.tbnz(DATA, 1, halves);
    for (unit, load, store, entry) in [
        (4, Transfer::Ldr, Transfer::Str, words),
        (2, Transfer::Ldrh, Transfer::Strh, halves),
        (1, Transfer::Ldrb, Transfer::Strb, bytes),
    ] {
        asm.bind(entry);
        if is_store {
            asm.transfer(load, DATA, BUFFER, 0);
            asm.transfer_indexed(store, DATA, T2, T1);
        } else {
            asm.transfer_indexed(load, DATA, T2, T1);
            asm.transfer(store, DATA, BUFFER, 0);
        }
        asm.add_immediate_x(AddImmediate::Add, BUFFER, BUFFER, unit);
        asm.add_immediate_x(AddImmediate::Add, T1, T1, unit);
        asm.add_immediate(AddImmediate::Sub, T0, T0, unit);
        asm.cbz(T0, done);
        asm.logical_constant(LogicalImmediate::And, DATA, T1, (1 << A32_PAGE_SHIFT) - 1);
        asm.cbnz(DATA, entry);
        asm.transfer(Transfer::LdrX, T2, STATE, SECOND_DISTANCE);
        asm.b(entry);
    }
    asm.bind(done);
    if !is_store {
        asm.transfer(Transfer::LdrX, T1, STATE, ADDRESS);
        point_at_buffer(asm);
    }
    asm.transfer(Transfer::LdrX, DATA, STATE, GUEST_REGISTER);
    asm.ret();
    start
}
