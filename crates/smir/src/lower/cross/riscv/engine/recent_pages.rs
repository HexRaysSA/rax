//! Accesses that look at the last page of their base register first.
//!
//! The [`RecentPages`] in front of each fast TLB have an entry for every integer
//! register. An access finds its entry without knowing its address, so that it needs
//! neither the index of a table entry nor a wait for that entry. Accesses to
//! [`constant_objects`](crate::optimize::constant_objects) have the entries of registers
//! that seldom hold an address.
//!
//! The entry is right as long as the register stays in one page. Otherwise code out
//! of line looks into the fast TLB, puts the page that it finds there into the entry
//! and counts the change. [`page_changes`](crate::runtime::page_changes) tells which
//! accesses change their page too often. They look into the fast TLB at once when
//! their region is compiled again, and so do from the start those to
//! [`moving_objects`](crate::optimize::moving_objects).
//!
//! The access itself is the same with every lookup. A page that is not in the fast
//! TLB leads to the runtime, so that each access faults and each write to code is
//! seen where it would be without a recent page.

use std::iter;

use super::Engine;
use super::distances::object_register;
use super::masm::{Gpr, Label, Masm};
use crate::abi::recent_pages::RecentPages;
use crate::abi::riscv::registers::RiscVGuestRegs as Regs;
use crate::ir::types::Address;
use crate::lower::LowerError;

/// Entry of an address that no register holds.
const TEMPORARY: usize = 0;
/// Entries for the pages whose addresses the program contains. They are those of the
/// registers `ra`, `gp`, `tp` and `t3` to `t6`, which seldom hold another address.
const CONSTANTS: [usize; 7] = [1, 3, 4, 28, 29, 30, 31];

/// Where an access looks for its translation.
#[derive(Clone, Copy, Debug)]
pub(super) enum Lookup {
    /// In the fast TLB. The state has an expected distance at `expected`.
    Table { expected: Option<i32> },
    /// In the recent page at this offset from the fast TLB, and then in the fast TLB.
    Recent(i32),
}

/// Guest memory whose host address is wanted.
#[derive(Clone, Copy, Debug)]
pub(super) struct Operand {
    /// Host register with the guest virtual address.
    pub address: Gpr,
    pub bytes: Extent,
    pub writes: bool,
}

impl Operand {
    /// The operand of a load of `size` bytes at `address`.
    pub(super) fn read(address: Gpr, size: u32) -> Self {
        Self {
            address,
            bytes: Extent::Access(size),
            writes: false,
        }
    }

    /// The operand of a store.
    pub(super) fn write(address: Gpr, size: u32) -> Self {
        Self {
            writes: true,
            ..Self::read(address, size)
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Extent {
    /// One access of this size, usually with natural alignment.
    Access(u32),
    /// Several accesses within this number of bytes.
    Range(u32),
}

impl Extent {
    fn bytes(self) -> u32 {
        match self {
            Self::Access(bytes) | Self::Range(bytes) => bytes,
        }
    }
}

impl<'a, M: Masm> Engine<'a, M> {
    /// Where the access of the current instruction to `address` looks for its
    /// translation. `positions` are those of the operations that use the result.
    pub(super) fn lookup(
        &mut self,
        mut positions: impl Iterator<Item = usize>,
        address: &Address,
    ) -> Lookup {
        let pc = self.state.pc;
        let scattered = self.options.scattered.as_ref();
        if scattered.is_none_or(|scattered| scattered.contains(&pc)) {
            let expected = self.expected_distance(positions, address);
            return Lookup::Table { expected };
        }
        self.compared_pages.insert(pc);
        let block = self.func.blocks[self.block].id;
        let object = positions
            .next()
            .and_then(|position| self.objects.get(&(block, position)));
        let entry = match object {
            Some(object) => {
                let page = object >> 12;
                CONSTANTS[(page % CONSTANTS.len() as u64) as usize]
            }
            None => object_register(address).unwrap_or(TEMPORARY),
        };
        Lookup::Recent(RecentPages::offset(entry))
    }

    /// The same for the operation at `position` when it translates its address itself.
    pub(super) fn own_lookup(&mut self, position: usize, address: &Address) -> Lookup {
        let positions = iter::once(position);
        let runs = &self.regions.runs[self.block];
        if runs.member(position).is_some() || self.page_stream(position).is_some() {
            // It does so only out of line.
            let expected = self.expected_distance(positions, address);
            return Lookup::Table { expected };
        }
        self.lookup(positions, address)
    }

    /// The host address of `operand` less its guest address, in a register like the
    /// result of [`Masm::probe_tlb`]. Branches to `miss` when the fast TLB does not have
    /// the page or the operand is in two pages. Changes `T1`, and `T2` out of line if
    /// a distance is expected.
    pub(super) fn translate(&mut self, operand: Operand, lookup: Lookup, miss: Label) -> Gpr {
        let Operand {
            address,
            bytes,
            writes,
        } = operand;
        let table = self.tlb_table(writes, M::T1);
        let entry = match lookup {
            Lookup::Table { expected } => {
                let addend = self.m.probe_tlb(table, address, bytes.bytes(), miss);
                return match expected {
                    Some(slot) => self.expect_distance(slot, addend),
                    None => addend,
                };
            }
            Lookup::Recent(entry) => entry,
        };
        let resume = self.m.new_label();
        let other = self.cold(move |e| e.look_into_table(operand, entry, miss, resume));
        let addend = match bytes {
            Extent::Access(size) => self.m.probe_recent_page(table, entry, address, size, other),
            Extent::Range(span) => self
                .m
                .probe_recent_range(table, entry, address, span, other),
        };
        self.m.bind(resume);
        addend
    }

    /// Find an operand that is not in its recent page.
    fn look_into_table(
        &mut self,
        operand: Operand,
        entry: i32,
        miss: Label,
        resume: Label,
    ) -> Result<(), LowerError> {
        let Operand {
            address,
            bytes,
            writes,
        } = operand;
        let table = self.tlb_table(writes, M::T1);
        self.m.probe_tlb(table, address, bytes.bytes(), miss);
        let table = self.tlb_table(writes, M::T1);
        self.m.keep_recent_page(table, entry, address);
        let pc = self.state.pc;
        let report = self.cold(move |e| {
            e.m.imm(M::T1, pc);
            e.m.store(M::T1, M::STATE, Regs::PAGE_CHANGE_PC_OFFSET, 8);
            e.m.jump(resume);
            Ok(())
        });
        self.m.count_down(Regs::PAGE_CHANGES_LEFT_OFFSET, report);
        self.m.jump(resume);
        Ok(())
    }
}
