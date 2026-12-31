//! The address spaces that generated code enters without the runtime, and the
//! contexts in which exits find regions.
//!
//! A context consists of a serial number, the kind of the mode in its low bits
//! and, in the high ones, what selects the entries of the chain table together
//! with the PC. That table can have entries with any context. An address space
//! therefore gets a new number when its translations of instructions can have
//! changed, and no number is used twice.
//!
//! Programs have the same addresses in many address spaces, so user code has
//! high bits that follow from `satp`. Kernels are usually in global pages. Their
//! code has no high bits, and every address space finds the same entries.

use rax_model_riscv::Priv;
use rax_smir::abi::riscv::address_space::{
    RV_CONTEXT_KINDS, RV_SPACES, RiscVModeFields, RvAddressSpace,
};
use rax_smir::abi::riscv::{RV_CHAIN_BITS, RV_CHAIN_INDEX_SHIFT};

use super::tlb::DataTlbs;
use crate::memory::Sv39;

pub(super) struct AddressSpaces {
    entries: Box<[RvAddressSpace; RV_SPACES]>,
    /// Bit `n` is set while entry `n` has a value of `satp`.
    used: u64,
    last_serial: u64,
    /// The fast TLBs of untranslated accesses, which no address space takes.
    untranslated_arrays: Option<RiscVModeFields>,
    /// Number of the context of untranslated instructions.
    untranslated: u64,
    /// Number of the contexts of regions whose pages every address space has.
    global: u64,
}

impl Default for AddressSpaces {
    fn default() -> Self {
        Self {
            entries: Box::new([RvAddressSpace::INVALID; RV_SPACES]),
            used: 0,
            last_serial: 2,
            untranslated_arrays: None,
            untranslated: 1,
            global: 2,
        }
    }
}

/// Low bits of the contexts of user and supervisor mode with page tables.
const USER: u64 = 1;
const SUPERVISOR: u64 = 2;
/// The bits of a context that select entries of the chain table.
const INDEX: u64 = u64::MAX << RV_CHAIN_INDEX_SHIFT;

/// These bits for the code of the address space `satp` alone. They are not 0.
fn own_index(satp: u64) -> u64 {
    let hash = satp.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (u64::BITS - RV_CHAIN_BITS);
    (hash | 1) << RV_CHAIN_INDEX_SHIFT
}

impl AddressSpaces {
    /// Address of the table for generated code.
    pub fn table(&self) -> u64 {
        self.entries.as_ptr() as usize as u64
    }

    fn new_serial(&mut self) -> u64 {
        self.last_serial += 1;
        self.last_serial
    }

    pub fn untranslated_context(&self) -> u64 {
        self.untranslated * RV_CONTEXT_KINDS
    }

    /// Value of `RiscVGuestRegs::global_context`.
    pub fn global_context(&self) -> u64 {
        self.global * RV_CONTEXT_KINDS
    }

    /// The context of the same mode as `context` for regions that every address
    /// space has.
    pub fn global_context_of(&self, context: u64) -> u64 {
        self.global_context() | context % RV_CONTEXT_KINDS
    }

    /// The context in which to record code that exits in `context` found in
    /// pages of every address space.
    pub fn shared_context(&self, context: u64) -> u64 {
        // Exits with high bits do not find the entries of the global context.
        if context & INDEX == 0 {
            self.global_context_of(context)
        } else {
            context
        }
    }

    /// The context in which to record code that exits in `context` found in pages
    /// of their address space. Its supervisor mode has high bits from now on.
    pub fn separate_context(&mut self, context: u64) -> u64 {
        if context & INDEX != 0 || context % RV_CONTEXT_KINDS != SUPERVISOR {
            return context;
        }
        let mut entries = self.entries.iter_mut();
        let Some(owner) = entries.find(|entry| entry.supervisor.chain_context == context) else {
            return context;
        };
        owner.supervisor.chain_context |= own_index(owner.satp);
        owner.supervisor.chain_context
    }

    /// The contexts that exits can have now, except for the global one, which
    /// searches the entries of the first.
    pub fn contexts(&self) -> impl Iterator<Item = u64> {
        let translated = (self.entries.iter())
            .flat_map(|entry| [entry.user, entry.supervisor])
            .map(|fields| fields.chain_context);
        std::iter::once(self.untranslated_context()).chain(translated)
    }

    /// The entry for `satp` with the access rules `rules`. The arrays of other
    /// address spaces in `tlbs` can become those of this one.
    pub fn provide(&mut self, satp: u64, rules: u64, tlbs: &mut DataTlbs) -> &RvAddressSpace {
        let index = RvAddressSpace::index(satp);
        let entry = &self.entries[index];
        if entry.satp != satp || entry.access != rules {
            self.fill(satp, rules, tlbs);
        }
        &self.entries[index]
    }

    fn fill(&mut self, satp: u64, rules: u64, tlbs: &mut DataTlbs) {
        let index = RvAddressSpace::index(satp);
        let known = self.entries[index];
        let (user_context, supervisor_context) = if known.satp == satp {
            (known.user.chain_context, known.supervisor.chain_context)
        } else if Sv39::new(satp, Priv::User, 0).is_some() {
            let context = self.new_serial() * RV_CONTEXT_KINDS;
            (context | USER | own_index(satp), context | SUPERVISOR)
        } else {
            let context = self.untranslated_context();
            (context, context)
        };
        let mut fields = |privilege, chain_context| RiscVModeFields {
            chain_context,
            ..self.arrays(Sv39::new(satp, privilege, rules), satp, tlbs)
        };
        let user = fields(Priv::User, user_context);
        let supervisor = fields(Priv::Supervisor, supervisor_context);
        self.entries[index] = RvAddressSpace {
            satp,
            access: rules,
            user,
            supervisor,
        };
        self.used |= 1 << index;
    }

    /// The fast TLBs for `space`, and those for the other value of SUM if they
    /// exist. The arrays of `satp` stay its own.
    fn arrays(&mut self, space: Option<Sv39>, satp: u64, tlbs: &mut DataTlbs) -> RiscVModeFields {
        let (read_tlb_ptr, write_tlb_ptr) = self.allocate(space, satp, tlbs);
        let other = space.map(Sv39::with_other_sum);
        let (other_read_tlb_ptr, other_write_tlb_ptr) = tlbs.find(other).unwrap_or_default();
        RiscVModeFields {
            read_tlb_ptr,
            write_tlb_ptr,
            other_read_tlb_ptr,
            other_write_tlb_ptr,
            chain_context: 0,
        }
    }

    fn allocate(&mut self, space: Option<Sv39>, satp: u64, tlbs: &mut DataTlbs) -> (u64, u64) {
        if let Some(arrays) = tlbs.find(space) {
            return arrays;
        }
        let (arrays, displaced) = tlbs.allocate(space, satp);
        if let Some(displaced) = displaced {
            self.forget(displaced);
        }
        arrays
    }

    /// The fields of machine mode.
    pub fn machine_fields(&mut self, satp: u64, tlbs: &mut DataTlbs) -> RiscVModeFields {
        let arrays = match self.untranslated_arrays {
            Some(arrays) => arrays,
            None => {
                let arrays = self.arrays(None, satp, tlbs);
                self.untranslated_arrays = Some(arrays);
                arrays
            }
        };
        RiscVModeFields {
            chain_context: self.untranslated_context(),
            ..arrays
        }
    }

    /// Select the fast TLBs of `space`, which generated code of a hart with `satp`
    /// and the access rules `rules` uses for loads and stores. Returns the
    /// addresses and those for the other value of SUM.
    pub fn select(
        &mut self,
        space: Option<Sv39>,
        satp: u64,
        rules: u64,
        tlbs: &mut DataTlbs,
    ) -> RiscVModeFields {
        tlbs.select(space);
        let Some(translation) = space else {
            return self.machine_fields(satp, tlbs);
        };
        let entry = &self.entries[RvAddressSpace::index(satp)];
        if entry.satp == satp && entry.access == rules {
            return match translation.privilege() {
                Priv::User => entry.user,
                _ => entry.supervisor,
            };
        }
        let is_known = tlbs.find(space).is_some();
        let fields = self.arrays(space, satp, tlbs);
        let entry = &self.entries[RvAddressSpace::index(satp)];
        if !is_known && entry.satp == satp {
            // Its entry lacks the arrays, which can be those for the other SUM.
            self.fill(satp, entry.access, tlbs);
        }
        fields
    }

    fn forget(&mut self, satp: u64) {
        let index = RvAddressSpace::index(satp);
        if self.entries[index].satp == satp {
            self.entries[index] = RvAddressSpace::INVALID;
            self.used &= !(1 << index);
        }
    }

    /// Give every address space for which `is_affected` holds for the value of
    /// `satp` new contexts.
    fn renew(&mut self, is_affected: impl Fn(Sv39) -> bool) {
        let mut rest = self.used;
        while rest != 0 {
            let index = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            let space = Sv39::new(self.entries[index].satp, Priv::User, 0);
            if !space.is_some_and(&is_affected) {
                continue;
            }
            let context = self.new_serial() * RV_CONTEXT_KINDS;
            let entry = &mut self.entries[index];
            for fields in [&mut entry.user, &mut entry.supervisor] {
                let lasting = fields.chain_context & (INDEX | (RV_CONTEXT_KINDS - 1));
                fields.chain_context = context | lasting;
            }
        }
    }

    /// Let no exit use an entry of the chain table that was found through a
    /// translation.
    pub fn renew_translated(&mut self) {
        self.global = self.new_serial();
        self.renew(|_| true);
    }

    /// The same for the pages that only the address spaces with the identifier
    /// `asid` have.
    pub fn renew_identifier(&mut self, asid: u16) {
        self.renew(|space| space.asid() == asid);
    }

    /// Let no exit use a present entry of the chain table.
    pub fn renew_all(&mut self) {
        self.renew_translated();
        self.untranslated = self.new_serial();
        // `satp` is 0 while the hart does not translate.
        let context = self.untranslated_context();
        let entry = &mut self.entries[RvAddressSpace::index(0)];
        if entry.satp == 0 {
            entry.user.chain_context = context;
            entry.supervisor.chain_context = context;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SUM: u64 = 1 << 18;

    fn satp(asid: u64, table: u64) -> u64 {
        8 << 60 | asid << 44 | table
    }

    #[test]
    fn contexts_differ_by_space_and_mode_and_are_never_used_again() {
        let mut tlbs = DataTlbs::default();
        let mut spaces = AddressSpaces::default();
        let mut contexts = |spaces: &mut AddressSpaces| {
            let mut all = vec![spaces.untranslated_context(), spaces.global_context()];
            for satp in [satp(1, 1), satp(2, 1)] {
                let entry = spaces.provide(satp, 0, &mut tlbs);
                all.extend([entry.user.chain_context, entry.supervisor.chain_context]);
            }
            all
        };
        let mut seen = contexts(&mut spaces);
        assert_eq!(contexts(&mut spaces), seen);
        // Which of the contexts change: those of no space, of every space, of
        // the first and of the second one.
        for (renew, changes) in [
            (
                AddressSpaces::renew_all as fn(&mut AddressSpaces),
                [true; 6],
            ),
            (
                AddressSpaces::renew_translated,
                [false, true, true, true, true, true],
            ),
            (
                |spaces| spaces.renew_identifier(2),
                [false, false, false, false, true, true],
            ),
        ] {
            let before = contexts(&mut spaces);
            renew(&mut spaces);
            let after = contexts(&mut spaces);
            let changed: Vec<_> = before.iter().zip(&after).map(|(a, b)| a != b).collect();
            assert_eq!(changed, changes);
            for (context, _) in after.iter().zip(changes).filter(|(_, changed)| *changed) {
                assert!(!seen.contains(context));
                seen.push(*context);
            }
        }
        let distinct: std::collections::HashSet<_> = seen.iter().collect();
        assert_eq!(distinct.len(), seen.len());
    }

    #[test]
    fn code_of_one_address_space_has_entries_of_its_own() {
        let mut tlbs = DataTlbs::default();
        let mut spaces = AddressSpaces::default();
        let [first, second] = [1, 2].map(|asid| *spaces.provide(satp(asid, 1), 0, &mut tlbs));
        let indices = [first.user, second.user].map(|fields| fields.chain_context & INDEX);
        assert_ne!(indices[0], indices[1]);
        assert!(!indices.contains(&0));

        // Kernels share their entries, but not without global pages.
        let kernels = [first, second].map(|entry| entry.supervisor.chain_context);
        let shared = spaces.global_context() | SUPERVISOR;
        for kernel in kernels {
            assert_eq!(kernel & INDEX, 0);
            assert_eq!(spaces.shared_context(kernel), shared);
        }
        let separate = spaces.separate_context(kernels[0]);
        assert_eq!(separate, kernels[0] | indices[0]);
        assert_eq!(spaces.shared_context(separate), separate);
        assert_eq!(spaces.separate_context(separate), separate);
        let entry = *spaces.provide(satp(1, 1), SUM, &mut tlbs);
        assert_eq!(entry.supervisor.chain_context, separate);
        let entry = *spaces.provide(satp(2, 1), 0, &mut tlbs);
        assert_eq!(entry.supervisor.chain_context, kernels[1]);
        let contexts: Vec<_> = spaces.contexts().collect();
        assert!(contexts.contains(&separate) && !contexts.contains(&kernels[0]));

        spaces.renew_all();
        let entry = spaces.provide(satp(1, 1), 0, &mut tlbs).supervisor;
        assert_eq!(entry.chain_context & INDEX, indices[0]);
        assert_ne!(entry.chain_context, separate);
        // Without page tables there is nothing to separate.
        let untranslated = spaces.untranslated_context();
        assert_eq!(spaces.separate_context(untranslated), untranslated);
    }

    /// Without a translation both modes use what machine mode uses.
    #[test]
    fn a_hart_without_page_tables_keeps_its_context() {
        let mut tlbs = DataTlbs::default();
        let mut spaces = AddressSpaces::default();
        let machine = spaces.machine_fields(0, &mut tlbs);
        let entry = *spaces.provide(0, 0, &mut tlbs);
        assert_eq!((entry.user, entry.supervisor), (machine, machine));
        assert_eq!(machine.other_read_tlb_ptr, machine.read_tlb_ptr);
        spaces.renew_all();
        let context = spaces.provide(0, 0, &mut tlbs).user.chain_context;
        assert_ne!(context, machine.chain_context);
        assert_eq!(context, spaces.untranslated_context());
    }

    #[test]
    fn an_entry_follows_the_access_rules_and_its_arrays() {
        let mut tlbs = DataTlbs::default();
        let mut spaces = AddressSpaces::default();
        let first = *spaces.provide(satp(1, 1), 0, &mut tlbs);
        assert_ne!(first.user.read_tlb_ptr, first.supervisor.read_tlb_ptr);
        assert_eq!(first.user.other_read_tlb_ptr, first.user.read_tlb_ptr);
        // Nothing has used the other value of SUM.
        assert_eq!(first.supervisor.other_read_tlb_ptr, 0);

        let relaxed = *spaces.provide(satp(1, 1), SUM, &mut tlbs);
        let (before, after) = (first.supervisor, relaxed.supervisor);
        assert_eq!(after.other_read_tlb_ptr, before.read_tlb_ptr);
        assert_ne!(after.read_tlb_ptr, before.read_tlb_ptr);
        assert_eq!(after.chain_context, before.chain_context);
        assert_eq!(relaxed.user, first.user);
        let strict = spaces.provide(satp(1, 1), 0, &mut tlbs).supervisor;
        assert_eq!(strict.read_tlb_ptr, before.read_tlb_ptr);
        assert_eq!(strict.other_read_tlb_ptr, after.read_tlb_ptr);
    }

    /// A space whose arrays another one took is not entered again before it has
    /// new ones.
    #[test]
    fn a_space_without_arrays_has_no_entry() {
        let mut tlbs = DataTlbs::default();
        let mut spaces = AddressSpaces::default();
        spaces.machine_fields(satp(0, 1), &mut tlbs);
        for number in 0..2 * RV_SPACES as u64 {
            let current = satp(number, 1);
            spaces.provide(current, 0, &mut tlbs);
            let mut owners = std::collections::HashSet::new();
            for entry in spaces.entries.iter() {
                if entry.satp == RvAddressSpace::UNKNOWN {
                    continue;
                }
                for (privilege, fields) in [
                    (Priv::User, entry.user),
                    (Priv::Supervisor, entry.supervisor),
                ] {
                    let arrays = tlbs.find(Sv39::new(entry.satp, privilege, entry.access));
                    let known = (fields.read_tlb_ptr, fields.write_tlb_ptr);
                    assert_eq!(arrays, Some(known), "{number}");
                    assert!(owners.insert(known), "{number}");
                }
            }
            assert_eq!(spaces.entries[RvAddressSpace::index(current)].satp, current);
        }
    }
}
