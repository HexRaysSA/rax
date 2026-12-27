//! Where a region has to check the alignment of SP.
//!
//! An access through SP takes an SP alignment fault if SP is misaligned and the
//! check is enabled. Native code accesses memory without that check, so a region
//! establishes in advance that SP is aligned: on entry for the accesses that
//! still see the SP of the entry, and right before the first access after an
//! instruction that may have misaligned SP. Such an instruction itself needs no
//! check. Exception vectors, for example, add a register to SP and subtract it
//! again before they use the stack.

use std::collections::hash_map::Entry;

use super::words::{is_sp_based_access, keeps_sp_aligned};
use super::*;
use rax_smir::hash::FastHashMap;

/// Register number that names SP as a base or as a result.
const SP: u32 = 31;

/// What is known about SP before an instruction. The order is that of the
/// information, so that the state behind two paths is the lesser one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum StackState {
    /// SP may be misaligned.
    Unknown,
    /// SP is aligned if it was when the region started.
    AsOnEntry,
    Aligned,
}

impl StackState {
    /// The state after the instruction `raw`, which found this one. An access
    /// through SP that `is_checked` only completes with an aligned SP.
    pub(super) fn after(self, raw: u32, is_checked: bool) -> Self {
        let before = if is_checked && is_sp_based_access(raw) && self == Self::Unknown {
            Self::Aligned
        } else {
            self
        };
        if !may_write_sp(raw) || adds_to_sp(raw) && keeps_sp_aligned(raw) || is_addvl_of_sp(raw) {
            before
        } else if keeps_sp_aligned(raw) {
            Self::Aligned
        } else {
            Self::Unknown
        }
    }
}

/// Whether the base register field of `raw` names SP, so that an SP which it
/// writes is the sum of the old one and an offset.
fn adds_to_sp(raw: u32) -> bool {
    raw >> 5 & 31 == SP
}

/// `ADDVL SP, SP, #imm` or `ADDSVL SP, SP, #imm`. The vectors of this CPU have
/// 16 bytes.
fn is_addvl_of_sp(raw: u32) -> bool {
    raw & 0xffff_f01f == 0x043f_501f
}

/// Whether `raw` may write SP, within a region. Another PSTATE.SP ends it.
fn may_write_sp(raw: u32) -> bool {
    const MSR_SP_EL0: u32 = 0xd518_4100;

    let sets_flags = raw & 1 << 29 != 0;
    let writes_destination = match raw >> 25 & 15 {
        // Data processing with an immediate: ADD, SUB, ADDG and SUBG, then AND,
        // ORR and EOR.
        0b1000 | 0b1001 => match raw >> 23 & 7 {
            0b010 => !sets_flags,
            0b011 => true,
            0b100 => raw >> 29 & 3 != 3,
            _ => false,
        },
        // ADD and SUB with an extended register, then IRG.
        0b0101 | 0b1101 => {
            raw & 0x1fe0_0000 == 0x0b20_0000 && !sets_flags || raw & 0xffe0_fc00 == 0x9ac0_1000
        }
        // ADDVL, ADDPL, ADDSVL and ADDSPL.
        0b0010 => raw & 0xffa0_f000 == 0x0420_5000,
        // A load or store writes its base register.
        0b0100 | 0b0110 | 0b1100 | 0b1110 => {
            return raw >> 5 & 31 == SP && !keeps_base(raw);
        }
        // UNDEFINED while that is the current SP, but this CPU writes it.
        0b1010 => return raw & !31 == MSR_SP_EL0,
        _ => false,
    };
    writes_destination && raw & 31 == SP
}

/// Whether the load or store `raw` has one of the usual forms that do not write
/// the base register.
fn keeps_base(raw: u32) -> bool {
    // An unsigned, an unscaled and a register offset, then a pair with an offset.
    raw & 0x3b00_0000 == 0x3900_0000
        || raw & 0x3b20_0c00 == 0x3800_0000
        || raw & 0x3b20_0c00 == 0x3820_0800
        || raw & 0x3a80_0000 == 0x2800_0000
        // The vector structures without an offset.
        || raw & 0xbfbf_0000 == 0x0c00_0000
        || raw & 0xbf9f_0000 == 0x0d00_0000
}

/// The states of SP at the starts of the runs of a region. They are found by
/// following every path from the entry until no state changes.
#[derive(Default)]
pub(super) struct StackStates {
    states: FastHashMap<u64, StackState>,
    /// Runs whose state has changed since they were last followed.
    pending: Vec<u64>,
}

impl StackStates {
    /// Record that a path reaches the run at `pc` with `state`.
    pub(super) fn reach(&mut self, pc: u64, state: StackState) {
        match self.states.entry(pc) {
            Entry::Occupied(known) if *known.get() <= state => return,
            Entry::Occupied(mut known) => {
                known.insert(state);
            }
            Entry::Vacant(unknown) => {
                unknown.insert(state);
            }
        }
        self.pending.push(pc);
    }

    /// A run to follow with the state at its start.
    pub(super) fn next(&mut self) -> Option<(u64, StackState)> {
        let pc = self.pending.pop()?;
        Some((pc, self.at(pc)))
    }

    /// The state at the start of the run at `pc`.
    pub(super) fn at(&self, pc: u64) -> StackState {
        self.states.get(&pc).copied().unwrap_or(StackState::Unknown)
    }
}

#[cfg(test)]
mod tests {
    use super::StackState::{Aligned, AsOnEntry, Unknown};
    use super::*;

    #[test]
    fn only_writes_of_sp_change_what_is_known() {
        const SAME: [StackState; 3] = [Unknown, AsOnEntry, Aligned];
        const CHECKED: [StackState; 3] = [Aligned, AsOnEntry, Aligned];

        // The states after `Unknown`, `AsOnEntry` and `Aligned`.
        for (raw, name, results) in [
            (0x9100_0400, "add x0, x0, #1", SAME),
            (0x9100_23e0, "add x0, sp, #8", SAME),
            (0xeb01_001f, "cmp x0, x1", SAME),
            (0xf100_041f, "cmp x0, #1", SAME),
            (0xf200_1c1f, "tst x0, #0xff", SAME),
            (0xd100_43ff, "sub sp, sp, #16", SAME),
            (0x043f_57df, "addvl sp, sp, #-2", SAME),
            (0x043f_5fdf, "addsvl sp, sp, #-2", SAME),
            (0x047f_583f, "addspl sp, sp, #1", [Unknown; 3]),
            (0xd100_23ff, "sub sp, sp, #8", [Unknown; 3]),
            (0x8b20_63ff, "add sp, sp, x0", [Unknown; 3]),
            (0x9100_03bf, "mov sp, x29", [Unknown; 3]),
            (0x9180_0fff, "addg sp, sp, #0, #3", [Unknown; 3]),
            (0x9ac0_13ff, "irg sp, sp, x0", [Unknown; 3]),
            (0x0420_501f, "addvl sp, x0, #0", [Unknown; 3]),
            (0x047f_503f, "addpl sp, sp, #1", [Unknown; 3]),
            (0x927c_ec1f, "and sp, x0, #-16", [Aligned; 3]),
            (0xf940_03e0, "ldr x0, [sp]", CHECKED),
            (0x3ce0_6be0, "ldr q0, [sp, x0]", CHECKED),
            (0xa940_07e0, "ldp x0, x1, [sp]", CHECKED),
            (0x4c40_7be0, "ld1 {v0.4s}, [sp]", CHECKED),
            (0xa9bf_7bfd, "stp x29, x30, [sp, #-16]!", CHECKED),
            (0xf840_87e0, "ldr x0, [sp], #8", [Unknown; 3]),
            (0x4cdf_7be0, "ld1 {v0.4s}, [sp], #16", [Unknown; 3]),
            (0xd518_4103, "msr sp_el0, x3", [Unknown; 3]),
            (0xd518_4023, "msr elr_el1, x3", SAME),
        ] {
            for (before, after) in SAME.into_iter().zip(results) {
                assert_eq!(before.after(raw, true), after, "{name} after {before:?}");
            }
        }
        for raw in [0xf980_03e0, 0xf940_03e0] {
            // prfm pldl1keep, [sp]; ldr x0, [sp]
            assert_eq!(Unknown.after(raw, false), Unknown);
        }
    }

    #[test]
    fn paths_that_meet_know_what_both_know() {
        let mut states = StackStates::default();
        states.reach(0x1000, Aligned);
        assert_eq!(states.next(), Some((0x1000, Aligned)));
        states.reach(0x1000, Aligned);
        assert_eq!(states.next(), None);
        states.reach(0x1000, AsOnEntry);
        assert_eq!(states.next(), Some((0x1000, AsOnEntry)));
        states.reach(0x1000, Unknown);
        states.reach(0x1000, Aligned);
        assert_eq!(states.next(), Some((0x1000, Unknown)));
        assert_eq!(states.next(), None);
        assert_eq!(states.at(0x2000), Unknown);
    }
}
