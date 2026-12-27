//! What TLB maintenance ends.
//!
//! The interpreter translates each access anew and has no TLB. Native code
//! keeps translations, and learns from [`EndedTranslations`] which ones it
//! has to make again.

use rax_model_arm::common::sysreg::Cp15Encoding;

/// The translations that CP15 writes have ended since native code asked last.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum EndedTranslations {
    #[default]
    None,
    /// Those of the TLB entry for this modified virtual address. The entry
    /// can cover a page, a section or a supersection.
    Address(u32),
    /// Those of the address space with this ASID, except the global ones.
    Space(u8),
    All,
}

impl EndedTranslations {
    /// Adds what a write of `value` to the register `enc` ends.
    ///
    /// The architecture lets a TLB keep its entries when the translation
    /// tables, the domains, the FCSE or the ASID change. A write of one of
    /// these registers therefore ends nothing, but
    /// `jit::config::TranslationState` tells the states apart.
    pub(crate) fn write(&mut self, enc: Cp15Encoding, value: u32, is_pre_v6: bool) {
        self.add(match (enc.crn, enc.op1, enc.crm, enc.op2) {
            (1, 0, 0, 0) | (2, 0, 0, 0..=2) | (3, 0, 0, 0) | (13, 0, 0, 0..=1) => Self::None,
            // CPACR selects no translation.
            (1, 0, 0, 2) => Self::None,
            // By address, on ARMv6 and later also for one or all ASIDs and
            // for the last level of the tables.
            (8, 0, 3 | 5..=7, 1) => Self::Address(value),
            (8, 0, 3 | 5..=7, 3 | 5 | 7) if !is_pre_v6 => Self::Address(value),
            (8, 0, 3 | 5..=7, 2) if !is_pre_v6 => Self::Space(value as u8),
            (1 | 2 | 3 | 8 | 10, ..) => Self::All,
            // TCM before ARMv6, performance counters after it.
            (9, ..) if is_pre_v6 => Self::All,
            // The others hold thread IDs.
            (13, _, _, 0..=1) => Self::All,
            _ => Self::None,
        });
    }

    fn add(&mut self, more: Self) {
        *self = match (*self, more) {
            (known, Self::None) => known,
            (Self::None, more) => more,
            (known, more) if known == more => known,
            _ => Self::All,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The effect of one write, with whether the core is older than ARMv6.
    fn of(register: (u8, u8, u8, u8), is_pre_v6: bool) -> EndedTranslations {
        let mut ended = EndedTranslations::None;
        let (crn, op1, crm, op2) = register;
        let enc = Cp15Encoding::new(crn, op1, crm, op2);
        ended.write(enc, 0xc012_3042, is_pre_v6);
        ended
    }

    #[test]
    fn maintenance_ends_what_it_names() {
        let address = EndedTranslations::Address(0xc012_3042);
        for crm in [3, 5, 6, 7] {
            assert_eq!(of((8, 0, crm, 0), false), EndedTranslations::All);
            assert_eq!(of((8, 0, crm, 1), false), address);
            assert_eq!(of((8, 0, crm, 1), true), address);
            assert_eq!(of((8, 0, crm, 3), false), address);
            let space = EndedTranslations::Space(0x42);
            assert_eq!(of((8, 0, crm, 2), false), space);
            assert_eq!(of((8, 0, crm, 2), true), EndedTranslations::All);
        }
        // Those of Hyp mode name intermediate addresses or other tables.
        assert_eq!(of((8, 4, 7, 1), false), EndedTranslations::All);
    }

    #[test]
    fn a_change_of_the_address_space_ends_nothing() {
        for register in [
            (1, 0, 0, 0),
            (1, 0, 0, 2),
            (2, 0, 0, 0),
            (2, 0, 0, 1),
            (2, 0, 0, 2),
            (3, 0, 0, 0),
            (13, 0, 0, 0),
            (13, 0, 0, 1),
            (13, 0, 0, 3),
            (7, 0, 5, 0),
        ] {
            for is_pre_v6 in [false, true] {
                let ended = of(register, is_pre_v6);
                assert_eq!(ended, EndedTranslations::None, "{register:?}");
            }
        }
        // The cache lockdown registers of the ARM926 include those of the TCM.
        assert_eq!(of((9, 0, 1, 0), true), EndedTranslations::All);
        assert_eq!(of((9, 0, 12, 0), false), EndedTranslations::None);
        assert_eq!(of((10, 0, 2, 0), false), EndedTranslations::All);
    }

    #[test]
    fn different_operations_end_everything() {
        use EndedTranslations::{Address, All, None, Space};
        for (first, second, both) in [
            (None, Address(1), Address(1)),
            (Address(1), None, Address(1)),
            (Address(1), Address(1), Address(1)),
            (Address(1), Address(2), All),
            (Space(1), Address(1), All),
            (All, Space(1), All),
        ] {
            let mut ended = first;
            ended.add(second);
            assert_eq!(ended, both, "{first:?} and {second:?}");
        }
    }
}
