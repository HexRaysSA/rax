//! What a `TLBI` instruction invalidates.
//!
//! The operations of EL1 name a page, an ASID or everything, see chapter 10 of
//! "Armv8-A Address Translation", Arm 100940_0101, in `docs/specifications/arm`.
//! All others count as [`TlbInvalidation::All`]: a CPU may always invalidate more
//! than an instruction asks for.

use crate::aarch64::cpu::AArch64Cpu;

/// `HCR_EL2.FB`: the operations of EL1 also apply to the other PEs.
const HCR_FB: u64 = 1 << 9;
/// `TCR_ELx.AS`: ASIDs have 16 bits instead of 8.
const TCR_AS: u64 = 1 << 36;

/// The translations that a CPU has to forget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::aarch64) enum TlbInvalidation {
    All,
    /// Those of the ASID that are not global.
    AddressSpace(u16),
    /// Those of the page at `address`, which are global or belong to `asid`.
    /// Without an ASID, those of every address space.
    Page {
        address: u64,
        asid: Option<u16>,
    },
    /// The permission to store without telling the memory system, which no
    /// instruction withdraws.
    Stores,
}

impl TlbInvalidation {
    /// The operation `SYS #op1, C8, C<crm>, #op2` with `operand` in its register.
    /// `tcr` is the one of the EL1&0 regime, which applies to `op1 == 0`.
    pub(super) fn decode(op1: u8, crm: u8, op2: u8, operand: u64, tcr: u64) -> Self {
        // Outer shareable, inner shareable and local operations.
        if op1 != 0 || !matches!(crm, 1 | 3 | 7) {
            return Self::All;
        }
        let asid = asid_in(operand, tcr);
        // Bits 43:0 are bits 55:12 of the address, whose last one selects the
        // table base register.
        let address = (((operand << 20) as i64) >> 8) as u64;
        match op2 {
            // ASIDE1
            2 => Self::AddressSpace(asid),
            // VAE1 and VALE1
            1 | 5 => Self::Page {
                address,
                asid: Some(asid),
            },
            // VAAE1 and VAALE1
            3 | 7 => Self::Page {
                address,
                asid: None,
            },
            _ => Self::All,
        }
    }

    /// Whether the other PEs apply the operation too.
    pub(super) fn is_broadcast(crm: u8, hcr: u64) -> bool {
        // CRm 7 and, for ranges, 6 only apply to this PE.
        !matches!(crm, 6 | 7) || hcr & HCR_FB != 0
    }
}

impl AArch64Cpu {
    /// Execute the `TLBI` operation `SYS #op1, C8, C<crm>, #op2`.
    pub(super) fn exec_tlbi(&mut self, op1: u8, crm: u8, op2: u8, operand: u64) {
        // Above EL1, the operations of EL1 may be for a regime that is not in
        // use, whose TCR and ASID are others.
        let operation = if self.current_el == 1 {
            TlbInvalidation::decode(op1, crm, op2, operand, self.sysregs.el1.tcr)
        } else {
            TlbInvalidation::All
        };
        self.jit_invalidate_translations(operation);
        if TlbInvalidation::is_broadcast(crm, self.sysregs.hcr_el2) {
            self.broadcast_tlbi(operation);
        }
    }
}

/// The ASID in bits 63:48 of a table base register or an operand.
pub(in crate::aarch64) fn asid_in(value: u64, tcr: u64) -> u16 {
    let asid = (value >> 48) as u16;
    if tcr & TCR_AS != 0 { asid } else { asid & 0xff }
}

#[cfg(test)]
mod tests {
    use super::*;

    const USER_PAGE: u64 = 0x0000_aaaa_bbbb_c000;
    const KERNEL_PAGE: u64 = 0xffff_8000_8123_4000;

    fn operand(asid: u64, address: u64) -> u64 {
        // The hint for the level in bits 47:44 has no meaning here.
        asid << 48 | 0x9 << 44 | address >> 12 & ((1 << 44) - 1)
    }

    #[test]
    fn operations_of_el1_name_what_they_invalidate() {
        for crm in [1, 3, 7] {
            for address in [USER_PAGE, KERNEL_PAGE, 0, !0xfff] {
                let value = operand(0x1234, address);
                let decode = |op2| TlbInvalidation::decode(0, crm, op2, value, TCR_AS);
                let page = |asid| TlbInvalidation::Page { address, asid };
                let context = format!("CRm {crm}, {address:#x}");
                assert_eq!(decode(0), TlbInvalidation::All, "{context}");
                assert_eq!(decode(1), page(Some(0x1234)), "{context}");
                assert_eq!(
                    decode(2),
                    TlbInvalidation::AddressSpace(0x1234),
                    "{context}"
                );
                assert_eq!(decode(3), page(None), "{context}");
                assert_eq!(decode(5), page(Some(0x1234)), "{context}");
                assert_eq!(decode(7), page(None), "{context}");
            }
        }
    }

    #[test]
    fn an_asid_of_8_bits_ignores_the_upper_half_of_the_field() {
        let value = operand(0x1234, USER_PAGE);
        let short = TlbInvalidation::decode(0, 7, 2, value, 0);
        assert_eq!(short, TlbInvalidation::AddressSpace(0x34));
    }

    #[test]
    fn other_regimes_and_ranges_invalidate_everything() {
        for (op1, crm, op2) in [(4, 7, 1), (6, 3, 1), (0, 2, 1), (0, 6, 1), (0, 5, 3)] {
            let decoded = TlbInvalidation::decode(op1, crm, op2, 1, 0);
            assert_eq!(decoded, TlbInvalidation::All, "{op1} {crm} {op2}");
        }
    }

    #[test]
    fn local_operations_are_only_broadcast_by_force() {
        for (crm, broadcast) in [(1, true), (2, true), (3, true), (6, false), (7, false)] {
            assert_eq!(TlbInvalidation::is_broadcast(crm, 0), broadcast, "{crm}");
            assert!(TlbInvalidation::is_broadcast(crm, HCR_FB), "{crm}");
        }
    }
}
