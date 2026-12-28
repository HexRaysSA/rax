//! Control register write validation.

const CR0_PE: u64 = 1 << 0;
const CR0_ET: u64 = 1 << 4;
const CR0_NW: u64 = 1 << 29;
const CR0_CD: u64 = 1 << 30;
const CR0_PG: u64 = 1 << 31;
const CR0_DEFINED_MASK: u64 = 0xE005_003F;
const CR0_HIGH_RESERVED_MASK: u64 = 0xFFFF_FFFF_0000_0000;
pub const CR4_DE: u64 = 1 << 3;
const CR4_PAE: u64 = 1 << 5;
const CR4_MCE: u64 = 1 << 6;
pub const CR4_UMIP: u64 = 1 << 11;
const CR4_PCIDE: u64 = 1 << 17;
/// CR4 fields implemented by the deterministic CPUID/CPU profile.
///
/// Feature-dependent fields that this profile does not enumerate (VME/PVI,
/// LA57, VMX/SMX, Key Locker, SMEP, CET, PKS, UINTR, LASS, and LAM) are
/// architecturally reserved and therefore fault when software attempts to set
/// them. TSD, DE, MCE, PCE, and the enumerated paging/OS-support fields below
/// have corresponding direct semantics or architectural state in this emulator.
const CR4_SUPPORTED_MASK: u64 = (1 << 2)
    | CR4_DE
    | (1 << 4)
    | CR4_PAE
    | CR4_MCE
    | (1 << 7)
    | (1 << 8)
    | (1 << 9)
    | (1 << 10)
    | CR4_UMIP
    | (1 << 16)
    | CR4_PCIDE
    | (1 << 18)
    | (1 << 21)
    | (1 << 22);
const EFER_LME: u64 = 1 << 8;
const EFER_LMA: u64 = 1 << 10;
const PHYSICAL_ADDRESS_BITS: u32 = 48;

/// Architectural state required to validate one MOV-to-control-register
/// candidate without committing any part of the write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86ControlWriteState {
    pub cr0: u64,
    pub cr3: u64,
    pub cr4: u64,
    pub efer: u64,
    pub cs_l: bool,
    /// Low four bits of the current task-register descriptor type. Values 1
    /// and 3 identify available/busy 16-bit TSS descriptors.
    pub tr_type: u8,
}

/// Fully validated, normalized result of one MOV-to-control-register write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86ControlWriteEffect {
    pub value: u64,
    pub efer: u64,
    pub flush_tlb: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86ControlWriteFault {
    GeneralProtection,
}

/// Validate and normalize the value written by `MOV CRn, r32/r64`.
///
/// This function is deliberately pure: direct execution, standalone SMIR
/// interpretation, and the native helper all use the same non-committing
/// decision. Selector/decode validity and CPL checks occur before this helper.
pub fn validate_x86_control_write(
    control: u8,
    value: u64,
    state: X86ControlWriteState,
) -> core::result::Result<X86ControlWriteEffect, X86ControlWriteFault> {
    let gp = || Err(X86ControlWriteFault::GeneralProtection);

    match control {
        0 => {
            if value & CR0_HIGH_RESERVED_MASK != 0 {
                return gp();
            }

            // Intel ignores writes to reserved CR0[31:0] fields. ET is fixed
            // at one on this processor profile, including when software writes
            // it as zero.
            let normalized = (value & CR0_DEFINED_MASK) | CR0_ET;
            if normalized & CR0_PG != 0 && normalized & CR0_PE == 0 {
                return gp();
            }
            if normalized & CR0_NW != 0 && normalized & CR0_CD == 0 {
                return gp();
            }

            let old_pg = state.cr0 & CR0_PG != 0;
            let new_pg = normalized & CR0_PG != 0;
            let mut efer = state.efer;

            // Enabling paging while LME is set activates IA-32e mode only from
            // a non-64-bit code segment, with PAE enabled and a non-16-bit TSS.
            if !old_pg && new_pg && efer & EFER_LME != 0 && efer & EFER_LMA == 0 {
                if state.cr4 & CR4_PAE == 0 || state.cs_l || matches!(state.tr_type & 0x0F, 1 | 3) {
                    return gp();
                }
                efer |= EFER_LMA;
            }

            // Paging cannot be disabled from 64-bit code or while PCIDs are
            // enabled. Compatibility-mode software may leave IA-32e mode; LMA
            // is then cleared by the processor rather than by software.
            if old_pg && !new_pg && efer & EFER_LMA != 0 {
                if state.cs_l || state.cr4 & CR4_PCIDE != 0 {
                    return gp();
                }
                efer &= !EFER_LMA;
            }

            Ok(X86ControlWriteEffect {
                value: normalized,
                efer,
                flush_tlb: true,
            })
        }
        2 => Ok(X86ControlWriteEffect {
            value,
            efer: state.efer,
            flush_tlb: false,
        }),
        3 => {
            let pcide = state.cr4 & CR4_PCIDE != 0;
            let no_flush = value & (1 << 63) != 0;
            let high_reserved_mask =
                ((1u64 << (63 - PHYSICAL_ADDRESS_BITS)) - 1) << PHYSICAL_ADDRESS_BITS;
            if value & high_reserved_mask != 0 || (no_flush && !pcide) {
                return gp();
            }

            let address_mask = (1u64 << PHYSICAL_ADDRESS_BITS) - 1;
            let normalized = if pcide {
                value & address_mask
            } else {
                // Without PCIDs, PWT/PCD are the only stored low CR3 bits;
                // attempts to set bits 2:0 and 11:5 are ignored.
                value & (address_mask & !0xFFF | 0x18)
            };
            Ok(X86ControlWriteEffect {
                value: normalized,
                efer: state.efer,
                // Retaining translations is only a performance hint. Eager
                // eviction remains architecturally invisible and keeps the
                // emulator's untagged software TLB coherent.
                flush_tlb: true,
            })
        }
        4 => {
            if value & !CR4_SUPPORTED_MASK != 0 {
                return gp();
            }
            if state.efer & EFER_LMA != 0 && value & CR4_PAE == 0 {
                return gp();
            }
            if value & CR4_PCIDE != 0 && state.cr4 & CR4_PCIDE == 0 {
                if state.efer & EFER_LMA == 0 || state.cr3 & 0xFFF != 0 {
                    return gp();
                }
            }
            Ok(X86ControlWriteEffect {
                value,
                efer: state.efer,
                flush_tlb: true,
            })
        }
        8 => {
            if value & !0xF != 0 {
                return gp();
            }
            Ok(X86ControlWriteEffect {
                value,
                efer: state.efer,
                flush_tlb: false,
            })
        }
        _ => unreachable!("control selector must be decode-validated"),
    }
}

#[cfg(test)]
mod control_write_validation_tests {
    use super::*;

    fn state() -> X86ControlWriteState {
        X86ControlWriteState {
            cr0: CR0_PE | CR0_ET,
            cr3: 0,
            cr4: CR4_PAE,
            efer: 0,
            cs_l: false,
            tr_type: 9,
        }
    }

    #[test]
    fn compatibility_mode_can_leave_ia32e_but_64_bit_code_and_pcide_cannot() {
        let mut compatibility = state();
        compatibility.cr0 |= CR0_PG;
        compatibility.efer = EFER_LME | EFER_LMA;
        let effect = validate_x86_control_write(0, CR0_PE, compatibility).unwrap();
        assert_eq!(effect.value, CR0_PE | CR0_ET);
        assert_eq!(effect.efer & EFER_LMA, 0);

        let mut long_mode = compatibility;
        long_mode.cs_l = true;
        assert_eq!(
            validate_x86_control_write(0, CR0_PE, long_mode),
            Err(X86ControlWriteFault::GeneralProtection)
        );

        let mut pcide = compatibility;
        pcide.cr4 |= CR4_PCIDE;
        assert_eq!(
            validate_x86_control_write(0, CR0_PE, pcide),
            Err(X86ControlWriteFault::GeneralProtection)
        );
    }

    #[test]
    fn supported_cr4_profile_is_explicit_and_reserved_fields_fault() {
        let mut long_mode = state();
        long_mode.efer = EFER_LMA;
        let supported = CR4_PAE | CR4_MCE | CR4_DE | CR4_UMIP | (1 << 16) | (1 << 18) | (1 << 21);
        assert_eq!(
            validate_x86_control_write(4, supported, long_mode)
                .unwrap()
                .value,
            supported
        );
        for reserved in [0, 1, 12, 13, 14, 15, 19, 20, 23, 24, 25, 27, 28, 32] {
            assert_eq!(
                validate_x86_control_write(4, supported | (1 << reserved), long_mode),
                Err(X86ControlWriteFault::GeneralProtection),
                "CR4 bit {reserved}"
            );
        }
    }
}
