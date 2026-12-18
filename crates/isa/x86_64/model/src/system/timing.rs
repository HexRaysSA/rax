//! Legacy performance counter reads.

pub const CR0_PE: u64 = 1;
const CR4_PCE: u64 = 1 << 8;

/// Deterministic legacy-PMU profile used while CPUID.0AH:EAX[7:0] is zero.
/// Intel defines 40-bit general-purpose counters for that profile and uses
/// ECX[30:0] as the model-specific counter index. RAX exposes eight such
/// counters, all backed by the unadjusted guest reference clock.
pub const X86_LEGACY_PMC_COUNT: u32 = 8;
pub const X86_LEGACY_PMC_WIDTH: u32 = 40;
const X86_LEGACY_PMC_MASK: u64 = (1_u64 << X86_LEGACY_PMC_WIDTH) - 1;
const X86_LEGACY_PMC_FAST: u32 = 1 << 31;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86PmcState {
    pub cr0: u64,
    pub cr4: u64,
    /// Effective CPL; virtual-8086 execution is represented as CPL3.
    pub cpl: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86PmcFault {
    GeneralProtection,
}

/// Evaluate one RDPMC against the deterministic legacy-PMU profile.
///
/// `counter_base` is an unadjusted guest reference-clock count. The operation
/// is pure so direct execution, canonical SMIR interpretation, and the native
/// helper share selector, privilege, width, and fast-read semantics.
pub fn read_x86_pmc(
    selector: u32,
    state: X86PmcState,
    counter_base: u64,
) -> core::result::Result<u64, X86PmcFault> {
    let permitted = state.cr0 & CR0_PE == 0 || state.cr4 & CR4_PCE != 0 || state.cpl == 0;
    let counter_index = selector & !X86_LEGACY_PMC_FAST;
    if !permitted || counter_index >= X86_LEGACY_PMC_COUNT {
        return Err(X86PmcFault::GeneralProtection);
    }

    let value = counter_base & X86_LEGACY_PMC_MASK;
    if selector & X86_LEGACY_PMC_FAST != 0 {
        Ok(value & u64::from(u32::MAX))
    } else {
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(cr0: u64, cr4: u64, cpl: u8) -> X86PmcState {
        X86PmcState { cr0, cr4, cpl }
    }

    #[test]
    fn legacy_pmc_selector_and_width_boundaries_are_exact() {
        let counter = 0xABCD_EF12_3456_7890;
        for selector in 0..X86_LEGACY_PMC_COUNT {
            assert_eq!(
                read_x86_pmc(selector, state(CR0_PE, 0, 0), counter),
                Ok(counter & X86_LEGACY_PMC_MASK)
            );
            assert_eq!(
                read_x86_pmc(selector | X86_LEGACY_PMC_FAST, state(CR0_PE, 0, 0), counter),
                Ok(counter & u64::from(u32::MAX))
            );
        }
        for selector in [8, 1 << 29, 1 << 30, u32::MAX] {
            assert_eq!(
                read_x86_pmc(selector, state(CR0_PE, 0, 0), counter),
                Err(X86PmcFault::GeneralProtection),
                "selector={selector:#010x}"
            );
        }
    }

    #[test]
    fn legacy_pmc_privilege_gate_models_pce_and_real_mode() {
        assert_eq!(
            read_x86_pmc(0, state(CR0_PE, 0, 3), 1),
            Err(X86PmcFault::GeneralProtection)
        );
        for allowed in [
            state(CR0_PE, 0, 0),
            state(CR0_PE, CR4_PCE, 3),
            state(0, 0, 3),
        ] {
            assert_eq!(read_x86_pmc(0, allowed, 1), Ok(1));
        }
    }
}
