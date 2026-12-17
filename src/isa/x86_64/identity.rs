//! Initial APIC identity and represented IA32_APIC_BASE state.
pub(crate) const APIC_BASE_BSP: u64 = 1 << 8;
pub(crate) const APIC_BASE_EXTD: u64 = 1 << 10;
pub(crate) const APIC_BASE_ENABLED: u64 = 0xfee0_0800;

pub(crate) fn initial_apic_base(id: u32) -> u64 {
    APIC_BASE_ENABLED | if id == 0 { APIC_BASE_BSP } else { 0 }
}

/// True when `IA32_APIC_BASE` has both Global Enable (bit 11) and x2APIC
/// Extended Mode (bit 10) set.
#[inline]
pub(crate) fn x2apic_enabled(apic_base: u64) -> bool {
    (apic_base & (APIC_BASE_ENABLED | APIC_BASE_EXTD)) == (APIC_BASE_ENABLED | APIC_BASE_EXTD)
}

/// The current fixed-address xAPIC profile represents the writable BSP flag.
/// Mode, enable and relocation changes require their complete device semantics.
pub(crate) fn valid_apic_base(value: u64) -> bool {
    value & !APIC_BASE_BSP == APIC_BASE_ENABLED
}

/// Validates an `IA32_APIC_BASE` write when x2APIC mode is supported on a VM
/// with an attached `LocalApic`. Enforces Intel SDM Vol. 3A Table 10-5
/// legal mode transitions (xAPIC -> x2APIC is valid; x2APIC -> xAPIC directly
/// without clearing EN faults `#GP(0)`).
pub(crate) fn valid_apic_base_transition(current: u64, next: u64, x2apic_supported: bool) -> bool {
    if !x2apic_supported {
        return valid_apic_base(next);
    }
    let allowed_mask = APIC_BASE_BSP | APIC_BASE_EXTD;
    if next & !allowed_mask != APIC_BASE_ENABLED {
        return false;
    }
    // Intel SDM: transitioning directly from x2APIC (EXTD=1, EN=1) back to
    // xAPIC (EXTD=0, EN=1) is illegal and raises #GP(0).
    if x2apic_enabled(current) && !x2apic_enabled(next) {
        return false;
    }
    true
}

/// Preserve a profile's feature and topology geometry while supplying identity.
/// Callers apply extended-leaf projection only to their supported topology leaf.
pub(crate) fn project_cpuid(
    leaf: u32,
    mut value: (u32, u32, u32, u32),
    id: u32,
) -> (u32, u32, u32, u32) {
    match leaf {
        1 => value.1 = (value.1 & 0x00ff_ffff) | ((id & 255) << 24),
        0x0b | 0x1f => value.3 = id,
        _ => {}
    }
    value
}
