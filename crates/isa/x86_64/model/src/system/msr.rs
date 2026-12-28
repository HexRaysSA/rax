//! Model-specific register reads and write validation.

pub const IA32_TSC: u32 = 0x10;
pub const IA32_PLATFORM_ID: u32 = 0x17;
pub const IA32_APIC_BASE: u32 = 0x1B;
pub const IA32_FEATURE_CONTROL: u32 = 0x3A;
pub const IA32_TSC_ADJUST: u32 = 0x3B;
pub const IA32_BIOS_SIGN_ID: u32 = 0x8B;
pub const IA32_UMWAIT_CONTROL: u32 = 0xE1;
pub const IA32_MTRRCAP: u32 = 0xFE;
pub const IA32_SYSENTER_CS: u32 = 0x174;
pub const IA32_SYSENTER_ESP: u32 = 0x175;
pub const IA32_SYSENTER_EIP: u32 = 0x176;
pub const IA32_MCG_CAP: u32 = 0x179;
pub const IA32_MCG_STATUS: u32 = 0x17A;
pub const IA32_MISC_ENABLE: u32 = 0x1A0;
pub const IA32_MTRR_PHYSBASE0: u32 = 0x200;
pub const IA32_MTRR_PHYSMASK0: u32 = 0x201;
pub const IA32_MTRR_FIX64K_00000: u32 = 0x250;
pub const IA32_MTRR_FIX16K_80000: u32 = 0x258;
pub const IA32_MTRR_FIX16K_A0000: u32 = 0x259;
pub const IA32_MTRR_FIX4K_C0000: u32 = 0x268;
pub const IA32_MTRR_FIX4K_F8000: u32 = 0x26F;
pub const IA32_PAT: u32 = 0x277;
pub const IA32_MTRR_DEF_TYPE: u32 = 0x2FF;
pub const IA32_TSC_DEADLINE: u32 = 0x6E0;
pub const IA32_XSS: u32 = 0xDA0;
pub const IA32_EFER: u32 = 0xC000_0080;
pub const IA32_STAR: u32 = 0xC000_0081;
pub const IA32_LSTAR: u32 = 0xC000_0082;
pub const IA32_CSTAR: u32 = 0xC000_0083;
pub const IA32_FMASK: u32 = 0xC000_0084;
pub const IA32_FS_BASE: u32 = 0xC000_0100;
pub const IA32_GS_BASE: u32 = 0xC000_0101;
pub const IA32_KERNEL_GS_BASE: u32 = 0xC000_0102;
pub const IA32_TSC_AUX: u32 = 0xC000_0103;

const CR0_PG: u64 = 1 << 31;
const EFER_SCE: u64 = 1 << 0;
const EFER_LME: u64 = 1 << 8;
const EFER_LMA: u64 = 1 << 10;
const EFER_NXE: u64 = 1 << 11;
const EFER_WRITABLE: u64 = EFER_SCE | EFER_LME | EFER_NXE;
const EFER_DEFINED: u64 = EFER_WRITABLE | EFER_LMA;

pub use rax_state::x86_64::emulator::{IA32_MISC_ENABLE_RESET, IA32_PAT_RESET};

/// IA32_UMWAIT_CONTROL defines bit 0 (C0.2 disable) and bits 31:2 (maximum
/// time). Bit 1 and the high 32 bits are reserved.
const UMWAIT_CONTROL_RESERVED: u64 = (1 << 1) | 0xFFFF_FFFF_0000_0000;

/// IA32_FEATURE_CONTROL locked bit (bit 0). VMX and SMX remain disabled.
pub const IA32_FEATURE_CONTROL_LOCKED: u64 = 1;

/// IA32_MTRRCAP: 8 variable ranges (VCNT=8), fixed ranges (FIX=1, bit 8),
/// write-combining (WC=1, bit 10).
pub const IA32_MTRRCAP_VALUE: u64 = 0x0508;

/// Number of variable MTRR range pairs exposed by `IA32_MTRRCAP`.
pub const MTRR_VARIABLE_RANGES: usize = 8;

/// Writable non-profile bits in `IA32_MISC_ENABLE`:
/// bit 3 (Automatic Thermal Control), bit 16 (Enhanced SpeedStep),
/// bit 22 (Limit CPUID Maxval), bit 23 (xTPR Message Disable).
/// Profile-fixed bits (0 fast strings, 11 BTS, 12 PEBS, 18 MONITOR, 34 XD
/// disable) remain immutable and fault #GP if toggled.
const MISC_ENABLE_WRITABLE: u64 = (1 << 3) | (1 << 16) | (1 << 22) | (1 << 23);

/// Architectural MTRR register bank (SDM Vol. 3A §12.11).
///
/// The emulator enforces architectural validation and state retention across
/// direct execution, standalone SMIR interpretation, helper-backed JIT, and
/// checkpoints while keeping physical memory coherent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct X86MtrrState {
    pub def_type: u64,
    pub phys_base: [u64; MTRR_VARIABLE_RANGES],
    pub phys_mask: [u64; MTRR_VARIABLE_RANGES],
    pub fixed_64k: u64,
    pub fixed_16k: [u64; 2],
    pub fixed_4k: [u64; 8],
}

/// Architectural MSR state shared by direct execution, standalone SMIR
/// interpretation, and helper-backed native execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86MsrState {
    pub apic_base: u64,
    pub cr0: u64,
    pub tsc_adjust: u64,
    pub tsc_aux: u32,
    pub efer: u64,
    pub star: u64,
    pub lstar: u64,
    pub cstar: u64,
    pub fmask: u64,
    pub sysenter_cs: u64,
    pub sysenter_esp: u64,
    pub sysenter_eip: u64,
    pub misc_enable: u64,
    pub pat: u64,
    pub umwait_control: u64,
    pub fs_base: u64,
    pub gs_base: u64,
    pub kernel_gs_base: u64,
    pub mtrr: X86MtrrState,
}

impl Default for X86MsrState {
    fn default() -> Self {
        Self {
            apic_base: crate::identity::initial_apic_base(0),
            cr0: 0,
            tsc_adjust: 0,
            tsc_aux: 0,
            efer: 0,
            star: 0,
            lstar: 0,
            cstar: 0,
            fmask: 0,
            sysenter_cs: 0,
            sysenter_esp: 0,
            sysenter_eip: 0,
            misc_enable: IA32_MISC_ENABLE_RESET,
            pat: IA32_PAT_RESET,
            umwait_control: 0,
            fs_base: 0,
            gs_base: 0,
            kernel_gs_base: 0,
            mtrr: X86MtrrState::default(),
        }
    }
}

/// Fully validated result of one WRMSR. Validation is pure and completes
/// before any caller-visible state is committed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86MsrWriteEffect {
    pub state: X86MsrState,
    /// WRMSR is serializing except for IA32_TSC_DEADLINE and x2APIC MSRs. The
    /// deterministic profile exposes no x2APIC MSRs.
    pub serializing: bool,
    /// Invalidate cached translations when a translation-relevant EFER bit
    /// changes. Validation remains non-committing; callers apply this effect
    /// only after the complete WRMSR candidate has been accepted.
    pub flush_tlb: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86MsrFault {
    GeneralProtection,
}

#[inline]
pub fn is_canonical_48(value: u64) -> bool {
    let upper = value >> 48;
    upper == if value & (1 << 47) != 0 { 0xFFFF } else { 0 }
}

/// IA32_PAT contains eight independent eight-bit memory-type fields. Bits
/// 7:3 of each field are reserved, and encodings 2 and 3 are reserved.
#[inline]
pub fn is_valid_pat(value: u64) -> bool {
    (0..8).all(|index| {
        let entry = ((value >> (index * 8)) & 0xFF) as u8;
        entry & !0x07 == 0 && entry != 2 && entry != 3
    })
}

/// Valid MTRR memory type encodings: UC(0), WC(1), WT(4), WP(5), WB(6).
#[inline]
pub fn is_valid_mtrr_type(mt: u8) -> bool {
    matches!(mt, 0 | 1 | 4 | 5 | 6)
}

/// Fixed-range MTRR registers contain eight independent 8-bit memory types.
#[inline]
pub fn is_valid_fixed_mtrr(value: u64) -> bool {
    (0..8).all(|index| is_valid_mtrr_type(((value >> (index * 8)) & 0xFF) as u8))
}

/// Read one implemented MSR. `tsc` is the caller's current architectural TSC,
/// including IA32_TSC_ADJUST.
pub fn read_x86_msr(
    index: u32,
    state: X86MsrState,
    tsc: u64,
) -> core::result::Result<u64, X86MsrFault> {
    let value = match index {
        IA32_TSC => tsc,
        // Platform zero is the sole microcode platform in this virtual CPU.
        IA32_PLATFORM_ID => 0,
        IA32_APIC_BASE => state.apic_base,
        // Locked with VMX/SMX disabled (matches firmware-locked CPU).
        IA32_FEATURE_CONTROL => IA32_FEATURE_CONTROL_LOCKED,
        IA32_TSC_ADJUST => state.tsc_adjust,
        // The deterministic profile has no updatable microcode image. Intel's
        // discovery sequence writes zero, executes CPUID, then reads this MSR;
        // a zero signature accurately reports that no revision is installed.
        IA32_BIOS_SIGN_ID => 0,
        IA32_UMWAIT_CONTROL => state.umwait_control,
        IA32_MTRRCAP => IA32_MTRRCAP_VALUE,
        IA32_SYSENTER_CS => state.sysenter_cs,
        IA32_SYSENTER_ESP => state.sysenter_esp,
        IA32_SYSENTER_EIP => state.sysenter_eip,
        // Machine Check Architecture: 0 error-reporting banks, no MCG_CTL.
        IA32_MCG_CAP => 0,
        IA32_MCG_STATUS => 0,
        IA32_MISC_ENABLE => state.misc_enable,
        idx if (IA32_MTRR_PHYSBASE0..IA32_MTRR_PHYSBASE0 + (MTRR_VARIABLE_RANGES as u32) * 2)
            .contains(&idx) =>
        {
            let pair = ((idx - IA32_MTRR_PHYSBASE0) / 2) as usize;
            if (idx & 1) == 0 {
                state.mtrr.phys_base[pair]
            } else {
                state.mtrr.phys_mask[pair]
            }
        }
        IA32_MTRR_FIX64K_00000 => state.mtrr.fixed_64k,
        IA32_MTRR_FIX16K_80000 => state.mtrr.fixed_16k[0],
        IA32_MTRR_FIX16K_A0000 => state.mtrr.fixed_16k[1],
        IA32_MTRR_FIX4K_C0000..=IA32_MTRR_FIX4K_F8000 => {
            state.mtrr.fixed_4k[(index - IA32_MTRR_FIX4K_C0000) as usize]
        }
        IA32_PAT => state.pat,
        IA32_MTRR_DEF_TYPE => state.mtrr.def_type,
        // The base profile does not latch a deadline because it does not expose
        // LAPIC deadline mode. Retaining the established zero value keeps the
        // hidden compatibility MSR deterministic.
        IA32_TSC_DEADLINE => 0,
        // CPUID.(EAX=0DH,ECX=1):ECX:EDX exposes no supervisor components.
        IA32_XSS => 0,
        IA32_EFER => state.efer,
        IA32_STAR => state.star,
        IA32_LSTAR => state.lstar,
        IA32_CSTAR => state.cstar,
        IA32_FMASK => state.fmask,
        IA32_FS_BASE => state.fs_base,
        IA32_GS_BASE => state.gs_base,
        IA32_KERNEL_GS_BASE => state.kernel_gs_base,
        IA32_TSC_AUX => u64::from(state.tsc_aux),
        _ => return Err(X86MsrFault::GeneralProtection),
    };
    Ok(value)
}

/// Validate and normalize one WRMSR candidate. `tsc` is the current
/// architectural TSC, including the old IA32_TSC_ADJUST value.
pub fn validate_x86_msr_write(
    index: u32,
    value: u64,
    mut state: X86MsrState,
    tsc: u64,
) -> core::result::Result<X86MsrWriteEffect, X86MsrFault> {
    let gp = || Err(X86MsrFault::GeneralProtection);
    let mut flush_tlb = false;

    match index {
        IA32_TSC => {
            // Writing IA32_TSC changes the local offset without changing the
            // invariant clock source: new_adjust = old_adjust + (value-old_tsc).
            state.tsc_adjust = state.tsc_adjust.wrapping_add(value.wrapping_sub(tsc));
        }
        IA32_PLATFORM_ID | IA32_FEATURE_CONTROL | IA32_MTRRCAP | IA32_MCG_CAP => return gp(),
        IA32_APIC_BASE => {
            if !crate::identity::valid_apic_base(value) {
                return gp();
            }
            state.apic_base = value;
        }
        IA32_TSC_ADJUST => state.tsc_adjust = value,
        IA32_BIOS_SIGN_ID => {
            // Software clears the latch before CPUID. Non-zero writes are not
            // part of the architectural discovery protocol and remain #GP.
            if value != 0 {
                return gp();
            }
        }
        IA32_UMWAIT_CONTROL => {
            if value & UMWAIT_CONTROL_RESERVED != 0 {
                return gp();
            }
            state.umwait_control = value;
        }
        IA32_SYSENTER_CS => {
            if value >> 32 != 0 {
                return gp();
            }
            state.sysenter_cs = value;
        }
        IA32_SYSENTER_ESP => {
            if !is_canonical_48(value) {
                return gp();
            }
            state.sysenter_esp = value;
        }
        IA32_SYSENTER_EIP => {
            if !is_canonical_48(value) {
                return gp();
            }
            state.sysenter_eip = value;
        }
        IA32_MCG_STATUS => {
            // Intel SDM Vol. 3B §15.3.1.2: software writes 0 to clear MCIP;
            // writing any non-zero value raises #GP(0).
            if value != 0 {
                return gp();
            }
        }
        IA32_MISC_ENABLE => {
            if (value ^ state.misc_enable) & !MISC_ENABLE_WRITABLE != 0 {
                return gp();
            }
            state.misc_enable = value;
        }
        idx if (IA32_MTRR_PHYSBASE0..IA32_MTRR_PHYSBASE0 + (MTRR_VARIABLE_RANGES as u32) * 2)
            .contains(&idx) =>
        {
            let pair = ((idx - IA32_MTRR_PHYSBASE0) / 2) as usize;
            if (idx & 1) == 0 {
                // PHYSBASE: bits 63:48 and 11:8 reserved; bits 7:0 = memory type.
                if value & 0xFFFF_0000_0000_0F00 != 0 || !is_valid_mtrr_type((value & 0xFF) as u8) {
                    return gp();
                }
                flush_tlb = value != state.mtrr.phys_base[pair];
                state.mtrr.phys_base[pair] = value;
            } else {
                // PHYSMASK: bits 63:48 and 10:0 reserved; bit 11 = valid.
                if value & 0xFFFF_0000_0000_07FF != 0 {
                    return gp();
                }
                flush_tlb = value != state.mtrr.phys_mask[pair];
                state.mtrr.phys_mask[pair] = value;
            }
        }
        IA32_MTRR_FIX64K_00000 => {
            if !is_valid_fixed_mtrr(value) {
                return gp();
            }
            flush_tlb = value != state.mtrr.fixed_64k;
            state.mtrr.fixed_64k = value;
        }
        IA32_MTRR_FIX16K_80000 => {
            if !is_valid_fixed_mtrr(value) {
                return gp();
            }
            flush_tlb = value != state.mtrr.fixed_16k[0];
            state.mtrr.fixed_16k[0] = value;
        }
        IA32_MTRR_FIX16K_A0000 => {
            if !is_valid_fixed_mtrr(value) {
                return gp();
            }
            flush_tlb = value != state.mtrr.fixed_16k[1];
            state.mtrr.fixed_16k[1] = value;
        }
        IA32_MTRR_FIX4K_C0000..=IA32_MTRR_FIX4K_F8000 => {
            if !is_valid_fixed_mtrr(value) {
                return gp();
            }
            let slot = (index - IA32_MTRR_FIX4K_C0000) as usize;
            flush_tlb = value != state.mtrr.fixed_4k[slot];
            state.mtrr.fixed_4k[slot] = value;
        }
        IA32_PAT => {
            if !is_valid_pat(value) {
                return gp();
            }
            flush_tlb = value != state.pat;
            state.pat = value;
        }
        IA32_MTRR_DEF_TYPE => {
            // Bits 7:0 = default type; bit 10 = FE; bit 11 = E; all others reserved.
            if value & !(0x0C00 | 0xFF) != 0 || !is_valid_mtrr_type((value & 0xFF) as u8) {
                return gp();
            }
            flush_tlb = value != state.mtrr.def_type;
            state.mtrr.def_type = value;
        }
        IA32_TSC_DEADLINE => {
            // Compatibility MSR: accepted but intentionally not latched.
        }
        IA32_XSS => {
            if value != 0 {
                return gp();
            }
        }
        IA32_EFER => {
            if value & !EFER_DEFINED != 0 {
                return gp();
            }
            if state.cr0 & CR0_PG != 0 && (value ^ state.efer) & EFER_LME != 0 {
                return gp();
            }
            // LMA is processor-maintained and ignores software writes. This
            // permits the standard read/modify/write sequence while active.
            let normalized = (value & EFER_WRITABLE) | (state.efer & EFER_LMA);
            flush_tlb = (normalized ^ state.efer) & (EFER_LME | EFER_NXE) != 0;
            state.efer = normalized;
        }
        IA32_STAR => state.star = value,
        IA32_LSTAR => {
            if !is_canonical_48(value) {
                return gp();
            }
            state.lstar = value;
        }
        IA32_CSTAR => state.cstar = value,
        IA32_FMASK => {
            if value >> 32 != 0 {
                return gp();
            }
            state.fmask = value;
        }
        IA32_FS_BASE => {
            if !is_canonical_48(value) {
                return gp();
            }
            state.fs_base = value;
        }
        IA32_GS_BASE => {
            if !is_canonical_48(value) {
                return gp();
            }
            state.gs_base = value;
        }
        IA32_KERNEL_GS_BASE => {
            if !is_canonical_48(value) {
                return gp();
            }
            state.kernel_gs_base = value;
        }
        IA32_TSC_AUX => {
            if value >> 32 != 0 {
                return gp();
            }
            state.tsc_aux = value as u32;
        }
        _ => return gp(),
    }

    Ok(X86MsrWriteEffect {
        state,
        serializing: index != IA32_TSC_DEADLINE,
        flush_tlb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_48_boundaries_are_exact() {
        for value in [0, 0x0000_7FFF_FFFF_FFFF, 0xFFFF_8000_0000_0000, u64::MAX] {
            assert!(is_canonical_48(value), "{value:#018x}");
        }
        for value in [0x0000_8000_0000_0000, 0xFFFF_7FFF_FFFF_FFFF] {
            assert!(!is_canonical_48(value), "{value:#018x}");
        }
    }

    #[test]
    fn efer_writes_preserve_lma_and_reject_reserved_or_live_lme_changes() {
        let state = X86MsrState {
            cr0: CR0_PG,
            efer: EFER_LME | EFER_LMA | EFER_NXE,
            ..Default::default()
        };
        let effect = validate_x86_msr_write(
            IA32_EFER,
            EFER_SCE | EFER_LME | EFER_LMA | EFER_NXE,
            state,
            0,
        )
        .unwrap();
        assert_eq!(effect.state.efer, EFER_SCE | EFER_LME | EFER_LMA | EFER_NXE);
        assert!(!effect.flush_tlb, "SCE alone does not affect translation");
        let nxe_effect = validate_x86_msr_write(IA32_EFER, EFER_LME | EFER_LMA, state, 0).unwrap();
        assert!(nxe_effect.flush_tlb, "NXE changes invalidate translations");
        assert_eq!(
            validate_x86_msr_write(IA32_EFER, EFER_SCE | EFER_NXE, state, 0),
            Err(X86MsrFault::GeneralProtection)
        );
        assert_eq!(
            validate_x86_msr_write(IA32_EFER, state.efer | (1 << 12), state, 0),
            Err(X86MsrFault::GeneralProtection)
        );
    }

    #[test]
    fn unknown_and_noncanonical_msr_accesses_fault_without_state() {
        let state = X86MsrState {
            fs_base: 0x1234,
            ..Default::default()
        };
        assert_eq!(
            read_x86_msr(0xDEAD_BEEF, state, 0),
            Err(X86MsrFault::GeneralProtection)
        );
        assert_eq!(
            validate_x86_msr_write(IA32_FS_BASE, 0x0000_8000_0000_0000, state, 0),
            Err(X86MsrFault::GeneralProtection)
        );
        assert_eq!(state.fs_base, 0x1234);
    }

    #[test]
    fn misc_enable_reset_and_read_only_profile_bits_are_exact() {
        let state = X86MsrState::default();
        assert_eq!(
            read_x86_msr(IA32_MISC_ENABLE, state, 0),
            Ok(IA32_MISC_ENABLE_RESET)
        );

        let effect = validate_x86_msr_write(IA32_MISC_ENABLE, state.misc_enable, state, 0).unwrap();
        assert_eq!(effect.state.misc_enable, state.misc_enable);
        assert!(!effect.flush_tlb);

        // Fast strings, BTS and PEBS availability, MONITOR and XD disable.
        for fixed_bit in [1 << 0, 1 << 11, 1 << 12, 1 << 18, 1 << 34] {
            assert_eq!(
                validate_x86_msr_write(IA32_MISC_ENABLE, state.misc_enable ^ fixed_bit, state, 0,),
                Err(X86MsrFault::GeneralProtection)
            );
        }
    }

    #[test]
    fn bios_signature_discovery_accepts_only_the_architectural_clear() {
        let state = X86MsrState::default();
        assert_eq!(read_x86_msr(IA32_BIOS_SIGN_ID, state, 0), Ok(0));
        assert_eq!(
            validate_x86_msr_write(IA32_BIOS_SIGN_ID, 0, state, 0)
                .unwrap()
                .state,
            state
        );
        assert_eq!(
            validate_x86_msr_write(IA32_BIOS_SIGN_ID, 1, state, 0),
            Err(X86MsrFault::GeneralProtection)
        );
    }

    #[test]
    fn platform_and_supervisor_xstate_msrs_match_cpuid_profile() {
        let state = X86MsrState::default();
        assert_eq!(read_x86_msr(IA32_PLATFORM_ID, state, 0), Ok(0));
        assert_eq!(read_x86_msr(IA32_XSS, state, 0), Ok(0));
        assert_eq!(
            validate_x86_msr_write(IA32_PLATFORM_ID, 0, state, 0),
            Err(X86MsrFault::GeneralProtection)
        );
        assert!(validate_x86_msr_write(IA32_XSS, 0, state, 0).is_ok());
        assert_eq!(
            validate_x86_msr_write(IA32_XSS, 1, state, 0),
            Err(X86MsrFault::GeneralProtection)
        );
    }

    #[test]
    fn umwait_control_matches_advertised_waitpkg_profile() {
        let state = X86MsrState::default();
        assert_eq!(read_x86_msr(IA32_UMWAIT_CONTROL, state, 0), Ok(0));

        for value in [1, 4, 0x0000_0000_FFFF_FFFD] {
            let effect = validate_x86_msr_write(IA32_UMWAIT_CONTROL, value, state, 0).unwrap();
            assert_eq!(effect.state.umwait_control, value);
            assert_eq!(
                read_x86_msr(IA32_UMWAIT_CONTROL, effect.state, 0),
                Ok(value)
            );
        }
        for reserved in [2, 0x1_0000_0000, u64::MAX] {
            assert_eq!(
                validate_x86_msr_write(IA32_UMWAIT_CONTROL, reserved, state, 0),
                Err(X86MsrFault::GeneralProtection)
            );
        }
    }

    #[test]
    fn pat_accepts_all_memory_types_and_rejects_every_reserved_encoding() {
        let state = X86MsrState::default();
        assert_eq!(read_x86_msr(IA32_PAT, state, 0), Ok(IA32_PAT_RESET));

        let all_defined = 0x0706_0504_0100_0706;
        let effect = validate_x86_msr_write(IA32_PAT, all_defined, state, 0).unwrap();
        assert_eq!(effect.state.pat, all_defined);
        assert!(effect.flush_tlb);
        assert!(
            !validate_x86_msr_write(IA32_PAT, IA32_PAT_RESET, state, 0)
                .unwrap()
                .flush_tlb
        );

        for byte_index in 0..8 {
            for reserved in [2_u64, 3, 8, 0x80, 0xFF] {
                let value =
                    (IA32_PAT_RESET & !(0xFF << (byte_index * 8))) | (reserved << (byte_index * 8));
                assert!(
                    !is_valid_pat(value),
                    "entry {byte_index}, value {value:#018x}"
                );
                assert_eq!(
                    validate_x86_msr_write(IA32_PAT, value, state, 0),
                    Err(X86MsrFault::GeneralProtection),
                    "entry {byte_index}, value {value:#018x}"
                );
            }
        }
    }

    #[test]
    fn mtrr_and_feature_control_msrs_enforce_architectural_validation() {
        let state = X86MsrState::default();
        assert_eq!(read_x86_msr(IA32_FEATURE_CONTROL, state, 0), Ok(1));
        assert_eq!(
            validate_x86_msr_write(IA32_FEATURE_CONTROL, 1, state, 0),
            Err(X86MsrFault::GeneralProtection)
        );
        assert_eq!(read_x86_msr(IA32_MTRRCAP, state, 0), Ok(IA32_MTRRCAP_VALUE));
        assert_eq!(
            validate_x86_msr_write(IA32_MTRRCAP, 0, state, 0),
            Err(X86MsrFault::GeneralProtection)
        );

        // DEF_TYPE: enable MTRRs + fixed ranges + WB default (0xC06).
        let eff = validate_x86_msr_write(IA32_MTRR_DEF_TYPE, 0x0C06, state, 0).unwrap();
        assert!(eff.flush_tlb);
        assert_eq!(read_x86_msr(IA32_MTRR_DEF_TYPE, eff.state, 0), Ok(0x0C06));
        assert_eq!(
            validate_x86_msr_write(IA32_MTRR_DEF_TYPE, 0x0C02, state, 0),
            Err(X86MsrFault::GeneralProtection)
        );
        assert_eq!(
            validate_x86_msr_write(IA32_MTRR_DEF_TYPE, 0x1C06, state, 0),
            Err(X86MsrFault::GeneralProtection)
        );

        // Variable PHYSBASE / PHYSMASK roundtrip and reserved-bit rejection.
        let base_val = 0x0000_0000_8000_0006; // 2 GiB base, WB
        let mask_val = 0x0000_FFFF_8000_0800; // 2 GiB mask, valid
        let eff = validate_x86_msr_write(IA32_MTRR_PHYSBASE0, base_val, eff.state, 0).unwrap();
        let eff = validate_x86_msr_write(IA32_MTRR_PHYSMASK0, mask_val, eff.state, 0).unwrap();
        assert_eq!(
            read_x86_msr(IA32_MTRR_PHYSBASE0, eff.state, 0),
            Ok(base_val)
        );
        assert_eq!(
            read_x86_msr(IA32_MTRR_PHYSMASK0, eff.state, 0),
            Ok(mask_val)
        );
        assert_eq!(
            validate_x86_msr_write(IA32_MTRR_PHYSBASE0, 0x0001_0000_0000_0006, eff.state, 0),
            Err(X86MsrFault::GeneralProtection)
        );
        assert_eq!(
            validate_x86_msr_write(IA32_MTRR_PHYSMASK0, 0x0000_FFFF_8000_0801, eff.state, 0),
            Err(X86MsrFault::GeneralProtection)
        );

        // Fixed MTRRs accept all valid types (WB=6) and reject reserved type 7.
        let all_wb = 0x0606_0606_0606_0606;
        let eff = validate_x86_msr_write(IA32_MTRR_FIX64K_00000, all_wb, eff.state, 0).unwrap();
        let eff = validate_x86_msr_write(IA32_MTRR_FIX4K_F8000, all_wb, eff.state, 0).unwrap();
        assert_eq!(
            read_x86_msr(IA32_MTRR_FIX64K_00000, eff.state, 0),
            Ok(all_wb)
        );
        assert_eq!(
            read_x86_msr(IA32_MTRR_FIX4K_F8000, eff.state, 0),
            Ok(all_wb)
        );
        assert_eq!(
            validate_x86_msr_write(IA32_MTRR_FIX16K_80000, 0x0706_0606_0606_0606, eff.state, 0),
            Err(X86MsrFault::GeneralProtection)
        );
    }

    #[test]
    fn write_effects_classify_serialization_and_gs_base_state_exactly() {
        let state = X86MsrState::default();
        assert!(
            validate_x86_msr_write(IA32_STAR, 0x1234, state, 0)
                .unwrap()
                .serializing
        );
        assert!(
            !validate_x86_msr_write(IA32_TSC_DEADLINE, u64::MAX, state, 0)
                .unwrap()
                .serializing
        );
        for base in [0, 0x1000] {
            let effect = validate_x86_msr_write(IA32_GS_BASE, base, state, 0).unwrap();
            assert_eq!(effect.state.gs_base, base);
            assert_eq!(effect.state.cr0, state.cr0);
            assert!(!effect.flush_tlb);
        }
    }
}
