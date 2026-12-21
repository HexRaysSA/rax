//! Flag conversion between the x86 guest and the AArch64 trampoline.

const X86_CF: u64 = 1 << 0;
const X86_ZF: u64 = 1 << 6;
const X86_SF: u64 = 1 << 7;
const X86_OF: u64 = 1 << 11;
const X86_NZCV: u64 = X86_CF | X86_ZF | X86_SF | X86_OF;

const A64_N: u64 = 1 << 31;
const A64_Z: u64 = 1 << 30;
const A64_C: u64 = 1 << 29;
const A64_V: u64 = 1 << 28;

/// Convert the four x86 status flags representable by AArch64 PSTATE into
/// architectural NZCV bit positions. PF/AF and every control flag remain in the
/// x86 state object and are deliberately not encoded here.
pub fn x86_rflags_to_aarch64_nzcv(rflags: u64) -> u64 {
    (u64::from(rflags & X86_SF != 0) * A64_N)
        | (u64::from(rflags & X86_ZF != 0) * A64_Z)
        | (u64::from(rflags & X86_CF != 0) * A64_C)
        | (u64::from(rflags & X86_OF != 0) * A64_V)
}

/// Merge architectural NZCV back into an x86 RFLAGS snapshot. Exactly
/// CF/ZF/SF/OF are replaced; PF/AF, control flags, reserved bits, and all other
/// state are preserved from `prior_rflags`.
pub fn merge_aarch64_nzcv_into_x86_rflags(prior_rflags: u64, nzcv: u64) -> u64 {
    (prior_rflags & !X86_NZCV)
        | (u64::from(nzcv & A64_C != 0) * X86_CF)
        | (u64::from(nzcv & A64_Z != 0) * X86_ZF)
        | (u64::from(nzcv & A64_N != 0) * X86_SF)
        | (u64::from(nzcv & A64_V != 0) * X86_OF)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_nzcv_combinations_replace_only_the_four_shared_flags() {
        for bits in 0..16_u64 {
            let nzcv = bits << 28;
            let rflags = (bits & 1) << 11 | (bits & 2) >> 1 | (bits & 4) << 4 | (bits & 8) << 4;

            for previous in [0, u64::MAX] {
                let merged = merge_aarch64_nzcv_into_x86_rflags(previous, nzcv);
                assert_eq!(merged, (previous & !0x8c1) | rflags);
                assert_eq!(x86_rflags_to_aarch64_nzcv(merged), nzcv);
            }
        }
    }
}
