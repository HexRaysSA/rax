//! Host features for x86-64 native execution.

#[cfg(target_arch = "x86_64")]
pub(crate) fn x86_host_has_avx512er() -> bool {
    if !crate::host::can_probe_avx512() {
        return false;
    }
    // CPUID.(EAX=07H,ECX=0):EBX[27] enumerates AVX512ER. AVX-512 OS-state
    // enablement is checked independently through the AVX512F runtime probe.
    unsafe {
        let max_leaf = std::arch::x86_64::__cpuid(0).eax;
        max_leaf >= 7 && std::arch::x86_64::__cpuid_count(7, 0).ebx & (1 << 27) != 0
    }
}
