//! Features of the host CPU, by their names in `/proc/cpuinfo` of Linux.

#[cfg(target_os = "linux")]
pub(in super::super) fn host_has_aarch64_feature(feature: &str) -> bool {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .map(|cpuinfo| {
            cpuinfo.lines().any(|line| {
                let Some((name, value)) = line.split_once(':') else {
                    return false;
                };
                matches!(name.trim(), "Features" | "flags")
                    && value.split_whitespace().any(|flag| flag == feature)
            })
        })
        .unwrap_or(false)
}

/// The kernel of macOS reports each feature by its architectural name.
#[cfg(target_os = "macos")]
pub(in super::super) fn host_has_aarch64_feature(feature: &str) -> bool {
    let name = match feature {
        "aes" => c"hw.optional.arm.FEAT_AES",
        "afp" => c"hw.optional.arm.FEAT_AFP",
        "asimddp" => c"hw.optional.arm.FEAT_DotProd",
        "asimdfhm" => c"hw.optional.arm.FEAT_FHM",
        "asimdhp" | "fphp" => c"hw.optional.arm.FEAT_FP16",
        "atomics" => c"hw.optional.arm.FEAT_LSE",
        "bf16" => c"hw.optional.arm.FEAT_BF16",
        "bti" => c"hw.optional.arm.FEAT_BTI",
        "crc32" => c"hw.optional.arm.FEAT_CRC32",
        "fcma" => c"hw.optional.arm.FEAT_FCMA",
        "flagm" => c"hw.optional.arm.FEAT_FlagM",
        "flagm2" => c"hw.optional.arm.FEAT_FlagM2",
        "frint" => c"hw.optional.arm.FEAT_FRINTTS",
        "i8mm" => c"hw.optional.arm.FEAT_I8MM",
        "jscvt" => c"hw.optional.arm.FEAT_JSCVT",
        "lrcpc" => c"hw.optional.arm.FEAT_LRCPC",
        "paca" => c"hw.optional.arm.FEAT_PAuth",
        "pmull" => c"hw.optional.arm.FEAT_PMULL",
        "rpres" => c"hw.optional.arm.FEAT_RPRES",
        "sb" => c"hw.optional.arm.FEAT_SB",
        "sha1" => c"hw.optional.arm.FEAT_SHA1",
        "sha2" => c"hw.optional.arm.FEAT_SHA256",
        "sha3" => c"hw.optional.arm.FEAT_SHA3",
        "sha512" => c"hw.optional.arm.FEAT_SHA512",
        // macOS does not report FEAT_DGH. DGH is a hint, which a CPU without the
        // feature executes as NOP.
        "dgh" => return true,
        // Apple CPUs have SVE instructions only in streaming mode.
        _ if feature.starts_with("sve") => return false,
        _ => panic!("the macOS name of the CPU feature {feature} is missing"),
    };
    let mut value = 0i32;
    let mut size = size_of_val(&value);
    // SAFETY: `name` is a C string, and `value` and `size` are live, aligned
    // locals. The kernel writes at most `size` bytes to `value`, and every bit
    // pattern is an `i32`. Without a new value the call only reads.
    let status = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&raw mut value).cast(),
            &raw mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    // A kernel that does not know the name fails.
    status == 0 && value != 0
}

/// Select a vector length of 128 bits, and return the length in bytes that the
/// kernel chose.
#[cfg(target_os = "linux")]
pub(in super::super) fn pin_sve_vl_128() -> Option<usize> {
    // SAFETY: PR_SVE_SET_VL takes its arguments by value. It changes the vector
    // registers of this thread, in which no value is live across the call.
    let ret = unsafe {
        libc::prctl(
            50, // PR_SVE_SET_VL
            16usize as libc::c_ulong,
            0usize as libc::c_ulong,
            0usize as libc::c_ulong,
            0usize as libc::c_ulong,
        )
    };
    if ret < 0 {
        None
    } else {
        Some((ret as usize) & 0xffff)
    }
}

#[cfg(target_os = "macos")]
pub(in super::super) fn pin_sve_vl_128() -> Option<usize> {
    None
}
