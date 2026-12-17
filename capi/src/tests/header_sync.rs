//! `rax.h` is the hand-written source of truth for the ABI; the Rust
//! constants must mirror it exactly.
use crate::arch::RAX_MODE_USER;
use crate::hook::RAX_HOOK_SYSCALL;
use crate::run::RAX_STOP_SYSCALL;
use crate::user::*;

const HEADER: &str = include_str!("../../include/rax.h");

/// The value of a simple `#define NAME value` in `rax.h`: a decimal or hex
/// literal with an optional `u` suffix, or `(1u << n)`.
fn define(name: &str) -> u64 {
    let line = HEADER
        .lines()
        .find(|line| {
            let mut words = line.split_whitespace();
            words.next() == Some("#define") && words.next() == Some(name)
        })
        .unwrap_or_else(|| panic!("{name} is not defined in rax.h"));
    let value = line
        .split_whitespace()
        .skip(2)
        .take_while(|word| !word.starts_with("/*"))
        .collect::<String>();
    let literal = |text: &str| -> u64 {
        let text = text.trim_end_matches(['u', 'U']);
        match text.strip_prefix("0x") {
            Some(hex) => u64::from_str_radix(hex, 16).unwrap(),
            None => text.parse().unwrap(),
        }
    };
    match value
        .strip_prefix("(1u<<")
        .and_then(|v| v.strip_suffix(')'))
    {
        Some(shift) => 1 << literal(shift),
        None => literal(&value),
    }
}

#[test]
fn abi_1_5_constants_match_the_header() {
    assert_eq!(define("RAX_API_MINOR"), u64::from(crate::RAX_API_MINOR));
    assert_eq!(define("RAX_MODE_USER"), u64::from(RAX_MODE_USER));
    assert_eq!(define("RAX_STOP_SYSCALL"), RAX_STOP_SYSCALL as u64);
    assert_eq!(define("RAX_HOOK_SYSCALL"), u64::from(RAX_HOOK_SYSCALL));
    for (name, value) in [
        ("RAX_SYSCALL_INSN_SYSCALL", RAX_SYSCALL_INSN_SYSCALL),
        ("RAX_SYSCALL_INSN_SYSENTER", RAX_SYSCALL_INSN_SYSENTER),
        ("RAX_SYSCALL_INSN_SVC", RAX_SYSCALL_INSN_SVC),
        ("RAX_SYSCALL_INSN_ECALL", RAX_SYSCALL_INSN_ECALL),
        ("RAX_EXCEPTION_INFO_VERSION", RAX_EXCEPTION_INFO_VERSION),
        ("RAX_EXCEPTION_VALID", RAX_EXCEPTION_VALID),
        ("RAX_EXCEPTION_SYNDROME", RAX_EXCEPTION_SYNDROME),
        ("RAX_EXCEPTION_SOFTWARE", RAX_EXCEPTION_SOFTWARE),
    ] {
        assert_eq!(define(name), u64::from(value), "{name}");
    }
}

#[test]
fn new_register_ids_match_the_header() {
    use crate::reg::rax_reg_size;
    let x86 = crate::arch::RaxArch::X86 as i32;
    let arm64 = crate::arch::RaxArch::Arm64 as i32;
    let riscv = crate::arch::RaxArch::Riscv64 as i32;
    let cortexm = crate::arch::RaxArch::CortexM as i32;
    for (name, arch, width) in [
        ("RAX_X86_REG_KERNEL_GS_BASE", x86, 8),
        ("RAX_X86_REG_TSC_AUX", x86, 4),
        ("RAX_X86_REG_PKRU", x86, 4),
        ("RAX_X86_REG_TR_ATTR", x86, 4),
        ("RAX_X86_REG_LDTR_ATTR", x86, 4),
        ("RAX_X86_REG_FPCW", x86, 2),
        ("RAX_X86_REG_FPSW", x86, 2),
        ("RAX_X86_REG_FPTAG", x86, 2),
        ("RAX_X86_REG_FOP", x86, 2),
        ("RAX_X86_REG_FIP", x86, 8),
        ("RAX_X86_REG_FDP", x86, 8),
        ("RAX_X86_REG_MXCSR", x86, 4),
        ("RAX_ARM64_REG_TPIDR_EL0", arm64, 8),
        ("RAX_ARM64_REG_TPIDRRO_EL0", arm64, 8),
        ("RAX_ARM64_REG_TPIDR_EL1", arm64, 8),
        ("RAX_ARM64_REG_SP_EL0", arm64, 8),
        ("RAX_ARM64_REG_SP_EL1", arm64, 8),
        ("RAX_ARM64_REG_ELR_EL1", arm64, 8),
        ("RAX_ARM64_REG_SPSR_EL1", arm64, 8),
        ("RAX_ARM64_REG_ESR_EL1", arm64, 8),
        ("RAX_ARM64_REG_FAR_EL1", arm64, 8),
        ("RAX_ARM64_REG_VBAR_EL1", arm64, 8),
        ("RAX_ARM64_REG_SCTLR_EL1", arm64, 8),
        ("RAX_ARM64_REG_TCR_EL1", arm64, 8),
        ("RAX_ARM64_REG_TTBR0_EL1", arm64, 8),
        ("RAX_ARM64_REG_TTBR1_EL1", arm64, 8),
        ("RAX_ARM64_REG_MAIR_EL1", arm64, 8),
        ("RAX_ARM64_REG_CNTP_CTL_EL0", arm64, 8),
        ("RAX_ARM64_REG_CNTP_CVAL_EL0", arm64, 8),
        ("RAX_ARM64_REG_CNTV_CTL_EL0", arm64, 8),
        ("RAX_ARM64_REG_CNTV_CVAL_EL0", arm64, 8),
        ("RAX_RISCV_REG_PRIV", riscv, 1),
        ("RAX_CM_REG_VTOR", cortexm, 4),
        ("RAX_CM_REG_CCR", cortexm, 4),
        ("RAX_CM_REG_SHCSR", cortexm, 4),
        ("RAX_CM_REG_CFSR", cortexm, 4),
        ("RAX_CM_REG_HFSR", cortexm, 4),
        ("RAX_CM_REG_BFAR", cortexm, 4),
        ("RAX_CM_REG_AIRCR", cortexm, 4),
        ("RAX_CM_REG_SHPR1", cortexm, 4),
        ("RAX_CM_REG_SHPR2", cortexm, 4),
        ("RAX_CM_REG_SHPR3", cortexm, 4),
    ] {
        assert_eq!(rax_reg_size(arch, define(name) as i32), width, "{name}");
    }
    for family in [
        "#define RAX_X86_ST(i)            (0x1200 + (i))",
        "#define RAX_X86_SEG_ATTR(i)      (0x1300 + (i))",
        "#define RAX_ARM_D(i)    (0x0300 + (i))",
        "#define RAX_ARM_Q(i)    (0x0400 + (i))",
        "#define RAX_RISCV_V(i)       (0x0300 + (i))",
        "#define RAX_RISCV_CSR(n)     (0x1000 + (n))",
    ] {
        assert!(HEADER.contains(family), "{family}");
    }
}

#[test]
fn exception_record_layout_matches_the_header() {
    use std::mem::{offset_of, size_of};
    assert_eq!(size_of::<RaxExceptionInfo>(), 40);
    assert_eq!(offset_of!(RaxExceptionInfo, vector), 8);
    assert_eq!(offset_of!(RaxExceptionInfo, flags), 12);
    assert_eq!(offset_of!(RaxExceptionInfo, pc), 16);
    assert_eq!(offset_of!(RaxExceptionInfo, return_pc), 24);
    assert_eq!(offset_of!(RaxExceptionInfo, syndrome), 32);
}

#[test]
fn process_abi_constants_match_the_header() {
    use crate::process::*;
    for (name, value) in [
        ("RAX_PROCESS_RESULT_VERSION", RAX_PROCESS_RESULT_VERSION),
        ("RAX_PROCESS_READY", RAX_PROCESS_READY),
        ("RAX_PROCESS_BUDGET", RAX_PROCESS_BUDGET),
        ("RAX_PROCESS_BLOCKED", RAX_PROCESS_BLOCKED),
        ("RAX_PROCESS_CANCELLED", RAX_PROCESS_CANCELLED),
        ("RAX_PROCESS_EXITED", RAX_PROCESS_EXITED),
        ("RAX_PROCESS_FAILED", RAX_PROCESS_FAILED),
        ("RAX_PROCESS_TIMEOUT", RAX_PROCESS_TIMEOUT),
        ("RAX_PROCESS_STDOUT", RAX_PROCESS_STDOUT),
        ("RAX_PROCESS_STDERR", RAX_PROCESS_STDERR),
    ] {
        assert_eq!(define(name), u64::from(value), "{name}");
    }
    assert_eq!(std::mem::size_of::<RaxProcessResult>(), 32);
    assert_eq!(std::mem::offset_of!(RaxProcessResult, turns_started), 16);
    assert_eq!(std::mem::offset_of!(RaxProcessResult, elapsed_us), 24);
}

#[test]
fn arm64_fp_feature_constants_match_the_header() {
    use crate::arm64_fp::*;
    for (name, value) in [
        ("RAX_ARM64_FEATURE_FP16", RAX_ARM64_FEATURE_FP16),
        ("RAX_ARM64_FEATURE_FHM", RAX_ARM64_FEATURE_FHM),
        ("RAX_ARM64_FEATURE_JSCVT", RAX_ARM64_FEATURE_JSCVT),
        ("RAX_ARM64_FEATURE_FCMA", RAX_ARM64_FEATURE_FCMA),
        ("RAX_ARM64_FEATURE_FRINTTS", RAX_ARM64_FEATURE_FRINTTS),
        ("RAX_ARM64_FEATURE_BF16", RAX_ARM64_FEATURE_BF16),
        ("RAX_ARM64_FEATURE_I8MM", RAX_ARM64_FEATURE_I8MM),
        ("RAX_ARM64_FEATURE_DOTPROD", RAX_ARM64_FEATURE_DOTPROD),
        (
            "RAX_ARM64_FP_FEATURES_SUPPORTED",
            RAX_ARM64_FP_FEATURES_SUPPORTED,
        ),
    ] {
        assert_eq!(define(name), u64::from(value), "{name}");
    }
}

#[test]
fn arm32_profile_and_prev6_register_ids_match_the_header() {
    use crate::arm32_profile::*;
    use crate::reg::rax_reg_size;
    let arm = crate::arch::RaxArch::Arm as i32;
    for (name, value) in [
        ("RAX_ARM32_PROFILE_DEFAULT", RAX_ARM32_PROFILE_DEFAULT),
        ("RAX_ARM32_PROFILE_V4", RAX_ARM32_PROFILE_V4),
        ("RAX_ARM32_PROFILE_V4T", RAX_ARM32_PROFILE_V4T),
        ("RAX_ARM32_PROFILE_V5T", RAX_ARM32_PROFILE_V5T),
        ("RAX_ARM32_PROFILE_V5TE", RAX_ARM32_PROFILE_V5TE),
        ("RAX_ARM32_PROFILE_V5TEJ", RAX_ARM32_PROFILE_V5TEJ),
        ("RAX_ARM32_PROFILE_XSCALE", RAX_ARM32_PROFILE_XSCALE),
        ("RAX_ARM32_PROFILE_IWMMXT", RAX_ARM32_PROFILE_IWMMXT),
        ("RAX_ARM32_PROFILE_IWMMXT2", RAX_ARM32_PROFILE_IWMMXT2),
        ("RAX_ARM32_PROFILE_V6", RAX_ARM32_PROFILE_V6),
        ("RAX_ARM32_PROFILE_V6T2", RAX_ARM32_PROFILE_V6T2),
        ("RAX_ARM32_PROFILE_V6K", RAX_ARM32_PROFILE_V6K),
        ("RAX_ARM32_PROFILE_V7A", RAX_ARM32_PROFILE_V7A),
        ("RAX_ARM32_PROFILE_V8A32", RAX_ARM32_PROFILE_V8A32),
        ("RAX_ARM32_FEATURE_VFP9_S", RAX_ARM32_FEATURE_VFP9_S),
        ("RAX_ARM32_FEATURES_SUPPORTED", RAX_ARM32_FEATURES_SUPPORTED),
        ("RAX_ARM32_BOARD_NONE", RAX_ARM32_BOARD_NONE),
        ("RAX_ARM32_BOARD_VERSATILEPB", RAX_ARM32_BOARD_VERSATILEPB),
        ("RAX_ARM32_BOARD_INTEGRATORCP", RAX_ARM32_BOARD_INTEGRATORCP),
    ] {
        assert_eq!(define(name), u64::from(value), "{name}");
    }
    for (name, width) in [
        ("RAX_ARM_REG_JIDR", 4),
        ("RAX_ARM_REG_JOSCR", 4),
        ("RAX_ARM_REG_JMCR", 4),
        ("RAX_ARM_REG_XSCALE_CPAR", 4),
        ("RAX_ARM_REG_XSCALE_ACC0_LO", 4),
        ("RAX_ARM_REG_XSCALE_ACC0_HI", 4),
        ("RAX_ARM_REG_WCID", 4),
        ("RAX_ARM_REG_WCON", 4),
        ("RAX_ARM_REG_WCSSF", 4),
        ("RAX_ARM_REG_WCASF", 4),
    ] {
        assert_eq!(rax_reg_size(arm, define(name) as i32), width, "{name}");
    }
    for i in 0..16 {
        assert_eq!(rax_reg_size(arm, 0x1300 + i), 8);
    }
    for i in 0..4 {
        assert_eq!(rax_reg_size(arm, 0x1404 + i), 4);
    }
    for family in [
        "#define RAX_ARM_WR(i)              (0x1300 + (i))",
        "#define RAX_ARM_WCGR(i)            (0x1404 + (i))",
    ] {
        assert!(HEADER.contains(family), "{family}");
    }
}

#[test]
fn multithreading_abi_1_20_constants_and_layouts_match_the_header() {
    use crate::oracle_batch::RaxBatchItem;
    use crate::vm::*;
    use std::mem::{offset_of, size_of};

    assert_eq!(define("RAX_API_MINOR"), 20);
    for (name, value) in [
        ("RAX_THREADING_AUTO", RAX_THREADING_AUTO),
        ("RAX_THREADING_PARALLEL", RAX_THREADING_PARALLEL),
        ("RAX_THREADING_DETERMINISTIC", RAX_THREADING_DETERMINISTIC),
        ("RAX_VM_MAX_VCPUS", RAX_VM_MAX_VCPUS),
    ] {
        assert_eq!(define(name), u64::from(value), "{name}");
    }

    assert_eq!(size_of::<RaxVmConfig>(), 56);
    assert_eq!(offset_of!(RaxVmConfig, size), 0);
    assert_eq!(offset_of!(RaxVmConfig, arch), 4);
    assert_eq!(offset_of!(RaxVmConfig, mode), 8);
    assert_eq!(offset_of!(RaxVmConfig, vcpu_count), 12);
    assert_eq!(offset_of!(RaxVmConfig, mem_base), 16);
    assert_eq!(offset_of!(RaxVmConfig, mem_size), 24);
    assert_eq!(offset_of!(RaxVmConfig, mem_perms), 32);
    assert_eq!(offset_of!(RaxVmConfig, flags), 36);
    assert_eq!(offset_of!(RaxVmConfig, threading_mode), 40);
    assert_eq!(offset_of!(RaxVmConfig, _reserved), 44);
    assert_eq!(offset_of!(RaxVmConfig, riscv_ext), 48);

    assert_eq!(
        size_of::<RaxBatchItem>(),
        size_of::<*const core::ffi::c_void>() + size_of::<usize>() + 16
    );
}
