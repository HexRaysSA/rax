//! Pre-ARMv6 (`ARMv4`, `ARMv4T`, `ARMv5T`, `ARMv5TE`, `ARMv5TEJ`/ARM926EJ-S,
//! Intel `XScale`, and Wireless MMX `iwMMXt`/`iwMMXt2`) Linux user-mode ABI
//! personality helpers:
//!
//! - `.ARM.attributes` (`SHT_ARM_ATTRIBUTES = 0x7000_0003`, `IHI0045` §2.2–2.3)
//!   auto-detection for pre-v6 ELF32 executables;
//! - architecture-accurate `AT_HWCAP`, `AT_PLATFORM` (`"v4l"` / `"v5l"`), and
//!   `uname.machine` (`"armv4l"` / `"armv4tl"` / `"armv5tl"` / `"armv5tel"` /
//!   `"armv5tejl"`);
//! - pre-v6 `[vectors]` (`0xffff_0000..0xffff_1000`) kuser helpers (`v5`):
//!   - `0xffff_0f60` (`__kuser_cmpxchg64`): host-atomic 64-bit CAS
//!   - `0xffff_0fa0` (`__kuser_memory_barrier`): `SeqCst` memory fence
//!   - `0xffff_0fc0` (`__kuser_cmpxchg`): host-atomic 32-bit CAS
//!   - `0xffff_0fe0` (`__kuser_get_tls`): `ldr r0, [pc, #8]` reading the
//!     active thread's 32-bit software TLS word at `0xffff_0ff0`, followed by
//!     `bx lr` (`ARMv4T+`) or `mov pc, lr` (`ARMv4`)
//!   - `0xffff_0ffc` (`__kuser_helper_version`): `5`.

use std::sync::atomic::{Ordering, fence};

use super::{ArchCaps, CpuEvent, LinuxAddressSpace, fault_signal};
use crate::config::Aarch32Isa;
use crate::isa::arm::aarch32::profile::Aarch32CoreProfile;
use crate::user::cpu::arm::A32UserCpu;
use crate::user::linux::signal::frame::FaultUpdate;

/// ELF32 `EM_ARM` machine value.
const EM_ARM: u16 = 40;
/// `SHT_ARM_ATTRIBUTES` section header type (`IHI0044`).
const SHT_ARM_ATTRIBUTES: u32 = 0x7000_0003;

/// Address in `[vectors]` holding the current thread's 32-bit software TLS
/// pointer (`arch/arm/kernel/kuser-helpers.S`: `[0xffff0ff0]`).
pub const KUSER_TLS_WORD_ADDR: u64 = 0xffff_0ff0;
/// Entry address of `__kuser_cmpxchg64`.
pub const KUSER_CMPXCHG64_ADDR: u64 = 0xffff_0f60;
/// Entry address of `__kuser_memory_barrier`.
pub const KUSER_DMB_ADDR: u64 = 0xffff_0fa0;
/// Entry address of `__kuser_cmpxchg`.
pub const KUSER_CMPXCHG_ADDR: u64 = 0xffff_0fc0;

/// 24-bit `SVC` immediate inside `__kuser_cmpxchg64` (`0xffff_0f60`).
pub const KUSER_SVC_CMPXCHG64: u32 = 0x0f_0f60;
/// 24-bit `SVC` immediate inside `__kuser_memory_barrier` (`0xffff_0fa0`).
pub const KUSER_SVC_DMB: u32 = 0x0f_0fa0;
/// 24-bit `SVC` immediate inside `__kuser_cmpxchg` (`0xffff_0fc0`).
pub const KUSER_SVC_CMPXCHG: u32 = 0x0f_0fc0;

/// 32-bit ARM Linux `HWCAP_*` bits (`arch/arm/include/uapi/asm/hwcap.h`).
pub mod hwcap32 {
    pub const SWP: u64 = 1 << 0;
    pub const HALF: u64 = 1 << 1;
    pub const THUMB: u64 = 1 << 2;
    pub const FAST_MULT: u64 = 1 << 4;
    pub const VFP: u64 = 1 << 6;
    pub const EDSP: u64 = 1 << 7;
    pub const JAVA: u64 = 1 << 8;
    pub const IWMMXT: u64 = 1 << 9;
    pub const CRUNCH: u64 = 1 << 10;
    pub const THUMBEE: u64 = 1 << 11;
    pub const NEON: u64 = 1 << 12;
    pub const VFPV3: u64 = 1 << 13;
    pub const TLS: u64 = 1 << 15;
    pub const VFPV4: u64 = 1 << 16;
    pub const IDIVA: u64 = 1 << 17;
    pub const IDIVT: u64 = 1 << 18;
    pub const LPAE: u64 = 1 << 20;
}

/// Native 32-bit `utsname.machine` reported by `uname(2)` when a specific
/// pre-ARMv8 32-bit ARM core profile is active.
pub fn uts_machine_for_isa(isa: Aarch32Isa) -> &'static str {
    match isa {
        Aarch32Isa::V4 => "armv4l",
        Aarch32Isa::V4T => "armv4tl",
        Aarch32Isa::V5T => "armv5tl",
        Aarch32Isa::V5TE | Aarch32Isa::Xscale | Aarch32Isa::Iwmmxt | Aarch32Isa::Iwmmxt2 => {
            "armv5tel"
        }
        Aarch32Isa::V5TEJ => "armv5tejl",
        Aarch32Isa::V6 | Aarch32Isa::V6K | Aarch32Isa::V6T2 => "armv6l",
        Aarch32Isa::V7A | Aarch32Isa::V7AVirt | Aarch32Isa::V7ALpae => "armv7l",
        Aarch32Isa::V8A32 => "armv8l",
    }
}

/// Auxiliary-vector `AT_HWCAP` and `AT_PLATFORM` capabilities for `isa`.
pub fn caps_for_isa(isa: Aarch32Isa) -> ArchCaps {
    let profile = if isa == Aarch32Isa::V5TEJ {
        Aarch32CoreProfile::arm926ejs(true)
    } else {
        Aarch32CoreProfile::for_isa(isa)
    };
    caps_for_profile(profile)
}

/// Auxiliary-vector `AT_HWCAP` and `AT_PLATFORM` capabilities for `profile`.
pub fn caps_for_profile(profile: Aarch32CoreProfile) -> ArchCaps {
    let isa = profile.isa;
    if isa == Aarch32Isa::V8A32 {
        return super::arm::caps();
    }
    use hwcap32::*;
    let mut hwcap = SWP | HALF | FAST_MULT;
    if profile.has_thumb1() {
        hwcap |= THUMB;
    }
    if profile.has_vfp() {
        hwcap |= VFP;
    }
    if profile.has_edsp() {
        hwcap |= EDSP;
    }
    if profile.has_jazelle_dbx() {
        hwcap |= JAVA;
    }
    if profile.has_iwmmxt() {
        hwcap |= IWMMXT;
    }
    if !isa.is_pre_v6() {
        if matches!(
            isa,
            Aarch32Isa::V6K
                | Aarch32Isa::V6T2
                | Aarch32Isa::V7A
                | Aarch32Isa::V7AVirt
                | Aarch32Isa::V7ALpae
        ) {
            hwcap |= TLS;
        }
        if matches!(
            isa,
            Aarch32Isa::V7A | Aarch32Isa::V7AVirt | Aarch32Isa::V7ALpae
        ) {
            hwcap |= VFPV3 | NEON;
        }
        if matches!(isa, Aarch32Isa::V7AVirt | Aarch32Isa::V7ALpae) {
            hwcap |= IDIVA | IDIVT | LPAE;
        }
    }
    let platform = match isa {
        Aarch32Isa::V4 | Aarch32Isa::V4T => "v4l",
        Aarch32Isa::V5T
        | Aarch32Isa::V5TE
        | Aarch32Isa::V5TEJ
        | Aarch32Isa::Xscale
        | Aarch32Isa::Iwmmxt
        | Aarch32Isa::Iwmmxt2 => "v5l",
        Aarch32Isa::V6 | Aarch32Isa::V6K | Aarch32Isa::V6T2 => "v6l",
        Aarch32Isa::V7A | Aarch32Isa::V7AVirt | Aarch32Isa::V7ALpae => "v7l",
        Aarch32Isa::V8A32 => "v8l",
    };
    ArchCaps {
        hwcap,
        hwcap2: if isa.is_pre_v6() { None } else { Some(0) },
        hwcap3: None,
        platform: Some(platform),
        minsigstksz: None,
    }
}

/// Builds the 40-word (`160 B`, `0xffff_0f60..0xffff_1000`) pre-v6 `[vectors]`
/// kuser helper block.
///
/// Uses `bx lr` (`0xe12f_ff1e`) on `ARMv4T+` so Thumb callers interwork
/// cleanly, and `mov pc, lr` (`0xe1a0_f00e`) on `ARMv4` (`SA-1100`), which has
/// neither Thumb nor `BX`.
pub fn prev6_kuser_helpers(isa: Aarch32Isa) -> [u32; 40] {
    let usr_ret = if isa.has_bx() {
        0xe12f_ff1e // bx lr
    } else {
        0xe1a0_f00e // mov pc, lr
    };
    let mut words = [0u32; 40];
    // 0xffff_0f60: __kuser_cmpxchg64
    words[0] = 0xef00_0000 | KUSER_SVC_CMPXCHG64;
    words[1] = usr_ret;
    // 0xffff_0fa0: __kuser_memory_barrier
    words[16] = 0xef00_0000 | KUSER_SVC_DMB;
    words[17] = usr_ret;
    // 0xffff_0fc0: __kuser_cmpxchg
    words[24] = 0xef00_0000 | KUSER_SVC_CMPXCHG;
    words[25] = usr_ret;
    // 0xffff_0fe0: __kuser_get_tls (`ldr r0, [pc, #8]` -> loads `[0xffff_0ff0]`)
    words[32] = 0xe59f_0008;
    words[33] = usr_ret;
    // 0xffff_0ff0: software TLS word (words[36] = 0 initially)
    // 0xffff_0ffc: __kuser_helper_version = 5
    words[39] = 5;
    words
}

/// Applies the `rsbs r0, status, #0` return convention of `__kuser_cmpxchg`
/// and `__kuser_cmpxchg64`:
/// - `swapped == true` (`status = 0`): `r0 = 0`, `N = 0, Z = 1, C = 1, V = 0`
/// - `swapped == false` (`status = 1`): `r0 = 0xffff_ffff`, `N = 1, Z = 0, C = 0, V = 0`.
fn set_kuser_cas_result<M: LinuxAddressSpace>(cpu: &mut A32UserCpu<M>, swapped: bool) {
    let core = cpu.core_mut();
    if swapped {
        core.regs[0] = 0;
        core.cpsr.n = false;
        core.cpsr.z = true;
        core.cpsr.c = true;
        core.cpsr.v = false;
    } else {
        core.regs[0] = 0xffff_ffff;
        core.cpsr.n = true;
        core.cpsr.z = false;
        core.cpsr.c = false;
        core.cpsr.v = false;
    }
}

/// Intercepts `SVC` traps originating inside the pre-v6 `[vectors]` kuser
/// helper slots (`0xffff_0f60`, `0xffff_0fa0`, `0xffff_0fc0`) so they execute
/// atomically without leaking synthetic syscalls to `strace` or `seccomp`.
///
/// Returns `None` if `(imm, svc_pc)` is not a pre-v6 `[vectors]` kuser trap.
pub fn try_handle_kuser_svc<M: LinuxAddressSpace>(
    cpu: &mut A32UserCpu<M>,
    imm: u32,
    svc_pc: u64,
) -> Option<Result<(), CpuEvent>> {
    if cpu.thumb() || !cpu.configured_isa().is_some_and(|isa| isa.is_pre_v6()) {
        return None;
    }
    match (svc_pc, imm) {
        (KUSER_DMB_ADDR, KUSER_SVC_DMB) => {
            fence(Ordering::SeqCst);
            Some(Ok(()))
        }
        (KUSER_CMPXCHG_ADDR, KUSER_SVC_CMPXCHG) => {
            let oldval = cpu.core().regs[0];
            let newval = cpu.core().regs[1];
            let ptr = u64::from(cpu.core().regs[2]);
            match cpu.space().atomic_cmpxchg_u32(ptr, oldval, newval, svc_pc) {
                Ok(swapped) => {
                    set_kuser_cas_result(cpu, swapped);
                    Some(Ok(()))
                }
                Err(fault) => {
                    cpu.set_pc(svc_pc);
                    Some(Err(CpuEvent::Signal(
                        fault_signal(&fault),
                        FaultUpdate::Arm64 {
                            address: fault.addr,
                            esr: super::arm::abort_esr(&fault),
                        },
                    )))
                }
            }
        }
        (KUSER_CMPXCHG64_ADDR, KUSER_SVC_CMPXCHG64) => {
            let old_ptr = u64::from(cpu.core().regs[0]);
            let new_ptr = u64::from(cpu.core().regs[1]);
            let target_ptr = u64::from(cpu.core().regs[2]);
            match cpu
                .space()
                .atomic_cmpxchg_u64(old_ptr, new_ptr, target_ptr, svc_pc)
            {
                Ok(swapped) => {
                    set_kuser_cas_result(cpu, swapped);
                    Some(Ok(()))
                }
                Err(fault) => {
                    cpu.set_pc(svc_pc);
                    Some(Err(CpuEvent::Signal(
                        fault_signal(&fault),
                        FaultUpdate::Arm64 {
                            address: fault.addr,
                            esr: super::arm::abort_esr(&fault),
                        },
                    )))
                }
            }
        }
        _ => None,
    }
}

/// Reads an unsigned LEB128 integer from `buf` at `*pos`.
fn read_uleb128(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        let byte = *buf.get(*pos)?;
        *pos += 1;
        if shift >= 64 {
            return None;
        }
        result |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some(result);
        }
        shift += 7;
    }
}

/// Reads a NUL-terminated byte slice from `buf` at `*pos`.
fn read_ntbs<'a>(buf: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    let start = *pos;
    let rel_end = buf.get(start..)?.iter().position(|&b| b == 0)?;
    *pos = start + rel_end + 1;
    Some(&buf[start..start + rel_end])
}

/// Inspects an ELF32 little-endian `EM_ARM` image's `.ARM.attributes` section
/// (`SHT_ARM_ATTRIBUTES = 0x7000_0003`, `IHI0045` §2.2–2.3) and returns the
/// matching pre-ARMv6 [`Aarch32Isa`] when `Tag_CPU_arch` is in `1..=5`
/// (`ARMv4`..=`ARMv5TEJ`).
///
/// Returns `None` for `ARMv6+` (`Tag_CPU_arch >= 6`) or images without an
/// `.ARM.attributes` section so the default `arm64` `CONFIG_COMPAT` ABI stays
/// unchanged unless `--arm-cpu` explicitly selects a core.
pub fn detect_elf_arm_isa(bytes: &[u8]) -> Option<Aarch32Isa> {
    if bytes.len() < 52 || &bytes[0..4] != b"\x7fELF" || bytes[4] != 1 || bytes[5] != 1 {
        return None;
    }
    let e_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    if e_machine != EM_ARM {
        return None;
    }
    let e_shoff = u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]) as usize;
    let e_shentsize = u16::from_le_bytes([bytes[46], bytes[47]]) as usize;
    let e_shnum = u16::from_le_bytes([bytes[48], bytes[49]]) as usize;
    if e_shoff == 0 || e_shentsize < 40 || e_shnum == 0 {
        return None;
    }
    let sh_table_end = e_shoff.checked_add(e_shentsize.checked_mul(e_shnum)?)?;
    if sh_table_end > bytes.len() {
        return None;
    }

    for i in 0..e_shnum {
        let sh = &bytes[e_shoff + i * e_shentsize..e_shoff + (i + 1) * e_shentsize];
        let sh_type = u32::from_le_bytes([sh[4], sh[5], sh[6], sh[7]]);
        if sh_type != SHT_ARM_ATTRIBUTES {
            continue;
        }
        let sh_offset = u32::from_le_bytes([sh[16], sh[17], sh[18], sh[19]]) as usize;
        let sh_size = u32::from_le_bytes([sh[20], sh[21], sh[22], sh[23]]) as usize;
        let sec = bytes.get(sh_offset..sh_offset.checked_add(sh_size)?)?;
        if let Some(isa) = parse_arm_attributes_section(sec) {
            return Some(isa);
        }
    }
    None
}

fn parse_arm_attributes_section(sec: &[u8]) -> Option<Aarch32Isa> {
    if sec.first() != Some(&b'A') {
        return None;
    }
    let mut cpu_arch: Option<u64> = None;
    let mut wmmx_arch: u64 = 0;
    let mut cpu_name: Option<String> = None;

    let mut pos = 1usize;
    while pos + 4 <= sec.len() {
        let sub_len =
            u32::from_le_bytes([sec[pos], sec[pos + 1], sec[pos + 2], sec[pos + 3]]) as usize;
        let sub_end = pos.checked_add(sub_len)?;
        if sub_len < 5 || sub_end > sec.len() {
            break;
        }
        let mut cur = pos + 4;
        let vendor = read_ntbs(&sec[..sub_end], &mut cur)?;
        if vendor == b"aeabi" {
            while cur < sub_end {
                let subsub_start = cur;
                let scope_tag = read_uleb128(&sec[..sub_end], &mut cur)?;
                if cur + 4 > sub_end {
                    break;
                }
                let subsub_len =
                    u32::from_le_bytes([sec[cur], sec[cur + 1], sec[cur + 2], sec[cur + 3]])
                        as usize;
                cur += 4;
                let subsub_end = subsub_start.checked_add(subsub_len)?;
                if subsub_end > sub_end || subsub_end < cur {
                    break;
                }
                if scope_tag == 1 {
                    // Tag_File (1)
                    while cur < subsub_end {
                        let tag = read_uleb128(&sec[..subsub_end], &mut cur)?;
                        match tag {
                            // Tag_CPU_raw_name (4), Tag_CPU_name (5)
                            4 | 5 => {
                                let s = read_ntbs(&sec[..subsub_end], &mut cur)?;
                                if tag == 5 || cpu_name.is_none() {
                                    cpu_name =
                                        Some(String::from_utf8_lossy(s).to_ascii_lowercase());
                                }
                            }
                            // Tag_CPU_arch (6)
                            6 => {
                                cpu_arch = Some(read_uleb128(&sec[..subsub_end], &mut cur)?);
                            }
                            // Tag_WMMX_arch (11): 1 = WMMXv1, 2 = WMMXv2
                            11 => {
                                wmmx_arch = read_uleb128(&sec[..subsub_end], &mut cur)?;
                            }
                            // Tag_compatibility (32): ULEB128 + NTBS
                            32 => {
                                let _ = read_uleb128(&sec[..subsub_end], &mut cur)?;
                                let _ = read_ntbs(&sec[..subsub_end], &mut cur)?;
                            }
                            // IHI0045 §2.2.4: for tags > 32, even = ULEB128, odd = NTBS
                            t if t > 32 && t % 2 == 1 => {
                                let _ = read_ntbs(&sec[..subsub_end], &mut cur)?;
                            }
                            _ => {
                                let _ = read_uleb128(&sec[..subsub_end], &mut cur)?;
                            }
                        }
                    }
                }
                cur = subsub_end;
            }
        }
        pos = sub_end;
    }

    let arch = cpu_arch?;
    let name = cpu_name.as_deref().unwrap_or("");
    match arch {
        // 1 = ARM v4 (e.g. StrongARM SA-110/SA-1100, FA526)
        1 => Some(Aarch32Isa::V4),
        // 2 = ARM v4T (e.g. ARM7TDMI, ARM920T, TI925T)
        2 => Some(Aarch32Isa::V4T),
        // 3 = ARM v5T (e.g. ARM922T, ARM1020T)
        3 => Some(Aarch32Isa::V5T),
        // 4 = ARM v5TE / XScale / iwMMXt / iwMMXt2
        4 => {
            if wmmx_arch == 2 || name.contains("iwmmxt2") {
                Some(Aarch32Isa::Iwmmxt2)
            } else if wmmx_arch == 1 || name.contains("iwmmxt") || name.contains("pxa27") {
                Some(Aarch32Isa::Iwmmxt)
            } else if name.contains("xscale") || name.contains("pxa25") || name.contains("ixp4") {
                Some(Aarch32Isa::Xscale)
            } else {
                Some(Aarch32Isa::V5TE)
            }
        }
        // 5 = ARM v5TEJ (e.g. ARM926EJ-S)
        5 => Some(Aarch32Isa::V5TEJ),
        _ => None,
    }
}
