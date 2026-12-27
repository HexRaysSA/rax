//! Which addresses fault in ordered, atomic and vector accesses, and as what.
//!
//! The expectations follow `AArch64.CheckAlignment` and
//! `AArch64.CheckPermission` in `docs/architecture/arm/asl/arm_defs.asl`. Native
//! code and the interpreter are compared with them and with each other.

use super::encodings::{Side, difference, run_instruction, run_region};
use super::*;
use rax_model_arm::aarch64::control::sctlr;

pub(super) const WRITE_NOT_READ: u64 = 1 << 6;
const STATUS: u64 = 0x3f;
pub(super) const ALIGNMENT: u64 = 0x21;
pub(super) const TRANSLATION_LEVEL_3: u64 = 0x07;
pub(super) const PERMISSION_LEVEL_3: u64 = 0x0f;

type Tier = (&'static str, fn(&mut AArch64Cpu) -> u64);
pub(super) const TIERS: [Tier; 2] = [("region", run_region), ("instruction", run_instruction)];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Load,
    Store,
    /// Reads and writes in one operation.
    Atomic,
}

/// (word, bytes, kind, name). The base register is X1.
const ACCESSES: [(u32, u64, Kind, &str); 22] = [
    (0xc8df_fc22, 8, Kind::Load, "ldar x2, [x1]"),
    (0x88df_fc22, 4, Kind::Load, "ldar w2, [x1]"),
    (0x48df_fc22, 2, Kind::Load, "ldarh w2, [x1]"),
    (0x08df_fc22, 1, Kind::Load, "ldarb w2, [x1]"),
    (0xc8df_7c22, 8, Kind::Load, "ldlar x2, [x1]"),
    (0xc89f_fc22, 8, Kind::Store, "stlr x2, [x1]"),
    (0x889f_fc22, 4, Kind::Store, "stlr w2, [x1]"),
    (0x489f_7c22, 2, Kind::Store, "stllrh w2, [x1]"),
    (0xf8bf_c022, 8, Kind::Load, "ldapr x2, [x1]"),
    (0x78bf_c022, 2, Kind::Load, "ldaprh w2, [x1]"),
    (0xd940_0022, 8, Kind::Load, "ldapur x2, [x1]"),
    (0x9980_0022, 4, Kind::Load, "ldapursw x2, [x1]"),
    (0x59c0_0022, 2, Kind::Load, "ldapursh w2, [x1]"),
    (0xd900_0022, 8, Kind::Store, "stlur x2, [x1]"),
    (0x5900_0022, 2, Kind::Store, "stlurh w2, [x1]"),
    (0xc8e4_fc22, 8, Kind::Atomic, "casal x4, x2, [x1]"),
    (0x48a4_7c22, 2, Kind::Atomic, "cash w4, w2, [x1]"),
    (0x0824_7c22, 8, Kind::Atomic, "casp w4, w5, w2, w3, [x1]"),
    (0x4864_7c22, 16, Kind::Atomic, "caspa x4, x5, x2, x3, [x1]"),
    (0xf8e4_0022, 8, Kind::Atomic, "ldaddal x4, x2, [x1]"),
    (0xb824_303f, 4, Kind::Atomic, "ldset w4, wzr, [x1]"),
    (0x7824_8022, 2, Kind::Atomic, "swph w4, w2, [x1]"),
];

/// Runs `word` with `address` in X1 on both sides and compares them. Returns
/// the CPU that interprets.
#[track_caller]
pub(super) fn run_both<'a>(
    sides: &'a mut [Side; 2],
    run_native: fn(&mut AArch64Cpu) -> u64,
    word: u32,
    el: u8,
    address: u64,
    context: &str,
) -> &'a AArch64Cpu {
    for side in &mut *sides {
        side.prepare(word, el, address);
        side.cpu.set_x(1, address);
        // A comparison with the bytes in memory succeeds in some cases.
        let bytes = side.bytes_at(address);
        side.cpu.set_x(4, bytes as u64);
        side.cpu.set_x(5, (bytes >> 64) as u64);
    }
    let [native, direct] = &mut *sides;
    for _ in 0..run_native(&mut native.cpu) {
        direct.cpu.step_system().unwrap();
    }
    assert_eq!(difference(native, direct), None, "{context}");
    // Neither tier has to run the instruction.
    if direct.cpu.get_pc() == CODE {
        for side in &mut *sides {
            side.cpu.step_system().unwrap();
        }
    }
    &sides[1].cpu
}

/// ESR_EL1.{WnR, DFSC}
pub(super) fn syndrome(cpu: &AArch64Cpu) -> u64 {
    cpu.sysregs.el1.esr & (WRITE_NOT_READ | STATUS)
}

#[test]
fn misaligned_ordered_and_atomic_accesses_fault_as_the_architecture_says() {
    const BLOCK: u64 = 16;
    let mut permitted = 0;
    for large_atomics in [false, true] {
        for controls in [0, sctlr::A, sctlr::NAA, sctlr::A | sctlr::NAA] {
            let mut setup = Setup {
                features: AArch64Config::v9_0().features,
                sctlr: SCTLR_M | controls,
                ..Setup::at(1)
            };
            setup.features.set(ArmFeatures::LSE2, large_atomics);
            let mut sides = [true, false].map(|jit| Side::new(setup, jit));
            for (tier, run_native) in TIERS {
                for (word, bytes, kind, name) in ACCESSES {
                    for offset in 0..BLOCK {
                        let el = offset as u8 & 1;
                        let address = USER_DATA + 0x40 + offset;
                        let context = format!(
                            "{tier}, {name} at {address:#x}, EL{el}, LSE2 {large_atomics}, \
                             SCTLR {controls:#x}"
                        );
                        let cpu = run_both(&mut sides, run_native, word, el, address, &context);
                        let within_block = offset + bytes <= BLOCK;
                        let is_atomic = kind == Kind::Atomic;
                        let unchecked = controls & sctlr::A == 0
                            && large_atomics
                            && (within_block || !is_atomic && controls & sctlr::NAA != 0);
                        let faults = offset % bytes != 0 && !unchecked;
                        assert_eq!(took_exception(cpu), faults, "{context}");
                        if faults {
                            // An atomic access reads first.
                            let write = if kind == Kind::Store {
                                WRITE_NOT_READ
                            } else {
                                0
                            };
                            assert_eq!(syndrome(cpu), ALIGNMENT | write, "{context}: ESR");
                            assert_eq!(cpu.sysregs.el1.far, address, "{context}: FAR");
                        }
                        permitted += u64::from(offset % bytes != 0 && !faults);
                    }
                }
            }
        }
    }
    assert!(permitted > 500, "only {permitted} misaligned accesses");
}

#[test]
fn an_ordered_access_that_crosses_pages_uses_both_mappings() {
    let setup = Setup {
        features: AArch64Config::v9_0().features,
        sctlr: SCTLR_M | sctlr::NAA,
        ..Setup::at(1)
    };
    let mut sides = [true, false].map(|jit| {
        let mut side = Side::new(setup, jit);
        // KERNEL_DATA follows USER_DATA, but its frame is another one here.
        let descriptor = (PHYSICAL + OTHER_DATA) | PAGE | READ_WRITE;
        map_page(side.cpu.memory.as_mut(), KERNEL_DATA, descriptor);
        side
    });
    for (tier, run_native) in TIERS {
        for (word, bytes, kind, name) in ACCESSES {
            if kind == Kind::Atomic || bytes == 1 {
                continue;
            }
            let context = format!("{tier}, {name}");
            let address = KERNEL_DATA - bytes / 2;
            let cpu = run_both(&mut sides, run_native, word, 0, address, &context);
            assert!(!took_exception(cpu), "{context}");
            let mut memory = [[0; 4]; 2];
            let frames = [USER_DATA + 0x1000 - bytes / 2, OTHER_DATA];
            for (part, frame) in memory.iter_mut().zip(frames) {
                let part = &mut part[..bytes as usize / 2];
                cpu.memory.read(PHYSICAL + frame, part).unwrap();
            }
            let half = 4 * bytes;
            let value = u32::from_le_bytes(memory[0]) as u64
                | (u32::from_le_bytes(memory[1]) as u64) << half;
            let unused = 64 - 2 * half;
            assert_eq!(cpu.get_x(2) << unused >> unused, value, "{context}");
        }
    }
}

#[test]
fn a_fault_of_an_atomic_access_is_a_write_only_if_it_may_read() {
    let setup = Setup {
        features: AArch64Config::v9_0().features,
        ..Setup::at(1)
    };
    let setup = Setup {
        sctlr: SCTLR_M,
        ..setup
    };
    let mut sides = [true, false].map(|jit| Side::new(setup, jit));
    for (tier, run_native) in TIERS {
        for (word, _, kind, name) in ACCESSES {
            for (el, page, fault) in [
                (0, UNMAPPED, TRANSLATION_LEVEL_3),
                (1, UNMAPPED, TRANSLATION_LEVEL_3),
                (0, KERNEL_DATA, PERMISSION_LEVEL_3),
                (0, USER_READ_ONLY, PERMISSION_LEVEL_3 | WRITE_NOT_READ),
                (1, USER_READ_ONLY, PERMISSION_LEVEL_3 | WRITE_NOT_READ),
            ] {
                let context = format!("{tier}, {name} at {page:#x}, EL{el}");
                let cpu = run_both(&mut sides, run_native, word, el, page + 0x40, &context);
                if kind == Kind::Load && page == USER_READ_ONLY {
                    assert!(!took_exception(cpu), "{context}");
                    continue;
                }
                let write = if kind == Kind::Store {
                    WRITE_NOT_READ
                } else {
                    0
                };
                assert!(took_exception(cpu), "{context}");
                assert_eq!(syndrome(cpu), fault | write, "{context}: ESR");
            }
        }
    }
}

/// (word, bytes of the access whose alignment counts, writes, name). The base
/// register is X1.
const VECTOR_ACCESSES: [(u32, u64, bool, &str); 22] = [
    (0x3d40_0022, 1, false, "ldr b2, [x1]"),
    (0x7d40_0022, 2, false, "ldr h2, [x1]"),
    (0xbd40_0022, 4, false, "ldr s2, [x1]"),
    (0xfd40_0022, 8, false, "ldr d2, [x1]"),
    (0x3dc0_0022, 16, false, "ldr q2, [x1]"),
    (0x3cc0_0022, 16, false, "ldur q2, [x1]"),
    (0x7c00_0422, 2, true, "str h2, [x1], #0"),
    (0xbc00_0c22, 4, true, "str s2, [x1, #0]!"),
    (0xfd00_0022, 8, true, "str d2, [x1]"),
    (0x3d80_0022, 16, true, "str q2, [x1]"),
    (0x2d40_0c22, 4, false, "ldp s2, s3, [x1]"),
    (0x6d40_0c22, 8, false, "ldp d2, d3, [x1]"),
    (0xad40_0c22, 16, false, "ldp q2, q3, [x1]"),
    (0xad00_0c22, 16, true, "stp q2, q3, [x1]"),
    (0x2c80_0c22, 4, true, "stp s2, s3, [x1], #0"),
    (0x4c40_7822, 4, false, "ld1 {v2.4s}, [x1]"),
    (0x4c40_2022, 1, false, "ld1 {v2.16b-v5.16b}, [x1]"),
    (0x4c00_8c22, 8, true, "st2 {v2.2d, v3.2d}, [x1]"),
    (0x0d40_4022, 2, false, "ld1 {v2.h}[0], [x1]"),
    (0x4d00_8422, 8, true, "st1 {v2.d}[1], [x1]"),
    (0x4d40_c822, 4, false, "ld1r {v2.4s}, [x1]"),
    (0x4d60_c422, 2, false, "ld2r {v2.8h, v3.8h}, [x1]"),
];

#[test]
fn misaligned_vector_accesses_fault_if_alignment_is_checked_or_memory_is_a_device() {
    // MAIR_EL1.Attr1 is zero, which is Device-nGnRnE.
    const DEVICE: u64 = 1 << 2;
    for controls in [0, sctlr::A] {
        let setup = Setup {
            sctlr: SCTLR_M | controls,
            ..Setup::at(1)
        };
        let mut sides = [true, false].map(|jit| {
            let mut side = Side::new(setup, jit);
            let descriptor = (PHYSICAL + OTHER_DATA) | PAGE | READ_WRITE | DEVICE;
            map_page(side.cpu.memory.as_mut(), OTHER_DATA, descriptor);
            side.permit_vectors();
            side
        });
        for (tier, run_native) in TIERS {
            for (word, bytes, writes, name) in VECTOR_ACCESSES {
                for (page, is_checked) in [
                    (USER_DATA, controls != 0),
                    (OTHER_DATA, true),
                    (UNMAPPED, controls != 0),
                ] {
                    for offset in 0..16 {
                        let el = offset as u8 & 1;
                        let address = page + 0x40 + offset;
                        let context =
                            format!("{tier}, {name} at {address:#x}, EL{el}, SCTLR {controls:#x}");
                        let cpu = run_both(&mut sides, run_native, word, el, address, &context);
                        let write = if writes { WRITE_NOT_READ } else { 0 };
                        if is_checked && offset % bytes != 0 {
                            assert!(took_exception(cpu), "{context}");
                            assert_eq!(syndrome(cpu), ALIGNMENT | write, "{context}: ESR");
                            assert_eq!(cpu.sysregs.el1.far, address, "{context}: FAR");
                        } else if page == UNMAPPED {
                            assert!(took_exception(cpu), "{context}");
                            let fault = TRANSLATION_LEVEL_3 | write;
                            assert_eq!(syndrome(cpu), fault, "{context}: ESR");
                        } else {
                            assert!(!took_exception(cpu), "{context}");
                        }
                    }
                }
            }
        }
    }
}
