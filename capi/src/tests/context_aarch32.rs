//! System AArch32 contexts retain backend state through the exported C ABI.
use super::*;
use crate::arch::{RAX_MODE_ARM, RAX_MODE_THUMB, RAX_MODE_USER};
use crate::arm32_profile::*;
use crate::context::{rax_context_restore, rax_context_save};

const PC: i32 = 0x0011;
const PSTATE: i32 = 0x0012;
const S0: i32 = 0x0200;
const CODE: u64 = 0x100;

fn open() -> *mut Engine {
    open_mode(RAX_MODE_ARM)
}

fn open_mode(mode: u32) -> *mut Engine {
    let config = RaxEngineConfig {
        size: std::mem::size_of::<RaxEngineConfig>() as u32,
        arch: RaxArch::Arm as i32,
        mode,
        backend: crate::arch::RAX_BACKEND_DEFAULT,
        mem_base: 0,
        mem_size: 0x1000,
        mem_perms: RAX_PROT_ALL,
        flags: 0,
        riscv_ext: 0,
    };
    let mut engine = ptr::null_mut();
    assert_eq!(rax_engine_open_config(&config, &mut engine), RaxStatus::Ok);
    engine
}
fn save(engine: *mut Engine) -> Vec<u8> {
    let mut length = 0;
    assert_eq!(
        rax_context_save(engine, ptr::null_mut(), 0, &mut length),
        RaxStatus::Ok
    );
    let mut bytes = vec![0; length];
    assert_eq!(
        rax_context_save(engine, bytes.as_mut_ptr(), length, &mut length),
        RaxStatus::Ok
    );
    bytes
}
fn word(bytes: &[u8], offset: usize) -> usize {
    usize::try_from(u64::from_le_bytes(
        bytes[offset..offset + 8].try_into().unwrap(),
    ))
    .unwrap()
}
fn backend_offset(bytes: &[u8]) -> usize {
    let emulator = 28 + word(bytes, 20);
    emulator + 8 + word(bytes, emulator)
}

#[test]
fn aarch32_c_context_keeps_guest_cpacr_and_fpexc_denials_and_retirement() {
    for control in [0xee01_0f50u32, 0xeee8_0a10] {
        for remap in [false, true] {
            let source = open();
            let restored = open();
            unsafe {
                let code: Vec<_> = [control, 0xee31_0a02]
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                write(source, CODE, &code);
                for (reg, value) in [
                    (S0, 0x1234_5678),
                    (S0 + 2, 0x3f80_0000),
                    (S0 + 4, 0x3f80_0000),
                ] {
                    assert_eq!(rax_reg_write_u64(source, reg, value), RaxStatus::Ok);
                }
                assert_eq!(
                    rax_emu_start(source, CODE, RAX_NO_ADDR, 0, 1),
                    RaxStatus::Ok
                );
                if remap {
                    assert_eq!(
                        rax_mem_map(source, 0x8000, 0x1000, RAX_PROT_ALL),
                        RaxStatus::Ok
                    );
                    assert_eq!(rax_emu_icount(source), 1);
                }
                let context = save(source);
                assert_eq!(u32::from_le_bytes(context[4..8].try_into().unwrap()), 5);
                assert_eq!(
                    rax_context_restore(restored, context.as_ptr(), context.len()),
                    RaxStatus::Ok
                );
                assert_eq!(rax_emu_icount(source), 1);
                assert_eq!(rax_emu_icount(restored), 0);
                for engine in [source, restored] {
                    // Stop at the entered exception vector before its first handler
                    // instruction can obscure the nonretiring FP access fault.
                    assert_eq!(rax_emu_start(engine, CODE + 4, 4, 0, 1), RaxStatus::Ok);
                    assert_eq!(rd_u64(engine, PC), 4, "control {control:#x}");
                    assert_eq!(rd_u64(engine, S0), 0x1234_5678);
                    assert_eq!(rax_emu_icount(engine), if engine == source { 1 } else { 0 });
                }
                assert_eq!(rd_u64(restored, PSTATE), rd_u64(source, PSTATE));
            }
            rax_engine_close(source);
            rax_engine_close(restored);
        }
    }
}

#[test]
fn aarch32_c_context_and_mapping_rebuild_preserve_exclusive_state() {
    let source = open();
    let restored = open();
    unsafe {
        // LDREX r1,[r2]; STREX r3,r1,[r2].
        write(
            source,
            CODE,
            &[0x9f, 0x1f, 0x92, 0xe1, 0x91, 0x3f, 0x82, 0xe1],
        );
        write(source, 0x800, &0x1122_3344u32.to_le_bytes());
        assert_eq!(rax_reg_write_u64(source, 0x0102, 0x800), RaxStatus::Ok);
        assert_eq!(
            rax_emu_start(source, CODE, RAX_NO_ADDR, 0, 1),
            RaxStatus::Ok
        );
        assert_eq!(
            rax_reg_write_u64(source, 0x0101, 0x5566_7788),
            RaxStatus::Ok
        );
        assert_eq!(
            rax_mem_map(source, 0x8000, 0x1000, RAX_PROT_ALL),
            RaxStatus::Ok
        );
        assert_eq!(rax_emu_icount(source), 1);
        let context = save(source);
        assert_eq!(
            rax_context_restore(restored, context.as_ptr(), context.len()),
            RaxStatus::Ok
        );
        assert_eq!(rax_emu_icount(restored), 0);
        for engine in [source, restored] {
            let mut executed = 0;
            assert_eq!(rax_emu_step(engine, 1, &mut executed), RaxStatus::Ok);
            assert_eq!(executed, 1);
            assert_eq!(
                rd_u64(engine, 0x0103),
                0,
                "STREX must retain the LDREX reservation"
            );
            let mut bytes = [0; 4];
            assert_eq!(
                rax_mem_read(engine, 0x800, bytes.as_mut_ptr(), bytes.len()),
                RaxStatus::Ok
            );
            assert_eq!(u32::from_le_bytes(bytes), 0x5566_7788);
            assert_eq!(rax_emu_icount(engine), if engine == source { 2 } else { 1 });
        }
    }
    rax_engine_close(source);
    rax_engine_close(restored);
}

#[test]
fn aarch32_c_remap_and_restore_keep_only_live_physical_reservations() {
    const DATA: u64 = 0x800;
    const INITIAL: u32 = 0x1122_3344;
    const UPDATED: u32 = 0x5566_7788;
    const INSTRUCTIONS: [u8; 8] = [0x9f, 0x1f, 0x92, 0xe1, 0x91, 0x3f, 0x82, 0xe1];

    for overwrite in [Some(DATA), Some(DATA + 64), None] {
        let source = open();
        let restored = open();
        unsafe {
            // LDREX r1,[r2]; STREX r3,r1,[r2].
            write(source, CODE, &INSTRUCTIONS);
            write(source, DATA, &INITIAL.to_le_bytes());
            assert_eq!(rax_reg_write_u64(source, 0x0102, DATA), RaxStatus::Ok);
            assert_eq!(
                rax_emu_start(source, CODE, RAX_NO_ADDR, 0, 1),
                RaxStatus::Ok
            );
            assert_eq!(
                rax_reg_write_u64(source, 0x0101, u64::from(UPDATED)),
                RaxStatus::Ok
            );
            assert_eq!(
                rax_mem_map(source, 0x8000, 0x1000, RAX_PROT_ALL),
                RaxStatus::Ok
            );
            match overwrite {
                Some(address) => write(source, address, &INITIAL.to_le_bytes()),
                None => {
                    assert_eq!(rax_mem_unmap(source, 0, 0x1000), RaxStatus::Ok);
                    assert_eq!(rax_mem_map(source, 0, 0x1000, RAX_PROT_ALL), RaxStatus::Ok);
                    write(source, CODE, &INSTRUCTIONS);
                    write(source, DATA, &INITIAL.to_le_bytes());
                }
            }
            let context = save(source);
            let expected_live = overwrite == Some(DATA + 64);
            let tag = if expected_live {
                b"RAXA3205"
            } else {
                b"RAXA3204"
            };
            let backend = backend_offset(&context) + 12;
            assert_eq!(&context[backend..backend + tag.len()], tag);
            assert_eq!(
                rax_context_restore(restored, context.as_ptr(), context.len()),
                RaxStatus::Ok
            );
            for engine in [source, restored] {
                let mut executed = 0;
                assert_eq!(rax_emu_step(engine, 1, &mut executed), RaxStatus::Ok);
                assert_eq!(executed, 1);
                assert_eq!(rd_u64(engine, 0x0103), u64::from(!expected_live));
                let mut bytes = [0; 4];
                assert_eq!(
                    rax_mem_read(engine, DATA, bytes.as_mut_ptr(), bytes.len()),
                    RaxStatus::Ok
                );
                assert_eq!(
                    u32::from_le_bytes(bytes),
                    if expected_live { UPDATED } else { INITIAL }
                );
            }
        }
        rax_engine_close(source);
        rax_engine_close(restored);
    }
}

#[test]
fn aarch32_c_context_still_reads_legacy_projection_formats() {
    let source = open();
    assert_eq!(
        rax_reg_write_u64(source, 0x0103, 0x1234_5678),
        RaxStatus::Ok
    );
    let bytes = save(source);
    let offset = backend_offset(&bytes);
    let end = offset + 12 + word(&bytes, offset + 4);
    for version in [1u32, 2] {
        let target = open();
        let mut legacy = bytes[..offset].to_vec();
        legacy.extend_from_slice(&bytes[end..]);
        legacy[4..8].copy_from_slice(&version.to_le_bytes());
        assert_eq!(
            rax_context_restore(target, legacy.as_ptr(), legacy.len()),
            RaxStatus::Ok
        );
        assert_eq!(unsafe { rd_u64(target, 0x0103) }, 0x1234_5678);
        rax_engine_close(target);
    }
    rax_engine_close(source);
}

#[test]
fn aarch32_c_context_rejects_corruption_and_every_truncation_without_publication() {
    let source = open();
    let target = open();
    assert_eq!(
        rax_reg_write_u64(target, 0x0103, 0xfeed_beef),
        RaxStatus::Ok
    );
    let bytes = save(source);
    let before = save(target);
    let offset = backend_offset(&bytes);
    let end = offset + 12 + word(&bytes, offset + 4);
    for mutation in 0..7 {
        let mut bad = bytes.clone();
        match mutation {
            0 => bad[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes()),
            1 => bad[offset + 4..offset + 12].copy_from_slice(&u64::MAX.to_le_bytes()),
            2 => bad[offset + 12] ^= 1,
            3 => bad[end..end + 8].copy_from_slice(&u64::MAX.to_le_bytes()),
            4 => bad.push(0),
            5 => bad[32] ^= 1,
            6 => bad[16..20].copy_from_slice(&u32::MAX.to_le_bytes()),
            _ => unreachable!(),
        }
        assert_eq!(
            rax_context_restore(target, bad.as_ptr(), bad.len()),
            RaxStatus::Format
        );
        assert_eq!(save(target), before);
    }
    for length in 1..bytes.len() {
        assert_ne!(
            rax_context_restore(target, bytes.as_ptr(), length),
            RaxStatus::Ok,
            "prefix {length}"
        );
    }
    assert_eq!(save(target), before);
    rax_engine_close(source);
    rax_engine_close(target);
}

#[test]
fn aarch32_c_context_roundtrips_the_wait_boundary() {
    let source = open();
    let target = open();
    unsafe {
        write(source, CODE, &0xe320_f003u32.to_le_bytes());
        assert_eq!(
            rax_emu_start(source, CODE, RAX_NO_ADDR, 0, 0),
            RaxStatus::Ok
        );
        let mut exit = ExitInfo::none();
        assert_eq!(rax_emu_last_exit(source, &mut exit), RaxStatus::Ok);
        assert_eq!(exit.reason, RAX_STOP_HLT);
        assert_eq!(rd_u64(source, PC), CODE + 4);
    }
    let bytes = save(source);
    let emulator_length = 28 + word(&bytes, 20);
    let private = backend_offset(&bytes);
    assert!(word(&bytes, emulator_length) != 0, "writer omitted WFI");

    assert_eq!(
        rax_context_restore(target, bytes.as_ptr(), bytes.len()),
        RaxStatus::Ok
    );
    assert_eq!(unsafe { rd_u64(target, PC) }, CODE + 4);
    assert!(unsafe { (*target).vcpu.get_emulator_state().unwrap().halted });
    assert_eq!(unsafe { (*target).vcpu.instruction_count() }, 1);

    let before = save(target);
    let mut noncanonical = bytes.clone();
    assert_eq!(noncanonical[private - 1], 0);
    noncanonical[private - 1] = 1; // x86 STI interrupt shadow
    assert_eq!(
        rax_context_restore(target, noncanonical.as_ptr(), noncanonical.len()),
        RaxStatus::Format
    );
    assert_eq!(save(target), before);

    // Omit the public wait record but leave the complete private record.
    let mut conflicting = bytes[..emulator_length].to_vec();
    conflicting[16..20].fill(0);
    conflicting.extend_from_slice(&0u64.to_le_bytes());
    conflicting.extend_from_slice(&bytes[private..]);
    assert_eq!(
        rax_context_restore(target, conflicting.as_ptr(), conflicting.len()),
        RaxStatus::Format
    );
    assert_eq!(save(target), before);
    rax_engine_close(source);
    rax_engine_close(target);
}

#[test]
fn actual_legacy_a32_private_fixture_remains_readable() {
    let raw = include_bytes!("../../../docs/development/arm-fhm/legacy-a32-v1.context");
    let engine = open();
    assert_eq!(
        rax_context_restore(engine, raw.as_ptr(), raw.len()),
        RaxStatus::Ok
    );
    unsafe {
        assert_eq!(rd_u64(engine, 0x0100), 0x123);
        assert_eq!(rd_u64(engine, PC), 0x104);
        assert_eq!(rax_emu_icount(engine), 0);
        assert_eq!((*engine).vcpu.instruction_count(), 1);
        let current = save(engine);
        assert!(current.windows(8).any(|tag| tag == b"RAXA3204"));
        assert_eq!(
            rax_context_restore(engine, current.as_ptr(), current.len()),
            RaxStatus::Ok
        );
        assert_eq!(rax_emu_icount(engine), 0);
        assert_eq!((*engine).vcpu.instruction_count(), 1);
        let mut executed = 0;
        assert_eq!(rax_emu_step(engine, 1, &mut executed), RaxStatus::Ok);
        assert_eq!(executed, 1);
        assert_eq!(rd_u64(engine, PC), 0x108);
        assert_eq!(rax_emu_icount(engine), 1);
        assert_eq!((*engine).vcpu.instruction_count(), 2);
    }
    rax_engine_close(engine);
}

fn profile_config(profile: u32) -> RaxArm32Config {
    RaxArm32Config {
        size: std::mem::size_of::<RaxArm32Config>() as u32,
        profile,
        features: 0,
        board: 0,
        reserved: [0; 4],
    }
}

fn assert_profile(engine: *mut Engine, wanted: &RaxArm32Config) {
    let mut cfg = profile_config(u32::MAX);
    assert_eq!(rax_arm32_get_config(engine, &mut cfg), RaxStatus::Ok);
    assert_eq!(
        (cfg.profile, cfg.features, cfg.board),
        (wanted.profile, wanted.features, wanted.board)
    );
}

#[test]
fn arm32_profile_and_register_banks_survive_mapping_restore_and_reset() {
    for mode in [RAX_MODE_ARM, RAX_MODE_ARM | RAX_MODE_USER] {
        for profile in [
            RAX_ARM32_PROFILE_V5TEJ,
            RAX_ARM32_PROFILE_XSCALE,
            RAX_ARM32_PROFILE_IWMMXT2,
        ] {
            let source = open_mode(mode);
            let fresh = open_mode(mode);
            let mut cfg = profile_config(profile);
            let bank: &[(i32, u64)] = match profile {
                RAX_ARM32_PROFILE_V5TEJ => {
                    cfg.features = RAX_ARM32_FEATURE_VFP9_S;
                    cfg.board = RAX_ARM32_BOARD_INTEGRATORCP;
                    &[(0x1101, 2), (0x1102, 1), (S0, 0x3f80_0000)]
                }
                RAX_ARM32_PROFILE_XSCALE => {
                    &[(0x1200, 1), (0x1201, 0x9876_5432), (0x1202, 0xffff_ff80)]
                }
                _ => &[
                    (0x1200, 3),
                    (0x1301, 0xdef0_1234_5678_9abc),
                    (0x1403, 0x1234),
                    (0x1407, 77),
                ],
            };
            let default = save(fresh);
            assert_eq!(rax_arm32_configure(source, &cfg), RaxStatus::Ok);
            for &(id, value) in bank {
                assert_eq!(rax_reg_write_u64(source, id, value), RaxStatus::Ok);
            }
            if mode & RAX_MODE_USER != 0 {
                assert_eq!(rax_reg_write_u64(source, 0x1001, 0x1234), RaxStatus::Ok);
            }
            let check = |e| {
                assert_profile(e, &cfg);
                for &(id, value) in bank {
                    assert_eq!(
                        unsafe { rd_u64(e, id) },
                        value,
                        "profile {profile}, reg {id:#x}"
                    );
                }
                if mode & RAX_MODE_USER != 0 {
                    assert_eq!(unsafe { rd_u64(e, 0x1001) }, 0x1234);
                }
            };
            assert_eq!(
                rax_mem_map(source, 0x8000, 0x1000, RAX_PROT_ALL),
                RaxStatus::Ok
            );
            check(source);
            assert_eq!(rax_mem_unmap(source, 0x8000, 0x1000), RaxStatus::Ok);
            check(source);
            let bytes = save(source);
            assert_eq!(&bytes[4..8], &11u32.to_le_bytes());
            assert_eq!(
                rax_arm32_configure(source, &profile_config(RAX_ARM32_PROFILE_V7A)),
                RaxStatus::Ok
            );
            for e in [source, fresh] {
                assert_eq!(
                    rax_context_restore(e, bytes.as_ptr(), bytes.len()),
                    RaxStatus::Ok
                );
                check(e);
                assert_eq!(rax_engine_reset(e), RaxStatus::Ok);
                assert_profile(e, &cfg);
                if profile == RAX_ARM32_PROFILE_IWMMXT2 {
                    assert_eq!(unsafe { rd_u64(e, 0x1400) }, 0x5605_2010);
                    assert_eq!(unsafe { rd_u64(e, 0x1301) }, 0);
                }
                // Restoring an unconfigured format 3 or 5 also clears cached selectors.
                assert_eq!(
                    rax_context_restore(e, default.as_ptr(), default.len()),
                    RaxStatus::Ok
                );
                assert_profile(e, &profile_config(0));
            }
            let start = backend_offset(&bytes);
            let before = save(fresh);
            for wrong in [u32::MAX, RAX_ARM32_PROFILE_V7A] {
                let mut bad = bytes.clone();
                bad[start..start + 4].copy_from_slice(&wrong.to_le_bytes());
                // Supply valid V7A metadata with an incompatible private image.
                bad[start + 4..start + 12].fill(0);
                assert_eq!(
                    rax_context_restore(fresh, bad.as_ptr(), bad.len()),
                    RaxStatus::Format
                );
                assert_eq!(save(fresh), before);
            }
            if profile == RAX_ARM32_PROFILE_V5TEJ {
                let mut bad = bytes.clone();
                if mode & RAX_MODE_USER != 0 {
                    // Profile header, bank length, JIDR, JOSCR, then JMCR.
                    bad[start + 24] |= 2;
                } else {
                    let tag = start + 12 + 12;
                    assert_eq!(&bad[tag..tag + 8], b"RAXA3208");
                    bad[tag..tag + 8].copy_from_slice(b"RAXA3207");
                }
                assert_eq!(
                    rax_context_restore(fresh, bad.as_ptr(), bad.len()),
                    RaxStatus::Format
                );
                assert_eq!(save(fresh), before);
            }
            rax_engine_close(fresh);
            rax_engine_close(source);
        }
    }
}

#[test]
fn arm32_thumb_fetch_width_follows_the_profile_across_remaps() {
    const LR: i32 = 0x13;
    for mode in [RAX_MODE_THUMB, RAX_MODE_THUMB | RAX_MODE_USER] {
        for (profile, thumb2) in [
            (RAX_ARM32_PROFILE_V5TEJ, false),
            (RAX_ARM32_PROFILE_V6, false),
            (RAX_ARM32_PROFILE_V6K, false),
            (RAX_ARM32_PROFILE_V6T2, true),
            (RAX_ARM32_PROFILE_V7A, true),
        ] {
            let e = open_mode(mode);
            assert_eq!(
                rax_arm32_configure(e, &profile_config(profile)),
                RaxStatus::Ok
            );
            assert_eq!(rax_mem_map(e, 0x8000, 0x1000, RAX_PROT_ALL), RaxStatus::Ok);
            unsafe {
                write(e, CODE, &[0x00, 0xf0, 0x00, 0xf8]); // BL with zero displacement.
                assert_eq!(rax_reg_write_u64(e, PC, CODE), RaxStatus::Ok);
                let mut count = 0;
                assert_eq!(rax_emu_step(e, 1, &mut count), RaxStatus::Ok);
                assert_eq!(count, 1);
                let expected = if thumb2 {
                    (CODE + 4, CODE + 5)
                } else {
                    (CODE + 2, CODE + 4)
                };
                assert_eq!(
                    (rd_u64(e, PC), rd_u64(e, LR)),
                    expected,
                    "profile {profile}"
                );
                if !thumb2 {
                    // Ending the mapped page with a prefix must not fetch the next halfword.
                    write(e, 0xffe, &0xf000u16.to_le_bytes());
                    assert_eq!(rax_reg_write_u64(e, PC, 0xffe), RaxStatus::Ok);
                    assert_eq!(rax_emu_step(e, 1, &mut count), RaxStatus::Ok);
                    assert_eq!((rd_u64(e, PC), rd_u64(e, LR)), (0x1000, 0x1002));
                }
            }
            rax_engine_close(e);
        }
    }
}
