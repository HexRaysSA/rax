//! Streaming mode and ZA in native code, compared with the interpreter. LLVM 23
//! gave the instruction words.

use super::alignment::TIERS;
use super::alternate_floats::on_every_host;
use super::encodings::{Side, difference, permit_vectors, run_region};
use super::exceptions::{ERET, FROM_LOWER, ROUNDS, SVC, compare_calls, write_handler};
use super::*;
use crate::aarch64::execute::math::{FPCR_ALTERNATE, FPCR_NEP};
use crate::aarch64::execute::{simd, sve};
use crate::aarch64::jit::tests::walker::{Random, a64_encodings};
use crate::aarch64::jit::words::is_scalable;
use rax_model_arm::common::cpu::ArmError;

const SMSTART: u32 = 0xd503_477f;
const SMSTOP: u32 = 0xd503_467f;
const SMSTART_SM: u32 = 0xd503_437f;
const SMSTOP_SM: u32 = 0xd503_427f;
const ADD_Z2: u32 = 0x04a4_0062; // add z2.s, z3.s, z4.s
const ADD_V4: u32 = 0x4ea3_8464; // add v4.4s, v3.4s, v3.4s
const SUBS_X5_1: u32 = 0xf100_04a5;
const ZERO_ZA: u32 = 0xc008_00ff;
const SMOPA: u32 = 0xa082_2420; // smopa za0.s, p1/m, p1/m, z1.b, z2.b

fn setup() -> Setup {
    Setup {
        features: ArmFeatures::armv9_2_base(),
        ..Setup::at(1)
    }
}

/// Instructions for which a region returned to the interpreter.
fn interpreted(cpu: &AArch64Cpu) -> u64 {
    cpu.jit.stats.as_ref().unwrap().fallback_instructions
}

#[test]
fn outer_products_accumulate_in_the_tiles() {
    let program = [
        SMSTART,
        0x05e0_3821, // mov z1.d, x1
        0x05e0_3842, // mov z2.d, x2
        0x05e0_3863, // mov z3.d, x3
        0x05e0_3884, // mov z4.d, x4
        0x2518_e3e1, // ptrue p1.b
        0x2525_1fe2, // loop: whilelo p2.b, xzr, x5
        0xa082_4420, // smopa za0.s, p1/m, p2/m, z1.b, z2.b
        0xa082_2831, // smops za1.s, p2/m, p1/m, z1.b, z2.b
        0xa0a2_2462, // sumopa za2.s, p1/m, p1/m, z3.b, z2.b
        0xa184_4833, // usmops za3.s, p2/m, p2/m, z1.b, z4.b
        0xa1a4_4423, // umopa za3.s, p1/m, p2/m, z1.b, z4.b
        SUBS_X5_1,
        0x54ff_ff21, // b.ne loop
        0xd53b_4243, // mrs x3, svcr
    ];
    let cpu = compare("sums", setup(), &program, |cpu| {
        permit_vectors(cpu);
        // The bytes 1, 2, -3 and 0x80 to 0x87.
        cpu.set_x(1, 0x0101_0101_0101_0101);
        cpu.set_x(2, 0x0202_0202_0202_0202);
        cpu.set_x(3, 0xfdfd_fdfd_fdfd_fdfd);
        cpu.set_x(4, 0x8786_8584_8382_8180);
        cpu.set_x(5, 16);
    });
    assert!(!took_exception(&cpu));
    assert_eq!(cpu.get_x(3), 3);
    assert_eq!(interpreted(&cpu), 0);
    // In the passes with 1 to 16 active columns, the columns of a word have 0 to
    // 4 active bytes. In 16 passes that is 58 for the first word, then 42, 26
    // and 10.
    let columns = [58, 42, 26, 10].map(|bytes| 2 * bytes);
    let row = |values: [u32; 4]| {
        let words = values.into_iter().rev();
        words.fold(0, |row, word| row << 32 | u128::from(word))
    };
    // Active rows make the difference in the second tile. Each product of the
    // third one has 4 bytes of -3 and 2 for 16 passes.
    let product = -3i32 * 2 * 4 * 16;
    for index in 0..4 {
        assert_eq!(cpu.za_rows()[4 * index], row(columns), "za0, row {index}");
        let sum = columns[index].wrapping_neg();
        assert_eq!(cpu.za_rows()[4 * index + 1], row([sum; 4]), "za1");
        assert_eq!(cpu.za_rows()[4 * index + 2], row([product as u32; 4]));
        assert_ne!(cpu.za_rows()[4 * index + 3], 0, "za3");
    }
}

#[test]
fn a_change_of_the_mode_clears_its_registers() {
    const SMSTART_ZA: u32 = 0xd503_457f;
    const SMSTOP_ZA: u32 = 0xd503_447f;
    const WRITE_X4: u32 = 0xd51b_4244; // msr svcr, x4
    const WRITE_ZERO: u32 = 0xd51b_425f; // msr svcr, xzr
    for before in 0..4 {
        for (word, after) in [
            (SMSTART, 3),
            (SMSTOP, 0),
            (SMSTART_SM, before | 1),
            (SMSTOP_SM, before & 2),
            (SMSTART_ZA, before | 2),
            (SMSTOP_ZA, before & 1),
            (WRITE_X4, 2),
            (WRITE_ZERO, 0),
        ] {
            let context = format!("{word:#010x} with SVCR = {before}");
            // The last instructions read a vector register and a flag.
            let program = [
                0xf100_0cbf, // cmp x5, #3
                0x04a1_0021, // add z1.s, z1.s, z1.s
                word,
                0x9e67_00a9, // fmov d9, x5
                0x9eae_0028, // fmov x8, v1.d[1]
                0x9a9f_17e6, // cset x6, eq
                0xd53b_4243, // mrs x3, svcr
                0xd53b_4427, // mrs x7, fpsr
            ];
            let cpu = compare(&context, setup(), &program, |cpu| {
                permit_vectors(cpu);
                cpu.restore_streaming_state(before, [7; 16]);
                cpu.fpsr = 0x6000_0011;
                cpu.sve_p = [5; 16];
                cpu.set_x(4, 0xffff_fff2);
                cpu.set_x(5, 3);
            });
            assert!(!took_exception(&cpu), "{context}");
            assert_eq!(interpreted(&cpu), 0, "{context}");
            assert_eq!(cpu.get_x(3), u64::from(after), "{context}");
            assert_eq!(cpu.get_x(6), 1, "{context}");
            let same = |bit| (before ^ after) & bit == 0;
            assert_eq!(cpu.get_x(8) != 0, same(1), "{context}: V1");
            assert_eq!(cpu.sve_p[3] != 0, same(1), "{context}: P3");
            let status = if same(1) { 0x6000_0011 } else { 0x0800_009f };
            assert_eq!(cpu.get_x(7), status, "{context}: FPSR");
            assert_eq!(u64::from(cpu.fpsr), status, "{context}: FPSR");
            let kept = if before & after & 2 != 0 { 7 } else { 0 };
            assert_eq!(cpu.za_rows(), &[kept; 16], "{context}: ZA");
        }
    }
}

/// The ISS of the last exception to EL1.
fn trap_syndrome(cpu: &AArch64Cpu) -> u64 {
    assert_eq!(exception_class(cpu), EC_SME);
    cpu.sysregs.el1.esr & 0x1ff_ffff
}

/// Whether the CPU permits each of the examples outside of streaming mode, and
/// only the legal ones in it. The other CPU of the comparison has no native code.
#[test]
fn illegal_vector_instructions_trap_in_streaming_mode() {
    const ST1D: u32 = 0xe5c0_a462; // st1d {z2.d}, p1, [z3.d]
    let scalable = sve::streaming::ILLEGAL_EXAMPLES.iter();
    let illegal = scalable.chain(&simd::streaming::ILLEGAL_EXAMPLES);
    let scalable = sve::streaming::LEGAL_EXAMPLES.iter();
    let legal = scalable.chain(&simd::streaming::LEGAL_EXAMPLES);
    let examples = illegal
        .map(|&(word, name)| (word, name, true))
        .chain(legal.map(|&(word, name)| (word, name, false)));
    let mut sides = [true, false].map(|jit| Side::with_every_extension(SCTLR_M, jit));
    for (word, name, is_illegal) in examples {
        // The interpreter does not have the loads and stores of quadwords.
        if name.contains("{z2.q}") {
            continue;
        }
        for (tier, run_native) in TIERS {
            for control in 0..4 {
                let context = format!("{tier}, {name}, SVCR = {control}");
                for side in &mut sides {
                    side.prepare(word, 1, u64::from(control));
                    side.cpu.restore_streaming_state(control, [7; 16]);
                    side.cpu.set_x(1, USER_DATA + 0x100);
                    side.cpu.set_x(2, 2);
                    // Z3 has addresses of 32 or 64 bits, or indices of 0.
                    let ones = match word >> 5 & 31 {
                        3 if word == ST1D => 1 << 64 | 1,
                        3 => 1 << 96 | 1 << 64 | 1 << 32 | 1,
                        _ => 0,
                    };
                    side.cpu.set_simd(3, ones * u128::from(USER_DATA));
                }
                let [native, direct] = &mut sides;
                let count = run_native(&mut native.cpu);
                for _ in 0..count.max(1) {
                    direct.cpu.step_system().unwrap();
                }
                if count == 0 {
                    native.cpu.step_system().unwrap();
                }
                assert_eq!(difference(native, direct), None, "{context}");
                let traps = is_illegal && control & 1 != 0;
                assert_eq!(took_exception(&direct.cpu), traps, "{context}");
                if traps {
                    assert_eq!(trap_syndrome(&direct.cpu), 1, "{context}");
                    assert_eq!(direct.cpu.sysregs.el1.elr, CODE, "{context}");
                }
            }
        }
    }
}

/// An encoding that is not allocated is UNDEFINED in both modes. The others of an
/// illegal group trap and change no register.
#[test]
fn only_allocated_encodings_trap_in_streaming_mode() {
    let random = &mut Random(0x5eed);
    let mut side = Side::with_every_extension(SCTLR_M, false);
    let mut counts = [0; 3];
    for encoding in a64_encodings() {
        for _ in 0..20 {
            // A wrong fixed bit makes most words unallocated.
            let word = encoding.word(random) ^ (1 << random.below(32) & random.next() as u32);
            if is_scalable(word) || !simd::streaming::is_illegal_in_streaming_mode(word) {
                continue;
            }
            let [normal, streaming] = [0, 1].map(|control| {
                side.prepare(word, 1, u64::from(word));
                side.cpu.restore_streaming_state(control, [7; 16]);
                let before = (side.cpu.x, side.cpu.v, side.cpu.fpsr, side.cpu.nzcv);
                let result = side.cpu.decode_and_execute(word);
                let after = (side.cpu.x, side.cpu.v, side.cpu.fpsr, side.cpu.nzcv);
                (result, before == after)
            });
            let is_undefined =
                |result: &Result<_, _>| matches!(result, Err(ArmError::UndefinedInstruction(_)));
            let traps = matches!(
                streaming.0,
                Err(ArmError::ArchitecturalException {
                    ec: 0x1d,
                    iss: 1,
                    target_el: None,
                })
            );
            assert_eq!(
                is_undefined(&normal.0),
                is_undefined(&streaming.0),
                "{word:#010x}"
            );
            assert_eq!(is_undefined(&normal.0), !traps, "{word:#010x}");
            assert!(streaming.1, "{word:#010x} changes a register");
            counts[usize::from(traps)] += 1;
            counts[2] += u32::from(!normal.1);
        }
    }
    assert!(counts.iter().all(|&count| count > 500), "{counts:?}");
}

/// The mode changes in front of the code that a region has already executed, and
/// native code continues in it.
#[test]
fn code_of_one_mode_does_not_run_in_the_other() {
    let back = 0x17ff_fffe; // b .-8
    let instructions = [ADD_V4, SMSTART_SM, back];
    let cpu = compare("illegal", setup(), &instructions, permit_vectors);
    assert!(took_exception(&cpu));
    assert_eq!(trap_syndrome(&cpu), 1);
    assert_eq!(cpu.sysregs.el1.elr, CODE);
    // The first mode is in the key of the region, and the second one has no region
    // for the address.
    let mut mode = cpu.jit_mode_tag();
    for (streaming, exists) in [(true, false), (false, true)] {
        mode.streaming = streaming;
        assert_eq!(cpu.jit.multi_cache.contains_key(&(CODE, mode)), exists);
    }
}

/// A program changes the mode around a system call, and only the first rounds return
/// to the runtime.
#[test]
fn regions_of_both_modes_and_levels_branch_to_each_other() {
    let program = [
        SMSTART_SM,
        ADD_Z2,
        SVC,
        0xd53b_4246, // mrs x6, svcr
        SMSTOP_SM,
        ADD_V4,
        0xd100_0694, // sub x20, x20, #1
        0xb5ff_ff34, // cbnz x20, .-28
    ];
    let handler = [
        0x9100_0421, // add x1, x1, #1
        0xd53b_4245, // mrs x5, svcr
        0x8b05_00e7, // add x7, x7, x5
        ERET,
    ];
    let setup = Setup { el: 0, ..setup() };
    let stop = CODE + 4 * program.len() as u64;
    let budgets = [2, 3, 5, 7, 11, 1000];
    let cpu = compare_calls("modes", setup, &program, stop, &budgets, |cpu| {
        permit_vectors(cpu);
        write_handler(cpu, FROM_LOWER, &handler);
        cpu.set_x(7, 0);
    });
    assert_eq!(cpu.get_x(1), ROUNDS, "calls");
    assert_eq!(cpu.get_x(7), ROUNDS, "calls in streaming mode");
    assert_eq!(cpu.get_x(6), 1);
    assert_eq!(cpu.svcr, 0);
    assert!(cpu.jit_native_level_changes() > ROUNDS);
    assert_eq!(interpreted(&cpu), 0);
    let hops = cpu.jit.stats.as_ref().unwrap().hops;
    assert!(hops < ROUNDS, "{hops} returns");
}

/// FPCR.NEP has no effect in streaming mode but keeps its value (`IsMerging`).
#[test]
fn scalar_results_merge_only_outside_of_streaming_mode() {
    const WRITE_X3: u32 = 0xd51b_4243; // msr svcr, x3
    // The registers of a new mode are zero.
    let addition = [
        0x05e0_3821, // mov z1.d, x1
        0x05e0_3842, // mov z2.d, x2
        0x1e22_2820, // fadd s0, s1, s2
    ];
    let upper_half = |register: u32| 0x9eae_0000 | register; // fmov x?, v0.d[1]
    let controls = |register: u32| 0xd53b_4400 | register; // mrs x?, fpcr
    for start in [SMSTART_SM, WRITE_X3] {
        let program = [
            &addition[..],
            &[upper_half(4), start],
            &addition,
            &[upper_half(5), controls(6), SMSTOP_SM],
            &addition,
            &[upper_half(7), controls(8)],
        ]
        .concat();
        on_every_host(|| {
            for alternate in [FPCR_NEP, FPCR_ALTERNATE] {
                let context = format!("{start:#010x}, FPCR {alternate:#x}");
                let cpu = compare(&context, setup(), &program, |cpu| {
                    permit_vectors(cpu);
                    cpu.enable_alternate_fp();
                    cpu.fpcr = alternate;
                    let ones = u64::from(1f32.to_bits()) * 0x1_0000_0001;
                    cpu.set_x(1, ones);
                    cpu.set_x(2, ones);
                    cpu.set_x(3, 1);
                });
                assert!(!took_exception(&cpu), "{context}");
                assert_eq!(cpu.get_x(4), cpu.get_x(1), "{context}: before");
                assert_eq!(cpu.get_x(5), 0, "{context}: in streaming mode");
                assert_eq!(cpu.get_x(7), cpu.get_x(1), "{context}: behind");
                assert_eq!(cpu.get_x(6), u64::from(alternate), "{context}");
                assert_eq!(cpu.get_x(8), u64::from(alternate), "{context}");
            }
        });
    }
}

#[test]
fn a_program_leaves_streaming_mode_for_an_illegal_instruction() {
    const RDFFR: u32 = 0x2519_f002; // rdffr p2.b
    const SETFFR: u32 = 0x252c_9000;
    const CNTP_X0_P2: u32 = 0x2520_8840; // cntp x0, p2, p2.b
    for leaves in [true, false] {
        let program = [
            SMSTART,
            ADD_Z2,
            if leaves { SMSTOP } else { NOP },
            SETFFR,
            RDFFR,
            CNTP_X0_P2,
        ];
        let context = format!("leaves: {leaves}");
        let cpu = compare(&context, setup(), &program, permit_vectors);
        assert_eq!(took_exception(&cpu), !leaves, "{context}");
        if leaves {
            assert_eq!(cpu.get_x(0), 16);
            assert_eq!(interpreted(&cpu), 0);
        } else {
            assert_eq!(trap_syndrome(&cpu), 1);
            assert_eq!(cpu.sysregs.el1.elr, CODE + 12);
        }
    }
}

/// `CheckSVEEnabled` asks for the access to SME in streaming mode, and for that
/// to SVE otherwise.
#[test]
fn vector_instructions_need_the_access_of_their_mode() {
    const ZEN: u64 = 3 << 16;
    const SMEN: u64 = 3 << 24;
    const EC_SVE: u64 = 0x19;
    let run = |program: &[u32], control: u8, denied: u64, context: &str| {
        compare(context, setup(), program, |cpu| {
            permit_vectors(cpu);
            cpu.restore_streaming_state(control, [0; 16]);
            cpu.sysregs.el1.cpacr &= !denied;
        })
    };
    for (control, denied, fault) in [
        (0, ZEN, Some(EC_SVE)),
        (0, SMEN, None),
        (1, ZEN, None),
        (1, SMEN, Some(EC_SME)),
    ] {
        let context = format!("SVCR = {control}, CPACR_EL1 without {denied:#x}");
        let cpu = run(&[ADD_X0_1, ADD_Z2, ADD_X0_1], control, denied, &context);
        assert_eq!(took_exception(&cpu), fault.is_some(), "{context}");
        if let Some(class) = fault {
            assert_eq!(exception_class(&cpu), class, "{context}");
            assert_eq!(cpu.sysregs.el1.elr, CODE + 4, "{context}");
        } else {
            assert_eq!(interpreted(&cpu), 0, "{context}");
        }
    }
    // The CPU loses the access when it changes the mode.
    for (change, control) in [(SMSTART, 0), (SMSTOP, 3)] {
        for denied in [0, ZEN] {
            let context = format!("{change:#010x}, CPACR_EL1 without {denied:#x}");
            let program = [ADD_X0_1, change, ADD_Z2, ADD_X0_1];
            let cpu = run(&program, control, denied, &context);
            let traps = denied != 0 && change == SMSTOP;
            assert_eq!(took_exception(&cpu), traps, "{context}");
            if traps {
                assert_eq!(exception_class(&cpu), EC_SVE, "{context}");
                assert_eq!(cpu.sysregs.el1.elr, CODE + 8, "{context}");
            }
        }
    }
}

#[test]
fn tiles_trap_outside_of_their_mode() {
    // `SMEExceptionType_NotStreaming` and `SMEExceptionType_InactiveZA`
    const NOT_STREAMING: u64 = 2;
    const INACTIVE_TILES: u64 = 3;
    for (word, required) in [(ZERO_ZA, 2), (SMOPA, 3)] {
        for control in 0..4 {
            let context = format!("{word:#010x} with SVCR = {control}");
            let program = [SUBS_X5_1, word, ADD_X0_1, SUBS_X5_1];
            let cpu = compare(&context, setup(), &program, |cpu| {
                permit_vectors(cpu);
                cpu.restore_streaming_state(control, [7; 16]);
                cpu.sve_p = [0xffff; 16];
                cpu.set_x(5, 1);
            });
            let permitted = control & required == required;
            assert_eq!(took_exception(&cpu), !permitted, "{context}");
            if !permitted {
                let needs_mode = required & 1 != 0 && control & 1 == 0;
                let reason = if needs_mode {
                    NOT_STREAMING
                } else {
                    INACTIVE_TILES
                };
                assert_eq!(trap_syndrome(&cpu), reason, "{context}");
                assert_eq!(cpu.sysregs.el1.elr, CODE + 4, "{context}");
                let row = if control & 2 != 0 { 7 } else { 0 };
                assert_eq!(cpu.za_rows(), &[row; 16], "{context}");
            }
        }
    }
}

#[test]
fn a_region_ends_when_it_loses_the_access_to_sme() {
    const SMEN: u64 = 3 << 24;
    const WRITE_CPACR: u32 = 0xd518_1044; // msr cpacr_el1, x4
    for word in [SMSTOP, 0xd53b_4243, 0x04bf_5827] {
        let context = format!("{word:#010x}");
        let program = [SMSTART, ADD_X0_1, WRITE_CPACR, word, ADD_X0_1];
        for permitted in [true, false] {
            let cpu = compare(&context, setup(), &program, |cpu| {
                permit_vectors(cpu);
                let removed = if permitted { 0 } else { SMEN };
                cpu.set_x(4, cpu.sysregs.el1.cpacr & !removed);
            });
            assert_eq!(took_exception(&cpu), !permitted, "{context}");
            if !permitted {
                assert_eq!(exception_class(&cpu), EC_SME, "{context}");
                assert_eq!(cpu.sysregs.el1.elr, CODE + 12, "{context}");
            }
        }
    }
}

/// Instructions of SVE2p1 that a CPU also has with one of the extensions for matrixes.
#[test]
fn instructions_of_sve2p1_can_belong_to_sme() {
    const PSEL_S: u32 = 0x25f2_7def; // psel p15, p15, p15.s[w14, 3]
    let matrixes = setup().features;
    let more = matrixes | ArmFeatures::SME2;
    assert!(!more.contains(ArmFeatures::SVE2P1));
    let random = &mut Random(0x9e1);
    for (word, features, name) in [
        (0x2524_4440, matrixes, "psel p0, p1, p2.b[w12, 0]"),
        (0x25ed_50a3, matrixes, "psel p3, p4, p5.b[w13, 13]"),
        (0x25f9_50a3, matrixes, "psel p3, p4, p5.h[w13, 7]"),
        (PSEL_S, matrixes, "psel p15, p15, p15.s[w14, 3]"),
        (0x25e3_4861, matrixes, "psel p1, p2, p3.d[w15, 1]"),
        (0x052e_8020, matrixes, "revd z0.q, p0/m, z1.q"),
        (0x052e_9fff, matrixes, "revd z31.q, p7/m, z31.q"),
        (0x4402_c020, matrixes, "sclamp z0.b, z1.b, z2.b"),
        (0x44c5_c483, matrixes, "uclamp z3.d, z4.d, z5.d"),
        (0x64a2_2420, more, "fclamp z0.s, z1.s, z2.s"),
        (0x64e2_6020, more, "bfmlslb z0.s, z1.h, z2.h[0]"),
        (0x4402_c820, more, "sdot z0.s, z1.h, z2.h"),
    ] {
        let setup = Setup {
            features,
            ..setup()
        };
        let mut sides = [true, false].map(|jit| {
            let mut side = Side::new(setup, jit);
            side.permit_vectors();
            side
        });
        for round in 0..64 {
            let context = format!("{name}, round {round}");
            let seed = random.next();
            for side in &mut sides {
                side.prepare(word, 1, seed);
                // Ordinary controls, so that no operand needs the runtime.
                side.cpu.fpcr = 0;
            }
            let [native, direct] = &mut sides;
            let retired = run_region(&mut native.cpu);
            assert_ne!(retired, 0, "{context}: no native code");
            for _ in 0..retired {
                direct.cpu.step_system().unwrap();
            }
            assert_eq!(difference(native, direct), None, "{context}");
            assert!(!took_exception(&direct.cpu), "{context}");
        }
        let calls = interpreted(&sides[0].cpu);
        assert_eq!(calls, 0, "{name}: interpreted instructions");
    }
}

#[test]
fn streaming_vector_lengths_only_need_sme() {
    const ZEN: u64 = 3 << 16;
    // rdsvl x7, #1; addsvl sp, sp, #-1; str x9, [sp, #16]; addspl x8, sp, #2
    let program = [0x04bf_5827, 0x043f_5fff, STORE_SP_16, 0x047f_5848];
    let cpu = compare("lengths", setup(), &program, |cpu| {
        permit_vectors(cpu);
        cpu.sysregs.el1.cpacr &= !ZEN;
        // The store has no miss.
        cpu.translate_address(STACK, true, false).unwrap();
    });
    assert!(!took_exception(&cpu));
    assert_eq!(cpu.get_x(7), 16);
    assert_eq!(cpu.current_sp(), STACK + 0x7f0);
    assert_eq!(cpu.get_x(8), STACK + 0x7f4);
    let stats = cpu.jit.stats.as_ref().unwrap();
    assert_eq!(stats.helped_instructions, 0);
    assert_ne!(native_instructions(&cpu), 0);
}
