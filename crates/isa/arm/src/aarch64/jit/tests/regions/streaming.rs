//! Streaming mode and ZA in native code, compared with the interpreter. LLVM 23
//! gave the instruction words.

use super::encodings::permit_vectors;
use super::*;

const SMSTART: u32 = 0xd503_477f;
const SMSTOP: u32 = 0xd503_467f;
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
        0x4e08_0c21, // dup v1.2d, x1
        0x4e08_0c42, // dup v2.2d, x2
        0x4e08_0c63, // dup v3.2d, x3
        0x4e08_0c84, // dup v4.2d, x4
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
    const SMSTOP_SM: u32 = 0xd503_427f;
    const SMSTOP_ZA: u32 = 0xd503_447f;
    const WRITE_X4: u32 = 0xd51b_4244; // msr svcr, x4
    const WRITE_ZERO: u32 = 0xd51b_425f; // msr svcr, xzr
    for before in 0..4 {
        for (word, after) in [
            (SMSTART, 3),
            (SMSTOP, 0),
            (SMSTOP_SM, before & 2),
            (SMSTOP_ZA, before & 1),
            (WRITE_X4, 2),
            (WRITE_ZERO, 0),
        ] {
            let context = format!("{word:#010x} with SVCR = {before}");
            // The last instructions read a vector register and a flag.
            let program = [
                0xf100_0cbf, // cmp x5, #3
                0x4ea1_8421, // add v1.4s, v1.4s, v1.4s
                word,
                0x9e67_00a9, // fmov d9, x5
                0x4e18_3c28, // mov x8, v1.d[1]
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
            assert_eq!(cpu.za_rows()[9] != 0, same(2), "{context}: ZA");
        }
    }
}

#[test]
fn tiles_are_undefined_outside_of_their_mode() {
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
            let defined = control & required == required;
            assert_eq!(took_exception(&cpu), !defined, "{context}");
            if !defined {
                assert_eq!(exception_class(&cpu), EC_UNKNOWN, "{context}");
                assert_eq!(cpu.sysregs.el1.elr, CODE + 4, "{context}");
                assert_eq!(cpu.za_rows(), &[7; 16], "{context}");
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
