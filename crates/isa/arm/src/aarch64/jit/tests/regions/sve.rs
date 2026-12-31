//! Loops of SVE instructions as compilers emit them, compared with the
//! interpreter. LLVM 23 gave the instruction words.

use super::encodings::permit_vectors;
use super::*;

const SOURCE: u64 = USER_DATA + 0x40;
const DESTINATION: u64 = USER_DATA + 0x800;
/// The most instructions of a loop that the CPU executes for native code. Its
/// first accesses fill the TLB.
const FEW: u64 = 4;
/// Numbers of words without, with a partial and with only whole vectors.
const LENGTHS: [u64; 7] = [0, 1, 4, 7, 63, 200, 201];

const PTRUE_P0: u32 = 0x2518_e3e0; // ptrue p0.b
const SETFFR: u32 = 0x252c_9000;

/// Runs `program` with SVE and pointers to words in X0 and X1. The host has
/// native code for all instructions of these loops.
#[track_caller]
fn compare_loop(context: &str, program: &[u32], configure: impl Fn(&mut AArch64Cpu)) -> AArch64Cpu {
    let setup = Setup {
        features: ArmFeatures::armv9_2_base(),
        ..Setup::at(1)
    };
    let cpu = compare(context, setup, program, |cpu| {
        permit_vectors(cpu);
        cpu.set_x(0, SOURCE);
        cpu.set_x(1, DESTINATION);
        cpu.set_x(3, 0);
        configure(cpu);
    });
    assert!(!took_exception(&cpu), "{context}: exception");
    // Without SSE4.1, x86-64 has no code for accesses to one lane.
    let baseline = std::env::var_os("RAX_JIT_HOST_BASELINE");
    if baseline.is_none_or(|level| level == "sse4.2") {
        let stats = cpu.jit.stats.as_ref().unwrap();
        let slow = stats.fallback_instructions + stats.helped_instructions;
        assert!(slow <= FEW, "{context}: {slow} slow instructions");
    }
    cpu
}

fn word(cpu: &AArch64Cpu, address: u64) -> u32 {
    let mut bytes = [0; 4];
    cpu.memory.read(PHYSICAL + address, &mut bytes).unwrap();
    u32::from_le_bytes(bytes)
}

/// The words at `address` before a program runs.
fn initial_words(address: u64, length: u64) -> Vec<u32> {
    let cpu = Setup::at(1).cpu(&[], false);
    let addresses = (0..length).map(|index| address + 4 * index);
    addresses.map(|address| word(&cpu, address)).collect()
}

#[test]
fn a_loop_over_arrays_with_a_partial_last_vector_stays_in_native_code() {
    // for (i = 0; i < n; i++) y[i] += x[i];
    let program = [
        0x25a2_1fe0, // whilelo p0.s, xzr, x2
        0x5400_0100, // b.none end
        0xa543_4000, // loop: ld1w {z0.s}, p0/z, [x0, x3, lsl #2]
        0xa543_4021, // ld1w {z1.s}, p0/z, [x1, x3, lsl #2]
        0x0480_0001, // add z1.s, p0/m, z1.s, z0.s
        0xe543_4021, // st1w {z1.s}, p0, [x1, x3, lsl #2]
        0x04b0_e3e3, // incw x3
        0x25a2_1c60, // whilelo p0.s, x3, x2
        0x54ff_ff44, // b.first loop
    ];
    for length in LENGTHS {
        let context = format!("sum of {length} words");
        let cpu = compare_loop(&context, &program, |cpu| cpu.set_x(2, length));
        let (x, y) = (
            initial_words(SOURCE, length + 1),
            initial_words(DESTINATION, length + 1),
        );
        for index in 0..=length {
            let (x, y) = (x[index as usize], y[index as usize]);
            let expected = if index < length { x.wrapping_add(y) } else { y };
            let stored = word(&cpu, DESTINATION + 4 * index);
            assert_eq!(stored, expected, "{context}, word {index}");
        }
    }
}

#[test]
fn floating_point_loops_only_compute_active_elements() {
    // for (i = 0; i < n; i++) y[i] += x[i] * a;
    let program = [
        0x25a2_1fe0, // whilelo p0.s, xzr, x2
        0x5400_0100, // b.none end
        0xa543_4000, // loop: ld1w {z0.s}, p0/z, [x0, x3, lsl #2]
        0xa543_4021, // ld1w {z1.s}, p0/z, [x1, x3, lsl #2]
        0x65a2_0001, // fmla z1.s, p0/m, z0.s, z2.s
        0xe543_4021, // st1w {z1.s}, p0, [x1, x3, lsl #2]
        0x04b0_e3e3, // incw x3
        0x25a2_1c60, // whilelo p0.s, x3, x2
        0x54ff_ff44, // b.first loop
    ];
    for length in LENGTHS {
        compare_loop(&format!("product of {length} words"), &program, |cpu| {
            cpu.set_x(2, length);
            // 1.5 for the words that are active in a last vector of three, and a
            // signaling NaN.
            cpu.v[2] = 0x7fa0_0000_3fc0_0000_3fc0_0000_3fc0_0000;
        });
    }
}

#[test]
fn whole_vectors_of_small_elements_are_stored_in_native_code() {
    const INCB_X3: u32 = 0x0430_e3e3;
    const INCH_X3: u32 = 0x0470_e3e3;
    // for (i = 0; i < n; i++) y[i] = x[i];
    for (load, store, increment, name) in [
        // ld1b {z0.b}, p0/z, [x0, x3]; st1b {z0.b}, p0, [x1, x3]
        (0xa403_4000, 0xe403_4020, INCB_X3, "bytes"),
        // ld1h {z0.h}, p0/z, [x0, x3, lsl #1]; st1h {z0.h}, p0, [x1, x3, lsl #1]
        (0xa4a3_4000, 0xe4a3_4020, INCH_X3, "halfwords"),
        // ld1b {z0.h}, p0/z, [x0, x3]; st1b {z0.h}, p0, [x1, x3]
        (0xa423_4000, 0xe423_4020, INCH_X3, "bytes in halfwords"),
    ] {
        let program = [
            PTRUE_P0,
            load, // loop
            store,
            increment,
            0xeb02_007f, // cmp x3, x2
            0x54ff_ff83, // b.lo loop
        ];
        let context = format!("copy of {name}");
        let cpu = compare_loop(&context, &program, |cpu| cpu.set_x(2, 0x200));
        for (index, expected) in initial_words(SOURCE, 0x80).into_iter().enumerate() {
            let stored = word(&cpu, DESTINATION + 4 * index as u64);
            assert_eq!(stored, expected, "{context}, word {index}");
        }
    }
}

#[test]
fn a_conditional_sum_stays_in_native_code() {
    // for (i = 0; i < n; i++) if (x[i] > 0) sum += x[i];
    let program = [
        0x25b8_c000, // mov z0.s, #0
        0x25a2_1fe0, // whilelo p0.s, xzr, x2
        0x5400_00e0, // b.none end
        0xa543_4001, // loop: ld1w {z1.s}, p0/z, [x0, x3, lsl #2]
        0x2580_0031, // cmpgt p1.s, p0/z, z1.s, #0
        0x0480_0420, // add z0.s, p1/m, z0.s, z1.s
        0x04b0_e3e3, // incw x3
        0x25a2_1c60, // whilelo p0.s, x3, x2
        0x54ff_ff64, // b.first loop
        0x2598_e3e0, // end: ptrue p0.s
        0x0481_2000, // uaddv d0, p0, z0.s
    ];
    for length in LENGTHS {
        let context = format!("sum of {length} words");
        let cpu = compare_loop(&context, &program, |cpu| cpu.set_x(2, length));
        let lanes = initial_words(SOURCE, length);
        let mut sums = [0_u32; 4];
        for (index, &value) in lanes.iter().enumerate() {
            if value as i32 > 0 {
                sums[index % 4] = sums[index % 4].wrapping_add(value);
            }
        }
        let expected: u64 = sums.into_iter().map(u64::from).sum();
        assert_eq!(cpu.v[0], u128::from(expected), "{context}");
    }
}

#[test]
fn a_search_with_first_fault_loads_ends_at_the_byte() {
    // x4 = index of the first zero byte from X0 on
    let program = [
        0x2518_e3e0, // ptrue p0.b
        0x252c_9000, // setffr
        0xa403_6000, // loop: ldff1b {z0.b}, p0/z, [x0, x3]
        0x2558_f001, // rdffrs p1.b, p0/z
        0x5400_00a2, // b.nlast partial
        0x2403_a402, // cmpeq p2.b, p1/z, z0.b, z3.b
        0x252c_8823, // incp x3, p1.b
        0x54ff_ff60, // b.none loop
        0x1400_0005, // b end
        0x252c_9000, // partial: setffr
        0x2403_a402, // cmpeq p2.b, p1/z, z0.b, z3.b
        0x252c_8823, // incp x3, p1.b
        0x54ff_fec0, // b.none loop
        0x2590_4442, // end: brkb p2.b, p1/z, p2.b
        0x252c_8844, // incp x4, p2.b
    ];
    // The last start leaves 40 bytes of the page.
    let end = USER_DATA + 0x1000;
    for (start, zero) in [
        (SOURCE, SOURCE),
        (SOURCE, SOURCE + 5),
        (SOURCE, SOURCE + 0x300),
        (end - 40, end - 1),
    ] {
        let context = format!("search from {start:#x} to {zero:#x}");
        let cpu = compare_loop(&context, &program, |cpu| {
            for address in start..zero {
                cpu.memory.write_u8(PHYSICAL + address, 0x55).unwrap();
            }
            cpu.memory.write_u8(PHYSICAL + zero, 0).unwrap();
            cpu.set_x(0, start);
            cpu.set_x(4, 0);
            cpu.v[3] = 0;
        });
        let vector = (zero - start) / 16 * 16;
        assert_eq!(cpu.get_x(4), zero - start - vector, "{context}");
    }
}

#[test]
fn stores_to_code_change_the_next_instructions() {
    const ADD_X5_1: u128 = 0x9100_04a5;
    let setup = Setup {
        features: ArmFeatures::armv9_2_base(),
        ..Setup::at(1)
    };
    let every_lane = |lane: u128| lane | lane << 32 | lane << 64 | lane << 96;
    let offsets = 0xc_0000_0008_0000_0004_0000_0000;
    for (store, words) in [
        (0xe540_e020, 4), // st1w {z0.s}, p0, [x1]
        (0xe510_e020, 4), // stnt1w {z0.s}, p0, [x1]
        (0xe530_e020, 8), // st2w {z0.s, z1.s}, p0, [x1]
        (0xe580_4020, 4), // str z0, [x1]
        (0xe543_8020, 4), // st1w {z0.s}, p0, [x1, z3.s, uxtw]
        (0xe560_a080, 4), // st1w {z0.s}, p0, [z4.s]
        (0xe55f_2080, 4), // stnt1w {z0.s}, p0, [z4.s]
    ] {
        let mut program = vec![PTRUE_P0, store];
        let changed = 4 * program.len() as u64;
        program.extend([NOP; 8]);
        program.extend([0xf100_075a, 0x54ff_fec1]); // subs x26, x26, #1; b.ne store
        let context = format!("{store:#010x}");
        let cpu = compare(&context, setup, &program, |cpu| {
            permit_vectors(cpu);
            let code = (PHYSICAL + CODE) | PAGE | READ_WRITE;
            map_page(cpu.memory.as_mut(), UNMAPPED, code);
            cpu.set_x(1, UNMAPPED + changed);
            cpu.set_x(5, 0);
            cpu.set_x(26, 3);
            cpu.v[0] = every_lane(ADD_X5_1);
            cpu.v[1] = every_lane(ADD_X5_1);
            cpu.v[3] = offsets;
            cpu.v[4] = every_lane(u128::from(UNMAPPED + changed)) + offsets;
        });
        assert!(!took_exception(&cpu), "{context}: exception");
        assert_eq!(cpu.get_x(5), 3 * words, "{context}");
    }
}

#[test]
fn elements_can_be_in_two_pages() {
    const PAGES: [(u64, u64); 2] = [(UNMAPPED, STACK), (UNMAPPED + 0x1000, USER_DATA)];
    const ADDRESS: u64 = UNMAPPED + 0xffc;
    let physical = |index: u64| {
        let address = ADDRESS + index;
        let (page, target) = PAGES[usize::from(address >= PAGES[1].0)];
        PHYSICAL + target + address - page
    };
    let setup = Setup {
        features: ArmFeatures::armv9_2_base(),
        ..Setup::at(1)
    };
    let run = |access: u32| {
        let context = format!("{access:#010x}");
        let program = [PTRUE_P0, SETFFR, access, access];
        let cpu = compare(&context, setup, &program, |cpu| {
            permit_vectors(cpu);
            for (page, target) in PAGES {
                let descriptor = (PHYSICAL + target) | PAGE | READ_WRITE;
                map_page(cpu.memory.as_mut(), page, descriptor);
            }
            cpu.set_x(0, ADDRESS);
            cpu.set_x(3, 0);
            cpu.v[1] = 0x1f1e_1d1c_1b1a_1918_1716_1514_1312_1110;
            cpu.v[3] = 8 << 64;
        });
        assert!(!took_exception(&cpu), "{context}: exception");
        let mut bytes = [0; 16];
        for (index, byte) in bytes.iter_mut().enumerate() {
            *byte = cpu.memory.read_u8(physical(index as u64)).unwrap();
        }
        assert_eq!(cpu.v[1], u128::from_le_bytes(bytes), "{context}");
    };
    for access in [
        0xa5e0_a001, // ld1d {z1.d}, p0/z, [x0]
        0xa5e3_6001, // ldff1d {z1.d}, p0/z, [x0, x3, lsl #3]
        0xc5c3_c001, // ld1d {z1.d}, p0/z, [x0, z3.d]
        0x8580_4001, // ldr z1, [x0]
        0xe5e0_e001, // st1d {z1.d}, p0, [x0]
        0xe583_a001, // st1d {z1.d}, p0, [x0, z3.d]
        0xe580_4001, // str z1, [x0]
    ] {
        run(access);
    }
}
