//! Accesses of native code that share a host address: accesses near one base
//! register, accesses to the page that a base register used last, and accesses
//! to two pages in the fast TLB.

use super::encodings::run_region;
use super::*;
use crate::aarch64::jit::tests::walker::Random;

/// Programs per run, unless `RAX_A64_JIT_PROGRAMS` is set.
const PROGRAMS: u64 = 600;
/// X1 to X8 hold data addresses.
const BASES: u32 = 8;
/// X10 to X17 hold data.
const FIRST_DATA: u32 = 10;
const COUNTER: u8 = 26;

const LOAD_X3_X2: u32 = 0xf940_0043; // ldr x3, [x2]
const STORE_X3_X2: u32 = 0xf900_0043; // str x3, [x2]
const LOAD_X3_X4: u32 = 0xf940_0083; // ldr x3, [x4]
const STORE_X3_X4: u32 = 0xf900_0083; // str x3, [x4]
const MOV_X1_X6: u32 = 0xaa06_03e1; // mov x1, x6
const SUBS_X26: u32 = 0xf100_075a; // subs x26, x26, #1
const TLBI_VMALLE1: u32 = 0xd508_871f;
const DSB: u32 = 0xd503_3b9f; // dsb ish
const ISB: u32 = 0xd503_3fdf;

fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |value| value.parse().unwrap())
}

fn permit_vectors(cpu: &mut AArch64Cpu) {
    cpu.sysregs.el1.cpacr |= 3 << 20;
}

fn fallback_instructions(cpu: &AArch64Cpu) -> u64 {
    cpu.jit.stats.as_ref().unwrap().fallback_instructions
}

/// `b.ne` over `distance` words.
fn branch_if_not_equal(distance: i32) -> u32 {
    0x5400_0001 | (distance as u32 & 0x7_ffff) << 5
}

/// The words of LD1 to LD4 and ST1 to ST4 of whole registers from V30 on, at
/// `[x1]`, with post-index `#length` and with post-index `x7`.
fn structures() -> Vec<(u32, u64)> {
    let mut words = Vec::new();
    for (opcode, registers) in [(0, 4), (2, 4), (4, 3), (6, 3), (7, 1), (8, 2), (10, 2)] {
        for size in 0..4 {
            for full in [0, 1] {
                let interleaved = matches!(opcode, 0 | 4 | 8);
                if interleaved && size == 3 && full == 0 {
                    continue;
                }
                for form in [0, 0x9f << 16, 0x87 << 16] {
                    for load in [0, 1 << 22] {
                        let fields = full << 30 | opcode << 12 | size << 10;
                        let word = 0x0c00_003e | fields | form | load;
                        words.push((word, registers * (8 << full)));
                    }
                }
            }
        }
    }
    words
}

#[test]
fn a_load_that_replaces_its_base_has_no_writeback() {
    for (word, offset, name) in [
        (0xf840_8421, 0, "ldr x1, [x1], #8"),
        (0xf85f_8c21, -8_i64, "ldr x1, [x1, #-8]!"),
        (0x3840_1421, 0, "ldrb w1, [x1], #1"),
        (0xb880_4c21, 4, "ldrsw x1, [x1, #4]!"),
        (0xa8c1_0821, 0, "ldp x1, x2, [x1], #16"),
        (0xa9c1_0422, 16, "ldp x2, x1, [x1, #16]!"),
        (0x68c1_0821, 0, "ldpsw x1, x2, [x1], #8"),
    ] {
        let program = [LOAD_X3_X4, word, ADD_X0_1];
        let address = USER_DATA + 0x100;
        let cpu = compare(name, Setup::at(1), &program, |cpu| {
            cpu.set_x(1, address);
            cpu.set_x(4, address.wrapping_add_signed(offset));
        });
        assert!(!took_exception(&cpu), "{name}: exception");
        assert_ne!(cpu.get_x(1) >> 12, address >> 12, "{name}: X1");
        assert_eq!(native_instructions(&cpu), 3, "{name}: native");
        assert_eq!(fallback_instructions(&cpu), 0, "{name}: interpreted");
    }
}

#[test]
fn structures_across_two_pages_are_not_interpreted_again() {
    for (word, length) in structures() {
        // The first of two rounds makes the page of the code readable, if the runtime
        // needs the instruction for the access.
        let program = [
            LOAD_X3_X2,
            STORE_X3_X2,
            LOAD_X3_X4,
            STORE_X3_X4,
            MOV_X1_X6,
            word,
            MOV_X1_X6,
            word,
        ];
        for offset in [1, length / 2, length - 1] {
            let context = format!("{word:#010x} {offset} bytes before the end of a page");
            let cpu = compare(&context, Setup::at(1), &program, |cpu| {
                permit_vectors(cpu);
                cpu.set_x(2, STACK);
                cpu.set_x(4, OTHER_DATA);
                cpu.set_x(6, OTHER_DATA - offset);
                cpu.set_x(7, 0x123);
            });
            assert!(!took_exception(&cpu), "{context}: exception");
            let interpreted = fallback_instructions(&cpu);
            assert!(interpreted <= 1, "{context}: {interpreted} interpreted");
        }
    }
}

#[test]
fn structures_fault_in_the_page_without_permission() {
    for (word, length) in structures() {
        for (second, el) in [(KERNEL_DATA, 0), (UNMAPPED - 0x1000, 1)] {
            let first = second - 0x1000;
            let program = [LOAD_X3_X2, MOV_X1_X6, word, word];
            let context = format!("{word:#010x} to page {second:#x}");
            let cpu = compare(&context, Setup::at(el), &program, |cpu| {
                permit_vectors(cpu);
                cpu.set_x(2, first);
                cpu.set_x(6, second - length / 2);
            });
            assert!(took_exception(&cpu), "{context}: no exception");
        }
    }
}

/// `STZ2G X0` with every index form and `offset` in bytes, from the base `rn`.
/// Returns the word with the bytes from its base to its address.
fn two_zeroed_granules(rn: u32, offset: i64) -> [(u32, i64); 3] {
    const POST_INDEX: u32 = 1;
    let field = (offset / 16) as u32 & 0x1ff;
    [POST_INDEX, 2, 3].map(|mode| {
        let word = 0xd9e0_0000 | field << 12 | mode << 10 | rn << 5;
        (word, if mode == POST_INDEX { 0 } else { offset })
    })
}

#[test]
fn stz2g_zeroes_no_granule_before_the_instruction_is_attempted() {
    const SP: u32 = 31;
    for (second, el, permitted) in [
        (KERNEL_DATA, 1, true),
        (KERNEL_DATA, 0, false),
        (USER_READ_ONLY, 1, false),
        (OTHER_DATA, 0, true),
        (VECTORS, 1, false),
    ] {
        let words = [1, SP].into_iter().flat_map(|rn| {
            [-4096, -16, 16, 4080]
                .into_iter()
                .flat_map(move |offset| two_zeroed_granules(rn, offset))
        });
        for (word, displacement) in words {
            let context = format!("{word:#010x} at EL{el} to {second:#x}");
            // Native code already stores to the first page.
            let program = [STORE_X3_X2, word, ADD_X0_1];
            let address = second - 16;
            let configure = |cpu: &mut AArch64Cpu| {
                let base = address.wrapping_add_signed(-displacement);
                cpu.set_x(2, second - 0x100);
                cpu.set_x(1, base);
                cpu.set_current_sp(base);
            };
            let [mut native, mut direct] = [true, false].map(|jit| {
                let mut cpu = Setup::at(el).cpu(&program, jit);
                configure(&mut cpu);
                cpu
            });
            compile_here(&mut native);
            let attempts = run_region(&mut native);
            assert!(attempts > 0, "{context}: no region");
            for _ in 0..attempts {
                direct.step_system().unwrap();
            }
            assert_same_state(&native, &direct, &context);

            let cpu = compare(&context, Setup::at(el), &program, configure);
            assert_eq!(took_exception(&cpu), !permitted, "{context}: exception");
            let mut data = [1; 32];
            if permitted {
                cpu.memory.read(PHYSICAL + address, &mut data).unwrap();
                assert_eq!(data, [0; 32], "{context}: data");
            }
        }
    }
}

/// An access to one of the first registers, whose address is near a base.
fn access(random: &mut Random) -> u32 {
    let base = 1 + random.below(u64::from(BASES)) as u32;
    let data = FIRST_DATA + random.below(8) as u32;
    let other = FIRST_DATA + (data - FIRST_DATA + 1 + random.below(7) as u32) % 8;
    let vector = random.below(4) as u32;
    let operands = base << 5 | data;
    let vectors = base << 5 | vector;
    let load = random.below(2) as u32;
    let size = random.below(4) as u32;
    let small = random.below(12) as u32;
    let signed = |random: &mut Random, bits: u32| {
        let value = random.below(24) as i32 - 12;
        value as u32 & ((1 << bits) - 1)
    };
    match random.below(16) {
        // Unsigned scaled and signed unscaled offsets, general registers.
        0..=4 => 0x3900_0000 | size << 30 | load << 22 | small << 10 | operands,
        5 | 6 => 0x3800_0000 | size << 30 | load << 22 | signed(random, 9) << 12 | operands,
        // LDRSB to LDRSW with a 64-bit result.
        7 => 0x3980_0000 | size.min(2) << 30 | small << 10 | operands,
        // Pairs, without and with writeback.
        8 | 9 => {
            let form = random.pick(&[0x2900_0000, 0x2900_0000, 0x2880_0000, 0x2980_0000]);
            let wide = random.below(2) as u32;
            let offset = signed(random, 7);
            form | wide << 31 | load << 22 | offset << 15 | other << 10 | operands
        }
        // Post- and pre-index.
        10 => {
            let form = random.pick(&[0x3800_0400, 0x3800_0c00]);
            form | size << 30 | load << 22 | signed(random, 9) << 12 | operands
        }
        // B to D, and Q registers.
        11 => 0x3d00_0000 | size << 30 | load << 22 | small << 10 | vectors,
        12 | 13 => 0x3d80_0000 | load << 22 | small << 10 | vectors,
        // Pairs of Q registers.
        14 => {
            let offset = signed(random, 7);
            let second = (vector + 1) % 4;
            0xad00_0000 | load << 22 | offset << 15 | second << 10 | vectors
        }
        // Structures, without and with post-index.
        _ => {
            let words = structures();
            let (word, _) = random.pick(&words);
            let index = if word & 1 << 23 != 0 { 31 << 16 } else { 0 };
            word & !(0x1f << 16 | 0x3ff) | index | vectors
        }
    }
}

fn instruction(random: &mut Random) -> u32 {
    let base = 1 + random.below(u64::from(BASES)) as u32;
    let other = 1 + random.below(u64::from(BASES)) as u32;
    match random.below(24) {
        // add or sub xB, xC, #imm
        0 => 0x9100_0000 | (random.below(48) as u32) << 10 | other << 5 | base,
        1 => 0xd100_0000 | (random.below(48) as u32) << 10 | other << 5 | base,
        // mov xB, xC
        2 => 0xaa00_03e0 | other << 16 | base,
        // Something else than an access, which may be a call to the CPU.
        3 => random.pick(&[ISB, DSB, TLBI_VMALLE1, 0xd538_d089, 0x4e28_4820]),
        // Skip up to three instructions if a bit of the data is set.
        4 => {
            let bit = random.below(32) as u32;
            let distance = 1 + random.below(4) as u32;
            0x3700_0000 | bit << 19 | distance << 5 | FIRST_DATA + random.below(8) as u32
        }
        // ldr xB, [xB, #8], which mostly faults later.
        5 if random.below(12) == 0 => 0xf940_0400 | base << 5 | base,
        _ => access(random),
    }
}

/// A CPU at `el` whose base registers are near the borders of pages.
fn configure(cpu: &mut AArch64Cpu, seed: u64) {
    let random = &mut Random(seed);
    permit_vectors(cpu);
    let unit = random.pick(&[1, 4, 8, 16, 16]);
    for index in 1..=BASES as u8 {
        let border = random.pick(&[STACK, STACK, OTHER_DATA, OTHER_DATA, USER_DATA, KERNEL_DATA]);
        let offset = random.below(512 / unit) * unit;
        cpu.set_x(index, border + offset - 256);
    }
    cpu.set_x(COUNTER, 2 + random.below(4));
}

fn run(program: &[u32], el: u8, seed: u64, jit: bool) -> AArch64Cpu {
    let mut cpu = Setup::at(el).cpu(program, jit);
    configure(&mut cpu, seed);
    let end = CODE + 4 * program.len() as u64;
    run_until(&mut cpu, end, "generated program");
    cpu
}

/// The CPU that ran native code, if it ends in the state of the interpreter.
fn run_both(program: &[u32], el: u8, seed: u64) -> Option<AArch64Cpu> {
    let native = run(program, el, seed, true);
    let direct = run(program, el, seed, false);
    let registers = |cpu: &AArch64Cpu| (cpu.get_pc(), cpu.x, cpu.v, cpu.instruction_count());
    let faults = |cpu: &AArch64Cpu| {
        let el1 = &cpu.sysregs.el1;
        (el1.elr, el1.esr, el1.far, el1.spsr)
    };
    let memory = |cpu: &AArch64Cpu| {
        let mut bytes = vec![0; MAPPED_END as usize];
        cpu.memory.read(PHYSICAL, &mut bytes).unwrap();
        bytes
    };
    let same = registers(&native) == registers(&direct)
        && faults(&native) == faults(&direct)
        && memory(&native) == memory(&direct);
    same.then_some(native)
}

#[test]
fn accesses_near_common_bases_have_the_results_of_the_interpreter() {
    let random = &mut Random(setting("RAX_A64_JIT_SWEEP_SEED", 0));
    let programs = setting("RAX_A64_JIT_PROGRAMS", PROGRAMS);
    let mut completed = 0;
    for number in 0..programs {
        let length = 3 + random.below(40) as usize;
        let mut program: Vec<u32> = (0..length).map(|_| instruction(random)).collect();
        // The last branches stay inside the loop.
        program.extend([NOP, NOP, NOP, SUBS_X26]);
        program.push(branch_if_not_equal(-(program.len() as i32)));
        let el = random.below(4).min(1) as u8;
        let seed = random.next();
        if let Some(native) = run_both(&program, el, seed) {
            let without_faults = !took_exception(&native) && native_instructions(&native) > 0;
            completed += u64::from(without_faults);
            continue;
        }
        for index in 0..length {
            let word = std::mem::replace(&mut program[index], NOP);
            if run_both(&program, el, seed).is_some() {
                program[index] = word;
            }
        }
        let context = format!("program {number} at EL{el}, seed {seed:#x}: {program:08x?}");
        compare(&context, Setup::at(el), &program, |cpu| {
            configure(cpu, seed)
        });
        panic!("{context}: not deterministic");
    }
    // The others end with a fault.
    assert!(completed * 8 > programs, "{completed} of {programs}");
}

#[test]
fn an_address_is_translated_again_after_its_page_changed() {
    // Two accesses with one base, a new descriptor for the page, two more.
    let program = [
        0xf940_0029, // ldr x9, [x1]
        0xf940_042a, // ldr x10, [x1, #8]
        0xf900_00a4, // str x4, [x5]
        DSB,
        TLBI_VMALLE1,
        DSB,
        ISB,
        0xf940_002b, // ldr x11, [x1]
        0xf940_042c, // ldr x12, [x1, #8]
        0xf900_0029, // str x9, [x1]
        0xf900_042a, // str x10, [x1, #8]
    ];
    for (descriptor, faults) in [
        ((PHYSICAL + USER_DATA) | PAGE | READ_WRITE, false),
        ((PHYSICAL + USER_DATA) | PAGE | READ_ONLY, true),
        (0, true),
    ] {
        let context = format!("descriptor {descriptor:#x}");
        let cpu = compare(&context, Setup::at(1), &program, |cpu| {
            let table = LEVEL3_TABLE | PAGE | KERNEL_READ_WRITE;
            map_page(cpu.memory.as_mut(), UNMAPPED, table);
            cpu.set_x(1, OTHER_DATA + 0x10);
            cpu.set_x(4, descriptor);
            cpu.set_x(5, UNMAPPED + (OTHER_DATA >> 12) * 8);
        });
        assert_eq!(took_exception(&cpu), faults, "{context}: exception");
        assert!(native_instructions(&cpu) > 0, "{context}: interpreted");
    }
}

/// The tag of an empty entry is the address of the last byte.
#[test]
fn an_empty_entry_is_not_the_last_page() {
    for (word, offset) in [
        (0x3940_0020, 0),  // ldrb w0, [x1]
        (0x7940_0020, 0),  // ldrh w0, [x1]
        (0xb940_0020, 0),  // ldr w0, [x1]
        (0xf940_0020, 0),  // ldr x0, [x1]
        (0xf940_0420, 8),  // ldr x0, [x1, #8]
        (0xa940_0c20, 0),  // ldp x0, x3, [x1]
        (0xa941_0c20, 16), // ldp x0, x3, [x1, #16]
        (0x3dc0_0020, 0),  // ldr q0, [x1]
        (0x3900_0020, 0),  // strb w0, [x1]
        (0xf900_0020, 0),  // str x0, [x1]
        (0xad00_0420, 0),  // stp q0, q1, [x1]
    ] {
        // An address behind the end is one of the lower half, which is mapped.
        for distance in offset + 1..=40_u64 {
            let address = distance.wrapping_neg();
            for program in [&[word][..], &[LOAD_X3_X2, STORE_X3_X2, word], &[word, word]] {
                let context = format!("{word:#010x} at {address:#x} after {}", program.len());
                let cpu = compare(&context, Setup::at(1), program, |cpu| {
                    permit_vectors(cpu);
                    cpu.set_x(1, address);
                    cpu.set_x(2, STACK);
                });
                assert!(took_exception(&cpu), "{context}: no exception");
            }
        }
    }
}

#[test]
fn el0_does_not_use_the_recent_pages_of_el1() {
    // The base register is the same before and after the exception return.
    let program = [
        0xf940_0029, // ldr x9, [x1]
        0xf900_0429, // str x9, [x1, #8]
        0xf940_002a, // ldr x10, [x1]
        0xd518_4022, // msr elr_el1, x2
        0xd518_4003, // msr spsr_el1, x3
        0xd69f_03e0, // eret
        0xf940_002b, // ldr x11, [x1]
        0xf900_0829, // str x9, [x1, #16]
        0xf940_0c2c, // ldr x12, [x1, #24]
    ];
    for (page, permitted) in [(OTHER_DATA, true), (KERNEL_DATA, false)] {
        let context = format!("page {page:#x}");
        let cpu = compare(&context, Setup::at(1), &program, |cpu| {
            cpu.set_x(1, page);
            cpu.set_x(2, CODE + 0x18);
            cpu.set_x(3, 0x3c0); // EL0 with interrupts masked
        });
        assert_eq!(took_exception(&cpu), !permitted, "{context}: exception");
        if !permitted {
            assert_eq!(exception_class(&cpu), EC_DATA_ABORT_LOWER, "{context}");
        }
    }
}

#[test]
fn a_store_to_the_page_used_last_finds_code_compiled_since() {
    // The first call compiles `TARGET` after a store to its page through the
    // same base register, and the second store replaces its first instruction.
    let program = [
        0xf900_0423, // str x3, [x1, #8]
        0xf900_0823, // str x3, [x1, #16]
        BLR_X6,
        BLR_X6,
        0xb900_0025, // str w5, [x1]
        DSB,
        0xd50b_7522, // ic ivau, x2
        DSB,
        ISB,
        BLR_X6,
        BLR_X6,
    ];
    let context = "code of the page used last";
    let cpu = compare(context, Setup::at(1), &program, |cpu| {
        cpu.set_x(1, ALIAS);
        cpu.set_x(2, TARGET);
        cpu.set_x(3, u64::from(NOP) << 32 | u64::from(NOP));
        cpu.set_x(5, u64::from(ADD_X0_16));
        cpu.set_x(6, TARGET);
    });
    assert_eq!(cpu.get_x(0), 2 + 2 * 16);
    assert!(native_instructions(&cpu) > 0);
}

/// `DC ZVA` of an AArch64 host clears the aligned block around a host address.
/// That is the block of the guest only if the host page is aligned like the page
/// of the guest.
#[test]
fn block_clears_reach_the_same_bytes_in_misaligned_host_pages() {
    let program = [
        0xd50b_7421, // loop: dc zva, x1
        0xd920_0066, // stzgm x6, [x3]
        0xf900_0022, // str x2, [x1]
        0xf940_0064, // ldr x4, [x3]
        SUBS_X26,
        branch_if_not_equal(-5),
    ];
    const ROUNDS: u64 = 8;
    let mut setup = Setup::at(1);
    setup.features = ArmFeatures::armv8_5_base() | ArmFeatures::MTE2;
    // How far the host pages begin behind an aligned address.
    for distance in [0, 1, 16, 48, 64, 0x800] {
        let context = format!("{distance} bytes behind an aligned address");
        let cpu = compare(&context, setup, &program, |cpu| {
            // The RAM begins with the end of a page.
            let base = (0x1000 - distance) & 0xfff;
            let mut bytes = vec![0; RAM_BYTES - base as usize];
            cpu.memory.read(base, &mut bytes).unwrap();
            cpu.memory = Box::new(FlatMemory::with_data(base, bytes));
            let host = cpu.memory.jit_ram_page_host_ptr(PHYSICAL, true).unwrap();
            assert_eq!(host.addr() as u64 & 0xfff, distance, "{context}");
            cpu.set_x(1, USER_DATA + 0x238);
            cpu.set_x(3, OTHER_DATA + 0x100);
            cpu.set_x(COUNTER, ROUNDS);
        });
        assert!(!took_exception(&cpu), "{context}");
        if distance == 0 {
            let native = native_instructions(&cpu);
            assert!(native > 4 * ROUNDS, "{native} native instructions");
        }
    }
}
