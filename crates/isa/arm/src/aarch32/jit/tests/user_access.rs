//! Tests of LDRT, STRT and their relatives, which have the permissions of User
//! mode in every mode.

use std::time::Instant;

use super::devices::{PROGRAM, kernel, repeat};
use super::differential::{Random, check, interpret, profiles};
use super::env::{DEVICE, RAM_SIZE, TestEnv};
use super::sync::v7;
use crate::aarch32::cpu::ProcessorMode;
use crate::aarch32::jit::{PAGE_SIZE, RegionJit};

const DATA: u32 = 0x3000;
/// A page that User mode cannot access.
const PRIVILEGED: u32 = 0x4000;
/// The last page of RAM can only be read.
const READ_ONLY: u32 = RAM_SIZE - PAGE_SIZE as u32;

/// An address that a program uses as a base.
fn base(random: &mut Random) -> u32 {
    let near = random.below(16) * 4;
    match random.below(9) {
        0..=2 => DATA + near,
        3..=5 => PRIVILEGED + near,
        // Some accesses reach the other page.
        6 => PRIVILEGED - near,
        7 => READ_ONLY + near,
        _ => DEVICE + 0x40 + near,
    }
}

fn program(env: &mut TestEnv, random: &mut Random) {
    env.memory.privileged_pages.insert(PRIVILEGED);
    if random.one_in(4) {
        env.memory.privileged_pages.insert(DEVICE);
    }
    let modes = [
        ProcessorMode::Supervisor,
        ProcessorMode::Supervisor,
        ProcessorMode::Irq,
        ProcessorMode::System,
    ];
    env.set_mode(random.pick(&modes));
    env.cpu.regs[..4].fill_with(|| base(random));
}

/// An instruction that accesses memory through R0 to R3 and transfers R4 to
/// R11, or that moves one base to another.
fn a32_word(random: &mut Random) -> u32 {
    let base = random.below(4) << 16;
    let transfer = (4 + random.below(8)) << 12;
    let direction = random.below(2) << 23;
    let unaligned = if random.one_in(8) { random.below(4) } else { 0 };
    let offset = random.below(3) * 4 + unaligned;
    let halves = (offset & 0xf0) << 4 | offset & 0xf;
    let fields = 0xe000_0000 | base | transfer;
    let as_user = fields | direction;
    match random.below(16) {
        0 | 1 => as_user | 0x0430_0000 | offset, // ldrt
        2 | 3 => as_user | 0x0420_0000 | offset, // strt
        4 => as_user | 0x0470_0000 | offset,     // ldrbt
        5 => as_user | 0x0460_0000 | offset,     // strbt
        6 => as_user | 0x0070_00b0 | halves,     // ldrht
        7 => as_user | 0x0060_00b0 | halves,     // strht
        8 => as_user | 0x0070_00d0 | halves,     // ldrsbt
        9 => as_user | 0x0070_00f0 | halves,     // ldrsht
        10 => fields | 0x0590_0000 | offset,     // ldr
        11 => fields | 0x0580_0000 | offset,     // str
        12 => fields | 0x05d0_0000 | offset,     // ldrb
        13 => fields | 0x05c0_0000 | offset,     // strb
        14 => 0xe1a0_0000 | random.below(4) << 12 | random.below(4), // mov
        // ldrt with the register R12 as the offset, which can be anywhere.
        _ => fields | 0x06b0_0000 | 12,
    }
}

#[test]
fn random_a32_programs_access_memory_as_user_mode() {
    const SEED: u64 = 0x7a32;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let (mut accesses, mut native) = (0, 0);
    for case in 0..3_000 {
        let profile = random.pick(&profiles());
        let mut env = kernel(profile, &mut random);
        program(&mut env, &mut random);
        env.shared = random.one_in(4);
        let body: Vec<u32> = (0..12).map(|_| a32_word(&mut random)).collect();
        repeat(&mut env, &body);
        let budget = 1 + random.below(300);
        let stats = check(&env, budget, &|| {
            format!("case {case}: {:?} {body:#010x?}", profile.isa)
        });
        accesses += stats.accesses;
        native += stats.native_instructions;
    }
    println!("{native} native instructions and {accesses} accesses of devices or with faults");
    assert!(accesses > 50_000 && native > 200_000);
}

/// The two halfwords of an instruction.
fn t32_halfwords(random: &mut Random) -> [u16; 2] {
    let base = random.below(4) as u16;
    let register = (4 + random.below(8) as u16) << 12;
    let unaligned = if random.one_in(8) { random.below(4) } else { 0 };
    let offset = (random.below(8) * 4 + unaligned) as u16;
    let as_user = |opcode: u16| [opcode | base, register | 0x0e00 | offset];
    let ordinary = |opcode: u16| [opcode | base, register | offset];
    match random.below(14) {
        0 | 1 => as_user(0xf850), // ldrt
        2 | 3 => as_user(0xf840), // strt
        4 => as_user(0xf810),     // ldrbt
        5 => as_user(0xf800),     // strbt
        6 => as_user(0xf830),     // ldrht
        7 => as_user(0xf820),     // strht
        8 => as_user(0xf910),     // ldrsbt
        9 => as_user(0xf930),     // ldrsht
        10 => ordinary(0xf8d0),   // ldr
        11 => ordinary(0xf8c0),   // str
        // The encoding of LDRT with the PC as the base is a literal load.
        12 => [0xf85f, register | 0x0e00 | offset],
        _ => [
            0xea4f,
            (random.below(4) << 8 | random.below(4)) as u16, // mov
        ],
    }
}

/// Lets the CPU repeat the T32 code `body`, which it finds at `start`.
fn repeat_t32(env: &mut TestEnv, start: u32, body: &[u16]) {
    let mut code = body.to_vec();
    let back = (code.len() as u16 + 4).wrapping_neg() & 0xff;
    // subs.w r12, r12, #1; bne; b .
    code.extend([0xf1bc, 0x0c01, 0xd100 | back, 0xe7fe]);
    env.load_halfwords(start, &code);
    env.cpu.cpsr.t = true;
    env.cpu.regs[12] = 1000;
    env.cpu.regs[15] = start;
}

#[test]
fn random_t32_programs_access_memory_as_user_mode() {
    const SEED: u64 = 0x7732;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let (mut accesses, mut native) = (0, 0);
    for case in 0..3_000 {
        let profile = random.pick(&profiles()[..2]);
        let mut env = kernel(profile, &mut random);
        program(&mut env, &mut random);
        if random.one_in(2) {
            env.memory.privileged_pages.insert(0);
        }
        let code: Vec<u16> = (0..12).flat_map(|_| t32_halfwords(&mut random)).collect();
        // The literals are in front of the program.
        repeat_t32(&mut env, PROGRAM + 0x100, &code);
        let budget = 1 + random.below(300);
        let stats = check(&env, budget, &|| {
            format!("case {case}: {:?} {code:#06x?}", profile.isa)
        });
        accesses += stats.accesses;
        native += stats.native_instructions;
    }
    println!("{native} native instructions and {accesses} accesses of devices or with faults");
    assert!(accesses > 50_000 && native > 200_000);
}

/// A post-indexed access that moves its base by zero bytes, as LDRT often
/// does, leaves the base alone. LDRD can load the base, too, which is
/// UNPREDICTABLE. The interpreter writes the address back last.
#[test]
fn a_pair_that_loads_its_base_keeps_the_address_there() {
    // ldrd r4, r5, [r0] with an offset of zero, which is subtracted, added,
    // and added before the access.
    let a32 = [0xe040_40d0, 0xe0c0_40d0, 0xe1e0_40d0];
    let t32 = [0xe870_4500, 0xe8f0_4500, 0xe9f0_4500];
    for profile in profiles().into_iter().take(4) {
        for is_thumb in [false, true] {
            if is_thumb && !profile.has_thumb2() {
                continue;
            }
            for word in if is_thumb { t32 } else { a32 } {
                for base in [4, 5, 6] {
                    let mut env = kernel(profile, &mut Random::new(0x7d));
                    env.cpu.regs[0] = DATA;
                    let load = word | base << 16;
                    if is_thumb {
                        // mov.w base, r0; the load; add.w r7, r7, r4;
                        // add.w r7, r7, r5
                        let words = [0xea4f_0000 | base << 8, load, 0xeb07_0704, 0xeb07_0705];
                        let halves = words.map(|word| [(word >> 16) as u16, word as u16]);
                        repeat_t32(&mut env, PROGRAM, halves.as_flattened());
                    } else {
                        let start = 0xe1a0_0000 | base << 12; // mov base, r0
                        // add r7, r7, r4; add r7, r7, r5
                        repeat(&mut env, &[start, load, 0xe087_7004, 0xe087_7005]);
                    }
                    check(&env, 200, &|| format!("{:?} {load:#010x}", profile.isa));
                }
            }
        }
    }
}

/// Copies between a page of User mode and one of the kernel.
const COPIES: [[u32; 2]; 2] = [
    // ldrt r4, [r0], #4 and str r4, [r1], #4
    [0xe4b0_4004, 0xe481_4004],
    // ldr r4, [r1], #4 and strt r4, [r0], #4
    [0xe491_4004, 0xe4a0_4004],
];

/// A kernel that repeats a copy of 128 words.
fn copying(copy: [u32; 2]) -> TestEnv {
    let mut env = kernel(v7(), &mut Random::new(0x7c));
    env.set_mode(ProcessorMode::Supervisor);
    env.cpu.cpsr.e = false;
    env.memory.privileged_pages.insert(PRIVILEGED);
    env.cpu.regs[2] = DATA;
    env.cpu.regs[3] = PRIVILEGED;
    let mut body = vec![0xe1a0_0002, 0xe1a0_1003]; // mov r0, r2; mov r1, r3
    body.extend([copy; 128].as_flattened());
    repeat(&mut env, &body);
    env
}

#[test]
fn copies_from_and_to_user_memory_are_native() {
    // Two moves, the copy, a subtraction and a branch.
    const ROUND: u32 = 2 + 256 + 2;
    for copy in COPIES {
        let env = copying(copy);
        let stats = check(&env, 80 * ROUND, &|| format!("{copy:#010x?}"));
        let outside = stats.callouts + stats.accesses + stats.system + stats.exceptions;
        assert_eq!(outside, 0, "{stats:?}");
        assert_eq!(stats.interpreted_instructions, 0, "{stats:?}");
        // One page each.
        assert_eq!(stats.fills, 2, "{stats:?}");
    }
}

/// Each access that User mode may not make faults, and an ordinary access to
/// the same address does not.
#[test]
fn a_privileged_page_refuses_only_the_accesses_as_user_mode() {
    let accesses = [
        (0xe4b0_4000, 1), // ldrt r4, [r0], #0
        (0xe4a0_4000, 1), // strt r4, [r0], #0
        (0xe590_5000, 0), // ldr r5, [r0]
        (0xe580_5004, 0), // str r5, [r0, #4]
    ];
    for profile in profiles() {
        for (word, faults) in accesses {
            let mut env = kernel(profile, &mut Random::new(0x7f));
            env.set_mode(ProcessorMode::Supervisor);
            env.memory.privileged_pages.insert(PRIVILEGED);
            env.cpu.regs[0] = PRIVILEGED;
            // The other accesses fill the translations of the page.
            repeat(&mut env, &[0xe590_6008, 0xe580_600c, word]);
            let label = || format!("{:?} {word:#010x}", profile.isa);
            // The handler has one instruction.
            let rounds = 40;
            let stats = check(&env, rounds * (5 + faults), &label);
            assert_eq!(stats.accesses, u64::from(rounds * faults), "{}", label());
        }
    }
}

/// STRT ends a reservation like STR, whether native code or the interpreter
/// has it.
#[test]
fn stores_as_user_mode_end_reservations() {
    let ldrex = 0xe190_4f9f; // ldrex r4, [r0]
    let strex = 0xe180_6f95; // strex r6, r5, [r0]
    let clrex = 0xf57f_f01f;
    let count = 0xe087_7006; // add r7, r7, r6
    let store = 0xe4a1_5000; // strt r5, [r1], #0
    let load = 0xe4b1_8000; // ldrt r8, [r1], #0
    let bodies: [&[u32]; 4] = [
        &[ldrex, store, strex, count],
        &[ldrex, load, strex, count],
        &[ldrex, store, clrex, strex, count],
        &[store, ldrex, strex, store, count],
    ];
    for body in bodies {
        for distance in [0, 4, 0x100, 0x1000] {
            for shared in [false, true] {
                let mut env = kernel(v7(), &mut Random::new(0x7e));
                env.set_mode(ProcessorMode::Supervisor);
                env.shared = shared;
                env.exchanges = shared;
                env.cpu.regs[0] = DATA;
                env.cpu.regs[1] = DATA + distance;
                repeat(&mut env, body);
                for budget in [1, 2, 3, 4, 5, 6, 7, 300] {
                    check(&env, budget, &|| {
                        format!("{body:#010x?}, distance {distance}, shared: {shared}")
                    });
                }
            }
        }
    }
}

/// Measures copies with the permissions of User mode, with
/// `--ignored --nocapture` and a release build.
#[test]
#[ignore = "measures time"]
fn measure_user_copies() {
    const BUDGET: u32 = 40_000_000;
    let ordinary = [0xe490_4004, 0xe481_4004]; // ldr r4, [r0], #4; str
    for (name, copy) in [
        ("ordinary accesses", ordinary),
        ("from user memory", COPIES[0]),
        ("to user memory", COPIES[1]),
    ] {
        let mut env = copying(copy);
        // The loop does not end during the measurement.
        env.cpu.regs[12] = u32::MAX;
        let mut interpreted = env.clone();
        let mut jit = RegionJit::new();
        env.run(&mut jit, BUDGET);
        let mut times: Vec<f64> = (0..7)
            .map(|_| {
                let start = Instant::now();
                env.run(&mut jit, BUDGET);
                start.elapsed().as_secs_f64() * 1e9 / f64::from(BUDGET)
            })
            .collect();
        times.sort_by(f64::total_cmp);
        let start = Instant::now();
        interpret(&mut interpreted, BUDGET / 100);
        let interpreter = start.elapsed().as_secs_f64() * 1e11 / f64::from(BUDGET);
        println!(
            "{name}: {:.3} ns per instruction ({:.3} to {:.3}), interpreter {interpreter:.1} ns",
            times[3], times[0], times[6],
        );
    }
}
