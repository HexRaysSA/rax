//! Tests of loads and stores that reach a device or fault. The owner of the
//! CPU does them at their time, and native code goes on after them.

use super::differential::{Random, check, profiles, randomize};
use super::env::{DEVICE, DEVICE_LINES, DEVICE_TRANSFER, RAM_SIZE, TestEnv};
use super::sync::v7;
use crate::aarch32::cpu::{ProcessorMode, Psr};
use crate::aarch32::jit::PAGE_SIZE;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;

const SELF: u32 = 0xeaff_fffe; // b .
/// The handler of data aborts: subs pc, lr, #4. It continues behind an
/// instruction of 4 bytes.
const SKIP: u32 = 0xe25e_f004;
const DATA_ABORT_VECTOR: u32 = 0x10;
/// The handler of undefined instructions: movs pc, lr. It continues behind an
/// instruction of A32.
const CONTINUE: u32 = 0xe1b0_f00e;
const UNDEFINED_VECTOR: u32 = 4;
pub(super) const PROGRAM: u32 = 0x100;
const DATA: u32 = 0x3000;
/// The last page of RAM can only be read.
const READ_ONLY: u32 = RAM_SIZE - PAGE_SIZE as u32;
const NOWHERE: u32 = 0x5000_0000;
const IRQ: u32 = 1 << 7;

/// A CPU in Supervisor mode that takes the exceptions of faults, with RAM and
/// the vectors at address zero.
pub(super) fn kernel(profile: Aarch32CoreProfile, random: &mut Random) -> TestEnv {
    let mut env = TestEnv::with_profile(profile);
    randomize(&mut env, random);
    env.move_ram(0);
    env.takes_exceptions = true;
    env.set_mode(ProcessorMode::Supervisor);
    env.cpu.cp15.sctlr.set_v(false);
    env.load_words(DATA_ABORT_VECTOR, &[SKIP]);
    env.load_words(UNDEFINED_VECTOR, &[CONTINUE]);
    env.cpu.regs[15] = PROGRAM;
    env
}

/// An address that a program uses as a base.
fn base(random: &mut Random) -> u32 {
    let page_ends = [
        DATA + 0xff8,
        READ_ONLY - 8,
        READ_ONLY + 0xff0,
        DEVICE + 0xff8,
    ];
    match random.below(8) {
        0..=2 => DEVICE + 0x40,
        3 | 4 => DATA,
        5 => NOWHERE,
        6 => PROGRAM + 0x400,
        _ => random.pick(&page_ends),
    }
}

/// An instruction that accesses memory through R0 to R3 and transfers R4 to
/// R11, or that computes with these registers.
fn a32_word(random: &mut Random) -> u32 {
    let condition = if random.one_in(4) {
        random.below(15) << 28
    } else {
        0xe000_0000
    };
    let bases = random.below(4) << 16;
    let register = 4 + random.below(8);
    let transfer = register << 12;
    let offset = random.below(4) * 4 + if random.one_in(6) { random.below(4) } else { 0 };
    let halves = (offset & 0xf0) << 4 | offset & 0xf;
    condition
        | match random.below(22) {
            0..=2 => 0x0590_0000 | bases | transfer | offset, // ldr
            3 => 0x05d0_0000 | bases | transfer | offset,     // ldrb
            4 => 0x01d0_00b0 | bases | transfer | halves,     // ldrh
            5 => 0x01d0_00d0 | bases | transfer | halves,     // ldrsb
            6 => 0x01d0_00f0 | bases | transfer | halves,     // ldrsh
            7 | 8 => 0x0580_0000 | bases | transfer | offset, // str
            9 => 0x05c0_0000 | bases | transfer | offset,     // strb
            10 => 0x01c0_00b0 | bases | transfer | halves,    // strh
            11 => 0x05b0_0000 | bases | transfer | offset,    // ldr with write-back
            // ldmia and stmia of two registers.
            12 => 0x0890_0030 | bases | random.below(2) << 20,
            // One base for another.
            13 => 0x01a0_0000 | random.below(4) << 12 | random.below(4), // mov
            14..=19 => a32_transfer(random) | bases,
            _ => 0x0080_0000 | bases | transfer | 4 + random.below(8), // add
        }
}

/// A transfer with the base R0 that native code does not do on a device: one
/// of several registers, of the PC, with R14 as offset, or an exclusive one.
fn a32_transfer(random: &mut Random) -> u32 {
    let register = 4 + random.below(8);
    let transfer = register << 12;
    let pair = (register & !1) << 12;
    let is_load = random.below(2) << 20;
    // Up or down, before or after the transfer.
    let index = random.below(2) << 23 | random.below(2) << 24;
    let write_back = u32::from(random.one_in(4)) << 21;
    match random.below(12) {
        0..=2 => {
            let pc = u32::from(random.one_in(20)) << 15;
            let bases = if random.one_in(6) {
                random.below(16)
            } else {
                0
            };
            let list = random.word() & 0xff0 | 0x10 | bases | pc;
            0x0800_0000 | index | write_back | is_load | list // ldm, stm
        }
        3 | 4 => {
            let is_store = random.below(2) << 5;
            let index = index | u32::from(index >> 24 == 0) << 23;
            0x0040_00d0 | index | is_store | pair | random.below(3) * 4 // ldrd, strd
        }
        5 => 0x0600_000e | index | write_back | is_load | transfer | random.below(3) << 7, // ldr, str
        6 => 0x0000_00be | index | write_back | is_load | transfer, // ldrh, strh
        7 => 0x0100_0090 | random.below(2) << 22 | transfer | 4 + random.below(8), // swp, swpb
        8 | 9 => {
            let size = random.below(4);
            let transfer = if size == 1 { pair } else { transfer };
            0x0190_0f9f | size << 21 | transfer // ldrex
        }
        10 => {
            let size = random.below(4);
            // The status goes to R14.
            0x0180_ef90 | size << 21 | if size == 1 { pair >> 12 } else { register } // strex
        }
        _ if random.one_in(6) => 0x0590_f000, // ldr pc
        _ => {
            let is_double = random.below(2) << 8;
            let count = 1 + random.below(3);
            0x0c80_0a00 | write_back | is_load | is_double | transfer | count << 1 // vldm, vstm
        }
    }
}

/// Lets the CPU repeat `body`, whose instructions have 4 bytes.
pub(super) fn repeat(env: &mut TestEnv, body: &[u32]) {
    let mut words = body.to_vec();
    let back = (body.len() as u32 + 3).wrapping_neg() & 0x00ff_ffff;
    words.extend([0xe25c_c001, 0x1a00_0000 | back, SELF]); // subs r12, r12, #1; bne
    env.cpu.regs[12] = 1000;
    env.load_words(PROGRAM, &words);
}

#[test]
fn random_accesses_of_a32_code_reach_devices_in_order() {
    const SEED: u64 = 0xde1_0a32;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let (mut accesses, mut native) = (0, 0);
    for case in 0..3_000 {
        let profile = random.pick(&profiles());
        let mut env = kernel(profile, &mut random);
        for register in 0..4 {
            env.cpu.regs[register] = base(&mut random);
        }
        env.cpu.regs[14] = 4;
        let body: Vec<u32> = (0..12).map(|_| a32_word(&mut random)).collect();
        repeat(&mut env, &body);
        let budget = 1 + random.below(200);
        let label = || format!("case {case}: {:?} {body:#010x?}", profile.isa);
        let stats = check(&env, budget, &label);
        assert_eq!(stats.callouts, 0, "{}: {stats:?}", label());
        accesses += stats.accesses;
        native += stats.native_instructions;
    }
    println!("{native} native instructions and {accesses} accesses of devices or with faults");
    assert!(accesses > 50_000 && native > 150_000);
}

/// The two halfwords of an instruction, or an IT instruction, which has one.
fn t32_halfwords(random: &mut Random) -> Vec<u16> {
    let base = random.below(4) as u16;
    let register = 4 + random.below(8) as u16;
    let unaligned = if random.one_in(6) { random.below(4) } else { 0 };
    let offset = (random.below(4) * 4 + unaligned) as u16;
    let access = |opcode: u16| vec![opcode | base, register << 12 | offset];
    let up_or_down = 0xe880 + 0x80 * random.below(2) as u16;
    let write_back = u16::from(random.one_in(4)) << 5;
    let is_load = (random.below(2) << 4) as u16;
    match random.below(22) {
        0..=2 => access(0xf8d0), // ldr
        3 => access(0xf890),     // ldrb
        4 => access(0xf8b0),     // ldrh
        5 => access(0xf990),     // ldrsb
        6 => access(0xf9b0),     // ldrsh
        7 | 8 => access(0xf8c0), // str
        9 => access(0xf880),     // strb
        10 => access(0xf8a0),    // strh
        // ldrd r4, r5
        11 => vec![0xe9d0 | base, 0x4500 | offset / 4],
        12 | 13 => {
            // It is for 1 to 4 instructions with either condition.
            let condition = random.below(14) as u16;
            let mask = 1 + random.below(15) as u16;
            vec![0xbf00 | condition << 4 | mask]
        }
        14 => vec![0xea4f, (random.below(4) << 8 | random.below(4)) as u16], // mov
        15 | 16 => {
            // ldm, ldmdb, stm, stmdb of at least two registers.
            let list = random.word() as u16 & 0xff0 | 0x30;
            vec![up_or_down | write_back | is_load | base, list]
        }
        // strd r4, r5 with an offset or write-back
        17 => vec![0xe9e0 & !0x20 | write_back | base, 0x4500 | offset / 4],
        18 => vec![0xe850 | base, register << 12 | 0xf00 | offset / 4], // ldrex
        // strex with the status in R14
        19 => vec![0xe840 | base, register << 12 | 0xe00 | offset / 4],
        // ldrexb, ldrexh
        20 => vec![
            0xe8d0 | base,
            register << 12 | 0xf4f | (random.below(2) << 4) as u16,
        ],
        _ => vec![0xeb00 | base, register << 8 | 4 + random.below(8) as u16], // add
    }
}

#[test]
fn random_accesses_of_t32_code_reach_devices_in_order() {
    const SEED: u64 = 0xde1_0732;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let mut accesses = 0;
    for case in 0..3_000 {
        let profile = random.pick(&profiles()[..2]);
        let mut env = kernel(profile, &mut random);
        env.cpu.cpsr.t = true;
        for register in 0..4 {
            env.cpu.regs[register] = base(&mut random);
        }
        let mut code = Vec::new();
        for _ in 0..12 {
            code.extend(t32_halfwords(&mut random));
        }
        // An IT block can reach these three.
        code.extend([0xbf00; 3]);
        let back = (code.len() as u16 + 4).wrapping_neg() & 0xff;
        // subs.w r12, r12, #1; bne; b .
        code.extend([0xf1bc, 0x0c01, 0xd100 | back, 0xe7fe]);
        env.cpu.regs[12] = 1000;
        env.load_halfwords(PROGRAM, &code);
        let budget = 1 + random.below(200);
        let label = || format!("case {case}: {:?} {code:#06x?}", profile.isa);
        let stats = check(&env, budget, &label);
        assert_eq!(stats.callouts, 0, "{}: {stats:?}", label());
        accesses += stats.accesses;
    }
    println!("{accesses} accesses of devices or with faults");
    assert!(accesses > 30_000);
}

/// A driver that polls a register leaves native code only for the accesses.
#[test]
fn drivers_run_without_the_interpreter() {
    for profile in profiles() {
        let mut env = kernel(profile, &mut Random::new(0xd1));
        env.cpu.cpsr.e = false;
        env.cpu.regs[0] = DEVICE;
        env.cpu.regs[1] = DATA;
        repeat(
            &mut env,
            &[
                0xe590_4004, // ldr r4, [r0, #4]
                0xe314_0020, // tst r4, #0x20
                0x15d1_5000, // ldrbne r5, [r1]
                0x1580_5008, // strne r5, [r0, #8]
                0xe086_6004, // add r6, r6, r4
            ],
        );
        let stats = check(&env, 700, &|| format!("{:?}", profile.isa));
        assert_eq!((stats.callouts, stats.links), (0, 0), "{stats:?}");
        assert_eq!(stats.interpreted_instructions, 0, "{stats:?}");
        assert!(stats.accesses > 110, "{stats:?}");
    }
}

/// A driver fills a frame buffer or a FIFO with such a loop.
#[test]
fn accesses_with_write_back_run_without_the_interpreter() {
    for profile in profiles() {
        let mut env = kernel(profile, &mut Random::new(0xd5));
        env.cpu.cpsr.e = false;
        env.cpu.regs[2] = 4;
        env.cpu.regs[3] = DEVICE;
        repeat(
            &mut env,
            &[
                0xe1a0_0003, // mov r0, r3
                0xe490_4004, // ldr r4, [r0], #4
                0xe4c0_4001, // strb r4, [r0], #1
                0xe1f0_50b3, // ldrh r5, [r0, #3]!
                0xe5a0_5004, // str r5, [r0, #4]!
                0xe7b0_6002, // ldr r6, [r0, r2]!
                0xe086_6004, // add r6, r6, r4
            ],
        );
        let stats = check(&env, 900, &|| format!("{:?}", profile.isa));
        assert_eq!((stats.callouts, stats.links), (0, 0), "{stats:?}");
        assert_eq!(stats.accesses, 500, "{stats:?}");
    }
}

/// Kernels find the end of the stack or load a page in such a handler.
#[test]
fn faults_continue_in_the_native_handler() {
    for address in [NOWHERE, READ_ONLY] {
        for profile in profiles() {
            let mut env = kernel(profile, &mut Random::new(0xd2));
            env.cpu.regs[0] = address;
            let store = 0xe580_4004; // str r4, [r0, #4]
            repeat(&mut env, &[store, 0xe284_4001]); // add r4, r4, #1
            let before = env.cpu.regs[4];
            let stats = check(&env, 500, &|| format!("{:?} {address:#x}", profile.isa));
            assert_eq!(stats.callouts, 0, "{stats:?}");
            assert_eq!(stats.accesses, 100, "{stats:?}");
            assert!(stats.interpreted_instructions < 5, "{stats:?}");
            // The runtime goes on in the handler, and native code returns from
            // it.
            assert!((98..=102).contains(&stats.links), "{stats:?}");
            assert!(stats.system <= 2, "{stats:?}");
            assert_eq!(env.cpu.regs[4], before);
        }
    }
}

/// The store that starts a transfer can be right in front of the code that the
/// transfer replaces.
#[test]
fn a_transfer_of_the_device_replaces_the_next_instruction() {
    let mut env = kernel(v7(), &mut Random::new(0xd3));
    env.cpu.cpsr.e = false;
    env.cpu.regs[..5].copy_from_slice(&[DEVICE_TRANSFER, PROGRAM + 12, 0, DEVICE, 0]);
    repeat(
        &mut env,
        &[
            0xe593_5000, // ldr r5, [r3]
            0xe35c_0ffa, // cmp r12, #1000
            0x1580_1000, // strne r1, [r0]
            0xe284_4001, // add r4, r4, #1
        ],
    );
    let stats = check(&env, 600, &|| "transfer".into());
    assert!(stats.invalidated > 0, "{stats:?}");
    assert!(stats.accesses > 190, "{stats:?}");
    let mut jit = super::super::RegionJit::new();
    env.run(&mut jit, 600);
    assert_eq!(env.cpu.regs[4], 1 + 99 * 16);
}

/// An access can assert an interrupt that the CPU takes only once its mask is
/// open. Native code opens it without the owner of the CPU.
#[test]
fn an_interrupt_of_the_device_waits_for_its_mask() {
    for (lines, is_taken) in [(0, false), (IRQ, true)] {
        let mut env = kernel(v7(), &mut Random::new(0xd4));
        env.cpu.cpsr = Psr::from_u32(ProcessorMode::Supervisor as u32 | IRQ);
        env.cpu.regs[0] = DEVICE_LINES;
        env.cpu.regs[1] = lines;
        env.cpu.regs[2] = ProcessorMode::Supervisor as u32;
        env.cpu.regs[3] = env.cpu.regs[2] | IRQ;
        repeat(
            &mut env,
            &[
                0xe35c_0ffa, // cmp r12, #1000
                0xe121_f002, // msr cpsr_c, r2
                0xe121_f003, // msr cpsr_c, r3
                0x1580_1000, // strne r1, [r0]
                0xe284_4001, // add r4, r4, #1
            ],
        );
        let label = || format!("lines {lines:#x}");
        let stats = check(&env, 300, &label);
        assert!(stats.native_instructions > 10, "{stats:?}");
        let mut jit = super::super::RegionJit::new();
        env.run(&mut jit, 300);
        assert_eq!(env.event.is_some(), is_taken, "{}", label());
        // The store is in the second round and the mask opens in the third.
        assert_eq!(env.executed, if is_taken { 16 } else { 300 }, "{}", label());
    }
}
