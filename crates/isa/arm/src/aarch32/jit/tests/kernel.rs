//! Tests of code that changes its mode, its address space or the state of an
//! exception, as kernels do. Native code has to go on after it.

use super::differential::{Random, check, profiles, randomize};
use super::env::{CODE, RAM_BASE, TestEnv};
use super::sync::{looping, v7};
use crate::aarch32::cpu::{ProcessorMode, Psr};
use crate::aarch32::jit::{RegionJit, RegionStats, RunExit};
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
use rax_model_arm::decoder::Decoder;

const SELF: u32 = 0xeaff_fffe; // b .
const IRQ: u32 = 1 << 7;

/// Where the program of [`calling_supervisor`] and the handler start.
pub(super) const PROGRAM: u32 = 0x100;
pub(super) const HANDLER: u32 = 0x200;
const SUPERVISOR_STACK: u32 = 0x3000;

fn native() -> RegionJit {
    let mut jit = RegionJit::new();
    jit.set_enabled(true);
    jit.set_threshold(1);
    jit.set_verify(false);
    jit
}

/// A User mode program at [`PROGRAM`] that makes 100 supervisor calls, with
/// the vectors at address zero.
pub(super) fn calling_supervisor(profile: Aarch32CoreProfile, handler: &[u32]) -> TestEnv {
    let mut env = TestEnv::with_profile(profile);
    randomize(&mut env, &mut Random::new(0x5c));
    env.move_ram(0);
    env.takes_exceptions = true;
    env.cpu.cp15.sctlr.set_v(false);
    env.cpu.cpsr.e = false;
    env.cpu.regs_svc[0] = SUPERVISOR_STACK;
    env.cpu.regs[6] = 100;
    env.cpu.regs[15] = PROGRAM;
    // The vector of supervisor calls: b HANDLER
    env.load_words(8, &[0xea00_007c]);
    let program = [
        0xef00_0000, // svc #0
        0xe256_6001, // subs r6, r6, #1
        0x1aff_fffc, // bne program
        SELF,
    ];
    env.load_words(PROGRAM, &program);
    env.load_words(HANDLER, handler);
    env
}

/// Handlers with each kind of return, and the oldest architecture that has
/// their instructions.
fn handlers() -> [(&'static str, Aarch32Isa, Vec<u32>); 4] {
    [
        (
            "movs pc, lr",
            Aarch32Isa::V4T,
            vec![
                0xe284_4001, // add r4, r4, #1
                0xe1b0_f00e, // movs pc, lr
            ],
        ),
        (
            "the entry and the return of Linux",
            Aarch32Isa::V4T,
            vec![
                0xe24d_d048, // sub sp, sp, #72
                0xe88d_1fff, // stm sp, {r0-r12}
                0xe28d_803c, // add r8, sp, #60
                0xe948_6000, // stmdb r8, {sp, lr}^
                0xe14f_8000, // mrs r8, spsr
                0xe58d_e03c, // str lr, [sp, #60]
                0xe58d_8040, // str r8, [sp, #64]
                0xe3a0_4000, // mov r4, #0
                0xe59d_1040, // ldr r1, [sp, #64]
                0xe5bd_e03c, // ldr lr, [sp, #60]!
                0xe16f_f001, // msr spsr_fsxc, r1
                0xe95d_7fff, // ldmdb sp, {r0-lr}^
                0xe1a0_0000, // nop
                0xe28d_d00c, // add sp, sp, #12
                0xe1b0_f00e, // movs pc, lr
            ],
        ),
        (
            "ldm with the pc",
            Aarch32Isa::V4T,
            vec![
                0xe92d_4001, // push {r0, lr}
                0xe284_4001, // add r4, r4, #1
                0xe8fd_8001, // ldm sp!, {r0, pc}^
            ],
        ),
        (
            "srs and rfe",
            Aarch32Isa::V6K,
            vec![
                0xf96d_0513, // srsdb sp!, #19
                0xe284_4001, // add r4, r4, #1
                0xf8bd_0a00, // rfeia sp!
            ],
        ),
    ]
}

/// Checks that native code has made the calls and returns of 90 rounds with the
/// handler `name`. The runtime makes the first ones, from which native code gets
/// its links, and executes SRS and RFE.
fn assert_only_native_changes(stats: &RegionStats, name: &str, label: &dyn Fn() -> String) {
    assert_eq!(stats.callouts, 0, "{}: {stats:?}", label());
    let by_runtime = if name == "srs and rfe" { 180 } else { 0 };
    let range = by_runtime..by_runtime + 8;
    assert!(range.contains(&stats.system), "{}: {stats:?}", label());
}

#[test]
fn supervisor_calls_and_returns_run_without_the_interpreter() {
    for profile in profiles() {
        for (name, isa, handler) in handlers() {
            if isa == Aarch32Isa::V6K && profile.is_pre_v6() {
                continue;
            }
            let label = || format!("{name} on {:?}", profile.isa);
            let env = calling_supervisor(profile, &handler);
            let budget = 90 * (handler.len() as u32 + 4);
            let stats = check(&env, budget, &label);
            assert_only_native_changes(&stats, name, &label);
            assert!(stats.entries < 24, "{}: {stats:?}", label());
            let native_part = stats.native_instructions * 100 / u64::from(budget);
            assert!(native_part >= 90, "{}: {stats:?}", label());
            for budget in 1..50 {
                check(&env, budget, &label);
            }
        }
    }
}

/// The stack of a kernel ends next to a page without a translation. The
/// transfers of the exception entry and return do not touch that page.
#[test]
fn transfers_next_to_unmapped_memory_run_without_the_interpreter() {
    const RAM: u32 = 0xffff_f000;
    let v6 = Aarch32CoreProfile::for_isa(Aarch32Isa::V6K);
    // The stack is at the start of the RAM, in the page before the vectors.
    // Its largest frame has 72 bytes.
    let stack = RAM + 72;
    for (name, _, handler) in handlers() {
        let mut env = calling_supervisor(v6, &[]);
        env.move_ram(RAM);
        env.load_words(8, &[0xea00_007c]); // b HANDLER
        env.load_words(PROGRAM, &[0xef00_0000, 0xe256_6001, 0x1aff_fffc, SELF]);
        env.load_words(HANDLER, &handler);
        env.cpu.regs[15] = PROGRAM;
        env.cpu.regs_svc[0] = stack;
        let budget = 90 * (handler.len() as u32 + 4);
        let stats = check(&env, budget, &|| name.into());
        assert_only_native_changes(&stats, name, &|| name.into());
    }
}

/// The return unmasks an interrupt, which is taken before the next
/// instruction.
#[test]
fn an_exception_return_that_unmasks_an_interrupt_ends_the_run() {
    for (name, _, handler) in handlers() {
        let profile = Aarch32CoreProfile::for_isa(Aarch32Isa::V6K);
        for is_pending in [false, true] {
            let mut env = calling_supervisor(profile, &handler);
            // The call masks interrupts, and User mode does not.
            env.cpu.change_mode(ProcessorMode::Supervisor);
            env.cpu.cpsr = Psr::from_u32(ProcessorMode::Supervisor as u32 | IRQ);
            env.cpu.spsr_svc = Psr::from_u32(ProcessorMode::User as u32);
            env.cpu.regs[14] = PROGRAM + 4;
            env.cpu.regs[15] = HANDLER;
            env.interrupts = if is_pending { IRQ } else { 0 };
            let label = || format!("{name}, pending: {is_pending}");
            for budget in (1..30).chain([400]) {
                check(&env, budget, &label);
            }
            let mut jit = native();
            let exit = env.run(&mut jit, 400);
            let expected = if is_pending {
                RunExit::Stop
            } else {
                RunExit::Budget
            };
            assert_eq!(exit, expected, "{}", label());
            assert_eq!(env.cpu.regs[15] == PROGRAM + 4, is_pending, "{}", label());
        }
    }
}

/// Runs `env` twice for `budget` instructions, and returns the counters of
/// the second run.
fn stats_when_warm(env: &mut TestEnv, budget: u32) -> RegionStats {
    let mut jit = native();
    assert_eq!(env.run(&mut jit, budget), RunExit::Budget);
    let before = jit.stats();
    assert_eq!(env.run(&mut jit, budget), RunExit::Budget);
    let after = jit.stats();
    RegionStats {
        compiled: after.compiled - before.compiled,
        entries: after.entries - before.entries,
        native_instructions: after.native_instructions - before.native_instructions,
        interpreted_instructions: after.interpreted_instructions - before.interpreted_instructions,
        callouts: after.callouts - before.callouts,
        accesses: after.accesses - before.accesses,
        exceptions: after.exceptions - before.exceptions,
        links: after.links - before.links,
        finds: after.finds - before.finds,
        helpers: after.helpers - before.helpers,
        system: after.system - before.system,
        fills: after.fills - before.fills,
        invalidated: after.invalidated - before.invalidated,
        scattered: after.scattered - before.scattered,
        verified_instructions: after.verified_instructions - before.verified_instructions,
    }
}

/// A system that switches between states of its address translation finds what
/// it has learned in each of them again.
#[test]
fn switches_of_the_address_space_keep_translations_and_code() {
    // Each register takes the values of R1 and R2 in turns.
    let registers: [(&str, u32); 4] = [
        ("DACR", 0xee03_0f10),
        ("TTBR0", 0xee02_0f10),
        ("TTBR1", 0xee02_0f30),
        ("CONTEXTIDR", 0xee0d_0f30),
    ];
    for profile in &profiles()[..3] {
        for (name, write) in registers {
            let body = [
                write | 1 << 12,
                0xe598_3000, // ldr r3, [r8]
                0xe084_4003, // add r4, r4, r3
                write | 2 << 12,
                0xe589_4000, // str r4, [r9]
                0xe59a_3000, // ldr r3, [r10]
                0xe024_4263, // eor r4, r4, r3, ror #4
            ];
            let mut env = looping(*profile, &body);
            env.takes_exceptions = true;
            env.set_mode(ProcessorMode::Supervisor);
            env.cpu.cpsr.e = false;
            env.cpu.regs[1] = 0x0002_4001;
            env.cpu.regs[2] = 0x0002_8002;
            let label = || format!("{name} on {:?}", profile.isa);
            for budget in (1..30).chain([850]) {
                check(&env, budget, &label);
            }
            let stats = stats_when_warm(&mut env, 360);
            assert_eq!(stats.fills, 0, "{}: {stats:?}", label());
            assert_eq!(stats.compiled, 0, "{}: {stats:?}", label());
            assert_eq!(stats.callouts, 0, "{}: {stats:?}", label());
            // Only the runtime writes TTBR1, twice in each of the 40 rounds.
            let calls = if name == "TTBR1" { 79..=81 } else { 0..=0 };
            assert!(calls.contains(&stats.system), "{}: {stats:?}", label());
            assert!(stats.entries <= 4, "{}: {stats:?}", label());
        }
    }
}

/// TLB maintenance ends the translations that it names and no others.
#[test]
fn tlb_maintenance_ends_what_it_names() {
    // The word, the address in R5 and whether the data is translated again.
    let cases = [
        ("TLBIMVA of other data", 0xee08_5f37, 0x5000_0000, false),
        ("TLBIMVA of the data", 0xee08_5f37, RAM_BASE + 0x1000, true),
        ("TLBIASID of another space", 0xee08_5f57, 7, false),
        ("TLBIASID of this space", 0xee08_5f57, 3, true),
        ("TLBIALL", 0xee08_5f17, 0, true),
    ];
    for (name, word, operand, is_ended) in cases {
        let body = [
            0xe598_3000, // ldr r3, [r8]
            0xe084_4003, // add r4, r4, r3
            word,
        ];
        let mut env = looping(v7(), &body);
        env.set_mode(ProcessorMode::Supervisor);
        env.cpu.cpsr.e = false;
        env.cpu.cp15.contextidr = 0x103;
        env.cpu.regs[5] = operand;
        for budget in (1..12).chain([450]) {
            check(&env, budget, &|| name.to_string());
        }
        let stats = stats_when_warm(&mut env, 200);
        assert_eq!(stats.fills > 30, is_ended, "{name}: {stats:?}");
        assert_eq!(stats.fills == 0, !is_ended, "{name}: {stats:?}");
        assert_eq!(stats.callouts, 0, "{name}: {stats:?}");
        assert_eq!(stats.compiled, 0, "{name}: {stats:?}");
    }
}

/// Reads of system registers do not leave the block.
#[test]
fn system_register_reads_go_on_in_the_block() {
    let body = [
        0xee15_0f10, // mrc p15, 0, r0, c5, c0, 0
        0xe084_4000, // add r4, r4, r0
        0xee16_0f10, // mrc p15, 0, r0, c6, c0, 0
        0xe024_4260, // eor r4, r4, r0, ror #4
        0xee13_0f10, // mrc p15, 0, r0, c3, c0, 0
        0xe084_4000, // add r4, r4, r0
        0xeef8_0a10, // vmrs r0, fpexc
        0xe084_4000, // add r4, r4, r0
    ];
    let mut env = looping(v7(), &body);
    env.set_mode(ProcessorMode::Supervisor);
    env.cpu.cp15.dfsr = 0x817;
    env.cpu.cp15.dfar = 0xc012_3450;
    for budget in (1..24).chain([1000]) {
        check(&env, budget, &|| "reads".to_string());
    }
    let stats = stats_when_warm(&mut env, 500);
    let calls = (stats.callouts, stats.links, stats.system);
    assert_eq!(calls, (0, 0, 0), "{stats:?}");
}

/// LDM and STM with `^` use SP and LR of User mode. These are in the native
/// state, except where the mode shares them or has more registers of its own.
#[test]
fn user_registers_are_transferred_by_native_code() {
    const SEED: u64 = 0x05e4_0001;
    // The transfers are undefined in User and System mode.
    use ProcessorMode::{Abort, Fiq, Irq, Supervisor, Undefined};
    let mut random = Random::new(SEED);
    for profile in profiles() {
        for mode in [Supervisor, Irq, Abort, Undefined, Fiq] {
            for big_endian in [false, true] {
                // The loop needs the bases and the counter in R8 to R12.
                let mut transfer = |load: u32| {
                    let kept = if load != 0 { 0x60ff } else { 0xffff };
                    let list = random.word() & kept | 1 << (13 + random.below(2));
                    let indexing = random.below(4) << 23;
                    let base = 8 + random.below(3);
                    0xe840_0000 | indexing | load << 20 | base << 16 | list
                };
                let body = [
                    transfer(0),
                    0xe084_4005, // add r4, r4, r5
                    transfer(1),
                    0xe024_4260, // eor r4, r4, r0, ror #4
                    transfer(0),
                ];
                let mut env = looping(profile, &body);
                let registers = env.cpu.regs;
                env.set_mode(mode);
                // FIQ mode has these registers of its own.
                env.cpu.regs[8..13].copy_from_slice(&registers[8..13]);
                env.cpu.cpsr.e = big_endian && !profile.is_pre_v6();
                env.cpu.regs_usr = [0x1234_5678, 0x9abc_def0];
                for base in &mut env.cpu.regs[8..11] {
                    // Neither direction leaves the page.
                    *base += 0x400;
                }
                let is_big = env.cpu.cpsr.e;
                let label = || format!("{body:x?} in {mode:?} on {:?}, {is_big}", profile.isa);
                let stats = check(&env, 600, &label);
                for budget in 1..10 {
                    check(&env, budget, &label);
                }
                assert_eq!(stats.callouts, 0, "{}: {stats:?}", label());
                if mode != Fiq && !is_big {
                    assert_eq!(stats.system, 0, "{}: {stats:?}", label());
                }
            }
        }
    }
}

/// The runtime is not asked for an instruction whose condition fails, and
/// the instruction can change the condition of the next one.
#[test]
fn native_code_checks_the_condition_of_a_system_instruction() {
    // Native code reads DFSR, and the runtime reads SCR, once in each of the 50
    // rounds.
    let reads = [
        (0x1e15_ff10, 0..=0),   // mrcne p15, 0, apsr_nzcv, c5, c0, 0
        (0x1e11_ff11, 49..=51), // mrcne p15, 0, apsr_nzcv, c1, c1, 0
    ];
    for (read, calls) in reads {
        let body = [
            0xe130_0000, // teq r0, r0
            0x1e01_1f10, // mcrne p15, 0, r1, c1, c0, 0
            0x1f00_0000, // svcne #0
            0x0284_4001, // addeq r4, r4, #1
            0xe370_0000, // cmn r0, #0
            read,
            0x1284_4010, // addne r4, r4, #16
            0x0284_4c01, // addeq r4, r4, #256
        ];
        for has_zero in [false, true] {
            let mut env = looping(v7(), &body);
            env.set_mode(ProcessorMode::Supervisor);
            env.cpu.regs[0] = 1;
            env.cpu.cp15.dfsr = u32::from(has_zero) << 30;
            env.cpu.cp15.scr = u32::from(has_zero) << 30;
            for budget in (1..24).chain([1000]) {
                check(&env, budget, &|| format!("{read:#x}, Z: {has_zero}"));
            }
            let stats = stats_when_warm(&mut env, 500);
            assert!(calls.contains(&stats.system), "{read:#x}: {stats:?}");
            assert_eq!(stats.callouts, 0, "{read:#x}: {stats:?}");
        }
    }
}

/// Exceptions of guest arithmetic stay in the host's status register until
/// something reads the FPSCR. Neither the services that native code uses in
/// between nor the arithmetic of the embedding may change them.
#[test]
fn floating_point_exceptions_are_collected_exactly() {
    // The words between the division and the read of the FPSCR.
    let between: [(&str, &[u32]); 5] = [
        ("nothing", &[]),
        // ldr r3, [r10]
        ("a translation", &[0xe59a_3000]),
        // mcr p15, 0, r3, c5, c0, 0
        ("a system register", &[0xee05_3f10]),
        // cps #31; cps #19
        ("a mode change", &[0xf102_001f, 0xf102_0013]),
        // mov lr, pc; bx r7
        ("a call", &[0xe1a0_e00f, 0xe12f_ff17]),
    ];
    let one = 0x3f80_0000u64;
    let three = 0x4040_0000u64;
    for (name, words) in between {
        for (divisor, raised) in [(one, 0), (three, 0x10), (0, 2)] {
            let mut body = vec![
                0xeee1_2a10, // vmsr fpscr, r2
                0xee80_0a81, // vdiv.f32 s0, s1, s2
            ];
            body.extend(words);
            body.push(0xeef1_3a10); // vmrs r3, fpscr
            body.push(0xe184_4003); // orr r4, r4, r3
            let mut env = looping(v7(), &body);
            env.set_mode(ProcessorMode::Supervisor);
            env.cpu.cpsr.e = false;
            env.cpu.vfp.dregs[0] = one << 32;
            env.cpu.vfp.dregs[1] = divisor;
            env.cpu.regs[2] = 0;
            env.cpu.regs[4] = 0;
            // bx lr
            env.load_words(CODE + 0x100, &[0xe12f_ff1e]);
            env.cpu.regs[7] = CODE + 0x100;
            let label = || format!("{name} between, divisor {divisor:#x}");
            for budget in (1..24).chain([600]) {
                check(&env, budget, &label);
            }
            let mut jit = native();
            assert_eq!(env.run(&mut jit, 600), RunExit::Budget);
            assert_eq!(env.cpu.regs[4] & 0x9f, raised, "{}", label());
        }
    }
}

/// A random instruction that transfers User mode registers, changes the mode
/// or returns from an exception.
fn system_word(random: &mut Random) -> u32 {
    let condition = random.pick(&[0xe000_0000, 0xe000_0000, 0x0000_0000, 0x1000_0000]);
    let modes = [16, 17, 18, 19, 22, 23, 27, 31, 26, 20];
    let register = random.below(15);
    match random.below(8) {
        // LDM and STM with the S bit.
        0..=2 => {
            let fields = random.word() & 0x01bf_ffff | 0x0840_0000;
            let base = random.pick(&[8, 9, 10, 13]);
            condition | fields & 0xfff0_ffff | base << 16
        }
        // Data processing that writes the PC and the CPSR.
        3 => {
            let opcode = random.pick(&[0x0050, 0x0090, 0x00d0, 0x01b0]);
            let operand = random.pick(&[0x0200_0004, 0x0200_0000, 14, 0]);
            condition | opcode << 16 | 0xf000 | operand | register << 16
        }
        // RFE and SRS.
        4 => 0xf810_0a00 | (random.word() & 0x01a0_0000) | random.pick(&[8, 9, 10, 13]) << 16,
        5 => 0xf84d_0500 | (random.word() & 0x01a0_0000) | random.pick(&modes),
        // SVC and BKPT.
        6 => condition | 0x0f00_0000 | random.below(0x100),
        _ => random.pick(&[0xe120_0070, 0xe160_006e, 0xe320_f004, 0xe320_f005]),
    }
}

#[test]
fn random_exception_returns_match_the_interpreter() {
    const SEED: u64 = 0x5c_0004;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let modes = [
        ProcessorMode::Fiq,
        ProcessorMode::Irq,
        ProcessorMode::Supervisor,
        ProcessorMode::Abort,
        ProcessorMode::Undefined,
        ProcessorMode::System,
        ProcessorMode::User,
    ];
    let mut system = 0;
    for case in 0..30_000 {
        let profile = random.pick(&profiles());
        let mode = random.pick(&modes);
        let mut env = TestEnv::with_profile(profile);
        randomize(&mut env, &mut random);
        env.move_ram(0);
        env.cpu.cp15.sctlr.set_v(false);
        env.cpu.cp15.scr = random.below(2);
        env.takes_exceptions = random.one_in(2);
        // Banked registers have to differ from the current ones.
        env.cpu.regs_usr = [0x4100, 0x4200];
        env.cpu.regs_svc = [0x5100, 0x5200];
        env.cpu.regs_irq = [0x5300, 0x5400];
        env.cpu.regs_abt = [0x5500, 0x5600];
        env.cpu.regs_und = [0x5700, 0x5800];
        env.set_mode(mode);
        env.cpu.cpsr.i = random.one_in(2);
        if env.cpu.cpsr.i {
            env.interrupts = random.pick(&[0, IRQ]);
        }
        // Bases in the middle of a page, at its end and without RAM.
        let bases = [0x2040, 0x2ffc, 0x3004, 0x7ff8, 0x8100, 0x2042];
        for register in [8, 9, 10, 13] {
            env.cpu.regs[register] = random.pick(&bases);
        }
        for register in [0, 14] {
            env.cpu.regs[register] = 0x200 + random.below(16);
        }
        let status = random.word() & 0xf000_03e0 | random.pick(&[16, 18, 19, 31, 0]);
        if let Some(saved) = env.cpu.get_current_spsr_mut() {
            *saved = Psr::from_u32(status);
        }
        // Pairs of a PC and a CPSR for RFE.
        for address in (0x2000..0x4000).step_by(8) {
            env.load_words(address, &[0x200, status]);
        }
        let words: [u32; 2] = std::array::from_fn(|_| system_word(&mut random));
        env.load_words(0x100, &[0xe280_0001, words[0], 0xe280_0001, words[1], SELF]);
        env.load_words(0x200, &[SELF; 8]);
        env.load_words(0, &[SELF; 8]);
        env.cpu.regs[15] = 0x100;
        let stats = check(&env, 8, &|| {
            let decoded = words.map(|word| {
                Decoder::new_arm()
                    .decode_for_isa(&word.to_le_bytes(), profile.isa)
                    .map(|insn| insn.mnemonic)
            });
            format!(
                "case {case}: {words:#010x?} on {:?} in {mode:?} mode: {decoded:?}",
                profile.isa
            )
        });
        system += stats.system;
    }
    println!("{system} system instructions");
    assert!(system > 10_000);
}
