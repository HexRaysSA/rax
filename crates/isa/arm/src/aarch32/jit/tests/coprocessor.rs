//! Tests of the XScale coprocessors and of instructions that a core does not
//! have, whose exception starts a handler.

use std::time::Instant;

use super::differential::{Random, check, grow_block, interpret, randomize};
use super::env::{CODE, RAM_BASE, TestEnv};
use super::sync::looping;
use crate::aarch32::cpu::ProcessorMode;
use crate::aarch32::jit::{RegionJit, RegionStats, RunExit};
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
use rax_model_arm::decoder::Decoder;

const SELF: u32 = 0xeaff_fffe; // b .
const SUBS_R12: u32 = 0xe25c_c001; // subs r12, r12, #1
/// The branch at the end of a loop over 14 instructions and [`SUBS_R12`].
const REPEAT_14: u32 = 0x1aff_ffef;

fn xscale_cores() -> [Aarch32CoreProfile; 3] {
    [Aarch32Isa::Xscale, Aarch32Isa::Iwmmxt, Aarch32Isa::Iwmmxt2].map(Aarch32CoreProfile::for_isa)
}

/// An instruction that multiplies into an accumulator or moves one, with
/// registers that can be the same.
fn accumulator_word(random: &mut Random, profile: Aarch32CoreProfile) -> u32 {
    const PRODUCTS: [u32; 6] = [0x0, 0x8, 0xc, 0xd, 0xe, 0xf];
    let condition = if random.one_in(4) {
        random.below(15) << 28
    } else {
        0xe000_0000
    };
    let number = if profile.has_iwmmxt() {
        random.below(16)
    } else {
        0
    };
    let [first, second] = [0; 2].map(|_| random.below(13));
    if random.one_in(3) {
        // MRA cannot load one register twice.
        let is_read = first != second && random.one_in(2);
        condition | 0x0c40_0000 | u32::from(is_read) << 20 | first << 16 | second << 12 | number
    } else {
        let product = random.pick(&PRODUCTS) << 16;
        let register = (number >> 3) << 8 | (number & 7) << 5;
        condition | 0x0e20_0010 | product | first << 12 | register | second
    }
}

/// A CPU that repeats the block `body` of up to 14 instructions.
fn repeating(mut env: TestEnv, body: &[u8]) -> TestEnv {
    let mut code = body.to_vec();
    code.resize(14 * 4, 0);
    for nop in code[body.len()..].chunks_exact_mut(4) {
        nop.copy_from_slice(&0xe1a0_0000u32.to_le_bytes());
    }
    for word in [SUBS_R12, REPEAT_14, SELF] {
        code.extend(word.to_le_bytes());
    }
    env.load(CODE, &code);
    env
}

#[test]
fn accumulators_run_natively_with_the_results_of_the_interpreter() {
    const SEED: u64 = 0xacc_0001;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    for case in 0..3_000 {
        let profile = random.pick(&xscale_cores());
        let mut env = TestEnv::with_profile(profile);
        randomize(&mut env, &mut random);
        let words: Vec<u32> = (0..14)
            .map(|_| accumulator_word(&mut random, profile))
            .collect();
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let env = repeating(env, &bytes);
        let label = || format!("case {case}: {:?} {words:#010x?}", profile.isa);
        let stats = check(&env, 16 + random.below(48), &label);
        let calls = [
            stats.callouts,
            stats.exceptions,
            stats.system,
            stats.helpers,
        ];
        assert_eq!(calls, [0; 4], "{}", label());
        assert!(stats.native_instructions > 0, "{}", label());
    }
}

/// `RAX_JIT_VERIFY` compares the accumulators, too.
#[test]
fn verification_covers_accumulators() {
    let mut env = looping(
        Aarch32CoreProfile::for_isa(Aarch32Isa::Xscale),
        &[
            0xee20_1012, // mia acc0, r2, r1
            0xee28_3014, // miaph acc0, r4, r3
        ],
    );
    let mut jit = RegionJit::new();
    jit.set_verify(true);
    jit.set_threshold(1);
    assert_eq!(env.run(&mut jit, 390), RunExit::Budget);
    let stats = jit.stats();
    assert!(stats.verified_instructions > 380, "{stats:?}");
}

/// An instruction of the coprocessors 0 and 1.
fn wireless_word(random: &mut Random) -> u32 {
    let condition = if random.one_in(6) {
        0xf000_0000
    } else {
        0xe000_0000
    };
    let fields = random.word() & 0x01ff_f1ff;
    condition | random.pick(&[0x0c00_0000, 0x0e00_0000, 0x0e00_0010]) | fields
}

#[test]
fn wireless_mmx_runs_without_the_interpreter() {
    const SEED: u64 = 0xacc_0002;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let mut total = RegionStats::default();
    for case in 0..2_000 {
        let profile = random.pick(&xscale_cores()[1..]);
        let mut env = TestEnv::with_profile(profile);
        randomize(&mut env, &mut random);
        let body = grow_block(&env, 14, || {
            wireless_word(&mut random).to_le_bytes().to_vec()
        });
        let env = repeating(env, &body);
        let stats = check(&env, 1 + random.below(64), &|| {
            format!("case {case}: {:?} {body:02x?}", profile.isa)
        });
        total.system += stats.system;
        total.callouts += stats.callouts;
        total.exceptions += stats.exceptions;
    }
    println!("{total:?}");
    assert!(total.system > 20_000, "{total:?}");
    // In the second round of the loop, an address can be outside of RAM and an
    // instruction can find its unit disabled.
    let steps = total.callouts + total.exceptions;
    assert!(steps * 10 < total.system, "{total:?}");
}

/// The handler of the vector at address 4, and where a program is.
const HANDLER: u32 = 0x100;
const PROGRAM: u32 = 0x200;

/// A User mode program that repeats `body` 100 times, with a handler for
/// undefined instructions.
fn trapping(profile: Aarch32CoreProfile, body: &[u32], handler: &[u32]) -> TestEnv {
    let mut env = looping(profile, body);
    let code = env.memory.bytes[..body.len() * 4 + 16].to_vec();
    env.move_ram(0);
    env.takes_exceptions = true;
    env.cpu.cp15.sctlr.set_v(false);
    env.cpu.cpsr.e = false;
    env.load(PROGRAM, &code);
    env.load_words(4, &[0xea00_003d]); // b HANDLER
    env.load_words(HANDLER, handler);
    env.cpu.regs[15] = PROGRAM;
    env
}

/// What an emulator of the instruction does.
const SKIP: [u32; 2] = [
    0xe284_4001, // add r4, r4, #1
    0xe1b0_f00e, // movs pc, lr
];

/// Kernels emulate instructions, for example those of the FPA.
#[test]
fn undefined_instructions_continue_in_their_handler() {
    let [xscale, wireless, _] = xscale_cores();
    let v5 = Aarch32CoreProfile::arm926ejs(false);
    let v7 = Aarch32CoreProfile::for_isa(Aarch32Isa::V7A);
    let v8 = Aarch32CoreProfile::cortex_a32_v8a32();
    let cases = [
        (v5, 0xee01_0102),     // cdp p1, 0, c0, c1, c2, 0: adfs f0, f1, f2
        (v5, 0xed90_0100),     // ldfs f0, [r0]
        (v5, 0xed80_0100),     // stfs f0, [r0]
        (v5, 0xee00_0110),     // mcr p1, 0, r0, c0, c0, 0: flts f0, r0
        (v5, 0xee10_0110),     // mrc p1, 0, r0, c0, c0, 0
        (v5, 0xe7f0_00f0),     // udf #0
        (v5, 0xe7f0_0fff),     // UNDEFINED before ARMv6
        (v5, 0xee1f_0f11),     // mrc p15, 0, r0, c15, c1, 0
        (v7, 0xe160_0070),     // smc #0
        (v7, 0xe7ff_ffff),     // udf
        (v7, 0xec51_0002),     // mrrc p0, 0, r0, r1, c2
        (v8, 0xee01_0102),     // cdp p1, 0, c0, c1, c2, 0
        (v8, 0xe7f0_00f0),     // udf #0
        (xscale, 0xed90_1000), // wldrb wr1, [r0]
        (xscale, 0xee00_0111), // wmacu wr0, wr0, wr1
        (wireless, 0xe7f0_00f0),
    ];
    for (profile, word) in cases {
        let env = trapping(profile, &[word], &SKIP);
        let decoded = Decoder::new_arm().decode_for_isa(&word.to_le_bytes(), profile.isa);
        let label = || format!("{word:#010x} on {:?}: {decoded:?}", profile.isa);
        let mut expected = env.clone();
        interpret(&mut expected, 1);
        assert_eq!(expected.cpu.regs[15], 4, "{}", label());
        // The vector, the handler and the loop have six instructions.
        let stats = check(&env, 540, &label);
        assert_eq!(stats.exceptions, 90, "{}: {stats:?}", label());
        assert_eq!(stats.callouts, 0, "{}: {stats:?}", label());
        assert!(
            stats.interpreted_instructions < 20,
            "{}: {stats:?}",
            label()
        );
        assert!(stats.links >= 80, "{}: {stats:?}", label());
        for budget in 1..12 {
            check(&env, budget, &label);
        }
    }
}

#[test]
fn undefined_thumb_instructions_continue_in_their_handler() {
    let v4 = Aarch32CoreProfile::for_isa(Aarch32Isa::V4T);
    let v7 = Aarch32CoreProfile::for_isa(Aarch32Isa::V7A);
    let cases: [(_, &[u16]); 5] = [
        (v4, &[0xb140]),         // cbz r0, which ARMv4 does not have
        (v4, &[0xde01]),         // udf #1
        (v7, &[0xde01]),         // udf #1
        (v7, &[0xf7f1, 0x8000]), // smc #1
        (v7, &[0xec51, 0x0002]), // mrrc p0, 0, r0, r1, c2
    ];
    for (profile, halfwords) in cases {
        // LR is two bytes after the start of the instruction, whatever its
        // length is.
        let rest = halfwords.len() as u32 * 2 - 2;
        let skip = [SKIP[0], 0xe28e_e000 | rest, SKIP[1]]; // add lr, lr, #rest
        let mut env = trapping(profile, &[SELF], &skip);
        env.cpu.cpsr.t = true;
        env.cpu.regs[6] = 100;
        let mut code = halfwords.to_vec();
        code.push(0x3e01); // subs r6, #1
        let distance = code.len() as u16 + 2;
        code.extend([0xd100 | distance.wrapping_neg() & 0xff, 0xe7fe]); // bne; b .
        env.load_halfwords(PROGRAM, &code);
        let label = || format!("{halfwords:#06x?} on {:?}", profile.isa);
        // The vector, the handler and the loop have seven instructions.
        let stats = check(&env, 630, &label);
        assert_eq!(stats.exceptions, 90, "{}: {stats:?}", label());
        assert_eq!(stats.callouts, 0, "{}: {stats:?}", label());
        assert!(stats.links >= 80, "{}: {stats:?}", label());
        for budget in 1..12 {
            check(&env, budget, &label);
        }
    }
}

/// Linux gives the coprocessors to a thread when it first uses them.
#[test]
fn a_handler_can_enable_the_accumulator() {
    let enable = [
        0xee1f_7f11, // mrc p15, 0, r7, c15, c1, 0
        0xe387_7003, // orr r7, r7, #3
        0xee0f_7f11, // mcr p15, 0, r7, c15, c1, 0
        0xe25e_f004, // subs pc, lr, #4
    ];
    for profile in xscale_cores() {
        let body = [
            0xee20_1012, // mia acc0, r2, r1
            0xec5b_a000, // mra r10, r11, acc0
        ];
        let mut env = trapping(profile, &body, &enable);
        env.cpu.xscale.cpar = 0;
        let label = || format!("{:?}", profile.isa);
        let stats = check(&env, 400, &label);
        assert_eq!((stats.exceptions, stats.callouts), (1, 0), "{stats:?}");
        assert!(stats.native_instructions > 380, "{stats:?}");
    }
}

/// Where the two tasks of [`lazy_kernel`] are, and where the kernel keeps
/// their registers.
const TASKS: [u32; 2] = [0x400, 0x600];
const AREAS: [u32; 2] = [0x2000, 0x2200];
/// The save area of the task whose Wireless MMX registers the CPU has, or 0.
/// The next word has the save area of the current task.
const OWNER: u32 = 0x2400;
/// Data for loads of a task, which R10 has the address of.
const TASK_DATA: u32 = 0x3000;
/// The offsets in a save area, those of the Wireless MMX registers as in
/// Linux arch/arm/kernel/iwmmxt.S.
const SAVED_CONTROL: u32 = 0x80;
const SAVED_CORE: u32 = 0x98;

/// A kernel that switches the Wireless MMX unit lazily, with the instructions
/// of Linux arch/arm/kernel/iwmmxt.S. A task switch only disables the unit.
/// The first instruction of a task that needs it then saves those registers
/// of the last owner that wCon tells have changed.
fn lazy_kernel() -> Vec<u32> {
    // stc2 p1 or ldc2 p1: wstrw and wldrw of wCSSF, wCASF and wCGR0-wCGR3.
    let control = |word: u32| {
        [2, 3, 8, 9, 10, 11]
            .into_iter()
            .zip(SAVED_CONTROL / 4..)
            .map(move |(register, offset)| word | register << 12 | offset)
    };
    // stcl p1 or ldcl p1: wstrd and wldrd of wR0-wR15.
    let data = |word: u32| (0..16).map(move |register| word | register << 12 | register * 2);

    let mut code = vec![
        // The handler of undefined instructions.
        0xee1f_2f11, // mrc p15, 0, r2, c15, c1, 0
        0xe312_0003, // tst r2, #3
        0x1aff_fffe, // bne .
        0xe382_2003, // orr r2, r2, #3
        0xee0f_2f11, // mcr p15, 0, r2, c15, c1, 0
        0xe3a0_3b09, // mov r3, #OWNER
        0xe593_1000, // ldr r1, [r3]
        0xe593_0004, // ldr r0, [r3, #4]
        0xe583_0000, // str r0, [r3]
        0xe1a0_c00e, // mov r12, lr
        0xeb00_0000, // bl save
        0xe25c_f004, // subs pc, r12, #4
        // save: R1 has the area of the last owner, R0 that of the next one.
        0xe331_0000, // teq r1, #0
        0x0a00_001a, // beq load
        0xee11_2110, // mrc p1, 0, r2, c1, c0, 0: tmrc r2, wCon
        0xe312_0001, // tst r2, #1: CUP?
        0x0a00_0005, // beq 1f
    ];
    code.extend(control(0xfd81_0100));
    code.extend([
        0xe312_0002, // 1: tst r2, #2: MUP?
        0x0a00_000f, // beq load
    ]);
    code.extend(data(0xedc1_0100));
    // load:
    code.extend(data(0xedd0_0100));
    code.extend(control(0xfd90_0100));
    code.extend([
        0xe3a0_2000, // mov r2, #0
        0xee01_2110, // mcr p1, 0, r2, c1, c0, 0: tmcr wCon, r2
        0xe12f_ff1e, // bx lr
        // The handler of supervisor calls, which switches to the other task.
        0xe3a0_cb09, // mov r12, #OWNER
        0xe59c_0004, // ldr r0, [r12, #4]
        0xe280_1098, // add r1, r0, #SAVED_CORE
        0xe881_4ff0, // stm r1, {r4-r11, lr}
        0xe220_0c02, // eor r0, r0, #0x200
        0xe58c_0004, // str r0, [r12, #4]
        0xee1f_1f11, // mrc p15, 0, r1, c15, c1, 0
        0xe311_0003, // tst r1, #3
        0x1a00_0002, // bne 2f
        0xe59c_2000, // ldr r2, [r12]
        0xe132_0000, // teq r2, r0
        0x1a00_0001, // bne 3f
        0xe221_1003, // 2: eor r1, r1, #3
        0xee0f_1f11, // mcr p15, 0, r1, c15, c1, 0
        0xe280_1098, // 3: add r1, r0, #SAVED_CORE
        0xe891_4ff0, // ldm r1, {r4-r11, lr}
        0xe1b0_f00e, // movs pc, lr
    ]);
    code
}

/// A task that executes `body` in five rounds and `call` after each of them.
/// Then it calls the kernel forever.
fn task(body: &[u32], call: u32) -> Vec<u32> {
    let mut code = vec![
        0xe084_41e5, // add r4, r4, r5, ror #3
        0xe025_53e4, // eor r5, r5, r4, ror #7
    ];
    code.extend(body);
    code.extend([call, 0xe256_6001]); // subs r6, r6, #1
    let distance = code.len() as u32 + 2;
    code.extend([
        0x1a00_0000 | distance.wrapping_neg() & 0x00ff_ffff, // bne to the start
        0xef00_0000,                                         // svc #0
        0xeaff_fffd,                                         // b .-4
    ]);
    code
}

/// The registers of the Wireless MMX unit that a task has: wR0-wR15, wCSSF,
/// wCASF and wCGR0-wCGR3.
#[derive(Clone, Copy, Debug, PartialEq)]
struct TaskRegisters {
    data: [u64; 16],
    control: [u32; 6],
}

impl TaskRegisters {
    fn random(random: &mut Random) -> Self {
        let mut control = std::array::from_fn(|_| random.word());
        control[0] &= 0xff;
        TaskRegisters {
            data: std::array::from_fn(|_| random.next()),
            control,
        }
    }

    fn of_cpu(env: &TestEnv) -> Self {
        let unit = &env.cpu.xscale;
        let [first, second, third, fourth] = unit.wcgr;
        TaskRegisters {
            data: unit.wr,
            control: [unit.wcssf, unit.wcasf, first, second, third, fourth],
        }
    }

    fn give_to_cpu(&self, env: &mut TestEnv) {
        let unit = &mut env.cpu.xscale;
        unit.wr = self.data;
        [unit.wcssf, unit.wcasf] = [self.control[0], self.control[1]];
        unit.wcgr.copy_from_slice(&self.control[2..]);
    }

    fn saved_at(env: &TestEnv, area: u32) -> Self {
        let word = |offset: u32| env.memory.word_at(area + offset);
        TaskRegisters {
            data: std::array::from_fn(|index| {
                let offset = index as u32 * 8;
                u64::from(word(offset + 4)) << 32 | u64::from(word(offset))
            }),
            control: std::array::from_fn(|index| word(SAVED_CONTROL + index as u32 * 4)),
        }
    }

    fn save_at(&self, env: &mut TestEnv, area: u32) {
        let data = self.data.iter().flat_map(|register| {
            let [low, high] = [*register as u32, (*register >> 32) as u32];
            [low, high]
        });
        let words: Vec<u32> = data.chain(self.control).collect();
        env.load_words(area, &words);
    }
}

/// An instruction that changes nothing but registers of the Wireless MMX unit
/// for a task in `env`. It reads no core registers but R4, R5 and R10, since
/// [`lazy_kernel`] does not preserve all of them.
fn unit_word(env: &TestEnv, random: &mut Random) -> u32 {
    loop {
        let [first, second] = [0; 2].map(|_| 4 + random.below(2));
        let condition = random.pick(&[0xe000_0000, 0xf000_0000]);
        let fields = random.word();
        let word = match random.below(5) {
            // tmcrr
            0 => 0xec40_0000 | first << 16 | second << 12 | fields & 15,
            // tmia, tmiaph and tmiaxy
            1 => {
                let product = random.pick(&[0x0, 0x8, 0xc, 0xd, 0xe, 0xf]) << 16;
                0xee20_0010 | product | first << 12 | second | fields & 0x1e0
            }
            // tbcst, tinsr and tmcr
            2 => 0xee00_0010 | random.pick(&[0, 2, 3]) << 21 | first << 12 | fields & 0xf_01ef,
            // wldr of a data register
            3 if fields >> 31 == 0 => 0xed9a_0000 | fields & 0x0040_f13f,
            // wldrw of a control register
            3 => 0xfd9a_0100 | fields & 0xf03f,
            // wadd and others
            _ => condition | 0x0e00_0000 | fields & 0x00ff_f1ef,
        };
        // Only the kernel writes wCon.
        if word & 0x0fff_0fff == 0x0e01_0110 {
            continue;
        }
        let mut before = env.clone();
        before.cpu.xscale.cpar = 3;
        before.load_words(before.cpu.regs[15], &[word]);
        let mut after = before.clone();
        assert_eq!(interpret(&mut after, 1), RunExit::Budget);
        // An exception changes the mode.
        if after.cpu.regs[..15] == before.cpu.regs[..15]
            && after.cpu.cpsr.to_u32() == before.cpu.cpsr.to_u32()
            && after.memory.bytes == before.memory.bytes
        {
            return word;
        }
    }
}

/// Every instruction that changes a register of the unit tells so in wCon.
/// Otherwise a kernel that switches the unit lazily loses the register.
#[test]
fn a_kernel_can_switch_wireless_mmx_lazily() {
    const SEED: u64 = 0xacc_0003;
    const ROUNDS: u32 = 5;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    // tmcrr wRn, r4, r5; tmcr of wCSSF, wCASF and wCGR0-wCGR3 with R5.
    let everything: Vec<u32> = (0..16)
        .map(|register| 0xec45_4000 | register)
        .chain([2, 3, 8, 9, 10, 11].map(|register| 0xee00_5110 | register << 16))
        .collect();
    for case in 0..600 {
        let profile = random.pick(&xscale_cores()[1..]);
        let mut env = TestEnv::with_profile(profile);
        randomize(&mut env, &mut random);
        env.move_ram(0);
        env.takes_exceptions = true;
        env.cpu.cp15.sctlr.set_v(false);
        env.cpu.cpsr.e = false;
        env.cpu.xscale.cpar = 0;
        env.cpu.xscale.wcon = 0;
        env.cpu.regs[15] = TASKS[0];
        env.cpu.regs[6] = ROUNDS;
        env.cpu.regs[10] = TASK_DATA;

        let word = unit_word(&env, &mut random);
        let bodies = [vec![word], everything.clone()];
        let registers = [0; 2].map(|_| TaskRegisters::random(&mut random));

        // What each task calculates without the other one.
        let alone: [TaskRegisters; 2] = std::array::from_fn(|index| {
            let mut env = env.clone();
            let code = task(&bodies[index], 0xe1a0_0000); // nop
            env.load_words(TASKS[index], &code);
            env.cpu.regs[15] = TASKS[index];
            env.cpu.xscale.cpar = 3;
            registers[index].give_to_cpu(&mut env);
            let end = TASKS[index] + (code.len() as u32 - 2) * 4;
            while env.cpu.regs[15] != end {
                assert_eq!(interpret(&mut env, 1), RunExit::Budget);
            }
            TaskRegisters::of_cpu(&env)
        });

        let kernel = lazy_kernel();
        env.load_words(4, &[0xea00_003d]); // b HANDLER
        // The handler of supervisor calls is the last part of the kernel.
        let switch = HANDLER / 4 + kernel.len() as u32 - 17;
        env.load_words(8, &[0xea00_0000 | (switch - 2 - 2)]);
        env.load_words(HANDLER, &kernel);
        for index in 0..2 {
            env.load_words(TASKS[index], &task(&bodies[index], 0xef00_0000));
            registers[index].save_at(&mut env, AREAS[index]);
        }
        let mut core = env.cpu.regs[4..12].to_vec();
        core.push(TASKS[1]);
        env.load_words(AREAS[1] + SAVED_CORE, &core);
        env.load_words(OWNER, &[0, AREAS[0]]);

        let label = || format!("case {case}: {word:#010x} on {:?}", profile.isa);
        let budget = 3_000;
        let stats = check(&env, budget, &label);
        assert_eq!(stats.callouts, 0, "{}: {stats:?}", label());
        assert_eq!(interpret(&mut env, budget), RunExit::Budget, "{}", label());
        let owner = env.memory.word_at(OWNER);
        for (index, area) in AREAS.into_iter().enumerate() {
            let actual = if owner == area {
                TaskRegisters::of_cpu(&env)
            } else {
                TaskRegisters::saved_at(&env, area)
            };
            assert_eq!(actual, alone[index], "{}: task {index}", label());
        }
    }
}

/// `cargo test --release -- --ignored measure_accumulator_loop --nocapture`
#[test]
#[ignore = "measures time"]
fn measure_accumulator_loop() {
    const BUDGET: u32 = 20_000_000;
    let mut env = looping(
        xscale_cores()[0],
        &[
            0xee20_1012, // mia acc0, r2, r1
            0xee2c_3014, // miabb acc0, r4, r3
            0xe081_1003, // add r1, r1, r3
            0xe082_2004, // add r2, r2, r4
            0xec5b_a000, // mra r10, r11, acc0
            0xec4b_a000, // mar acc0, r10, r11
        ],
    );
    // The loop does not count its rounds.
    env.load_words(CODE + 24, &[0xeaff_fff8]); // b .-24
    let time = |is_native: bool| {
        let run = || {
            let mut jit = RegionJit::new();
            jit.set_enabled(is_native);
            let mut env = env.clone();
            let start = Instant::now();
            assert_eq!(env.run(&mut jit, BUDGET), RunExit::Budget);
            start.elapsed().as_nanos() as f64 / f64::from(BUDGET)
        };
        (0..3).map(|_| run()).fold(f64::INFINITY, f64::min)
    };
    let host = std::env::consts::ARCH;
    let [native, interpreted] = [true, false].map(time);
    println!(
        "[speed] guest=xscale host={host} accumulators: {native:.1} ns native, \
         {interpreted:.1} ns interpreted"
    );
}

/// A Wireless MMX store to compiled code and one to a page that cannot be
/// written.
#[test]
fn wireless_mmx_stores_are_checked_and_reported() {
    let wireless = xscale_cores()[1];
    let mut env = looping(
        wireless,
        &[
            0xedc8_1100, // wstrd wr1, [r8]
            0xedd8_2100, // wldrd wr2, [r8]
        ],
    );
    env.cpu.cpsr.e = false;
    env.set_mode(ProcessorMode::Supervisor);
    for address in [
        CODE + 0x100,
        RAM_BASE - 8,
        RAM_BASE + 0x1ff8,
        super::env::READ_ONLY,
    ] {
        env.cpu.regs[8] = address;
        check(&env, 300, &|| format!("{address:#x}"));
    }
}
