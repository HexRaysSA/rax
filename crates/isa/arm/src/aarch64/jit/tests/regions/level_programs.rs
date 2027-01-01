//! Generated programs that call and return between all exception levels, compared with
//! the interpreter.
//!
//! EL1, EL2 and EL3 have handlers of their own. They change the state that they return
//! to and the registers that decide where the next exception goes and what a level may
//! access. A program can get stuck at a trap or in an illegal state, so each one runs for
//! a limited number of instructions.

use std::sync::atomic::Ordering;

use super::encodings::{Side, difference, setting};
use super::system_programs::access;
use super::*;
use crate::aarch64::jit::tests::walker::Random;
use rax_model_arm::aarch64::control::{hcr, scr, sctlr, spsr, vector_offsets};
use rax_model_arm::common::cpu::CpuExit;

/// Programs per run, unless `RAX_A64_JIT_PROGRAMS` is set.
const PROGRAMS: u64 = 400;
/// Calls of the dispatcher for one program.
const CALLS: usize = 60;

/// The vector tables of EL1, EL2 and EL3.
const TABLES: [u64; 3] = [VECTORS, 0xb000, 0xc000];
/// Handlers of synchronous exceptions from the same level with `SP_EL0` and with its own
/// stack pointer, and from a lower level in AArch64 and in AArch32 state.
const SYNCHRONOUS: [u64; 4] = [
    vector_offsets::CURR_EL_SP0_SYNC,
    vector_offsets::CURR_EL_SPX_SYNC,
    vector_offsets::LOWER_EL_A64_SYNC,
    vector_offsets::LOWER_EL_A32_SYNC,
];
const INTERRUPT: [u64; 3] = [
    vector_offsets::CURR_EL_SP0_IRQ,
    vector_offsets::CURR_EL_SPX_IRQ,
    vector_offsets::LOWER_EL_A64_IRQ,
];
/// Instructions between two offsets.
const HANDLER_WORDS: usize = 32;

// Registers with values for system registers, which the programs do not change.
const SPSR_VALUES: [u32; 4] = [16, 17, 18, 19];
const HCR_VALUES: [u32; 2] = [20, 21];
const SCR_VALUES: [u32; 2] = [22, 23];
const SCTLR_VALUES: [u32; 2] = [24, 25];
const COUNTER: u32 = 26;
const BASES: std::ops::RangeInclusive<u8> = 27..=30;
/// The distance between two interrupts of the timer.
const INTERVAL: u8 = 13;

const ISB: u32 = 0xd503_3fdf;
const ERET: u32 = 0xd69f_03e0;
const MSR: u32 = 0xd518_0000;
const MRS: u32 = 0xd538_0000;
const SVC: u32 = 0xd400_0001;
const HVC: u32 = 0xd400_0002;
const SMC: u32 = 0xd400_0003;
const BRK: u32 = 0xd420_0000;

/// The operands of `MSR` and `MRS` for the register of `level`.
fn register_of(level: usize, crn: u32, crm: u32, op2: u32) -> u32 {
    const OP1: [u32; 3] = [0, 4, 6];
    OP1[level - 1] << 16 | crn << 12 | crm << 8 | op2 << 5
}

/// An instruction that changes a field of PSTATE or the mode.
fn change_state(random: &mut Random) -> u32 {
    let field = random.pick(&[
        0xd500_409f, // msr pan, #0
        0xd500_407f, // msr uao, #0
        0xd500_40bf, // msr spsel, #0
        0xd503_403f, // msr ssbs, #0
        0xd503_405f, // msr dit, #0
        0xd503_409f, // msr tco, #0
        0xd503_40df, // msr daifset, #0
        0xd503_40ff, // msr daifclr, #0
        0xd503_427f, // msr svcrsm, #0
        0xd503_467f, // msr svcrsmza, #0
    ]);
    let is_mask = field & 0xffff_f0df == 0xd503_40df;
    let immediate = if is_mask { 2 } else { random.below(2) as u32 };
    field | immediate << 8
}

/// An instruction that reads what exceptions have saved, or fields of PSTATE.
fn observe(random: &mut Random) -> u32 {
    let level = 1 + random.below(3) as usize;
    let register = random.pick(&[
        register_of(level, 4, 0, 0),             // spsr_elx
        register_of(level, 4, 0, 1),             // elr_elx
        register_of(level, 5, 2, 0),             // esr_elx
        register_of(level, 6, 0, 0),             // far_elx
        register_of(1, 4, 2, 2),                 // currentel
        3 << 16 | 4 << 12 | 2 << 8,              // nzcv
        3 << 16 | 4 << 12 | 2 << 8 | 2 << 5,     // svcr
        3 << 16 | 14 << 12 | 1 << 5,             // cntpct_el0
        register_of(1, 4, 1, 0),                 // sp_el0
        3 << 16 | 4 << 12 | 2 << 8 | 0b101 << 5, // dit
    ]);
    MRS | register | random.below(8) as u32
}

fn compute(random: &mut Random) -> u32 {
    let [d, n, m] = [8; 3].map(|limit| random.below(limit) as u32);
    let operands = m << 16 | n << 5 | d;
    operands
        | random.pick(&[
            0xeb00_0000, // subs xd, xn, xm
            0x8b00_0000, // add xd, xn, xm
            0xba00_0000, // adcs xd, xn, xm
            0x4e20_8400, // add vd.16b, vn.16b, vm.16b
            0x1e60_2800, // fadd dd, dn, dm
            0x4e20_cc00, // fmla vd.4s, vn.4s, vm.4s
        ])
}

fn program(random: &mut Random) -> Vec<u32> {
    let length = 4 + random.below(20) as usize;
    let mut words = Vec::new();
    while words.len() < length {
        match random.below(16) {
            0..=2 => words.extend(access(random)),
            3..=5 => words.push(compute(random)),
            6 | 7 => words.push(change_state(random)),
            8 | 9 => words.push(observe(random)),
            10 => {
                let distance = 2 + random.below(4) as u32;
                words.push(0x5400_0000 | distance << 5 | random.below(16) as u32); // b.cond
            }
            11 if random.below(4) == 0 => words.push(ERET),
            _ => words.push(random.pick(&[SVC, SVC, HVC, SMC, BRK])),
        }
    }
    // The branches skip at most four instructions.
    words.extend([NOP; 4]);
    words.push(0xd100_0400 | COUNTER << 5 | COUNTER); // sub x26, x26, #1
    let back = (words.len() as u32).wrapping_neg() & 0x7_ffff;
    words.push(0xb500_0000 | back << 5 | COUNTER); // cbnz x26, start
    words
}

/// A handler of `level`. It returns to the next instruction, which is where the return
/// address of a call leads, unless it changes SPSR.
fn handler(random: &mut Random, level: usize) -> Vec<u32> {
    let [spsr, elr] = [0, 1].map(|op2| register_of(level, 4, 0, op2));
    let esr = register_of(level, 5, 2, 0);
    let mut words = vec![
        MRS | elr | 9,
        MRS | esr | 10,
        0xd35c_7d4a, // ubfx x10, x10, #28, #4
        0x9100_112b, // add x11, x9, #4
        0xf100_155f, // cmp x10, #5: SVC, HVC or SMC
        0x9a8b_0129, // csel x9, x9, x11, eq
        MSR | elr | 9,
    ];
    for _ in 0..random.below(4) {
        match random.below(12) {
            0..=2 => words.push(MSR | spsr | random.pick(&SPSR_VALUES)),
            3 => {
                let level = 1 + random.below(level as u64) as usize;
                let register = register_of(level, 1, 0, 0);
                words.extend([MSR | register | random.pick(&SCTLR_VALUES), ISB]);
            }
            4 | 5 if level == 2 => {
                words.extend([
                    MSR | register_of(2, 1, 1, 0) | random.pick(&HCR_VALUES),
                    ISB,
                ]);
            }
            4 | 5 if level == 3 => {
                words.extend([
                    MSR | register_of(3, 1, 1, 0) | random.pick(&SCR_VALUES),
                    ISB,
                ]);
            }
            6 if level < 3 => words.push(random.pick(&[HVC, SMC])),
            7 | 8 => words.push(change_state(random)),
            9 => words.push(compute(random)),
            _ => words.extend(access(random)),
        }
    }
    words.push(ERET);
    assert!(words.len() <= HANDLER_WORDS);
    words
}

/// A handler of `level` that sets the next deadline of the timer.
fn interrupt_handler(level: usize) -> Vec<u32> {
    vec![
        0xd53b_e029,                             // mrs x9, cntpct_el0
        0x8b00_0129 | u32::from(INTERVAL) << 16, // add x9, x9, x13
        0xd51b_e249,                             // msr cntp_cval_el0, x9
        MRS | register_of(level, 4, 0, 0) | 9,   // mrs x9, spsr_elx
        ERET,
    ]
}

/// A program with its handlers by address.
struct Case {
    seed: u64,
    code: Vec<(u64, Vec<u32>)>,
}

/// SPSR for a return to one of the levels, often with an ordinary state.
fn saved_state(random: &mut Random) -> u64 {
    let mode = random.pick(&[
        spsr::EL0T,
        spsr::EL0T,
        spsr::EL0T,
        spsr::EL1H,
        spsr::EL1H,
        spsr::EL1H,
        spsr::EL1T,
        spsr::EL2H,
        spsr::EL2T,
        spsr::EL3H,
        0b0001,   // Reserved.
        0b1_0000, // User mode in AArch32 state.
    ]);
    let flags = random.next() & (spsr::N | spsr::Z | spsr::C | spsr::V);
    let fields = spsr::PAN | spsr::UAO | spsr::DIT | spsr::TCO | spsr::SSBS | spsr::I;
    let mut state = mode | flags;
    if random.below(2) == 0 {
        state |= random.next() & fields;
    }
    if random.below(8) == 0 {
        state |= random.next() & (spsr::BTYPE_MASK | spsr::IL | spsr::SS);
    }
    state
}

/// `usual` with some of the bits in `optional`, and now and then without one of its own.
fn controls(random: &mut Random, usual: u64, optional: &[u64]) -> u64 {
    let mut value = usual;
    for &bit in optional {
        if random.below(5) == 0 {
            value |= bit;
        }
    }
    if random.below(6) == 0 {
        let bits: Vec<u64> = (0..64).map(|bit| 1 << bit).collect();
        let own: Vec<u64> = bits.into_iter().filter(|bit| usual & bit != 0).collect();
        value &= !random.pick(&own);
    }
    value
}

impl Case {
    fn new(seed: u64) -> Self {
        let random = &mut Random(seed);
        let mut code = vec![(CODE, program(random))];
        for (index, table) in TABLES.into_iter().enumerate() {
            let level = index + 1;
            for offset in SYNCHRONOUS {
                code.push((table + offset, handler(random, level)));
            }
            for offset in INTERRUPT {
                code.push((table + offset, interrupt_handler(level)));
            }
        }
        Self { seed, code }
    }

    /// Where the program ends.
    fn end(&self) -> u64 {
        CODE + 4 * self.code[0].1.len() as u64
    }

    fn side(&self, jit: bool) -> Side {
        let random = &mut Random(self.seed ^ 0x1e7e1);
        let usual = Setup::at(1).sctlr;
        let mut side = Side::with_every_extension(usual, jit);
        let el = random.pick(&[0, 0, 1, 1, 2, 3]);
        side.prepare(NOP, el, self.seed);
        let cpu = &mut side.cpu;
        let memory = cpu.memory.as_mut();
        for table in TABLES {
            map_page(memory, table, (PHYSICAL + table) | PAGE | READ_ONLY);
        }
        for (start, words) in &self.code {
            for (index, &word) in words.iter().enumerate() {
                let address = PHYSICAL + start + 4 * index as u64;
                memory.write_u32(address, word).unwrap();
            }
        }
        memory.write_u32(PHYSICAL + self.end(), UDF).unwrap();

        // A lower level leaves calls of HVC and SMC to the embedder.
        cpu.config.initial_el = random.pick(&[3, 3, 3, 3, 2, 1]);
        cpu.gic = None;
        cpu.sysregs.cntp_ctl_el0 = random.below(2);
        cpu.sysregs.cntp_cval_el0 = random.below(300) * AArch64Cpu::TIMER_TICKS_PER_INSN;
        cpu.daif = random.pick(&[0, 0, 0xf]);
        cpu.sp_el = [0x400, 0x500, 0x600, 0x700].map(|offset| STACK + offset);
        for register in SPSR_VALUES {
            cpu.set_x(register as u8, saved_state(random));
        }
        let hypervisor = [
            hcr::TGE,
            hcr::E2H,
            hcr::TGE | hcr::E2H,
            hcr::TSC,
            hcr::IMO,
            hcr::TVM,
            hcr::NV,
            hcr::HCD,
        ];
        let hypervisor = HCR_VALUES.map(|_| controls(random, hcr::RW, &hypervisor));
        let monitor = [scr::SMD, scr::EEL2, scr::IRQ, scr::TWE];
        let ordinary = scr::NS | scr::RW | scr::HCE;
        let monitor = SCR_VALUES.map(|_| controls(random, ordinary, &monitor));
        let system = [sctlr::SPAN, sctlr::DSSBS, sctlr::A, sctlr::UMA];
        let system = SCTLR_VALUES.map(|_| controls(random, usual, &system) | SCTLR_M);
        for (registers, values) in [
            (HCR_VALUES, hypervisor),
            (SCR_VALUES, monitor),
            (SCTLR_VALUES, system),
        ] {
            for (register, value) in registers.into_iter().zip(values) {
                cpu.set_x(register as u8, value);
            }
        }
        // The first level is in AArch64 state, and so are those above it.
        cpu.sysregs.hcr_el2 = random.pick(&hypervisor) | hcr::RW;
        cpu.sysregs.scr_el3 = random.pick(&monitor) | scr::RW;
        for (level, table) in (1..).zip(TABLES) {
            let bank = cpu.sysregs.bank_mut(level);
            bank.vbar = table;
            bank.sctlr = random.pick(&system);
        }
        cpu.set_x(COUNTER as u8, 2 + random.below(10));
        // The handler needs five instructions.
        let interval = 6 + random.below(200);
        cpu.set_x(INTERVAL, interval * AArch64Cpu::TIMER_TICKS_PER_INSN);
        for base in BASES {
            let page = random.pick(&[USER_DATA, KERNEL_DATA, STACK, USER_READ_ONLY]);
            cpu.set_x(base, page + 16 * random.below(0x100));
        }
        cpu.update_mmu_config();
        side
    }
}

/// What the programs have done.
#[derive(Default)]
struct Coverage {
    executed: u64,
    native: u64,
    /// Changes of the exception level within regions.
    changes: u64,
    /// Returns to the dispatcher at each level.
    levels: [u64; 4],
}

/// Run `case` on both sides. Returns what differs.
fn compare_programs(case: &Case, coverage: &mut Coverage) -> Option<String> {
    let [mut native, mut direct] = [true, false].map(|jit| case.side(jit));
    let random = &mut Random(case.seed ^ 0xca11);
    let mut failure = None;
    for call in 0..CALLS {
        let start = native.cpu.get_pc();
        if start == case.end() {
            break;
        }
        let budget = random.pick(&[1, 2, 5, 17, 64, 300]);
        if native.cpu.aarch32.is_none() {
            compile_here(&mut native.cpu);
            native.cpu.jit.next_entry = NextEntry::At(start);
        }
        let el = native.cpu.current_el;
        coverage.levels[usize::from(el)] += 1;
        let (outcome, attempts) = native.cpu.step_system_accelerated(budget);
        let mut expected = Ok(CpuExit::Continue);
        for _ in 0..attempts {
            expected = direct.cpu.step_system();
        }
        coverage.executed += attempts;
        let [outcome, expected] = [&outcome, &expected].map(|exit| format!("{exit:?}"));
        let hidden = |side: &Side| {
            let cpu = &side.cpu;
            let event = cpu.event_register.load(Ordering::Relaxed);
            let is_aarch32 = cpu.aarch32.is_some();
            (cpu.sp_el, event, is_aarch32, cpu.sysregs.cntpct_el0)
        };
        let found = difference(&native, &direct)
            .or_else(|| (outcome != expected).then(|| format!("{outcome} instead of {expected}")))
            .or_else(|| {
                let [native, direct] = [hidden(&native), hidden(&direct)];
                (native != direct).then(|| format!("{native:x?} instead of {direct:x?}"))
            });
        if let Some(found) = found {
            failure = Some(format!(
                "call {call} at {start:#x} at EL{el} with a budget of {budget}, \
                 {attempts} instructions: {found}"
            ));
            break;
        }
        if outcome.starts_with("Err") {
            break;
        }
    }
    coverage.native += native_instructions(&native.cpu);
    coverage.changes += native.cpu.jit_level_changes();
    failure
}

/// Replace the instructions that `failure` does not need.
fn reduce(case: &mut Case, mut failure: String) -> String {
    let mut changed = true;
    while changed {
        changed = false;
        let sizes: Vec<usize> = case.code.iter().map(|(_, words)| words.len()).collect();
        let places = (0..sizes.len()).flat_map(|part| (0..sizes[part]).map(move |at| (part, at)));
        for (part, at) in places {
            let word = std::mem::replace(&mut case.code[part].1[at], NOP);
            if word == NOP {
                continue;
            }
            match compare_programs(case, &mut Coverage::default()) {
                Some(smaller) => {
                    failure = smaller;
                    changed = true;
                }
                None => case.code[part].1[at] = word,
            }
        }
    }
    failure
}

#[test]
fn programs_at_every_level_match_the_interpreter() {
    let programs = setting("RAX_A64_JIT_PROGRAMS", PROGRAMS);
    let first = setting("RAX_A64_JIT_SWEEP_SEED", 0);
    let mut coverage = Coverage::default();
    let mut failures = Vec::new();
    for seed in first..first + programs {
        let mut case = Case::new(seed);
        if let Some(failure) = compare_programs(&case, &mut coverage) {
            let failure = reduce(&mut case, failure);
            let code: Vec<_> = case
                .code
                .iter()
                .filter(|(_, words)| words.iter().any(|&word| word != NOP))
                .map(|(start, words)| format!("{start:#x}: {words:08x?}"))
                .collect();
            failures.push(format!("seed {seed}: {}\n{failure}", code.join("\n")));
        }
        if failures.len() == 5 {
            break;
        }
    }
    let Coverage {
        executed,
        native,
        changes,
        levels,
    } = coverage;
    println!(
        "{executed} instructions of {programs} programs, {native} in native code, \
         {changes} level changes in regions, returns at EL0 to EL3: {levels:?}"
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(native > 40 * programs, "only {native} native instructions");
    // A run that is compared with the interpreter ends at each change of the level.
    assert!(
        changes > programs || crate::aarch64::jit::verify::jit_verify_enabled(),
        "only {changes} changes of the level"
    );
    assert!(
        levels.iter().all(|&count| count > programs / 4),
        "returns at the levels: {levels:?}"
    );
}
