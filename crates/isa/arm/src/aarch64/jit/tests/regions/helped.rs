//! Generated programs in which the CPU executes some instructions for native
//! code: SVE, cryptography, pointer authentication, tagged memory and system
//! instructions between native ones that use the same registers.

use super::encodings::Side;
use super::programs::{
    BASES, STATUS_VALUES, compare_program, instruction, is_access, is_exclusive, native_encodings,
    program, reduce,
};
use super::*;
use crate::aarch64::jit::plan::{Execution, Planner};
use crate::aarch64::jit::tests::walker::{Encoding, Random, a64_encodings};
use rax_smir::ir::ops::{ArmRuntimeOp, OpKind};
use rax_smir::lift::ControlFlow;

/// Programs per run, unless `RAX_A64_JIT_PROGRAMS` is set.
const PROGRAMS: u64 = 300;

/// System instructions without a lasting effect on the program. The first
/// general-purpose register that each one names is X0.
const SYSTEM: [u32; 17] = [
    0xd503_211f, // pacia1716
    0xd503_215f, // pacib1716
    0xd503_219f, // autia1716
    0xd503_20bf, // sevl
    0xd500_401f, // cfinv
    0xd53b_d040, // mrs x0, tpidr_el0
    0xd51b_d040, // msr tpidr_el0, x0
    0xd53b_d060, // mrs x0, tpidrro_el0
    0xd538_0000, // mrs x0, midr_el1
    0xd538_0400, // mrs x0, id_aa64pfr0_el1
    0xd538_4100, // mrs x0, sp_el0
    0xd518_4100, // msr sp_el0, x0
    0xd538_4020, // mrs x0, elr_el1
    0xd518_4020, // msr elr_el1, x0
    0xd53b_4220, // mrs x0, daif
    0xd503_4fdf, // msr daifset, #15
    0xd503_40ff, // msr daifclr, #0
];
/// `DC ZVA, X0`.
const DC_ZVA: u32 = 0xd50b_7420;

fn sides() -> [Side; 2] {
    [true, false].map(|jit| {
        let sctlr = Setup::at(1).sctlr | SCTLR_ENIA;
        let mut side = Side::with_every_extension(sctlr, jit);
        let registers = &mut side.cpu.sysregs;
        // Without the API and APK bits, EL2 and EL3 trap the PAuth instructions.
        registers.hcr_el2 |= 3 << 40;
        registers.scr_el3 |= 3 << 16;
        registers.apiakeylo_el1 = 0x0123_4567_89ab_cdef;
        registers.apiakeyhi_el1 = 0xfedc_ba98_7654_3210;
        side
    })
}

/// Whether native code has the CPU execute `word` and continues after it.
fn is_helped(cpu: &AArch64Cpu, word: u32) -> bool {
    let planned = Planner::new(cpu).plan(CODE, word);
    planned.execution == Execution::Native
        && matches!(planned.flow, ControlFlow::NextInsn)
        && planned
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::ArmRuntime(ArmRuntimeOp::Execute { .. })))
}

/// Generates the instructions that the CPU executes.
struct Helped {
    probe: Side,
    encodings: Vec<Encoding>,
}

impl Helped {
    fn new() -> Self {
        let [_, probe] = sides();
        let random = &mut Random(0);
        let mut encodings = a64_encodings();
        encodings.retain(|encoding| {
            (0..16).any(|_| {
                let word = encoding.word(random);
                word >> 22 != 0xd500_0000 >> 22
                    && !is_exclusive(word)
                    && is_helped(&probe.cpu, word)
            })
        });
        Self { probe, encodings }
    }

    fn candidate(&self, random: &mut Random) -> u32 {
        let base = BASES.start() + random.below(4) as u32;
        match random.below(10) {
            0 => return DC_ZVA | base,
            1 => {
                let word = random.pick(&SYSTEM);
                let names_register = word & 31 == 0;
                let register = if names_register { random.below(8) } else { 0 };
                return word | register as u32;
            }
            _ => {}
        }
        let encoding = &self.encodings[random.below(self.encodings.len() as u64) as usize];
        let mut word = encoding.word(random);
        if is_access(word) {
            word = word & !(31 << 5) | base << 5;
        }
        // Few registers, so that instructions depend on each other.
        for field in [0, 16] {
            if word >> field & 31 != 31 && random.below(4) != 0 {
                word &= !(0b11000 << field);
            }
        }
        word
    }

    /// Whether `word` completes at `el` and leaves the status register values, the
    /// counter, the stack pointer and the data addresses of a program alone.
    fn completes(&mut self, word: u32, el: u8, seed: u64) -> bool {
        self.probe.prepare(word, el, seed);
        let cpu = &mut self.probe.cpu;
        for base in BASES {
            cpu.set_x(base as u8, USER_DATA + 0x800);
        }
        let kept = |cpu: &AArch64Cpu| {
            let registers: Vec<u64> = (STATUS_VALUES[0]..=*BASES.end())
                .map(|index| cpu.get_x(index as u8))
                .collect();
            (cpu.current_sp(), cpu.current_el, registers)
        };
        let before = kept(cpu);
        cpu.step_system().unwrap();
        cpu.get_pc() == CODE + 4 && kept(cpu) == before
    }

    fn next(&mut self, el: u8, random: &mut Random) -> u32 {
        loop {
            let word = self.candidate(random);
            if is_helped(&self.probe.cpu, word) && self.completes(word, el, random.next()) {
                return word;
            }
        }
    }
}

#[test]
fn programs_with_helped_instructions_match_the_interpreter() {
    let setting = |name: &str, default: u64| {
        std::env::var(name).map_or(default, |value| value.parse().unwrap())
    };
    let programs = setting("RAX_A64_JIT_PROGRAMS", PROGRAMS);
    let first = setting("RAX_A64_JIT_SWEEP_SEED", 0);
    let mut helped = Helped::new();
    let mut sides = sides();
    let encodings = native_encodings(&sides[0].cpu);
    let mut executed = 0;
    let mut failures = Vec::new();
    for index in 0..programs {
        let seed = first + index;
        let random = &mut Random(seed);
        let el = random.pick(&[0, 0, 1, 1, 2, 3]) as u8;
        let body = program(random, |random| {
            if random.below(2) == 0 {
                helped.next(el, random)
            } else {
                instruction(&sides[0].cpu, &encodings, random)
            }
        });
        let (instructions, failure) = compare_program(&mut sides, &body, el, seed);
        executed += instructions;
        if failure.is_some() {
            let (body, failure) = reduce(&mut sides, &body, el, seed);
            failures.push(format!("seed {seed} at EL{el}: {body:#010x?}: {failure}"));
            sides = self::sides();
        }
        if failures.len() == 10 {
            break;
        }
    }
    let count = sides[0].cpu.jit.stats.as_ref().unwrap().helped_instructions;
    println!(
        "{executed} instructions of {programs} programs, {count} executed by the CPU, \
         from {} encodings that it helps with",
        helped.encodings.len()
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(count > 3 * programs, "only {count} helped instructions ran");
}
