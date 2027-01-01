//! Random loops with calls, in slices and in unusual environments.
//!
//! The programs of [`super::programs`] run once from their first to their last
//! instruction with flat segments. Here a loop calls a function, so that values
//! and flags also pass over backward edges, calls and returns. The segments have
//! bases, the stack can have another size, alignment checks can be active,
//! accesses can be ordered, and a pointer can address the program itself. Native
//! code runs in slices, some of them with a single instruction. In front of a
//! slice it can lose its translations or receive a request. The machines have to
//! agree after every slice.
//!
//! `RAX_STRESS_SEED` and `RAX_STRESS_COUNT` replace the defaults.

use rax_core::sync::kick::kick_bits;
use rax_memory::ordering::HostOrdering;
use vm_memory::{Bytes, GuestAddress};

use super::super::census::differential::{Random, differences, prepare};
use super::super::census::machine::{Machine, Mode};
use super::memory::{ALIAS, ALIAS_ENTRY, LARGE_PAGE};
use super::programs::{Mixed, Scalar, code_window, hex, machines, page_tables, setting};
use super::{HLT, Pair, Stop, execute};

const SEED: u64 = 0xAD5E_2026;
/// Programs per seed and environment.
const PROGRAMS: u64 = 150;
/// Instructions after which a program ends at the latest.
const LIMIT: u64 = 400;
/// Distance between two programs. No program reaches this size.
const SPACING: u64 = 0x200;
/// Offset of the loop counter behind the operands of the programs.
const COUNTER: u64 = 0xB00;
const CR0_AM: u64 = 1 << 18;
const AC: u64 = 1 << 18;

/// Execution mode of the CPU and of the code.
#[derive(Clone, Copy)]
struct Target {
    machine: Mode,
    code: Mode,
}

impl Target {
    fn name(self) -> &'static str {
        if self.machine == self.code {
            self.code.name()
        } else {
            "compatibility"
        }
    }
}

/// A loop around `body` and around a call of `callee`.
#[derive(Clone)]
struct Program {
    body: Vec<Vec<u8>>,
    callee: Vec<Vec<u8>>,
    iterations: u8,
    /// Bytes that the callee removes from the stack.
    released: u16,
}

impl Program {
    fn new(target: Target, scalar: &mut Scalar, mixed: &mut Mixed) -> Self {
        let mut instructions = |count: usize| -> Vec<Vec<u8>> {
            (0..count)
                .map(|_| {
                    let mut insn = if target.machine == target.code && scalar.random.one_in(5) {
                        mixed.instruction()
                    } else {
                        scalar.instruction()
                    };
                    if scalar.random.one_in(12) {
                        // Segment overrides and the address size.
                        let prefixes = [0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x67];
                        insn.insert(0, scalar.random.pick(&prefixes));
                    }
                    insn
                })
                .collect()
        };
        let (body, callee) = (instructions(8), instructions(4));
        let random = &mut scalar.random;
        Self {
            body,
            callee,
            iterations: 1 + random.below(12) as u8,
            released: random.pick(&[0, 0, 0, 8]),
        }
    }

    /// Machine code. NOPs follow the random instructions, because their branches
    /// can go into the middle of an instruction.
    fn assemble(&self, target: Target) -> Vec<u8> {
        let counter = target.machine.data() + COUNTER;
        let word = if target.code.is_16_bit() { 2 } else { 4 };
        let near = |opcode: &[u8], distance: i64| {
            let mut bytes = opcode.to_vec();
            bytes.extend(&distance.to_le_bytes()[..word]);
            bytes
        };
        let on_counter = |opcode: u8, reg: u8| {
            let mut bytes = vec![opcode];
            match target.code {
                Mode::Long => bytes.extend([reg | 0x04, 0x25]),
                Mode::Protected32 => bytes.push(reg | 0x05),
                Mode::Real16 | Mode::Virtual8086 => bytes.push(reg | 0x06),
            }
            bytes.extend(&counter.to_le_bytes()[..word]);
            bytes
        };
        // MOV BYTE [counter], iterations; L: body; CALL callee;
        // DEC BYTE [counter]; JNZ L; HLT; callee: ...; RET released; HLT.
        let mut code = on_counter(0xC6, 0);
        code.push(self.iterations);
        let start = code.len();
        code.extend(self.body.concat());
        code.extend([0x90; 8]);
        let decrement = on_counter(0xFE, 0x08);
        let jump = 2 + word;
        code.extend(near(&[0xE8], (decrement.len() + jump + 1) as i64));
        code.extend(decrement);
        let end = code.len() + jump;
        code.extend(near(&[0x0F, 0x85], start as i64 - end as i64));
        code.push(HLT);
        code.extend(self.callee.concat());
        code.extend([0x90; 8]);
        code.push(0xC2);
        code.extend(self.released.to_le_bytes());
        code.push(HLT);
        assert!(code.len() < SPACING as usize);
        code
    }

    fn describe(&self) -> String {
        format!(
            "{} iterations, RET {}, body:\n{}callee:\n{}",
            self.iterations,
            self.released,
            hex(&self.body),
            hex(&self.callee)
        )
    }
}

/// Choose the environment of a program at the linear address `pc`. Both machines
/// get the same `random`.
fn configure(machine: &mut Machine, target: Target, pc: u64, code_len: usize, mut random: Random) {
    let cpu = &mut machine.cpu;
    let ordering = random.pick(&[
        HostOrdering::Relaxed,
        HostOrdering::Relaxed,
        HostOrdering::AcquireRelease,
        HostOrdering::Barriers,
    ]);
    cpu.mmu.set_host_ordering(ordering);
    let sregs = &mut cpu.sregs;
    if target.machine != target.code {
        // Compatibility mode has 32-bit registers.
        (sregs.cs.l, sregs.cs.db) = (false, true);
        for segment in [
            &mut sregs.ds,
            &mut sregs.es,
            &mut sregs.fs,
            &mut sregs.gs,
            &mut sregs.ss,
        ] {
            segment.db = true;
        }
        for register in 0..8 {
            let value = cpu.get_reg(register, 8);
            cpu.set_reg(register, value & 0xFFFF_FFFF, 8);
        }
    }
    let sregs = &mut cpu.sregs;
    // Small offsets from these bases do not reach the page tables.
    let bases: &[u64] = match target.code {
        Mode::Real16 | Mode::Virtual8086 => &[0, 0x10, 0x100, 0xFF0],
        Mode::Long | Mode::Protected32 => &[0, 0, 0x10, 0x801, 0x5000, 0xFFFF_FFF0],
    };
    for segment in [&mut sregs.fs, &mut sregs.gs] {
        segment.base = random.pick(bases) & 0xFFFF;
    }
    if target.code != Mode::Long && random.one_in(2) {
        for segment in [
            &mut sregs.ds,
            &mut sregs.es,
            &mut sregs.ss,
            &mut sregs.fs,
            &mut sregs.gs,
        ] {
            segment.base = random.pick(bases);
        }
        if target.code == Mode::Real16 {
            // The same segments in real and in protected mode.
            sregs.cr0 |= u64::from(random.one_in(2));
        }
        sregs.ss.db ^= target.code != Mode::Virtual8086 && random.one_in(4);
        // Another code segment gives the same code other offsets.
        sregs.cs.base = random.pick(&[0, 0x10, 0x3000]);
    }
    cpu.regs.rip = pc - cpu.sregs.cs.base;
    if target.code != Mode::Real16 && random.one_in(8) {
        cpu.sregs.cr0 |= CR0_AM;
        cpu.regs.rflags |= AC;
        if target.code != Mode::Virtual8086 {
            cpu.sregs.cs.selector |= 3;
            cpu.sregs.ss.selector |= 3;
        }
    }
    if random.one_in(6) {
        // Stores change the program, also through another mapping of its page.
        let register = random.pick(&[3, 6, 7]);
        let mut address = pc + random.below(code_len) as u64;
        if target.machine == Mode::Long && random.one_in(2) {
            let entry = GuestAddress(ALIAS_ENTRY);
            machine.memory.write_obj(LARGE_PAGE, entry).unwrap();
            address += ALIAS;
        }
        cpu.set_reg(register, address, 8);
    }
}

/// Change what native code has cached, as other processors and devices do.
fn disturb(machine: &mut Machine, random: &mut Random) {
    let cpu = &mut machine.cpu;
    match random.below(16) {
        0 => cpu.mmu.flush_tlb(),
        1 => cpu.kick.raise(kick_bits::TLB),
        2 => cpu.kick.raise(kick_bits::TLB | kick_bits::SMC),
        3 => cpu.kick.raise(kick_bits::IRQ),
        _ => {}
    }
}

/// Run both machines in slices until the program ends.
fn run_in_slices(pair: &mut Pair, mut random: Random) -> (Stop, Vec<String>) {
    let mut retired = 0;
    loop {
        let size = random.pick(&[1, 1, 2, 3, 5, 17, 64, LIMIT]);
        let size = size.min(LIMIT - retired);
        disturb(&mut pair.native, &mut random);
        let native = execute(&mut pair.native, size, true);
        pair.native.cpu.kick.take(kick_bits::IRQ);
        let direct = execute(&mut pair.direct, size, false);
        let mut found = differences(&pair.native, &pair.direct, 0, &[]);
        if native != direct {
            found.push(format!("native {native:?} interpreter {direct:?}"));
        }
        retired += direct.retired;
        let ended = direct.reason != "limit" || retired >= LIMIT;
        if ended && found.is_empty() {
            found = pair.differences();
        }
        if ended || !found.is_empty() {
            if !found.is_empty() {
                found.push(format!("slice of {size} up to instruction {retired}"));
            }
            let reason = direct.reason;
            return (Stop { reason, retired }, found);
        }
    }
}

/// Put `program` at `pc` and give both machines the state for `seed`.
fn load_program(pair: &mut Pair, target: Target, pc: u64, seed: u64, program: &Program) {
    let code = program.assemble(target);
    pair.load_random(pc, &code);
    pair.both(|machine| {
        prepare(machine, pc, seed & 0xFF);
        configure(machine, target, pc, code.len(), Random(seed));
    });
}

/// Whether the interpreter disagrees with itself. The programs contain no
/// RDTSC, RDTSCP or RDPMC, but a store can turn another instruction into one.
fn reads_a_clock(target: Target, pc: u64, seed: u64, program: &Program) -> bool {
    let mut pair = machines(target.machine, |_| {});
    load_program(&mut pair, target, pc, seed, program);
    let first = execute(&mut pair.native, LIMIT, false);
    let second = execute(&mut pair.direct, LIMIT, false);
    first != second || !pair.differences().is_empty()
}

/// Run `program` at `pc`. Results do not count if it changes page tables without
/// an invalidation, because each machine may then use the old translations for as
/// long as it likes.
fn run_program(
    pair: &mut Pair,
    target: Target,
    pc: u64,
    seed: u64,
    program: &Program,
) -> (Stop, Vec<String>) {
    load_program(pair, target, pc, seed, program);
    let tables = page_tables(&pair.direct);
    let (mut stop, mut found) = run_in_slices(pair, Random(seed ^ 0x51CE));
    if page_tables(&pair.direct) != tables {
        stop.reason = "changed page tables".to_string();
        found.clear();
    }
    (stop, found)
}

/// Remove instructions as long as the machines still disagree.
fn minimize(target: Target, pc: u64, seed: u64, program: &Program) -> Program {
    let mut program = program.clone();
    let differs = |program: &Program| {
        let mut pair = machines(target.machine, |_| {});
        let (_, found) = run_program(&mut pair, target, pc, seed, program);
        !found.is_empty()
    };
    let parts: [fn(&mut Program) -> &mut Vec<Vec<u8>>; 2] =
        [|program| &mut program.body, |program| &mut program.callee];
    for part in parts {
        let mut index = 0;
        while index < part(&mut program).len() {
            let mut shorter = program.clone();
            part(&mut shorter).remove(index);
            if differs(&shorter) {
                program = shorter;
            } else {
                index += 1;
            }
        }
    }
    program
}

fn compare(target: Target) {
    let seed = setting("RAX_STRESS_SEED", SEED);
    let count = setting("RAX_STRESS_COUNT", PROGRAMS);
    let mut scalar = Scalar {
        mode: target.code,
        random: Random(seed),
    };
    let mut mixed = Mixed::new(target.code, seed);
    let mut random = Random(seed ^ 0xC0DE);
    let (first, last) = code_window(target.machine);
    let mut pair = machines(target.machine, |_| {});
    let mut pc = first;
    let (mut retired, mut ended, mut clocks) = (0, 0, 0);
    for index in 0..count {
        if pc + 2 * SPACING > last {
            pair = machines(target.machine, |_| {});
            pc = first;
        }
        let entry = pc + random.below(0x40) as u64;
        pc += SPACING + 0x40;
        let program = Program::new(target, &mut scalar, &mut mixed);
        let state = random.next();
        let (stop, found) = run_program(&mut pair, target, entry, state, &program);
        if !found.is_empty() && reads_a_clock(target, entry, state, &program) {
            clocks += 1;
            pair = machines(target.machine, |_| {});
            continue;
        }
        if !found.is_empty() {
            let shorter = minimize(target, entry, state, &program);
            let mut fresh = machines(target.machine, |_| {});
            let (_, differences) = run_program(&mut fresh, target, entry, state, &shorter);
            panic!(
                "{} seed={seed} program={index} state={state:#x} pc={entry:#x} {stop:?}\n\
                 {found:#?}\n{}\nshortest program that differs:\n{}{differences:#?}",
                target.name(),
                program.describe(),
                shorter.describe()
            );
        }
        retired += stop.retired;
        ended += u64::from(stop.reason == "end");
        if !matches!(stop.reason.as_str(), "end" | "limit") {
            pair = machines(target.machine, |_| {});
        }
    }
    println!(
        "[stress] {} seed={seed} programs={count} complete={ended} clocks={clocks} \
         retired={retired}",
        target.name()
    );
    assert!(retired > 10 * count, "the programs end too early");
    assert!(clocks <= 1 + count / 1000, "too many programs do not count");
}

#[test]
fn mode64_loops_match_the_interpreter_in_slices() {
    compare(Target {
        machine: Mode::Long,
        code: Mode::Long,
    });
}

#[test]
fn compatibility_mode_loops_match_the_interpreter_in_slices() {
    compare(Target {
        machine: Mode::Long,
        code: Mode::Protected32,
    });
}

#[test]
fn mode32_loops_match_the_interpreter_in_slices() {
    compare(Target {
        machine: Mode::Protected32,
        code: Mode::Protected32,
    });
}

#[test]
fn mode16_loops_match_the_interpreter_in_slices() {
    compare(Target {
        machine: Mode::Real16,
        code: Mode::Real16,
    });
}

#[test]
fn virtual_8086_loops_match_the_interpreter_in_slices() {
    compare(Target {
        machine: Mode::Virtual8086,
        code: Mode::Virtual8086,
    });
}
