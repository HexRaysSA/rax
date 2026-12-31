//! Functions that call themselves inside a region.
//!
//! On an AArch64 host, their calls and returns are those of the host. The programs
//! return to their callers, to other places and out of the region, and stop at
//! every instruction.

use super::programs::setting;
use super::*;
use crate::aarch64::jit::tests::walker::Random;

/// Programs per run, unless `RAX_A64_JIT_PROGRAMS` is set.
const PROGRAMS: u64 = 60;

const PUSH: u32 = 0xa9bf_7be0; // stp x0, x30, [sp, #-16]!
const POP: u32 = 0xa8c1_7be0; // ldp x0, x30, [sp], #16
const LOAD_DEPTH: u32 = 0xf940_03e0; // ldr x0, [sp]
const LOWER_DEPTH: u32 = 0xd100_0400; // sub x0, x0, #1
const RET_X9: u32 = 0xd65f_0120;
const BR_X30: u32 = 0xd61f_03c0;
const MOV_X9_X30: u32 = 0xaa1e_03e9;
const SKIP_ONE: u32 = 0x9100_13de; // add x30, x30, #4
/// Counts the rounds of the main program in `x19`.
const NEXT_ROUND: u32 = 0xf100_0673; // subs x19, x19, #1

/// A program with places that need the address of a function.
#[derive(Default)]
struct Program {
    words: Vec<u32>,
    /// Calls, each with the number of the function.
    calls: Vec<(usize, usize)>,
    /// `ADR` instructions, the same.
    addresses: Vec<(usize, usize)>,
    functions: Vec<usize>,
}

impl Program {
    /// A call of one of `count` functions.
    fn call(&mut self, random: &mut Random, count: usize) {
        let function = random.below(count as u64) as usize;
        if random.below(4) == 0 {
            self.addresses.push((self.words.len(), function));
            self.words.extend([10, 0xd63f_0140]); // adr x10, <function>; blr x10
        } else {
            self.calls.push((self.words.len(), function));
            self.words.push(0x9400_0000); // bl <function>
        }
        // A function may return behind this instruction.
        self.compute(random);
    }

    /// An instruction that changes some of `X1` to `X8` or a value in memory.
    fn compute(&mut self, random: &mut Random) {
        let [rd, rn, rm] = [(); 3].map(|()| 1 + random.below(8) as u32);
        let slot = random.below(8) as u32;
        self.words.push(match random.below(6) {
            0 => 0xca00_0000 | rm << 16 | rn << 5 | rd,   // eor
            1 => 0xab00_0000 | rm << 16 | rn << 5 | rd,   // adds
            2 => 0x93c0_1c00 | rn << 16 | rn << 5 | rd,   // ror #7
            3 => 0xf900_0000 | slot << 10 | 23 << 5 | rd, // str [x23, #]
            4 => 0xf940_0000 | slot << 10 | 23 << 5 | rd, // ldr [x23, #]
            _ => 0x9100_0400 | slot << 11 | rn << 5 | rd, // add #
        });
    }

    /// A function that calls some of `count` functions, itself included, as long
    /// as the depth in `X0` is not 0.
    fn function(&mut self, random: &mut Random, count: usize) {
        self.functions.push(self.words.len());
        let leaf = self.words.len();
        self.words.extend([0, PUSH]); // cbz x0, <leaf>
        self.compute(random);
        self.words.push(LOWER_DEPTH);
        self.call(random, count);
        // Which calls there are depends on the data.
        let around = self.words.len();
        self.words.push(0);
        self.words.extend([LOAD_DEPTH, LOWER_DEPTH]);
        self.call(random, count);
        let distance = (self.words.len() - around) as u32;
        let bit = random.below(32) as u32;
        self.words[around] = 0x3700_0000 | bit << 19 | distance << 5 | 2; // tbnz x2, #bit
        self.compute(random);
        self.words.push(POP);
        let distance = (self.words.len() - leaf) as u32;
        self.words[leaf] = 0xb400_0000 | distance << 5;
        if random.below(3) == 0 {
            self.words.push(SKIP_ONE);
        }
        match random.below(6) {
            0 => self.words.extend([MOV_X9_X30, RET_X9]),
            1 => self.words.push(BR_X30),
            _ => self.words.push(RET),
        }
    }

    /// A program that calls its functions in several rounds.
    fn random(random: &mut Random) -> Vec<u32> {
        let mut program = Self::default();
        let count = 1 + random.below(3) as usize;
        let start = program.words.len();
        let depth = 1 + random.below(4) as u32;
        program.words.push(0xd280_0000 | depth << 5); // mov x0, #depth
        program.call(random, count);
        program.compute(random);
        program.words.push(NEXT_ROUND);
        let distance = start as i32 - program.words.len() as i32;
        program
            .words
            .push(0x5400_0001 | (distance as u32 & 0x7_ffff) << 5); // b.ne <start>
        let leave = program.words.len();
        program.words.push(0);
        for _ in 0..count {
            program.function(random, count);
        }
        program.words[leave] = 0x1400_0000 | (program.words.len() - leave) as u32;

        for (place, function) in program.calls {
            let distance = program.functions[function] as i32 - place as i32;
            program.words[place] |= distance as u32 & 0x3ff_ffff;
        }
        for (place, function) in program.addresses {
            let distance = program.functions[function] as i32 - place as i32;
            program.words[place] |= 0x1000_0000 | (distance as u32 & 0x7_ffff) << 5;
        }
        program.words
    }
}

fn new_cpu(program: &[u32], jit: bool) -> AArch64Cpu {
    let mut cpu = Setup::at(1).cpu(program, jit);
    cpu.set_x(19, 6);
    cpu.set_x(23, OTHER_DATA);
    cpu
}

#[test]
fn recursive_programs_match_the_interpreter() {
    let seed = setting("RAX_A64_JIT_SWEEP_SEED", 0);
    for number in 0..setting("RAX_A64_JIT_PROGRAMS", PROGRAMS) {
        let random = &mut Random(seed.wrapping_add(number));
        let program = Program::random(random);
        let stop = CODE + 4 * program.len() as u64;
        // The first budgets stop at most instructions, which then start regions.
        for longest in [9, 300] {
            let [mut native, mut direct] = [true, false].map(|jit| new_cpu(&program, jit));
            while native.get_pc() != stop {
                let context = format!("seed {seed}, program {number}, {:#x}", native.get_pc());
                compile_here(&mut native);
                native.jit.next_entry = NextEntry::At(native.get_pc());
                let before = native.instruction_count();
                let budget = 1 + random.below(longest);
                let (result, attempts) = native.step_system_accelerated(budget);
                result.unwrap();
                let retired = native.instruction_count() - before;
                assert!(attempts <= budget, "{context}: {attempts} of {budget}");
                assert_eq!(retired, attempts, "{context}");
                for _ in 0..retired {
                    direct.step_system().unwrap();
                }
                let state = |cpu: &AArch64Cpu| {
                    let sp = cpu.current_sp();
                    (cpu.get_pc(), sp, cpu.x, cpu.pstate_bits())
                };
                assert_eq!(
                    state(&native),
                    state(&direct),
                    "{context}: {program:#010x?}"
                );
            }
            assert_same_state(&native, &direct, &format!("program {number}"));
        }
    }
}

/// The instructions `RET Xn` of the region at the PC with another register than
/// `X30`.
#[cfg(target_arch = "aarch64")]
fn host_returns(cpu: &mut AArch64Cpu) -> usize {
    compile_here(cpu);
    let region = &cpu.jit.multi_cache[&(cpu.get_pc(), cpu.jit_mode_tag())];
    let code = region.exec.as_ptr().cast::<u32>();
    let words = (region.bytes - region.source.byte_count()) / 4;
    // SAFETY: the region owns its code, which is that long and can be read.
    let words = unsafe { std::slice::from_raw_parts(code, words) };
    let is_return = |word: u32| word & 0xffff_fc1f == 0xd65f_0000;
    let is_host_return = |&&word: &&u32| is_return(word) && word >> 5 & 31 != 30;
    words.iter().filter(is_host_return).count()
}

#[cfg(target_arch = "aarch64")]
#[test]
fn only_recursive_functions_return_with_the_host() {
    const CBZ_X0: u32 = 0xb400_0100; // cbz x0, .+32
    const CALL: u32 = 0x9400_0000;
    let call = |distance: i32| CALL | distance as u32 & 0x3ff_ffff;
    // The function starts at the first instruction.
    let recursive = [
        CBZ_X0,
        PUSH,
        LOWER_DEPTH,
        call(-3),
        LOAD_DEPTH,
        LOWER_DEPTH,
        call(-6),
        POP,
        RET,
    ];
    let mut cpu = new_cpu(&recursive, true);
    assert_eq!(host_returns(&mut cpu), 1);
    // The same calls of a leaf function.
    let mut leaf = recursive;
    leaf[3] = call(6);
    leaf[6] = call(3);
    let leaf = [&leaf[..], &[ADD_X0_1, RET]].concat();
    let mut cpu = new_cpu(&leaf, true);
    assert_eq!(host_returns(&mut cpu), 0);

    // A tree of calls does not leave native code.
    let program = [&[call(2), 0x1400_000a], &recursive[..]].concat();
    let mut cpu = compare("tree", Setup::at(1), &program, |cpu| cpu.set_x(0, 7));
    let hops = |cpu: &AArch64Cpu| cpu.jit.stats.as_ref().unwrap().hops;
    let before = hops(&cpu);
    let instructions = native_instructions(&cpu);
    cpu.set_x(0, 9);
    cpu.set_pc(CODE);
    while cpu.get_pc() != CODE + 4 * program.len() as u64 {
        cpu.step_system_accelerated(1 << 20).0.unwrap();
    }
    assert!(native_instructions(&cpu) - instructions > 5_000);
    let entries = hops(&cpu) - before;
    assert!(entries < 4, "{entries} entries");
}
