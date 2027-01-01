//! Generated programs of native instructions with loops and branches, compared
//! with the interpreter.
//!
//! The sweep over single encodings cannot find a value that native code keeps in
//! the wrong place between two instructions. These programs mix registers,
//! flags, memory accesses that fault, and region entries and exits at every
//! position. A failing program is reduced to the instructions that it needs.

use super::alternate_floats::on_every_host;
use super::encodings::{Side, difference, every_extension};
use super::tags::tag_data;
use super::*;
use crate::aarch64::execute::{simd, sve};
use crate::aarch64::jit::plan::{Execution, Planner};
use crate::aarch64::jit::tests::walker::{Encoding, Random, a64_encodings};
use crate::aarch64::jit::words::is_scalable;
use rax_model_arm::common::cpu::{ArmError, CpuExit};
use rax_smir::ir::ops::{ArmRuntimeOp, OpKind};
use rax_smir::ir::types::{ArchReg, ArmReg, VReg};
use rax_smir::lift::ControlFlow;

/// Programs per run, unless `RAX_A64_JIT_PROGRAMS` is set.
const PROGRAMS: u64 = 1500;
/// Registers that hold values for FPSR, FPCR and again FPCR.
pub(super) const STATUS_VALUES: [u32; 3] = [23, 24, 25];
/// Counts the iterations of a program.
const COUNTER: u32 = 26;
/// Registers that hold data addresses.
pub(super) const BASES: std::ops::RangeInclusive<u32> = 27..=30;
/// Entries of one program, each at the PC where the previous one stopped.
const ENTRIES: usize = 12;
/// Instructions that the interpreter runs to record the paths of a program.
const PRACTISE: usize = 200;

pub(super) fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |value| value.parse().unwrap())
}

/// Whether the word is a load or store. SVE has its own encodings for them.
pub(super) fn is_access(word: u32) -> bool {
    word >> 25 & 0b0101 == 0b0100 || word >> 25 & 15 == 0b0010 && word >> 31 != 0
}

/// Whether the word is an integer instruction or an access of a
/// general-purpose register, which most real code consists of.
fn is_common(word: u32) -> bool {
    matches!(word >> 25 & 15, 0b0101 | 0b1000 | 0b1001 | 0b1101) || is_access(word)
}

/// Whether the program keeps its status register values, its loop counter and
/// its data addresses with the destination `register` of `word`. Writeback may
/// move an address.
fn is_allowed_destination(register: VReg, word: u32) -> bool {
    match register {
        VReg::Arch(ArchReg::Arm(ArmReg::Sp)) => false,
        VReg::Arch(ArchReg::Arm(ArmReg::X(number))) => {
            let number = u32::from(number);
            let writeback = is_access(word) && number == word >> 5 & 31 && number != word & 31;
            number < STATUS_VALUES[0] || writeback && number > COUNTER
        }
        _ => true,
    }
}

/// `word`, if a region runs it natively and it leaves the loop intact.
fn admit(cpu: &AArch64Cpu, word: u32) -> Option<u32> {
    let planned = Planner::new(cpu).plan(CODE, word);
    let native = planned.execution == Execution::Native
        && matches!(
            planned.flow,
            ControlFlow::NextInsn | ControlFlow::Fallthrough
        );
    // The planner lets the interpreter run instructions that it does not know,
    // and many of these are not allocated or change the system state.
    let interpreted = planned
        .ops
        .iter()
        .any(|op| matches!(op.kind, OpKind::ArmRuntime(ArmRuntimeOp::Execute { .. })));
    let allowed = planned
        .ops
        .iter()
        .flat_map(|op| op.kind.dests())
        .all(|register| is_allowed_destination(register, word));
    (native && !interpreted && allowed).then_some(word)
}

/// Encodings that a region of `cpu` can run natively: all of them, and those of
/// common instructions.
pub(super) fn native_encodings(cpu: &AArch64Cpu) -> [Vec<Encoding>; 2] {
    let random = &mut Random(0);
    let select = |common: bool, random: &mut Random| {
        let mut encodings = a64_encodings();
        encodings.retain(|encoding| {
            (0..16).any(|_| {
                let word = encoding.word(random);
                (!common || is_common(word)) && admit(cpu, word).is_some()
            })
        });
        encodings
    };
    [select(false, random), select(true, random)]
}

pub(super) fn instruction(
    cpu: &AArch64Cpu,
    encodings: &[Vec<Encoding>; 2],
    random: &mut Random,
) -> u32 {
    loop {
        let encodings = &encodings[random.below(2) as usize];
        let encoding = &encodings[random.below(encodings.len() as u64) as usize];
        let mut word = encoding.word(random);
        if is_access(word) && random.below(16) != 0 {
            let base = BASES.start() + random.below(4) as u32;
            word = word & !(31 << 5) | base << 5;
        }
        // Few registers, so that instructions depend on each other.
        if random.below(2) == 0 {
            let fields: &[u32] = if is_access(word) { &[0] } else { &[0, 5, 16] };
            for field in fields {
                if word >> field & 31 != 31 {
                    word &= !(0b11000 << field);
                }
            }
        }
        // Elements at random addresses fault, which ends the program.
        if is_exclusive(word) || cpu.accessed_elements(word).is_some() && random.below(32) != 0 {
            continue;
        }
        if let Some(word) = admit(cpu, word) {
            return word;
        }
    }
}

/// Whether the word is a load-exclusive or a store-exclusive.
pub(super) fn is_exclusive(word: u32) -> bool {
    word & 0x3f80_0000 == 0x0800_0000 && (word >> 21 & 1 == 0 || word >> 31 != 0)
}

/// A load-exclusive, sometimes an addition, a store-exclusive and `CLREX`.
///
/// Whether another store to the address between the two makes the second one
/// fail is IMPLEMENTATION DEFINED, so there is none, and `CLREX` keeps later
/// iterations from finding an armed monitor after a branch.
fn exclusive_sequence(random: &mut Random) -> Vec<u32> {
    let size = random.below(4) as u32;
    let base = BASES.start() + random.below(4) as u32;
    let other = if random.below(8) == 0 { size ^ 1 } else { size };
    let [value, status, load_order, store_order] =
        [8, 8, 2, 2].map(|limit| random.below(limit) as u32);
    let status = if status == value { 9 } else { status };
    let mut words = vec![size << 30 | 0x085f_7c00 | load_order << 15 | base << 5 | value];
    if random.below(2) == 0 {
        words.push(0x9100_0400 | value << 5 | value); // add value, value, #1
    }
    let store = 0x0800_7c00 | status << 16 | store_order << 15 | base << 5 | value;
    words.extend([other << 30 | store, 0xd503_3f5f]);
    words
}

/// An instruction that uses or changes SP, which mostly stays a multiple of 16.
fn stack_instruction(random: &mut Random) -> u32 {
    let register = random.below(8) as u32;
    let second = 8 + random.below(8) as u32;
    let units = random.below(4) as u32;
    match random.below(16) {
        0 | 1 => 0x9100_03ff | units << 14, // add sp, sp, #units * 16
        2 | 3 => 0xd100_03ff | units << 14, // sub sp, sp, #units * 16
        4 | 5 => 0xf940_03e0 | units << 10 | register, // ldr register, [sp, #units * 8]
        6 | 7 => 0xf900_03e0 | units << 10 | register, // str register, [sp, #units * 8]
        8 | 9 => 0xa9bf_03e0 | second << 10 | register, // stp register, second, [sp, #-16]!
        10 | 11 => 0xa8c1_03e0 | second << 10 | register, // ldp register, second, [sp], #16
        12 | 13 => 0x9100_03e0 | register,  // mov register, sp
        14 => 0x9100_001f | BASES.start() << 5, // mov sp, base
        _ => random.pick(&[0x9100_23ff, 0xd100_23ff]), // add and sub sp, sp, #8
    }
}

/// `ADR` and an indirect branch to its result, which can skip instructions.
fn indirect_branch(random: &mut Random) -> [u32; 2] {
    const TARGET_REGISTER: u32 = 9;
    let distance = 2 + random.below(6) as u32;
    // `BLR` replaces a data address, so it is rare.
    let branch = random.pick(&[
        0xd61f_0000, // br
        0xd61f_0000,
        0xd65f_0000, // ret
        0xd65f_0000,
        0xd63f_0000, // blr
    ]);
    [
        0x1000_0000 | distance << 5 | TARGET_REGISTER,
        branch | TARGET_REGISTER << 5,
    ]
}

/// An access of FPCR, FPSR or NZCV, which native code keeps in host registers
/// between the instructions that use them.
fn status_access(random: &mut Random) -> u32 {
    let register = random.below(8) as u32;
    let [status, controls @ ..] = STATUS_VALUES;
    let status = random.pick(&[status, 31]);
    let control = random.pick(&[controls[0], controls[1], 31]);
    match random.below(8) {
        0 | 1 => 0xd51b_4400 | control,  // msr fpcr, control
        2 => 0xd53b_4400 | register,     // mrs register, fpcr
        3 | 4 => 0xd53b_4420 | register, // mrs register, fpsr
        5 => 0xd51b_4420 | status,       // msr fpsr, status
        6 => 0xd53b_4200 | register,     // mrs register, nzcv
        _ => 0xd51b_4200 | register,     // msr nzcv, register
    }
}

/// A loop over the instructions of `next`. Some are skipped by a forward branch.
pub(super) fn program(random: &mut Random, mut next: impl FnMut(&mut Random) -> u32) -> Vec<u32> {
    let length = 2 + random.below(30) as usize;
    let mut words = Vec::new();
    while words.len() < length {
        if random.below(16) == 0 {
            words.extend(exclusive_sequence(random));
        } else if random.below(12) == 0 {
            words.push(stack_instruction(random));
        } else if random.below(24) == 0 {
            words.extend(indirect_branch(random));
        } else if random.below(16) == 0 {
            words.push(status_access(random));
        } else if random.below(8) == 0 {
            let distance = 2 + random.below(5) as u32;
            let register = random.below(8) as u32;
            let bit = random.below(64) as u32;
            words.push(match random.below(4) {
                0 | 1 => 0x5400_0000 | distance << 5 | random.below(16) as u32,
                2 => {
                    let form = random.pick(&[0x3400_0000, 0x3500_0000, 0xb400_0000, 0xb500_0000]);
                    form | distance << 5 | register
                }
                _ => {
                    let form = random.pick(&[0x3600_0000, 0x3700_0000]);
                    form | (bit >> 5) << 31 | (bit & 31) << 19 | distance << 5 | register
                }
            });
        } else {
            words.push(next(random));
        }
    }
    words
}

/// `body` in a loop. Its branches can skip up to five instructions, which the
/// padding after the loop covers.
fn code(body: &[u32]) -> Vec<u32> {
    let mut words = vec![NOP; 4];
    words.splice(0..0, body.iter().copied());
    words.push(0xd100_0400 | COUNTER << 5 | COUNTER); // sub x26, x26, #1
    let back = (words.len() as u32).wrapping_neg() & 0x7_ffff;
    words.push(0xb500_0000 | back << 5 | COUNTER); // cbnz x26, start
    words.extend([ADD_X0_1, UDF]);
    words
}

fn prepare(side: &mut Side, body: &[u32], el: u8, seed: u64) {
    side.prepare(NOP, el, seed);
    let random = &mut Random(seed ^ 0x5eed);
    let cpu = &mut side.cpu;
    for (index, word) in code(body).into_iter().enumerate() {
        let address = PHYSICAL + CODE + 4 * index as u64;
        cpu.memory.write_u32(address, word).unwrap();
    }
    // An earlier difference must not show again.
    let registers = &mut cpu.sysregs.el1;
    [registers.esr, registers.far, registers.elr, registers.spsr] = [0; 4];
    if random.below(4) != 0 {
        cpu.fpcr = 0;
    }
    // A program seldom ends because streaming mode forbids an instruction.
    if random.below(8) != 0 && body.iter().any(|&word| is_forbidden(word)) {
        cpu.svcr &= 2;
    }
    let [status, controls @ ..] = STATUS_VALUES;
    cpu.set_x(status as u8, random.next());
    for control in controls {
        // FZ16, RMode, FZ, DN and AHP. `Side::prepare` explains why not the other
        // fields.
        let value = random.pick(&[0x8, 0x40, 0x80, 0xc0, 0x100, 0x148, 0x200, 0x400, 0x788]);
        cpu.set_x(control as u8, value << 16);
    }
    cpu.set_x(COUNTER as u8, 1 + random.below(12));
    for base in BASES {
        let page = random.pick(&[USER_DATA, STACK, OTHER_DATA]);
        let offset = match random.below(4) {
            0 => random.below(0x1000),
            1 => 0xfc0 + random.below(0x40),
            _ => 16 * random.below(0x100),
        };
        cpu.set_x(base as u8, page + offset);
    }
    if cpu.memory.has_allocation_tags() {
        tag_data(cpu, BASES, random.below(16));
    }
    cpu.clear_jit_cache();
    // Some accesses do not compare their page with the recent one of the register.
    if random.below(2) == 0 {
        let accesses = (0..body.len() as u64).filter(|_| random.below(3) == 0);
        let accesses = accesses.map(|index| CODE + 4 * index).collect();
        cpu.jit.translations.add_scattered(&accesses);
    }
}

/// Run the region at the PC for at most `budget` instructions, and the
/// interpreter for as many. Returns the count, 0 at the end of the program.
fn advance(native: &mut Side, direct: &mut Side, budget: u64) -> u64 {
    let mode = native.cpu.jit_mode_tag();
    let Some(region) = native.cpu.jit_promote_head(mode) else {
        return 0;
    };
    let burst = native.cpu.jit_run_fast_chain(region, budget, false);
    let fault = match burst.fallback_exit {
        Some(Err(fault)) => Some(fault),
        Some(Ok(CpuExit::Undefined(word))) => Some(ArmError::UndefinedInstruction(word)),
        _ => None,
    };
    let attempts = burst.attempts + u64::from(fault.is_some());
    if let Some(fault) = fault {
        native.cpu.deliver_fault(fault).unwrap();
    }
    for _ in 0..attempts {
        direct.cpu.step_system().unwrap();
    }
    attempts
}

/// Let the interpreter record which instructions the program executes and where
/// its branches lead, as it does before it compiles a region.
fn practise(side: &mut Side, body: &[u32], el: u8, seed: u64) {
    prepare(side, body, el, seed);
    let cpu = &mut side.cpu;
    for _ in 0..PRACTISE {
        let pc = cpu.get_pc();
        cpu.jit.executed.insert(pc);
        if cpu.step_system().is_err() {
            // The comparison checks which instructions the interpreter lacks.
            break;
        }
    }
}

/// How native code differs from the interpreter in the program `body`. Every
/// second seed has a record of the program from before.
pub(super) fn compare_program(
    sides: &mut [Side; 2],
    body: &[u32],
    el: u8,
    seed: u64,
) -> (u64, Option<String>) {
    for side in sides.iter_mut() {
        side.cpu.jit.executed = Default::default();
        if seed % 2 != 0 {
            practise(side, body, el, seed);
        }
    }
    let [native, direct] = sides;
    prepare(native, body, el, seed);
    prepare(direct, body, el, seed);
    let random = &mut Random(seed ^ 0xb4d9);
    let end = CODE + 4 * code(body).len() as u64;
    let mut executed = 0;
    for entry in 0..ENTRIES {
        let start = native.cpu.get_pc();
        if start >= end {
            break;
        }
        let budget = random.pick(&[1, 3, 17, 64, 1000]);
        let attempts = advance(native, direct, budget);
        executed += attempts;
        if let Some(difference) = difference(native, direct) {
            let context = format!(
                "entry {entry} at {start:#x} with a budget of {budget}, \
                 {attempts} instructions: {difference}"
            );
            return (executed, Some(context));
        }
        // The interpreter runs an access that faults or needs a device.
        if attempts == 0 && !interpret(native, direct, body) {
            break;
        }
    }
    (executed, None)
}

/// Let the interpreter execute one instruction on both sides. Returns `false` if
/// it lacks the instruction for vectors of 256 bits. No such instruction is in
/// `body`, but a store can write one through the writable mapping of the code.
fn interpret(native: &mut Side, direct: &mut Side, body: &[u32]) -> bool {
    let address = PHYSICAL + native.cpu.get_pc();
    let results = [native, direct].map(|side| {
        let word = side.cpu.memory.read_u32(address);
        (word.ok(), side.cpu.step_system())
    });
    match results {
        [(Some(first), Err(_)), (Some(second), Err(_))] => {
            assert_eq!(first, second, "different code at {address:#x}");
            assert!(!body.contains(&first), "{first:#010x} has no native form");
            false
        }
        [(_, Ok(_)), (_, Ok(_))] => true,
        [first, second] => panic!("at {address:#x}: {first:x?} and {second:x?}"),
    }
}

/// Replace the instructions that a failure does not need.
pub(super) fn reduce(sides: &mut [Side; 2], body: &[u32], el: u8, seed: u64) -> (Vec<u32>, String) {
    let mut body = body.to_vec();
    let mut failure = compare_program(sides, &body, el, seed).1.unwrap();
    let mut changed = true;
    while changed {
        changed = false;
        for index in 0..body.len() {
            if body[index] == NOP {
                continue;
            }
            let word = std::mem::replace(&mut body[index], NOP);
            match compare_program(sides, &body, el, seed).1 {
                Some(smaller) => {
                    failure = smaller;
                    changed = true;
                }
                None => body[index] = word,
            }
        }
    }
    (body, failure)
}

/// Add an instruction that changes in every iteration, and the instructions that
/// change it: they write to the code through its writable mapping `UNMAPPED` and
/// make the new instruction visible.
fn patch_itself(random: &mut Random, body: &mut Vec<u32>) {
    let first = random.below(body.len() as u64 + 1) as usize;
    let second = random.below(body.len() as u64 + 1) as usize;
    let target = first.min(second);
    let patch = |target: usize| {
        [
            0x5280_0009 | (UNMAPPED as u32 + 4 * target as u32) << 5, // mov w9, #target
            0xb940_012a,                                              // ldr w10, [x9]
            0x5216_054a, // eor w10, w10, #0xc00, which exchanges #1 and #2
            0xb900_012a, // str w10, [x9]
            0xd50b_7b29, // dc cvau, x9
            0xd503_3b9f, // dsb ish
            0xd50b_7529, // ic ivau, x9
            0xd503_3b9f, // dsb ish
            0xd503_3fdf, // isb
        ]
    };
    // The changing instruction is behind or in front of the others.
    if first < second {
        body.splice(second..second, patch(target));
        body.insert(target, ADD_X0_1);
    } else {
        body.insert(first, ADD_X0_1);
        body.splice(second..second, patch(first + patch(0).len()));
    }
}

/// An access close to one of three addresses, or an instruction that moves one
/// of the addresses to the neighbourhood of another one.
fn neighbouring_access(random: &mut Random) -> u32 {
    let base = random.pick(&[27, 27, 28, 31]) << 5;
    let register = random.below(16) as u32;
    // Loads of equal registers are not a valid pair.
    let pair = ((register + 1) % 16) << 10 | register;
    let load = random.below(2) as u32;
    let near = random.below(12) as u32;
    let distance = random.below(96) as i32 - 48;
    let scaled = (distance / 8) as u32;
    match random.below(16) {
        // LDR, LDRS and STR of all sizes, with a scaled and an unscaled offset.
        form @ 0..=6 => {
            let size = random.pick(&[0, 1, 2, 2, 3, 3, 3]);
            let operations = [4, 4, 3, 2][size as usize];
            let operation = random.below(operations) as u32;
            let word = size << 30 | operation << 22 | base | register;
            if form < 5 {
                word | 0x3900_0000 | near << 10
            } else {
                word | 0x3800_0000 | (distance as u32 & 0x1ff) << 12
            }
        }
        // LDP and STP of W and X registers.
        form @ 7..=9 => {
            let wide = u32::from(form != 7) << 31;
            0x2900_0000 | wide | load << 22 | (scaled & 0x7f) << 15 | base | pair
        }
        10 => 0xfd00_0000 | load << 22 | near << 10 | base | register, // d register
        11 => 0x3d80_0000 | load << 22 | near << 10 | base | register, // q register
        // LDP and STP of S, D and Q registers.
        12 => {
            let size = random.below(3) as u32;
            0x2d00_0000 | size << 30 | load << 22 | (scaled & 0x7f) << 15 | base | pair
        }
        // LDR and STR of an X register that move the address behind the access.
        13 => {
            let moved = random.pick(&[27, 28]) << 5;
            0xf800_0400 | load << 22 | (distance as u32 & 0x1ff) << 12 | moved | register
        }
        // ADD and SUB with an immediate.
        _ => {
            let operation = random.pick(&[0x9100_0000, 0xd100_0000]);
            let amount = random.below(64) as u32;
            operation | amount << 10 | base | random.pick(&[27, 28])
        }
    }
}

/// Add accesses that lie close to each other, so that several can use one
/// address translation. Many cross into a page with other permissions.
pub(super) fn access_neighbours(random: &mut Random, body: &mut Vec<u32>) {
    for _ in 0..4 + random.below(24) {
        let position = random.below(body.len() as u64 + 1) as usize;
        // There is no store between the two instructions of an exclusive sequence.
        let before = &body[position.saturating_sub(2)..position];
        if !before.iter().any(|&word| is_exclusive(word)) {
            body.insert(position, neighbouring_access(random));
        }
    }
}

/// Add branches to a register that mostly lead to one of two addresses.
fn branch_to_registers(random: &mut Random, body: &mut Vec<u32>) {
    for _ in 0..1 + random.below(4) {
        let position = random.below(body.len() as u64 + 1) as usize;
        let mut distance = || 2 + random.below(6) as u32;
        let [first, second] = [distance() + 3, distance() + 2];
        let condition = random.below(16) as u32;
        let branch = random.pick(&[
            0xd61f_0120, // br x9
            0xd63f_0120, // blr x9
            0xd61f_0220, // br x17
            0xd63f_0220, // blr x17
        ]);
        let target = branch >> 5 & 31;
        let words = [
            0x1000_0000 | first << 5 | 9,           // adr x9, <first>
            0x1000_0000 | second << 5 | 10,         // adr x10, <second>
            0x9a8a_0120 | condition << 12 | target, // csel target, x9, x10, <condition>
            branch,
        ];
        body.splice(position..position, words);
    }
}

#[test]
fn programs_with_usual_targets_match_the_interpreter() {
    compare_generated_programs(branch_to_registers);
}

#[test]
fn generated_programs_match_the_interpreter() {
    compare_generated_programs(|_, _| {});
}

#[test]
fn programs_with_neighbouring_accesses_match_the_interpreter() {
    compare_generated_programs(access_neighbours);
}

#[test]
fn programs_that_patch_themselves_match_the_interpreter() {
    compare_generated_programs(patch_itself);
}

#[test]
fn programs_with_every_extension_match_the_interpreter() {
    compare_programs_with(Setup::at(1).sctlr, add_extensions, access_neighbours);
}

/// The programs of [`programs_with_every_extension_match_the_interpreter`] leave
/// streaming mode for the instructions that are illegal in it. These ones do
/// without most of them.
#[test]
fn programs_in_streaming_mode_match_the_interpreter() {
    compare_programs_with(Setup::at(1).sctlr, add_extensions, |random, body| {
        for word in body {
            if is_forbidden(*word) && random.below(64) != 0 {
                *word = NOP;
            }
        }
    });
}

/// PSTATE.SM and the controls of FEAT_AFP change between other instructions. Streaming
/// mode ignores one of these controls.
#[test]
fn programs_that_change_their_mode_match_the_interpreter() {
    let configure = |cpu: &mut AArch64Cpu| {
        add_extensions(cpu);
        cpu.enable_alternate_fp();
    };
    on_every_host(|| {
        compare_programs_with(Setup::at(1).sctlr, configure, |random, body| {
            for word in body.iter_mut() {
                if is_forbidden(*word) && random.below(8) != 0 {
                    *word = scalar_arithmetic(random);
                }
            }
            for _ in 0..2 + random.below(6) {
                let position = random.below(body.len() as u64 + 1) as usize;
                let before = &body[position.saturating_sub(2)..position];
                if !before.iter().any(|&word| is_exclusive(word)) {
                    body.splice(position..position, mode_change(random));
                }
            }
        });
    });
}

/// `op s0, s1, s2` or one with the operands of double precision, with other registers.
fn scalar_arithmetic(random: &mut Random) -> u32 {
    let operation = random.pick(&[
        0x1e20_2800, // fadd
        0x1e20_0800, // fmul
        0x1e20_1800, // fdiv
        0x1e20_4800, // fmax
        0x1f00_0000, // fmadd, with s0 as the addend
    ]);
    let is_double = random.below(2) as u32;
    let mut register = || random.below(8) as u32;
    operation | is_double << 22 | register() << 16 | register() << 5 | register()
}

/// A change of PSTATE.SM, PSTATE.ZA or FPCR.
fn mode_change(random: &mut Random) -> Vec<u32> {
    let value = random.below(8) as u32;
    let constant = |value: u32| 0xd280_0000 | value << 5 | 22; // mov x22, #value
    match random.below(8) {
        // FIZ, AH and NEP, with none or some of FZ16, RMode, FZ and DN.
        0..=3 => {
            let others = random.pick(&[0, 0, 0x8, 0x40, 0x100, 0x1c8, 0x300]);
            let merge = 0xf2a0_0000 | others << 5 | 22; // movk x22, #others, lsl #16
            vec![constant(value), merge, 0xd51b_4416] // msr fpcr, x22
        }
        4 => vec![constant(value & 3), 0xd51b_4256], // msr svcr, x22
        5 => vec![0xd503_477f],                      // smstart
        6 => vec![0xd503_437f],                      // smstart sm
        _ => vec![0xd503_427f],                      // smstop sm
    }
}

/// Whether a CPU with every extension takes an exception for `word` in streaming
/// mode.
fn is_forbidden(word: u32) -> bool {
    if is_scalable(word) {
        sve::streaming::is_illegal_in_streaming_mode(word, every_extension())
    } else {
        simd::streaming::is_illegal_in_streaming_mode(word)
    }
}

#[test]
fn programs_with_vectors_of_256_bits_match_the_interpreter() {
    let configure = |cpu: &mut AArch64Cpu| {
        add_extensions(cpu);
        cpu.set_wide_vectors(true);
        for index in 0..32 {
            cpu.set_z_upper(index, u128::MAX / (3 + u128::from(index)));
        }
    };
    compare_programs_with(Setup::at(1).sctlr, configure, |random, body| {
        // PTRUE and WHILELO set the bits of the upper half, which no program
        // starts with.
        for _ in 0..3 {
            let position = random.below(body.len() as u64 + 1) as usize;
            let before = &body[position.saturating_sub(2)..position];
            if !before.iter().any(|&word| is_exclusive(word)) {
                let predicate = random.below(8) as u32;
                let size = random.below(4) as u32;
                let ptrue = 0x2518_e3e0 | size << 22;
                let whilelo = 0x2520_1c00 | size << 22 | 7 << 16 | 6 << 5;
                body.insert(position, random.pick(&[ptrue, whilelo]) | predicate);
            }
        }
    });
}

pub(super) fn add_extensions(cpu: &mut AArch64Cpu) {
    cpu.config.features = every_extension();
}

/// Compare generated programs after `change` has completed them.
fn compare_generated_programs(change: impl Fn(&mut Random, &mut Vec<u32>)) {
    let sctlr = Setup::at(1).sctlr;
    compare_programs_with(sctlr, |_| {}, change);
}

/// As [`compare_generated_programs`], with `sctlr` in SCTLR of every exception
/// level and on CPUs that `configure` has changed.
pub(super) fn compare_programs_with(
    sctlr: u64,
    configure: impl Fn(&mut AArch64Cpu),
    change: impl Fn(&mut Random, &mut Vec<u32>),
) {
    let programs = setting("RAX_A64_JIT_PROGRAMS", PROGRAMS);
    let first = setting("RAX_A64_JIT_SWEEP_SEED", 0);
    let setup = Setup {
        features: AArch64Config::v9_0().features,
        sctlr,
        ..Setup::at(1)
    };
    let new_sides = || {
        [true, false].map(|jit| {
            let mut side = Side::new(setup, jit);
            side.permit_vectors();
            let code = (PHYSICAL + CODE) | PAGE | READ_WRITE;
            map_page(side.cpu.memory.as_mut(), UNMAPPED, code);
            configure(&mut side.cpu);
            side
        })
    };
    let mut sides = new_sides();
    let encodings = native_encodings(&sides[0].cpu);
    let mut executed = 0;
    let mut failures = Vec::new();
    for index in 0..programs {
        let seed = first + index;
        let random = &mut Random(seed);
        let el = random.pick(&[0, 0, 1, 1, 2, 3]) as u8;
        let mut body = program(random, |random| {
            instruction(&sides[0].cpu, &encodings, random)
        });
        change(random, &mut body);
        let (instructions, failure) = compare_program(&mut sides, &body, el, seed);
        executed += instructions;
        if failure.is_some() {
            let (body, failure) = reduce(&mut sides, &body, el, seed);
            failures.push(format!("seed {seed} at EL{el}: {body:#010x?}: {failure}"));
            sides = new_sides();
        }
        if failures.len() == 10 {
            break;
        }
    }
    println!(
        "{executed} instructions of {programs} programs from {} encodings",
        encodings[0].len()
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(executed > 20 * programs, "only {executed} instructions ran");
}
