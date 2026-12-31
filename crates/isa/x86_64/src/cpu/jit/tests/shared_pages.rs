//! Straight paths whose accesses share translations.
//!
//! Native code on an x86-64 host translates the first of several addresses with a
//! constant distance, and the others use the result (see `optimize/shared_pages.rs`
//! in `rax-smir`). The random programs repeat such paths and call functions that
//! save registers, use a stack frame and return. The accesses are around registers
//! that instructions move and copy, in elements and at constant addresses, with
//! branches out of the path between them. They run like those of `page_loops.rs`,
//! near pages with other frames, without permissions or without a translation.
//!
//! `RAX_SHARED_PAGE_SEED` replaces the seed and `RAX_SHARED_PAGE_PROGRAMS` the
//! number of programs.

use super::super::JitRegion;
use super::page_loops::{
    BASES, COUNT, Choices, DATA, ELEMENT, INDEX, Operand, RAX, RSP, Totals, VALUES, access,
    compare, displacement, insn, move_register, registers, set_register,
};
use super::random_operands::setting;

const SEED: u64 = 0x5061_7468;
const PROGRAMS: u64 = 250;
/// Longer programs have no place.
const MOST_BYTES: i32 = 1000;
const RET: u8 = 0xC3;

/// A program whose jumps forward get their distance later.
#[derive(Default)]
struct Program {
    instructions: Vec<Vec<u8>>,
    /// Jumps out of the current path, which end with an empty `rel32`.
    exits: Vec<usize>,
}

impl Program {
    fn push(&mut self, instruction: Vec<u8>) {
        self.instructions.push(instruction);
    }

    fn length(&self, from: usize) -> i32 {
        let bytes: usize = self.instructions[from..].iter().map(Vec::len).sum();
        bytes as i32
    }

    /// `opcode` with a `rel32` that [`Self::end_path`] fills.
    fn leave(&mut self, opcode: &[u8]) {
        self.exits.push(self.instructions.len());
        self.push([opcode, &[0; 4]].concat());
    }

    /// Let the jumps out of the path continue here.
    fn end_path(&mut self) {
        for index in std::mem::take(&mut self.exits) {
            let distance = self.length(index + 1);
            let instruction = &mut self.instructions[index];
            let field = instruction.len() - 4;
            instruction[field..].copy_from_slice(&distance.to_le_bytes());
        }
    }

    /// `opcode` with the distance to the instruction `target`, which is not behind
    /// this one.
    fn jump_back(&mut self, opcode: &[u8], target: usize) {
        let distance = self.length(target) + opcode.len() as i32 + 4;
        self.push([opcode, &(-distance).to_le_bytes()].concat());
    }
}

/// Displacements in one structure, or in a range that the lookup does not accept.
fn field(random: &mut Choices) -> i32 {
    match random.below(8) {
        0 => displacement(random),
        1 => random.pick(&[-300, 260, 512, 4096]),
        _ => 8 * random.below(8) as i32 - 16,
    }
}

/// One or a few instructions of a straight path. `frame` is the number of words in
/// the frame of a function, which RSP points to.
fn add_step(random: &mut Choices, program: &mut Program, frame: Option<usize>) {
    let base = random.pick(&BASES[..if frame.is_some() { 3 } else { 5 }]);
    match random.below(26) {
        0..=9 => {
            let operand = Operand::at(base, field(random));
            program.push(access(random, operand));
        }
        10..=12 => {
            // A local variable of the function.
            let operand = match frame {
                Some(words) => Operand::at(RSP, 8 * random.below(words) as i32),
                None => Operand::at(RSP, field(random)),
            };
            program.push(access(random, operand));
        }
        13 | 14 => {
            let operand = Operand {
                index: Some((INDEX, random.below(4) as u8)),
                ..Operand::at(base, field(random))
            };
            program.push(access(random, operand));
        }
        15 => {
            let operand = Operand {
                base: None,
                index: None,
                displacement: DATA as i32 + 8 * random.below(0x210) as i32,
            };
            program.push(access(random, operand));
        }
        // ADD, INC or LEA of a base, whose accesses keep their distance.
        16 => program.push(move_register(base, random.pick(&[8, 16, -8, -24, 1]))),
        17 => {
            let digit = random.below(2) as u8;
            program.push(registers(true, &[0xFF], digit, base));
        }
        18 if base != RSP && base < 16 => {
            let from = Operand::at(random.pick(&BASES), random.pick(&[-8, 0, 16, 40]));
            program.push(insn(None, true, &[0x8D], base, from));
        }
        19 => program.push(move_register(INDEX, random.pick(&[1, 1, -1, 2]))),
        // PUSH and POP, which a function does not have between its own.
        20 if frame.is_none() => program.push(vec![0x50 + random.pick(&[0, 1, 2])]),
        21 if frame.is_none() => program.push(vec![0x58 + random.pick(&[0, 1, 2])]),
        // A comparison and a branch out of the path.
        22 | 23 => {
            let (one, other) = (random.pick(&VALUES), random.pick(&VALUES));
            if random.one_in(2) {
                program.push(registers(random.one_in(2), &[0x39], one, other));
            }
            let condition = random.pick(&[2, 3, 4, 5, 6, 8, 10, 12]);
            program.leave(&[0x0F, 0x80 | condition]);
        }
        // LEA R11, [RIP + n]; MOV [slot], R11; JMP [slot]
        24 if random.one_in(2) => {
            let slot = Operand::at(base, 8 * random.below(4) as i32);
            let store = insn(None, true, &[0x89], ELEMENT, slot);
            let jump = insn(None, false, &[0xFF], 4, slot);
            let distance = (store.len() + jump.len()) as i32;
            program.push([&[0x4C, 0x8D, 0x1D][..], &distance.to_le_bytes()].concat());
            program.push(store);
            program.push(jump);
        }
        // An address that memory replaces, mostly with a valid one.
        _ => {
            let slot = Operand::at(base, 8 * random.below(4) as i32);
            let other = random.pick(&BASES[..3]);
            program.push(insn(None, true, &[0x89], other, slot));
            program.push(insn(None, true, &[0x8B], other, slot));
        }
    }
}

fn add_path(random: &mut Choices, program: &mut Program, most: usize, frame: Option<usize>) {
    for _ in 0..1 + random.below(most) {
        add_step(random, program, frame);
    }
}

/// PUSH or POP of a register below R16.
fn stack_move(opcode: u8, register: u8) -> Vec<u8> {
    vec![0x40 | register >> 3, opcode | register & 7]
}

/// A function that saves registers and has a frame. It returns behind all of its
/// paths.
fn add_function(random: &mut Choices, program: &mut Program) {
    let saved: Vec<u8> = (0..random.below(4))
        .map(|_| random.pick(&[RAX, 3, 5, 8, 9]))
        .collect();
    for &register in &saved {
        program.push(stack_move(0x50, register));
    }
    let words = 1 + random.below(6);
    program.push(move_register(RSP, -8 * words as i32));
    add_path(random, program, 8, Some(words));
    program.end_path();
    // ADD RSP, n or LEA RSP, [RSP + n]
    let bytes = 8 * words as i32;
    program.push(if random.one_in(2) {
        move_register(RSP, bytes)
    } else {
        insn(None, true, &[0x8D], RSP, Operand::at(RSP, bytes))
    });
    for &register in saved.iter().rev() {
        program.push(stack_move(0x58, register));
    }
    program.push(vec![RET]);
}

/// Functions, and a loop whose body calls them between two paths.
fn paths(random: &mut Choices) -> Vec<Vec<u8>> {
    let mut program = Program::default();
    program.push(set_register(INDEX, random.below(64) as u32));
    program.push(set_register(COUNT, 1 + random.below(40) as u32));
    let start = program.instructions.len();
    program.push(vec![0xE9, 0, 0, 0, 0]); // jmp .main
    let mut functions = Vec::new();
    for _ in 0..random.below(3) {
        functions.push(program.instructions.len());
        add_function(random, &mut program);
    }
    program.exits.push(start);
    program.end_path();

    let head = program.instructions.len();
    add_path(random, &mut program, 10, None);
    for _ in 0..1 + random.below(2) {
        if let Some(&function) = functions.get(random.below(3)) {
            program.jump_back(&[0xE8], function);
        }
        add_path(random, &mut program, 8, None);
    }
    program.end_path();
    program.push(registers(false, &[0xFF], 1, COUNT));
    program.jump_back(&[0x0F, 0x85], head);
    if program.length(0) >= MOST_BYTES {
        return paths(random);
    }
    program.instructions
}

/// Whether an access of the region leaves its translation in the frame.
#[cfg(target_arch = "x86_64")]
fn has_shared_translation(region: &JitRegion) -> bool {
    let (base, len) = region.exec.mapping_bounds();
    // SAFETY: the mapping belongs to the region and is readable.
    let code = unsafe { std::slice::from_raw_parts(base, len) };
    // MOV r1, [r2 + 8]; MOV [RBP + n], r1
    code.windows(7).any(|bytes| {
        let [prefix, load, from, 8, other_prefix, store, to] = *bytes else {
            return false;
        };
        let register = |prefix: u8, operand: u8| prefix << 1 & 8 | operand >> 3 & 7;
        prefix & 0xF8 == 0x48
            && other_prefix & 0xFB == 0x48
            && (load, store) == (0x8B, 0x89)
            && from >> 6 == 1
            && matches!(to & 0xC7, 0x45 | 0x85)
            && register(prefix, from) == register(other_prefix, to)
    })
}

/// Regions on an A64 host have other ways to repeat a translation.
#[cfg(target_arch = "aarch64")]
fn has_shared_translation(_: &JitRegion) -> bool {
    true
}

#[test]
fn paths_with_shared_translations_match_the_interpreter() {
    let seed = setting("RAX_SHARED_PAGE_SEED", SEED);
    let count = setting("RAX_SHARED_PAGE_PROGRAMS", PROGRAMS);
    let Totals {
        retired,
        complete,
        with_form,
    } = compare(seed, count, paths, has_shared_translation);
    println!(
        "[shared pages] seed={seed} programs={count} complete={complete} \
         with shared translations={with_form} retired={retired}"
    );
    assert!(complete > count / 8, "{complete} programs ended");
    assert!(with_form > count / 2, "{with_form} programs with the form");
    assert!(retired > 50 * count, "{retired} instructions");
}
