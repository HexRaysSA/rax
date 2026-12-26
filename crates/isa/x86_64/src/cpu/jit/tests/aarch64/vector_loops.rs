//! Loops of vector, floating-point, MMX and x87 instructions.
//!
//! Native code runs the first iteration of a loop from its own copy, carries
//! register contents from one iteration to the next one and leaves out writes
//! that repeat a known value. Here every encoding of the opcode maps can be a
//! part of a loop, next to instructions that the interpreter executes, that
//! fault in a later iteration or that branch. Budgets of a few instructions end
//! a run in any iteration.
//!
//! `RAX_VECTOR_SEED` replaces the seed and `RAX_VECTOR_PROGRAMS` the number of
//! programs.
//!
//! Two other groups of loops change what their code was compiled for. Vector
//! stores modify an instruction of their own loop, and system instructions load
//! another CR0, CR4, XCR0, MXCSR or x87 control word in front of an instruction
//! that depends on it.

use vm_memory::{Bytes, GuestAddress, GuestMemory};

use super::super::census::differential::{Random, prepare};
use super::super::census::encodings::Map;
use super::super::census::machine::{Machine, Mode};
use super::vector_programs::{
    Generator, LIMIT, SCALAR, can_read_host_values, code_window, machines, run_in_slices,
};
use super::vectors::{Arithmetic, SEED, modrm_index, randomize, setting};
use super::{Pair, Stop};

const PROGRAMS: u64 = 300;
/// Distance between two programs. No program reaches this size.
const SPACING: u64 = 0x200;
/// Offsets in the data of the counters of both loops. No operand is there.
const COUNTERS: [u64; 2] = [0x1_0000, 0x1_0008];
/// Address behind the memory of the machines.
const MEMORY_END: u64 = 0x40_0000;
const NOP: u8 = 0x90;

const EBX: u8 = 3;
const ESI: u8 = 6;
const EDI: u8 = 7;
/// Registers that address the operands of the vector instructions.
const POINTERS: [u8; 3] = [EBX, ESI, EDI];

/// Instruction with the operand `[disp32]`.
fn absolute(mode: Mode, opcode: u8, reg: u8, address: u64) -> Vec<u8> {
    let mut insn = if mode == Mode::Long {
        // The SIB byte without base and index.
        vec![opcode, reg << 3 | 4, 0x25]
    } else {
        vec![opcode, reg << 3 | 5]
    };
    insn.extend((address as u32).to_le_bytes());
    insn
}

/// MOV r32, imm32.
fn load_pointer(register: u8, value: u64) -> Vec<u8> {
    [&[0xB8 | register][..], &(value as u32).to_le_bytes()].concat()
}

/// Limit the registers to four, so that instructions depend on each other, and
/// put `immediate` behind ModR/M.
fn restrict(map: Map, insn: &mut [u8], immediate: u8) {
    let Some(modrm) = modrm_index(map, insn) else {
        return;
    };
    match map {
        Map::X87 | Map::ThreeDNow => return,
        // The inverted bits 2 and 3 of vvvv.
        Map::Vex | Map::Xop | Map::Evex => insn[2] |= 0x60,
        _ => {}
    }
    if insn[modrm] >> 6 == 3 {
        insn[modrm] &= 0xDB;
    }
    if insn[modrm] >> 6 == 3 || insn[modrm] & 7 != 4 {
        insn[modrm + 1] = immediate;
    }
}

/// Code that grows at its end.
struct Program {
    start: u64,
    next: u64,
    instructions: Vec<Vec<u8>>,
}

impl Program {
    fn push(&mut self, insn: Vec<u8>) {
        self.next += insn.len() as u64;
        self.instructions.push(insn);
    }

    /// DEC of the counter and JNZ rel32 to `head`.
    fn repeat(&mut self, mode: Mode, counter: u64, head: u64) {
        self.push(absolute(mode, 0xFF, 1, counter));
        let distance = head.wrapping_sub(self.next + 6) as u32;
        self.push([&[0x0F, 0x85][..], &distance.to_le_bytes()].concat());
    }

    /// MOV of a small number to the counter.
    fn set_counter(&mut self, mode: Mode, counter: u64, count: u32) {
        let mut insn = absolute(mode, 0xC7, 0, counter);
        insn.extend(count.to_le_bytes());
        self.push(insn);
    }
}

/// Scalar instructions whose native code uses vector registers of the host, calls
/// a function or the interpreter, or can continue in another region. The vector
/// values that the code around them keeps in host registers have to survive.
const INTERRUPTING: &[&[u8]] = &[
    // POPCNT EAX, ECX; PDEP EAX, ECX, EDX; PEXT EAX, ECX, EDX; BEXTR EAX, EDX, ECX.
    &[0xF3, 0x0F, 0xB8, 0xC1],
    &[0xC4, 0xE2, 0x73, 0xF5, 0xC2],
    &[0xC4, 0xE2, 0x72, 0xF5, 0xC2],
    &[0xC4, 0xE2, 0x70, 0xF7, 0xC2],
    // LOCK XADD [EDI], EAX; XCHG [EDI], ECX.
    &[0xF0, 0x0F, 0xC1, 0x07],
    &[0x87, 0x0F],
    // SMSW EAX; STR EAX.
    &[0x0F, 0x01, 0xE0],
    &[0x0F, 0x00, 0xC8],
    // PUSH ECX; MOV ECX, 21; REP STOSB; POP ECX.
    &[0x51, 0xB9, 21, 0, 0, 0, 0xF3, 0xAA, 0x59],
    // CALL to the next instruction; POP EAX.
    &[0xE8, 0, 0, 0, 0, 0x58],
];

/// A part of the body of a loop.
fn body_instruction(generator: &mut Generator, pc: u64, is_restricted: bool) -> Vec<u8> {
    match generator.below(8) {
        0 => {
            let choices = [SCALAR, INTERRUPTING][generator.below(2)];
            choices[generator.below(choices.len())].to_vec()
        }
        1 => {
            // TEST CL, imm8 and a branch over the next bytes, which can end
            // inside of an instruction.
            let choice = generator.random.next();
            let condition = 0x74 | choice as u8 & 1;
            let distance = (choice >> 16) as u8 & 15;
            vec![0xF6, 0xC1, 1 << (choice >> 8 & 3), condition, distance]
        }
        _ => {
            let bits = generator.random.next();
            let change = |map: Map, insn: &mut [u8]| {
                if is_restricted {
                    let position = u32::from(insn[2] ^ insn[4]) % 57;
                    restrict(map, insn, (bits >> position) as u8);
                }
            };
            generator.vector_with(pc, change).1
        }
    }
}

/// Assemble a loop, which another loop can enclose.
fn program(generator: &mut Generator, mode: Mode, pc: u64) -> Program {
    let data = mode.data();
    let [inner, outer] = COUNTERS.map(|offset| data + offset);
    // The pointers are the same in each iteration, or they advance towards the
    // end of the memory.
    let step = match generator.below(4) {
        0 => Some([8u8, 16, 32, 64][generator.below(4)]),
        _ => None,
    };
    let start = match step {
        Some(_) => MEMORY_END - 0x40 - 0x10 * generator.below(12) as u64,
        None => data,
    };
    let is_nested = generator.below(4) == 0;
    let is_restricted = generator.below(3) != 0;

    let mut program = Program {
        start: pc,
        next: pc,
        instructions: Vec::new(),
    };
    if is_nested {
        program.set_counter(mode, outer, 1 + generator.below(3) as u32);
    }
    let outer_head = program.next;
    program.set_counter(mode, inner, 2 + generator.below(4) as u32);
    for register in POINTERS {
        program.push(load_pointer(register, start));
    }
    let inner_head = program.next;
    for _ in 0..2 + generator.below(8) {
        let insn = body_instruction(generator, program.next, is_restricted);
        program.push(insn);
    }
    // The branches of the body end here at the latest.
    program.push(vec![NOP; 16]);
    for register in POINTERS {
        program.push(match step {
            // ADD r32, imm8.
            Some(step) => vec![0x83, 0xC0 | register, step],
            None => load_pointer(register, start),
        });
    }
    program.repeat(mode, inner, inner_head);
    if is_nested {
        program.repeat(mode, outer, outer_head);
    }
    program
}

/// Run both machines from the state `seed` until the program ends.
fn run(pair: &mut Pair, seed: u64, slice: u64, program: &Program) -> (Stop, Vec<String>) {
    let code = program.instructions.concat();
    let pc = program.start;
    assert!(code.len() < SPACING as usize);
    pair.load(pc, &code);
    pair.both(|machine| {
        assert_eq!(machine.memory.last_addr().0 + 1, MEMORY_END);
        // An even state has valid pointers in RSI and RDI.
        prepare(machine, pc, seed & 0xFE);
        randomize(machine, pc ^ seed << 32);
        let operands = machine.data(0x100);
        let end = GuestAddress(MEMORY_END - 0x100);
        machine.memory.write_slice(&operands, end).unwrap();
    });
    run_in_slices(pair, slice)
}

/// Replace instructions by NOPs as long as the machines still disagree.
fn minimize(mode: Mode, seed: u64, slice: u64, program: &mut Program) {
    for index in 0..program.instructions.len() {
        let nops = vec![NOP; program.instructions[index].len()];
        let original = std::mem::replace(&mut program.instructions[index], nops);
        let (_, found) = run(&mut machines(mode), seed, slice, program);
        if found.is_empty() {
            program.instructions[index] = original;
        }
    }
}

fn compare_loops(mode: Mode) {
    let seed = setting("RAX_VECTOR_SEED", SEED);
    let count = setting("RAX_VECTOR_PROGRAMS", PROGRAMS);
    let mut generator = Generator::new(mode, seed ^ 0x6C6F_6F70);
    let mut slices = Random(seed);
    let mut pair = machines(mode);
    let (first, last) = code_window(mode);
    let mut pc = first;
    let (mut retired, mut complete) = (0, 0);
    for index in 0..count {
        if pc + SPACING > last {
            pair = machines(mode);
            pc = first;
        }
        let mut program = loop {
            let program = program(&mut generator, mode, pc);
            if !can_read_host_values(&program.instructions.concat()) {
                break program;
            }
        };
        let state = generator.random.next() & 0xFFFF_FFFF;
        let slice = match slices.next() {
            choice if choice % 4 == 0 => 1,
            // Enough for an iteration, but not for all of them.
            choice if choice % 4 == 1 => 16 + (choice >> 8) % 48,
            _ => LIMIT,
        };
        let (stop, found) = run(&mut pair, state, slice, &program);
        if !found.is_empty() {
            let instructions = program.instructions.clone();
            minimize(mode, state, slice, &mut program);
            panic!(
                "{} seed={seed} program={index} state={state} pc={pc:#x} slice={slice} \
                 {stop:?}\n{found:#?}\n{instructions:02x?}\nshortest program that \
                 differs:\n{:02x?}",
                mode.name(),
                program.instructions
            );
        }
        retired += stop.retired;
        pc += SPACING;
        if stop.reason == "end" {
            complete += 1;
        } else {
            // A fault can leave different translations behind.
            pair = machines(mode);
        }
    }
    println!(
        "[vector loops] {} seed={seed:#x} programs={count} complete={complete} retired={retired}",
        mode.name()
    );
    assert!(complete > count / 4 && retired > 10 * count);
}

/// Instructions that add one to the operand at [ESI] and store the sum at [EBX].
/// XMM7 and MM7 hold the one, and K1 selects only the lowest doubleword.
const INCREMENTS: &[(&str, &[&[u8]])] = &[
    (
        "movd",
        &[
            &[0x66, 0x0F, 0x6E, 0x06],
            &[0x66, 0x0F, 0xFE, 0xC7],
            &[0x66, 0x0F, 0x7E, 0x03],
        ],
    ),
    (
        "movq",
        &[
            &[0xF3, 0x0F, 0x7E, 0x06],
            &[0x66, 0x0F, 0xFE, 0xC7],
            &[0x66, 0x0F, 0xD6, 0x03],
        ],
    ),
    (
        "movups",
        &[
            &[0x0F, 0x10, 0x06],
            &[0x66, 0x0F, 0xFE, 0xC7],
            &[0x0F, 0x11, 0x03],
        ],
    ),
    (
        "vmovups ymm",
        &[
            &[0xC5, 0xFC, 0x10, 0x06],
            &[0xC5, 0xFD, 0xFE, 0xC7],
            &[0xC5, 0xFC, 0x11, 0x03],
        ],
    ),
    (
        "vmovups zmm",
        &[
            &[0x62, 0xF1, 0x7C, 0x48, 0x10, 0x06],
            &[0x62, 0xF1, 0x7D, 0x48, 0xFE, 0xC7],
            &[0x62, 0xF1, 0x7C, 0x48, 0x11, 0x03],
        ],
    ),
    (
        "vmovups zmm {k1}",
        &[
            &[0x62, 0xF1, 0x7C, 0x48, 0x10, 0x06],
            &[0x62, 0xF1, 0x7D, 0x48, 0xFE, 0xC7],
            &[0x62, 0xF1, 0x7C, 0x49, 0x11, 0x03],
        ],
    ),
    (
        "maskmovdqu",
        &[
            &[0x0F, 0x10, 0x06],
            &[0x66, 0x0F, 0xFE, 0xC7],
            // MOV EDI, EBX; the mask is XMM6.
            &[0x89, 0xDF],
            &[0x66, 0x0F, 0xF7, 0xC6],
        ],
    ),
    (
        "movq mm",
        &[
            &[0x0F, 0x6F, 0x06],
            &[0x0F, 0xFE, 0xC7],
            &[0x0F, 0x7F, 0x03],
        ],
    ),
    (
        "fistp qword",
        &[&[0xDF, 0x2E], &[0xD9, 0xE8], &[0xDE, 0xC1], &[0xDF, 0x3B]],
    ),
];

/// Where a loop stores to its own code.
#[derive(Clone, Copy, Debug)]
enum Target {
    /// An instruction in front of the store, which only the next iteration runs.
    Before,
    /// The instruction behind the store.
    Next,
}

/// A loop that uses the immediate operand of two instructions and increments
/// one of them. In the first `delay` iterations the store hits bytes in front of
/// the loop that nothing executes. Another loop repeats it three times.
fn self_modifying_loop(pc: u64, insns: &[&[u8]], target: Target, delay: u32) -> Vec<u8> {
    /// More than the size of a store and the code in front of the loop.
    const STEP: u32 = 128;
    /// JMP over 256 bytes, MOV EBP, 3.
    const HEAD: u64 = 5 + 256 + 5;
    /// MOV ESI, imm32; MOV EBX, imm32; MOV ECX, imm32.
    const SETUP: u64 = 15;
    let add_immediate = [0xBA, 1, 0, 0, 0, 0x01, 0xD0]; // MOV EDX, 1; ADD EAX, EDX
    let body = insns.concat();
    let first = pc + HEAD + SETUP + 1;
    let site = match target {
        Target::Before => first,
        Target::Next => first + add_immediate.len() as u64 + body.len() as u64,
    };
    let start = site - u64::from(STEP * delay);

    let mut code = vec![0xE9, 0, 1, 0, 0];
    code.extend([NOP; 256]);
    code.extend([0xBD, 3, 0, 0, 0]);
    let outer = code.len();
    code.extend(load_pointer(ESI, site));
    code.extend(load_pointer(EBX, start));
    code.extend([0xB9, delay as u8 + 1, 0, 0, 0]);
    let inner = code.len();
    code.extend(add_immediate);
    code.extend(&body);
    code.extend(add_immediate);
    // ADD EBX, imm32. Without a delay there is only one iteration.
    code.extend([0x81, 0xC3]);
    code.extend(STEP.to_le_bytes());
    for (dec, head) in [([0xFF, 0xC9], inner), ([0xFF, 0xCD], outer)] {
        code.extend(dec);
        let distance = head as i32 - (code.len() as i32 + 6);
        code.extend([0x0F, 0x85]);
        code.extend(distance.to_le_bytes());
    }
    code
}

/// The interpreter and native code have to run the changed instruction at once,
/// also if the store is in the copy of the first iteration.
fn compare_self_modifying_loops(mode: Mode) {
    let (pc, _) = code_window(mode);
    for (name, insns) in INCREMENTS {
        for (target, delay) in [
            (Target::Before, 0),
            (Target::Before, 1),
            (Target::Before, 2),
            (Target::Next, 0),
        ] {
            let code = self_modifying_loop(pc, insns, target, delay);
            for slice in [1, 7, LIMIT] {
                let mut pair = machines(mode);
                pair.load(pc, &code);
                pair.both(|machine| {
                    let regs = &mut machine.cpu.regs;
                    regs.rax = 0;
                    regs.xmm[7] = [1, 0];
                    regs.ymm_high[7] = [0; 2];
                    regs.zmm_high[7] = [0; 4];
                    regs.xmm[6] = [u64::MAX; 2];
                    regs.mm[7] = 1;
                    regs.k[1] = 1;
                });
                let (stop, found) = run_in_slices(&mut pair, slice);
                let label = format!("{} {name} {target:?} {delay} {slice}", mode.name());
                assert!(found.is_empty(), "{label} {stop:?}: {found:#?}");
                assert_eq!(stop.reason, "end", "{label}");
                // One operand is one in all iterations. The other one is one up
                // to the store and then increases by one with each store.
                let iterations = 3 * (u64::from(delay) + 1);
                let changed: u64 = match target {
                    Target::Before => (1..=3).map(|value| value * iterations / 3).sum(),
                    Target::Next => (2..=4).sum(),
                };
                assert_eq!(pair.native.cpu.regs.rax, iterations + changed, "{label}");
            }
        }
    }
}

/// A change of the environment of vector instructions to the value in EAX.
struct Change {
    name: &'static str,
    /// Instructions in front of the loop.
    prelude: &'static [u8],
    /// Instructions of the loop. EDI has the address of the saved state.
    insns: &'static [u8],
    /// The value of the environment before the loop.
    current: fn(&Machine) -> u64,
    /// Bits that some iteration inverts.
    toggles: &'static [u64],
}

const CHANGES: &[Change] = &[
    Change {
        name: "mov cr0, eax",
        prelude: &[],
        insns: &[0x0F, 0x22, 0xC0],
        current: |machine| machine.cpu.sregs.cr0,
        // MP, EM and TS.
        toggles: &[0, 1 << 1, 1 << 2, 1 << 3, 0b1010],
    },
    Change {
        name: "mov cr4, eax",
        prelude: &[],
        insns: &[0x0F, 0x22, 0xE0],
        current: |machine| machine.cpu.sregs.cr4,
        // OSFXSR, OSXMMEXCPT and OSXSAVE.
        toggles: &[0, 1 << 9, 1 << 10, 1 << 18],
    },
    Change {
        name: "xsetbv",
        prelude: &[],
        // PUSH ECX; XOR ECX, ECX; XOR EDX, EDX; XSETBV; POP ECX
        insns: &[0x51, 0x31, 0xC9, 0x31, 0xD2, 0x0F, 0x01, 0xD1, 0x59],
        // Without APX, which only a CPU in 64-bit mode has here.
        current: |machine| machine.cpu.xcr0 & !(1 << 19),
        // AVX with AVX-512, AVX-512 and the high registers alone.
        toggles: &[0, 0xE4, 0xE0, 0x80],
    },
    Change {
        name: "fxrstor",
        prelude: &[0x0F, 0xAE, 0x07],
        // MOV [EDI + 24], EAX; FXRSTOR [EDI]
        insns: &[0x89, 0x47, 0x18, 0x0F, 0xAE, 0x0F],
        current: |machine| u64::from(machine.cpu.mxcsr),
        toggles: MXCSR_TOGGLES,
    },
    Change {
        name: "xrstor",
        // MOV EAX, 7; XOR EDX, EDX; XSAVE [EDI]
        prelude: &[0xB8, 7, 0, 0, 0, 0x31, 0xD2, 0x0F, 0xAE, 0x27],
        // MOV [EDI + 24], EAX; MOV EAX, 7; XRSTOR [EDI]
        insns: &[
            0x89, 0x47, 0x18, 0xB8, 7, 0, 0, 0, 0x31, 0xD2, 0x0F, 0xAE, 0x2F,
        ],
        current: |machine| u64::from(machine.cpu.mxcsr),
        toggles: MXCSR_TOGGLES,
    },
    Change {
        name: "ldmxcsr",
        prelude: &[],
        // MOV [EDI + 24], EAX; LDMXCSR [EDI + 24]
        insns: &[0x89, 0x47, 0x18, 0x0F, 0xAE, 0x57, 0x18],
        current: |machine| u64::from(machine.cpu.mxcsr),
        toggles: MXCSR_TOGGLES,
    },
    Change {
        name: "fldcw",
        prelude: &[],
        // MOV [EDI + 24], EAX; FLDCW [EDI + 24]
        insns: &[0x89, 0x47, 0x18, 0xD9, 0x6F, 0x18],
        current: |machine| u64::from(machine.cpu.fpu.control_word),
        // ZM, PM, the precision and the rounding mode.
        toggles: &[0, 1 << 2, 1 << 5, 1 << 8, 0x300, 0x400, 0x800],
    },
];

/// Exception masks, DAZ, FTZ, the rounding mode and a reserved bit.
const MXCSR_TOGGLES: &[u64] = &[
    0,
    1 << 7,
    1 << 8,
    1 << 9,
    1 << 12,
    1 << 6,
    1 << 15,
    1 << 13,
    1 << 14,
    1 << 16,
];

/// Instructions that depend on the environment.
const DEPENDENT: &[(&str, &[u8])] = &[
    ("divps xmm0, xmm1", &[0x0F, 0x5E, 0xC1]),
    ("pxor xmm0, xmm1", &[0x66, 0x0F, 0xEF, 0xC1]),
    ("stmxcsr [edi + 64]", &[0x0F, 0xAE, 0x5F, 0x40]),
    ("vdivps ymm0, ymm1, ymm2", &[0xC5, 0xF4, 0x5E, 0xC2]),
    (
        "vdivps zmm0, zmm1, zmm2",
        &[0x62, 0xF1, 0x74, 0x48, 0x5E, 0xC2],
    ),
    ("kmovw k1, eax", &[0xC5, 0xF8, 0x92, 0xC8]),
    ("paddd mm0, mm1", &[0x0F, 0xFE, 0xC1]),
    // FLD1; FLDPI; FDIVP; FSTP QWORD [EDI + 64]
    (
        "fdivp",
        &[0xD9, 0xE8, 0xD9, 0xEB, 0xDE, 0xF9, 0xDD, 0x5F, 0x40],
    ),
];

/// Each iteration loads the environment, which is another one in the iteration
/// `special`, and runs an instruction that depends on it. The code of the region
/// belongs to the first environment.
fn compare_environments(mode: Mode) {
    const ITERATIONS: u64 = 4;
    const SAVED_STATE: u64 = 0x800;
    let (first, last) = code_window(mode);
    let mut pair = machines(mode);
    let mut pc = first;
    let (mut complete, mut stopped) = (0, 0);
    for change in CHANGES {
        for (name, dependent) in DEPENDENT {
            // MOV EAX, [ESI + 8 * ECX]; the change; the instruction; DEC ECX;
            // JNZ.
            let mut code = change.prelude.to_vec();
            let head = code.len();
            code.extend([0x8B, 0x04, 0xCE]);
            code.extend(change.insns);
            code.extend_from_slice(dependent);
            code.extend([0xFF, 0xC9, 0x75]);
            code.push((head as i64 - (code.len() as i64 + 1)) as u8);
            for toggle in change.toggles {
                for special in 1..=ITERATIONS {
                    if pc + SPACING > last {
                        pair = machines(mode);
                        pc = first;
                    }
                    pair.load(pc, &code);
                    pair.both(|machine| {
                        // ONE, THREE and ZERO in single precision, so that
                        // results are inexact, exact or not defined.
                        const LANES: [u64; 2] = [0x4040_0000_3F80_0000, 0x3F80_0000_0000_0000];
                        let regs = &mut machine.cpu.regs;
                        for (index, xmm) in regs.xmm.iter_mut().enumerate() {
                            *xmm = [LANES[index % 2], LANES[0].rotate_left(index as u32 * 32)];
                            regs.ymm_high[index] = *xmm;
                        }
                        let data = mode.data();
                        (regs.rcx, regs.rsi, regs.rdi) = (ITERATIONS, data, data + SAVED_STATE);
                        // XSAVE leaves most of its header alone, and XRSTOR
                        // checks it.
                        machine
                            .memory
                            .write_slice(&[0; 0x400], GuestAddress(data + SAVED_STATE))
                            .unwrap();
                        let current = (change.current)(machine);
                        for iteration in 1..=ITERATIONS {
                            let inverted = if iteration == special { *toggle } else { 0 };
                            let address = GuestAddress(data + 8 * iteration);
                            machine
                                .memory
                                .write_obj(current ^ inverted, address)
                                .unwrap();
                        }
                    });
                    let slice = if toggle.count_ones() % 2 == 0 {
                        LIMIT
                    } else {
                        special
                    };
                    let (stop, mut found) = run_in_slices(&mut pair, slice);
                    let [native, direct] = [&pair.native, &pair.direct].map(|machine| {
                        let cpu = &machine.cpu;
                        (cpu.mxcsr, cpu.xcr0, cpu.sregs.cr0, cpu.sregs.cr4)
                    });
                    if native != direct {
                        found.push(format!("{native:x?} {direct:x?}"));
                    }
                    // Only an inverted bit can make an instruction fault.
                    let is_expected = *toggle != 0 || stop.reason == "end";
                    assert!(
                        found.is_empty() && is_expected,
                        "{} {}, {name} toggle={toggle:#x} iteration={special} {stop:?}: {found:#?}",
                        mode.name(),
                        change.name
                    );
                    pc += SPACING;
                    if stop.reason == "end" {
                        complete += 1;
                    } else {
                        stopped += 1;
                        pair = machines(mode);
                    }
                }
            }
        }
    }
    println!(
        "[environments] {} complete={complete} stopped={stopped}",
        mode.name()
    );
    assert!(complete > 500 && stopped > 200);
}

#[test]
fn mode64_changes_of_the_environment_reach_the_next_instruction() {
    compare_environments(Mode::Long);
}

#[test]
fn mode32_changes_of_the_environment_reach_the_next_instruction() {
    compare_environments(Mode::Protected32);
}

#[test]
fn mode64_vector_stores_change_their_own_loop() {
    compare_self_modifying_loops(Mode::Long);
}

#[test]
fn mode32_vector_stores_change_their_own_loop() {
    compare_self_modifying_loops(Mode::Protected32);
}

#[test]
fn mode64_vector_loops_match_the_interpreter() {
    compare_loops(Mode::Long);
}

#[test]
fn mode32_vector_loops_match_the_interpreter() {
    compare_loops(Mode::Protected32);
}

#[test]
fn mode64_vector_loops_match_the_interpreter_without_afp() {
    Arithmetic::WithoutAfp.run(|| compare_loops(Mode::Long));
}
