//! Programs that fill, clear and read the upper parts of a few vector registers.
//!
//! Native code neither loads nor stores an upper part that is zero on every path
//! to an instruction, and it does not load a part that a host register still
//! holds. Branches, loops, helper calls and instructions that the interpreter
//! executes have to end or restore this knowledge at the right place.
//!
//! `RAX_VECTOR_SEED` replaces the seed.

use super::super::census::differential::{Random, prepare};
use super::super::census::machine::Mode;
use super::Pair;
use super::vectors::{SEED, randomize, setting};

const PROGRAMS: u64 = 1500;
/// Address of the first program and distance to the next one.
const CODE: u64 = 0x10_0000;
const SPACING: u64 = 0x200;
/// More instructions than any program executes.
const LIMIT: u64 = 1000;
/// Offset of the area of `XSAVE` in the data.
const STATE_AREA: u64 = 0x4000;
/// x87, SSE, AVX and AVX-512 state.
const COMPONENTS: u64 = 0xE7;
/// Alignment checks in CR0 and RFLAGS.
const CR0_AM: u64 = 1 << 18;
const AC: u64 = 1 << 18;
/// XSAVE [RSI] and XRSTOR [RSI].
const XSAVE: [u8; 3] = [0x0F, 0xAE, 0x26];
const XRSTOR: [u8; 3] = [0x0F, 0xAE, 0x2E];

/// A part of a program.
enum Item {
    Instruction(Vec<u8>),
    /// `TEST CL, mask` and a branch with the condition over some of the next
    /// items.
    Branch {
        mask: u8,
        condition: u8,
        skipped: usize,
    },
}

impl Item {
    fn len(&self) -> usize {
        match self {
            Self::Instruction(bytes) => bytes.len(),
            Self::Branch { .. } => 5,
        }
    }
}

/// An instruction with the registers 0 to 3, or 16 to 19 as the destination.
fn vector_instruction(random: &mut Random) -> Vec<u8> {
    let choice = random.next();
    let field = |shift: u32| (choice >> shift) as u8 & 3;
    let [d, n, m] = [field(8), field(10), field(12)];
    let wide = (choice >> 14) as u8 & 1;
    let registers = 0xC0 | d << 3 | m;
    // [RBX].
    let memory = d << 3 | 3;
    let vex = |n: u8, prefix: u8, opcode: u8, modrm: u8| {
        let payload = 0x80 | (!n & 15) << 3 | wide << 2 | prefix;
        vec![0xC5, payload, opcode, modrm]
    };
    // 256-bit instructions of the maps 0F3A, with an immediate, and 0F38.
    let immediate = |opcode: u8, n: u8, value: u8| {
        let payload = (!n & 15) << 3 | 0b101;
        vec![0xC4, 0xE3, payload, opcode, registers, value]
    };
    let lane = |opcode: u8, n: u8| immediate(opcode, n, field(16) & 1);
    let vex38 = |opcode: u8, operand: &[u8]| {
        let payload = (!n & 15) << 3 | 0b101;
        [&[0xC4, 0xE2, payload, opcode], operand].concat()
    };
    let evex = |n: u8, opcode: u8| {
        // The inverted bit 4 of ModRM.reg.
        let low = (choice >> 16) as u8 & 0x10;
        let length = [0, 1, 2, 2][usize::from(field(22))] << 5;
        let mask = (choice >> 24) as u8 & 7;
        let zeroing = if mask == 0 {
            0
        } else {
            (choice >> 32) as u8 & 0x80
        };
        let payload = [0xE1 | low, (!n & 15) << 3 | 4, zeroing | length | 8 | mask];
        [&[0x62], &payload[..], &[opcode, registers]].concat()
    };
    // 16 bytes in front of [RSI], where a page begins.
    let two_pages = [0x46 | d << 3, 0xF0];
    match choice % 32 {
        // VADDPS and VXORPS.
        0 => vex(n, 0, 0x58, registers),
        1 => vex(n, 0, 0x57, registers),
        // VMOVUPS from and to memory.
        2 | 3 => vex(0, 0, 0x10, memory),
        4 => vex(0, 0, 0x11, memory),
        // VADDSD, and VMOVSD from memory.
        5 | 6 => vex(n, 3, 0x58, registers),
        7 => vex(0, 3, 0x10, memory),
        // ADDPS, MOVAPS, and MOVSD from memory.
        8 => vec![0x0F, 0x58, registers],
        9 => vec![0x0F, 0x28, registers],
        10 => vec![0xF2, 0x0F, 0x10, memory],
        // VINSERTF128 and VEXTRACTF128.
        11 => lane(0x18, n),
        12 => lane(0x19, 0),
        // VMOVAPS and VADDPS with an EVEX prefix.
        13 | 14 => evex(0, 0x28),
        15 => evex(n, 0x58),
        // VZEROUPPER or VZEROALL.
        16 if choice >> 40 & 3 == 0 => vec![0xC5, 0xF8 | wide << 2, 0x77],
        // An instruction that the interpreter executes.
        17 if choice >> 40 & 3 == 0 => XRSTOR.to_vec(),
        // VPSHUFB, VFMADD231PS and VPERMPS, which need constants, overwrite an
        // operand and look up a table.
        18 | 19 => vex38(0x00, &[registers]),
        20 | 21 => vex38(0xB8, &[registers]),
        22 => vex38(0x16, &[registers]),
        // VMASKMOVPS, which runs in the helper at the end of a page.
        23 | 24 => vex38(0x2C, &two_pages),
        25 => vex(0, 0, 0x10, two_pages[0])
            .into_iter()
            .chain([0xF0])
            .collect(),
        // VBLENDVPS and VPERM2F128.
        26 => immediate(0x4A, n, field(18) << 4),
        27 => immediate(0x06, n, (choice >> 48) as u8),
        // POPCNT R8D, ECX, MOV R9D, [RSI-2] and PDEP R9D, ECX, ECX.
        28 => vec![0xF3, 0x44, 0x0F, 0xB8, 0xC1],
        29 => vec![0x44, 0x8B, 0x4E, 0xFE],
        30 => vec![0xC4, 0x62, 0x73, 0xF5, 0xC9],
        // VMOVAPS.
        _ => vex(0, 0, 0x28, registers),
    }
}

/// Instructions with forward branches over up to four items.
fn body(random: &mut Random) -> Vec<u8> {
    let count = 4 + random.next() % 12;
    let items: Vec<Item> = (0..count)
        .map(|_| {
            let choice = random.next();
            if choice % 4 != 0 {
                return Item::Instruction(vector_instruction(random));
            }
            Item::Branch {
                mask: 1 << (choice >> 8 & 3),
                condition: (choice >> 16) as u8 & 1,
                skipped: 1 + (choice >> 24) as usize % 4,
            }
        })
        .collect();
    let mut code = Vec::new();
    for (index, item) in items.iter().enumerate() {
        match item {
            Item::Instruction(bytes) => code.extend(bytes),
            Item::Branch {
                mask,
                condition,
                skipped,
            } => {
                let next = items[index + 1..].iter().take(*skipped);
                let distance: usize = next.map(Item::len).sum();
                code.extend([0xF6, 0xC1, *mask, 0x74 | condition, distance as u8]);
            }
        }
    }
    code
}

/// A loop that ends with DEC of a register and JNZ to its first instruction.
fn repeated(body: &[u8], register: u8) -> Vec<u8> {
    let distance = -(body.len() as i32 + 8);
    let end = [0xFF, 0xC8 | register, 0x0F, 0x85];
    [body, &end, &distance.to_le_bytes()].concat()
}

/// `XSAVE`, some instructions and a loop. The instructions and the loop can be
/// in another loop.
fn program(random: &mut Random) -> Vec<u8> {
    const ECX: u8 = 1;
    const EDI: u8 = 7;
    let choice = random.next();
    let is_nested = choice % 3 == 0;
    let mut code = Vec::new();
    if is_nested {
        // MOV ECX, imm32.
        code.extend([0xB9, 1 + (choice >> 8) as u8 % 3, 0, 0, 0]);
    }
    for _ in 0..(choice >> 16) % 4 {
        code.extend(vector_instruction(random));
    }
    code.extend(repeated(&body(random), ECX));
    if is_nested {
        code = repeated(&code, EDI);
    }
    [&XSAVE[..], &code].concat()
}

#[test]
fn register_contents_are_known_on_every_path() {
    let mut random = Random(setting("RAX_VECTOR_SEED", SEED));
    let mut pair = Pair::new(Mode::Long);
    for index in 0..PROGRAMS {
        let pc = CODE + index * SPACING;
        let code = program(&mut random);
        assert!(code.len() < SPACING as usize);
        pair.load(pc, &code);
        let state = random.next();
        let checks_alignment = index % 4 == 3;
        pair.both(|machine| {
            prepare(machine, pc, state & 0xFE);
            let sregs = machine.cpu.sregs.clone();
            let xcr0 = machine.cpu.xcr0;
            randomize(machine, state);
            let data = machine.mode.data();
            let cpu = &mut machine.cpu;
            (cpu.sregs, cpu.xcr0, cpu.mxcsr) = (sregs, xcr0, 0x1F80);
            let regs = &mut cpu.regs;
            (regs.rax, regs.rdx, regs.rsi) = (COMPONENTS, 0, data + STATE_AREA);
            regs.rcx = 1 + (state >> 8) % 4;
            regs.rdi = 1 + (state >> 16) % 3;
            if checks_alignment {
                // The interpreter executes every instruction with a memory
                // operand, and native code continues behind it.
                cpu.regs.rflags |= AC;
                cpu.sregs.cr0 |= CR0_AM;
                cpu.sregs.cs.selector |= 3;
                cpu.sregs.ss.selector |= 3;
            }
        });
        let label = format!("program {index} state={state:#x} {code:02x?}");
        let stop = pair.assert_agrees(LIMIT, &label);
        assert!(checks_alignment || stop.reason == "end", "{label}");
    }
}
