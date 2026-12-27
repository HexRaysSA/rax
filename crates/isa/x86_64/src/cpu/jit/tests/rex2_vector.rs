//! MMX and SSE instructions with REX2 whose general operand or whose address
//! has one of the registers R16 to R31.

use super::census::differential::{Random, check_from};
use super::census::machine::{Machine, Mode};
use super::census::{Class, classify};
use std::collections::BTreeMap;

const VARIANTS: usize = 10;
/// Prefixes that select an instruction in map 0F.
const P66: Option<u8> = Some(0x66);
const F3: Option<u8> = Some(0xF3);
const F2: Option<u8> = Some(0xF2);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Operands {
    /// `ModRM.reg` and `ModRM.rm` are registers.
    Registers,
    /// `ModRM.rm` is in memory.
    Memory,
    Both,
}
use Operands::{Both, Memory, Registers};

/// Name, prefix, opcode, operands and whether an immediate operand follows.
type Form = (&'static str, Option<u8>, u8, Operands, bool);

const FORMS: [Form; 27] = [
    ("CVTPI2PS", None, 0x2A, Memory, false),
    ("CVTPI2PD", P66, 0x2A, Memory, false),
    ("CVTSI2SS", F3, 0x2A, Both, false),
    ("CVTSI2SD", F2, 0x2A, Both, false),
    ("CVTTSS2SI", F3, 0x2C, Both, false),
    ("CVTTSD2SI", F2, 0x2C, Both, false),
    ("CVTSS2SI", F3, 0x2D, Both, false),
    ("CVTSD2SI", F2, 0x2D, Both, false),
    ("MOVMSKPS", None, 0x50, Registers, false),
    ("MOVMSKPD", P66, 0x50, Registers, false),
    ("MOVD mm, r/m", None, 0x6E, Both, false),
    ("MOVD xmm, r/m", P66, 0x6E, Both, false),
    ("MOVD r/m, mm", None, 0x7E, Both, false),
    ("MOVD r/m, xmm", P66, 0x7E, Both, false),
    ("MOVQ mm, m64", None, 0x6F, Memory, false),
    ("MOVQ m64, mm", None, 0x7F, Memory, false),
    ("MOVQ xmm, m64", F3, 0x7E, Memory, false),
    ("MOVQ m64, xmm", P66, 0xD6, Memory, false),
    ("MOVDQU xmm, m128", F3, 0x6F, Memory, false),
    ("MOVUPS m128, xmm", None, 0x11, Memory, false),
    ("PINSRW mm", None, 0xC4, Both, true),
    ("PINSRW xmm", P66, 0xC4, Both, true),
    ("PEXTRW mm", None, 0xC5, Registers, true),
    ("PEXTRW xmm", P66, 0xC5, Registers, true),
    ("PMOVMSKB mm", None, 0xD7, Registers, false),
    ("PMOVMSKB xmm", P66, 0xD7, Registers, false),
    ("PADDD xmm, m128", P66, 0xFE, Memory, false),
];

#[derive(Clone, Copy, Debug)]
enum Rm {
    Register(u8),
    /// `[base + index * 2^scale + displacement]`.
    Address {
        base: u8,
        index: Option<(u8, u8)>,
        displacement: i8,
    },
}

/// `form` with REX2: 0xD5 and M0, R4, X4, B4, W, R3, X3, B3 (Intel APX
/// specification 7.0, 3.1.2.1).
fn encode(form: &Form, wide: bool, reg: u8, rm: Rm, immediate: u8) -> Vec<u8> {
    let &(_, prefix, opcode, _, has_immediate) = form;
    let (base, index) = match rm {
        Rm::Register(register) => (register, 0),
        Rm::Address { base, index, .. } => (base, index.map_or(0, |(index, _)| index)),
    };
    let bit = |value: u8, from: u8, to: u8| (value >> from & 1) << to;
    let payload = 0x80
        | bit(reg, 4, 6)
        | bit(index, 4, 5)
        | bit(base, 4, 4)
        | u8::from(wide) << 3
        | bit(reg, 3, 2)
        | bit(index, 3, 1)
        | bit(base, 3, 0);
    let mut insn: Vec<u8> = prefix.into_iter().collect();
    insn.extend([0xD5, payload, opcode]);
    let reg = (reg & 7) << 3;
    match rm {
        Rm::Register(register) => insn.push(0xC0 | reg | register & 7),
        Rm::Address {
            base,
            index,
            displacement,
        } => {
            if index.is_some() || base & 7 == 4 {
                // The index 4 stands for none.
                let (index, scale) = index.unwrap_or((4, 0));
                insn.push(0x44 | reg);
                insn.push(scale << 6 | (index & 7) << 3 | base & 7);
            } else {
                insn.push(0x40 | reg | base & 7);
            }
            insn.push(displacement as u8);
        }
    }
    if has_immediate {
        insn.push(immediate);
    }
    insn
}

/// A register other than RSP, from R16 on if `is_new`.
fn register(random: &mut Random, is_new: bool) -> u8 {
    loop {
        let register = (random.next() & 0x1F) as u8 | u8::from(is_new) << 4;
        if register != 4 {
            return register;
        }
    }
}

/// Operands of which at least one is a new register.
fn operands(random: &mut Random, is_memory: bool, number: usize) -> (u8, Rm) {
    if !is_memory {
        let reg = register(random, number % 3 != 0);
        return (reg, Rm::Register(register(random, number % 3 != 1)));
    }
    let base = register(random, number % 3 != 0);
    let index = loop {
        let index = register(random, number % 3 != 1);
        if index != base {
            break index;
        }
    };
    let scale = random.next() as u8 & 3;
    let has_index = number % 3 != 2;
    let address = Rm::Address {
        base,
        index: has_index.then_some((index, scale)),
        displacement: random.next() as i8 & 0x3F,
    };
    (register(random, false), address)
}

#[test]
fn new_registers_of_vector_instructions_match_the_interpreter() {
    let mut scout = Machine::new(Mode::Long);
    let mut native = Machine::new(Mode::Long);
    let mut direct = Machine::new(Mode::Long);
    let mut random = Random(0x2E_B2);
    let mut failures = BTreeMap::new();
    let mut others = BTreeMap::new();
    let mut compared = 0;
    for form in &FORMS {
        for number in 0..2 * 2 * VARIANTS {
            let is_memory = number & 1 != 0;
            let excluded = if is_memory { Registers } else { Memory };
            if form.3 == excluded {
                continue;
            }
            let (reg, rm) = operands(&mut random, is_memory, number >> 2);
            let insn = encode(form, number & 2 != 0, reg, rm, random.next() as u8);
            let what = format!("{} {insn:02X?}: r{reg}, {rm:?}", form.0);
            let (class, refusal) = classify(&mut scout, &insn);
            if class != Class::Native {
                others.insert(form.0, format!("{what} {class:?} {refusal}"));
            }
            // The operand lies in the first bytes of the data.
            let point = |machine: &mut Machine, _: u64| {
                if let Rm::Address { base, index, .. } = rm {
                    machine.cpu.set_reg(base, Mode::Long.data() + 0x100, 8);
                    if let Some((index, _)) = index {
                        machine.cpu.set_reg(index, 0_u64.wrapping_sub(9), 8);
                    }
                }
            };
            let found = check_from(&mut native, &mut direct, &insn, &point);
            compared += usize::from(found.is_some());
            if let Some(first) = found.as_ref().and_then(|found| found.first()) {
                failures.entry(form.0).or_insert(format!("{what} {first}"));
            }
        }
    }
    println!("[rex2-vector] compared={compared}");
    assert!(failures.is_empty(), "{failures:#?}");
    assert!(others.is_empty(), "not native: {others:#?}");
    assert!(compared > 600);
}
