//! VEX instructions for x86-64 hosts without AVX.
//!
//! The lowerers for guests of another architecture write their vector code with VEX
//! instructions of 128 bits. On a host without AVX, AVX2, FMA or F16C, [`replace`] gives
//! legacy instructions up to SSE4.2 with the same result and the same exceptions. Atom
//! processors up to Tremont are such hosts, and so is Rosetta before macOS 15.
//!
//! AES-NI and PCLMULQDQ are optional for every processor. A host without them has
//! [`replace_cipher`] for the legacy and for the VEX form. Only the lowerer knows whether
//! the host has them, so that [`replace`] gives their legacy form.
//!
//! A replacement changes only the target of its instruction. It keeps the registers that
//! it needs in between below the stack pointer, together with its [slots](steps::Value).
//! The flags stay as they are, as with the VEX instruction, and no step has a memory
//! operand of the guest that could fault.
//!
//! The lowerer for x86 guests has registers of 256 bits to replace, whose upper halves are
//! in the state of the guest. `rax_smir_x86_64::lower::split::sse` has its own steps for
//! them, with the same methods.

mod ciphers;
mod compare;
mod exact;
pub mod fused;
pub mod halves;
mod sequence;
pub mod steps;
#[cfg(test)]
mod tests;

pub use self::ciphers::{replace_cipher, replace_mix_columns};
use self::fused::Fused;
use self::sequence::Sequence;
pub(crate) use self::sequence::emit_opcode;
use self::steps::*;

const PCMPGTB: Insn = insn(1, 1, 0x64);
const PSHUFB: Insn = insn(2, 1, 0x00);
const PSHUFLW: Insn = insn(1, 3, 0x70);
const PUNPCKLQDQ: Insn = insn(1, 1, 0x6C);
const PMOVZXDQ: Insn = insn(2, 1, 0x35);
const PACKUSDW: Insn = insn(2, 1, 0x2B);
const PBLENDW: Insn = insn(3, 1, 0x0E);

/// Operand in the `ModRM.rm` field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Register(u8),
    /// Memory of the caller. It has 16 bytes, unless the instruction takes fewer.
    Memory {
        /// Whether the address is a multiple of 16.
        is_aligned: bool,
    },
}

/// A VEX instruction with vector registers of 128 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VexInstruction {
    pub insn: Insn,
    /// `ModRM.reg`
    pub register: u8,
    /// `VEX.vvvv`
    pub first: u8,
    pub source: Source,
    pub immediate: Option<u8>,
}

/// Legacy instructions for one VEX instruction. The parts follow each other.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Replacement {
    pub before: Vec<u8>,
    pub memory: Option<MemoryStep>,
    pub after: Vec<u8>,
}

/// A legacy instruction with the memory operand of the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryStep {
    pub insn: Insn,
    pub register: u8,
    pub immediate: Option<u8>,
    /// Bytes by which the stack pointer is lower than at the start.
    pub depth: i32,
}

/// Legacy form of an instruction that SSE has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Legacy {
    /// The same operands. A packed instruction wants aligned memory.
    Same { is_packed: bool },
    /// The first source is the target.
    Binary(Binary),
    /// Shift by an immediate, with the target in `VEX.vvvv`.
    Shift,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Binary {
    is_packed: bool,
    /// Whether the result does not depend on the order of the sources.
    is_commutative: bool,
    /// Whether the second source is a general register.
    has_general_source: bool,
}

/// VPBLENDW for a VPBLENDD, and any other instruction as it is.
fn with_words(instruction: VexInstruction) -> VexInstruction {
    const VPBLENDD: Insn = insn(3, 1, 0x02);
    let (VPBLENDD, Some(lanes)) = (instruction.insn, instruction.immediate) else {
        return instruction;
    };
    let words = (0..4).fold(0, |words, lane| {
        words | (lanes >> lane & 1) * 3 << (2 * lane)
    });
    VexInstruction {
        insn: PBLENDW,
        immediate: Some(words),
        ..instruction
    }
}

/// The replacement for `instruction`, or `None` if there is none.
pub fn replace(instruction: VexInstruction) -> Option<Replacement> {
    let instruction = with_words(instruction);
    let VexInstruction {
        insn,
        register,
        first,
        source,
        immediate,
    } = instruction;
    let Some(form) = legacy_form(instruction) else {
        return replace_by_sequence(instruction);
    };
    let is_usable = |is_packed: bool| source != Source::Memory { is_aligned: false } || !is_packed;
    let mut replacement = Replacement::default();
    match form {
        Legacy::Same { is_packed } if is_usable(is_packed) => {
            replacement.emit(insn, register, source, immediate);
        }
        Legacy::Shift => {
            let value = Source::Register(first);
            replacement.copy(first, source)?;
            replacement.emit(insn, register, value, immediate);
        }
        Legacy::Binary(binary) if is_usable(binary.is_packed) => {
            let is_target =
                |number| !binary.has_general_source && source == Source::Register(number);
            let (mut kept, mut source) = (first, source);
            if is_target(register) && first != register {
                if !binary.is_commutative {
                    return replace_by_sequence(instruction);
                }
                kept = register;
                source = Source::Register(first);
            }
            replacement.copy(register, Source::Register(kept))?;
            replacement.emit(insn, register, source, immediate);
        }
        _ => return replace_by_sequence(instruction),
    }
    Some(replacement)
}

impl Replacement {
    fn emit(&mut self, insn: Insn, register: u8, source: Source, immediate: Option<u8>) {
        match source {
            Source::Register(source) => {
                sequence::emit_registers(&mut self.before, insn, register, source, immediate);
            }
            Source::Memory { .. } => {
                self.memory = Some(MemoryStep {
                    insn,
                    register,
                    immediate,
                    depth: 0,
                });
            }
        }
    }

    /// Copy a register to another one. `None` for memory.
    fn copy(&mut self, target: u8, source: Source) -> Option<()> {
        let Source::Register(source) = source else {
            return None;
        };
        if source != target {
            sequence::emit_registers(&mut self.before, MOVAPS, target, source, None);
        }
        Some(())
    }
}

fn legacy_form(instruction: VexInstruction) -> Option<Legacy> {
    let is_memory = matches!(instruction.source, Source::Memory { .. });
    let Insn {
        map,
        prefix,
        opcode,
        ..
    } = instruction.insn;
    let binary = |is_packed| {
        Some(Legacy::Binary(Binary {
            is_packed,
            is_commutative: is_commutative(instruction.insn),
            has_general_source: false,
        }))
    };
    let same = |is_packed| Some(Legacy::Same { is_packed });
    match (map, prefix, opcode) {
        // MOVSS and MOVSD between registers insert into the first source.
        (1, 2 | 3, 0x10) if !is_memory => binary(false),
        // MOVUPS, MOVUPD, MOVSS, MOVSD, MOVLPS and MOVHPS to memory, MOVDQU, LDDQU.
        (1, _, 0x10 | 0x11) | (1, 0 | 1, 0x13 | 0x17) | (1, 2, 0x6F | 0x7F) | (1, 3, 0xF0) => {
            same(false)
        }
        // MOVAPS, MOVAPD, MOVDQA.
        (1, 0 | 1, 0x28 | 0x29) | (1, 1, 0x6F | 0x7F) => same(true),
        // MOVD, MOVQ, PEXTR, EXTRACTPS, CVTSS2SI and its relatives, UCOMIS, COMIS,
        // MOVMSK, PMOVMSKB, LDMXCSR, STMXCSR.
        (1, 1, 0x6E | 0x7E | 0xD6 | 0xC5 | 0xD7) | (1, 2, 0x7E) | (3, 1, 0x14..=0x17) => {
            same(false)
        }
        (1, 2 | 3, 0x2C | 0x2D) | (1, 0 | 1, 0x2E | 0x2F | 0x50) | (1, 0, 0xAE) => same(false),
        // PTEST, then the operations and conversions with one packed source: SQRT, RSQRT,
        // RCP, CVTDQ2PS, CVTPS2DQ, CVTTPS2DQ, MOVSLDUP, MOVSHDUP, PSHUFD, PSHUFLW,
        // PSHUFHW, PABS, PHMINPOSUW, AESIMC, ROUND, AESKEYGENASSIST, CVTPD2PS, CVTPD2DQ,
        // CVTTPD2DQ.
        (2, 1, 0x17 | 0x1C..=0x1E | 0x41 | 0xDB) | (3, 1, 0x08 | 0x09 | 0xDF) => same(true),
        (1, 0 | 1, 0x51) | (1, 0, 0x52 | 0x53) | (1, 0..=2, 0x5B) => same(true),
        (1, 2, 0x12 | 0x16) | (1, 1..=3, 0x70) | (1, 1, 0x5A) | (1, 1 | 3, 0xE6) => same(true),
        // Those with a smaller one: MOVDDUP, CVTPS2PD, CVTDQ2PD, PMOVSX, PMOVZX.
        (1, 3, 0x12) | (1, 0, 0x5A) | (1, 2, 0xE6) | (2, 1, 0x20..=0x25 | 0x30..=0x35) => {
            same(false)
        }

        // PINSRW, PINSRB, PINSRD, PINSRQ, CVTSI2SS, CVTSI2SD.
        (1, 1, 0xC4) | (3, 1, 0x20 | 0x22) | (1, 2 | 3, 0x2A) => Some(Legacy::Binary(Binary {
            is_packed: false,
            is_commutative: false,
            has_general_source: true,
        })),
        // MOVLPS, MOVHPS and their relatives, the arithmetic, conversions, comparisons
        // and rounding of the lowest element, INSERTPS.
        (1, 0 | 1, 0x12 | 0x16) | (3, 1, 0x0A | 0x0B | 0x21) => binary(false),
        (1, 2 | 3, 0x51..=0x53 | 0x58..=0x5A | 0x5C..=0x5F) => binary(false),
        (1, _, 0xC2) if instruction.immediate? < 8 => binary(prefix < 2),
        _ if is_packed_binary(instruction.insn) => binary(true),

        (1, 1, 0x71..=0x73) => Some(Legacy::Shift),
        _ => None,
    }
}

/// Whether the result does not depend on the order of the sources.
pub fn is_commutative(insn: Insn) -> bool {
    match (insn.map, insn.prefix, insn.opcode) {
        // ANDPS, ORPS, XORPS.
        (1, 0 | 1, 0x54 | 0x56 | 0x57) => true,
        // PCMPEQ, PADDQ, PMULLW, PMINUB, PAND, PADDUS, PMAXUB, PAVG, PMULH.
        (1, 1, 0x74..=0x76 | 0xD4 | 0xD5 | 0xDA..=0xDE | 0xE0 | 0xE3..=0xE5) => true,
        // PMINSW, POR, PADDS, PMAXSW, PXOR, PMULUDQ, PMADDWD, PSADBW, PADD.
        (1, 1, 0xEA..=0xEF | 0xF4..=0xF6 | 0xFC..=0xFE) => true,
        // PMULHRSW, PMULDQ, PCMPEQQ, PMINSB to PMAXUD, PMULLD.
        (2, 1, 0x0B | 0x28 | 0x29 | 0x38..=0x40) => true,
        _ => false,
    }
}

/// Whether SSE has the instruction with a first source that is its target and a second
/// one of 16 bytes.
fn is_packed_binary(insn: Insn) -> bool {
    match (insn.map, insn.prefix, insn.opcode) {
        // UNPCKL, UNPCKH, AND, ANDN, OR, XOR, ADD, MUL, SUB, MIN, DIV, MAX, SHUF.
        (1, 0 | 1, 0x14 | 0x15 | 0x54..=0x59 | 0x5C..=0x5F | 0xC6) => true,
        // HADD, HSUB, ADDSUB.
        (1, 1 | 3, 0x7C | 0x7D | 0xD0) => true,
        // PUNPCK, PACK, PCMPGT, PCMPEQ.
        (1, 1, 0x60..=0x6D | 0x74..=0x76) => true,
        // All others from PSRLW to PADDD. The shifts take their count from the lowest
        // quadword.
        (1, 1, 0xD1..=0xD5 | 0xD8..=0xE5 | 0xE8..=0xEF) => true,
        (1, 1, 0xF1..=0xF6 | 0xF8..=0xFE) => true,
        // PSHUFB, PHADD, PMADDUBSW, PHSUB, PSIGN, PMULHRSW.
        (2, 1, 0x00..=0x0B) => true,
        // PMULDQ, PCMPEQQ, PACKUSDW, PCMPGTQ, PMIN, PMAX, PMULLD.
        (2, 1, 0x28 | 0x29 | 0x2B | 0x37..=0x40) => true,
        // AESENC, AESENCLAST, AESDEC, AESDECLAST.
        (2, 1, 0xDC..=0xDF) => true,
        // BLENDPS, BLENDPD, PBLENDW, PALIGNR, DPPS, DPPD, MPSADBW, PCLMULQDQ.
        (3, 1, 0x0C..=0x0F | 0x40..=0x42 | 0x44) => true,
        _ => false,
    }
}

/// Steps with registers for values in between.
fn replace_by_sequence(instruction: VexInstruction) -> Option<Replacement> {
    let mut code = Sequence::begin(instruction);
    let VexInstruction {
        insn,
        register,
        first,
        immediate,
        ..
    } = instruction;
    let operand = code.operand();
    let second = Value::Register(operand);
    let first = Value::Register(first);
    let byte = immediate.unwrap_or(0);
    // MOVAPS and its relatives in the other direction do not get here: they have the
    // target in memory.
    let result = match (insn.map, insn.prefix, insn.opcode) {
        (1, _, 0xC2) => compare::compare(&mut code, insn, [first, second], byte),
        // VBLENDVPS, VBLENDVPD, VPBLENDVB.
        (3, 1, 0x4A..=0x4C) => {
            let mask = Value::Register(byte >> 4);
            blend_by_signs(&mut code, insn, [first, second], mask)
        }
        (2, 1, 0x45..=0x47) => shift_by_elements(&mut code, insn, [first, second]),
        (2, 1, 0x18 | 0x58 | 0x59 | 0x78 | 0x79) => repeat(&mut code, insn.opcode, second),
        // VPERMILPS, VPERMILPD.
        (3, 1, 0x04 | 0x05) => {
            let order = match insn.opcode {
                0x04 => byte,
                _ => [0x44, 0x4E, 0xE4, 0xEE][usize::from(byte & 3)],
            };
            let [result, ..] = code.spares();
            code.step(PSHUFD, result, second, Some(order));
            result
        }
        (2, 1, 0x13) => {
            let free = code.spares();
            halves::singles_from_halves(&mut code, second, free)
        }
        (3, 1, 0x1D) => {
            let Source::Register(target) = instruction.source else {
                return None;
            };
            let result = convert_to_halves(&mut code, Value::Register(register), byte);
            return Some(code.finish(target, result));
        }
        (2, 1, 0x96..=0x9F | 0xA6..=0xAF | 0xB6..=0xBF) => {
            let old = Value::Register(register);
            // The first two operands are factors. Their order decides which NaN is the
            // result.
            let operands = match insn.opcode >> 4 {
                0x9 => [old, second, first],
                0xA => [first, old, second],
                _ => [first, second, old],
            };
            fuse(&mut code, insn, old, operands)
        }
        _ => {
            // One instruction with a target that is its second source, or with memory
            // that is not aligned.
            let reads_first = match legacy_form(instruction)? {
                Legacy::Same { .. } => false,
                Legacy::Binary(_) => true,
                Legacy::Shift => return None,
            };
            if !reads_first && !writes_vector(insn) {
                return None;
            }
            let [result, ..] = code.spares();
            if reads_first {
                code.get(result, first);
            }
            code.step(insn, result, second, immediate);
            result
        }
    };
    Some(code.finish(register, result))
}

/// Whether an instruction with one packed source has a vector register as its target.
fn writes_vector(insn: Insn) -> bool {
    // PTEST has only flags as its result, and MOVAPS and MOVDQA can store.
    !matches!((insn.map, insn.opcode), (2, 0x17) | (1, 0x29) | (1, 0x7F))
}

/// `second` where the elements of `mask` have a sign, and `first` elsewhere.
fn blend_by_signs(code: &mut Sequence, insn: Insn, [first, second]: [Value; 2], mask: Value) -> u8 {
    let [result, selected, ..] = code.spares();
    match insn.opcode {
        0x4C => {
            code.get(selected, ZERO);
            code.step(PCMPGTB, selected, mask, None);
        }
        opcode => {
            // The upper doublewords have the signs of quadwords.
            let order = if opcode == 0x4B { 0xF5 } else { 0xE4 };
            code.step(PSHUFD, selected, mask, Some(order));
            code.shift(SHIFT_DWORDS, RIGHT_ARITHMETIC, selected, 31);
        }
    }
    code.get(result, second);
    code.registers(PAND, result, selected);
    code.step(PANDN, selected, first, None);
    code.registers(POR, result, selected);
    result
}

/// `VPSRLVD`, `VPSRLVQ`, `VPSRAVD`, `VPSLLVD`, `VPSLLVQ`.
///
/// SSE shifts all elements by the lowest quadword of a register. A shift for each of the
/// distances leaves one element of the result.
fn shift_by_elements(code: &mut Sequence, insn: Insn, [value, distances]: [Value; 2]) -> u8 {
    let opcode = match (insn.opcode, insn.wide) {
        (0x45, false) => 0xD2,
        (0x45, true) => 0xD3,
        (0x46, _) => 0xE2,
        (_, false) => 0xF2,
        (_, true) => 0xF3,
    };
    let shift = steps::insn(1, 1, opcode);
    let [result, distance, shifted, ..] = code.spares();
    let elements = if insn.wide { 2 } else { 4 };
    for element in 0..elements {
        match (insn.wide, element) {
            (true, 0) => code.get(distance, distances),
            (true, _) => code.step(PSHUFD, distance, distances, Some(0xEE)),
            (false, 0) => code.step(PMOVZXDQ, distance, distances, None),
            (false, 1) => {
                code.get(distance, distances);
                code.shift(SHIFT_QWORDS, RIGHT, distance, 32);
            }
            (false, 2) => {
                code.step(PSHUFD, distance, distances, Some(0xEE));
                code.registers(PMOVZXDQ, distance, distance);
            }
            (false, _) => {
                code.get(distance, distances);
                code.shift(SHIFT_QWORDS, RIGHT_BYTES, distance, 12);
            }
        }
        if element == 0 {
            code.get(result, value);
            code.registers(shift, result, distance);
            continue;
        }
        code.get(shifted, value);
        code.registers(shift, shifted, distance);
        let words = if insn.wide { 0xF0 } else { 3 << (2 * element) };
        code.step(PBLENDW, result, Value::Register(shifted), Some(words));
    }
    result
}

/// `VBROADCASTSS`, `VPBROADCASTD`, `VPBROADCASTQ`, `VPBROADCASTB`, `VPBROADCASTW`.
fn repeat(code: &mut Sequence, opcode: u8, source: Value) -> u8 {
    let [result, ..] = code.spares();
    match opcode {
        0x59 => code.step(PSHUFD, result, source, Some(0x44)),
        0x78 => {
            code.get(result, source);
            code.step(PSHUFB, result, ZERO, None);
        }
        0x79 => {
            code.step(PSHUFLW, result, source, Some(0));
            code.registers(PUNPCKLQDQ, result, result);
        }
        _ => code.step(PSHUFD, result, source, Some(0)),
    }
    result
}

/// `VCVTPS2PH`.
fn convert_to_halves(code: &mut Sequence, source: Value, immediate: u8) -> u8 {
    /// Two positions for MXCSR.
    const CONTROLS: [i32; 2] = [0, 4];
    /// Take the rounding mode from MXCSR.
    const OWN_MODE: u8 = 4;
    let free = code.spares();
    let changes_mode = immediate & OWN_MODE == 0;
    if changes_mode {
        halves::replace_rounding(code, immediate & 3, CONTROLS, free[0]);
    }
    let result = halves::halves_from_singles(code, source, free);
    code.step(PACKUSDW, result, ZERO, None);
    if changes_mode {
        halves::return_rounding(code, CONTROLS, [free[3], free[4]]);
    }
    result
}

/// An instruction of FMA with two factors and an addend.
fn fuse(code: &mut Sequence, insn: Insn, old: Value, operands: [Value; 3]) -> u8 {
    let operation = Fused::new(insn);
    let free = code.spares();
    let special = fused::classify(code, operation, operands, free);
    let other_way = code.jump_if_signed(special);
    let result = fused::fuse(code, operation, free);
    let end = code.jump();
    code.land(other_way);
    code.call_exact(operation);
    code.get(result, slot(fused::RESULT));
    code.land(end);
    code.end_test();
    if !operation.is_scalar {
        return result;
    }
    // MOVSS or MOVSD: the target keeps its other elements.
    let merged = if result == free[0] { free[1] } else { free[0] };
    code.get(merged, old);
    let prefix = if operation.is_double { 3 } else { 2 };
    code.registers(steps::insn(1, prefix, 0x10), merged, result);
    merged
}
