//! Instructions of newer extensions for hosts that do not have them.
//!
//! Guest code keeps many Advanced SIMD and floating-point instructions in their
//! original encoding, see [`ArmHostOp`] and [`ArmSequence`]. A Cortex-A72 has Armv8.0
//! alone. Here, the instructions of the later extensions become several ones of
//! Armv8.0 with the same results, NaN payloads and status flags.
//!
//! The replacements only change vector registers that the guest instruction does not
//! name, its destination and FPSR, and they never leave the native code. Half precision
//! is arithmetic with FPCR.FZ16 clear, because these hosts do not keep the bit, and the
//! conversions that it uses need FPCR.AHP clear. The runtime executes the instructions
//! itself while the guest has one of them set.
//!
//! Without a replacement are the rounds of SM3 and SM4 and the conversions and dot
//! products of BFloat16, for which the runtime has functions.

mod ciphers;
mod complex;
mod embedded;
mod flags;
mod halves;
mod products;
mod rounding;
#[cfg(all(test, target_arch = "aarch64", feature = "jit"))]
mod tests;

use rax_core::extensions::aarch64::{Extensions, host, needed_by};

use crate::ir::ops::{ARM_SEQUENCE_FIELDS, ArmHostOp, ArmSequence, ArmStep};
use crate::ir::types::VReg;

pub(in crate::lower) use self::embedded::Replacements;

use super::sequence::step_branch;

/// The extensions whose instructions have a replacement here.
const REPLACED: [Extensions; 14] = [
    Extensions::FLAGM,
    Extensions::JSCVT,
    Extensions::FCMA,
    Extensions::RDM,
    Extensions::DOTPROD,
    Extensions::FP16,
    Extensions::FHM,
    Extensions::BF16,
    Extensions::I8MM,
    Extensions::FRINTTS,
    Extensions::AES,
    Extensions::PMULL,
    Extensions::SHA2,
    Extensions::SHA3,
];

/// `Vd` and the fields of the sources.
const RD: u32 = 0;
const RN: u32 = 5;
const RM: u32 = 16;
const RA: u32 = 10;

/// The number of general-purpose temporaries of a sequence.
const GENERAL: u32 = crate::ir::ops::ARM_SEQUENCE_TEMPORARIES as u32;
/// The temporary for the only general-purpose operand of a single instruction.
const OPERAND: u32 = 2;

const AND: u32 = 0x4e20_1c00;
const BIC: u32 = 0x4e60_1c00;
const ORR: u32 = 0x4ea0_1c00;
const EOR: u32 = 0x6e20_1c00;
/// Selects `Vn` where `Vd` is 1, and `Vm` elsewhere.
const BSL: u32 = 0x6e60_1c00;
/// Inserts `Vn` where `Vm` is 1.
const BIT: u32 = 0x6ea0_1c00;
const NOT: u32 = 0x6e20_5800;
const EXT: u32 = 0x6e00_0000;
const MOVI_ZERO: u32 = 0x6f00_e400;

// Instructions with the element size in bits [23:22].
const ADD: u32 = 0x4e20_8400;
const ADDP: u32 = 0x4e20_bc00;
const CMHI: u32 = 0x6e20_3400;
const CMEQ: u32 = 0x6e20_8c00;
const CMTST: u32 = 0x4e20_8c00;

// Instructions with the shift and the element size in bits [22:16].
const SHL: u32 = 0x4f00_5400;
const USHR: u32 = 0x6f00_0400;
/// Shifts left and keeps the low bits of `Vd`.
const SLI: u32 = 0x6f00_5400;
/// Shifts right and keeps the high bits of `Vd`.
const SRI: u32 = 0x6f00_4400;

/// The Q bit, which selects vectors of 128 bits.
const Q: u32 = 1 << 30;

/// `value` in every element of `bits` bits.
fn splat(bits: u32, value: u64) -> u128 {
    let element = u128::from(value) & (u128::MAX >> (128 - bits));
    (0..128 / bits).fold(0, |all, index| all | element << (index * bits))
}

/// The steps that replace one instruction.
struct Expansion {
    /// The instruction. Its general-purpose registers are temporaries.
    word: u32,
    general: u32,
    steps: Vec<ArmStep>,
    /// Vector registers that the steps must not use for other values.
    reserved: u32,
    /// All registers that the steps have used, and those with a value that a later
    /// step needs.
    temporaries: u32,
    live: u32,
    /// The general-purpose temporaries that are free.
    free_general: Vec<u32>,
    writes_flags: bool,
}

impl Expansion {
    fn field(&self, low: u32, bits: u32) -> u32 {
        self.word >> low & ((1 << bits) - 1)
    }

    fn register(&self, low: u32) -> u32 {
        self.field(low, 5)
    }

    /// A vector register for a new value.
    fn temporary(&mut self) -> Option<u32> {
        let free = !(self.reserved | self.live);
        let known = free & self.temporaries;
        let candidates = if known != 0 { known } else { free };
        let register = candidates.checked_ilog2()?;
        self.temporaries |= 1 << register;
        self.live |= 1 << register;
        Some(register)
    }

    /// The first of four new registers with consecutive numbers, as a table needs
    /// them.
    fn table(&mut self) -> Option<u32> {
        let used = self.reserved | self.live;
        let first = (0..=28).rev().find(|first| used >> first & 15 == 0)?;
        self.temporaries |= 15 << first;
        self.live |= 15 << first;
        Some(first)
    }

    /// Let new values take the registers of `values`. Those of the guest keep theirs.
    fn release(&mut self, values: &[u32]) {
        for register in values {
            self.live &= !(1 << register);
        }
    }

    /// An instruction with vector registers only.
    fn emit(&mut self, word: u32) {
        self.emit_general(word, 0);
    }

    /// An instruction whose fields at the bits in `general` name general-purpose
    /// temporaries, or XZR.
    fn emit_general(&mut self, word: u32, general: u32) {
        debug_assert!(needed_by(word).is_empty(), "{word:#010x} is not in Armv8.0");
        let general = ARM_SEQUENCE_FIELDS
            .into_iter()
            .filter(|shift| word >> shift & 31 != 31)
            .fold(0, |kept, shift| kept | general & 1 << shift);
        self.steps.push(ArmStep::Instruction { word, general });
    }

    fn unary_in(&mut self, opcode: u32, rd: u32, rn: u32) {
        self.emit(opcode | rn << RN | rd);
    }

    fn unary(&mut self, opcode: u32, rn: u32) -> Option<u32> {
        let result = self.temporary()?;
        self.unary_in(opcode, result, rn);
        Some(result)
    }

    fn binary_in(&mut self, opcode: u32, rd: u32, rn: u32, rm: u32) {
        self.emit(opcode | rm << RM | rn << RN | rd);
    }

    fn binary(&mut self, opcode: u32, rn: u32, rm: u32) -> Option<u32> {
        let result = self.temporary()?;
        self.binary_in(opcode, result, rn, rm);
        Some(result)
    }

    fn copy(&mut self, rn: u32) -> Option<u32> {
        self.binary(ORR, rn, rn)
    }

    fn constant_in(&mut self, vector: u32, value: u128) {
        if value == 0 {
            self.emit(MOVI_ZERO | vector);
        } else {
            let vector = vector as u8;
            self.steps.push(ArmStep::Constant { vector, value });
        }
    }

    fn constant(&mut self, value: u128) -> Option<u32> {
        let result = self.temporary()?;
        self.constant_in(result, value);
        Some(result)
    }

    /// Shift the elements of `bits` bits to the right by `amount`, 1 to `bits`.
    fn shift_right_in(&mut self, opcode: u32, bits: u32, rd: u32, rn: u32, amount: u32) {
        self.unary_in(opcode | (2 * bits - amount) << 16, rd, rn);
    }

    /// Shift the elements of `bits` bits to the left by `amount`, less than `bits`.
    fn shift_left_in(&mut self, opcode: u32, bits: u32, rd: u32, rn: u32, amount: u32) {
        self.unary_in(opcode | (bits + amount) << 16, rd, rn);
    }

    /// The elements of `rn` with `bits` bits, rotated right by `amount`, which is not 0.
    fn rotated(&mut self, bits: u32, rn: u32, amount: u32) -> Option<u32> {
        let result = self.temporary()?;
        self.shift_right_in(USHR, bits, result, rn, amount);
        self.shift_left_in(SLI, bits, result, rn, bits - amount);
        Some(result)
    }

    /// The 16 bytes from `offset` on of `rn`, continued with `rm`.
    fn extract(&mut self, rn: u32, rm: u32, offset: u32) -> Option<u32> {
        self.binary(EXT | offset << 11, rn, rm)
    }

    /// Element `index` of `bits` bits in all elements.
    fn duplicate(&mut self, bits: u32, rn: u32, index: u32) -> Option<u32> {
        const DUP: u32 = 0x4e00_0400;
        self.unary(DUP | lane(bits, index), rn)
    }

    /// Element `index` of `bits` bits, with zeros in all other elements.
    fn isolate(&mut self, bits: u32, rn: u32, index: u32) -> Option<u32> {
        let result = self.temporary()?;
        self.isolate_in(bits, result, rn, index);
        Some(result)
    }

    fn isolate_in(&mut self, bits: u32, rd: u32, rn: u32, index: u32) {
        const DUP_SCALAR: u32 = 0x5e00_0400;
        self.unary_in(DUP_SCALAR | lane(bits, index), rd, rn);
    }
}

/// The field `imm5` of `DUP`, in its place.
fn lane(bits: u32, index: u32) -> u32 {
    (index << 1 | 1) * (bits / 8) << 16
}

/// The steps that replace `word`, whose fields in `general` name temporaries, without
/// the vector registers in `reserved`. `None` if there are none.
fn expand(word: u32, general: u32, reserved: u32, free_general: Vec<u32>) -> Option<Expansion> {
    let mut expansion = Expansion {
        word,
        general,
        steps: Vec::new(),
        reserved,
        temporaries: 0,
        live: 0,
        free_general,
        writes_flags: false,
    };
    let needed = needed_by(word);
    let has = |extensions| !needed.common(extensions).is_empty();
    if has(Extensions::OTHER) {
        None
    } else if has(Extensions::FCMA) {
        expansion.complex()
    } else if has(Extensions::DOTPROD | Extensions::I8MM) {
        expansion.dot_product()
    } else if has(Extensions::RDM) {
        expansion.doubling_accumulation()
    } else if has(Extensions::FHM | Extensions::BF16) {
        expansion.long_accumulation()
    } else if has(Extensions::FP16) {
        expansion.halves()
    } else if has(Extensions::FRINTTS) {
        expansion.round_to_integer_size()
    } else if has(Extensions::JSCVT) {
        expansion.modular_conversion()
    } else if has(Extensions::FLAGM) {
        expansion.flags()
    } else {
        expansion.cipher()
    }?;
    Some(expansion)
}

/// The vector registers that `word` may name, with the lists of tables.
fn named_vectors(word: u32) -> u32 {
    let first = word >> RN;
    // Indexed multiplications have shorter fields.
    let fields = [
        word,
        word >> RA,
        word >> RM,
        word >> RM & 15,
        word >> RM & 7,
    ];
    let table = (0..4).map(|offset| first + offset);
    let numbers = fields.into_iter().chain(table);
    numbers.fold(0, |named, number| named | 1 << (number & 31))
}

/// Whether an instruction of the host, or a replacement for it, executes `word`.
pub fn executes_on_host(word: u32) -> bool {
    host().contains(needed_by(word))
        || ArmHostOp::decode(word)
            .and_then(replaced_instruction)
            .is_some()
}

/// The steps for `operation`, whose general-purpose register is [`OPERAND`]. `None` if
/// there is no replacement.
fn expanded(operation: ArmHostOp) -> Option<Expansion> {
    let raw = operation.raw;
    let renamed = operation.with_general(OPERAND as u8);
    let general = match renamed {
        Some(_) if operation.writes_general() => 1 << RD,
        Some(_) => 1 << RN,
        None => 0,
    };
    let free = (0..GENERAL).filter(|&number| renamed.is_none() || number != OPERAND);
    let word = renamed.unwrap_or(raw);
    expand(word, general, named_vectors(raw), free.collect())
}

/// `operation` as a sequence of instructions that the host has. `None` if the host
/// has the instruction itself, or if there is no replacement.
pub(super) fn replaced_instruction(operation: ArmHostOp) -> Option<ArmSequence> {
    let raw = operation.raw;
    if host().contains(needed_by(raw)) {
        return None;
    }
    let expansion = expanded(operation)?;
    let writes_general = operation.writes_general();
    let mut steps = expansion.steps;
    if operation.with_general(OPERAND as u8).is_some() {
        let general = OPERAND as u8;
        // An operation without a register names XZR.
        if !writes_general {
            let register = operation.general.unwrap_or(VReg::Imm(0));
            steps.insert(0, ArmStep::Fetch { general, register });
        } else if let Some(register) = operation.general {
            steps.push(ArmStep::Deliver { general, register });
        }
    }
    Some(ArmSequence {
        raw,
        checks: Vec::new(),
        requires_zero: None,
        steps,
        access: None,
        elements: None,
        vector_sources: named_vectors(raw),
        vector_destinations: if writes_general { 0 } else { 1 << (raw & 31) },
        vector_temporaries: expansion.temporaries,
        writes_flags: expansion.writes_flags,
    })
}

/// `sequence` with instructions that the host has. `None` if it has all of them, and
/// an error if there is no replacement for one.
pub(super) fn replaced_sequence(sequence: &ArmSequence) -> Result<Option<ArmSequence>, u32> {
    let available = host();
    if REPLACED
        .iter()
        .all(|&extension| available.contains(extension))
    {
        return Ok(None);
    }
    let is_missing = |step: &ArmStep| match *step {
        ArmStep::Instruction { word, .. } if !available.contains(needed_by(word)) => Some(word),
        _ => None,
    };
    if let Some(word) = sequence.checks.iter().find_map(is_missing) {
        return Err(word);
    }
    if !sequence.steps.iter().any(|step| is_missing(step).is_some()) {
        return Ok(None);
    }

    let used_general = used_general_temporaries(sequence);
    let reserved =
        sequence.vector_sources | sequence.vector_destinations | sequence.vector_temporaries;
    let mut temporaries = 0;
    let mut steps = Vec::with_capacity(4 * sequence.steps.len());
    let mut starts = Vec::with_capacity(sequence.steps.len() + 1);
    let mut branches = Vec::new();
    for (index, step) in sequence.steps.iter().enumerate() {
        starts.push(steps.len());
        let Some(word) = is_missing(step) else {
            if let ArmStep::Instruction { word, .. } = *step
                && let Some((mask, distance)) = step_branch(word)
            {
                branches.push((index, mask, index + distance));
            }
            steps.push(step.clone());
            continue;
        };
        let ArmStep::Instruction { general, .. } = *step else {
            return Err(word);
        };
        let free = (0..GENERAL).filter(|number| used_general >> number & 1 == 0);
        let expansion = expand(word, general, reserved, free.collect()).ok_or(word)?;
        if expansion.writes_flags && !sequence.writes_flags {
            return Err(word);
        }
        temporaries |= expansion.temporaries;
        steps.extend(expansion.steps);
    }
    starts.push(steps.len());
    // The offsets of branches count steps.
    for (index, mask, target) in branches {
        let distance = (starts[target] - starts[index]) as u32;
        if let ArmStep::Instruction { word, .. } = &mut steps[starts[index]] {
            *word = *word & !mask | distance << mask.trailing_zeros();
        }
    }
    let mut result = sequence.clone();
    result.steps = steps;
    result.vector_temporaries |= temporaries;
    Ok(Some(result))
}

/// Whether the lowerer can execute `sequence` on this host.
pub fn executes_sequence_on_host(sequence: &ArmSequence) -> bool {
    replaced_sequence(sequence).is_ok()
}

/// The numbers in the fields of `word` at the bits in `general`, with one bit for each.
fn named_temporaries(word: u32, general: u32) -> u32 {
    ARM_SEQUENCE_FIELDS
        .into_iter()
        .filter(|shift| general >> shift & 1 != 0)
        .fold(0, |named, shift| named | 1 << (word >> shift & 31))
}

/// The general-purpose temporaries that `sequence` uses, with one bit for each.
fn used_general_temporaries(sequence: &ArmSequence) -> u32 {
    use crate::ir::ops::{ARM_SEQUENCE_ADDRESS, ARM_SEQUENCE_TAGS};

    let mut used = 0;
    if sequence.access.is_some() || sequence.elements.is_some() {
        used |= 1 << ARM_SEQUENCE_ADDRESS | 1 << ARM_SEQUENCE_TAGS;
    }
    for step in sequence.checks.iter().chain(&sequence.steps) {
        match *step {
            ArmStep::Instruction { word, general } => used |= named_temporaries(word, general),
            ArmStep::Load { general, .. }
            | ArmStep::Store { general, .. }
            | ArmStep::Fetch { general, .. }
            | ArmStep::Deliver { general, .. }
            | ArmStep::RequireZero { general } => used |= 1 << general,
            ArmStep::Constant { .. }
            | ArmStep::LoadVector { .. }
            | ArmStep::StoreVector { .. }
            | ArmStep::SelectBits { .. }
            | ArmStep::Locate => {}
        }
    }
    used
}
