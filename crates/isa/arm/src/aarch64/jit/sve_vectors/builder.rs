//! Collects the A64 instructions that replace one SVE instruction.
//!
//! Vector registers have their numbers. General-purpose temporaries are the
//! numbers [`G0`] to [`G2`], where [`G2`] is the host address in an access.

use std::mem::offset_of;

use super::super::host::host_instruction;
use super::super::words::converts_scalable_halves;
use super::*;
use crate::aarch64::execute::math::FPCR_NEP;
#[cfg(target_arch = "aarch64")]
use rax_smir::ir::ops::ArmHostOp;
use rax_smir::ir::ops::{ArmCpuField, ArmElementAccess, ArmSequence, ArmSequenceAccess, ArmStep};
use rax_smir::ir::types::{ArchReg, ArmReg, VReg};

pub(super) const G0: u32 = 0;
pub(super) const G1: u32 = 1;
pub(super) const G2: u32 = 2;

/// General-purpose register fields of an A64 instruction.
pub(super) const RD: u32 = 1;
pub(super) const RN: u32 = 1 << 5;
pub(super) const RM: u32 = 1 << 16;

pub(super) const AND: u32 = 0x4e20_1c00;
pub(super) const BIC: u32 = 0x4e60_1c00;
pub(super) const ORR: u32 = 0x4ea0_1c00;
pub(super) const ORN: u32 = 0x4ee0_1c00;
pub(super) const EOR: u32 = 0x6e20_1c00;
/// Selects `Vn` where `Vd` is 1, and `Vm` elsewhere.
pub(super) const BSL: u32 = 0x6e60_1c00;
/// Inserts `Vn` where `Vm` is 1.
pub(super) const BIT: u32 = 0x6ea0_1c00;
/// Inserts `Vn` where `Vm` is 0.
pub(super) const BIF: u32 = 0x6ee0_1c00;
pub(super) const NOT: u32 = 0x6e20_5800;

// Instructions with the element size in bits [23:22].
pub(super) const ADD: u32 = 0x4e20_8400;
pub(super) const SUB: u32 = 0x6e20_8400;
pub(super) const NEG: u32 = 0x6e20_b800;
pub(super) const CMGT: u32 = 0x4e20_3400;
pub(super) const CMGE: u32 = 0x4e20_3c00;
pub(super) const CMHI: u32 = 0x6e20_3400;
pub(super) const CMHS: u32 = 0x6e20_3c00;
pub(super) const CMEQ: u32 = 0x6e20_8c00;
pub(super) const CMTST: u32 = 0x4e20_8c00;
pub(super) const UZP1: u32 = 0x4e00_1800;
pub(super) const UZP2: u32 = 0x4e00_5800;
pub(super) const TRN1: u32 = 0x4e00_2800;
pub(super) const TRN2: u32 = 0x4e00_6800;
pub(super) const ZIP1: u32 = 0x4e00_3800;

// Shifts by an immediate, which `Builder::shift_right` and `shift_left` encode.
pub(super) const SSHR: u32 = 0x4f00_0400;
pub(super) const USHR: u32 = 0x6f00_0400;
pub(super) const SHL: u32 = 0x4f00_5400;

// `AND` and `EOR` of W registers and an immediate.
const AND_IMMEDIATE: u32 = 0x1200_0000;
const EOR_IMMEDIATE: u32 = 0x5200_0000;
/// `LSR` of W registers by 16.
const LSR_16: u32 = 0x5310_7c00;

pub(super) struct Builder {
    pub(super) word: u32,
    /// Vector registers that the instruction may name.
    named: u32,
    /// Temporaries whose values no later step needs.
    released: u32,
    sequence: ArmSequence,
    /// Whether the host has all instructions.
    supported: bool,
    /// Whether vectors have 256 bits, and predicates 32.
    wide: bool,
    /// Whether the steps are for the upper half of a vector of 256 bits.
    upper: bool,
    /// The element size and the register of the last [`Self::predicate_selector`].
    selector: Option<(u32, u32)>,
    /// FIZ, AH and NEP as FPCR has them.
    alternates: u32,
}

/// `value` in every element of `1 << size` bytes.
pub(super) fn splat(size: u32, value: u64) -> u128 {
    let bits = 8 << size;
    let element = u128::from(value) & (u128::MAX >> (128 - bits));
    (0..16 >> size).fold(0, |all, index| all | element << (index * bits))
}

/// The value of `element` for the index of every element of `1 << size` bytes.
pub(super) fn elements(size: u32, element: impl Fn(u32) -> u64) -> u128 {
    let bits = 8 << size;
    (0..16 >> size).fold(0, |all, index| {
        let value = u128::from(element(index)) & (u128::MAX >> (128 - bits));
        all | value << (index * bits)
    })
}

/// `imm5` of the Advanced SIMD copy instructions.
fn lane(size: u32, index: u32) -> u32 {
    (index << 1 | 1) << size
}

pub(super) fn predicate_field(number: u32) -> ArmCpuField {
    let offset = offset_of!(AArch64Cpu, sve_p) + 4 * (number as usize & 15);
    ArmCpuField {
        offset: offset as u32,
        bytes: 4,
    }
}

impl Builder {
    pub(super) fn new(word: u32) -> Self {
        // The fields of registers in all classes, and the registers after them
        // that lists contain.
        let fields = [word, word >> 5, word >> 10, word >> 16];
        let lists = [word + 1, word + 2, word + 3, (word >> 5) + 1];
        // Indexed multiplications have shorter fields.
        let indexed = [word >> 16 & 7, word >> 16 & 15];
        let named = fields
            .into_iter()
            .chain(lists)
            .chain(indexed)
            .fold(0, |named, number| named | 1 << (number & 31));
        Self {
            word,
            named,
            released: 0,
            sequence: ArmSequence {
                raw: word,
                checks: Vec::new(),
                requires_zero: None,
                steps: Vec::new(),
                access: None,
                elements: None,
                vector_sources: 0,
                vector_destinations: 0,
                vector_temporaries: 0,
                writes_flags: false,
            },
            supported: true,
            wide: false,
            upper: false,
            selector: None,
            alternates: 0,
        }
    }

    /// As [`Self::new`], while FPCR has the controls `alternates` of FEAT_AFP.
    pub(super) fn with_alternates(word: u32, alternates: u32) -> Self {
        Self {
            alternates,
            ..Self::new(word)
        }
    }

    /// As [`Self::new`], for vectors of 256 bits.
    pub(super) fn with_wide_vectors(word: u32) -> Self {
        Self {
            wide: true,
            ..Self::new(word)
        }
    }

    pub(super) fn finish(self) -> Option<ArmSequence> {
        // On an older host, the lowerer replaces instructions. It may need a
        // general-purpose temporary that the other steps use.
        #[cfg(target_arch = "aarch64")]
        let supported =
            self.supported && rax_smir::lower::aarch64::executes_sequence_on_host(&self.sequence);
        #[cfg(not(target_arch = "aarch64"))]
        let supported = self.supported;
        supported.then_some(self.sequence)
    }

    /// The registers of the guest that the steps so far read, and those that they
    /// write, with one bit for each.
    pub(super) fn vectors(&self) -> (u32, u32) {
        let sequence = &self.sequence;
        (sequence.vector_sources, sequence.vector_destinations)
    }

    /// Let the next steps take the upper 16 bits of predicates of 32 bits.
    pub(super) fn use_upper_half(&mut self) {
        self.upper = true;
    }

    /// Bits of the instruction from `low` on.
    pub(super) fn field(&self, low: u32, bits: u32) -> u32 {
        self.word >> low & ((1 << bits) - 1)
    }

    /// The element size of most instructions.
    pub(super) fn size(&self) -> u32 {
        self.field(22, 2)
    }

    pub(super) fn zd(&self) -> u32 {
        self.field(0, 5)
    }

    pub(super) fn zn(&self) -> u32 {
        self.field(5, 5)
    }

    pub(super) fn zm(&self) -> u32 {
        self.field(16, 5)
    }

    pub(super) fn pg(&self) -> u32 {
        self.field(10, 3)
    }

    /// A vector register for other values than those of the guest.
    pub(super) fn temporary(&mut self) -> u32 {
        let used = self.used_registers();
        let register = 31 - (!used).leading_zeros();
        self.sequence.vector_temporaries |= 1 << register;
        self.released &= !(1 << register);
        register
    }

    fn used_registers(&self) -> u32 {
        self.named | self.sequence.vector_temporaries & !self.released
    }

    /// Let other values take the place of those in `temporaries`.
    pub(super) fn release(&mut self, temporaries: &[u32]) {
        for register in temporaries {
            self.released |= 1 << register;
        }
        debug_assert_eq!(self.released & !self.sequence.vector_temporaries, 0);
    }

    /// The first of `count` temporaries with consecutive numbers, as lists of
    /// registers need them.
    pub(super) fn consecutive_temporaries(&mut self, count: u32) -> Option<u32> {
        let used = self.used_registers();
        let list = (1 << count) - 1;
        let first = (0..=32 - count)
            .rev()
            .find(|first| used >> first & list == 0)?;
        self.sequence.vector_temporaries |= list << first;
        self.released &= !(list << first);
        Some(first)
    }

    /// Let the runtime execute the instruction if a bit of `mask` is set. Changes
    /// `mask` and [`G0`].
    pub(super) fn require_none(&mut self, mask: u32) {
        const UMAXP_WORDS: u32 = 0x6ea0_a400;
        self.three(UMAXP_WORDS, mask, mask, mask);
        self.vector_to_general(true, G0, mask);
        self.step(ArmStep::RequireZero { general: G0 as u8 });
    }

    /// Let the runtime execute a conversion of halves while FPCR.AHP is set, which only
    /// the instructions of the host follow. Code of x86-64 hosts is for one FPCR, so
    /// there the planner decides this.
    pub(super) fn require_ieee_halves(&mut self) {
        const MRS_FPCR: u32 = 0xd53b_4400;
        /// `AND` of W registers with the bit of AHP.
        const AND_AHP: u32 = AND_IMMEDIATE | 6 << 16;
        // The steps for the upper half follow those for the lower one.
        let is_first = !self.upper;
        if cfg!(target_arch = "aarch64") && is_first && converts_scalable_halves(self.word) {
            self.general(MRS_FPCR | G0, RD);
            self.general(AND_AHP | G0 << 5 | G0, RD | RN);
            self.step(ArmStep::RequireZero { general: G0 as u8 });
        }
    }

    /// Record that an instruction reads `register`, which its fields do not say.
    pub(super) fn reads(&mut self, register: u32) {
        if self.sequence.vector_temporaries >> register & 1 == 0 {
            self.sequence.vector_sources |= 1 << register;
        }
    }

    /// As [`Self::reads`], for a result.
    pub(super) fn writes(&mut self, register: u32) {
        if self.sequence.vector_temporaries >> register & 1 == 0 {
            self.sequence.vector_destinations |= 1 << register;
        }
    }

    pub(super) fn step(&mut self, step: ArmStep) {
        self.sequence.steps.push(step);
    }

    /// Whether FPCR has one of the `controls` FIZ, AH and NEP.
    pub(super) fn alternates(&self, controls: u32) -> bool {
        self.alternates & controls != 0
    }

    /// Emit a scalar floating-point instruction that writes `rd`. With FPCR.NEP, it
    /// keeps the elements above its result, so these are zeros before it.
    pub(super) fn scalar_result(&mut self, rd: u32, emit: impl FnOnce(&mut Self)) {
        if self.alternates(FPCR_NEP) {
            self.constant_in(rd, 0);
        }
        emit(self);
    }

    /// Emit steps that only run if element `index` is active in the predicate in
    /// [`G0`]. They compute temporaries or access memory.
    pub(super) fn if_active(&mut self, size: u32, index: u32, emit: impl FnOnce(&mut Self)) {
        const TBZ: u32 = 0x3600_0000;
        let branch = self.sequence.steps.len();
        self.general(TBZ | (index << size) << 19 | G0, RD);
        emit(self);
        let distance = (self.sequence.steps.len() - branch) as u32;
        if let ArmStep::Instruction { word, .. } = &mut self.sequence.steps[branch] {
            *word |= distance << 5;
        }
    }

    /// An instruction of the vector unit. `general` has its general-purpose
    /// register fields.
    pub(super) fn vector_word(&mut self, word: u32, general: u32) {
        // A renamed register could be 31, which has no meaning for the check. The
        // lowerer for x86-64 hosts checks the whole sequence.
        if cfg!(target_arch = "aarch64") {
            self.supported &= host_instruction(word).is_some();
        }
        self.step(ArmStep::Instruction { word, general });
    }

    /// An instruction of the vector unit as the host executes it, with [`G2`] in
    /// place of its general-purpose register.
    #[cfg(target_arch = "aarch64")]
    pub(super) fn host_instruction(&mut self, operation: ArmHostOp) {
        let raw = operation.raw;
        let general = G2 as u8;
        self.sequence.writes_flags |= operation.writes_flags();
        for shift in [0, 5, 10, 16] {
            self.reads(raw >> shift & 31);
        }
        if !operation.writes_general() {
            self.writes(raw & 31);
        }
        match (operation.general, operation.with_general(general)) {
            (Some(register), Some(word)) if operation.writes_general() => {
                self.vector_word(word, RD);
                self.step(ArmStep::Deliver { general, register });
            }
            (Some(register), Some(word)) => {
                self.step(ArmStep::Fetch { general, register });
                self.vector_word(word, RN);
            }
            _ => self.vector_word(raw, 0),
        }
    }

    /// Let later temporaries keep their values during `other`, see [`Self::append`].
    #[cfg(target_arch = "aarch64")]
    pub(super) fn reserve_temporaries(&mut self, other: &ArmSequence) {
        self.sequence.vector_temporaries |= other.vector_temporaries;
    }

    /// Continue with all steps of `other`, a sequence for the same instruction
    /// that accesses no memory.
    #[cfg(target_arch = "aarch64")]
    pub(super) fn append(&mut self, other: &ArmSequence) {
        let sequence = &mut self.sequence;
        let has_memory = other.access.is_some() || other.elements.is_some();
        self.supported &= !has_memory && other.raw == sequence.raw;
        sequence.steps.extend_from_slice(&other.steps);
        sequence.vector_sources |= other.vector_sources;
        sequence.vector_destinations |= other.vector_destinations;
        sequence.vector_temporaries |= other.vector_temporaries;
        sequence.writes_flags |= other.writes_flags;
    }

    /// Give no sequence.
    #[cfg(target_arch = "aarch64")]
    pub(super) fn reject(&mut self) {
        self.supported = false;
    }

    /// `opcode` with a result and a source.
    pub(super) fn two(&mut self, opcode: u32, rd: u32, rn: u32) {
        self.reads(rn);
        self.writes(rd);
        self.vector_word(opcode | rn << 5 | rd, 0);
    }

    /// `opcode` with a result and two sources.
    pub(super) fn three(&mut self, opcode: u32, rd: u32, rn: u32, rm: u32) {
        self.reads(rn);
        self.reads(rm);
        self.writes(rd);
        self.vector_word(opcode | rm << 16 | rn << 5 | rd, 0);
    }

    /// As [`Self::two`], in a temporary register.
    pub(super) fn unary(&mut self, opcode: u32, rn: u32) -> u32 {
        let result = self.temporary();
        self.two(opcode, result, rn);
        result
    }

    /// As [`Self::three`], in a temporary register.
    pub(super) fn binary(&mut self, opcode: u32, rn: u32, rm: u32) -> u32 {
        let result = self.temporary();
        self.three(opcode, result, rn, rm);
        result
    }

    pub(super) fn copy(&mut self, rd: u32, rn: u32) {
        self.three(ORR, rd, rn, rn);
    }

    pub(super) fn copied(&mut self, rn: u32) -> u32 {
        self.binary(ORR, rn, rn)
    }

    pub(super) fn constant_in(&mut self, rd: u32, value: u128) {
        const MOVI_ZERO: u32 = 0x6f00_e400;
        self.writes(rd);
        if value == 0 {
            self.vector_word(MOVI_ZERO | rd, 0);
        } else {
            self.step(ArmStep::Constant {
                vector: rd as u8,
                value,
            });
        }
    }

    pub(super) fn constant(&mut self, value: u128) -> u32 {
        let result = self.temporary();
        self.constant_in(result, value);
        result
    }

    /// A shift right by 1 to all bits of an element.
    pub(super) fn shift_right(&mut self, opcode: u32, size: u32, rd: u32, rn: u32, amount: u32) {
        self.two(opcode | ((16 << size) - amount) << 16, rd, rn);
    }

    /// A shift left by less than the bits of an element.
    pub(super) fn shift_left(&mut self, opcode: u32, size: u32, rd: u32, rn: u32, amount: u32) {
        self.two(opcode | ((8 << size) + amount) << 16, rd, rn);
    }

    /// `EXT`: the 16 bytes from `offset` on of `rn`, continued with `rm`.
    pub(super) fn extract(&mut self, rd: u32, rn: u32, rm: u32, offset: u32) {
        self.three(0x6e00_0000 | (offset & 15) << 11, rd, rn, rm);
    }

    /// `DUP` of an element to all elements.
    pub(super) fn duplicate(&mut self, size: u32, rn: u32, index: u32) -> u32 {
        self.unary(0x4e00_0400 | lane(size, index) << 16, rn)
    }

    /// Move one element to the lowest one of `rd` and clear the others.
    pub(super) fn element_to_scalar(&mut self, size: u32, rd: u32, rn: u32, index: u32) {
        self.two(0x5e00_0400 | lane(size, index) << 16, rd, rn);
    }

    /// Insert an element of `rn` into `rd`.
    pub(super) fn insert(&mut self, size: u32, rd: u32, to: u32, rn: u32, from: u32) {
        self.reads(rd);
        self.two(
            0x6e00_0400 | lane(size, to) << 16 | from << (11 + size),
            rd,
            rn,
        );
    }

    /// An instruction for general-purpose registers in `fields`, or one that
    /// reads or writes FPSR.
    pub(super) fn general(&mut self, word: u32, fields: u32) {
        self.step(ArmStep::Instruction {
            word,
            general: fields,
        });
    }

    /// `opcode` with three general-purpose temporaries.
    pub(super) fn general_binary(&mut self, opcode: u32, rd: u32, rn: u32, rm: u32) {
        self.general(opcode | rm << 16 | rn << 5 | rd, RD | RN | RM);
    }

    /// `UMOV` of an element.
    pub(super) fn element_to_general(&mut self, size: u32, general: u32, rn: u32, index: u32) {
        self.reads(rn);
        let full = u32::from(size == 3) << 30;
        let opcode = 0x0e00_3c00 | full | lane(size, index) << 16;
        self.vector_word(opcode | rn << 5 | general, RD);
    }

    /// `INS` of a general-purpose temporary.
    pub(super) fn general_to_element(&mut self, size: u32, rd: u32, index: u32, general: u32) {
        self.reads(rd);
        self.writes(rd);
        let opcode = 0x4e00_1c00 | lane(size, index) << 16;
        self.vector_word(opcode | general << 5 | rd, RN);
    }

    /// `FMOV` of 32 or 64 bits to a vector register, whose other bits are
    /// cleared.
    pub(super) fn general_to_vector(&mut self, wide: bool, rd: u32, general: u32) {
        self.writes(rd);
        let opcode = if wide { 0x9e67_0000 } else { 0x1e27_0000 };
        self.vector_word(opcode | general << 5 | rd, RN);
    }

    pub(super) fn vector_to_general(&mut self, wide: bool, general: u32, rn: u32) {
        self.reads(rn);
        let opcode = if wide { 0x9e66_0000 } else { 0x1e26_0000 };
        self.vector_word(opcode | rn << 5 | general, RD);
    }

    /// `DUP` of a general-purpose temporary to all elements.
    pub(super) fn duplicate_general(&mut self, size: u32, general: u32) -> u32 {
        let result = self.temporary();
        let opcode = 0x4e00_0c00 | 1 << (16 + size);
        self.vector_word(opcode | general << 5 | result, RN);
        result
    }

    /// Copy the guest register `number`, where 31 is `zero_or_sp`.
    pub(super) fn fetch(&mut self, general: u32, number: u32, zero_or_sp: VReg) {
        let register = match number {
            31 => zero_or_sp,
            number => VReg::Arch(ArchReg::Arm(ArmReg::X(number as u8))),
        };
        self.step(ArmStep::Fetch {
            general: general as u8,
            register,
        });
    }

    pub(super) fn immediate(&mut self, general: u32, value: i64) {
        self.step(ArmStep::Fetch {
            general: general as u8,
            register: VReg::Imm(value),
        });
    }

    /// Copy a temporary to the guest register `number`, unless it is `XZR`.
    pub(super) fn deliver(&mut self, general: u32, number: u32) {
        if number != 31 {
            self.step(ArmStep::Deliver {
                general: general as u8,
                register: VReg::Arch(ArchReg::Arm(ArmReg::X(number as u8))),
            });
        }
    }

    pub(super) fn load_predicate(&mut self, general: u32, number: u32) {
        let step = self.predicate_load(general, number);
        self.step(step);
        if self.upper {
            self.general(LSR_16 | general << 5 | general, RD | RN);
        }
    }

    fn predicate_load(&self, general: u32, number: u32) -> ArmStep {
        ArmStep::Load {
            general: general as u8,
            field: predicate_field(number),
        }
    }

    pub(super) fn store_predicate(&mut self, general: u32, number: u32) {
        self.step(ArmStep::Store {
            general: general as u8,
            field: predicate_field(number),
        });
    }

    /// `AND` or `EOR` of the bits of a predicate that decide about elements of
    /// `1 << size` bytes.
    fn element_bits_word(opcode: u32, size: u32, rd: u32, rn: u32) -> u32 {
        const RUNS: [u32; 4] = [0b001111, 0b111100, 0b111000, 0b110000];
        opcode | RUNS[size as usize] << 10 | rn << 5 | rd
    }

    /// Clear the bits of a predicate that do not decide about an element.
    pub(super) fn keep_element_bits(&mut self, size: u32, general: u32) {
        if size != 0 {
            let word = Self::element_bits_word(AND_IMMEDIATE, size, general, general);
            self.general(word, RD | RN);
        }
    }

    /// Set `result` to the bits of the inactive elements of `predicate`.
    pub(super) fn inactive_elements(&mut self, result: u32, predicate: u32, size: u32) {
        for step in self.inactive_elements_steps(result, predicate, size) {
            self.step(step);
        }
    }

    fn inactive_elements_steps(&self, result: u32, predicate: u32, size: u32) -> Vec<ArmStep> {
        const BYTES: u32 = 0;
        const MVN: u32 = 0x2a20_03e0;
        let step = |word: u32, general: u32| ArmStep::Instruction { word, general };
        if self.wide && size == BYTES {
            // Every bit of the predicate decides about a byte.
            return vec![step(MVN | predicate << 16 | result, RD | RM)];
        }
        let select = |opcode: u32, size: u32, source: u32| {
            step(
                Self::element_bits_word(opcode, size, result, source),
                RD | RN,
            )
        };
        let mut steps = vec![
            select(EOR_IMMEDIATE, size, predicate),
            select(AND_IMMEDIATE, size, result),
        ];
        if !self.wide && size != BYTES {
            // The patterns for larger elements repeat in all 32 bits. The one for
            // bytes only has the 16 bits of a predicate.
            steps.push(select(AND_IMMEDIATE, BYTES, result));
        }
        steps
    }

    /// Interpret the instruction unless all elements of P`number` are active.
    pub(super) fn require_all_active(&mut self, number: u32, size: u32) {
        let load = self.predicate_load(G0, number);
        self.sequence.checks.push(load);
        let inactive = self.inactive_elements_steps(G0, G0, size);
        self.sequence.checks.extend(inactive);
        self.sequence.requires_zero = Some(G0 as u8);
    }

    pub(super) fn set_access(&mut self, access: ArmSequenceAccess) {
        self.sequence.access = Some(access);
    }

    pub(super) fn set_elements(&mut self, elements: ArmElementAccess) {
        self.sequence.elements = Some(elements);
    }

    /// All ones in the active elements of P`number`, and zeros elsewhere. Uses
    /// [`G0`].
    pub(super) fn mask_of(&mut self, number: u32, size: u32) -> u32 {
        self.load_predicate(G0, number);
        let bits = self.spread_predicate(size);
        let selector = self.predicate_selector(size);
        self.three(CMTST | size << 22, bits, bits, selector);
        bits
    }

    /// A register with [`Self::predicate_bits`], which nothing else writes.
    fn predicate_selector(&mut self, size: u32) -> u32 {
        if let Some((known, register)) = self.selector
            && known == size
        {
            return register;
        }
        let register = self.constant(Self::predicate_bits(size));
        self.selector = Some((size, register));
        register
    }

    /// The masks of the governing predicate for both halves of a vector of 256
    /// bits. Uses [`G0`].
    pub(super) fn wide_masks(&mut self, size: u32) -> [u32; 2] {
        self.load_predicate(G0, self.pg());
        let lower = self.spread_predicate(size);
        self.general(LSR_16 | G0 << 5 | G0, RD | RN);
        let upper = self.spread_predicate(size);
        let selector = self.predicate_selector(size);
        for bits in [lower, upper] {
            self.three(CMTST | size << 22, bits, bits, selector);
        }
        [lower, upper]
    }

    /// The predicate in [`G0`] in every element of `1 << size` bytes. A byte gets
    /// the half that has its bit.
    fn spread_predicate(&mut self, size: u32) -> u32 {
        if size == 0 {
            // Eight copies of each of the two bytes.
            let bits = self.temporary();
            self.general_to_vector(false, bits, G0);
            for _ in 0..3 {
                self.three(ZIP1, bits, bits, bits);
            }
            bits
        } else {
            self.duplicate_general(size, G0)
        }
    }

    /// The bit of a predicate that decides about each element. That of a byte is
    /// in the byte of the predicate for its half of the vector.
    fn predicate_bits(size: u32) -> u128 {
        elements(size, |index| match size {
            0 => 1 << (index % 8),
            _ => 1 << (index << size),
        })
    }

    /// [`Self::mask_of`] the governing predicate in bits [12:10].
    pub(super) fn mask(&mut self, size: u32) -> u32 {
        self.mask_of(self.pg(), size)
    }

    /// Insert the active elements of `result` into Zd.
    pub(super) fn merge(&mut self, size: u32, result: u32) {
        let mask = self.mask(size);
        self.merge_with(result, mask);
    }

    pub(super) fn merge_with(&mut self, result: u32, mask: u32) {
        let zd = self.zd();
        self.reads(zd);
        self.three(BIT, zd, result, mask);
    }

    /// Store one bit for every element of `results`, all ones or zeros, that is
    /// active, or for every other active one if `inverted`. The predicate is in
    /// the lowest four bits of the instruction, the governing one is P`number`.
    /// Uses `results` and all general-purpose temporaries.
    pub(super) fn set_predicate(&mut self, size: u32, results: u32, number: u32, inverted: bool) {
        const ADDP_BYTES: u32 = 0x4e20_bc00;
        const ADDP_SCALAR: u32 = 0x5ef1_b800;
        const ADDV: u32 = 0x4e31_b800;
        const AND_GENERAL: u32 = 0x0a00_0000;
        const BIC_GENERAL: u32 = 0x0a20_0000;
        let selector = self.predicate_selector(size);
        self.three(AND, results, results, selector);
        match size {
            0 => {
                for _ in 0..3 {
                    self.three(ADDP_BYTES, results, results, results);
                }
                self.element_to_general(1, G1, results, 0);
            }
            3 => {
                self.two(ADDP_SCALAR, results, results);
                self.vector_to_general(false, G1, results);
            }
            size => {
                self.two(ADDV | size << 22, results, results);
                self.vector_to_general(false, G1, results);
            }
        }
        self.load_predicate(G0, number);
        if inverted {
            self.keep_element_bits(size, G0);
            self.general_binary(BIC_GENERAL, G1, G0, G1);
        } else {
            self.general_binary(AND_GENERAL, G1, G1, G0);
        }
        self.store_predicate(G1, self.word & 15);
    }

    /// Set NZCV as `PTEST` does, after [`Self::set_predicate`]: N if the first
    /// active element is set, Z if none is, and C unless the last one is.
    pub(super) fn set_flags(&mut self, size: u32) {
        const EOR_GENERAL: u32 = 0x4a00_0000;
        const ORR_GENERAL: u32 = 0x2a00_0000;
        const RBIT: u32 = 0x5ac0_0000;
        const CMP: u32 = 0x6b00_001f;
        const CMP_ZERO: u32 = 0x7100_001f;
        // CSET is CSINC of WZR with the opposite condition.
        const CSET: u32 = 0x1a9f_07e0;
        const LOWER: u32 = 3 << 12;
        const LOWER_OR_SAME: u32 = 9 << 12;
        const NOT_EQUAL: u32 = 1 << 12;
        const LSL_29: u32 = 0x5303_0800;
        const MSR_NZCV: u32 = 0xd51b_4200;
        let compare = |builder: &mut Self, first: u32, second: u32| {
            builder.general(CMP | second << 16 | first << 5, RN | RM);
        };
        self.sequence.writes_flags = true;

        // The active elements are either set or clear, so the higher one of two
        // numbers has the last active element. Reversed, it has the first one.
        let (clear, set) = (G0, G1);
        self.keep_element_bits(size, clear);
        self.general_binary(EOR_GENERAL, clear, clear, set);
        self.general(RBIT | clear << 5 | G2, RD | RN);
        compare(self, clear, set);
        self.general(CSET | LOWER | G0, RD); // C: clear >= set
        self.general(RBIT | set << 5 | set, RD | RN);
        compare(self, set, G2);
        self.general(CSET | LOWER_OR_SAME | G2, RD); // N: set > clear
        self.general(CMP_ZERO | set << 5, RN);
        self.general(CSET | NOT_EQUAL | G1, RD); // Z: set == 0
        self.general(
            ORR_GENERAL | G1 << 16 | 1 << 10 | G0 << 5 | G0,
            RD | RN | RM,
        );
        self.general(
            ORR_GENERAL | G2 << 16 | 2 << 10 | G0 << 5 | G0,
            RD | RN | RM,
        );
        self.general(LSL_29 | G0 << 5 | G0, RD | RN);
        self.general(MSR_NZCV | G0, RD);
    }

    /// Emit integer instructions that can saturate. Those of SVE do not set
    /// FPSR.QC. Uses [`G1`].
    pub(super) fn keeping_status(&mut self, emit: impl FnOnce(&mut Self)) {
        const MRS_FPSR: u32 = 0xd53b_4420;
        const MSR_FPSR: u32 = 0xd51b_4420;
        self.general(MRS_FPSR | G1, RD);
        emit(self);
        self.general(MSR_FPSR | G1, RD);
    }

    /// Whether the elements of `1 << size` bytes in `rn` and `rm` fulfill the
    /// larger or smaller comparison, and the larger or smaller ones.
    pub(super) fn extremum(
        &mut self,
        size: u32,
        unsigned: bool,
        larger: bool,
        rn: u32,
        rm: u32,
    ) -> u32 {
        let u = u32::from(unsigned) << 29;
        if size < 3 {
            let opcode = if larger { 0x4e20_6400 } else { 0x4e20_6c00 };
            return self.binary(opcode | u | size << 22, rn, rm);
        }
        let result = self.binary(CMGT | u | size << 22, rn, rm);
        let (chosen, other) = if larger { (rn, rm) } else { (rm, rn) };
        self.three(BSL, result, chosen, other);
        result
    }

    /// Apply an instruction for two general-purpose registers to the elements of
    /// `rn` and `rm`, which are words or doublewords.
    pub(super) fn general_elements(&mut self, size: u32, opcode: u32, rn: u32, rm: u32) -> u32 {
        let result = self.temporary();
        for index in 0..16 >> size {
            self.element_to_general(size, G0, rn, index);
            self.element_to_general(size, G1, rm, index);
            self.general_binary(opcode, G0, G0, G1);
            if index == 0 {
                self.general_to_vector(size == 3, result, G0);
            } else {
                self.general_to_element(size, result, index, G0);
            }
        }
        result
    }

    /// The low halves of the products.
    pub(super) fn multiply(&mut self, size: u32, rn: u32, rm: u32) -> u32 {
        const MUL: u32 = 0x4e20_9c00;
        const MUL_GENERAL: u32 = 0x9b00_7c00;
        if size == 3 {
            self.general_elements(3, MUL_GENERAL, rn, rm)
        } else {
            self.binary(MUL | size << 22, rn, rm)
        }
    }

    /// Exchange the elements of each pair.
    pub(super) fn swap_pairs(&mut self, size: u32, rn: u32) -> u32 {
        match size {
            0 => self.unary(0x4e20_1800, rn), // REV16
            1 => self.unary(0x6e60_0800, rn), // REV32
            2 => self.unary(0x4ea0_0800, rn), // REV64
            _ => {
                let result = self.temporary();
                self.extract(result, rn, rn, 8);
                result
            }
        }
    }
}
