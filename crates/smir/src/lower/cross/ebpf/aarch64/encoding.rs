//! AArch64 instruction encoding for the eBPF lowerer.

use rax_core::extensions::aarch64::WordCheck;

use super::super::label::Label;
use super::super::plan::Width;
use crate::lower::LowerError;

/// Register 31 as the zero register.
pub(super) const ZERO: u8 = 31;
/// Register 31 as the stack pointer.
pub(super) const STACK: u8 = 31;

/// Condition codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum Condition {
    Equal = 0,
    NotEqual = 1,
    HigherOrSame = 2,
    Lower = 3,
    Higher = 8,
    LowerOrSame = 9,
    GreaterOrEqual = 10,
    Less = 11,
    Greater = 12,
    LessOrEqual = 13,
}

impl Condition {
    /// The opposite condition: the encodings differ in the lowest bit.
    pub const fn negate(self) -> Self {
        match self {
            Self::Equal => Self::NotEqual,
            Self::NotEqual => Self::Equal,
            Self::HigherOrSame => Self::Lower,
            Self::Lower => Self::HigherOrSame,
            Self::Higher => Self::LowerOrSame,
            Self::LowerOrSame => Self::Higher,
            Self::GreaterOrEqual => Self::Less,
            Self::Less => Self::GreaterOrEqual,
            Self::Greater => Self::LessOrEqual,
            Self::LessOrEqual => Self::Greater,
        }
    }
}

/// Logical operations in the `opc` encoding of the register and immediate
/// forms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum Logic {
    And = 0,
    Or = 1,
    Xor = 2,
    /// AND that sets the flags.
    Test = 3,
}

/// Two-source data processing in its `opcode` encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum TwoSource {
    UnsignedDivide = 0b000010,
    SignedDivide = 0b000011,
    ShiftLeft = 0b001000,
    ShiftRight = 0b001001,
    ShiftRightArithmetic = 0b001010,
}

/// Large System Extensions read-modify-write in the `o3:opc` encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum AtomicMemory {
    Add = 0b0000,
    Clear = 0b0001,
    Xor = 0b0010,
    Set = 0b0011,
    Swap = 0b1000,
}

/// Branch offset field to complete once the label is bound.
#[derive(Clone, Copy, Debug)]
enum Field {
    /// 26-bit word offset at bit 0.
    Imm26,
    /// 19-bit word offset at bit 5.
    Imm19,
    /// 14-bit word offset at bit 5.
    Imm14,
}

/// Emits instructions and resolves branches to labels.
#[derive(Default)]
pub(super) struct Assembler {
    words: Vec<u32>,
    labels: Vec<Option<u32>>,
    fixups: Vec<(u32, Label, Field)>,
    check: WordCheck,
}

fn sf(width: Width) -> u32 {
    match width {
        Width::W32 => 0,
        Width::W64 => 1 << 31,
    }
}

fn size_field(bytes: u32) -> u32 {
    bytes.trailing_zeros() << 30
}

impl Assembler {
    #[track_caller]
    pub fn emit(&mut self, word: u32) {
        self.check.check(word);
        self.words.push(word);
    }

    /// Byte offset of the next instruction.
    pub fn offset(&self) -> u32 {
        self.words.len() as u32 * 4
    }

    pub fn new_label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() as u32 - 1)
    }

    pub fn bind(&mut self, label: Label) {
        self.labels[label.0 as usize] = Some(self.words.len() as u32);
    }

    /// Byte offset of a bound label.
    pub fn label_offset(&self, label: Label) -> Option<u32> {
        self.labels[label.0 as usize].map(|word| word * 4)
    }

    /// Resolve all branches and return the code.
    pub fn finish(mut self) -> Result<(Vec<u8>, Vec<Option<u32>>), LowerError> {
        for (at, label, field) in std::mem::take(&mut self.fixups) {
            let target =
                self.labels[label.0 as usize].ok_or_else(|| LowerError::UndefinedLabel {
                    label: format!("eBPF label {}", label.0),
                })?;
            let distance = i64::from(target) - i64::from(at);
            let (bits, shift) = match field {
                Field::Imm26 => (26, 0),
                Field::Imm19 => (19, 5),
                Field::Imm14 => (14, 5),
            };
            let limit = 1i64 << (bits - 1);
            if !(-limit..limit).contains(&distance) {
                return Err(LowerError::RelocationOutOfRange {
                    offset: at as usize * 4,
                    target: target as usize * 4,
                });
            }
            let mask = (1u32 << bits) - 1;
            self.words[at as usize] |= (distance as u32 & mask) << shift;
        }
        let bytes = self
            .words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        let offsets = self
            .labels
            .iter()
            .map(|label| label.map(|word| word * 4))
            .collect();
        Ok((bytes, offsets))
    }

    fn branch_word(&mut self, word: u32, label: Label, field: Field) {
        self.fixups.push((self.words.len() as u32, label, field));
        self.emit(word);
    }

    // ------------------------------------------------------------------
    // Branches
    // ------------------------------------------------------------------

    pub fn b(&mut self, label: Label) {
        self.branch_word(0x1400_0000, label, Field::Imm26);
    }

    pub fn bl(&mut self, label: Label) {
        self.branch_word(0x9400_0000, label, Field::Imm26);
    }

    pub fn b_cond(&mut self, condition: Condition, label: Label) {
        self.branch_word(0x5400_0000 | condition as u32, label, Field::Imm19);
    }

    pub fn cbz(&mut self, reg: u8, label: Label, width: Width) {
        let word = sf(width) | 0x3400_0000 | u32::from(reg);
        self.branch_word(word, label, Field::Imm19);
    }

    pub fn cbnz(&mut self, reg: u8, label: Label, width: Width) {
        let word = sf(width) | 0x3500_0000 | u32::from(reg);
        self.branch_word(word, label, Field::Imm19);
    }

    pub fn tbz(&mut self, reg: u8, bit: u32, label: Label) {
        self.test_bit(0x3600_0000, reg, bit, label);
    }

    pub fn tbnz(&mut self, reg: u8, bit: u32, label: Label) {
        self.test_bit(0x3700_0000, reg, bit, label);
    }

    fn test_bit(&mut self, opcode: u32, reg: u8, bit: u32, label: Label) {
        let word = opcode | ((bit >> 5) << 31) | ((bit & 31) << 19) | u32::from(reg);
        self.branch_word(word, label, Field::Imm14);
    }

    pub fn br(&mut self, reg: u8) {
        self.emit(0xd61f_0000 | (u32::from(reg) << 5));
    }

    pub fn blr(&mut self, reg: u8) {
        self.emit(0xd63f_0000 | (u32::from(reg) << 5));
    }

    pub fn ret(&mut self) {
        self.emit(0xd65f_03c0);
    }

    // ------------------------------------------------------------------
    // Moves and arithmetic
    // ------------------------------------------------------------------

    pub fn mov(&mut self, dst: u8, src: u8, width: Width) {
        self.logic(Logic::Or, dst, ZERO, src, width);
    }

    pub fn mov_from_stack(&mut self, dst: u8) {
        self.add_immediate(dst, STACK, 0, Width::W64);
    }

    pub fn mov_to_stack(&mut self, src: u8) {
        self.add_immediate(STACK, src, 0, Width::W64);
    }

    /// Load a constant with the fewest MOVZ, MOVN and MOVK instructions, or
    /// with ORR when the value is a logical immediate, but for one halfword
    /// that MOVK replaces. Reciprocals of small numbers are such values.
    pub fn mov_constant(&mut self, dst: u8, value: u64) {
        let halves = |value: u64| (0..4).map(move |index| (value >> (16 * index)) as u16);
        let nonzero = halves(value).filter(|&half| half != 0).count();
        let nonones = halves(value).filter(|&half| half != 0xffff).count();
        if nonzero > 1
            && nonones > 1
            && let Some(fields) = logical_immediate(value, Width::W64)
        {
            self.logic_fields(Logic::Or, dst, ZERO, fields, Width::W64);
            return;
        }
        if nonzero > 2 && nonones > 2 {
            for (index, half) in halves(value).enumerate() {
                let shift = 16 * index;
                let rest = value & !(0xffff << shift);
                // The pattern repeats, so another halfword continues it.
                let pattern = rest | ((value.rotate_right(32) >> shift) & 0xffff) << shift;
                if let Some(fields) = logical_immediate(pattern, Width::W64) {
                    self.logic_fields(Logic::Or, dst, ZERO, fields, Width::W64);
                    self.move_halfword(0xf280_0000, dst, index, half);
                    return;
                }
            }
        }
        let inverted = nonones < nonzero;
        let skipped = if inverted { 0xffff } else { 0 };
        let mut started = false;
        for (index, half) in halves(value).enumerate() {
            if half == skipped {
                continue;
            }
            let (opcode, field) = match (started, inverted) {
                (true, _) => (0xf280_0000, half),
                (false, true) => (0x9280_0000, !half),
                (false, false) => (0xd280_0000, half),
            };
            self.move_halfword(opcode, dst, index, field);
            started = true;
        }
        if !started {
            let opcode = if inverted { 0x9280_0000 } else { 0xd280_0000 };
            self.emit(opcode | u32::from(dst));
        }
    }

    /// MOVZ, MOVN or MOVK for the halfword `index` of `dst`.
    fn move_halfword(&mut self, opcode: u32, dst: u8, index: usize, half: u16) {
        self.emit(opcode | ((index as u32) << 21) | (u32::from(half) << 5) | u32::from(dst));
    }

    fn add_sub(&mut self, opcode: u32, dst: u8, left: u8, right: u8, width: Width) {
        self.emit(
            sf(width) | opcode | (u32::from(right) << 16) | (u32::from(left) << 5) | u32::from(dst),
        );
    }

    pub fn add(&mut self, dst: u8, left: u8, right: u8, width: Width) {
        self.add_sub(0x0b00_0000, dst, left, right, width);
    }

    pub fn sub(&mut self, dst: u8, left: u8, right: u8, width: Width) {
        self.add_sub(0x4b00_0000, dst, left, right, width);
    }

    /// Subtraction that sets the flags.
    pub fn subs(&mut self, dst: u8, left: u8, right: u8, width: Width) {
        self.add_sub(0x6b00_0000, dst, left, right, width);
    }

    pub fn cmp(&mut self, left: u8, right: u8, width: Width) {
        self.subs(ZERO, left, right, width);
    }

    /// `dst = left + (right << shift)` in 64 bits.
    pub fn add_shifted(&mut self, dst: u8, left: u8, right: u8, shift: u32) {
        self.add_sub(0x0b00_0000 | (shift << 10), dst, left, right, Width::W64);
    }

    fn add_sub_immediate(&mut self, opcode: u32, dst: u8, src: u8, value: u32, width: Width) {
        let (field, shifted) = if value < 4096 {
            (value, 0)
        } else {
            (value >> 12, 1 << 22)
        };
        debug_assert!(is_add_immediate(u64::from(value)));
        self.emit(
            sf(width) | opcode | shifted | (field << 10) | (u32::from(src) << 5) | u32::from(dst),
        );
    }

    /// `dst = src + value`; `value` satisfies [`is_add_immediate`].
    pub fn add_immediate(&mut self, dst: u8, src: u8, value: u32, width: Width) {
        self.add_sub_immediate(0x1100_0000, dst, src, value, width);
    }

    /// `dst = src - value`; `value` satisfies [`is_add_immediate`].
    pub fn sub_immediate(&mut self, dst: u8, src: u8, value: u32, width: Width) {
        self.add_sub_immediate(0x5100_0000, dst, src, value, width);
    }

    /// Subtraction that sets the flags.
    pub fn subs_immediate(&mut self, dst: u8, src: u8, value: u32, width: Width) {
        self.add_sub_immediate(0x7100_0000, dst, src, value, width);
    }

    /// Compare `src` with `-value`.
    pub fn cmn_immediate(&mut self, src: u8, value: u32, width: Width) {
        self.add_sub_immediate(0x3100_0000, ZERO, src, value, width);
    }

    pub fn logic(&mut self, op: Logic, dst: u8, left: u8, right: u8, width: Width) {
        self.emit(
            sf(width)
                | ((op as u32) << 29)
                | 0x0a00_0000
                | (u32::from(right) << 16)
                | (u32::from(left) << 5)
                | u32::from(dst),
        );
    }

    /// `dst = !src`.
    pub fn not(&mut self, dst: u8, src: u8) {
        self.emit(0xaa20_03e0 | (u32::from(src) << 16) | u32::from(dst));
    }

    /// Set the flags for `src & bits`, where `bits` is a logical immediate.
    pub fn test_bits(&mut self, src: u8, bits: u64) {
        let fields = logical_immediate(bits, Width::W64);
        debug_assert!(fields.is_some());
        self.logic_fields(Logic::Test, ZERO, src, fields.unwrap_or(0), Width::W64);
    }

    /// Logical operation with the `N:immr:imms` fields of an immediate.
    pub fn logic_fields(&mut self, op: Logic, dst: u8, src: u8, fields: u32, width: Width) {
        self.emit(
            sf(width)
                | ((op as u32) << 29)
                | 0x1200_0000
                | (fields << 10)
                | (u32::from(src) << 5)
                | u32::from(dst),
        );
    }

    fn bitfield(&mut self, opcode: u32, dst: u8, src: u8, rotate: u32, last: u32, width: Width) {
        let n = match width {
            Width::W32 => 0,
            Width::W64 => 1 << 22,
        };
        self.emit(
            sf(width)
                | opcode
                | n
                | (rotate << 16)
                | (last << 10)
                | (u32::from(src) << 5)
                | u32::from(dst),
        );
    }

    pub fn shift_left(&mut self, dst: u8, src: u8, amount: u32, width: Width) {
        let bits = width.bits();
        self.bitfield(
            0x5300_0000,
            dst,
            src,
            (bits - amount) % bits,
            bits - 1 - amount,
            width,
        );
    }

    pub fn shift_right(&mut self, dst: u8, src: u8, amount: u32, width: Width) {
        self.bitfield(0x5300_0000, dst, src, amount, width.bits() - 1, width);
    }

    pub fn shift_right_arithmetic(&mut self, dst: u8, src: u8, amount: u32, width: Width) {
        self.bitfield(0x1300_0000, dst, src, amount, width.bits() - 1, width);
    }

    /// `dst` = bits `[low, low + count)` of `src`, zero-extended.
    pub fn extract(&mut self, dst: u8, src: u8, low: u32, count: u32, width: Width) {
        self.bitfield(0x5300_0000, dst, src, low, low + count - 1, width);
    }

    /// `dst` = the low `bits` bits of `src`, sign-extended to `width`.
    pub fn sign_extend(&mut self, dst: u8, src: u8, bits: u32, width: Width) {
        self.bitfield(0x1300_0000, dst, src, 0, bits - 1, width);
    }

    /// Insert the low `count` bits of `src` at bit `low` of `dst`.
    pub fn insert(&mut self, dst: u8, src: u8, low: u32, count: u32, width: Width) {
        let bits = width.bits();
        self.bitfield(0x3300_0000, dst, src, (bits - low) % bits, count - 1, width);
    }

    pub fn two_source(&mut self, op: TwoSource, dst: u8, left: u8, right: u8, width: Width) {
        self.emit(
            sf(width)
                | 0x1ac0_0000
                | (u32::from(right) << 16)
                | ((op as u32) << 10)
                | (u32::from(left) << 5)
                | u32::from(dst),
        );
    }

    pub fn multiply(&mut self, dst: u8, left: u8, right: u8, width: Width) {
        self.emit(
            sf(width)
                | 0x1b00_0000
                | (u32::from(right) << 16)
                | (u32::from(ZERO) << 10)
                | (u32::from(left) << 5)
                | u32::from(dst),
        );
    }

    /// `dst = minuend - left * right`.
    pub fn multiply_subtract(&mut self, dst: u8, left: u8, right: u8, minuend: u8, width: Width) {
        self.emit(
            sf(width)
                | 0x1b00_8000
                | (u32::from(right) << 16)
                | (u32::from(minuend) << 10)
                | (u32::from(left) << 5)
                | u32::from(dst),
        );
    }

    /// The 64-bit product of the low halves, without a sign.
    pub fn multiply_long(&mut self, dst: u8, left: u8, right: u8) {
        self.emit(0x9ba0_7c00 | (u32::from(right) << 16) | (u32::from(left) << 5) | u32::from(dst));
    }

    /// `dst = left + (right >> amount)`.
    pub fn add_shifted_right(&mut self, dst: u8, left: u8, right: u8, amount: u32, width: Width) {
        self.add_sub(0x0b40_0000 | (amount << 10), dst, left, right, width);
    }

    pub fn multiply_high(&mut self, signed: bool, dst: u8, left: u8, right: u8) {
        let opcode = if signed { 0x9b40_7c00 } else { 0x9bc0_7c00 };
        self.emit(opcode | (u32::from(right) << 16) | (u32::from(left) << 5) | u32::from(dst));
    }

    /// Reverse the bytes of each halfword of a 32-bit value.
    pub fn reverse_halfwords(&mut self, dst: u8, src: u8) {
        self.emit(0x5ac0_0400 | (u32::from(src) << 5) | u32::from(dst));
    }

    /// Reverse all bytes of the value.
    pub fn reverse(&mut self, dst: u8, src: u8, width: Width) {
        let opcode = match width {
            Width::W32 => 0x5ac0_0800,
            Width::W64 => 0xdac0_0c00,
        };
        self.emit(opcode | (u32::from(src) << 5) | u32::from(dst));
    }

    pub fn select(
        &mut self,
        dst: u8,
        if_true: u8,
        if_false: u8,
        condition: Condition,
        width: Width,
    ) {
        self.emit(
            sf(width)
                | 0x1a80_0000
                | (u32::from(if_false) << 16)
                | ((condition as u32) << 12)
                | (u32::from(if_true) << 5)
                | u32::from(dst),
        );
    }

    /// `dst = condition as u64`.
    pub fn set_if(&mut self, dst: u8, condition: Condition) {
        // CSINC dst, wzr, wzr, !condition
        self.emit(0x1a9f_07e0 | ((condition.negate() as u32) << 12) | u32::from(dst));
    }

    /// Conditional compare: compare the registers when `condition` holds,
    /// otherwise set the flags to `nzcv`.
    pub fn compare_if(
        &mut self,
        left: u8,
        right: u8,
        nzcv: u32,
        condition: Condition,
        width: Width,
    ) {
        self.emit(
            sf(width)
                | 0x7a40_0000
                | (u32::from(right) << 16)
                | ((condition as u32) << 12)
                | (u32::from(left) << 5)
                | nzcv,
        );
    }

    // ------------------------------------------------------------------
    // Memory
    // ------------------------------------------------------------------

    /// 64-bit load from `[base, #offset]`; `offset` is a multiple of 8.
    pub fn load_field(&mut self, dst: u8, base: u8, offset: i32) {
        self.scaled(0x3940_0000, dst, base, offset as u32, 8);
    }

    /// 64-bit store to `[base, #offset]`; `offset` is a multiple of 8.
    pub fn store_field(&mut self, src: u8, base: u8, offset: i32) {
        self.scaled(0x3900_0000, src, base, offset as u32, 8);
    }

    fn scaled(&mut self, opcode: u32, reg: u8, base: u8, offset: u32, bytes: u32) {
        debug_assert!(offset % bytes == 0 && offset / bytes < 4096);
        self.emit(
            size_field(bytes)
                | opcode
                | ((offset / bytes) << 10)
                | (u32::from(base) << 5)
                | u32::from(reg),
        );
    }

    /// Store register pair at `[base, #offset]`.
    pub fn store_pair(&mut self, first: u8, second: u8, base: u8, offset: i32) {
        self.pair(0xa900_0000, first, second, base, offset);
    }

    /// Load register pair from `[base, #offset]`.
    pub fn load_pair(&mut self, first: u8, second: u8, base: u8, offset: i32) {
        self.pair(0xa940_0000, first, second, base, offset);
    }

    /// Store register pair at `[base], #offset`.
    pub fn store_pair_post(&mut self, first: u8, second: u8, base: u8, offset: i32) {
        self.pair(0xa880_0000, first, second, base, offset);
    }

    /// Store register pair at `[base, #offset]!`.
    pub fn store_pair_pre(&mut self, first: u8, second: u8, base: u8, offset: i32) {
        self.pair(0xa980_0000, first, second, base, offset);
    }

    /// Load register pair from `[base, #offset]!`.
    pub fn load_pair_pre(&mut self, first: u8, second: u8, base: u8, offset: i32) {
        self.pair(0xa9c0_0000, first, second, base, offset);
    }

    /// Load register pair from `[base], #offset`.
    pub fn load_pair_post(&mut self, first: u8, second: u8, base: u8, offset: i32) {
        self.pair(0xa8c0_0000, first, second, base, offset);
    }

    fn pair(&mut self, opcode: u32, first: u8, second: u8, base: u8, offset: i32) {
        debug_assert!(offset % 8 == 0 && (-512..512).contains(&offset));
        self.emit(
            opcode
                | (((offset / 8) as u32 & 0x7f) << 15)
                | (u32::from(second) << 10)
                | (u32::from(base) << 5)
                | u32::from(first),
        );
    }

    /// `opc` of a load by extension; the sign-extending forms write 64 bits.
    fn load_opcode(signed: bool, bytes: u32) -> u32 {
        if signed && bytes < 8 {
            0x0080_0000
        } else {
            0x0040_0000
        }
    }

    /// Load `bytes` bytes from `[base, #offset]`, which satisfies
    /// [`is_direct_offset`].
    pub fn load(&mut self, dst: u8, base: u8, offset: i32, bytes: u32, signed: bool) {
        self.direct(Self::load_opcode(signed, bytes), dst, base, offset, bytes);
    }

    /// Store `bytes` bytes at `[base, #offset]`, which satisfies
    /// [`is_direct_offset`].
    pub fn store(&mut self, src: u8, base: u8, offset: i32, bytes: u32) {
        self.direct(0, src, base, offset, bytes);
    }

    fn direct(&mut self, opcode: u32, reg: u8, base: u8, offset: i32, bytes: u32) {
        let registers = (u32::from(base) << 5) | u32::from(reg);
        if offset >= 0 && offset as u32 % bytes == 0 && offset as u32 / bytes < 4096 {
            let field = (offset as u32 / bytes) << 10;
            self.emit(size_field(bytes) | 0x3900_0000 | opcode | field | registers);
        } else {
            debug_assert!((-256..256).contains(&offset));
            let field = (offset as u32 & 0x1ff) << 12;
            self.emit(size_field(bytes) | 0x3800_0000 | opcode | field | registers);
        }
    }

    /// Load `bytes` bytes from `[base, index]`.
    pub fn load_indexed(&mut self, dst: u8, base: u8, index: u8, bytes: u32, signed: bool) {
        self.indexed(Self::load_opcode(signed, bytes), dst, base, index, bytes);
    }

    /// Store `bytes` bytes at `[base, index]`.
    pub fn store_indexed(&mut self, src: u8, base: u8, index: u8, bytes: u32) {
        self.indexed(0, src, base, index, bytes);
    }

    fn indexed(&mut self, opcode: u32, reg: u8, base: u8, index: u8, bytes: u32) {
        self.emit(
            size_field(bytes)
                | 0x3820_6800
                | opcode
                | (u32::from(index) << 16)
                | (u32::from(base) << 5)
                | u32::from(reg),
        );
    }

    // ------------------------------------------------------------------
    // Atomics
    // ------------------------------------------------------------------

    /// Load-acquire exclusive of 4 or 8 bytes.
    pub fn load_exclusive(&mut self, dst: u8, base: u8, bytes: u32) {
        self.emit(size_field(bytes) | 0x085f_fc00 | (u32::from(base) << 5) | u32::from(dst));
    }

    /// Store-release exclusive; `status` becomes zero on success.
    pub fn store_exclusive(&mut self, status: u8, src: u8, base: u8, bytes: u32) {
        self.emit(
            size_field(bytes)
                | 0x0800_fc00
                | (u32::from(status) << 16)
                | (u32::from(base) << 5)
                | u32::from(src),
        );
    }

    /// `DMB ISH`. A loop of exclusive accesses needs it to order a later load after
    /// its store, as the LSE instructions do.
    pub fn full_barrier(&mut self) {
        self.emit(0xd503_3bbf);
    }

    /// Sequentially consistent LSE read-modify-write; `dst` receives the
    /// previous value.
    pub fn atomic(&mut self, op: AtomicMemory, src: u8, dst: u8, base: u8, bytes: u32) {
        self.emit(
            size_field(bytes)
                | 0x38e0_0000
                | (u32::from(src) << 16)
                | ((op as u32) << 12)
                | (u32::from(base) << 5)
                | u32::from(dst),
        );
    }

    /// Sequentially consistent LSE compare-and-swap; `expected` receives the
    /// previous value.
    pub fn compare_and_swap(&mut self, expected: u8, new: u8, base: u8, bytes: u32) {
        self.emit(
            size_field(bytes)
                | 0x08e0_fc00
                | (u32::from(expected) << 16)
                | (u32::from(base) << 5)
                | u32::from(new),
        );
    }
}

/// Whether ADD and SUB encode `value`: 12 bits, optionally shifted by 12.
pub(super) const fn is_add_immediate(value: u64) -> bool {
    value < 4096 || (value & 0xfff == 0 && value < 4096 << 12)
}

/// Whether [`Assembler::load`] encodes `offset` for an access of `bytes`.
pub(super) const fn is_direct_offset(offset: i32, bytes: u32) -> bool {
    let scaled = offset >= 0 && offset as u32 % bytes == 0 && (offset as u32 / bytes) < 4096;
    let unscaled = offset >= -256 && offset < 256;
    scaled || unscaled
}

/// `N:immr:imms` of a logical immediate, or `None` when `value` is not a
/// repeated rotated run of ones.
pub(super) fn logical_immediate(value: u64, width: Width) -> Option<u32> {
    let value = match width {
        Width::W32 => {
            let low = value & 0xffff_ffff;
            low | (low << 32)
        }
        Width::W64 => value,
    };
    if value == 0 || value == u64::MAX {
        return None;
    }
    // The element is the shortest period of the pattern.
    let mut element = 64;
    while element > 2 {
        let half = element / 2;
        let mask = (1u64 << half) - 1;
        if value & mask != (value >> half) & mask {
            break;
        }
        element = half;
    }
    let mask = if element == 64 {
        u64::MAX
    } else {
        (1 << element) - 1
    };
    let pattern = value & mask;
    let ones = pattern.count_ones();
    // Rotate right until the run of ones ends at bit zero.
    let rotate_right = |value: u64, by: u32| {
        if by == 0 {
            value
        } else {
            ((value >> by) | (value << (element - by))) & mask
        }
    };
    let trailing_run = if pattern & 1 == 0 {
        pattern.trailing_zeros()
    } else {
        // A run that wraps around starts above the highest zero.
        (64 - (!pattern & mask).leading_zeros()) % element
    };
    let run = (1u64 << ones) - 1;
    if rotate_right(pattern, trailing_run) != run {
        return None;
    }
    let immr = (element - trailing_run) % element;
    let imms = ((!0u32 << (element.trailing_zeros() + 1)) & 0x3f) | (ones - 1);
    let n = u32::from(element == 64);
    Some((n << 12) | (immr << 6) | imms)
}

#[cfg(test)]
mod tests {
    use rax_core::extensions::aarch64 as extensions;

    use super::*;
    use crate::ir::types::OpWidth;
    use crate::lower::aarch64::Aarch64Lowerer;

    #[test]
    fn logical_immediates_match_the_exhaustive_encoder() {
        let mut values = vec![1, 2, 3, 0xff, 0xff00, 0x5555_5555_5555_5555, 0xffff_0000];
        values.extend([0x8000_0000_0000_0001, 0xf000_000f, 0x1234, u64::MAX - 1]);
        values.extend([0x7fff_ffff_ffff_ffff, 0xffff_ffff_0000_0000, 0x0f0f_0f0f]);
        for element in [2u32, 4, 8, 16, 32, 64] {
            for ones in 1..element {
                for rotate in [0, 1, element / 2, element - 1] {
                    let run = (1u64 << ones) - 1;
                    let rotated = if rotate == 0 {
                        run
                    } else {
                        (run >> rotate) | (run << (element - rotate))
                    };
                    let mask = if element == 64 {
                        u64::MAX
                    } else {
                        (1 << element) - 1
                    };
                    let mut value = 0;
                    for copy in 0..64 / element {
                        value |= (rotated & mask) << (copy * element);
                    }
                    values.push(value);
                    values.push(value ^ 0x10);
                }
            }
        }
        for value in values {
            for (width, op_width) in [(Width::W32, OpWidth::W32), (Width::W64, OpWidth::W64)] {
                let expected = Aarch64Lowerer::logical_bitmask_imm(value as i64, op_width)
                    .ok()
                    .map(|(n, immr, imms)| (n << 12) | (immr << 6) | imms);
                assert_eq!(
                    logical_immediate(value, width),
                    expected,
                    "{value:#x} {width:?}"
                );
            }
        }
    }

    #[test]
    fn instruction_words() {
        // Words from `llvm-mc -triple=aarch64 -mattr=+lse -show-encoding`.
        let words = |build: fn(&mut Assembler)| {
            let mut assembler = extensions::with_all(Assembler::default);
            build(&mut assembler);
            assembler.words
        };
        let cases: [(fn(&mut Assembler), u32); 28] = [
            (|a| a.mov(1, 2, Width::W64), 0xaa02_03e1),
            (|a| a.mov(1, 2, Width::W32), 0x2a02_03e1),
            (|a| a.add(3, 4, 5, Width::W64), 0x8b05_0083),
            (|a| a.sub(3, 4, 5, Width::W32), 0x4b05_0083),
            (|a| a.cmp(4, 5, Width::W64), 0xeb05_009f),
            (|a| a.add_immediate(3, 4, 0x5000, Width::W64), 0x9140_1483),
            (|a| a.subs_immediate(20, 20, 7, Width::W64), 0xf100_1e94),
            (|a| a.shift_left(1, 2, 5, Width::W64), 0xd37b_e841),
            (|a| a.shift_right(1, 2, 5, Width::W32), 0x5305_7c41),
            (|a| a.sign_extend(1, 2, 32, Width::W64), 0x9340_7c41),
            (|a| a.extract(1, 2, 32, 3, Width::W64), 0xd360_8841),
            (|a| a.multiply_high(false, 1, 2, 3), 0x9bc3_7c41),
            (|a| a.multiply_high(true, 1, 2, 3), 0x9b43_7c41),
            // umull x1, w2, w3
            (|a| a.multiply_long(1, 2, 3), 0x9ba3_7c41),
            // add x1, x2, x3, lsr #63
            (
                |a| a.add_shifted_right(1, 2, 3, 63, Width::W64),
                0x8b43_fc41,
            ),
            (|a| a.multiply_subtract(1, 2, 3, 4, Width::W64), 0x9b03_9041),
            (|a| a.reverse(1, 2, Width::W64), 0xdac0_0c41),
            (|a| a.set_if(1, Condition::Lower), 0x1a9f_27e1),
            (|a| a.load(1, 2, 16, 4, false), 0xb940_1041),
            (|a| a.load(1, 2, -3, 2, true), 0x789f_d041),
            (|a| a.store_indexed(1, 2, 3, 8), 0xf823_6841),
            (|a| a.load_indexed(1, 2, 3, 1, true), 0x38a3_6841),
            (|a| a.store_pair_pre(29, 30, STACK, -16), 0xa9bf_7bfd),
            (|a| a.load_pair_post(29, 30, STACK, 16), 0xa8c1_7bfd),
            (|a| a.atomic(AtomicMemory::Add, 1, 2, 3, 8), 0xf8e1_0062),
            (|a| a.compare_and_swap(1, 2, 3, 4), 0x88e1_fc62),
            (|a| a.load_exclusive(1, 2, 8), 0xc85f_fc41),
            (|a| a.store_exclusive(3, 1, 2, 4), 0x8803_fc41),
        ];
        for (index, (build, expected)) in cases.into_iter().enumerate() {
            assert_eq!(words(build), [expected], "case {index}");
        }
    }

    #[test]
    fn constants_use_short_sequences() {
        let words = |value| {
            let mut assembler = Assembler::default();
            assembler.mov_constant(3, value);
            assembler.words
        };
        // ORR with the pattern and MOVK for the halfword that differs.
        assert_eq!(words(0xcccc_cccc_cccc_cccd), [0xb202_e7e3, 0xf299_99a3]);
        assert_eq!(words(0x3333_1234_3333_3333), [0xb200_e7e3, 0xf2c2_4683]);
        let length = |value| words(value).len();
        assert_eq!(length(0), 1);
        assert_eq!(length(u64::MAX), 1);
        assert_eq!(length(0x1234), 1);
        assert_eq!(length(-5i64 as u64), 1);
        assert_eq!(length(0x5555_5555_5555_5555), 1);
        assert_eq!(length(0x1_0000_0008), 2);
        assert_eq!(length(0x1234_5678_9abc_def0), 4);
    }
}
