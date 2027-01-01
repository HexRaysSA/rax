//! AArch64 instruction encodings for region code.

use super::super::emit::Label;
use crate::ir::types::OpWidth;
use crate::lower::aarch64::{Aarch64Lowerer, Replacements};
use rax_core::extensions::aarch64::WordCheck;
use rax_model_arm::decoder::Condition;

/// A host register number. 31 is the zero register or the stack pointer,
/// depending on the instruction.
pub(super) type Reg = u8;

/// The zero register.
pub(super) const ZR: Reg = 31;
/// The stack pointer, in the encodings that name it.
pub(super) const SP: Reg = 31;

/// Three-register instructions with a shifted second source, 32-bit form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum Shifted {
    And = 0x0a00_0000,
    Bic = 0x0a20_0000,
    Orr = 0x2a00_0000,
    Orn = 0x2a20_0000,
    Eor = 0x4a00_0000,
    Ands = 0x6a00_0000,
    Bics = 0x6a20_0000,
    Add = 0x0b00_0000,
    Adds = 0x2b00_0000,
    Sub = 0x4b00_0000,
    Subs = 0x6b00_0000,
}

/// The shift of a [`Shifted`] source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum Shift {
    Lsl = 0,
    Lsr = 1,
    Asr = 2,
    Ror = 3,
}

/// Add and subtract with a 12-bit immediate, 32-bit form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum AddImmediate {
    Add = 0x1100_0000,
    Adds = 0x3100_0000,
    Sub = 0x5100_0000,
    Subs = 0x7100_0000,
}

/// Logical operations with a bit mask immediate, 32-bit form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum LogicalImmediate {
    And = 0x1200_0000,
    Orr = 0x3200_0000,
    Eor = 0x5200_0000,
    Ands = 0x7200_0000,
}

/// Three-register instructions without a shift. Both widths have their own
/// encoding, so the 64-bit forms carry the `sf` bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum Plain {
    Adc = 0x1a00_0000,
    Adcs = 0x3a00_0000,
    Sbc = 0x5a00_0000,
    Sbcs = 0x7a00_0000,
    Udiv = 0x1ac0_0800,
    Sdiv = 0x1ac0_0c00,
    Asrv = 0x1ac0_2800,
    Rorv = 0x1ac0_2c00,
    LslvX = 0x9ac0_2000,
    LsrvX = 0x9ac0_2400,
    AsrvX = 0x9ac0_2800,
    Lslv = 0x1ac0_2000,
    Lsrv = 0x1ac0_2400,
}

/// Selects between a register and a function of another one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum Select {
    Csel = 0x1a80_0000,
    Csinc = 0x1a80_0400,
    Csinv = 0x5a80_0000,
    Csneg = 0x5a80_0400,
}

/// Two-register instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum Unary {
    Rbit = 0x5ac0_0000,
    Rev16 = 0x5ac0_0400,
    Rev = 0x5ac0_0800,
    Clz = 0x5ac0_1000,
    /// Reverses the bytes of both words of an X register.
    Rev32X = 0xdac0_0800,
}

/// Four-register multiplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum Multiply {
    Madd = 0x1b00_0000,
    Msub = 0x1b00_8000,
    Smaddl = 0x9b20_0000,
    Smsubl = 0x9b20_8000,
    Umaddl = 0x9ba0_0000,
}

/// Bit field moves; the 64-bit forms carry the `sf` and `N` bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum Bitfield {
    Signed = 0x1300_0000,
    Insert = 0x3300_0000,
    Unsigned = 0x5300_0000,
    SignedX = 0x9340_0000,
    InsertX = 0xb340_0000,
    UnsignedX = 0xd340_0000,
}

/// Loads and stores that take a register offset or a scaled immediate. The
/// value is the unsigned-immediate form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum Transfer {
    Strb = 0x3900_0000,
    Ldrb = 0x3940_0000,
    LdrsbW = 0x39c0_0000,
    Strh = 0x7900_0000,
    Ldrh = 0x7940_0000,
    LdrshW = 0x79c0_0000,
    Str = 0xb900_0000,
    Ldr = 0xb940_0000,
    StrX = 0xf900_0000,
    LdrX = 0xf940_0000,
    StrH = 0x7d00_0000,
    LdrH = 0x7d40_0000,
    StrS = 0xbd00_0000,
    LdrS = 0xbd40_0000,
    StrD = 0xfd00_0000,
    LdrD = 0xfd40_0000,
    StrQ = 0x3d80_0000,
    LdrQ = 0x3dc0_0000,
}

impl Transfer {
    /// log2 of the access size.
    fn scale(self) -> u32 {
        match self {
            Transfer::StrQ | Transfer::LdrQ => 4,
            _ => self as u32 >> 30,
        }
    }

    /// Whether the offset fits the scaled immediate.
    fn scales(self, offset: u32) -> bool {
        offset % (1 << self.scale()) == 0 && offset >> self.scale() < 0x1000
    }

    /// Whether [`Assembler::transfer_near`] accepts the offset.
    pub(super) fn reaches(self, offset: u32) -> bool {
        self.scales(offset) || offset < 0x100
    }
}

/// Acquiring loads and releasing stores at a base register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum Ordered {
    Ldarb = 0x08df_fc00,
    Ldarh = 0x48df_fc00,
    Ldar = 0x88df_fc00,
    Stlrb = 0x089f_fc00,
    Stlrh = 0x489f_fc00,
    Stlr = 0x889f_fc00,
    Ldaxrb = 0x085f_fc00,
    Ldaxr = 0x885f_fc00,
}

/// Releasing exclusive stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum StoreExclusive {
    Stlxrb = 0x0800_fc00,
    Stlxr = 0x8800_fc00,
}

/// Pair transfers with a signed scaled offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum Pair {
    Stp = 0x2900_0000,
    Ldp = 0x2940_0000,
    StpX = 0xa900_0000,
    LdpX = 0xa940_0000,
    StpS = 0x2d00_0000,
    LdpS = 0x2d40_0000,
    StpD = 0x6d00_0000,
    LdpD = 0x6d40_0000,
    StpQ = 0xad00_0000,
    LdpQ = 0xad40_0000,
}

impl Pair {
    fn scale(self) -> u32 {
        match self {
            Pair::Stp | Pair::Ldp | Pair::StpS | Pair::LdpS => 2,
            Pair::StpX | Pair::LdpX | Pair::StpD | Pair::LdpD => 3,
            Pair::StpQ | Pair::LdpQ => 4,
        }
    }
}

/// System registers read and written by MRS and MSR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum System {
    Nzcv = 0x001b_4200,
    Fpcr = 0x001b_4400,
    Fpsr = 0x001b_4420,
}

/// The offset field of a branch.
#[derive(Clone, Copy, Debug)]
enum Field {
    /// 26 bits at bit 0.
    Jump,
    /// 19 bits at bit 5.
    Conditional,
    /// 14 bits at bit 5.
    TestBit,
}

#[derive(Default)]
pub(super) struct Assembler {
    words: Vec<u32>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, Label, Field)>,
    replacements: Replacements,
    check: WordCheck,
}

impl Assembler {
    /// For code with `replacements` in place of the instructions that they are for.
    pub fn with(replacements: Replacements) -> Self {
        Self {
            replacements,
            ..Self::default()
        }
    }

    #[track_caller]
    pub fn word(&mut self, word: u32) {
        if let Some(code) = self.replacements.code(word) {
            self.words.extend(code);
            return;
        }
        self.check.check(word);
        self.words.push(word);
    }

    /// Byte offset of the next instruction.
    pub fn position(&self) -> usize {
        self.words.len() * 4
    }

    pub fn new_label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() - 1)
    }

    pub fn bind(&mut self, label: Label) {
        self.labels[label.0] = Some(self.words.len());
    }

    /// The instructions between two labels, for a copy of them elsewhere. Returns `None`
    /// if one of them branches to a label.
    pub fn code_between(&self, start: Label, end: Label) -> Option<Vec<u32>> {
        let [start, end] = [start, end].map(|label| self.labels[label.0]);
        let place = start?..end?;
        let has_branch = self.fixups.iter().any(|(at, _, _)| place.contains(at));
        (!has_branch).then(|| self.words[place].to_vec())
    }

    /// Emits instructions from [`Self::code_between`].
    pub fn repeat(&mut self, code: &[u32]) {
        self.words.extend(code);
    }

    /// Resolves the branches. Every label is bound and the region builder's
    /// limits keep every offset in range.
    pub fn finish(mut self) -> Vec<u8> {
        for &(at, label, field) in &self.fixups {
            let target = self.labels[label.0].expect("the driver binds every label");
            let offset = target as i64 - at as i64;
            let (bits, position) = match field {
                Field::Jump => (26, 0),
                Field::Conditional => (19, 5),
                Field::TestBit => (14, 5),
            };
            let limit = 1i64 << (bits - 1);
            assert!(
                (-limit..limit).contains(&offset),
                "region branch out of range"
            );
            self.words[at] |= (offset as u32 & ((1 << bits) - 1)) << position;
        }
        self.words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect()
    }

    fn branch(&mut self, word: u32, label: Label, field: Field) {
        self.fixups.push((self.words.len(), label, field));
        self.word(word);
    }

    pub fn b(&mut self, label: Label) {
        self.branch(0x1400_0000, label, Field::Jump);
    }

    pub fn b_cond(&mut self, condition: Condition, label: Label) {
        self.branch(0x5400_0000 | condition as u32, label, Field::Conditional);
    }

    pub fn cbz(&mut self, rt: Reg, label: Label) {
        self.branch(0x3400_0000 | u32::from(rt), label, Field::Conditional);
    }

    pub fn cbnz(&mut self, rt: Reg, label: Label) {
        self.branch(0x3500_0000 | u32::from(rt), label, Field::Conditional);
    }

    pub fn cbz_x(&mut self, rt: Reg, label: Label) {
        self.branch(0xb400_0000 | u32::from(rt), label, Field::Conditional);
    }

    pub fn cbnz_x(&mut self, rt: Reg, label: Label) {
        self.branch(0xb500_0000 | u32::from(rt), label, Field::Conditional);
    }

    /// Branches if bit `bit` (0-31) is clear.
    pub fn tbz(&mut self, rt: Reg, bit: u32, label: Label) {
        self.branch(
            0x3600_0000 | bit << 19 | u32::from(rt),
            label,
            Field::TestBit,
        );
    }

    /// Branches if bit `bit` (0-31) is set.
    pub fn tbnz(&mut self, rt: Reg, bit: u32, label: Label) {
        self.branch(
            0x3700_0000 | bit << 19 | u32::from(rt),
            label,
            Field::TestBit,
        );
    }

    pub fn br(&mut self, rn: Reg) {
        self.word(0xd61f_0000 | u32::from(rn) << 5);
    }

    pub fn bl(&mut self, label: Label) {
        self.branch(0x9400_0000, label, Field::Jump);
    }

    pub fn blr(&mut self, rn: Reg) {
        self.word(0xd63f_0000 | u32::from(rn) << 5);
    }

    /// A return to the address in `rn`.
    pub fn ret_to(&mut self, rn: Reg) {
        self.word(0xd65f_0000 | u32::from(rn) << 5);
    }

    pub fn ret(&mut self) {
        self.word(0xd65f_03c0);
    }

    pub fn shifted(&mut self, op: Shifted, rd: Reg, rn: Reg, rm: Reg, shift: Shift, amount: u8) {
        self.word(
            op as u32
                | (shift as u32) << 22
                | u32::from(rm) << 16
                | u32::from(amount) << 10
                | u32::from(rn) << 5
                | u32::from(rd),
        );
    }

    /// The 64-bit form of [`Self::shifted`].
    pub fn shifted_x(&mut self, op: Shifted, rd: Reg, rn: Reg, rm: Reg, shift: Shift, amount: u8) {
        self.shifted(op, rd, rn, rm, shift, amount);
        if let Some(word) = self.words.last_mut() {
            *word |= 1 << 31;
        }
    }

    pub fn rrr(&mut self, op: Shifted, rd: Reg, rn: Reg, rm: Reg) {
        self.shifted(op, rd, rn, rm, Shift::Lsl, 0);
    }

    pub fn mov(&mut self, rd: Reg, rm: Reg) {
        self.rrr(Shifted::Orr, rd, ZR, rm);
    }

    pub fn mov_x(&mut self, rd: Reg, rm: Reg) {
        self.shifted_x(Shifted::Orr, rd, ZR, rm, Shift::Lsl, 0);
    }

    pub fn plain(&mut self, op: Plain, rd: Reg, rn: Reg, rm: Reg) {
        self.word(op as u32 | u32::from(rm) << 16 | u32::from(rn) << 5 | u32::from(rd));
    }

    pub fn unary(&mut self, op: Unary, rd: Reg, rn: Reg) {
        self.word(op as u32 | u32::from(rn) << 5 | u32::from(rd));
    }

    pub fn multiply(&mut self, op: Multiply, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        self.word(
            op as u32
                | u32::from(rm) << 16
                | u32::from(ra) << 10
                | u32::from(rn) << 5
                | u32::from(rd),
        );
    }

    /// A bit field move with the raw `immr` and `imms` fields.
    pub fn bitfield(&mut self, op: Bitfield, rd: Reg, rn: Reg, immr: u32, imms: u32) {
        self.word(op as u32 | immr << 16 | imms << 10 | u32::from(rn) << 5 | u32::from(rd));
    }

    /// `rd = rn >> lsb`, `width` bits, zero-extended.
    pub fn ubfx(&mut self, rd: Reg, rn: Reg, lsb: u32, width: u32) {
        self.bitfield(Bitfield::Unsigned, rd, rn, lsb, lsb + width - 1);
    }

    /// `rd = rn >> lsb`, `width` bits, sign-extended.
    pub fn sbfx(&mut self, rd: Reg, rn: Reg, lsb: u32, width: u32) {
        self.bitfield(Bitfield::Signed, rd, rn, lsb, lsb + width - 1);
    }

    /// Replaces `width` bits of `rd` at `lsb` with the low bits of `rn`.
    pub fn bfi(&mut self, rd: Reg, rn: Reg, lsb: u32, width: u32) {
        self.bitfield(Bitfield::Insert, rd, rn, (32 - lsb) & 31, width - 1);
    }

    /// The 64-bit form of [`Self::bfi`].
    pub fn bfi_x(&mut self, rd: Reg, rn: Reg, lsb: u32, width: u32) {
        self.bitfield(Bitfield::InsertX, rd, rn, (64 - lsb) & 63, width - 1);
    }

    /// Logical shift right of the 64-bit register by 1-63.
    pub fn lsr_x(&mut self, rd: Reg, rn: Reg, amount: u32) {
        self.bitfield(Bitfield::UnsignedX, rd, rn, amount, 63);
    }

    /// Arithmetic shift right of the 64-bit register by 1-63.
    pub fn asr_x(&mut self, rd: Reg, rn: Reg, amount: u32) {
        self.bitfield(Bitfield::SignedX, rd, rn, amount, 63);
    }

    /// Sign-extends the low word to 64 bits.
    pub fn sxtw(&mut self, rd: Reg, rn: Reg) {
        self.bitfield(Bitfield::SignedX, rd, rn, 0, 31);
    }

    /// Bits `lsb + 31 : lsb` of `high:low`.
    pub fn extr(&mut self, rd: Reg, high: Reg, low: Reg, lsb: u32) {
        self.word(
            0x1380_0000 | u32::from(low) << 16 | lsb << 10 | u32::from(high) << 5 | u32::from(rd),
        );
    }

    /// `rd = condition as u32`.
    pub fn cset(&mut self, rd: Reg, condition: Condition) {
        self.select(Select::Csinc, rd, ZR, ZR, condition.invert());
    }

    /// `rd = rn` if the condition holds, and what `op` makes of `rm` otherwise.
    pub fn select(&mut self, op: Select, rd: Reg, rn: Reg, rm: Reg, condition: Condition) {
        self.word(
            op as u32
                | u32::from(rm) << 16
                | (condition as u32) << 12
                | u32::from(rn) << 5
                | u32::from(rd),
        );
    }

    /// Adds or subtracts an immediate that [`add_immediate`] accepted.
    pub fn add_immediate(&mut self, op: AddImmediate, rd: Reg, rn: Reg, field: u32) {
        self.word(op as u32 | field << 10 | u32::from(rn) << 5 | u32::from(rd));
    }

    /// The 64-bit form of [`Self::add_immediate`].
    pub fn add_immediate_x(&mut self, op: AddImmediate, rd: Reg, rn: Reg, field: u32) {
        self.add_immediate(op, rd, rn, field);
        if let Some(word) = self.words.last_mut() {
            *word |= 1 << 31;
        }
    }

    /// A logical operation with a field from [`logical_immediate`].
    pub fn logical_immediate(&mut self, op: LogicalImmediate, rd: Reg, rn: Reg, field: u32) {
        self.word(op as u32 | field << 10 | u32::from(rn) << 5 | u32::from(rd));
    }

    /// A logical operation with a constant that has an immediate form.
    pub fn logical_constant(&mut self, op: LogicalImmediate, rd: Reg, rn: Reg, value: u32) {
        let field = logical_immediate(value).expect("the constant is a rotated run of ones");
        self.logical_immediate(op, rd, rn, field);
    }

    /// The 64-bit form of [`Self::logical_constant`].
    pub fn logical_constant_x(&mut self, op: LogicalImmediate, rd: Reg, rn: Reg, value: u64) {
        let (n, immr, imms) = Aarch64Lowerer::logical_bitmask_imm(value as i64, OpWidth::W64)
            .expect("the constant is a rotated run of ones");
        let field = n << 12 | immr << 6 | imms;
        self.word(1 << 31 | op as u32 | field << 10 | u32::from(rn) << 5 | u32::from(rd));
    }

    /// Loads a 32-bit constant and clears the upper half.
    pub fn constant(&mut self, rd: Reg, value: u32) {
        const MOVN: u32 = 0x1280_0000;
        const MOVZ: u32 = 0x5280_0000;
        const MOVK: u32 = 0x7280_0000;
        const HIGH: u32 = 1 << 21;
        let (low, high) = (value & 0xffff, value >> 16);
        let rd_field = u32::from(rd);
        if high == 0 {
            self.word(MOVZ | low << 5 | rd_field);
        } else if low == 0 {
            self.word(MOVZ | HIGH | high << 5 | rd_field);
        } else if high == 0xffff {
            self.word(MOVN | (low ^ 0xffff) << 5 | rd_field);
        } else if low == 0xffff {
            self.word(MOVN | HIGH | (high ^ 0xffff) << 5 | rd_field);
        } else if let Some(field) = logical_immediate(value) {
            self.logical_immediate(LogicalImmediate::Orr, rd, ZR, field);
        } else {
            self.word(MOVZ | low << 5 | rd_field);
            self.word(MOVK | HIGH | high << 5 | rd_field);
        }
    }

    /// Loads a 64-bit constant whose upper half is zero as a rule.
    pub fn constant_x(&mut self, rd: Reg, value: u64) {
        const MOVK: u32 = 0xf280_0000;
        self.constant(rd, value as u32);
        for part in [2, 3] {
            let bits = (value >> (16 * part)) as u16;
            if bits != 0 {
                self.word(MOVK | part << 21 | u32::from(bits) << 5 | u32::from(rd));
            }
        }
    }

    /// Multiplies the low bit of each byte of `bits` by 0xff.
    pub fn expand_byte_mask(&mut self, bits: Reg, scratch: Reg) {
        self.shifted(Shifted::Sub, scratch, ZR, bits, Shift::Lsl, 0);
        self.shifted(Shifted::Add, bits, scratch, bits, Shift::Lsl, 8);
    }

    /// Replaces bits 31:16.
    pub fn movk_high(&mut self, rd: Reg, value: u16) {
        self.word(0x72a0_0000 | u32::from(value) << 5 | u32::from(rd));
    }

    pub fn mrs(&mut self, rt: Reg, system: System) {
        self.word(0xd520_0000 | system as u32 | u32::from(rt));
    }

    pub fn msr(&mut self, system: System, rt: Reg) {
        self.word(0xd500_0000 | system as u32 | u32::from(rt));
    }

    /// Rotates `rn` right by `rotate` and copies the bits of `mask` to NZCV
    /// (FEAT_FlagM).
    pub fn rmif(&mut self, rn: Reg, rotate: u32, mask: u8) {
        self.word(0xba00_0400 | rotate << 15 | u32::from(rn) << 5 | u32::from(mask));
    }

    /// Inverts C (FEAT_FlagM).
    pub fn cfinv(&mut self) {
        self.word(0xd500_401f);
    }

    /// A transfer at `rn + rm`, both 64 bits wide.
    pub fn transfer_indexed(&mut self, op: Transfer, rt: Reg, rn: Reg, rm: Reg) {
        // The register form differs from the unsigned-immediate form in bits
        // 24, 21 and 11:10; option 0b011 is an unextended 64-bit register.
        let word = (op as u32 & !0x0100_0000) | 0x0020_6800;
        self.word(word | u32::from(rm) << 16 | u32::from(rn) << 5 | u32::from(rt));
    }

    /// A transfer at `rn + offset`. The offset is a multiple of the size.
    pub fn transfer(&mut self, op: Transfer, rt: Reg, rn: Reg, offset: u32) {
        let scaled = offset >> op.scale();
        debug_assert!(scaled << op.scale() == offset && scaled < 0x1000);
        self.word(op as u32 | scaled << 10 | u32::from(rn) << 5 | u32::from(rt));
    }

    /// A transfer at `rn + offset`, which is a multiple of the size or below
    /// 256.
    pub fn transfer_near(&mut self, op: Transfer, rt: Reg, rn: Reg, offset: u32) {
        if op.scales(offset) {
            self.transfer(op, rt, rn, offset);
            return;
        }
        // The unscaled form differs from the unsigned-immediate form in bit
        // 24.
        debug_assert!(offset < 0x100);
        let word = op as u32 & !0x0100_0000;
        self.word(word | offset << 12 | u32::from(rn) << 5 | u32::from(rt));
    }

    /// A pair transfer at `rn + offset`. The offset is a multiple of the
    /// register size within the signed 7-bit range.
    pub fn pair(&mut self, op: Pair, rt: Reg, rt2: Reg, rn: Reg, offset: i32) {
        let scaled = offset >> op.scale();
        debug_assert!(scaled << op.scale() == offset && (-64..64).contains(&scaled));
        self.word(
            op as u32
                | (scaled as u32 & 0x7f) << 15
                | u32::from(rt2) << 10
                | u32::from(rn) << 5
                | u32::from(rt),
        );
    }

    pub fn ordered(&mut self, op: Ordered, rt: Reg, rn: Reg) {
        self.word(op as u32 | u32::from(rn) << 5 | u32::from(rt));
    }

    /// `rs` becomes 0 if the store succeeds and 1 if it does not.
    pub fn store_exclusive(&mut self, op: StoreExclusive, rs: Reg, rt: Reg, rn: Reg) {
        self.word(op as u32 | u32::from(rs) << 16 | u32::from(rn) << 5 | u32::from(rt));
    }

    /// An acquiring load of 1, 2, 4 or 8 bytes, extended with zeros.
    pub fn load_acquire(&mut self, size: u32, rt: Reg, rn: Reg) {
        self.sized(size, Ordered::Ldarb as u32, rt, rn);
    }

    /// An exclusive, acquiring load of 1, 2, 4 or 8 bytes.
    pub fn load_acquire_exclusive(&mut self, size: u32, rt: Reg, rn: Reg) {
        self.sized(size, Ordered::Ldaxrb as u32, rt, rn);
    }

    /// The store for [`Self::load_acquire_exclusive`].
    pub fn store_release_exclusive(&mut self, size: u32, rs: Reg, rt: Reg, rn: Reg) {
        let op = StoreExclusive::Stlxrb as u32 | u32::from(rs) << 16;
        self.sized(size, op, rt, rn);
    }

    /// Stores `rt` if the memory equals `rs`, which becomes the old value
    /// (CASA, or CASAL if the store releases). Needs FEAT_LSE.
    pub fn compare_and_swap(&mut self, size: u32, release: bool, rs: Reg, rt: Reg, rn: Reg) {
        const CASAB: u32 = 0x08e0_7c00;
        let op = CASAB | u32::from(release) << 15 | u32::from(rs) << 16;
        self.sized(size, op, rt, rn);
    }

    /// The form for `size` bytes of an instruction whose byte form is `op`.
    fn sized(&mut self, size: u32, op: u32, rt: Reg, rn: Reg) {
        self.word(op | size.ilog2() << 30 | u32::from(rn) << 5 | u32::from(rt));
    }

    /// DMB ISH.
    pub fn dmb(&mut self) {
        self.word(0xd503_3bbf);
    }
}

/// The 13-bit field of an add or subtract immediate, or `None` when the
/// value does not fit 12 bits at bit 0 or bit 12.
pub(super) fn add_immediate(value: u32) -> Option<u32> {
    if value < 0x1000 {
        Some(value)
    } else if value & 0xff00_0fff == 0 {
        Some(1 << 12 | value >> 12)
    } else {
        None
    }
}

/// `N:immr:imms` of a 32-bit logical immediate.
pub(super) fn logical_immediate(value: u32) -> Option<u32> {
    let (n, immr, imms) =
        Aarch64Lowerer::logical_bitmask_imm(i64::from(value), OpWidth::W32).ok()?;
    Some(n << 12 | immr << 6 | imms)
}

#[cfg(test)]
mod tests {
    use rax_core::extensions::aarch64 as extensions;

    use super::*;

    fn assembled(emit: impl FnOnce(&mut Assembler)) -> Vec<u32> {
        let mut assembler = extensions::with_all(Assembler::default);
        emit(&mut assembler);
        assembler
            .finish()
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
            .collect()
    }

    /// Expected words are from `llvm-mc -triple=aarch64 -mattr=+lse`.
    #[test]
    fn sized_atomics_match_the_reference_assembler() {
        let words = assembled(|a| {
            a.compare_and_swap(1, false, 1, 2, 3);
            a.compare_and_swap(2, false, 1, 2, 3);
            a.compare_and_swap(4, false, 1, 2, 3);
            a.compare_and_swap(8, false, 1, 2, 3);
            a.compare_and_swap(1, true, 1, 2, 3);
            a.compare_and_swap(8, true, 26, 15, 17);
            a.load_acquire(8, 15, 17);
            a.load_acquire_exclusive(2, 15, 17);
            a.load_acquire_exclusive(8, 15, 17);
            a.store_release_exclusive(2, 26, 3, 17);
            a.store_release_exclusive(8, 26, 3, 17);
        });
        let expected = [
            0x08e1_7c62,
            0x48e1_7c62,
            0x88e1_7c62,
            0xc8e1_7c62,
            0x08e1_fc62,
            0xc8fa_fe2f,
            0xc8df_fe2f,
            0x485f_fe2f,
            0xc85f_fe2f,
            0x481a_fe23,
            0xc81a_fe23,
        ];
        assert_eq!(words, expected);
    }

    /// Expected words are from `llvm-mc -triple=aarch64 -mattr=+flagm`.
    #[test]
    fn encodings_match_the_reference_assembler() {
        let words = assembled(|a| {
            a.shifted(Shifted::Subs, 1, 2, 3, Shift::Asr, 7);
            a.shifted_x(Shifted::Add, 17, 21, 17, Shift::Lsl, 4);
            a.bfi(4, 5, 29, 1);
            a.bfi_x(15, 1, 32, 32);
            a.extr(17, 17, 3, 1);
            a.cset(16, Condition::CS);
            a.rmif(17, 30, 2);
            a.transfer_indexed(Transfer::Ldr, 0, 17, 16);
            a.transfer_indexed(Transfer::LdrshW, 0, 17, 16);
            a.transfer(Transfer::LdrX, 15, 24, 32760);
            a.pair(Pair::LdpX, 15, 17, 17, 0);
            a.pair(Pair::Stp, 0, 1, 17, 8);
            a.pair(Pair::StpS, 16, 17, 23, 4);
            a.pair(Pair::StpD, 16, 17, 23, 8);
            a.pair(Pair::LdpS, 16, 17, 23, 4);
            a.pair(Pair::LdpD, 16, 17, 23, 8);
            a.mrs(15, System::Nzcv);
            a.msr(System::Fpcr, 15);
            a.multiply(Multiply::Smaddl, 15, 1, 2, ZR);
            a.transfer(Transfer::LdrQ, 0, 23, 16);
            a.asr_x(15, 15, 16);
            a.ordered(Ordered::Ldarb, 3, 17);
            a.ordered(Ordered::Ldarh, 3, 17);
            a.ordered(Ordered::Ldar, 3, 17);
            a.ordered(Ordered::Stlrb, 3, 17);
            a.ordered(Ordered::Stlrh, 3, 17);
            a.ordered(Ordered::Stlr, 3, 17);
            a.ordered(Ordered::Ldaxrb, 15, 17);
            a.ordered(Ordered::Ldaxr, 15, 17);
            a.store_exclusive(StoreExclusive::Stlxrb, 26, 3, 17);
            a.store_exclusive(StoreExclusive::Stlxr, 26, 3, 17);
            a.unary(Unary::Rev32X, 15, 17);
            a.select(Select::Csel, 1, 2, 3, Condition::GT);
            a.select(Select::Csinc, 0, 0, ZR, Condition::LE);
            a.select(Select::Csinv, 0, 0, 11, Condition::GE);
            a.select(Select::Csneg, 14, 14, 5, Condition::EQ);
            a.logical_constant_x(LogicalImmediate::And, 15, 15, !0xffc);
            a.logical_constant_x(LogicalImmediate::And, 15, 15, !0xfff);
            a.pair(Pair::LdpX, 15, 17, 21, 240);
            a.pair(Pair::StpX, 15, 17, 22, 16);
        });
        let expected = [
            0x6b83_1c41,
            0x8b11_12b1,
            0x3303_00a4,
            0xb360_7c2f,
            0x1383_0631,
            0x1a9f_37f0,
            0xba0f_0622,
            0xb870_6a20,
            0x78f0_6a20,
            0xf97f_ff0f,
            0xa940_462f,
            0x2901_0620,
            0x2d00_c6f0,
            0x6d00_c6f0,
            0x2d40_c6f0,
            0x6d40_c6f0,
            0xd53b_420f,
            0xd51b_440f,
            0x9b22_7c2f,
            0x3dc0_06e0,
            0x9350_fdef,
            0x08df_fe23,
            0x48df_fe23,
            0x88df_fe23,
            0x089f_fe23,
            0x489f_fe23,
            0x889f_fe23,
            0x085f_fe2f,
            0x885f_fe2f,
            0x081a_fe23,
            0x881a_fe23,
            0xdac0_0a2f,
            0x1a83_c041,
            0x1a9f_d400,
            0x5a8b_a000,
            0x5a85_05ce,
            0x9274_d5ef,
            0x9274_cdef,
            0xa94f_46af,
            0xa901_46cf,
        ];
        for (index, (word, expected)) in words.iter().zip(expected).enumerate() {
            assert_eq!(*word, expected, "instruction {index}: {word:#010x}");
        }
        assert_eq!(words.len(), expected.len());
    }

    #[test]
    fn constants_use_the_shortest_form() {
        for (value, length) in [
            (0, 1),
            (0xffff, 1),
            (0x1_0000, 1),
            (u32::MAX, 1),
            (0xffff_1234, 1),
            (0x1234_ffff, 1),
            (0x0ff0_0ff0, 1),
            (0x1234_5678, 2),
        ] {
            assert_eq!(
                assembled(|a| a.constant(3, value)).len(),
                length,
                "{value:#x}"
            );
        }
    }
}
