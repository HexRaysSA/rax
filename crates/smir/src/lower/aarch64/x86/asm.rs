//! Instruction words and local labels for the x86 region emitter.
//!
//! Every emitter here writes exactly the instructions its name states. The
//! `x` argument selects the 64-bit form, register 31 is the zero register
//! unless the instruction class reads it as the stack pointer, and only the
//! emitters with `s`, `ands`, `tst` or a flag name in their signature modify
//! PSTATE.NZCV.

use crate::lower::LowerError;

use super::super::Aarch64Lowerer;

/// The zero register in data-processing operands.
pub(super) const ZR: u8 = 31;
/// The stack pointer in load/store base operands.
pub(super) const SP: u8 = 31;

/// Host condition codes.
pub(super) mod cond {
    pub const EQ: u32 = 0;
    pub const NE: u32 = 1;
    pub const CS: u32 = 2;
    pub const CC: u32 = 3;
    pub const MI: u32 = 4;
    pub const PL: u32 = 5;
    pub const VS: u32 = 6;
    pub const VC: u32 = 7;
    pub const HI: u32 = 8;
    pub const LS: u32 = 9;
    pub const GE: u32 = 10;
    pub const LT: u32 = 11;
    pub const GT: u32 = 12;
    pub const LE: u32 = 13;
}

/// Bits of the RMIF mask operand.
pub(super) mod nzcv_bit {
    pub const N: u32 = 8;
    pub const Z: u32 = 4;
    pub const C: u32 = 2;
    pub const V: u32 = 1;
}

/// Bitwise operation selector of the logical instruction class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Logic {
    And = 0,
    Orr = 1,
    Eor = 2,
    Ands = 3,
}

/// Shift operator of a shifted-register operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Shift {
    Lsl = 0,
    Lsr = 1,
    Asr = 2,
}

/// Two-source data-processing opcodes.
pub(super) mod dp2 {
    pub const UDIV: u32 = 2;
    pub const SDIV: u32 = 3;
    pub const LSLV: u32 = 8;
    pub const LSRV: u32 = 9;
    pub const ASRV: u32 = 10;
    pub const RORV: u32 = 11;
    /// CRC32CB; the next three opcodes take 2, 4 and 8 bytes of data.
    pub const CRC32CB: u32 = 20;
}

/// One-source data-processing opcodes.
pub(super) mod dp1 {
    pub const RBIT: u32 = 0;
    pub const REV16: u32 = 1;
    /// Byte reversal of a W register.
    pub const REV_W: u32 = 2;
    /// Byte reversal of an X register.
    pub const REV_X: u32 = 3;
    pub const CLZ: u32 = 4;
}

/// A position in the emitted code that branches can name before it is known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Label(usize);

#[derive(Clone, Copy, Debug)]
enum FixupKind {
    /// `B` and `BL`, reaching 128 MiB.
    Imm26,
    /// `B.cond`, `CBZ` and `CBNZ`, reaching 1 MiB.
    Imm19,
    /// `TBZ` and `TBNZ`, reaching 32 KiB. Only for targets close by.
    Imm14,
    /// `ADR`, reaching 1 MiB.
    Address,
}

#[derive(Clone, Copy, Debug)]
struct Fixup {
    offset: usize,
    label: Label,
    kind: FixupKind,
}

/// Position in the code stream that emission can return to.
pub(super) struct AsmMark {
    code: usize,
    fixups: usize,
    labels: usize,
}

impl AsmMark {
    /// Whether `label` existed when the mark was taken.
    pub(super) fn has_label(&self, label: Label) -> bool {
        label.0 < self.labels
    }
}

/// Instruction emitter over the code buffer of an [`Aarch64Lowerer`].
///
/// The lowerer stays reachable so that vector lowering can emit into the same
/// buffer.
pub(super) struct Asm {
    pub(super) lowerer: Aarch64Lowerer,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
}

impl Asm {
    pub(super) fn new(lowerer: Aarch64Lowerer) -> Self {
        Self {
            lowerer,
            labels: Vec::new(),
            fixups: Vec::new(),
        }
    }

    pub(super) fn position(&self) -> usize {
        self.lowerer.code.position()
    }

    pub(super) fn word(&mut self, word: u32) {
        self.lowerer.emit(word);
    }

    // ---------------------------------------------------------------------
    // Labels
    // ---------------------------------------------------------------------

    pub(super) fn label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() - 1)
    }

    pub(super) fn bind(&mut self, label: Label) {
        debug_assert!(self.labels[label.0].is_none(), "label bound twice");
        self.labels[label.0] = Some(self.position());
    }

    /// Byte offset of a bound label.
    pub(super) fn offset_of(&self, label: Label) -> Option<usize> {
        self.labels[label.0]
    }

    pub(super) fn mark(&self) -> AsmMark {
        AsmMark {
            code: self.position(),
            fixups: self.fixups.len(),
            labels: self.labels.len(),
        }
    }

    /// Drop everything emitted since `mark`. Labels created before the mark
    /// must not have been bound since.
    pub(super) fn rollback(&mut self, mark: &AsmMark) {
        self.lowerer.code.truncate(mark.code);
        self.fixups.truncate(mark.fixups);
        self.labels.truncate(mark.labels);
    }

    /// Resolve every branch. All labels that branches name must be bound.
    pub(super) fn resolve(&mut self) -> Result<(), LowerError> {
        for fixup in std::mem::take(&mut self.fixups) {
            let target = self.labels[fixup.label.0].ok_or_else(|| {
                LowerError::Internal("x86 region branch to an unbound label".into())
            })?;
            // Instructions have 4 bytes, so that the two lowest bits of the
            // distance, which ADR has in another field, are zero.
            let (bits, shift) = match fixup.kind {
                FixupKind::Imm26 => (26, 0),
                FixupKind::Imm19 | FixupKind::Address => (19, 5),
                FixupKind::Imm14 => (14, 5),
            };
            let field = Aarch64Lowerer::branch_scaled_imm(fixup.offset, target, bits)?;
            let bytes = &self.lowerer.code.as_slice()[fixup.offset..fixup.offset + 4];
            let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let word = word | (field << shift);
            self.lowerer.code.patch_i32(fixup.offset, word as i32);
        }
        Ok(())
    }

    fn branch_to(&mut self, word: u32, label: Label, kind: FixupKind) {
        let offset = self.position();
        self.fixups.push(Fixup {
            offset,
            label,
            kind,
        });
        self.word(word);
    }

    /// Let the `CBZ` or `CBNZ` at `offset`, which other code has emitted with an
    /// empty offset field, branch to `label`.
    pub(super) fn adopt_branch(&mut self, offset: usize, label: Label) {
        self.fixups.push(Fixup {
            offset,
            label,
            kind: FixupKind::Imm19,
        });
    }

    pub(super) fn b(&mut self, label: Label) {
        self.branch_to(0x1400_0000, label, FixupKind::Imm26);
    }

    pub(super) fn bl(&mut self, label: Label) {
        self.branch_to(0x9400_0000, label, FixupKind::Imm26);
    }

    pub(super) fn b_cond(&mut self, condition: u32, label: Label) {
        self.branch_to(0x5400_0000 | condition, label, FixupKind::Imm19);
    }

    pub(super) fn cbz(&mut self, x: bool, rt: u8, label: Label) {
        let word = 0x3400_0000 | (u32::from(x) << 31) | u32::from(rt);
        self.branch_to(word, label, FixupKind::Imm19);
    }

    pub(super) fn cbnz(&mut self, x: bool, rt: u8, label: Label) {
        let word = 0x3500_0000 | (u32::from(x) << 31) | u32::from(rt);
        self.branch_to(word, label, FixupKind::Imm19);
    }

    /// Branch to a target within 32 KiB when bit `bit` of `rt` is clear.
    pub(super) fn tbz_near(&mut self, rt: u8, bit: u32, label: Label) {
        let word = 0x3600_0000 | ((bit >> 5) << 31) | ((bit & 31) << 19) | u32::from(rt);
        self.branch_to(word, label, FixupKind::Imm14);
    }

    /// Branch to a target within 32 KiB when bit `bit` of `rt` is set.
    pub(super) fn tbnz_near(&mut self, rt: u8, bit: u32, label: Label) {
        let word = 0x3700_0000 | ((bit >> 5) << 31) | ((bit & 31) << 19) | u32::from(rt);
        self.branch_to(word, label, FixupKind::Imm14);
    }

    /// Host address of `label`.
    pub(super) fn adr(&mut self, rd: u8, label: Label) {
        self.branch_to(0x1000_0000 | u32::from(rd), label, FixupKind::Address);
    }

    pub(super) fn br(&mut self, rn: u8) {
        self.word(0xd61f_0000 | (u32::from(rn) << 5));
    }

    pub(super) fn blr(&mut self, rn: u8) {
        self.word(0xd63f_0000 | (u32::from(rn) << 5));
    }

    pub(super) fn ret(&mut self) {
        self.ret_to(30);
    }

    /// Jump to the address in `rn`, which the host predicts to be behind the last
    /// `BL` or `BLR` without a return.
    pub(super) fn ret_to(&mut self, rn: u8) {
        self.word(0xd65f_0000 | (u32::from(rn) << 5));
    }

    // ---------------------------------------------------------------------
    // Moves
    // ---------------------------------------------------------------------

    pub(super) fn mov(&mut self, x: bool, rd: u8, rm: u8) {
        self.logic(x, Logic::Orr, false, rd, ZR, rm, Shift::Lsl, 0);
    }

    /// Load a 64-bit constant with the shortest known sequence.
    pub(super) fn movi(&mut self, rd: u8, value: u64) {
        let zero_halves = |v: u64| (0..4).filter(|i| (v >> (16 * i)) & 0xffff == 0).count();
        let inverted = zero_halves(!value) > zero_halves(value);
        if zero_halves(value).max(zero_halves(!value)) < 3
            && self.try_logic_imm(true, Logic::Orr, rd, ZR, value)
        {
            return;
        }
        let skipped = if inverted { 0xffff } else { 0 };
        let mut first = true;
        for index in 0..4u32 {
            let half = ((value >> (16 * index)) & 0xffff) as u32;
            if half == skipped {
                continue;
            }
            let (opcode, field) = match (first, inverted) {
                (true, false) => (0xd280_0000, half),
                (true, true) => (0x9280_0000, half ^ 0xffff),
                (false, _) => (0xf280_0000, half),
            };
            self.word(opcode | (index << 21) | (field << 5) | u32::from(rd));
            first = false;
        }
        if first {
            let opcode = if inverted { 0x9280_0000 } else { 0xd280_0000 };
            self.word(opcode | u32::from(rd));
        }
    }

    // ---------------------------------------------------------------------
    // Integer arithmetic
    // ---------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub(super) fn addsub(&mut self, x: bool, sub: bool, s: bool, rd: u8, rn: u8, rm: u8, lsl: u32) {
        self.word(
            0x0b00_0000
                | (u32::from(x) << 31)
                | (u32::from(sub) << 30)
                | (u32::from(s) << 29)
                | (u32::from(rm) << 16)
                | (lsl << 10)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
    }

    pub(super) fn add(&mut self, x: bool, rd: u8, rn: u8, rm: u8) {
        self.addsub(x, false, false, rd, rn, rm, 0);
    }

    pub(super) fn sub(&mut self, x: bool, rd: u8, rn: u8, rm: u8) {
        self.addsub(x, true, false, rd, rn, rm, 0);
    }

    /// ADD or SUB with a zero-extended 12-bit immediate, optionally shifted by
    /// 12. Returns `false` without emitting when `imm` does not fit. Register
    /// 31 names SP in `rn`, and in `rd` unless `s` is set.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_addsub_imm(
        &mut self,
        x: bool,
        sub: bool,
        s: bool,
        rd: u8,
        rn: u8,
        imm: u64,
    ) -> bool {
        let (shift, field) = if imm <= 0xfff {
            (0, imm as u32)
        } else if imm & 0xfff == 0 && imm >> 12 <= 0xfff {
            (1, (imm >> 12) as u32)
        } else {
            return false;
        };
        self.word(
            0x1100_0000
                | (u32::from(x) << 31)
                | (u32::from(sub) << 30)
                | (u32::from(s) << 29)
                | (shift << 22)
                | (field << 10)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
        true
    }

    /// `rd = rn + imm` for any signed immediate. `scratch` receives immediates
    /// without an encoding and may equal `rd` but not `rn`.
    pub(super) fn add_imm(&mut self, x: bool, rd: u8, rn: u8, imm: i64, scratch: u8) {
        let magnitude = imm.unsigned_abs();
        if imm == 0 {
            if rd != rn || !x {
                self.mov(x, rd, rn);
            }
        } else if !self.try_addsub_imm(x, imm < 0, false, rd, rn, magnitude) {
            self.movi(scratch, imm as u64);
            self.add(x, rd, rn, scratch);
        }
    }

    /// ADC or SBC, setting NZCV when `s` is set.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn addsub_carry(&mut self, x: bool, sub: bool, s: bool, rd: u8, rn: u8, rm: u8) {
        self.word(
            0x1a00_0000
                | (u32::from(x) << 31)
                | (u32::from(sub) << 30)
                | (u32::from(s) << 29)
                | (u32::from(rm) << 16)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
    }

    /// `rd = ra + rn * rm`.
    pub(super) fn madd(&mut self, x: bool, rd: u8, rn: u8, rm: u8, ra: u8) {
        self.dp3(x, 0, 0, rd, rn, rm, ra);
    }

    /// `rd = ra - rn * rm`.
    pub(super) fn msub(&mut self, x: bool, rd: u8, rn: u8, rm: u8, ra: u8) {
        self.dp3(x, 0, 1, rd, rn, rm, ra);
    }

    /// 64-bit product of two 32-bit operands.
    pub(super) fn mul_long(&mut self, signed: bool, rd: u8, rn: u8, rm: u8) {
        self.dp3(true, if signed { 1 } else { 5 }, 0, rd, rn, rm, ZR);
    }

    /// Upper 64 bits of a 128-bit product.
    pub(super) fn mul_high(&mut self, signed: bool, rd: u8, rn: u8, rm: u8) {
        self.dp3(true, if signed { 2 } else { 6 }, 0, rd, rn, rm, ZR);
    }

    #[allow(clippy::too_many_arguments)]
    fn dp3(&mut self, x: bool, op31: u32, o0: u32, rd: u8, rn: u8, rm: u8, ra: u8) {
        self.word(
            0x1b00_0000
                | (u32::from(x) << 31)
                | (op31 << 21)
                | (u32::from(rm) << 16)
                | (o0 << 15)
                | (u32::from(ra) << 10)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
    }

    pub(super) fn dp2(&mut self, x: bool, opcode: u32, rd: u8, rn: u8, rm: u8) {
        self.word(
            0x1ac0_0000
                | (u32::from(x) << 31)
                | (u32::from(rm) << 16)
                | (opcode << 10)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
    }

    pub(super) fn dp1(&mut self, x: bool, opcode: u32, rd: u8, rn: u8) {
        self.word(
            0x5ac0_0000
                | (u32::from(x) << 31)
                | (opcode << 10)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
    }

    // ---------------------------------------------------------------------
    // Logic, bit fields and shifts
    // ---------------------------------------------------------------------

    /// Logical operation with a shifted register; `invert` complements it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn logic(
        &mut self,
        x: bool,
        op: Logic,
        invert: bool,
        rd: u8,
        rn: u8,
        rm: u8,
        shift: Shift,
        amount: u32,
    ) {
        self.word(
            0x0a00_0000
                | (u32::from(x) << 31)
                | ((op as u32) << 29)
                | ((shift as u32) << 22)
                | (u32::from(invert) << 21)
                | (u32::from(rm) << 16)
                | (amount << 10)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
    }

    pub(super) fn and(&mut self, x: bool, rd: u8, rn: u8, rm: u8) {
        self.logic(x, Logic::And, false, rd, rn, rm, Shift::Lsl, 0);
    }

    pub(super) fn orr(&mut self, x: bool, rd: u8, rn: u8, rm: u8) {
        self.logic(x, Logic::Orr, false, rd, rn, rm, Shift::Lsl, 0);
    }

    pub(super) fn eor(&mut self, x: bool, rd: u8, rn: u8, rm: u8) {
        self.logic(x, Logic::Eor, false, rd, rn, rm, Shift::Lsl, 0);
    }

    pub(super) fn mvn(&mut self, x: bool, rd: u8, rm: u8) {
        self.logic(x, Logic::Orr, true, rd, ZR, rm, Shift::Lsl, 0);
    }

    /// Set N and Z from a register and clear C and V.
    pub(super) fn tst(&mut self, x: bool, rn: u8) {
        self.logic(x, Logic::Ands, false, ZR, rn, rn, Shift::Lsl, 0);
    }

    /// Logical operation with a bitmask immediate. Returns `false` without
    /// emitting when `imm` has no encoding. Register 31 in `rd` names SP
    /// unless the operation is `Ands`.
    pub(super) fn try_logic_imm(&mut self, x: bool, op: Logic, rd: u8, rn: u8, imm: u64) -> bool {
        let Some((n, immr, imms)) = bitmask_fields(x, imm) else {
            return false;
        };
        self.word(
            0x1200_0000
                | (u32::from(x) << 31)
                | ((op as u32) << 29)
                | (n << 22)
                | (immr << 16)
                | (imms << 10)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
        true
    }

    /// Logical operation with any immediate; `scratch` receives values without
    /// a bitmask encoding and must differ from `rn`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn logic_imm(&mut self, x: bool, op: Logic, rd: u8, rn: u8, imm: u64, scratch: u8) {
        let imm = if x { imm } else { u64::from(imm as u32) };
        if self.try_logic_imm(x, op, rd, rn, imm) {
            return;
        }
        let rm = if imm == 0 {
            ZR
        } else {
            self.movi(scratch, imm);
            scratch
        };
        self.logic(x, op, false, rd, rn, rm, Shift::Lsl, 0);
    }

    fn bitfield(&mut self, x: bool, opc: u32, rd: u8, rn: u8, immr: u32, imms: u32) {
        self.word(
            0x1300_0000
                | (u32::from(x) << 31)
                | (opc << 29)
                | (u32::from(x) << 22)
                | (immr << 16)
                | (imms << 10)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
    }

    pub(super) fn ubfx(&mut self, x: bool, rd: u8, rn: u8, lsb: u32, width: u32) {
        self.bitfield(x, 2, rd, rn, lsb, lsb + width - 1);
    }

    pub(super) fn sbfx(&mut self, x: bool, rd: u8, rn: u8, lsb: u32, width: u32) {
        self.bitfield(x, 0, rd, rn, lsb, lsb + width - 1);
    }

    /// Copy the low `width` bits of `rn` to bit `lsb` of `rd`.
    pub(super) fn bfi(&mut self, x: bool, rd: u8, rn: u8, lsb: u32, width: u32) {
        let size = if x { 64 } else { 32 };
        self.bitfield(x, 1, rd, rn, (size - lsb) % size, width - 1);
    }

    /// Copy `width` bits at `lsb` of `rn` to the low bits of `rd`.
    pub(super) fn bfxil(&mut self, x: bool, rd: u8, rn: u8, lsb: u32, width: u32) {
        self.bitfield(x, 1, rd, rn, lsb, lsb + width - 1);
    }

    pub(super) fn lsl_imm(&mut self, x: bool, rd: u8, rn: u8, amount: u32) {
        let size = if x { 64 } else { 32 };
        if amount == 0 {
            self.mov(x, rd, rn);
        } else {
            self.bitfield(x, 2, rd, rn, size - amount, size - 1 - amount);
        }
    }

    pub(super) fn lsr_imm(&mut self, x: bool, rd: u8, rn: u8, amount: u32) {
        let size = if x { 64 } else { 32 };
        self.bitfield(x, 2, rd, rn, amount, size - 1);
    }

    /// Low `size` bits of the concatenation `rn:rm` shifted right by `lsb`.
    pub(super) fn extr(&mut self, x: bool, rd: u8, rn: u8, rm: u8, lsb: u32) {
        self.word(
            0x1380_0000
                | (u32::from(x) << 31)
                | (u32::from(x) << 22)
                | (u32::from(rm) << 16)
                | (lsb << 10)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
    }

    /// Zero-extend the low `bits` bits of `rn`.
    pub(super) fn zext(&mut self, rd: u8, rn: u8, bits: u32) {
        match bits {
            64 => {
                if rd != rn {
                    self.mov(true, rd, rn);
                }
            }
            32 => self.mov(false, rd, rn),
            _ => self.ubfx(false, rd, rn, 0, bits),
        }
    }

    /// Sign-extend the low `bits` bits of `rn` to 64 bits.
    pub(super) fn sext(&mut self, rd: u8, rn: u8, bits: u32) {
        if bits == 64 {
            if rd != rn {
                self.mov(true, rd, rn);
            }
        } else {
            self.sbfx(true, rd, rn, 0, bits);
        }
    }

    // ---------------------------------------------------------------------
    // Conditions and flags
    // ---------------------------------------------------------------------

    pub(super) fn csel(&mut self, x: bool, rd: u8, rn: u8, rm: u8, condition: u32) {
        self.word(
            0x1a80_0000
                | (u32::from(x) << 31)
                | (u32::from(rm) << 16)
                | (condition << 12)
                | (u32::from(rn) << 5)
                | u32::from(rd),
        );
    }

    /// `rd = condition ? 1 : 0`.
    pub(super) fn cset(&mut self, rd: u8, condition: u32) {
        self.word(0x1a9f_07e0 | ((condition ^ 1) << 12) | u32::from(rd));
    }

    pub(super) fn mrs_nzcv(&mut self, rt: u8) {
        self.word(0xd53b_4200 | u32::from(rt));
    }

    pub(super) fn msr_nzcv(&mut self, rt: u8) {
        self.word(0xd51b_4200 | u32::from(rt));
    }

    pub(super) fn mrs_fpcr(&mut self, rt: u8) {
        self.word(0xd53b_4400 | u32::from(rt));
    }

    pub(super) fn msr_fpcr(&mut self, rt: u8) {
        self.word(0xd51b_4400 | u32::from(rt));
    }

    pub(super) fn mrs_fpsr(&mut self, rt: u8) {
        self.word(0xd53b_4420 | u32::from(rt));
    }

    pub(super) fn msr_fpsr(&mut self, rt: u8) {
        self.word(0xd51b_4420 | u32::from(rt));
    }

    /// Whether FEAT_FLAGM (`CFINV`, `RMIF`) is available on the host.
    pub(super) fn has_flagm(&self) -> bool {
        self.lowerer.flagm_available
    }

    /// Whether FEAT_LSE (`LDADDAL`, `CASAL`, `CASPAL`) is available on the host.
    pub(super) fn has_lse(&self) -> bool {
        self.lowerer.lse_available
    }

    /// Whether FEAT_CRC32 is available on the host.
    pub(super) fn has_crc32(&self) -> bool {
        self.lowerer.crc_available
    }

    /// Complement PSTATE.C. `scratch` is free.
    pub(super) fn cfinv(&mut self, scratch: u8) {
        if self.has_flagm() {
            self.word(0xd500_401f);
        } else {
            self.mrs_nzcv(scratch);
            let encoded = self.try_logic_imm(true, Logic::Eor, scratch, scratch, 1 << 29);
            debug_assert!(encoded);
            self.msr_nzcv(scratch);
        }
    }

    /// Copy bit `source_bit` of `rn` into one PSTATE flag, leaving the other
    /// three unchanged. `flag` is one of [`nzcv_bit`] and `scratch`, which
    /// must differ from `rn`, is free.
    pub(super) fn set_flag(&mut self, flag: u32, rn: u8, source_bit: u32, scratch: u8) {
        // RMIF inserts bit 3, 2, 1 or 0 of the rotated register into N, Z, C, V.
        let position = flag.trailing_zeros();
        if self.has_flagm() {
            let rotate = source_bit.wrapping_sub(position) & 63;
            self.word(0xba00_0400 | (rotate << 15) | (u32::from(rn) << 5) | flag);
            return;
        }
        self.mrs_nzcv(scratch);
        // Rotate the source bit to bit 0, insert it, and rotate back.
        let nzcv_position = 28 + position;
        if source_bit == 0 {
            self.bfi(true, scratch, rn, nzcv_position, 1);
        } else {
            self.extr(true, scratch, scratch, scratch, nzcv_position);
            self.bfxil(true, scratch, rn, source_bit, 1);
            self.extr(true, scratch, scratch, scratch, 64 - nzcv_position);
        }
        self.msr_nzcv(scratch);
    }

    /// Count the set bits of `rn`. Writes V16.
    pub(super) fn popcount(&mut self, rd: u8, rn: u8) {
        self.word(0x9e67_0010 | (u32::from(rn) << 5)); // FMOV D16, Xn
        self.word(0x0e20_5a10); // CNT V16.8B, V16.8B
        self.word(0x0e31_ba10); // ADDV B16, V16.8B
        self.word(0x1e26_0200 | u32::from(rd)); // FMOV Wd, S16
    }

    // ---------------------------------------------------------------------
    // Memory
    // ---------------------------------------------------------------------

    /// Load or store with an unsigned scaled offset. `size` is log2 of the
    /// access size and `offset` a multiple of that size.
    fn ldst(&mut self, size: u32, opc: u32, rt: u8, rn: u8, offset: usize) {
        debug_assert!(offset % (1 << size) == 0 && offset >> size <= 0xfff);
        self.word(
            0x3900_0000
                | (size << 30)
                | (opc << 22)
                | (((offset >> size) as u32) << 10)
                | (u32::from(rn) << 5)
                | u32::from(rt),
        );
    }

    /// Zero-extending load of `1 << size` bytes.
    pub(super) fn ldr(&mut self, size: u32, rt: u8, rn: u8, offset: usize) {
        self.ldst(size, 1, rt, rn, offset);
    }

    /// Load of `1 << size` bytes that sign-extends to 64 bits.
    pub(super) fn ldrs(&mut self, size: u32, rt: u8, rn: u8, offset: usize) {
        if size == 3 {
            self.ldr(size, rt, rn, offset);
        } else {
            self.ldst(size, 2, rt, rn, offset);
        }
    }

    pub(super) fn str(&mut self, size: u32, rt: u8, rn: u8, offset: usize) {
        self.ldst(size, 0, rt, rn, offset);
    }

    /// Whether a load or store of `1 << size` bytes encodes `displacement`,
    /// scaled and unsigned or unscaled with 9 bits.
    pub(super) fn has_displacement(size: u32, displacement: i64) -> bool {
        let scaled = displacement >> size;
        (-0x100..0x100).contains(&displacement)
            || (scaled << size == displacement && (0..0x1000).contains(&scaled))
    }

    /// Load from `[rn + displacement]`, sign-extending to 64 bits when `signed`
    /// is set.
    pub(super) fn ldr_displaced(
        &mut self,
        size: u32,
        signed: bool,
        rt: u8,
        rn: u8,
        displacement: i64,
    ) {
        let opc = if signed && size < 3 { 2 } else { 1 };
        self.ldst_displaced(size, opc, rt, rn, displacement);
    }

    pub(super) fn str_displaced(&mut self, size: u32, rt: u8, rn: u8, displacement: i64) {
        self.ldst_displaced(size, 0, rt, rn, displacement);
    }

    fn ldst_displaced(&mut self, size: u32, opc: u32, rt: u8, rn: u8, displacement: i64) {
        debug_assert!(Self::has_displacement(size, displacement));
        if displacement >= 0 && displacement % (1 << size) == 0 {
            self.ldst(size, opc, rt, rn, displacement as usize);
            return;
        }
        // LDUR and STUR
        self.word(
            0x3800_0000
                | (size << 30)
                | (opc << 22)
                | ((displacement as u32 & 0x1ff) << 12)
                | (u32::from(rn) << 5)
                | u32::from(rt),
        );
    }

    /// Load from `[rn + (rm << shift)]`, sign-extending to 64 bits when `signed`
    /// is set. The shift is 0 or `size`.
    pub(super) fn ldr_index(
        &mut self,
        size: u32,
        signed: bool,
        rt: u8,
        rn: u8,
        (rm, shift): (u8, u32),
    ) {
        let opc = if signed && size < 3 { 2 } else { 1 };
        self.word(
            0x3820_6800
                | (size << 30)
                | (opc << 22)
                | (u32::from(shift != 0) << 12)
                | (u32::from(rm) << 16)
                | (u32::from(rn) << 5)
                | u32::from(rt),
        );
    }

    /// Store `1 << size` bytes to `[rn + (rm << shift)]`. The shift is 0 or
    /// `size`.
    pub(super) fn str_index(&mut self, size: u32, rt: u8, rn: u8, (rm, shift): (u8, u32)) {
        self.word(
            0x3820_6800
                | (size << 30)
                | (u32::from(shift != 0) << 12)
                | (u32::from(rm) << 16)
                | (u32::from(rn) << 5)
                | u32::from(rt),
        );
    }

    /// Load pair of X registers with a signed scaled offset.
    pub(super) fn ldp(&mut self, rt: u8, rt2: u8, rn: u8, offset: usize) {
        self.pair(0xa940_0000, rt, rt2, rn, offset as i32, 3);
    }

    /// Store pair of X registers with a signed scaled offset.
    pub(super) fn stp(&mut self, rt: u8, rt2: u8, rn: u8, offset: usize) {
        self.pair(0xa900_0000, rt, rt2, rn, offset as i32, 3);
    }

    /// Load pair of X registers from an offset that can be negative.
    pub(super) fn ldp_signed(&mut self, rt: u8, rt2: u8, rn: u8, offset: i32) {
        self.pair(0xa940_0000, rt, rt2, rn, offset, 3);
    }

    /// Store pair of X registers at an offset that can be negative.
    pub(super) fn stp_signed(&mut self, rt: u8, rt2: u8, rn: u8, offset: i32) {
        self.pair(0xa900_0000, rt, rt2, rn, offset, 3);
    }

    /// Load pair of Q registers with a signed scaled offset.
    pub(super) fn ldp_q(&mut self, rt: u8, rt2: u8, rn: u8, offset: usize) {
        self.pair(0xad40_0000, rt, rt2, rn, offset as i32, 4);
    }

    /// Store pair of Q registers with a signed scaled offset.
    pub(super) fn stp_q(&mut self, rt: u8, rt2: u8, rn: u8, offset: usize) {
        self.pair(0xad00_0000, rt, rt2, rn, offset as i32, 4);
    }

    fn pair(&mut self, opcode: u32, rt: u8, rt2: u8, rn: u8, offset: i32, scale: u32) {
        let unit = offset >> scale;
        debug_assert!(unit << scale == offset && (-64..64).contains(&unit));
        self.word(
            opcode
                | ((unit as u32 & 0x7f) << 15)
                | (u32::from(rt2) << 10)
                | (u32::from(rn) << 5)
                | u32::from(rt),
        );
    }

    /// Load-acquire RCpc.
    pub(super) fn ldapr(&mut self, size: u32, rt: u8, rn: u8) {
        self.word(0x38bf_c000 | (size << 30) | (u32::from(rn) << 5) | u32::from(rt));
    }

    /// Store-release.
    pub(super) fn stlr(&mut self, size: u32, rt: u8, rn: u8) {
        self.word(0x089f_fc00 | (size << 30) | (u32::from(rn) << 5) | u32::from(rt));
    }

    /// LSE read-modify-write with acquire and release semantics. Like the two
    /// instructions below, it is a loop and a barrier on a host without FEAT_LSE.
    pub(super) fn lse_rmw(
        &mut self,
        size: u32,
        op: LseOp,
        rs: u8,
        rt: u8,
        rn: u8,
    ) -> Result<(), LowerError> {
        self.lowerer.emit_atomic_word(
            0x38e0_0000
                | (size << 30)
                | (u32::from(rs) << 16)
                | ((op as u32) << 12)
                | (u32::from(rn) << 5)
                | u32::from(rt),
        )
    }

    /// `CASAL`: compare with `rs`, store `rt`, return the old value in `rs`.
    pub(super) fn casal(&mut self, size: u32, rs: u8, rt: u8, rn: u8) -> Result<(), LowerError> {
        self.lowerer.emit_atomic_word(
            0x08e0_fc00
                | (size << 30)
                | (u32::from(rs) << 16)
                | (u32::from(rn) << 5)
                | u32::from(rt),
        )
    }

    /// `CASPAL` on the register pairs `rs:rs+1` and `rt:rt+1`.
    pub(super) fn caspal(&mut self, x: bool, rs: u8, rt: u8, rn: u8) -> Result<(), LowerError> {
        debug_assert!(rs % 2 == 0 && rt % 2 == 0);
        self.lowerer.emit_atomic_word(
            0x0860_fc00
                | (u32::from(x) << 30)
                | (u32::from(rs) << 16)
                | (u32::from(rn) << 5)
                | u32::from(rt),
        )
    }

    pub(super) fn dmb_ish(&mut self) {
        self.word(0xd503_3bbf);
    }

    pub(super) fn dmb_ishld(&mut self) {
        self.word(0xd503_39bf);
    }

    pub(super) fn dmb_ishst(&mut self) {
        self.word(0xd503_3abf);
    }

    pub(super) fn yield_hint(&mut self) {
        self.word(0xd503_203f);
    }
}

/// Fields N, immr and imms of a logical immediate. These are repetitions of an
/// element of 2, 4, 8, 16, 32 or 64 bits that is a rotated run of ones.
fn bitmask_fields(x: bool, imm: u64) -> Option<(u32, u32, u32)> {
    let value = if x {
        imm
    } else {
        let low = imm & 0xffff_ffff;
        low | (low << 32)
    };
    if value == 0 || value == u64::MAX {
        return None;
    }
    // The shortest period of the value is the element size.
    let size = (1..=6)
        .map(|shift| 1u32 << shift)
        .find(|size| value.rotate_right(*size) == value)?;
    let mask = u64::MAX >> (64 - size);
    // The run starts at a one above a zero, also across the element boundary.
    let start = (value & !value.rotate_left(1)).trailing_zeros();
    let run = value.rotate_right(start) & mask;
    let ones = run.trailing_ones();
    if run != u64::MAX >> (64 - ones) {
        return None;
    }
    let immr = (size - start) % size;
    // The bits above the run length select the element size.
    let imms = (!(2 * size - 1) & 0x3f) | (ones - 1);
    Some((u32::from(size == 64), immr, imms))
}

/// `o3:opc` field of the LSE read-modify-write class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LseOp {
    Add = 0,
    /// Clears the bits that are set in the operand.
    Clear = 1,
    Eor = 2,
    Set = 3,
    Swap = 8,
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::bitmask_fields;

    /// `DecodeBitMasks` of the Arm Architecture Reference Manual for logical
    /// immediates.
    fn decode(x: bool, (n, immr, imms): (u32, u32, u32)) -> Option<u64> {
        let selector = (n << 6) | (!imms & 0x3f);
        let len = selector.checked_ilog2()?;
        if !(1..=6).contains(&len) || (!x && n == 1) {
            return None;
        }
        let size = 1u32 << len;
        let (run, rotation) = (imms & (size - 1), immr & (size - 1));
        if run == size - 1 {
            return None;
        }
        let ones = (1u64 << (run + 1)) - 1;
        let mask = u64::MAX >> (64 - size);
        let element = if rotation == 0 {
            ones
        } else {
            ((ones >> rotation) | (ones << (size - rotation))) & mask
        };
        let value = (0..64 / size).fold(0, |value, index| value | (element << (index * size)));
        Some(if x { value } else { value & 0xffff_ffff })
    }

    #[test]
    fn logical_immediates_have_the_fields_of_the_architecture() {
        for (x, count) in [(true, 5334), (false, 1302)] {
            let fields = (0..1u32 << 13).map(|bits| (bits >> 12, (bits >> 6) & 0x3f, bits & 0x3f));
            let encodable: HashSet<u64> = fields.filter_map(|fields| decode(x, fields)).collect();
            assert_eq!(encodable.len(), count);
            for &value in &encodable {
                let fields = bitmask_fields(x, value).expect("the value has an encoding");
                assert_eq!(decode(x, fields), Some(value), "{value:#x} {fields:?}");
                // Values with one other bit cover the ones without encoding.
                for bit in 0..if x { 64 } else { 32 } {
                    let other = value ^ (1 << bit);
                    let found = bitmask_fields(x, other).is_some();
                    assert_eq!(found, encodable.contains(&other), "{other:#x}");
                }
            }
            assert_eq!(bitmask_fields(x, 0), None);
            let ones = if x { u64::MAX } else { 0xffff_ffff };
            assert_eq!(bitmask_fields(x, ones), None);
        }
    }
}
