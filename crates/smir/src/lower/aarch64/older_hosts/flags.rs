//! Instructions for the condition flags (FEAT_FlagM).

use super::{Expansion, RD, RM, RN};

const MRS_NZCV: u32 = 0xd53b_4200;
const MSR_NZCV: u32 = 0xd51b_4200;

impl Expansion {
    /// `RMIF`, `SETF8` and `SETF16`, whose operand is in a temporary that the steps
    /// can change.
    pub(super) fn flags(&mut self) -> Option<()> {
        if self.general != 1 << RN {
            return None;
        }
        let is_rotation = self.word & 0xffe0_7c10 == 0xba00_0400;
        let is_test = self.word & 0xffff_bc1f == 0x3a00_080d;
        if is_rotation {
            self.rotate_into_flags()?;
        } else if is_test {
            self.test_small_integer()?;
        } else {
            return None;
        }
        self.writes_flags = true;
        Some(())
    }

    /// An instruction that writes the temporary `rd`, and reads `rn` and `rm`.
    fn on_temporaries(&mut self, opcode: u32, rd: u32, rn: u32, rm: u32) {
        let fields = 1 << RD | 1 << RN | 1 << RM;
        self.emit_general(opcode | rm << RM | rn << RN | rd, fields);
    }

    /// Replace the temporary `rd` by the bits from `low` to `high` of `rn`.
    fn extract_bits(&mut self, rd: u32, rn: u32, low: u32, high: u32) {
        const UBFX: u32 = 0x5300_0000;
        let word = UBFX | low << 16 | high << 10 | rn << RN | rd;
        self.emit_general(word, 1 << RD | 1 << RN);
    }

    fn rotate_into_flags(&mut self) -> Option<()> {
        const EXTR: u32 = 0x93c0_0000;
        const LSL_28: u32 = 0x5304_0c00;
        const MOVZ_UPPER: u32 = 0x52a0_0000;
        const AND: u32 = 0x0a00_0000;
        const EOR: u32 = 0x4a00_0000;
        let &[flags, work, ..] = self.free_general.as_slice() else {
            return None;
        };
        let operand = self.register(RN);
        let (amount, mask) = (self.field(15, 6), self.field(0, 4));
        self.on_temporaries(EXTR | amount << 10, work, operand, operand);
        self.emit_general(LSL_28 | work << RN | work, 1 << RD | 1 << RN);
        self.emit_general(MRS_NZCV | flags, 1 << RD);
        // Exchange the flags that `mask` selects.
        let selected = operand;
        self.on_temporaries(EOR, work, work, flags);
        self.emit_general(MOVZ_UPPER | (mask << 12) << 5 | selected, 1 << RD);
        self.on_temporaries(AND, work, work, selected);
        self.on_temporaries(EOR, flags, flags, work);
        self.emit_general(MSR_NZCV | flags, 1 << RD);
        Some(())
    }

    fn test_small_integer(&mut self) -> Option<()> {
        const AND_CARRY: u32 = 0x1203_0000;
        const EOR_SHIFTED_BY_1: u32 = 0x4a40_0400;
        const ORR: u32 = 0x2a00_0000;
        const CLZ: u32 = 0x5ac0_1000;
        let &[flags, work, ..] = self.free_general.as_slice() else {
            return None;
        };
        let operand = self.register(RN);
        let last = if self.field(14, 1) != 0 { 15 } else { 7 };
        self.emit_general(MRS_NZCV | flags, 1 << RD);
        self.emit_general(AND_CARRY | flags << RN | flags, 1 << RD | 1 << RN);
        // V: the sign differs from the next bit.
        self.on_temporaries(EOR_SHIFTED_BY_1, work, operand, operand);
        self.extract_bits(work, work, last, last);
        self.on_temporaries(ORR | 28 << 10, flags, flags, work);
        // N: the sign.
        self.extract_bits(work, operand, last, last);
        self.on_temporaries(ORR | 31 << 10, flags, flags, work);
        // Z: no bit is set.
        self.extract_bits(work, operand, 0, last);
        self.emit_general(CLZ | work << RN | work, 1 << RD | 1 << RN);
        self.extract_bits(work, work, 5, 5);
        self.on_temporaries(ORR | 30 << 10, flags, flags, work);
        self.emit_general(MSR_NZCV | flags, 1 << RD);
        Some(())
    }
}
