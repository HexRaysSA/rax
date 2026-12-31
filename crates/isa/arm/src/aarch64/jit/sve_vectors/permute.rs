//! Instructions of major opcode 0x05, which move elements and immediates.

use super::builder::*;
use super::*;
use crate::aarch64::execute::math::{decode_bitmasks, vfp_expand_imm};
use rax_smir::ir::types::{ArchReg, ArmReg, VReg};

/// `TBL` with one table register.
const TBL: u32 = 0x4e00_0000;
/// `TBL` with two table registers.
const TBL_PAIR: u32 = 0x4e00_2000;
/// `TBX` with one table register.
const TBX: u32 = 0x4e00_1000;
const SP: VReg = VReg::Arch(ArchReg::Arm(ArmReg::Sp));

/// Where `LAST` and `CLAST` put the element that they find.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LastElement {
    Scalar,
    General,
    AllElements,
}

impl Builder {
    pub(super) fn permutation(&mut self) -> Option<()> {
        let size = self.size();
        let (zd, zn, zm) = (self.zd(), self.zn(), self.zm());
        if self.field(20, 2) == 0 {
            return self.logical_immediate();
        }
        if self.field(20, 2) == 0b01 {
            return self.predicated_immediate(size);
        }
        if self.field(21, 1) == 0 {
            return None;
        }
        match self.field(13, 3) {
            0b001 => match self.field(10, 3) {
                0b010 => self.table(size, TBL_PAIR),
                0b011 => self.table(size, TBX),
                0b100 => self.table(size, TBL),
                0b110 => return self.unpredicated_permutation(size),
                _ => return None,
            },
            0b100 => return self.predicated_permutation(size),
            0b101 => match self.zm() {
                0b00000 | 0b00001 => self.last_element(size, zm, LastElement::General, false),
                0b01000 => {
                    self.fetch(G0, zn, SP);
                    let copies = self.duplicate_general(size, G0);
                    self.merge(size, copies);
                }
                0b10000 | 0b10001 => self.last_element(size, zm, LastElement::General, true),
                _ => return None,
            },
            // SEL.
            0b110 | 0b111 => {
                let mask = self.mask_of(self.field(10, 4), size);
                self.three(BSL, mask, zn, zm);
                self.copy(zd, mask);
            }
            _ => return None,
        }
        Some(())
    }

    /// `ORR`, `EOR` and `AND` with an immediate, and `DUPM`.
    fn logical_immediate(&mut self) -> Option<()> {
        if self.field(18, 2) != 0 {
            return None;
        }
        let zd = self.zd();
        let (n, immr, imms) = (self.field(17, 1), self.field(11, 6), self.field(5, 6));
        let (mask, _) = decode_bitmasks(n != 0, imms, immr, true, 64).ok()?;
        let opcode = match self.size() {
            0b00 => ORR,
            0b01 => EOR,
            0b10 => AND,
            _ => {
                self.constant_in(zd, splat(3, mask));
                return Some(());
            }
        };
        let constant = self.constant(splat(3, mask));
        self.three(opcode, zd, zd, constant);
        Some(())
    }

    /// `CPY` and `FCPY` with an immediate.
    fn predicated_immediate(&mut self, size: u32) -> Option<()> {
        let immediate = self.field(5, 8);
        let value = match self.field(13, 3) {
            0b000 | 0b010 => immediate as u8 as i8 as i64 as u64,
            0b001 | 0b011 => (i64::from(immediate as u8 as i8) << 8) as u64,
            0b110 if size != 0 => vfp_expand_imm(immediate as u8, 1 << size),
            _ => return None,
        };
        let merges = self.field(14, 1) != 0;
        let zd = self.zd();
        let mask = self.mask_of(self.field(16, 4), size);
        let constant = self.constant(splat(size, value));
        if merges {
            self.merge_with(constant, mask);
        } else {
            self.three(AND, zd, constant, mask);
        }
        Some(())
    }

    /// `TBL` and `TBX`.
    fn table(&mut self, size: u32, opcode: u32) {
        let (zd, zn, zm) = (self.zd(), self.zn(), self.zm());
        let registers = if opcode == TBL_PAIR { 2 } else { 1 };
        if registers == 2 {
            self.reads((zn + 1) & 31);
        }
        let indexes = if size == 0 {
            zm
        } else {
            self.byte_indexes(size, 16 * registers, zm)
        };
        self.three(opcode, zd, zn, indexes);
    }

    /// The indexes of the bytes of the elements that the elements of `zm` are
    /// the indexes of, in a table of `bytes` bytes.
    fn byte_indexes(&mut self, size: u32, bytes: u32, zm: u32) -> u32 {
        const MUL: u32 = 0x4e20_9c00;
        // An index beyond the table has to give bytes beyond it.
        let limit = self.constant(splat(size, u64::from(bytes >> size)));
        let indexes = self.extremum(size, true, false, zm, limit);
        // The index of the first byte in all bytes of the element.
        if size == 3 {
            self.shift_left(SHL, 3, indexes, indexes, 3);
            for size in 0..3 {
                self.three(TRN1 | size << 22, indexes, indexes, indexes);
            }
        } else {
            let factor = splat(0, 1 << size) as u64;
            let factor = self.constant(splat(size, factor));
            self.three(MUL | size << 22, indexes, indexes, factor);
        }
        let positions = self.constant(splat(size, 0x0706_0504_0302_0100));
        self.three(ADD, indexes, indexes, positions);
        indexes
    }

    /// Bits [15:10] = 0b001110.
    fn unpredicated_permutation(&mut self, size: u32) -> Option<()> {
        const SSHLL: u32 = 0x0f00_a400;
        const UPPER: u32 = 1 << 30;
        let (zd, zn) = (self.zd(), self.zn());
        match self.zm() {
            // DUP of a general-purpose register or SP.
            0b00000 => {
                self.fetch(G0, zn, SP);
                let copies = self.duplicate_general(size, G0);
                self.copy(zd, copies);
            }
            // INSR.
            0b00100 => {
                self.fetch(G0, zn, VReg::Imm(0));
                self.extract(zd, zd, zd, 16 - (1 << size));
                self.general_to_element(size, zd, 0, G0);
            }
            0b10100 => {
                self.extract(zd, zd, zd, 16 - (1 << size));
                // The lowest element of Zdn is in the next one now.
                let from = u32::from(zn == zd);
                self.insert(size, zd, 0, zn, from);
            }
            // SUNPKLO, SUNPKHI, UUNPKLO and UUNPKHI.
            operation @ 0b10000..=0b10011 => {
                let upper = if operation & 1 != 0 { UPPER } else { 0 };
                let opcode = SSHLL | upper | (operation & 2) << 28;
                self.shift_left(opcode, size.checked_sub(1)?, zd, zn, 0);
            }
            // REV.
            0b11000 => {
                const REV64: u32 = 0x4e20_0800;
                if size == 3 {
                    self.extract(zd, zn, zn, 8);
                } else {
                    let reversed = self.unary(REV64 | size << 22, zn);
                    self.extract(zd, reversed, reversed, 8);
                }
            }
            _ => return None,
        }
        Some(())
    }

    /// Bits [15:13] = 0b100.
    fn predicated_permutation(&mut self, size: u32) -> Option<()> {
        const RBIT: u32 = 0x6e60_5800;
        const REV16: u32 = 0x4e20_1800;
        const REV32: u32 = 0x6e20_0800;
        const REV64: u32 = 0x4e20_0800;
        let zn = self.zn();
        let operation = self.zm();
        let result = match operation {
            // CPY of a scalar.
            0b00000 => self.duplicate(size, zn, 0),
            0b00010 | 0b00011 => {
                self.last_element(size, operation, LastElement::Scalar, false);
                return Some(());
            }
            // REVB, REVH and REVW.
            0b00100..=0b00110 => {
                let part = operation & 3;
                let reverse = [REV16, REV32, REV64][size.checked_sub(1)? as usize];
                self.unary(reverse | part << 22, zn)
            }
            0b00111 => {
                let bits = self.unary(RBIT, zn);
                if size != 0 {
                    let reverse = [REV16, REV32, REV64][size as usize - 1];
                    self.two(reverse, bits, bits);
                }
                bits
            }
            0b00001 if size >= 2 => {
                self.compact(size);
                return Some(());
            }
            // REVD. The first bit of the predicate decides about the whole vector.
            0b01110 if size == 0 => {
                let result = self.temporary();
                self.extract(result, zn, zn, 8);
                self.load_predicate(G0, self.pg());
                let active = self.duplicate_general(3, G0);
                let first = self.constant(splat(3, 1));
                self.three(CMTST | 3 << 22, active, active, first);
                self.merge_with(result, active);
                return Some(());
            }
            0b01000 | 0b01001 => {
                self.last_element(size, operation, LastElement::AllElements, true);
                return Some(());
            }
            // SPLICE of Zdn and Zm, or of two registers after each other.
            0b01100 => {
                self.splice(size, self.zd(), zn);
                return Some(());
            }
            0b01101 => {
                self.splice(size, zn, (zn + 1) & 31);
                return Some(());
            }
            0b01010 | 0b01011 => {
                self.last_element(size, operation, LastElement::Scalar, true);
                return Some(());
            }
            _ => return None,
        };
        self.merge(size, result);
        Some(())
    }

    /// `COMPACT`: move the active words or doublewords to the lowest elements.
    fn compact(&mut self, size: u32) {
        const TBZ: u32 = 0x3600_0000;
        const SKIP_ONE: u32 = 2 << 5;
        let zn = self.zn();
        let result = self.constant(0);
        let element = self.temporary();
        self.load_predicate(G0, self.pg());
        for index in (0..16 >> size).rev() {
            // Shift each active element in, from the last one on.
            self.element_to_scalar(size, element, zn, index);
            self.extract(element, element, element, 1 << size);
            let active = index << size;
            self.general(TBZ | active << 19 | SKIP_ONE | G0, RD);
            self.extract(result, element, result, 16 - (1 << size));
        }
        self.copy(self.zd(), result);
    }

    /// `SPLICE`: the elements of `first` from the first to the last active one,
    /// and then the lowest ones of `second`.
    fn splice(&mut self, size: u32, first: u32, second: u32) {
        const RBIT: u32 = 0x5ac0_0000;
        const CLZ: u32 = 0x5ac0_1000;
        const SUB_GENERAL: u32 = 0x4b00_0000;
        const SMAX_BYTES: u32 = 0x4e20_6400;
        self.load_predicate(G0, self.pg());
        self.keep_element_bits(size, G0);
        self.general(RBIT | G0 << 5 | G1, RD | RN);
        self.general(CLZ | G1 << 5 | G1, RD | RN);
        self.general(CLZ | G0 << 5 | G0, RD | RN);
        let start = self.duplicate_general(0, G1);
        // The length is 32 - CLZ + size - 1 - start, or negative without an
        // active element.
        self.immediate(G2, 31 + (1 << size));
        self.general_binary(SUB_GENERAL, G0, G2, G0);
        self.general_binary(SUB_GENERAL, G0, G0, G1);
        let length = self.duplicate_general(0, G0);
        let zero = self.constant(0);
        self.three(SMAX_BYTES, length, length, zero);

        // Indexes beyond the table give 0.
        let positions = self.constant(elements(0, u64::from));
        let rest = self.binary(SUB, positions, length);
        self.three(ADD, start, start, positions);
        self.three(TBL, start, first, start);
        self.three(CMGT, length, length, positions);
        self.three(AND, start, start, length);
        self.three(TBL, rest, second, rest);
        self.three(ORR, self.zd(), start, rest);
    }

    /// Copy the last active element, if bit 0 of `operation` is set, or else the
    /// one after it. Without an active element, that is the last or the first
    /// one, but a `conditional` instruction keeps its operand Zdn or Rdn.
    fn last_element(
        &mut self,
        size: u32,
        operation: u32,
        destination: LastElement,
        conditional: bool,
    ) {
        const CLZ: u32 = 0x5ac0_1000;
        const SUB_GENERAL: u32 = 0x4b00_0000;
        const AND_GENERAL: u32 = 0x0a00_0000;
        let (zd, zn) = (self.zd(), self.zn());
        let bytes = 1_u32 << size;
        let last = operation & 1 != 0;
        self.load_predicate(G0, self.pg());
        self.keep_element_bits(size, G0);
        let any = conditional.then(|| {
            let active = self.duplicate_general(3, G0);
            self.three(CMTST | 3 << 22, active, active, active);
            active
        });

        // The offset of the element is 31 - CLZ for the last active one. Without
        // an active element, that is -1, whose upper bits are those of the last
        // element. Adding the size gives an offset of 0 then.
        let highest = 31 + if last { 0 } else { bytes };
        self.general(CLZ | G0 << 5 | G0, RD | RN);
        self.immediate(G1, i64::from(highest));
        self.general_binary(SUB_GENERAL, G0, G1, G0);
        self.immediate(G1, i64::from(16 - bytes));
        self.general_binary(AND_GENERAL, G0, G0, G1);

        // The indexes of the other bytes are beyond the table, which gives 0.
        let indexes = self.duplicate_general(0, G0);
        let everywhere = destination == LastElement::AllElements;
        let positions = self.constant(elements(0, |byte| {
            if everywhere || byte < bytes {
                u64::from(byte % bytes)
            } else {
                0x80
            }
        }));
        self.three(ADD, indexes, indexes, positions);
        let element = indexes;
        self.three(TBL, element, zn, indexes);

        match (destination, any) {
            (LastElement::AllElements, Some(any)) => self.merge_with(element, any),
            (LastElement::AllElements, None) => self.copy(zd, element),
            (LastElement::Scalar, None) => self.copy(zd, element),
            (LastElement::Scalar, Some(any)) => {
                let kept = self.temporary();
                self.element_to_scalar(size, kept, zd, 0);
                self.three(BSL, any, element, kept);
                self.copy(zd, any);
            }
            (LastElement::General, any) => {
                let mut result = element;
                if let Some(any) = any {
                    self.fetch(G0, zd, VReg::Imm(0));
                    let kept = self.temporary();
                    self.general_to_vector(true, kept, G0);
                    self.element_to_scalar(size, kept, kept, 0);
                    self.three(BSL, any, element, kept);
                    result = any;
                }
                self.vector_to_general(true, G0, result);
                self.deliver(G0, zd);
            }
        }
    }
}
