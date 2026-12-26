//! Integer constants in as few instructions as possible.

use super::*;

/// Bits in the immediate of `MOVZ`, `MOVN` and `MOVK`.
const HALFWORD: u32 = 16;

/// A constant as one `MOVZ` or `MOVN` and a `MOVK` for every further halfword.
#[derive(Clone, Copy)]
struct Halfwords {
    value: u64,
    width: OpWidth,
    /// Halfword that the first instruction writes to all other positions: 0 for
    /// `MOVZ` and 0xffff for `MOVN`.
    fill: u64,
}

impl Halfwords {
    fn at(self, position: u32) -> u64 {
        (self.value >> (position * HALFWORD)) & 0xffff
    }

    /// Positions of the halfwords that need an instruction.
    fn positions(self) -> impl Iterator<Item = u32> {
        let positions = 0..self.width.bits() / HALFWORD;
        positions.filter(move |&position| self.at(position) != self.fill)
    }

    fn instructions(self) -> usize {
        self.positions().count().max(1)
    }
}

impl Aarch64Lowerer {
    /// Write `imm` to `dst`. A `W32` constant is the low half of `imm`, and the
    /// upper half of the register becomes zero.
    ///
    /// The choice depends only on the arguments. `MOVZ` is preferred to `MOVN`,
    /// and both are preferred to `ORR` with a bitmask immediate, if the numbers
    /// of instructions are the same.
    pub(super) fn emit_mov_imm(
        &mut self,
        dst: u8,
        imm: i64,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let sf = Self::sf(width)?;
        let value = imm as u64 & width.mask();
        // A write to the W register clears the upper half as well.
        let narrow = sf == 1 && value >> 32 == 0;
        let with_fill = |width, fill| Halfwords { value, width, fill };
        let widths = [Some(width), narrow.then_some(OpWidth::W32)];
        let mut shortest = with_fill(width, 0);
        for width in widths.into_iter().flatten() {
            let inverted = with_fill(width, 0xffff);
            if inverted.instructions() < shortest.instructions() {
                shortest = inverted;
            }
        }

        // In ORR (immediate), destination 31 is SP. A constant that takes several
        // instructions here has both zeros and ones in each width.
        if shortest.instructions() > 1 && dst != 31 {
            for width in widths.into_iter().flatten() {
                if let Some((n, immr, imms)) = Self::rotated_ones(value, width.bits()) {
                    return self.emit_logic_imm(dst, 31, 0b01, n, immr, imms, width);
                }
            }
        }
        self.emit_halfwords(dst, shortest)
    }

    fn emit_halfwords(&mut self, dst: u8, constant: Halfwords) -> Result<(), LowerError> {
        const MOVN: u32 = 0b00;
        const MOVZ: u32 = 0b10;
        const MOVK: u32 = 0b11;

        let sf = Self::sf(constant.width)?;
        let mut emit = |opc: u32, position: u32, halfword: u64| {
            self.emit(
                (sf << 31)
                    | (opc << 29)
                    | (0b100101 << 23)
                    | (position << 21)
                    | ((halfword as u32) << 5)
                    | u32::from(dst),
            );
        };
        let mut positions = constant.positions();
        let first = positions.next().unwrap_or(0);
        if constant.fill == 0 {
            emit(MOVZ, first, constant.at(first));
        } else {
            emit(MOVN, first, constant.at(first) ^ 0xffff);
        }
        for position in positions {
            emit(MOVK, position, constant.at(position));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(dst: u8, imm: i64, width: OpWidth) -> Vec<u32> {
        let mut lowerer = Aarch64Lowerer::new();
        lowerer
            .emit_mov_imm(dst, imm, width)
            .expect("a 32-bit or 64-bit constant");
        let bytes = lowerer.finalize().expect("no relocations");
        let words = bytes.chunks_exact(4);
        words
            .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")))
            .collect()
    }

    /// The value that `MOVZ`, `MOVN`, `MOVK` and `ORR` with the zero register
    /// give to register `dst`, decoded from the fields of the A64 encodings.
    fn execute(dst: u8, words: &[u32]) -> u64 {
        let mut value = 0xdead_beef_dead_beef_u64;
        for &word in words {
            assert_eq!(word & 0x1f, u32::from(dst), "{word:#010x}: destination");
            let bits = if word >> 31 == 1 { 64 } else { 32 };
            let mask = u64::MAX >> (64 - bits);
            let shift = (word >> 21 & 3) * 16;
            let halfword = u64::from(word >> 5 & 0xffff);
            assert!(shift < bits, "{word:#010x}: shift");
            value = match word >> 23 & 0xff {
                0b00100101 => !(halfword << shift) & mask,
                0b10100101 => halfword << shift,
                0b11100101 => (value & !(0xffff << shift) | halfword << shift) & mask,
                0b01100100 => {
                    assert_eq!(word >> 5 & 0x1f, 31, "{word:#010x}: source");
                    bitmask(word) & mask
                }
                _ => panic!("{word:#010x}: unexpected instruction"),
            };
        }
        value
    }

    /// `DecodeBitMasks` of the Arm ARM, without the checks for reserved values.
    fn bitmask(word: u32) -> u64 {
        let (n, immr, imms) = (word >> 22 & 1, word >> 16 & 0x3f, word >> 10 & 0x3f);
        let length = (n << 6 | !imms & 0x3f).ilog2();
        let element_bits = 1_u32 << length;
        let levels = element_bits - 1;
        let ones = (imms & levels) + 1;
        let element = u64::MAX >> (64 - ones);
        let mut value = 0;
        for start in (0..64).step_by(element_bits as usize) {
            for bit in 0..element_bits {
                let position = (bit + element_bits - (immr & levels)) % element_bits;
                value |= (element >> bit & 1) << (start + position);
            }
        }
        value
    }

    fn values() -> Vec<u64> {
        let halfwords = [0, 1, 0x1234, 0x5555, 0x8000, 0xfffe, 0xffff];
        let mut values = Vec::new();
        for a in halfwords {
            for b in halfwords {
                for c in halfwords {
                    for d in halfwords {
                        values.push(a << 48 | b << 32 | c << 16 | d);
                    }
                }
            }
        }
        for ones in 1..64 {
            for rotation in 0..64 {
                values.push((u64::MAX >> (64 - ones)).rotate_left(rotation));
            }
        }
        values
    }

    #[test]
    fn every_constant_is_loaded_exactly() {
        for value in values() {
            for (width, longest) in [(OpWidth::W32, 2), (OpWidth::W64, 4)] {
                for dst in [0, 30, 31] {
                    let words = words(dst, value as i64, width);
                    assert_eq!(
                        execute(dst, &words),
                        value & width.mask(),
                        "{value:#x} {width:?}: {words:#010x?}"
                    );
                    assert!(words.len() <= longest, "{value:#x} {width:?}");
                }
            }
        }
    }

    #[test]
    fn constants_take_few_instructions() {
        // Words from LLVM MC for the mnemonics in the comments.
        let cases = [
            (0, OpWidth::W64, vec![0xd280_0000]),           // movz x0, #0
            (0x1234, OpWidth::W64, vec![0xd282_4680]),      // movz x0, #0x1234
            (0x1_0000, OpWidth::W64, vec![0xd2a0_0020]),    // movz x0, #1, lsl #16
            (-1, OpWidth::W64, vec![0x9280_0000]),          // movn x0, #0
            (-2, OpWidth::W64, vec![0x9280_0020]),          // movn x0, #1
            (-1, OpWidth::W32, vec![0x1280_0000]),          // movn w0, #0
            (0xffff_fffe, OpWidth::W64, vec![0x1280_0020]), // movn w0, #1
            // orr x0, xzr, #0x0101010101010101
            (0x0101_0101_0101_0101, OpWidth::W64, vec![0xb200_c3e0]),
            // orr w0, wzr, #0xff00ff00
            (0xff00_ff00, OpWidth::W64, vec![0x3208_9fe0]),
            // movn x0, #0x1233; movk x0, #0x5678, lsl #32
            (
                0xffff_5678_ffff_edcc_u64 as i64,
                OpWidth::W64,
                vec![0x9282_4660, 0xf2ca_cf00],
            ),
        ];
        for (value, width, expected) in cases {
            assert_eq!(words(0, value, width), expected, "{value:#x} {width:?}");
        }
        // The destination of ORR would be SP.
        assert_eq!(words(31, 0x0101_0101_0101_0101, OpWidth::W64).len(), 4);
    }
}
