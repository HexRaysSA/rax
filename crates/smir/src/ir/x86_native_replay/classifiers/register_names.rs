//! Instructions that name R24 to R31 instead of R8 to R15.
//!
//! The payload of REX2 has the four bits of REX, and one more for each of the three
//! registers (Intel APX specification, section 3.1.2.1). That bit adds 16 to the
//! number, so the encoding changes nowhere else.

use super::X86InstructionBytes;
use super::canonical::legacy_prefix_len;

/// Bit of the payload that selects map 0F.
const MAP_0F: u8 = 0x80;

impl X86InstructionBytes {
    /// The same instruction of 64-bit code with register `n + 16` in place of each
    /// register `n` from R8 to R15 whose bit `n - 8` is set in `moved`.
    ///
    /// The instruction has to have general registers only. `None` if its encoding cannot
    /// name the new registers: with a prefix for vectors, in the maps 0F38 and 0F3A, or
    /// if it is too long.
    pub fn with_registers_above_r15(&self, moved: u8) -> Option<Self> {
        let bytes = self.as_slice();
        // A LOCK prefix stays in front of REX2 like all others.
        let mut prefixes = 0;
        while let Some(length) = legacy_prefix_len(&bytes[prefixes..]) {
            prefixes += length;
            if bytes.get(prefixes) != Some(&0xF0) {
                break;
            }
            prefixes += 1;
        }
        let (prefixes, code) = bytes.split_at(prefixes);
        let (rex, code) = match code.split_first()? {
            (&rex @ 0x40..=0x4F, code) => (rex & 0x0F, code),
            // EVEX, XOP, VEX and REX2.
            (0x62 | 0x8F | 0xC4 | 0xC5 | 0xD5, _) => return None,
            // None of the registers has a number above 7.
            _ => return Some(*self),
        };
        let (map, code) = match code {
            [0x0F, 0x38 | 0x3A | 0x0F, ..] => return None,
            [0x0F, code @ ..] => (MAP_0F, code),
            code => (0, code),
        };
        let is_moved = |bit: u8, number: u8| {
            let is_extended = rex >> bit & 1 != 0;
            is_extended && moved >> (number & 7) & 1 != 0
        };
        let opcode = *code.first()?;
        let names_register = if map != 0 {
            matches!(opcode, 0xC8..=0xCF)
        } else {
            matches!(opcode, 0x50..=0x5F | 0x90..=0x97 | 0xB0..=0xBF)
        };
        let [reg, index, base] = if names_register {
            [false, false, is_moved(0, opcode)]
        } else {
            let modrm = code.get(1).copied().unwrap_or(0);
            let has_sib = modrm < 0xC0 && modrm & 7 == 4;
            let sib = if has_sib { *code.get(2)? } else { modrm };
            let index = has_sib && is_moved(1, sib >> 3);
            [is_moved(2, modrm >> 3), index, is_moved(0, sib)]
        };
        let above = u8::from(reg) << 2 | u8::from(index) << 1 | u8::from(base);
        if above == 0 {
            return Some(*self);
        }
        let mut image = prefixes.to_vec();
        image.extend([0xD5, map | above << 4 | rex]);
        image.extend(code);
        Self::with_guest_len(&image, self.guest_len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_registers_in_the_mask_move() {
        let all = u8::MAX;
        let r12 = 1 << 4;
        let cases: [(&[u8], u8, Option<&[u8]>); 16] = [
            // mov rax, r12 becomes mov rax, r28.
            (&[0x4C, 0x89, 0xE0], r12, Some(&[0xD5, 0x4C, 0x89, 0xE0])),
            (&[0x4C, 0x89, 0xE0], !r12, Some(&[0x4C, 0x89, 0xE0])),
            // mov r12, [r13 + r12*2 + 8]
            (
                &[0x4F, 0x8B, 0x64, 0x65, 8],
                r12,
                Some(&[0xD5, 0x6F, 0x8B, 0x64, 0x65, 8]),
            ),
            (
                &[0x4F, 0x8B, 0x64, 0x65, 8],
                all,
                Some(&[0xD5, 0x7F, 0x8B, 0x64, 0x65, 8]),
            ),
            // movzx r12d, byte [r12]
            (
                &[0x45, 0x0F, 0xB6, 0x24, 0x24],
                r12,
                Some(&[0xD5, 0xD5, 0xB6, 0x24, 0x24]),
            ),
            // push r12, bswap r12 and mov r12d, 1
            (&[0x41, 0x54], r12, Some(&[0xD5, 0x11, 0x54])),
            (&[0x49, 0x0F, 0xCC], r12, Some(&[0xD5, 0x99, 0xCC])),
            (
                &[0x41, 0xBC, 1, 0, 0, 0],
                r12,
                Some(&[0xD5, 0x11, 0xBC, 1, 0, 0, 0]),
            ),
            // lock add [r12], ax
            (
                &[0x66, 0xF0, 0x41, 0x01, 0x04, 0x24],
                r12,
                Some(&[0x66, 0xF0, 0xD5, 0x11, 0x01, 0x04, 0x24]),
            ),
            // Without such a register: mov [rsp + 8], rax, je, and add eax, 1.
            (
                &[0x48, 0x89, 0x44, 0x24, 8],
                all,
                Some(&[0x48, 0x89, 0x44, 0x24, 8]),
            ),
            (
                &[0x0F, 0x84, 0, 0, 0, 0],
                all,
                Some(&[0x0F, 0x84, 0, 0, 0, 0]),
            ),
            (&[0x83, 0xC0, 1], all, Some(&[0x83, 0xC0, 1])),
            // movbe r12, [rax], andn r12, r12, r12, vaddps xmm8, xmm8, xmm8 and
            // mov r28, r12
            (&[0x4C, 0x0F, 0x38, 0xF0, 0x20], r12, None),
            (&[0xC4, 0x42, 0x98, 0xF2, 0xE4], r12, None),
            (&[0xC4, 0x41, 0x38, 0x58, 0xC0], r12, None),
            (&[0xD5, 0x5C, 0x89, 0xE4], r12, None),
        ];
        for (encoding, moved, expected) in cases {
            let instruction = X86InstructionBytes::new(encoding).unwrap();
            let renamed = instruction.with_registers_above_r15(moved);
            let found = renamed.as_ref().map(X86InstructionBytes::as_slice);
            assert_eq!(found, expected, "{encoding:02X?} {moved:08b}");
            if let Some(renamed) = renamed {
                assert_eq!(renamed.guest_len(), encoding.len(), "{encoding:02X?}");
            }
        }
    }

    #[test]
    fn an_instruction_keeps_its_limit_of_15_bytes() {
        // mov qword [gs:r12 + r12 + disp32], imm32 with prefixes
        let encoding = [
            0x65, 0x67, 0x66, 0x4B, 0xC7, 0x84, 0x24, 1, 2, 3, 4, 5, 6, 7, 8,
        ];
        let instruction = X86InstructionBytes::new(&encoding).unwrap();
        assert_eq!(instruction.with_registers_above_r15(u8::MAX), None);
    }
}
