//! One form for the SIMD instructions of every processor mode.

use super::X86InstructionBytes;
use super::evex_memory::vector_legacy_prefix_len;
use crate::ir::X86LiftMode;
use rax_model_x86_64::simd::operand_size::w_sizes_general_operand;

/// Longest canonical image. A base without a displacement can gain one byte.
const MAX_IMAGE: usize = 16;

/// Whether F2 and F3 select an SSE instruction for this opcode in map 0F. They
/// take precedence over 66 then, as in the direct decoder; the Intel SDM
/// reserves the combination (Vol. 2 §2.1.1). The SSE4A instructions with the
/// opcodes 2B, 78 and 79 do not accept a 66 next to F2 or F3.
pub(crate) fn x86_repeat_prefix_selects_sse(opcode: u8) -> bool {
    matches!(
        opcode,
        0x10..=0x17
            | 0x28..=0x2A
            | 0x2C..=0x2F
            | 0x50..=0x77
            | 0x7A..=0x7F
            | 0xC2
            | 0xC4..=0xC6
            | 0xD0..=0xFE
    )
}

impl X86InstructionBytes {
    /// Rewrite a SIMD instruction of `mode` so that the classifiers, which read
    /// the forms of 64-bit code, recognize it. The result differs from the
    /// source in the bytes that no register, operation or immediate depends
    /// on:
    ///
    /// - An MMX or SSE instruction with REX2 gets the prefix REX if it does not
    ///   name one of the general registers R16 to R31. Such a register in an
    ///   address becomes `[RBX]`.
    /// - A legacy SSE instruction that F2 or F3 selects loses the prefix 66.
    /// - Outside 64-bit mode, the W bit of a VEX or EVEX instruction with a
    ///   general register operand becomes 0. The operand has 32 bits for both
    ///   values there, but not on the host.
    /// - A VEX instruction with register operands loses its segment-override
    ///   and address size prefixes. Neither has an effect there.
    /// - A 16-bit memory operand becomes `[EBX]`, or `[EBP+0]` if its default
    ///   segment is SS. The address itself comes from the lifted operations.
    /// - Outside 64-bit mode, the register extensions of a VEX or EVEX
    ///   instruction that have no effect there select the registers 0 to 7.
    /// - A gather or scatter with 32-bit addresses gets the prefix 67 outside
    ///   64-bit mode.
    ///
    /// `None` leaves the instruction as it is.
    pub fn simd_canonical(&self, mode: X86LiftMode) -> Option<Self> {
        let steps = [
            Self::without_rex2,
            Self::without_ignored_operand_size,
            Self::without_ignored_w,
            Self::without_ignored_extensions,
            Self::with_canonical_address,
            Self::with_canonical_vsib,
        ];
        let mut canonical = None;
        for step in steps {
            canonical = step(canonical.as_ref().unwrap_or(self), mode).or(canonical);
        }
        canonical
    }

    fn without_rex2(&self, mode: X86LiftMode) -> Option<Self> {
        if mode != X86LiftMode::Mode64 {
            return None;
        }
        let form = self.rex2_form()?;
        (form.reg | form.rm == 0).then_some(form.rex)
    }

    fn without_ignored_operand_size(&self, mode: X86LiftMode) -> Option<Self> {
        let bytes = self.as_slice();
        let (prefixes, code) = bytes.split_at(legacy_prefix_len(bytes)?);
        let opcode = match *code {
            [0xD5, 0x80..=0xFF, opcode, ..] | [0x40..=0x4F, 0x0F, opcode, ..]
                if mode == X86LiftMode::Mode64 =>
            {
                opcode
            }
            [0x0F, opcode, ..] => opcode,
            _ => return None,
        };
        if !prefixes.contains(&0x66)
            || !prefixes.iter().any(|prefix| matches!(prefix, 0xF2 | 0xF3))
            || !x86_repeat_prefix_selects_sse(opcode)
        {
            return None;
        }
        let kept = prefixes.iter().filter(|&&prefix| prefix != 0x66);
        let image: Vec<u8> = kept.chain(code).copied().collect();
        Self::with_guest_len(&image, self.guest_len)
    }

    fn without_ignored_w(&self, mode: X86LiftMode) -> Option<Self> {
        if mode == X86LiftMode::Mode64 {
            return None;
        }
        let bytes = self.as_slice();
        let start = bytes
            .iter()
            .position(|byte| !matches!(byte, 0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x67))?;
        // Other values of the first payload byte make the instructions LES and
        // BOUND.
        let (map, payload, opcode) = match bytes[start..] {
            [0xC4, first, payload, opcode, ..] if first >= 0xC0 => (first & 0x1F, payload, opcode),
            [0x62, first, payload, _, opcode, ..] if first >= 0xC0 => (first & 7, payload, opcode),
            _ => return None,
        };
        if payload & 0x80 == 0 || !w_sizes_general_operand(map, payload & 3, opcode) {
            return None;
        }
        let mut narrowed = *self;
        narrowed.bytes[start + 2] = payload & 0x7F;
        Some(narrowed)
    }

    fn with_canonical_vsib(&self, mode: X86LiftMode) -> Option<Self> {
        let bytes = self.as_slice();
        let start = vector_legacy_prefix_len(bytes);
        // The prefix has the same meaning in 16-bit code and in 64-bit code. In
        // 32-bit code it selects 16-bit addresses, which are reserved here.
        if mode != X86LiftMode::Mode32 || bytes[..start].contains(&0x67) {
            return None;
        }
        let (map, payload, opcode) = match bytes[start..] {
            [0xC4, first, payload, opcode, ..] if first >= 0xC0 => (first & 0x1F, payload, opcode),
            [0x62, first, payload, _, opcode, ..] if first >= 0xC0 => {
                (first & 0x0F, payload, opcode)
            }
            _ => return None,
        };
        if map != 2 || payload & 3 != 1 || !matches!(opcode, 0x90..=0x93 | 0xA0..=0xA3) {
            return None;
        }

        let mut image = [0u8; MAX_IMAGE];
        image[0] = 0x67;
        let end = bytes.len() + 1;
        image.get_mut(1..end)?.copy_from_slice(bytes);
        Self::with_guest_len(&image[..end], self.guest_len)
    }

    /// The ignored bits are VEX.B and the highest bits of VEX.vvvv and of an
    /// immediate register selector, or EVEX.B, EVEX.R' and the highest bit of
    /// EVEX.vvvv (Intel SDM Vol. 2, 2.3.5 and Table 2-41).
    fn without_ignored_extensions(&self, mode: X86LiftMode) -> Option<Self> {
        if mode == X86LiftMode::Mode64 {
            return None;
        }
        let start = vector_legacy_prefix_len(self.as_slice());
        let mut canonical = *self;
        match canonical.bytes[start..usize::from(self.len)] {
            [
                0xC4,
                ref mut first,
                ref mut payload,
                opcode,
                ..,
                ref mut last,
            ] if *first >= 0xC0 => {
                *first |= 0x20;
                *payload |= 0x40;
                // VBLENDVPS, VBLENDVPD and VPBLENDVB.
                if *first & 0x1F == 3 && matches!(opcode, 0x4A..=0x4C) {
                    *last &= 0x7F;
                }
            }
            [0x62, ref mut first, ref mut payload, ..] if *first >= 0xC0 => {
                *first |= 0x30;
                *payload |= 0x40;
            }
            _ => return None,
        }
        (canonical != *self).then_some(canonical)
    }

    fn with_canonical_address(&self, mode: X86LiftMode) -> Option<Self> {
        let bytes = self.as_slice();
        let mut length = 0;
        let mut address_prefix = false;
        let mut other_prefix = false;
        while let Some(&byte) = bytes.get(length) {
            match byte {
                0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 => {}
                0x67 => address_prefix = true,
                0x66 | 0xF0 | 0xF2 | 0xF3 => other_prefix = true,
                _ => break,
            }
            length += 1;
        }
        let (prefixes, code) = bytes.split_at(length);
        let is_vex = match *code {
            // Outside 64-bit mode, C4 and C5 with a memory operand are LES
            // and LDS.
            [0xC4 | 0xC5, next, ..] => mode == X86LiftMode::Mode64 || next >= 0xC0,
            _ => false,
        };
        let modrm = if is_vex {
            if other_prefix {
                return None;
            }
            vex_modrm(code)?
        } else {
            legacy_simd_modrm(code)?
        };
        if *code.get(modrm)? >= 0xC0 {
            // Legacy register forms have their own canonicalization.
            return (is_vex && length != 0).then(|| Self::with_guest_len(code, self.guest_len))?;
        }
        let narrow = match mode {
            X86LiftMode::Mode16 => !address_prefix,
            X86LiftMode::Mode32 => address_prefix,
            X86LiftMode::Mode64 => false,
        };
        if !narrow {
            return None;
        }

        let mode = code[modrm] >> 6;
        let base = code[modrm] & 7;
        let displacement = match (mode, base) {
            (0, 6) | (2, _) => 2,
            (1, _) => 1,
            _ => 0,
        };
        let immediate = code.get(modrm + 1 + displacement..)?;
        let stack_segment = matches!(base, 2 | 3) || (base == 6 && mode != 0);
        let operand: &[u8] = if stack_segment {
            &[0x45 | code[modrm] & 0x38, 0]
        } else {
            &[0x03 | code[modrm] & 0x38]
        };

        let mut image = [0u8; MAX_IMAGE];
        let mut end = 0;
        let kept = prefixes.iter().filter(|&&prefix| prefix != 0x67);
        for &byte in kept.chain(&code[..modrm]).chain(operand).chain(immediate) {
            *image.get_mut(end)? = byte;
            end += 1;
        }
        Self::with_guest_len(&image[..end], self.guest_len)
    }
}

/// Number of legacy prefixes in front of an instruction other than LOCK.
pub(super) fn legacy_prefix_len(bytes: &[u8]) -> Option<usize> {
    bytes
        .iter()
        .position(|byte| !matches!(byte, 0x26 | 0x2E | 0x36 | 0x3E | 0x64..=0x67 | 0xF2 | 0xF3))
}

/// Position of the ModR/M byte of a VEX instruction.
fn vex_modrm(code: &[u8]) -> Option<usize> {
    let (map, opcode) = match code[0] {
        0xC5 => (1, 2),
        _ => (code[1] & 0x1F, 3),
    };
    // VZEROUPPER and VZEROALL have no operands.
    let has_modrm = map != 1 || *code.get(opcode)? != 0x77;
    has_modrm.then_some(opcode + 1)
}

/// Position of the ModR/M byte of an MMX or SSE instruction.
fn legacy_simd_modrm(code: &[u8]) -> Option<usize> {
    match *code {
        [0x0F, 0x38, 0x00..=0xEF, ..] | [0x0F, 0x3A, ..] => Some(3),
        // EMMS has no operands.
        [0x0F, 0x77, ..] => None,
        [
            0x0F,
            0x10..=0x17 | 0x28..=0x2F | 0x50..=0x7F | 0xC2 | 0xC4..=0xC6 | 0xD0..=0xFF,
            ..,
        ] => Some(2),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use X86LiftMode::{Mode16, Mode32, Mode64};

    fn canonical(bytes: &[u8], mode: X86LiftMode) -> Option<Vec<u8>> {
        let source = X86InstructionBytes::new(bytes).unwrap();
        let result = source.simd_canonical(mode)?;
        assert_eq!(result.guest_len(), bytes.len(), "{bytes:02X?}");
        Some(result.as_slice().to_vec())
    }

    #[test]
    fn sixteen_bit_operands_become_one_register_with_the_same_segment() {
        for (operand, expected) in [
            (&[0x10][..], &[0x13][..]),
            (&[0x11][..], &[0x13][..]),
            (&[0x12][..], &[0x55, 0][..]),
            (&[0x13][..], &[0x55, 0][..]),
            (&[0x14][..], &[0x13][..]),
            (&[0x15][..], &[0x13][..]),
            (&[0x16, 0x34, 0x12][..], &[0x13][..]),
            (&[0x17][..], &[0x13][..]),
            (&[0x50, 0x80][..], &[0x13][..]),
            (&[0x56, 0x80][..], &[0x55, 0][..]),
            (&[0x57, 0x80][..], &[0x13][..]),
            (&[0x92, 0x34, 0x12][..], &[0x55, 0][..]),
            (&[0x96, 0x34, 0x12][..], &[0x55, 0][..]),
            (&[0x97, 0x34, 0x12][..], &[0x13][..]),
        ] {
            // PADDD, PALIGNR, VPADDD and VPALIGNR.
            for (start, end) in [
                (&[0x66, 0x0F, 0xFE][..], &[][..]),
                (&[0x66, 0x0F, 0x3A, 0x0F][..], &[0x67][..]),
                (&[0xC5, 0xE9, 0xFE][..], &[][..]),
                (&[0xC4, 0xE3, 0x69, 0x0F][..], &[0x67][..]),
            ] {
                let source = [&[0x64], start, operand, end].concat();
                let expected = [&[0x64], start, expected, end].concat();
                assert_eq!(canonical(&source, Mode16).as_ref(), Some(&expected));
                let prefixed = [&[0x67][..], &source].concat();
                assert_eq!(canonical(&prefixed, Mode32).as_ref(), Some(&expected));
                assert_eq!(canonical(&prefixed, Mode16), None, "{prefixed:02X?}");
                assert_eq!(canonical(&source, Mode32), None, "{source:02X?}");
                assert_eq!(canonical(&prefixed, Mode64), None, "{prefixed:02X?}");
            }
        }
    }

    #[test]
    fn vex_register_forms_lose_prefixes_without_an_effect() {
        for mode in [Mode16, Mode32, Mode64] {
            for prefixes in [&[0x64][..], &[0x67], &[0x2E, 0x67], &[0x67, 0x65, 0x65]] {
                for code in [
                    &[0xC5, 0xE9, 0xFE, 0xD0][..],
                    &[0xC4, 0xE3, 0x69, 0x0F, 0xD0, 3],
                ] {
                    let source = [prefixes, code].concat();
                    assert_eq!(
                        canonical(&source, mode).as_deref(),
                        Some(code),
                        "{source:02X?}"
                    );
                }
            }
        }
    }

    #[test]
    fn rex2_becomes_rex_unless_an_operand_is_a_new_general_register() {
        for (source, expected) in [
            // PADDD xmm10, xmm9 with R4 and B4, and PSUBB mm2, mm1.
            (
                &[0x66, 0xD5, 0xD5, 0xFE, 0xD1][..],
                &[0x66, 0x45, 0x0F, 0xFE, 0xD1][..],
            ),
            (&[0xD5, 0xD0, 0xF8, 0xD1], &[0x0F, 0xF8, 0xD1]),
            // CVTSI2SD xmm2, rcx with R4, and PSRLD xmm9, 5 with B4.
            (
                &[0xF2, 0xD5, 0xC8, 0x2A, 0xD1],
                &[0xF2, 0x48, 0x0F, 0x2A, 0xD1],
            ),
            (
                &[0x66, 0xD5, 0x91, 0x72, 0xD1, 5],
                &[0x66, 0x41, 0x0F, 0x72, 0xD1, 5],
            ),
            // MOVUPS xmm10, [r9+r12*2+8]: the address has no new register.
            (
                &[0xD5, 0xC7, 0x10, 0x54, 0x61, 8],
                &[0x47, 0x0F, 0x10, 0x54, 0x61, 8],
            ),
            // SHUFPS xmm10, gs:[r17+8], 1, the same with a 32-bit displacement
            // and with [r17+r28*2].
            (
                &[0x65, 0xD5, 0x94, 0xC6, 0x51, 8, 1],
                &[0x65, 0x44, 0x0F, 0xC6, 0x13, 1],
            ),
            (
                &[0x65, 0xD5, 0x94, 0xC6, 0x91, 8, 0, 0, 0, 1],
                &[0x65, 0x44, 0x0F, 0xC6, 0x13, 1],
            ),
            (
                &[0x65, 0xD5, 0xB6, 0xC6, 0x14, 0x61, 1],
                &[0x65, 0x44, 0x0F, 0xC6, 0x13, 1],
            ),
            // SHUFPS xmm2, [r28*2+disp32], 1 and PINSRW xmm2, [r16], 1.
            (
                &[0xD5, 0xA2, 0xC6, 0x14, 0x65, 8, 0, 0, 0, 1],
                &[0x0F, 0xC6, 0x13, 1],
            ),
            (
                &[0x66, 0xD5, 0x90, 0xC4, 0x10, 1],
                &[0x66, 0x0F, 0xC4, 0x13, 1],
            ),
            // MOVSD xmm2, [rip+8]: B4 has no effect.
            (
                &[0xF2, 0xD5, 0x90, 0x10, 0x15, 8, 0, 0, 0],
                &[0xF2, 0x0F, 0x10, 0x15, 8, 0, 0, 0],
            ),
            // CVTTSD2SI rcx, xmm2 with 66, which has no effect either.
            (
                &[0x66, 0xF2, 0xD5, 0x98, 0x2C, 0xCA],
                &[0xF2, 0x48, 0x0F, 0x2C, 0xCA],
            ),
        ] {
            assert_eq!(
                canonical(source, Mode64).as_deref(),
                Some(expected),
                "{source:02X?}"
            );
            // AAD in other modes.
            assert_eq!(canonical(source, Mode32), None, "{source:02X?}");
        }
        for bytes in [
            // CVTSI2SD xmm2, r17d; CVTTSD2SI r17d, xmm2; MOVMSKPS r18d, xmm1.
            &[0xF2, 0xD5, 0x90, 0x2A, 0xD1][..],
            &[0xF2, 0xD5, 0xC0, 0x2C, 0xCA],
            &[0xD5, 0xC0, 0x50, 0xD1],
            // MOVNTI [r16], ecx; IMUL r18d, ecx; ADD r18d, ecx.
            &[0xD5, 0x90, 0xC3, 0x08],
            &[0xD5, 0xC0, 0xAF, 0xD1],
            &[0xD5, 0x40, 0x03, 0xD1],
        ] {
            assert_eq!(canonical(bytes, Mode64), None, "{bytes:02X?}");
        }
        // CVTSI2SD xmm2, r17d with 66 keeps REX2, which names the register.
        assert_eq!(
            canonical(&[0x66, 0xF2, 0xD5, 0x90, 0x2A, 0xD1], Mode64).as_deref(),
            Some(&[0xF2, 0xD5, 0x90, 0x2A, 0xD1][..])
        );
    }

    #[test]
    fn repeat_prefixes_remove_the_operand_size_prefix_of_sse_instructions() {
        for (source, expected) in [
            // CVTSI2SD xmm2, ecx; ADDSS xmm2, xmm1; LDDQU xmm2, gs:[edx].
            (
                &[0x66, 0xF2, 0x0F, 0x2A, 0xD1][..],
                &[0xF2, 0x0F, 0x2A, 0xD1][..],
            ),
            (&[0xF3, 0x66, 0x0F, 0x58, 0xD1], &[0xF3, 0x0F, 0x58, 0xD1]),
            (
                &[0x65, 0x66, 0x66, 0xF2, 0x0F, 0xF0, 0x12],
                &[0x65, 0xF2, 0x0F, 0xF0, 0x12],
            ),
        ] {
            for mode in [Mode32, Mode64] {
                assert_eq!(canonical(source, mode).as_deref(), Some(expected));
            }
        }

        // CVTSI2SD xmm10, rcx
        let extended = [0x66, 0xF2, 0x4C, 0x0F, 0x2A, 0xD1];
        assert_eq!(
            canonical(&extended, Mode64).as_deref(),
            Some(&[0xF2, 0x4C, 0x0F, 0x2A, 0xD1][..])
        );
        // The 16-bit memory operand changes in the same call.
        assert_eq!(
            canonical(&[0x66, 0xF3, 0x0F, 0x10, 0x17], Mode16).as_deref(),
            Some(&[0xF3, 0x0F, 0x10, 0x13][..])
        );

        for (bytes, mode) in [
            // One of the two prefixes only: PADDD and MOVSS.
            (&[0x66, 0x0F, 0xFE, 0xD1][..], Mode64),
            (&[0xF3, 0x0F, 0x10, 0xD1], Mode64),
            // CRC32, POPCNT and REP MOVSW use the operand size.
            (&[0x66, 0xF2, 0x0F, 0x38, 0xF1, 0xD1], Mode64),
            (&[0x66, 0xF3, 0x0F, 0xB8, 0xD1], Mode64),
            (&[0x66, 0xF3, 0xA5], Mode64),
            // MOVNTSD and INSERTQ of SSE4A raise #UD with both prefixes.
            (&[0x66, 0xF2, 0x0F, 0x2B, 0x13], Mode64),
            (&[0x66, 0xF2, 0x0F, 0x79, 0xD1], Mode64),
            // DEC ESP in 32-bit code.
            (&[0x66, 0xF2, 0x4C, 0x0F, 0x2A, 0xD1], Mode32),
        ] {
            assert_eq!(canonical(bytes, mode), None, "{bytes:02X?}");
        }
    }

    #[test]
    fn general_register_operands_have_32_bits_outside_64_bit_mode() {
        for (source, expected) in [
            // VMOVQ xmm2, rcx; VPINSRQ and VCVTTSD2SI from memory.
            (
                &[0xC4, 0xE1, 0xF9, 0x6E, 0xD1][..],
                &[0xC4, 0xE1, 0x79, 0x6E, 0xD1][..],
            ),
            (
                &[0x65, 0xC4, 0xE3, 0xF1, 0x22, 0x13, 1],
                &[0x65, 0xC4, 0xE3, 0x71, 0x22, 0x13, 1],
            ),
            (
                &[0xC4, 0xE1, 0xFB, 0x2C, 0x4B, 8],
                &[0xC4, 0xE1, 0x7B, 0x2C, 0x4B, 8],
            ),
            // VCVTUSI2SD and VPBROADCASTQ with EVEX.
            (
                &[0x62, 0xF1, 0xEF, 0x08, 0x7B, 0xD1],
                &[0x62, 0xF1, 0x6F, 0x08, 0x7B, 0xD1],
            ),
            (
                &[0x67, 0x62, 0xF2, 0xFD, 0x4B, 0x7C, 0xD1],
                &[0x67, 0x62, 0xF2, 0x7D, 0x4B, 0x7C, 0xD1],
            ),
        ] {
            for mode in [Mode16, Mode32] {
                let result = canonical(source, mode);
                // A 16-bit memory operand changes its form as well.
                if mode == Mode32 {
                    assert_eq!(result.as_deref(), Some(expected), "{source:02X?}");
                } else {
                    assert!(result.is_some(), "{source:02X?}");
                }
            }
            assert_eq!(canonical(source, Mode64), None, "{source:02X?}");
        }
    }

    #[test]
    fn vector_index_addresses_have_32_bits_outside_64_bit_mode() {
        for (source, expected) in [
            // VPGATHERDD xmm2, [ebx+xmm4*1], xmm0, also with VEX.B and
            // VEX.vvvv[3] that select EBX and XMM0 here.
            (
                &[0xC4, 0xE2, 0x79, 0x90, 0x14, 0x23][..],
                &[0x67, 0xC4, 0xE2, 0x79, 0x90, 0x14, 0x23][..],
            ),
            (
                &[0x65, 0xC4, 0xC2, 0x39, 0x90, 0x14, 0x23],
                &[0x67, 0x65, 0xC4, 0xE2, 0x79, 0x90, 0x14, 0x23],
            ),
            // VPSCATTERQQ fs:[ebx+zmm4*1+8]{k1}, zmm2, also with EVEX.B and
            // EVEX.R'.
            (
                &[0x64, 0x62, 0xF2, 0xFD, 0x49, 0xA1, 0x54, 0x23, 1],
                &[0x67, 0x64, 0x62, 0xF2, 0xFD, 0x49, 0xA1, 0x54, 0x23, 1],
            ),
            (
                &[0x62, 0xC2, 0xFD, 0x49, 0xA1, 0x54, 0x23, 1],
                &[0x67, 0x62, 0xF2, 0xFD, 0x49, 0xA1, 0x54, 0x23, 1],
            ),
        ] {
            assert_eq!(canonical(source, Mode32).as_deref(), Some(expected));
            assert_eq!(canonical(source, Mode64), None, "{source:02X?}");
            // The prefix selects the same addresses in 16-bit code.
            let prefixed = [&[0x67][..], source].concat();
            let result = canonical(&prefixed, Mode16).unwrap_or_else(|| prefixed.clone());
            assert_eq!(result, expected, "{prefixed:02X?}");
            assert_eq!(canonical(&prefixed, Mode64), None, "{prefixed:02X?}");
        }
        // VPERMD, an EVEX map with the APX base extension, and 16-bit addresses.
        for bytes in [
            &[0xC4, 0xE2, 0x7D, 0x36, 0x14, 0x23][..],
            &[0x62, 0xFA, 0xFD, 0x49, 0xA1, 0x14, 0x23],
            &[0x67, 0x62, 0xF2, 0x7D, 0x49, 0x90, 0x14, 0x23],
        ] {
            assert_eq!(canonical(bytes, Mode32), None, "{bytes:02X?}");
        }
    }

    #[test]
    fn ignored_register_extensions_select_low_registers_outside_64_bit_mode() {
        for (source, expected) in [
            // VPADDD xmm2, xmm3, xmm1 with VEX.B and VEX.vvvv[3].
            (
                &[0xC4, 0xC1, 0x21, 0xFE, 0xD1][..],
                &[0xC4, 0xE1, 0x61, 0xFE, 0xD1][..],
            ),
            // VPBLENDVB xmm2, xmm3, xmm1, xmm5 with bit 7 of the immediate.
            (
                &[0xC4, 0xE3, 0x61, 0x4C, 0xD1, 0xD0],
                &[0xC4, 0xE3, 0x61, 0x4C, 0xD1, 0x50],
            ),
            // VPADDD zmm2, zmm3, zmm1 with EVEX.B, EVEX.R' and EVEX.vvvv[3].
            (
                &[0x62, 0xC1, 0x25, 0x48, 0xFE, 0xD1],
                &[0x62, 0xF1, 0x65, 0x48, 0xFE, 0xD1],
            ),
        ] {
            for mode in [Mode16, Mode32] {
                assert_eq!(canonical(source, mode).as_deref(), Some(expected));
                assert_eq!(canonical(expected, mode), None, "{expected:02X?}");
            }
            assert_eq!(canonical(source, Mode64), None, "{source:02X?}");
        }
        // The immediate of VPALIGNR is no register.
        assert_eq!(
            canonical(&[0xC4, 0xE3, 0x61, 0x0F, 0xD1, 0xD0], Mode32),
            None
        );
    }

    #[test]
    fn other_instructions_stay_as_they_are() {
        for (bytes, mode) in [
            // Nothing to remove.
            (&[0xC5, 0xE9, 0xFE, 0xD0][..], Mode64),
            // Reserved prefixes in front of VEX.
            (&[0x64, 0x66, 0xC5, 0xE9, 0xFE, 0xD0], Mode64),
            (&[0xF3, 0x64, 0xC5, 0xE9, 0xFE, 0xD0], Mode32),
            // LDS and LES.
            (&[0x67, 0xC5, 0x10], Mode32),
            (&[0xC4, 0x10], Mode16),
            // VPERMQ and VADDPD select their elements with W.
            (&[0xC4, 0xE3, 0xFD, 0x00, 0xD1, 7], Mode32),
            (&[0x62, 0xF1, 0xED, 0x08, 0x58, 0xD1], Mode32),
            // Scalar instructions.
            (&[0x8B, 0x10], Mode16),
            (&[0x0F, 0xB6, 0x10], Mode16),
            (&[0x0F, 0x38, 0xF0, 0x10], Mode16),
            // EMMS and VZEROUPPER have no operands.
            (&[0x67, 0x0F, 0x77], Mode32),
            (&[0x67, 0xC5, 0xF8, 0x77], Mode32),
            // EVEX and truncated instructions.
            (&[0x67, 0x62, 0xF1, 0x7C, 0x08, 0x58, 0x10], Mode32),
            (&[0x67, 0xC5, 0xE9, 0xFE], Mode32),
            (&[0x0F, 0xFE, 0x50], Mode16),
            (&[0x0F, 0xFE, 0x90, 1], Mode16),
            (&[0x67], Mode32),
        ] {
            assert_eq!(canonical(bytes, mode), None, "{bytes:02X?}");
        }
    }
}
