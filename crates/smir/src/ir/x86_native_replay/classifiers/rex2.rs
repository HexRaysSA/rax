//! MMX and SSE instructions with the prefix REX2.
//!
//! The bits of its payload are M0, R4, X4, B4, W, R3, X3 and B3 (Intel APX
//! specification, section 3.1.2.1). There is no XMM16 without EVEX: R4 and B4
//! have no effect on a field that addresses a vector register.

use super::X86InstructionBytes;
use super::canonical::legacy_prefix_len;
use rax_model_x86_64::apx::rex2_vector_fields;

/// Bit of the payload that selects map 0F.
const MAP_0F: u8 = 0x80;
const R4: u8 = 0x40;
const X4: u8 = 0x20;
const B4: u8 = 0x10;
const W_R3: u8 = 0x0C;

/// An MMX or SSE instruction with REX2, described by one with REX.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rex2Form {
    /// The instruction with REX. The numbers of its general registers are below
    /// 16, and `[RBX]` stands for an address with one of the new registers.
    pub(super) rex: X86InstructionBytes,
    /// 16 if `ModRM.reg` is one of the general registers R16 to R31, else 0.
    pub(super) reg: u8,
    /// The same for `ModRM.rm` of a form without a memory operand.
    pub(super) rm: u8,
}

impl X86InstructionBytes {
    /// `None` for an instruction of 64-bit code without REX2, and for one that
    /// has no MMX or SSE operand.
    pub(super) fn rex2_form(&self) -> Option<Rex2Form> {
        let bytes = self.as_slice();
        let (prefixes, code) = bytes.split_at(legacy_prefix_len(bytes)?);
        let [0xD5, payload, opcode, modrm, ..] = *code else {
            return None;
        };
        let is_repeat = |prefix: &&u8| matches!(prefix, 0xF2 | 0xF3);
        let repeat = prefixes.iter().rev().find(is_repeat).copied();
        let fields = rex2_vector_fields(opcode, repeat);
        if payload & MAP_0F == 0 || !(fields.reg || fields.rm) {
            return None;
        }

        let is_memory = modrm < 0xC0;
        let is_relative = modrm & 0xC7 == 0x05;
        let has_new_address = is_memory && !is_relative && payload & (X4 | B4) != 0;
        let (rex, operand, immediate) = if has_new_address {
            let length = memory_operand_len(&code[3..])?;
            (payload & W_R3, modrm & 0x38 | 3, code.get(3 + length..)?)
        } else {
            (payload & 0x0F, modrm, &code[4..])
        };
        let mut image = prefixes.to_vec();
        if rex != 0 {
            image.push(0x40 | rex);
        }
        image.extend([0x0F, opcode, operand]);
        image.extend(immediate);

        let is_new_reg = payload & R4 != 0 && !fields.reg;
        let is_new_rm = payload & B4 != 0 && !fields.rm && !is_memory;
        Some(Rex2Form {
            rex: Self::with_guest_len(&image, self.guest_len)?,
            reg: u8::from(is_new_reg) << 4,
            rm: u8::from(is_new_rm) << 4,
        })
    }

    /// Whether this instruction of 64-bit code has the prefix REX2 and an MMX or
    /// SSE operand.
    pub fn is_rex2_simd(&self) -> bool {
        self.rex2_form().is_some()
    }

    /// [`Self::rex2_form`] of an instruction with one of the general registers
    /// R16 to R31 as an operand. Only this form tells which one that is.
    pub(super) fn rex2_form_with_new_register(&self) -> Option<Rex2Form> {
        self.rex2_form().filter(|form| form.reg | form.rm != 0)
    }

    /// The instruction with REX that names a register 16 lower in `ModRM.reg` or
    /// `ModRM.rm`, and the distance of these two fields: 0 or 16. `None` if no
    /// operand of an MMX or SSE instruction is one of R16 to R31.
    pub fn rex_form_of_new_registers(&self) -> Option<(Self, u8, u8)> {
        let Rex2Form { rex, reg, rm } = self.rex2_form_with_new_register()?;
        Some((rex, reg, rm))
    }
}

/// Length of a memory operand of 64-bit code, from its ModR/M byte to its
/// displacement.
fn memory_operand_len(operand: &[u8]) -> Option<usize> {
    let modrm = *operand.first()?;
    let has_sib = modrm & 7 == 4;
    let base = if has_sib { *operand.get(1)? } else { modrm } & 7;
    let displacement = match modrm >> 6 {
        0 if base == 5 => 4,
        0 => 0,
        1 => 1,
        _ => 4,
    };
    Some(1 + usize::from(has_sib) + displacement)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn form(bytes: &[u8]) -> Option<(Vec<u8>, u8, u8)> {
        let form = X86InstructionBytes::new(bytes).unwrap().rex2_form()?;
        assert_eq!(form.rex.guest_len(), bytes.len(), "{bytes:02X?}");
        Some((form.rex.as_slice().to_vec(), form.reg, form.rm))
    }

    #[test]
    fn new_general_registers_are_reported_next_to_the_rex_form() {
        for (source, rex, reg, rm) in [
            // CVTSI2SD xmm2, r17d and CVTSI2SS xmm10, r25.
            (
                &[0xF2, 0xD5, 0xD0, 0x2A, 0xD1][..],
                &[0xF2, 0x0F, 0x2A, 0xD1][..],
                0,
                16,
            ),
            (
                &[0xF3, 0xD5, 0x9D, 0x2A, 0xD1],
                &[0xF3, 0x4D, 0x0F, 0x2A, 0xD1],
                0,
                16,
            ),
            // CVTTSD2SI r17d, xmm2, and from [r18].
            (
                &[0xF2, 0xD5, 0xD0, 0x2C, 0xCA],
                &[0xF2, 0x0F, 0x2C, 0xCA],
                16,
                0,
            ),
            (
                &[0xF2, 0xD5, 0xD0, 0x2C, 0x0A],
                &[0xF2, 0x0F, 0x2C, 0x0B],
                16,
                0,
            ),
            // PEXTRW r26d, xmm9, 3 and PINSRW mm2, r25d, 3.
            (
                &[0x66, 0xD5, 0xC5, 0xC5, 0xD1, 3],
                &[0x66, 0x45, 0x0F, 0xC5, 0xD1, 3],
                16,
                0,
            ),
            (
                &[0xD5, 0x91, 0xC4, 0xD1, 3],
                &[0x41, 0x0F, 0xC4, 0xD1, 3],
                0,
                16,
            ),
            // PADDD xmm2, xmm1 with R4 and B4.
            (
                &[0x66, 0xD5, 0xD0, 0xFE, 0xD1],
                &[0x66, 0x0F, 0xFE, 0xD1],
                0,
                0,
            ),
        ] {
            assert_eq!(form(source), Some((rex.to_vec(), reg, rm)), "{source:02X?}");
            let selected = X86InstructionBytes::new(source)
                .unwrap()
                .rex2_form_with_new_register();
            assert_eq!(selected.is_some(), reg | rm != 0, "{source:02X?}");
        }
    }

    /// The classifier of memory operands reads the instruction with REX.
    #[test]
    fn memory_forms_classify_like_those_without_rex2() {
        for (source, legacy) in [
            // ANDPD xmm2, [r19] and PINSRW xmm10, [r19 + r17 * 2 + 8], 5.
            (
                &[0x66, 0xD5, 0xD0, 0x54, 0x13][..],
                &[0x66, 0x0F, 0x54, 0x13][..],
            ),
            (
                &[0x66, 0xD5, 0xB4, 0xC4, 0x54, 0x4B, 8, 5],
                &[0x66, 0x44, 0x0F, 0xC4, 0x13, 5],
            ),
            // MOVHPS [r24], xmm2.
            (&[0xD5, 0x91, 0x17, 0x10], &[0x0F, 0x17, 0x13]),
        ] {
            let encoding = |bytes: &[u8]| {
                let instruction = X86InstructionBytes::new(bytes).unwrap();
                let form = instruction.rex2_form().map(|form| form.rex);
                form.unwrap_or(instruction).legacy_sse_memory_encoding()
            };
            let found = encoding(source).map(|encoding| encoding.stack_instruction);
            let expected = encoding(legacy).map(|encoding| encoding.stack_instruction);
            assert!(expected.is_some(), "{legacy:02X?}");
            assert_eq!(found, expected, "{source:02X?}");
        }
    }

    #[test]
    fn other_instructions_have_no_form() {
        for bytes in [
            // PADDD without REX2.
            &[0x66, 0x0F, 0xFE, 0xD1][..],
            // MOVNTI [r16], ecx; IMUL r18d, ecx; ADD r18d, ecx.
            &[0xD5, 0x90, 0xC3, 0x08],
            &[0xD5, 0xC0, 0xAF, 0xD1],
            &[0xD5, 0x40, 0x03, 0xD1],
            // Truncated instructions.
            &[0xD5, 0x90, 0x10],
            &[0xD5, 0x90, 0x10, 0x14],
            &[0xD5, 0x90, 0xC6, 0x51],
        ] {
            assert_eq!(form(bytes), None, "{bytes:02X?}");
        }
    }
}
