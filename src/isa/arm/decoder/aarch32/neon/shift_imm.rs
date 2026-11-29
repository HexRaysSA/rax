//! Advanced SIMD two registers and a shift amount (right shifts, narrowing
//! shifts, `VMOVL`, and fixed-point conversions), and one register and a
//! modified immediate.

use super::super::*;

impl Aarch32Decoder {
    pub(crate) fn decode_neon_fp_fixed_convert(raw: u32) -> Option<DecodedInsn> {
        let fields = Self::vector_fixed_fields(raw)?;
        Some(DecodedInsn::new(
            fields.mnemonic,
            ExecutionState::Aarch32,
            raw,
            4,
        ))
    }

    pub(crate) fn is_neon_modified_immediate_shape(raw: u32) -> bool {
        // Arm ASL VMOV/VMVN/VORR/VBIC (immediate): bits21:19 are fixed
        // zero. An unmatched neighboring encoding must not fall through here.
        (raw >> 25) == 0b1111001
            && ((raw >> 23) & 1) == 1
            && ((raw >> 19) & 7) == 0
            && ((raw >> 7) & 1) == 0
            && ((raw >> 4) & 1) == 1
            && (((raw >> 8) & 15) != 15 || ((raw >> 5) & 1) == 0)
    }

    pub(crate) fn decode_neon_modified_immediate(raw: u32) -> Option<DecodedInsn> {
        if !Self::is_neon_modified_immediate_shape(raw) {
            return None;
        }

        let cmode = (raw >> 8) & 0xF;
        let op = ((raw >> 5) & 1) != 0;
        let mnemonic = match (cmode, op) {
            (0b1111, false) => Mnemonic::VMOV,
            (0b1111, true) => return None,
            (0b1110, _) => Mnemonic::VMOV,
            (0b1100 | 0b1101, false) => Mnemonic::VMOV,
            (0b1100 | 0b1101, true) => Mnemonic::VMVN,
            (cmode, false) if (cmode & 1) == 0 => Mnemonic::VMOV,
            (cmode, false) if (cmode & 1) != 0 => Mnemonic::VORR,
            (cmode, true) if (cmode & 1) == 0 => Mnemonic::VMVN,
            (cmode, true) if (cmode & 1) != 0 => Mnemonic::VBIC,
            _ => return None,
        };

        let q = ((raw >> 6) & 1) != 0;
        let vd = ((raw >> 22) & 1) << 4 | ((raw >> 12) & 0xF);
        if q && (vd & 1) != 0 {
            return Some(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch32,
                raw,
                4,
            ));
        }

        Some(DecodedInsn::new(mnemonic, ExecutionState::Aarch32, raw, 4))
    }

    pub(crate) fn decode_neon_shift_right_immediate(raw: u32) -> Option<DecodedInsn> {
        if (raw >> 25) != 0b1111001 || ((raw >> 23) & 1) != 1 || ((raw >> 4) & 1) != 1 {
            return None;
        }

        // DDI0597 ID032025: L:imm6=0000xxx selects related encodings.
        Self::neon_shift_immediate_fields(raw)?;
        let mnemonic = match (raw >> 8) & 0xF {
            0b0000 => Mnemonic::VSHR,
            0b0001 => Mnemonic::VSRA,
            0b0010 => Mnemonic::VRSHR,
            0b0011 => Mnemonic::VRSRA,
            0b0100 if ((raw >> 24) & 1) != 0 => Mnemonic::VSRI,
            0b0100 => Mnemonic::UNDEFINED,
            0b0101 if ((raw >> 24) & 1) == 0 => Mnemonic::VSHL,
            0b0101 => Mnemonic::VSLI,
            0b0110 if ((raw >> 24) & 1) != 0 => Mnemonic::VQSHLU,
            0b0110 => Mnemonic::UNDEFINED,
            0b0111 => Mnemonic::VQSHL,
            // Unallocated when L:imm6 selects a shift (DDI 0406C.d A7.4.4).
            0b1011 => Mnemonic::UNDEFINED,
            _ => return None,
        };

        let q = ((raw >> 6) & 1) != 0;
        let vd = (raw >> 12) & 0xF;
        let vm = raw & 0xF;
        if q && ((vd | vm) & 1) != 0 {
            return Some(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch32,
                raw,
                4,
            ));
        }

        Some(DecodedInsn::new(mnemonic, ExecutionState::Aarch32, raw, 4))
    }

    /// Decode L:imm6 and its element width in bits for ordinary immediate shifts.
    /// Narrowing/widening and modified-immediate encodings have separate fields.
    pub(crate) fn neon_shift_immediate_fields(raw: u32) -> Option<(u32, u32)> {
        let immediate = ((raw >> 16) & 0x3f) | (((raw >> 7) & 1) << 6);
        let element_bits = match immediate {
            8..=15 => 8,
            16..=31 => 16,
            32..=63 => 32,
            64..=127 => 64,
            _ => return None,
        };
        Some((immediate, element_bits))
    }

    pub(crate) fn decode_neon_shift_left_long(raw: u32) -> Option<DecodedInsn> {
        let ordinary = raw & 0xfe80_0f10 == 0xf280_0a10;
        let maximum = raw & 0xffb3_0fd0 == 0xf3b2_0300;
        if !ordinary && !maximum {
            return None;
        }
        // DDI0597 VSHLL A1/T1 routes imm6=000xxx to modified immediates.
        // In that related class bit6 is Q, rather than a fixed zero.
        if ordinary && raw & (1 << 7) == 0 && (raw >> 16) & 0x3f < 8 {
            return None;
        }
        let mnemonic = match Self::neon_shift_long_fields(raw) {
            Some((_, 0, _)) => Mnemonic::VMOVL,
            Some(_) => Mnemonic::VSHLL,
            None => Mnemonic::UNDEFINED,
        };
        Some(DecodedInsn::new(mnemonic, ExecutionState::Aarch32, raw, 4))
    }

    /// Source element width, shift count and source signedness for VSHLL/VMOVL.
    /// Both encoding families require an even D index for the Q destination.
    pub(crate) fn neon_shift_long_fields(raw: u32) -> Option<(u32, u32, bool)> {
        let d = (((raw >> 22) & 1) << 4) | ((raw >> 12) & 15);
        if d & 1 != 0 {
            return None;
        }
        if raw & 0xffb3_0fd0 == 0xf3b2_0300 {
            let size = (raw >> 18) & 3;
            if size == 3 {
                return None;
            }
            let bits = 8 << size;
            // At count=width signed and unsigned results have identical
            // doubled-width low bits, as specified for the untyped form.
            return Some((bits, bits, true));
        }
        if raw & 0xfe80_0f10 != 0xf280_0a10 || raw & 0xc0 != 0 {
            return None;
        }
        let (immediate, bits) = Self::neon_shift_immediate_fields(raw)?;
        Some((bits, immediate - bits, raw & (1 << 24) != 0))
    }

    pub(crate) fn decode_neon_shift_narrow_immediate(raw: u32) -> Option<DecodedInsn> {
        if (raw >> 25) != 0b1111001 || ((raw >> 23) & 1) != 1 || ((raw >> 4) & 1) != 1 {
            return None;
        }

        let unsigned = ((raw >> 24) & 1) != 0;
        let rounding = ((raw >> 6) & 1) != 0;
        let mnemonic = match ((raw >> 8) & 0xF, unsigned, rounding) {
            (0b1000, false, false) => Mnemonic::VSHRN,
            (0b1000, false, true) => Mnemonic::VRSHRN,
            (0b1000, true, false) => Mnemonic::VQSHRUN,
            (0b1000, true, true) => Mnemonic::VQRSHRUN,
            (0b1001, false, false) => Mnemonic::VQSHRN,
            (0b1001, false, true) => Mnemonic::VQRSHRN,
            (0b1001, true, false) => Mnemonic::VQSHRN,
            (0b1001, true, true) => Mnemonic::VQRSHRN,
            _ => return None,
        };
        let imm = (raw >> 16) & 0x3F;
        let valid_imm = (8..64).contains(&imm);
        let m = (((raw >> 5) & 1) << 4) | (raw & 0xF);
        if raw & (1 << 7) != 0 {
            return Some(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch32,
                raw,
                4,
            ));
        }
        if !valid_imm {
            return None;
        }
        if (m & 1) != 0 || m + 1 >= 32 {
            return Some(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch32,
                raw,
                4,
            ));
        }

        Some(DecodedInsn::new(mnemonic, ExecutionState::Aarch32, raw, 4))
    }
}
