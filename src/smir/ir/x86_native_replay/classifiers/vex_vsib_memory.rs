//! Exact VEX AVX2 gather VSIB memory encodings (`VGATHERDPS`/`VGATHERDPD`/
//! `VGATHERQPS`/`VGATHERQPD` and `VPGATHERDD`/`VPGATHERDQ`/`VPGATHERQD`/
//! `VPGATHERQQ`, 128-bit and 256-bit).

use super::X86InstructionBytes;
use super::evex_memory::{memory_operand_end, vector_legacy_prefix_len};
use crate::smir::ir::types::{VecElementType, VecWidth, X86Reg};

/// Decoded VEX3 VSIB gather instruction metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct X86VexVsibMemoryEncoding {
    pub(crate) data_register: u8,
    pub(crate) index_register: u8,
    pub(crate) mask_register: u8,
    pub(crate) width: VecWidth,
    pub(crate) data_elem: VecElementType,
    pub(crate) index_elem: VecElementType,
    pub(crate) lanes: u8,
    pub(crate) base: Option<u8>,
    pub(crate) scale: u8,
    /// Raw sign-extended byte displacement (VEX does NOT apply EVEX disp8 scaling).
    pub(crate) displacement: i64,
    pub(crate) address_32: bool,
    pub(crate) segment: Option<X86Reg>,
}

impl X86InstructionBytes {
    /// Validate one VEX3 `66.0F38.90..=93` VSIB gather instruction in 64-bit
    /// mode. Enforces Intel SDM operand uniqueness (`dst`, `index`, and `mask`
    /// must be pairwise distinct) and exact ModR/M + SIB + displacement framing.
    pub(crate) fn vex_vsib_memory_encoding(&self) -> Option<X86VexVsibMemoryEncoding> {
        let bytes = self.as_slice();
        let start = vector_legacy_prefix_len(bytes);
        if bytes.get(start) != Some(&0xC4) {
            return None;
        }
        let p0 = *bytes.get(start + 1)?;
        let p1 = *bytes.get(start + 2)?;
        let opcode = *bytes.get(start + 3)?;
        let modrm = *bytes.get(start + 4)?;
        let sib = *bytes.get(start + 5)?;
        let end = memory_operand_end(bytes, start + 4)?;

        // Map 2 (0F 38), pp = 1 (66), opcode 90..=93, SIB memory operand.
        if (p0 & 0x1F) != 2
            || (p1 & 0x03) != 1
            || !matches!(opcode, 0x90..=0x93)
            || modrm >> 6 == 3
            || modrm & 7 != 4
            || end != bytes.len()
        {
            return None;
        }

        let data_register = ((modrm >> 3) & 7) | (u8::from(p0 & 0x80 == 0) << 3);
        let index_register = ((sib >> 3) & 7) | (u8::from(p0 & 0x40 == 0) << 3);
        let mask_register = (!p1 >> 3) & 0x0F;
        if data_register == index_register
            || mask_register == data_register
            || mask_register == index_register
        {
            return None;
        }

        let width = if (p1 & 0x04) != 0 {
            VecWidth::V256
        } else {
            VecWidth::V128
        };
        let data_elem = if (p1 & 0x80) != 0 {
            VecElementType::I64
        } else {
            VecElementType::I32
        };
        let index_elem = if (opcode & 1) != 0 {
            VecElementType::I64
        } else {
            VecElementType::I32
        };
        let lanes = width.lanes(data_elem).min(width.lanes(index_elem)) as u8;
        let no_base = modrm >> 6 == 0 && sib & 7 == 5;
        let base = (!no_base).then_some((sib & 7) | (u8::from(p0 & 0x20 == 0) << 3));
        let displacement_bytes = &bytes[start + 6..end];
        let displacement = match displacement_bytes {
            [] => 0,
            [disp] => i64::from(*disp as i8),
            [a, b, c, d] => i64::from(i32::from_le_bytes([*a, *b, *c, *d])),
            _ => return None,
        };
        let segment = bytes[..start]
            .iter()
            .rev()
            .find(|byte| **byte != 0x67)
            .and_then(|byte| match byte {
                0x64 => Some(X86Reg::FsBase),
                0x65 => Some(X86Reg::GsBase),
                _ => None,
            });

        Some(X86VexVsibMemoryEncoding {
            data_register,
            index_register,
            mask_register,
            width,
            data_elem,
            index_elem,
            lanes,
            base,
            scale: 1 << (sib >> 6),
            displacement,
            address_32: bytes[..start].contains(&0x67),
            segment,
        })
    }
}
