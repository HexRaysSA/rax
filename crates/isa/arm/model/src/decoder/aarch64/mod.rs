//! AArch64 (A64) instruction decoder.
//!
//! This module decodes 64-bit ARM instructions (AArch64/A64).
//! All A64 instructions are 32 bits wide.

use super::{Condition, DecodeError, DecodedInsn, ExtendType, Mnemonic, ShiftType, operand::*};
use crate::ExecutionState;

/// AArch64 instruction decoder.
pub struct Aarch64Decoder;

mod branch_system;
mod conditional_select;
mod immediate;
mod load_store;
mod pauth;
mod register;
mod scalar_fp;
mod simd;
mod simd_resize;
mod simd_saturating;
mod simd_scalar;
mod sve;

#[cfg(test)]
mod encoding_space_tests;
#[cfg(test)]
mod fp_move_tests;
#[cfg(test)]
mod tests;

impl Aarch64Decoder {
    /// Decode a 32-bit AArch64 instruction.
    pub fn decode(raw: u32) -> Result<DecodedInsn, DecodeError> {
        // Extract top-level opcode bits for classification
        // A64 encoding uses bits [28:25] as the main encoding group
        let op0 = (raw >> 25) & 0xF;

        match op0 {
            // 0b0000: Reserved / unallocated
            0b0000 => Self::decode_reserved(raw),

            // 0b0001: Unallocated
            0b0001 => Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            )),

            // 0b0010: SVE encodings
            0b0010 => Self::decode_sve(raw),

            // 0b0011: Unallocated
            0b0011 => Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            )),

            // 0b100x: Data processing - immediate
            0b1000 | 0b1001 => Self::decode_dp_imm(raw),

            // 0b101x: Branch, exception generation, and system
            0b1010 | 0b1011 => Self::decode_branch_sys(raw),

            // 0b1100, 0b1110: Loads and stores
            0b0100 | 0b0110 | 0b1100 | 0b1110 => Self::decode_load_store(raw),

            // 0b0101, 0b1101: Data processing - register
            0b0101 | 0b1101 => Self::decode_dp_reg(raw),

            // 0b0111, 0b1111: Data processing - SIMD and FP
            0b0111 | 0b1111 => Self::decode_simd_fp(raw),

            _ => Ok(DecodedInsn::new(
                Mnemonic::UNKNOWN,
                ExecutionState::Aarch64,
                raw,
                4,
            )),
        }
    }

    // =========================================================================
    // Reserved / Unallocated
    // =========================================================================

    fn decode_reserved(raw: u32) -> Result<DecodedInsn, DecodeError> {
        // UDF is encoded with all zeros in specific fields
        if raw == 0 {
            return Ok(
                DecodedInsn::new(Mnemonic::UDF, ExecutionState::Aarch64, raw, 4)
                    .with_operand(Operand::Imm(Immediate::new(0))),
            );
        }
        Ok(DecodedInsn::new(
            Mnemonic::UNDEFINED,
            ExecutionState::Aarch64,
            raw,
            4,
        ))
    }
}
