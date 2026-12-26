//! VEX instructions that run with the host address of their memory operand.
//!
//! The families of this module validate the lifted operations and then try this
//! form first (`jit/vector_operand.rs`). Without an inline TLB probe, and in
//! regions with ZMM state, they load the operand into a borrowed register.

use super::super::jit::{OperandInstruction, OperandResult};
use super::X86_64Lowerer;
use crate::LowerError;
use rax_smir::ir::types::Address;
use rax_smir::ir::{SmirBlock, X86InstructionBytes};

/// Properties of an instruction that change how it runs on some hosts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct HostForm {
    /// VEX.L has no meaning. Intel leaves some of these instructions undefined
    /// with L=1, and translated hosts reject them.
    ignores_length: bool,
    /// The instruction needs the leaf of `emit_narrow_vector_leaf` if it is
    /// not 256 bits wide.
    narrow_leaf: bool,
}

/// Offset of the byte with VEX.L and the form of the instruction. `None` stands
/// for another encoding.
fn host_form(bytes: &[u8]) -> Option<(usize, HostForm)> {
    let start = bytes
        .iter()
        .position(|byte| !matches!(byte, 0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x67))?;
    let (map, payload, opcode) = match bytes[start..] {
        [0xC5, _, opcode, ..] => (1, start + 1, opcode),
        [0xC4, first, _, opcode, ..] => (first & 0x1F, start + 2, opcode),
        _ => return None,
    };
    let prefix = bytes[payload] & 3;
    let scalar_prefix = matches!(prefix, 2 | 3);
    let ignores_length = match (map, opcode) {
        (1, 0x10 | 0x11 | 0x2A | 0x2C | 0x2D | 0x51..=0x53 | 0x58..=0x5A | 0x5C..=0x5F | 0xC2) => {
            scalar_prefix
        }
        (1, 0x2E | 0x2F) => true,
        // Scalar FMA3
        (2, 0x99 | 0x9B | 0x9D | 0x9F | 0xA9 | 0xAB | 0xAD | 0xAF | 0xB9 | 0xBB | 0xBD | 0xBF) => {
            true
        }
        // VROUNDSS and VROUNDSD
        (3, 0x0A | 0x0B) => true,
        _ => false,
    };
    let narrow_leaf = match (map, opcode) {
        (1, 0x51) => true,
        (1, 0x2A | 0x2C | 0x2D | 0x5A) => scalar_prefix,
        (2, 0xDC..=0xDF) => true,
        (3, 0x08..=0x0B) => true,
        _ => false,
    };
    let form = HostForm {
        ignores_length,
        narrow_leaf,
    };
    Some((payload, form))
}

impl X86_64Lowerer {
    /// Run a VEX instruction that reads `size` bytes at `addr` and writes the
    /// vector register `destination`. Returns false without any code if the
    /// access has no inline form.
    pub(in super::super) fn try_emit_vex_source_operand(
        &mut self,
        block: &SmirBlock,
        index: usize,
        addr: &Address,
        size: u32,
        destination: u8,
    ) -> Result<bool, LowerError> {
        let result = OperandResult::Vector;
        let emitted = self.try_emit_vex_operand(block, index, true, addr, size, result)?;
        if emitted && self.avx_ymm16_vector_state {
            self.emit_avx_ymm16_state_backed_upper_clear(destination);
        }
        Ok(emitted)
    }

    /// Run VMOVSS, VMOVSD, VMOVD or VMOVQ between `addr` and `vector`.
    pub(super) fn try_emit_vex_scalar_move_operand(
        &mut self,
        block: &SmirBlock,
        index: usize,
        is_load: bool,
        addr: &Address,
        size: u32,
        vector: u8,
    ) -> Result<bool, LowerError> {
        if is_load {
            self.try_emit_vex_source_operand(block, index, addr, size, vector)
        } else {
            self.try_emit_vex_operand(block, index, false, addr, size, OperandResult::Vector)
        }
    }

    /// Run the VEX instruction of `block.ops[index]`, which reads or writes
    /// `size` bytes at `addr`. The caller clears the state of the bits that the
    /// host registers do not hold.
    pub(in super::super) fn try_emit_vex_operand(
        &mut self,
        block: &SmirBlock,
        index: usize,
        is_load: bool,
        addr: &Address,
        size: u32,
        result: OperandResult,
    ) -> Result<bool, LowerError> {
        const VEX_L: u8 = 0x04;

        let guest_pc = block.ops[index].guest_pc;
        let Some(source) = self.x86_instruction_bytes.get(&(block.id, guest_pc)) else {
            return Ok(false);
        };
        let mut bytes = source.as_slice().to_vec();
        let Some((payload, form)) = host_form(&bytes) else {
            return Ok(false);
        };
        if form.ignores_length {
            bytes[payload] &= !VEX_L;
        }
        let Some(instruction) = X86InstructionBytes::new(&bytes) else {
            return Ok(false);
        };
        let operand = OperandInstruction {
            guest_pc,
            is_load,
            size,
            alignment: 1,
            instruction,
            narrow_leaf: form.narrow_leaf && bytes[payload] & VEX_L == 0,
            result,
        };
        self.try_emit_operand_instruction(&operand, addr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[track_caller]
    fn check(bytes: &[u8], expected: Option<(usize, bool, bool)>) {
        let expected = expected.map(|(payload, ignores_length, narrow_leaf)| {
            let form = HostForm {
                ignores_length,
                narrow_leaf,
            };
            (payload, form)
        });
        assert_eq!(host_form(bytes), expected, "{bytes:02X?}");
    }

    #[test]
    fn scalar_instructions_ignore_the_vector_length() {
        check(&[0xC5, 0xEF, 0x58, 0x0E], Some((1, true, false))); // VADDSD
        check(&[0xC5, 0xED, 0x58, 0x0E], Some((1, false, false))); // VADDPD
        check(&[0xC5, 0xFE, 0x5B, 0x0E], Some((1, false, false))); // VCVTTPS2DQ
        check(&[0xC5, 0xFE, 0x12, 0x0E], Some((1, false, false))); // VMOVSLDUP
        check(&[0xC5, 0xFD, 0x2F, 0x0E], Some((1, true, false))); // VCOMISD
        // GS: VFMADD231SD
        let fma = [0x65, 0xC4, 0xE2, 0xED, 0xB9, 0x0E];
        check(&fma, Some((3, true, false)));
        // VFMADD231PD
        check(&[0xC4, 0xE2, 0xED, 0xB8, 0x0E], Some((2, false, false)));
        // VROUNDSD and VROUNDPD
        let round = [0xC4, 0xE3, 0x6D, 0x0B, 0x0E, 1];
        check(&round, Some((2, true, true)));
        let round = [0xC4, 0xE3, 0x7D, 0x09, 0x0E, 1];
        check(&round, Some((2, false, true)));
        check(&[0xC5, 0xEB, 0x2A, 0x0E], Some((1, true, true))); // VCVTSI2SD
    }

    #[test]
    fn other_encodings_have_no_form() {
        check(&[0xF2, 0x0F, 0x58, 0x0E], None);
        check(&[0x62, 0xF1, 0xFF, 0x08, 0x58, 0x0E], None);
        check(&[0xC5, 0xEF], None);
    }
}
