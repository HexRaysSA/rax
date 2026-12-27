//! Fields of the EVEX instructions that the split lowerer executes.

use rax_smir::ir::X86InstructionBytes;

/// Decoded EVEX prefix, opcode and operands.
///
/// Register numbers cover 0 to 31. The lifter has accepted the encoding, so
/// reserved fields are not checked again.
#[derive(Clone, Copy, Debug)]
pub(super) struct Evex {
    /// Legacy prefixes in front of the EVEX prefix.
    pub(super) lead: usize,
    /// Opcode map: 1 is 0F, 2 is 0F38, 3 is 0F3A.
    pub(super) map: u8,
    /// Mandatory prefix: 0 none, 1 is 66, 2 is F3, 3 is F2.
    pub(super) pp: u8,
    pub(super) w: bool,
    pub(super) opcode: u8,
    /// `ModRM.reg` with its extension bits.
    pub(super) reg: u8,
    /// `ModRM.rm` with its extension bits, for a vector register operand.
    pub(super) rm: u8,
    /// `ModRM.rm` with its extension bits, for a general register operand.
    pub(super) rm_general: u8,
    /// Second source register, `V'vvvv`.
    pub(super) source: u8,
    /// Opcode extension or opmask number in `ModRM.reg`.
    pub(super) extension: u8,
    pub(super) memory: bool,
    /// Broadcast for a memory operand; rounding control or exception
    /// suppression for a register operand.
    pub(super) b: bool,
    /// `L'L`: the vector length, or the rounding mode with `b` and a register.
    pub(super) length: u8,
    pub(super) zeroing: bool,
    /// Writemask register. Zero selects all elements.
    pub(super) mask: u8,
    /// Last byte of the instruction, for opcodes with an immediate.
    pub(super) immediate: u8,
}

impl Evex {
    /// `None` for an instruction without an EVEX prefix, and for the 256-bit
    /// embedded rounding of AVX10.2.
    pub(super) fn parse(insn: &X86InstructionBytes, mode64: bool) -> Option<Self> {
        let bytes = insn.as_slice();
        let lead = bytes
            .iter()
            .position(|byte| !matches!(byte, 0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x67))?;
        let &[0x62, p0, p1, p2, opcode, modrm, ..] = &bytes[lead..] else {
            return None;
        };
        // Outside 64-bit mode, 62 is BOUND unless these bits form a register
        // operand.
        if !mode64 && p0 & 0xC0 != 0xC0 {
            return None;
        }
        // The prefix holds the extension bits inverted.
        let bit = |byte: u8, position: u8, value: u8| {
            if byte >> position & 1 == 0 { value } else { 0 }
        };
        let memory = modrm >> 6 != 3;
        let b = p2 & 0x10 != 0;
        let length = p2 >> 5 & 3;
        if b && !memory {
            if p1 & 0x04 == 0 {
                return None;
            }
        } else if length == 3 {
            return None;
        }
        let numbers = if mode64 { 0x1F } else { 0x07 };
        Some(Self {
            lead,
            map: p0 & 7,
            pp: p1 & 3,
            w: p1 & 0x80 != 0,
            opcode,
            reg: ((modrm >> 3 & 7) | bit(p0, 7, 8) | bit(p0, 4, 16)) & numbers,
            rm: ((modrm & 7) | bit(p0, 5, 8) | bit(p0, 6, 16)) & numbers,
            // B4 of the APX registers is not inverted.
            rm_general: ((modrm & 7) | bit(p0, 5, 8) | (p0 << 1 & 16)) & numbers,
            source: ((!p1 >> 3 & 15) | bit(p2, 3, 16)) & numbers,
            extension: modrm >> 3 & 7,
            memory,
            b,
            length,
            zeroing: p2 & 0x80 != 0,
            mask: p2 & 7,
            immediate: *bytes.last()?,
        })
    }

    /// Fields of an operation on vectors of up to `bytes` bytes that has no
    /// register operands.
    pub(super) fn without_operands(bytes: u32) -> Self {
        Self {
            lead: 0,
            map: 0,
            pp: 0,
            w: false,
            opcode: 0,
            reg: 16,
            rm: 16,
            rm_general: 16,
            source: 16,
            extension: 0,
            memory: true,
            b: false,
            length: (bytes.max(16) / 32) as u8,
            zeroing: false,
            mask: 0,
            immediate: 0,
        }
    }

    /// Whether the operation uses a rounding mode or an exception behavior of
    /// its own. The vector then has 512 bits.
    pub(super) fn overrides_mxcsr(&self) -> bool {
        self.b && !self.memory
    }

    /// Vector length in bytes.
    pub(super) fn vector_bytes(&self) -> u32 {
        if self.overrides_mxcsr() {
            64
        } else {
            16 << self.length
        }
    }

    /// Element size in bytes that `EVEX.W` selects for D/Q and PS/PD opcodes.
    pub(super) fn wide_element(&self) -> u32 {
        if self.w { 8 } else { 4 }
    }
}
