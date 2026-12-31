//! Prefix decoding and instruction metadata shared by execution and analysis.

mod address;
mod context;
mod dispatch;
pub(crate) mod forms;
pub mod metadata;

pub(crate) use address::{MemoryOperand, Operand};
pub use context::{DeferredFetchFault, EvexPrefix, InsnContext, MAX_INSN_LEN, Rex2Prefix};
pub(crate) use dispatch::{StateTransfer, group_15_memory_is_reserved};

use rax_core::error::{Error, Result};
use rax_model_x86_64::apx::rex2_reserved_opcode_len;

/// Lookup table for prefix detection (256 bytes, index = byte value).
/// Value is 1 if the byte is a prefix, 0 otherwise.
static PREFIX_LUT: [u8; 256] = {
    let mut lut = [0u8; 256];
    // Segment overrides
    lut[0x26] = 1;
    lut[0x2E] = 1;
    lut[0x36] = 1;
    lut[0x3E] = 1;
    lut[0x64] = 1;
    lut[0x65] = 1;
    // Operand/address size
    lut[0x66] = 1;
    lut[0x67] = 1;
    // LOCK, REP
    lut[0xF0] = 1;
    lut[0xF2] = 1;
    lut[0xF3] = 1;
    // REX (0x40-0x4F)
    lut[0x40] = 1;
    lut[0x41] = 1;
    lut[0x42] = 1;
    lut[0x43] = 1;
    lut[0x44] = 1;
    lut[0x45] = 1;
    lut[0x46] = 1;
    lut[0x47] = 1;
    lut[0x48] = 1;
    lut[0x49] = 1;
    lut[0x4A] = 1;
    lut[0x4B] = 1;
    lut[0x4C] = 1;
    lut[0x4D] = 1;
    lut[0x4E] = 1;
    lut[0x4F] = 1;
    // REX2 (0xD5) - APX extended prefix
    lut[0xD5] = 1;
    lut
};

pub struct Decoder;

impl Decoder {
    /// Check if byte is a prefix using LUT (faster than match).
    #[inline(always)]
    fn is_prefix(b: u8) -> bool {
        PREFIX_LUT[b as usize] != 0
    }

    /// Decode instruction prefixes and return context.
    #[inline]
    pub fn decode_prefixes(
        bytes: [u8; MAX_INSN_LEN],
        bytes_len: usize,
        boundary_gp: bool,
        is_long_mode: bool,
    ) -> Result<InsnContext> {
        Self::decode_prefixes_with_fault(bytes, bytes_len, boundary_gp, is_long_mode, None)
    }

    pub fn decode_prefixes_with_fault(
        bytes: [u8; MAX_INSN_LEN],
        bytes_len: usize,
        boundary_gp: bool,
        is_long_mode: bool,
        boundary_fault: Option<DeferredFetchFault>,
    ) -> Result<InsnContext> {
        if bytes_len == 0 {
            // A zero-length fetch only reaches here defensively; a non-canonical
            // RIP is already surfaced as #GP by fetch(). Preserve boundary_gp so
            // the fault, if any, is the architectural #GP rather than a fatal error.
            if boundary_gp {
                return Err(Error::GeneralProtection { error_code: 0 });
            }
            if let Some(fault) = boundary_fault {
                return Err(fault.error());
            }
            return Err(Error::Emulator("instruction too short".to_string()));
        }

        // Fast path: most instructions have no prefixes
        let first = bytes[0];

        if !Self::is_prefix(first) {
            return Ok(InsnContext {
                bytes,
                bytes_len,
                cursor: 0,
                rex: None,
                rex2: None,
                operand_size_override: false,
                address_size_override: false,
                rep_prefix: None,
                op_size: 4,
                rip_relative_offset: 0,
                segment_override: None,
                evex: None,
                opcode: 0,
                has_lock: false,
                aligned_operand: false,
                narrow_address: None,
                boundary_gp,
                boundary_fault,
            });
        }

        // Has prefix(es) - parse them
        let mut ctx = InsnContext {
            bytes,
            bytes_len,
            cursor: 0,
            rex: None,
            rex2: None,
            operand_size_override: false,
            address_size_override: false,
            rep_prefix: None,
            op_size: 4,
            rip_relative_offset: 0,
            segment_override: None,
            evex: None,
            opcode: 0,
            has_lock: false,
            aligned_operand: false,
            narrow_address: None,
            boundary_gp,
            boundary_fault,
        };

        loop {
            if ctx.cursor >= ctx.bytes_len {
                return Err(ctx.out_of_bytes());
            }
            let b = ctx.bytes[ctx.cursor];
            match b {
                0x66 => {
                    ctx.rex = None;
                    ctx.operand_size_override = true;
                }
                0x67 => {
                    ctx.rex = None;
                    ctx.address_size_override = true;
                }
                // REX prefixes exist ONLY in 64-bit mode. In 16/32-bit (real or
                // protected) mode, 0x40-0x4F are INC/DEC r16/r32 opcodes — stop
                // prefix scanning and let the opcode decoder handle them.
                0x40..=0x4F if is_long_mode => ctx.rex = Some(b),
                0xD5 => {
                    // REX2 (APX) only exists in 64-bit mode. Outside long mode,
                    // 0xD5 is the AAD opcode, so stop prefix scanning here and let
                    // the opcode decoder dispatch it (cursor stays on 0xD5).
                    if !is_long_mode {
                        break;
                    }
                    // REX2 prefix: 0xD5 [M:R4:X4:B4:W:R:X:B]
                    // REX2 must be the last prefix before the opcode
                    ctx.cursor += 1;
                    if ctx.cursor >= ctx.bytes_len {
                        return Err(ctx.out_of_bytes());
                    }
                    let payload = ctx.bytes[ctx.cursor];
                    // Decode REX2 payload: [M:R4:X4:B4:W:R:X:B].
                    // Extension bits are non-inverted; see LLVM's APX decoder.
                    ctx.rex2 = Some(Rex2Prefix {
                        m: (payload & 0x80) != 0,  // bit 7: map select
                        r3: (payload & 0x40) != 0, // bit 6: R4 (+16)
                        x3: (payload & 0x20) != 0, // bit 5: X4 (+16)
                        b3: (payload & 0x10) != 0, // bit 4: B4 (+16)
                        w: (payload & 0x08) != 0,  // bit 3: W (operand size)
                        r4: (payload & 0x04) != 0, // bit 2: R (+8)
                        x4: (payload & 0x02) != 0, // bit 1: X (+8)
                        b4: (payload & 0x01) != 0, // bit 0: B (+8)
                    });
                    ctx.cursor += 1;
                    // REX2 is always the last prefix
                    break;
                }
                // LOCK prefix. Dispatch rejects it where it is not legal.
                0xF0 => {
                    ctx.rex = None;
                    ctx.has_lock = true;
                }
                0xF2 | 0xF3 => {
                    ctx.rex = None;
                    ctx.rep_prefix = Some(b);
                }
                0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 => {
                    ctx.rex = None;
                    ctx.segment_override = Some(b);
                }
                _ => break,
            }
            ctx.cursor += 1;
        }

        Ok(ctx)
    }

    /// Decide whether a LOCK-prefixed instruction is legal. Pure decode-time
    /// inspection of the opcode plus (where relevant) the ModR/M byte.
    pub fn lock_is_legal(ctx: &InsnContext, opcode: u8) -> bool {
        // For two-byte opcodes the primary byte is 0x0F and the real opcode /
        // ModR/M follow it; for single-byte opcodes the ModR/M (if any) sits at
        // the cursor. Resolve the effective opcode and the ModR/M offset.
        let (eff_opcode, modrm_off, two_byte) = if opcode == 0x0F {
            (
                ctx.bytes.get(ctx.cursor).copied().unwrap_or(0),
                ctx.cursor + 1,
                true,
            )
        } else {
            (opcode, ctx.cursor, false)
        };

        let modrm = ctx.bytes.get(modrm_off).copied().unwrap_or(0);
        // LOCK is only ever legal with a memory destination (ModR/M mod != 3).
        let mem_dest = (modrm >> 6) != 3;
        let reg_field = (modrm >> 3) & 0x07;

        if two_byte {
            match eff_opcode {
                // CMPXCHG r/m, r
                0xB0 | 0xB1 => mem_dest,
                // XADD r/m, r
                0xC0 | 0xC1 => mem_dest,
                // BTS / BTR / BTC (register-source forms)
                0xAB | 0xB3 | 0xBB => mem_dest,
                // Group 8 (0F BA) /5 BTS, /6 BTR, /7 BTC; /4 BT is NOT lockable.
                0xBA => mem_dest && matches!(reg_field, 5 | 6 | 7),
                // Group 9 (0F C7) /1 = CMPXCHG8B / CMPXCHG16B.
                0xC7 => mem_dest && reg_field == 1,
                _ => false,
            }
        } else {
            match eff_opcode {
                // ADD/ADC/AND/OR/SBB/SUB/XOR r/m, r (and the byte forms).
                0x00 | 0x01 // ADD
                | 0x08 | 0x09 // OR
                | 0x10 | 0x11 // ADC
                | 0x18 | 0x19 // SBB
                | 0x20 | 0x21 // AND
                | 0x28 | 0x29 // SUB
                | 0x30 | 0x31 // XOR
                    => mem_dest,
                // XCHG r/m, r (always implicitly locked; LOCK is also accepted).
                0x86 | 0x87 => mem_dest,
                // Group 1 (0x80/0x81/0x82/0x83): /0 ADD /1 OR /2 ADC /3 SBB
                // /4 AND /5 SUB /6 XOR are lockable; /7 CMP is NOT.
                0x80 | 0x81 | 0x82 | 0x83 => mem_dest && reg_field != 7,
                // Group 3 (0xF6/0xF7): /2 NOT and /3 NEG are lockable; the
                // others (TEST/MUL/IMUL/DIV/IDIV) are not.
                0xF6 | 0xF7 => mem_dest && matches!(reg_field, 2 | 3),
                // Group 4 (0xFE): /0 INC, /1 DEC.
                0xFE => mem_dest && matches!(reg_field, 0 | 1),
                // Group 5 (0xFF): /0 INC, /1 DEC are lockable; CALL/JMP/PUSH
                // are not.
                0xFF => mem_dest && matches!(reg_field, 0 | 1),
                _ => false,
            }
        }
    }
}

#[cfg(test)]
mod tests;
