//! Prefix fields, operand bytes and deferred instruction fetch faults.

use rax_core::error::{Error, GuestMemoryFault, Result};
use rax_model_x86_64::apx::rex2_vector_fields;
use rax_model_x86_64::simd::alignment::needs_aligned_operand;

/// Maximum instruction length in bytes.
pub const MAX_INSN_LEN: usize = 15;

#[derive(Clone, Copy, Debug)]
pub enum DeferredFetchFault {
    Physical(GuestMemoryFault),
    Page { address: u64, error_code: u64 },
}

impl DeferredFetchFault {
    pub fn error(self) -> Error {
        match self {
            Self::Physical(fault) => fault.into(),
            Self::Page {
                address,
                error_code,
            } => Error::PageFault {
                vaddr: address,
                error_code,
            },
        }
    }
}

/// How an effective address of 16 or 32 bits becomes a linear address.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NarrowAddress {
    /// The bits of the effective address.
    pub(crate) mask: u64,
    pub(crate) segment_base: u64,
    /// The bits of the linear address.
    pub(crate) linear_mask: u64,
}

impl NarrowAddress {
    /// The linear address after a change of the effective address that `linear`
    /// belongs to by `delta`. The effective address wraps before the segment base
    /// is added.
    pub(crate) fn displace(self, linear: u64, delta: i64) -> u64 {
        let effective = linear
            .wrapping_sub(self.segment_base)
            .wrapping_add_signed(delta)
            & self.mask;
        self.segment_base.wrapping_add(effective) & self.linear_mask
    }
}

/// Decoded instruction context passed to instruction handlers.
pub struct InsnContext {
    /// Instruction bytes (fixed-size to avoid allocation)
    pub bytes: [u8; MAX_INSN_LEN],
    /// Actual number of valid bytes
    pub bytes_len: usize,
    pub cursor: usize,
    pub rex: Option<u8>,
    /// REX2 prefix state (if present) - APX extension
    pub rex2: Option<Rex2Prefix>,
    pub operand_size_override: bool,
    pub address_size_override: bool,
    pub rep_prefix: Option<u8>,
    pub op_size: u8,
    pub rip_relative_offset: usize,
    /// Segment override prefix (0x26=ES, 0x2E=CS, 0x36=SS, 0x3E=DS, 0x64=FS, 0x65=GS)
    pub segment_override: Option<u8>,
    /// EVEX prefix state (if present)
    pub evex: Option<EvexPrefix>,
    /// Primary opcode byte. Set by `step()` before dispatch so uniform-signature
    /// handler shims (resolved via the fn-pointer dispatch path) can recover the
    /// opcode-derived register / condition-code arguments without it being passed
    /// as a separate parameter.
    pub opcode: u8,
    /// True when the instruction carries a LOCK (0xF0) prefix.
    pub has_lock: bool,
    /// The memory operand has 16 bytes and must be aligned. The dispatchers of
    /// the legacy SSE instructions set this for `decode_modrm`.
    pub(crate) aligned_operand: bool,
    /// Set by `decode_modrm` for the memory operand of an EVEX instruction when
    /// its effective address has fewer than 64 bits.
    pub(crate) narrow_address: Option<NarrowAddress>,
    /// Set when `fetch` truncated the instruction-byte buffer because the
    /// instruction stream crossed from canonical into non-canonical linear space.
    /// When true, running past `bytes_len` surfaces #GP(0) — an architectural fault
    /// — instead of a fatal internal "instruction too short" error. See
    /// `out_of_bytes()`.
    pub boundary_gp: bool,
    pub boundary_fault: Option<DeferredFetchFault>,
}

/// REX2 prefix decoded fields (2-byte prefix for APX EGPR access)
/// Format: 0xD5 [M:R4:X4:B4:W:R:X:B]. Field names below preserve older
/// internal naming: r3/x3/b3 are the high (+16) extension bits, and r4/x4/b4
/// are the low (+8) extension bits.
#[derive(Clone, Copy, Debug)]
pub struct Rex2Prefix {
    /// M bit: opcode map select (0=legacy map, 1=0F map)
    pub m: bool,
    /// W bit: operand size (0=default, 1=64-bit)
    pub w: bool,
    /// High ModR/M reg extension bit (+16)
    pub r3: bool,
    /// High SIB index extension bit (+16)
    pub x3: bool,
    /// High ModR/M r/m or SIB base extension bit (+16)
    pub b3: bool,
    /// Low ModR/M reg extension bit (+8)
    pub r4: bool,
    /// Low SIB index extension bit (+8)
    pub x4: bool,
    /// Low ModR/M r/m extension bit (+8)
    pub b4: bool,
}

/// EVEX prefix decoded fields (4-byte prefix for AVX-512)
#[derive(Clone, Copy, Debug)]
pub struct EvexPrefix {
    /// R bit (inverted, extends ModR/M reg field to 4 bits)
    pub r: bool,
    /// X bit (inverted, extends SIB index field)
    pub x: bool,
    /// B bit (inverted, extends ModR/M r/m or SIB base)
    pub b: bool,
    /// R' bit (inverted, extends reg field to 5 bits for ZMM16-31)
    pub r_prime: bool,
    /// mm field (opcode map: 1=0F, 2=0F38, 3=0F3A, 5=MAP5, 6=MAP6)
    pub mm: u8,
    /// W bit (operand size: 0=32-bit, 1=64-bit elements)
    pub w: bool,
    /// vvvv field (inverted, non-destructive source register)
    pub vvvv: u8,
    /// pp field (implied prefix: 0=none, 1=66, 2=F3, 3=F2)
    pub pp: u8,
    /// z bit (zeroing-masking: 0=merge, 1=zero)
    pub z: bool,
    /// L'L field (vector length: 0=128, 1=256, 2=512)
    pub ll: u8,
    /// b bit (broadcast/rounding control)
    pub broadcast: bool,
    /// V' bit (inverted, extends vvvv to 5 bits)
    pub v_prime: bool,
    /// aaa field (opmask register k0-k7)
    pub aaa: u8,
    // APX-specific fields
    /// B4 bit (P0[3], extends a general register or a base in ModRM.rm to
    /// R16-R31). False without APX.
    pub b4: bool,
    /// X4 bit (P1[2], inverted, extends an SIB index to R16-R31). True without
    /// APX.
    pub x4: bool,
    /// ND bit (New Data Destination - 3-operand form)
    pub nd: bool,
    /// NF bit (No Flags - suppress RFLAGS updates)
    pub nf: bool,
    /// APX mode indicator (for EVEX-encoded GPR instructions)
    pub apx_mode: bool,
}

impl InsnContext {
    /// Record whether the memory operand of a legacy SSE instruction must be
    /// aligned. `map` is 1 for 0F, 2 for 0F38 and 3 for 0F3A.
    #[inline(always)]
    pub(crate) fn set_operand_alignment(&mut self, map: u8, opcode: u8) {
        self.aligned_operand =
            needs_aligned_operand(map, opcode, self.operand_size_override, self.rep_prefix);
    }

    /// Get REX.W flag.
    #[inline(always)]
    pub fn rex_w(&self) -> bool {
        self.rex.map_or(false, |r| r & 0x08 != 0)
    }

    /// Get REX.R flag (extends ModR/M reg field).
    #[inline(always)]
    pub fn rex_r(&self) -> u8 {
        self.rex.map_or(0, |r| (r & 0x04) << 1)
    }

    /// Get REX.B flag (extends ModR/M r/m field or opcode reg).
    #[inline(always)]
    pub fn rex_b(&self) -> u8 {
        self.rex.map_or(0, |r| (r & 0x01) << 3)
    }

    // =========================================================================
    // REX2 helper methods (APX)
    // =========================================================================

    /// Check if REX2 prefix is present
    #[inline(always)]
    pub fn has_rex2(&self) -> bool {
        self.rex2.is_some()
    }

    /// Check if any REX-type prefix is present (REX or REX2)
    #[inline(always)]
    pub fn has_any_rex(&self) -> bool {
        self.rex.is_some() || self.rex2.is_some()
    }

    /// Get REX2.W flag (64-bit operand size)
    #[inline(always)]
    pub fn rex2_w(&self) -> bool {
        self.rex2.map_or(false, |r| r.w)
    }

    /// Get W flag from either REX or REX2
    #[inline(always)]
    pub fn any_rex_w(&self) -> bool {
        self.rex_w() || self.rex2_w()
    }

    /// Get REX2.M flag (opcode map: 0=legacy, 1=0F map)
    #[inline(always)]
    pub fn rex2_m(&self) -> bool {
        self.rex2.map_or(false, |r| r.m)
    }

    /// Get full 5-bit reg extension from REX2.
    #[inline(always)]
    pub fn rex2_r(&self) -> u8 {
        self.rex2.map_or(0, |r| {
            let r3 = if r.r3 { 16 } else { 0 };
            let r4 = if r.r4 { 8 } else { 0 };
            r3 | r4
        })
    }

    /// Get full 5-bit r/m extension from REX2.
    #[inline(always)]
    pub fn rex2_b(&self) -> u8 {
        self.rex2.map_or(0, |r| {
            let b3 = if r.b3 { 16 } else { 0 };
            let b4 = if r.b4 { 8 } else { 0 };
            b3 | b4
        })
    }

    /// Get full 5-bit index extension from REX2.
    #[inline(always)]
    pub fn rex2_x(&self) -> u8 {
        self.rex2.map_or(0, |r| {
            let x3 = if r.x3 { 16 } else { 0 };
            let x4 = if r.x4 { 8 } else { 0 };
            x3 | x4
        })
    }

    /// Clear the REX2 bits that the instruction `opcode` of map 0F ignores,
    /// because their field of ModR/M addresses one of 16 vector registers. The
    /// ModR/M byte is the next one.
    #[inline(always)]
    pub(crate) fn ignore_rex2_vector_bits(&mut self, opcode: u8) {
        let Some(rex2) = &mut self.rex2 else {
            return;
        };
        let fields = rex2_vector_fields(opcode, self.rep_prefix);
        let modrm = self.bytes[..self.bytes_len].get(self.cursor);
        if fields.reg {
            rex2.r3 = false;
        }
        if fields.rm && modrm.is_some_and(|modrm| modrm >> 6 == 3) {
            rex2.b3 = false;
        }
    }

    /// Get combined reg extension from REX or REX2
    #[inline(always)]
    pub fn any_rex_r(&self) -> u8 {
        if self.rex2.is_some() {
            self.rex2_r()
        } else {
            self.rex_r()
        }
    }

    /// Get combined r/m extension from REX or REX2
    #[inline(always)]
    pub fn any_rex_b(&self) -> u8 {
        if self.rex2.is_some() {
            self.rex2_b()
        } else {
            self.rex_b()
        }
    }

    // =========================================================================
    // EVEX helper methods
    // =========================================================================

    /// Get full 5-bit destination register (ModR/M reg extended by EVEX.R and EVEX.R')
    pub fn evex_dest_reg(&self) -> u8 {
        if let Some(evex) = &self.evex {
            // reg field from ModR/M (3 bits) + R (bit 3) + R' (bit 4)
            let r_ext = if evex.r { 0 } else { 8 };
            let r_prime_ext = if evex.r_prime { 0 } else { 16 };
            r_ext | r_prime_ext
        } else {
            self.rex_r()
        }
    }

    /// Get full 5-bit source register (EVEX.vvvv extended by EVEX.V')
    pub fn evex_vvvv(&self) -> u8 {
        if let Some(evex) = &self.evex {
            // vvvv is inverted, V' extends to 5 bits
            let v_prime_ext = if evex.v_prime { 0 } else { 16 };
            (evex.vvvv ^ 0xF) | v_prime_ext
        } else {
            0
        }
    }

    /// Get full 5-bit r/m register (extended by EVEX.B and EVEX.X for certain encodings)
    /// For APX mode, uses B4 bit for EGPR extension
    pub fn evex_rm_reg(&self) -> u8 {
        if let Some(evex) = &self.evex {
            let b_ext = if evex.b { 0 } else { 8 };
            // For APX, P0[3] is the non-inverted B4 bit; for vector EVEX,
            // X is the inverted high extension bit used by some encodings.
            let high_ext = if evex.apx_mode {
                if evex.b4 { 16 } else { 0 }
            } else {
                if evex.x { 0 } else { 16 }
            };
            b_ext | high_ext
        } else {
            self.rex_b()
        }
    }

    /// Get full 5-bit SIB index register. X4 is 1 without APX.
    pub fn evex_index_reg(&self) -> u8 {
        if let Some(evex) = &self.evex {
            let x_ext = if evex.x { 0 } else { 8 };
            let x4_ext = if evex.x4 { 0 } else { 16 };
            x_ext | x4_ext
        } else {
            // Fall back to REX.X
            self.rex.map_or(0, |r| (r & 0x02) << 2)
        }
    }

    /// Get vector length from EVEX.L'L (0=128, 1=256, 2=512 bits)
    pub fn evex_vl(&self) -> u16 {
        if let Some(evex) = &self.evex {
            match evex.ll {
                0 => 128,
                1 => 256,
                2 => 512,
                _ => 128,
            }
        } else {
            128
        }
    }

    /// Check if EVEX zeroing-masking is enabled
    pub fn evex_zeroing(&self) -> bool {
        self.evex.map_or(false, |e| e.z)
    }

    /// Get opmask register index (k0-k7)
    pub fn evex_mask(&self) -> u8 {
        self.evex.map_or(0, |e| e.aaa)
    }

    /// Check if EVEX broadcast is enabled
    pub fn evex_broadcast(&self) -> bool {
        self.evex.map_or(false, |e| e.broadcast)
    }

    /// Get EVEX.W bit (element width)
    pub fn evex_w(&self) -> bool {
        self.evex.map_or(false, |e| e.w)
    }

    // =========================================================================
    // APX-specific helper methods
    // =========================================================================

    /// Check if this is an APX (EVEX-encoded GPR) instruction
    #[inline(always)]
    pub fn is_apx(&self) -> bool {
        self.evex.map_or(false, |e| e.apx_mode)
    }

    /// Check if NDD (New Data Destination) mode is enabled
    /// In NDD mode, the vvvv field specifies a separate destination register
    #[inline(always)]
    pub fn apx_ndd(&self) -> bool {
        self.evex.map_or(false, |e| e.nd)
    }

    /// Check if NF (No Flags) mode is enabled
    /// In NF mode, arithmetic operations don't update RFLAGS
    #[inline(always)]
    pub fn apx_nf(&self) -> bool {
        self.evex.map_or(false, |e| e.nf)
    }

    /// Get the NDD destination register (from vvvv field with V4 extension)
    /// Only valid when apx_ndd() returns true
    #[inline(always)]
    pub fn apx_ndd_reg(&self) -> u8 {
        self.evex_vvvv()
    }

    /// Report a fetch fault only when the instruction needs a missing byte.
    /// A noncanonical boundary raises #GP(0), and so does an instruction of more
    /// than 15 bytes (Intel SDM 086 Vol. 3A, 7.15, #GP). For a page or physical
    /// memory fault, preserve the address and error details supplied by the
    /// fetcher.
    #[inline]
    pub fn out_of_bytes(&self) -> Error {
        if self.boundary_gp || self.bytes_len == MAX_INSN_LEN {
            Error::GeneralProtection { error_code: 0 }
        } else if let Some(fault) = self.boundary_fault {
            fault.error()
        } else {
            Error::Emulator("instruction too short".to_string())
        }
    }

    /// Consume and return the next byte.
    #[inline(always)]
    pub fn consume_u8(&mut self) -> Result<u8> {
        if self.cursor >= self.bytes_len {
            return Err(self.out_of_bytes());
        }
        let b = self.bytes[self.cursor];
        self.cursor += 1;
        Ok(b)
    }

    /// Peek at the next byte without consuming.
    #[inline(always)]
    #[allow(dead_code)]
    pub fn peek_u8(&self) -> Result<u8> {
        if self.cursor >= self.bytes_len {
            return Err(self.out_of_bytes());
        }
        Ok(self.bytes[self.cursor])
    }

    /// Consume and return a little-endian u16.
    #[inline(always)]
    pub fn consume_u16(&mut self) -> Result<u16> {
        if self.cursor + 2 > self.bytes_len {
            return Err(self.out_of_bytes());
        }
        let val = u16::from_le_bytes([self.bytes[self.cursor], self.bytes[self.cursor + 1]]);
        self.cursor += 2;
        Ok(val)
    }

    /// Consume and return a little-endian u32.
    #[inline(always)]
    pub fn consume_u32(&mut self) -> Result<u32> {
        if self.cursor + 4 > self.bytes_len {
            return Err(self.out_of_bytes());
        }
        let val = u32::from_le_bytes([
            self.bytes[self.cursor],
            self.bytes[self.cursor + 1],
            self.bytes[self.cursor + 2],
            self.bytes[self.cursor + 3],
        ]);
        self.cursor += 4;
        Ok(val)
    }

    /// Consume and return a little-endian u64.
    #[inline(always)]
    pub fn consume_u64(&mut self) -> Result<u64> {
        if self.cursor + 8 > self.bytes_len {
            return Err(self.out_of_bytes());
        }
        let val = u64::from_le_bytes([
            self.bytes[self.cursor],
            self.bytes[self.cursor + 1],
            self.bytes[self.cursor + 2],
            self.bytes[self.cursor + 3],
            self.bytes[self.cursor + 4],
            self.bytes[self.cursor + 5],
            self.bytes[self.cursor + 6],
            self.bytes[self.cursor + 7],
        ]);
        self.cursor += 8;
        Ok(val)
    }

    /// Read an immediate value of the specified size.
    pub fn consume_imm(&mut self, size: u8) -> Result<u64> {
        match size {
            1 => Ok(self.consume_u8()? as u64),
            2 => Ok(self.consume_u16()? as u64),
            4 => Ok(self.consume_u32()? as u64),
            8 => Ok(self.consume_u64()?),
            _ => Err(Error::Emulator(format!("invalid immediate size: {}", size))),
        }
    }
}
