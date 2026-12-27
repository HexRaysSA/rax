//! decode/prefix.rs

use crate::lift::x86_64::*;

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{X86SsePrefix, X86VecMap};
use crate::lift::LiftError;
use rax_model_x86_64::apx::VectorFields;
use rax_model_x86_64::simd::operand_size::w_sizes_general_operand;
use rax_model_x86_64::simd::register_fields::{
    evex_reg_is_general, evex_rm_is_general, evex_vvvv_is_unused, vex_vvvv_is_unused,
};

// ============================================================================
// Prefix Decoding
// ============================================================================

/// Lookup table for prefix detection
pub(crate) static PREFIX_LUT: [u8; 256] = {
    let mut lut = [0u8; 256];
    // Segment overrides
    lut[0x26] = 1; // ES
    lut[0x2E] = 1; // CS
    lut[0x36] = 1; // SS
    lut[0x3E] = 1; // DS
    lut[0x64] = 1; // FS
    lut[0x65] = 1; // GS
    // Operand/address size
    lut[0x66] = 1;
    lut[0x67] = 1;
    // LOCK, REP
    lut[0xF0] = 1;
    lut[0xF2] = 1;
    lut[0xF3] = 1;
    // REX (0x40-0x4F)
    let mut i = 0x40u8;
    while i <= 0x4F {
        lut[i as usize] = 1;
        i += 1;
    }
    // REX2 (APX)
    lut[0xD5] = 1;
    lut
};

/// Decoded APX REX2 prefix state.
///
/// Payload layout follows LLVM/Intel APX encoding: `M R4 X4 B4 W R3 X3 B3`.
/// The `*_hi` bits add 16 and the `*_lo` bits add 8 to the corresponding
/// ModR/M, SIB, or opcode-register field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rex2Prefix {
    pub m: bool,
    pub w: bool,
    pub r_hi: bool,
    pub x_hi: bool,
    pub b_hi: bool,
    pub r_lo: bool,
    pub x_lo: bool,
    pub b_lo: bool,
}

impl Rex2Prefix {
    #[inline]
    pub(crate) fn r_ext(self) -> u8 {
        (if self.r_hi { 16 } else { 0 }) | (if self.r_lo { 8 } else { 0 })
    }

    #[inline]
    pub(crate) fn x_ext(self) -> u8 {
        (if self.x_hi { 16 } else { 0 }) | (if self.x_lo { 8 } else { 0 })
    }

    #[inline]
    pub(crate) fn b_ext(self) -> u8 {
        (if self.b_hi { 16 } else { 0 }) | (if self.b_lo { 8 } else { 0 })
    }

    /// The prefix without the bits R4 and B4 that the instruction ignores,
    /// because their field of ModR/M is one of the vector `fields`.
    pub(crate) fn without_vector_bits(self, fields: VectorFields, modrm: Option<u8>) -> Self {
        let has_register = modrm.is_some_and(|modrm| modrm >> 6 == 3);
        Self {
            r_hi: self.r_hi && !fields.reg,
            b_hi: self.b_hi && !(fields.rm && has_register),
            ..self
        }
    }
}

/// Decoded x86 instruction prefix state
#[derive(Clone, Debug, Default)]
pub struct X86Prefix {
    /// REX prefix if present
    pub rex: Option<u8>,
    /// REX2 prefix if present (APX)
    pub rex2: Option<Rex2Prefix>,
    /// Operand size override (0x66)
    pub operand_size_override: bool,
    /// Address size override (0x67)
    pub address_size_override: bool,
    /// REP/REPNE prefix
    pub rep_prefix: Option<u8>,
    /// Segment override
    pub segment_override: Option<u8>,
    /// LOCK prefix
    pub lock: bool,
    /// Fifth EVEX memory-base bit (Intel APX EVEX.B4). This is consumed only
    /// for ModR/M memory addressing; register r/m operands retain ordinary
    /// EVEX vector-register extension semantics.
    pub(crate) evex_mem_base_high: bool,
    /// Fifth EVEX memory-index bit (Intel APX EVEX.X4 = !EVEX.U).
    pub(crate) evex_mem_index_high: bool,
    /// Whether ModRM.reg selects one of the general registers R16 to R31.
    pub(crate) evex_gpr_reg_high: bool,
    /// Whether ModRM.rm selects one of the general registers R16 to R31.
    pub(crate) evex_gpr_rm_high: bool,
    /// Architectural decode/lift mode (`Mode64` or `Mode32`).
    pub mode: X86LiftMode,
    /// Cursor position after prefixes
    pub cursor: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VecEncodingKind {
    Vex,
    Evex,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct VecPrefix {
    pub(crate) encoding: VecEncodingKind,
    pub(crate) map: X86VecMap,
    pub(crate) pp: X86SsePrefix,
    pub(crate) width: VecWidth,
    pub(crate) l_bits: u8,
    pub(crate) w: bool,
    pub(crate) vvvv: u8,
    pub(crate) rex: Option<u8>,
    pub(crate) aaa: u8,
    pub(crate) zeroing: bool,
    pub(crate) b: bool,
    pub(crate) reg_high: bool,
    pub(crate) rm_high: bool,
    pub(crate) mem_base_high: bool,
    pub(crate) mem_index_high: bool,
    /// Extensions of ModRM.reg and ModRM.rm to the general registers R16 to
    /// R31. `reg_high` and `rm_high` extend vector registers.
    pub(crate) gpr_reg_high: bool,
    pub(crate) gpr_rm_high: bool,
    pub(crate) v_high: bool,
    pub(crate) address_size_override: bool,
    pub(crate) segment_override: Option<u8>,
    pub(crate) mode: X86LiftMode,
    pub(crate) bytes: usize,
}

impl VecPrefix {
    pub(crate) fn modrm_prefix(&self, cursor: usize) -> X86Prefix {
        X86Prefix {
            rex: self.rex,
            address_size_override: self.address_size_override,
            segment_override: self.segment_override,
            evex_mem_base_high: self.mem_base_high,
            evex_mem_index_high: self.mem_index_high,
            evex_gpr_reg_high: self.gpr_reg_high,
            evex_gpr_rm_high: self.gpr_rm_high,
            mode: self.mode,
            cursor,
            ..X86Prefix::default()
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum VecPrefixDecode {
    Prefix(VecPrefix),
    InvalidOpcode { bytes_consumed: usize },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ApxEvexPrefix {
    pub(crate) bytes: usize,
    pub(crate) address_size_override: bool,
    pub(crate) segment_override: Option<u8>,
    pub(crate) r: bool,
    pub(crate) x: bool,
    pub(crate) vvvv: u8,
    pub(crate) r_prime: bool,
    pub(crate) v_prime: bool,
    pub(crate) w: bool,
    pub(crate) pp: u8,
    pub(crate) operand_size_override: bool,
    pub(crate) nd: bool,
    pub(crate) nf: bool,
    pub(crate) z: bool,
    pub(crate) ll: u8,
    pub(crate) aaa: u8,
    pub(crate) b: bool,
    pub(crate) b4: bool,
    pub(crate) x4: bool,
}

impl ApxEvexPrefix {
    pub(crate) fn rm_ext(self) -> u8 {
        let b_ext = if self.b { 0 } else { 8 };
        let b4_ext = if self.b4 { 16 } else { 0 };
        b_ext | b4_ext
    }

    pub(crate) fn reg_ext(self) -> u8 {
        let r_ext = if self.r { 0 } else { 8 };
        let r_prime_ext = if self.r_prime { 0 } else { 16 };
        r_ext | r_prime_ext
    }

    pub(crate) fn index_ext(self) -> u8 {
        let x_ext = if self.x { 0 } else { 8 };
        let x4_ext = if self.x4 { 0 } else { 16 };
        x_ext | x4_ext
    }

    pub(crate) fn vvvv_reg(self) -> u8 {
        let v_prime_ext = if self.v_prime { 0 } else { 16 };
        (self.vvvv ^ 0x0F) | v_prime_ext
    }

    pub(crate) fn op_size(self, is_byte: bool) -> u8 {
        if is_byte {
            1
        } else if self.w {
            8
        } else if self.operand_size_override {
            2
        } else {
            4
        }
    }

    pub(crate) fn flags(self) -> FlagUpdate {
        if self.nf {
            FlagUpdate::None
        } else {
            FlagUpdate::All
        }
    }

    pub(crate) fn ccmp_cond(self) -> u8 {
        ((self.v_prime as u8) << 3) | self.aaa
    }

    pub(crate) fn ccmp_default_flags(self) -> u8 {
        self.vvvv
    }

    pub(crate) fn as_modrm_prefix(self, cursor: usize) -> X86Prefix {
        X86Prefix {
            rex2: Some(Rex2Prefix {
                m: false,
                w: self.w,
                r_hi: (self.reg_ext() & 16) != 0,
                x_hi: (self.index_ext() & 16) != 0,
                b_hi: (self.rm_ext() & 16) != 0,
                r_lo: (self.reg_ext() & 8) != 0,
                x_lo: (self.index_ext() & 8) != 0,
                b_lo: (self.rm_ext() & 8) != 0,
            }),
            cursor,
            operand_size_override: self.operand_size_override,
            address_size_override: self.address_size_override,
            segment_override: self.segment_override,
            ..X86Prefix::default()
        }
    }
}

impl X86Prefix {
    /// Get REX.W flag
    #[inline]
    pub fn rex_w(&self) -> bool {
        self.rex2
            .map_or_else(|| self.rex.map_or(false, |r| r & 0x08 != 0), |r| r.w)
    }

    /// Get REX.R flag (extends ModR/M reg field)
    #[inline]
    pub fn rex_r(&self) -> u8 {
        self.rex2
            .map_or_else(|| self.rex.map_or(0, |r| (r & 0x04) << 1), |r| r.r_ext())
    }

    /// Get REX.X flag (extends SIB index field)
    #[inline]
    pub fn rex_x(&self) -> u8 {
        self.rex2
            .map_or_else(|| self.rex.map_or(0, |r| (r & 0x02) << 2), |r| r.x_ext())
    }

    /// Get REX.B flag (extends ModR/M r/m or opcode reg)
    #[inline]
    pub fn rex_b(&self) -> u8 {
        self.rex2
            .map_or_else(|| self.rex.map_or(0, |r| (r & 0x01) << 3), |r| r.b_ext())
    }

    /// Check if any REX prefix is present
    #[inline]
    pub fn has_rex(&self) -> bool {
        self.rex.is_some() || self.rex2.is_some()
    }

    /// Check if REX2 selects the compressed 0F opcode map.
    #[inline]
    pub fn rex2_m(&self) -> bool {
        self.rex2.map_or(false, |r| r.m)
    }

    /// Whether effective addressing uses 32-bit modulo arithmetic.
    /// In `Mode16`, default is 16-bit and `67h` selects 32-bit addressing;
    /// in `Mode32`, default is 32-bit and `67h` selects 16-bit addressing;
    /// in `Mode64`, default is 64-bit and `67h` selects 32-bit addressing.
    #[inline]
    pub fn effective_addr32(&self) -> bool {
        match self.mode {
            X86LiftMode::Mode16 => self.address_size_override,
            X86LiftMode::Mode32 => !self.address_size_override,
            X86LiftMode::Mode64 => self.address_size_override,
        }
    }

    /// Effective address width for SMIR memory / string / loop / XLAT ops.
    #[inline]
    pub fn address_width(&self) -> OpWidth {
        match self.mode {
            X86LiftMode::Mode16 => {
                if self.address_size_override {
                    OpWidth::W32
                } else {
                    OpWidth::W16
                }
            }
            X86LiftMode::Mode32 => {
                if self.address_size_override {
                    OpWidth::W16
                } else {
                    OpWidth::W32
                }
            }
            X86LiftMode::Mode64 => {
                if self.address_size_override {
                    OpWidth::W32
                } else {
                    OpWidth::W64
                }
            }
        }
    }

    /// Compute operand size for the active mode (`Mode64`, `Mode32`, or `Mode16`).
    #[inline]
    pub fn op_size(&self) -> u8 {
        match self.mode {
            X86LiftMode::Mode16 => {
                if self.operand_size_override {
                    4
                } else {
                    2
                }
            }
            X86LiftMode::Mode32 => {
                if self.operand_size_override {
                    2
                } else {
                    4
                }
            }
            X86LiftMode::Mode64 => {
                if self.rex_w() {
                    8
                } else if self.operand_size_override {
                    2
                } else {
                    4
                }
            }
        }
    }

    /// Compute the operand size of an ordinary stack PUSH/POP.
    ///
    /// In 64-bit mode these default to 64 bits (narrowed to 16 bits by `66h`
    /// unless overridden by `REX.W`/`REX2.W`). In 32-bit mode they default
    /// to 32 bits (narrowed to 16 bits by `66h`). In 16-bit mode they default
    /// to 16 bits (widened to 32 bits by `66h`).
    #[inline]
    pub(crate) fn stack_op_size(&self) -> u8 {
        match self.mode {
            X86LiftMode::Mode16 => {
                if self.operand_size_override {
                    4
                } else {
                    2
                }
            }
            X86LiftMode::Mode32 => {
                if self.operand_size_override {
                    2
                } else {
                    4
                }
            }
            X86LiftMode::Mode64 => {
                if self.operand_size_override && !self.rex_w() {
                    2
                } else {
                    8
                }
            }
        }
    }

    /// Compute operand size for near control-flow instructions (`CALL`, `RET`,
    /// `JMP`, `Jcc`). Matches direct `execute/control/call.rs::near_branch_op_size`:
    /// 64-bit mode forces 64 bits regardless of `66h` and `REX.W` (Intel SDM
    /// Vol. 1 §6.4.7); in 32-bit mode `66h` narrows 4 -> 2; in 16-bit mode
    /// `66h` widens 2 -> 4.
    #[inline]
    pub(crate) fn near_branch_op_size(&self) -> u8 {
        match self.mode {
            X86LiftMode::Mode16 => {
                if self.operand_size_override {
                    4
                } else {
                    2
                }
            }
            X86LiftMode::Mode32 => {
                if self.operand_size_override {
                    2
                } else {
                    4
                }
            }
            X86LiftMode::Mode64 => 8,
        }
    }

    /// Compute operand width for SMIR
    #[inline]
    pub fn op_width(&self) -> OpWidth {
        match self.op_size() {
            1 => OpWidth::W8,
            2 => OpWidth::W16,
            4 => OpWidth::W32,
            8 => OpWidth::W64,
            _ => OpWidth::W32,
        }
    }
}

/// Decode instruction prefixes in 64-bit mode
pub fn decode_prefixes(bytes: &[u8]) -> Result<X86Prefix, LiftError> {
    decode_prefixes_in_mode(bytes, X86LiftMode::Mode64)
}

/// Decode instruction prefixes in the given architectural mode (`Mode64` or `Mode32`).
pub fn decode_prefixes_in_mode(bytes: &[u8], mode: X86LiftMode) -> Result<X86Prefix, LiftError> {
    if bytes.is_empty() {
        return Err(LiftError::Incomplete {
            addr: 0,
            have: 0,
            need: 1,
        });
    }

    let mut prefix = X86Prefix {
        mode,
        ..X86Prefix::default()
    };
    let mut cursor = 0;

    while cursor < bytes.len() {
        let b = bytes[cursor];
        if PREFIX_LUT[b as usize] == 0 {
            break;
        }
        // Outside 64-bit mode, 0x40..=0x4F are INC/DEC r16/r32 and 0xD5 is AAD imm8.
        if mode != X86LiftMode::Mode64 && (matches!(b, 0x40..=0x4F) || b == 0xD5) {
            break;
        }

        match b {
            0x66 => {
                prefix.rex = None;
                prefix.operand_size_override = true;
            }
            0x67 => {
                prefix.rex = None;
                prefix.address_size_override = true;
            }
            0x40..=0x4F => prefix.rex = Some(b),
            0xD5 => {
                cursor += 1;
                if cursor >= bytes.len() {
                    return Err(LiftError::Incomplete {
                        addr: 0,
                        have: bytes.len(),
                        need: cursor + 1,
                    });
                }
                let payload = bytes[cursor];
                prefix.rex2 = Some(Rex2Prefix {
                    m: (payload & 0x80) != 0,
                    r_hi: (payload & 0x40) != 0,
                    x_hi: (payload & 0x20) != 0,
                    b_hi: (payload & 0x10) != 0,
                    w: (payload & 0x08) != 0,
                    r_lo: (payload & 0x04) != 0,
                    x_lo: (payload & 0x02) != 0,
                    b_lo: (payload & 0x01) != 0,
                });
                cursor += 1;
                break;
            }
            0xF0 => {
                prefix.rex = None;
                prefix.lock = true;
            }
            0xF2 | 0xF3 => {
                prefix.rex = None;
                prefix.rep_prefix = Some(b);
            }
            0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 => {
                prefix.rex = None;
                prefix.segment_override = Some(b);
            }
            _ => break,
        }
        cursor += 1;
    }

    prefix.cursor = cursor;
    Ok(prefix)
}

pub(crate) fn vex_pp_to_prefix(pp: u8) -> X86SsePrefix {
    match pp & 0x3 {
        0 => X86SsePrefix::None,
        1 => X86SsePrefix::OpSize,
        2 => X86SsePrefix::Rep,
        _ => X86SsePrefix::Repne,
    }
}

fn vex_map_from_bits(map: u8) -> Option<X86VecMap> {
    match map {
        0x01 => Some(X86VecMap::Map0F),
        0x02 => Some(X86VecMap::Map0F38),
        0x03 => Some(X86VecMap::Map0F3A),
        _ => None,
    }
}

fn evex_map_from_bits(map: u8) -> Option<X86VecMap> {
    match map {
        0x01 => Some(X86VecMap::Map0F),
        0x02 => Some(X86VecMap::Map0F38),
        0x03 => Some(X86VecMap::Map0F3A),
        0x05 => Some(X86VecMap::Map5),
        0x06 => Some(X86VecMap::Map6),
        _ => None,
    }
}

pub(crate) fn build_rex(r: u8, x: u8, b: u8, w: bool) -> Option<u8> {
    let mut rex = 0x40;
    if w {
        rex |= 0x08;
    }
    if r != 0 {
        rex |= 0x04;
    }
    if x != 0 {
        rex |= 0x02;
    }
    if b != 0 {
        rex |= 0x01;
    }
    if rex == 0x40 { None } else { Some(rex) }
}

/// W bit in `payload`, the last VEX or the second EVEX payload byte. It is
/// clear where the instruction ignores it outside 64-bit mode.
fn vector_w(mode: X86LiftMode, map: u8, payload: u8, opcode: Option<&u8>) -> bool {
    let ignored = mode != X86LiftMode::Mode64
        && opcode.is_some_and(|&opcode| w_sizes_general_operand(map, payload & 3, opcode));
    payload & 0x80 != 0 && !ignored
}

/// Register that the inverted `vvvv` field in `payload` selects. Outside 64-bit
/// mode its highest bit has no effect, unless the instruction has no operand in
/// `vvvv`: the field has to be 1111b then (Intel SDM Vol. 2, Table 2-41).
fn vvvv_register(mode: X86LiftMode, payload: u8, is_unused: bool) -> u8 {
    let register = (!payload >> 3) & 0x0F;
    if mode == X86LiftMode::Mode64 || is_unused {
        register
    } else {
        register & 0x07
    }
}

pub(crate) fn decode_vex_prefix_in_mode(
    bytes: &[u8],
    addr: u64,
    mode: X86LiftMode,
) -> Result<VecPrefixDecode, LiftError> {
    if bytes.is_empty() {
        return Err(LiftError::Incomplete {
            addr,
            have: 0,
            need: 1,
        });
    }

    let mode32 = mode != X86LiftMode::Mode64;

    match bytes[0] {
        0xC5 => {
            if bytes.len() < 2 {
                return Err(LiftError::Incomplete {
                    addr,
                    have: bytes.len(),
                    need: 2,
                });
            }
            let b1 = bytes[1];
            if mode32 && (b1 & 0xC0) != 0xC0 {
                // In 32-bit mode, C5 with ModR/M mod != 3 is legacy LDS.
                return Err(LiftError::Unsupported {
                    addr,
                    mnemonic: "Mode32 LDS (0xC5)".to_string(),
                });
            }
            let r = if mode32 { 0 } else { ((b1 >> 7) & 1) ^ 1 };
            let raw_vvvv = (!b1 >> 3) & 0x0F;
            let vvvv = if mode32 { raw_vvvv & 0x07 } else { raw_vvvv };
            let l = (b1 >> 2) & 1;
            let pp = vex_pp_to_prefix(b1 & 0x3);

            Ok(VecPrefixDecode::Prefix(VecPrefix {
                encoding: VecEncodingKind::Vex,
                map: X86VecMap::Map0F,
                pp,
                width: if l == 1 {
                    VecWidth::V256
                } else {
                    VecWidth::V128
                },
                l_bits: l,
                w: false,
                vvvv,
                rex: build_rex(r, 0, 0, false),
                aaa: 0,
                zeroing: false,
                b: false,
                reg_high: false,
                rm_high: false,
                mem_base_high: false,
                mem_index_high: false,
                gpr_reg_high: false,
                gpr_rm_high: false,
                v_high: false,
                address_size_override: false,
                segment_override: None,
                mode,
                bytes: 2,
            }))
        }
        0xC4 => {
            if mode32 && bytes.len() >= 2 && (bytes[1] & 0xC0) != 0xC0 {
                // In 32-bit mode, C4 with ModR/M mod != 3 is legacy LES
                // (which can be as short as 2 bytes, e.g. `C4 00`).
                return Err(LiftError::Unsupported {
                    addr,
                    mnemonic: "Mode32 LES (0xC4)".to_string(),
                });
            }
            if bytes.len() < 3 {
                return Err(LiftError::Incomplete {
                    addr,
                    have: bytes.len(),
                    need: 3,
                });
            }
            let b1 = bytes[1];
            let b2 = bytes[2];
            let r = if mode32 { 0 } else { ((b1 >> 7) & 1) ^ 1 };
            let x = if mode32 { 0 } else { ((b1 >> 6) & 1) ^ 1 };
            let b = if mode32 { 0 } else { ((b1 >> 5) & 1) ^ 1 };
            let map_bits = b1 & 0x1F;
            let Some(map) = vex_map_from_bits(map_bits) else {
                // Intel SDM Vol. 2A Table 2-10 assigns VEX maps 1, 2, and 3.
                // Intel ISE 319433-059 also assigns MAP5 opcode FD to
                // AMX-FP8, but RAX does not enumerate AMX-FP8 or tile state.
                // The direct decoder consumes the opcode before rejecting all
                // other maps for this deterministic architectural profile.
                if bytes.len() < 4 {
                    return Err(LiftError::Incomplete {
                        addr,
                        have: bytes.len(),
                        need: 4,
                    });
                }
                return Ok(VecPrefixDecode::InvalidOpcode { bytes_consumed: 4 });
            };
            let w = vector_w(mode, map_bits, b2, bytes.get(3));
            let modrm = bytes.get(4).copied().unwrap_or(0xC0);
            let vvvv_is_unused = bytes
                .get(3)
                .is_some_and(|&opcode| vex_vvvv_is_unused(map_bits, b2 & 3, opcode, modrm));
            let vvvv = vvvv_register(mode, b2, vvvv_is_unused);
            let l = (b2 >> 2) & 1;
            let pp = vex_pp_to_prefix(b2 & 0x3);

            Ok(VecPrefixDecode::Prefix(VecPrefix {
                encoding: VecEncodingKind::Vex,
                map,
                pp,
                width: if l == 1 {
                    VecWidth::V256
                } else {
                    VecWidth::V128
                },
                l_bits: l,
                w,
                vvvv,
                rex: build_rex(r, x, b, w && !mode32),
                aaa: 0,
                zeroing: false,
                b: false,
                reg_high: false,
                rm_high: false,
                mem_base_high: false,
                mem_index_high: false,
                gpr_reg_high: false,
                gpr_rm_high: false,
                v_high: false,
                address_size_override: false,
                segment_override: None,
                mode,
                bytes: 3,
            }))
        }
        _ => Err(LiftError::InvalidEncoding {
            addr,
            bytes: bytes.to_vec(),
        }),
    }
}

pub(crate) fn decode_evex_prefix_in_mode(
    bytes: &[u8],
    addr: u64,
    mode: X86LiftMode,
) -> Result<VecPrefixDecode, LiftError> {
    let mode32 = mode != X86LiftMode::Mode64;
    if mode32 && bytes.len() >= 2 && (bytes[1] & 0xC0) != 0xC0 {
        // In 32-bit mode, 0x62 with ModR/M mod != 3 is legacy BOUND.
        return Err(LiftError::Unsupported {
            addr,
            mnemonic: "Mode32 BOUND (0x62)".to_string(),
        });
    }
    if bytes.len() < 4 {
        return Err(LiftError::Incomplete {
            addr,
            have: bytes.len(),
            need: 4,
        });
    }

    let b1 = bytes[1];
    let b2 = bytes[2];
    let b3 = bytes[3];

    if mode32 && ((b1 & 0x07) == 4 || (b1 & 0x08) != 0 || (b2 & 0x04) == 0 || (b3 & 0x08) == 0) {
        // APX / extended EVEX encodings are 64-bit-only, and EVEX.V' has to be
        // 1 (Intel SDM Vol. 2, Table 2-41).
        return Ok(VecPrefixDecode::InvalidOpcode { bytes_consumed: 4 });
    }

    // EVEX prefix decoding is structural. Opcode-family lifters consume or
    // reject write masks, zeroing, broadcast, SAE, and embedded rounding so
    // adding a family does not require a second semantic opcode allowlist.

    let r = if mode32 { 0 } else { ((b1 >> 7) & 1) ^ 1 };
    let r_prime = if mode32 { 0 } else { ((b1 >> 4) & 1) ^ 1 };
    let x = if mode32 { 0 } else { ((b1 >> 6) & 1) ^ 1 };
    let b = if mode32 { 0 } else { ((b1 >> 5) & 1) ^ 1 };
    let map_bits = b1 & 0x07;
    if map_bits == 4 {
        // Both entry paths route APX MAP4 before invoking the ordinary EVEX
        // decoder. Treat a mismatch as an internal dispatch error, not as an
        // unsupported guest instruction.
        return Err(LiftError::InvalidEncoding {
            addr,
            bytes: bytes.to_vec(),
        });
    }
    let Some(map) = evex_map_from_bits(map_bits) else {
        // For reserved EVEX maps 0 and 7, malformed standard-EVEX fixed bits
        // fault immediately after the four-byte prefix. Structurally valid
        // prefixes reach execute_evex(), which consumes the opcode before it
        // rejects the map. Limit this structural check to reserved maps:
        // APX-promoted MAP2/MAP3 encodings repurpose these bit positions and
        // are validated by their instruction-family lifters.
        if b1 & 0x08 != 0 || b2 & 0x04 == 0 {
            return Ok(VecPrefixDecode::InvalidOpcode { bytes_consumed: 4 });
        }
        if bytes.len() < 5 {
            return Err(LiftError::Incomplete {
                addr,
                have: bytes.len(),
                need: 5,
            });
        }
        return Ok(VecPrefixDecode::InvalidOpcode { bytes_consumed: 5 });
    };

    let w = vector_w(mode, map_bits, b2, bytes.get(4));
    let opcode = bytes.get(4).copied();
    let modrm = bytes.get(5).copied().unwrap_or(0xC0);
    let selects = |field: &dyn Fn(u8) -> bool| opcode.is_some_and(field);
    let pp_bits = b2 & 3;
    let vvvv_is_unused = selects(&|opcode| evex_vvvv_is_unused(map_bits, pp_bits, opcode, modrm));
    let vvvv = vvvv_register(mode, b2, vvvv_is_unused);
    // A general register in ModRM.reg has its fifth bit in EVEX.R', and one in
    // ModRM.rm has it in EVEX.B4 and ignores EVEX.X (Intel APX 355828-007US,
    // Table 3.3).
    let reg_is_general = selects(&|opcode| evex_reg_is_general(map_bits, pp_bits, opcode));
    let rm_is_general =
        modrm >> 6 == 3 && selects(&|opcode| evex_rm_is_general(map_bits, pp_bits, opcode));
    let b4 = !mode32 && b1 & 0x08 != 0;
    let v_prime = if mode32 { 0 } else { ((b3 >> 3) & 1) ^ 1 };
    let pp = vex_pp_to_prefix(b2 & 0x3);

    let l_bits = (b3 >> 5) & 0x3;
    let width = match l_bits {
        0 => VecWidth::V128,
        1 => VecWidth::V256,
        2 => VecWidth::V512,
        _ => VecWidth::V512,
    };

    Ok(VecPrefixDecode::Prefix(VecPrefix {
        encoding: VecEncodingKind::Evex,
        map,
        pp,
        width,
        l_bits,
        w,
        vvvv,
        rex: build_rex(r, x, b, w && !mode32),
        aaa: b3 & 0x07,
        zeroing: b3 & 0x80 != 0,
        b: b3 & 0x10 != 0,
        reg_high: r_prime != 0 && !reg_is_general,
        rm_high: x != 0 && !rm_is_general,
        // Intel APX reuses the formerly reserved payload-byte-0 bit as
        // EVEX.B4 and the fixed EVEX.U bit with inverted polarity as X4 for
        // memory addressing by existing EVEX instructions.
        mem_base_high: b4 && !rm_is_general,
        mem_index_high: !mode32 && (b2 & 0x04 == 0),
        gpr_reg_high: r_prime != 0 && reg_is_general,
        gpr_rm_high: b4 && rm_is_general,
        v_high: v_prime != 0,
        address_size_override: false,
        segment_override: None,
        mode,
        bytes: 4,
    }))
}

pub(crate) fn decode_apx_evex_prefix(bytes: &[u8], addr: u64) -> Result<ApxEvexPrefix, LiftError> {
    decode_apx_evex_prefix_for_map(bytes, addr, 4)
}

pub(crate) fn decode_apx_evex_prefix_for_map(
    bytes: &[u8],
    addr: u64,
    expected_mm: u8,
) -> Result<ApxEvexPrefix, LiftError> {
    // Intel APX follows the ordinary extended-EVEX prefix-order contract:
    // only address-size and segment overrides may precede 62H.  Decode those
    // legacy groups here so every APX caller (MAP4 and promoted BMI maps) sees
    // one absolute prefix length and the same effective-address attributes.
    let legacy = decode_prefixes(bytes)?;
    let has_forbidden_legacy_prefix = bytes[..legacy.cursor]
        .iter()
        .any(|byte| !matches!(byte, 0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x67));
    if has_forbidden_legacy_prefix
        || legacy.rex.is_some()
        || legacy.rex2.is_some()
        || legacy.lock
        || legacy.operand_size_override
        || legacy.rep_prefix.is_some()
        || bytes.get(legacy.cursor) != Some(&0x62)
    {
        return Err(LiftError::InvalidEncoding {
            addr,
            bytes: bytes.to_vec(),
        });
    }

    let evex = legacy.cursor;
    if bytes.len() < evex + 4 {
        return Err(LiftError::Incomplete {
            addr,
            have: bytes.len(),
            need: evex + 4,
        });
    }

    let p0 = bytes[evex + 1];
    let p1 = bytes[evex + 2];
    let p2 = bytes[evex + 3];
    let mm = p0 & 0x07;
    if mm != expected_mm {
        // Callers select this helper only after their opcode-map dispatcher
        // has established the expected APX map.
        return Err(LiftError::InvalidEncoding {
            addr,
            bytes: bytes.to_vec(),
        });
    }

    Ok(ApxEvexPrefix {
        bytes: evex + 4,
        address_size_override: legacy.address_size_override,
        segment_override: legacy.segment_override,
        r: (p0 & 0x80) != 0,
        x: (p0 & 0x40) != 0,
        vvvv: (p1 >> 3) & 0x0F,
        r_prime: (p0 & 0x10) != 0,
        v_prime: (p2 & 0x08) != 0,
        w: (p1 & 0x80) != 0,
        pp: p1 & 0x03,
        operand_size_override: (p1 & 0x03) == 0x01,
        nd: (p2 & 0x10) != 0,
        nf: (p2 & 0x04) != 0,
        z: (p2 & 0x80) != 0,
        ll: (p2 >> 5) & 0x03,
        aaa: p2 & 0x07,
        b: (p0 & 0x20) != 0,
        b4: (p0 & 0x08) != 0,
        x4: (p1 & 0x04) != 0,
    })
}
