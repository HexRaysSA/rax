//! decode/modrm.rs

use crate::smir::lift::x86_64::*;
use std::collections::{HashMap, HashSet};

use crate::smir::ir::flags::{FlagSet, FlagUpdate};
use crate::smir::ir::memory::MemoryError;
use crate::smir::ir::ops::{
    OpKind, SmirOp, X86AdxKind, X86AluEncoding, X86BlsKind, X86CacheControlKind, X86CountKind,
    X86OpHint, X86RepMode, X86SsePrefix, X86StringKind, X86ThreeDNowKind, X86VecAlign, X86VecMap,
    X86X87ArithmeticDestination, X86X87ArithmeticSource, X86X87CompareSource, X86X87Constant,
    X86X87ControlKind, X86X87DataKind, X86X87EnvWidth, X86X87FloatWidth, X86X87IntWidth,
    X86XSaveKind,
};
use crate::smir::ir::types::*;
use crate::smir::ir::{
    CallTarget, CallingConv, FunctionAttrs, SmirBlock, SmirFunction, Terminator, TrapKind,
    X86InstructionBytes,
};
use crate::smir::lift::{
    ControlFlow, LiftContext, LiftError, LiftResult, MemoryReader, SmirLifter,
};

// ============================================================================
// ModR/M and SIB Decoding
// ============================================================================

/// Decoded ModR/M result
#[derive(Clone, Debug)]
pub struct ModRm {
    /// ModR/M byte value
    pub byte: u8,
    /// mod field (0-3)
    pub mod_bits: u8,
    /// reg field with REX.R (0-15)
    pub reg: u8,
    /// r/m field with REX.B (0-15)
    pub rm: u8,
    /// Is this a memory operand (mod != 3)?
    pub is_memory: bool,
    /// Decoded memory address (if is_memory)
    pub addr: Option<X86Address>,
    /// Total bytes consumed (including SIB and displacement)
    pub bytes_consumed: usize,
}

/// x86 memory address representation for lifting
#[derive(Clone, Debug)]
pub struct X86Address {
    /// Base register (None for absolute addresses)
    pub base: Option<u8>,
    /// Index register (None if no index)
    pub index: Option<u8>,
    /// Scale (1, 2, 4, or 8)
    pub scale: u8,
    /// Displacement
    pub disp: i64,
    /// RIP-relative addressing?
    pub rip_relative: bool,
    /// Address calculation width. In 64-bit mode a `67h` override selects
    /// modulo-2^32 base/index/displacement arithmetic whose result is
    /// zero-extended before an FS/GS segment base is added.
    pub address_width: OpWidth,
    /// Displacement size hint
    pub disp_size: DispSize,
    /// FS/GS segment override, if any (`X86Reg::FsBase` / `X86Reg::GsBase`). In
    /// flat 64-bit/32-bit mode CS/DS/ES/SS are recorded as `None`.
    pub segment: Option<X86Reg>,
    /// Raw segment override prefix byte (`0x26`/`0x2E`/`0x36`/`0x3E`/`0x64`/`0x65`)
    /// preserved for segmented non-64-bit resolution inside `x86_addr_to_smir`.
    pub segment_override: Option<u8>,
    /// Suppress segment-base addition (used by `LEA`, which computes a segment offset).
    pub ignore_segment: bool,
}

/// Decode ModR/M byte and any following SIB/displacement
pub(crate) fn decode_modrm(
    bytes: &[u8],
    prefix: &X86Prefix,
    addr: u64,
) -> Result<ModRm, LiftError> {
    if bytes.is_empty() {
        return Err(LiftError::Incomplete {
            addr,
            have: 0,
            need: 1,
        });
    }

    let modrm = bytes[0];
    let mod_bits = modrm >> 6;
    let reg_field = (modrm >> 3) & 0x07;
    let rm_field = modrm & 0x07;

    let reg = reg_field | prefix.rex_r();
    let rm = rm_field | prefix.rex_b();
    let memory_base_high = if prefix.evex_mem_base_high { 16 } else { 0 };
    let memory_index_high = if prefix.evex_mem_index_high { 16 } else { 0 };

    if mod_bits == 3 {
        // Register operand
        return Ok(ModRm {
            byte: modrm,
            mod_bits,
            reg,
            rm,
            is_memory: false,
            addr: None,
            bytes_consumed: 1,
        });
    }

    // FS (0x64) / GS (0x65) overrides carry a non-zero segment base in long mode
    // (TLS / per-CPU data); the lifted memory operand becomes an
    // `Address::SegmentRel` that adds the FsBase/GsBase register. CS/DS/ES/SS
    // overrides are flat/zero-based in long mode and carry no base, so they are
    // left as ordinary addresses (segment = None).
    let segment = match prefix.segment_override {
        Some(0x64) => Some(X86Reg::FsBase),
        Some(0x65) => Some(X86Reg::GsBase),
        _ => None,
    };

    // Memory operand - decode 16-bit ModR/M (Table 2-1, no SIB) or 32/64-bit ModR/M+SIB.
    let mut consumed = 1;
    let mut x86_addr = X86Address {
        base: None,
        index: None,
        scale: 1,
        disp: 0,
        rip_relative: false,
        address_width: prefix.address_width(),
        disp_size: DispSize::Auto,
        segment,
        segment_override: prefix.segment_override,
        ignore_segment: false,
    };

    if x86_addr.address_width == OpWidth::W16 {
        // Intel SDM Vol. 2A Table 2-1: 16-bit addressing forms (no SIB byte).
        if mod_bits == 0 && rm_field == 6 {
            if bytes.len() < 3 {
                return Err(LiftError::Incomplete {
                    addr,
                    have: bytes.len(),
                    need: 3,
                });
            }
            x86_addr.disp = u16::from_le_bytes([bytes[1], bytes[2]]) as i64;
            x86_addr.disp_size = DispSize::Auto;
            consumed = 3;
        } else {
            let (base, index) = match rm_field {
                0 => (Some(3), Some(6)), // [bx + si]
                1 => (Some(3), Some(7)), // [bx + di]
                2 => (Some(5), Some(6)), // [bp + si]
                3 => (Some(5), Some(7)), // [bp + di]
                4 => (Some(6), None),    // [si]
                5 => (Some(7), None),    // [di]
                6 => (Some(5), None),    // [bp + disp] (mod = 1 or 2)
                7 => (Some(3), None),    // [bx]
                _ => unreachable!("rm_field is 3 bits"),
            };
            x86_addr.base = base;
            x86_addr.index = index;
            match mod_bits {
                1 => {
                    if bytes.len() < 2 {
                        return Err(LiftError::Incomplete {
                            addr,
                            have: bytes.len(),
                            need: 2,
                        });
                    }
                    x86_addr.disp = bytes[1] as i8 as i64;
                    x86_addr.disp_size = DispSize::Disp8;
                    consumed = 2;
                }
                2 => {
                    if bytes.len() < 3 {
                        return Err(LiftError::Incomplete {
                            addr,
                            have: bytes.len(),
                            need: 3,
                        });
                    }
                    x86_addr.disp = i16::from_le_bytes([bytes[1], bytes[2]]) as i64;
                    x86_addr.disp_size = DispSize::Auto;
                    consumed = 3;
                }
                _ => {}
            }
        }
        return Ok(ModRm {
            byte: modrm,
            mod_bits,
            reg,
            rm,
            is_memory: true,
            addr: Some(x86_addr),
            bytes_consumed: consumed,
        });
    }

    if rm_field == 4 {
        // SIB byte follows
        if bytes.len() < 2 {
            return Err(LiftError::Incomplete {
                addr,
                have: bytes.len(),
                need: 2,
            });
        }
        let sib = bytes[1];
        consumed += 1;

        let scale = 1u8 << (sib >> 6);
        let index_field = (sib >> 3) & 0x07;
        let base_field = sib & 0x07;

        let index = index_field | prefix.rex_x() | memory_index_high;
        let base = base_field | prefix.rex_b() | memory_base_high;

        x86_addr.scale = scale;

        // Index = 4 means no index
        if index != 4 {
            x86_addr.index = Some(index);
        }

        // Handle base
        if base_field == 5 && mod_bits == 0 {
            // No base, disp32 follows
            if bytes.len() < consumed + 4 {
                return Err(LiftError::Incomplete {
                    addr,
                    have: bytes.len(),
                    need: consumed + 4,
                });
            }
            let disp = i32::from_le_bytes([
                bytes[consumed],
                bytes[consumed + 1],
                bytes[consumed + 2],
                bytes[consumed + 3],
            ]) as i64;
            consumed += 4;
            x86_addr.disp = disp;
            x86_addr.disp_size = DispSize::Disp32;
        } else {
            x86_addr.base = Some(base);
        }
    } else if rm_field == 5 && mod_bits == 0 {
        // In 64-bit mode this encoding is RIP-relative independently of the
        // address-size prefix (67h truncates the computed RIP+disp32 offset to
        // 32 bits). In 32-bit mode it is an absolute disp32 offset.
        if bytes.len() < 5 {
            return Err(LiftError::Incomplete {
                addr,
                have: bytes.len(),
                need: 5,
            });
        }
        let disp = i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]) as i64;
        consumed += 4;
        x86_addr.disp = disp;
        x86_addr.rip_relative = prefix.mode == X86LiftMode::Mode64;
        x86_addr.disp_size = DispSize::Disp32;
    } else {
        // Regular register indirect
        x86_addr.base = Some(rm | memory_base_high);
    }

    // Handle displacement for mod=1 (disp8) and mod=2 (disp32)
    match mod_bits {
        1 => {
            if bytes.len() < consumed + 1 {
                return Err(LiftError::Incomplete {
                    addr,
                    have: bytes.len(),
                    need: consumed + 1,
                });
            }
            x86_addr.disp = bytes[consumed] as i8 as i64;
            consumed += 1;
            x86_addr.disp_size = DispSize::Disp8;
        }
        2 => {
            if bytes.len() < consumed + 4 {
                return Err(LiftError::Incomplete {
                    addr,
                    have: bytes.len(),
                    need: consumed + 4,
                });
            }
            x86_addr.disp = i32::from_le_bytes([
                bytes[consumed],
                bytes[consumed + 1],
                bytes[consumed + 2],
                bytes[consumed + 3],
            ]) as i64;
            consumed += 4;
            x86_addr.disp_size = DispSize::Disp32;
        }
        _ => {}
    }

    Ok(ModRm {
        byte: modrm,
        mod_bits,
        reg,
        rm,
        is_memory: true,
        addr: Some(x86_addr),
        bytes_consumed: consumed,
    })
}
