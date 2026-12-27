//! Unified table-driven byte classifier and `[rsp]`-staging rewriter for
//! legacy SSE/SSE2/SSE3/SSSE3/SSE4.1/SSE4.2/AES-NI/GFNI memory-operand
//! instructions.
//!
//! Instead of duplicating one classifier per opcode family, every supported
//! legacy SSE memory instruction (maps `0F`, `0F 38`, and `0F 3A`) is
//! described in a single O(1) lookup table keyed by `(map, prefix, opcode)`
//! and rewritten to address `[rsp]` (or `[rsp+8]` with `ModR/M.reg = RAX` when
//! a GPR destination is guest `RSP`, `RBP` or one of `R16` to `R31`).
//!
//! Instructions already owned by earlier specialized matchers (`SHA-NI`,
//! `PCLMULQDQ`, `PCMPxSTRx`, `MASKMOVDQU`, MMX other than the conversions and
//! `PMULUDQ`) and invalid/reserved forms
//! fail closed and return `None`.

use super::X86InstructionBytes;

/// Opcode escape map for a legacy SSE memory instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LegacyMap {
    Map0F,
    Map0F38,
    Map0F3A,
}

/// Canonical mandatory legacy SSE prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MandatoryPrefix {
    NoPrefix,
    OpSize66,
    RepF3,
    RepneF2,
}

/// Host ISA feature bits required by a replayed legacy SSE memory instruction
/// (beyond baseline x86-64 SSE/SSE2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct X86LegacySseMemoryFeatures {
    pub needs_sse3: bool,
    pub needs_ssse3: bool,
    pub needs_sse41: bool,
    pub needs_sse42: bool,
    pub needs_aes: bool,
    pub needs_gfni: bool,
}

/// Special post-replay or staging behavior for a legacy SSE memory instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86LegacySseMemorySpecial {
    /// Ordinary XMM load/ALU/shuffle/store instruction (flags untouched).
    Normal,
    /// `PTEST xmm, m128`: canonicalize Intel-defined zeroed flags after replay.
    PtestFlags,
    /// `RCPPS`/`RCPSS`/`RSQRTPS`/`RSQRTSS`: bracket replay with estimate MXCSR control.
    EstimateControl,
    /// `COMISS`/`COMISD`/`UCOMISS`/`UCOMISD`: updates integer status flags only.
    FlagCompare,
    /// `CVT[T]SS2SI`/`CVT[T]SD2SI`: writes architectural GPR `ModR/M.reg`.
    GprDst,
    /// `CVTPI2PS xmm, m64`: writes an XMM register and enters MMX state.
    EnterMmx,
    /// `CVT[T]PS2PI`, `CVT[T]PD2PI` and `PMULUDQ mm, m64`: writes the MMX
    /// register `ModR/M.reg` and enters MMX state.
    MmxDst,
}

impl X86LegacySseMemorySpecial {
    /// Whether the instruction marks all x87 registers as valid.
    pub fn enters_mmx(self) -> bool {
        matches!(self, Self::EnterMmx | Self::MmxDst)
    }
}

/// Byte-validated legacy SSE memory-operand instruction rewritten to address
/// the caller-staged 16-byte aligned `[rsp]` slot (or `[rsp+8]` when
/// `state_gpr_dst` is a register).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86LegacySseMemoryEncoding {
    /// Exact guest memory transfer size in bytes (`1 | 2 | 4 | 8 | 16`).
    pub mem_size: u32,
    /// `true` for memory-destination stores; `false` for memory-source loads.
    pub is_store: bool,
    /// Decoded `ModR/M.reg` extended by `REX.R` (`0..=15`), and by `R4` of REX2
    /// for a general register (`0..=31`). `REX.R` has no effect on an MMX
    /// register (`0..=7`).
    pub reg_index: u8,
    /// When `special == GprDst` and `reg_index` is guest `RSP` (4), `RBP` (5) or
    /// one of `R16` to `R31`, which have no host register, the rewritten
    /// instruction targets host `RAX` and reads `[rsp+8]`.
    pub state_gpr_dst: Option<u8>,
    /// Whether the opcode belongs to `PMOVSX*`/`PMOVZX*` (lifted via `Lea` + per-lane loads).
    pub is_packed_extend: bool,
    /// Whether the instruction can never raise a SIMD floating-point exception.
    pub mxcsr_mask_independent: bool,
    /// Required host CPU features beyond baseline SSE2.
    pub features: X86LegacySseMemoryFeatures,
    /// Special staging/flag/estimate control requirements.
    pub special: X86LegacySseMemorySpecial,
    /// Canonical rewritten instruction bytes targeting `[rsp]` (or `[rsp+8]`).
    pub stack_instruction: X86InstructionBytes,
}

#[derive(Clone, Copy)]
struct LegacySseMemDesc {
    mem_size: u32,
    is_store: bool,
    has_imm8: bool,
    imm8_max: Option<u8>,
    is_packed_extend: bool,
    mxcsr_mask_independent: bool,
    features: X86LegacySseMemoryFeatures,
    special: X86LegacySseMemorySpecial,
    /// Optional opcode replacement in the rewritten `[rsp]` instruction
    /// (e.g., `MOVNT*` -> aligned `MOV*` into the host stack buffer).
    rewrite_opcode: Option<u8>,
    /// Whether `REX.W` is semantically significant and must be preserved in the
    /// rewritten instruction.
    preserve_rex_w: bool,
}

const FEAT_SSE2: X86LegacySseMemoryFeatures = X86LegacySseMemoryFeatures {
    needs_sse3: false,
    needs_ssse3: false,
    needs_sse41: false,
    needs_sse42: false,
    needs_aes: false,
    needs_gfni: false,
};
const FEAT_SSE3: X86LegacySseMemoryFeatures = X86LegacySseMemoryFeatures {
    needs_sse3: true,
    ..FEAT_SSE2
};
const FEAT_SSSE3: X86LegacySseMemoryFeatures = X86LegacySseMemoryFeatures {
    needs_ssse3: true,
    ..FEAT_SSE2
};
const FEAT_SSE41: X86LegacySseMemoryFeatures = X86LegacySseMemoryFeatures {
    needs_sse41: true,
    ..FEAT_SSE2
};
const FEAT_SSE42: X86LegacySseMemoryFeatures = X86LegacySseMemoryFeatures {
    needs_sse42: true,
    ..FEAT_SSE2
};
const FEAT_AES: X86LegacySseMemoryFeatures = X86LegacySseMemoryFeatures {
    needs_aes: true,
    ..FEAT_SSE2
};
const FEAT_GFNI: X86LegacySseMemoryFeatures = X86LegacySseMemoryFeatures {
    needs_gfni: true,
    ..FEAT_SSE2
};

const fn desc(
    mem_size: u32,
    is_store: bool,
    has_imm8: bool,
    mxcsr_mask_independent: bool,
    features: X86LegacySseMemoryFeatures,
) -> LegacySseMemDesc {
    LegacySseMemDesc {
        mem_size,
        is_store,
        has_imm8,
        imm8_max: None,
        is_packed_extend: false,
        mxcsr_mask_independent,
        features,
        special: X86LegacySseMemorySpecial::Normal,
        rewrite_opcode: None,
        preserve_rex_w: false,
    }
}

fn lookup_legacy_sse_mem_desc(
    map: LegacyMap,
    prefix: MandatoryPrefix,
    opcode: u8,
    rex_w: bool,
) -> Option<LegacySseMemDesc> {
    use LegacyMap::*;
    use MandatoryPrefix::*;
    use X86LegacySseMemorySpecial::*;

    match (map, prefix, opcode) {
        // =====================================================================
        // Map 0F: moves, half moves, duplicates, non-temporal stores
        // =====================================================================
        (Map0F, NoPrefix | OpSize66, 0x10) => Some(desc(16, false, false, true, FEAT_SSE2)),
        (Map0F, RepF3, 0x10) => Some(desc(4, false, false, true, FEAT_SSE2)),
        (Map0F, RepneF2, 0x10) => Some(desc(8, false, false, true, FEAT_SSE2)),
        (Map0F, NoPrefix | OpSize66, 0x11) => Some(desc(16, true, false, true, FEAT_SSE2)),
        (Map0F, RepF3, 0x11) => Some(desc(4, true, false, true, FEAT_SSE2)),
        (Map0F, RepneF2, 0x11) => Some(desc(8, true, false, true, FEAT_SSE2)),
        (Map0F, NoPrefix | OpSize66, 0x12) => Some(desc(8, false, false, true, FEAT_SSE2)),
        (Map0F, RepF3, 0x12) => Some(desc(16, false, false, true, FEAT_SSE3)), // MOVSLDUP
        (Map0F, RepneF2, 0x12) => Some(desc(8, false, false, true, FEAT_SSE3)), // MOVDDUP
        (Map0F, NoPrefix | OpSize66, 0x13) => Some(desc(8, true, false, true, FEAT_SSE2)),
        (Map0F, NoPrefix | OpSize66, 0x14 | 0x15) => Some(desc(16, false, false, true, FEAT_SSE2)),
        (Map0F, NoPrefix | OpSize66, 0x16) => Some(desc(8, false, false, true, FEAT_SSE2)),
        (Map0F, RepF3, 0x16) => Some(desc(16, false, false, true, FEAT_SSE3)), // MOVSHDUP
        (Map0F, NoPrefix | OpSize66, 0x17) => Some(desc(8, true, false, true, FEAT_SSE2)),
        (Map0F, NoPrefix | OpSize66, 0x28) => Some(desc(16, false, false, true, FEAT_SSE2)),
        (Map0F, NoPrefix | OpSize66, 0x29) => Some(desc(16, true, false, true, FEAT_SSE2)),
        // MOVNTPS / MOVNTPD / MOVNTDQ -> rewrite to MOVAPS / MOVAPD / MOVDQA into [rsp]
        (Map0F, NoPrefix | OpSize66, 0x2B) => Some(LegacySseMemDesc {
            rewrite_opcode: Some(0x29),
            ..desc(16, true, false, true, FEAT_SSE2)
        }),
        (Map0F, OpSize66, 0xE7) => Some(LegacySseMemDesc {
            rewrite_opcode: Some(0x7F),
            ..desc(16, true, false, true, FEAT_SSE2)
        }),
        // MOVD / MOVQ (66 0F 6E / 7E, F3 0F 7E, 66 0F D6)
        (Map0F, OpSize66, 0x6E) => Some(LegacySseMemDesc {
            preserve_rex_w: true,
            ..desc(if rex_w { 8 } else { 4 }, false, false, true, FEAT_SSE2)
        }),
        (Map0F, OpSize66 | RepF3, 0x6F) => Some(desc(16, false, false, true, FEAT_SSE2)),
        (Map0F, OpSize66, 0x7E) => Some(LegacySseMemDesc {
            preserve_rex_w: true,
            ..desc(if rex_w { 8 } else { 4 }, true, false, true, FEAT_SSE2)
        }),
        (Map0F, RepF3, 0x7E) => Some(desc(8, false, false, true, FEAT_SSE2)),
        (Map0F, OpSize66 | RepF3, 0x7F) => Some(desc(16, true, false, true, FEAT_SSE2)),
        (Map0F, OpSize66, 0xD6) => Some(desc(8, true, false, true, FEAT_SSE2)),
        (Map0F, RepneF2, 0xF0) => Some(desc(16, false, false, true, FEAT_SSE3)), // LDDQU

        // =====================================================================
        // Map 0F: FP conversions, compares, estimates, sqrt, logic, arithmetic
        // =====================================================================
        // CVTPI2PS enters MMX state also with a memory operand, CVTPI2PD only
        // with a register operand.
        (Map0F, NoPrefix, 0x2A) => Some(LegacySseMemDesc {
            special: EnterMmx,
            ..desc(8, false, false, false, FEAT_SSE2)
        }),
        (Map0F, OpSize66, 0x2A) => Some(desc(8, false, false, false, FEAT_SSE2)),
        // CVTTPS2PI / CVTPS2PI (m64) and CVTTPD2PI / CVTPD2PI (m128)
        (Map0F, NoPrefix, 0x2C | 0x2D) => Some(LegacySseMemDesc {
            special: MmxDst,
            ..desc(8, false, false, false, FEAT_SSE2)
        }),
        (Map0F, OpSize66, 0x2C | 0x2D) => Some(LegacySseMemDesc {
            special: MmxDst,
            ..desc(16, false, false, false, FEAT_SSE2)
        }),
        // PMULUDQ mm, m64
        (Map0F, NoPrefix, 0xF4) => Some(LegacySseMemDesc {
            special: MmxDst,
            ..desc(8, false, false, true, FEAT_SSE2)
        }),
        // CVTSI2SS / CVTSI2SD (REX.W selects m64 vs m32)
        (Map0F, RepF3 | RepneF2, 0x2A) => Some(LegacySseMemDesc {
            preserve_rex_w: true,
            ..desc(if rex_w { 8 } else { 4 }, false, false, false, FEAT_SSE2)
        }),
        // CVTTSS2SI / CVTSS2SI (m32 -> GPR) and CVTTSD2SI / CVTSD2SI (m64 -> GPR)
        (Map0F, RepF3, 0x2C | 0x2D) => Some(LegacySseMemDesc {
            special: GprDst,
            preserve_rex_w: true,
            ..desc(4, false, false, false, FEAT_SSE2)
        }),
        (Map0F, RepneF2, 0x2C | 0x2D) => Some(LegacySseMemDesc {
            special: GprDst,
            preserve_rex_w: true,
            ..desc(8, false, false, false, FEAT_SSE2)
        }),
        // UCOMISS / COMISS (m32), UCOMISD / COMISD (m64)
        (Map0F, NoPrefix, 0x2E | 0x2F) => Some(LegacySseMemDesc {
            special: FlagCompare,
            ..desc(4, false, false, false, FEAT_SSE2)
        }),
        (Map0F, OpSize66, 0x2E | 0x2F) => Some(LegacySseMemDesc {
            special: FlagCompare,
            ..desc(8, false, false, false, FEAT_SSE2)
        }),
        // SQRTPS / SQRTPD / SQRTSS / SQRTSD
        (Map0F, NoPrefix | OpSize66, 0x51) => Some(desc(16, false, false, false, FEAT_SSE2)),
        (Map0F, RepF3, 0x51) => Some(desc(4, false, false, false, FEAT_SSE2)),
        (Map0F, RepneF2, 0x51) => Some(desc(8, false, false, false, FEAT_SSE2)),
        // RSQRTPS / RCPPS / RSQRTSS / RCPSS (non-exceptional estimates with host control)
        (Map0F, NoPrefix, 0x52 | 0x53) => Some(LegacySseMemDesc {
            special: EstimateControl,
            ..desc(16, false, false, true, FEAT_SSE2)
        }),
        (Map0F, RepF3, 0x52 | 0x53) => Some(LegacySseMemDesc {
            special: EstimateControl,
            ..desc(4, false, false, true, FEAT_SSE2)
        }),
        // ANDPS/PD, ANDNPS/PD, ORPS/PD, XORPS/PD (bitwise, no FP exceptions)
        (Map0F, NoPrefix | OpSize66, 0x54..=0x57) => Some(desc(16, false, false, true, FEAT_SSE2)),
        // ADD/MUL/SUB/MIN/DIV/MAX PS/PD/SS/SD
        (Map0F, NoPrefix | OpSize66, 0x58 | 0x59 | 0x5C..=0x5F) => {
            Some(desc(16, false, false, false, FEAT_SSE2))
        }
        (Map0F, RepF3, 0x58 | 0x59 | 0x5C..=0x5F) => Some(desc(4, false, false, false, FEAT_SSE2)),
        (Map0F, RepneF2, 0x58 | 0x59 | 0x5C..=0x5F) => {
            Some(desc(8, false, false, false, FEAT_SSE2))
        }
        // CVTPS2PD (m64), CVTPD2PS (m128), CVTSS2SD (m32), CVTSD2SS (m64)
        (Map0F, NoPrefix, 0x5A) => Some(desc(8, false, false, false, FEAT_SSE2)),
        (Map0F, OpSize66, 0x5A) => Some(desc(16, false, false, false, FEAT_SSE2)),
        (Map0F, RepF3, 0x5A) => Some(desc(4, false, false, false, FEAT_SSE2)),
        (Map0F, RepneF2, 0x5A) => Some(desc(8, false, false, false, FEAT_SSE2)),
        // CVTDQ2PS, CVTPS2DQ, CVTTPS2DQ (m128)
        (Map0F, NoPrefix | OpSize66 | RepF3, 0x5B) => {
            Some(desc(16, false, false, false, FEAT_SSE2))
        }
        // CVTTPD2DQ (66, m128), CVTPD2DQ (F2, m128), CVTDQ2PD (F3, m64)
        (Map0F, OpSize66 | RepneF2, 0xE6) => Some(desc(16, false, false, false, FEAT_SSE2)),
        (Map0F, RepF3, 0xE6) => Some(desc(8, false, false, false, FEAT_SSE2)),
        // SSE3 HADDPD/PS, HSUBPD/PS, ADDSUBPD/PS (m128)
        (Map0F, OpSize66 | RepneF2, 0x7C | 0x7D | 0xD0) => {
            Some(desc(16, false, false, false, FEAT_SSE3))
        }
        // CMPPS/CMPPD/CMPSS/CMPSD (imm8 predicate < 8 per repo contract)
        (Map0F, NoPrefix | OpSize66, 0xC2) => Some(LegacySseMemDesc {
            imm8_max: Some(7),
            ..desc(16, false, true, false, FEAT_SSE2)
        }),
        (Map0F, RepF3, 0xC2) => Some(LegacySseMemDesc {
            imm8_max: Some(7),
            ..desc(4, false, true, false, FEAT_SSE2)
        }),
        (Map0F, RepneF2, 0xC2) => Some(LegacySseMemDesc {
            imm8_max: Some(7),
            ..desc(8, false, true, false, FEAT_SSE2)
        }),
        // SHUFPS / SHUFPD (m128, imm8) and PSHUFD / PSHUFHW / PSHUFLW (m128, imm8)
        (Map0F, NoPrefix | OpSize66, 0xC6) => Some(desc(16, false, true, true, FEAT_SSE2)),
        (Map0F, OpSize66 | RepF3 | RepneF2, 0x70) => Some(desc(16, false, true, true, FEAT_SSE2)),

        // =====================================================================
        // Map 0F: SSE2 packed integer (strictly `66` prefix — never MMX)
        // =====================================================================
        (
            Map0F,
            OpSize66,
            0x60..=0x66
            | 0x67..=0x6D
            | 0x74..=0x76
            | 0xD1..=0xD5
            | 0xD8..=0xE5
            | 0xE8..=0xEF
            | 0xF1..=0xF6
            | 0xF8..=0xFE,
        ) => Some(desc(16, false, false, true, FEAT_SSE2)),
        // PINSRW xmm, m16, imm8
        (Map0F, OpSize66, 0xC4) => Some(desc(2, false, true, true, FEAT_SSE2)),

        // =====================================================================
        // Map 0F 38: SSSE3, SSE4.1, SSE4.2, GFNI, AES-NI (all `66` prefix)
        // =====================================================================
        (Map0F38, OpSize66, 0x00..=0x0B | 0x1C..=0x1E) => {
            Some(desc(16, false, false, true, FEAT_SSSE3))
        }
        // PBLENDVB, BLENDVPS, BLENDVPD (implicit XMM0 mask preserved in host XMM0)
        (Map0F38, OpSize66, 0x10 | 0x14 | 0x15) => Some(desc(16, false, false, true, FEAT_SSE41)),
        // PTEST xmm, m128
        (Map0F38, OpSize66, 0x17) => Some(LegacySseMemDesc {
            special: PtestFlags,
            ..desc(16, false, false, true, FEAT_SSE41)
        }),
        // PMOVSX* / PMOVZX* (narrow sub-vector memory sources)
        (Map0F38, OpSize66, 0x20 | 0x23 | 0x25 | 0x30 | 0x33 | 0x35) => Some(LegacySseMemDesc {
            is_packed_extend: true,
            ..desc(8, false, false, true, FEAT_SSE41)
        }),
        (Map0F38, OpSize66, 0x21 | 0x24 | 0x31 | 0x34) => Some(LegacySseMemDesc {
            is_packed_extend: true,
            ..desc(4, false, false, true, FEAT_SSE41)
        }),
        (Map0F38, OpSize66, 0x22 | 0x32) => Some(LegacySseMemDesc {
            is_packed_extend: true,
            ..desc(2, false, false, true, FEAT_SSE41)
        }),
        // PMULDQ, PCMPEQQ, MOVNTDQA, PACKUSDW, PMIN/PMAX, PMULLD, PHMINPOSUW
        (Map0F38, OpSize66, 0x28..=0x2B | 0x38..=0x41) => {
            Some(desc(16, false, false, true, FEAT_SSE41))
        }
        // PCMPGTQ
        (Map0F38, OpSize66, 0x37) => Some(desc(16, false, false, true, FEAT_SSE42)),
        // GF2P8MULB
        (Map0F38, OpSize66, 0xCF) => Some(desc(16, false, false, true, FEAT_GFNI)),
        // AESIMC, AESENC, AESENCLAST, AESDEC, AESDECLAST
        (Map0F38, OpSize66, 0xDB..=0xDF) => Some(desc(16, false, false, true, FEAT_AES)),

        // =====================================================================
        // Map 0F 3A: SSE4.1, SSSE3 PALIGNR, GFNI affine, AESKEYGENASSIST
        // (PCLMULQDQ 0x44, PCMPxSTRx 0x60..=0x63, SHA1RNDS4 0xCC are owned by
        // earlier specialized matchers.)
        // =====================================================================
        (Map0F3A, OpSize66, 0x08 | 0x09) => Some(desc(16, false, true, false, FEAT_SSE41)),
        (Map0F3A, OpSize66, 0x0A) => Some(desc(4, false, true, false, FEAT_SSE41)),
        (Map0F3A, OpSize66, 0x0B) => Some(desc(8, false, true, false, FEAT_SSE41)),
        (Map0F3A, OpSize66, 0x0C..=0x0E) => Some(desc(16, false, true, true, FEAT_SSE41)),
        (Map0F3A, OpSize66, 0x0F) => Some(desc(16, false, true, true, FEAT_SSSE3)), // PALIGNR
        // PEXTRB / PEXTRW / PEXTRD/Q / EXTRACTPS (memory destinations)
        (Map0F3A, OpSize66, 0x14) => Some(desc(1, true, true, true, FEAT_SSE41)),
        (Map0F3A, OpSize66, 0x15) => Some(desc(2, true, true, true, FEAT_SSE41)),
        (Map0F3A, OpSize66, 0x16) => Some(LegacySseMemDesc {
            preserve_rex_w: true,
            ..desc(if rex_w { 8 } else { 4 }, true, true, true, FEAT_SSE41)
        }),
        (Map0F3A, OpSize66, 0x17) => Some(desc(4, true, true, true, FEAT_SSE41)),
        // PINSRB / INSERTPS / PINSRD/Q (memory sources)
        (Map0F3A, OpSize66, 0x20) => Some(desc(1, false, true, true, FEAT_SSE41)),
        (Map0F3A, OpSize66, 0x21) => Some(desc(4, false, true, true, FEAT_SSE41)),
        (Map0F3A, OpSize66, 0x22) => Some(LegacySseMemDesc {
            preserve_rex_w: true,
            ..desc(if rex_w { 8 } else { 4 }, false, true, true, FEAT_SSE41)
        }),
        // DPPS / DPPD
        (Map0F3A, OpSize66, 0x40 | 0x41) => Some(desc(16, false, true, false, FEAT_SSE41)),
        // MPSADBW
        (Map0F3A, OpSize66, 0x42) => Some(desc(16, false, true, true, FEAT_SSE41)),
        // GF2P8AFFINEQB / GF2P8AFFINEINVQB
        (Map0F3A, OpSize66, 0xCE | 0xCF) => Some(desc(16, false, true, true, FEAT_GFNI)),
        // AESKEYGENASSIST
        (Map0F3A, OpSize66, 0xDF) => Some(desc(16, false, true, true, FEAT_AES)),

        _ => None,
    }
}

/// Compute the byte length of a 32/64-bit ModR/M memory operand (including the
/// ModR/M byte itself, optional SIB, and displacement). Returns `None` if the
/// operand is register-direct (`mod == 3`) or truncated.
fn legacy_mem_modrm_len(bytes: &[u8]) -> Option<usize> {
    let modrm = *bytes.first()?;
    let mod_bits = modrm >> 6;
    if mod_bits == 3 {
        return None;
    }
    let rm = modrm & 0x07;
    let mut len = 1usize;
    let mut base = rm;
    if rm == 4 {
        let sib = *bytes.get(len)?;
        len += 1;
        base = sib & 0x07;
    }
    len += match mod_bits {
        0 => {
            if base == 5 {
                4
            } else {
                0
            }
        }
        1 => 1,
        2 => 4,
        _ => return None,
    };
    (len <= bytes.len()).then_some(len)
}

impl X86InstructionBytes {
    /// Validate one canonical legacy SSE/SSE2/SSE3/SSSE3/SSE4.1/SSE4.2/AES/GFNI
    /// memory-operand instruction and rewrite its memory operand to `[rsp]`
    /// (or `[rsp+8]` with `ModR/M.reg = RAX` for `CVT*2SI` targeting guest
    /// `RSP`, `RBP` or `R16` to `R31`).
    pub fn legacy_sse_memory_encoding(&self) -> Option<X86LegacySseMemoryEncoding> {
        match self.rex2_form_with_new_register() {
            Some(form) => form.rex.sse_memory_encoding(form.reg),
            None => self.sse_memory_encoding(0),
        }
    }

    /// `register_offset` is 16 if `ModR/M.reg` names one of the general
    /// registers R16 to R31, which the instruction itself cannot express.
    fn sse_memory_encoding(&self, register_offset: u8) -> Option<X86LegacySseMemoryEncoding> {
        let bytes = self.as_slice();
        let mut cursor = 0usize;
        let mut prefix: Option<MandatoryPrefix> = None;
        let mut seen_addr_override = false;
        let mut seen_segment = false;

        while let Some(&b) = bytes.get(cursor) {
            match b {
                0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 => {
                    if seen_segment {
                        return None;
                    }
                    seen_segment = true;
                    cursor += 1;
                }
                0x67 => {
                    if seen_addr_override {
                        return None;
                    }
                    seen_addr_override = true;
                    cursor += 1;
                }
                0x66 => {
                    if prefix.is_some() {
                        return None;
                    }
                    prefix = Some(MandatoryPrefix::OpSize66);
                    cursor += 1;
                }
                0xF3 => {
                    if prefix.is_some() {
                        return None;
                    }
                    prefix = Some(MandatoryPrefix::RepF3);
                    cursor += 1;
                }
                0xF2 => {
                    if prefix.is_some() {
                        return None;
                    }
                    prefix = Some(MandatoryPrefix::RepneF2);
                    cursor += 1;
                }
                0xF0 => return None, // LOCK is invalid for SSE
                _ => break,
            }
        }

        let rex = match bytes.get(cursor).copied() {
            Some(b @ 0x40..=0x4F) => {
                cursor += 1;
                Some(b)
            }
            _ => None,
        };

        if bytes.get(cursor).copied() != Some(0x0F) {
            return None;
        }
        cursor += 1;

        let (map, opcode) = match bytes.get(cursor).copied()? {
            0x38 => {
                cursor += 1;
                (LegacyMap::Map0F38, *bytes.get(cursor)?)
            }
            0x3A => {
                cursor += 1;
                (LegacyMap::Map0F3A, *bytes.get(cursor)?)
            }
            op => (LegacyMap::Map0F, op),
        };
        cursor += 1;

        let prefix = prefix.unwrap_or(MandatoryPrefix::NoPrefix);
        let rex_w = rex.is_some_and(|r| r & 0x08 != 0);
        let desc = lookup_legacy_sse_mem_desc(map, prefix, opcode, rex_w)?;
        let rex_r =
            rex.is_some_and(|r| r & 0x04 != 0) && desc.special != X86LegacySseMemorySpecial::MmxDst;

        let modrm_slice = bytes.get(cursor..)?;
        let modrm = *modrm_slice.first()?;
        let modrm_len = legacy_mem_modrm_len(modrm_slice)?;
        let expected_tail = modrm_len + usize::from(desc.has_imm8);
        if modrm_slice.len() != expected_tail {
            return None;
        }
        let imm8 = if desc.has_imm8 {
            let imm = modrm_slice[modrm_len];
            if let Some(max) = desc.imm8_max {
                if imm > max {
                    return None;
                }
            }
            Some(imm)
        } else {
            None
        };

        let reg_index = ((modrm >> 3) & 0x07) | if rex_r { 8 } else { 0 };
        let reg_index = reg_index + register_offset;
        let has_gpr_dst = desc.special == X86LegacySseMemorySpecial::GprDst;
        if register_offset != 0 && !has_gpr_dst {
            return None;
        }
        let state_gpr_dst =
            (has_gpr_dst && matches!(reg_index, 4 | 5 | 16..=31)).then_some(reg_index);

        let mut out = [0u8; 15];
        let mut out_len = 0usize;
        match prefix {
            MandatoryPrefix::NoPrefix => {}
            MandatoryPrefix::OpSize66 => {
                out[out_len] = 0x66;
                out_len += 1;
            }
            MandatoryPrefix::RepF3 => {
                out[out_len] = 0xF3;
                out_len += 1;
            }
            MandatoryPrefix::RepneF2 => {
                out[out_len] = 0xF2;
                out_len += 1;
            }
        }

        // Preserve REX.W (only when semantically meaningful) and REX.R (cleared
        // when `state_gpr_dst` rewrites ModR/M.reg to RAX). Always clear REX.X
        // and REX.B because the rewritten memory operand is `[rsp]` / `[rsp+8]`.
        let out_rex_bits = (if desc.preserve_rex_w && rex_w {
            0x08
        } else {
            0
        }) | (if state_gpr_dst.is_none() && rex_r {
            0x04
        } else {
            0
        });
        if out_rex_bits != 0 {
            out[out_len] = 0x40 | out_rex_bits;
            out_len += 1;
        }

        out[out_len] = 0x0F;
        out_len += 1;
        match map {
            LegacyMap::Map0F => {}
            LegacyMap::Map0F38 => {
                out[out_len] = 0x38;
                out_len += 1;
            }
            LegacyMap::Map0F3A => {
                out[out_len] = 0x3A;
                out_len += 1;
            }
        }
        out[out_len] = desc.rewrite_opcode.unwrap_or(opcode);
        out_len += 1;

        if state_gpr_dst.is_some() {
            // reg = 0 (RAX), mod = 01 (disp8), rm = 4 (SIB), sib = 0x24 ([rsp]), disp8 = +8
            out[out_len] = 0x44;
            out[out_len + 1] = 0x24;
            out[out_len + 2] = 0x08;
            out_len += 3;
        } else {
            // keep modrm.reg, mod = 00, rm = 4 (SIB), sib = 0x24 ([rsp])
            out[out_len] = (modrm & 0x38) | 0x04;
            out[out_len + 1] = 0x24;
            out_len += 2;
        }

        if let Some(imm) = imm8 {
            out[out_len] = imm;
            out_len += 1;
        }

        let stack_instruction = X86InstructionBytes::new(&out[..out_len])?;
        Some(X86LegacySseMemoryEncoding {
            mem_size: desc.mem_size,
            is_store: desc.is_store,
            reg_index,
            state_gpr_dst,
            is_packed_extend: desc.is_packed_extend,
            mxcsr_mask_independent: desc.mxcsr_mask_independent,
            features: desc.features,
            special: desc.special,
            stack_instruction,
        })
    }
}
