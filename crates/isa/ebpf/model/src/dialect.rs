//! Dialect selection and the feature gates of each Solana SBPF version.
//!
//! The decoder, disassembler, verifier and both execution paths read these gates.

/// Solana SBPF ISA version (`V0` through `V4`).
///
/// Each version toggles the exact architectural feature gates defined in
/// `anza-xyz/sbpf`'s `SBPFVersion`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum SbpfVersion {
    /// Legacy Solana BPF format (`SBPFVersion::V0`).
    V0,
    /// Dynamic stack frames (`SBPFVersion::V1`).
    V1,
    /// SIMD-0174 (`SBPFVersion::V2`): PQR class, explicit sign extension on
    /// `MOV32_REG`, swapped `SUB_IMM` operands, relocated memory opcodes,
    /// `HOR64_IMM` instead of `LDDW`, `CALLX` in `src`.
    V2,
    /// SIMD-0178 (`SBPFVersion::V3`): static syscalls (`src == 0` vs `src == 1`),
    /// `JMP32`, `CALLX` in `dst`, restored standard memory classes and `LDDW`.
    #[default]
    V3,
    /// Latest Solana SBPF revision (`SBPFVersion::V4`).
    V4,
}

impl SbpfVersion {
    /// SIMD-0166: manual stack frame bump (`add64 r10, imm`) instead of fixed
    /// per-call frame pointer advances.
    #[inline]
    pub const fn manual_stack_frame_bump(self) -> bool {
        matches!(self, Self::V1 | Self::V2)
    }

    /// Fixed stack frame gaps between call frames (`V0` only).
    #[inline]
    pub const fn stack_frame_gaps(self) -> bool {
        matches!(self, Self::V0)
    }

    /// SIMD-0174: Product / Quotient / Remainder (`BPF_PQR = 0x06`) instruction
    /// class enabled (`V2` only).
    #[inline]
    pub const fn enable_pqr(self) -> bool {
        matches!(self, Self::V2)
    }

    /// SIMD-0174: In `V2`, `ADD32` and `SUB32` zero-extend to 64 bits while
    /// `MOV32_REG` sign-extends to 64 bits. In `V0`, `V1`, `V3`, `V4`,
    /// `ADD32`, `SUB32`, and `MUL32` sign-extend their 32-bit result to 64 bits
    /// while `MOV32_REG` zero-extends.
    #[inline]
    pub const fn explicit_sign_extension_of_results(self) -> bool {
        matches!(self, Self::V2)
    }

    /// SIMD-0174: In `V2`, `SUB32_IMM` and `SUB64_IMM` compute `dst = imm - dst`.
    #[inline]
    pub const fn swap_sub_reg_imm_operands(self) -> bool {
        matches!(self, Self::V2)
    }

    /// SIMD-0174: `NEG32` and `NEG64` are disabled in `V2`.
    #[inline]
    pub const fn disable_neg(self) -> bool {
        matches!(self, Self::V2)
    }

    /// SIMD-0174: `CALLX` (`0x8d`) reads the target register index from `src`
    /// in `V2`.
    #[inline]
    pub const fn callx_uses_src_reg(self) -> bool {
        matches!(self, Self::V2)
    }

    /// SIMD-0178: `CALLX` (`0x8d`) reads the target register index from `dst`
    /// in `V3` and `V4` (in `V0`/`V1`, `CALLX` reads the register index from `imm`).
    #[inline]
    pub const fn callx_uses_dst_reg(self) -> bool {
        matches!(self, Self::V3 | Self::V4)
    }

    /// SIMD-0174: `LD_DW_IMM` (`0x18`) is disabled in `V2` and replaced by
    /// `HOR64_IMM` (`0xf7`).
    #[inline]
    pub const fn disable_lddw(self) -> bool {
        matches!(self, Self::V2)
    }

    /// SIMD-0174: `LE` (`0xd4`) is disabled in `V2`.
    #[inline]
    pub const fn disable_le(self) -> bool {
        matches!(self, Self::V2)
    }

    /// SIMD-0174: Standard `LDX`/`ST`/`STX` classes are disabled in `V2` and
    /// moved into `BPF_ALU32_LOAD` (`0x04`) and `BPF_ALU64_STORE` (`0x07`).
    #[inline]
    pub const fn move_memory_instruction_classes(self) -> bool {
        matches!(self, Self::V2)
    }

    /// SIMD-0178: 32-bit conditional jumps (`BPF_JMP32 = 0x06`) are enabled in
    /// `V3` and `V4`.
    #[inline]
    pub const fn enable_jmp32(self) -> bool {
        matches!(self, Self::V3 | Self::V4)
    }

    /// SIMD-0178: `CALL_IMM` (`0x85`) uses `src == 0` for external syscalls and
    /// `src == 1` for PC-relative internal calls in `V3` and `V4`.
    #[inline]
    pub const fn static_syscalls(self) -> bool {
        matches!(self, Self::V3 | Self::V4)
    }

    /// SIMD-0189: executable rodata uses segment zero in V3/V4.
    pub const fn enable_lower_rodata_vaddr(self) -> bool {
        matches!(self, Self::V3 | Self::V4)
    }
}

/// Architectural dialect of the BPF engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum EbpfDialect {
    /// IETF RFC 9669 / Linux kernel standard eBPF (CPU v1–v4).
    #[default]
    Rfc9669,
    /// Solana Bytecode Format (`SBPF` V0–V4).
    Solana(SbpfVersion),
}

impl EbpfDialect {
    /// Returns `true` if this dialect is Solana SBPF.
    #[inline]
    pub const fn is_solana(self) -> bool {
        matches!(self, Self::Solana(_))
    }

    /// Returns the Solana SBPF version if this dialect is `Solana`.
    #[inline]
    pub const fn sbpf_version(self) -> Option<SbpfVersion> {
        match self {
            Self::Rfc9669 => None,
            Self::Solana(v) => Some(v),
        }
    }
}
