use rax_state::Endian;

use crate::platform::EbpfPlatform;
use crate::{EbpfDialect, SbpfVersion};

/// Execution parameters shared by direct and lifted programs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EbpfConfig {
    /// Dialect (`Rfc9669` vs `Solana(SbpfVersion)`).
    pub dialect: EbpfDialect,
    /// Byte order for instruction decoding and memory loads/stores.
    pub endian: Endian,
    /// Maximum nested call depth (default `64`).
    pub max_call_depth: usize,
    /// Stack frame size in bytes (default `4096`).
    pub stack_frame_size: u64,
    /// Enable virtual address gaps between fixed stack frames in SBPF `V0`.
    pub enable_stack_frame_gaps: bool,
    /// Optional instruction count limit (compute unit budget).
    pub max_instructions: Option<u64>,
    /// Optional executable `[start, end)` byte range for PC bounds checking.
    pub text_range: Option<(u64, u64)>,
    /// Maps and platform variables that RFC 9669 LDDW subtypes name.
    pub platform: EbpfPlatform,
}

impl Default for EbpfConfig {
    fn default() -> Self {
        Self {
            dialect: EbpfDialect::Rfc9669,
            endian: Endian::Little,
            max_call_depth: 64,
            stack_frame_size: 4096,
            enable_stack_frame_gaps: true,
            max_instructions: None,
            text_range: None,
            platform: EbpfPlatform::new(),
        }
    }
}

impl EbpfConfig {
    /// Create a configuration for the given Solana SBPF version.
    pub fn solana(version: SbpfVersion) -> Self {
        Self {
            dialect: EbpfDialect::Solana(version),
            ..Self::default()
        }
    }
}
