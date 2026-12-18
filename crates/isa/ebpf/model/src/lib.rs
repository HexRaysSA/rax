//! Shared eBPF and Solana SBPF definitions for direct and lifted execution.

mod calls;
mod config;
pub mod decode;
pub mod disasm;
mod fault;
pub mod platform;
pub mod verifier;

pub use calls::{CallForm, EbpfCallFrame};
pub use config::EbpfConfig;
pub use decode::{
    EbpfDecodeError, EbpfDialect, EbpfOp, FRAME_PTR_REG, INSN_SIZE, SbpfVersion, WIDE_INSN_SIZE,
    decode_insn,
};
pub use fault::{EbpfMemFault, EbpfTrap};
