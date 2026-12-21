//! Shared eBPF and Solana SBPF definitions for direct and lifted execution.

mod calls;
mod config;
pub mod decode;
#[cfg(feature = "decoder")]
pub mod disasm;
mod fault;
pub mod platform;
#[cfg(feature = "decoder")]
pub mod verifier;

pub use calls::{CallForm, EbpfCallFrame};
pub use config::EbpfConfig;
#[cfg(feature = "decoder")]
pub use decode::decode_insn;
pub use decode::{
    EbpfDecodeError, EbpfDialect, EbpfOp, FRAME_PTR_REG, INSN_SIZE, SbpfVersion, WIDE_INSN_SIZE,
};
pub use fault::{EbpfMemFault, EbpfTrap};
