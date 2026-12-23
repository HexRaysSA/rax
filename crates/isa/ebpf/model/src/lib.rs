//! Shared eBPF and Solana SBPF definitions for direct and lifted execution.

mod calls;
mod config;
pub mod decode;
mod dialect;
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
pub use decode::{EbpfDecodeError, EbpfOp, FRAME_PTR_REG, INSN_SIZE, WIDE_INSN_SIZE};
pub use dialect::{EbpfDialect, SbpfVersion};
pub use fault::{EbpfMemFault, EbpfTrap};
