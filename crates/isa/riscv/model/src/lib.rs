//! Shared RISC-V architectural types, instruction decoding and arithmetic.

#[cfg(feature = "decoder")]
pub mod compressed;
mod config;
pub mod crypto;
pub mod csr;
pub mod decode;
#[cfg(feature = "decoder")]
pub mod disasm;
pub mod float;
mod isa;
pub mod memory;
mod privilege;
pub mod vector;

#[cfg(feature = "decoder")]
pub use compressed as rvc;
pub use config::RiscVConfig;
pub use csr::{Csr, csr_name};
pub use decode::{DecodeError, Insn, Op};
#[cfg(feature = "decoder")]
pub use decode::{decode, decode_at};
pub use float::RoundingMode;
pub use isa::{ABI_F_NAMES, ABI_X_NAMES, Isa, Xlen, f_name, x_name};
pub use memory::{FlatMemory, MemError, MemResult, Memory};
pub use privilege::{Priv, RiscVExit, Trap, cause};
