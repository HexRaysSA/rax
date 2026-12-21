//! RISC-V instructions and their decoder.
//!
//! [`Insn`] and [`Op`] are always available because SMIR operations and the
//! arithmetic helpers refer to them. The decoder needs the `decoder` feature.

use super::memory::MemError;

mod instruction;
#[cfg(feature = "decoder")]
mod word;

pub use instruction::{Insn, Op};
#[cfg(feature = "decoder")]
pub use word::{decode, decode_at, decode_compressed, decode_with_parcel_fetch};

/// Errors that can occur while fetching an instruction for decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// The instruction parcel could not be read from memory.
    Fetch(MemError),
}
