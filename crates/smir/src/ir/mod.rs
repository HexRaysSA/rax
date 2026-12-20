//! Operation definitions and the types shared by SMIR producers and consumers.

mod call;
pub mod flags;
pub mod ops;
mod trap;
pub mod types;

pub use call::{CallTarget, RuntimeFunc};
pub use trap::{TrapKind, X86Segment, X86StringIoKind};
