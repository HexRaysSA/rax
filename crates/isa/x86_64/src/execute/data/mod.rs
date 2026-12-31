//! Data movement instructions: MOV, LEA, PUSH, POP, XCHG, MOVZX, MOVSX, XADD, CMPXCHG.

mod atomic;
mod bswap;
mod frame;
mod lea;
mod mov;
mod movdir;
mod movrs;
mod movx;
mod segment;
mod stack;
mod xchg;

// Re-export GPR instruction functions
pub use atomic::*;
pub use bswap::*;
pub use frame::*;
pub use lea::*;
pub use mov::*;
pub use movdir::*;
pub use movrs::*;
pub use movx::*;
pub use segment::*;
pub use stack::*;
pub use xchg::*;
