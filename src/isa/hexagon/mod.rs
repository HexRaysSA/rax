mod cpu;
pub mod decode;
pub(crate) mod fp;
pub(crate) mod hvm;
pub(crate) mod indexed;
pub(crate) mod memory_access;
pub(crate) mod opcode;
mod semantics;

pub use cpu::HexagonVcpu;
pub use hvm::{Hvm as HexagonHvm, mmu::Fault as HexagonHvmFault};
