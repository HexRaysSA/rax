//! SMIR structure, effects and instruction boundaries.

mod arm_instruction;
mod block;
mod call;
pub mod context;
pub mod flags;
mod function;
pub mod memory;
pub mod ops;
mod trap;
pub mod types;
pub mod validate;
mod x86_mode;
mod x86_native_replay;
mod x86_retirement;

pub use arm_instruction::validate_aarch64_instructions;
pub use block::{GuestExtent, PhiNode, SmirBlock, Terminator};
pub use call::{CallTarget, RuntimeFunc};
pub use function::{
    CallingConv, ExternalRef, FunctionAttrs, FunctionBuilder, LocalSlot, ModuleMetadata,
    SmirFunction, SmirModule,
};
pub use trap::{TrapKind, X86Segment, X86StringIoKind};
pub use x86_mode::X86LiftMode;
pub use x86_native_replay::*;
pub use x86_retirement::{split_x86_retirement, validate_x86_retirement};

#[cfg(test)]
mod tests;
