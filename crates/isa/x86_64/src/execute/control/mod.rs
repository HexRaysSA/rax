//! Control flow instructions: JMP, CALL, RET, Jcc, SETcc, CMOVcc, LOOP, INT.

mod call;
mod cmov;
mod far;
mod far_call;
mod far_pointer;
mod far_return;
mod groups;
mod int;
mod jump;
mod loop_;
mod near;
mod segmented;
mod setcc;
mod xlat;

// Re-export all instruction functions
pub use call::*;
pub use cmov::*;
pub(crate) use far::*;
pub(crate) use far_call::*;
pub(crate) use far_pointer::{FarPointer, FarTransfer, transfer_far};
pub use far_pointer::{call_far_ptr, jmp_far_ptr};
pub(crate) use far_return::*;
pub use groups::*;
pub use int::*;
pub use jump::*;
pub use loop_::*;
pub(crate) use near::near_branch_target;
pub(crate) use segmented::{DescriptorMark, Frame, LoadedStack, Stack, TaskSwitch, TransferFault};
pub use setcc::*;
pub use xlat::*;
