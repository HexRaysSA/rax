//! Operations on guest registers kept in the state block instead of host registers.

use super::*;

mod address;
mod alu;
mod extend;
mod lea;
mod multiply;
mod mulx;
mod replay;
mod tbm;
mod vec_gpr;
mod xchg;

pub use address::*;
pub use alu::*;
pub(crate) use extend::*;
pub use lea::*;
pub(crate) use multiply::*;
pub use mulx::*;
pub use tbm::*;
pub(crate) use vec_gpr::*;
