//! Operations on guest registers kept in the state block instead of host registers.

use super::*;

mod address;
mod alu;
mod bit_shapes;
mod extend;
mod in_place;
mod lea;
mod multiply;
mod mulx;
mod replay;
mod tbm;
mod vec_gpr;
mod xchg;

pub use address::*;
pub use alu::*;
pub(crate) use bit_shapes::*;
pub(crate) use extend::*;
pub(crate) use in_place::*;
pub use lea::*;
pub(crate) use multiply::*;
pub use mulx::*;
pub(crate) use replay::is_state_backed_gpr;
pub use tbm::*;
pub(crate) use vec_gpr::*;
