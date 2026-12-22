//! Lowering tests for guest registers kept in the state block.

use super::*;
use crate::lower::*;

mod alu;
mod bits;
mod carry_rotate;
mod generic_operations;
mod lea;
mod memory_load;
mod moves;
mod multiply;
mod shifts;
