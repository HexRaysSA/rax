//! Compatibility path for the Hexagon software CPU.
//!
//! New code should import Hexagon ISA types from [`crate::isa::hexagon`].

pub(crate) use crate::isa::hexagon::opcode;
pub use crate::isa::hexagon::*;
pub(crate) use rax_backend::emulator::hexagon::{resume_board, validate_comet_topology};
