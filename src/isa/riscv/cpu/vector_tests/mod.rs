//! CPU integration tests for shared RVV execution.

use super::{Insn, Op, RiscVCpu, Trap, VLEN, VLENB};

mod config;
mod memory;
mod permute;
mod validation;
