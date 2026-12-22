//! CPU integration tests for shared RVV execution.

use rax_model_riscv::{Insn, Op, Trap};

use crate::cpu::RiscVCpu;

mod config;
mod memory;
mod permute;
mod validation;
