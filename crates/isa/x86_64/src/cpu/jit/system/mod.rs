//! Native callbacks for system instructions: privilege, control state, timing,
//! port I/O, descriptor registers and translation invalidation.

mod cli;
mod control;
mod cpuid;
mod descriptor_table;
mod invlpg;
mod io;
mod msr;
mod pmc;
mod stack_flags;
mod sti;
mod tsc;

pub(super) use cli::rax_jit_cli;
pub(in crate::cpu) use control::{rax_jit_read_cr8, rax_jit_write_control};
pub(super) use cpuid::rax_jit_cpuid;
pub(super) use descriptor_table::{
    rax_jit_descriptor_table_load, rax_jit_descriptor_table_store, rax_jit_system_selector,
    rax_jit_system_selector_load,
};
pub(super) use invlpg::{rax_jit_invlpg, rax_jit_invpcid};
pub(super) use io::rax_jit_io;
pub(super) use msr::rax_jit_msr;
pub(super) use pmc::rax_jit_pmc;
pub(super) use stack_flags::rax_jit_stack_flags;
pub(super) use sti::rax_jit_sti;
pub(in crate::cpu) use tsc::rax_jit_tsc;
