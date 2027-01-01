//! Unit tests of native RISC-V execution.

mod asm;
mod baseline;
mod board;
mod calls;
mod census;
mod changes;
mod csrs;
mod devices;
mod differential;
#[cfg(target_arch = "aarch64")]
mod expected_distances;
mod inline;
mod kernels;
mod modes;
mod profile;
mod programs;
mod recent_pages;
mod regions;
mod reservations;
mod shared;
mod shifted;
mod single;
mod special_numbers;
mod systems;
mod translation;
mod walker;

use std::ops::Range;

use rax_model_riscv::{FlatMemory, Isa, RiscVConfig, Xlen};

use super::region::RegionCompiler;
use crate::cpu::RiscVCpu;

const CODE: u64 = 0x1000;
const DATA: u64 = 0x2000;
const MEMORY_LEN: usize = 0x4000;

/// A hart with flat memory at zero and its PC at [`CODE`].
fn cpu_with_code(config: RiscVConfig, code: &[u8]) -> RiscVCpu {
    let mut cpu = RiscVCpu::new(config, Box::new(FlatMemory::new(0, MEMORY_LEN)));
    cpu.write_memory(CODE, code).unwrap();
    cpu.set_pc(CODE);
    cpu
}

/// Let the hart treat exactly the accesses of the instructions at `code` as scattered.
/// Regions that it compiles from now on look into the whole fast TLB at once there, and
/// at the last page of all other accesses, also on hosts that gain nothing from it.
fn scatter_accesses(cpu: &mut RiscVCpu, code: Range<u64>) {
    let mut compiler = RegionCompiler::new(cpu.cfg, cpu.supplies_sv39());
    compiler.use_recent_pages(code);
    cpu.jit.compiler = Some(compiler);
}

fn config(xlen: Xlen, isa: Isa) -> RiscVConfig {
    RiscVConfig { xlen, isa }
}
