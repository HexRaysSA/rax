//! Self-contained RISC-V architecture interpreter.
//!
//! This module provides a foundational, spec-faithful software interpreter for
//! the RISC-V instruction set, structured to parallel [`crate::isa::arm`]. It is
//! intentionally decoupled from the VMM/backend layer so that it can be driven
//! directly by unit tests and the differential oracle in
//! `tests/suites/differential/riscv/scalar.rs`
//! (which checks every instruction against `qemu-riscv64`).
//!
//! # Scope
//!
//! The interpreter targets the unprivileged RV64GC base (and the embeddable
//! RV32 variant) with the standard general-purpose extensions:
//!
//! - **I** — base integer ISA (RV32I / RV64I)
//! - **M** — integer multiply/divide
//! - **A** — atomic memory operations (LR/SC, AMO)
//! - **F / D** — single / double precision floating point (IEEE-754)
//! - **C** — compressed 16-bit encodings
//! - **Zicsr / Zifencei** — control/status registers and instruction-fence
//! - **Zba / Zbb / Zbc / Zbs** — bit-manipulation
//!
//! # Design
//!
//! [`decode`] turns raw bytes into a fully-resolved [`Insn`]; [`cpu::RiscVCpu`]
//! holds architectural state ([`x`](cpu::RiscVCpu) registers, FP registers,
//! CSRs, PC) and executes one decoded instruction per [`step`](cpu::RiscVCpu::step).
//! Memory is abstracted by the [`Memory`] trait, with [`FlatMemory`] as the
//! default backing store.

pub mod cpu;

pub use rax_model_riscv::{
    ABI_F_NAMES, ABI_X_NAMES, Csr, DecodeError, FlatMemory, Insn, Isa, MemError, MemResult, Memory,
    Op, RoundingMode, Xlen, compressed, crypto, csr, csr_name, decode, decode_at, disasm, f_name,
    float, memory, rvc, x_name,
};

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use cpu::RiscVJitStats;
pub use cpu::{RiscVConfig, RiscVCpu, RiscVExit, Trap};
