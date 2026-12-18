//! Register files shared by guest execution, snapshots and analysis.

pub mod arm;
pub mod ebpf;
pub mod hexagon;
pub mod riscv;
pub mod snapshot;
pub mod x86_64;

/// Byte order shared by guest decoders, memory and SMIR.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Endian {
    Little,
    Big,
}
