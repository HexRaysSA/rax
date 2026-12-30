//! Register files as rows of 64-bit cells, for a tool that observes execution.
//!
//! A CPU copies its registers into as many cells as the tool gives it. The
//! vector registers come last, so a shorter row leaves them out.

/// x86 in all its modes.
pub mod x86_64 {
    /// The general-purpose registers in the order of their encoding.
    pub const RAX: u16 = 0;
    pub const RCX: u16 = 1;
    pub const RDX: u16 = 2;
    pub const RBX: u16 = 3;
    pub const RSP: u16 = 4;
    pub const RBP: u16 = 5;
    pub const RSI: u16 = 6;
    pub const RDI: u16 = 7;
    pub const R11: u16 = 11;
    /// The resume flag is always clear. It belongs to the delivery of
    /// exceptions, and a program cannot read it.
    pub const RFLAGS: u16 = 16;
    pub const FS_BASE: u16 = 17;
    pub const GS_BASE: u16 = 18;
    /// Four cells for each of YMM0 to YMM15.
    pub const YMM: u16 = 19;
    pub const CELLS: usize = YMM as usize + 64;
}

/// AArch64, also for a CPU that runs in AArch32 state.
pub mod aarch64 {
    pub const X0: u16 = 0;
    /// The stack pointer that the CPU uses.
    pub const SP: u16 = 31;
    /// PSTATE as a saved program status register holds it.
    pub const PSTATE: u16 = 32;
    pub const TPIDR_EL0: u16 = 33;
    /// Two cells for each of V0 to V31.
    pub const V: u16 = 34;
    pub const CELLS: usize = V as usize + 64;
}

/// 64-bit RISC-V.
pub mod riscv64 {
    /// X1 to X31. X0 has no cell.
    pub const X1: u16 = 0;
    /// F0 to F31.
    pub const F0: u16 = 31;
    pub const FCSR: u16 = 63;
    pub const CELLS: usize = 64;
}

/// 32-bit Arm.
pub mod aarch32 {
    /// R0 to R14.
    pub const R0: u16 = 0;
    pub const SP: u16 = 13;
    pub const LR: u16 = 14;
    pub const CPSR: u16 = 15;
    /// D0 to D31.
    pub const D0: u16 = 16;
    pub const CELLS: usize = 48;
}

/// Copies the cells of each vector register into `cells`, which can end early.
#[inline]
pub fn copy_vectors<const N: usize>(cells: &mut [u64], registers: impl Iterator<Item = [u64; N]>) {
    for (cells, register) in cells.chunks_mut(N).zip(registers) {
        cells.copy_from_slice(&register[..cells.len()]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_row_leaves_out_the_last_vectors() {
        let registers = [[1, 2], [3, 4], [5, 6]];
        let mut cells = [0; 5];
        copy_vectors(&mut cells, registers.into_iter());
        assert_eq!(cells, [1, 2, 3, 4, 5]);
        copy_vectors(&mut [], registers.into_iter());
        let mut cells = [0; 8];
        copy_vectors(&mut cells, registers.into_iter());
        assert_eq!(cells, [1, 2, 3, 4, 5, 6, 0, 0]);
    }
}
