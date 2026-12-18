use serde::{Deserialize, Serialize};

/// Architectural frame-pointer register index (`r10`).
pub const FRAME_PTR_REG: u8 = 10;

/// Upper 32 bits of a Solana SBPF virtual address select the memory region.
pub const VIRTUAL_ADDRESS_BITS: usize = 32;

/// Size and alignment of each Solana SBPF virtual memory region (`4 GiB`).
pub const MM_REGION_SIZE: u64 = 1 << VIRTUAL_ADDRESS_BITS;

/// Virtual base address of the read-only data region in SBPF V3+.
pub const MM_RODATA_START: u64 = 0;

/// Virtual base address of the bytecode region (`0x1_0000_0000`).
pub const MM_BYTECODE_START: u64 = MM_REGION_SIZE;

/// Virtual base address of the stack region (`0x2_0000_0000`).
pub const MM_STACK_START: u64 = MM_REGION_SIZE * 2;

/// Virtual base address of the heap region (`0x3_0000_0000`).
pub const MM_HEAP_START: u64 = MM_REGION_SIZE * 3;

/// Virtual base address of the program input region (`0x4_0000_0000`).
pub const MM_INPUT_START: u64 = MM_REGION_SIZE * 4;

/// Architectural register state of an eBPF / Solana SBPF processor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EbpfRegisters {
    /// General-purpose registers `r0..r10` (`r10` is frame pointer `fp`).
    pub r: [u64; 11],
    /// Program counter in bytes.
    pub pc: u64,
}

impl Default for EbpfRegisters {
    fn default() -> Self {
        let mut r = [0u64; 11];
        // Default stack frame pointer at top of first 4 KiB frame in the stack region.
        r[FRAME_PTR_REG as usize] = MM_STACK_START + 4096;
        Self { r, pc: 0 }
    }
}

impl EbpfRegisters {
    /// Read register `r0..r10`.
    #[inline]
    pub fn gpr(&self, idx: u8) -> u64 {
        self.r[idx as usize]
    }

    /// Write register `r0..r10`.
    #[inline]
    pub fn set_gpr(&mut self, idx: u8, val: u64) {
        self.r[idx as usize] = val;
    }
}

/// Complete eBPF / Solana SBPF CPU state snapshot.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EbpfCpuState {
    pub regs: EbpfRegisters,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_frame_pointer_starts_at_the_end_of_the_first_stack_frame() {
        let regs = EbpfRegisters::default();

        assert_eq!(regs.gpr(10), 0x2_0000_1000);
        assert_eq!(regs.r[..10], [0; 10]);
        assert_eq!(regs.pc, 0);
    }
}
