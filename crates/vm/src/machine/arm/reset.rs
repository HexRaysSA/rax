//! Registers of a 32-bit A-profile CPU at the entry point of a boot image.

use vm_memory::{Address, GuestMemory, GuestMemoryMmap};

use crate::machine::BootInfo;
use crate::vcpu::{Aarch32Registers, Aarch32SystemRegisters, CpuState};
use rax_core::error::{Error, Result};

/// Machine type for a kernel that identifies its board from a device tree.
const MACH_TYPE_DEVICE_TREE: u32 = 0xFFFF_FFFF;

pub(super) fn armv7a_initial_cpu_state(mem: &GuestMemoryMmap, boot: &BootInfo) -> Result<CpuState> {
    let BootInfo::Arm(info) = boot else {
        return Err(Error::InvalidConfig("expected ARM boot info".to_string()));
    };

    let mut regs = Aarch32Registers::default();
    regs.pc = info.entry_point as u32;

    // The initial stack is at the end of memory, aligned to 8 bytes.
    let mem_end = mem.last_addr().raw_value().saturating_add(1);
    regs.sp = ((mem_end - 16) & !0x7) as u32;

    regs.r[0] = 0;
    regs.r[1] = MACH_TYPE_DEVICE_TREE;
    regs.r[2] = info.dtb_addr.unwrap_or(0) as u32;

    // Supervisor mode, IRQ/FIQ masked, ARM state.
    regs.cpsr = 0xD3;

    Ok(CpuState::aarch32(regs, Aarch32SystemRegisters::default()))
}
