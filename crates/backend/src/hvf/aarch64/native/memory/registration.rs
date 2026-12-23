//! Mapping of one guest RAM window and its association with every vCPU.

use tracing::{debug, info};
use vm_memory::{Address, GuestMemory, GuestMemoryMmap, GuestMemoryRegion};

use crate::hvf::aarch64::native::bindings::{
    HV_MEMORY_EXEC, HV_MEMORY_READ, HV_MEMORY_WRITE, HV_SUCCESS, hv_error_string, hv_vm_map,
};
use crate::hvf::aarch64::native::{HvfArm64Vm, NativeVmLifetime};
use rax_core::{Error, Result};
use rax_memory::guest::GuestMemoryWrapper;

pub(in crate::hvf::aarch64::native) struct RegisteredMemory {
    memory: GuestMemoryMmap,
    pub(in crate::hvf::aarch64::native) ram_base: u64,
    pub(in crate::hvf::aarch64::native) ram_size: u64,
}
fn same_memory(left: &GuestMemoryMmap, right: &GuestMemoryMmap) -> bool {
    let identity = |region: &vm_memory::GuestRegionMmap| {
        (
            region.start_addr().raw_value(),
            region.len(),
            region.as_ptr() as usize,
        )
    };
    left.iter().map(identity).eq(right.iter().map(identity))
}
impl NativeVmLifetime {
    pub(in crate::hvf::aarch64::native) fn admit_memory(
        &self,
        memory: &GuestMemoryMmap,
    ) -> Result<()> {
        let mapping = self
            .mapping
            .lock()
            .map_err(|_| Error::Emulator("native RAM mapping lock poisoned".into()))?;
        if mapping
            .as_ref()
            .is_some_and(|mapped| !same_memory(&mapped.memory, memory))
        {
            return Err(Error::InvalidConfig(
                "native vCPU memory differs from registered VM RAM".into(),
            ));
        }
        Ok(())
    }
}

fn checked_arm_ram_mapping(
    region_start: u64,
    region_len: u64,
    ram_base: u64,
    ram_size: u64,
) -> Result<(u64, usize, usize)> {
    let ram_end = ram_base.checked_add(ram_size).ok_or_else(|| {
        Error::InvalidConfig(format!(
            "ARM RAM window {:#x} + {:#x} overflows guest address space",
            ram_base, ram_size
        ))
    })?;

    if region_start != 0 || ram_end > region_len {
        return Err(Error::InvalidConfig(format!(
            "guest memory region (start {:#x}, len {:#x}) does not cover ARM RAM window {:#x}..{:#x}",
            region_start, region_len, ram_base, ram_end
        )));
    }

    let host_offset = usize::try_from(ram_base).map_err(|_| {
        Error::InvalidConfig("ARM RAM base does not fit in host address size".to_string())
    })?;
    let map_size = usize::try_from(ram_size).map_err(|_| {
        Error::InvalidConfig("ARM RAM size does not fit in host address size".to_string())
    })?;

    Ok((ram_end, host_offset, map_size))
}

impl HvfArm64Vm {
    /// Register guest RAM with the VM.
    ///
    /// Only the window `[ram_base, ram_base + ram_size)` of the flat backing
    /// allocation is mapped into the guest: ARM platform RAM starts at
    /// `ram_base` (0x4000_0000), and everything below must stay unmapped so
    /// device MMIO (UART, ...) traps out as data aborts. The GIC frames are
    /// claimed by the in-kernel GIC.
    pub fn register_memory(
        &self,
        mem: &GuestMemoryWrapper,
        ram_base: u64,
        ram_size: u64,
    ) -> Result<()> {
        let _boundary = self.lifetime.stopped()?;
        let mut mapping = self
            .lifetime
            .mapping
            .lock()
            .map_err(|_| Error::Emulator("native RAM mapping lock poisoned".into()))?;
        if let Some(mapped) = mapping.as_ref() {
            if mapped.ram_base == ram_base
                && mapped.ram_size == ram_size
                && same_memory(&mapped.memory, mem.memory())
            {
                return Ok(());
            }
            return Err(Error::InvalidConfig(
                "native RAM is already registered with another backing/window".into(),
            ));
        }

        let region = mem
            .memory()
            .iter()
            .next()
            .ok_or_else(|| Error::InvalidConfig("no guest memory region".to_string()))?;
        let region_len = region.len();
        let (_ram_end, host_offset, map_size) =
            checked_arm_ram_mapping(region.start_addr().0, region_len, ram_base, ram_size)?;
        let host_addr = unsafe { (region.as_ptr() as *mut std::ffi::c_void).add(host_offset) };

        debug!(
            guest_addr = format!("{:#x}", ram_base),
            size = ram_size,
            "Mapping guest RAM"
        );

        let flags = HV_MEMORY_READ | HV_MEMORY_WRITE | HV_MEMORY_EXEC;
        let ret = unsafe { hv_vm_map(host_addr, ram_base, map_size, flags) };
        if ret != HV_SUCCESS {
            return Err(Error::Emulator(format!(
                "Failed to map RAM at {:#x}: {}",
                ram_base,
                hv_error_string(ret)
            )));
        }

        *mapping = Some(RegisteredMemory {
            memory: mem.memory().clone(),
            ram_base,
            ram_size,
        });
        info!(
            ram_base = format!("{:#x}", ram_base),
            ram_size = ram_size,
            "Mapped guest RAM to ARM64 HVF VM"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_arm_ram_mapping_accepts_covered_window() {
        let mapping = checked_arm_ram_mapping(0, 0x5000, 0x1000, 0x2000).unwrap();
        assert_eq!(mapping, (0x3000, 0x1000, 0x2000));
    }

    #[test]
    fn checked_arm_ram_mapping_rejects_overflowing_window() {
        let err = checked_arm_ram_mapping(0, 0x1000, 0x800, u64::MAX).unwrap_err();
        assert!(
            err.to_string().contains("overflows guest address space"),
            "{err}"
        );
    }
}
