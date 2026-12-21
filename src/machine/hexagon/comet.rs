//! Comet boots directly into the HVM guest at an identity-mapped logical
//! address. The timer belongs to the CPU packet transaction, the UART to
//! the VM's existing serial bus.
use super::baremetal::HexagonBaremetalMachine;
use crate::config::VmConfig;
use crate::devices::bus::{IoBus, MmioBus};
use crate::error::{Error, Result};
use crate::machine::{BootInfo, HexagonBootInfo, Machine};
use crate::vm::vcpu::{CpuState, HexagonRegisters};
use vm_memory::{Address, Bytes, GuestAddress, GuestMemory, GuestMemoryMmap};

pub struct CometMachine;

// Linux v6.12 arch/hexagon/kernel/head.S page-aligns external_cmdline_buffer
// after the startup code. setup.c copies COMMAND_LINE_SIZE bytes including NUL.
const CMDLINE_OFFSET: usize = 0x1000;
const CMDLINE_SIZE: usize = 512;

fn install_cmdline(image: &mut [u8], cmdline: &str) -> Result<()> {
    if cmdline.is_empty() {
        return Ok(());
    }
    if cmdline.len() >= CMDLINE_SIZE || cmdline.contains('\0') {
        return Err(Error::KernelLoad(
            "Comet command line needs at most 511 bytes and no NUL".into(),
        ));
    }
    let slot = image
        .get_mut(CMDLINE_OFFSET..CMDLINE_OFFSET + CMDLINE_SIZE)
        .filter(|buf| buf.iter().all(|byte| *byte == 0))
        .ok_or_else(|| {
            Error::KernelLoad(
                "missing blank Comet command line buffer at image offset 0x1000".into(),
            )
        })?;
    slot[..cmdline.len()].copy_from_slice(cmdline.as_bytes());
    Ok(())
}

impl Machine for CometMachine {
    fn name(&self) -> &'static str {
        "hexagon-comet"
    }

    fn setup_devices(&self, io: &mut IoBus, mmio: &mut MmioBus) -> Result<()> {
        HexagonBaremetalMachine.setup_devices(io, mmio)
    }

    fn serial_mmio_base(&self) -> Option<u64> {
        HexagonBaremetalMachine.serial_mmio_base()
    }

    fn load_kernel(&self, mem: &GuestMemoryMmap, config: &VmConfig) -> Result<BootInfo> {
        let load_addr = config.hexagon_load_addr.map_or(0, |a| a.raw());
        let entry_point = config.hexagon_entry.map_or(load_addr, |a| a.raw());
        let mut image = std::fs::read(&config.kernel)?;
        if image.starts_with(b"\x7fELF") {
            return Err(Error::KernelLoad(
                "Comet needs a raw boot image. Convert vmlinux with llvm-objcopy -O binary".into(),
            ));
        }
        let image_size = image.len() as u64;
        if (load_addr | entry_point) & 3 != 0
            || !mem.check_range(GuestAddress(load_addr), image.len())
            || entry_point
                .checked_sub(load_addr)
                .and_then(|offset| offset.checked_add(4))
                .is_none_or(|end| end > image_size)
        {
            return Err(Error::KernelLoad(
                "Comet image and aligned entry word must fit in guest RAM".into(),
            ));
        }
        install_cmdline(&mut image, &config.cmdline)?;
        mem.write_slice(&image, GuestAddress(load_addr))?;
        Ok(BootInfo::Hexagon(HexagonBootInfo {
            entry_point,
            load_addr,
            image_size,
        }))
    }

    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
    fn init_vm(&self, vm: &crate::backend::kvm::KvmVm, boot: &BootInfo) -> Result<()> {
        HexagonBaremetalMachine.init_vm(vm, boot)
    }

    fn initial_cpu_state(&self, mem: &GuestMemoryMmap, boot: &BootInfo) -> Result<CpuState> {
        let boot = boot
            .as_hexagon()
            .ok_or_else(|| Error::InvalidConfig("expected Comet boot info".into()))?;
        let mut regs = HexagonRegisters::default();
        regs.set_pc(boot.entry_point as u32);
        regs.r[29] = (mem.last_addr().raw_value().saturating_sub(15) & !0xf) as u32;
        // The guest has no caller. Leave FP and LR zero so the kernel's
        // unwinder stops at the initial frame once it drops the identity map.
        Ok(CpuState::hexagon(regs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cmdline_overrides_require_a_blank_complete_slot() {
        for (size, occupied, cmdline) in [
            (0x11ff, None, "x".to_string()),
            (0x1200, Some(0x11ff), "x".to_string()),
            (0x1200, Some(0x1000), "x".to_string()),
            (0x1200, None, "y".repeat(512)),
            (0x1200, None, "x\0y".to_string()),
            (0x1200, None, "ü".repeat(256)),
        ] {
            let mut image = vec![0; size];
            if let Some(i) = occupied {
                image[i] = 0xff;
            }
            let original = image.clone();
            assert!(install_cmdline(&mut image, &cmdline).is_err());
            assert_eq!(image, original);
            install_cmdline(&mut image, "").unwrap();
            assert_eq!(image, original);
        }
    }
}
