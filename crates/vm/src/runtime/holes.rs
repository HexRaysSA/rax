//! Physical addresses at which devices answer, also where a machine has memory.

use super::*;

impl Vmm {
    pub(super) fn device_ranges(&self) -> Result<Vec<MmioRange>> {
        let mut holes = self.mmio_bus.ranges()?;
        if let Some(platform) = self.riscv_platform() {
            holes.extend(platform.controller_ranges());
        }
        let Some(devices) = &self.pci_devices else {
            return Ok(holes);
        };
        if self.checkpoint_config.arch == ArchKind::X86_64 && self.vm.as_any().is::<EmulatorVm>() {
            // The software MMU diverts this entire aperture, including
            // unassigned BAR space, from the modeled physical backing.
            if let Some(fw) = self.pc_devices.as_ref().and_then(|pc| pc.firmware.as_ref()) {
                let lo = fw.layout().low_end;
                let hi = rax_devices::interrupt::ioapic::IOAPIC_BASE;
                if hi > lo {
                    holes.push(MmioRange {
                        base: lo,
                        len: hi - lo,
                    });
                }
            } else if self.checkpoint_config.pci_devices {
                holes.push(MmioRange {
                    base: PCI_MMIO_AP_BASE,
                    len: PCI_MMIO_AP_END - PCI_MMIO_AP_BASE,
                });
            }
        }
        let bridge = devices.bridge();
        let bridge = bridge
            .lock()
            .map_err(|_| Error::Emulator("PCI lock poisoned".into()))?;
        holes.extend(bridge.mmio_ranges());
        Ok(holes)
    }
}
