//! A solo noncoherent copy reads the RAM image and stages one packet
//! write. No scalar byte swaps or cache fills take place.
use crate::cpu::HexagonVcpu;
use rax_core::error::{Error, Result};
use std::sync::atomic::Ordering;
use vm_memory::{GuestAddress, GuestMemory};

impl HexagonVcpu {
    pub(crate) fn memory_copy(&self, destination: u32, source: u32, modifier: u32) -> Result<()> {
        let hw = self
            .issued_hardware()
            .ok_or_else(|| Error::Emulator("Hexagon memory copy without board hardware".into()))?;
        let fault = |(cause, address): (u8, u32)| Error::PageFault {
            vaddr: address.into(),
            error_code: cause.into(),
        };
        let request = hw
            .memory_copy_plan(self.old_regs().pc(), destination, source, modifier)
            .map_err(fault)?;
        for (physical, address) in [(request.source, source), (request.destination, destination)] {
            if !self.mem.check_range(GuestAddress(physical), request.bytes) {
                return Err(fault((0x26, address)));
            }
        }
        let mut bytes = vec![0; request.bytes];
        self.read_packet_ram(request.source, &mut bytes)?;
        self.write_packet_memory(request.destination, &bytes)?;
        if request.multiple {
            self.effects.multiple.store(true, Ordering::Relaxed);
        }
        Ok(())
    }
}
