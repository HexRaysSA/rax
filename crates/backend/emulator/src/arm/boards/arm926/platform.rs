//! Public, single-core ARM926 board extension point. The factory owns host
//! bindings, while each instance owns its devices and guest-visible state.
use rax_contracts::board::Command;
use rax_core::{Error, Result};
use rax_devices::bus::MmioBus;
use rax_isa_arm::aarch32::system::dcc::Dcc;
use rax_memory::reservations::DeviceMemory;
use std::sync::Arc;
use vm_memory::{Address, GuestMemory, GuestMemoryMmap};

/// Only use during synchronous board callbacks on the VM thread.
pub struct DmaMemory {
    memory: DeviceMemory,
    end: u64,
}

impl DmaMemory {
    fn new(memory: Arc<GuestMemoryMmap>) -> Self {
        DmaMemory {
            end: memory.last_addr().raw_value() + 1,
            memory: DeviceMemory::new(memory),
        }
    }

    pub fn read(&self, address: u32, data: &mut [u8]) -> Result<()> {
        self.check(address, data.len())?;
        self.memory
            .read(address.into(), data)
            .map_err(|e| Error::Emulator(e.to_string()))
    }

    pub fn write(&self, address: u32, data: &[u8]) -> Result<()> {
        self.check(address, data.len())?;
        self.memory
            .write(address.into(), data)
            .map_err(|e| Error::Emulator(e.to_string()))
    }

    fn check(&self, address: u32, len: usize) -> Result<()> {
        if u64::from(address)
            .checked_add(len as u64)
            .is_none_or(|end| end > self.end)
        {
            return Err(Error::Emulator("DMA outside ARM926 RAM".into()));
        }
        Ok(())
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Lines {
    pub irq: bool,
    pub fiq: bool,
    pub shutdown: bool,
}

pub trait Arm926Platform: Send {
    fn input(&mut self, _event: Command) -> Result<()> {
        Err(Error::InvalidConfig("unsupported board input".into()))
    }
    /// Service device clocks, input and DCC, then sample level-sensitive lines.
    ///
    /// The interpreter calls this before each instruction, also several times
    /// with the same time. Native code calls it in each retirement budget, at
    /// [`deadline_ns`](Self::deadline_ns), before and after each access to a
    /// device, and after each word that the CPU writes to the DCC or takes
    /// from it. It does not call it when the CPU reads the status of the DCC.
    fn tick(&mut self, now_ns: u64, dcc: &mut Dcc) -> Result<Lines>;
    /// Earliest absolute deadline capable of waking a sleeping CPU. Until
    /// then, an access to a device or a word of the DCC, the lines keep their
    /// levels and the platform offers no word.
    fn deadline_ns(&self) -> Option<u64> {
        None
    }
    /// Serialize only guest state, including pending interrupts and deadlines.
    fn save(&self) -> Result<Vec<u8>>;
}

pub trait PlatformFactory: Send + Sync {
    /// Stable name including device-state schema revision and media identity.
    fn identity(&self) -> &str;
    /// Construct independent devices. Validate any supplied checkpoint before
    /// returning. This can run speculatively during checkpoint preparation.
    fn create(
        &self,
        ram: DmaMemory,
        bus: &mut MmioBus,
        saved: Option<&[u8]>,
    ) -> Result<Box<dyn Arm926Platform>>;
}

pub(crate) struct Instance {
    pub factory: Arc<dyn PlatformFactory>,
    pub bus: MmioBus,
    pub devices: Box<dyn Arm926Platform>,
}

impl Instance {
    pub fn new(
        factory: Arc<dyn PlatformFactory>,
        mem: Arc<GuestMemoryMmap>,
        saved: Option<&[u8]>,
    ) -> Result<Self> {
        if factory.identity().is_empty() {
            return Err(Error::InvalidConfig(
                "missing ARM926 platform identity".into(),
            ));
        }
        let mut bus = MmioBus::new();
        let limit = mem.last_addr().raw_value();
        let devices = factory.create(DmaMemory::new(mem), &mut bus, saved)?;
        for range in bus.ranges() {
            if range.base <= limit
                || range.len == 0
                || range
                    .base
                    .checked_add(range.len)
                    .is_none_or(|end| end > 1u64 << 32)
            {
                return Err(Error::InvalidConfig("invalid ARM926 MMIO window".into()));
            }
        }
        Ok(Self {
            factory,
            bus,
            devices,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vm_memory::{Bytes, GuestAddress};

    #[test]
    fn transfers_end_at_the_end_of_ram() {
        const SIZE: u32 = 0x3000;
        let ranges = [(GuestAddress(0), SIZE as usize)];
        let memory = Arc::new(GuestMemoryMmap::from_ranges(&ranges).unwrap());
        let dma = DmaMemory::new(memory.clone());
        dma.write(SIZE - 8, &[1; 8]).unwrap();
        for address in [SIZE - 7, SIZE, u32::MAX] {
            assert!(dma.write(address, &[2; 8]).is_err(), "{address:#x}");
            assert!(dma.read(address, &mut [0; 8]).is_err(), "{address:#x}");
        }
        let end: u64 = memory.read_obj(GuestAddress(u64::from(SIZE) - 8)).unwrap();
        assert_eq!(end, 0x0101_0101_0101_0101);
    }
}
