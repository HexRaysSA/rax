//! Public, single-core ARM926 board extension point. The factory owns host
//! bindings, while each instance owns its devices and guest-visible state.
use rax_contracts::board::Command;
use rax_core::{Error, Result};
use rax_devices::interconnect::bus::MmioBus;
use rax_isa_arm::aarch32::dcc::Dcc;
use std::sync::Arc;
use vm_memory::{Address, Bytes, GuestAddress, GuestMemory, GuestMemoryMmap};

/// Only use during synchronous board callbacks on the VM thread.
pub struct DmaMemory(Arc<GuestMemoryMmap>);

impl DmaMemory {
    pub fn read(&self, address: u32, data: &mut [u8]) -> Result<()> {
        self.check(address, data.len())?;
        self.0
            .read_slice(data, GuestAddress(address.into()))
            .map_err(|e| Error::Emulator(e.to_string()))
    }

    pub fn write(&self, address: u32, data: &[u8]) -> Result<()> {
        self.check(address, data.len())?;
        rax_memory::reservations::write(&self.0, address.into(), data)
            .map_err(|e| Error::Emulator(e.to_string()))
    }

    fn check(&self, address: u32, len: usize) -> Result<()> {
        if u64::from(address)
            .checked_add(len as u64)
            .is_none_or(|end| end > self.0.last_addr().raw_value() + 1)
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
    fn tick(&mut self, now_ns: u64, dcc: &mut Dcc) -> Result<Lines>;
    /// Earliest absolute deadline capable of waking a sleeping CPU.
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
        let devices = factory.create(DmaMemory(mem), &mut bus, saved)?;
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
