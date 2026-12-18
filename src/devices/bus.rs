use crate::error::{Error, Result};

mod fallback;
mod override_device;
#[cfg(test)]
mod rmw_tests;

pub use rax_memory::mmio::{MmioRmwOp, MmioShift};

pub trait IoDevice: Send {
    fn read(&mut self, port: u16) -> u8;
    fn write(&mut self, port: u16, value: u8);
}

/// Adapter that registers a single shared device (held behind `Arc<Mutex<_>>`)
/// at one or more, possibly non-contiguous, I/O port ranges. Clone the `Arc`
/// and register one adapter per range; all of them dispatch to the same
/// underlying device state (e.g. the 8237 DMA controller is reachable at
/// 0x00-0x0F, 0x80-0x8F and 0xC0-0xDF but is one device).
pub struct SharedIoDevice<D: IoDevice> {
    inner: std::sync::Arc<std::sync::Mutex<D>>,
}

impl<D: IoDevice> SharedIoDevice<D> {
    pub fn new(inner: std::sync::Arc<std::sync::Mutex<D>>) -> Self {
        SharedIoDevice { inner }
    }
}

impl<D: IoDevice> IoDevice for SharedIoDevice<D> {
    fn read(&mut self, port: u16) -> u8 {
        self.inner.lock().map(|mut d| d.read(port)).unwrap_or(0xFF)
    }

    fn write(&mut self, port: u16, value: u8) {
        if let Ok(mut d) = self.inner.lock() {
            d.write(port, value);
        }
    }
}

pub trait MmioDevice: Send {
    fn read(&mut self, addr: u64, data: &mut [u8]);
    fn write(&mut self, addr: u64, data: &[u8]);

    /// Strict board transactions. Reject unsupported lanes before modifying state.
    fn try_read(&mut self, addr: u64, data: &mut [u8]) -> Result<()> {
        self.read(addr, data);
        Ok(())
    }

    fn try_write(&mut self, addr: u64, data: &[u8]) -> Result<()> {
        self.write(addr, data);
        Ok(())
    }

    /// Perform a single device transaction and return the pre-write operand.
    /// Shared adapters must hold their model lock across this complete call.
    fn read_modify_write(&mut self, addr: u64, size: u8, operation: MmioRmwOp) -> Result<Vec<u8>> {
        operation.validate(size)?;
        let mut old = vec![0; usize::from(size)];
        self.read(addr, &mut old);
        let mut new = old.clone();
        operation.apply(&mut new)?;
        self.write(addr, &new);
        Ok(old)
    }
}

/// Register a shared MMIO model while retaining typed state ownership.
pub struct SharedMmioDevice<D: MmioDevice> {
    inner: std::sync::Arc<std::sync::Mutex<D>>,
}
impl<D: MmioDevice> SharedMmioDevice<D> {
    pub fn new(inner: std::sync::Arc<std::sync::Mutex<D>>) -> Self {
        Self { inner }
    }
}
impl<D: MmioDevice> MmioDevice for SharedMmioDevice<D> {
    fn try_read(&mut self, addr: u64, data: &mut [u8]) -> Result<()> {
        self.inner
            .lock()
            .map_err(|_| Error::Emulator("MMIO lock poisoned".into()))?
            .try_read(addr, data)
    }
    fn try_write(&mut self, addr: u64, data: &[u8]) -> Result<()> {
        self.inner
            .lock()
            .map_err(|_| Error::Emulator("MMIO lock poisoned".into()))?
            .try_write(addr, data)
    }
    fn read(&mut self, address: u64, data: &mut [u8]) {
        match self.inner.lock() {
            Ok(mut device) => device.read(address, data),
            Err(_) => data.fill(0xff),
        }
    }
    fn write(&mut self, address: u64, data: &[u8]) {
        if let Ok(mut device) = self.inner.lock() {
            device.write(address, data);
        }
    }

    fn read_modify_write(
        &mut self,
        address: u64,
        size: u8,
        operation: MmioRmwOp,
    ) -> Result<Vec<u8>> {
        operation.validate(size)?;
        self.inner
            .lock()
            .map_err(|_| Error::Emulator("MMIO RMW device lock poisoned".into()))?
            .read_modify_write(address, size, operation)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct IoRange {
    pub base: u16,
    pub len: u16,
}

impl IoRange {
    pub fn contains(&self, port: u16) -> bool {
        port >= self.base && port < self.base.saturating_add(self.len)
    }

    pub fn overlaps(&self, other: &IoRange) -> bool {
        let end = self.base.saturating_add(self.len);
        let other_end = other.base.saturating_add(other.len);
        self.base < other_end && other.base < end
    }
}

pub struct IoBus {
    devices: Vec<(IoRange, std::sync::Mutex<Box<dyn IoDevice>>)>,
    /// Optional PCI host bridge consulted for ports not claimed by a fixed
    /// device — this is how dynamically-assigned PCI I/O BARs are reached.
    pci: Option<std::sync::Arc<std::sync::Mutex<crate::devices::pci::PciStub>>>,
}

impl IoBus {
    pub fn new() -> Self {
        IoBus {
            devices: Vec::new(),
            pci: None,
        }
    }

    /// Attach the PCI host bridge as the fallback for unclaimed I/O ports.
    pub fn set_pci(
        &mut self,
        bridge: std::sync::Arc<std::sync::Mutex<crate::devices::pci::PciStub>>,
    ) {
        self.pci = Some(bridge);
    }

    pub fn register(&mut self, range: IoRange, dev: Box<dyn IoDevice>) -> Result<()> {
        for (existing_range, _) in &self.devices {
            if existing_range.overlaps(&range) {
                return Err(Error::DeviceOverlap {
                    base: range.base,
                    len: range.len,
                });
            }
        }
        self.devices.push((range, std::sync::Mutex::new(dev)));
        Ok(())
    }

    /// Concurrent `&self` port-I/O read: locks only the addressed device.
    pub fn read_shared(&self, port: u16, data: &mut [u8]) -> Result<()> {
        for (index, byte) in data.iter_mut().enumerate() {
            let current_port = port.saturating_add(index as u16);
            if let Some((_, device)) = self
                .devices
                .iter()
                .find(|(range, _)| range.contains(current_port))
            {
                let mut guard = device
                    .lock()
                    .map_err(|_| Error::Emulator("PIO device lock poisoned".into()))?;
                *byte = guard.read(current_port);
            } else if let Some(ref pci) = self.pci {
                *byte =
                    crate::devices::pci::PciStub::io_read_via(pci, current_port).unwrap_or(0xff);
            } else {
                *byte = 0xff;
            }
        }
        Ok(())
    }

    /// Concurrent `&self` port-I/O write: locks only the addressed device.
    pub fn write_shared(&self, port: u16, data: &[u8]) -> Result<()> {
        for (index, byte) in data.iter().enumerate() {
            let current_port = port.saturating_add(index as u16);
            if let Some((_, device)) = self
                .devices
                .iter()
                .find(|(range, _)| range.contains(current_port))
            {
                let mut guard = device
                    .lock()
                    .map_err(|_| Error::Emulator("PIO device lock poisoned".into()))?;
                guard.write(current_port, *byte);
            } else if let Some(ref pci) = self.pci {
                crate::devices::pci::PciStub::io_write_via(pci, current_port, *byte);
            }
        }
        Ok(())
    }

    pub fn read(&mut self, port: u16, data: &mut [u8]) -> Result<()> {
        self.read_shared(port, data)
    }

    pub fn write(&mut self, port: u16, data: &[u8]) -> Result<()> {
        self.write_shared(port, data)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MmioRange {
    pub base: u64,
    pub len: u64,
}

impl MmioRange {
    pub fn contains(&self, addr: u64) -> bool {
        addr >= self.base && addr < self.base.saturating_add(self.len)
    }

    pub fn overlaps(&self, other: &MmioRange) -> bool {
        let end = self.base.saturating_add(self.len);
        let other_end = other.base.saturating_add(other.len);
        self.base < other_end && other.base < end
    }
}

pub struct MmioBus {
    devices: Vec<(MmioRange, std::sync::Mutex<Box<dyn MmioDevice>>)>,
    /// Per-vCPU banked MMIO windows (e.g. x86 Local APIC at `0xFEE0_0000`)
    /// resolved by `cpu_index` without mutating the bus or taking a global lock.
    per_cpu_devices: Vec<(MmioRange, Vec<std::sync::Mutex<Box<dyn MmioDevice>>>)>,
    fallback: fallback::Fallback,
}

impl MmioBus {
    /// Resolve exactly one fixed device. No splitting or open-bus fallback.
    fn strict_device(
        &self,
        addr: u64,
        len: usize,
    ) -> Result<std::sync::MutexGuard<'_, Box<dyn MmioDevice>>> {
        Self::validate_extent(addr, len)?;
        if matches!(len, 1 | 2 | 4) {
            for (window, device) in &self.devices {
                if window.contains(addr) && window.contains(addr + (len - 1) as u64) {
                    return device
                        .lock()
                        .map_err(|_| Error::Emulator("MMIO lock poisoned".into()));
                }
            }
        }
        Err(Error::Emulator(format!(
            "invalid {len}-byte MMIO transaction at {addr:#x}"
        )))
    }

    pub fn read_strict(&self, addr: u64, data: &mut [u8]) -> Result<()> {
        self.strict_device(addr, data.len())?.try_read(addr, data)
    }

    pub fn write_strict(&self, addr: u64, data: &[u8]) -> Result<()> {
        self.strict_device(addr, data.len())?.try_write(addr, data)
    }

    pub fn new() -> Self {
        MmioBus {
            devices: Vec::new(),
            per_cpu_devices: Vec::new(),
            fallback: fallback::Fallback::default(),
        }
    }

    /// Fixed device windows. Native backends must exclude their complete pages.
    pub fn ranges(&self) -> Vec<MmioRange> {
        let mut ranges: Vec<MmioRange> = self.devices.iter().map(|(range, _)| *range).collect();
        for (range, _) in &self.per_cpu_devices {
            if !ranges
                .iter()
                .any(|existing| existing.base == range.base && existing.len == range.len)
            {
                ranges.push(*range);
            }
        }
        ranges
    }

    /// Register a CPU-banked MMIO window (e.g. per-vCPU LAPIC). Takes precedence
    /// in [`Self::read_shared`]/[`Self::write_shared`]/[`Self::rmw_shared`]
    /// while preserving legacy single-CPU [`Self::read`]/[`Self::write`] behavior.
    pub fn register_per_cpu(
        &mut self,
        range: MmioRange,
        per_cpu: Vec<Box<dyn MmioDevice>>,
    ) -> Result<()> {
        for (existing_range, _) in &self.per_cpu_devices {
            if existing_range.overlaps(&range) {
                return Err(Error::MmioOverlap {
                    base: range.base,
                    len: range.len,
                });
            }
        }
        let wrapped = per_cpu.into_iter().map(std::sync::Mutex::new).collect();
        self.per_cpu_devices.push((range, wrapped));
        Ok(())
    }

    /// Route unclaimed native MMIO exits through live PCI BAR decode.
    pub fn set_pci(
        &mut self,
        bridge: std::sync::Arc<std::sync::Mutex<crate::devices::pci::PciStub>>,
    ) {
        self.fallback.pci = Some(bridge);
    }

    /// Service ordinary RAM bytes trapped because a device shares their native
    /// page. Padding remains open bus. Only the native Intel backend needs this.
    pub(crate) fn set_ram_fallback(
        &mut self,
        memory: std::sync::Arc<vm_memory::GuestMemoryMmap>,
        reported: u64,
    ) -> Result<()> {
        let layout = crate::machine::pc::ram::Layout::new(reported)?;
        self.fallback.ram = Some((memory, layout));
        Ok(())
    }

    pub fn register(&mut self, range: MmioRange, dev: Box<dyn MmioDevice>) -> Result<()> {
        for (existing_range, _) in &self.devices {
            if existing_range.overlaps(&range) {
                return Err(Error::MmioOverlap {
                    base: range.base,
                    len: range.len,
                });
            }
        }
        self.devices.push((range, std::sync::Mutex::new(dev)));
        Ok(())
    }

    fn validate_extent(addr: u64, len: usize) -> Result<()> {
        if len != 0 && addr.checked_add((len - 1) as u64).is_none() {
            return Err(Error::InvalidConfig(
                "MMIO access extent wraps the address space".into(),
            ));
        }
        Ok(())
    }

    /// Keep one callback for each contiguous portion owned by one device.
    /// Splitting a register-sized transaction into byte writes changes device
    /// semantics; holes and mapping boundaries are the only bus split points.
    fn transaction_chunk(
        &self,
        addr: u64,
        remaining: usize,
        access: fallback::Access,
    ) -> Result<(Option<usize>, usize)> {
        if let Some(index) = self
            .devices
            .iter()
            .position(|(range, _)| range.contains(addr))
        {
            let range = self.devices[index].0;
            let available = range.base.saturating_add(range.len) - addr;
            return Ok((Some(index), available.min(remaining as u64) as usize));
        }
        let next = self
            .devices
            .iter()
            .map(|(range, _)| range.base)
            .filter(|base| *base > addr)
            .min();
        let count = next.map_or(remaining, |base| {
            (base - addr).min(remaining as u64) as usize
        });
        Ok((None, self.fallback.chunk(addr, count, access)?))
    }

    fn transfer_shared(
        &self,
        addr: u64,
        len: usize,
        access: fallback::Access,
        mut publish: impl FnMut(&Self, Option<usize>, std::ops::Range<usize>) -> Result<()>,
    ) -> Result<()> {
        Self::validate_extent(addr, len)?;
        if len == 0 {
            return Ok(());
        }
        let (first, count) = self.transaction_chunk(addr, len, access)?;
        let mut tail = Vec::new();
        let mut offset = count;
        while offset < len {
            let (device, count) =
                self.transaction_chunk(addr + offset as u64, len - offset, access)?;
            tail.push((device, offset..offset + count));
            offset += count;
        }
        publish(self, first, 0..count)?;
        for (device, part) in tail {
            publish(self, device, part)?;
        }
        Ok(())
    }

    fn per_cpu_device(
        &self,
        cpu_index: usize,
        addr: u64,
    ) -> Option<&std::sync::Mutex<Box<dyn MmioDevice>>> {
        let (_, bank) = self
            .per_cpu_devices
            .iter()
            .find(|(range, _)| range.contains(addr))?;
        bank.get(cpu_index)
    }

    /// Concurrent `&self` MMIO read routed by `cpu_index` for per-CPU banks.
    pub fn read_shared(&self, cpu_index: usize, addr: u64, data: &mut [u8]) -> Result<()> {
        self.transfer_shared(
            addr,
            data.len(),
            fallback::Access::Read,
            |bus, device, part| {
                let current = addr + part.start as u64;
                if let Some(banked) = bus.per_cpu_device(cpu_index, current) {
                    let mut guard = banked
                        .lock()
                        .map_err(|_| Error::Emulator("per-CPU MMIO device lock poisoned".into()))?;
                    guard.read(current, &mut data[part]);
                    Ok(())
                } else if let Some(index) = device {
                    let mut guard = bus.devices[index]
                        .1
                        .lock()
                        .map_err(|_| Error::Emulator("MMIO device lock poisoned".into()))?;
                    guard.read(current, &mut data[part]);
                    Ok(())
                } else {
                    bus.fallback.read(current, &mut data[part])
                }
            },
        )
    }

    /// Concurrent `&self` MMIO write routed by `cpu_index` for per-CPU banks.
    pub fn write_shared(&self, cpu_index: usize, addr: u64, data: &[u8]) -> Result<()> {
        self.transfer_shared(
            addr,
            data.len(),
            fallback::Access::Write,
            |bus, device, part| {
                let current = addr + part.start as u64;
                if let Some(banked) = bus.per_cpu_device(cpu_index, current) {
                    let mut guard = banked
                        .lock()
                        .map_err(|_| Error::Emulator("per-CPU MMIO device lock poisoned".into()))?;
                    guard.write(current, &data[part]);
                    Ok(())
                } else if let Some(index) = device {
                    let mut guard = bus.devices[index]
                        .1
                        .lock()
                        .map_err(|_| Error::Emulator("MMIO device lock poisoned".into()))?;
                    guard.write(current, &data[part]);
                    Ok(())
                } else {
                    bus.fallback.write(current, &data[part])
                }
            },
        )
    }

    /// Concurrent `&self` MMIO read-modify-write routed by `cpu_index` for per-CPU banks.
    pub fn rmw_shared(
        &self,
        cpu_index: usize,
        addr: u64,
        size: u8,
        operation: MmioRmwOp,
    ) -> Result<Vec<u8>> {
        operation.validate(size)?;
        Self::validate_extent(addr, usize::from(size))?;
        let (device, count) =
            self.transaction_chunk(addr, usize::from(size), fallback::Access::Rmw)?;
        if count != usize::from(size) {
            return Err(Error::InvalidConfig(
                "MMIO RMW crosses device mappings".into(),
            ));
        }
        if let Some(banked) = self.per_cpu_device(cpu_index, addr) {
            return banked
                .lock()
                .map_err(|_| Error::Emulator("per-CPU MMIO RMW lock poisoned".into()))?
                .read_modify_write(addr, size, operation);
        }
        match device {
            Some(index) => self.devices[index]
                .1
                .lock()
                .map_err(|_| Error::Emulator("MMIO RMW lock poisoned".into()))?
                .read_modify_write(addr, size, operation),
            None => self.fallback.rmw(addr, size, operation),
        }
    }

    pub fn read(&mut self, addr: u64, data: &mut [u8]) -> Result<()> {
        self.transfer_shared(
            addr,
            data.len(),
            fallback::Access::Read,
            |bus, device, part| {
                let current = addr + part.start as u64;
                if let Some(index) = device {
                    let mut guard = bus.devices[index]
                        .1
                        .lock()
                        .map_err(|_| Error::Emulator("MMIO device lock poisoned".into()))?;
                    guard.read(current, &mut data[part]);
                    Ok(())
                } else {
                    bus.fallback.read(current, &mut data[part])
                }
            },
        )
    }

    pub fn write(&mut self, addr: u64, data: &[u8]) -> Result<()> {
        self.transfer_shared(
            addr,
            data.len(),
            fallback::Access::Write,
            |bus, device, part| {
                let current = addr + part.start as u64;
                if let Some(index) = device {
                    let mut guard = bus.devices[index]
                        .1
                        .lock()
                        .map_err(|_| Error::Emulator("MMIO device lock poisoned".into()))?;
                    guard.write(current, &data[part]);
                    Ok(())
                } else {
                    bus.fallback.write(current, &data[part])
                }
            },
        )
    }

    /// Apply an indivisible scalar operation to one complete device mapping.
    /// A cross-mapping operation is rejected before any device access, since
    /// independent device locks cannot establish one atomic transaction.
    pub fn read_modify_write(
        &mut self,
        addr: u64,
        size: u8,
        operation: MmioRmwOp,
    ) -> Result<Vec<u8>> {
        operation.validate(size)?;
        Self::validate_extent(addr, usize::from(size))?;
        let (device, count) =
            self.transaction_chunk(addr, usize::from(size), fallback::Access::Rmw)?;
        if count != usize::from(size) {
            return Err(Error::InvalidConfig(
                "MMIO RMW crosses device mappings".into(),
            ));
        }
        match device {
            Some(index) => self.devices[index]
                .1
                .lock()
                .map_err(|_| Error::Emulator("MMIO RMW lock poisoned".into()))?
                .read_modify_write(addr, size, operation),
            None => self.fallback.rmw(addr, size, operation),
        }
    }
}

#[cfg(test)]
mod mmio_tests {
    use super::*;

    struct DummyMmio {
        last: u8,
    }

    impl MmioDevice for DummyMmio {
        fn read(&mut self, _addr: u64, data: &mut [u8]) {
            if let Some(first) = data.first_mut() {
                *first = self.last;
            }
        }

        fn write(&mut self, _addr: u64, data: &[u8]) {
            if let Some(first) = data.first() {
                self.last = *first;
            }
        }
    }

    #[test]
    fn mmio_register_rejects_overlap() {
        let mut bus = MmioBus::new();
        bus.register(
            MmioRange {
                base: 0x1000,
                len: 0x10,
            },
            Box::new(DummyMmio { last: 0 }),
        )
        .unwrap();
        let err = bus
            .register(
                MmioRange {
                    base: 0x1008,
                    len: 0x10,
                },
                Box::new(DummyMmio { last: 0 }),
            )
            .unwrap_err();
        match err {
            Error::MmioOverlap { .. } => {}
            _ => panic!("unexpected error"),
        }
    }

    #[test]
    fn mmio_read_write_dispatches() {
        let mut bus = MmioBus::new();
        bus.register(
            MmioRange {
                base: 0x2000,
                len: 1,
            },
            Box::new(DummyMmio { last: 0 }),
        )
        .unwrap();
        bus.write(0x2000, &[0xaa]).unwrap();
        let mut data = [0u8; 1];
        bus.read(0x2000, &mut data).unwrap();
        assert_eq!(data[0], 0xaa);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyDevice {
        last: u8,
    }

    impl IoDevice for DummyDevice {
        fn read(&mut self, _port: u16) -> u8 {
            self.last
        }

        fn write(&mut self, _port: u16, value: u8) {
            self.last = value;
        }
    }

    #[test]
    fn register_rejects_overlap() {
        let mut bus = IoBus::new();
        bus.register(
            IoRange {
                base: 0x3f8,
                len: 8,
            },
            Box::new(DummyDevice { last: 0 }),
        )
        .unwrap();
        let err = bus
            .register(
                IoRange {
                    base: 0x3fc,
                    len: 8,
                },
                Box::new(DummyDevice { last: 0 }),
            )
            .unwrap_err();
        match err {
            Error::DeviceOverlap { .. } => {}
            _ => panic!("unexpected error"),
        }
    }

    #[test]
    fn read_write_dispatches() {
        let mut bus = IoBus::new();
        bus.register(
            IoRange { base: 0x60, len: 1 },
            Box::new(DummyDevice { last: 0 }),
        )
        .unwrap();

        bus.write(0x60, &[0x5a]).unwrap();
        let mut data = [0u8; 1];
        bus.read(0x60, &mut data).unwrap();
        assert_eq!(data[0], 0x5a);
    }
}

#[cfg(test)]
#[path = "bus/mmio_transactions.rs"]
mod mmio_transactions;

#[cfg(test)]
mod native_fallback_tests;
