//! Concurrent `&self` MMIO routing with per-CPU LAPIC banks and legacy override compatibility.
use super::*;
use rax_devices::bus::MmioRmwOp;
use rax_devices::interrupt::lapic::LapicDevice;

/// Concurrent `&self` MMIO read routed through `per_cpu_devices` (LAPIC) when registered.
pub(in crate::runtime) fn read_shared(
    bus: &MmioBus,
    apics: &[Arc<std::sync::Mutex<LocalApic>>],
    cpu: usize,
    address: u64,
    bytes: &mut [u8],
) -> Result<()> {
    let end = u128::from(address) + bytes.len() as u128;
    if bytes.len() != 0 && address < LAPIC_BASE + LAPIC_SIZE && end > u128::from(LAPIC_BASE) {
        if apics.get(cpu).is_none() {
            return Err(Error::InvalidConfig("MMIO CPU has no local APIC".into()));
        }
    }
    bus.read_shared(cpu, address, bytes)
}

/// Concurrent `&self` MMIO write routed through `per_cpu_devices` (LAPIC) when registered.
pub(in crate::runtime) fn write_shared(
    bus: &MmioBus,
    apics: &[Arc<std::sync::Mutex<LocalApic>>],
    cpu: usize,
    address: u64,
    bytes: &[u8],
) -> Result<()> {
    let end = u128::from(address) + bytes.len() as u128;
    if bytes.len() != 0 && address < LAPIC_BASE + LAPIC_SIZE && end > u128::from(LAPIC_BASE) {
        if apics.get(cpu).is_none() {
            return Err(Error::InvalidConfig("MMIO CPU has no local APIC".into()));
        }
    }
    bus.write_shared(cpu, address, bytes)
}

/// Concurrent `&self` MMIO RMW routed through `per_cpu_devices` (LAPIC) when registered.
pub(in crate::runtime) fn rmw_shared(
    bus: &MmioBus,
    apics: &[Arc<std::sync::Mutex<LocalApic>>],
    cpu: usize,
    address: u64,
    size: u8,
    operation: MmioRmwOp,
) -> Result<Vec<u8>> {
    let end = u128::from(address) + u128::from(size);
    if size != 0 && address < LAPIC_BASE + LAPIC_SIZE && end > u128::from(LAPIC_BASE) {
        if apics.get(cpu).is_none() {
            return Err(Error::InvalidConfig("MMIO CPU has no local APIC".into()));
        }
    }
    bus.rmw_shared(cpu, address, size, operation)
}

fn with_cpu<T>(
    bus: &mut MmioBus,
    apics: &[Arc<std::sync::Mutex<LocalApic>>],
    cpu: usize,
    address: u64,
    size: usize,
    action: impl FnOnce(&mut MmioBus) -> Result<T>,
) -> Result<T> {
    let end = u128::from(address) + size as u128;
    if size == 0 || address >= LAPIC_BASE + LAPIC_SIZE || end <= u128::from(LAPIC_BASE) {
        return action(bus);
    }
    let apic = apics
        .get(cpu)
        .ok_or_else(|| Error::InvalidConfig("MMIO CPU has no local APIC".into()))?;
    bus.with_device_override(
        MmioRange {
            base: LAPIC_BASE,
            len: LAPIC_SIZE,
        },
        Box::new(LapicDevice::new(apic.clone())),
        action,
    )
}
pub(in crate::runtime) fn read(
    bus: &mut MmioBus,
    apics: &[Arc<std::sync::Mutex<LocalApic>>],
    cpu: usize,
    address: u64,
    bytes: &mut [u8],
) -> Result<()> {
    with_cpu(bus, apics, cpu, address, bytes.len(), |bus| {
        bus.read(address, bytes)
    })
}
pub(in crate::runtime) fn write(
    bus: &mut MmioBus,
    apics: &[Arc<std::sync::Mutex<LocalApic>>],
    cpu: usize,
    address: u64,
    bytes: &[u8],
) -> Result<()> {
    with_cpu(bus, apics, cpu, address, bytes.len(), |bus| {
        bus.write(address, bytes)
    })
}
pub(in crate::runtime) fn rmw(
    bus: &mut MmioBus,
    apics: &[Arc<std::sync::Mutex<LocalApic>>],
    cpu: usize,
    address: u64,
    size: u8,
    operation: MmioRmwOp,
) -> Result<Vec<u8>> {
    with_cpu(bus, apics, cpu, address, usize::from(size), |bus| {
        bus.read_modify_write(address, size, operation)
    })
}
