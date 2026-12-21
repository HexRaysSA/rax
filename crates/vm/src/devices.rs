//! Short names for the device models that boards and the runtime connect.

pub(crate) use rax_devices::interconnect::{bus, dma, map, pci, virtio};
pub(crate) use rax_devices::interrupt::{ioapic, lapic, pic};
pub(crate) use rax_devices::peripheral::{
    ac97, debug, e1000, fw_cfg, i8042, pl011, serial, uhci, vga,
};
pub(crate) use rax_devices::soc::{s3c64xx, sysctl};
pub(crate) use rax_devices::storage::{ahci, block, fdc, ide, nvme, onenand};
pub(crate) use rax_devices::support::io_pool;
pub(crate) use rax_devices::timer::{hpet, pit, rtc};
