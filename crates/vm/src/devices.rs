//! Short names for the device models that boards and the runtime connect.

pub(crate) use rax_devices::audio::ac97;
pub(crate) use rax_devices::display::vga;
pub(crate) use rax_devices::firmware::fw_cfg;
pub(crate) use rax_devices::input::i8042;
pub(crate) use rax_devices::interrupt::{ioapic, lapic, pic};
pub(crate) use rax_devices::network::e1000;
pub(crate) use rax_devices::serial::{debug, pl011, uart16550 as serial};
pub(crate) use rax_devices::soc::{s3c64xx, sysctl};
pub(crate) use rax_devices::storage::{ahci, block, fdc, ide, io_pool, nvme, onenand};
pub(crate) use rax_devices::timer::{hpet, pit, rtc};
pub(crate) use rax_devices::usb::uhci;
pub(crate) use rax_devices::{bus, dma, pci, virtio};
