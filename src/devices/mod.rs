//! Compatibility imports for the device models in `rax-devices`.

pub use rax_devices::interconnect::{bus, dma, map, pci, virtio};
pub use rax_devices::interrupt::{ioapic, lapic, pic, pl190_vic};
pub use rax_devices::peripheral::{ac97, debug, e1000, fw_cfg, i8042, pl011, serial, uhci, vga};
pub use rax_devices::soc::{integrator, s3c64xx, s5l8900, sysctl, versatile};
pub use rax_devices::storage::{ahci, block, fdc, ide, nvme, onenand};
pub use rax_devices::support::{crypto, io_pool};
pub use rax_devices::timer::{hpet, pit, pl031_rtc, rtc, sp804_timer};

pub(crate) use rax_devices::soc::hexagon;
pub(crate) use rax_devices::support::checkpoint_serde;
pub(crate) use rax_devices::timer::comet_timer;
