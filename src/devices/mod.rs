//! Compatibility imports for the device models in `rax-devices`.

pub use rax_devices::audio::ac97;
pub use rax_devices::display::vga;
pub use rax_devices::firmware::fw_cfg;
pub use rax_devices::input::i8042;
pub use rax_devices::interrupt::{ioapic, lapic, pic, vic as pl190_vic};
pub use rax_devices::network::e1000;
pub use rax_devices::serial::{debug, pl011, uart16550 as serial};
pub use rax_devices::soc::{crypto, integrator, s3c64xx, s5l8900, sysctl, versatile};
pub use rax_devices::storage::{ahci, block, fdc, ide, io_pool, nvme, onenand};
pub use rax_devices::timer::{hpet, pit, pl031_rtc, rtc, sp804_timer};
pub use rax_devices::usb::uhci;
pub use rax_devices::{bus, dma, pci, virtio};

pub mod map {
    //! Fixed addresses of debug consoles and UARTs.
    pub use rax_devices::serial::debug::{
        PORT_BASE as X86_DEBUG_PORT_BASE, PORT_LEN as X86_DEBUG_PORT_LEN,
    };
    pub use rax_devices::serial::{
        HEXAGON_DEBUG_MMIO_BASE, HEXAGON_DEBUG_MMIO_LEN, HEXAGON_UART_MMIO_BASE,
        HEXAGON_UART_MMIO_LEN,
    };
}

pub(crate) use rax_devices::checkpoint::checkpoint_serde;
pub(crate) use rax_devices::soc::hexagon;
pub(crate) use rax_devices::timer::comet_timer;
