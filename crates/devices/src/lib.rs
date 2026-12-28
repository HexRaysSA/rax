//! Portable device models and bus transactions. Machines supply the wiring.
//!
//! Modules group models by the function they serve in a machine. Controllers
//! that CPU backends also use live in the guest device crates and are
//! re-exported under the same groups.

pub use rax_devices_core::{bus, pc_firmware, pci};

pub mod dma;
pub mod interrupt;
pub mod register;
pub mod soc;
pub mod storage;
pub mod timer;
pub mod virtio;

pub mod audio {
    pub mod ac97;
}

pub mod checkpoint {
    //! Bounded decoding for saved device state.
    pub use rax_core::checkpoint_serde;

    pub(crate) use rax_devices_core::checkpoint_wire;
}

pub mod display {
    pub mod vga;
}

pub mod firmware {
    pub mod fw_cfg;
}

pub mod power {
    pub use rax_devices_pc::pm;
}

pub mod input {
    pub mod i8042;
}

pub mod network {
    pub mod e1000;
}

pub mod serial {
    pub mod debug;
    pub mod uart16550;

    pub use rax_devices_arm::pl011;
    pub use rax_devices_hexagon::{
        HEXAGON_DEBUG_MMIO_BASE, HEXAGON_DEBUG_MMIO_LEN, HEXAGON_UART_MMIO_BASE,
        HEXAGON_UART_MMIO_LEN,
    };
}

pub mod usb {
    pub mod uhci;
}
