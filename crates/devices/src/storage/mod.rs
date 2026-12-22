pub(crate) use crate::checkpoint::checkpoint_wire;

/// Block image access shared by VirtIO, AHCI and NVMe.
pub use rax_devices_core::block_image as image;

pub mod ahci;
pub mod block;
pub mod fdc;
pub mod ide;
pub mod io_pool;
pub mod nvme;
pub mod onenand;
