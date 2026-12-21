//! Samsung S3C64xx runtime re-exports.

pub use rax_backend_emulator::arm::boards::s3c64xx as runtime;
pub use runtime::{Armv6Vcpu, S3C_RAM_BASE, S3C_RAM_SIZE};
