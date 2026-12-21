//! Apple S5L8900 firmware loading and runtime re-exports.

pub mod boot;

pub use rax_backend_emulator::arm::boards::s5l8900 as runtime;
pub use runtime::S5L8900Vcpu;
