//! smir::lift::x86_64::scalar submodules

mod arithmetic;
mod control_flow;
pub(crate) use control_flow::mask_near_ip;
mod control_regs;
mod crc32;
mod data_movement;
mod debug_regs;
mod group11;
mod group15;
mod group5;
mod invpcid;
mod machine_status;
mod mode32;
mod mode32_bcd;
mod movdir;
mod movrs;
mod selector;
mod shift_bit;
mod string;
mod system;
mod tsx;
mod x87;
pub use x87::*;
mod xop_tbm;
