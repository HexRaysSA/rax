//! Lifted instructions compared with direct execution.

#[cfg(feature = "guest-arm")]
mod armv5;
#[cfg(feature = "guest-hexagon")]
mod hexagon;
#[cfg(feature = "guest-riscv")]
mod riscv;
#[cfg(feature = "guest-x86_64")]
mod x86_64;
