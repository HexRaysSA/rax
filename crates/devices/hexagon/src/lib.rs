//! Hardware shared by the Hexagon processor model and board adapters.

pub mod comet_timer;
pub mod subsystem;

pub const HEXAGON_UART_MMIO_BASE: u64 = 0xf000_0000;
pub const HEXAGON_UART_MMIO_LEN: u64 = 8;

pub const HEXAGON_DEBUG_MMIO_BASE: u64 = 0xf000_1000;
pub const HEXAGON_DEBUG_MMIO_LEN: u64 = 1;
