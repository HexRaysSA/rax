//! Image loading and platform contracts shared by ARM926 boards.

pub mod boot;
pub mod platform;

use std::sync::{Arc, Mutex};

use crate::machine::{BoardDevices, BoardSetup};
use rax_core::error::Result;
use rax_devices::bus::{IoBus, MmioBus};

/// Create the devices of a board whose CPU serves the PL011 at `uart_base` and
/// takes console input from a queue. An external CPU does not read the queue,
/// so its board uses the 16550.
pub(super) fn setup_board_devices(
    uart_base: u64,
    setup: &BoardSetup<'_>,
    io_bus: &mut IoBus,
    mmio_bus: &mut MmioBus,
) -> Result<BoardDevices> {
    if setup.external_cpu {
        return BoardDevices::with_uart(Some(uart_base), setup, io_bus, mmio_bus);
    }
    let devices = BoardDevices::with_other_console(Some(uart_base), setup, io_bus, mmio_bus)?;
    Ok(BoardDevices {
        arm926_rx: Some(Arc::new(Mutex::new(Vec::new()))),
        ..devices
    })
}
