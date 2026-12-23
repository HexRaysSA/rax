//! Private frame of a native Hexagon packet and its exchange with guest state.
//!
//! A packet leaf receives one pointer to an array of 64-bit cells. The fixed
//! cells in `frame` hold registers, status and requests to the vCPU. The packet
//! lowerer allocates temporaries and vector spans behind them for each packet.

mod controls;
pub(crate) mod frame;
pub(crate) mod registers;
pub(crate) mod vectors;

pub(crate) use controls::Controls;
pub use controls::PacketState;
