//! Qualcomm QSC6270 peripherals and the LCD module of the GT-B2710 handset.
//!
//! No register manual is public. Each model cites the XEKC1 firmware code that
//! uses its registers and rejects every access outside that evidence. Models
//! take physical addresses, and the machine registers their windows.

pub mod gpio;
pub mod interrupts;
pub mod panel;
