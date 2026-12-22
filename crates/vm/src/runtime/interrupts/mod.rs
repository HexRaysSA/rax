//! Interrupt lines, local APIC delivery and interprocessor requests.
use super::*;

mod ipi;
mod lapic;
pub(super) mod pc;
pub(super) mod serial;
