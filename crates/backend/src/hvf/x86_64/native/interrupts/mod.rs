//! Event injection, interrupt windows and task priority.

pub(super) mod cr8;
mod delivery;
pub(super) mod event_injection;
pub(super) mod interrupt_shadow;
pub(super) mod interrupt_window;
mod priority;
pub(super) mod priority_native;

use super::execution::retirement;
