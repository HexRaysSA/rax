//! System instructions and registers, exceptions, interrupts, timers and
//! stepping with architectural exception delivery.

pub mod exceptions;

mod calls;
mod counter;
mod exception_entry;
mod exception_return;
mod instruction_debug;
mod instructions;
mod interrupt_delivery;
mod psci_entry;
mod registers;
mod step;
// A CPU without native code keeps no translations.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod tlbi;

#[cfg(test)]
mod clrex_tests;
#[cfg(test)]
mod instruction_debug_tests;
#[cfg(test)]
mod interrupt_delivery_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod timer_output_tests;

pub(super) use counter::SystemCounterBinding;
pub use counter::SystemCounterState;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(super) use step::SystemPreparation;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(super) use tlbi::{TlbInvalidation, asid_in};
