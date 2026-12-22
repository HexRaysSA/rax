//! Assembled RV64 guests for board and VM tests. The root integration tests
//! compile `clint` and `startup` as well.
#[cfg(feature = "all-guests")]
pub(crate) mod clint;
#[cfg(feature = "all-guests")]
pub(crate) mod plic_uart;
pub(crate) mod startup;
#[cfg(feature = "all-guests")]
pub(crate) mod supervisor_irq;
