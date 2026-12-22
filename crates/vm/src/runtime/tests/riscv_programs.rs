//! RV64 guest programs shared with the root integration tests.

#[path = "../../../../../tests/support/riscv_clint.rs"]
pub(super) mod clint;
#[path = "../../../../../tests/support/riscv_startup.rs"]
pub(super) mod image;
#[path = "../../../../../tests/support/riscv_plic_uart.rs"]
pub(super) mod plic_uart;
#[path = "../../../../../tests/support/riscv_supervisor_irq.rs"]
pub(super) mod supervisor_irq;
