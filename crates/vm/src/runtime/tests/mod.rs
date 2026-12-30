//! Tests of the assembled VM, grouped by the behavior or guest they run.
use super::construction::*;
use super::devices::*;
use super::interrupts::{pc as pc_interrupts, serial::drive_legacy_serial_irq};
use super::*;

mod aarch64_cluster;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod arm926_native;
mod backend_context;
mod board_devices;
mod board_selection;
mod bundle;
mod checkpoint;
mod clock;
mod cortex_m_context;
mod cpu_identity;
mod cpu_set;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod device_code;
mod execution;
pub(super) mod fixture;
#[cfg(feature = "debug")]
mod gdb_lifecycle;
#[cfg(feature = "debug")]
mod gdb_smp;
mod gsc_bounded;
mod gsc_context;
mod hexagon_context;
mod idle_timer;
mod lapic;
mod lapic_clock;
mod lapic_priority;
mod mmio_rmw;
#[cfg(all(feature = "hvf", target_os = "macos", target_arch = "aarch64"))]
mod native_checkpoint;
#[cfg(all(feature = "hvf", target_os = "macos", target_arch = "x86_64"))]
mod native_intel_checkpoint;
mod native_mmio;
mod native_scheduling;
mod observation;
mod parallel_errors;
mod parallel_stress;
mod pc_firmware;
mod pc_owned_capture;
mod resume;
mod riscv_clint;
mod riscv_context;
mod riscv_plic;
mod riscv_startup;
mod riscv_supervisor_irq;
mod riscv_trap;
mod rtc_clock;
mod s5l_bounded;
mod s5l_context;
mod storage;
mod x86_context;
