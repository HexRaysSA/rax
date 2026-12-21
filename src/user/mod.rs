//! Userland (process-level) emulation.
//!
//! This subsystem runs a single guest *program* rather than a whole machine:
//! the guest's user-mode instructions execute on RAX's software CPUs, while
//! operating-system services requested through system calls are implemented
//! by an OS personality on the host. It is the engine behind the `rax-user`
//! binary.
//!
//! | Module | Owns |
//! |---|---|
//! | [`image`] | Executable file formats (ELF, Mach-O, PE) and their validation |
//! | [`mm`] | Guest address spaces: VMAs, demand-populated frames, faults |
//! | [`cpu`] | OS-neutral CPU adapters running each ISA core unprivileged |
//! | [`trace`] | Per-instruction trace sink shared by the CPU adapters |
//! | [`linux`] | The Linux personality (Unix hosts) |
//! | [`darwin`] | The Darwin (macOS) personality (portable closed profile; Unix host services) |
//! | [`windows`] | The Windows personality |
//!
//! The subsystem is independent of `machine/`, `devices/`, and `vm/runtime`:
//! there is no board, firmware, or device model, only a guest address space,
//! one or more guest threads, and the personality that services them.

pub(crate) use rax_user_core::entropy;
pub use rax_user_core::{clock, console, image, sched, trace};

pub mod cpu;
#[cfg(feature = "user-darwin")]
pub use rax_user_darwin as darwin;
pub mod debug;
#[cfg(feature = "user-linux")]
pub use rax_user_linux as linux;
pub mod mm;
pub(crate) mod readiness;
pub mod supplied_fs;
#[cfg(all(test, unix))]
pub(crate) use rax_user_core::test_support::fork as test_fork;
#[cfg(feature = "user-windows")]
pub use rax_user_windows as windows;
