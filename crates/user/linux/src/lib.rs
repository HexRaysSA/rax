//! Linux personality: runs Linux user-space programs.
//!
//! The personality implements the Linux 6.19 system-call ABI for x86-64,
//! AArch64, and RV64 guests on a Unix host. Guest programs are loaded as
//! `binfmt_elf` would load them (with address-space randomization disabled),
//! execute on RAX's CPU cores in user mode, and have their system calls
//! serviced against the host: files and directories map to host files
//! (optionally overlaid by a guest sysroot), time comes from host clocks,
//! and memory management operates on the emulated address space.
//!
//! | Module | Owns |
//! |---|---|
//! | [`abi`] | Per-ABI numbering, constants, and structure layouts |
//! | [`arch`] | Per-ISA register conventions and exception-to-signal mapping |
//! | [`loader`] | ELF image loading |
//! | [`exec`] | Program images and the `execve` point of no return |
//! | [`stack`] | Initial stack and auxiliary vector |
//! | `memory` | Mapping transactions, lock accounting, process leases, and memory ownership |
//! | [`filesystem`] | Guest paths, the sysroot overlay, open files, descriptors |
//! | [`fsnotify`] | File-system events and inotify instances |
//! | [`procfs`] | Synthesized `/proc` and `/sys` entries |
//! | [`fdinfo`] | `/proc/<pid>/fdinfo` |
//! | [`process`] | Processes and threads |
//! | [`scheduling`] | Running threads on the one emulated CPU |
//! | [`priority`] | Tasks' scheduling attributes and I/O priorities |
//! | [`rseq`] | Restartable sequences on the return to user mode |
//! | [`ptrace`] | Process tracing between `rax-user` processes: links, messages, register sets, system-call stops, steps |
//! | `recording` | What a recording learns about calls, signals and ends |
//! | [`syscall`] | System-call dispatch and handlers |
//! | [`signal`] | Signals: records, queues, frames, delivery |
//! | [`futex`] | Futex wait queues, PI ownership, robust lists |
//! | [`children`] | Child processes and their status records |
//! | [`ipc`] | System V IPC objects and POSIX message queues, shared by the processes of a namespace |
//! | [`aio`] | Linux AIO contexts: completion rings and request slots |
//! | [`seccomp`] | System-call filters: strict mode and classic BPF |
//! | [`time`] | Interval timers and POSIX timers |
//! | [`wait`] | Sleeping in system calls on descriptors, deadlines, and signals |
//! | [`host`] | The host services `std` does not expose |
//! | [`sigmail`] | Senders of signals between `rax-user` processes |

/// Whether the legacy Unix host-service profile is available. Closed
/// embedding uses its own supplied namespace and does not require these services.
pub const HOST_SERVICES_AVAILABLE: bool = cfg!(unix);

pub mod abi;
pub mod aio;
pub mod arch;
pub mod children;
mod debug;
pub mod embedding;
pub mod exec;
pub mod fdinfo;
pub mod filesystem;
pub mod fsnotify;
pub mod futex;
pub mod host;
pub mod ipc;
pub mod loader;
pub(crate) mod memory;
#[cfg(unix)]
pub mod net;
pub(crate) mod parallel;
pub mod priority;
pub mod process;
pub mod procfs;
pub mod ptrace;
mod recording;
pub mod rseq;
pub mod runtime_files;
pub mod scheduling;
pub mod seccomp;
#[cfg(unix)]
pub mod sigmail;
pub mod signal;
mod socket_control;
pub mod stack;
pub mod syscall;
pub mod time;
pub mod uring;
pub mod wait;

#[cfg(test)]
mod tests;

pub use filesystem as fs;
pub use process::{ExitStatus, LinuxConfig, LinuxProcess, SpawnError};
pub use scheduling as sched;
pub use scheduling::RunStatus;
pub use time::{interval_timers as timers, posix_timers};
