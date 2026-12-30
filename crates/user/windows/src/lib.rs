//! Windows process emulation for PE32 x86 and PE32+ x64/ARM64 images.
//!
//! Guest instructions execute in the existing unprivileged ISA adapters.
//! The personality supplies process memory, loader state, threads, and DLL
//! services through checked guest-memory accesses.

pub mod abi;
mod appcompat;
pub mod arch;
pub mod context;
mod debug;
pub mod dll;
mod embedding;
pub mod filesystem;
pub use filesystem as fs;
pub(crate) mod gui;
pub mod heap;
pub mod hle;
pub use abi::layout;
pub mod loader;
mod mapped_filename;
pub mod memory;
pub(crate) mod native;
mod nls;
pub mod nt;
pub mod object_namespace;
pub mod objects;
mod policy;
pub mod process;
mod recording;
pub mod registry;
mod scheduling;
mod security;
pub mod seh;
pub mod sync;
mod time;
pub mod tls;
pub mod traps;
mod wnf;

pub use arch::WinArch;
pub use process::{ExitStatus, SpawnError, WinVersion, WindowsConfig, WindowsProcess};
