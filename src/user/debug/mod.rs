//! User-mode (`rax-user`) debugging support (GDB Remote Serial Protocol).

pub mod gdb;

pub use gdb::{UserDebugRunResult, UserDebugTarget, UserGdbServer, user_target_xml};
