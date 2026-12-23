//! User-mode (`rax-user`) debugging support (GDB Remote Serial Protocol).

pub mod gdb {
    //! Compatibility exports for the server in `rax_user_cpu::debug`.

    pub use rax_user_cpu::debug::{
        UserDebugRunResult, UserDebugTarget, UserGdbServer, user_target_xml,
    };
}

pub use gdb::{UserDebugRunResult, UserDebugTarget, UserGdbServer, user_target_xml};
