//! Two-byte opcode dispatcher implementations.

mod escape_38;
mod escape_3a;
mod group7;
mod mmx_state;
mod primary;

pub(crate) use group7::group_15_memory_is_reserved;
