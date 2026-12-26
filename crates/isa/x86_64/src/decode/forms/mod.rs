//! Encodings that raise an exception although their opcode exists.
//!
//! The dispatchers check these before a handler runs, so that handlers only see
//! prefix fields that select an instruction and registers that are available.

pub(crate) mod evex;
pub(crate) mod extensions;
pub(crate) mod legacy;
pub(crate) mod vector_state;
pub(crate) mod vex;
