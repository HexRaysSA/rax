//! ELF decoding without a loader's admission policy.
//!
//! [`ElfFile`] reads the images that machine loaders accept. Process
//! personalities apply their own rules to the same [`decode`] functions; the
//! Linux `execve` rules live in `rax-user-core`.
//!
//! All offset arithmetic is checked, so a hostile file produces an error and
//! never a panic or an out-of-bounds slice.

pub mod decode;
mod file;
pub mod metadata;
pub mod types;

#[cfg(test)]
mod tests;

pub use file::{ElfFile, FileError};
pub use metadata::Defect;
pub use types::*;
