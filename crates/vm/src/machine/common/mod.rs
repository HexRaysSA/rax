//! Boot data formats shared by boards from different guest families.

pub mod atags;
pub(crate) mod elf;

pub use rax_platform::fdt;
