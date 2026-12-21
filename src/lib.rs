#![allow(
    warnings,
    clippy::approx_constant,
    clippy::bad_bit_mask,
    clippy::eq_op,
    clippy::erasing_op,
    clippy::overly_complex_bool_expr
)]

#[cfg(feature = "all-guests")]
pub mod backend;
#[cfg(feature = "all-guests")]
pub mod config;
#[cfg(feature = "all-guests")]
pub mod debug;
#[cfg(feature = "all-guests")]
pub mod devices;
pub mod host;
pub mod isa;
#[cfg(feature = "all-guests")]
pub mod machine;
pub mod observability;
#[cfg(feature = "all-guests")]
pub use rax_oracle as oracle;
#[cfg(feature = "all-guests")]
pub mod smir;
#[cfg(any(
    feature = "guest-arm",
    feature = "guest-riscv",
    feature = "guest-x86_64"
))]
pub mod user;
#[cfg(feature = "all-guests")]
pub mod vm;

// Compatibility aliases for the pre-reorganization public module paths. New
// code should use `isa`, `machine`, `vm`, `debug`, `observability`, and `host`.
pub use host::{console, terminal};
#[cfg(feature = "guest-arm")]
pub use isa::arm;
#[cfg(feature = "guest-riscv")]
pub use isa::riscv;
#[cfg(feature = "all-guests")]
pub use machine as arch;
#[cfg(feature = "all-guests")]
pub use oracle as isa_oracle;
#[cfg(feature = "all-guests")]
pub use vm::runtime as vmm;
#[cfg(feature = "all-guests")]
pub use vm::vcpu as cpu;
#[cfg(feature = "all-guests")]
pub use vm::{memory, snapshot, timing};

#[cfg(all(feature = "debug", feature = "all-guests"))]
pub use debug::gdb;
#[cfg(feature = "profiling")]
pub use observability::profiling;
#[cfg(feature = "trace")]
pub use observability::trace;

pub use rax_core::{Error, Result, codec, error};

#[cfg(test)]
mod tests {
    #[test]
    fn wire_format_is_independent_of_guest_selection() {
        let bytes = [0x78, 0x56, 0x34, 0x12];
        assert_eq!(crate::codec::serialize(&0x1234_5678u32).unwrap(), bytes);
        let decoded = crate::codec::deserialize::<u32>(&bytes).unwrap();
        assert_eq!(decoded, 0x1234_5678);
    }
}
