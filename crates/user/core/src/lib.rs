//! Executable image parsing and host services across OS personalities.

pub mod clock;
pub mod console;
pub mod entropy;
pub mod fork;
pub mod image;
pub mod isa;
pub mod mm;
pub mod readiness;
pub mod sched;
pub mod supplied_fs;
pub mod trace;

#[cfg(any(test, feature = "test-instrumentation"))]
#[doc(hidden)]
pub mod test_support {
    pub mod backing;
    #[cfg(unix)]
    pub mod fork;

    /// The repository root as a string literal, for `include_bytes!`,
    /// `include_str!` and `concat!` in the crates under `crates/user/`.
    /// `CARGO_MANIFEST_DIR` is the directory of the crate that expands it.
    #[macro_export]
    macro_rules! repository_root {
        () => {
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../..")
        };
    }
}
