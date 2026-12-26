//! Board runtimes whose devices are part of CPU execution.

pub mod arm926;
mod native;
#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod native_pair;
pub mod s3c64xx;
pub mod s5l8900;
