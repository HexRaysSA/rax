//! Native code compared with interpretation and direct execution.

#[cfg(feature = "all-guests")]
mod aarch64;
#[cfg(all(feature = "guest-arm", feature = "smir-jit", target_arch = "x86_64"))]
mod cross;
#[cfg(all(feature = "guest-arm", feature = "guest-x86_64"))]
mod emitted_x86_64;
#[cfg(feature = "guest-x86_64")]
mod validation;
