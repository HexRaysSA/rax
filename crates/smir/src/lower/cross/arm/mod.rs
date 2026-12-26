//! Arm guest lowering by execution state and target host.

pub mod aarch32 {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    pub mod region;
    pub mod x86_64;
}

pub mod aarch64 {
    pub mod x86_64;
}
