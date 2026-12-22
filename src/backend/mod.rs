//! Public imports for the backend crates.

pub mod emulator;

/// Linux KVM backend.
#[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
pub mod kvm {
    pub use rax_backend::kvm::{KvmBackend, KvmVcpu, KvmVm, NativeVcpuFd, OwnedVcpuFd, x86_64};
}

/// macOS Hypervisor.framework backends: x86-64 guests on Intel Macs and
/// AArch64 guests on Apple Silicon.
#[cfg(all(feature = "hvf", target_os = "macos"))]
pub mod hvf {
    #[cfg(feature = "guest-x86_64")]
    pub use rax_backend::hvf::common::rosetta;

    #[cfg(all(feature = "guest-arm", target_arch = "aarch64"))]
    pub use rax_backend::hvf::aarch64 as arm64;
    #[cfg(all(feature = "guest-arm", target_arch = "aarch64"))]
    pub use rax_backend::hvf::aarch64::{self, HvfArm64Backend, HvfArm64Vcpu, HvfArm64Vm};

    #[cfg(all(feature = "guest-x86_64", target_arch = "x86_64"))]
    pub use rax_backend::hvf::x86_64::{self, HvfBackend, HvfVcpu, HvfVm};
}

pub use rax_backend::{Backend, CheckpointBoundary, Vm};
pub use rax_vm::backend::create;
