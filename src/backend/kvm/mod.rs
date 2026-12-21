//! Linux KVM backend.

pub mod x86_64;

pub(crate) use x86_64::CheckpointImage;
pub use x86_64::{KvmBackend, KvmVcpu, KvmVm, NativeVcpuFd, OwnedVcpuFd};
