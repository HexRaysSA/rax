//! The native execution plane of the eBPF and SBPF suites.
//!
//! [`NativeEngine::new`] returns `None` in builds without the `smir-jit`
//! feature and on hosts without an eBPF code generator.

#![allow(dead_code)]

pub use plane::NativeEngine;

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod plane {
    use rax::isa::ebpf::jit::{EbpfJit, EbpfJitOptions};
    use rax::isa::ebpf::{EbpfCpu, EbpfExit, EbpfMemory};

    /// Runs a CPU with native code from its first instruction on.
    pub struct NativeEngine(EbpfJit);

    impl NativeEngine {
        pub fn new() -> Option<Self> {
            Some(Self(EbpfJit::new(EbpfJitOptions {
                enabled: true,
                verify: false,
                warm_up: 0,
            })))
        }

        /// Run until an exit, as [`EbpfCpu::run`] does.
        pub fn run(&mut self, cpu: &mut EbpfCpu, memory: &mut dyn EbpfMemory) -> EbpfExit {
            self.0.run(cpu, memory)
        }

        /// Instructions that the interpreter executed for this engine.
        pub fn interpreted(&self) -> u64 {
            self.0.stats().interpreted_instructions
        }
    }
}

#[cfg(not(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
mod plane {
    use rax::isa::ebpf::{EbpfCpu, EbpfExit, EbpfMemory};

    /// A plane that this build does not have; no value exists.
    pub enum NativeEngine {}

    impl NativeEngine {
        pub fn new() -> Option<Self> {
            None
        }

        pub fn run(&mut self, _cpu: &mut EbpfCpu, _memory: &mut dyn EbpfMemory) -> EbpfExit {
            match *self {}
        }

        pub fn interpreted(&self) -> u64 {
            match *self {}
        }
    }
}
