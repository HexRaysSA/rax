//! State setup and cache lifetime observations for adapter tests.

use super::AArch64Cpu;

impl AArch64Cpu {
    pub fn set_test_instruction_count(&mut self, count: u64) {
        self.insn_count = count;
    }

    pub fn set_test_identity(&mut self, mpidr: u64, revidr: u64) {
        self.sysregs.mpidr_el1 = mpidr;
        self.sysregs.revidr_el1 = revidr;
    }

    pub fn test_identity(&self) -> (u64, u64) {
        (self.sysregs.mpidr_el1, self.sysregs.revidr_el1)
    }

    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub fn observe_test_region(&mut self) -> Option<impl Fn() -> bool + use<>> {
        let region = self.jit_compile_multi_block()?;
        let observed = std::sync::Arc::downgrade(&region.code);

        Some(move || observed.upgrade().is_some())
    }
}
