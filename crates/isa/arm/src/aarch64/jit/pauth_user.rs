//! Exact one-instruction PAuth admission for the EL0 embedder adapter.

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
use super::A64_JIT_HOT_THRESHOLD;
use crate::aarch64::cpu::AArch64Cpu;
use rax_model_arm::common::cpu::{ArmError, CpuExit};

impl AArch64Cpu {
    /// Preserve the direct EL0 stepping contract, admitting only framed,
    /// single-instruction PAuth regions. The adapter disables this path while
    /// recording memory accesses, including compilation and validation fetches.
    pub fn step_user_pauth(&mut self, allow_native: bool) -> Result<CpuExit, ArmError> {
        if let Some(error) = self.execution.native_fault.take() {
            return Err(error);
        }
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        {
            let eligible = allow_native
                && !self.fp_traps_enabled()
                && self.current_el == 0
                && self.aarch32.is_none()
                && !self.halted
                && !self.wfi
                && !self.wfe
                && self.pending_exceptions.is_empty();
            if eligible {
                if let Some(region) = self.jit_lookup(self.pc)
                    && let Some(raw) = region.pauth_instruction
                {
                    let ran = self.jit_run_pauth_instruction(&region, raw);
                    if let Some(error) = self.execution.native_fault.take() {
                        return Err(error);
                    }
                    if ran {
                        return Ok(CpuExit::Continue);
                    }
                }
                let pc_before = self.pc;
                self.jit_count_interpreted();
                let result = self.step_direct(false);
                if matches!(result, Ok(CpuExit::Continue)) {
                    self.sample_user_pauth_backedge(pc_before);
                }
                return result;
            }
            self.jit_count_interpreted();
        }
        self.step_direct(false)
    }

    /// As [`Self::step_user_pauth`] without native code, for an instruction that native
    /// code or the verifier leaves to the interpreter.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub(super) fn step_user_interpreted(&mut self) -> Result<CpuExit, ArmError> {
        if let Some(error) = self.execution.native_fault.take() {
            return Err(error);
        }
        self.step_direct(false)
    }

    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    fn sample_user_pauth_backedge(&mut self, pc_before: u64) {
        if self.native_code_is_off()
            || self.pc >= pc_before
            || std::env::var_os("RAX_NO_JIT").is_some()
        {
            return;
        }
        let key = (self.pc, self.jit_mode_tag());
        if self.jit.cache.contains_key(&key) {
            return;
        }
        let hot = self.jit.hot.entry(self.pc).or_insert(0);
        *hot = hot.saturating_add(1);
        if *hot < A64_JIT_HOT_THRESHOLD {
            return;
        }
        self.jit.hot.remove(&self.pc);
        // User memory is side-effect-free supplied RAM with checked flat
        // translation. A failed speculative compilation fetch does not deliver
        // a fault before the next instruction's actual execution boundary.
        let region = self
            .fetch_instruction()
            .ok()
            .and_then(|raw| self.jit_compile_pauth_instruction(raw))
            .map(std::sync::Arc::new);
        self.jit.cache.insert(key, region);
    }

    pub fn native_pauth_entry_count(&self) -> u64 {
        self.execution.pauth_native_runs
    }
}
