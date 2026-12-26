//! Batches of instructions that end where single steps would.

use super::*;

/// A shorter batch is not worth the comparison of the compiled code with
/// memory.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
const NATIVE_MINIMUM: u64 = 64;

impl Aarch64Vcpu {
    /// Do what `budget` calls of [`VCpu::step_insn`] do, for an embedder in
    /// native code where that is possible. [`VCpu::step_insns`] describes the
    /// parameters.
    pub(in super::super) fn step_batch(
        &mut self,
        budget: u64,
        until: Option<u64>,
        attempted: &mut u64,
    ) -> Result<Option<VcpuExit>> {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        if budget >= NATIVE_MINIMUM && self.may_run_batch() {
            self.cpu.begin_embedder_batch();
            let result = self.step_batch_accelerated(budget, until, attempted);
            self.cpu.set_pc_bounds(None);
            self.cpu.end_embedder_batch();
            return result;
        }
        for _ in 0..budget {
            *attempted = self.cpu.get_pc();
            if until == Some(*attempted) {
                break;
            }
            let before = self.instruction_count();
            if let Some(exit) = self.step_instruction()? {
                return Ok(Some(exit));
            }
            self.count_entries(1, before);
        }
        Ok(None)
    }

    /// Counts those of `attempts` that did not retire. None of them has ended
    /// the run. `before` is the instruction count from before them.
    fn count_entries(&mut self, attempts: u64, before: u64) {
        let retired = self.instruction_count().wrapping_sub(before);
        self.exception_entries += attempts.saturating_sub(retired);
    }
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
impl Aarch64Vcpu {
    /// Whether the embedder observes no single instruction. A machine that
    /// delivers exceptions to its guest has its own run loop.
    fn may_run_batch(&self) -> bool {
        (self.user.is_some() || self.fault_exits)
            && AArch64Cpu::jit_burst_globally_enabled()
            && !self.recorder.enabled.load(Ordering::Relaxed)
            && self.cpu.pc_bounds().is_none()
    }

    fn step_batch_accelerated(
        &mut self,
        budget: u64,
        until: Option<u64>,
        attempted: &mut u64,
    ) -> Result<Option<VcpuExit>> {
        use rax_core::sync::kick_bits;

        let mut left = budget;
        loop {
            let pc = self.cpu.get_pc();
            *attempted = pc;
            if left == 0 || until == Some(pc) {
                return Ok(None);
            }
            // The CPU looks for changed code and translations itself. All
            // other requests end the batch.
            self.cpu.kick().take(kick_bits::RUN_NOTIFICATIONS);
            if left != budget && self.cpu.kick().is_pending() {
                return Ok(None);
            }
            if let Some(exit) = self.stopped_exit() {
                return Ok(Some(exit));
            }
            // Native code does not leave the addresses on this side of the
            // stop address.
            self.cpu.set_pc_bounds(until.map(|stop| {
                if pc < stop {
                    (0, stop)
                } else {
                    (stop + 1, u64::MAX)
                }
            }));
            let (count_before, left_before) = (self.instruction_count(), left);
            let exit = if self.user.is_some() {
                let (stepped, attempts) = self.cpu.step_user_accelerated(left);
                left -= attempts;
                *attempted = self.cpu.accelerated_exit_pc();
                self.finish_user_step(*attempted, stepped)?
            } else {
                self.sync_uart_irq();
                if !self.resume_psci_if_ready()? {
                    return Ok(Some(VcpuExit::Hlt));
                }
                let before = self.cpu.instruction_count();
                let (stepped, attempts) = self.cpu.step_system_accelerated_with_fault_exit(left);
                let retired = self.cpu.instruction_count().wrapping_sub(before);
                self.insn_count.fetch_add(retired, Ordering::Relaxed);
                left -= attempts;
                *attempted = self.cpu.accelerated_exit_pc();
                self.finish_micro_step(stepped)?
            };
            if exit.is_some() {
                return Ok(exit);
            }
            self.count_entries(left_before - left, count_before);
        }
    }
}
