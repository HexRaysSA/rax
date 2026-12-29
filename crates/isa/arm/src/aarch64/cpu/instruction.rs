//! Fetch, instruction-boundary state and retirement of AArch64 attempts.
use super::{AArch64Cpu, ArmError, CpuExit};

impl AArch64Cpu {
    /// Fetch instruction at PC.
    pub(crate) fn fetch_instruction(&self) -> Result<u32, ArmError> {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        if let Some(word) = self.tlb_fetch(self.pc) {
            self.instruction_guarded
                .store(false, std::sync::atomic::Ordering::Relaxed);
            return Ok(word);
        }
        self.read_instruction_word(self.pc)
    }

    /// Execute one instruction.
    pub(in crate::aarch64) fn execute_instruction(
        &mut self,
        honor_wait_controls: bool,
    ) -> Result<CpuExit, ArmError> {
        if self.aarch32.is_some() {
            return self.execute_aarch32_instruction(honor_wait_controls);
        }
        self.last_instruction_size = 4;
        self.tbi_tag.store(0, std::sync::atomic::Ordering::Relaxed);
        self.last_fault_level
            .store(0, std::sync::atomic::Ordering::Relaxed);
        // Fetch instruction
        self.attempts.begin(self.pc, 0);
        let insn = self.fetch_instruction()?;
        self.attempts.fetched(&insn.to_le_bytes());
        // Arm AArch64_MemSingle: instruction debug follows a successful
        // memory read, before decode, entry checks or architectural effects.
        self.check_instruction_breakpoints()?;

        // Check breakpoint
        if self.breakpoints.contains(&self.pc) {
            self.attempts.take();
            return Ok(CpuExit::Breakpoint(self.pc as u32));
        }

        self.check_instruction_entry(insn)?;
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        self.jit_refresh_clock(insn)?;
        self.execute_fetched_instruction(insn, honor_wait_controls)
    }

    /// Execute `insn`, which was fetched from the PC and has passed the checks
    /// that precede its execution. If it does not complete, the PC and
    /// PSTATE.BTYPE keep their values.
    pub(in crate::aarch64) fn execute_fetched_instruction(
        &mut self,
        insn: u32,
        honor_wait_controls: bool,
    ) -> Result<CpuExit, ArmError> {
        self.complete_instruction(|cpu| {
            // Process embeddings expose these hints as yields without a guest OS.
            if !honor_wait_controls && matches!(insn, 0xd503_205f | 0xd503_207f) {
                cpu.execute_wait_hint(insn == 0xd503_205f, false)
            } else {
                cpu.decode_with_fp_traps(insn)
            }
        })
    }

    /// As [`Self::execute_fetched_instruction`] for an instruction that `execute`
    /// executes.
    #[inline]
    pub(in crate::aarch64) fn complete_instruction(
        &mut self,
        execute: impl FnOnce(&mut Self) -> Result<CpuExit, ArmError>,
    ) -> Result<CpuExit, ArmError> {
        // Save PC and advance
        let old_pc = self.pc;
        self.pc = self.pc.wrapping_add(4);

        // Clear BTYPE (set by branches)
        let old_btype = self.btype;
        self.btype = 0;

        match execute(self) {
            Ok(exit @ CpuExit::Undefined(_)) => {
                // An undefined instruction has not completed. Preserve the
                // direct-step exit shape at its original architectural frontier.
                self.pc = old_pc;
                self.btype = old_btype;
                Ok(exit)
            }
            Ok(exit) => {
                self.insn_count = self.insn_count.wrapping_add(1);
                self.cycle_count = self.cycle_count.wrapping_add(1);
                Ok(exit)
            }
            Err(mut e) => {
                // Restore PC on error
                self.pc = old_pc;
                self.btype = old_btype;
                if let ArmError::MemoryError(info) = &mut e {
                    self.retag_fault_address(info);
                }
                Err(e)
            }
        }
    }
}
