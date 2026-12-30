//! Fetch, instruction-boundary state and retirement of AArch64 attempts.
use super::{AArch64Cpu, ArmError, CpuExit};
use rax_core::attempt::{Domain, Frame, Moment, PAGE_BITS, Reach, Tables};
use rax_core::registers::aarch64::V;
use rax_core::registers::copy_vectors;

/// The address in a translation table base register. Bit 0 is not part of it.
const TABLE: u64 = 0x0000_ffff_ffff_fffe;
/// The register that has the ASID, in TCR.
const A1: u64 = 1 << 22;

impl AArch64Cpu {
    /// Tell the log that the instruction at `address` is about to be fetched.
    #[inline(always)]
    pub(in crate::aarch64) fn begin_attempt(&mut self, address: u64, mode: u8) {
        if self.attempts.is_on() {
            let domain = self.domain();
            self.attempts.begin(address, mode, || domain);
            self.note_registers(Moment::Before);
            self.access_log().begin();
        }
    }

    /// The CPU takes an exception, which ends the current instruction if there
    /// is one.
    pub(in crate::aarch64) fn interrupt_attempt(&mut self) {
        if self.attempts.is_on() {
            self.note_registers(Moment::Interrupted);
            self.access_log().leave();
        }
    }

    /// Give the log the registers of this moment, if it wants them.
    #[inline(always)]
    fn note_registers(&mut self, moment: Moment) {
        if let Some(mut cells) = self.attempts.wants_registers(moment) {
            self.copy_registers(&mut cells);
            self.attempts.set_registers(moment, cells);
        }
    }

    /// Copy the registers in the order of [`rax_core::registers::aarch64`].
    pub fn copy_registers(&self, cells: &mut [u64]) {
        let general = self.x.len();
        let mut scalars = [0; V as usize];
        scalars[..general].copy_from_slice(&self.x);
        scalars[general..].copy_from_slice(&[
            self.current_sp(),
            self.pstate_bits(),
            self.sysregs.tpidr_el0,
        ]);
        let count = scalars.len().min(cells.len());
        let (cells, vectors) = cells.split_at_mut(count);
        cells.copy_from_slice(&scalars[..count]);
        if !vectors.is_empty() {
            let halves = |value: &u128| [*value as u64, (value >> 64) as u64];
            copy_vectors(vectors, self.v.iter().map(halves));
        }
    }

    /// Where the tables put the page of a data access to `address`, regardless of
    /// its rights. Returns `None` if the page is not mapped.
    pub fn find_frame(&self, address: u64) -> Option<Frame> {
        let (physical, is_upper) = self.mmu.locate(address, self.memory.as_ref())?;
        let number = physical >> PAGE_BITS;
        Some(Frame {
            number,
            reach: if is_upper { Reach::Upper } else { Reach::Root },
            is_device: self.memory.has_device_in_page(number << PAGE_BITS),
        })
    }

    /// The exception level and the tables of its translation regime.
    pub fn domain(&self) -> Domain {
        let config = self.mmu.config();
        let tables = || {
            let regime = self.pauth_controls().regime_el() as u8;
            let owner = match self.sysregs.bank(regime).tcr & A1 {
                0 => config.ttbr0,
                _ => config.ttbr1,
            };
            Tables {
                root: config.ttbr0 & TABLE,
                upper: config.ttbr1 & TABLE,
                tag: owner >> 48,
            }
        };
        Domain {
            privilege: self.current_el,
            tables: config.enabled.then(tables),
        }
    }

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
        self.begin_attempt(self.pc, 0);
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
