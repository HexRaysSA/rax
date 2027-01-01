//! When the interpreter between two regions reads the clock of the host.
//!
//! A system counter that follows the time of the host costs a clock read and two
//! divisions of 128-bit numbers, which is as much as a simple instruction.
//! Instructions that the interpreter executes one after another therefore share
//! a sample. The guest can only tell by a timer interrupt that is recognized a
//! few instructions later, which the architecture permits:
//!
//! - Every instruction that reads or programs a counter or a timer, waits or
//!   raises an exception has a sample of its own.
//! - So has every entry of native code, whose length depends on the next timer. The
//!   end of native code needs none, because the instruction behind it has one.
//! - A counter that follows the retired instructions is never stale.

use super::*;
use crate::aarch64::system::SystemPreparation;

/// Consecutive instructions that share a sample, at most.
const LONGEST_SHARE: u8 = 16;

impl AArch64Cpu {
    /// Whether the system counter follows the time of the host.
    fn has_host_clock(&self) -> bool {
        self.system_counter_state()
            .is_some_and(|counter| !counter.mode.uses_retirement())
    }

    /// Whether the next instruction may start with the last sample of the clock.
    fn jit_shares_clock_sample(&self) -> bool {
        self.jit.clock_age + 1 < LONGEST_SHARE
            && !(self.wfi || self.wfe || self.halted)
            && self.aarch32.is_none()
            && self.has_host_clock()
    }

    /// Advance the timers at the end of native code by the `attempts` that they are
    /// behind.
    pub(super) fn jit_tick_behind(&mut self, attempts: u64) -> Result<(), ArmError> {
        if self.has_host_clock() {
            // The next instruction samples the clock.
            self.jit.clock_age = LONGEST_SHARE;
            return Ok(());
        }
        if attempts == 0 {
            return Ok(());
        }
        self.tick_system(attempts * Self::TIMER_TICKS_PER_INSN)
    }

    /// As [`Self::prepare_system_instruction`] for an instruction that is
    /// interpreted in any case.
    pub(super) fn jit_prepare_interpreted(&mut self) -> Result<SystemPreparation, ArmError> {
        if !self.jit_shares_clock_sample() {
            self.jit.clock_age = 0;
            return self.prepare_system_instruction();
        }
        self.jit.clock_age += 1;
        self.jit_drain_smc();
        self.poll_system_events()
    }

    /// Sample the clock for the instruction `word` if it may depend on the time
    /// and the last sample is that of an earlier instruction.
    #[inline]
    pub(in crate::aarch64) fn jit_refresh_clock(&mut self, word: u32) -> Result<(), ArmError> {
        /// `word[31:25]` of system instructions and exception-generating ones.
        const SYSTEM_CLASS: u32 = 0b110_1010;

        if self.jit.clock_age != 0 && word >> 25 == SYSTEM_CLASS {
            self.jit.clock_age = 0;
            self.tick_system(0)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aarch64::cpu::AArch64Config;
    use crate::aarch64::jit::entry::NextEntry;
    use rax_core::timing::{ClockMode, TimingContext};
    use rax_model_arm::common::cpu::ArmCpu;
    use rax_model_arm::common::memory::{ArmMemory, FlatMemory};
    use std::sync::Arc;
    use std::time::Duration;

    const NOP: u32 = 0xd503_201f;
    const ADD_X0_1: u32 = 0x9100_0400;
    const MRS_X9_CNTPCT: u32 = 0xd53b_e029;
    const MSR_CNTP_CVAL_X1: u32 = 0xd51b_e241;
    const MSR_CNTP_CTL_X2: u32 = 0xd51b_e222;
    const MRS_X9_CNTP_CTL: u32 = 0xd53b_e229;

    /// A CPU at the start of `program`, with a system counter of 1 GHz that
    /// follows `clock`.
    fn cpu(program: &[u32], clock: &Arc<TimingContext>) -> AArch64Cpu {
        let mut memory = FlatMemory::new(0, 0x10000);
        for (index, word) in program.iter().enumerate() {
            memory.write_u32(4 * index as u64, *word).unwrap();
        }
        let mut cpu = AArch64Cpu::new(AArch64Config::default(), Box::new(memory));
        cpu.sysregs.cntfrq_el0 = 1_000_000_000;
        cpu.bind_system_counter(Arc::clone(clock));
        cpu.set_pc(0);
        cpu
    }

    /// Interprets one instruction between two regions, at least a microsecond
    /// after the last one.
    fn step(cpu: &mut AArch64Cpu) {
        std::thread::sleep(Duration::from_micros(1));
        cpu.jit.next_entry = NextEntry::None;
        cpu.step_system_accelerated(1).0.unwrap();
    }

    #[test]
    fn consecutive_instructions_share_a_sample_of_the_host_clock() {
        for (mode, longest) in [
            (ClockMode::Wall, usize::from(LONGEST_SHARE)),
            (ClockMode::Retired, 1),
        ] {
            let clock = Arc::new(TimingContext::with_mode(mode));
            let mut cpu = cpu(&[ADD_X0_1; 64], &clock);
            // The state of a new CPU does not count as a sample.
            cpu.jit.clock_age = LONGEST_SHARE;
            step(&mut cpu);
            let mut ages = Vec::new();
            for _ in 0..63 {
                step(&mut cpu);
                ages.push(usize::from(cpu.jit.clock_age));
            }
            let expected: Vec<usize> = (1..64).map(|index| index % longest).collect();
            assert_eq!(ages, expected, "{mode:?}");
        }
    }

    #[test]
    fn the_instruction_behind_native_code_has_a_sample_of_its_own() {
        for (mode, is_late) in [(ClockMode::Wall, true), (ClockMode::Retired, false)] {
            let clock = Arc::new(TimingContext::with_mode(mode));
            let mut cpu = cpu(&[ADD_X0_1; 4], &clock);
            step(&mut cpu);
            let sample = cpu.sysregs.cntpct_el0;
            clock.set_resume_base(1_000_000_000);
            cpu.jit_tick_behind(5).unwrap();
            assert_eq!(cpu.sysregs.cntpct_el0 == sample, is_late, "{mode:?}");
            step(&mut cpu);
            assert!(cpu.sysregs.cntpct_el0 >= 1_000_000_000, "{mode:?}");
        }

        // Without a clock, the timers count the attempts.
        let clock = Arc::new(TimingContext::new());
        let mut cpu = cpu(&[ADD_X0_1; 4], &clock);
        cpu.system_counter = None;
        let count = cpu.sysregs.cntpct_el0;
        cpu.jit_tick_behind(5).unwrap();
        let ticks = 5 * AArch64Cpu::TIMER_TICKS_PER_INSN;
        assert_eq!(cpu.sysregs.cntpct_el0, count + ticks);
    }

    #[test]
    fn a_counter_read_has_a_sample_of_its_own() {
        let clock = Arc::new(TimingContext::new());
        let mut cpu = cpu(&[NOP, ADD_X0_1, ADD_X0_1, MRS_X9_CNTPCT], &clock);
        cpu.jit.clock_age = 1;
        step(&mut cpu);
        let sample = cpu.sysregs.cntpct_el0;
        step(&mut cpu);
        step(&mut cpu);
        assert_eq!(cpu.sysregs.cntpct_el0, sample, "shared");
        step(&mut cpu);
        assert!(cpu.get_x(9) >= sample + 3_000, "one microsecond per step");
    }

    #[test]
    fn a_timer_fires_within_the_longest_share() {
        const HOUR: u64 = 3_600_000_000_000; // ticks
        let mut program = vec![MSR_CNTP_CVAL_X1, MSR_CNTP_CTL_X2];
        program.extend([ADD_X0_1; 64]);
        program.push(MRS_X9_CNTP_CTL);
        let clock = Arc::new(TimingContext::new());
        let mut cpu = cpu(&program, &clock);
        cpu.set_x(1, HOUR);
        cpu.set_x(2, 1); // enabled
        step(&mut cpu);
        step(&mut cpu);
        assert!(!cpu.timer_levels.1, "armed");
        clock.set_resume_base(HOUR);
        for _ in 0..LONGEST_SHARE {
            step(&mut cpu);
        }
        assert!(cpu.timer_levels.1, "output of the timer");
        for _ in LONGEST_SHARE..65 {
            step(&mut cpu);
        }
        assert_eq!(cpu.get_x(9), 0b101, "ISTATUS and ENABLE");
    }
}
