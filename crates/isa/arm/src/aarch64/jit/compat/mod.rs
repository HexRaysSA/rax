//! Native execution of AArch32 state, such as a 32-bit process below a 64-bit
//! kernel.
//!
//! The regions are those of [`crate::aarch32::jit`], which processes, boards and the
//! AArch32 adapter use as well. [`CompatEnv`] connects them with this CPU. The
//! registers move to an [`Armv7Cpu`] when a stay in native code begins and back when
//! it ends: with an exception, with a timer or when the budget is spent. The
//! handler of the exception is A64 code, which has its own regions.
//!
//! Only EL0 executes natively. The levels above it could use AArch32 state without
//! address translation only, see `check_aarch32_translation_regime`.

mod env;
mod notes;

use env::CompatEnv;
pub(crate) use notes::CompatNotes;

use super::callout::BurstClock;
use super::entry::NextEntry;
use super::stats::JitActivity;
use super::*;
use crate::aarch32::cpu::Armv7Cpu;
use crate::aarch32::jit::RegionJit;
use rax_model_arm::aarch64::control::sctlr;

/// Fewer instructions are interpreted in less time than native code needs to start.
const NATIVE_MINIMUM: u64 = 2;

/// The regions of AArch32 state and the registers that they work on.
#[derive(Default)]
pub(crate) struct CompatCode {
    regions: RegionJit,
    state: Armv7Cpu,
    /// The budget of the block at the PC if the last stay ended because the block needs
    /// more instructions than were left, or zero.
    needed_budget: u32,
}

impl AArch64Cpu {
    /// Compile code of AArch32 state after `entries` arrivals, and compare it with the
    /// interpreter if `verify` is set.
    #[cfg(test)]
    pub(super) fn jit_configure_compat(&mut self, entries: u32, verify: bool) {
        let code = self.jit.compat.get_or_insert_default();
        code.regions.set_threshold(entries);
        code.regions.set_verify(verify);
    }

    /// Instructions of AArch32 state that native code has executed.
    #[cfg(any(test, feature = "test-instrumentation"))]
    pub fn native_aarch32_instructions(&self) -> u64 {
        let code = self.jit.compat.as_ref();
        code.map_or(0, |code| code.regions.stats().native_instructions)
    }

    /// Whether the current AArch32 state may execute in native code.
    fn compat_state_allows_entry(&self) -> bool {
        // The compiler does not know the IT blocks that this bit makes UNDEFINED.
        let disables_it = || {
            let controls = self.pauth_controls();
            controls.sctlr[controls.regime_el()] & sctlr::ITD != 0
        };
        self.current_el == 0
            && !self.native_code_is_off()
            && self.breakpoints.is_empty()
            && !self.il
            && !self.instruction_debug_armed()
            && !self.attempts.is_listening()
            && !self.access_log.is_on()
            && !self.memory.requires_alignment()
            && !self.memory.is_big_endian()
            && !disables_it()
            && self.check_aarch32_translation_regime().is_ok()
    }

    /// Whether native code for AArch32 state may access RAM without a call. The
    /// order of the bytes and the alignment are in the code.
    fn jit_compat_tlb_allowed(&self) -> bool {
        self.jit_regions_access_memory() && self.watchpoints.is_empty() && self.may_use_caches()
    }

    /// Whether the physical `page` has compiled code of any instruction set.
    #[inline]
    pub(super) fn jit_has_code_of(&self, page: u64) -> bool {
        self.jit.code_pages.contains(&page) || self.jit.compat_notes.watches(page)
    }

    /// Give `state` the registers of this CPU and what selects its translations.
    fn load_compat_state(&self, state: &mut Armv7Cpu) {
        self.load_aarch32_state(state);
        // The runtime uses translations again in the state that it knows them from.
        // EL0 cannot read these registers.
        let (ttbr0, asid) = self.jit.current_address_space();
        state.cp15.ttbr0 = ttbr0;
        state.cp15.ttbr1 = 0;
        state.cp15.ttbcr = 0;
        state.cp15.dacr = self.pauth_controls().regime_el() as u32;
        state.cp15.fcseidr = 0;
        state.cp15.contextidr = u32::from(asid);
    }

    /// Whether the last stay ended in front of a block that needs more than `budget`
    /// instructions.
    pub(super) fn compat_needs_more_than(&self, budget: u64) -> bool {
        let code = self.jit.compat.as_ref();
        code.is_some_and(|code| u64::from(code.needed_budget) > budget)
    }

    /// Execute at most `budget` instructions of AArch32 state in native code. The
    /// caller has prepared the first one, see
    /// [`Self::prepare_system_instruction`]. Returns the outcome and the number of
    /// attempts, or `None` if nothing was executed.
    ///
    /// The stay ends early where the next block needs more instructions than are left.
    pub(super) fn jit_step_compat(
        &mut self,
        budget: u64,
        fault_exit: bool,
    ) -> Option<(Result<CpuExit, ArmError>, u64)> {
        if budget < NATIVE_MINIMUM || !self.compat_state_allows_entry() {
            return None;
        }
        let budget = budget.min(self.next_timer_budget_insns());
        let started = self.jit_timer();
        let mut code = self.jit.compat.take().unwrap_or_default();
        let ended = self.jit.compat_notes.take_ended();
        for ended in ended {
            code.regions.end_translations(ended);
        }
        self.load_compat_state(&mut code.state);
        self.jit.burst_clock = Some(BurstClock::start());
        self.jit.compat_notes.start();

        let CompatCode { regions, state, .. } = &mut *code;
        let mut env = CompatEnv::new(self, state);
        let budget = u32::try_from(budget).unwrap_or(u32::MAX);
        let (_, needed_budget) = regions.run_until_short(&mut env, budget);
        let exit = env.take_exit();
        drop(env);
        code.needed_budget = needed_budget;

        self.jit.compat_notes.stop();
        self.commit_aarch32_user_state(&code.state);
        let stats = code.regions.stats();
        self.jit_count(|counters| counters.compat = stats);
        self.jit.compat = Some(code);
        self.jit_charge(JitActivity::Compat, started);

        let clock = self.jit.burst_clock.take();
        let clock = clock.unwrap_or_else(BurstClock::start);
        let is_fault = matches!(exit, Some(Err(_)));
        let attempts = clock.attempts + u64::from(is_fault);
        if attempts == 0 {
            return None;
        }
        // The preparation has advanced the timers for the first attempt, and an
        // interpreted instruction for all up to its own.
        if let Err(error) = self.jit_tick_behind(attempts.saturating_sub(clock.ticked)) {
            return Some((Err(error), attempts));
        }
        let outcome = match exit {
            None => Ok(CpuExit::Continue),
            Some(Ok(exit)) => self.enter_called_level(exit, self.jit.exit_pc, 0),
            Some(Err(error)) if fault_exit => Err(error),
            Some(Err(error)) => self.deliver_fault(error),
        };
        self.jit.next_entry = NextEntry::At(self.pc);
        Some((outcome, attempts))
    }
}
