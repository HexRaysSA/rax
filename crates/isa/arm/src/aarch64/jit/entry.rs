//! Where native code starts, and the system-mode step that starts it.
//!
//! A region can only be entered at its first instruction, so the CPU looks for
//! one at a few addresses only: the target of a jump, the place where native
//! code stopped, and the instruction after one that native code cannot run.
//! Every other instruction is interpreted without a lookup.
//!
//! An address becomes a region once it was reached often enough. An address
//! whose first instruction has no native form is remembered, so that it costs
//! one lookup instead of a failed compilation.

use std::sync::{Arc, OnceLock};

use super::callout::BurstClock;
use super::compile::{LARGEST_REGION, MultiBlockRegion};
use super::exceptions::Refusal;
use super::interpreted::InterpretCause;
use super::levels::is_breakpoint;
use super::run::a64_jit_globally_enabled;
use super::stats::JitActivity;
use super::*;
use crate::aarch64::system::SystemPreparation;

/// Arrivals at an address before it is compiled. The compiler takes about as
/// long for one instruction as the interpreter for this many.
pub(super) const HOT_ARRIVALS: u32 = 64;
/// Number of arrival counters, a power of two.
const ARRIVAL_COUNTERS: usize = 1 << 14;
/// Compiled regions per CPU. Reaching the limit discards them all.
const REGION_LIMIT: usize = 1 << 14;
/// Remembered addresses without a region. Reaching the limit forgets them all.
const INELIGIBLE_LIMIT: usize = 1 << 14;

/// What an arrival at an address without a region means.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arrival {
    /// Counting has just begun.
    First,
    Cold,
    /// The code there is worth compiling.
    Hot,
}

/// Counts arrivals at possible region entries. Two addresses may share a
/// counter, which only makes both compile sooner.
pub(crate) struct ArrivalCounters(Box<[u32; ARRIVAL_COUNTERS]>);

impl Default for ArrivalCounters {
    fn default() -> Self {
        Self(Box::new([0; ARRIVAL_COUNTERS]))
    }
}

impl ArrivalCounters {
    fn slot(&mut self, pc: u64) -> &mut u32 {
        let hash = (pc >> 2).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        &mut self.0[(hash >> (64 - ARRIVAL_COUNTERS.trailing_zeros())) as usize]
    }

    /// Count one arrival at `pc`. Starts over after the `threshold`th.
    fn arrive(&mut self, pc: u64, threshold: u32) -> Arrival {
        let count = self.slot(pc);
        *count += 1;
        if *count >= threshold {
            *count = 0;
            Arrival::Hot
        } else if *count == 1 {
            Arrival::First
        } else {
            Arrival::Cold
        }
    }

    /// Let the next arrival at `pc` be the last one before its compilation.
    pub(super) fn expect(&mut self, pc: u64) {
        *self.slot(pc) = hot_arrivals() - 1;
    }

    pub(crate) fn clear(&mut self) {
        self.0.fill(0);
    }
}

/// An address that has no region because its first instruction needs the
/// interpreter.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IneligibleHead {
    word: u32,
    /// `Aarch64JitState::mapping_generation` when `word` was last read.
    validated_generation: u64,
}

/// Where the next system step looks for native code.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum NextEntry {
    /// Nowhere: execution is inside code that has not become hot.
    #[default]
    None,
    /// At this address.
    At(u64),
    /// After the instruction at this address, which native code gave up on.
    After(u64),
}

/// What native code can do at the current PC.
enum Entry {
    Region(Arc<MultiBlockRegion>),
    /// The interpreter has to run one instruction before native code can.
    Interpret,
    /// The address is not hot yet.
    Cold,
}

fn hot_arrivals() -> u32 {
    static THRESHOLD: OnceLock<u32> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        std::env::var("RAX_A64_JIT_HOT_THRESHOLD")
            .or_else(|_| std::env::var("RAX_A64_JIT_SLICE_HOT_THRESHOLD"))
            .ok()
            .and_then(|value| value.parse().ok())
            .filter(|&value| value != 0)
            .unwrap_or(HOT_ARRIVALS)
    })
}

impl AArch64Cpu {
    /// Read the instruction word at `pc` without fetch side effects.
    pub(super) fn jit_peek_word(&self, pc: u64) -> Option<u32> {
        if let Some(word) = self.tlb_fetch(pc) {
            return Some(word);
        }
        let pa = self.translate_address(pc, false, true).ok()?;
        let mut word = [0; 4];
        self.memory
            .jit_ram_snapshot(pa, &mut word)
            .then(|| u32::from_le_bytes(word))
    }

    /// Whether this CPU never runs native code in its present configuration.
    #[inline]
    pub(super) fn native_code_is_off(&self) -> bool {
        self.execution.disabled
    }

    /// Whether state other than the code itself permits native code to run.
    pub(super) fn jit_state_allows_entry(&self) -> bool {
        !self.native_code_is_off()
            && self.breakpoints.is_empty()
            && self.aarch32.is_none()
            && !self.il
            && !self.fp_traps_enabled()
            && !self.instruction_debug_armed()
            && self.jit_branch_may_land(self.pc)
    }

    /// Whether PSTATE.BTYPE permits native code to start at `pc`, which clears it.
    /// If not, the interpreter takes the Branch Target Exception or executes an
    /// instruction that needs the type.
    #[inline]
    pub(super) fn jit_branch_may_land(&self, pc: u64) -> bool {
        self.btype == 0
            || !self.config.features.contains(ArmFeatures::BTI)
            || self.jit_branch_lands(pc)
    }

    fn jit_branch_lands(&self, pc: u64) -> bool {
        let word = self.jit_peek_word(pc);
        if word.is_some_and(is_breakpoint) {
            return false;
        }
        // Most targets have a landing pad for the branch, which makes the
        // attributes of the page irrelevant.
        let landing_pad = word.is_some_and(|word| {
            self.pauth_environment()
                .check_entry(word, self.pstate_bits(), Some(true))
                .is_ok()
        });
        landing_pad
            || self
                .jit_code_page(pc & !0xfff)
                .is_some_and(|(_, guarded)| !guarded)
    }

    /// Whether `head` is remembered as having no region. Code that changed
    /// since then is noticed after the next translation change, or when any
    /// compiled code is discarded. Until then it only runs slower.
    fn jit_head_is_ineligible(&mut self, head: u64, mode: JitModeTag) -> bool {
        let generation = self.jit.mapping_generation(head);
        let Some(&memo) = self.jit.ineligible.get(&(head, mode)) else {
            return false;
        };
        if memo.validated_generation == generation {
            return true;
        }
        if self.jit_peek_word(head) != Some(memo.word) {
            self.jit.ineligible.remove(&(head, mode));
            return false;
        }
        self.jit.note_code_page(head);
        if let Some(memo) = self.jit.ineligible.get_mut(&(head, mode)) {
            memo.validated_generation = generation;
        }
        true
    }

    /// Compile the region at the PC and keep it, or remember that there is none.
    pub(super) fn jit_promote_head(&mut self, mode: JitModeTag) -> Option<Arc<MultiBlockRegion>> {
        let head = self.pc;
        let started = self.jit_timer();
        let compiled = self.jit_compile_multi_block();
        self.jit_charge(JitActivity::Compile, started);
        if let Some(region) = compiled {
            if self.jit.multi_cache.len() >= REGION_LIMIT {
                self.jit.multi_cache.clear();
            }
            self.jit
                .multi_cache
                .insert((head, mode), Arc::clone(&region));
            self.jit.ineligible.remove(&(head, mode));
            return Some(region);
        }
        if self.jit.ineligible.len() >= INELIGIBLE_LIMIT {
            self.jit.ineligible.clear();
        }
        if let Some(word) = self.jit_peek_word(head) {
            let memo = IneligibleHead {
                word,
                validated_generation: self.jit.mapping_generation(head),
            };
            self.jit.note_code_page(head);
            self.jit.ineligible.insert((head, mode), memo);
        }
        self.jit_count(|stats| stats.rejected_regions += 1);
        None
    }

    /// Count an arrival at `head`. Returns whether it shall have a region now,
    /// which is at once if another CPU or address space has compiled the code.
    fn jit_head_is_hot(&mut self, head: u64, mode: JitModeTag) -> bool {
        match self.jit.arrivals.arrive(head, hot_arrivals()) {
            Arrival::First => self.jit_find_translation(head, mode).is_some(),
            Arrival::Cold => false,
            Arrival::Hot => true,
        }
    }

    /// Count an arrival at the PC and compile the region there once it is hot.
    /// `pc_before` is the address that execution came from; the instruction
    /// after it is not an entry.
    pub fn jit_sample_multi_target(&mut self, pc_before: u64) {
        self.jit.executed.insert(pc_before);
        if !a64_jit_globally_enabled()
            || !self.jit_state_allows_entry()
            || self.pc == pc_before.wrapping_add(4)
        {
            return;
        }
        let head = self.pc;
        let mode = self.jit_mode_tag();
        if !self.jit.multi_cache.contains_key(&(head, mode))
            && !self.jit_head_is_ineligible(head, mode)
            && self.jit_head_is_hot(head, mode)
        {
            self.jit_promote_head(mode);
        }
    }

    /// Find or compile the region at the PC.
    fn jit_find_entry(&mut self, mode: JitModeTag) -> Entry {
        let pc = self.pc;
        if let Some(region) = self.jit_lookup_multi(pc, mode, false) {
            return Entry::Region(region);
        }
        // A region that is still there was refused for the current state.
        if self.jit.multi_cache.contains_key(&(pc, mode)) || self.jit_head_is_ineligible(pc, mode) {
            return Entry::Interpret;
        }
        if !self.jit_head_is_hot(pc, mode) {
            return Entry::Cold;
        }
        match self.jit_promote_head(mode) {
            Some(region) if self.jit_stack_allows(&region, self.current_sp()) => {
                Entry::Region(region)
            }
            _ => Entry::Interpret,
        }
    }

    /// Whether the PC has a region whose longest pass exceeds `budget` instructions.
    ///
    /// With such a budget the interpreter executes the last instructions of a turn, and
    /// after the turn the rest of the pass. A caller whose turns may end early gains from
    /// a new turn instead. The answer is only a hint: nothing compares the region with
    /// the memory.
    pub fn jit_region_exceeds(&self, budget: u64) -> bool {
        budget < LARGEST_REGION as u64
            && self.jit_state_allows_entry()
            && self
                .jit
                .multi_cache
                .get(&(self.pc, self.jit_mode_tag()))
                .is_some_and(|region| {
                    let in_bounds = self
                        .pc_bounds
                        .is_none_or(|(low, high)| region.source.is_within(low, high));
                    region.max_slice_insns > budget && in_bounds
                })
    }

    /// As [`Self::jit_region_exceeds`], where the next
    /// [`Self::step_system_accelerated`] with this `budget` would look for native code.
    pub fn jit_turn_is_short(&self, budget: u64) -> bool {
        if self.jit.next_entry != NextEntry::At(self.pc) {
            false
        } else if self.aarch32.is_some() {
            self.compat_needs_more_than(budget)
        } else {
            self.jit_region_exceeds(budget)
        }
    }

    /// Execute at least one and at most `budget` instructions with full system
    /// semantics, in native code where possible. Returns the outcome and the
    /// number of attempts. An attempt that took an exception did not retire an
    /// instruction.
    ///
    /// Interrupts are taken between calls. Timers advance by the attempts.
    pub fn step_system_accelerated(&mut self, budget: u64) -> (Result<CpuExit, ArmError>, u64) {
        self.step_accelerated(budget, false)
    }

    /// As [`Self::step_system_accelerated`]. With `fault_exit`, an instruction
    /// that fails stays at the PC, and its error is the outcome.
    pub(super) fn step_accelerated(
        &mut self,
        budget: u64,
        fault_exit: bool,
    ) -> (Result<CpuExit, ArmError>, u64) {
        // A fault that native code left behind is delivered first.
        if self.execution.native_fault.is_some() || !a64_jit_globally_enabled() {
            self.jit.exit_pc = self.pc;
            return (self.step_system_interpreted(fault_exit), 1);
        }
        let caches = self.jit_open_caches();
        // Verification runs a region twice, and leaves these to the interpreter.
        self.jit.takes_exceptions = !self.jit_verifies_run();
        self.jit.interpreter_uses_tlb = true;
        let outcome = self.jit_step_system(budget, fault_exit);
        self.jit.interpreter_uses_tlb = false;
        drop(caches);
        outcome
    }

    /// The step of [`Self::step_accelerated`] when native code may run.
    fn jit_step_system(
        &mut self,
        budget: u64,
        fault_exit: bool,
    ) -> (Result<CpuExit, ArmError>, u64) {
        let pc = self.pc;
        let preparation = if self.jit.next_entry == NextEntry::At(pc) {
            self.jit.clock_age = 0;
            self.prepare_system_instruction()
        } else {
            self.jit_prepare_interpreted()
        };
        let preparation = match preparation {
            Ok(preparation) => preparation,
            Err(error) => return (Err(error), 1),
        };
        let ready = matches!(preparation, SystemPreparation::Ready);
        if ready
            && self.aarch32.is_some()
            && let Some(outcome) = self.jit_step_compat(budget, fault_exit)
        {
            return outcome;
        }
        let mut resume = false;
        if ready && budget > 1 && self.jit_state_allows_entry() {
            match self.jit.next_entry {
                NextEntry::At(entry) if entry == pc => {
                    let mode = self.jit_mode_tag();
                    let budget = budget.min(self.next_timer_budget_insns());
                    match self.jit_find_entry(mode) {
                        Entry::Region(region) => {
                            let outcome = self.jit_step_region(region, mode, budget, fault_exit);
                            if let Some(outcome) = outcome {
                                return outcome;
                            }
                            resume = true;
                        }
                        Entry::Interpret => resume = true,
                        Entry::Cold => {}
                    }
                    self.jit_count_refusal(mode, budget);
                }
                NextEntry::After(entry) => {
                    resume = entry == pc;
                    if resume {
                        self.jit_count_cause(InterpretCause::GivenUp);
                    }
                }
                NextEntry::At(_) | NextEntry::None => {}
            }
        } else if ready && self.jit.next_entry == NextEntry::At(pc) {
            self.jit_count_cause(if budget <= 1 {
                InterpretCause::Budget
            } else {
                InterpretCause::State
            });
        }
        self.jit.executed.insert(pc);
        self.jit.exit_pc = pc;
        let step = self.finish_system_preparation(preparation, fault_exit, false);
        self.tlb_insert_missed_pages();
        self.jit.next_entry = if resume || self.pc != pc.wrapping_add(4) {
            NextEntry::At(self.pc)
        } else {
            NextEntry::None
        };
        (step, 1)
    }

    /// Run native code from `region`, which is the one for the PC and `mode`. Returns
    /// `None` if it made no progress.
    fn jit_step_region(
        &mut self,
        region: Arc<MultiBlockRegion>,
        mode: JitModeTag,
        budget: u64,
        fault_exit: bool,
    ) -> Option<(Result<CpuExit, ArmError>, u64)> {
        if budget < region.max_slice_insns {
            return None;
        }
        self.jit.burst_clock = Some(BurstClock::start());
        let refusal = if fault_exit {
            Refusal::IsExecutedExceptFaults
        } else {
            Refusal::IsExecuted
        };
        let burst = self.jit_run_burst(region, mode, budget, false, refusal);
        let ticked = self.jit.burst_clock.take().map_or(1, |clock| clock.ticked);
        if burst.attempts == 0 && burst.fallback_exit.is_none() {
            return None;
        }
        self.jit.next_entry = if burst.gave_up {
            NextEntry::After(self.pc)
        } else {
            NextEntry::At(self.pc)
        };
        let faulted = matches!(
            burst.fallback_exit,
            Some(Err(_) | Ok(CpuExit::Undefined(_)))
        );
        let attempts = burst.attempts + u64::from(faulted);
        // The preparation advanced the timers for the first attempt, and a
        // callout for all up to its own.
        if let Err(error) = self.jit_tick_behind(attempts.saturating_sub(ticked)) {
            return Some((Err(error), attempts));
        }
        let fault = match burst.fallback_exit {
            None => return Some((Ok(CpuExit::Continue), attempts)),
            Some(Ok(CpuExit::Undefined(word))) => ArmError::UndefinedInstruction(word),
            Some(Ok(exit)) => return Some((Ok(exit), attempts)),
            Some(Err(error)) => error,
        };
        let outcome = if fault_exit {
            Err(fault)
        } else {
            self.deliver_fault(fault)
        };
        self.jit.next_entry = NextEntry::At(self.pc);
        Some((outcome, attempts))
    }

    /// Instructions until the next deadline of an enabled timer, so that a
    /// timer that counts instructions fires at the exact one.
    pub(super) fn next_timer_budget_insns(&self) -> u64 {
        if self.system_counter.is_some() {
            return 4096;
        }
        let cntpct = self.sysregs.cntpct_el0;
        let mut min_ticks = u64::MAX;
        if self.sysregs.cntp_ctl_el0 & 0x3 == 0x1 {
            min_ticks = self.sysregs.cntp_cval_el0.saturating_sub(cntpct);
        }
        if self.sysregs.cntv_ctl_el0 & 0x3 == 0x1 {
            let deadline = self
                .sysregs
                .cntv_cval_el0
                .wrapping_add(self.sysregs.cntvoff_el2);
            min_ticks = min_ticks.min(deadline.saturating_sub(cntpct));
        }
        if min_ticks == u64::MAX {
            return 4096;
        }
        min_ticks.div_ceil(Self::TIMER_TICKS_PER_INSN).max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_is_hot_at_every_threshold_arrival() {
        let mut arrivals = ArrivalCounters::default();
        for round in 0..3 {
            for arrival in 1..=16 {
                let expected = match arrival {
                    1 => Arrival::First,
                    16 => Arrival::Hot,
                    _ => Arrival::Cold,
                };
                let result = arrivals.arrive(0xffff_8000_8001_0000, 16);
                assert_eq!(result, expected, "round {round}, arrival {arrival}");
            }
        }
    }

    #[test]
    fn neighbouring_instructions_have_separate_counters() {
        let mut arrivals = ArrivalCounters::default();
        let base = 0xffff_8000_8001_0000_u64;
        let mut slots = std::collections::HashSet::new();
        for index in 0..1024 {
            slots.insert(std::ptr::from_mut(arrivals.slot(base + 4 * index)));
        }
        assert_eq!(slots.len(), 1024);
    }
}
