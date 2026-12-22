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

use super::compile::MultiBlockRegion;
use super::run::a64_jit_globally_enabled;
use super::stats::JitActivity;
use super::*;
use crate::aarch64::system::SystemPreparation;

/// Arrivals at an address before it is compiled.
const HOT_ARRIVALS: u32 = 16;
/// Number of arrival counters, a power of two.
const ARRIVAL_COUNTERS: usize = 1 << 14;
/// Compiled regions per CPU. Reaching the limit discards them all.
const REGION_LIMIT: usize = 1 << 14;
/// Remembered addresses without a region. Reaching the limit forgets them all.
const INELIGIBLE_LIMIT: usize = 1 << 14;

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

    /// Count one arrival at `pc`. Returns whether it is the `threshold`th, and
    /// starts over if so.
    fn arrive(&mut self, pc: u64, threshold: u32) -> bool {
        let count = self.slot(pc);
        *count += 1;
        let hot = *count >= threshold;
        if hot {
            *count = 0;
        }
        hot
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

    /// Whether state other than the code itself keeps native code from running.
    pub(super) fn jit_state_allows_entry(&self) -> bool {
        !self.execution.disabled
            && self.breakpoints.is_empty()
            && self.aarch32.is_none()
            && !self.il
            && !(self.btype != 0 && self.config.features.contains(ArmFeatures::BTI))
            && !self.fp_traps_enabled()
            && !self.instruction_debug_armed()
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
            self.jit.ineligible.insert((head, mode), memo);
        }
        self.jit_count(|stats| stats.rejected_regions += 1);
        None
    }

    /// Count an arrival at the PC and compile the region there once it is hot.
    /// `pc_before` is the address that execution came from; the instruction
    /// after it is not an entry.
    pub fn jit_sample_multi_target(&mut self, pc_before: u64) {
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
            && self.jit.arrivals.arrive(head, hot_arrivals())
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
        if !self.jit.arrivals.arrive(pc, hot_arrivals()) {
            return Entry::Cold;
        }
        match self.jit_promote_head(mode) {
            Some(region) if self.jit_stack_allows(&region, self.current_sp()) => {
                Entry::Region(region)
            }
            _ => Entry::Interpret,
        }
    }

    /// Execute at least one and at most `budget` instructions with full system
    /// semantics, in native code where possible. Returns the outcome and the
    /// number of attempts. An attempt that took an exception did not retire an
    /// instruction.
    ///
    /// Interrupts are taken between calls. Timers advance by the attempts.
    pub fn step_system_accelerated(&mut self, budget: u64) -> (Result<CpuExit, ArmError>, u64) {
        // A fault that native code left behind is delivered first.
        if self.execution.native_fault.is_some() || !a64_jit_globally_enabled() {
            return (self.step_system_interpreted(false), 1);
        }
        self.jit.interpreter_uses_tlb = true;
        let outcome = self.jit_step_system(budget);
        self.jit.interpreter_uses_tlb = false;
        outcome
    }

    /// The step of [`Self::step_system_accelerated`] when native code may run.
    fn jit_step_system(&mut self, budget: u64) -> (Result<CpuExit, ArmError>, u64) {
        self.sync_cluster_coherency();
        let pc = self.pc;
        let preparation = match self.prepare_system_instruction() {
            Ok(preparation) => preparation,
            Err(error) => return (Err(error), 1),
        };
        let ready = matches!(preparation, SystemPreparation::Ready);
        let mut resume = false;
        if ready && budget > 1 && self.jit_state_allows_entry() {
            match self.jit.next_entry {
                NextEntry::At(entry) if entry == pc => {
                    let mode = self.jit_mode_tag();
                    let budget = budget.min(self.next_timer_budget_insns());
                    match self.jit_find_entry(mode) {
                        Entry::Region(region) => {
                            if let Some(outcome) = self.jit_step_region(region, budget) {
                                return outcome;
                            }
                            resume = true;
                        }
                        Entry::Interpret => resume = true,
                        Entry::Cold => {}
                    }
                    self.jit_count_refusal(mode, budget);
                }
                NextEntry::After(entry) => resume = entry == pc,
                NextEntry::At(_) | NextEntry::None => {}
            }
        }
        let step = self.finish_system_preparation(preparation, false, false);
        self.tlb_insert_missed_pages();
        self.jit.next_entry = if resume || self.pc != pc.wrapping_add(4) {
            NextEntry::At(self.pc)
        } else {
            NextEntry::None
        };
        (step, 1)
    }

    /// Run native code from `region`. Returns `None` if it made no progress.
    fn jit_step_region(
        &mut self,
        region: Arc<MultiBlockRegion>,
        budget: u64,
    ) -> Option<(Result<CpuExit, ArmError>, u64)> {
        if budget < region.max_slice_insns {
            return None;
        }
        let burst = self.jit_run_fast_chain(region, budget, false);
        if burst.retired == 0 && burst.fallback_exit.is_none() {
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
        let attempts = burst.retired + u64::from(faulted);
        // The preparation already advanced the timers for one attempt.
        if attempts > 1
            && let Err(error) = self.tick_system((attempts - 1) * Self::TIMER_TICKS_PER_INSN)
        {
            return Some((Err(error), attempts));
        }
        let fault = match burst.fallback_exit {
            None => return Some((Ok(CpuExit::Continue), attempts)),
            Some(Ok(CpuExit::Undefined(word))) => ArmError::UndefinedInstruction(word),
            Some(Ok(exit)) => return Some((Ok(exit), attempts)),
            Some(Err(error)) => error,
        };
        let delivered = self.deliver_fault(fault);
        self.jit.next_entry = NextEntry::At(self.pc);
        Some((delivered, attempts))
    }

    /// Instructions until the next deadline of an enabled timer, so that a
    /// timer that counts instructions fires at the exact one.
    fn next_timer_budget_insns(&self) -> u64 {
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
                let hot = arrivals.arrive(0xffff_8000_8001_0000, 16);
                assert_eq!(hot, arrival == 16, "round {round}, arrival {arrival}");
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
