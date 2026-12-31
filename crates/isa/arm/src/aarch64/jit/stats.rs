//! Opt-in account of where a guest's instructions and host time went.
//!
//! `RAX_JIT_STATS` attaches the counters to each CPU, which reports them on
//! stderr when it is dropped. Classifying an interpreted instruction reads its
//! word again, so a run with counters is slower than one without. The counters
//! are derived diagnostics: they are neither guest state nor checkpointed.

use std::cmp::Reverse;
use std::fmt;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use super::words::{is_interpreted_word, lifted_word};
use super::*;
use rax_smir::hash::FastHashMap;

/// Number of instruction words of each kind that a report lists.
const REPORTED_WORDS: usize = 12;

/// Why the interpreter, rather than native code, executed an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InterpretCause {
    /// No region starts here and the address is not hot yet.
    Cold,
    /// A region was refused because stack-alignment checking applies.
    StackAlignment,
    /// A region was refused for another reason, such as disabled FP access, or
    /// left at its first instruction because a memory access was refused.
    Refused,
    /// The remaining budget is smaller than the region's longest pass.
    Budget,
    /// The instruction follows one that ended a region.
    AfterFrontier,
    /// `MRS`.
    SystemRead,
    /// `MSR`, including the immediate forms.
    SystemWrite,
    /// `SYS`: cache and TLB maintenance, address translation, `DC ZVA`.
    Maintenance,
    /// Hint space, which holds `BTI`, `PACIASP`, `AUTIASP`, `WFE` and `WFI`.
    Hint,
    /// `ISB` and `SB`.
    Barrier,
    /// `SVC`, `HVC`, `SMC`, `BRK`, `HLT`, `ERET` and `UDF`.
    Exception,
    /// The compiler rejected the region that starts here.
    Uncompiled,
}

impl InterpretCause {
    const NAMES: [&'static str; 12] = [
        "cold",
        "stack-alignment",
        "refused",
        "budget",
        "after-frontier",
        "system-read",
        "system-write",
        "maintenance",
        "hint",
        "barrier",
        "exception",
        "uncompiled",
    ];

    /// Class of an exception or system instruction, or `None` for others. Regions
    /// contain most system instructions, so the interpreter gets one where no
    /// region runs or where it was the first instruction of a budget.
    fn of_frontier(raw: u32) -> Option<Self> {
        if !is_interpreted_word(raw) {
            return None;
        }
        // System instruction space: L is bit 21 and op0 is bits 20:19.
        if raw & 0xffc0_0000 != 0xd500_0000 {
            return Some(Self::Exception);
        }
        let read = raw & (1 << 21) != 0;
        let op0 = (raw >> 19) & 3;
        let crn = (raw >> 12) & 0xf;
        Some(match (op0, crn) {
            (2 | 3, _) if read => Self::SystemRead,
            (2 | 3, _) => Self::SystemWrite,
            (1, _) => Self::Maintenance,
            (_, 2) => Self::Hint,
            (_, 3) => Self::Barrier,
            _ => Self::SystemWrite,
        })
    }

    /// Whether the instruction itself, and not its context, stopped native code.
    fn is_frontier(self) -> bool {
        matches!(
            self,
            Self::SystemRead
                | Self::SystemWrite
                | Self::Maintenance
                | Self::Hint
                | Self::Barrier
                | Self::Exception
                | Self::Uncompiled
        )
    }
}

/// Counters of one CPU. See the module documentation.
#[derive(Debug)]
pub struct Aarch64JitStats {
    started: Instant,
    report: bool,
    /// Instructions retired by native regions, without their fallback steps.
    pub native_instructions: u64,
    /// Instructions a region handed to the interpreter without ending.
    pub fallback_instructions: u64,
    /// The part of `native_instructions` that `rax_a64_instruction_helper`
    /// executed.
    pub helped_instructions: u64,
    /// How often the helper executed each word.
    helped_words: FastHashMap<u32, u64>,
    /// How often native code returned to the runtime at each guest PC, with the
    /// reason that it gave.
    returns: FastHashMap<(u64, u64), u64>,
    /// Changes of the page of a base register. Each report counts for the guest PC
    /// of the access that caused the last of them.
    page_changes: FastHashMap<u64, u64>,
    /// Instructions run by the one-instruction native tier.
    pub bounded_instructions: u64,
    /// Interpreted instruction attempts by [`InterpretCause`].
    interpreted: [u64; InterpretCause::NAMES.len()],
    /// Cause that applies to the next interpreted instruction.
    cause: InterpretCause,
    /// How often each word was interpreted because of `Uncompiled`.
    uncompiled_words: FastHashMap<u32, u64>,
    pub(super) bursts: u64,
    pub(super) hops: u64,
    /// Calls, breakpoints and exception returns that a burst went on after. They
    /// count as native.
    pub(super) level_changes: u64,
    pub(super) compiled_regions: u64,
    /// Instructions of the compiled regions. One that belongs to several of them
    /// counts several times.
    pub(super) compiled_instructions: u64,
    pub(super) reused_regions: u64,
    pub(super) rejected_regions: u64,
    pub(super) tlb_fills: u64,
    /// Times that all translations, those of an ASID or those of one page were
    /// dropped.
    pub(super) tlb_flushes: u64,
    pub(super) space_flushes: u64,
    pub(super) page_flushes: u64,
    /// Changes of the address space, and those back to a recent one.
    pub(super) space_switches: u64,
    pub(super) resumed_spaces: u64,
    pub(super) code_flushes: u64,
    pub(super) exclusives: u64,
    native_time: Duration,
    burst_time: Duration,
    compile_time: Duration,
    idle_time: Duration,
    idle_since: Option<Instant>,
}

impl Aarch64JitStats {
    /// Counters for a new CPU, or `None` unless `RAX_JIT_STATS` is set.
    pub(super) fn from_environment() -> Option<Box<Self>> {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        ENABLED
            .get_or_init(|| std::env::var_os("RAX_JIT_STATS").is_some())
            .then(|| Box::new(Self::new(true)))
    }

    pub(super) fn new(report: bool) -> Self {
        Self {
            started: Instant::now(),
            report,
            native_instructions: 0,
            fallback_instructions: 0,
            helped_instructions: 0,
            helped_words: FastHashMap::default(),
            returns: FastHashMap::default(),
            page_changes: FastHashMap::default(),
            bounded_instructions: 0,
            interpreted: [0; InterpretCause::NAMES.len()],
            cause: InterpretCause::Cold,
            uncompiled_words: FastHashMap::default(),
            bursts: 0,
            hops: 0,
            level_changes: 0,
            compiled_regions: 0,
            compiled_instructions: 0,
            reused_regions: 0,
            rejected_regions: 0,
            tlb_fills: 0,
            tlb_flushes: 0,
            space_flushes: 0,
            page_flushes: 0,
            space_switches: 0,
            resumed_spaces: 0,
            code_flushes: 0,
            exclusives: 0,
            native_time: Duration::ZERO,
            burst_time: Duration::ZERO,
            compile_time: Duration::ZERO,
            idle_time: Duration::ZERO,
            idle_since: None,
        }
    }

    /// Interpreted instruction attempts for `cause`.
    #[cfg(test)]
    pub(crate) fn interpreted(&self, cause: InterpretCause) -> u64 {
        self.interpreted[cause as usize]
    }

    /// Count an instruction that native code let the CPU execute.
    pub(super) fn count_helped(&mut self, word: u32) {
        self.helped_instructions += 1;
        *self.helped_words.entry(word).or_default() += 1;
    }

    /// Count a return of native code to the runtime.
    pub(super) fn count_return(&mut self, pc: u64, reason: u64) {
        *self.returns.entry((pc, reason)).or_default() += 1;
    }

    /// Count `changes` of a page that were reported for the access at `pc`.
    pub(super) fn count_page_changes(&mut self, pc: u64, changes: u64) {
        *self.page_changes.entry(pc).or_default() += changes;
    }

    fn count_interpreted(&mut self, raw: Option<u32>) {
        let cause = raw
            .and_then(InterpretCause::of_frontier)
            .unwrap_or(self.cause);
        self.interpreted[cause as usize] += 1;
        if let (InterpretCause::Uncompiled, Some(raw)) = (cause, raw) {
            *self.uncompiled_words.entry(raw).or_default() += 1;
        }
        if cause.is_frontier() {
            self.cause = InterpretCause::AfterFrontier;
        }
    }
}

impl fmt::Display for Aarch64JitStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let interpreted: u64 = self.interpreted.iter().sum();
        let total = self.native_instructions
            + self.fallback_instructions
            + self.bounded_instructions
            + interpreted;
        let share = |count: u64| 100.0 * count as f64 / total.max(1) as f64;
        let mut line = |name: &str, count: u64| {
            writeln!(f, "jit-stats: {name} {count} ({:.2}%)", share(count))
        };
        line("native instructions", self.native_instructions)?;
        line("native through a helper", self.helped_instructions)?;
        line("fallback instructions", self.fallback_instructions)?;
        line("bounded instructions", self.bounded_instructions)?;
        line("interpreted instructions", interpreted)?;
        for (name, &count) in InterpretCause::NAMES.iter().zip(&self.interpreted) {
            line(&format!("interpreted {name}"), count)?;
        }
        for (name, counts) in [
            ("uncompiled", &self.uncompiled_words),
            ("helped", &self.helped_words),
        ] {
            let mut words: Vec<_> = counts.iter().collect();
            words.sort_unstable_by_key(|&(&word, &count)| (Reverse(count), word));
            for (word, &count) in words.into_iter().take(REPORTED_WORDS) {
                line(&format!("{name} word {word:#010x}"), count)?;
            }
        }
        writeln!(
            f,
            "jit-stats: bursts {} hops {} level changes {} exclusives {}",
            self.bursts, self.hops, self.level_changes, self.exclusives
        )?;
        let mut returns: Vec<_> = self.returns.iter().collect();
        returns.sort_unstable_by_key(|&(&exit, &count)| (Reverse(count), exit));
        for (&(pc, reason), &count) in returns.into_iter().take(REPORTED_WORDS) {
            writeln!(
                f,
                "jit-stats: returned at {pc:#x} for reason {reason}: {count}"
            )?;
        }
        let mut changes: Vec<_> = self.page_changes.iter().collect();
        changes.sort_unstable_by_key(|&(&pc, &count)| (Reverse(count), pc));
        for (pc, count) in changes.into_iter().take(REPORTED_WORDS) {
            writeln!(f, "jit-stats: page changed at {pc:#x}: {count}")?;
        }
        writeln!(
            f,
            "jit-stats: regions compiled {} of {} instructions reused {} rejected {}",
            self.compiled_regions,
            self.compiled_instructions,
            self.reused_regions,
            self.rejected_regions
        )?;
        writeln!(
            f,
            "jit-stats: tlb fills {} flushes {} of an ASID {} of a page {} code flushes {}",
            self.tlb_fills,
            self.tlb_flushes,
            self.space_flushes,
            self.page_flushes,
            self.code_flushes
        )?;
        writeln!(
            f,
            "jit-stats: address space switches {} back to a recent one {}",
            self.space_switches, self.resumed_spaces
        )?;
        // Compilation starts inside a dispatch step, never inside a region.
        let elapsed = self.started.elapsed();
        let dispatch = self.burst_time.saturating_sub(self.native_time);
        let interpreting = elapsed
            .saturating_sub(self.idle_time)
            .saturating_sub(self.burst_time)
            .saturating_sub(self.compile_time);
        write!(
            f,
            "jit-stats: seconds total {:.3} idle {:.3} compiling {:.3} native {:.3} \
             dispatch {:.3} interpreting {:.3}",
            elapsed.as_secs_f64(),
            self.idle_time.as_secs_f64(),
            self.compile_time.as_secs_f64(),
            self.native_time.as_secs_f64(),
            dispatch.as_secs_f64(),
            interpreting.as_secs_f64()
        )
    }
}

impl Drop for Aarch64JitStats {
    fn drop(&mut self) {
        if self.report {
            eprintln!("{self}");
        }
    }
}

/// What a timed interval was spent on.
#[derive(Clone, Copy)]
pub(super) enum JitActivity {
    Native,
    Burst,
    Compile,
}

impl AArch64Cpu {
    /// Run `count` on the counters when they are attached.
    #[inline]
    pub(in crate::aarch64) fn jit_count(&mut self, count: impl FnOnce(&mut Aarch64JitStats)) {
        if let Some(stats) = self.jit.stats.as_deref_mut() {
            count(stats);
        }
    }

    /// Start a timed interval when the counters are attached.
    #[inline]
    pub(super) fn jit_timer(&self) -> Option<Instant> {
        self.jit.stats.is_some().then(Instant::now)
    }

    /// End an interval that [`Self::jit_timer`] started.
    #[inline]
    pub(super) fn jit_charge(&mut self, activity: JitActivity, started: Option<Instant>) {
        if let Some(started) = started {
            self.jit_count(|stats| {
                let total = match activity {
                    JitActivity::Native => &mut stats.native_time,
                    JitActivity::Burst => &mut stats.burst_time,
                    JitActivity::Compile => &mut stats.compile_time,
                };
                *total += started.elapsed();
            });
        }
    }

    /// Record why no region ran at the current PC.
    pub(super) fn jit_count_refusal(&mut self, mode: JitModeTag, budget: u64) {
        if self.jit.stats.is_none() {
            return;
        }
        let key = (self.pc, mode);
        let cause = if let Some(region) = self.jit.multi_cache.get(&key) {
            if !self.jit_stack_allows(region, self.current_sp()) {
                InterpretCause::StackAlignment
            } else if budget < region.max_slice_insns {
                InterpretCause::Budget
            } else {
                InterpretCause::Refused
            }
        } else if self.jit.ineligible.contains_key(&key) {
            InterpretCause::Uncompiled
        } else {
            InterpretCause::Cold
        };
        self.jit_count(|stats| stats.cause = cause);
    }

    /// Record that the instruction at the current PC is about to be interpreted.
    #[inline]
    pub(in crate::aarch64) fn jit_count_interpreted(&mut self) {
        if self.jit.stats.is_some() {
            let pc = self.pc;
            let features = self.config.features;
            let raw = self.jit_peek_word(pc).map(|raw| lifted_word(raw, features));
            self.jit_count(|stats| stats.count_interpreted(raw));
        }
    }

    /// Record that the CPU waits for an interrupt, or that the wait ended.
    #[inline]
    pub(in crate::aarch64) fn jit_count_idle(&mut self, waiting: bool) {
        self.jit_count(|stats| {
            if waiting {
                stats.idle_since.get_or_insert_with(Instant::now);
            } else if let Some(since) = stats.idle_since.take() {
                stats.idle_time += since.elapsed();
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontier_words_have_their_own_cause() {
        for (raw, cause) in [
            (0xd538_4108, InterpretCause::SystemRead), // mrs x8, sp_el0
            (0xd518_4108, InterpretCause::SystemWrite), // msr sp_el0, x8
            (0xd503_42df, InterpretCause::SystemWrite), // msr daifset, #2
            (0xd50b_7420, InterpretCause::Maintenance), // dc zva, x0
            (0xd503_233f, InterpretCause::Hint),       // paciasp
            (0xd503_207f, InterpretCause::Hint),       // wfi
            (0xd503_3fdf, InterpretCause::Barrier),    // isb
            (0xd400_0001, InterpretCause::Exception),  // svc #0
        ] {
            assert_eq!(
                InterpretCause::of_frontier(raw),
                Some(cause),
                "word {raw:#010x}"
            );
        }
        for raw in [0xd503_201f, 0x9100_0400, 0xf940_0020] {
            assert_eq!(InterpretCause::of_frontier(raw), None, "word {raw:#010x}");
        }
    }

    #[test]
    fn an_instruction_after_a_frontier_is_not_charged_to_the_old_cause() {
        let mut stats = Aarch64JitStats::new(false);
        stats.cause = InterpretCause::StackAlignment;
        stats.count_interpreted(Some(0x9100_0400));
        stats.count_interpreted(Some(0xd538_4108));
        stats.count_interpreted(Some(0x9100_0400));
        assert_eq!(stats.interpreted(InterpretCause::StackAlignment), 1);
        assert_eq!(stats.interpreted(InterpretCause::SystemRead), 1);
        assert_eq!(stats.interpreted(InterpretCause::AfterFrontier), 1);
    }
}
