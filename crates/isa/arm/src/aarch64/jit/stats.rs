//! Opt-in account of where a guest's instructions and host time went.
//!
//! `RAX_JIT_STATS` attaches the counters to each CPU, which reports them on
//! stderr when it is dropped. Counting an interpreted instruction reads its
//! word again, so a run with counters is slower than one without. The counters
//! are derived diagnostics: they are neither guest state nor checkpointed.
//! [`super::interpreted`] has the causes of interpreted instructions.

use std::cmp::Reverse;
use std::fmt;
use std::hash::Hash;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use super::interpreted::{CalloutCause, InterpretCause, LeftAccess};
use super::*;
use crate::aarch32::jit::RegionStats;
use rax_smir::hash::FastHashMap;

/// Number of instruction words of each kind that a report lists.
const REPORTED_WORDS: usize = 12;

/// An instruction of cold code that was interpreted more often than this deserves a look.
/// Its address needs far fewer arrivals to become hot, but it can have more than one
/// entry before it.
const COLD_TIMES: u32 = 1000;

/// How often each word occurred, and where it did last.
#[derive(Debug)]
struct WordCounts<K>(FastHashMap<(K, u32), (u64, u64)>);

impl<K> Default for WordCounts<K> {
    fn default() -> Self {
        Self(FastHashMap::default())
    }
}

impl<K: Copy + Eq + Hash> WordCounts<K> {
    /// Count `word` at `pc` for `cause`.
    fn add(&mut self, cause: K, pc: u64, word: u32) {
        let (count, place) = self.0.entry((cause, word)).or_default();
        *count += 1;
        *place = pc;
    }

    /// The most frequent ones as `(cause, word, count, place)`.
    fn most_frequent(&self) -> Vec<(K, u32, u64, u64)> {
        let entries = self.0.iter();
        let mut words: Vec<_> = entries
            .map(|(&(cause, word), &(count, place))| (cause, word, count, place))
            .collect();
        words.sort_unstable_by_key(|&(_, word, count, _)| (Reverse(count), word));
        words.truncate(REPORTED_WORDS);
        words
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
    /// Attempts of instructions that the dispatcher interpreted, by
    /// [`InterpretCause`].
    interpreted: [u64; InterpretCause::ALL.len()],
    /// Cause that applies to the next interpreted instruction.
    pub(super) cause: InterpretCause,
    /// Where native code left before an access that it does not make itself, if the
    /// instruction has not executed yet.
    pub(super) given_up: Option<u64>,
    /// How often each instruction was interpreted as cold code.
    cold_addresses: FastHashMap<(u64, u32), u32>,
    /// The part of the cold code that was interpreted more than [`COLD_TIMES`] times
    /// before.
    often_interpreted: u64,
    /// The words that were interpreted for another reason than cold code, and those of
    /// `often_interpreted`.
    interpreted_words: WordCounts<InterpretCause>,
    /// Callouts of native code by [`CalloutCause`], which add up to
    /// `fallback_instructions`.
    callouts: [u64; CalloutCause::ALL.len()],
    callout_words: WordCounts<CalloutCause>,
    /// The access of the next callout, if native code told its address.
    pub(super) left_access: Option<LeftAccess>,
    /// Loads and stores of native code that called the CPU because the inline TLB did
    /// not have their page. They count as native.
    pub(super) access_calls: u64,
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
    /// Counters of the regions of AArch32 state, which none of those above include.
    pub(super) compat: RegionStats,
    /// How often native code of AArch32 state let the CPU execute each word of T32 or
    /// A32.
    compat_words: FastHashMap<(bool, u32), u64>,
    native_time: Duration,
    burst_time: Duration,
    compat_time: Duration,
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
            interpreted: [0; InterpretCause::ALL.len()],
            cause: InterpretCause::Cold,
            given_up: None,
            cold_addresses: FastHashMap::default(),
            often_interpreted: 0,
            interpreted_words: WordCounts::default(),
            callouts: [0; CalloutCause::ALL.len()],
            callout_words: WordCounts::default(),
            left_access: None,
            access_calls: 0,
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
            compat: RegionStats::default(),
            compat_words: FastHashMap::default(),
            native_time: Duration::ZERO,
            burst_time: Duration::ZERO,
            compat_time: Duration::ZERO,
            compile_time: Duration::ZERO,
            idle_time: Duration::ZERO,
            idle_since: None,
        }
    }

    /// Attempts of instructions that the dispatcher interpreted for `cause`.
    #[cfg(test)]
    pub(crate) fn interpreted(&self, cause: InterpretCause) -> u64 {
        self.interpreted[cause as usize]
    }

    /// Callouts of native code for `cause`.
    #[cfg(test)]
    pub(crate) fn callouts(&self, cause: CalloutCause) -> u64 {
        self.callouts[cause as usize]
    }

    /// Count an instruction that native code let the CPU execute.
    pub(super) fn count_helped(&mut self, word: u32) {
        self.helped_instructions += 1;
        *self.helped_words.entry(word).or_default() += 1;
    }

    /// Count an instruction that native code of AArch32 state let the CPU execute.
    pub(super) fn count_compat_word(&mut self, is_thumb: bool, word: u32) {
        *self.compat_words.entry((is_thumb, word)).or_default() += 1;
    }

    /// Count a return of native code to the runtime.
    pub(super) fn count_return(&mut self, pc: u64, reason: u64) {
        *self.returns.entry((pc, reason)).or_default() += 1;
    }

    /// Count `changes` of a page that were reported for the access at `pc`.
    pub(super) fn count_page_changes(&mut self, pc: u64, changes: u64) {
        *self.page_changes.entry(pc).or_default() += changes;
    }

    /// Count the instruction `word` at `pc`, which the dispatcher is about to
    /// interpret.
    pub(super) fn count_interpreted(&mut self, pc: u64, word: Option<u32>) {
        self.interpreted[self.cause as usize] += 1;
        let Some(word) = word else {
            return;
        };
        if self.cause == InterpretCause::Cold {
            let times = self.cold_addresses.entry((pc, word)).or_default();
            *times = times.saturating_add(1);
            if *times <= COLD_TIMES {
                return;
            }
            self.often_interpreted += 1;
        }
        self.interpreted_words.add(self.cause, pc, word);
    }

    /// Count a callout of native code for the instruction `word` at `pc`.
    pub(super) fn count_callout(&mut self, cause: CalloutCause, pc: u64, word: Option<u32>) {
        self.callouts[cause as usize] += 1;
        if let Some(word) = word {
            self.callout_words.add(cause, pc, word);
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
        line("native with a call for the page", self.access_calls)?;
        line("called for", self.fallback_instructions)?;
        for ((_, name), &count) in CalloutCause::ALL.iter().zip(&self.callouts) {
            line(&format!("called for: {name}"), count)?;
        }
        line("bounded instructions", self.bounded_instructions)?;
        line("interpreted instructions", interpreted)?;
        for ((_, name), &count) in InterpretCause::ALL.iter().zip(&self.interpreted) {
            line(&format!("interpreted: {name}"), count)?;
        }
        line(
            &format!("interpreted: cold code more than {COLD_TIMES} times"),
            self.often_interpreted,
        )?;
        let mut words: Vec<_> = self.helped_words.iter().collect();
        words.sort_unstable_by_key(|&(&word, &count)| (Reverse(count), word));
        for (word, &count) in words.into_iter().take(REPORTED_WORDS) {
            line(&format!("helped word {word:#010x}"), count)?;
        }
        for (cause, word, count, place) in self.callout_words.most_frequent() {
            let name = cause.name();
            line(
                &format!("called for: {name}: word {word:#010x}, last at {place:#x}"),
                count,
            )?;
        }
        for (cause, word, count, place) in self.interpreted_words.most_frequent() {
            let name = cause.name();
            line(
                &format!("interpreted: {name}: word {word:#010x}, last at {place:#x}"),
                count,
            )?;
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
        let compat = &self.compat;
        if *compat != RegionStats::default() {
            writeln!(
                f,
                "jit-stats: AArch32 state: native {} called out {} accesses {} system {} \
                 helpers {} exceptions {} interpreted {}",
                compat.native_instructions,
                compat.callouts,
                compat.accesses,
                compat.system,
                compat.helpers,
                compat.exceptions,
                compat.interpreted_instructions
            )?;
            writeln!(
                f,
                "jit-stats: AArch32 state: regions compiled {} removed {} entries {} finds {} \
                 fills {} seconds {:.3}",
                compat.compiled,
                compat.invalidated,
                compat.entries,
                compat.finds,
                compat.fills,
                self.compat_time.as_secs_f64()
            )?;
        }
        let mut words: Vec<_> = self.compat_words.iter().collect();
        words.sort_unstable_by_key(|&(&word, &count)| (Reverse(count), word));
        for ((is_thumb, word), count) in words.into_iter().take(REPORTED_WORDS) {
            let set = if *is_thumb { "T32" } else { "A32" };
            writeln!(
                f,
                "jit-stats: AArch32 state: executed {set} word {word:#010x} {count}"
            )?;
        }
        // Compilation starts inside a dispatch step, never inside a region.
        let elapsed = self.started.elapsed();
        let dispatch = self.burst_time.saturating_sub(self.native_time);
        let interpreting = elapsed
            .saturating_sub(self.idle_time)
            .saturating_sub(self.burst_time)
            .saturating_sub(self.compat_time)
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
    /// A stay in the native code of AArch32 state, with its compilations.
    Compat,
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
                    JitActivity::Compat => &mut stats.compat_time,
                    JitActivity::Compile => &mut stats.compile_time,
                };
                *total += started.elapsed();
            });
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
    fn the_report_names_the_causes_and_their_words() {
        let mut stats = Aarch64JitStats::new(false);
        stats.count_interpreted(0x1000, Some(0x9100_0400));
        stats.cause = InterpretCause::Budget;
        for pc in [0x2000, 0x2004, 0x2008] {
            stats.count_interpreted(pc, Some(0xd503_201f));
        }
        stats.fallback_instructions += 1;
        stats.count_callout(CalloutCause::Device, 0x3000, Some(0xb940_0020));
        assert_eq!(stats.interpreted(InterpretCause::Cold), 1);
        assert_eq!(stats.interpreted(InterpretCause::Budget), 3);
        assert_eq!(stats.callouts(CalloutCause::Device), 1);

        let report = stats.to_string();
        for line in [
            "jit-stats: interpreted instructions 4 (80.00%)",
            "jit-stats: interpreted: cold code 1 (20.00%)",
            "jit-stats: interpreted: budget 3 (60.00%)",
            "jit-stats: interpreted: budget: word 0xd503201f, last at 0x2008 3 (60.00%)",
            "jit-stats: called for 1 (20.00%)",
            "jit-stats: called for: device 1 (20.00%)",
            "jit-stats: called for: device: word 0xb9400020, last at 0x3000 1 (20.00%)",
        ] {
            let is_listed = report.lines().any(|other| other == line);
            assert!(is_listed, "{line}\n{report}");
        }
        // Cold code is only listed once it was interpreted often.
        assert!(!report.contains("0x91000400"), "{report}");

        stats.cause = InterpretCause::Cold;
        for _ in 0..COLD_TIMES + 1 {
            stats.count_interpreted(0x1000, Some(0x9100_0400));
        }
        assert_eq!(stats.often_interpreted, 2);
        let report = stats.to_string();
        let line = "jit-stats: interpreted: cold code: word 0x91000400, last at 0x1000 2 ";
        assert!(report.contains(line), "{report}");
    }
}
