//! Opt-in account of how the instructions of a guest ran on an x86-64 host.
//!
//! `RAX_JIT_STATS` attaches the counters to each vCPU, which reports them on
//! stderr when it is dropped. A run with counters is slower than one without,
//! because naming an instruction reads its bytes again. The counters are neither
//! guest state nor part of a checkpoint.
//!
//! With `RAX_JIT_STATS=transfers`, each region returns to the runtime, and the
//! report also contains the transfers from one region to the next.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::ffi::OsString;
use std::fmt;
use std::hash::Hash;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use crate::cpu::X86_64Vcpu;

/// Entries of each table in the report.
const REPORTED: usize = 32;

/// Counters of one vCPU.
#[derive(Default)]
pub(in crate::cpu) struct NativeStats {
    /// Instructions of native regions, including those of `callouts`.
    native: u64,
    /// Runs of native code that the runtime started.
    runs: u64,
    /// Instructions at which native code returned to the runtime.
    returns: HashMap<String, u64>,
    /// Runs of native code that retired nothing, by guest PC.
    refused: HashMap<u64, u64>,
    /// Runs and their instructions by the first PC and the PC behind the last
    /// instruction, if each run is one region.
    transfers: Option<HashMap<(u64, u64), (u64, u64)>>,
    /// Instructions that the interpreter ran for native code.
    callouts: HashMap<String, u64>,
    /// Instructions that the run loop interpreted.
    interpreted: HashMap<String, u64>,
    /// Interpreted instructions by guest PC.
    interpreted_at: HashMap<u64, u64>,
    regions: u64,
    source_bytes: u64,
    host_bytes: u64,
    compile_time: Duration,
}

impl NativeStats {
    /// Counters for a new vCPU, or `None` unless `RAX_JIT_STATS` is set.
    pub(in crate::cpu) fn from_environment() -> Option<Box<Self>> {
        static SETTING: OnceLock<Option<OsString>> = OnceLock::new();
        let setting = SETTING
            .get_or_init(|| std::env::var_os("RAX_JIT_STATS"))
            .as_ref()?;
        let mut stats = Box::<Self>::default();
        stats.transfers = (setting == "transfers").then(HashMap::new);
        Some(stats)
    }
}

/// The largest counts of a table.
fn largest<K: Clone + Ord + Hash, C: Copy + Ord>(table: &HashMap<K, C>) -> Vec<(K, C)> {
    let mut entries: Vec<_> = table
        .iter()
        .map(|(key, count)| (key.clone(), *count))
        .collect();
    entries.sort_unstable_by_key(|(key, count)| (Reverse(*count), key.clone()));
    entries.truncate(REPORTED);
    entries
}

impl fmt::Display for NativeStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let interpreted: u64 = self.interpreted.values().sum();
        let callouts: u64 = self.callouts.values().sum();
        let total = (self.native + interpreted).max(1);
        let share = |count: u64| 100.0 * count as f64 / total as f64;
        writeln!(
            f,
            "jit-stats: native {} ({:.3}%) in {} runs, of these interpreter calls {callouts} \
             ({:.3}%); interpreted {interpreted} ({:.3}%)",
            self.native,
            share(self.native),
            self.runs,
            share(callouts),
            share(interpreted)
        )?;
        writeln!(
            f,
            "jit-stats: regions {} of {} guest bytes in {} bytes, {:.3} s compiling",
            self.regions,
            self.source_bytes,
            self.host_bytes,
            self.compile_time.as_secs_f64()
        )?;
        for (insn, count) in largest(&self.returns) {
            writeln!(f, "jit-stats: return {count} at {insn}")?;
        }
        for (insn, count) in largest(&self.callouts) {
            writeln!(f, "jit-stats: call {count} {insn}")?;
        }
        for (insn, count) in largest(&self.interpreted) {
            writeln!(f, "jit-stats: interpreted {count} {insn}")?;
        }
        for (pc, count) in largest(&self.interpreted_at) {
            writeln!(f, "jit-stats: interpreted {count} at {pc:#x}")?;
        }
        for (pc, count) in largest(&self.refused) {
            writeln!(f, "jit-stats: nothing ran natively {count} at {pc:#x}")?;
        }
        let transfers = self.transfers.as_ref().map(largest).unwrap_or_default();
        for ((entry, exit), (count, retired)) in transfers {
            writeln!(
                f,
                "jit-stats: transfer {count} of {retired} instructions, {entry:#x} to {exit:#x}"
            )?;
        }
        Ok(())
    }
}

impl Drop for NativeStats {
    fn drop(&mut self) {
        eprint!("{self}");
    }
}

impl X86_64Vcpu {
    /// Count the instruction at RIP, which the run loop is about to interpret.
    #[inline]
    pub(in crate::cpu) fn jit_count_interpreted(&mut self) {
        #[cfg(test)]
        {
            self.run_loop_steps += 1;
        }
        if self.jit_stats.is_some() && !self.jit_has_fault() {
            self.jit_count_interpreted_instruction();
        }
    }

    #[cold]
    fn jit_count_interpreted_instruction(&mut self) {
        let rip = self.regs.rip;
        let insn = self.jit_name_instruction(rip);
        if let Some(stats) = &mut self.jit_stats {
            *stats.interpreted.entry(insn).or_default() += 1;
            *stats.interpreted_at.entry(rip).or_default() += 1;
        }
    }

    /// Count a run of native code from `entry` to `exit`.
    #[inline]
    pub(super) fn jit_count_run(&mut self, entry: u64, exit: u64, retired: u64) {
        if self.jit_stats.is_some() {
            self.jit_count_native_run(entry, exit, retired);
        }
    }

    #[cold]
    fn jit_count_native_run(&mut self, entry: u64, exit: u64, retired: u64) {
        let insn = self.jit_name_instruction(exit);
        if let Some(stats) = &mut self.jit_stats {
            stats.runs += 1;
            stats.native += retired;
            *stats.returns.entry(insn).or_default() += 1;
            if retired == 0 {
                *stats.refused.entry(entry).or_default() += 1;
            }
            if let Some(transfers) = &mut stats.transfers {
                let (count, instructions) = transfers.entry((entry, exit)).or_default();
                *count += 1;
                *instructions += retired;
            }
        }
    }

    /// Whether each region has to return to the runtime for the counters.
    #[inline]
    pub(super) fn jit_counts_transfers(&self) -> bool {
        let stats = self.jit_stats.as_ref();
        stats.is_some_and(|stats| stats.transfers.is_some())
    }

    /// Count the instruction at `guest_pc`, which the interpreter is about to run
    /// for native code.
    #[inline]
    pub(super) fn jit_count_callout(&mut self, guest_pc: u64) {
        if self.jit_stats.is_some() {
            self.jit_count_interpreter_call(guest_pc);
        }
    }

    #[cold]
    fn jit_count_interpreter_call(&mut self, guest_pc: u64) {
        let insn = self.jit_name_instruction(guest_pc);
        if let Some(stats) = &mut self.jit_stats {
            *stats.callouts.entry(insn).or_default() += 1;
        }
    }

    /// Count a compiled region with these numbers of guest and host bytes.
    pub(super) fn jit_count_region(&mut self, source: usize, host: usize, time: Duration) {
        if let Some(stats) = &mut self.jit_stats {
            stats.regions += 1;
            stats.source_bytes += source as u64;
            stats.host_bytes += host as u64;
            stats.compile_time += time;
        }
    }

    /// Start of an interval that the counters measure, if there are any.
    #[inline]
    pub(super) fn jit_timer(&self) -> Option<Instant> {
        self.jit_stats.is_some().then(Instant::now)
    }
}

#[cfg(test)]
impl X86_64Vcpu {
    /// Count from now on, also without `RAX_JIT_STATS`.
    pub(in crate::cpu::jit) fn jit_start_counting(&mut self) {
        self.jit_stats = Some(Box::default());
    }

    /// Runs of native code since [`Self::jit_start_counting`].
    pub(in crate::cpu::jit) fn jit_native_runs(&self) -> u64 {
        self.jit_stats.as_ref().map_or(0, |stats| stats.runs)
    }

    /// Interpreted instructions since [`Self::jit_start_counting`].
    pub(in crate::cpu::jit) fn jit_interpreted(&self) -> u64 {
        let stats = self.jit_stats.as_ref();
        stats.map_or(0, |stats| stats.interpreted.values().sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_report_names_every_table() {
        let mut stats = NativeStats::default();
        stats.native = 3;
        stats.runs = 2;
        stats.regions = 1;
        stats.source_bytes = 9;
        stats.host_bytes = 400;
        stats.returns.insert("0f ae /2 m".into(), 2);
        stats.refused.insert(0x1000, 4);
        stats.callouts.insert("8e /0 r".into(), 1);
        stats.interpreted.insert("fb".into(), 1);
        stats.interpreted_at.insert(0x2000, 1);
        stats.transfers = Some(HashMap::from([((0x1000, 0x3000), (5, 40))]));
        let report = stats.to_string();
        for line in [
            "native 3 (75.000%) in 2 runs, of these interpreter calls 1 (25.000%); interpreted 1",
            "regions 1 of 9 guest bytes in 400 bytes",
            "return 2 at 0f ae /2 m",
            "call 1 8e /0 r",
            "interpreted 1 fb",
            "interpreted 1 at 0x2000",
            "nothing ran natively 4 at 0x1000",
            "transfer 5 of 40 instructions, 0x1000 to 0x3000",
        ] {
            assert!(report.contains(line), "{report}");
        }
    }
}
