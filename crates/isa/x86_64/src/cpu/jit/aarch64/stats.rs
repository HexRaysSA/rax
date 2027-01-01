//! Opt-in account of how the instructions of a guest ran.
//!
//! `RAX_JIT_STATS` attaches the counters to each vCPU, which reports them on
//! stderr when it is dropped. A run with counters is slower than one without,
//! because naming an instruction reads its bytes again. The counters are neither
//! guest state nor part of a checkpoint.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use rax_smir::abi::aarch64::Aarch64GuestRegs;

use super::NativeHost;
use crate::cpu::X86_64Vcpu;

/// Entries of each table in the report.
const REPORTED: usize = 24;

/// Why the runtime ran an instruction for native code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum CalloutCause {
    /// The runtime has a function for the instruction. The interpreter runs the
    /// others.
    Runtime,
    /// The instruction has no native form.
    Planned,
    /// Native code found an operand that only the interpreter can handle, for
    /// example one in device memory.
    Operand,
}

/// Calls of the runtime for one instruction.
#[derive(Clone, Copy, Default)]
struct Callouts {
    count: u64,
    /// Calls behind which the region ended.
    left: u64,
    time: Duration,
}

/// Counters of one vCPU.
pub(super) struct NativeStats {
    started: Instant,
    /// Instructions of native regions, including those of `callouts`.
    native: u64,
    /// Entries from the dispatcher by reason.
    entries: HashMap<&'static str, u64>,
    /// Returns of native code to the dispatcher by reason.
    exits: HashMap<&'static str, u64>,
    /// Entries of native code that retired nothing, by guest PC.
    refused: HashMap<u64, u64>,
    /// Instructions that the interpreter or the runtime ran for native code.
    callouts: HashMap<(CalloutCause, String), Callouts>,
    /// Instructions whose operations a helper has executed.
    helped: HashMap<String, u64>,
    /// Instructions that the run loop interpreted.
    interpreted: HashMap<String, u64>,
    /// Interpreted instructions by guest PC.
    interpreted_at: HashMap<u64, u64>,
    regions: u64,
    region_instructions: u64,
    region_bytes: u64,
    /// Regions that returned to the region table without being compiled again.
    reused: u64,
    /// Regions that native code entered after a search in the region table.
    found: u64,
    /// Regions that returned to the jump cache with one of these.
    restored: u64,
    /// Writes to linear pages from which the CPU has executed code.
    code_writes: HashMap<u64, u64>,
    /// Entries that these writes removed from the region table.
    dropped: u64,
    /// Loads that expected another distance than they found, as far as the runtime
    /// has looked at them.
    mistakes: u64,
    /// Accesses to another page than the last one of their base register, as far as
    /// the runtime has looked at them.
    page_changes: u64,
    native_time: Duration,
    callout_time: Duration,
    compile_time: Duration,
}

impl NativeStats {
    /// Counters for a new vCPU, or `None` unless `RAX_JIT_STATS` is set.
    pub(super) fn from_environment() -> Option<Box<Self>> {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        ENABLED
            .get_or_init(|| std::env::var_os("RAX_JIT_STATS").is_some())
            .then(|| Box::new(Self::new()))
    }

    fn new() -> Self {
        Self {
            started: Instant::now(),
            native: 0,
            entries: HashMap::new(),
            exits: HashMap::new(),
            refused: HashMap::new(),
            callouts: HashMap::new(),
            helped: HashMap::new(),
            interpreted: HashMap::new(),
            interpreted_at: HashMap::new(),
            regions: 0,
            region_instructions: 0,
            region_bytes: 0,
            reused: 0,
            found: 0,
            restored: 0,
            code_writes: HashMap::new(),
            dropped: 0,
            mistakes: 0,
            page_changes: 0,
            native_time: Duration::ZERO,
            callout_time: Duration::ZERO,
            compile_time: Duration::ZERO,
        }
    }

    /// Count an entry that native code did not make itself because of `cause`.
    pub(super) fn count_entry(&mut self, cause: &'static str) {
        *self.entries.entry(cause).or_default() += 1;
    }

    /// Count a run of native code that entered at `entry`.
    pub(super) fn count_run(&mut self, entry: u64, retired: u64, reason: u64, time: Duration) {
        self.native += retired;
        self.native_time += time;
        *self.exits.entry(exit_name(reason)).or_default() += 1;
        if retired == 0 {
            *self.refused.entry(entry).or_default() += 1;
        }
    }

    /// Count an interpreter call, after which native code continued or `left`.
    pub(super) fn count_callout(
        &mut self,
        cause: CalloutCause,
        insn: String,
        left: bool,
        time: Duration,
    ) {
        self.callout_time += time;
        let callouts = self.callouts.entry((cause, insn)).or_default();
        callouts.count += 1;
        callouts.left += u64::from(left);
        callouts.time += time;
    }

    pub(super) fn count_region(&mut self, instructions: usize, bytes: usize, time: Duration) {
        self.regions += 1;
        self.region_instructions += instructions as u64;
        self.region_bytes += bytes as u64;
        self.compile_time += time;
    }

    pub(super) fn count_found_region(&mut self) {
        self.found += 1;
    }

    pub(super) fn count_restored_regions(&mut self, number: u64) {
        self.restored += number;
    }

    pub(super) fn count_mistakes(&mut self, number: u64) {
        self.mistakes += number;
    }

    pub(super) fn count_page_changes(&mut self, number: u64) {
        self.page_changes += number;
    }
}

impl NativeHost {
    /// Count a region that returned to the region table.
    pub(in crate::cpu) fn count_reused_region(&mut self) {
        if let Some(stats) = &mut self.stats {
            stats.reused += 1;
        }
    }

    /// Count a write to the linear page `page`, which removed `dropped` entries
    /// of the region table.
    pub(in crate::cpu) fn count_code_write(&mut self, page: u64, dropped: usize) {
        if let Some(stats) = &mut self.stats {
            *stats.code_writes.entry(page).or_default() += 1;
            stats.dropped += dropped as u64;
        }
    }
}

fn exit_name(reason: u64) -> &'static str {
    match reason {
        Aarch64GuestRegs::EXIT_REASON_FRONTIER => "frontier",
        Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL => "refused callout",
        Aarch64GuestRegs::EXIT_REASON_BUDGET => "budget or request",
        Aarch64GuestRegs::EXIT_REASON_INDIRECT => "indirect branch or return",
        Aarch64GuestRegs::EXIT_REASON_CALL => "call",
        _ => "other",
    }
}

/// The largest counts of a table.
fn largest<K: Clone + Ord + Hash>(table: &HashMap<K, u64>) -> Vec<(K, u64)> {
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
        let calls = |by_runtime: bool| -> u64 {
            let calls = self.callouts.iter();
            let calls =
                calls.filter(|((cause, _), _)| (*cause == CalloutCause::Runtime) == by_runtime);
            calls.map(|(_, callouts)| callouts.count).sum()
        };
        let [callouts, runtime] = [calls(false), calls(true)];
        let total = (self.native + interpreted).max(1);
        let share = |count: u64| 100.0 * count as f64 / total as f64;
        writeln!(
            f,
            "jit-stats: native {} ({:.3}%), of these interpreter calls {callouts} ({:.3}%) and \
             runtime calls {runtime} ({:.3}%); interpreted {interpreted} ({:.3}%)",
            self.native,
            share(self.native),
            share(callouts),
            share(runtime),
            share(interpreted)
        )?;
        writeln!(
            f,
            "jit-stats: regions {} with {} instructions in {} bytes, {} reused, {} found, \
             {} restored",
            self.regions,
            self.region_instructions,
            self.region_bytes,
            self.reused,
            self.found,
            self.restored
        )?;
        writeln!(
            f,
            "jit-stats: writes to {} pages with code {}, which dropped {} regions",
            self.code_writes.len(),
            self.code_writes.values().sum::<u64>(),
            self.dropped
        )?;
        writeln!(
            f,
            "jit-stats: {} accesses changed their page, {} loads expected a wrong distance",
            self.page_changes, self.mistakes
        )?;
        let elapsed = self.started.elapsed();
        writeln!(
            f,
            "jit-stats: seconds total {:.3} native {:.3} calls {:.3} compiling {:.3}",
            elapsed.as_secs_f64(),
            self.native_time
                .saturating_sub(self.callout_time)
                .as_secs_f64(),
            self.callout_time.as_secs_f64(),
            self.compile_time.as_secs_f64()
        )?;
        for (cause, count) in largest(&self.entries) {
            writeln!(f, "jit-stats: entry {count} {cause}")?;
        }
        for (reason, count) in largest(&self.exits) {
            writeln!(f, "jit-stats: exit {count} {reason}")?;
        }
        let causes = [
            CalloutCause::Runtime,
            CalloutCause::Planned,
            CalloutCause::Operand,
        ];
        for cause in causes {
            let table = self
                .callouts
                .iter()
                .filter(|((entry, _), _)| *entry == cause)
                .map(|((_, insn), callouts)| (insn.clone(), callouts.count))
                .collect();
            for (insn, count) in largest(&table) {
                let Callouts { left, time, .. } = self.callouts[&(cause, insn.clone())];
                let mean = time.as_nanos() / u128::from(count.max(1));
                writeln!(
                    f,
                    "jit-stats: call {cause:?} {count} {insn} (left {left}, {mean} ns each)"
                )?;
            }
        }
        for (insn, count) in largest(&self.helped) {
            writeln!(f, "jit-stats: helper {count} {insn}")?;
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
        for (page, count) in largest(&self.code_writes) {
            writeln!(f, "jit-stats: code writes {count} at {page:#x}")?;
        }
        Ok(())
    }
}

impl Drop for NativeStats {
    fn drop(&mut self) {
        eprint!("{self}");
    }
}

/// Name of an instruction: prefixes other than REX and segment overrides, REX.W,
/// opcode, and the reg field and form of ModRM. Only one-byte opcodes that have
/// no ModRM byte can show a byte of their immediate operand instead.
fn name(bytes: &[u8], long_mode: bool) -> String {
    let mut name = String::new();
    let mut rest = bytes;
    let mut push = |text: String| {
        if !name.is_empty() {
            name.push(' ');
        }
        name.push_str(&text);
    };
    while let [byte, tail @ ..] = rest {
        match byte {
            0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 => {}
            0x66 | 0x67 | 0xF0 | 0xF2 | 0xF3 => push(format!("{byte:02x}")),
            _ => break,
        }
        rest = tail;
    }
    if let [rex @ 0x40..=0x4F, tail @ ..] = rest
        && long_mode
    {
        if rex & 8 != 0 {
            push("REX.W".into());
        }
        rest = tail;
    }
    let opcode = match rest {
        [0x0F, 0x38 | 0x3A, ..] => 3,
        [0x0F, ..] => 2,
        [0x62, ..] if long_mode => 5,
        [0xC4, ..] if long_mode => 4,
        [0xC5, ..] if long_mode => 3,
        _ => 1,
    }
    .min(rest.len());
    for byte in &rest[..opcode] {
        push(format!("{byte:02x}"));
    }
    if let Some(modrm) = rest.get(opcode) {
        if rest[..opcode] == [0x0F, 0x01] && *modrm >= 0xC0 {
            // Each value is a different instruction without operands.
            push(format!("{modrm:02x}"));
            return name;
        }
        let form = if modrm >> 6 == 3 { "r" } else { "m" };
        push(format!("/{} {form}", modrm >> 3 & 7));
    }
    name
}

impl X86_64Vcpu {
    /// Name of the instruction at `rip`.
    pub(super) fn jit_name_instruction(&mut self, rip: u64) -> String {
        let linear = if self.sregs.cs.l {
            rip
        } else {
            self.segment_linear(self.sregs.cs.base, rip)
        };
        match self.jit_read_lift_window(linear, crate::decode::MAX_INSN_LEN) {
            Some(bytes) => name(&bytes, self.sregs.cs.l),
            None => "unreadable".into(),
        }
    }

    /// Count the instruction at `guest_pc`, whose operations a helper is about to
    /// execute.
    #[cold]
    pub(super) fn jit_count_helper(&mut self, guest_pc: u64) {
        let insn = self.jit_name_instruction(guest_pc);
        if let Some(stats) = &mut self.jit_host.stats {
            *stats.helped.entry(insn).or_default() += 1;
        }
    }

    /// Count the instruction at RIP, which the run loop is about to interpret.
    #[inline]
    pub(in crate::cpu) fn jit_count_interpreted(&mut self) {
        #[cfg(test)]
        {
            self.run_loop_steps += 1;
        }
        if self.jit_host.stats.is_some() && !self.jit_has_fault() {
            self.jit_count_interpreted_instruction();
        }
    }

    #[cold]
    fn jit_count_interpreted_instruction(&mut self) {
        let rip = self.regs.rip;
        let insn = self.jit_name_instruction(rip);
        if let Some(stats) = &mut self.jit_host.stats {
            *stats.interpreted.entry(insn).or_default() += 1;
            *stats.interpreted_at.entry(rip).or_default() += 1;
        }
    }

    /// Start of an interval that the counters measure, if there are any.
    #[inline]
    pub(super) fn jit_timer(&self) -> Option<Instant> {
        self.jit_host.stats.is_some().then(Instant::now)
    }
}

#[cfg(test)]
impl X86_64Vcpu {
    /// Count from now on, also without `RAX_JIT_STATS`.
    pub(in crate::cpu::jit) fn jit_start_counting(&mut self) {
        self.jit_host.stats = Some(Box::new(NativeStats::new()));
    }

    /// Instructions whose operations a helper has executed since
    /// [`Self::jit_start_counting`].
    pub(in crate::cpu::jit) fn jit_helper_calls(&self) -> u64 {
        let stats = self.jit_host.stats.as_ref();
        stats.map_or(0, |stats| stats.helped.values().sum())
    }
}

#[cfg(test)]
mod tests {
    use super::name;

    #[test]
    fn names_show_the_opcode_and_the_form() {
        for (bytes, long_mode, expected) in [
            (&[0x48, 0x8B, 0x03][..], true, "REX.W 8b /0 m"),
            (&[0x48, 0x8B, 0x03], false, "48 /1 m"),
            (&[0x65, 0x0F, 0xC7, 0x0E], true, "0f c7 /1 m"),
            (&[0xF3, 0x0F, 0xAE, 0xD0], true, "f3 0f ae /2 r"),
            (&[0x66, 0x0F, 0x38, 0x17, 0xC1], true, "66 0f 38 17 /0 r"),
            (&[0x0F, 0x01, 0xCA], true, "0f 01 ca"),
            (&[0xFB], true, "fb"),
        ] {
            assert_eq!(name(bytes, long_mode), expected, "{bytes:02x?}");
        }
    }

    #[test]
    fn a_report_names_every_table() {
        use super::*;
        let mut stats = NativeStats::new();
        stats.count_run(
            0x1000,
            0,
            Aarch64GuestRegs::EXIT_REASON_CALL,
            Duration::ZERO,
        );
        let insn = || "fb".to_string();
        stats.count_entry("first use");
        stats.count_callout(CalloutCause::Planned, insn(), true, Duration::ZERO);
        for nanos in [100, 300] {
            let time = Duration::from_nanos(nanos);
            stats.count_callout(CalloutCause::Runtime, "f3 a4".into(), false, time);
        }
        stats.count_region(3, 64, Duration::ZERO);
        stats.helped.insert("d9 /6 r".into(), 3);
        stats.code_writes.insert(0x2000, 5);
        stats.dropped = 4;
        stats.reused = 2;
        stats.count_found_region();
        stats.count_restored_regions(7);
        let report = stats.to_string();
        for line in [
            "native 0 (0.000%), of these interpreter calls 1 (100.000%) and runtime calls 2",
            "call Runtime 2 f3 a4 (left 0, 200 ns each)",
            "regions 1 with 3 instructions in 64 bytes, 2 reused, 1 found, 7 restored",
            "writes to 1 pages with code 5, which dropped 4 regions",
            "code writes 5 at 0x2000",
            "entry 1 first use",
            "exit 1 call",
            "call Planned 1 fb (left 1, 0 ns each)",
            "helper 3 d9 /6 r",
            "nothing ran natively 1 at 0x1000",
        ] {
            assert!(report.contains(line), "{report}");
        }
    }
}
