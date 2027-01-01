//! Native execution of Cortex-M code on AArch64 and x86-64 hosts.
//!
//! A region is a graph of basic blocks found from an address that is reached
//! often ([`plan`]). [`translate`] turns its instructions, decoded by
//! [`decode`], into SMIR over an AArch64 register file, which the lowerers
//! for AArch64 guests compile for both hosts ([`region`]). Where a region ends,
//! native code continues in the next one ([`link`]). An LDREX and its STREX
//! usually need no exclusive monitor ([`exclusive`]). Between two regions the
//! processor can enter and leave the handler of an SVC ([`call`]). Helpers
//! perform the accesses of devices and report faults ([`helpers`]). The runtime
//! executes the instructions that native code cannot, among them those that
//! stop the processor, from what the compiler has decoded. The interpreter
//! executes only code that is not compiled yet or that is not in RAM.
//!
//! A region is specialized for the state in [`plan::Mode`] and for the
//! ITSTATE it starts with. Code, exceptions and time stay precise:
//!
//! - Every exit reports the address, the ITSTATE, the condition flags and the
//!   exact number of retired instructions ([`exit`]). An instruction whose
//!   access faults has changed nothing.
//! - The caller limits the instructions of a run, so that it can stop at the
//!   next SysTick event. Regions check the limit where they start and at their
//!   loops. The last instructions run in regions that check it more often
//!   ([`plan::Size`]).
//! - When the caller wants to stop in front of an instruction, no region
//!   contains it.
//! - When the caller takes interrupts, a run ends after every instruction that
//!   can unmask one.
//! - A store that changes compiled code ends native code, and the runtime
//!   performs it. The changed regions are compiled again. When another
//!   processor or a device changes code, it requests an exit. Regions notice
//!   requests where they check the limit, which they also do after an ISB.
//!
//! `RAX_NO_JIT` turns native code off. With `RAX_JIT_VERIFY` the interpreter
//! repeats every run of a region and the results are compared.

mod call;
mod code_map;
mod decode;
mod emit;
mod exclusive;
mod exit;
mod frame;
mod helpers;
mod kind;
mod link;
mod plan;
mod region;
mod registers;
mod scattered;
mod tlb;
mod translate;
mod verify;

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU32, Ordering, fence};
use std::sync::{Arc, OnceLock};

use rax_core::sync::kick::{VcpuKick, kick_bits};
use rax_memory::code_pages::CodePageDirectory;
use rax_memory::reservations::{Monitor, write_watches_active};
use rax_model_arm::common::cpu::AccessType;
use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::runtime::page_changes::{CHANGES_PER_REPORT, ScatteredAccesses};
use vm_memory::{GuestMemory, GuestMemoryMmap, GuestMemoryRegion};

pub(super) use code_map::CodeMap;
use emit::{SPECIAL, special};
use exit::{Place, REGION_LIMIT};
use helpers::Context;
use kind::{Decoded, Features};
use link::{Links, no_links};
use plan::{Loc, Mode, Size};
use region::{Marks, Refusal, Region};
use scattered::no_scattered_accesses;
use tlb::{Tlb, no_pages};

use super::cpu::CortexMCpu;
use super::cpu::run::Stop;
use super::execute::Fault;

/// How often a jump reaches an address before it is compiled.
const HOT_ARRIVALS: u32 = 16;
/// The regions and the bytes of native code after which all are dropped.
const MAX_REGIONS: usize = 4096;
const MAX_CODE_BYTES: usize = 32 << 20;
const _: () = assert!(MAX_REGIONS < REGION_LIMIT);
/// Instructions after which native code returns in any case, so that the runtime sees
/// what it reports.
const LONGEST_RUN: u64 = 1 << 20;
/// The requests to a processor that no other one can reach.
static NO_REQUESTS: AtomicU32 = AtomicU32::new(0);

/// What native code did.
#[derive(Debug)]
pub(super) struct Native {
    /// The instructions it attempted: those that retired, and the one that
    /// stopped it.
    pub steps: u64,
    pub stop: Option<Stop>,
    /// The next instruction, if native code has left it to the runtime.
    left: Option<Left>,
}

/// How an instruction is executed that native code cannot execute.
#[derive(Clone, Copy, Debug)]
enum Left {
    /// The runtime executes what the compiler has decoded.
    Perform(Decoded),
    /// The interpreter executes it, which is compared with native code.
    Interpret,
}

/// The connection to other processors and to devices that may use the same
/// memory.
#[derive(Debug)]
pub(super) struct Sharing {
    pub memory: Arc<GuestMemoryMmap>,
    /// The exclusive monitor of this processor. Every processor has one.
    pub monitor: Monitor,
    /// Knows the code of all processors, and tells them about writes to it.
    pub directory: Arc<CodePageDirectory>,
    /// Interrupts native code when code changed, a page became code, a
    /// processor was added or the memory takes back pointers for stores.
    pub kick: Arc<VcpuKick>,
}

impl Sharing {
    /// The host addresses of the RAM in the guest page at `page`, one for each
    /// page of the host. There are several if regions of the memory start or
    /// end inside the page, or inside a page of the host.
    fn host_pages(&self, page: u32) -> Vec<usize> {
        let (first, last) = (u64::from(page), u64::from(page) + 0xFFF);
        let mut hosts = Vec::new();
        for region in self.memory.iter() {
            let base = region.start_addr().0;
            let start = first.max(base);
            let end = last.min(region.last_addr().0);
            if start <= end {
                let host = |address: u64| region.as_ptr() as usize + (address - base) as usize;
                hosts.extend((host(start) & !0xFFF..=host(end)).step_by(0x1000));
            }
        }
        hosts
    }
}

/// What is known about a possible region entry.
#[derive(Debug, Default)]
struct Entry {
    region: Option<usize>,
    /// Jumps to the address since its last compilation.
    arrivals: u32,
    /// How often the address was compiled. Code that keeps changing has to
    /// be used more often before it is compiled again.
    compilations: u32,
    /// The code generation in which nothing could be compiled.
    refused: u64,
}

/// Values by the keys of locations and exits.
type KeyMap<T> = HashMap<u64, T, BuildHasherDefault<KeyHasher>>;

/// Hashes keys, which are mostly even numbers.
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(self.0 ^ u64::from(byte));
        }
    }

    fn write_u64(&mut self, key: u64) {
        let product = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = product ^ product >> 32;
    }
}

/// The compiled code of a processor.
pub(super) struct Jit {
    regions: Vec<Region>,
    code_bytes: usize,
    entries: KeyMap<Entry>,
    links: Links,
    tlb: Tlb,
    scattered: ScatteredAccesses,
    registers: Option<Box<Aarch64GuestRegs>>,
    /// The address of the next instruction if no region starts there: the
    /// interpreter reached it without a jump, or it was just looked up.
    cold: Option<u32>,
    /// No region can contain the next instruction in the state in which the
    /// processor executes it. One can start behind it.
    is_excluded: bool,
    /// `None` when the processor owns its memory.
    sharing: Option<Sharing>,
    /// Whether there are other processors on the same memory.
    shared: bool,
    /// The code pages this processor announced to other writers of the memory,
    /// as host addresses.
    announced: Vec<usize>,
    /// Whether native code may write RAM without the memory object.
    direct_writes: bool,
    verify: bool,
    hot_arrivals: u32,
    pub stats: Stats,
}

/// Counts for tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    pub compiled: u64,
    /// Regions that native code should cover but that did not compile.
    pub failed: u64,
    /// Instructions retired by native code.
    pub native: u64,
    /// Entries into native code from outside.
    pub entries: u64,
    /// Instructions that the runtime executed because native code cannot.
    pub performed: u64,
    /// Those of them that entered or left an exception handler.
    pub calls: u64,
    /// Those of them for which the runtime had to use the interpreter.
    pub interpreted: u64,
    /// Instructions of the interpreter that a region could contain, or that
    /// are at a stop. Only tests count them.
    pub cold: u64,
    /// Faults of accesses that native code reported.
    pub faults: u64,
}

fn is_set(name: &str) -> bool {
    std::env::var_os(name).is_some()
}

impl Jit {
    /// The compiler for a new processor. `None` with `RAX_NO_JIT`.
    pub fn new() -> Option<Box<Self>> {
        static SWITCHES: OnceLock<(bool, bool)> = OnceLock::new();
        let &(disabled, verify) =
            SWITCHES.get_or_init(|| (is_set("RAX_NO_JIT"), is_set("RAX_JIT_VERIFY")));
        (!disabled).then(|| Box::new(Self::with_verification(verify)))
    }

    fn with_verification(verify: bool) -> Self {
        Jit {
            regions: Vec::new(),
            code_bytes: 0,
            entries: HashMap::default(),
            links: Links::default(),
            tlb: Tlb::new(),
            scattered: no_scattered_accesses(),
            registers: None,
            cold: None,
            is_excluded: false,
            sharing: None,
            shared: false,
            announced: Vec::new(),
            direct_writes: true,
            verify,
            hot_arrivals: HOT_ARRIVALS,
            stats: Stats::default(),
        }
    }

    /// Whether there is so much compiled code that it has to be dropped.
    fn is_full(&self) -> bool {
        self.regions.len() >= MAX_REGIONS || self.code_bytes >= MAX_CODE_BYTES
    }

    /// Drops all compiled code.
    fn clear(&mut self, code: &mut CodeMap) {
        self.links.clear();
        self.regions.clear();
        self.code_bytes = 0;
        self.entries.clear();
        code.clear();
        if let Some(sharing) = &self.sharing {
            for page in self.announced.drain(..) {
                sharing.directory.unmark_code_page(page);
            }
        }
        self.announced.clear();
    }

    /// Handles what other processors did.
    fn poll_requests(&mut self, code: &mut CodeMap) {
        let Some(sharing) = &self.sharing else {
            return;
        };
        if !sharing.kick.is_pending() {
            return;
        }
        let requests = sharing.kick.take(kick_bits::RUN_NOTIFICATIONS);
        if requests & kick_bits::SMC != 0 {
            code.start_generation();
        }
        if requests & kick_bits::TLB != 0 {
            self.tlb.write.clear();
            self.update_sharing(code);
        }
    }

    /// Whether other processors use the same memory.
    fn has_peers(&self) -> bool {
        self.sharing
            .as_ref()
            .is_some_and(|sharing| !sharing.monitor.domain().has_single_monitor())
    }

    /// Looks for other processors on the same memory. They have to know the
    /// code pages, and take back pointers for stores (see [`Session`]).
    fn update_sharing(&mut self, code: &mut CodeMap) {
        if self.sharing.is_none() {
            return;
        }
        let shared = self.has_peers();
        if self.shared != shared {
            self.clear(code);
            self.tlb.write.clear();
            self.shared = shared;
        }
        let direct_writes = !write_watches_active();
        if self.direct_writes != direct_writes {
            self.tlb.write.clear();
            self.direct_writes = direct_writes;
        }
    }

    /// The region at `loc`, which was reached by a jump, for a run of at most
    /// `limit` instructions.
    fn select(&mut self, cpu: &mut CortexMCpu, loc: Loc, mode: Mode, limit: u64) -> Option<usize> {
        let index = self.region(cpu, loc, mode, Size::Full)?;
        if self.regions[index].longest_path <= limit {
            return Some(index);
        }
        self.region(cpu, loc, mode, Size::Steps)
            .filter(|&index| self.regions[index].longest_path <= limit)
    }

    /// The region of `size` at `loc`, which was reached by a jump.
    fn region(&mut self, cpu: &mut CortexMCpu, loc: Loc, mode: Mode, size: Size) -> Option<usize> {
        let generation = cpu.code.generation();
        let key = loc.key() | mode.key() | size.key();
        let is_full = self.is_full();
        let entry = self.entries.entry(key).or_default();
        if let Some(index) = entry.region {
            let region = &mut self.regions[index];
            if region.verified != generation {
                if !region.avoids(&cpu.stops) {
                    // The code has not changed, so it is not compiled later.
                    entry.region = None;
                    entry.compilations -= 1;
                } else if region.is_current(cpu.memory.as_ref()) {
                    region.verified = generation;
                } else {
                    entry.region = None;
                }
            }
            if entry.region.is_some() {
                return entry.region;
            }
        }
        if entry.refused == generation {
            return None;
        }
        entry.arrivals += 1;
        // The next run drops the code if there is too much of it.
        if is_full || entry.arrivals < self.hot_arrivals << entry.compilations.min(8) {
            return None;
        }
        entry.arrivals = 0;
        entry.compilations += 1;
        let compiled = self.compile(cpu, loc, mode, size);
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.region = compiled;
            entry.refused = if compiled.is_none() { generation } else { 0 };
        }
        compiled
    }

    fn compile(&mut self, cpu: &mut CortexMCpu, loc: Loc, mode: Mode, size: Size) -> Option<usize> {
        let features = Features {
            thumb2: cpu.has_thumb2(),
            dsp: cpu.has_dsp(),
        };
        let index = self.regions.len();
        let memory = cpu.memory.as_ref();
        let marks = Marks {
            stops: &cpu.stops,
            scattered: &self.scattered.known(),
        };
        let compiled = Region::compile(memory, loc, features, mode, size, index, marks);
        if matches!(compiled, Err(Refusal::Failed)) {
            self.stats.failed += 1;
        }
        let mut region = compiled.ok()?;
        let mut pages = region
            .source
            .iter()
            .flat_map(|(address, bytes)| CodeMap::pages(*address, bytes.len() as u32));
        if self.shared && !pages.all(|page| Self::tracked_page(cpu, page).is_some()) {
            return None;
        }
        for (address, bytes) in &region.source {
            for page in cpu.code.add(*address, bytes.len() as u32) {
                self.tlb.write.remove(page);
                self.announce(page);
            }
        }
        // Another processor or a device may have changed the code before the
        // page was announced.
        if self.sharing.is_some() && !region.is_current(cpu.memory.as_ref()) {
            return None;
        }
        region.verified = cpu.code.generation();
        self.stats.compiled += 1;
        self.code_bytes += region.size;
        self.regions.push(region);
        Some(index)
    }

    /// The host address of the guest page at `page` if other processors can be
    /// told about it. The directory of code pages tracks aligned pages of the
    /// host, which are not guest pages when a memory region starts or ends
    /// inside a page.
    fn tracked_page(cpu: &CortexMCpu, page: u32) -> Option<usize> {
        let host = cpu.memory.jit_ram_page_host_ptr(u64::from(page), false)? as usize;
        (host & 0xFFF == 0).then_some(host)
    }

    /// Tells everybody who writes the memory that `page` holds code. A device
    /// can do that even if there is no other processor.
    fn announce(&mut self, page: u32) {
        let Some(sharing) = &self.sharing else {
            return;
        };
        for host in sharing.host_pages(page) {
            sharing.directory.mark_code_page(host, Some(&sharing.kick));
            self.announced.push(host);
        }
        if self.shared {
            // Pairs with the fence of a processor that looks for the mark
            // before it uses a pointer to the page.
            fence(Ordering::SeqCst);
            sharing.monitor.end_direct_stores_to(page.into());
        }
    }

    fn new_registers() -> Box<Aarch64GuestRegs> {
        let mut registers = Box::new(Aarch64GuestRegs::default());
        registers.load_fn = helpers::load as usize as u64;
        registers.store_fn = helpers::store as usize as u64;
        registers.pair_load_fn = helpers::load_pair as usize as u64;
        registers.pair_store_fn = helpers::store_pair as usize as u64;
        registers.load_excl_fn = helpers::load_exclusive as usize as u64;
        registers.store_excl_fn = helpers::store_exclusive as usize as u64;
        registers.clear_excl_fn = helpers::clear_exclusive as usize as u64;
        registers.cas_fn = helpers::compare_and_swap as usize as u64;
        registers.page_changes_left = CHANGES_PER_REPORT;
        registers
    }
}

impl Drop for Jit {
    fn drop(&mut self) {
        if let Some(sharing) = &self.sharing {
            for page in self.announced.drain(..) {
                sharing.directory.unmark_code_page(page);
            }
        }
    }
}

impl Native {
    /// The result of a run that ended before the current instruction of
    /// `cpu`, because of `fault` or because native code has `left` it.
    fn before_instruction(cpu: &CortexMCpu, steps: u64, fault: Option<Fault>, left: Left) -> Self {
        Native {
            steps: steps + u64::from(fault.is_some()),
            left: fault.is_none().then_some(left),
            stop: fault.map(|fault| Stop {
                before: cpu.snapshot(),
                pc: cpu.pc,
                result: Err(fault),
            }),
        }
    }
}

/// How native code ended.
enum Leave {
    /// Before the instruction at `loc`.
    Before {
        loc: Loc,
        /// The fault of its access.
        fault: Option<Fault>,
        decoded: Decoded,
    },
    /// After an instruction. `ended` is set when no other region can follow.
    After { loc: Loc, thumb: bool, ended: bool },
}

impl CortexMCpu {
    /// Runs native code from the current instruction for at most `limit`
    /// instructions. `None` when the interpreter has to execute the
    /// instruction. The runtime executes those that native code cannot, such
    /// as an SVC or an exception return. With `poll` the caller takes
    /// exceptions that become possible, so the run ends behind such an
    /// instruction. Without it, native code goes on.
    pub(super) fn run_native(&mut self, limit: u64, poll: bool) -> Option<Native> {
        if !self.thumb_state() {
            return Some(Native::before_instruction(
                self,
                0,
                Some(Fault::InvalidState),
                Left::Interpret,
            ));
        }
        let mut native = self.run_regions(limit, poll)?;
        while let Some(left) = native.left
            && native.steps < limit
        {
            let stop = match left {
                Left::Perform(decoded) => self.perform(&decoded),
                Left::Interpret => self.execute_next(),
            };
            let steps = native.steps + 1;
            native = Native {
                steps,
                stop,
                left: None,
            };
            if native.stop.is_some() || poll || steps == limit || self.is_at_stop() {
                break;
            }
            let Some(next) = self.run_regions(limit - steps, poll) else {
                // The lookup counted this arrival.
                if let Some(jit) = &mut self.jit {
                    jit.cold = Some(self.pc);
                }
                break;
            };
            native = Native {
                steps: steps + next.steps,
                ..next
            };
        }
        Some(native)
    }

    /// Runs the region at the current instruction and those that follow it.
    fn run_regions(&mut self, limit: u64, poll: bool) -> Option<Native> {
        if self.jit.as_deref()?.cold == Some(self.pc) {
            return None;
        }
        let loc = registers::location(self);
        self.jit.as_deref_mut()?.is_excluded = loc.is_none();
        let loc = loc?;
        let mode = registers::mode(self, poll);
        let mut jit = self.jit.take()?;
        jit.poll_requests(&mut self.code);
        if jit.is_full() {
            jit.clear(&mut self.code);
        }
        let native = jit.select(self, loc, mode, limit).map(|index| {
            // Another processor can change the memory between two runs of the
            // same instructions.
            if jit.verify && !jit.shared {
                jit.run_verified(self, index, limit, mode)
            } else {
                jit.run(self, index, limit, mode)
            }
        });
        self.jit = Some(jit);
        native
    }

    /// Notes the instruction the interpreter executed at `pc`, or the `stop`
    /// there.
    #[inline]
    pub(super) fn note_interpreted(&mut self, pc: u32, stop: Option<&Stop>) {
        let next = self.pc;
        // The start of the address space counts as reached by a jump: the
        // instruction at its end is never in a region.
        let is_sequential = matches!(next.checked_sub(pc), Some(2 | 4));
        // No region contains an instruction at which runs stop, but one can
        // start behind it.
        let is_cold = stop.is_none() && is_sequential && !self.stops.contains(pc.into());
        let is_in_ram = cfg!(test) && self.is_in_ram(pc, stop);
        if let Some(jit) = &mut self.jit {
            let is_excluded = std::mem::take(&mut jit.is_excluded);
            jit.cold = (is_cold && !is_excluded).then_some(next);
            jit.stats.cold += u64::from(is_in_ram && !is_excluded);
        }
    }

    /// Whether the instruction at `pc`, which the interpreter executed or
    /// which made the `stop`, is in RAM. No region contains the last word of
    /// the address space, where the architecture does not allow code.
    fn is_in_ram(&self, pc: u32, stop: Option<&Stop>) -> bool {
        let was_fetched = !matches!(
            stop.map(|stop| &stop.result),
            Some(Err(Fault::Bus {
                access: AccessType::InstructionFetch,
                ..
            }))
        );
        if !was_fetched || pc >= u32::MAX - 3 {
            return false;
        }
        let mut first = [0; 2];
        let mut second = [0; 2];
        self.memory.jit_ram_snapshot(pc.into(), &mut first)
            && (!decode::is_wide(u16::from_le_bytes(first))
                || self.memory.jit_ram_snapshot((pc + 2).into(), &mut second))
    }

    /// Notes a write of up to four `bytes` to memory that is about to happen.
    #[inline]
    pub(super) fn before_write(&mut self, address: u32, bytes: &[u8]) {
        if self.changes_code(address, bytes) {
            self.code.start_generation();
        }
        if self.code.log.is_some() {
            self.log_write(address, bytes.len() as u32);
        }
    }

    /// Whether a write of up to eight `bytes` at `address` changes compiled
    /// code. A program can copy the same code again before it uses it.
    #[inline]
    fn changes_code(&self, address: u32, bytes: &[u8]) -> bool {
        self.code.covers(address, bytes.len() as u32) && {
            let mut old = [0; 8];
            let old = &mut old[..bytes.len()];
            !self.memory.jit_ram_snapshot(address.into(), old) || old != bytes
        }
    }

    /// Notes that the interpreter is about to reserve memory at `address`.
    /// Native stores to its page have to reach the monitor.
    pub(super) fn before_reservation(&mut self, address: u32) {
        self.reserved = true;
        if let Some(jit) = &mut self.jit {
            jit.tlb.write.remove(address & !0xFFF);
        }
    }

    /// Connects a new processor to the others on its memory. Waits until one
    /// that runs now, perhaps in the belief that it is alone, has given up its
    /// pointers for stores: it would not report these stores to the monitor of
    /// this processor.
    pub(super) fn share_memory(&mut self, sharing: Sharing) {
        sharing.directory.register_kick(&sharing.kick);
        // Announced before the wait, so that a processor which gives up its
        // pointers looks for others before it gets new ones.
        sharing
            .directory
            .broadcast_maintenance(kick_bits::TLB, Some(&sharing.kick));
        sharing.monitor.end_translations();
        if let Some(jit) = &mut self.jit {
            jit.sharing = Some(sharing);
        }
    }

    /// Prepares native code for a run, before which the host may have changed
    /// the memory, the registers and the monitor.
    pub(super) fn begin_native_run(&mut self) {
        self.code.start_generation();
        self.reserved = true;
        if let Some(jit) = &mut self.jit {
            jit.cold = None;
            jit.update_sharing(&mut self.code);
        }
    }

    /// Forgets the addresses of RAM and the state of the monitor. The host is
    /// about to get the memory object and can change both.
    pub(super) fn forget_memory(&mut self) {
        self.code.start_generation();
        self.reserved = true;
        if let Some(jit) = &mut self.jit {
            jit.tlb.clear();
        }
    }
}

/// The time in which native code may use its pointers for stores to memory that
/// other processors also use, or that a new one can start to use. One of them
/// that needs all stores to a page reported waits for the end of the session or
/// for the next [`ArmMemory::take_store_revocation`], so the processor must not
/// wait for another one in the meantime.
///
/// [`ArmMemory::take_store_revocation`]: rax_model_arm::common::memory::ArmMemory::take_store_revocation
struct Session<'a> {
    cpu: &'a mut CortexMCpu,
    is_announced: bool,
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        if self.is_announced {
            self.cpu.memory.end_direct_stores();
        }
    }
}

impl Jit {
    fn begin_session<'a>(&mut self, cpu: &'a mut CortexMCpu) -> Session<'a> {
        if let Some(sharing) = &self.sharing
            && cpu.memory.begin_direct_stores(&sharing.kick)
        {
            self.tlb.write.clear();
        }
        Session {
            is_announced: self.sharing.is_some(),
            cpu,
        }
    }

    /// Runs the region at `index` and those that follow it.
    fn run(&mut self, cpu: &mut CortexMCpu, index: usize, limit: u64, mode: Mode) -> Native {
        let session = self.begin_session(cpu);
        self.run_regions(&mut *session.cpu, index, limit, mode)
    }

    fn run_regions(
        &mut self,
        cpu: &mut CortexMCpu,
        mut index: usize,
        limit: u64,
        mode: Mode,
    ) -> Native {
        let mut registers = self.registers.take().unwrap_or_else(Self::new_registers);
        registers::load(cpu, &mut registers, mode);
        let mut steps = 0;
        let (loc, thumb) = loop {
            let most = (limit - steps).min(LONGEST_RUN);
            let (retired, leave) = self.enter(cpu, index, &mut registers, most, false);
            steps += retired;
            self.take_page_report(&mut registers, cpu.insn_count);
            let (loc, thumb, ended) = match leave {
                Leave::Before {
                    loc,
                    fault,
                    decoded,
                } => {
                    registers::store(cpu, &registers, mode, loc, true);
                    self.registers = Some(registers);
                    self.cold = None;
                    let left = Left::Perform(decoded);
                    return Native::before_instruction(cpu, steps, fault, left);
                }
                Leave::After { loc, thumb, ended } => (loc, thumb, ended),
            };
            self.poll_requests(&mut cpu.code);
            if !thumb || steps == limit || ended {
                self.cold = None;
                break (loc, thumb);
            }
            let Some(following) = self.select(cpu, loc, mode, limit - steps) else {
                // The lookup counted this arrival.
                self.cold = Some(loc.pc);
                break (loc, thumb);
            };
            index = following;
            // The session began with this for the first region.
            if self.sharing.is_some() && cpu.memory.take_store_revocation() {
                self.tlb.write.clear();
            }
        };
        registers::store(cpu, &registers, mode, loc, thumb);
        self.registers = Some(registers);
        Native {
            steps,
            stop: None,
            left: None,
        }
    }

    /// Enters the region at `index`, from which native code can continue in
    /// others for at most `limit` instructions. To `verify` a region, it runs
    /// alone. Returns the instructions that retired, which the CPU has counted,
    /// and how native code ended.
    fn enter(
        &mut self,
        cpu: &mut CortexMCpu,
        index: usize,
        registers: &mut Aarch64GuestRegs,
        limit: u64,
        verify: bool,
    ) -> (u64, Leave) {
        let region = &self.regions[index];
        let direct_writes = self.direct_writes && !verify;
        registers.jump_table_ptr = if verify {
            no_links()
        } else {
            let (code, generation) = (region.linked_entry(), region.verified);
            self.links
                .insert(region.variant, region.entry, code, generation)
        };
        registers.read_tlb_ptr = if verify {
            no_pages()
        } else {
            self.tlb.read.address()
        };
        registers.write_tlb_ptr = if direct_writes {
            self.tlb.write.address()
        } else {
            no_pages()
        };
        let kick = self.sharing.as_ref().map(|sharing| &sharing.kick);
        registers.exit_request_ptr = match kick {
            Some(kick) => kick.bits_ptr() as u64,
            None => NO_REQUESTS.as_ptr() as u64,
        };
        // Native code compares signed numbers.
        registers.allow_retirement(
            limit.min(i64::MAX as u64),
            region.longest_path,
            kick.is_some_and(|kick| kick.is_pending()),
        );
        let mut context = Context {
            cpu,
            tlb: &mut self.tlb,
            direct_writes,
            verify,
            fault: None,
            reserved: false,
        };
        registers.ctx = &raw mut context as u64;
        // SAFETY: The helpers in `registers` take a `Context`. `context` has
        // pointers to the CPU and the tables, neither of which is used here
        // until native code returns. No region is dropped until then.
        unsafe { region.enter(registers) };
        let fault = context.fault;
        if context.reserved {
            registers.x[usize::from(SPECIAL)] |= 1 << special::RESERVED;
        }

        let mut retired = registers.retired_count;
        let leave = match Place::from_pc(registers.pc) {
            Place::After { loc, thumb, ended } => Leave::After { loc, thumb, ended },
            Place::Inside { region } => {
                let info = &self.regions[region].exits[&registers.pc];
                retired = retired.wrapping_add_signed(info.uncounted);
                registers.nzcv = u64::from(info.flags(registers));
                let fault = fault.filter(|fault| {
                    !(info.is_unpredictable_unaligned && matches!(fault, Fault::Unaligned { .. }))
                });
                // Native code does not write compiled code, so the instruction
                // is still what the compiler decoded.
                Leave::Before {
                    loc: info.loc,
                    fault,
                    decoded: info.decoded,
                }
            }
        };
        cpu.add_retired(retired);
        self.stats.native += retired;
        self.stats.entries += 1;
        self.stats.faults += u64::from(matches!(leave, Leave::Before { fault: Some(_), .. }));
        (retired, leave)
    }
}

#[cfg(test)]
pub(super) mod tests;
