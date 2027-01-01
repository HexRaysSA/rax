//! Finds, enters and leaves native code.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use rax_core::sync::kick::kick_bits;
use rax_model_riscv::{Insn, Priv, RiscVExit, Trap};
use rax_smir::abi::riscv::RvChainEntry;
use rax_smir::abi::riscv::registers::RiscVGuestRegs;
use rax_smir::optimize::OptLevel;

use super::cache::{RegionKey, SingleKey, region_of};
use super::context::JitContext;
use super::helpers::new_guest_registers;
use super::region::{Limits, Region, RegionCompiler};
use super::shared;
use super::source::CodeReader;
use super::tlb::PAGE_OFFSET;
use crate::cpu::RiscVCpu;
use crate::memory::{ACCESS_RULES, Access, Sv39};

/// Arrivals at a PC before the code there is compiled.
const HOT_THRESHOLD: u32 = 16;
/// The arrival at which a hart looks for code that another one compiled. Most
/// code that runs once is never looked up.
const SHARED_LOOKUP: u32 = 2;
/// Arrivals after which the hart has probably executed what usually follows.
const PROFILED_ARRIVALS: u32 = 4;
/// What an arrival counts that the control flow of the guest caused.
const ARRIVAL_WEIGHT: u32 = 8;
/// What an arrival counts between the end of a native burst, which its budget
/// determines, and the next region, unless a backward jump led there. This code
/// belongs to a region that the guest enters elsewhere, and any of its blocks
/// can be the last of a burst. A region that starts at such a block has loops
/// with several entries. The start of a loop makes a better region.
const RESUMPTION_WEIGHT: u32 = 0;
/// Instructions of a procedure that is compiled again for each of its callers.
const SMALL_PROCEDURE: usize = 32;
/// Instructions between two samples of the region that the hart runs.
const SAMPLE_INTERVAL: u64 = 1 << 13;
/// Instructions after which a jump out of a region ends a native burst, so that
/// samples are taken. The next burst starts at the target.
pub(super) const CHAINED_BURST: u64 = 1 << 16;
/// Instructions up to the next jump to another region after which the time for
/// these jumps justifies a larger region.
const SHORT_STAY: u64 = 1 << 9;
/// Longest native burst. It can end at any block of a region.
const MAX_BURST: u64 = 1 << 20;
/// Sequential instructions that the interpreter executes before the next one is
/// treated as an entry.
const SEQUENTIAL_LIMIT: u32 = 64;

/// What a lookup compiles when it finds no code.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Compiles {
    Nothing,
    /// All code that direct jumps and branches reach from the PC.
    Reachable,
    /// The part of it that the hart has executed, without larger procedures that
    /// it calls. They usually have regions of their own, which all their callers
    /// share.
    Executed,
    /// The part of it that the hart has executed.
    Hot,
}

impl Policy {
    /// What to compile at a PC that is known to be reached often.
    fn compiles(&self) -> Compiles {
        if self.eager {
            Compiles::Reachable
        } else {
            Compiles::Executed
        }
    }
}

/// How a synchronous exception is delivered.
pub(super) type Deliver = fn(&mut RiscVCpu, Trap, u64);

/// Conditions under which native code runs.
#[derive(Clone, Copy)]
pub(super) struct Policy {
    pub level: OptLevel,
    /// Compile at the first arrival.
    pub eager: bool,
    /// Compare every burst with the interpreter.
    pub verify: bool,
    /// Devices observe the retirement of the instruction that accesses them, so
    /// such instructions leave native code.
    pub defers_devices: bool,
    pub time: TimeSource,
    /// Continue in the guest's handler after a trap or an environment call that
    /// is not the embedder's.
    pub continues_in_handlers: bool,
    pub deliver: Deliver,
}

/// Where an instruction gets the value of `time` from.
#[derive(Clone, Copy)]
pub(super) enum TimeSource {
    /// The value that the embedder set in the hart.
    Hart,
    /// The memory computes it. `slice_start` is the retirement counter at the
    /// last instruction whose retirement is published.
    Memory { slice_start: u64 },
    /// It advances with retirement or with the host clock. The embedder
    /// publishes the earlier retirement before the instruction runs.
    Embedder,
}

/// Why native execution returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeOutcome {
    /// Execution can continue at the PC, natively or not.
    Boundary,
    /// The interpreter must execute the instruction at the PC.
    Interpret,
    /// An instruction left the hart: a delivered trap, `ecall`, `ebreak` or
    /// `wfi`.
    Exit(RiscVExit),
    /// The last instruction, at this address, accessed a device. Execution can
    /// continue at the PC when the embedder has sampled the inputs of the hart.
    Device(u64),
}

/// Result of one native burst.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeRun {
    /// Instructions started: the retired ones, and one that trapped or exited.
    pub consumed: u64,
    pub outcome: NativeOutcome,
}

impl NativeRun {
    pub(super) const INTERPRET: Self = Self {
        consumed: 0,
        outcome: NativeOutcome::Interpret,
    };
}

pub(super) fn jit_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RAX_NO_JIT").is_none())
}

pub(crate) fn verify_enabled() -> bool {
    static VERIFY: OnceLock<bool> = OnceLock::new();
    *VERIFY.get_or_init(|| std::env::var_os("RAX_JIT_VERIFY").is_some())
}

fn hot_threshold() -> u32 {
    static THRESHOLD: OnceLock<u32> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        std::env::var("RAX_RV_JIT_HOT_THRESHOLD")
            .ok()
            .and_then(|value| value.parse().ok())
            .filter(|&value| value != 0)
            .unwrap_or(HOT_THRESHOLD)
    })
}

/// Where a burst starts and what it may do.
struct Entry {
    region: *const Region,
    budget: u64,
    /// Whether exits may continue in other regions.
    chained: bool,
    fast_tlb: bool,
}

impl RiscVCpu {
    fn fetch_space(&self) -> Option<Sv39> {
        self.active_translation(Access::Fetch)
            .map(Sv39::fetch_identity)
    }

    /// The chain context in which the hart fetches instructions.
    pub(super) fn fetch_context(&mut self) -> u64 {
        let Some(space) = self.fetch_space() else {
            return self.jit.spaces.untranslated_context();
        };
        let entry = self
            .jit
            .address_space(space.satp(), self.mstatus & ACCESS_RULES);
        let fields = match space.privilege() {
            Priv::User => entry.user,
            _ => entry.supervisor,
        };
        fields.chain_context
    }

    /// Account for code and address space changes since the last burst.
    fn synchronize_code(&mut self) {
        let notified = self
            .kick
            .take(kick_bits::SMC | kick_bits::TLB | kick_bits::STORES);
        if self.mem.take_store_revocation() {
            self.jit.tlbs.flush_writes();
        }
        if notified & kick_bits::TLB != 0 {
            self.jit.invalidate_translations();
        }
        if notified & kick_bits::SMC != 0 {
            self.jit.invalidate_code();
        }
        let epoch = self.mem.code_epoch();
        if epoch != self.jit.code_epoch {
            self.jit.code_epoch = epoch;
            self.jit.invalidate_code();
            // Direct store pointers may have become invalid as well.
            self.jit.tlbs.flush();
        }
        self.jit.look_at_distances(self.instret);
        self.jit.look_at_page_changes(self.instret);
        for host in self.jit.take_released() {
            self.mem.unwatch_code_page(host as *const u8);
        }
    }

    /// Have native code compared with memory before it runs again, as FENCE.I
    /// requires it, unless nobody has written to its pages since the last time.
    pub(crate) fn fence_native_code(&mut self) {
        let known = self.jit.code_epoch;
        let is_written = |counter: &AtomicU64| counter.load(Ordering::SeqCst) != known;
        if self.jit.has_unwatched_code() || self.mem.code_epoch_counter().is_none_or(is_written) {
            self.jit.invalidate_code();
        }
    }

    /// Find current native code for the PC, compiling it when it is hot.
    fn find_region(&mut self, policy: &Policy) -> Option<*const Region> {
        let pc = self.pc;
        let context = self.fetch_context();
        if let Some(region) = self.jit.chained(pc, context) {
            // SAFETY: Entries of the chain table refer to regions in the cache.
            let found = unsafe { &*region };
            let has_level = found.code.variant.level == policy.level;
            if policy.eager && !has_level || found.is_unsuitable(self.vtype) {
                return self.enter_region_map(policy, context, policy.compiles());
            }
            self.jit.stats.cache_hits += 1;
            return Some(region);
        }
        let mut compiles = policy.compiles();
        if !policy.eager && !self.jit.was_chained(pc, context) {
            let sequential = self
                .jit
                .declined
                .is_some_and(|declined| matches!(pc.wrapping_sub(declined), 2 | 4));
            if sequential && self.jit.skipped < SEQUENTIAL_LIMIT {
                self.jit.skipped += 1;
                return None;
            }
            self.jit.skipped = 0;
            if !self.jit.has_region(pc) {
                let jumps_back = self.jit.declined.is_some_and(|declined| pc <= declined);
                let weight = if self.jit.resumes && !jumps_back {
                    RESUMPTION_WEIGHT
                } else {
                    ARRIVAL_WEIGHT
                };
                let total = self.jit.arrive(pc, weight);
                self.jit.arrivals.add(pc, &self.x);
                let reaches = |arrivals: u32| total >= arrivals.saturating_mul(ARRIVAL_WEIGHT);
                compiles = if reaches(hot_threshold().max(PROFILED_ARRIVALS)) {
                    Compiles::Executed
                } else if reaches(hot_threshold()) || self.jit.is_empty() {
                    Compiles::Reachable
                } else if reaches(SHARED_LOOKUP) && total - weight < SHARED_LOOKUP * ARRIVAL_WEIGHT
                {
                    Compiles::Nothing
                } else {
                    return None;
                };
            }
        }
        self.enter_region_map(policy, context, compiles)
    }

    /// Look the PC up among all regions of the hart and the code of other
    /// harts. Without either, compile the code there as `compiles` says.
    fn enter_region_map(
        &mut self,
        policy: &Policy,
        context: u64,
        compiles: Compiles,
    ) -> Option<*const Region> {
        let pc = self.pc;
        let space = self.fetch_space();
        let mut reader = CodeReader::new(self.mem.as_ref(), space).stopping_at(self.jit.stops());
        let physical = reader.physical(pc)?;
        let key = RegionKey::new(pc, physical, policy.level);
        let mut replaced = None;
        if let Some(region) = self.jit.region(&key) {
            let generation = self.jit.code_generation;
            let compare = region.compared.get() != generation;
            let current = region.is_current(&mut reader, compare);
            let unsuitable = region.is_unsuitable(self.vtype);
            if current && !unsuitable {
                region.compared.set(generation);
                self.jit.stats.cache_hits += 1;
                let pages = reader.translated_pages();
                return self.jit.chain(&key, context, pages).map(region_of);
            }
            replaced = self.jit.remove(&key).filter(|_| current);
        }
        // Only a region that is entered often becomes unsuitable.
        let compiles = if replaced.is_some() && !policy.eager {
            Compiles::Hot
        } else {
            compiles
        };
        let mut limits = Limits {
            executed: Some(&self.jit.executed),
            provisional: !policy.eager && compiles != Compiles::Hot,
            ..Limits::REGION
        };
        match compiles {
            Compiles::Reachable => limits.executed = None,
            Compiles::Nothing | Compiles::Executed => limits.procedure = SMALL_PROCEDURE,
            Compiles::Hot if replaced.as_deref().is_some_and(Region::is_left_often) => {
                limits.instructions = Limits::JOINED_INSTRUCTIONS;
            }
            Compiles::Hot => {}
        }

        let translates = self.supplies_sv39();
        let mut compiler = self
            .jit
            .compiler
            .take()
            .filter(|compiler| compiler.matches(&self.cfg, translates))
            .unwrap_or_else(|| RegionCompiler::new(self.cfg, translates));
        compiler.set_entry_vtype(self.vtype, replaced.as_deref());
        // On x86-64 hosts, the comparisons cost more than the early addresses gain.
        // That was measured below Rosetta only.
        let expects_distances = cfg!(target_arch = "aarch64") && self.jit.distances.are_used();
        compiler.set_expected_distances(expects_distances);
        // Stops are particular to a hart.
        let shares = self.jit.stops().is_empty();
        let mut code = None;
        if shares {
            let variant = compiler.variant(policy.level, limits);
            code = shared::find(&variant, &compiler.scattered.known(), &mut reader, pc);
        }
        if code.is_none() && compiles != Compiles::Nothing {
            compiler.set_moving_registers(self.jit.arrivals.take_moving(pc));
            self.jit.stats.compilations += 1;
            code = compiler
                .compile(&mut reader, pc, policy.level, limits)
                .map(Arc::new);
            if let (true, Some(code)) = (shares, &code) {
                shared::publish(code);
            }
        }
        let specializations = compiler.specializations();
        self.jit.compiler = Some(compiler);
        let Some(code) = code else {
            if compiles != Compiles::Nothing {
                self.jit.cool(pc);
            }
            return None;
        };
        self.jit.stats.cache_misses += 1;
        let physical = code.source.locate(&mut reader)?;
        let region = Region::new(code, physical, specializations);
        self.publish_region(key, region, space, context)
    }

    /// Find the region at `pc` for native code that is leaving another one, and
    /// record it in the chain table for `context`, the current one. Returns the
    /// address of the entry. Regions stay as they are while native code runs, so
    /// one that must be compiled or replaced returns to the runtime.
    pub(super) fn resolve_chain(
        &mut self,
        pc: u64,
        vtype: u64,
        context: u64,
        level: OptLevel,
    ) -> Option<u64> {
        let changed = self.kick.peek() != 0 || self.mem.code_epoch() != self.jit.code_epoch;
        if changed || !self.jit.has_region(pc) {
            return None;
        }
        let space = self.fetch_space();
        let mut reader = CodeReader::new(self.mem.as_ref(), space);
        let physical = reader.physical(pc)?;
        let key = RegionKey::new(pc, physical, level);
        let region = self.jit.region(&key)?;
        let generation = self.jit.code_generation;
        let compare = region.compared.get() != generation;
        if region.is_unsuitable(vtype) || !region.is_current(&mut reader, compare) {
            return None;
        }
        region.compared.set(generation);
        self.jit.stats.cache_hits += 1;
        let pages = reader.translated_pages();
        let entry: *const RvChainEntry = self.jit.chain(&key, context, pages)?;
        Some(entry as usize as u64)
    }

    /// Watch the pages of a new region and make it available.
    fn publish_region(
        &mut self,
        key: RegionKey,
        region: Box<Region>,
        space: Option<Sv39>,
        context: u64,
    ) -> Option<*const Region> {
        let mut context = context;
        if self.jit.is_full() {
            self.jit.drop_regions();
            context = self.fetch_context();
        }
        let mut watched = Vec::new();
        for (run, &physical) in region.code.source.runs.iter().zip(&region.physical) {
            if self.jit.add_code(physical, run.bytes.len()) {
                let host = CodeReader::new(self.mem.as_ref(), space).host_page(run.address);
                watched.push((physical & !PAGE_OFFSET, host));
            }
        }
        if !watched.is_empty() {
            // Stores to these pages must reach `replays_code_store` from now on.
            self.jit.tlbs.flush_writes();
        }
        for (page, host) in watched {
            if !host.is_null() {
                self.mem.watch_code_page(host);
            }
            self.jit.set_watched(page, host as usize);
        }
        // Another hart can have written the code before the watch.
        let mut reader = CodeReader::new(self.mem.as_ref(), space);
        if !region.is_current(&mut reader, true) {
            return None;
        }
        region.compared.set(self.jit.code_generation);
        // The hart will not interpret this code before it compiles regions that
        // overlap it.
        for pc in region.code.instructions() {
            self.jit.executed.insert(pc);
        }
        self.jit.insert(key, region);
        let pages = reader.translated_pages();
        self.jit.chain(&key, context, pages).map(region_of)
    }

    /// Run `session` while the hart may use store pointers. Other harts can
    /// wait for it, so it must not wait for them.
    pub(super) fn with_direct_stores<R>(&mut self, session: impl FnOnce(&mut Self) -> R) -> R {
        struct Session<'a>(&'a mut RiscVCpu);

        impl Drop for Session<'_> {
            fn drop(&mut self) {
                self.0.mem.end_direct_stores();
            }
        }

        if self.mem.begin_direct_stores(&self.kick) {
            self.jit.tlbs.flush_writes();
        }
        let guard = Session(self);
        session(&mut *guard.0)
    }

    /// Run native code from the PC for at most `budget` instructions. The
    /// caller has taken pending interrupts.
    pub(super) fn run_native(&mut self, budget: u64, policy: &Policy) -> NativeRun {
        self.jit.left = None;
        self.synchronize_code();
        let Some(region) = self.find_region(policy) else {
            self.jit.declined = Some(self.pc);
            self.jit.executed.insert(self.pc);
            return NativeRun::INTERPRET;
        };
        // SAFETY: The cache owns the region and is not changed until the entry.
        if unsafe { &*region }.code.entry_instructions > budget {
            self.jit.declined = None;
            return NativeRun::INTERPRET;
        }
        self.jit.declined = None;
        if policy.verify && !self.mem.shared_with_harts() {
            return self.run_verified(region, budget, policy);
        }
        let entry = Entry {
            region,
            budget: if policy.eager {
                budget
            } else {
                budget.min(MAX_BURST)
            },
            chained: true,
            fast_tlb: true,
        };
        self.enter_native(&entry, policy, None).0
    }

    /// Note which region native code ended in after `retired` instructions, and
    /// whether it `departs` for another one after a short stay.
    pub(super) fn sample_region(&mut self, region: &Region, retired: u64, departs: bool) {
        self.jit.unsampled = self.jit.unsampled.saturating_add(retired);
        if self.jit.unsampled < SAMPLE_INTERVAL {
            return;
        }
        self.jit.unsampled = 0;
        region.sample(departs);
        if region.is_unsuitable(self.vtype) {
            self.jit.unchain(region.code.entry_pc, region);
        }
    }

    /// [`run_native`](Self::run_native), continued behind instructions that
    /// native code leaves to the runtime, and in the handlers of traps and
    /// environment calls as far as `policy` lets the hart enter them itself.
    pub(super) fn run_handlers(&mut self, budget: u64, policy: &Policy) -> NativeRun {
        let mut consumed = 0;
        loop {
            let mut run = self.run_native(budget - consumed, policy);
            consumed += run.consumed;
            let mut has_passed = false;
            let mut ends_slice = false;
            if let Some(insn) = self.jit.left.take()
                && consumed < budget
            {
                run.outcome = match self.step_left(&insn, policy) {
                    Some(step) => {
                        consumed += 1;
                        has_passed = step.outcome == NativeOutcome::Boundary;
                        ends_slice = step.ends_slice;
                        step.outcome
                    }
                    // The embedder acts first and then tries again.
                    None if consumed != 0 => NativeOutcome::Boundary,
                    None => NativeOutcome::Interpret,
                };
            }
            let goes_on = match run.outcome {
                // The trap is delivered already.
                NativeOutcome::Exit(RiscVExit::Trap(_)) => {
                    policy.continues_in_handlers && !ends_slice
                }
                NativeOutcome::Exit(RiscVExit::Ecall) => self.enters_call_handler(policy),
                NativeOutcome::Boundary => has_passed,
                NativeOutcome::Interpret | NativeOutcome::Exit(_) | NativeOutcome::Device(_) => {
                    false
                }
            };
            if !goes_on {
                return NativeRun { consumed, ..run };
            }
            if run.outcome == NativeOutcome::Exit(RiscVExit::Ecall) {
                self.deliver_ecall_trap();
            }
            let must_return = consumed == budget
                || self.kick.peek() != 0
                || self.deliverable_interrupt().is_some();
            if must_return {
                return NativeRun {
                    consumed,
                    outcome: NativeOutcome::Boundary,
                };
            }
        }
    }

    /// Whether the hart delivers the environment call at the PC itself.
    fn enters_call_handler(&self, policy: &Policy) -> bool {
        policy.continues_in_handlers && self.has_call_handler()
    }

    /// Whether environment calls of the current privilege enter a guest handler.
    /// Supervisor calls are the embedder's while `mtvec` is zero.
    pub(super) fn has_call_handler(&self) -> bool {
        self.priv_ != Priv::Supervisor || self.mtvec != 0
    }

    /// Execute from `region`'s entry and import the resulting state. The second
    /// result is the undo log when `undo` was given.
    fn enter_native(
        &mut self,
        entry: &Entry,
        policy: &Policy,
        undo: Option<Vec<super::context::Overwritten>>,
    ) -> (NativeRun, Option<Vec<super::context::Overwritten>>) {
        let mut state = self
            .jit
            .registers
            .take()
            .unwrap_or_else(new_guest_registers);
        self.export_state(&mut state);
        state.retired_count = 0;
        state.retirement_budget = entry.budget;
        state.chain_budget = if policy.eager {
            u64::MAX
        } else {
            CHAINED_BURST
        };
        state.loop_budget = u64::MAX;
        state.exit_reason = RiscVGuestRegs::EXIT_RETURN;
        state.exit_request_ptr = self.kick.bits_ptr() as usize as u64;
        state.chain_table_ptr = if entry.chained {
            self.jit.chain_table()
        } else {
            0
        };
        state.region_token = entry.region as usize as u64;
        state.jump_pc = RiscVGuestRegs::NO_JUMP;
        let (base_cycle, instret) = (self.cycle, self.instret);
        let mut context = JitContext {
            cpu: self,
            state: &raw mut *state,
            data: None,
            fast_tlb: entry.fast_tlb,
            level: policy.level,
            time: policy.time,
            continues_in_handlers: policy.continues_in_handlers,
            deliver: policy.deliver,
            base_cycle,
            fault: None,
            exit: None,
            replay: false,
            ends_slice: false,
            callouts: 0,
            undo,
        };
        context.publish_translation();
        context.publish_reservation();
        context.publish_counters(instret);
        if policy.defers_devices {
            context.cpu().mem.defer_device_access(true);
        }
        state.ctx = &raw mut context as usize as u64;
        // SAFETY: The region was found in the cache, which keeps every region
        // until native code has returned. `context` and `state` stay live, and
        // neither `self` nor `context` is used here during the call.
        unsafe {
            let code = &(*entry.region).code;
            code.executable().run_riscv(code.entry_offset(), &mut state);
        }
        context.state = &raw mut *state;
        context.settle_reservation();
        if policy.defers_devices {
            self.mem.defer_device_access(false);
        }
        self.jit.stats.native_executions += 1;
        self.jit.stats.interpreter_fallbacks += context.callouts;
        self.jit.stats.runtime_instructions += context.callouts;
        // SAFETY: Native code stores only tokens of regions in the cache, which
        // still owns them.
        let last = unsafe { &*(state.region_token as usize as *const Region) };
        // The burst can end at a jump to another region from `chain_budget` on,
        // a count that does not depend on the code. The distance to the jump
        // then shows how long the hart stays in a region.
        let departs = state.exit_reason == RiscVGuestRegs::EXIT_RETURN
            && (state.retired_count.checked_sub(state.chain_budget))
                .is_some_and(|since| since < SHORT_STAY);
        self.sample_region(last, state.retired_count, departs);
        self.jit.resumes = state.exit_reason == RiscVGuestRegs::EXIT_BUDGET;
        if state.jump_pc != RiscVGuestRegs::NO_JUMP {
            self.jit
                .executed
                .observe_exit(state.jump_pc, state.jump_target);
        }

        let run = self.finish_native(&state, &context, policy.deliver);
        state.ctx = 0;
        self.jit.registers = Some(state);
        (run, context.undo.take())
    }

    /// Import the state of a finished burst and complete its last instruction.
    fn finish_native(
        &mut self,
        state: &RiscVGuestRegs,
        context: &JitContext,
        deliver: Deliver,
    ) -> NativeRun {
        self.import_state(state);
        // Generated code counts instructions that entered a handler as well.
        let mut consumed = state.retired_count;
        if state.exit_reason != RiscVGuestRegs::EXIT_TRAP {
            self.account_native(context, consumed, consumed);
            let outcome = match context.exit {
                Some(exit) => NativeOutcome::Exit(exit),
                None if consumed == 0 => NativeOutcome::Interpret,
                None => NativeOutcome::Boundary,
            };
            return NativeRun { consumed, outcome };
        }

        let pc = self.pc;
        // SAFETY: Native code stores only tokens of regions in the cache, which
        // still owns them.
        let region = unsafe { &*(state.region_token as usize as *const Region) };
        let position = region.code.position(pc);
        debug_assert!(position.is_some(), "native exit at an unknown PC {pc:#x}");
        consumed += position.map_or(0, |position| u64::from(position.preceding));
        if context.ends_slice
            && let Some(position) = position
        {
            // The store is complete.
            self.pc = pc.wrapping_add(u64::from(position.length)) & self.xmask();
            self.account_native(context, consumed + 1, consumed + 1);
            return NativeRun {
                consumed: consumed + 1,
                outcome: NativeOutcome::Device(pc),
            };
        }
        let replay_faults = position.is_none_or(|position| position.replay_faults);
        let raised = match (context.exit, context.fault) {
            _ if context.replay => None,
            (Some(exit), _) => Some(exit),
            (None, Some(trap)) if !replay_faults => Some(RiscVExit::Trap(trap)),
            _ => None,
        };
        let Some(exit) = raised else {
            if pc == region.code.entry_pc && context.fault.is_none() && !context.replay {
                region.refuse(self.vtype);
                if region.is_unsuitable(self.vtype) {
                    self.jit.unchain(pc, region);
                }
            }
            self.jit.left = region.code.memory_access(pc);
            self.account_native(context, consumed, consumed);
            return NativeRun {
                consumed,
                outcome: NativeOutcome::Interpret,
            };
        };
        self.account_native(context, consumed + 1, consumed);
        if let RiscVExit::Trap(trap) = exit {
            deliver(self, trap, pc);
        }
        NativeRun {
            consumed: consumed + 1,
            outcome: NativeOutcome::Exit(exit),
        }
    }

    /// Update the counters after `started` instructions, of which the ones
    /// after the first `completed` and the ones that entered a handler did not
    /// retire.
    fn account_native(&mut self, context: &JitContext, started: u64, completed: u64) {
        self.cycle = context.base_cycle.wrapping_add(started);
        self.instret = context.instret(completed);
    }

    /// Run the region alone for one bounded pass whose stores can be undone.
    pub(super) fn run_logged(
        &mut self,
        region: *const Region,
        budget: u64,
        policy: &Policy,
    ) -> (NativeRun, Vec<super::context::Overwritten>) {
        let entry = Entry {
            region,
            budget,
            chained: false,
            fast_tlb: false,
        };
        let (run, undo) = self.enter_native(&entry, policy, Some(Vec::new()));
        (run, undo.unwrap_or_default())
    }

    /// Execute one instruction with the interpreter. The caller has taken
    /// pending interrupts.
    pub(super) fn interpret(&mut self, deliver: Deliver) -> RiscVExit {
        let pc = self.pc;
        match self.fetch_instruction(pc) {
            Ok(insn) => self.interpret_decoded(&insn, deliver),
            Err(trap) => {
                deliver(self, trap, pc);
                RiscVExit::Trap(trap)
            }
        }
    }

    /// Execute `insn`, the instruction at the PC, for native code that has left
    /// before it.
    pub(super) fn perform(&mut self, insn: &Insn, deliver: Deliver) -> RiscVExit {
        self.jit.stats.runtime_instructions += 1;
        self.interpret_decoded(insn, deliver)
    }

    fn interpret_decoded(&mut self, insn: &Insn, deliver: Deliver) -> RiscVExit {
        let pc = self.pc;
        self.jit.stats.interpreter_fallbacks += 1;
        self.cycle = self.cycle.wrapping_add(1);
        match self.execute(insn, pc) {
            Ok(exit) => {
                self.account_retired_exit(exit);
                exit
            }
            Err(trap) => {
                deliver(self, trap, pc);
                RiscVExit::Trap(trap)
            }
        }
    }

    /// Execute one instruction in native code when it has any.
    pub(super) fn step_native(&mut self, level: OptLevel) -> RiscVExit {
        let deliver: Deliver = Self::deliver_trap;
        if self.take_pending_interrupt() {
            return RiscVExit::Continue;
        }
        let pc = self.pc;
        let insn = match self.fetch_instruction(pc) {
            Ok(insn) => insn,
            Err(trap) => {
                deliver(self, trap, pc);
                return RiscVExit::Trap(trap);
            }
        };
        let key = SingleKey::new(pc, &insn, level);
        let known = self.jit.singles.get(&key).map(Option::as_deref);
        let replaced = known
            .flatten()
            .filter(|region| region.is_unsuitable(self.vtype));
        if known.is_some() && replaced.is_none() {
            self.jit.stats.cache_hits += 1;
        } else {
            self.jit.stats.cache_misses += 1;
            self.jit.stats.compilations += 1;
            let mut compiler = RegionCompiler::new(self.cfg, self.supplies_sv39());
            compiler.set_entry_vtype(self.vtype, replaced);
            let code = compiler.compile_single(pc, insn, level);
            let region =
                code.map(|code| Region::new(Arc::new(code), [].into(), compiler.specializations()));
            self.jit.insert_single(key, region);
        }
        let region = match self.jit.singles.get(&key) {
            Some(Some(region)) => &raw const **region,
            _ => return self.interpret_decoded(&insn, deliver),
        };
        let policy = Policy {
            level,
            eager: true,
            verify: false,
            defers_devices: false,
            time: TimeSource::Hart,
            continues_in_handlers: false,
            deliver,
        };
        let entry = Entry {
            region,
            budget: 1,
            chained: false,
            fast_tlb: false,
        };
        match self.enter_native(&entry, &policy, None).0.outcome {
            NativeOutcome::Boundary | NativeOutcome::Device(_) => RiscVExit::Continue,
            NativeOutcome::Exit(exit) => exit,
            NativeOutcome::Interpret => self.interpret_decoded(&insn, deliver),
        }
    }

    /// Run up to `budget` steps, each one an instruction or an interrupt entry,
    /// until one of them exits or the host asks the hart to return. The run
    /// also ends in front of each stop, except for the first instruction.
    pub(super) fn run_regions(&mut self, budget: u64, policy: &Policy) -> RiscVExit {
        self.with_direct_stores(|hart| hart.run_steps(budget, policy))
    }

    fn run_steps(&mut self, budget: u64, policy: &Policy) -> RiscVExit {
        let mut remaining = budget;
        while remaining != 0 {
            let requested = self.kick.peek() & !kick_bits::RUN_NOTIFICATIONS != 0;
            if remaining != budget && (requested || self.jit.stops_at(self.pc)) {
                break;
            }
            if self.take_pending_interrupt() {
                remaining -= 1;
                continue;
            }
            let run = self.run_native(remaining, policy);
            remaining -= run.consumed;
            match run.outcome {
                NativeOutcome::Boundary | NativeOutcome::Device(_) => continue,
                NativeOutcome::Exit(exit) => return exit,
                NativeOutcome::Interpret if remaining == 0 => break,
                NativeOutcome::Interpret => {}
            }
            let exit = match self.jit.left.take() {
                Some(insn) => self.perform(&insn, policy.deliver),
                None => self.interpret(policy.deliver),
            };
            remaining -= 1;
            if exit != RiscVExit::Continue {
                return exit;
            }
        }
        RiscVExit::Continue
    }
}
