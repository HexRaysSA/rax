//! The run loop and the service entry of native regions.

use super::cache::{Cache, Entry, RegionRecord, Site, page_of};
use super::config::NoMemory;
use super::discover::{KnownCode, SITE_CAPACITY, discover};
use super::transfer::{HostPages, Transfer, is_plain};
use super::verify::Trial;
use super::views::WatchedPage;
use super::{
    CodeChanges, PAGE_SIZE, RegionEnv, RegionStats, RunExit, StaleAddresses, Step, system,
};
use crate::aarch32::cpu::{Armv7Cpu, Psr};
use crate::aarch32::execute::instructions::{ExecResult, Executor};
use rax_model_arm::common::vfp::Fpscr;
use rax_smir::abi::aarch32::region::{
    A32_SERVICE_CONTINUE, A32_SERVICE_EXIT, A32_SERVICE_JUMP, A32_SERVICE_RETRY, A32_SITE_FIND,
    A32_TLB_ENTRIES, A32EnterFn, A32NativeState, A32TlbEntry, A32TranslationTable,
};
use rax_smir::lower::cross::arm::aarch32::region::decode::synchronizes_core_registers;
use rax_smir::lower::cross::arm::aarch32::region::op::Exclusive;
use rax_smir::lower::cross::arm::aarch32::region::{
    RuntimeCode, STATUS_A, STATUS_F, STATUS_I, ServiceKind, ServiceSite, compile, compile_runtime,
    host_supported,
};
use rax_smir::runtime::executable_memory::ExecutableMemory;
use std::collections::HashMap;
use std::sync::OnceLock;

/// Entries of an address before a region is compiled there.
const DEFAULT_THRESHOLD: u32 = 8;
/// Remaining budget below which the interpreter does not look for native
/// code after each instruction.
const NATIVE_BUDGET: i32 = 32;
/// Instructions after which native code leaves when other CPUs share the
/// memory. They can wait for that.
const SHARED_BUDGET: i32 = 4096;
/// Instructions after which native code leaves in any case, because another
/// thread can want the run to end.
const LONGEST_BUDGET: i32 = 1 << 16;

/// CPSR bits that the region state keeps in other fields: NZCVQ, IT and GE.
const SEPARATE_STATUS: u32 = 0xfe0f_fc00;

/// The entry, exit and service code, which all CPUs share.
struct SharedRuntime {
    memory: ExecutableMemory,
    code: RuntimeCode,
}

fn shared_runtime() -> Option<&'static SharedRuntime> {
    static RUNTIME: OnceLock<Option<SharedRuntime>> = OnceLock::new();
    RUNTIME
        .get_or_init(|| {
            if !host_supported() {
                return None;
            }
            let code = compile_runtime();
            let memory = ExecutableMemory::new(&code.code).ok()?;
            Some(SharedRuntime { memory, code })
        })
        .as_ref()
}

/// The state block that emitted code works on.
struct NativeState(Box<A32NativeState>);

// SAFETY: the pointers in the state are set by `RegionJit::enter` from
// values that outlive the native call and are not used after it, so between
// runs the block is plain data that can move to another thread with its CPU.
unsafe impl Send for NativeState {}
// SAFETY: a shared reference to `NativeState` gives no access to the block.
unsafe impl Sync for NativeState {}

/// Compiles and runs regions for one CPU.
pub struct RegionJit {
    enabled: bool,
    verify: bool,
    threshold: u32,
    cache: Cache,
    state: NativeState,
    /// A table without translations. It takes the place of the tables that
    /// an open reservation closes.
    no_writes: Box<A32TranslationTable>,
}

impl std::fmt::Debug for RegionJit {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RegionJit")
            .field("enabled", &self.enabled)
            .field("regions", &self.cache.len())
            .field("stats", &self.cache.stats)
            .finish_non_exhaustive()
    }
}

impl Default for RegionJit {
    fn default() -> Self {
        Self::new()
    }
}

impl RegionJit {
    /// Native execution as `RAX_NO_JIT`, `RAX_JIT_VERIFY` and
    /// `RAX_A32_JIT_HOT_THRESHOLD` select it.
    pub fn new() -> Self {
        static OPTIONS: OnceLock<(bool, bool, u32)> = OnceLock::new();
        let (enabled, verify, threshold) = *OPTIONS.get_or_init(|| {
            let threshold = std::env::var("RAX_A32_JIT_HOT_THRESHOLD")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(DEFAULT_THRESHOLD);
            (
                std::env::var_os("RAX_NO_JIT").is_none(),
                std::env::var_os("RAX_JIT_VERIFY").is_some(),
                threshold,
            )
        });
        RegionJit {
            enabled,
            verify,
            threshold,
            cache: Cache::default(),
            state: NativeState(Box::default()),
            no_writes: Box::new(A32TranslationTable {
                entries: [A32TlbEntry::EMPTY; A32_TLB_ENTRIES],
            }),
        }
    }

    /// Whether this build can run native code on this host.
    pub fn supported() -> bool {
        shared_runtime().is_some()
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Selects native execution or interpretation. Disabling drops all
    /// compiled code.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.clear();
        }
    }

    /// Sets how often an address is entered before it is compiled.
    pub fn set_threshold(&mut self, entries: u32) {
        self.threshold = entries;
    }

    /// Selects the comparison of native code with the interpreter, as
    /// `RAX_JIT_VERIFY` does.
    pub fn set_verify(&mut self, verify: bool) {
        self.verify = verify;
    }

    /// Compiles the code for a host without optional instructions. The cache is
    /// empty.
    #[cfg(test)]
    pub(super) fn set_baseline_host(&mut self) {
        self.cache.baseline_host = true;
    }

    /// Compiled regions in the cache.
    pub fn regions(&self) -> usize {
        self.cache.len()
    }

    pub fn stats(&self) -> RegionStats {
        self.cache.stats
    }

    /// Drops all regions and translations.
    pub fn clear(&mut self) {
        self.cache.clear();
        self.cache.bury();
    }

    /// Drops the regions that contain `address`, which
    /// [`RegionEnv::is_hooked`] reports from now on.
    pub fn exclude(&mut self, address: u32) {
        self.cache.remove_at(address);
    }

    /// Drops the host addresses obtained from [`RegionEnv::ram_page`].
    pub fn flush_data(&mut self) {
        self.cache.drop_stale(StaleAddresses::All);
    }

    /// Drops all that was learned about the guest's address space: the host
    /// addresses of data and the identities of code pages.
    pub fn flush_translations(&mut self) {
        self.cache.drop_stale(StaleAddresses::Translations);
    }

    /// Runs at most `budget` instructions, natively where that is possible.
    pub fn run<E: RegionEnv>(&mut self, env: &mut E, budget: u32) -> RunExit {
        let mut remaining = budget.min(i32::MAX as u32) as i32;
        self.cache.bury();
        while remaining > 0 {
            let step = match self.prepare(env) {
                Some(entry) if entry.budget as i32 <= remaining => {
                    self.enter(env, entry, &mut remaining)
                }
                _ => self.interpret(env, &mut remaining),
            };
            match step {
                Step::Continue if env.is_interrupted() => return RunExit::Stop,
                Step::Continue => {}
                Step::Resync => return RunExit::Resync,
                Step::Stop => return RunExit::Stop,
            }
        }
        RunExit::Budget
    }

    /// Finds or compiles the block at the PC.
    fn prepare<E: RegionEnv>(&mut self, env: &mut E) -> Option<Entry> {
        if !self.enabled || !Self::supported() {
            return None;
        }
        apply_code_changes(&mut self.cache, env);
        let target = native_target(env.cpu())?;
        let context = self.cache.select(env);
        let found = self.cache.find(target, env);
        self.follow_tracking(env);
        if found.is_some() {
            return found;
        }
        let threshold = if self.cache.len() == 0 {
            1
        } else {
            self.threshold
        };
        if !self.cache.contexts[context].heat(target, threshold) {
            return None;
        }
        let view = self.cache.views.current_mut();
        let key = view.code(page_of(target), env)?;
        if !self.compile(env, context, target, key) {
            return None;
        }
        self.cache.find(target, env)
    }

    /// Compiles the region at `target`, whose page has the `key`, and tells
    /// whether it is in the cache.
    fn compile<E: RegionEnv>(
        &mut self,
        env: &mut E,
        context: usize,
        target: u32,
        key: u64,
    ) -> bool {
        let thumb = target & 1 != 0;
        let pc = target & !1;
        let page_mask = !(PAGE_SIZE as u32 - 1);
        let context_record = &self.cache.contexts[context];
        let unpairable = &self.cache.unpairable;
        let config = context_record.config;
        let known = KnownCode {
            is_compiled: |address| {
                address & page_mask == pc & page_mask
                    && context_record.contains(address | u32::from(thumb), key)
            },
            is_unpairable: |address| unpairable.contains(&(address | u32::from(thumb))),
        };
        let discovery = discover(env, &config, pc, thumb, known);
        // A region that only hands its one instruction to the interpreter
        // gains nothing.
        let Some(discovery) = discovery.filter(|discovery| !discovery.is_lone_exit()) else {
            self.cache.contexts[context].cannot_compile(target);
            return false;
        };

        let Some(slot) = self.cache.reserve() else {
            self.cache.clear();
            self.follow_tracking(env);
            return false;
        };
        let site_base = (slot * SITE_CAPACITY) as u32;
        let compiled = compile(&discovery.region, &config, site_base);
        let Ok(code) = ExecutableMemory::new(&compiled.code) else {
            self.cache.release(slot);
            self.cache.contexts[context].cannot_compile(target);
            return false;
        };

        let blocks = discovery
            .region
            .blocks
            .iter()
            .zip(compiled.blocks.iter().zip(&compiled.budgets))
            .map(|(block, (&offset, &budget))| (block.pc | u32::from(thumb), offset, budget))
            .collect();
        let instructions: HashMap<_, _> = discovery
            .region
            .blocks
            .iter()
            .flat_map(|block| &block.insns)
            .map(|insn| (insn.pc, insn.it))
            .zip(discovery.decoded)
            .collect();
        let sites = compiled
            .sites
            .iter()
            .map(|&site| {
                let decoded = instructions.get(&(site.pc, site.it)).cloned().flatten();
                Site { site, decoded }
            })
            .collect();
        self.cache.insert(
            slot,
            RegionRecord {
                context,
                code,
                code_size: compiled.code.len(),
                blocks,
                sites,
                sources: discovery.sources,
            },
        );
        self.follow_tracking(env);
        // Nobody reported a store between the first reading of the code and
        // the start of its tracking.
        let is_current = self
            .cache
            .confirm(slot, |page, bytes| env.code_page(page, bytes));
        if !is_current {
            self.follow_tracking(env);
        }
        is_current
    }

    /// Tells the embedding which code pages matter. A page that is newly
    /// tracked can already have an inline translation for stores.
    fn follow_tracking<E: RegionEnv>(&mut self, env: &mut E) {
        follow_tracking(&mut self.cache, env);
    }

    /// Interprets up to the next branch, or up to code that is compiled. After
    /// an instruction that no region can start with, the next one is another
    /// place to start.
    fn interpret<E: RegionEnv>(&mut self, env: &mut E, remaining: &mut i32) -> Step {
        let is_alone =
            native_target(env.cpu()).is_some_and(|target| self.cache.cannot_start(target));
        loop {
            let (pc, thumb) = {
                let cpu = env.cpu();
                (cpu.regs[15], cpu.cpsr.t)
            };
            let step = env.step();
            forget_replaced_load(&mut self.state.0, env);
            *remaining -= 1;
            self.cache.stats.interpreted_instructions += 1;
            if step != Step::Continue || *remaining <= 0 {
                return step;
            }
            let cpu = env.cpu();
            if cpu.cpsr.it_state != 0 {
                continue;
            }
            let next = cpu.regs[15];
            let is_sequential = matches!(next.wrapping_sub(pc), 2 | 4) && cpu.cpsr.t == thumb;
            if !is_sequential {
                return Step::Continue;
            }
            let can_enter = is_alone || self.cache.has_jump(next | u32::from(thumb));
            if can_enter && *remaining >= NATIVE_BUDGET {
                return Step::Continue;
            }
        }
    }

    /// Runs native code from `entry` until it leaves.
    fn enter<E: RegionEnv>(&mut self, env: &mut E, entry: Entry, remaining: &mut i32) -> Step {
        let Some(runtime) = shared_runtime() else {
            return self.interpret(env, remaining);
        };
        let is_shared = env.is_shared();
        let mut budget = (*remaining).min(LONGEST_BUDGET);
        if is_shared {
            budget = budget.min(SHARED_BUDGET);
        }
        if self.verify {
            budget = budget.min(entry.budget as i32);
        }
        let trial = self.verify.then(|| Trial::begin(env, budget)).flatten();

        let stale = env.begin_access();
        self.cache.drop_stale(stale);
        if stale == StaleAddresses::Translations {
            // The PC can refer to other code than the one at `entry` now.
            env.end_access();
            return Step::Continue;
        }
        let mut session = Session {
            env,
            cache: &mut self.cache,
            is_shared,
            no_writes: &*self.no_writes,
            accounted: budget,
            verify: self.verify,
            trial,
            outcome: None,
        };
        session.cache.stats.entries += 1;
        let state = &raw mut *self.state.0;
        // SAFETY: `state` is the exclusive pointer to the boxed state block,
        // which outlives the call. The service entry is the only other user
        // of the block and of `session`, and it runs only while the native
        // code waits for it. The tables, the register file and the region
        // code that the block refers to are owned by `session` and are not
        // freed before the native code has returned: a removed region is
        // kept until the next run. The shared runtime code is never freed.
        // Its entry has the signature `A32EnterFn`.
        unsafe {
            session.load(&mut *state);
            (*state).budget = budget;
            (*state).link_runtime(runtime.memory.as_ptr(), &runtime.code);
            (*state).service = Some(service::<E>);
            (*state).context = (&raw mut session).cast();
            let enter: A32EnterFn =
                std::mem::transmute(runtime.memory.as_ptr().add(runtime.code.enter));
            enter(state, entry.code as *const u8);
            if session.outcome.is_none() {
                session.leave(&mut *state);
            }
        }
        // SAFETY: the native code has returned.
        let left = unsafe { (*state).budget };
        let outcome = session.outcome.unwrap_or(Step::Continue);
        // An instruction of the interpreter that ends the stay ends the trial
        // as well.
        let trial = session.trial.take();
        env.end_access();
        *remaining -= budget - left;
        if let Some(trial) = trial {
            self.cache.stats.verified_instructions += trial.compare(env, left);
        }
        outcome
    }
}

/// One stay in native code.
struct Session<'a, E> {
    env: &'a mut E,
    cache: &'a mut Cache,
    /// Whether other CPUs can access the RAM. Native code makes no
    /// reservations then.
    is_shared: bool,
    no_writes: *const A32TranslationTable,
    /// The budget at which all completed instructions were accounted for.
    accounted: i32,
    /// Whether native code is compared with the interpreter.
    verify: bool,
    /// What the interpreter did with the instructions after the last one that
    /// it ran for the region.
    trial: Option<Trial>,
    /// The result of the interpreted instruction that ended the stay, after
    /// which the CPU and not the native state is current.
    outcome: Option<Step>,
}

/// Serves the site `number` of the running region.
#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" fn service<E: RegionEnv>(
    state: *mut A32NativeState,
    number: u32,
    address: u32,
) -> u32 {
    // SAFETY: the caller's contract is that of `serve`.
    unsafe { serve::<E>(state, number, address) }
}

/// Serves the site `number` of the running region.
#[cfg(not(target_arch = "x86_64"))]
unsafe extern "C" fn service<E: RegionEnv>(
    state: *mut A32NativeState,
    number: u32,
    address: u32,
) -> u32 {
    // SAFETY: the caller's contract is that of `serve`.
    unsafe { serve::<E>(state, number, address) }
}

/// # Safety
///
/// `state` is the block that `RegionJit::enter::<E>` passed to the native
/// code that is calling, so its context is a live `Session<E>` that nothing
/// else uses during the call.
unsafe fn serve<E: RegionEnv>(state: *mut A32NativeState, number: u32, address: u32) -> u32 {
    // SAFETY: see above.
    let (state, session) = unsafe {
        let session = (*state).context.cast::<Session<'_, E>>();
        (&mut *state, &mut *session)
    };
    if number == A32_SITE_FIND {
        return session.find(state, address);
    }
    session.serve(state, number, address)
}

impl<E: RegionEnv> Session<'_, E> {
    /// Copies the CPU state to the native state.
    fn load(&mut self, state: &mut A32NativeState) {
        let view = self.cache.views.current();
        state.read_table = view.reads.table();
        state.jump_table = view.jumps.table();
        state.pending_interrupts = self.env.pending_interrupts();
        self.select_store_tables(state);
        load_registers(state, self.env.cpu());
    }

    /// Selects the translations for stores and for exclusive accesses while
    /// native code has no reservation. If the interpreter's exclusive monitor
    /// is open, stores to its page and all exclusive accesses call the
    /// runtime.
    fn select_store_tables(&mut self, state: &mut A32NativeState) {
        let watched = self.env.exclusive_address().map(|address| {
            let page = address & !(PAGE_SIZE as u32 - 1);
            let host = self.env.ram_page(page, false);
            WatchedPage {
                address: page,
                host: host.map(|host| host as u64),
            }
        });
        let writes = &mut self.cache.views.current_mut().writes;
        writes.watch(watched);
        state.write_table = writes.table();
        state.exclusive_table = if self.is_shared || watched.is_some() {
            self.no_writes
        } else {
            writes.table()
        };
        state.closed_table = self.no_writes;
        state.reservation = [0; 2];
        state.monitor_open = u32::from(watched.is_some());
    }

    /// Hands a reservation of native code to the interpreter's monitor. Tells
    /// whether there was one.
    fn publish_reservation(&mut self, state: &mut A32NativeState) -> bool {
        let [address, size] = state.reservation;
        let is_open = size != 0;
        if is_open {
            self.env.open_exclusive(address, size as u8);
            self.select_store_tables(state);
        }
        is_open
    }

    /// Prepares a native reservation of `size` bytes at `address`, which
    /// replaces any that is open. Tells whether the exclusive load can run in
    /// native code.
    fn reserve(&mut self, state: &mut A32NativeState, address: u32, size: u32) -> bool {
        if self.is_shared || address % size != 0 {
            return false;
        }
        // If the load faults after all, the monitor is closed as well.
        if self.env.exclusive_address().is_some() {
            self.env.close_exclusive();
        }
        self.select_store_tables(state);
        self.cache.views.current().writes.covers(address) || self.fill(address, size, true)
    }

    /// Prepares the load of an exclusive pair, which replaces a reservation of
    /// the interpreter. Tells whether native code can run it.
    fn prepare_pair(&mut self, state: &mut A32NativeState, address: u32, size: u32) -> bool {
        if address % size != 0 {
            return false;
        }
        if self.env.exclusive_address().is_some() {
            self.env.close_exclusive();
        }
        self.select_store_tables(state);
        self.cache.views.current().reads.covers(address) || self.fill(address, size, false)
    }

    /// Runs the store of an exclusive pair on the state of the CPU. `loaded`
    /// has the bytes of the load in the order of the memory. Returns `false`
    /// if the interpreter has to run the store.
    fn store_pair(
        &mut self,
        site: &ServiceSite,
        rd: u8,
        access: &Exclusive,
        address: u32,
        loaded: u64,
    ) -> bool {
        let loaded = if self.env.big_endian_data() {
            big_endian_value(loaded, access.size)
        } else {
            loaded
        };
        let cpu = self.env.cpu();
        let word = |register: u8| u64::from(cpu.regs[usize::from(register)]);
        let value = word(access.rt) | access.rt2.map_or(0, |rt2| word(rt2) << 32);
        let stored = self
            .env
            .store_if_unchanged(address, access.size, loaded, value);
        let Some(stored) = stored else {
            return false;
        };
        let cpu = self.env.cpu();
        cpu.regs[usize::from(rd)] = u32::from(!stored);
        cpu.regs[15] = site.pc.wrapping_add(u32::from(site.size));
        cpu.cpsr.it_state = following_it(site);
        self.retire(1);
        true
    }

    /// Copies the native state to the CPU after native code has left at a
    /// block boundary.
    fn leave(&mut self, state: &mut A32NativeState) {
        let exit = state.exit_pc;
        self.publish_reservation(state);
        store_registers(state, self.env.cpu(), exit & !1, exit & 1 != 0, 0);
        self.retire(self.accounted - state.budget);
        self.accounted = state.budget;
    }

    fn retire(&mut self, instructions: i32) {
        if instructions > 0 {
            self.cache.stats.native_instructions += instructions as u64;
            self.env.retire(instructions as u32);
        }
    }

    fn serve(&mut self, state: &mut A32NativeState, number: u32, address: u32) -> u32 {
        let Site { site, decoded } = self
            .cache
            .site(number)
            .expect("a running region stays in the cache until it is left");
        let site = *site;
        // An exclusive load that ran as half of a pair, but whose reservation
        // this instruction expects.
        let mut missed_load = 0;
        // What the instruction accesses, if the site tells.
        let mut transfer = None;
        match site.kind {
            ServiceKind::Access { size, write } => {
                // The reservation kept native code from the table for stores.
                let has_table = write
                    && self.publish_reservation(state)
                    && self.cache.views.current().writes.covers(address);
                if has_table || self.fill(address, u32::from(size), write) {
                    return A32_SERVICE_RETRY;
                }
                let access = Transfer::new(address, size.into(), write);
                let [first, last] = access.pages();
                if first != last && self.access_ram(state, number, &site, access) {
                    return A32_SERVICE_CONTINUE;
                }
                transfer = Some(access);
            }
            ServiceKind::Reserve { size } => {
                if self.reserve(state, address, u32::from(size)) {
                    return A32_SERVICE_RETRY;
                }
                transfer = Some(Transfer::new(address, size.into(), false));
            }
            ServiceKind::Helper => {
                state.collect_exceptions();
                if let Some(decoded) = decoded {
                    let cpu = self.env.cpu();
                    store_registers(state, cpu, site.pc, site.thumb, site.it.0);
                    // The unit reports a trap or a support-code request in
                    // its own registers. The interpreter raises it again.
                    let before = cpu.vfp.clone();
                    let result = Executor::new(cpu, &mut NoMemory).execute(decoded);
                    A32NativeState::forget_exceptions();
                    if matches!(result, ExecResult::Continue) {
                        load_registers(state, cpu);
                        self.cache.stats.helpers += 1;
                        return A32_SERVICE_CONTINUE;
                    }
                    cpu.vfp = before;
                }
            }
            ServiceKind::PairedLoad { size } => {
                if self.prepare_pair(state, address, u32::from(size)) {
                    return A32_SERVICE_RETRY;
                }
                transfer = Some(Transfer::new(address, size.into(), false));
            }
            ServiceKind::PairedStore { access, .. } => {
                if self.fill(address, u32::from(access.size), true) {
                    return A32_SERVICE_RETRY;
                }
            }
            ServiceKind::UnpairedStore => missed_load = std::mem::take(&mut state.paired_load),
            ServiceKind::System | ServiceKind::Callout => {}
        }
        let is_for_interpreter = matches!(
            site.kind,
            ServiceKind::Helper | ServiceKind::PairedStore { .. } | ServiceKind::Callout
        );
        if !is_for_interpreter
            && let Some(reply) = self.run_decoded(state, number, &site, transfer, missed_load)
        {
            return reply;
        }

        self.publish_reservation(state);
        state.collect_exceptions();
        store_registers(state, self.env.cpu(), site.pc, site.thumb, site.it.0);
        let before = state.budget + i32::from(site.unretired);
        self.retire(self.accounted - before);
        self.env.end_access();
        if let Some(trial) = self.trial.take() {
            self.cache.stats.verified_instructions += trial.compare(self.env, before);
        }
        let is_done = match site.kind {
            ServiceKind::PairedStore { rd, access } => {
                state.paired_load = 0;
                self.store_pair(&site, rd, &access, address, state.paired_value)
            }
            _ => false,
        };
        let step = if is_done {
            Step::Continue
        } else {
            self.interpret(number)
        };
        forget_replaced_load(state, self.env);
        self.accounted = before - 1;
        if missed_load != 0 {
            self.cache.forbid_pair(missed_load);
        }
        let next = if step == Step::Continue && missed_load == 0 {
            self.next_code(number, &site)
        } else {
            None
        };
        if let Some(next) = next {
            if self.verify {
                self.trial = Trial::begin(self.env, self.accounted);
            }
            if let Some(reply) = self.go_on(state, next, self.accounted) {
                return reply;
            }
        }
        state.budget = self.accounted;
        self.outcome = Some(step);
        A32_SERVICE_EXIT
    }

    /// Executes the load or store of the site `number`, which does `access`, if
    /// its pages have inline translations. Tells whether it is done. Like the
    /// access of native code, it changes only registers and RAM.
    fn access_ram(
        &mut self,
        state: &mut A32NativeState,
        number: u32,
        site: &ServiceSite,
        access: Transfer,
    ) -> bool {
        // A store can end a reservation. The comparison with the interpreter
        // covers native code.
        let ends_reservation = access.is_store && state.monitor_open != 0;
        if site.leaves || ends_reservation || self.verify {
            return false;
        }
        let mut pages = [(0, std::ptr::null_mut()); 2];
        for (slot, page) in pages.iter_mut().zip(access.pages()) {
            let Some(host) = self.host_page(page, access.is_store) else {
                return false;
            };
            *slot = (page, host);
        }
        let mut memory = HostPages {
            pages,
            is_big_endian: self.env.big_endian_data(),
            unaligned_fixup: self.env.unaligned_fixup(),
        };
        let Some(Site {
            decoded: Some(insn),
            ..
        }) = self.cache.site(number)
        else {
            return false;
        };
        // `HostPages` has no atomic operations. An ARMv5 core swaps the aligned
        // word around an address whose word would be in two pages.
        if synchronizes_core_registers(insn.mnemonic) {
            return false;
        }
        state.collect_exceptions();
        let cpu = self.env.cpu();
        store_registers(state, cpu, site.pc, site.thumb, site.it.0);
        let result = Executor::new(cpu, &mut memory).execute(insn);
        A32NativeState::forget_exceptions();
        if !matches!(result, ExecResult::Continue) {
            // The instruction runs again, for example because it is a branch.
            store_registers(state, cpu, site.pc, site.thumb, site.it.0);
            return false;
        }
        load_registers(state, cpu);
        self.cache.stats.system += 1;
        true
    }

    /// The host address of the RAM behind the guest page at `page` that native
    /// code can use, after filling the inline translation if necessary.
    fn host_page(&mut self, page: u32, write: bool) -> Option<*mut u8> {
        self.fill(page, 1, write);
        let view = self.cache.views.current();
        let table = if write { &view.writes } else { &view.reads };
        table.host(page)
    }

    /// Lets native code go on at `next` with the state of the CPU. `budget` is
    /// what is left of it after the last instruction. Returns `None` if native
    /// code has to be left, because the translations have changed.
    fn go_on(&mut self, state: &mut A32NativeState, next: NextCode, budget: i32) -> Option<u32> {
        let stale = self.env.begin_access();
        self.cache.drop_stale(stale);
        if stale == StaleAddresses::Translations {
            return None;
        }
        self.load(state);
        A32NativeState::forget_exceptions();
        let NextCode::Block(code) = next else {
            return Some(A32_SERVICE_CONTINUE);
        };
        // The rest of the block, for which its entry has charged the budget,
        // does not run.
        state.budget = budget;
        state.jump_code = code;
        self.cache.stats.links += 1;
        Some(A32_SERVICE_JUMP)
    }

    /// Executes the instruction of the site `number` from its decoding,
    /// without a step of the interpreter, and finds the code to go on with.
    /// `transfer` is what it accesses, if the site tells. `missed_load` is the
    /// address of an exclusive load that must not run as half of a pair again,
    /// or zero.
    ///
    /// Returns `None` if the interpreter has to run the instruction after all:
    /// if the access is not to RAM or faults, or while native code is compared
    /// with the interpreter.
    fn run_decoded(
        &mut self,
        state: &mut A32NativeState,
        number: u32,
        site: &ServiceSite,
        transfer: Option<Transfer>,
        missed_load: u32,
    ) -> Option<u32> {
        // The comparison with the interpreter covers native code.
        if self.verify {
            return None;
        }
        self.publish_reservation(state);
        state.collect_exceptions();
        store_registers(state, self.env.cpu(), site.pc, site.thumb, site.it.0);
        let insn = self.cache.site(number)?.decoded.as_ref()?;
        let is_plain = is_plain(insn);
        let is_known = transfer.is_some();
        let transfer = transfer.or_else(|| {
            let unaligned_fixup = self.env.unaligned_fixup();
            Transfer::of(self.env.cpu(), insn, unaligned_fixup)
        });
        if let Some(transfer) = transfer {
            if !is_known && is_plain && self.access_ram(state, number, site, transfer) {
                return Some(A32_SERVICE_CONTINUE);
            }
            if !self.is_in_ram(transfer) {
                return None;
            }
        }
        let insn = self.cache.site(number)?.decoded.as_ref()?;
        let only_reads = system::only_reads_state(insn);
        if !only_reads {
            self.env.end_access();
        }
        let is_executed = self.env.execute_system(insn);
        // Those of arithmetic that the owner of the CPU has done.
        A32NativeState::forget_exceptions();
        if !is_executed {
            return None;
        }
        self.cache.stats.system += 1;
        if only_reads {
            load_registers(state, self.env.cpu());
            return Some(A32_SERVICE_CONTINUE);
        }

        forget_replaced_load(state, self.env);
        if missed_load != 0 {
            self.cache.forbid_pair(missed_load);
        }
        let budget = state.budget + i32::from(site.unretired) - 1;
        let masked = self.env.cpu().cpsr.to_u32() & (STATUS_I | STATUS_F);
        let is_interrupted = self.env.pending_interrupts() & !masked != 0;
        if !is_interrupted
            && missed_load == 0
            && let Some(next) = self.next_code(number, site)
            && let Some(reply) = self.go_on(state, next, budget)
        {
            return Some(reply);
        }
        state.budget = budget;
        self.retire(self.accounted - budget);
        self.accounted = budget;
        self.outcome = Some(if is_interrupted {
            Step::Resync
        } else {
            Step::Continue
        });
        Some(A32_SERVICE_EXIT)
    }

    /// Whether `transfer` reaches nothing but RAM. A device has to see an
    /// access at its time, and so has a flash memory, which native code can
    /// only read.
    fn is_in_ram(&mut self, transfer: Transfer) -> bool {
        let view = self.cache.views.current_mut();
        let table = if transfer.is_store {
            &mut view.writes
        } else {
            &mut view.reads
        };
        transfer.pages().into_iter().all(|page| {
            if table.is_ram(page) {
                return true;
            }
            let is_ram = self.env.is_ram(page, transfer.is_store);
            if is_ram {
                table.note_ram(page);
            }
            is_ram
        })
    }

    /// Has the interpreter run the instruction of the site `number`.
    fn interpret(&mut self, number: u32) -> Step {
        self.cache.stats.callouts += 1;
        let decoded = self
            .cache
            .site(number)
            .and_then(|site| site.decoded.as_ref());
        match decoded {
            Some(decoded) => self.env.step_decoded(decoded),
            None => self.env.step(),
        }
    }

    /// Fills the inline translation for an access, unless the inline code
    /// would still refuse it.
    fn fill(&mut self, address: u32, size: u32, write: bool) -> bool {
        let view = self.cache.views.current_mut();
        let table = if write {
            &mut view.writes
        } else {
            &mut view.reads
        };
        let offset = address % PAGE_SIZE as u32;
        let page = address - offset;
        if offset + size > PAGE_SIZE as u32 || table.covers(address) {
            return false;
        }
        // Exclusive loads and swaps read through the table for stores.
        if write && self.env.ram_page(page, false).is_none() {
            return false;
        }
        let Some(host) = self.env.ram_page(page, write) else {
            return false;
        };
        if !table.accepts(page, host) {
            return false;
        }
        table.fill(address, host);
        view.note_translation(page, self.env);
        self.cache.stats.fills += 1;
        true
    }

    /// Finds the code to go on with after the CPU has run the instruction at
    /// `site`, which has the number `number`. The instruction can have changed
    /// the mode, the address space or the code.
    fn next_code(&mut self, number: u32, site: &ServiceSite) -> Option<NextCode> {
        apply_code_changes(self.cache, self.env);
        let cpu = self.env.cpu();
        let falls_through = !site.leaves
            && cpu.regs[15] == site.pc.wrapping_add(u32::from(site.size))
            && cpu.cpsr.t == site.thumb
            && cpu.cpsr.it_state == following_it(site)
            && is_executing(cpu);
        let target = native_target(cpu);
        if !falls_through && (target.is_none() || self.verify) {
            return None;
        }
        let context = self.cache.select(self.env);
        if falls_through && self.cache.is_current(number, context, self.env) {
            return Some(NextCode::Region);
        }
        // A comparison with the interpreter covers one entry.
        let target = target.filter(|_| !self.verify)?;
        let entry = self.cache.find(target, self.env);
        follow_tracking(self.cache, self.env);
        entry.map(|entry| NextCode::Block(entry.code))
    }

    /// Finds the block at `target` for native code that is about to jump there
    /// and whose jump cache does not have it.
    fn find(&mut self, state: &mut A32NativeState, target: u32) -> u32 {
        let entry = self.cache.find(target, self.env);
        follow_tracking(self.cache, self.env);
        let Some(entry) = entry else {
            state.exit_pc = target;
            state.collect_exceptions();
            return A32_SERVICE_EXIT;
        };
        self.cache.stats.finds += 1;
        state.jump_code = entry.code;
        A32_SERVICE_JUMP
    }
}

/// Where native code goes on after an instruction that the CPU has run.
enum NextCode {
    /// After the instruction, in the region that contains it.
    Region,
    /// At the block with this code address.
    Block(u64),
}

/// Whether the CPU executes the instruction at the PC. It does not while it
/// is halted, and an instruction after an illegal exception return is
/// undefined whatever it is.
fn is_executing(cpu: &Armv7Cpu) -> bool {
    !cpu.cpsr.j && !cpu.cpsr.il && !cpu.is_halted
}

/// The PC with the T bit in bit 0 if a block can start in the state of the
/// CPU.
fn native_target(cpu: &Armv7Cpu) -> Option<u32> {
    let thumb = cpu.cpsr.t;
    let pc = cpu.regs[15];
    let is_aligned = pc & if thumb { 1 } else { 3 } == 0;
    let can_start = is_aligned && cpu.cpsr.it_state == 0 && is_executing(cpu);
    can_start.then_some(pc | u32::from(thumb))
}

/// The value of `size` big-endian bytes, which `bytes` has in the order of the
/// memory. Eight bytes are two words, and the one at the lower address is in
/// the lower half of the value.
fn big_endian_value(bytes: u64, size: u8) -> u64 {
    match size {
        1 => bytes,
        2 => u64::from((bytes as u16).swap_bytes()),
        4 => u64::from((bytes as u32).swap_bytes()),
        _ => bytes.swap_bytes().rotate_left(32),
    }
}

/// Forgets an exclusive load that ran as half of a pair once the interpreter
/// has a reservation, which is from a later load. The embedding can end that
/// reservation, and the failure of the store is then not due to the pair.
fn forget_replaced_load<E: RegionEnv>(state: &mut A32NativeState, env: &mut E) {
    if state.paired_load != 0 && env.exclusive_address().is_some() {
        state.paired_load = 0;
    }
}

/// CPSR.IT after the instruction at `site`.
fn following_it(site: &ServiceSite) -> u8 {
    if site.it.is_active() {
        site.it.advance().0
    } else {
        0
    }
}

/// Removes regions whose code changed and tells whether there were any.
fn apply_code_changes<E: RegionEnv>(cache: &mut Cache, env: &mut E) -> bool {
    let removed = match env.code_changes() {
        CodeChanges::None => return false,
        CodeChanges::All => {
            let any = cache.len() != 0;
            cache.remove_all();
            any
        }
        CodeChanges::Ranges(ranges) => {
            let mut removed = false;
            for (start, length) in ranges {
                removed |=
                    cache.invalidate(start, length, |page, bytes| env.code_page(page, bytes));
            }
            removed
        }
    };
    follow_tracking(cache, env);
    removed
}

fn follow_tracking<E: RegionEnv>(cache: &mut Cache, env: &mut E) {
    for identity in cache.tracking.stopped.drain(..) {
        env.untrack_code(identity);
    }
    if cache.tracking.started.is_empty() {
        return;
    }
    for identity in cache.tracking.started.drain(..) {
        env.track_code(identity);
    }
    cache.drop_stale(StaleAddresses::Writes);
}

fn load_registers(state: &mut A32NativeState, cpu: &mut Armv7Cpu) {
    state.r.copy_from_slice(&cpu.regs[..15]);
    state.set_nzcv(cpu.cpsr.n, cpu.cpsr.z, cpu.cpsr.c, cpu.cpsr.v);
    state.saturated = u32::from(cpu.cpsr.q);
    state.set_ge(cpu.cpsr.ge);
    state.status = cpu.cpsr.to_u32() & !SEPARATE_STATUS;
    state.saved_status = cpu.get_current_spsr().map_or(0, Psr::to_u32);
    state.thread_id = [cpu.cp15.tpidrurw, cpu.cp15.tpidruro];
    state.privileged_thread_id = cpu.cp15.tpidrprw;
    state.user_stack = cpu.regs_usr;
    state.system_control = cpu.cp15.sctlr.bits();
    state.fpscr = cpu.vfp.read_fpscr();
    state.fp_raised = 0;
    // The host code for these units runs without a flush.
    let is_vfp11 = cpu.vfp.is_arm11() || cpu.vfp.is_vfp9_s();
    let ignored = if is_vfp11 { FPSCR_FZ } else { 0 };
    state.fp_control = host_fp_control(state.fpscr & !ignored);
    state.vector = cpu.vfp.dregs.as_mut_ptr();
}

fn store_registers(state: &A32NativeState, cpu: &mut Armv7Cpu, pc: u32, thumb: bool, it: u8) {
    cpu.regs[..15].copy_from_slice(&state.r);
    cpu.regs[15] = pc;
    let (n, z, c, v) = state.condition_flags();
    cpu.cpsr.n = n;
    cpu.cpsr.z = z;
    cpu.cpsr.c = c;
    cpu.cpsr.v = v;
    cpu.cpsr.q = state.saturated & 1 != 0;
    cpu.cpsr.ge = state.ge();
    cpu.cpsr.t = thumb;
    cpu.cpsr.it_state = it;
    // Native code changes no other bit of the status.
    cpu.cpsr.a = state.status & STATUS_A != 0;
    cpu.cpsr.i = state.status & STATUS_I != 0;
    cpu.cpsr.f = state.status & STATUS_F != 0;
    if let Some(saved) = cpu.get_current_spsr_mut() {
        *saved = Psr::from_u32(state.saved_status);
    }
    [cpu.cp15.tpidrurw, cpu.cp15.tpidruro] = state.thread_id;
    cpu.cp15.tpidrprw = state.privileged_thread_id;
    cpu.regs_usr = state.user_stack;
    let before = cpu.vfp.fpscr.bits();
    let fpscr = before & !FPSCR_RESULTS | state.fpscr & FPSCR_RESULTS | state.fp_raised;
    if fpscr != before {
        let arm11 = cpu.vfp.fpscr.is_arm11();
        cpu.vfp.fpscr = Fpscr::from_bits(fpscr);
        cpu.vfp.fpscr.set_arm11(arm11);
    }
}

/// What VCMP and VMSR write in native code: the condition flags, QC and the
/// cumulative exceptions.
const FPSCR_RESULTS: u32 = 0xf800_009f;
/// Flush to zero.
const FPSCR_FZ: u32 = 1 << 24;

/// FPCR for scalar arithmetic: AHP, DN, FZ, RMode and FZ16 have the same
/// positions as in the FPSCR.
#[cfg(target_arch = "aarch64")]
fn host_fp_control(fpscr: u32) -> u32 {
    fpscr & 0x07c8_0000
}

/// MXCSR with all exceptions masked and the rounding mode. Native code does
/// not run arithmetic that flushes subnormal numbers.
#[cfg(target_arch = "x86_64")]
fn host_fp_control(fpscr: u32) -> u32 {
    // Arm orders the modes nearest, up, down, zero; x86 nearest, down, up,
    // zero.
    let rounding = [0, 2, 1, 3][(fpscr >> 22 & 3) as usize];
    0x1f80 | rounding << 13
}
