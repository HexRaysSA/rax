//! The run loop and the service entry of native regions.

use super::cache::{Cache, Entry, Origin, RegionRecord, Site, Start, page_of};
use super::config::NoMemory;
use super::discover::{KnownCode, SITE_CAPACITY, discover};
use super::state::{load_banks, load_registers, store_banks, store_registers};
use super::system::Outcome;
use super::transfer::{HostPages, Transfer, accesses_memory, is_plain};
use super::verify::Trial;
use super::views::WatchedPage;
use super::{
    CodeChanges, DataUse, PAGE_SIZE, RegionEnv, RegionStats, RunExit, SingleAccess, StaleAddresses,
    Step, system,
};
use crate::aarch32::cpu::Armv7Cpu;
use crate::aarch32::execute::instructions::{ExecResult, Executor};
use crate::aarch32::memory::tlb::EndedTranslations;
use rax_memory::atomic_ram::atomic_load_le_ptr;
use rax_smir::abi::aarch32::links::{A32_CHANGED_EVENT, A32_CHANGED_MODE};
use rax_smir::abi::aarch32::region::{
    A32_SERVICE_CONTINUE, A32_SERVICE_EXIT, A32_SERVICE_JUMP, A32_SERVICE_RETRY, A32_SITE_FIND,
    A32EnterFn, A32NativeState,
};
use rax_smir::lower::cross::arm::aarch32::region::decode::synchronizes_core_registers;
use rax_smir::lower::cross::arm::aarch32::region::op::{Exclusive, ItState};
use rax_smir::lower::cross::arm::aarch32::region::{
    RuntimeCode, STATUS_F, STATUS_I, ServiceKind, ServiceSite, SingleTransfer, compile,
    compile_runtime, host_supported,
};
use rax_smir::runtime::executable_memory::ExecutableMemory;
use rax_smir::runtime::page_changes::ComparedPages;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{Ordering, fence};

/// Entries of an address before a region is compiled there.
const DEFAULT_THRESHOLD: u32 = 8;
/// Remaining budget below which the interpreter does not look for native
/// code after each instruction.
const NATIVE_BUDGET: i32 = 32;
/// Instructions after which native code leaves when other CPUs share the
/// memory. They can wait for that.
const SHARED_BUDGET: i32 = 4096;
/// Instructions after which native code leaves in any case, because another
/// thread can want the run to end. A loop with a second copy is slower if the end
/// is near, so there are not many ends.
const LONGEST_BUDGET: i32 = 1 << 18;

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

    /// Has the accesses of the instructions at `addresses` look into the table at once,
    /// as if native code had reported that they often change their page.
    #[cfg(test)]
    pub(super) fn scatter(&mut self, addresses: impl IntoIterator<Item = u32>) {
        let addresses = addresses.into_iter().map(u64::from);
        self.cache.scattered.add(addresses);
    }

    /// The jump targets of the blocks of each region.
    #[cfg(test)]
    pub(super) fn blocks(&self) -> Vec<Vec<u32>> {
        self.cache.blocks()
    }

    /// The changes of a recent page that native code counts until its next report.
    #[cfg(test)]
    pub(super) fn page_changes_left(&self) -> u64 {
        self.state.0.page_changes_left
    }

    /// The budget that the last loop has set aside that ran without checks. It is
    /// zero if there was none.
    #[cfg(test)]
    pub(super) fn reserved_budget(&self) -> i32 {
        self.state.0.reserved_budget
    }

    /// What the loads that decide a branch add to the guest address, by base
    /// register.
    #[cfg(test)]
    pub(super) fn distances(&self) -> [u64; 16] {
        self.state.0.distances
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

    /// Drops the translations that `ended` names, as after the TLB maintenance
    /// instruction of [`Armv7Cpu`] that ends them.
    pub(crate) fn end_translations(&mut self, ended: EndedTranslations) {
        self.cache.views.maintain(ended);
    }

    /// Runs at most `budget` instructions, natively where that is possible.
    pub fn run<E: RegionEnv>(&mut self, env: &mut E, budget: u32) -> RunExit {
        self.run_turn(env, budget, |_| false)
    }

    /// Runs at most `budget` instructions as [`run`](Self::run) does, but ends after the
    /// first ones where the next block needs a larger budget than what is left. The next
    /// turn then executes the block natively. Returns also the budget that the block
    /// needs, or zero if the turn has ended for another reason.
    pub(crate) fn run_until_short<E: RegionEnv>(
        &mut self,
        env: &mut E,
        budget: u32,
    ) -> (RunExit, u32) {
        let mut needed = 0;
        let exit = self.run_turn(env, budget, |entry| {
            needed = entry.budget;
            true
        });
        (exit, needed)
    }

    /// Runs at most `budget` instructions. If the block of an entry needs more than what
    /// is left after the first instruction, `ends_at` decides whether the turn ends.
    fn run_turn<E: RegionEnv>(
        &mut self,
        env: &mut E,
        budget: u32,
        mut ends_at: impl FnMut(Entry) -> bool,
    ) -> RunExit {
        let budget = budget.min(i32::MAX as u32) as i32;
        let mut remaining = budget;
        self.cache.bury();
        while remaining > 0 {
            let step = match self.prepare(env) {
                Some(entry) if entry.budget as i32 <= remaining => {
                    self.enter(env, entry, &mut remaining)
                }
                Some(entry) if remaining < budget && ends_at(entry) => return RunExit::Budget,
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
        let start = native_start(env.cpu())?;
        let context = self.cache.select(env);
        self.compile_replaced(env, context);
        let found = self.cache.find(start, env);
        self.follow_tracking(env);
        if found.is_some() {
            return found;
        }
        let threshold = if self.cache.len() == 0 {
            1
        } else {
            self.threshold
        };
        if !self.cache.contexts[context].heat(start, threshold) {
            return None;
        }
        let view = self.cache.views.current_mut();
        let origin = Origin {
            context,
            start,
            key: view.code(page_of(start.target), env)?,
            order: self.cache.stats.compiled,
        };
        if !self.compile(env, origin) {
            return None;
        }
        self.cache.find(start, env)
    }

    /// Compiles the regions that [`Cache::look_at_page_changes`] has removed, as far as
    /// their code is in the selected address space. The others wait until they are
    /// entered often enough.
    fn compile_replaced<E: RegionEnv>(&mut self, env: &mut E, context: usize) {
        for region in std::mem::take(&mut self.cache.replaced) {
            let view = self.cache.views.current_mut();
            let is_there = view.code(page_of(region.start.target), env) == Some(region.key);
            if region.context == context && is_there {
                self.compile(env, region);
            }
        }
    }

    /// Compiles a region and tells whether it is in the cache.
    fn compile<E: RegionEnv>(&mut self, env: &mut E, origin: Origin) -> bool {
        let Origin {
            context,
            start,
            key,
            order,
        } = origin;
        let thumb = start.target & 1 != 0;
        let pc = start.target & !1;
        let page_mask = !(PAGE_SIZE as u32 - 1);
        let context_record = &self.cache.contexts[context];
        let unpairable = &self.cache.unpairable;
        let config = context_record.config;
        let known = KnownCode {
            is_compiled: |address, it| {
                let target = address | u32::from(thumb);
                address & page_mask == pc & page_mask
                    && context_record.contains(Start { target, it }, key)
            },
            is_unpairable: |address| unpairable.contains(&(address | u32::from(thumb))),
        };
        let discovery = discover(env, &config, start, known);
        // A region that only hands its one instruction to the interpreter
        // gains nothing.
        let Some(discovery) = discovery.filter(|discovery| !discovery.is_lone_exit()) else {
            self.cache.contexts[context].cannot_compile(start);
            return false;
        };

        let Some(slot) = self.cache.reserve() else {
            self.cache.clear();
            self.follow_tracking(env);
            return false;
        };
        let site_base = (slot * SITE_CAPACITY) as u32;
        let scattered = self.cache.scattered.known();
        let compiled = compile(&discovery.region, &config, site_base, &scattered);
        let Ok(code) = ExecutableMemory::new(&compiled.code) else {
            self.cache.release(slot);
            self.cache.contexts[context].cannot_compile(start);
            return false;
        };

        let blocks = discovery
            .region
            .blocks
            .iter()
            .zip(compiled.blocks.iter().zip(&compiled.budgets))
            .filter_map(|(block, (&offset, &budget))| {
                let start = Start {
                    target: block.pc | u32::from(thumb),
                    it: block.it(),
                };
                Some((start, offset?, budget))
            })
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
                start,
                order,
                code,
                code_size: compiled.code.len(),
                blocks,
                sites,
                sources: discovery.sources,
                compared: ComparedPages::new(compiled.compared, compiled.classes.len() as u64),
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
        let is_alone = native_start(env.cpu()).is_some_and(|start| self.cache.cannot_start(start));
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
            let next = cpu.regs[15];
            let is_sequential = matches!(next.wrapping_sub(pc), 2 | 4) && cpu.cpsr.t == thumb;
            if !is_sequential {
                return Step::Continue;
            }
            let next = Start {
                target: next | u32::from(thumb),
                it: ItState(cpu.cpsr.it_state),
            };
            let can_enter = is_alone || self.cache.has_jump(next);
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
            session.refresh_origin(&mut *state);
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
        self.cache.look_at_page_changes(&mut self.state.0);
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
    target: u64,
) -> u32 {
    // SAFETY: the caller's contract is that of `serve`.
    unsafe { serve::<E>(state, number, target) }
}

/// Serves the site `number` of the running region.
#[cfg(not(target_arch = "x86_64"))]
unsafe extern "C" fn service<E: RegionEnv>(
    state: *mut A32NativeState,
    number: u32,
    target: u64,
) -> u32 {
    // SAFETY: the caller's contract is that of `serve`.
    unsafe { serve::<E>(state, number, target) }
}

/// Finds the block for the jump target `target`, or serves the site `number`,
/// whose access is at the address in the low half of `target`.
///
/// # Safety
///
/// `state` is the block that `RegionJit::enter::<E>` passed to the native
/// code that is calling, so its context is a live `Session<E>` that nothing
/// else uses during the call.
unsafe fn serve<E: RegionEnv>(state: *mut A32NativeState, number: u32, target: u64) -> u32 {
    // SAFETY: see above.
    let (state, session) = unsafe {
        let session = (*state).context.cast::<Session<'_, E>>();
        (&mut *state, &mut *session)
    };
    session.adopt(state);
    let reply = if number == A32_SITE_FIND {
        session.find(state, target)
    } else {
        session.serve(state, number, target as u32)
    };
    if reply != A32_SERVICE_EXIT {
        session.refresh_origin(state);
    }
    reply
}

impl<E: RegionEnv> Session<'_, E> {
    /// Copies the CPU state to the native state.
    fn load(&mut self, state: &mut A32NativeState) {
        let view = self.cache.views.current();
        state.read_table = view.reads.table();
        state.jump_table = view.jumps.table();
        state.links = self.cache.links();
        state.pending_interrupts = self.env.pending_interrupts();
        self.select_store_tables(state);
        let cpu = self.env.cpu();
        load_registers(state, cpu);
        load_banks(state, cpu);
        state.cpu = (&raw mut *cpu).cast();
    }

    /// Makes the selected state the origin of the links that native code
    /// follows. The earlier ones can have ended.
    fn refresh_origin(&mut self, state: &mut A32NativeState) {
        state.link_origin = self.cache.link_origin(self.env);
    }

    /// Brings the CPU and the selection up to the changes of the mode and of
    /// the address translation that native code has made since the last call.
    /// The registers of the current mode stay in `state`.
    fn adopt(&mut self, state: &mut A32NativeState) {
        let changes = std::mem::take(&mut state.changes);
        if changes == 0 {
            return;
        }
        let cpu = self.env.cpu();
        if changes & A32_CHANGED_MODE != 0 {
            store_banks(state, cpu);
        }
        if changes & A32_CHANGED_EVENT != 0 && cpu.supports_event_register() {
            cpu.send_event(true);
        }
        self.cache.select_linked(state.link_origin, self.env);
        // Native code has followed no link with an open monitor.
        let view = self.cache.views.current_mut();
        view.watch(None);
        debug_assert_eq!(state.read_table, view.reads.table());
        debug_assert_eq!(state.jump_table, view.jumps.table());
    }

    /// Selects the translations for stores and for exclusive accesses while
    /// native code has no reservation. If the interpreter's exclusive monitor
    /// is open, stores to its page and all exclusive accesses call the
    /// runtime.
    fn select_store_tables(&mut self, state: &mut A32NativeState) {
        let watched = self.env.exclusive_address().map(|address| {
            let page = address & !(PAGE_SIZE as u32 - 1);
            let host = self.env.ram_page(page, DataUse::LOAD);
            WatchedPage {
                address: page,
                host: host.map(|host| host as u64),
            }
        });
        let view = self.cache.views.current_mut();
        view.watch(watched);
        let writes = view.writes.table();
        let is_closed = self.is_shared || watched.is_some();
        state.write_table = writes;
        state.exclusive_table = self.cache.exclusive_table(writes, is_closed);
        state.closed_table = self.cache.closed.table();
        state.reservation = [0; 2];
        state.monitor_open = u32::from(watched.is_some());
        state.user_tables = self.cache.user_tables();
    }

    /// Hands a reservation of native code to the interpreter's monitor. Tells
    /// whether there was one.
    fn publish_reservation(&mut self, state: &mut A32NativeState) -> bool {
        let [address, size] = state.reservation;
        let is_open = size != 0;
        if is_open {
            self.env.open_exclusive(address, size as u8);
            // The monitor watches the bytes from now on. A device can have
            // stored to them since the load.
            fence(Ordering::SeqCst);
            let current = self.reserved_bytes(address, size);
            if current.is_some_and(|bytes| bytes != state.paired_value) {
                self.env.close_exclusive();
            }
            self.select_store_tables(state);
        }
        is_open
    }

    /// The bytes of RAM at `address`, in the order of the memory. A native
    /// exclusive load has read them, so `address` is a multiple of `size`.
    fn reserved_bytes(&mut self, address: u32, size: u32) -> Option<u64> {
        let offset = address % PAGE_SIZE as u32;
        let page = self.env.ram_page(address - offset, DataUse::LOAD)?;
        let host = page.wrapping_add(offset as usize);
        // SAFETY: `ram_page` gives the address of a whole mapped page of RAM,
        // which stays valid at least until the next call for this
        // environment. At most 8 aligned bytes do not leave the page.
        Some(unsafe { atomic_load_le_ptr(host, size as usize, Ordering::Relaxed) })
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
        self.covers(address, DataUse::STORE) || self.fill(address, size, DataUse::STORE)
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
        self.covers(address, DataUse::LOAD) || self.fill(address, size, DataUse::LOAD)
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
        self.adopt(state);
        let exit = state.exit_pc;
        let ItState(it) = ItState::of_status(state.exit_it);
        self.publish_reservation(state);
        store_registers(state, self.env.cpu(), exit & !1, exit & 1 != 0, it);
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
        // Whether that is a device.
        let mut is_device = false;
        match site.kind {
            ServiceKind::Access {
                size,
                write,
                as_user,
                single,
            } => {
                let usage = DataUse {
                    is_store: write,
                    as_user,
                };
                let access = Transfer::new(address, size.into(), usage);
                transfer = Some(access);
                is_device = !self.verify && self.is_known_device(access);
                if !is_device {
                    // The reservation kept native code from the table for stores.
                    let has_table =
                        write && self.publish_reservation(state) && self.covers(address, usage);
                    if has_table || self.fill(address, u32::from(size), usage) {
                        state.user_tables = self.cache.user_tables();
                        return A32_SERVICE_RETRY;
                    }
                    let [first, last] = access.pages();
                    if first != last {
                        state.collect_exceptions();
                        if self.access_ram(state, number, &site, access) {
                            return A32_SERVICE_CONTINUE;
                        }
                    }
                }
                if single.is_some()
                    && access.is_aligned()
                    && (is_device || !self.is_in_ram(access))
                    && let Some(reply) = self.access_device(state, number, &site, access, single)
                {
                    return reply;
                }
            }
            ServiceKind::Reserve { size } => {
                if self.reserve(state, address, u32::from(size)) {
                    return A32_SERVICE_RETRY;
                }
                transfer = Some(Transfer::new(address, size.into(), DataUse::LOAD));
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
                transfer = Some(Transfer::new(address, size.into(), DataUse::LOAD));
            }
            ServiceKind::PairedStore { access, .. } => {
                if self.fill(address, u32::from(access.size), DataUse::STORE) {
                    return A32_SERVICE_RETRY;
                }
            }
            ServiceKind::UnpairedStore => missed_load = std::mem::take(&mut state.paired_load),
            ServiceKind::System | ServiceKind::Raise | ServiceKind::Callout => {}
        }
        let is_for_interpreter = matches!(
            site.kind,
            ServiceKind::Helper
                | ServiceKind::PairedStore { .. }
                | ServiceKind::Raise
                | ServiceKind::Callout
        );
        // Reading the status of the host waits for its earlier instructions, so
        // the functions below leave this to their caller.
        state.collect_exceptions();
        let mut is_undefined = site.kind == ServiceKind::Raise;
        let is_paired_store = matches!(site.kind, ServiceKind::PairedStore { .. });
        let mut is_transfer = is_device || is_paired_store && !self.verify;
        if !is_for_interpreter && !is_device {
            match self.run_decoded(state, number, &site, transfer, missed_load) {
                Ok(reply) => return reply,
                Err(NotRun::Undefined) => is_undefined = true,
                Err(NotRun::Transfer) => is_transfer = true,
                Err(NotRun::NeedsStep) => {}
            }
        }

        self.publish_reservation(state);
        store_registers(state, self.env.cpu(), site.pc, site.thumb, site.it.0);
        let mode = self.env.cpu().cpsr.mode;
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
        } else if is_transfer && let Some(insn) = self.cache.decoding(number) {
            let step = self.env.step_transfer(insn);
            self.cache.stats.accesses += 1;
            step
        } else if is_undefined {
            self.cache.stats.exceptions += 1;
            self.raise_undefined(number)
        } else {
            self.cache.stats.callouts += 1;
            self.interpret(number)
        };
        self.accounted = before - 1;
        // An exception can lead to the next address, for example from the
        // vector in front of the one for data aborts.
        let cpu = self.env.cpu();
        let is_same_code = (is_done || is_transfer) && cpu.cpsr.mode == mode;
        if is_transfer
            && is_same_code
            && is_behind(cpu, &site)
            && let Some(access) = transfer
        {
            self.note_device(access);
        }
        self.finish_step(state, number, &site, step, missed_load, is_same_code)
    }

    /// Finds the code to go on with after the owner of the CPU has run the
    /// instruction at the site `number` with the result `step`. The CPU is
    /// current, and all instructions are accounted for. `is_same_code` tells
    /// that nothing but a code change ends the use of the region if the CPU is
    /// at the next instruction.
    fn finish_step(
        &mut self,
        state: &mut A32NativeState,
        number: u32,
        site: &ServiceSite,
        step: Step,
        missed_load: u32,
        is_same_code: bool,
    ) -> u32 {
        forget_replaced_load(state, self.env);
        if missed_load != 0 {
            self.cache.forbid_pair(missed_load);
        }
        let next = if step != Step::Continue || missed_load != 0 {
            None
        } else if is_same_code
            && !apply_code_changes(self.cache, self.env)
            && is_behind(self.env.cpu(), site)
        {
            Some(NextCode::Region)
        } else {
            self.next_code(number, site)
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

    /// Whether an access has reached a device in the page of `access`.
    fn is_known_device(&self, access: Transfer) -> bool {
        let table = self.cache.views.current().table(access.usage);
        let [first, last] = access.pages();
        first == last && table.is_some_and(|table| table.is_device(first))
    }

    /// Remembers that `access` has reached a device.
    fn note_device(&mut self, access: Transfer) {
        let [first, last] = access.pages();
        if first == last {
            let table = self.cache.views.table_mut(access.usage);
            table.note_device(first);
        }
    }

    /// Whether native code has a translation for an access at `address`.
    fn covers(&self, address: u32, usage: DataUse) -> bool {
        let table = self.cache.views.current().table(usage);
        table.is_some_and(|table| table.covers(address))
    }

    /// Has the owner of the CPU do `access`. The instruction of the site
    /// `number` changes nothing but the core registers that `single` tells
    /// besides. The access reaches a device or faults, and the devices see it
    /// at its time.
    ///
    /// Returns `None`, with nothing done, if the instruction has to run in
    /// another way.
    fn access_device(
        &mut self,
        state: &mut A32NativeState,
        number: u32,
        site: &ServiceSite,
        access: Transfer,
        single: Option<SingleTransfer>,
    ) -> Option<u32> {
        let single = single?;
        // A store can end a reservation. The comparison with the interpreter
        // covers native code.
        let has_reservation = state.monitor_open != 0 || state.reservation[1] != 0;
        if self.verify || site.leaves || has_reservation || !access.is_aligned() {
            return None;
        }
        self.cache.decoding(number)?;
        state.collect_exceptions();
        store_registers(state, self.env.cpu(), site.pc, site.thumb, site.it.0);
        let before = state.budget + i32::from(site.unretired);
        self.retire(self.accounted - before);
        self.accounted = before - 1;
        self.env.end_access();

        let register = usize::from(single.register);
        let request = SingleAccess {
            address: access.address(),
            size: access.size() as u8,
            stored: access.usage.is_store.then(|| state.r[register]),
            as_user: access.usage.as_user,
        };
        let insn = self.cache.decoding(number)?;
        let (step, result) = self.env.step_access(insn, request);
        self.cache.stats.accesses += 1;
        let Some(bytes) = result else {
            return Some(self.finish_step(state, number, site, step, 0, false));
        };

        self.note_device(access);
        let base = single.writeback.map(|(base, offset)| {
            let value = request.address.wrapping_add(offset);
            (usize::from(base), value)
        });
        let loaded = (!access.usage.is_store).then(|| {
            let value = single.extend(bytes, request.size);
            (register, value)
        });
        // A loaded value wins over the write-back.
        for (register, value) in base.into_iter().chain(loaded) {
            state.r[register] = value;
            self.env.cpu().regs[register] = value;
        }
        // The access has changed no other state, so the code after it and its
        // translations are the same unless the device has written to code.
        if step != Step::Continue || apply_code_changes(self.cache, self.env) {
            return Some(self.finish_step(state, number, site, step, 0, false));
        }
        let stale = self.env.begin_access();
        self.cache.drop_stale(stale);
        if stale == StaleAddresses::Translations {
            state.budget = self.accounted;
            self.outcome = Some(step);
            return Some(A32_SERVICE_EXIT);
        }
        state.pending_interrupts = self.env.pending_interrupts();
        A32NativeState::forget_exceptions();
        Some(A32_SERVICE_CONTINUE)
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
        let ends_reservation = access.usage.is_store && state.monitor_open != 0;
        if site.leaves || ends_reservation || self.verify {
            return false;
        }
        let mut pages = [(0, std::ptr::null_mut()); 2];
        for (slot, page) in pages.iter_mut().zip(access.pages()) {
            let Some(host) = self.host_page(page, access.usage) else {
                return false;
            };
            *slot = (page, host);
        }
        let mut memory = HostPages {
            pages,
            is_big_endian: self.env.big_endian_data(),
            unaligned_fixup: self.env.unaligned_fixup(),
        };
        let Some(insn) = self.cache.decoding(number) else {
            return false;
        };
        // `HostPages` has no atomic operations. An ARMv5 core swaps the aligned
        // word around an address whose word would be in two pages.
        if synchronizes_core_registers(insn.mnemonic) {
            return false;
        }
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
    fn host_page(&mut self, page: u32, usage: DataUse) -> Option<*mut u8> {
        self.fill(page, 1, usage);
        self.cache.views.current().table(usage)?.host(page)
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
    /// Gives an error if the owner of the CPU has to run the instruction after
    /// all: if the access reaches a device or faults, if the core does not have
    /// the instruction, or while native code is compared with the interpreter.
    fn run_decoded(
        &mut self,
        state: &mut A32NativeState,
        number: u32,
        site: &ServiceSite,
        transfer: Option<Transfer>,
        missed_load: u32,
    ) -> Result<u32, NotRun> {
        // The comparison with the interpreter covers native code.
        if self.verify {
            return Err(NotRun::NeedsStep);
        }
        self.publish_reservation(state);
        store_registers(state, self.env.cpu(), site.pc, site.thumb, site.it.0);
        let insn = self.cache.decoding(number).ok_or(NotRun::NeedsStep)?;
        let is_plain = is_plain(insn);
        let is_known = transfer.is_some();
        let transfer = transfer.or_else(|| {
            let unaligned_fixup = self.env.unaligned_fixup();
            Transfer::of(self.env.cpu(), insn, unaligned_fixup)
        });
        if let Some(transfer) = transfer {
            if !is_known && is_plain && self.access_ram(state, number, site, transfer) {
                return Ok(A32_SERVICE_CONTINUE);
            }
            if !self.is_in_ram(transfer) {
                return Err(NotRun::Transfer);
            }
        }
        let insn = self.cache.decoding(number).ok_or(NotRun::NeedsStep)?;
        let is_transfer = site.kind != ServiceKind::System || accesses_memory(insn);
        let only_reads = system::only_reads_state(insn);
        if !only_reads {
            self.env.end_access();
        }
        let outcome = self.env.execute_system(insn);
        if only_reads || outcome != Outcome::Complete {
            // Those of arithmetic that the owner of the CPU has done.
            A32NativeState::forget_exceptions();
        }
        let mut step = Step::Continue;
        match outcome {
            Outcome::Complete => {}
            Outcome::Ended => step = Step::Stop,
            Outcome::Undefined => return Err(NotRun::Undefined),
            Outcome::Incomplete if is_transfer => return Err(NotRun::Transfer),
            Outcome::Incomplete => return Err(NotRun::NeedsStep),
        }
        self.cache.stats.system += 1;
        // A trap of the read ends the run.
        if only_reads && step == Step::Continue {
            load_registers(state, self.env.cpu());
            return Ok(A32_SERVICE_CONTINUE);
        }

        forget_replaced_load(state, self.env);
        if missed_load != 0 {
            self.cache.forbid_pair(missed_load);
        }
        let budget = state.budget + i32::from(site.unretired) - 1;
        if step == Step::Continue && self.env.has_unseen_output() {
            self.retire(self.accounted - budget);
            self.accounted = budget;
            step = self.env.sample_inputs();
        }
        let masked = self.env.cpu().cpsr.to_u32() & (STATUS_I | STATUS_F);
        let is_interrupted = self.env.pending_interrupts() & !masked != 0;
        if step == Step::Continue && is_interrupted {
            step = Step::Resync;
        }
        if step == Step::Continue
            && missed_load == 0
            && let Some(next) = self.next_code(number, site)
            && let Some(reply) = self.go_on(state, next, budget)
        {
            return Ok(reply);
        }
        state.budget = budget;
        self.retire(self.accounted - budget);
        self.accounted = budget;
        self.outcome = Some(step);
        Ok(A32_SERVICE_EXIT)
    }

    /// Whether `transfer` reaches nothing but RAM. A device has to see an
    /// access at its time, and so has a flash memory, which native code can
    /// only read.
    fn is_in_ram(&mut self, transfer: Transfer) -> bool {
        let table = self.cache.views.table_mut(transfer.usage);
        transfer.pages().into_iter().all(|page| {
            if table.is_ram(page) {
                return true;
            }
            let is_ram = self.env.is_ram(page, transfer.usage);
            if is_ram {
                table.note_ram(page);
            }
            is_ram
        })
    }

    /// Raises the exception of the instruction of the site `number`, which the
    /// core does not have. If its condition fails, the core decides whether it
    /// is undefined all the same.
    fn raise_undefined(&mut self, number: u32) -> Step {
        let Some(insn) = self.cache.decoding(number) else {
            return self.env.step();
        };
        let holds = Executor::new(self.env.cpu(), &mut NoMemory).condition_matches(insn);
        if holds {
            self.env.step_undefined(insn)
        } else {
            self.env.step_decoded(insn)
        }
    }

    /// Has the interpreter run the instruction of the site `number`.
    fn interpret(&mut self, number: u32) -> Step {
        match self.cache.decoding(number) {
            Some(decoded) => self.env.step_decoded(decoded),
            None => self.env.step(),
        }
    }

    /// Fills the inline translation for an access, unless the inline code
    /// would still refuse it.
    fn fill(&mut self, address: u32, size: u32, usage: DataUse) -> bool {
        let table = self.cache.views.table_mut(usage);
        let offset = address % PAGE_SIZE as u32;
        let page = address - offset;
        if offset + size > PAGE_SIZE as u32 || table.covers(address) {
            return false;
        }
        // Exclusive loads and swaps read through the table for stores.
        let is_read = usage == DataUse::STORE;
        if is_read && self.env.ram_page(page, DataUse::LOAD).is_none() {
            return false;
        }
        let Some(host) = self.env.ram_page(page, usage) else {
            return false;
        };
        if !table.accepts(page, host) {
            return false;
        }
        table.fill(address, host);
        let view = self.cache.views.current_mut();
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
        let falls_through = is_behind(cpu, site);
        let start = native_start(cpu);
        if !falls_through && (start.is_none() || self.verify) {
            return None;
        }
        let context = self.cache.select(self.env);
        if falls_through && self.cache.is_current(number, context, self.env) {
            return Some(NextCode::Region);
        }
        // A comparison with the interpreter covers one entry.
        let start = start.filter(|_| !self.verify)?;
        let entry = self.cache.find(start, self.env);
        follow_tracking(self.cache, self.env);
        entry.map(|entry| NextCode::Block(entry.code))
    }

    /// Finds the block for the jump target `target` for native code that is
    /// about to jump there and whose jump cache does not have it.
    fn find(&mut self, state: &mut A32NativeState, target: u64) -> u32 {
        let entry = self.cache.find(Start::of_jump(target), self.env);
        follow_tracking(self.cache, self.env);
        let Some(entry) = entry else {
            state.exit_pc = target as u32;
            state.exit_it = (target >> 32) as u32;
            state.collect_exceptions();
            return A32_SERVICE_EXIT;
        };
        self.cache.stats.finds += 1;
        state.jump_code = entry.code;
        A32_SERVICE_JUMP
    }
}

/// Why the owner of the CPU has to run an instruction.
enum NotRun {
    /// The core does not have it.
    Undefined,
    /// It is a load or store that reaches a device or faults.
    Transfer,
    /// It has another effect outside the CPU and its RAM.
    NeedsStep,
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

/// Where the CPU is, if a block can start in its state.
fn native_start(cpu: &Armv7Cpu) -> Option<Start> {
    let thumb = cpu.cpsr.t;
    let pc = cpu.regs[15];
    let is_aligned = pc & if thumb { 1 } else { 3 } == 0;
    let it = ItState(cpu.cpsr.it_state);
    // Only the owner of the CPU can give it another state.
    let is_regular = it == ItState::default() || thumb && it.is_active();
    (is_aligned && is_regular && is_executing(cpu)).then_some(Start {
        target: pc | u32::from(thumb),
        it,
    })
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

/// Whether the CPU is at the instruction behind the one at `site`, which is in
/// the same block of the region.
fn is_behind(cpu: &Armv7Cpu, site: &ServiceSite) -> bool {
    !site.leaves
        && cpu.regs[15] == site.pc.wrapping_add(u32::from(site.size))
        && cpu.cpsr.t == site.thumb
        && cpu.cpsr.it_state == following_it(site)
        && is_executing(cpu)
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
