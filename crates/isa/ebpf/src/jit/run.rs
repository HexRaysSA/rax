//! The execution loop: native activations, the interpreter between them, and
//! the state changes that native exits leave to the runtime.

use rax_model_ebpf::decode::FRAME_PTR_REG;
use rax_model_ebpf::platform::EbpfHelperKey;
use rax_model_ebpf::{CallForm, EbpfTrap};
use rax_smir::abi::ebpf::{
    EbpfExitReason, EbpfNativeState, EbpfRegionTable, EbpfSegmentRow, LOCATION_SLOTS, RECENT_ROWS,
    SEGMENT_ROWS, TEMPORARY_SLOTS,
};
use rax_smir::lower::cross::ebpf::{EbpfCallSite, EbpfCallTargetSource, EbpfSite, EbpfSiteAction};

use super::EbpfJit;
use super::cache::Entry;
use super::callbacks::{self, Context, Outcome};
use super::layout::{Window, frame_window};
use super::verify::Checkpoint;
use super::watch::WatchedMemory;
use crate::cpu::{EbpfCpu, EbpfExit};
use crate::memory::{DirectWrites, EbpfMemory, SharedRam};

/// Longest native activation on shared RAM, in instructions. Threads that
/// start to observe stores wait for its end, and changes of the code by other
/// threads take effect there.
const SHARED_ACTIVATION: u64 = 1 << 16;

/// Longest activation under verification.
const VERIFIED_ACTIVATION: u64 = 1 << 10;

/// Free shadow call-stack slots at entry; deeper calls leave native code and
/// come back with more. They also bound the host stack that calls use.
const CALL_FRAMES: usize = 4096;

/// The record of native activations. Most of it stays the same from one to
/// the next, so the engine keeps it.
pub(super) struct NativeState(Box<EbpfNativeState>);

// SAFETY: the pointers in the record are written before each activation and
// used only during it, which the thread that owns the engine performs.
unsafe impl Send for NativeState {}

impl Default for NativeState {
    fn default() -> Self {
        Self(Box::new(EbpfNativeState {
            registers: [0; 11],
            window: 0,
            frame_top: std::ptr::null_mut(),
            frame_base: std::ptr::null_mut(),
            frame_limit: std::ptr::null_mut(),
            budget: 0,
            load_base: 0,
            load_limit: 0,
            host_bias: 0,
            store_base: 0,
            store_limit: 0,
            window_low: 0,
            window_high: 0,
            result: 0,
            expected: 0,
            scratch: 0,
            stack_base: 0,
            stack_limit: 0,
            stack_host: 0,
            host_stack: 0,
            exit_reason: 0,
            exit_site: 0,
            memory_callback: callbacks::memory,
            helper_callback: callbacks::helper,
            call_table: std::ptr::null(),
            context: std::ptr::null_mut(),
            recent_row: 0,
            recent: [EbpfSegmentRow::default(); RECENT_ROWS],
            segments: [EbpfSegmentRow::default(); SEGMENT_ROWS],
            temporaries: [0; TEMPORARY_SLOTS],
            load_regions: EbpfRegionTable::default(),
            store_regions: EbpfRegionTable::default(),
            locations: [0; LOCATION_SLOTS],
        }))
    }
}

/// What the loop does after a native activation.
#[derive(Debug)]
pub(super) enum Event {
    /// Go on at the program counter.
    Continue,
    /// The interpreter executes up to this many instructions.
    Interpret(u64),
    /// Stop with an exit.
    Exit(EbpfExit),
}

/// Where and how to enter native code.
#[derive(Clone, Copy)]
struct Start {
    entry: Entry,
    window: Option<Window>,
    /// Instructions that the activation may execute.
    budget: u64,
    /// Instructions that a limit of the caller or the program still allows.
    available: u64,
}

/// One call of [`EbpfJit::run_bounded`].
pub(super) struct Session<'a> {
    engine: &'a mut EbpfJit,
    cpu: &'a mut EbpfCpu,
    /// Instructions the caller still allows.
    remaining: u64,
    /// Whether the code or the view can have changed since they were checked.
    stale: bool,
    /// Whether the program counter was reached by a call from native code.
    called: bool,
}

impl<'a> Session<'a> {
    pub fn new(engine: &'a mut EbpfJit, cpu: &'a mut EbpfCpu, remaining: u64) -> Self {
        Self {
            engine,
            cpu,
            remaining,
            stale: true,
            called: false,
        }
    }

    pub fn run(&mut self, memory: &mut dyn EbpfMemory) -> Option<EbpfExit> {
        while self.remaining != 0 {
            let has_view = self.check(memory);
            // Permissions to store directly borrow the observers.
            let shared = self.engine.view.shared.clone();
            while self.remaining != 0 && !self.stale {
                let event = if has_view {
                    self.advance(memory, shared.as_ref())
                } else {
                    Event::Interpret(u64::MAX)
                };
                match event {
                    Event::Continue => {}
                    Event::Interpret(steps) => {
                        if let Some(exit) = self.interpret(memory, steps) {
                            return Some(exit);
                        }
                    }
                    Event::Exit(exit) => return Some(exit),
                }
            }
        }
        None
    }

    /// Instructions that may run before a limit of the caller or the program.
    fn available(&self) -> u64 {
        let limit = self.cpu.config.max_instructions;
        let left = limit.map_or(u64::MAX, |max| max.saturating_sub(self.cpu.insn_count));
        self.remaining.min(left)
    }

    // ------------------------------------------------------------------
    // Code
    // ------------------------------------------------------------------

    /// Look at the memory again and drop compiled code that does not fit the
    /// CPU, the memory or the program. Returns whether native code can run.
    fn check(&mut self, memory: &mut dyn EbpfMemory) -> bool {
        self.stale = false;
        let EbpfJit {
            cache,
            stats,
            view,
            layout,
            ..
        } = &mut *self.engine;
        if !memory.native_view(view) {
            return false;
        }
        let same_memory = layout.observe(view);
        if !same_memory || !cache.serves(self.cpu) {
            let model = layout.model();
            let window = frame_window(view, model, &self.cpu.config);
            cache.prepare(self.cpu, model, window);
        }
        cache.revalidate(view, memory, stats);
        true
    }

    /// Run native code at the program counter once the program is hot.
    fn advance(&mut self, memory: &mut dyn EbpfMemory, shared: Option<&SharedRam>) -> Event {
        let available = self.available();
        let cold = self.engine.cache.cold();
        if available == 0 || cold != 0 {
            return Event::Interpret(cold.max(1));
        }
        let lease = shared.and_then(SharedRam::begin_direct_writes);
        self.update_layout(shared.is_none() || lease.is_some());
        let window = self.window();

        let pc = self.cpu.regs.pc;
        let called = std::mem::take(&mut self.called);
        let EbpfJit { cache, stats, .. } = &mut *self.engine;
        if called {
            cache.publish_function(pc, window.is_some());
        }
        let block = cache.block(pc, window.is_some());
        // The block of a function that is called for the first time can belong
        // to its caller.
        if (called || block.is_none())
            && cache.lacks(pc, window.is_some(), called)
            && self.cpu.config.validate_target_pc(pc, pc).is_ok()
        {
            drop(lease);
            cache.compile(pc, window.is_some(), memory, stats);
            // The new code can leave less room for direct stores.
            return Event::Continue;
        }
        let Some(entry) = block else {
            return Event::Interpret(1);
        };
        let limit = if self.engine.options.verify {
            VERIFIED_ACTIVATION
        } else if shared.is_some() {
            SHARED_ACTIVATION
        } else {
            u64::MAX
        };
        let start = Start {
            entry,
            window,
            budget: available.min(limit),
            available,
        };
        self.stale |= start.budget < available && shared.is_some();
        self.activate(memory, start, shared, lease)
    }

    /// Bring the addresses in the native state up to date.
    fn update_layout(&mut self, direct_stores: bool) {
        let EbpfJit {
            cache,
            view,
            layout,
            state,
            ..
        } = &mut *self.engine;
        if layout.update(view, cache.program(), direct_stores) {
            layout.install(&mut state.0);
        }
    }

    fn window(&self) -> Option<Window> {
        let bytes = self.engine.cache.window()?.bytes;
        let frame_pointer = self.cpu.regs.r[FRAME_PTR_REG as usize];
        self.engine.layout.window(frame_pointer, bytes)
    }

    // ------------------------------------------------------------------
    // Interpreter
    // ------------------------------------------------------------------

    /// Execute up to `steps` instructions in the interpreter.
    fn interpret(&mut self, memory: &mut dyn EbpfMemory, steps: u64) -> Option<EbpfExit> {
        let EbpfJit { cache, view, .. } = &*self.engine;
        let mut watched = WatchedMemory::new(memory, cache.program().writable_ranges(view));
        let mut exit = None;
        let mut executed = 0;
        for _ in 0..steps.min(self.remaining) {
            let before = self.cpu.insn_count;
            let result = self.cpu.step(&mut watched);
            executed += self.cpu.insn_count.wrapping_sub(before);
            exit = match result {
                Ok(exit) => exit,
                Err(trap) => Some(EbpfExit::Trap(trap)),
            };
            if exit.is_some() || watched.code_written {
                break;
            }
        }
        // Helpers can write shared RAM through another handle.
        self.stale |= watched.code_written || view.shared.is_some();
        self.remaining -= executed;
        self.engine.stats.interpreted_instructions += executed;
        self.engine.cache.interpreted(executed);
        exit
    }

    // ------------------------------------------------------------------
    // Native code
    // ------------------------------------------------------------------

    /// Run native code and bring the CPU to an instruction boundary.
    fn activate(
        &mut self,
        memory: &mut dyn EbpfMemory,
        start: Start,
        shared: Option<&SharedRam>,
        lease: Option<DirectWrites<'_>>,
    ) -> Event {
        let (event, executed) = if self.engine.options.verify {
            let checkpoint = Checkpoint::new(self.cpu, memory, start.budget);
            let (event, executed) = self.enter(memory, start, shared, lease);
            checkpoint.verify(self.cpu, memory, &event, executed);
            (event, executed)
        } else {
            self.enter(memory, start, shared, lease)
        };
        self.remaining -= executed;
        self.engine.stats.activations += 1;
        self.engine.stats.native_instructions += executed;
        event
    }

    /// Enter native code; returns what follows and the number of instructions
    /// executed.
    fn enter(
        &mut self,
        memory: &mut dyn EbpfMemory,
        start: Start,
        shared: Option<&SharedRam>,
        lease: Option<DirectWrites<'_>>,
    ) -> (Event, u64) {
        let EbpfJit {
            options,
            cache,
            stats,
            view,
            state: NativeState(state),
            ..
        } = &mut *self.engine;
        let state = &mut **state;
        let activation = cache.activation(start.entry, start.window.is_some());
        let EbpfCpu {
            regs,
            config,
            call_frames,
            syscall_handlers,
            btf_helpers,
            ..
        } = &mut *self.cpu;
        let mut context = Context {
            memory,
            view,
            sites: activation.sites,
            program: cache.program(),
            shared,
            lease,
            syscalls: syscall_handlers,
            btf_helpers,
            endian: config.endian,
            windowed: start.window.is_some(),
            defer_helpers: options.verify,
            accesses: 0,
            outcome: None,
        };

        let depth = call_frames.len();
        let deepest = config.max_call_depth.saturating_sub(1).max(depth);
        // The vector can have more capacity than the host stack has room for.
        let free = (deepest - depth).min(CALL_FRAMES);
        call_frames.reserve(free);
        let slots = call_frames.as_mut_ptr();
        // SAFETY: both offsets are within the capacity of the vector.
        let (frame_base, frame_limit) = unsafe { (slots.add(depth), slots.add(depth + free)) };
        let window = start.window.unwrap_or_default();
        state.registers = regs.r;
        state.window = window.base;
        state.window_low = window.low;
        state.window_high = window.high;
        state.frame_top = frame_base;
        state.frame_base = frame_base;
        state.frame_limit = frame_limit;
        state.budget = start.budget;
        state.call_table = activation.call_table;
        state.context = (&raw mut context).cast();
        // SAFETY: the code belongs to the cache, which stays borrowed. The
        // state holds the frame slots reserved above, the host ranges of the
        // current view, whose memory `context` borrows exclusively, and the
        // context of this activation, whose type the callbacks expect. Stores
        // to shared RAM are in the state only with the permission that
        // `context` owns. The callbacks contain every unwind.
        unsafe { (activation.enter)(&raw mut *state, activation.target) };

        let outcome = context.outcome.take();
        stats.runtime_accesses += context.accesses;
        // This also gives the permission for direct stores back.
        drop(context);
        let site = activation.sites[state.exit_site as usize];
        regs.r = state.registers;
        // SAFETY: native code moves `frame_top` between `frame_base` and
        // `frame_limit` and initializes every slot below it.
        unsafe {
            let depth = state.frame_top.offset_from(slots) as usize;
            call_frames.set_len(depth);
        }
        let Some(reason) = EbpfExitReason::from_raw(state.exit_reason) else {
            panic!("native eBPF exit {} at {site:x?}", state.exit_reason);
        };

        // Budget exits undo their own charge. Other exits undo what the block
        // charged for the instructions that did not run.
        let refund = match reason {
            EbpfExitReason::Budget => 0,
            EbpfExitReason::Step => site.charged,
            _ => site.charged - 1,
        };
        let executed = start.budget - state.budget - u64::from(refund);
        self.cpu.insn_count = self.cpu.insn_count.wrapping_add(executed);
        self.cpu.regs.pc = site.pc;
        let event = match reason {
            EbpfExitReason::Budget => {
                let block = u64::from(site.charged);
                let left = start.available - executed;
                if executed == 0 || left < block {
                    // Not even an activation of its own runs this block.
                    Event::Interpret(block.min(left))
                } else {
                    Event::Continue
                }
            }
            EbpfExitReason::Step => Event::Interpret(1),
            EbpfExitReason::Return => self.finish_return(site),
            EbpfExitReason::Call => self.finish_call(site),
            EbpfExitReason::DivideByZero => {
                Event::Exit(EbpfExit::Trap(EbpfTrap::DivideByZero { pc: site.pc }))
            }
            EbpfExitReason::DivideOverflow => {
                Event::Exit(EbpfExit::Trap(EbpfTrap::DivideOverflow { pc: site.pc }))
            }
            EbpfExitReason::Callback => self.finish_callback(site, outcome),
            EbpfExitReason::Resync => self.finish_helper(site),
            EbpfExitReason::Window => {
                if let EbpfSiteAction::Call(call) = site.action {
                    self.cpu.regs.pc = self.call_target(call);
                }
                Event::Continue
            }
        };
        (event, executed)
    }

    /// `EXIT` with no native caller.
    fn finish_return(&mut self, site: EbpfSite) -> Event {
        let registers = &mut self.cpu.regs.r;
        let Some(frame) = self.cpu.call_frames.pop() else {
            self.cpu.regs.pc = site.next_pc;
            return Event::Exit(EbpfExit::Exit { r0: registers[0] });
        };
        registers[6..10].copy_from_slice(&frame.caller_saved_regs);
        registers[FRAME_PTR_REG as usize] = frame.frame_pointer;
        self.cpu.regs.pc = frame.return_pc;
        Event::Continue
    }

    /// Address that `call` names, before any check.
    fn call_target(&self, call: EbpfCallSite) -> u64 {
        match call.target {
            EbpfCallTargetSource::Direct(target) => target,
            EbpfCallTargetSource::Register(register) => {
                let address = self.cpu.regs.r[register as usize];
                if self.cpu.config.dialect.is_solana() {
                    address & !7
                } else {
                    address
                }
            }
        }
    }

    /// Call that native code could not enter.
    fn finish_call(&mut self, site: EbpfSite) -> Event {
        let EbpfSiteAction::Call(call) = site.action else {
            return Event::Interpret(1);
        };
        let target = self.call_target(call);
        let event = self.enter_function(call.form, site, target);
        self.called = matches!(event, Event::Continue);
        event
    }

    /// Push a frame for the function at `target` and continue there.
    fn enter_function(&mut self, form: CallForm, site: EbpfSite, target: u64) -> Event {
        // The trap of an unresolved relative call names its immediate.
        let key = (target.wrapping_sub(site.next_pc) >> 3) as u32;
        let entered = self.cpu.config.enter_call(
            form,
            &mut self.cpu.regs.r,
            &mut self.cpu.call_frames,
            site.pc,
            target,
            site.next_pc,
            key,
        );
        match entered {
            Ok(()) => {
                self.cpu.regs.pc = target;
                Event::Continue
            }
            Err(trap) => Event::Exit(EbpfExit::Trap(trap)),
        }
    }

    /// Exit that a callback decided.
    fn finish_callback(&mut self, site: EbpfSite, outcome: Option<Outcome>) -> Event {
        match outcome {
            Some(Outcome::Trap(trap)) => Event::Exit(EbpfExit::Trap(trap)),
            Some(Outcome::Exit(exit)) => {
                self.cpu.regs.pc = site.next_pc;
                Event::Exit(exit)
            }
            Some(Outcome::Panic(payload)) => std::panic::resume_unwind(payload),
            None => unreachable!("a callback left native code without an outcome"),
        }
    }

    /// Helper that ran but changed the code, the view or the frame pointer.
    fn finish_helper(&mut self, site: EbpfSite) -> Event {
        self.stale = true;
        // In V0-V2 the same instruction can go on to call a function. If that
        // traps, the program counter stays at the call.
        if let EbpfSiteAction::Helper(EbpfHelperKey::Static(key)) = site.action
            && let Some(version) = self.cpu.config.dialect.sbpf_version()
            && !version.static_syscalls()
            && let Some(&target) = self.cpu.function_registry.get(key)
        {
            return self.enter_function(CallForm::Registry, site, target);
        }
        self.cpu.regs.pc = site.next_pc;
        Event::Continue
    }
}
