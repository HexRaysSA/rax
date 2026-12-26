//! Work that native code hands to the runtime while it stays entered.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};

use rax_model_ebpf::decode::FRAME_PTR_REG;
use rax_model_ebpf::platform::EbpfHelperKey;
use rax_model_ebpf::{EbpfMemFault, EbpfTrap};
use rax_smir::abi::ebpf::{EbpfExitReason, EbpfNativeState};
use rax_smir::lower::cross::ebpf::{EbpfSite, EbpfSiteAction};
use rax_state::Endian;

use super::program::CompiledProgram;
use super::watch::{WatchedMemory, overlaps};
use crate::cpu::{EbpfExit, HelperHandler};
use crate::memory::{DirectWrites, EbpfMemory, MemoryView, SharedRam};
use crate::registry::Registry;

/// How a callback ended the native activation, apart from the reasons that
/// [`EbpfExitReason`] describes completely.
pub(super) enum Outcome {
    Trap(EbpfTrap),
    Exit(EbpfExit),
    Panic(Box<dyn Any + Send>),
}

/// Everything the callbacks of one activation use. Native code only passes
/// the address of this record around.
pub(super) struct Context<'a> {
    pub memory: &'a mut dyn EbpfMemory,
    /// The current description of `memory`.
    pub view: &'a MemoryView,
    pub sites: &'a [EbpfSite],
    pub program: &'a CompiledProgram,
    /// The observers that `view` names, borrowed for the lease.
    pub shared: Option<&'a SharedRam>,
    /// Permission for the direct stores of native code to shared RAM.
    pub lease: Option<DirectWrites<'a>>,
    pub syscalls: &'a mut Registry<Box<HelperHandler>>,
    pub btf_helpers: &'a mut Registry<Box<HelperHandler>>,
    /// Byte order of atomic operands in memory.
    pub endian: Endian,
    /// Whether native code relies on an unchanged frame pointer.
    pub windowed: bool,
    /// Whether the interpreter has to run the helpers.
    pub defer_helpers: bool,
    /// Accesses that native code left to the runtime.
    pub accesses: u64,
    pub outcome: Option<Outcome>,
}

/// Continue native code, or leave it for a reason.
type Verdict = Result<(), EbpfExitReason>;

impl Context<'_> {
    fn leave(&mut self, outcome: Outcome) -> Verdict {
        self.outcome = Some(outcome);
        Err(EbpfExitReason::Callback)
    }

    fn is_code(&self, address: u64, len: usize) -> bool {
        overlaps(self.program.writable_ranges(self.view), address, len)
    }

    /// Perform the access of `site`. A store to compiled code belongs to the
    /// interpreter, after which the runtime drops the code.
    fn access(
        &mut self,
        state: &mut EbpfNativeState,
        site: EbpfSite,
        address: u64,
        value: u64,
    ) -> Verdict {
        self.accesses += 1;
        let result: Result<u64, EbpfMemFault> = match site.action {
            EbpfSiteAction::Load {
                width,
                sign_extend,
                endian,
            } => self.memory.load(address, width, sign_extend, endian),
            EbpfSiteAction::Store { width, endian } => {
                if self.is_code(address, width.bytes()) {
                    return Err(EbpfExitReason::Step);
                }
                self.memory.store(address, value, width, endian).map(|()| 0)
            }
            EbpfSiteAction::Atomic(width, kind) => {
                if self.is_code(address, width.bytes()) {
                    return Err(EbpfExitReason::Step);
                }
                let expected = state.expected;
                self.memory
                    .atomic(address, width, self.endian, kind, value, expected)
            }
            _ => return Err(EbpfExitReason::Step),
        };
        match result {
            Ok(value) => {
                state.result = value;
                Ok(())
            }
            Err(fault) => {
                let pc = site.pc;
                self.leave(Outcome::Trap(EbpfTrap::MemoryFault { pc, fault }))
            }
        }
    }

    /// Call the helper of `site`, or leave for a host that provides it.
    fn help(&mut self, state: &mut EbpfNativeState, site: EbpfSite) -> Verdict {
        let EbpfSiteAction::Helper(key) = site.action else {
            return Err(EbpfExitReason::Step);
        };
        if self.defer_helpers {
            return Err(EbpfExitReason::Step);
        }
        let handler = match key {
            EbpfHelperKey::Static(key) => self.syscalls.function(key),
            EbpfHelperKey::Btf(id) => self.btf_helpers.function(id),
        };
        let next_pc = site.next_pc;
        let Some(handler) = handler else {
            return self.leave(Outcome::Exit(match key {
                EbpfHelperKey::Static(key) => EbpfExit::Syscall { key, next_pc },
                EbpfHelperKey::Btf(id) => EbpfExit::BtfHelper { id, next_pc },
            }));
        };

        // The helper can take as long as it likes, and can start to observe
        // stores itself, which waits until the permission is gone.
        let stored_directly = self.lease.take().is_some();
        let registers = &mut state.registers;
        let frame_pointer = registers[FRAME_PTR_REG as usize];
        let code = self.program.writable_ranges(self.view);
        let mut memory = WatchedMemory::new(&mut *self.memory, code);
        match handler(registers, &mut memory) {
            Ok(value) => registers[0] = value,
            Err(trap) => return self.leave(Outcome::Trap(trap)),
        }
        let frame_moved = self.windowed && registers[FRAME_PTR_REG as usize] != frame_pointer;
        let mut code_written = memory.code_written;
        if let Some(shared) = self.shared {
            // A helper can own another handle of the RAM.
            code_written = code_written || !self.program.is_unchanged(self.view, &mut *self.memory);
            if stored_directly {
                self.lease = shared.begin_direct_writes();
            }
        }
        let has_observer = stored_directly && self.lease.is_none();
        if frame_moved || code_written || has_observer {
            return Err(EbpfExitReason::Resync);
        }
        Ok(())
    }
}

/// Run `work` for native code and store the exit when it asks for one.
///
/// # Safety
///
/// `state` must be the record of the current activation, whose `context` is
/// the address of a live [`Context`] that nothing else borrows.
unsafe fn dispatch(
    state: *mut EbpfNativeState,
    site: u32,
    work: impl FnOnce(&mut Context<'_>, &mut EbpfNativeState, EbpfSite) -> Verdict,
) -> u64 {
    // SAFETY: the caller guarantees exclusive access to both records.
    let (state, context) = unsafe {
        let state = &mut *state;
        let context = &mut *state.context.cast::<Context<'_>>();
        (state, context)
    };
    // Unwinding must not cross the native frames; the runtime resumes it.
    let verdict = catch_unwind(AssertUnwindSafe(|| {
        let action = context.sites[site as usize];
        work(context, state, action)
    }));
    let reason = match verdict {
        Ok(Ok(())) => return 0,
        Ok(Err(reason)) => reason,
        Err(payload) => {
            context.outcome = Some(Outcome::Panic(payload));
            EbpfExitReason::Callback
        }
    };
    state.exit_reason = reason as u32;
    state.exit_site = site;
    1
}

pub(super) unsafe extern "C" fn memory(
    state: *mut EbpfNativeState,
    site: u32,
    address: u64,
    value: u64,
) -> u64 {
    // SAFETY: native code passes its own state, which the runtime filled.
    unsafe {
        dispatch(state, site, |context, state, site| {
            context.access(state, site, address, value)
        })
    }
}

pub(super) unsafe extern "C" fn helper(state: *mut EbpfNativeState, site: u32) -> u64 {
    // SAFETY: native code passes its own state, which the runtime filled.
    unsafe {
        dispatch(state, site, |context, state, site| {
            context.help(state, site)
        })
    }
}
