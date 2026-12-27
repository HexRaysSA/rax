//! Execution control: run, step, stop, exit reporting, and interrupt injection.
//!
//! The run loop gives a core that supports single steps batches of up to
//! [`STEP_BATCH`] instructions. The core keeps the count and stops in front of
//! the `until` address and of every instruction that a code or block hook has
//! to see, and behind each one whose memory accesses a memory hook has to see.
//! It executes one instruction at a time inside of the range of a hook. The x86
//! core runs to its next exit instead if nothing limits or observes the run.
//! Crucially the loop never holds a Rust borrow of the engine across a C
//! callback, so hook callbacks may freely re-enter the API.

use std::os::raw::c_int;
use std::sync::Arc;
use std::time::Instant;

use rax_engine::vm::vcpu::{
    MemAccess, MemRecord, MemWatch, OwnerChanges, StopRanges, VCpu, VcpuExit,
};

use crate::arch::RaxArch;
use crate::engine::{Engine, engine_mut, engine_to_read};
use crate::guard;
use crate::hook::{
    CodeCb, MemHook, RAX_HOOK_MEM_FETCH, RAX_HOOK_MEM_READ, RAX_HOOK_MEM_WRITE, RAX_MEM_FETCH,
    RAX_MEM_READ, RAX_MEM_WRITE, RangeHook, SimpleHook,
};
use crate::status::RaxStatus;
use crate::user::{
    RAX_EXCEPTION_SOFTWARE, RAX_EXCEPTION_SYNDROME, RAX_EXCEPTION_VALID, RaxExceptionInfo,
};
use crate::vcpu::UserTrap;

/// Instructions that a core may execute before the run loop looks at the stop
/// flag and the timeout again, if no hook observes them.
pub(crate) const STEP_BATCH: u64 = 1 << 18;

/// Dispatches buffered memory-access records to matching memory hooks. Called
/// from the run loop between steps, so no Rust borrow of the engine is held and
/// callbacks may freely re-enter the API.
fn fire_mem_hooks(eptr: *mut Engine, mem_hooks: &[MemHook], records: &[MemRecord]) {
    for rec in records {
        let (kind, bit) = match rec.access {
            MemAccess::Read => (RAX_MEM_READ, RAX_HOOK_MEM_READ),
            MemAccess::Write => (RAX_MEM_WRITE, RAX_HOOK_MEM_WRITE),
            MemAccess::Exec => (RAX_MEM_FETCH, RAX_HOOK_MEM_FETCH),
        };
        for h in mem_hooks {
            if (h.types & bit) != 0 && h.matches(rec.addr) {
                (h.cb)(eptr, kind, rec.addr, rec.size as u32, rec.value, h.user);
            }
        }
    }
}

// Stop reasons. Mirror `RAX_STOP_*` in `rax.h`.
pub const RAX_STOP_NONE: i32 = 0;
pub const RAX_STOP_COUNT: i32 = 1;
pub const RAX_STOP_UNTIL: i32 = 2;
pub const RAX_STOP_TIMEOUT: i32 = 3;
pub const RAX_STOP_STOPPED: i32 = 4;
pub const RAX_STOP_HLT: i32 = 5;
pub const RAX_STOP_IO_IN: i32 = 6;
pub const RAX_STOP_IO_OUT: i32 = 7;
pub const RAX_STOP_MMIO_READ: i32 = 8;
pub const RAX_STOP_MMIO_WRITE: i32 = 9;
pub const RAX_STOP_EXCEPTION: i32 = 10;
pub const RAX_STOP_INTERRUPT: i32 = 11;
pub const RAX_STOP_SHUTDOWN: i32 = 12;
pub const RAX_STOP_DEBUG: i32 = 13;
pub const RAX_STOP_ERROR: i32 = 14;
pub const RAX_STOP_SYSCALL: i32 = 15;

/// Sentinel `until` meaning "no until-address stop". Mirrors `RAX_NO_ADDR`.
pub const RAX_NO_ADDR: u64 = u64::MAX;

/// Description of why execution stopped. Mirrors `rax_exit` in `rax.h`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ExitInfo {
    pub reason: i32,
    pub status: i32,
    pub address: u64,
    pub value: u64,
    pub size: u32,
    pub port: u32,
    pub intno: u32,
    pub _reserved: u32,
}

impl ExitInfo {
    pub fn none() -> Self {
        ExitInfo {
            reason: RAX_STOP_NONE,
            status: 0,
            address: 0,
            value: 0,
            size: 0,
            port: 0,
            intno: 0,
            _reserved: 0,
        }
    }
    fn stop(reason: i32) -> Self {
        let mut e = ExitInfo::none();
        e.reason = reason;
        e
    }
}

enum Action {
    Continue,
    Stop(ExitInfo),
}

#[inline]
fn le_bytes(value: u64, size: usize) -> Vec<u8> {
    value.to_le_bytes()[..size.min(8)].to_vec()
}

/// Services a synchronous vCPU exit, dispatching the relevant hook if present.
/// Returns whether to continue execution or stop (with an exit descriptor).
///
/// SAFETY: `eptr` is a live engine pointer; this function holds no Rust borrow
/// across any callback invocation.
fn dispatch_exit(
    eptr: *mut Engine,
    exit: VcpuExit,
    io_in: &[SimpleHook<crate::hook::IoInCb>],
    io_out: &[SimpleHook<crate::hook::IoOutCb>],
    mmio_r: &[SimpleHook<crate::hook::MmioReadCb>],
    mmio_w: &[SimpleHook<crate::hook::MmioWriteCb>],
    intr: &[SimpleHook<crate::hook::IntrCb>],
) -> Action {
    match exit {
        VcpuExit::Hlt => Action::Stop(ExitInfo::stop(RAX_STOP_HLT)),
        VcpuExit::Shutdown | VcpuExit::SystemEvent { .. } => {
            Action::Stop(ExitInfo::stop(RAX_STOP_SHUTDOWN))
        }
        VcpuExit::IoIn { port, size } => {
            if let Some(h) = io_in.first() {
                let value = (h.cb)(eptr, port as u32, size as u32, h.user);
                let bytes = le_bytes(value, size as usize);
                unsafe {
                    (*eptr).vcpu.complete_io_in(&bytes);
                }
                Action::Continue
            } else {
                let mut e = ExitInfo::stop(RAX_STOP_IO_IN);
                e.port = port as u32;
                e.size = size as u32;
                Action::Stop(e)
            }
        }
        VcpuExit::IoInString { port, size, count } => {
            if let Some(h) = io_in.first() {
                let mut buf = Vec::with_capacity(count as usize * size as usize);
                for _ in 0..count {
                    let value = (h.cb)(eptr, port as u32, size as u32, h.user);
                    buf.extend_from_slice(&le_bytes(value, size as usize));
                }
                unsafe {
                    (*eptr).vcpu.complete_io_in(&buf);
                }
                Action::Continue
            } else {
                let mut e = ExitInfo::stop(RAX_STOP_IO_IN);
                e.port = port as u32;
                e.size = size as u32;
                e.value = count as u64;
                Action::Stop(e)
            }
        }
        VcpuExit::IoOut { port, data } => {
            let mut val = [0u8; 8];
            let n = data.len().min(8);
            val[..n].copy_from_slice(&data[..n]);
            let value = u64::from_le_bytes(val);
            if let Some(h) = io_out.first() {
                (h.cb)(eptr, port as u32, data.len() as u32, value, h.user);
                Action::Continue
            } else {
                let mut e = ExitInfo::stop(RAX_STOP_IO_OUT);
                e.port = port as u32;
                e.size = data.len() as u32;
                e.value = value;
                Action::Stop(e)
            }
        }
        VcpuExit::MmioRead { addr, size } => {
            if let Some(h) = mmio_r.first() {
                let value = (h.cb)(eptr, addr, size as u32, h.user);
                let bytes = le_bytes(value, size as usize);
                unsafe {
                    (*eptr).vcpu.complete_io_in(&bytes);
                }
                Action::Continue
            } else {
                let mut e = ExitInfo::stop(RAX_STOP_MMIO_READ);
                e.address = addr;
                e.size = size as u32;
                Action::Stop(e)
            }
        }
        VcpuExit::MmioWrite { addr, data } => {
            let mut val = [0u8; 8];
            let n = data.len().min(8);
            val[..n].copy_from_slice(&data[..n]);
            let value = u64::from_le_bytes(val);
            if let Some(h) = mmio_w.first() {
                (h.cb)(eptr, addr, data.len() as u32, value, h.user);
                Action::Continue
            } else {
                let mut e = ExitInfo::stop(RAX_STOP_MMIO_WRITE);
                e.address = addr;
                e.size = data.len() as u32;
                e.value = value;
                Action::Stop(e)
            }
        }
        // C API contexts currently construct software cores, whose MMIO hooks
        // use their existing memory interface. A native atomic exit requires
        // one device transaction, which separate legacy callbacks cannot imply.
        // Never misreport an unserviced transaction as a clean debugger stop.
        VcpuExit::MmioRmw { .. } => {
            let mut e = ExitInfo::stop(RAX_STOP_ERROR);
            e.status = RaxStatus::Fault as i32;
            Action::Stop(e)
        }
        VcpuExit::Exception(vector) => {
            if let Some(h) = intr.first() {
                (h.cb)(eptr, vector as u32, h.user);
                Action::Continue
            } else {
                let mut e = ExitInfo::stop(RAX_STOP_EXCEPTION);
                e.intno = vector as u32;
                Action::Stop(e)
            }
        }
        VcpuExit::Debug => Action::Stop(ExitInfo::stop(RAX_STOP_DEBUG)),
        // User-mode cores record the call they report; the run loop consumes
        // that record before dispatching exits. An unrecorded call is an
        // engine inconsistency, never a clean stop.
        VcpuExit::SystemCall => {
            let mut e = ExitInfo::stop(RAX_STOP_ERROR);
            e.status = RaxStatus::Fault as i32;
            Action::Stop(e)
        }
        VcpuExit::FailEntry { reason } => {
            let mut e = ExitInfo::stop(RAX_STOP_ERROR);
            e.status = RaxStatus::Fault as i32;
            e.value = reason;
            Action::Stop(e)
        }
        VcpuExit::InternalError => {
            let mut e = ExitInfo::stop(RAX_STOP_ERROR);
            e.status = RaxStatus::Fault as i32;
            Action::Stop(e)
        }
        VcpuExit::Unknown(_) => {
            let mut e = ExitInfo::stop(RAX_STOP_ERROR);
            e.status = RaxStatus::Fault as i32;
            Action::Stop(e)
        }
        // Debug-feature variants (GdbBreakpoint/GdbStep) and any future exits.
        #[allow(unreachable_patterns)]
        _ => Action::Stop(ExitInfo::stop(RAX_STOP_DEBUG)),
    }
}

/// Services a system call or exception a user-mode core reported.
///
/// A system call goes to the first syscall hook, which continues execution at
/// the resume address the PC already holds, or stops with `RAX_STOP_SYSCALL`.
/// An exception is recorded for `rax_emu_last_exception`, the PC is moved to
/// its architectural return address, and it goes to the first interrupt hook
/// (continuing at whatever PC the hook leaves) or stops with
/// `RAX_STOP_EXCEPTION`.
///
/// SAFETY: `eptr` is a live engine pointer; no Rust borrow of the engine is
/// held across a callback.
fn dispatch_user_trap(
    eptr: *mut Engine,
    trap: UserTrap,
    syscall: &[SimpleHook<crate::hook::SyscallCb>],
    intr: &[SimpleHook<crate::hook::IntrCb>],
) -> Action {
    match trap {
        UserTrap::Syscall { pc, len, insn, imm } => {
            {
                let e = unsafe { &mut *eptr };
                e.last_syscall = crate::user::RaxSyscallInfo {
                    flags: crate::user::RAX_SYSCALL_VALID,
                    instruction: insn,
                    pc,
                    resume_pc: e.vcpu.current_pc(),
                    size: len,
                    immediate: imm,
                    ..Default::default()
                };
            }
            match syscall.first() {
                Some(h) => {
                    (h.cb)(eptr, pc, insn, imm, h.user);
                    Action::Continue
                }
                None => {
                    let mut e = ExitInfo::stop(RAX_STOP_SYSCALL);
                    e.address = pc;
                    e.size = len;
                    e.port = insn;
                    e.intno = imm;
                    Action::Stop(e)
                }
            }
        }
        UserTrap::Exception {
            vector,
            pc,
            return_pc,
            syndrome,
            software,
            undefined,
        } => {
            {
                let e = unsafe { &mut *eptr };
                let mut flags = RAX_EXCEPTION_VALID;
                if syndrome.is_some() {
                    flags |= RAX_EXCEPTION_SYNDROME;
                }
                if software {
                    flags |= RAX_EXCEPTION_SOFTWARE;
                }
                e.last_exception = RaxExceptionInfo {
                    vector,
                    flags,
                    pc,
                    return_pc,
                    syndrome: syndrome.unwrap_or(0),
                    ..RaxExceptionInfo::default()
                };
                if e.vcpu.current_pc() != return_pc {
                    if let Err(err) = e.vcpu.set_current_pc(return_pc) {
                        let status = e.fail_engine(&err);
                        let mut info = ExitInfo::stop(RAX_STOP_ERROR);
                        info.address = pc;
                        info.status = status as i32;
                        return Action::Stop(info);
                    }
                }
            }
            match intr.first() {
                Some(h) => {
                    (h.cb)(eptr, vector, h.user);
                    Action::Continue
                }
                None => {
                    if undefined {
                        let e = unsafe { &mut *eptr };
                        e.last_fault.kind = crate::fault::RAX_FAULT_INVALID_INSTRUCTION;
                        e.last_fault.pc = pc;
                    }
                    let mut e = ExitInfo::stop(RAX_STOP_EXCEPTION);
                    e.address = pc;
                    e.intno = vector;
                    Action::Stop(e)
                }
            }
        }
    }
}

/// Whether the vCPU is halted. The x86 core's `run` also returns `Hlt` at
/// its periodic (about 1 ms) yield; only a set halted flag is a guest halt.
/// Cores without extended state report every `Hlt` as a halt.
fn really_halted(eptr: *mut Engine) -> bool {
    unsafe { (*eptr).vcpu.get_emulator_state() }.is_none_or(|state| state.halted)
}

/// The longest distance to the address of the next instruction. A larger one
/// makes the next instruction the first of a block.
const MAX_INSN_LEN: u64 = 15;

/// What the run loop has to see between two instructions.
struct Observation {
    /// Instructions in front of which it calls a hook, or could have to.
    stops: Arc<StopRanges>,
    /// The part of `stops` where each instruction runs alone, for two reasons.
    ///
    /// These are the ranges of block hooks, and the addresses from which an
    /// instruction can go on into them: the run loop has to know whether the next
    /// instruction follows this one. One that is reached from elsewhere is the
    /// first of a block.
    ///
    /// These are also the instructions of which a part can be in the range of a
    /// hook for fetches, which native code does not report.
    alone: StopRanges,
    /// The accesses that memory hooks have to see. The core returns behind the
    /// instruction that makes one.
    watch: Option<Arc<MemWatch>>,
    /// Whether every instruction runs alone.
    all: bool,
}

impl Observation {
    fn new(
        code_hooks: &[RangeHook<CodeCb>],
        block_hooks: &[RangeHook<CodeCb>],
        mem_hooks: &[MemHook],
    ) -> Self {
        let watched = |types: u32| {
            let hooks = mem_hooks.iter().filter(move |hook| hook.types & types != 0);
            StopRanges::new(hooks.map(MemHook::range))
        };
        let watch = MemWatch {
            data: watched(RAX_HOOK_MEM_READ | RAX_HOOK_MEM_WRITE),
            fetches: watched(RAX_HOOK_MEM_FETCH),
        };
        let blocks = block_hooks.iter().map(RangeHook::range);
        let fetches = watch.fetches.as_slice().iter().copied();
        let alone = StopRanges::new(
            blocks
                .chain(fetches)
                .map(|(first, last)| (first.saturating_sub(MAX_INSN_LEN), last)),
        );
        let code = code_hooks.iter().map(RangeHook::range);
        let stops = StopRanges::new(code.chain(alone.as_slice().iter().copied()));
        Self {
            stops: Arc::new(stops),
            alone,
            watch: (!mem_hooks.is_empty()).then(|| Arc::new(watch)),
            all: false,
        }
    }

    /// Tell the core of an engine what it has to stop for.
    fn install(&mut self, vcpu: &mut dyn VCpu) {
        // The core keeps the stops of the last run, which cost nothing when they
        // are the same in the next one.
        self.all = !vcpu.set_stop_ranges(&self.stops);
        match &self.watch {
            Some(watch) if vcpu.set_mem_watch(watch) => {}
            Some(_) => {
                // The accesses of an instruction are reported before the next one.
                vcpu.set_mem_recording(true);
                self.all = true;
            }
            None => vcpu.set_mem_recording(false),
        }
    }

    /// Whether any hook has to see an instruction.
    fn is_empty(&self) -> bool {
        !self.all && self.stops.is_empty() && self.watch.is_none()
    }

    /// Instructions that the core may execute from `pc` until it returns. It
    /// does so earlier in front of one of the `stops`.
    fn batch(&self, pc: u64) -> u64 {
        // The next instruction is a stop too if a range goes on behind this
        // address. A single step is the fastest way to it.
        let is_in_range = self.stops.contains(pc) && self.stops.contains(pc.wrapping_add(1));
        if self.all || is_in_range || self.alone.contains(pc) {
            1
        } else {
            STEP_BATCH
        }
    }
}

/// Core run loop. `set_begin` (if `Some`) loads PC before running; `until`
/// stops just before executing that address when `has_until`; `count` (if
/// non-zero) caps instructions; `timeout_us` (if non-zero) caps wall-clock
/// time. The number of instructions executed is written to `executed_out`.
///
/// SAFETY: `eptr` is a live engine pointer whose handle the caller has checked.
/// Only this thread uses the engine, except for its atomic stop flag, which is
/// read through a raw pointer. No Rust borrow of the engine is held across a
/// callback, and the core calls no callback while it executes a batch.
fn run_emulation(
    eptr: *mut Engine,
    set_begin: Option<u64>,
    until: u64,
    has_until: bool,
    count: u64,
    timeout_us: u64,
    executed_out: Option<&mut u64>,
) -> RaxStatus {
    // ---- setup (single transient borrow) ----
    let supports;
    let code_hooks;
    let block_hooks;
    let intr_hooks;
    let io_in_hooks;
    let io_out_hooks;
    let mmio_r_hooks;
    let mmio_w_hooks;
    let invalid_hooks;
    let mem_hooks;
    let syscall_hooks;
    let run_to_exit;
    let mut observation;
    {
        let e = unsafe { &mut *eptr };
        e.clear_err();
        e.last_exit = ExitInfo::none();
        e.last_fault = crate::fault::RaxFaultInfo::default();
        e.last_exception = RaxExceptionInfo::default();
        e.last_syscall = crate::user::RaxSyscallInfo::default();
        e.clear_stop();
        e.set_running(true);
        if let Some(b) = set_begin {
            // An explicit start resumes a halted or waiting vCPU at `begin`;
            // a bare step does not.
            e.vcpu.wake();
            if let Err(err) = e.vcpu.set_current_pc(b) {
                e.set_running(false);
                return e.fail_engine(&err);
            }
        }
        supports = e.vcpu.supports_stepping();
        code_hooks = e.hooks.code.clone();
        block_hooks = e.hooks.block.clone();
        intr_hooks = e.hooks.intr.clone();
        io_in_hooks = e.hooks.io_in.clone();
        io_out_hooks = e.hooks.io_out.clone();
        mmio_r_hooks = e.hooks.mmio_read.clone();
        mmio_w_hooks = e.hooks.mmio_write.clone();
        invalid_hooks = e.hooks.invalid.clone();
        mem_hooks = e.hooks.mem.clone();
        syscall_hooks = e.hooks.syscall.clone();
        // The `run` of the other cores ends with exits that are not guest
        // events, so those engines always execute batches.
        run_to_exit = !supports || e.arch == RaxArch::X86;
        observation = Observation::new(&code_hooks, &block_hooks, &mem_hooks);
        observation.install(&mut *e.vcpu);
        if !mem_hooks.is_empty() {
            // The core did not observe these addresses until now.
            e.owner_changes = OwnerChanges::Possible;
        }
    }

    let until_address = has_until.then_some(until);
    let is_limited = count != 0 || has_until || timeout_us != 0;
    let want_step = supports && (is_limited || !observation.is_empty() || !run_to_exit);
    let mut mem_records: Vec<MemRecord> = Vec::new();

    let start = Instant::now();
    let mut executed: u64 = 0;
    let mut block_pending = true;
    // Definitely assigned on every loop-exit path before the teardown reads it.
    let mut exit_info: ExitInfo;
    let mut ret = RaxStatus::Ok;

    let timed_out = |start: &Instant| -> bool {
        timeout_us != 0 && (start.elapsed().as_micros() as u64) >= timeout_us
    };
    let stopped = |eptr: *mut Engine| -> bool {
        unsafe {
            (*std::ptr::addr_of!((*eptr).stop_flag)).load(std::sync::atomic::Ordering::Acquire)
        }
    };

    if want_step {
        'step: loop {
            let pc = unsafe { (*eptr).vcpu.current_pc() };

            if stopped(eptr) {
                exit_info = ExitInfo::stop(RAX_STOP_STOPPED);
                exit_info.address = pc;
                break;
            }
            if has_until && pc == until {
                exit_info = ExitInfo::stop(RAX_STOP_UNTIL);
                exit_info.address = pc;
                break;
            }
            if count != 0 && executed >= count {
                exit_info = ExitInfo::stop(RAX_STOP_COUNT);
                exit_info.address = pc;
                exit_info.value = executed;
                break;
            }
            if timed_out(&start) {
                exit_info = ExitInfo::stop(RAX_STOP_TIMEOUT);
                exit_info.address = pc;
                exit_info.value = executed;
                break;
            }

            // Block-entry hooks.
            if block_pending {
                for h in &block_hooks {
                    if h.matches(pc) {
                        (h.cb)(eptr, pc, 0, h.user);
                    }
                }
                block_pending = false;
                if stopped(eptr) {
                    exit_info = ExitInfo::stop(RAX_STOP_STOPPED);
                    exit_info.address = pc;
                    break;
                }
            }

            // Per-instruction code hooks.
            for h in &code_hooks {
                if h.matches(pc) {
                    (h.cb)(eptr, pc, 0, h.user);
                }
            }
            if stopped(eptr) {
                exit_info = ExitInfo::stop(RAX_STOP_STOPPED);
                exit_info.address = pc;
                break;
            }

            // The core may execute several instructions up to the next one that
            // somebody observes, and reports the one that produced an exit. The
            // hooks may have changed the PC.
            let first_pc = unsafe { (*eptr).vcpu.current_pc() };
            let mut pc = first_pc;
            let batch = observation.batch(first_pc);
            let budget = if count != 0 {
                batch.min(count - executed)
            } else {
                batch
            };
            let before = unsafe { (*eptr).vcpu.instruction_count() };
            let res = {
                let e = unsafe { &mut *eptr };
                // No function of the API has control during the call.
                match std::mem::replace(&mut e.owner_changes, OwnerChanges::None) {
                    OwnerChanges::Possible => e.vcpu.step_insns(budget, until_address, &mut pc),
                    OwnerChanges::None => e.vcpu.continue_insns(budget, until_address, &mut pc),
                }
            };
            let after = unsafe { (*eptr).vcpu.instruction_count() };
            executed = executed.saturating_add(after.wrapping_sub(before));

            // Surface the memory accesses the last instruction made (re-entrancy
            // is safe: we hold no Rust borrow of the engine here).
            if !mem_hooks.is_empty() {
                mem_records.clear();
                unsafe {
                    (*eptr).vcpu.drain_mem_records(&mut mem_records);
                }
                fire_mem_hooks(eptr, &mem_hooks, &mem_records);
            }

            // A user-mode system call or exception, whatever shape the step
            // result took.
            let trap = unsafe { (*eptr).vcpu.take_user_trap() };
            if let Some(trap) = trap {
                match dispatch_user_trap(eptr, trap, &syscall_hooks, &intr_hooks) {
                    Action::Continue => {}
                    Action::Stop(info) => {
                        exit_info = info;
                        break 'step;
                    }
                }
            } else {
                match res {
                    Ok(None) => {}
                    Ok(Some(exit)) => {
                        match dispatch_exit(
                            eptr,
                            exit,
                            &io_in_hooks,
                            &io_out_hooks,
                            &mmio_r_hooks,
                            &mmio_w_hooks,
                            &intr_hooks,
                        ) {
                            Action::Continue => {}
                            Action::Stop(mut info) => {
                                if info.address == 0 {
                                    info.address = pc;
                                }
                                exit_info = info;
                                break 'step;
                            }
                        }
                    }
                    Err(err) => {
                        let s = crate::status::status_from_engine_error(&err);
                        let msg = err.to_string();
                        unsafe {
                            (*eptr).err_msg = msg;
                            (*eptr).last_fault = crate::fault::RaxFaultInfo::from_error(pc, &err);
                            (*eptr).last_fault.retired_instructions = executed;
                        }
                        if let Some(h) = invalid_hooks.first() {
                            let handled = (h.cb)(eptr, pc, h.user);
                            if handled != 0 {
                                unsafe {
                                    (*eptr).last_fault = crate::fault::RaxFaultInfo::default();
                                }
                                continue 'step;
                            }
                        }
                        let mut info = ExitInfo::stop(RAX_STOP_ERROR);
                        info.address = pc;
                        info.status = s as i32;
                        exit_info = info;
                        ret = s;
                        break 'step;
                    }
                }
            }

            // Block-boundary detection for the next iteration: a non-sequential
            // PC change (backward, or beyond one max-length instruction ahead)
            // marks the next instruction as a block head. The last instruction of
            // a longer batch is too far away from all addresses with a block
            // hook to go on into one of them.
            let new_pc = unsafe { (*eptr).vcpu.current_pc() };
            let end_of_block = first_pc.wrapping_add(MAX_INSN_LEN);
            if batch != 1 || new_pc < first_pc || new_pc > end_of_block {
                block_pending = true;
            }
        }
    } else {
        // Run-to-exit mode (also the only mode for non-stepping backends).
        loop {
            if stopped(eptr) {
                exit_info = ExitInfo::stop(RAX_STOP_STOPPED);
                break;
            }
            if timed_out(&start) {
                exit_info = ExitInfo::stop(RAX_STOP_TIMEOUT);
                break;
            }
            let before = unsafe { (*eptr).vcpu.instruction_count() };
            unsafe { (*eptr).owner_changes = OwnerChanges::Possible };
            let res = unsafe { (*eptr).vcpu.run() };
            let after = unsafe { (*eptr).vcpu.instruction_count() };
            executed = executed.saturating_add(after.wrapping_sub(before));
            let pc = unsafe { (*eptr).vcpu.current_pc() };
            if stopped(eptr) {
                exit_info = ExitInfo::stop(RAX_STOP_STOPPED);
                exit_info.address = pc;
                break;
            }
            let trap = unsafe { (*eptr).vcpu.take_user_trap() };
            if let Some(trap) = trap {
                match dispatch_user_trap(eptr, trap, &syscall_hooks, &intr_hooks) {
                    Action::Continue => continue,
                    Action::Stop(info) => {
                        exit_info = info;
                        break;
                    }
                }
            }
            match res {
                // A periodic yield, not a guest halt: keep running.
                Ok(VcpuExit::Hlt) if !really_halted(eptr) => {}
                Ok(exit) => match dispatch_exit(
                    eptr,
                    exit,
                    &io_in_hooks,
                    &io_out_hooks,
                    &mmio_r_hooks,
                    &mmio_w_hooks,
                    &intr_hooks,
                ) {
                    Action::Continue => {}
                    Action::Stop(mut info) => {
                        if info.address == 0 {
                            info.address = pc;
                        }
                        exit_info = info;
                        break;
                    }
                },
                Err(err) => {
                    let s = crate::status::status_from_engine_error(&err);
                    let msg = err.to_string();
                    unsafe {
                        (*eptr).err_msg = msg;
                        (*eptr).last_fault = crate::fault::RaxFaultInfo::from_error(pc, &err);
                        (*eptr).last_fault.retired_instructions = executed;
                    }
                    if let Some(h) = invalid_hooks.first() {
                        let handled = (h.cb)(eptr, pc, h.user);
                        if handled != 0 {
                            unsafe {
                                (*eptr).last_fault = crate::fault::RaxFaultInfo::default();
                            }
                            continue;
                        }
                    }
                    let mut info = ExitInfo::stop(RAX_STOP_ERROR);
                    info.address = pc;
                    info.status = s as i32;
                    exit_info = info;
                    ret = s;
                    break;
                }
            }
        }
    }

    // ---- teardown (single transient borrow) ----
    // For non-I/O control stops, `value` is an unambiguous retired-step
    // count. I/O/MMIO exits retain their protocol-specific value.
    if matches!(
        exit_info.reason,
        RAX_STOP_COUNT
            | RAX_STOP_UNTIL
            | RAX_STOP_TIMEOUT
            | RAX_STOP_STOPPED
            | RAX_STOP_HLT
            | RAX_STOP_EXCEPTION
            | RAX_STOP_SHUTDOWN
            | RAX_STOP_DEBUG
            | RAX_STOP_ERROR
            | RAX_STOP_SYSCALL
    ) {
        exit_info.value = executed;
    }
    {
        let e = unsafe { &mut *eptr };
        e.set_running(false);
        e.last_exit = exit_info;
        e.last_fault.retired_instructions = executed;
        // User-mode exceptions classify undefined instructions per
        // architecture as they are dispatched.
        if !e.is_user() && exit_info.reason == RAX_STOP_EXCEPTION && exit_info.intno == 6 {
            e.last_fault.kind = crate::fault::RAX_FAULT_INVALID_INSTRUCTION;
            e.last_fault.pc = exit_info.address;
        }
        if !mem_hooks.is_empty() {
            e.vcpu.set_mem_recording(false);
            e.owner_changes = OwnerChanges::Possible;
        }
        if let Some(out) = executed_out {
            *out = executed;
        }
    }
    ret
}

// ===========================================================================
// FFI: run control
// ===========================================================================

/// Runs from `begin` until one of the stop conditions is met:
///   * `count` instructions retired (0 = unlimited),
///   * PC reaches `until` (pass `RAX_NO_ADDR` for none),
///   * `timeout_us` microseconds elapse (0 = none),
///   * `rax_emu_stop` is called from a hook,
///   * the guest halts / an unhandled exit or fault occurs.
///
/// Returns `RAX_OK` for any clean stop (inspect `rax_emu_last_exit` for the
/// reason) and an error status for an unrecoverable guest/engine fault.
#[unsafe(no_mangle)]
pub extern "C" fn rax_emu_start(
    engine: *mut Engine,
    begin: u64,
    until: u64,
    timeout_us: u64,
    count: u64,
) -> RaxStatus {
    guard(|| {
        // SAFETY: One thread drives a handle at a time. The reference ends in
        // this statement, so a hook that calls this function again finds the
        // engine without another borrow.
        let valid = unsafe { engine_to_read(engine) }.is_some();
        if !valid {
            return RaxStatus::Handle;
        }
        if unsafe { (*engine).is_running() } {
            return unsafe { (*engine).fail(RaxStatus::State, "engine is already running") };
        }
        let has_until = until != RAX_NO_ADDR;
        run_emulation(
            engine,
            Some(begin),
            until,
            has_until,
            count,
            timeout_us,
            None,
        )
    })
}

/// Steps `count` instructions from the current PC (no PC reload, no `until`),
/// writing the number actually executed to `*executed` if non-NULL. `count==0`
/// is treated as 1.
#[unsafe(no_mangle)]
pub extern "C" fn rax_emu_step(engine: *mut Engine, count: u64, executed: *mut u64) -> RaxStatus {
    guard(|| {
        // SAFETY: As in `rax_emu_start`.
        let valid = unsafe { engine_to_read(engine) }.is_some();
        if !valid {
            return RaxStatus::Handle;
        }
        if unsafe { (*engine).is_running() } {
            return unsafe { (*engine).fail(RaxStatus::State, "engine is already running") };
        }
        if !unsafe { (*engine).vcpu.supports_stepping() } {
            return unsafe {
                (*engine).fail(
                    RaxStatus::Unsupported,
                    "this backend does not support stepping",
                )
            };
        }
        let n = if count == 0 { 1 } else { count };
        let mut done: u64 = 0;
        let st = run_emulation(engine, None, RAX_NO_ADDR, false, n, 0, Some(&mut done));
        if !executed.is_null() {
            unsafe {
                *executed = done;
            }
        }
        st
    })
}

/// Requests that the running loop stop at the next safe point. Safe to call
/// either from within a hook callback or asynchronously from another thread
/// while `rax_emu_start` / `rax_emu_step` is executing.
#[unsafe(no_mangle)]
pub extern "C" fn rax_emu_stop(engine: *mut Engine) -> RaxStatus {
    guard(|| unsafe { crate::engine::stop_engine_atomic(engine) })
}

/// Copies the most recent stop/exit descriptor into `*out`.
#[unsafe(no_mangle)]
pub extern "C" fn rax_emu_last_exit(engine: *const Engine, out: *mut ExitInfo) -> RaxStatus {
    guard(|| {
        let e = match unsafe { crate::engine::engine_ref(engine) } {
            Some(e) => e,
            None => return RaxStatus::Handle,
        };
        if out.is_null() {
            return RaxStatus::Arg;
        }
        unsafe {
            *out = e.last_exit;
        }
        RaxStatus::Ok
    })
}

/// Returns the total number of instructions retired by the vCPU, or 0.
#[unsafe(no_mangle)]
pub extern "C" fn rax_emu_icount(engine: *const Engine) -> u64 {
    crate::guard_val(0, || match unsafe { crate::engine::engine_ref(engine) } {
        Some(e) => e
            .icount_base
            .saturating_add(e.vcpu.instruction_count().saturating_sub(e.icount_origin)),
        None => 0,
    })
}

// ===========================================================================
// FFI: interrupt injection
// ===========================================================================

/// Injects a maskable interrupt with `vector` into the guest. Returns
/// `RAX_OK` if delivered, `RAX_ERR_STATE` if interrupts are currently masked.
#[unsafe(no_mangle)]
pub extern "C" fn rax_interrupt(engine: *mut Engine, vector: u32) -> RaxStatus {
    guard(|| {
        let e = match unsafe { engine_mut(engine) } {
            Some(e) => e,
            None => return RaxStatus::Handle,
        };
        e.clear_err();
        if e.is_user() {
            return e.fail(
                RaxStatus::Unsupported,
                "user mode has no asynchronous interrupts",
            );
        }
        match e.vcpu.inject_interrupt(vector as u8) {
            Ok(true) => RaxStatus::Ok,
            Ok(false) => e.fail(RaxStatus::State, "interrupts are masked"),
            Err(err) => e.fail_engine(&err),
        }
    })
}

/// Injects a non-maskable interrupt into the guest.
#[unsafe(no_mangle)]
pub extern "C" fn rax_nmi(engine: *mut Engine) -> RaxStatus {
    guard(|| {
        let e = match unsafe { engine_mut(engine) } {
            Some(e) => e,
            None => return RaxStatus::Handle,
        };
        e.clear_err();
        if e.is_user() {
            return e.fail(
                RaxStatus::Unsupported,
                "user mode has no asynchronous interrupts",
            );
        }
        match e.vcpu.inject_nmi() {
            Ok(_) => RaxStatus::Ok,
            Err(err) => e.fail_engine(&err),
        }
    })
}

/// Returns non-zero if the guest can currently accept a maskable interrupt.
#[unsafe(no_mangle)]
pub extern "C" fn rax_can_interrupt(engine: *const Engine) -> c_int {
    crate::guard_val(0, || match unsafe { crate::engine::engine_ref(engine) } {
        Some(e) => (!e.is_user() && e.vcpu.can_inject_interrupt()) as c_int,
        None => 0,
    })
}

#[cfg(all(test, feature = "guest-x86_64"))]
mod multithreading_tests {
    use super::*;
    use crate::arch::{RAX_MODE_64, RaxArch};
    use crate::engine::{rax_engine_close, rax_engine_open};
    use crate::mem::rax_mem_write;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
    use std::time::Duration;

    #[test]
    fn cross_thread_rax_emu_stop_interrupts_running_engine() {
        let mut engine: *mut Engine = std::ptr::null_mut();
        assert_eq!(
            rax_engine_open(RaxArch::X86 as c_int, RAX_MODE_64, &mut engine),
            RaxStatus::Ok
        );
        // `inc rax; jmp -3` infinite loop at 0x1000
        let spin: [u8; 5] = [0x48, 0xff, 0xc0, 0xeb, 0xfb];
        assert_eq!(
            rax_mem_write(engine, 0x1000, spin.as_ptr(), spin.len()),
            RaxStatus::Ok
        );
        let shared = Arc::new(AtomicPtr::new(engine));
        let has_ended = Arc::new(AtomicBool::new(false));
        let (bg, bg_ended) = (shared.clone(), has_ended.clone());
        // A run ignores a request from before its start, which a busy host can
        // delay. The request is therefore repeated until the run has ended.
        let stopper = std::thread::spawn(move || {
            while !bg_ended.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(20));
                assert_eq!(rax_emu_stop(bg.load(Ordering::Acquire)), RaxStatus::Ok);
            }
        });
        let status = rax_emu_start(engine, 0x1000, RAX_NO_ADDR, 5_000_000, 0);
        has_ended.store(true, Ordering::Release);
        stopper.join().unwrap();
        assert_eq!(status, RaxStatus::Ok);
        let mut exit = ExitInfo::none();
        assert_eq!(rax_emu_last_exit(engine, &mut exit), RaxStatus::Ok);
        assert_eq!(exit.reason, RAX_STOP_STOPPED);
        rax_engine_close(engine);
    }
}
