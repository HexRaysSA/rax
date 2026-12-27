//! Multi-vCPU virtual machine C API (`rax_vm_*`, ABI 1.20).
//!
//! Unlike single-vCPU [`crate::engine::Engine`], an [`RaxVm`] owns `1..=64`
//! architectural vCPUs sharing one coherent physical [`GuestMemoryMmap`] (with
//! shared `AtomicRam` / `MemoryDomain` exclusive monitors and code-page
//! invalidation).
//!
//! `rax_vm_run` drives all vCPUs concurrently on 1:1 host OS threads (in
//! `RAX_THREADING_AUTO` / `RAX_THREADING_PARALLEL` mode when `vcpu_count > 1`)
//! or deterministically round-robin on the calling thread (in
//! `RAX_THREADING_DETERMINISTIC` mode or when `vcpu_count == 1`).
//!
//! A vCPU gets a budget of instructions at a time, which it can spend in native
//! code. It looks for stop requests between two budgets. A deterministic turn
//! is 64 instructions of each vCPU, or [`STEP_BATCH`] when only one is left.
//!
//! `rax_vm_stop` and `rax_vm_vcpu_kick` are explicitly thread-safe and may be
//! called from any OS thread while `rax_vm_run` is executing.

use std::os::raw::{c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use rax_engine::error::Error;
use rax_engine::vm::memory::ordering;
use rax_engine::vm::memory::vm::{Bytes, GuestAddress, GuestMemoryMmap};
use rax_engine::vm::sync::{VcpuKick, kick_bits};
use rax_engine::vm::vcpu::{OwnerChanges, VcpuExit};
use rax_model_riscv::RiscVConfig;

use crate::arch::{self, RaxArch};
use crate::engine::{DEFAULT_MEM_SIZE, PAGE, RAX_OPEN_NO_DEFAULT_STATE};
use crate::guard;
use crate::mem::{RAX_PROT_ALL, Region, alloc_backing};
use crate::run::{
    ExitInfo, RAX_STOP_COUNT, RAX_STOP_DEBUG, RAX_STOP_ERROR, RAX_STOP_EXCEPTION, RAX_STOP_HLT,
    RAX_STOP_IO_IN, RAX_STOP_IO_OUT, RAX_STOP_MMIO_READ, RAX_STOP_MMIO_WRITE, RAX_STOP_SHUTDOWN,
    RAX_STOP_STOPPED, RAX_STOP_SYSCALL, RAX_STOP_TIMEOUT, STEP_BATCH,
};
use crate::status::RaxStatus;
use crate::user::RegionTranslation;
use crate::vcpu::{UserTrap, Vcpu};

const VM_MAGIC: u64 = 0x5241_5856_4D30_3031; // "RAXVM001"

/// Maximum vCPUs supported by one [`RaxVm`] handle. Mirrors `RAX_VM_MAX_VCPUS`.
pub const RAX_VM_MAX_VCPUS: u32 = 64;

/// Threading policies for [`RaxVmConfig::threading_mode`].
/// Mirror `RAX_THREADING_*` in `rax.h`.
pub const RAX_THREADING_AUTO: u32 = 0;
pub const RAX_THREADING_PARALLEL: u32 = 1;
pub const RAX_THREADING_DETERMINISTIC: u32 = 2;

/// Configuration struct for [`rax_vm_open`]. Mirrors `rax_vm_config` in `rax.h`.
///
/// Naturally aligned, zero implicit padding (56 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RaxVmConfig {
    pub size: u32,
    pub arch: i32,
    pub mode: u32,
    pub vcpu_count: u32,
    pub mem_base: u64,
    pub mem_size: u64,
    pub mem_perms: u32,
    pub flags: u32,
    pub threading_mode: u32,
    pub _reserved: u32,
    pub riscv_ext: u64,
}

const RAX_VM_CONFIG_BASE_SIZE: usize = 48;
const RAX_VM_CONFIG_FULL_SIZE: usize = core::mem::size_of::<RaxVmConfig>();

/// Opaque multi-vCPU virtual machine handle (`rax_vm *`).
pub struct RaxVm {
    magic: AtomicU64,
    arch: RaxArch,
    mode: u32,
    threading_mode: u32,
    flags: u32,
    riscv_config: Option<RiscVConfig>,
    regions: Vec<Region>,
    mem: Arc<GuestMemoryMmap>,
    translation: Option<Arc<RegionTranslation>>,
    vcpus: Vec<Vcpu>,
    kicks: RwLock<Vec<Option<Arc<VcpuKick>>>>,
    last_exits: Vec<ExitInfo>,
    stop_flag: AtomicBool,
    running: AtomicBool,
}

unsafe fn vm_mut<'a>(p: *mut RaxVm) -> Option<&'a mut RaxVm> {
    if p.is_null() {
        return None;
    }
    let magic = unsafe { (*std::ptr::addr_of!((*p).magic)).load(Ordering::Acquire) };
    if magic != VM_MAGIC {
        return None;
    }
    Some(unsafe { &mut *p })
}

unsafe fn vm_ref<'a>(p: *const RaxVm) -> Option<&'a RaxVm> {
    if p.is_null() {
        return None;
    }
    let magic = unsafe { (*std::ptr::addr_of!((*p).magic)).load(Ordering::Acquire) };
    if magic != VM_MAGIC {
        return None;
    }
    Some(unsafe { &*p })
}

impl RaxVm {
    fn range_mapped(&self, addr: u64, len: u64) -> bool {
        if len == 0 {
            return true;
        }
        let Some(end) = addr.checked_add(len) else {
            return false;
        };
        let mut cur = addr;
        for r in &self.regions {
            let rend = r.base + r.size;
            if rend <= cur {
                continue;
            }
            if r.base > cur {
                return false;
            }
            if rend >= end {
                return true;
            }
            cur = rend;
        }
        cur >= end
    }

    fn refresh_kicks(&self) {
        if let Ok(mut guard) = self.kicks.write() {
            *guard = self.vcpus.iter().map(|v| v.kick_handle()).collect();
        }
    }

    fn clear_stops(&self) {
        self.stop_flag.store(false, Ordering::Release);
        if let Ok(guard) = self.kicks.read() {
            for k in guard.iter().flatten() {
                k.take(kick_bits::STOP);
            }
        }
    }
}

fn exit_from_vcpu_exit(exit: VcpuExit, pc: u64) -> ExitInfo {
    let mut info = ExitInfo::none();
    info.address = pc;
    match exit {
        VcpuExit::Hlt => info.reason = RAX_STOP_HLT,
        VcpuExit::Shutdown | VcpuExit::SystemEvent { .. } => info.reason = RAX_STOP_SHUTDOWN,
        VcpuExit::IoIn { port, size } => {
            info.reason = RAX_STOP_IO_IN;
            info.port = port as u32;
            info.size = size as u32;
        }
        VcpuExit::IoInString { port, size, count } => {
            info.reason = RAX_STOP_IO_IN;
            info.port = port as u32;
            info.size = size as u32;
            info.value = count as u64;
        }
        VcpuExit::IoOut { port, data } => {
            let mut val = [0u8; 8];
            let n = data.len().min(8);
            val[..n].copy_from_slice(&data[..n]);
            info.reason = RAX_STOP_IO_OUT;
            info.port = port as u32;
            info.size = data.len() as u32;
            info.value = u64::from_le_bytes(val);
        }
        VcpuExit::MmioRead { addr, size } => {
            info.reason = RAX_STOP_MMIO_READ;
            info.address = addr;
            info.size = size as u32;
        }
        VcpuExit::MmioWrite { addr, data } => {
            let mut val = [0u8; 8];
            let n = data.len().min(8);
            val[..n].copy_from_slice(&data[..n]);
            info.reason = RAX_STOP_MMIO_WRITE;
            info.address = addr;
            info.size = data.len() as u32;
            info.value = u64::from_le_bytes(val);
        }
        VcpuExit::Exception(vector) => {
            info.reason = RAX_STOP_EXCEPTION;
            info.intno = vector as u32;
        }
        VcpuExit::Debug => info.reason = RAX_STOP_DEBUG,
        VcpuExit::SystemCall => info.reason = RAX_STOP_SYSCALL,
        VcpuExit::FailEntry { reason } => {
            info.reason = RAX_STOP_ERROR;
            info.status = RaxStatus::Fault as i32;
            info.value = reason;
        }
        VcpuExit::MmioRmw { .. } | VcpuExit::InternalError | VcpuExit::Unknown(_) => {
            info.reason = RAX_STOP_ERROR;
            info.status = RaxStatus::Fault as i32;
        }
        #[allow(unreachable_patterns)]
        _ => info.reason = RAX_STOP_DEBUG,
    }
    info
}

fn exit_from_user_trap(trap: UserTrap) -> ExitInfo {
    let mut info = ExitInfo::none();
    match trap {
        UserTrap::Syscall { pc, len, insn, imm } => {
            info.reason = RAX_STOP_SYSCALL;
            info.address = pc;
            info.size = len;
            info.port = insn;
            info.intno = imm;
        }
        UserTrap::Exception { vector, pc, .. } => {
            info.reason = RAX_STOP_EXCEPTION;
            info.address = pc;
            info.intno = vector;
        }
    }
    info
}

/// Executes up to `budget` instructions. Returns how many, the address of the
/// one that produced the result, and the result. An instruction that enters an
/// exception of the guest instead of completing counts, too. A loop of such
/// instructions reaches the end of the budget, and the count does not depend on
/// the length of the batches.
fn step_batch(
    vcpu: &mut Vcpu,
    budget: u64,
    changes: OwnerChanges,
) -> (u64, u64, Result<Option<VcpuExit>, Error>) {
    let start = vcpu.current_pc();
    let mut attempted = start;
    let before = vcpu.instruction_count();
    let entries_before = vcpu.exception_entries();
    let result = match changes {
        OwnerChanges::Possible => vcpu.step_insns(budget, None, &mut attempted),
        OwnerChanges::None => vcpu.continue_insns(budget, None, &mut attempted),
    };
    let completed = vcpu.instruction_count().wrapping_sub(before);
    let entries = vcpu.exception_entries().wrapping_sub(entries_before);
    // An instruction that ends the batch without completing, such as a
    // breakpoint or a faulting access, counts as well. The PC is still at it.
    // It is not counted twice if its core, which steps one instruction at a
    // time, has counted it.
    let is_incomplete = !matches!(result, Ok(None))
        && attempted == vcpu.current_pc()
        && (completed + entries != 1 || attempted != start);
    // An interrupt or the end of a wait completes nothing, but is a step.
    let steps = (completed + entries + u64::from(is_incomplete)).max(1);
    (steps, attempted, result)
}

fn run_single_vcpu_worker(
    vcpu: &mut Vcpu,
    stop_flag: &AtomicBool,
    max_insns: u64,
    timeout_us: u64,
    start: Instant,
) -> (RaxStatus, ExitInfo) {
    let supports_step = vcpu.supports_stepping();
    let mut executed: u64 = 0;

    let timed_out = || timeout_us != 0 && (start.elapsed().as_micros() as u64) >= timeout_us;

    if supports_step {
        // The owner of the VM has no control until the run ends.
        let mut changes = OwnerChanges::Possible;
        loop {
            let pc = vcpu.current_pc();
            if stop_flag.load(Ordering::Acquire) {
                let mut info = ExitInfo::none();
                info.reason = RAX_STOP_STOPPED;
                info.address = pc;
                info.value = executed;
                return (RaxStatus::Ok, info);
            }
            if max_insns != 0 && executed >= max_insns {
                let mut info = ExitInfo::none();
                info.reason = RAX_STOP_COUNT;
                info.address = pc;
                info.value = executed;
                return (RaxStatus::Ok, info);
            }
            if timed_out() {
                let mut info = ExitInfo::none();
                info.reason = RAX_STOP_TIMEOUT;
                info.address = pc;
                info.value = executed;
                return (RaxStatus::Ok, info);
            }
            let budget = if max_insns != 0 {
                STEP_BATCH.min(max_insns - executed)
            } else {
                STEP_BATCH
            };
            let (steps, pc, res) = step_batch(vcpu, budget, changes);
            changes = OwnerChanges::None;
            executed = executed.saturating_add(steps);

            if let Some(trap) = vcpu.take_user_trap() {
                let mut info = exit_from_user_trap(trap);
                info.value = executed;
                return (RaxStatus::Ok, info);
            }
            match res {
                Ok(None) => {}
                Ok(Some(exit)) => {
                    let mut info = exit_from_vcpu_exit(exit, vcpu.current_pc());
                    if matches!(
                        info.reason,
                        RAX_STOP_HLT
                            | RAX_STOP_SHUTDOWN
                            | RAX_STOP_EXCEPTION
                            | RAX_STOP_DEBUG
                            | RAX_STOP_SYSCALL
                    ) {
                        info.value = executed;
                    }
                    return (RaxStatus::Ok, info);
                }
                Err(err) => {
                    let st = crate::status::status_from_engine_error(&err);
                    let mut info = ExitInfo::none();
                    info.reason = RAX_STOP_ERROR;
                    info.status = st as i32;
                    info.address = pc;
                    info.value = executed;
                    return (st, info);
                }
            }
        }
    } else {
        loop {
            if stop_flag.load(Ordering::Acquire) {
                let mut info = ExitInfo::none();
                info.reason = RAX_STOP_STOPPED;
                info.address = vcpu.current_pc();
                info.value = executed;
                return (RaxStatus::Ok, info);
            }
            if timed_out() {
                let mut info = ExitInfo::none();
                info.reason = RAX_STOP_TIMEOUT;
                info.address = vcpu.current_pc();
                info.value = executed;
                return (RaxStatus::Ok, info);
            }
            let before = vcpu.instruction_count();
            let res = vcpu.run();
            let after = vcpu.instruction_count();
            executed = executed.saturating_add(after.wrapping_sub(before));
            let pc = vcpu.current_pc();
            if stop_flag.load(Ordering::Acquire) {
                let mut info = ExitInfo::none();
                info.reason = RAX_STOP_STOPPED;
                info.address = pc;
                info.value = executed;
                return (RaxStatus::Ok, info);
            }
            if let Some(trap) = vcpu.take_user_trap() {
                let mut info = exit_from_user_trap(trap);
                info.value = executed;
                return (RaxStatus::Ok, info);
            }
            match res {
                Ok(exit) => {
                    let mut info = exit_from_vcpu_exit(exit, pc);
                    if matches!(
                        info.reason,
                        RAX_STOP_HLT
                            | RAX_STOP_SHUTDOWN
                            | RAX_STOP_EXCEPTION
                            | RAX_STOP_DEBUG
                            | RAX_STOP_SYSCALL
                    ) {
                        info.value = executed;
                    }
                    return (RaxStatus::Ok, info);
                }
                Err(err) => {
                    let st = crate::status::status_from_engine_error(&err);
                    let mut info = ExitInfo::none();
                    info.reason = RAX_STOP_ERROR;
                    info.status = st as i32;
                    info.address = pc;
                    info.value = executed;
                    return (st, info);
                }
            }
        }
    }
}

fn run_deterministic_rr(
    vcpus: &mut [Vcpu],
    last_exits: &mut [ExitInfo],
    stop_flag: &AtomicBool,
    max_insns: u64,
    timeout_us: u64,
    start: Instant,
) -> RaxStatus {
    const SLICE: u64 = 64;
    let n = vcpus.len();
    let mut executed = vec![0u64; n];
    let mut done = vec![false; n];
    // The owner of the VM has no control until the run ends.
    let mut changes = vec![OwnerChanges::Possible; n];
    let mut first_err = RaxStatus::Ok;

    let timed_out = || timeout_us != 0 && (start.elapsed().as_micros() as u64) >= timeout_us;

    loop {
        if done.iter().all(|&d| d) {
            break;
        }
        for i in 0..n {
            if done[i] {
                continue;
            }
            let vcpu = &mut vcpus[i];
            if !vcpu.supports_stepping() {
                let (st, info) =
                    run_single_vcpu_worker(vcpu, stop_flag, max_insns, timeout_us, start);
                last_exits[i] = info;
                done[i] = true;
                if st != RaxStatus::Ok && first_err == RaxStatus::Ok {
                    first_err = st;
                }
                continue;
            }
            // No other vCPU can observe where the turns of the last one end.
            let is_last = done.iter().filter(|&&d| !d).count() == 1;
            let turn = if is_last { STEP_BATCH } else { SLICE };
            let budget = if max_insns != 0 {
                turn.min(max_insns.saturating_sub(executed[i]))
            } else {
                turn
            };
            if max_insns != 0 && budget == 0 {
                let mut info = ExitInfo::none();
                info.reason = RAX_STOP_COUNT;
                info.address = vcpu.current_pc();
                info.value = executed[i];
                last_exits[i] = info;
                done[i] = true;
                continue;
            }
            let mut left = budget;
            while left != 0 {
                let pc = vcpu.current_pc();
                if stop_flag.load(Ordering::Acquire) {
                    let mut info = ExitInfo::none();
                    info.reason = RAX_STOP_STOPPED;
                    info.address = pc;
                    info.value = executed[i];
                    last_exits[i] = info;
                    done[i] = true;
                    break;
                }
                if timed_out() {
                    let mut info = ExitInfo::none();
                    info.reason = RAX_STOP_TIMEOUT;
                    info.address = pc;
                    info.value = executed[i];
                    last_exits[i] = info;
                    done[i] = true;
                    break;
                }
                let (steps, pc, res) = step_batch(vcpu, left, changes[i]);
                changes[i] = OwnerChanges::None;
                left = left.saturating_sub(steps);
                executed[i] = executed[i].saturating_add(steps);

                if let Some(trap) = vcpu.take_user_trap() {
                    let mut info = exit_from_user_trap(trap);
                    info.value = executed[i];
                    last_exits[i] = info;
                    done[i] = true;
                    break;
                }
                match res {
                    Ok(None) => {}
                    Ok(Some(exit)) => {
                        let mut info = exit_from_vcpu_exit(exit, vcpu.current_pc());
                        if matches!(
                            info.reason,
                            RAX_STOP_HLT
                                | RAX_STOP_SHUTDOWN
                                | RAX_STOP_EXCEPTION
                                | RAX_STOP_DEBUG
                                | RAX_STOP_SYSCALL
                        ) {
                            info.value = executed[i];
                        }
                        last_exits[i] = info;
                        done[i] = true;
                        break;
                    }
                    Err(err) => {
                        let st = crate::status::status_from_engine_error(&err);
                        let mut info = ExitInfo::none();
                        info.reason = RAX_STOP_ERROR;
                        info.status = st as i32;
                        info.address = pc;
                        info.value = executed[i];
                        last_exits[i] = info;
                        done[i] = true;
                        if first_err == RaxStatus::Ok {
                            first_err = st;
                        }
                        break;
                    }
                }
            }
            if !done[i] && max_insns != 0 && executed[i] >= max_insns {
                let mut info = ExitInfo::none();
                info.reason = RAX_STOP_COUNT;
                info.address = vcpu.current_pc();
                info.value = executed[i];
                last_exits[i] = info;
                done[i] = true;
            }
        }
    }
    first_err
}

// ===========================================================================
// FFI: multi-vCPU VM lifecycle, memory, registers, and parallel execution
// ===========================================================================

/// Opens a multi-vCPU VM sharing one coherent guest physical address space.
#[unsafe(no_mangle)]
pub extern "C" fn rax_vm_open(cfg: *const RaxVmConfig, out: *mut *mut RaxVm) -> RaxStatus {
    guard(|| {
        if out.is_null() || cfg.is_null() {
            return RaxStatus::Arg;
        }
        unsafe {
            *out = std::ptr::null_mut();
        }
        let cfg_size = unsafe { (cfg as *const u32).read_unaligned() as usize };
        if cfg_size < RAX_VM_CONFIG_BASE_SIZE {
            return RaxStatus::Arg;
        }
        let raw = unsafe {
            let mut full = RaxVmConfig {
                size: 0,
                arch: 0,
                mode: 0,
                vcpu_count: 0,
                mem_base: 0,
                mem_size: 0,
                mem_perms: 0,
                flags: 0,
                threading_mode: 0,
                _reserved: 0,
                riscv_ext: 0,
            };
            let copy_len = cfg_size.min(RAX_VM_CONFIG_FULL_SIZE);
            std::ptr::copy_nonoverlapping(
                cfg as *const u8,
                (&mut full as *mut RaxVmConfig) as *mut u8,
                copy_len,
            );
            full
        };
        if raw._reserved != 0 {
            return RaxStatus::Arg;
        }
        if raw.vcpu_count == 0 || raw.vcpu_count > RAX_VM_MAX_VCPUS {
            return RaxStatus::Arg;
        }
        if !matches!(
            raw.threading_mode,
            RAX_THREADING_AUTO | RAX_THREADING_PARALLEL | RAX_THREADING_DETERMINISTIC
        ) {
            return RaxStatus::Arg;
        }
        let Some(arch) = RaxArch::from_i32(raw.arch) else {
            return RaxStatus::Arch;
        };
        let Some(mode) = arch::normalize_mode(arch, raw.mode) else {
            return RaxStatus::Mode;
        };
        let riscv_config = if raw.riscv_ext == 0 {
            None
        } else if arch == RaxArch::Riscv64 {
            match arch::riscv_config_from_ext(raw.riscv_ext) {
                Some(c) => Some(c),
                None => return RaxStatus::Arg,
            }
        } else {
            return RaxStatus::Arg;
        };

        let mem_size = if raw.mem_size == 0 {
            DEFAULT_MEM_SIZE
        } else {
            raw.mem_size
        };
        if raw.mem_base % PAGE != 0 || mem_size % PAGE != 0 {
            return RaxStatus::Arg;
        }
        if raw.mem_base.checked_add(mem_size).is_none() {
            return RaxStatus::Bounds;
        }
        // Argument errors take precedence over an excluded guest.
        if !arch.enabled() {
            return RaxStatus::Unsupported;
        }
        let perms = if raw.mem_perms == 0 {
            RAX_PROT_ALL
        } else {
            raw.mem_perms & RAX_PROT_ALL
        };
        let backing = match alloc_backing(raw.mem_base, mem_size) {
            Ok(b) => b,
            Err(()) => return RaxStatus::NoMem,
        };
        let region = Region {
            base: raw.mem_base,
            size: mem_size,
            perms,
            backing,
        };
        let mem = match GuestMemoryMmap::from_arc_regions(vec![region.backing.clone()]) {
            Ok(m) => Arc::new(m),
            Err(_) => return RaxStatus::Map,
        };
        let translation = arch::is_user(mode).then(|| {
            let regions = vec![(raw.mem_base, mem_size, perms)];
            Arc::new(RegionTranslation::new(regions, mem.clone()))
        });

        let mut vcpus = Vec::with_capacity(raw.vcpu_count as usize);
        let mut kicks = Vec::with_capacity(raw.vcpu_count as usize);
        // `RAX_VM_MAX_VCPUS` fits into 8 bits.
        let peers = arch::Peers::new(arch, raw.vcpu_count as u8);
        for id in 0..raw.vcpu_count {
            let mut vcpu = match arch::build_vcpu_with_id(
                id,
                arch,
                mode,
                mem.clone(),
                riscv_config,
                translation.as_ref(),
                &peers,
            ) {
                Ok(v) => v,
                Err(_) => return RaxStatus::Backend,
            };
            if raw.flags & RAX_OPEN_NO_DEFAULT_STATE == 0 && !arch::is_user(mode) {
                let st = arch::default_state(arch, mode);
                if vcpu.set_state(&st).is_err() {
                    return RaxStatus::Backend;
                }
            }
            kicks.push(vcpu.kick_handle());
            vcpus.push(vcpu);
        }
        let last_exits = vec![ExitInfo::none(); raw.vcpu_count as usize];
        let vm = Box::new(RaxVm {
            magic: AtomicU64::new(VM_MAGIC),
            arch,
            mode,
            threading_mode: raw.threading_mode,
            flags: raw.flags,
            riscv_config,
            regions: vec![region],
            mem,
            translation,
            vcpus,
            kicks: RwLock::new(kicks),
            last_exits,
            stop_flag: AtomicBool::new(false),
            running: AtomicBool::new(false),
        });
        unsafe {
            *out = Box::into_raw(vm);
        }
        RaxStatus::Ok
    })
}

/// Closes a multi-vCPU VM handle. NULL is a no-op. Refuses to free if `rax_vm_run`
/// is still active on another thread.
#[unsafe(no_mangle)]
pub extern "C" fn rax_vm_close(vm: *mut RaxVm) {
    let _ = guard(|| {
        if vm.is_null() {
            return RaxStatus::Ok;
        }
        unsafe {
            let magic = (*std::ptr::addr_of!((*vm).magic)).load(Ordering::Acquire);
            if magic != VM_MAGIC {
                return RaxStatus::Handle;
            }
            if (*std::ptr::addr_of!((*vm).running)).load(Ordering::Acquire) {
                return RaxStatus::State;
            }
            (*std::ptr::addr_of!((*vm).magic)).store(0, Ordering::Release);
            drop(Box::from_raw(vm));
        }
        RaxStatus::Ok
    });
}

/// Returns the number of vCPUs owned by `vm`, or 0 on an invalid handle.
#[unsafe(no_mangle)]
pub extern "C" fn rax_vm_vcpu_count(vm: *const RaxVm) -> u32 {
    crate::guard_val(0, || match unsafe { vm_ref(vm) } {
        Some(v) => v.vcpus.len() as u32,
        None => 0,
    })
}

/// Maps an additional page-aligned physical region `[addr, addr + size)` into `vm`.
#[unsafe(no_mangle)]
pub extern "C" fn rax_vm_mem_map(vm: *mut RaxVm, addr: u64, size: u64, perms: u32) -> RaxStatus {
    guard(|| {
        let Some(v) = (unsafe { vm_mut(vm) }) else {
            return RaxStatus::Handle;
        };
        if v.running.load(Ordering::Acquire) {
            return RaxStatus::State;
        }
        if size == 0 || addr % PAGE != 0 || size % PAGE != 0 {
            return RaxStatus::Arg;
        }
        let Some(end) = addr.checked_add(size) else {
            return RaxStatus::Bounds;
        };
        for r in &v.regions {
            let rend = r.base + r.size;
            if addr < rend && end > r.base {
                return RaxStatus::Map;
            }
        }
        let backing = match alloc_backing(addr, size) {
            Ok(b) => b,
            Err(()) => return RaxStatus::NoMem,
        };
        let perms = perms & RAX_PROT_ALL;
        let mut new_regions = Vec::with_capacity(v.regions.len() + 1);
        for r in &v.regions {
            new_regions.push(Region {
                base: r.base,
                size: r.size,
                perms: r.perms,
                backing: r.backing.clone(),
            });
        }
        new_regions.push(Region {
            base: addr,
            size,
            perms,
            backing,
        });
        new_regions.sort_by_key(|r| r.base);
        let new_mem = match GuestMemoryMmap::from_arc_regions(
            new_regions.iter().map(|r| r.backing.clone()).collect(),
        ) {
            Ok(m) => Arc::new(m),
            Err(_) => return RaxStatus::Map,
        };
        if let Some(ref tr) = v.translation {
            tr.set(
                new_regions
                    .iter()
                    .map(|r| (r.base, r.size, r.perms))
                    .collect(),
                new_mem.clone(),
            );
        }
        // Rebuild vCPUs preserving architectural state so every core observes the new memory map.
        let mut new_vcpus = Vec::with_capacity(v.vcpus.len());
        let peers = arch::Peers::new(v.arch, v.vcpus.len() as u8);
        for (idx, old_cpu) in v.vcpus.iter().enumerate() {
            let saved = match old_cpu.get_state() {
                Ok(s) => s,
                Err(err) => return crate::status::status_from_engine_error(&err),
            };
            let mut fresh = match arch::build_vcpu_with_id(
                idx as u32,
                v.arch,
                v.mode,
                new_mem.clone(),
                v.riscv_config,
                v.translation.as_ref(),
                &peers,
            ) {
                Ok(c) => c,
                Err(_) => return RaxStatus::Backend,
            };
            if v.flags & RAX_OPEN_NO_DEFAULT_STATE == 0 && !arch::is_user(v.mode) {
                let _ = fresh.set_state(&arch::default_state(v.arch, v.mode));
            }
            if let Err(err) = fresh.set_state(&saved) {
                return crate::status::status_from_engine_error(&err);
            }
            new_vcpus.push(fresh);
        }
        v.vcpus = new_vcpus;
        v.mem = new_mem;
        v.regions = new_regions;
        v.refresh_kicks();
        RaxStatus::Ok
    })
}

/// Reads `len` bytes from guest physical address `addr` in `vm`'s shared RAM.
#[unsafe(no_mangle)]
pub extern "C" fn rax_vm_mem_read(
    vm: *const RaxVm,
    addr: u64,
    buf: *mut c_void,
    len: usize,
) -> RaxStatus {
    guard(|| {
        let Some(v) = (unsafe { vm_ref(vm) }) else {
            return RaxStatus::Handle;
        };
        if len == 0 {
            return RaxStatus::Ok;
        }
        if buf.is_null() || len > isize::MAX as usize {
            return RaxStatus::Arg;
        }
        if !v.range_mapped(addr, len as u64) {
            return RaxStatus::Map;
        }
        let out = unsafe { std::slice::from_raw_parts_mut(buf as *mut u8, len) };
        match v.mem.read_slice(out, GuestAddress(addr)) {
            Ok(()) => RaxStatus::Ok,
            Err(_) => RaxStatus::Map,
        }
    })
}

/// Writes `len` bytes to guest physical address `addr` in `vm`'s shared RAM.
#[unsafe(no_mangle)]
pub extern "C" fn rax_vm_mem_write(
    vm: *mut RaxVm,
    addr: u64,
    bytes: *const c_void,
    len: usize,
) -> RaxStatus {
    guard(|| {
        let Some(v) = (unsafe { vm_mut(vm) }) else {
            return RaxStatus::Handle;
        };
        if len == 0 {
            return RaxStatus::Ok;
        }
        if bytes.is_null() || len > isize::MAX as usize {
            return RaxStatus::Arg;
        }
        if !v.range_mapped(addr, len as u64) {
            return RaxStatus::Map;
        }
        let inp = unsafe { std::slice::from_raw_parts(bytes as *const u8, len) };
        // This also ends reservations and reports replaced code to all vCPUs.
        match rax_engine::vm::memory::write_guest_memory(&v.mem, addr, inp) {
            Ok(()) => {
                for cpu in &mut v.vcpus {
                    cpu.invalidate_code(addr, len as u64);
                }
                RaxStatus::Ok
            }
            Err(_) => RaxStatus::Map,
        }
    })
}

/// Reads register `regid` from `vcpu_id` in `vm`.
#[unsafe(no_mangle)]
pub extern "C" fn rax_vm_vcpu_reg_read(
    vm: *mut RaxVm,
    vcpu_id: u32,
    regid: c_int,
    value: *mut c_void,
    out_size: *mut usize,
) -> RaxStatus {
    guard(|| {
        let Some(v) = (unsafe { vm_mut(vm) }) else {
            return RaxStatus::Handle;
        };
        if v.running.load(Ordering::Acquire) {
            return RaxStatus::State;
        }
        if value.is_null() {
            return RaxStatus::Arg;
        }
        let Some(cpu) = v.vcpus.get(vcpu_id as usize) else {
            return RaxStatus::Bounds;
        };
        let mut tmp = [0u8; 64];
        match crate::reg::read_vcpu_reg(v.arch, cpu, regid, &mut tmp) {
            Ok(n) => {
                unsafe {
                    std::ptr::copy_nonoverlapping(tmp.as_ptr(), value as *mut u8, n);
                    if !out_size.is_null() {
                        *out_size = n;
                    }
                }
                RaxStatus::Ok
            }
            Err(st) => st,
        }
    })
}

/// Writes register `regid` on `vcpu_id` in `vm`.
#[unsafe(no_mangle)]
pub extern "C" fn rax_vm_vcpu_reg_write(
    vm: *mut RaxVm,
    vcpu_id: u32,
    regid: c_int,
    value: *const c_void,
) -> RaxStatus {
    guard(|| {
        let Some(v) = (unsafe { vm_mut(vm) }) else {
            return RaxStatus::Handle;
        };
        if v.running.load(Ordering::Acquire) {
            return RaxStatus::State;
        }
        if value.is_null() {
            return RaxStatus::Arg;
        }
        let Some(size) = crate::reg::reg_size_for(v.arch, regid) else {
            return RaxStatus::Reg;
        };
        let Some(cpu) = v.vcpus.get_mut(vcpu_id as usize) else {
            return RaxStatus::Bounds;
        };
        let inp = unsafe { std::slice::from_raw_parts(value as *const u8, size) };
        crate::reg::write_vcpu_reg(v.arch, cpu, regid, inp)
    })
}

/// Convenience: reads an integer register (<= 8 bytes) from `vcpu_id` as `uint64_t`.
#[unsafe(no_mangle)]
pub extern "C" fn rax_vm_vcpu_reg_read_u64(
    vm: *mut RaxVm,
    vcpu_id: u32,
    regid: c_int,
    value: *mut u64,
) -> RaxStatus {
    guard(|| {
        if value.is_null() {
            return RaxStatus::Arg;
        }
        let mut buf = [0u8; 8];
        let mut n = 0usize;
        let st = rax_vm_vcpu_reg_read(vm, vcpu_id, regid, buf.as_mut_ptr() as *mut c_void, &mut n);
        if st != RaxStatus::Ok {
            return st;
        }
        if n > 8 {
            return RaxStatus::Arg;
        }
        unsafe {
            *value = u64::from_le_bytes(buf);
        }
        RaxStatus::Ok
    })
}

/// Convenience: writes an integer register (<= 8 bytes) on `vcpu_id` from `uint64_t`.
#[unsafe(no_mangle)]
pub extern "C" fn rax_vm_vcpu_reg_write_u64(
    vm: *mut RaxVm,
    vcpu_id: u32,
    regid: c_int,
    value: u64,
) -> RaxStatus {
    guard(|| {
        let Some(v) = (unsafe { vm_ref(vm) }) else {
            return RaxStatus::Handle;
        };
        let Some(size) = crate::reg::reg_size_for(v.arch, regid) else {
            return RaxStatus::Reg;
        };
        if size > 8 {
            return RaxStatus::Arg;
        }
        let buf = value.to_le_bytes();
        rax_vm_vcpu_reg_write(vm, vcpu_id, regid, buf.as_ptr() as *const c_void)
    })
}

/// Runs all vCPUs in `vm` concurrently (in parallel/auto mode with >1 vCPU) or
/// deterministically round-robin until each vCPU reaches `max_insns_per_vcpu`
/// (0 = unlimited), `timeout_us` elapses (0 = none), `rax_vm_stop` is called,
/// or the vCPU halts / traps.
#[unsafe(no_mangle)]
pub extern "C" fn rax_vm_run(
    vm: *mut RaxVm,
    max_insns_per_vcpu: u64,
    timeout_us: u64,
) -> RaxStatus {
    guard(|| {
        if vm.is_null() {
            return RaxStatus::Handle;
        }
        let magic = unsafe { (*std::ptr::addr_of!((*vm).magic)).load(Ordering::Acquire) };
        if magic != VM_MAGIC {
            return RaxStatus::Handle;
        }
        let running_flag = unsafe { &*std::ptr::addr_of!((*vm).running) };
        if running_flag
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return RaxStatus::State;
        }
        struct RunningReset<'a>(&'a AtomicBool);
        impl Drop for RunningReset<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _reset = RunningReset(running_flag);

        let stop_flag = unsafe { &*std::ptr::addr_of!((*vm).stop_flag) };
        let threading_mode = unsafe { *std::ptr::addr_of!((*vm).threading_mode) };
        let vcpus = unsafe { &mut *std::ptr::addr_of_mut!((*vm).vcpus) };
        let last_exits = unsafe { &mut *std::ptr::addr_of_mut!((*vm).last_exits) };

        stop_flag.store(false, Ordering::Release);
        if let Ok(kicks) = unsafe { (*std::ptr::addr_of!((*vm).kicks)).read() } {
            for k in kicks.iter().flatten() {
                k.take(kick_bits::STOP);
            }
        }

        let start = Instant::now();
        let parallel = vcpus.len() > 1
            && matches!(threading_mode, RAX_THREADING_AUTO | RAX_THREADING_PARALLEL);

        if parallel {
            // This is the result of a vCPU whose thread cannot start.
            let mut results = vec![RaxStatus::Internal; vcpus.len()];
            last_exits.fill(ExitInfo::none());
            std::thread::scope(|scope| {
                for ((idx, (cpu, exit_slot)), status_slot) in vcpus
                    .iter_mut()
                    .zip(last_exits.iter_mut())
                    .enumerate()
                    .zip(results.iter_mut())
                {
                    let thread = std::thread::Builder::new()
                        .name(format!("rax-capi-vcpu-{idx}"))
                        .spawn_scoped(scope, move || {
                            // The memory order of an x86 guest needs help from
                            // other hosts once several threads run its vCPUs.
                            let _ordering = ordering::run_guest(None, true);
                            let (st, info) = run_single_vcpu_worker(
                                cpu,
                                stop_flag,
                                max_insns_per_vcpu,
                                timeout_us,
                                start,
                            );
                            *exit_slot = info;
                            *status_slot = st;
                        });
                    if thread.is_err() {
                        // The other vCPUs could wait for this one.
                        stop_flag.store(true, Ordering::Release);
                        break;
                    }
                }
            });
            results
                .into_iter()
                .find(|&s| s != RaxStatus::Ok)
                .unwrap_or(RaxStatus::Ok)
        } else {
            run_deterministic_rr(
                vcpus,
                last_exits,
                stop_flag,
                max_insns_per_vcpu,
                timeout_us,
                start,
            )
        }
    })
}

/// Thread-safe asynchronous stop broadcast to all vCPUs in `vm`.
/// Safe to invoke from any OS thread while `rax_vm_run` is active.
#[unsafe(no_mangle)]
pub extern "C" fn rax_vm_stop(vm: *mut RaxVm) -> RaxStatus {
    guard(|| {
        if vm.is_null() {
            return RaxStatus::Handle;
        }
        let magic = unsafe { (*std::ptr::addr_of!((*vm).magic)).load(Ordering::Acquire) };
        if magic != VM_MAGIC {
            return RaxStatus::Handle;
        }
        unsafe {
            (*std::ptr::addr_of!((*vm).stop_flag)).store(true, Ordering::Release);
            if let Ok(kicks) = (*std::ptr::addr_of!((*vm).kicks)).read() {
                for k in kicks.iter().flatten() {
                    k.raise(kick_bits::STOP);
                }
            }
        }
        RaxStatus::Ok
    })
}

/// Thread-safe asynchronous wakeup/IPI kick for `vcpu_id` in `vm`.
#[unsafe(no_mangle)]
pub extern "C" fn rax_vm_vcpu_kick(vm: *mut RaxVm, vcpu_id: u32) -> RaxStatus {
    guard(|| {
        if vm.is_null() {
            return RaxStatus::Handle;
        }
        let magic = unsafe { (*std::ptr::addr_of!((*vm).magic)).load(Ordering::Acquire) };
        if magic != VM_MAGIC {
            return RaxStatus::Handle;
        }
        let kicks = unsafe { (*std::ptr::addr_of!((*vm).kicks)).read() };
        match kicks {
            Ok(guard) => match guard.get(vcpu_id as usize) {
                Some(Some(k)) => {
                    k.raise(kick_bits::WAKE | kick_bits::IPI);
                    RaxStatus::Ok
                }
                Some(None) => RaxStatus::Ok,
                None => RaxStatus::Bounds,
            },
            Err(_) => RaxStatus::Internal,
        }
    })
}

/// Copies `vcpu_id`'s most recent exit descriptor into `*out`.
#[unsafe(no_mangle)]
pub extern "C" fn rax_vm_vcpu_last_exit(
    vm: *const RaxVm,
    vcpu_id: u32,
    out: *mut ExitInfo,
) -> RaxStatus {
    guard(|| {
        let Some(v) = (unsafe { vm_ref(vm) }) else {
            return RaxStatus::Handle;
        };
        if out.is_null() {
            return RaxStatus::Arg;
        }
        let Some(&info) = v.last_exits.get(vcpu_id as usize) else {
            return RaxStatus::Bounds;
        };
        unsafe {
            *out = info;
        }
        RaxStatus::Ok
    })
}

#[cfg(all(test, feature = "guest-x86_64"))]
mod tests {
    use super::*;
    use crate::arch::{RAX_MODE_64, RaxArch};
    use std::sync::atomic::AtomicPtr;
    use std::time::Duration;

    const X86_RAX: i32 = 0x0100;
    const X86_RBX: i32 = 0x0103;
    const X86_RIP: i32 = 0x0010;

    fn open_x86_vm(vcpu_count: u32, threading_mode: u32) -> *mut RaxVm {
        let cfg = RaxVmConfig {
            size: core::mem::size_of::<RaxVmConfig>() as u32,
            arch: RaxArch::X86 as i32,
            mode: RAX_MODE_64,
            vcpu_count,
            mem_base: 0,
            mem_size: 0x20000,
            mem_perms: RAX_PROT_ALL,
            flags: 0,
            threading_mode,
            _reserved: 0,
            riscv_ext: 0,
        };
        let mut vm: *mut RaxVm = std::ptr::null_mut();
        assert_eq!(rax_vm_open(&cfg, &mut vm), RaxStatus::Ok);
        assert!(!vm.is_null());
        vm
    }

    #[test]
    fn parallel_x86_vcpus_atomic_increment_shared_memory() {
        // 4 vCPUs each execute `lock add qword ptr [0x4000], 1` 250 times, then HLT.
        // Code at 0x1000:
        //   mov rcx, 250            (48 c7 c1 fa 00 00 00)
        //   mov rbx, 0x4000         (48 c7 c3 00 40 00 00)
        // loop:
        //   lock add qword [rbx], 1 (f0 48 83 03 01)
        //   dec rcx                 (48 ff c9)
        //   jnz loop                (75 f6)
        //   hlt                     (f4)
        let code: &[u8] = &[
            0x48, 0xc7, 0xc1, 0xfa, 0x00, 0x00, 0x00, // mov rcx, 250
            0x48, 0xc7, 0xc3, 0x00, 0x40, 0x00, 0x00, // mov rbx, 0x4000
            0xf0, 0x48, 0x83, 0x03, 0x01, // lock add qword [rbx], 1
            0x48, 0xff, 0xc9, // dec rcx
            0x75, 0xf6, // jnz -10
            0xf4, // hlt
        ];

        for mode in [RAX_THREADING_PARALLEL, RAX_THREADING_DETERMINISTIC] {
            let vm = open_x86_vm(4, mode);
            assert_eq!(rax_vm_vcpu_count(vm), 4);
            assert_eq!(
                rax_vm_mem_write(vm, 0x1000, code.as_ptr() as *const c_void, code.len()),
                RaxStatus::Ok
            );
            let zero = 0u64.to_le_bytes();
            assert_eq!(
                rax_vm_mem_write(vm, 0x4000, zero.as_ptr() as *const c_void, 8),
                RaxStatus::Ok
            );
            for id in 0..4 {
                assert_eq!(
                    rax_vm_vcpu_reg_write_u64(vm, id, X86_RIP, 0x1000),
                    RaxStatus::Ok
                );
            }
            assert_eq!(rax_vm_run(vm, 0, 0), RaxStatus::Ok);
            let mut counter = 0u64.to_le_bytes();
            assert_eq!(
                rax_vm_mem_read(vm, 0x4000, counter.as_mut_ptr() as *mut c_void, 8),
                RaxStatus::Ok
            );
            assert_eq!(u64::from_le_bytes(counter), 1000);
            for id in 0..4 {
                let mut exit = ExitInfo::none();
                assert_eq!(rax_vm_vcpu_last_exit(vm, id, &mut exit), RaxStatus::Ok);
                assert_eq!(exit.reason, RAX_STOP_HLT);
                let mut rbx = 0u64;
                assert_eq!(
                    rax_vm_vcpu_reg_read_u64(vm, id, X86_RBX, &mut rbx),
                    RaxStatus::Ok
                );
                assert_eq!(rbx, 0x4000);
            }
            rax_vm_close(vm);
        }
    }

    #[test]
    fn cross_thread_rax_vm_stop_terminates_spinning_vcpus() {
        // Increment RAX, publish one byte at each CPU's private marker,
        // then spin. Wait for actual guest progress before broadcasting STOP.
        let spin: &[u8] = &[
            0x48, 0xff, 0xc0, // inc rax
            0xc6, 0x03, 0x01, // mov byte ptr [rbx], 1
            0xeb, 0xfe, // jmp $
        ];
        let vm = open_x86_vm(2, RAX_THREADING_PARALLEL);
        assert_eq!(
            rax_vm_mem_write(vm, 0x1000, spin.as_ptr() as *const c_void, spin.len()),
            RaxStatus::Ok
        );
        for id in 0..2 {
            assert_eq!(
                rax_vm_vcpu_reg_write_u64(vm, id, X86_RIP, 0x1000),
                RaxStatus::Ok
            );
            assert_eq!(rax_vm_vcpu_reg_write_u64(vm, id, X86_RAX, 0), RaxStatus::Ok);
            assert_eq!(
                rax_vm_vcpu_reg_write_u64(vm, id, X86_RBX, 0x4000 + u64::from(id)),
                RaxStatus::Ok
            );
        }

        // SAFETY: the open handle is exclusively owned before run. Retain
        // only the shared memory and observe each byte with atomic loads.
        let memory = unsafe { (*vm).mem.clone() };
        let ptr = Arc::new(AtomicPtr::new(vm));
        let ptr_bg = ptr.clone();
        let stopper = std::thread::spawn(move || {
            let start = Instant::now();
            for address in [0x4000, 0x4001] {
                let mut marker = [0];
                while marker == [0] {
                    assert!(
                        start.elapsed() < Duration::from_secs(5),
                        "missing marker {address:#x}"
                    );
                    rax_engine::vm::memory::atomic_ram::read_bytes_relaxed(
                        &memory,
                        address,
                        &mut marker,
                    )
                    .unwrap();
                    std::thread::yield_now();
                }
            }
            assert_eq!(rax_vm_stop(ptr_bg.load(Ordering::Acquire)), RaxStatus::Ok);
        });

        assert_eq!(rax_vm_run(vm, 0, 5_000_000), RaxStatus::Ok);
        stopper.join().unwrap();

        for id in 0..2 {
            let mut exit = ExitInfo::none();
            assert_eq!(rax_vm_vcpu_last_exit(vm, id, &mut exit), RaxStatus::Ok);
            assert_eq!(exit.reason, RAX_STOP_STOPPED);
            let mut rax = 0u64;
            assert_eq!(
                rax_vm_vcpu_reg_read_u64(vm, id, X86_RAX, &mut rax),
                RaxStatus::Ok
            );
            assert!(rax > 0, "vCPU {id} did not execute before stop");
        }
        rax_vm_close(vm);
    }
}
