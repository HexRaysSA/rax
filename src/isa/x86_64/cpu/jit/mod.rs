//! Native hot-block promotion, execution and interpreter fallback.

use super::*;

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod execution;

#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod tests;

/// Backward-branch hits at a loop head before the JIT promotes (compiles) it.
/// Low enough to catch real hot loops quickly, high enough to skip loops that
/// run only a handful of times (where lift+lower would not pay off).
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(super) const JIT_HOT_THRESHOLD: u32 = 64;

/// Non-sequential forward jump/call target hits before promoting straight-line
/// or DAG functions without an explicit backward loop edge.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const JIT_FORWARD_HOT_THRESHOLD: u32 = 128;

/// Soft cap on pending hotness counters so long-running guests with many cold
/// forward targets cannot grow `jit_hot` without bound.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const JIT_HOT_CAP: usize = 16_384;

/// Default per-invocation backward-edge iteration budget for free-running loops
/// in `run_loop` and `rax_jit_call`. Bounds each native slice so housekeeping,
/// interrupts, and SMC drains remain responsive while amortizing trampoline cost.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(in crate::isa::x86_64) const JIT_DEFAULT_LOOP_BUDGET: u64 = 4096;

/// Maximum guest-code prefix examined for one JIT region and retained for an
/// exact ineligibility memo. At 4096 B, every region spans at most two 4 KiB
/// virtual pages, keeping conservative page-level SMC overlap tests exact.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(super) const JIT_LIFT_WINDOW: usize = 4096;

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const JIT_INELIGIBLE_CAP: usize = 2048;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64", not(test)))]
pub(super) const JIT_VERIFY_MEM_LOG_LIMIT: usize = 1_000_000;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64", not(test)))]
pub(super) const JIT_VERIFY_MEM_TRACE_LIMIT: usize = 1_000_000;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64", test))]
pub(super) const JIT_VERIFY_MEM_LOG_LIMIT: usize = 4;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64", test))]
pub(super) const JIT_VERIFY_MEM_TRACE_LIMIT: usize = 4;

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod compile;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod state;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
pub(super) use state::{ActiveGuestRegsPtr, jit_mxcsr_masks_all_exceptions, merge_native_rflags};
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(super) use state::{JitHashMap, JitHashSet, JitRegion};

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod verify;

#[cfg(any(test, all(feature = "smir-jit", target_arch = "x86_64")))]
mod vsib_verify;
#[cfg(any(test, all(feature = "smir-jit", target_arch = "x86_64")))]
pub(in crate::isa::x86_64) use vsib_verify::JitVerifyVsibStop;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod mem_load;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use mem_load::rax_jit_mem_load;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod mem_store;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use mem_store::rax_jit_mem_store;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod mem_atomic;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use mem_atomic::{rax_jit_mem_atomic_rmw, rax_jit_mem_cas};

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod cmpccxadd;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use cmpccxadd::rax_jit_cmpccxadd;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod helper_ops;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use helper_ops::{rax_jit_cache_control, rax_jit_cmpxchg8b16b, rax_jit_x87_op, rax_jit_xsave};

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod io;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use io::rax_jit_io;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod enter;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use enter::rax_jit_enter;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod stack_flags;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use stack_flags::rax_jit_stack_flags;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod vector_memory;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use vector_memory::{rax_jit_vec_load, rax_jit_vec_store};

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod x87_state;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod call;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
pub(super) use call::{
    jit_call_enabled, jit_call_target_supported, jit_call_target_uses_mem_helper, rax_jit_call,
};

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod fallback;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
pub(super) use fallback::{
    is_x86_mode32_long_mode_only_system_op, jit_strict_host_enabled, plan_x86_fallback_blocks,
    rax_jit_exec_fallback_insn,
};

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod string;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use string::rax_jit_string_op;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod cpuid;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use cpuid::rax_jit_cpuid;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod control;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
pub(super) use control::{rax_jit_read_cr8, rax_jit_write_control};

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod cli;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use cli::rax_jit_cli;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod sti;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use sti::rax_jit_sti;

mod invlpg;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use invlpg::{rax_jit_invlpg, rax_jit_invpcid};

mod descriptor_table;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use descriptor_table::{
    rax_jit_descriptor_table_load, rax_jit_descriptor_table_store, rax_jit_system_selector,
    rax_jit_system_selector_load,
};

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod far_jump;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use far_jump::rax_jit_far_jump;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod far_call;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use far_call::rax_jit_far_call;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod far_return;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use far_return::rax_jit_far_return;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod fast_system_transfer;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use fast_system_transfer::rax_jit_fast_system_transfer;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod msr;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use msr::rax_jit_msr;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod pmc;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use pmc::rax_jit_pmc;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod tsc;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
pub(super) use tsc::rax_jit_tsc;

/// RAX_JIT_BAIL=1 logs why each hot region is rejected by the JIT (diagnostic
/// for expanding the whitelist toward the highest-frequency bail reasons).
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn jit_bail_log() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RAX_JIT_BAIL").is_some())
}

/// Memory-touching hot regions are enabled by default: register Load/Store lower
/// to MMU helper calls (`rax_jit_mem_load`/`rax_jit_mem_store`) with per-op
/// fault-bail to the interpreter. `RAX_JIT_NO_MEM=1` restores register-only JIT.
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
fn jit_default_enabled(disable_present: bool) -> bool {
    !disable_present
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
pub(super) fn jit_mem_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| jit_default_enabled(std::env::var_os("RAX_JIT_NO_MEM").is_some()))
}

/// Per-thread signal-safe native JIT crash context (RAX_JIT_TRACE).
///
/// Stored per OS thread via `thread_local!` so concurrent vCPUs never clobber
/// each other's crash attribution when a fault occurs inside JIT code.
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
struct JitCrashSlot {
    entry: AtomicU64,
    host_base: AtomicU64,
    host_len: AtomicU64,
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
thread_local! {
    static JIT_CRASH_SLOT: JitCrashSlot = const {
        JitCrashSlot {
            entry: AtomicU64::new(0),
            host_base: AtomicU64::new(0),
            host_len: AtomicU64::new(0),
        }
    };
}

/// SIGSEGV/SIGBUS/SIGILL handler: a host fault inside native JIT code prints
/// the guest region entry + faulting address, restores any raw terminal state,
/// then restores the default disposition and re-raises.
#[cfg(all(feature = "smir-jit", target_arch = "x86_64", unix))]
extern "C" fn jit_crash_handler(
    sig: libc::c_int,
    info: *mut libc::siginfo_t,
    _ctx: *mut libc::c_void,
) {
    use std::sync::atomic::Ordering;
    // Build the complete crash location and bounded byte window in a fixed
    // buffer. libc::write is the only external operation on this path.
    let mut buf = [0u8; 256];
    let mut n = 0usize;
    let mut put = |s: &[u8], buf: &mut [u8; 256], n: &mut usize| {
        for &b in s {
            if *n < buf.len() {
                buf[*n] = b;
                *n += 1;
            }
        }
    };
    let mut put_hex = |mut v: u64, buf: &mut [u8; 256], n: &mut usize| {
        put(b"0x", buf, n);
        let mut started = false;
        for shift in (0..16).rev() {
            let nib = ((v >> (shift * 4)) & 0xf) as u8;
            if nib != 0 || started || shift == 0 {
                started = true;
                let c = if nib < 10 {
                    b'0' + nib
                } else {
                    b'a' + nib - 10
                };
                if *n < buf.len() {
                    buf[*n] = c;
                    *n += 1;
                }
            }
        }
        let _ = &mut v;
    };
    put(b"\n[JIT-CRASH] sig=", &mut buf, &mut n);
    put_hex(sig as u64, &mut buf, &mut n);
    put(b" entry=", &mut buf, &mut n);
    let (entry, host_base, host_len) = JIT_CRASH_SLOT
        .try_with(|slot| {
            (
                slot.entry.load(Ordering::Relaxed),
                slot.host_base.load(Ordering::Relaxed),
                slot.host_len.load(Ordering::Relaxed),
            )
        })
        .unwrap_or((0, 0, 0));
    put_hex(entry, &mut buf, &mut n);
    put(b" addr=", &mut buf, &mut n);
    let addr = unsafe { (*info).si_addr() } as u64;
    put_hex(addr, &mut buf, &mut n);
    let host_end = host_base.saturating_add(host_len);
    if addr >= host_base && addr < host_end {
        put(b" host_off=", &mut buf, &mut n);
        put_hex(addr - host_base, &mut buf, &mut n);
        put(b" bytes=", &mut buf, &mut n);
        let start = addr.saturating_sub(8).max(host_base);
        let end = addr.saturating_add(16).min(host_end);
        for byte_addr in start..end {
            let byte = unsafe { core::ptr::read_volatile(byte_addr as *const u8) };
            for nibble in [byte >> 4, byte & 0x0F] {
                if n < buf.len() {
                    buf[n] = if nibble < 10 {
                        b'0' + nibble
                    } else {
                        b'a' + nibble - 10
                    };
                    n += 1;
                }
            }
        }
    }
    put(b"\n", &mut buf, &mut n);
    unsafe {
        libc::write(2, buf.as_ptr() as *const libc::c_void, n);
    }
    jit_crash_cleanup();
    unsafe {
        // Restore default disposition and re-raise to produce the core dump.
        libc::signal(sig, libc::SIG_DFL);
        libc::raise(sig);
    }
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64", unix))]
fn jit_crash_cleanup() {
    crate::host::terminal::restore_terminal();
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64", unix))]
fn jit_install_crash_handler() {
    use std::sync::OnceLock;
    static INSTALLED: OnceLock<()> = OnceLock::new();
    INSTALLED.get_or_init(|| unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = jit_crash_handler as usize;
        sa.sa_flags = libc::SA_SIGINFO;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGSEGV, &sa, std::ptr::null_mut());
        libc::sigaction(libc::SIGBUS, &sa, std::ptr::null_mut());
        libc::sigaction(libc::SIGILL, &sa, std::ptr::null_mut());
    });
}

/// JIT APX POP2 helper. A complete aligned 16-byte read is staged before any
/// architectural state changes. `dst_low` is the EVEX V register and receives
/// `[RSP]`; `dst_high` is the ModRM B register and receives `[RSP+8]`.
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
unsafe extern "C" fn rax_jit_pair_load(
    state: *mut crate::smir::lower::runtime::GuestRegs,
    dst_low: u32,
    dst_high: u32,
) -> u64 {
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    if state.apx_enabled == 0
        || dst_low >= 32
        || dst_high >= 32
        || dst_low == 4
        || dst_high == 4
        || dst_low == dst_high
    {
        return 0;
    }
    let rsp = state.gpr[4];
    if rsp & 0xF != 0 {
        return 0;
    }
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_mut() }) else {
        return 0;
    };
    vcpu.sync_paging_controls_from_values(state.ac_flag != 0, state.pkru);
    let Ok((low, high)) = vcpu.read_mem_pair(rsp) else {
        return 0;
    };

    state.gpr[4] = rsp.wrapping_add(16);
    state.gpr[dst_low as usize] = low;
    state.gpr[dst_high as usize] = high;
    1
}

/// JIT APX PUSH2 helper. The two values are submitted to the MMU as one
/// aligned 16-byte transfer, providing the architectural both-or-neither fault
/// behavior without promising a single atomic 16-byte physical store.
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
unsafe extern "C" fn rax_jit_pair_store(
    state: *mut crate::smir::lower::runtime::GuestRegs,
    src_low: u32,
    src_high: u32,
) -> u64 {
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    if state.apx_enabled == 0 || src_low >= 32 || src_high >= 32 || src_low == 4 || src_high == 4 {
        return 0;
    }
    let old_rsp = state.gpr[4];
    if old_rsp & 0xF != 0 {
        return 0;
    }
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_mut() }) else {
        return 0;
    };
    vcpu.sync_paging_controls_from_values(state.ac_flag != 0, state.pkru);
    let new_rsp = old_rsp.wrapping_sub(16);
    if vcpu.mmu.is_code_page(new_rsp) || vcpu.mmu.is_code_page(new_rsp.wrapping_add(15)) {
        return 0;
    }

    if vcpu.jit_mem_log.is_some() {
        let saved_trace = vcpu.jit_mem_trace.take();
        let old = vcpu.read_mem_pair(new_rsp);
        vcpu.jit_mem_trace = saved_trace;
        match old {
            Ok((low, high)) => {
                vcpu.push_jit_mem_log((new_rsp, 8, low));
                if vcpu.jit_mem_log.is_some() {
                    vcpu.push_jit_mem_log((new_rsp.wrapping_add(8), 8, high));
                }
            }
            Err(_) => vcpu.jit_mem_log = None,
        }
    }

    let low = state.gpr[src_low as usize];
    let high = state.gpr[src_high as usize];
    if vcpu.write_mem_pair(new_rsp, low, high).is_err() {
        return 0;
    }
    state.gpr[4] = new_rsp;
    1
}

/// Classify the first reason an executed block of `func` fails the clobber gate:
/// the offending op's variant name, or `rsp/rbp` / `virtual-dst`.
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
fn jit_classify_bail(
    func: &crate::smir::ir::SmirFunction,
    exits: &std::collections::HashMap<crate::smir::ir::types::BlockId, u64>,
    allow_mem: bool,
) -> String {
    use crate::smir::ir::types::{ArchReg, VReg, X86Reg};
    use crate::smir::lower::runtime::{
        is_x86_native_vector_op, x86_jit_mmx_mem_shape_valid, x86_jit_pop_candidate,
        x86_jit_pop_sequence_len, x86_jit_pop2_candidate, x86_jit_pop2_sequence_len,
        x86_jit_push_candidate, x86_jit_push_sequence_len, x86_jit_push2_candidate,
        x86_jit_push2_sequence_len, x86_jit_scalar_alu_immediate_valid,
        x86_jit_vector_mem_shape_valid, x86_state_backed_stack_alu_valid,
        x86_state_backed_stack_mov_valid,
    };
    let is_sp_bp = |v: &VReg| {
        matches!(
            v,
            VReg::Arch(ArchReg::X86(X86Reg::Rsp)) | VReg::Arch(ArchReg::X86(X86Reg::Rbp))
        )
    };
    let variant = |k: &crate::smir::ir::ops::OpKind| -> String {
        let s = format!("{k:?}");
        s.split([' ', '{', '(']).next().unwrap_or("?").to_string()
    };
    use crate::smir::ir::Terminator;
    use crate::smir::ir::ops::OpKind;
    for b in &func.blocks {
        if exits.contains_key(&b.id) {
            continue;
        }
        let n = b.ops.len();
        let mut virtual_definitions = std::collections::HashMap::new();
        let mut virtual_uses = std::collections::HashMap::new();
        for op in &b.ops {
            for reg in op.kind.dests() {
                if matches!(reg, VReg::Virtual(_)) {
                    *virtual_definitions.entry(reg).or_insert(0usize) += 1;
                }
            }
            for reg in op.kind.source_vregs() {
                if matches!(reg, VReg::Virtual(_)) {
                    *virtual_uses.entry(reg).or_insert(0usize) += 1;
                }
            }
        }
        let mut i = 0;
        while i < n {
            if let Some(consumed) =
                x86_jit_pop2_sequence_len(b, i, allow_mem, &virtual_definitions, &virtual_uses)
            {
                i += consumed;
                continue;
            }
            if x86_jit_pop2_candidate(b, i) {
                return "pop2-shape".to_string();
            }
            if let Some(consumed) =
                x86_jit_push2_sequence_len(b, i, allow_mem, &virtual_definitions, &virtual_uses)
            {
                i += consumed;
                continue;
            }
            if x86_jit_push2_candidate(b, i) {
                return "push2-shape".to_string();
            }
            if let Some(consumed) =
                x86_jit_pop_sequence_len(b, i, allow_mem, &virtual_definitions, &virtual_uses)
            {
                i += consumed;
                continue;
            }
            if x86_jit_pop_candidate(b, i) {
                return "pop-shape".to_string();
            }
            if let Some(consumed) =
                x86_jit_push_sequence_len(b, i, allow_mem, &virtual_definitions, &virtual_uses)
            {
                i += consumed;
                continue;
            }
            if x86_jit_push_candidate(b, i) {
                return "push-shape".to_string();
            }
            let op = &b.ops[i];
            // Mirror block_is_clobber_safe: a trailing TestCondition feeding the
            // block's CondBranch is folded to a direct Jcc (exempt), not a bail.
            if i + 1 == n {
                if let (Terminator::CondBranch { cond, .. }, OpKind::TestCondition { dst, .. }) =
                    (&b.terminator, &op.kind)
                {
                    if dst == cond {
                        i += 1;
                        continue;
                    }
                }
            }
            let mem_ok = allow_mem
                && (matches!(op.kind, OpKind::Load { .. } | OpKind::Store { .. })
                    || x86_jit_vector_mem_shape_valid(&op.kind)
                    || x86_jit_mmx_mem_shape_valid(op));
            let vector_ok = is_x86_native_vector_op(&op.kind);
            let stack_mov_ok = x86_state_backed_stack_mov_valid(&op.kind);
            let stack_alu_ok = x86_state_backed_stack_alu_valid(&op.kind);
            let stack_state_ok = stack_mov_ok || stack_alu_ok;
            if !op.is_jit_safe() && !mem_ok && !vector_ok {
                return variant(&op.kind);
            }
            if !x86_jit_scalar_alu_immediate_valid(&op.kind) {
                return format!("unencodable-immediate:{}", variant(&op.kind));
            }
            if op
                .kind
                .dests()
                .iter()
                .any(|d| matches!(d, VReg::Virtual(_)))
            {
                return format!("virtual-dst:{}", variant(&op.kind));
            }
            if (!stack_state_ok && op.kind.dests().iter().any(is_sp_bp))
                || (!mem_ok
                    && !stack_state_ok
                    && op.kind.source_vregs().iter().any(|v| is_sp_bp(v)))
            {
                return format!("rsp/rbp:{}", variant(&op.kind));
            }
            i += 1;
        }
    }
    "?".to_string()
}
