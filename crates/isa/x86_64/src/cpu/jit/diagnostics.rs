//! Opt-in diagnostics: rejection logs, host-crash attribution and region dumps.

use super::compile::JIT_LIFT_WINDOW;
use crate::cpu::X86_64Vcpu;
#[cfg(target_arch = "x86_64")]
use std::sync::atomic::AtomicU64;

/// RAX_JIT_BAIL=1 logs why each hot region is rejected by the JIT (diagnostic
/// for expanding the whitelist toward the highest-frequency bail reasons).
pub(super) fn jit_bail_log() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RAX_JIT_BAIL").is_some())
}

/// RAX_JIT_LOG=1 prints each promotion and its result.
pub(super) fn jit_promotion_log() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RAX_JIT_LOG").is_some())
}

/// Per-thread signal-safe native JIT crash context (RAX_JIT_TRACE).
///
/// Stored per OS thread via `thread_local!` so concurrent vCPUs never clobber
/// each other's crash attribution when a fault occurs inside JIT code.
#[cfg(target_arch = "x86_64")]
pub(super) struct JitCrashSlot {
    pub(super) entry: AtomicU64,
    pub(super) host_base: AtomicU64,
    pub(super) host_len: AtomicU64,
}

#[cfg(target_arch = "x86_64")]
thread_local! {
    pub(super) static JIT_CRASH_SLOT: JitCrashSlot = const {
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
#[cfg(all(target_arch = "x86_64", unix))]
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

#[cfg(all(target_arch = "x86_64", unix))]
pub(super) fn jit_crash_cleanup() {
    rax_host::terminal::restore_terminal();
}

#[cfg(all(target_arch = "x86_64", unix))]
pub(super) fn jit_install_crash_handler() {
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

impl X86_64Vcpu {
    /// Re-lift + optimize the region at `entry` and pretty-print its blocks/ops
    /// for the verify-mode divergence dump.
    pub fn jit_dump_region(&mut self, entry: u64) -> String {
        use rax_smir::ir::memory::MemoryError;
        use rax_smir::ir::types::SourceArch;
        use rax_smir::lift::x86_64::X86_64Lifter;
        use rax_smir::lift::{LiftContext, MemoryReader, SmirLifter};
        use rax_smir::optimize::{OptLevel, RegionContract, optimize_region};

        let Some(lift_mode) = self.jit_execution_mode() else {
            return "<ineligible mode>".to_string();
        };
        let fetch_entry = if self.sregs.cs.l {
            entry
        } else {
            self.segment_linear(self.sregs.cs.base, entry)
        };
        let bytes = match self.jit_read_lift_window(fetch_entry, JIT_LIFT_WINDOW) {
            Some(bytes) => bytes,
            None => return "<unreadable>".to_string(),
        };
        struct Win {
            base: u64,
            bytes: Vec<u8>,
        }
        impl MemoryReader for Win {
            fn read(&self, addr: u64, size: usize) -> core::result::Result<Vec<u8>, MemoryError> {
                let off = addr
                    .checked_sub(self.base)
                    .filter(|&o| (o as usize) < self.bytes.len())
                    .ok_or(MemoryError::OutOfBounds { addr })? as usize;
                let n = (self.bytes.len() - off).min(size);
                Ok(self.bytes[off..off + n].to_vec())
            }
        }
        let reader = Win { base: entry, bytes };
        let mut lifter = X86_64Lifter::strict();
        lifter.set_mode(lift_mode);
        lifter.set_segmented_addressing(self.jit_needs_segmented_addressing());
        lifter.set_stack_width_16(!self.sregs.cs.l && !self.sregs.ss.db);
        lifter.set_interpreter_frontiers(true);
        lifter.set_x87_availability_checks(true);
        let mut lctx = LiftContext::new(SourceArch::X86_64);
        let mut func = match lifter.lift_function(entry, &reader, &mut lctx) {
            Ok(f) => f,
            Err(e) => return format!("<lift error: {e:?}>"),
        };
        func.attrs.precise_memory_exits = true;
        let contract = RegionContract {
            single_entry: true,
            ..RegionContract::default()
        };
        optimize_region(&mut func, OptLevel::O2, &contract);
        let mut s = String::new();
        for b in &func.blocks {
            s.push_str(&format!("  block {:?} @ {:#x}:\n", b.id, b.guest_pc));
            for op in &b.ops {
                s.push_str(&format!("    {:#x}: {:?}\n", op.guest_pc, op.kind));
            }
            s.push_str(&format!("    term: {:?}\n", b.terminator));
        }
        s
    }
}
