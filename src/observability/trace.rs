//! Instruction trace output module (SDE-compatible format).
//!
//! When enabled, writes a trace of each executed instruction to a file
//! in a format compatible with Intel SDE's debugtrace output.
//!
//! Concurrency design:
//! - [`is_enabled`] is a single relaxed atomic load (zero mutex on the disabled path).
//! - Each OS thread buffers formatted lines in a thread-local chunk buffer and
//!   flushes complete lines to the shared `BufWriter<File>` in batches (or on
//!   [`flush_current_thread`] / [`flush`] / [`close`] / thread exit), eliminating
//!   per-instruction global mutex contention under multi-vCPU execution.
//! - Multi-vCPU workers tag their lines via [`set_current_vcpu_id`] (emitting
//!   `[vcpu=N] ` prefixes when set, and preserving exact legacy SDE lines when unset).

use std::cell::{Cell, RefCell};
use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// Fast-path enabled flag (avoids locking `TRACE_WRITER` on every instruction).
static TRACE_ENABLED: AtomicBool = AtomicBool::new(false);

/// Global trace writer (protected by mutex for whole-chunk batch writes).
static TRACE_WRITER: Mutex<Option<BufWriter<File>>> = Mutex::new(None);

/// Flush threshold per thread-local chunk buffer (16 KiB).
const TLS_FLUSH_BYTES: usize = 16 * 1024;

struct ThreadTraceBuffer {
    buf: String,
}

impl ThreadTraceBuffer {
    const fn new() -> Self {
        Self { buf: String::new() }
    }

    fn flush_to_global(&mut self) {
        if self.buf.is_empty() {
            return;
        }
        if let Ok(mut guard) = TRACE_WRITER.lock() {
            if let Some(ref mut writer) = *guard {
                let _ = writer.write_all(self.buf.as_bytes());
            }
        }
        self.buf.clear();
    }
}

impl Drop for ThreadTraceBuffer {
    fn drop(&mut self) {
        self.flush_to_global();
    }
}

thread_local! {
    static CURRENT_VCPU_ID: Cell<Option<u32>> = const { Cell::new(None) };
    static TLS_BUFFER: RefCell<ThreadTraceBuffer> = const { RefCell::new(ThreadTraceBuffer::new()) };
}

/// Tag subsequent trace lines emitted on this OS thread with `[vcpu=id]`.
/// Pass `None` to clear the tag (restoring untagged single-vCPU SDE lines).
pub fn set_current_vcpu_id(vcpu_id: Option<u32>) {
    CURRENT_VCPU_ID.with(|cell| cell.set(vcpu_id));
}

/// Read the active vCPU trace tag for this OS thread, if any.
#[inline(always)]
pub fn current_vcpu_id() -> Option<u32> {
    CURRENT_VCPU_ID.with(Cell::get)
}

/// RAII scope guard that installs a per-thread vCPU tag and flushes the
/// thread-local trace buffer on exit.
pub struct VcpuTraceGuard {
    prev: Option<u32>,
}

impl VcpuTraceGuard {
    pub fn enter(vcpu_id: u32) -> Self {
        let prev = current_vcpu_id();
        set_current_vcpu_id(Some(vcpu_id));
        Self { prev }
    }
}

impl Drop for VcpuTraceGuard {
    fn drop(&mut self) {
        flush_current_thread();
        set_current_vcpu_id(self.prev);
    }
}

#[inline]
fn emit_line(f: impl FnOnce(&mut String)) {
    if !is_enabled() {
        return;
    }
    let vcpu = current_vcpu_id();
    let _ = TLS_BUFFER.try_with(|cell| {
        let mut guard = cell.borrow_mut();
        if let Some(id) = vcpu {
            let _ = write!(guard.buf, "[vcpu={id}] ");
        }
        f(&mut guard.buf);
        guard.buf.push('\n');
        if guard.buf.len() >= TLS_FLUSH_BYTES {
            guard.flush_to_global();
        }
    });
}

/// Initialize tracing with an output file path.
pub fn init(path: &Path) -> std::io::Result<()> {
    let file = File::create(path)?;
    let writer = BufWriter::with_capacity(1024 * 1024, file); // 1MB buffer
    *TRACE_WRITER.lock().unwrap_or_else(|e| e.into_inner()) = Some(writer);
    TRACE_ENABLED.store(true, Ordering::Release);
    Ok(())
}

/// Check if tracing is enabled (lock-free fast path).
#[inline(always)]
pub fn is_enabled() -> bool {
    TRACE_ENABLED.load(Ordering::Relaxed)
}

/// Flush only the calling thread's local trace buffer into the global writer.
pub fn flush_current_thread() {
    let _ = TLS_BUFFER.try_with(|cell| cell.borrow_mut().flush_to_global());
}

/// Write a trace line.
#[inline]
pub fn write_insn(rip: u64, disasm: &str, reg_changes: &str) {
    emit_line(|buf| {
        let _ = write!(buf, "INS 0x{:016x}   {:<50} | {}", rip, disasm, reg_changes);
    });
}

/// Write a memory read.
#[inline]
pub fn write_read(addr: u64, size: usize, value: u64) {
    emit_line(|buf| match size {
        1 => {
            let _ = write!(buf, "Read 0x{:02x} = *(UINT8*)0x{:x}", value, addr);
        }
        2 => {
            let _ = write!(buf, "Read 0x{:04x} = *(UINT16*)0x{:x}", value, addr);
        }
        4 => {
            let _ = write!(buf, "Read 0x{:08x} = *(UINT32*)0x{:x}", value, addr);
        }
        8 => {
            let _ = write!(buf, "Read 0x{:016x} = *(UINT64*)0x{:x}", value, addr);
        }
        _ => {
            let _ = write!(buf, "Read 0x{:x} = *({} bytes)0x{:x}", value, size, addr);
        }
    });
}

/// Write a memory write.
#[inline]
pub fn write_write(addr: u64, size: usize, value: u64) {
    emit_line(|buf| match size {
        1 => {
            let _ = write!(buf, "Write *(UINT8*)0x{:x} = 0x{:02x}", addr, value);
        }
        2 => {
            let _ = write!(buf, "Write *(UINT16*)0x{:x} = 0x{:04x}", addr, value);
        }
        4 => {
            let _ = write!(buf, "Write *(UINT32*)0x{:x} = 0x{:08x}", addr, value);
        }
        8 => {
            let _ = write!(buf, "Write *(UINT64*)0x{:x} = 0x{:016x}", addr, value);
        }
        _ => {
            let _ = write!(buf, "Write *({} bytes)0x{:x} = 0x{:x}", size, addr, value);
        }
    });
}

/// Write XMM register change.
#[inline]
pub fn write_xmm(reg: usize, low: u64, high: u64) {
    emit_line(|buf| {
        let _ = write!(buf, "\tXMM{} := {:016x}_{:016x}", reg, high, low);
    });
}

/// Flush the calling thread's buffer and the global trace writer.
pub fn flush() {
    flush_current_thread();
    if let Some(ref mut writer) = *TRACE_WRITER.lock().unwrap_or_else(|e| e.into_inner()) {
        let _ = writer.flush();
    }
}

/// Close the trace file (flushing the calling thread's local buffer first).
pub fn close() {
    flush_current_thread();
    TRACE_ENABLED.store(false, Ordering::Release);
    let mut guard = TRACE_WRITER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(ref mut writer) = *guard {
        let _ = writer.flush();
    }
    *guard = None;
}
