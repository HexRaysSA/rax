//! `MAP_JIT` memory of macOS on Apple silicon.
//!
//! A thread writes code between `pthread_jit_write_protect_np(0)` and
//! `pthread_jit_write_protect_np(1)`, which change a register of the thread. The first of
//! these mappings permits the process to change the register. Now and then, the processor
//! goes on without the permission. It then ignores each change until it has run another
//! process, up to one time slice of 10 ms later, and `pthread_jit_write_protect_np` ends
//! the process with SIGTRAP when it reads the register back.
//!
//! On macOS 27.3 with an Apple M4 Max under load, this happened in one of 3,000 to 30,000
//! processes that write code as soon as they start. In each of more than 40 of them, one
//! short sleep brought the permission, and none of 500,000 processes that slept behind
//! their mapping failed. 1,000 calls of `sched_yield` did not help all of them.

use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

/// Process that has mapped such memory and waited for the permission. A child of `fork`
/// starts without the permission.
static PERMITTED_PROCESS: AtomicU32 = AtomicU32::new(0);

/// Map `len` bytes that this thread can make writable. The pages have only zeros.
pub(super) fn map(len: usize) -> Option<*mut u8> {
    // SAFETY: a new private mapping at an address that the kernel selects does not touch
    // other memory.
    let pages = unsafe {
        libc::mmap(
            core::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
            -1,
            0,
        )
    };
    if pages == libc::MAP_FAILED {
        return None;
    }
    let process = std::process::id();
    if PERMITTED_PROCESS.swap(process, Ordering::Relaxed) != process {
        // The processor loads the permission when it continues this thread.
        std::thread::sleep(Duration::from_micros(1));
    }
    Some(pages.cast())
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    /// Set for a process that [`count_waits`] ends.
    const CHILD: &str = "RAX_FIRST_CODE_CHILD";

    /// Calls [`count_waits`] in front of `main`, when the process has one thread and no
    /// mapping for code.
    #[used]
    #[unsafe(link_section = "__DATA,__mod_init_func")]
    static INITIALIZER: extern "C" fn() = count_waits;

    /// How often a processor has changed from a thread of this process to another one.
    fn context_switches() -> i32 {
        const LENGTH: libc::c_int = size_of::<libc::proc_taskinfo>() as libc::c_int;
        // SAFETY: the kernel fills the structure, which integers make up.
        unsafe {
            let mut info: libc::proc_taskinfo = core::mem::zeroed();
            let process = libc::getpid();
            let kind = libc::PROC_PIDTASKINFO;
            let length = libc::proc_pidinfo(process, kind, 0, (&raw mut info).cast(), LENGTH);
            assert_eq!(length, LENGTH);
            info.pti_csw
        }
    }

    /// End the process if it is a child of the test. Its exit code has bit 0 set if the
    /// first mapping did not wait, and bit 1 if each of the next ones did.
    extern "C" fn count_waits() {
        if std::env::var_os(CHILD).is_none() {
            return;
        }
        let waits_to_map = || {
            let before = context_switches();
            assert!(super::map(0x4000).is_some());
            context_switches() - before
        };
        let first = waits_to_map();
        let fewest_later = (0..16).map(|_| waits_to_map()).min();
        let code = i32::from(first == 0) | i32::from(fewest_later != Some(0)) << 1;
        // SAFETY: `_exit` takes an integer.
        unsafe { libc::_exit(code) }
    }

    #[test]
    fn only_the_first_mapping_of_a_process_waits() {
        let program = std::env::current_exe().unwrap();
        for _ in 0..20 {
            let status = Command::new(&program).env(CHILD, "1").status().unwrap();
            assert_eq!(status.code(), Some(0), "{status}");
        }
    }
}
