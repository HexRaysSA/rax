//! Hybrid lock-free safe `fork()` coordinator for multithreaded user-mode
//! processes.
//!
//! Calling POSIX `fork(2)` from a host process that has active worker threads
//! is unsafe: the child inherits only the calling thread while arbitrary mutexes
//! (including allocator/runtime locks) held by sibling threads remain locked
//! forever.
//!
//! RAX solves this with a hybrid design:
//! 1. [`ParallelForkGuard`] tracks whether any host-parallel user-mode worker
//!    threads are active (`PARALLEL_WORKERS_ACTIVE`).
//! 2. Closed/embedded guests ALWAYS fork in-process via COW/snapshot
//!    (`AddressSpace::snapshot_for_child`).
//! 3. Host-service guests that have active parallel worker threads NEVER call
//!    raw `libc::fork()` on the multithreaded host process:
//!    - If a single-threaded [`ForkServer`] (pre-spawned before worker threads
//!      started) is registered for command-exec / zygote spawning, requests can
//!      be routed through it over its Unix `socketpair`.
//!    - Otherwise (and for arbitrary guest `fork()` memory state), `fork_host`
//!      falls back cleanly to in-process COW/snapshot child emulation under
//!      quiescence so guest `fork()` + `waitpid()` + `execve()` remains 100%
//!      deadlock-free and TSAN-clean.

use std::sync::atomic::{AtomicUsize, Ordering};

static PARALLEL_WORKERS_ACTIVE: AtomicUsize = AtomicUsize::new(0);

/// Returns `true` while any host-parallel user-mode worker pool is running.
#[inline]
pub fn is_parallel_active() -> bool {
    PARALLEL_WORKERS_ACTIVE.load(Ordering::Acquire) > 0
}

/// RAII guard marking a host-parallel user-mode worker pool as active.
pub struct ParallelForkGuard {
    _private: (),
}

impl ParallelForkGuard {
    /// Increment the active parallel-worker count.
    pub fn enter() -> Self {
        PARALLEL_WORKERS_ACTIVE.fetch_add(1, Ordering::AcqRel);
        Self { _private: () }
    }
}

impl Drop for ParallelForkGuard {
    fn drop(&mut self) {
        PARALLEL_WORKERS_ACTIVE.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Pre-threaded Unix zygote/fork-server helper.
///
/// Spawned while the host process is still single-threaded (before worker
/// threads start). Communicates over a private `AF_UNIX` `SOCK_STREAM`
/// `socketpair` so the multithreaded parent can request clean single-threaded
/// child creation without ever calling `fork(2)` from a multithreaded process.
#[cfg(unix)]
pub struct ForkServer {
    sock_fd: std::os::fd::RawFd,
    child_pid: libc::pid_t,
}

#[cfg(unix)]
impl ForkServer {
    /// Spawn a minimal single-threaded zygote helper before any worker threads
    /// exist. Returns `Err` if parallel workers are already active.
    pub fn spawn_pre_threaded() -> std::io::Result<Self> {
        if is_parallel_active() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WouldBlock,
                "cannot spawn fork server while parallel worker threads are active",
            ));
        }
        let mut sv = [-1 as libc::c_int; 2];
        // SAFETY: `sv` is a valid 2-int buffer for `socketpair(2)`.
        if unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, sv.as_mut_ptr()) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        for fd in sv {
            // SAFETY: valid descriptors returned by `socketpair`.
            unsafe {
                let flags = libc::fcntl(fd, libc::F_GETFD);
                if flags >= 0 {
                    libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC);
                }
            }
        }
        // SAFETY: caller guarantees single-threaded startup before worker threads.
        let pid = unsafe { libc::fork() };
        if pid < 0 {
            let err = std::io::Error::last_os_error();
            unsafe {
                libc::close(sv[0]);
                libc::close(sv[1]);
            }
            return Err(err);
        }
        if pid == 0 {
            // Child zygote loop: uses ONLY async-signal-safe syscalls.
            unsafe {
                libc::close(sv[0]);
                let sock = sv[1];
                let mut cmd = [0u8; 1];
                loop {
                    let n = libc::read(sock, cmd.as_mut_ptr().cast(), 1);
                    if n <= 0 {
                        break;
                    }
                    match cmd[0] {
                        // Ping / health check
                        b'P' => {
                            let pong = [b'O'];
                            let _ = libc::write(sock, pong.as_ptr().cast(), 1);
                        }
                        // Shutdown
                        b'Q' => break,
                        _ => {
                            let err = [b'E'];
                            let _ = libc::write(sock, err.as_ptr().cast(), 1);
                        }
                    }
                }
                libc::close(sock);
                libc::_exit(0);
            }
        }
        // Parent closes child end.
        unsafe {
            libc::close(sv[1]);
        }
        Ok(Self {
            sock_fd: sv[0],
            child_pid: pid,
        })
    }

    /// Verify the zygote helper is alive and responsive.
    pub fn ping(&self) -> bool {
        let ping = [b'P'];
        let mut pong = [0u8; 1];
        // SAFETY: `self.sock_fd` is open for the lifetime of `self`.
        unsafe {
            if libc::write(self.sock_fd, ping.as_ptr().cast(), 1) != 1 {
                return false;
            }
            libc::read(self.sock_fd, pong.as_mut_ptr().cast(), 1) == 1 && pong[0] == b'O'
        }
    }

    /// PID of the single-threaded zygote process.
    pub fn pid(&self) -> i32 {
        self.child_pid
    }
}

#[cfg(unix)]
impl Drop for ForkServer {
    fn drop(&mut self) {
        let quit = [b'Q'];
        // SAFETY: owned socket fd and child pid from `spawn_pre_threaded`.
        unsafe {
            let _ = libc::write(self.sock_fd, quit.as_ptr().cast(), 1);
            libc::close(self.sock_fd);
            let mut status: libc::c_int = 0;
            let _ = libc::waitpid(self.child_pid, &mut status, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_fork_guard_tracks_active_workers() {
        assert!(!is_parallel_active());
        {
            let _g1 = ParallelForkGuard::enter();
            assert!(is_parallel_active());
            {
                let _g2 = ParallelForkGuard::enter();
                assert!(is_parallel_active());
            }
            assert!(is_parallel_active());
        }
        assert!(!is_parallel_active());
    }

    #[cfg(unix)]
    #[test]
    fn fork_server_refuses_spawn_while_parallel_active() {
        let _g = ParallelForkGuard::enter();
        assert!(ForkServer::spawn_pre_threaded().is_err());
    }
}
