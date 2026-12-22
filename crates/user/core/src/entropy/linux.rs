//! `getrandom(2)` on Linux and Android, and the device files where a kernel or
//! a system call filter withholds it.

use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, Ordering};

use super::device::{self, fill_exact};

pub(super) fn fill(buffer: &mut [u8]) -> io::Result<()> {
    fill_from(buffer, system_call)
}

/// Fill `buffer` from `source`, which reports the outcome of one system call.
/// Kernels before 3.17 answer `ENOSYS`, and seccomp policies that predate the
/// call answer `EPERM`; the device files work under both.
fn fill_from(
    buffer: &mut [u8],
    source: impl FnMut(&mut [u8]) -> io::Result<usize>,
) -> io::Result<()> {
    match fill_exact(buffer, source) {
        Err(error) if matches!(error.raw_os_error(), Some(libc::ENOSYS | libc::EPERM)) => {
            // One wait is enough for the whole process: a seeded kernel stays
            // seeded. Before Linux 5.6, `/dev/random` becomes unreadable again
            // whenever another process has drained it.
            static SEEDED: AtomicBool = AtomicBool::new(false);
            succeed_once(&SEEDED, wait_until_seeded)?;
            device::fill(buffer)
        }
        result => result,
    }
}

/// Run `step` unless an earlier run has succeeded, which `done` records.
fn succeed_once(done: &AtomicBool, step: impl FnOnce() -> io::Result<()>) -> io::Result<()> {
    if !done.load(Ordering::Relaxed) {
        step()?;
        done.store(true, Ordering::Relaxed);
    }

    Ok(())
}

/// The call goes through `syscall` because glibc has a `getrandom` wrapper
/// only since 2.25, and linking to it would raise the oldest supported host.
fn system_call(buffer: &mut [u8]) -> io::Result<usize> {
    // Read the urandom source, after waiting for the kernel to seed it once.
    let flags: libc::c_uint = 0;

    // SAFETY: `buffer` is writable for its whole length during the call, and
    // the kernel does not keep the pointer.
    let written = unsafe {
        libc::syscall(
            libc::SYS_getrandom,
            buffer.as_mut_ptr(),
            buffer.len(),
            flags,
        )
    };

    usize::try_from(written).map_err(|_| io::Error::last_os_error())
}

/// `/dev/urandom` may return predictable bytes until the kernel has seeded it.
/// `/dev/random` is readable only after that.
fn wait_until_seeded() -> io::Result<()> {
    let random = File::open("/dev/random")?;
    let mut request = libc::pollfd {
        fd: random.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };

    loop {
        // SAFETY: `request` is one initialized pollfd, and `random` keeps its
        // descriptor open during the call.
        let ready = unsafe { libc::poll(&mut request, 1, -1) };
        if ready > 0 && request.revents & libc::POLLIN != 0 {
            return Ok(());
        }
        if ready >= 0 {
            return Err(io::Error::other("/dev/random cannot be read"));
        }

        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::assert_fills_every_byte;
    use super::*;

    #[test]
    fn unavailable_call_falls_back_to_the_device_files() {
        for errno in [libc::ENOSYS, libc::EPERM] {
            let fill = |buffer: &mut [u8]| {
                let mut calls = 0;
                fill_from(buffer, |_| {
                    calls += 1;
                    Err(io::Error::from_raw_os_error(errno))
                })?;
                assert_eq!(calls, 1);
                Ok(())
            };
            assert_fills_every_byte(fill, 257);
        }
    }

    #[test]
    fn fallback_also_replaces_a_partly_filled_buffer() {
        let fill = |buffer: &mut [u8]| {
            let mut replies = [Ok(100), Err(io::Error::from_raw_os_error(libc::EPERM))].into_iter();
            fill_from(buffer, |_| replies.next().unwrap())
        };
        assert_fills_every_byte(fill, 257);
    }

    #[test]
    fn a_step_is_repeated_only_until_it_succeeds() {
        let done = AtomicBool::new(false);
        let mut runs = 0;
        for (reply, expected_runs) in [(Err(libc::EMFILE), 1), (Ok(()), 2), (Ok(()), 2)] {
            let result = succeed_once(&done, || {
                runs += 1;
                reply.map_err(io::Error::from_raw_os_error)
            });
            assert_eq!(result.map_err(|error| error.raw_os_error().unwrap()), reply);
            assert_eq!(runs, expected_runs);
        }
    }

    #[test]
    fn other_failures_keep_their_error_number() {
        for errno in [libc::EFAULT, libc::EINVAL, libc::EIO] {
            let mut buffer = [0u8; 16];
            let error =
                fill_from(&mut buffer, |_| Err(io::Error::from_raw_os_error(errno))).unwrap_err();
            assert_eq!(error.raw_os_error(), Some(errno));
            assert_eq!(buffer, [0; 16], "the device files must not be read");
        }
    }

    #[test]
    fn system_call_reports_the_kernel_error_number() {
        // An address the kernel rejects, without forming a slice over it.
        // SAFETY: the kernel checks the address and answers EFAULT.
        let written = unsafe { libc::syscall(libc::SYS_getrandom, usize::MAX, 16usize, 0u32) };
        let error = io::Error::last_os_error();
        assert_eq!((written, error.raw_os_error()), (-1, Some(libc::EFAULT)));

        let mut buffer = [0u8; 16];
        assert_eq!(system_call(&mut buffer).unwrap(), 16);
    }
}
