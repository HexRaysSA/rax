//! Readiness imports and integration tests shared by process personalities.

pub use rax_user_core::readiness::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::time::{Duration, Instant};
    use std::io;

    #[cfg(any(unix, windows))]
    #[test]
    fn levels_are_independent_persistent_and_clearable() {
        let pair = LevelPair::new().unwrap();
        let fds = [pair.descriptor(0), pair.descriptor(1), pair.descriptor(0)];
        assert_eq!(wait_readable(&fds, 0).unwrap(), [false, false, false]);
        pair.transition(0, true).unwrap();
        for _ in 0..3 {
            assert_eq!(wait_readable(&fds, 0).unwrap(), [true, false, true]);
        }
        pair.transition(1, true).unwrap();
        assert_eq!(wait_readable(&fds, 0).unwrap(), [true, true, true]);
        pair.transition(0, false).unwrap();
        assert_eq!(wait_readable(&fds, 0).unwrap(), [false, true, false]);
        pair.transition(1, false).unwrap();
        assert_eq!(wait_readable(&fds, 0).unwrap(), [false, false, false]);
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn delayed_wake_including_more_than_64_levels_and_duplicates() {
        for count in [1, 65] {
            let pairs: Vec<_> = (0..count).map(|_| LevelPair::new().unwrap()).collect();
            let mut fds: Vec<_> = pairs.iter().map(|p| p.descriptor(0)).collect();
            fds.push(pairs.last().unwrap().descriptor(0));
            let barrier = std::sync::Barrier::new(2);
            std::thread::scope(|scope| {
                let last = pairs.last().unwrap();
                scope.spawn(|| {
                    barrier.wait();
                    std::thread::sleep(Duration::from_millis(10));
                    last.transition(0, true).unwrap();
                });
                barrier.wait();
                let ready = wait_readable(&fds, 2000).unwrap();
                assert!(ready[..count - 1].iter().all(|&r| !r));
                assert!(ready[count - 1] && ready[count]);
                last.transition(0, false).unwrap();
            });
        }
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn finite_empty_and_expired_waits() {
        assert!(wait_readable(&[], 0).unwrap().is_empty());
        assert_eq!(
            wait_readable(&[], -1).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        let pair = LevelPair::new().unwrap();
        let start = Instant::now();
        assert_eq!(wait_readable(&[pair.descriptor(0)], 10).unwrap(), [false]);
        assert!(start.elapsed() >= Duration::from_millis(10));
    }

    #[cfg(unix)]
    #[test]
    fn unix_duplicate_poll_interests_preserve_each_requests_mask() {
        let pair = LevelPair::new().unwrap();
        pair.transition(0, true).unwrap();
        let fd = pair.descriptor(0);
        let requests = [
            (fd, true, false),
            (fd, false, true),
            (fd, false, false),
            (fd, true, true),
        ];
        let ready = poll_descriptors(&requests, 0).unwrap();
        for (r, &(_, read, write)) in ready.iter().zip(&requests) {
            assert_eq!((r.readable, r.writable), (read, write));
            assert!(!r.error && !r.hangup);
        }
        for which in [0, 1] {
            let descriptor = pair.descriptor(which);
            // SAFETY: live descriptors and integer-only fcntl queries.
            let fd_flags = unsafe { libc::fcntl(descriptor, libc::F_GETFD) };
            let status_flags = unsafe { libc::fcntl(descriptor, libc::F_GETFL) };
            assert!(fd_flags >= 0 && fd_flags & libc::FD_CLOEXEC != 0);
            assert!(status_flags >= 0 && status_flags & libc::O_NONBLOCK != 0);
        }
    }

    #[cfg(unix)]
    #[test]
    fn error_only_socket_watch_reports_peer_exit_without_read_interest() {
        use std::os::fd::AsRawFd;
        use std::os::unix::net::UnixStream;
        let (reader, writer) = UnixStream::pair().unwrap();
        drop(writer);
        let ready = poll_descriptors(&[(reader.as_raw_fd(), false, false)], 1000).unwrap();
        assert!(ready[0].hangup);
        assert!(!ready[0].readable && !ready[0].writable && !ready[0].error);
    }

    #[cfg(unix)]
    #[test]
    fn error_only_socket_watch_ignores_data_and_retains_hangup_with_unread_data() {
        use std::io::Write;
        use std::os::fd::AsRawFd;
        use std::os::unix::net::UnixStream;
        let (reader, mut writer) = UnixStream::pair().unwrap();
        writer.write_all(b"pending data").unwrap();
        let request = [(reader.as_raw_fd(), false, false)];
        let ready = poll_descriptors(&request, 0).unwrap();
        assert!(!ready[0].any());
        drop(writer);
        let ready = poll_descriptors(&request, 1000).unwrap();
        assert!(ready[0].hangup);
        assert!(!ready[0].readable && !ready[0].writable && !ready[0].error);
    }

    #[cfg(unix)]
    #[test]
    fn error_only_socket_watch_observes_a_later_close_with_data_already_queued() {
        use std::io::Write;
        use std::os::fd::AsRawFd;
        use std::os::unix::net::UnixStream;
        let (reader, mut writer) = UnixStream::pair().unwrap();
        writer.write_all(b"pending data").unwrap();
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let closing = barrier.clone();
        let closer = std::thread::spawn(move || {
            closing.wait();
            std::thread::sleep(std::time::Duration::from_millis(20));
            // Other tests fork concurrently and can inherit this descriptor.
            // Disconnect the connection even while an inherited copy exists.
            writer.shutdown(std::net::Shutdown::Both).unwrap();
            drop(writer);
        });
        barrier.wait();
        let ready = poll_descriptors(&[(reader.as_raw_fd(), false, false)], 1000).unwrap();
        closer.join().unwrap();
        assert!(ready[0].hangup);
        assert!(!ready[0].readable && !ready[0].writable && !ready[0].error);
    }

    #[cfg(unix)]
    #[test]
    fn error_only_socket_watch_waits_through_a_full_receive_buffer() {
        use std::io::Write;
        use std::os::fd::AsRawFd;
        use std::os::unix::net::UnixStream;
        let (reader, mut writer) = UnixStream::pair().unwrap();
        // Bound this fixture independently of host defaults, which can exceed
        // the 16 MiB runaway guard below. Only this owned socket is changed.
        let size: libc::c_int = 4096;
        // SAFETY: writer retains the live socket; size is an initialized int
        // with the exact option length, and setsockopt retains no pointer.
        assert_eq!(
            unsafe {
                libc::setsockopt(
                    writer.as_raw_fd(),
                    libc::SOL_SOCKET,
                    libc::SO_SNDBUF,
                    (&raw const size).cast(),
                    std::mem::size_of_val(&size) as libc::socklen_t,
                )
            },
            0
        );
        writer.set_nonblocking(true).unwrap();
        let bytes = [0; 65536];
        let mut queued = 0;
        loop {
            match writer.write(&bytes) {
                Ok(count) => {
                    assert!(count > 0);
                    queued += count;
                    assert!(queued < 16 * 1024 * 1024);
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
                Err(error) => panic!("fill socket buffer: {error}"),
            }
        }
        assert!(queued > 0);
        let request = [(reader.as_raw_fd(), false, false)];
        let start = Instant::now();
        let ready = poll_descriptors(&request, 20).unwrap();
        assert!(!ready[0].any());
        assert!(start.elapsed() >= Duration::from_millis(20));
        writer.shutdown(std::net::Shutdown::Both).unwrap();
        let ready = poll_descriptors(&request, 1000).unwrap();
        assert!(ready[0].hangup);
        assert!(!ready[0].readable && !ready[0].writable && !ready[0].error);
    }

    #[cfg(unix)]
    #[test]
    fn unix_levels_survive_fork() {
        if crate::user::test_fork::isolated("user::readiness::tests::unix_levels_survive_fork") {
            return;
        }
        let pair = LevelPair::new().unwrap();
        let reader = pair.descriptor(0);
        let writer = pair.descriptor(1);
        // SAFETY: child performs only async-signal-safe write and _exit.
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0);
        if pid == 0 {
            let result = unsafe { libc::write(writer, [1u8].as_ptr().cast(), 1) };
            unsafe { libc::_exit(if result == 1 { 0 } else { 1 }) }
        }
        let mut status = 0;
        loop {
            // SAFETY: wait for the exact child with writable status storage.
            let result = unsafe { libc::waitpid(pid, &mut status, 0) };
            if result == pid {
                break;
            }
            assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EINTR));
        }
        assert!(libc::WIFEXITED(status));
        assert_eq!(libc::WEXITSTATUS(status), 0);
        assert_eq!(wait_readable(&[reader], 0).unwrap(), [true]);
        pair.transition(0, false).unwrap();
        assert_eq!(wait_readable(&[reader], 0).unwrap(), [false]);
    }
}
