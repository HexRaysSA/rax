//! Two independent readable levels for emulated anonymous objects.
//!
//! Unix levels use the two directions of a nonblocking socket pair and remain
//! shared across fork. Windows levels use two unnamed manual-reset events. A
//! caller owns the level state (typically in shared atomic words) and serializes
//! transitions with that state. Raw descriptors are borrowed from the pair.

use std::io;

#[cfg(target_vendor = "apple")]
mod darwin_poll;
#[cfg(test)]
mod tests;

#[cfg(unix)]
mod unix;
#[cfg(not(any(unix, windows)))]
mod unsupported;
#[cfg(windows)]
mod windows;

#[cfg(unix)]
use unix as platform;
#[cfg(not(any(unix, windows)))]
use unsupported as platform;
#[cfg(windows)]
use windows as platform;

/// Native readiness identifier; never a guest descriptor number.
#[cfg(unix)]
pub type Descriptor = std::os::fd::RawFd;
/// Native readiness identifier; never a guest descriptor number.
#[cfg(windows)]
pub type Descriptor = isize;
/// Native readiness identifier; never a guest descriptor number.
#[cfg(not(any(unix, windows)))]
pub type Descriptor = i32;

/// Native descriptor readiness. Error and hangup are reported independently
/// of the requested readable/writable directions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Readiness {
    pub readable: bool,
    pub writable: bool,
    pub hangup: bool,
    pub error: bool,
}

impl Readiness {
    pub fn any(&self) -> bool {
        self.readable || self.writable || self.hangup || self.error
    }
}

/// POSIX descriptor polling with duplicate requests coalesced. Darwin's poll
/// implementation can populate only the last repeated descriptor. Union the
/// interests for each unique descriptor, then project back to every original
/// request, preserving each request's directions and unconditional error bits.
#[cfg(unix)]
pub fn poll_descriptors(
    requests: &[(Descriptor, bool, bool)],
    timeout_ms: i32,
) -> io::Result<Vec<Readiness>> {
    use std::collections::BTreeMap;
    let mut interests = BTreeMap::<Descriptor, (bool, bool)>::new();
    for &(fd, read, write) in requests {
        let entry = interests.entry(fd).or_default();
        entry.0 |= read;
        entry.1 |= write;
    }
    let mut fds: Vec<_> = interests
        .iter()
        .map(|(&fd, &(read, write))| {
            let events =
                (if read { libc::POLLIN } else { 0 }) | (if write { libc::POLLOUT } else { 0 });
            libc::pollfd {
                fd,
                // Darwin omits hangup for events=0. Request its error bits
                // explicitly for a watch that must not wake on ordinary data.
                events: if events == 0 {
                    libc::POLLHUP | libc::POLLERR
                } else {
                    events
                },
                revents: 0,
            }
        })
        .collect();
    let count = fds
        .len()
        .try_into()
        .map_err(|_| io::ErrorKind::InvalidInput)?;
    #[cfg(target_vendor = "apple")]
    darwin_poll::poll(&mut fds, count, timeout_ms)?;
    #[cfg(not(target_vendor = "apple"))]
    {
        // SAFETY: initialized writable pollfd array. The caller owns every
        // native descriptor throughout; poll does not retain the buffer.
        if unsafe { libc::poll(fds.as_mut_ptr(), count, timeout_ms) } < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(requests
        .iter()
        .map(|&(fd, read, write)| {
            // BTreeMap iteration keeps fds sorted, and every requested fd was inserted.
            let result = fds[fds.binary_search_by_key(&fd, |p| p.fd).unwrap()].revents;
            Readiness {
                readable: read && result & libc::POLLIN != 0,
                writable: write && result & libc::POLLOUT != 0,
                hangup: result & libc::POLLHUP != 0,
                error: result & (libc::POLLERR | libc::POLLNVAL) != 0,
            }
        })
        .collect())
}

/// Kernel-backed levels used by `eventfd` and timer objects.
#[derive(Debug)]
pub struct LevelPair(platform::Pair);

impl LevelPair {
    pub fn new() -> io::Result<Self> {
        platform::Pair::new().map(Self)
    }

    /// Borrow the native descriptor for level 0 or 1. Keep the pair alive while
    /// using it. The descriptor is readable exactly while the level is set.
    pub fn descriptor(&self, which: usize) -> Descriptor {
        self.0.descriptor(which)
    }

    /// Change a level. The caller must serialize with its state and call this
    /// only when `on` differs from the previous state, including across fork.
    /// The state must be committed only after this operation succeeds.
    pub fn transition(&self, which: usize, on: bool) -> io::Result<()> {
        self.0.transition(which, on)
    }
}

/// Wait for readable level descriptors. Positive timeout is in milliseconds;
/// zero probes once and a negative timeout waits indefinitely. Repeated
/// descriptors retain repeated result entries. An empty indefinite wait is an
/// input error. This is a level-event wait, not a Windows file/socket poll API.
/// Owners must keep all descriptors alive for the duration of the call.
pub fn wait_readable(descriptors: &[Descriptor], timeout_ms: i32) -> io::Result<Vec<bool>> {
    if descriptors.is_empty() {
        if timeout_ms < 0 {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        std::thread::sleep(std::time::Duration::from_millis(timeout_ms as u64));
        return Ok(Vec::new());
    }
    platform::wait_readable(descriptors, timeout_ms)
}
