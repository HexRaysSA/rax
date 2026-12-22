//! Host entropy for process personalities that are not given a seed.
//!
//! | Host | Source |
//! |---|---|
//! | Linux, Android | `getrandom(2)`, or `/dev/urandom` where that call is missing or filtered |
//! | Apple, OpenBSD, WASI | `getentropy(3)` |
//! | Windows | `ProcessPrng` |
//! | Other Unix | `/dev/urandom` |
//!
//! Other targets, such as wasm32 and wasm64 with `unknown` or `none` as the
//! operating system, have no entropy source without help from an embedder.
//! `fill` reports `Unsupported` there, and a personality needs a deterministic
//! seed.

use std::io;

#[cfg(all(unix, not(any(target_vendor = "apple", target_os = "openbsd"))))]
mod device;
// glibc and musl have the function too, so Linux runs its tests.
#[cfg(any(
    target_vendor = "apple",
    target_os = "openbsd",
    target_os = "wasi",
    all(test, target_os = "linux")
))]
mod getentropy;
#[cfg(any(target_os = "android", target_os = "linux"))]
mod linux;
#[cfg(not(any(unix, windows, target_os = "wasi")))]
mod unsupported;
#[cfg(windows)]
mod windows;

#[cfg(all(
    unix,
    not(any(
        target_vendor = "apple",
        target_os = "android",
        target_os = "linux",
        target_os = "openbsd"
    ))
))]
use device as host;
#[cfg(any(target_vendor = "apple", target_os = "openbsd", target_os = "wasi"))]
use getentropy as host;
#[cfg(any(target_os = "android", target_os = "linux"))]
use linux as host;
#[cfg(not(any(unix, windows, target_os = "wasi")))]
use unsupported as host;
#[cfg(windows)]
use windows as host;

/// Fill `buf` from the host entropy source. A failure leaves `buf` unspecified
/// and carries the host's error number where the host reports one. An empty
/// buffer succeeds without asking the host.
pub fn fill(buf: &mut [u8]) -> io::Result<()> {
    if buf.is_empty() {
        return Ok(());
    }

    host::fill(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Check that `fill` writes each of `length` bytes and nothing around
    /// them. A byte that is written stays zero in every round with
    /// probability 2^-128.
    pub(super) fn assert_fills_every_byte(
        mut fill: impl FnMut(&mut [u8]) -> io::Result<()>,
        length: usize,
    ) {
        const GUARD: u8 = 0xa5;
        let mut buffer = vec![GUARD; length + 2];
        let mut seen = vec![0u8; length];

        for _ in 0..16 {
            fill(&mut buffer[1..=length]).unwrap();
            for (seen, byte) in seen.iter_mut().zip(&buffer[1..=length]) {
                *seen |= byte;
            }
        }

        assert_eq!((buffer[0], buffer[length + 1]), (GUARD, GUARD));
        assert_eq!(seen.iter().position(|&byte| byte == 0), None);
    }

    #[cfg(any(unix, windows, target_os = "wasi"))]
    #[test]
    fn host_entropy_fills_the_whole_buffer() {
        for length in [1, 32, 256, 257, (1 << 20) + 1] {
            assert_fills_every_byte(fill, length);
        }
    }

    #[test]
    fn empty_buffer_succeeds() {
        fill(&mut []).unwrap();
    }

    #[cfg(not(any(unix, windows, target_os = "wasi")))]
    #[test]
    fn host_entropy_is_unsupported() {
        let error = fill(&mut [0u8; 8]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Unsupported);
    }
}
