//! `getentropy(3)` on Apple hosts, OpenBSD and WASI.

use std::ffi::{c_int, c_void};
use std::io;

/// Longer requests fail with `EIO`.
const MAXIMUM_REQUEST: usize = 256;

// Declared here because the crate depends on `libc` only on Unix, while WASI
// has this function in the C library that `std` links.
unsafe extern "C" {
    fn getentropy(buffer: *mut c_void, length: usize) -> c_int;
}

pub(super) fn fill(buffer: &mut [u8]) -> io::Result<()> {
    for chunk in buffer.chunks_mut(MAXIMUM_REQUEST) {
        fill_chunk(chunk)?;
    }

    Ok(())
}

fn fill_chunk(chunk: &mut [u8]) -> io::Result<()> {
    loop {
        // SAFETY: `chunk` is writable for its whole length during the call,
        // which does not keep the pointer.
        match unsafe { getentropy(chunk.as_mut_ptr().cast(), chunk.len()) } {
            0 => return Ok(()),
            -1 => {
                let error = io::Error::last_os_error();
                if error.kind() != io::ErrorKind::Interrupted {
                    return Err(error);
                }
            }
            status => {
                return Err(io::Error::other(format!("getentropy returned {status}")));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::assert_fills_every_byte;
    use super::*;

    #[test]
    fn requests_longer_than_the_limit_are_divided() {
        let mut long = [0u8; MAXIMUM_REQUEST + 1];
        assert!(fill_chunk(&mut long).is_err(), "the limit still applies");

        for length in [1, MAXIMUM_REQUEST, MAXIMUM_REQUEST + 1, 10_000] {
            assert_fills_every_byte(fill, length);
        }
    }
}
