//! Targets without a host entropy source.

use std::io;

pub(super) fn fill(_buffer: &mut [u8]) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "host entropy is not available on this target",
    ))
}
