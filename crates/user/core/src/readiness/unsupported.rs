use super::Descriptor;
use std::io;

#[derive(Debug)]
pub(super) struct Pair;

impl Pair {
    pub(super) fn new() -> io::Result<Self> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "readiness pairs are not available on this target",
        ))
    }

    pub(super) fn descriptor(&self, _which: usize) -> Descriptor {
        -1
    }

    pub(super) fn transition(&self, _which: usize, _on: bool) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "readiness pairs are not available on this target",
        ))
    }
}

pub(super) fn wait_readable(
    _descriptors: &[Descriptor],
    _timeout_ms: i32,
) -> io::Result<Vec<bool>> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "descriptor waits are not available on this target",
    ))
}
