use super::{Descriptor, poll_descriptors};
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;

#[derive(Debug)]
pub(super) struct Pair {
    ends: [UnixStream; 2],
}

impl Pair {
    pub(super) fn new() -> io::Result<Self> {
        let (a, b) = UnixStream::pair()?;
        a.set_nonblocking(true)?;
        b.set_nonblocking(true)?;
        Ok(Self { ends: [a, b] })
    }

    pub(super) fn descriptor(&self, which: usize) -> Descriptor {
        self.ends[which].as_raw_fd()
    }

    pub(super) fn transition(&self, which: usize, on: bool) -> io::Result<()> {
        let mut reader = &self.ends[which];
        let mut writer = &self.ends[1 - which];
        loop {
            let result = if on {
                writer.write(&[1])
            } else {
                reader.read(&mut [0])
            };
            match result {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Ok(1) => return Ok(()),
                Ok(_) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Err(e) => return Err(e),
            }
        }
    }
}

pub(super) fn wait_readable(descriptors: &[Descriptor], timeout_ms: i32) -> io::Result<Vec<bool>> {
    let requests: Vec<_> = descriptors.iter().map(|&fd| (fd, true, false)).collect();
    let ready = poll_descriptors(&requests, timeout_ms)?;
    if ready.iter().any(|r| r.error || r.hangup) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid level descriptor",
        ));
    }
    Ok(ready.iter().map(|r| r.readable).collect())
}
