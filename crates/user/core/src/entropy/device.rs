//! `/dev/urandom`, for Unix hosts without a dependable system call.

use std::fs::File;
use std::io::{self, Read};

/// Fill `buffer` from `/dev/urandom`. The device is opened for each request:
/// this path is rare, and a descriptor kept for the life of the process would
/// be visible to code that closes or enumerates descriptors.
pub(super) fn fill(buffer: &mut [u8]) -> io::Result<()> {
    let mut device = File::open("/dev/urandom")?;
    fill_exact(buffer, |rest| device.read(rest))
}

/// Call `read` until it has filled `buffer`. `read` returns how many leading
/// bytes of its argument it wrote. An interrupted call is repeated, and a
/// count that would leave the loop without progress or outside the buffer is
/// an error.
pub(super) fn fill_exact(
    mut buffer: &mut [u8],
    mut read: impl FnMut(&mut [u8]) -> io::Result<usize>,
) -> io::Result<()> {
    while !buffer.is_empty() {
        let count = match read(buffer) {
            Ok(count) => count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        if count == 0 || count > buffer.len() {
            return Err(io::Error::other(format!(
                "host entropy source returned {count} of {} bytes",
                buffer.len()
            )));
        }
        buffer = &mut buffer[count..];
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_fills_the_whole_buffer() {
        super::super::tests::assert_fills_every_byte(fill, 257);
    }

    #[test]
    fn short_and_interrupted_reads_continue_where_they_stopped() {
        let mut replies = [Some(3), None, Some(1), Some(4)].into_iter();
        let mut requested = Vec::new();
        let mut next = 1u8;
        let mut buffer = [0u8; 8];

        fill_exact(&mut buffer, |rest| {
            requested.push(rest.len());
            let Some(count) = replies.next().unwrap() else {
                return Err(io::ErrorKind::Interrupted.into());
            };
            for byte in &mut rest[..count] {
                *byte = next;
                next += 1;
            }
            Ok(count)
        })
        .unwrap();

        assert_eq!(buffer, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(requested, [8, 5, 5, 4]);
    }

    #[test]
    fn impossible_counts_are_errors() {
        for count in [0, 9, usize::MAX] {
            let error = fill_exact(&mut [0u8; 8], |_| Ok(count)).unwrap_err();
            assert_eq!(error.raw_os_error(), None);
            assert!(
                error.to_string().contains(&format!("{count} of 8")),
                "{error}"
            );
        }
    }

    #[test]
    fn empty_buffer_does_not_reach_the_source() {
        fill_exact(&mut [], |_| panic!("no bytes were requested")).unwrap();
    }
}
