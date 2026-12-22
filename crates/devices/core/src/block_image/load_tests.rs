//! Loading with an observer: contents, chunk order and changing sources.
use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};

const CHUNK: usize = LOAD_CHUNK as usize;

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Source {
    path: PathBuf,
}

impl Source {
    fn new(bytes: &[u8]) -> Self {
        let path = std::env::temp_dir().join(format!(
            "rax-image-load-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, bytes).unwrap();
        Self { path }
    }

    fn set_length(&self, length: usize) {
        OpenOptions::new()
            .write(true)
            .open(&self.path)
            .unwrap()
            .set_len(length as u64)
            .unwrap();
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        std::fs::remove_file(&self.path).unwrap();
    }
}

fn pattern(length: usize) -> Vec<u8> {
    (0..length)
        .map(|i| (i as u8).wrapping_mul(29) ^ (i >> 9) as u8 ^ (i >> 16) as u8)
        .collect()
}

#[test]
fn the_observer_receives_every_byte_once_and_in_order() {
    for length in [
        512,
        CHUNK - 512,
        CHUNK,
        CHUNK + 512,
        2 * CHUNK,
        5 * CHUNK + 1024,
    ] {
        let bytes = pattern(length);
        let source = Source::new(&bytes);
        for mode in [
            ImageMode::ReadOnly,
            ImageMode::ReadWrite,
            ImageMode::CopyOnWrite,
        ] {
            let mut observed = Vec::new();
            let image = BlockImage::open_observed(&source.path, mode, length as u64, |chunk| {
                assert!(!chunk.is_empty());
                observed.extend_from_slice(chunk);
            })
            .unwrap();
            assert!(observed == bytes, "{length} bytes, {mode:?}");
            assert!(*image == *bytes, "{length} bytes, {mode:?}");
            assert_eq!(image.mode(), mode);
        }
    }
}

#[test]
fn a_rejected_source_is_not_observed() {
    let source = Source::new(&pattern(1024));
    let holder = BlockImage::open(&source.path, ImageMode::ReadWrite, 1024).unwrap();
    let open = |max_bytes| {
        BlockImage::open_observed(&source.path, ImageMode::ReadOnly, max_bytes, |_| {
            panic!("observed a rejected source")
        })
    };
    assert_eq!(open(0).unwrap_err().kind(), io::ErrorKind::InvalidInput);
    assert_eq!(open(1024).unwrap_err().kind(), io::ErrorKind::WouldBlock);
    drop(holder);
    assert_eq!(open(512).unwrap_err().kind(), io::ErrorKind::InvalidData);
    source.set_length(1000);
    assert_eq!(open(1024).unwrap_err().kind(), io::ErrorKind::InvalidData);
}

/// The observer runs between two reads, so it can change the source there.
#[test]
fn a_length_that_changes_during_the_load_is_rejected() {
    let length = 3 * CHUNK;
    for (changed_length, chunk_number, kind, message) in [
        (
            length + 512,
            1,
            io::ErrorKind::InvalidData,
            "image length changed while loading",
        ),
        (
            length + 512,
            3,
            io::ErrorKind::InvalidData,
            "image length changed while loading",
        ),
        (
            length - 512,
            1,
            io::ErrorKind::UnexpectedEof,
            "failed to fill whole buffer",
        ),
        (
            CHUNK,
            1,
            io::ErrorKind::UnexpectedEof,
            "failed to fill whole buffer",
        ),
        // Every byte was read before the file became shorter.
        (
            length - 512,
            3,
            io::ErrorKind::InvalidData,
            "image length changed while loading",
        ),
    ] {
        let source = Source::new(&pattern(length));
        let mut chunks = 0;
        let error = BlockImage::open_observed(
            &source.path,
            ImageMode::CopyOnWrite,
            MAX_IMAGE_BYTES,
            |_| {
                chunks += 1;
                if chunks == chunk_number {
                    source.set_length(changed_length);
                }
            },
        )
        .unwrap_err();
        assert_eq!(error.kind(), kind, "{changed_length} at {chunk_number}");
        assert_eq!(error.to_string(), message);
    }
}

/// Returns one result per call.
struct Script(VecDeque<io::Result<Vec<u8>>>);

impl Read for Script {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let Some(result) = self.0.pop_front() else {
            return Ok(0);
        };
        let mut bytes = result?;
        let count = bytes.len().min(buffer.len());
        buffer[..count].copy_from_slice(&bytes[..count]);
        let rest = bytes.split_off(count);
        if !rest.is_empty() {
            self.0.push_front(Ok(rest));
        }
        Ok(count)
    }
}

#[test]
fn short_and_interrupted_reads_resume() {
    let bytes = pattern(CHUNK + 1000);
    let mut script = VecDeque::new();
    for part in bytes.chunks(999) {
        script.push_back(Ok(part.to_vec()));
        script.push_back(Err(io::ErrorKind::Interrupted.into()));
    }
    let mut observed = Vec::new();
    let loaded = load(Script(script), bytes.len() as u64, |chunk| {
        observed.extend_from_slice(chunk);
    })
    .unwrap();
    assert!(loaded == bytes);
    assert!(observed == bytes);
}

#[test]
fn a_read_error_ends_the_load_before_its_chunk_is_observed() {
    let bytes = pattern(CHUNK + 100);
    let script = VecDeque::from([
        Ok(bytes),
        Err(io::Error::other("injected host media failure")),
    ]);
    let mut observed = 0;
    let error = load(Script(script), 2 * LOAD_CHUNK, |chunk| {
        observed += chunk.len();
    })
    .unwrap_err();
    assert_eq!(error.to_string(), "injected host media failure");
    assert_eq!(observed, CHUNK);
}
