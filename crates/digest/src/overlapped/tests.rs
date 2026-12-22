use super::*;
use std::convert::Infallible;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// A fixed-seed xorshift64 stream.
fn random_bytes(length: usize) -> Vec<u8> {
    let mut x = 0x4f56_4552_4c41_5021u64;
    let mut bytes = vec![0; length];
    for word in bytes.chunks_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        word.copy_from_slice(&x.to_le_bytes()[..word.len()]);
    }
    bytes
}

/// Both ways to hash, whatever `new` would choose for the length and the host.
fn hashers() -> [(&'static str, OverlappedSha256); 2] {
    let worker = Worker::start().expect("test hosts have threads");
    [
        ("caller", OverlappedSha256(Hasher::caller())),
        ("thread", OverlappedSha256(Hasher::Thread(worker))),
    ]
}

/// Copies the next bytes of `data`, at most `step` of them.
fn append<'a>(hasher: &'a mut OverlappedSha256, data: &[u8], step: usize) -> &'a [u8] {
    let result = hasher.fill(|buffer| {
        assert_eq!(buffer.len(), CHUNK);
        let length = data.len().min(step);
        buffer[..length].copy_from_slice(&data[..length]);
        Ok::<_, Infallible>(length)
    });
    match result {
        Ok(chunk) => chunk,
        Err(error) => match error {},
    }
}

#[test]
fn chunks_are_returned_unchanged_and_hash_to_the_digest_of_the_message() {
    let data = random_bytes((2 * CHUNKS + 1) * CHUNK + 13);
    let lengths = [
        0,
        1,
        63,
        64,
        65,
        CHUNK - 1,
        CHUNK,
        CHUNK + 1,
        CHUNKS * CHUNK,
        data.len(),
    ];
    for length in lengths {
        let data = &data[..length];
        for step in [CHUNK, CHUNK - 1, 40_009] {
            for (name, mut hasher) in hashers() {
                let mut rest = data;
                while !rest.is_empty() {
                    let chunk = append(&mut hasher, rest, step);
                    assert_eq!(chunk, &rest[..rest.len().min(step)], "{name}");
                    rest = &rest[chunk.len()..];
                }
                assert_eq!(append(&mut hasher, rest, step), b"", "{name}");
                assert_eq!(
                    hasher.finalize(),
                    Sha256::digest(data),
                    "{name}, {length} bytes in steps of {step}"
                );
            }
        }
    }
}

#[test]
fn only_long_messages_start_a_thread() {
    let on_thread = |length| matches!(OverlappedSha256::new(length).0, Hasher::Thread(_));
    let two_cpus = available_parallelism().unwrap().get() > 1;
    assert!(!on_thread(0));
    assert!(!on_thread(MIN_THREAD_BYTES - 1));
    assert_eq!(on_thread(MIN_THREAD_BYTES), two_cpus);
    assert_eq!(on_thread(u64::MAX), two_cpus);
}

#[test]
fn the_expected_length_does_not_limit_the_message() {
    let data = random_bytes(3 * CHUNK);
    for expected in [0, u64::MAX] {
        let mut hasher = OverlappedSha256::new(expected);
        for part in data.chunks(CHUNK) {
            append(&mut hasher, part, CHUNK);
        }
        assert_eq!(hasher.finalize(), Sha256::digest(&data));
    }
}

#[test]
fn failed_reads_leave_the_message_unchanged_and_can_be_repeated() {
    let data = random_bytes(CHUNKS * CHUNK);
    for (name, mut hasher) in hashers() {
        for part in data.chunks(CHUNK) {
            // More failures than chunks, so none of them may use one up.
            for attempt in 0..2 * CHUNKS {
                let result = hasher.fill(|buffer| {
                    buffer.fill(0xee);
                    Err(attempt)
                });
                assert_eq!(result, Err(attempt), "{name}");
            }
            append(&mut hasher, part, CHUNK);
        }
        assert_eq!(hasher.finalize(), Sha256::digest(&data), "{name}");
    }
}

#[test]
fn a_hasher_can_be_dropped_at_any_point() {
    let data = random_bytes(CHUNK);
    for fills in 0..=2 * CHUNKS {
        for (_, mut hasher) in hashers() {
            for _ in 0..fills {
                append(&mut hasher, &data, CHUNK);
            }
            drop(hasher);
        }
    }
}

#[test]
fn a_panic_of_the_caller_propagates_and_releases_the_thread() {
    let data = &random_bytes(CHUNK);
    for (name, mut hasher) in hashers() {
        let panic = catch_unwind(AssertUnwindSafe(move || {
            append(&mut hasher, data, CHUNK);
            let _ = hasher.fill(|_| -> Result<usize, ()> { panic!("reading failed") });
        }))
        .unwrap_err();
        assert_eq!(
            panic.downcast_ref::<&str>(),
            Some(&"reading failed"),
            "{name}"
        );
    }
}

#[test]
fn a_read_cannot_report_more_than_the_buffer_holds() {
    for (name, mut hasher) in hashers() {
        let result = catch_unwind(AssertUnwindSafe(|| {
            let _ = hasher.fill(|_| Ok::<_, ()>(CHUNK + 1));
        }));
        assert!(result.is_err(), "{name}");
        // The rejected length must not reach the thread.
        assert_eq!(hasher.finalize(), Sha256::digest([]), "{name}");
    }
}

/// Lengths on both sides of the one that starts a thread.
fn whole_messages() -> [Vec<u8>; 4] {
    let threshold = MIN_THREAD_BYTES as usize;
    [0, 1, threshold - 1, threshold + STOP_INTERVAL + 7].map(random_bytes)
}

#[test]
fn digest_while_returns_the_digest_and_the_result_of_the_work() {
    for data in whole_messages() {
        let result = digest_while(&data, || Ok::<_, ()>(data.len()));
        assert_eq!(result, Ok((Sha256::digest(&data), data.len())));
    }
}

#[test]
fn digest_while_passes_errors_and_panics_of_the_work_on() {
    for data in whole_messages() {
        assert_eq!(
            digest_while(&data, || Err::<(), _>("failed")),
            Err("failed")
        );
        let panic = catch_unwind(|| digest_while(&data, || -> Result<(), ()> { panic!("broken") }))
            .unwrap_err();
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"broken"));
    }
}
