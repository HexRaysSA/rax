//! Regions large enough to be hashed on a second thread.
use super::*;

const LARGE: usize = 6 * 1024 * 1024 + 4096;
const SECOND: u64 = 0x4000_0000;

fn pattern(size: usize, seed: u8) -> Vec<u8> {
    (0..size)
        .map(|i| (i as u8).wrapping_mul(17) ^ (i >> 12) as u8 ^ seed)
        .collect()
}

fn capture(reported: u64) -> (PhysicalMemorySnapshot, Vec<u8>) {
    let memory =
        GuestMemoryMmap::from_ranges(&[(GuestAddress(0), LARGE), (GuestAddress(SECOND), LARGE)])
            .unwrap();
    for (address, seed) in [(0, 0x51), (SECOND, 0xa7)] {
        memory
            .write_slice(&pattern(LARGE, seed), GuestAddress(address))
            .unwrap();
    }
    PhysicalMemorySnapshot::capture_with_projection(&memory, reported).unwrap()
}

/// The frame of an encoder that receives the bytes in chunks, as capture sends them.
fn frame(bytes: &[u8]) -> Vec<u8> {
    let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), 3).unwrap();
    for chunk in bytes.chunks(64 * 1024) {
        encoder.write_all(chunk).unwrap();
    }
    encoder.finish().unwrap()
}

/// The same image without the proof that capture stored with it.
fn unverified(saved: &PhysicalMemorySnapshot) -> PhysicalMemorySnapshot {
    PhysicalMemorySnapshot::new(saved.regions.clone())
}

#[test]
fn large_regions_keep_their_frames_digests_and_cache_identity() {
    let (saved, projection) = capture(LARGE as u64);
    for (region, seed) in saved.regions.iter().zip([0x51, 0xa7]) {
        let bytes = pattern(LARGE, seed);
        assert_eq!(region.digest, Sha256::digest(&bytes));
        assert!(region.data == frame(&bytes));
    }
    assert!(projection == frame(&pattern(LARGE, 0x51)));
    assert_eq!(saved.verified.get(), Some(&saved.fingerprint()));
    let key = saved.verified_projection.get().unwrap();
    assert!(
        *key == ProjectionKey {
            physical: saved.fingerprint(),
            projection: Sha256::digest(&projection),
            reported: LARGE as u64,
        }
    );

    let loaded = unverified(&saved);
    loaded.verify_projection(&projection, LARGE as u64).unwrap();
    assert_eq!(loaded.verified.get(), saved.verified.get());
}

#[test]
fn a_digest_mismatch_ends_the_visit_before_the_next_region() {
    let (saved, _) = capture(LARGE as u64);
    let mut corrupt = unverified(&saved);
    corrupt.regions[0].digest[0] ^= 1;
    let mut visited = 0;
    let error = corrupt
        .visit_image(corrupt.fingerprint(), |address, bytes| {
            assert_eq!(address, visited);
            visited += bytes.len() as u64;
            Ok(())
        })
        .unwrap_err();
    assert!(
        error.to_string().contains("region SHA-256 mismatch"),
        "{error}"
    );
    assert_eq!(visited, LARGE as u64);
    assert!(corrupt.verified.get().is_none());
}

#[test]
fn a_failed_visitor_receives_no_more_data() {
    let (saved, _) = capture(LARGE as u64);
    let loaded = unverified(&saved);
    let mut calls = 0;
    let error = loaded
        .visit_image(loaded.fingerprint(), |_, _| {
            calls += 1;
            if calls == 3 {
                return Err(invalid("visitor failed"));
            }
            Ok(())
        })
        .unwrap_err();
    assert!(error.to_string().contains("visitor failed"), "{error}");
    assert_eq!(calls, 3);
    assert!(loaded.verified.get().is_none());
}

#[test]
fn wrong_sizes_are_reported_before_a_wrong_digest() {
    let (saved, _) = capture(LARGE as u64);
    for (size, expected) in [
        (LARGE as u64 - 1, "region exceeds declared size"),
        (LARGE as u64 + 1, "region size mismatch"),
    ] {
        let mut corrupt = unverified(&saved);
        corrupt.regions[1].size = size;
        corrupt.regions[1].digest[0] ^= 1;
        let error = corrupt.verify().unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
}

#[test]
fn a_projection_across_a_hole_is_rejected() {
    let memory =
        GuestMemoryMmap::from_ranges(&[(GuestAddress(0), LARGE), (GuestAddress(SECOND), LARGE)])
            .unwrap();
    for (reported, expected) in [
        (SECOND + 4096, "reported projection has a hole"),
        (LARGE as u64 + 4096, "reported projection is not backed"),
    ] {
        let error = PhysicalMemorySnapshot::capture_with_projection(&memory, reported).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
}
