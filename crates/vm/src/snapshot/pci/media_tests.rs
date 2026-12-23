//! Media below and above the size from which a second thread hashes them.
use super::*;
use rax_digest::Sha256;

const SIZES: [usize; 4] = [0, 1, 65_537, 6 * 1024 * 1024 + 512];

fn capture(size: usize) -> (Vec<u8>, MediaSnapshot) {
    let bytes: Vec<u8> = (0..size)
        .map(|i| (i as u8).wrapping_mul(31) ^ (i >> 11) as u8)
        .collect();
    let saved = MediaSnapshot::capture(ImageCheckpoint {
        bytes: bytes.clone(),
        read_only: true,
    })
    .unwrap();
    (bytes, saved)
}

fn error(media: &MediaSnapshot) -> String {
    media.decompress().unwrap_err().to_string()
}

#[test]
fn media_keep_their_digest_and_content() {
    for size in SIZES {
        let (bytes, saved) = capture(size);
        assert_eq!(saved.size(), size as u64);
        assert_eq!(saved.sha256(), Sha256::digest(&bytes));
        assert_eq!(zstd::decode_all(saved.compressed_bytes()).unwrap(), bytes);
        let restored = saved.decompress().unwrap();
        assert!(restored.read_only);
        assert!(restored.bytes == bytes, "{size} bytes");
    }
}

#[test]
fn corrupt_media_are_rejected_for_the_first_defect() {
    for size in SIZES {
        let (_, saved) = capture(size);
        let mut corrupt = saved.clone();
        corrupt.digest[31] ^= 1;
        let message = error(&corrupt);
        assert!(message.contains("media SHA-256 mismatch"), "{message}");

        // The digest stays wrong, but a wrong size is found first.
        corrupt.size = size as u64 + 1;
        let message = error(&corrupt);
        assert!(message.contains("media size mismatch"), "{message}");
        if size != 0 {
            corrupt.size = size as u64 - 1;
            let message = error(&corrupt);
            assert!(message.contains("media exceeds declared size"), "{message}");
        }

        let mut truncated = saved;
        truncated.data.pop();
        let message = error(&truncated);
        assert!(!message.contains("mismatch"), "{message}");
    }
}
