use super::oracle_wire::{check_reply, word_count};

#[test]
fn rejects_partial_invalid_and_mismatched_results() {
    // Two complete scalar records. Change the second to catch parsers that
    // validate only the first result.
    let mut good = vec![0u8; 8 + 2 * 184];
    good[..8].copy_from_slice(b"HEX1\x02\0\0\0");
    good[8 + 180] = 1;
    good[8 + 184 + 180] = 1;
    assert_eq!(check_reply(&good, 2, 184), Ok(()));
    for n in 0..good.len() {
        assert!(check_reply(&good[..n], 2, 184).is_err(), "{n} bytes");
    }
    for i in [0, 4, 8 + 176, 8 + 180, 8 + 184 + 176, 8 + 184 + 180] {
        let mut bad = good.clone();
        bad[i] ^= 1;
        assert!(check_reply(&bad, 2, 184).is_err(), "offset {i}");
    }
    good.push(0);
    assert!(check_reply(&good, 2, 184).is_err());
    assert!(check_reply(b"HEX1\0\0\0\0", 0, 184).is_err());
    assert!(check_reply(&[], 2, usize::MAX).is_err());
}

#[test]
fn rejects_empty_and_oversized_packets_and_fragments() {
    for limit in [4, 32] {
        assert!(std::panic::catch_unwind(|| word_count(&[], limit)).is_err());
        assert_eq!(word_count(&vec![0; limit], limit), limit as u32);
        assert!(std::panic::catch_unwind(|| word_count(&vec![0; limit + 1], limit)).is_err());
    }
}
