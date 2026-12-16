use super::*;

#[test]
fn hexagon_port_boundaries_and_access_controls() {
    let mut board = Subsystem::default();
    for (start, size) in RANGES {
        assert_eq!(extent(start - 1, 8), 1);
        assert!(contains(start));
        assert_eq!(extent(start + size - 1, 8), 0);
        assert!(!contains(start + size));
        assert!(!contains(start + (1 << 32)));
        assert_eq!(extent(start + (1 << 32), 8), 8);
        assert!(!board.allowed(start + 1, false));
    }
    for i in 0..3 {
        let frame = FRAMES + i * 0x1000;
        for mask in 0..64 {
            board.write(BASE + 0x40 + i * 4, mask, 0);
            for (offset, required) in [
                (0, 1),
                (4, 1),
                (0x10, 4),
                (0x20, 32),
                (0x24, 32),
                (0x28, 32),
                (0x2c, 32),
            ] {
                assert_eq!(board.allowed(frame + offset, false), mask & required != 0);
                assert_eq!(
                    board.allowed(frame + offset, true),
                    offset >= 0x20 && mask & required != 0
                );
            }
            assert!(board.allowed(frame + 0xfd0, false));
            assert!(!board.allowed(frame + 0xfd0, true));
            assert!(board.allowed(frame + 0x14, true));
            assert!(!board.allowed(frame + 0x18, false));
        }
    }
}

#[test]
fn hexagon_timer_phase_wrap_mask_and_signed_deadlines() {
    let mut board = Subsystem::default();
    let start = (1u64 << 56) - 7;
    let mut now = start;
    for i in 1..=125 {
        (now, _) = board.tick(now, 1);
        assert_eq!(now, (start + i * 12 / 125) % (1 << 56));
    }
    assert_eq!(now, 5);
    let frame = FRAMES + 0x2000;
    let read = |b: &Subsystem, off| b.read(frame + off, now, [0; 2]).unwrap();
    board.write(frame + 0x28, (-8i32) as u32, now);
    assert_eq!(read(&board, 0x24), 0x00ff_ffff);
    assert_eq!(read(&board, 0x20), 0xffff_fffd);
    assert_eq!(read(&board, 0x28), 0xffff_fff8);
    board.write(VIC + 0x200, 1 << 4, now);
    assert_eq!(board.write(frame + 0x2c, 3, now), None);
    assert_eq!(read(&board, 0x2c), 7);
    assert_eq!(
        board.write(frame + 0x2c, 1, now),
        Some(Signal { irq: 4, group: 0 })
    );
    // Masking then acknowledging the line must leave the level source enabled.
    board.write(frame + 0x2c, 3, now);
    assert_eq!(board.acknowledge(4), None);
    assert_eq!(board.read(VIC + 0x100, now, [0; 2]), Some(16));
    board.write(frame + 0x28, 2, now);
    board.write(frame + 0x2c, 1, now);
    assert_eq!(read(&board, 0x2c), 1);
    assert_eq!(board.wake_after(now, !4), None);
    assert_eq!(board.wake_after(now, 4), Some(21));
    let (near, signal) = board.tick(now, 20);
    assert_eq!((near, signal), (6, None));
    assert_eq!(board.wake_after(near, 4), Some(1));
    assert_eq!(board.tick(near, 1), (7, Some(Signal { irq: 4, group: 0 })));
}

#[test]
fn hexagon_slow_timer_wait_across_wrap_exceeds_u64_packet_count() {
    let mut board = Subsystem::default();
    let start = (1 << 56) - 2;
    board.write(BASE, 1, start);
    board.write(VIC + 0x200, 4, start);
    board.write(FRAMES + 0x20, 0, start);
    board.write(FRAMES + 0x24, 1 << 21, start);
    board.write(FRAMES + 0x2c, 1, start);
    let delay = ((1u128 << 53) + 2) * 200_000_000;
    assert!(delay > u128::from(u64::MAX));
    assert_eq!(board.wake_after(start, 4), Some(delay));
    let (near, signal) = board.tick(start, delay - 1);
    assert_eq!((near, signal), ((1 << 53) - 1, None));
    assert_eq!(
        board.tick(near, 1),
        (1 << 53, Some(Signal { irq: 2, group: 0 }))
    );
}

#[test]
fn hexagon_queued_edge_waits_for_matching_ack_and_requires_reenable() {
    let mut board = Subsystem::default();
    // IRQ 1023 uses the last SELECT field in the highest 32-bit slice.
    board.write(VIC + 0x7fc, 0xb000_0000, 0);
    board.write(VIC + 0x2fc, 1 << 31, 0);
    board.write(VIC + 0x280, 1, 0);
    board.write(FAST, 0, 0);
    board.write(FAST, 1023, 0);
    assert_eq!(
        board.write(FAST, 0x2_03ff, 0),
        Some(Signal {
            group: 3,
            irq: 1023
        })
    );
    assert_eq!(board.write(FAST, 0x2_0000, 0), None);
    assert_eq!(board.read(VIC + 0x500, 0, [0; 2]), Some(1));
    assert_eq!(board.read(VIC + 0x17c, 0, [0; 2]), Some(0));
    assert_eq!(board.acknowledge(4), None);
    assert_eq!(board.read(VIC + 0x3fc, 0, [0; 2]), Some(1 << 31));
    assert_eq!(board.acknowledge(32), Some(Signal { group: 0, irq: 0 }));
    board.write(FAST, 0x2_03ff, 0);
    assert_eq!(board.acknowledge(4), None);
    assert_eq!(
        board.write(FAST, 1023, 0),
        Some(Signal {
            group: 3,
            irq: 1023
        })
    );
    assert!(board.valid());
}
