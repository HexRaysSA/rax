//! V69 PRM p.331. L2 locks use the physical line and a late, exclusive predicate.
use super::*;

const LOCK: u32 = 0xa0e4_e000; // P0=L2LOCKA(R4)
const UNLOCK: u32 = 0xa664_c000;
const READ_P: u32 = 0x8940_c000;
const TAG_R: u32 = 0xa460_c000;
const TAG_W: u32 = 0xa440_c000;

fn read(selector: u32, dst: u32) -> u32 {
    TAG_R | selector << 16 | dst
}
fn put(selector: u32, src: u32) -> u32 {
    TAG_W | selector << 16 | src << 8
}

#[test]
fn same_physical_line_hits_even_when_all_ways_are_locked() {
    // All nine addresses select set 3. Distinct lines are 128 KiB apart.
    let mut r = HexagonRegisters::default();
    let mut words = vec![];
    for way in 0..8 {
        r.r[way + 8] = 0x180 + way as u32 * 0x20000;
        words.push((LOCK & !0x1f_0000) | ((way as u32 + 8) << 16));
        words.push(READ_P | (way as u32 + 16));
    }
    r.r[4] = 0x10_01ff;
    r.r[5] = 0x1ff;
    r.r[6] = 0x300;
    r.r[7] = 0x301;
    words.extend([
        LOCK,
        READ_P | 24, // ninth line fails, no eviction
        read(6, 25),
        read(7, 26),
        LOCK | 1 << 16,
        READ_P | 27, // last byte of the first locked line
        UNLOCK | 1 << 16,
        read(6, 28),
        LOCK,
        READ_P | 29,
        read(6, 30),
        read(7, 31),
    ]);
    let (after, _) = traced(&words, r);
    assert_eq!(&after.r[16..24], &[0xff; 8]);
    assert_eq!(
        &after.r[24..32],
        &[0, 0x14, 0x414, 0xff, 4, 0xff, 0x2014, 0x414]
    );
}

#[test]
fn tagged_hits_keep_dirty_state_and_unlock_miss_never_allocates() {
    let mut r = HexagonRegisters::default();
    r.r[4] = 0x1234_5678;
    r.r[5] = 0x1236_5600; // same set, different tag
    r.r[6] = 0x0ac03;
    r.r[7] = 0xc024_6806;
    r.r[8] = 0x0ac00;
    let (after, _) = traced(
        &[
            put(6, 7),
            LOCK,
            read(6, 9),
            read(8, 10),
            UNLOCK | 1 << 16,
            read(6, 11),
            UNLOCK,
            read(6, 12),
            read(8, 13),
        ],
        r,
    );
    assert_eq!(
        &after.r[9..14],
        &[0xc024_6816, 0, 0xc024_6816, 0xc024_6806, 0]
    );
}

#[test]
fn allocation_skips_locked_and_reserved_ways_and_prefers_an_invalid_way() {
    let mut r = HexagonRegisters::default();
    r.r[4] = 0x2_0000;
    for i in 0..4 {
        r.r[8 + i] = i as u32;
    }
    r.r[12..15].copy_from_slice(&[0x408, 0x810, 0xc06]);
    let (after, _) = traced(
        &[
            put(8, 12),
            put(9, 13),
            put(10, 14),
            LOCK,
            READ_P | 16,
            read(8, 17),
            read(9, 18),
            read(10, 19),
            read(11, 20),
        ],
        r,
    );
    assert_eq!(&after.r[16..21], &[0xff, 0x408, 0x810, 0xc06, 0x414]);
}

#[test]
fn packet_peers_see_old_selector_and_old_predicate() {
    let mut r = HexagonRegisters::default();
    r.r[4] = 0x1ff;
    r.r[5] = 0x300;
    r.r[6] = 0x400;
    r.r[8] = 0x20000;
    r.r[7] = 0x20000;
    r.r[9] = 42;
    let (after, _) = traced(
        &[
            0xb004_4024,
            LOCK | 1, // R4=add(R4,#1), P1=L2LOCKA(R4)
            read(5, 10),
            read(6, 11),
            0x7e20_4029,
            0xa0e8_e003, // if(P1) R9=#1, P3=L2LOCKA(R8)
            0xf207_4802,
            0xa0e8_e001, // P2=cmp.eq(R7,R8), P1=L2LOCKA(R8)
            READ_P | 1 << 16 | 12,
            READ_P | 2 << 16 | 13,
            READ_P | 3 << 16 | 14,
            0x0612_4d15,
            0x7800_44e9,
            0xa0e8_e001,
        ],
        r.clone(),
    );
    assert_eq!(after.r[4], 0x200);
    assert_eq!(&after.r[9..15], &[0x6123_4567, 0x14, 0, 255, 255, 255]);
    let (after, _) = traced(&[0x7e20_4029, 0xa0e8_e001, READ_P | 1 << 16 | 10], r);
    assert_eq!(&after.r[9..11], &[42, 255]);
}

#[test]
fn late_predicate_rejects_forwarding_auto_and_and_non_arithmetic_peers() {
    for peer in [0xf207_4801, 0x7e20_6029, 0xeb01_4203, 0x9181_4001] {
        let words = [0x6700_c006, peer, 0xa0e8_e001]; // SSR=0, then packet
        let mut cpu = HexagonVcpu::new_hardware(
            0,
            image(&words, Endianness::Little),
            HexagonIsa::V68,
            Endianness::Little,
        );
        for _ in 0..2 {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        assert_eq!(cpu.hardware().unwrap().read(6), 0x2_0015, "peer={peer:x}");
        assert_eq!(cpu.instruction_count(), 1);
        assert_eq!(regs(&cpu).p[1], 0);
    }
}

#[test]
fn replacing_a_full_set_preserves_locked_rows_until_explicit_release() {
    // All eight ways are valid in set 0. Way zero is locked, way one
    // reserved. The first replacement candidate is dirty way two.
    let mut r = HexagonRegisters::default();
    let mut words = vec![];
    for way in 0..8 {
        r.r[8 + way] = way as u32;
        r.r[16 + way] = (way as u32 + 1) * 0x400 | [0x14, 0x0c, 6, 4, 4, 4, 4, 4][way];
        words.push(put(8 + way as u32, 16 + way as u32));
    }
    words.extend([
        LOCK,
        READ_P | 1,
        read(8, 24),
        read(9, 25),
        read(10, 26),
        0xa820_c800,
        read(8, 27),
        read(10, 28),
    ]);
    let (after, _) = traced(&words, r);
    assert_eq!(after.r[1], 255);
    assert_eq!(&after.r[24..29], &[0x414, 0x80c, 0x14, 0x404, 4]);
}

#[test]
fn every_revision_keeps_predicate_and_gpr_destinations_distinct() {
    use HexagonIsa::*;
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        let mut r = HexagonRegisters::default();
        r.r[4] = 0xffff_ffff;
        r.r[5] = 0x3ff00;
        // The dash bits of L2LOCKA carry no selector information.
        // An ALU peer writing R1 does not conflict with P1.
        let (after, _) = traced_revision(
            &[
                0x7800_4021,
                LOCK | 0x1ffd,
                read(5, 6),
                UNLOCK | 0x3fff,
                read(5, 7),
            ],
            r,
            isa,
        );
        assert_eq!(after.r[1], 1);
        assert_eq!(after.p, [0, 255, 0, 0]);
        assert_eq!(&after.r[6..8], &[0x01ff_ff14, 0x01ff_ff04]);
    }
}
