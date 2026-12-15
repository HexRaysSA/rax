//! HVM Table A-1, §8.2 and §10 on the one-processor Comet board.
use super::*;

const CACHE: u32 = 0x5480_c114;
const YIELD: u32 = 0x5480_c204;
const START: u32 = 0x5480_c208;
const VPID: u32 = 0x5480_c210;
const GETTIME: u32 = 0x5480_c118;

#[test]
fn comet_single_processor_has_no_spare_vp_or_waiting_peer() {
    for level in LEVELS {
        let mut g = Guest::new(level, &[(0x1000, &[YIELD, START, VPID, YIELD, GETTIME])], 0);
        let args = [0x1000, 0x7000, 0xefff_0000, 0x5555_aaaa];
        g.args(&args);
        let before = regs(&g.cpu);
        assert_eq!(g.step(0x1004, true).r, before.r);
        let mut expected = before.r;
        expected[0] = u32::MAX;
        assert_eq!(g.step(0x1008, true).r, expected);
        expected[0] = 0;
        assert_eq!(g.step(0x100c, true).r, expected);
        assert_eq!(g.step(0x1010, true).r, expected);
        assert_eq!(&g.step(0x1014, true).r[..2], &[24, 0]);
    }
}

#[test]
fn virtual_processor_and_cache_calls_are_guest_only() {
    for level in LEVELS {
        for word in [CACHE, YIELD, START, VPID] {
            let mut g = Guest::enter_user(level, &[word], &[GETREGS], &[]);
            // A privilege exception takes priority over an invalid cache range.
            g.args(&[5, 0xffff_ffff, 3]);
            let pc = g.ctx.pc as u32;
            assert_eq!(g.step(0x1808, false).r[0], 5);
            let record = g.step(0x180c, true);
            assert_eq!(&record.r[..2], &[pc, ENABLED_USER | 0x1b]);
        }
    }
}

#[test]
fn cache_whole_and_reserved_operations_ignore_range_arguments() {
    for level in LEVELS {
        let mut g = Guest::new(level, &[(0x1000, &[CACHE; 9])], 0);
        for op in [0, 1, 2, 6, 7, u32::MAX] {
            g.args(&[op, u32::MAX, 0x1000, 27]);
            let r = g.step(g.ctx.pc as u32 + 4, true);
            let status = if op <= 2 { 0 } else { u32::MAX };
            assert_eq!(&r.r[..4], &[status, u32::MAX, 0x1000, 27]);
        }
        // An empty range contains no pages, even at an invalid address.
        for op in 3..=5 {
            g.args(&[op, u32::MAX, 0]);
            assert_eq!(g.step(g.ctx.pc as u32 + 4, true).r[0], 0);
        }
    }
}

#[test]
fn cache_ranges_stop_at_first_protected_byte_without_partial_retirement() {
    for level in LEVELS {
        for op in 3..=5 {
            for (pde, start, len, fault) in [
                (0xe05, 0x1fff, 0x1001, None),
                (0xa05, 0x1fff, 1, Some(0x1fff)),
                // Segment 0 is writable, segment 1 has no descriptors.
                (0xe05, 0x003f_fffd, 3, None),
                (0xe05, 0x003f_fffd, 4, Some(0x0040_0000)),
                (0xe05, 0, 0xffff_ffff, Some(0x0040_0000)),
                (0xe05, 0xffff_ffff, 2, Some(0xffff_ffff)),
            ] {
                let mut g = Guest::new(
                    level,
                    &[
                        (0x1000, &[SETVEC, NEWMAP, CACHE, GETTIME]),
                        (0x1808, &[GETREGS, GETTIME]),
                    ],
                    pde,
                );
                g.step(0x1004, true);
                g.args(&[0x2000, 1]);
                g.step(0x1008, true);
                g.args(&[op, start, len, 0x9988]);
                if let Some(address) = fault {
                    assert_eq!(&g.step(0x1808, false).r[..4], &[op, start, len, 0x9988]);
                    assert_eq!(&g.step(0x180c, true).r[..4], &[0x1008, 0x23, 0, address]);
                    assert_eq!(&g.step(0x1810, true).r[..2], &[18, 0]);
                } else {
                    assert_eq!(&g.step(0x100c, true).r[..4], &[0, start, len, 0x9988]);
                    assert_eq!(&g.step(0x1010, true).r[..2], &[18, 0]);
                }
            }
        }
    }
}

#[test]
fn idsync_retains_new_instruction_bytes_for_the_next_fetch() {
    use rax::smir::ir::memory::SmirMemory;
    const CHANGE: u32 = 0x7800_c6e8; // r8 = #55
    for level in LEVELS {
        let mut g = Guest::new(level, &[(0x1000, &[0xa184_c000, CACHE, 0x7f00_c000])], 0);
        g.args(&[CHANGE, 0, 0, 0, 0x1008]);
        g.step(0x1004, true);
        g.args(&[5, 0x1008, 4]);
        assert_eq!(g.step(0x1008, true).r[0], 0);
        // Feed the lifter the bytes actually published by the preceding
        // store. The direct CPU refetches independently from its own RAM.
        g.mem.read(0x1008, &mut g.image[0x1008..0x100c]).unwrap();
        assert_eq!(&g.image[0x1008..0x100c], &CHANGE.to_le_bytes());
        assert_eq!(g.step(0x100c, true).r[8], 55);
    }
}

#[test]
fn cache_malformed_descriptor_is_a_machine_check_before_any_result() {
    for level in LEVELS {
        let mut g = Guest::new(
            level,
            &[
                (0x1000, &[SETVEC, NEWMAP, CACHE]),
                (0x1804, &[GETREGS]),
                (0x2004, &[0xfeed_0000]),
            ],
            0xe05,
        );
        g.step(0x1004, true);
        g.args(&[0x2000, 1]);
        g.step(0x1008, true);
        g.args(&[4, 0x003f_ffff, 2]);
        assert_eq!(&g.step(0x1804, false).r[..3], &[4, 0x003f_ffff, 2]);
        assert_eq!(&g.step(0x1808, true).r[..2], &[0x1008, 3]);
    }
}
