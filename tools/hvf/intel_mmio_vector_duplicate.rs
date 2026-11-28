//! Native device reads for the SSE3 and AVX duplicate moves.
use super::record;
use super::xmm::{alignment_fault, packed_binary_case};
use std::path::Path;

const SOURCE: [u64; 4] = [
    0x80000000_7f800001,
    0xffc00123_00000001,
    0x7f800000_7fc01234,
    0x89abcdef_01234567,
];
const SEED: [u64; 4] = [
    0x00000002_00000001,
    0x00000004_00000003,
    0x11223344_a1b2c3d4,
    0x12345678_8899aabb,
];

// Results from independent RAM execution. Legacy and VEX.128 use the two low
// words. The AVX.256 case duplicates elements independently in both lanes.
const MOVES: [(&str, u8, u8, [u64; 4]); 3] = [
    (
        "movddup",
        3,
        0x12,
        [SOURCE[0], SOURCE[0], SOURCE[2], SOURCE[2]],
    ),
    (
        "movsldup",
        2,
        0x12,
        [
            0x7f800001_7f800001,
            0x00000001_00000001,
            0x7fc01234_7fc01234,
            0x01234567_01234567,
        ],
    ),
    (
        "movshdup",
        2,
        0x16,
        [
            0x80000000_80000000,
            0xffc00123_ffc00123,
            0x7f800000_7f800000,
            0x89abcdef_89abcdef,
        ],
    ),
];

pub(super) fn run(output: &Path) {
    assert!(!output.exists(), "observations must be new");
    let reply: Vec<u8> = SOURCE.into_iter().flat_map(u64::to_le_bytes).collect();
    let mut count = 0;
    for (mnemonic, prefix, opcode, duplicated) in MOVES {
        let legacy_prefix = if prefix == 3 { 0xf2 } else { 0xf3 };
        let legacy_code = [legacy_prefix, 0x44, 0x0f, opcode, 0x3f];
        let xmm_bytes = if prefix == 3 { 8 } else { 16 };
        let mut cases = vec![("legacy", legacy_code.to_vec(), xmm_bytes, false, false)];
        for wide in [false, true] {
            let flags = 0x78 | prefix | if wide { 4 } else { 0 };
            let size = if wide { 32 } else { xmm_bytes };
            cases.extend([
                (
                    if wide { "vex2-256" } else { "vex2-128" },
                    vec![0xc5, flags, opcode, 0x7f, 3],
                    size,
                    true,
                    wide,
                ),
                (
                    if wide { "vex3-256-w0" } else { "vex3-128-w0" },
                    vec![0xc4, 0x61, flags, opcode, 0x7f, 3],
                    size,
                    true,
                    wide,
                ),
                (
                    if wide { "vex3-256-w1" } else { "vex3-128-w1" },
                    vec![0xc4, 0x61, flags | 0x80, opcode, 0x7f, 3],
                    size,
                    true,
                    wide,
                ),
            ]);
        }
        for (form, code, size, vex, wide) in cases {
            let mut expected = duplicated;
            if !wide {
                expected[2..].fill(0);
            }
            for (restore, phase) in [(false, "direct"), (true, "restored")] {
                let value = packed_binary_case(&code, vex, restore, SEED, &reply[..size], expected);
                record(
                    output,
                    count,
                    &format!("{mnemonic}-{form}-{phase}"),
                    size,
                    value,
                );
                count += 1;
            }
        }
        if xmm_bytes == 16 {
            let value = alignment_fault(&legacy_code, false, 3);
            record(
                output,
                count,
                &format!("{mnemonic}-legacy-misaligned"),
                16,
                value,
            );
            count += 1;
        }
    }
    super::guest_debug::run_unary_vector_watch_cases(output, &mut count);
    println!("{{\"cases\":{count},\"failed\":0,\"guest_execution_performed\":true}}");
}
