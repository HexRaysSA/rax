//! Native AVX and AVX2 device-source broadcasts.
use super::{record, xmm::packed_binary_case};
use std::path::Path;

const SOURCE: [u8; 16] = [
    0xfe, 0x7f, 0x00, 0x80, 0xef, 0xcd, 0xab, 0x89, 0x34, 0x12, 0xbc, 0x9a, 0x76, 0x54, 0x10, 0x32,
];
const SEED: [u64; 4] = [
    0x1122_3344_5566_7788,
    0xaabb_ccdd_eeff_0102,
    !0,
    0x1234_5678,
];
const BYTE: [u64; 2] = [0xfefe_fefe_fefe_fefe; 2];
const WORD: [u64; 2] = [0x7ffe_7ffe_7ffe_7ffe; 2];
const DWORD: [u64; 2] = [0x8000_7ffe_8000_7ffe; 2];
const QWORD: [u64; 2] = [0x89ab_cdef_8000_7ffe; 2];
const LANE: [u64; 2] = [0x89ab_cdef_8000_7ffe, 0x3210_5476_9abc_1234];

pub(super) fn run(output: &Path) {
    assert!(!output.exists(), "observations must be new");
    let mut count = 0;
    for (mnemonic, opcode, width, ymm_only, low) in [
        ("vbroadcastss", 0x18, 4, false, DWORD),
        ("vbroadcastsd", 0x19, 8, true, QWORD),
        ("vbroadcastf128", 0x1a, 16, true, LANE),
        ("vpbroadcastd", 0x58, 4, false, DWORD),
        ("vpbroadcastq", 0x59, 8, false, QWORD),
        ("vbroadcasti128", 0x5a, 16, true, LANE),
        ("vpbroadcastb", 0x78, 1, false, BYTE),
        ("vpbroadcastw", 0x79, 2, false, WORD),
    ] {
        for wide in [false, true] {
            if ymm_only && !wide {
                continue;
            }
            let code = [0xc4, 0x62, 0x79 | (u8::from(wide) << 2), opcode, 0x7f, 3];
            let high = if wide { low } else { [0; 2] };
            let expected = [low[0], low[1], high[0], high[1]];
            for (restore, phase) in [(false, "direct"), (true, "restored")] {
                let signature =
                    packed_binary_case(&code, true, restore, SEED, &SOURCE[..width], expected);
                let bits = if wide { 256 } else { 128 };
                record(
                    output,
                    count,
                    &format!("{mnemonic}-{bits}-{phase}"),
                    width,
                    signature,
                );
                count += 1;
            }
        }
    }
    println!("{{\"cases\":{count},\"failed\":0,\"guest_execution_performed\":true}}");
}
