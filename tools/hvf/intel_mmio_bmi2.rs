//! BMI2 bit-selection operations with a device source on Intel HVF.
use super::*;

pub(super) fn run(output: &Path) {
    const INITIAL_FLAGS: u64 = 0x8d7;
    assert!(!output.exists(), "observations must be new");
    let mut case = 0;
    for size in [4, 8] {
        let bits = 8 * size as u64;
        let high = 1u64 << (bits - 1);
        let all = high | (high - 1);
        for (name, pp, memory, rcx, result, flags) in [
            ("bzhi-zero-index", 0, all, 0, 0, Some(0x40)),
            (
                "bzhi-last-bit",
                0,
                all,
                0x100 | (bits - 1),
                high - 1,
                Some(0),
            ),
            (
                "bzhi-index-at-width",
                0,
                high | 5,
                bits,
                high | 5,
                Some(0x81),
            ),
            ("bzhi-zero-source", 0, 0, 255, 0, Some(0x41)),
            ("pdep-sparse", 3, high | 0x18, 5, high | 8, None),
            ("pdep-empty", 3, 0, all, 0, None),
            ("pdep-full", 3, all, all, all, None),
            ("pext-sparse", 2, high | 0x18, high | 8, 5, None),
            ("pext-high-bit", 2, high, high, 1, None),
            ("pext-full", 2, all, all, all, None),
        ] {
            let vex = 0x70 | pp | if size == 8 { 0x80 } else { 0 };
            let code = [0xc4, 0xe2, vex, 0xf5, 0x07];
            let flags = flags.map_or(INITIAL_FLAGS, |defined| (INITIAL_FLAGS & !0x8c1) | defined);
            for restored in [false, true] {
                scalar_read_with_initial_rcx(
                    &code,
                    &memory.to_le_bytes()[..size],
                    INITIAL_FLAGS,
                    Some(rcx),
                    result,
                    flags,
                    restored,
                );
                let name = if restored {
                    format!("{name}-restored")
                } else {
                    name.to_owned()
                };
                record(output, case, &name, size, result);
                case += 1;
            }
        }
    }
    assert_eq!(case, 40);
    println!("{{\"cases\":{case},\"failed\":0,\"guest_execution_performed\":true}}");
}
