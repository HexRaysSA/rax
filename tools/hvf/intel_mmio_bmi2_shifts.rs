//! Flag-preserving BMI2 shifts and rotate with a device source on Intel HVF.
use super::*;

pub(super) fn run(output: &Path) {
    const FLAGS: u64 = 0x8d7;
    assert!(!output.exists(), "observations must be new");
    let mut case = 0;
    for size in [4, 8] {
        let bits = 8 * size as u64;
        let high = 1u64 << (bits - 1);
        let source = (high | 3).to_le_bytes();
        let vex_w = if size == 8 { 0x80 } else { 0 };
        for (label, pp, count, value) in [
            ("shlx-zero", 1, 0, high | 3),
            ("shlx-wrap", 1, bits + 1, 6),
            ("shrx-zero", 3, bits, high | 3),
            ("shrx-last", 3, bits - 1, 1),
            ("sarx-wrap", 2, bits + 1, high | high / 2 | 1),
            ("sarx-last", 2, 255, high | (high - 1)),
            ("rorx-zero", 3, bits, high | 3),
            ("rorx-wrap", 3, bits + 1, high | high / 2 | 1),
        ] {
            let rotate = label.starts_with("rorx");
            let code = if rotate {
                vec![0xc4, 0xe3, 0x78 | pp | vex_w, 0xf0, 0x07, count as u8]
            } else {
                vec![0xc4, 0xe2, 0x70 | pp | vex_w, 0xf7, 0x07]
            };
            for restored in [false, true] {
                scalar_read_with_initial_rcx(
                    &code,
                    &source[..size],
                    FLAGS,
                    Some(count),
                    value,
                    FLAGS,
                    restored,
                );
                let name = if restored {
                    format!("{label}-restored")
                } else {
                    label.to_owned()
                };
                record(output, case, &name, size, value);
                case += 1;
            }
        }
    }
    assert_eq!(case, 32);
    println!("{{\"cases\":{case},\"failed\":0,\"guest_execution_performed\":true}}");
}
