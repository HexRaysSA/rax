//! Compare scalar FP-to-integer device reads and cold continuations against guest RAM.
use super::{Path, Profile, SENTINEL, observe};
use std::fs::OpenOptions;
use std::io::Write;

const DEFAULT: u32 = 0x1f80;
const INVALID_MASK: u32 = 1 << 7;
const PRECISION_MASK: u32 = 1 << 12;
const DAZ: u32 = 1 << 6;
const UP: u32 = 2 << 13;
const ZERO: u32 = 3 << 13;

fn encoding(double: bool, qword: bool, truncate: bool, vex: bool) -> Vec<u8> {
    let mut code = if vex {
        let pp = if double { 3 } else { 2 };
        if qword {
            vec![0xc4, 0xe1, 0xf8 | pp]
        } else {
            vec![0xc5, 0xf8 | pp]
        }
    } else {
        let mut code = vec![if double { 0xf2 } else { 0xf3 }];
        if qword {
            code.push(0x48);
        }
        code.push(0x0f);
        code
    };
    code.extend([if truncate { 0x2c } else { 0x2d }, 0x07]);
    code
}

fn cases(double: bool, qword: bool) -> [(u64, u32, u8); 16] {
    let bits = |value: f64| {
        if double {
            value.to_bits()
        } else {
            u64::from((value as f32).to_bits())
        }
    };
    let range = if qword {
        (1u64 << 63) as f64
    } else {
        (1u64 << 31) as f64
    };
    let (quiet, signaling) = if double {
        (0x7ff8_0000_0000_0012, 0x7ff0_0000_0000_0012)
    } else {
        (0x7fc0_0012, 0x7f80_0012)
    };
    [
        (bits(1.5), DEFAULT | 4, 0),
        (bits(1.5), DEFAULT | (1 << 13), 0),
        (bits(-1.5), DEFAULT | UP, 0),
        (bits(-1.5), DEFAULT | ZERO, 0),
        (bits(-1.5), DEFAULT, 0),
        (bits(-range), DEFAULT, 0),
        (bits(range), DEFAULT, 0),
        (quiet, DEFAULT, 0),
        (signaling, DEFAULT & !INVALID_MASK, 19),
        (signaling, DEFAULT & !INVALID_MASK, 6),
        (1, DEFAULT | UP, 0),
        (1, (DEFAULT | UP | DAZ) & !PRECISION_MASK, 0),
        (bits(1.5), DEFAULT & !PRECISION_MASK, 19),
        (bits(1.5), DEFAULT & !PRECISION_MASK, 6),
        (
            bits(if double && !qword { range - 0.5 } else { -2.5 }),
            DEFAULT,
            0,
        ),
        (bits(-0.0), DEFAULT & !PRECISION_MASK, 0),
    ]
}

pub(super) fn run(output: &Path) {
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)
        .unwrap();
    let mut case = 0;
    for double in [false, true] {
        let source = if double { 8 } else { 4 };
        for qword in [false, true] {
            for truncate in [false, true] {
                for vex in [false, true] {
                    let code = encoding(double, qword, truncate, vex);
                    for (bits, controls, fault) in cases(double, qword) {
                        let profile = Profile { controls, fault };
                        let bytes = bits.to_le_bytes();
                        let ram = observe(&code, &bytes, source, 3, profile, false, false);
                        for cold in [false, true] {
                            let device = observe(&code, &bytes, source, 3, profile, true, cold);
                            assert_eq!(
                                device, ram,
                                "{code:02x?} {bits:#018x} MXCSR={controls:#06x} fault={fault} cold={cold}"
                            );
                            assert_eq!(device.xmm, [SENTINEL, !SENTINEL]);
                            assert_eq!(device.ymm_high, [!SENTINEL, SENTINEL]);
                            if fault != 0 {
                                assert_eq!(device.rax, SENTINEL);
                            }
                            writeln!(
                                file,
                                concat!(
                                    "{{\"case\":{},\"double\":{},\"qword\":{},\"truncate\":{},",
                                    "\"vex\":{},\"source_bits\":{},\"controls\":{},\"fault_vector\":{},",
                                    "\"cold\":{},\"mxcsr\":{},\"rax\":{},\"fault_rip\":{},\"passed\":true}}"
                                ),
                                case, double, qword, truncate, vex, bits, controls, fault, cold,
                                device.mxcsr, device.rax, device.fault_rip.unwrap_or(0)
                            )
                            .unwrap();
                            case += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(case, 512);
    println!("{{\"cases\":{case},\"failed\":0,\"guest_execution_performed\":true}}");
}
