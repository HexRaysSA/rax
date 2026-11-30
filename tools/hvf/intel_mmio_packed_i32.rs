//! Compare SSE2/AVX device conversions and cold continuations against native guest RAM.
use super::*;

#[path = "intel_mmio_scalar_convert.rs"]
mod scalar_convert;
#[path = "intel_mmio_scalar_to_integer.rs"]
mod scalar_to_integer;

const DATA: u64 = 0xa040;
const MXCSR: u64 = 0xa080;
const HANDLER: u64 = 0xb000;
const IDT: u64 = 0xc000;
const TRANSFER: u64 = CODE + 3;
const SENTINEL: u64 = 0x1357_9bdf_2468_ace0;

#[derive(Clone, Copy)]
struct Profile {
    controls: u32,
    fault: u8,
}

#[derive(Debug, Eq, PartialEq)]
struct Observation {
    mxcsr: u32,
    rax: u64,
    xmm: [u64; 2],
    ymm_high: [u64; 2],
    fault_rip: Option<u64>,
}

fn observe(
    transfer: &[u8],
    bytes: &[u8],
    size: u8,
    offset: u64,
    profile: Profile,
    device: bool,
    cold: bool,
) -> Observation {
    let code = [&[0x0f, 0xae, 0x16][..], transfer, &[0x0f, 0xae, 0x1e]].concat();
    let memory = guest_memory(&code);
    memory
        .memory()
        .write_slice(bytes, GuestAddress(DATA + offset))
        .unwrap();
    word(
        &memory,
        MXCSR,
        (SENTINEL & 0xffff_ffff_0000_0000) | u64::from(profile.controls),
    );
    for vector in [6, 13, 19] {
        let handler = HANDLER + vector * 8;
        word(
            &memory,
            IDT + vector * 16,
            handler | (8 << 16) | (0x8e << 40),
        );
        word(&memory, IDT + vector * 16 + 8, 0);
        memory
            .memory()
            .write_slice(&[0x0f, 0xae, 0x1e, 0xf4], GuestAddress(handler))
            .unwrap();
    }
    let (mut vm, mut cpu) = machine(&memory);
    xmm::enable_guest_avx(&memory, cpu.as_mut());
    let mut before = state(cpu.as_ref());
    before.regs.rip = CODE;
    before.regs.rax = SENTINEL;
    before.regs.rflags = 2;
    before.regs.rsi = MXCSR;
    before.regs.rdi = if device { MMIO } else { DATA } + offset;
    before.sregs.idt.base = IDT;
    before.sregs.idt.limit = 20 * 16 - 1;
    before.sregs.cr4 = (before.sregs.cr4 & !(1 << 10)) | (u64::from(profile.fault != 6) << 10);
    before.regs.xmm[0] = [SENTINEL, !SENTINEL];
    before.regs.xmm[1] = [!SENTINEL, SENTINEL];
    before.regs.ymm_high[0] = [!SENTINEL, SENTINEL];
    cpu.set_state(&CpuState::X86_64(before)).unwrap();

    let mut exit = event(cpu.as_mut());
    if device && profile.fault != 13 {
        let check = |exit| {
            assert!(
                matches!(exit, VcpuExit::MmioRead { addr, size: width }
                if addr == MMIO + offset && width == size),
                "unexpected exit {exit:?}"
            );
        };
        check(exit);
        if cold {
            let boundary = vm.checkpoint_boundary().unwrap();
            let (saved, private) = cpu.capture_checkpoint_record(&boundary, None).unwrap();
            assert_eq!(saved.state.pc(), TRANSFER);
            drop(boundary);
            drop(cpu);
            drop(vm);
            (vm, cpu) = machine(&memory);
            cpu.restore_checkpoint_context(&saved.state, &saved.emulator, private.as_ref())
                .unwrap();
            check(event(cpu.as_mut()));
        }
        cpu.complete_io_in(&bytes[..usize::from(size)]);
        cpu.io_completion_result().unwrap();
        exit = event(cpu.as_mut());
    }
    assert!(matches!(exit, VcpuExit::Hlt), "{exit:?}");
    let after = state(cpu.as_ref());
    let fault_rip = if profile.fault != 0 {
        assert_eq!(after.regs.rip, HANDLER + u64::from(profile.fault) * 8 + 4);
        assert_eq!(after.regs.r10, 0);
        assert_eq!(after.regs.xmm[0], [SENTINEL, !SENTINEL]);
        assert_eq!(after.regs.ymm_high[0], [!SENTINEL, SENTINEL]);
        let error_bytes = if profile.fault == 13 {
            assert_eq!(read_word(&memory, after.regs.rsp), 0);
            8
        } else {
            0
        };
        let rip = read_word(&memory, after.regs.rsp + error_bytes);
        assert_eq!(rip, TRANSFER);
        Some(rip)
    } else {
        assert_eq!(after.regs.r10, MARKER);
        None
    };
    let status = read_word(&memory, MXCSR);
    assert_eq!(status >> 32, SENTINEL >> 32);
    drop(cpu);
    drop(vm);
    Observation {
        mxcsr: status as u32,
        rax: after.regs.rax,
        xmm: after.regs.xmm[0],
        ymm_high: after.regs.ymm_high[0],
        fault_rip,
    }
}

fn record(
    file: &mut std::fs::File,
    case: usize,
    (name, form): (&str, &str),
    truncate: bool,
    profile: Profile,
    cold: bool,
    observed: &Observation,
) {
    writeln!(
        file,
        concat!(
            "{{\"case\":{},\"name\":\"{}\",\"form\":\"{}\",\"truncate\":{},",
            "\"controls\":{},\"fault_vector\":{},\"cold\":{},\"mxcsr\":{},",
            "\"xmm\":{:?},\"ymm_high\":{:?},\"fault_rip\":{},\"passed\":true}}"
        ),
        case,
        name,
        form,
        truncate,
        profile.controls,
        profile.fault,
        cold,
        observed.mxcsr,
        observed.xmm,
        observed.ymm_high,
        observed.fault_rip.unwrap_or(0),
    )
    .unwrap();
}

pub(super) fn run_profile() -> bool {
    let mut args = std::env::args_os().skip(1);
    let argument = args.next();
    let Some(
        profile @ ("--packed-i32"
        | "--packed-double-i32"
        | "--packed-precision"
        | "--packed-i32-to-fp"
        | "--scalar-vector-convert"
        | "--scalar-fp-to-integer"),
    ) = argument.as_ref().and_then(|arg| arg.to_str())
    else {
        return false;
    };
    let output = std::path::PathBuf::from(args.next().expect("observations path"));
    match profile {
        "--packed-precision" => run_precision(&output),
        "--packed-i32-to-fp" => run_i32_to_fp(&output),
        "--scalar-vector-convert" => scalar_convert::run(&output),
        "--scalar-fp-to-integer" => scalar_to_integer::run(&output),
        _ => run(&output, profile == "--packed-double-i32"),
    }
    true
}

fn run_i32_to_fp(output: &Path) {
    const DEFAULT: u32 = 0x1f80;
    const PM: u32 = 1 << 12;
    const INEXACT: [i32; 8] = [16_777_217, -16_777_217, i32::MIN, i32::MAX, 3, -9, 0, -1];
    const EXACT: [i32; 8] = [
        0,
        i32::MIN,
        1 << 24,
        -(1 << 24),
        17,
        -3,
        1 << 30,
        -(1 << 30),
    ];
    let single: [(&str, u8, u64, &[u8]); 3] = [
        ("legacy-single", 16, 0, &[0x0f, 0x5b, 0x07]),
        ("vex128-single", 16, 3, &[0xc5, 0xf8, 0x5b, 0x07]),
        ("vex256-single", 32, 3, &[0xc5, 0xfc, 0x5b, 0x07]),
    ];
    let double: [(&str, u8, u64, &[u8]); 3] = [
        ("legacy-double", 8, 3, &[0xf3, 0x0f, 0xe6, 0x07]),
        ("vex128-double", 8, 3, &[0xc5, 0xfa, 0xe6, 0x07]),
        ("vex256-double", 16, 3, &[0xc5, 0xfe, 0xe6, 0x07]),
    ];
    let single_cases = [
        (INEXACT, DEFAULT | 4, 0),
        (INEXACT, DEFAULT | (1 << 13), 0),
        (INEXACT, DEFAULT | (2 << 13), 0),
        (INEXACT, DEFAULT | (3 << 13) | (1 << 15) | (1 << 6), 0),
        (EXACT, DEFAULT & !PM, 0),
        (INEXACT, DEFAULT & !PM, 19),
        (INEXACT, DEFAULT & !PM, 6),
        ([0, 1, -1, i32::MIN, 16_777_217, 0, 0, 0], DEFAULT, 0),
    ];
    let double_cases = std::array::from_fn::<_, 4, _>(|round| {
        (INEXACT, (DEFAULT & !PM) | (round as u32) << 13, 0)
    });
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)
        .unwrap();
    let mut case = 0;
    for (forms, cases) in [(single, single_cases.as_slice()), (double, &double_cases)] {
        for (form, size, offset, code) in forms {
            for &(lanes, controls, fault) in cases {
                let data = lanes.map(i32::to_le_bytes).concat();
                let profile = Profile { controls, fault };
                let ram = observe(code, &data, size, offset, profile, false, false);
                for cold in [false, true] {
                    let device = observe(code, &data, size, offset, profile, true, cold);
                    assert_eq!(
                        device, ram,
                        "{form} {controls:#06x} {fault} {cold} {lanes:?}"
                    );
                    record(
                        &mut file,
                        case,
                        ("packed-i32-to-fp", form),
                        false,
                        profile,
                        cold,
                        &device,
                    );
                    case += 1;
                }
            }
        }
    }
    let (form, size, _, code) = single[0];
    let data = INEXACT.map(i32::to_le_bytes).concat();
    let profile = Profile {
        controls: DEFAULT,
        fault: 13,
    };
    let ram = observe(code, &data, size, 3, profile, false, false);
    let device = observe(code, &data, size, 3, profile, true, false);
    assert_eq!(device, ram);
    record(
        &mut file,
        case,
        ("packed-i32-to-fp", form),
        false,
        profile,
        false,
        &device,
    );
    case += 1;
    assert_eq!(case, 73);
    println!("{{\"cases\":{case},\"failed\":0,\"guest_execution_performed\":true}}");
}

fn run(output: &Path, double: bool) {
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)
        .unwrap();
    let single_forms = [
        (
            "legacy",
            16,
            0,
            [0x66, 0x0f, 0x5b, 0x07],
            [0xf3, 0x0f, 0x5b, 0x07],
        ),
        (
            "vex128",
            16,
            3,
            [0xc5, 0xf9, 0x5b, 0x07],
            [0xc5, 0xfa, 0x5b, 0x07],
        ),
        (
            "vex256",
            32,
            3,
            [0xc5, 0xfd, 0x5b, 0x07],
            [0xc5, 0xfe, 0x5b, 0x07],
        ),
    ];
    let double_forms = [
        (
            "legacy",
            16,
            0,
            [0xf2, 0x0f, 0xe6, 0x07],
            [0x66, 0x0f, 0xe6, 0x07],
        ),
        (
            "vex128",
            16,
            3,
            [0xc5, 0xfb, 0xe6, 0x07],
            [0xc5, 0xf9, 0xe6, 0x07],
        ),
        (
            "vex256",
            32,
            3,
            [0xc5, 0xff, 0xe6, 0x07],
            [0xc5, 0xfd, 0xe6, 0x07],
        ),
    ];
    let forms = if double { double_forms } else { single_forms };
    let bytes = if double {
        [
            1.5,
            f64::NAN,
            f64::from_bits(1),
            f64::from_bits((1 << 63) | 1),
        ]
        .map(f64::to_le_bytes)
        .concat()
    } else {
        [
            0x3fc0_0000u32,
            0x7fc0_0001,
            0xc020_0000,
            1,
            0x8000_0001,
            0xcf00_0000,
            0x4f00_0000,
            0x4020_0000,
        ]
        .map(u32::to_le_bytes)
        .concat()
    };
    let limits = [2_147_483_647.5, -2_147_483_648.5, 3.5, -4.5]
        .map(f64::to_le_bytes)
        .concat();
    let profiles = [
        Profile {
            controls: 0x1f80,
            fault: 0,
        }, // Nearest even.
        Profile {
            controls: 0x3fc0,
            fault: 0,
        }, // Down, DAZ.
        Profile {
            controls: 0xdf80,
            fault: 0,
        }, // Up, FTZ.
        Profile {
            controls: 0x7f84,
            fault: 0,
        }, // Truncate, unrelated sticky ZE.
        Profile {
            controls: 0x0f00,
            fault: 19,
        }, // Invalid stops precision.
        Profile {
            controls: 0x0f80,
            fault: 19,
        }, // Masked invalid, unmasked precision.
        Profile {
            controls: 0x1f00,
            fault: 6,
        }, // Invalid with OSXMMEXCPT clear.
    ];
    let mut case = 0;
    for (form, size, offset, rounded, truncated) in forms {
        for (truncate, code) in [(false, rounded), (true, truncated)] {
            let cases = profiles
                .into_iter()
                .map(|profile| (bytes.as_slice(), profile))
                .chain(
                    profiles[..4]
                        .iter()
                        .copied()
                        .filter(|_| double)
                        .map(|profile| (limits.as_slice(), profile)),
                );
            for (operand, profile) in cases {
                let reference = observe(&code, operand, size, offset, profile, false, false);
                for cold in [false, true] {
                    let actual = observe(&code, operand, size, offset, profile, true, cold);
                    let controls = profile.controls;
                    assert_eq!(
                        actual, reference,
                        "{form} {truncate} {controls:#06x} {cold}"
                    );
                    record(
                        &mut file,
                        case,
                        ("packed-i32", form),
                        truncate,
                        profile,
                        cold,
                        &actual,
                    );
                    case += 1;
                }
            }
        }
    }
    for (truncate, code) in [(false, forms[0].3), (true, forms[0].4)] {
        let profile = Profile {
            controls: 0x1f80,
            fault: 13,
        };
        let ram = observe(&code, &bytes, 16, 3, profile, false, false);
        let device = observe(&code, &bytes, 16, 3, profile, true, false);
        assert_eq!(device, ram, "legacy unaligned {truncate}");
        record(
            &mut file,
            case,
            ("packed-i32", "legacy"),
            truncate,
            profile,
            false,
            &device,
        );
        case += 1;
    }
    assert_eq!(case, if double { 134 } else { 86 });
    println!("{{\"cases\":{case},\"failed\":0,\"guest_execution_performed\":true}}");
}

fn run_precision(output: &Path) {
    const DEFAULT: u32 = 0x1f80;
    const WIDEN: [u64; 4] = [0x7f81_2345, 0x8000_0001, 0x8000_0000, 0x7f80_0000];
    const TIES: [u64; 4] = [
        0x3ff0_0000_1000_0000,
        0xbff0_0000_1000_0000,
        0x8000_0000_0000_0000,
        0xfff0_abcd_e000_0000,
    ];
    const SMALLEST_F32_SUBNORMAL: u64 = 0x36a0_0000_0000_0000;
    const POWER_OF_TWO_OVERFLOW: u64 = 0x47f0_0000_0000_0000;
    const PRIORITY: [u64; 4] = [
        0x7ff0_0000_0000_0001,
        1,
        POWER_OF_TWO_OVERFLOW,
        SMALLEST_F32_SUBNORMAL - 1,
    ];
    let widening: [(&str, u8, u64, &[u8]); 3] = [
        ("legacy-widen", 8, 3, &[0x0f, 0x5a, 0x07]),
        ("vex128-widen", 8, 3, &[0xc5, 0xf8, 0x5a, 0x07]),
        ("vex256-widen", 16, 3, &[0xc5, 0xfc, 0x5a, 0x07]),
    ];
    let narrowing: [(&str, u8, u64, &[u8]); 3] = [
        ("legacy-narrow", 16, 0, &[0x66, 0x0f, 0x5a, 0x07]),
        ("vex128-narrow", 16, 3, &[0xc5, 0xf9, 0x5a, 0x07]),
        ("vex256-narrow", 32, 3, &[0xc5, 0xfd, 0x5a, 0x07]),
    ];
    let wide_cases = [
        (WIDEN, DEFAULT, 0),
        (WIDEN, DEFAULT | (1 << 6), 0),
        (WIDEN, DEFAULT & !((1 << 7) | (1 << 8)), 19),
        (WIDEN, DEFAULT & !(1 << 8), 19),
        (WIDEN, DEFAULT & !(1 << 7), 6),
    ];
    let narrow_cases = [
        (TIES, DEFAULT, 0),
        (TIES, DEFAULT | (1 << 13), 0),
        (TIES, DEFAULT | (2 << 13), 0),
        (TIES, DEFAULT | (3 << 13), 0),
        ([SMALLEST_F32_SUBNORMAL, 0, 0, 0], DEFAULT | (1 << 15), 0),
        ([SMALLEST_F32_SUBNORMAL, 0, 0, 0], DEFAULT & !(1 << 11), 19),
        (
            [SMALLEST_F32_SUBNORMAL - 1, 0, 0, 0],
            DEFAULT & !(1 << 11),
            19,
        ),
        ([POWER_OF_TWO_OVERFLOW, 0, 0, 0], DEFAULT & !(1 << 10), 19),
        (
            [POWER_OF_TWO_OVERFLOW + 1, 0, 0, 0],
            DEFAULT & !(1 << 10),
            19,
        ),
        (PRIORITY, DEFAULT & !((1 << 7) | (1 << 8)), 19),
        (PRIORITY, DEFAULT | (1 << 6), 0),
        (TIES, DEFAULT & !(1 << 12), 19),
    ];
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)
        .unwrap();
    let mut case = 0;
    for (forms, cases, lane_bytes) in [
        (widening, wide_cases.as_slice(), 4),
        (narrowing, narrow_cases.as_slice(), 8),
    ] {
        for (form, size, offset, code) in forms {
            for &(lanes, controls, fault) in cases {
                let data: Vec<u8> = lanes
                    .into_iter()
                    .flat_map(|lane| lane.to_le_bytes().into_iter().take(lane_bytes))
                    .collect();
                let profile = Profile { controls, fault };
                let native = observe(code, &data, size, offset, profile, false, false);
                for cold in [false, true] {
                    let actual = observe(code, &data, size, offset, profile, true, cold);
                    assert_eq!(
                        actual, native,
                        "{form} {controls:#06x} {fault} {cold} {lanes:016x?}"
                    );
                    record(
                        &mut file,
                        case,
                        ("packed-precision", form),
                        false,
                        profile,
                        cold,
                        &actual,
                    );
                    case += 1;
                }
            }
        }
    }
    let (form, size, _, code) = narrowing[0];
    let profile = Profile {
        controls: DEFAULT,
        fault: 13,
    };
    let data = [0; 16];
    let native = observe(code, &data, size, 3, profile, false, false);
    let actual = observe(code, &data, size, 3, profile, true, false);
    assert_eq!(actual, native);
    record(
        &mut file,
        case,
        ("packed-precision", form),
        false,
        profile,
        false,
        &actual,
    );
    case += 1;
    assert_eq!(case, 103);
    println!("{{\"cases\":{case},\"failed\":0,\"guest_execution_performed\":true}}");
}
