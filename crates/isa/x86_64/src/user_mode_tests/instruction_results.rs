//! Complete results of single instructions, including the state that they have
//! to leave alone.

use super::*;

const CF: u64 = 1 << 0;
const PF: u64 = 1 << 2;
const AF: u64 = 1 << 4;
const ZF: u64 = 1 << 6;
const SF: u64 = 1 << 7;
const OF: u64 = 1 << 11;
const STATUS: u64 = CF | PF | AF | ZF | SF | OF;

/// Execute one instruction that completes.
fn step(h: &mut Harness) {
    let exit = h.vcpu.step_with_faults().unwrap();
    assert!(exit.is_none(), "{exit:?}");
}

/// Execute one instruction whose memory access is refused.
fn step_to_memory_fault(h: &mut Harness) {
    let result = run(&mut h.vcpu);
    assert!(matches!(result, Err(Error::GuestAccess(_))), "{result:?}");
}

fn status_flags(h: &mut Harness) -> u64 {
    h.vcpu.user_rflags() & STATUS
}

/// An instruction that defines only some flags keeps the other ones as the
/// instruction before it has set them, not as they were before that one.
#[test]
fn partial_flag_writers_keep_the_flags_of_the_previous_instruction() {
    // ADD AL, BL sets only AF for 0Fh + 01h.
    const ADD: [u8; 2] = [0x00, 0xD8];
    for (name, bytes, changed) in [
        ("imul ecx, edx", &[0x0F, 0xAF, 0xCA][..], 0),
        ("imul ecx, edx, 5", &[0x6B, 0xCA, 0x05], 0),
        ("imul ecx, edx, 5 (imm32)", &[0x69, 0xCA, 5, 0, 0, 0], 0),
        ("mul edx", &[0xF7, 0xE2], 0),
        ("imul edx", &[0xF7, 0xEA], 0),
        ("mul dl", &[0xF6, 0xE2], 0),
        ("imul dl", &[0xF6, 0xEA], 0),
        ("mul r8 (overflow)", &[0x49, 0xF7, 0xE0], CF | OF),
        ("bsf ecx, edx", &[0x0F, 0xBC, 0xCA], 0),
        ("bsr ecx, r9d (zero)", &[0x41, 0x0F, 0xBD, 0xC9], ZF),
    ] {
        let mut h = harness(&[&ADD, bytes].concat());
        h.vcpu.set_user_rflags(0x202 | (STATUS & !AF));
        let regs = &mut h.vcpu.regs;
        (regs.rax, regs.rbx, regs.rdx) = (0x0F, 0x01, 0x02);
        (regs.r8, regs.r9) = (1 << 63, 0);
        step(&mut h);
        step(&mut h);
        assert_eq!(status_flags(&mut h), AF | changed, "{name}");
    }
}

/// Flags belong to the result, so a store that faults leaves them alone.
#[test]
fn shifts_of_read_only_memory_change_no_flags() {
    for (name, bytes) in [
        ("rol dword [rdi], 1", &[0xD1, 0x07][..]),
        ("shr dword [rdi], 4", &[0xC1, 0x2F, 0x04]),
        ("sar byte [rdi], cl", &[0xD2, 0x3F]),
        ("shld [rdi], edx, 3", &[0x0F, 0xA4, 0x17, 0x03]),
        ("shrd [rdi], rdx, cl", &[0x48, 0x0F, 0xAD, 0x17]),
    ] {
        for flags in [0, STATUS] {
            let mut h = harness(bytes);
            h.vcpu.set_user_rflags(0x202 | flags);
            (h.vcpu.regs.rdi, h.vcpu.regs.rcx) = (RODATA, 3);
            step_to_memory_fault(&mut h);
            assert_eq!(status_flags(&mut h), flags, "{name}");
            assert_eq!(h.vcpu.regs.rip, CODE, "{name}");
        }
    }
}

/// An operand that cannot be read leaves the flags of the instruction before.
#[test]
fn loads_that_fault_change_no_flags() {
    // ADD AL, BL sets only AF for 0Fh + 01h.
    const ADD: [u8; 2] = [0x00, 0xD8];
    const UNMAPPED: u64 = 0x10;
    for (name, bytes) in [
        ("comiss xmm0, [rdi]", &[0x0F, 0x2F, 0x07][..]),
        ("comisd xmm0, [rdi]", &[0x66, 0x0F, 0x2F, 0x07]),
        ("ucomiss xmm0, [rdi]", &[0x0F, 0x2E, 0x07]),
        ("ptest xmm0, [rdi]", &[0x66, 0x0F, 0x38, 0x17, 0x07]),
        ("vcomiss xmm0, [rdi]", &[0xC5, 0xF8, 0x2F, 0x07]),
        ("vtestps xmm0, [rdi]", &[0xC4, 0xE2, 0x79, 0x0E, 0x07]),
        ("popcnt eax, [rdi]", &[0xF3, 0x0F, 0xB8, 0x07]),
        ("lzcnt eax, [rdi]", &[0xF3, 0x0F, 0xBD, 0x07]),
        ("blsr eax, [rdi]", &[0xC4, 0xE2, 0x78, 0xF3, 0x0F]),
        ("adc eax, [rdi]", &[0x13, 0x07]),
        ("mul dword [rdi]", &[0xF7, 0x27]),
        ("bsf eax, [rdi]", &[0x0F, 0xBC, 0x07]),
        ("bt [rdi], 3", &[0x0F, 0xBA, 0x27, 0x03]),
    ] {
        let mut h = harness(&[&ADD, bytes].concat());
        h.vcpu.set_user_rflags(0x202 | STATUS);
        let regs = &mut h.vcpu.regs;
        (regs.rax, regs.rbx, regs.rdi) = (0x0F, 0x01, UNMAPPED);
        step(&mut h);
        step_to_memory_fault(&mut h);
        assert_eq!(status_flags(&mut h), AF, "{name}");
        assert_eq!(h.vcpu.regs.rip, CODE + 2, "{name}");
    }
}

/// CMPXCHG writes the old value back if the comparison fails (SDM Vol. 2A).
#[test]
fn a_failed_compare_exchange_needs_a_writable_operand() {
    for bytes in [&[0x0F, 0xB1, 0x0F][..], &[0x0F, 0xB0, 0x0F]] {
        for (address, faults) in [(DATA, false), (RODATA, true)] {
            let mut h = harness(bytes);
            (h.vcpu.regs.rax, h.vcpu.regs.rdi) = (1, address);
            if faults {
                step_to_memory_fault(&mut h);
                assert_eq!(h.vcpu.regs.rax, 1);
            } else {
                step(&mut h);
                assert_eq!(h.vcpu.regs.rax, 0);
            }
        }
    }
}

/// MOV r/m64, imm32 ends behind its four immediate bytes, whatever follows.
#[test]
fn a_sign_extended_immediate_has_four_bytes() {
    let mut h = harness(&[0x48, 0xC7, 0xC1, 1, 0, 0, 0, 0, 0, 0, 0]);
    step(&mut h);
    assert_eq!((h.vcpu.regs.rcx, h.vcpu.regs.rip), (1, CODE + 7));
    let mut h = harness(&[
        0x48, 0xC7, 0xC1, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    ]);
    step(&mut h);
    assert_eq!((h.vcpu.regs.rcx, h.vcpu.regs.rip), (u64::MAX, CODE + 7));
}

/// Every MMX instruction except EMMS marks all x87 registers as valid (SDM
/// Vol. 1, 9.5.1).
#[test]
fn mmx_instructions_mark_the_x87_registers_as_valid() {
    for (name, bytes, tags) in [
        ("pxor mm0, mm0", &[0x0F, 0xEF, 0xC0][..], 0),
        ("movd ecx, mm1", &[0x0F, 0x7E, 0xC9], 0),
        ("movq mm1, [rdi]", &[0x0F, 0x6F, 0x0F], 0),
        ("emms", &[0x0F, 0x77], 0xFFFF),
        // Not MMX instructions.
        ("pxor xmm0, xmm0", &[0x66, 0x0F, 0xEF, 0xC0], 0x5555),
        ("imul ecx, ecx", &[0x0F, 0xAF, 0xC9], 0x5555),
    ] {
        let mut h = harness(bytes);
        h.vcpu.fpu.tag_word = 0x5555;
        h.vcpu.regs.rdi = DATA;
        step(&mut h);
        assert_eq!(h.vcpu.fpu.tag_word, tags, "{name}");
    }
    // An instruction that faults has not entered MMX state.
    let mut h = harness(&[0x0F, 0x6F, 0x0F]);
    h.vcpu.fpu.tag_word = 0x5555;
    h.vcpu.regs.rdi = 0x1000;
    step_to_memory_fault(&mut h);
    assert_eq!(h.vcpu.fpu.tag_word, 0x5555);
}

/// FWAIT and FNOP deliver a pending unmasked exception, FNENI does not.
#[test]
fn waiting_instructions_deliver_pending_x87_exceptions() {
    const PENDING: u16 = 0x0081;
    for (bytes, waits) in [
        (&[0x9B][..], true),
        (&[0xD9, 0xD0], true),
        (&[0xDB, 0xE0], false),
    ] {
        let mut h = harness(bytes);
        step(&mut h);
        assert_eq!(h.vcpu.regs.rip, CODE + bytes.len() as u64);
        let mut h = harness(bytes);
        h.vcpu.sregs.cr0 |= 1 << 5;
        h.vcpu.fpu.status_word = PENDING;
        if waits {
            assert_eq!(run_event(&mut h).vector, 16, "{bytes:02x?}");
            assert_eq!(h.vcpu.regs.rip, CODE);
        } else {
            step(&mut h);
        }
    }
}

/// FWAIT raises #NM only if CR0.MP and CR0.TS are both set.
#[test]
fn fwait_monitors_task_switches() {
    for (monitor, switched) in [(false, true), (true, false), (true, true)] {
        let mut h = harness(&[0x9B]);
        let cr0 = &mut h.vcpu.sregs.cr0;
        *cr0 = *cr0 & !0b1010 | u64::from(monitor) << 1 | u64::from(switched) << 3;
        if monitor && switched {
            assert_eq!(run_event(&mut h).vector, 7);
        } else {
            step(&mut h);
        }
    }
}

fn qwords(bytes: [u8; 16]) -> [u64; 2] {
    let value = u128::from_le_bytes(bytes);
    [value as u64, (value >> 64) as u64]
}

/// Columns of the MixColumns example vectors and the key of FIPS 197, A.1.
#[test]
fn vex_aes_key_instructions_match_fips_197() {
    const MIXED: [u8; 16] = [
        0x8E, 0x4D, 0xA1, 0xBC, 0x9F, 0xDC, 0x58, 0x9D, 0xD5, 0xD5, 0xD7, 0xD6, 0x4D, 0x7E, 0xBD,
        0xF8,
    ];
    const COLUMNS: [u8; 16] = [
        0xDB, 0x13, 0x53, 0x45, 0xF2, 0x0A, 0x22, 0x5C, 0xD4, 0xD4, 0xD4, 0xD5, 0x2D, 0x26, 0x31,
        0x4C,
    ];
    const KEY: [u8; 16] = [
        0x2B, 0x7E, 0x15, 0x16, 0x28, 0xAE, 0xD2, 0xA6, 0xAB, 0xF7, 0x15, 0x88, 0x09, 0xCF, 0x4F,
        0x3C,
    ];
    // SubWord(X1), RotWord(SubWord(X1)) ^ 1, SubWord(X3), RotWord(SubWord(X3)) ^ 1.
    const ASSISTED: [u8; 16] = [
        0x34, 0xE4, 0xB5, 0x24, 0xE5, 0xB5, 0x24, 0x34, 0x01, 0x8A, 0x84, 0xEB, 0x8B, 0x84, 0xEB,
        0x01,
    ];
    for (bytes, source, expected) in [
        // VAESIMC XMM1, XMM2 and VAESKEYGENASSIST XMM1, XMM2, 1.
        (&[0xC4, 0xE2, 0x79, 0xDB, 0xCA][..], MIXED, COLUMNS),
        (&[0xC4, 0xE3, 0x79, 0xDF, 0xCA, 0x01], KEY, ASSISTED),
    ] {
        let mut h = harness(bytes);
        h.vcpu.regs.xmm[2] = qwords(source);
        h.vcpu.regs.ymm_high[1] = [1, 2];
        step(&mut h);
        assert_eq!(h.vcpu.regs.xmm[1], qwords(expected), "{bytes:02x?}");
        assert_eq!(h.vcpu.regs.ymm_high[1], [0, 0], "{bytes:02x?}");
    }
}

/// VEX.W of VAESENC and its relatives has no meaning.
#[test]
fn vex_aes_rounds_ignore_the_operand_size_bit() {
    for opcode in 0xDC..=0xDF {
        let run_one = |payload: u8| {
            // VAESENC YMM1, YMM3, YMM2 and the other three rounds.
            let mut h = harness(&[0xC4, 0xE2, payload, opcode, 0xCA]);
            h.vcpu.regs.xmm[3] = [0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210];
            h.vcpu.regs.ymm_high[3] = [3, 4];
            h.vcpu.regs.xmm[2] = [5, 6];
            h.vcpu.regs.ymm_high[2] = [7, 8];
            step(&mut h);
            (h.vcpu.regs.xmm[1], h.vcpu.regs.ymm_high[1])
        };
        let plain = run_one(0x65);
        assert_ne!(plain, ([0; 2], [0; 2]));
        assert_eq!(run_one(0xE5), plain, "{opcode:#x}");
    }
}

/// The sign and the choice of a NaN result do not depend on the host (SDM
/// Vol. 1, Table 4-7), and AVX512ER estimates treat denormal operands as zero.
#[test]
fn vector_arithmetic_returns_x86_nans_and_estimates() {
    const VADDPS: [u8; 6] = [0x62, 0xF1, 0x74, 0x08, 0x58, 0xC2];
    const VRCP28SS: [u8; 6] = [0x62, 0xF2, 0x75, 0x08, 0xCB, 0xC2];
    let repeat = |bits: u32| (u64::from(bits) << 32) | u64::from(bits);
    for (name, bytes, [first, second], expected) in [
        (
            "vdivps xmm0, xmm1, xmm2",
            [0x62, 0xF1, 0x74, 0x08, 0x5E, 0xC2],
            [0, 0],
            repeat(0xFFC0_0000),
        ),
        (
            "vsqrtpd xmm0, xmm2",
            [0x62, 0xF1, 0xFD, 0x08, 0x51, 0xC2],
            [0, (-1.0f64).to_bits()],
            0xFFF8_0000_0000_0000,
        ),
        (
            "vmulph xmm0, xmm1, xmm2",
            [0x62, 0xF5, 0x74, 0x08, 0x59, 0xC2],
            [0, repeat(0x7C00_7C00)],
            repeat(0xFE00_FE00),
        ),
        (
            "vdpps xmm0, xmm1, xmm2, 0x13",
            [0xC4, 0xE3, 0x71, 0x40, 0xC2, 0x13],
            [0, 0x7F80_0000],
            repeat(0xFFC0_0000),
        ),
        (
            "vaddps xmm0, xmm1, xmm2 (quiet and signaling NaN)",
            VADDPS,
            [repeat(0x7FC0_0001), repeat(0xFF80_0002)],
            repeat(0x7FC0_0001),
        ),
        (
            "vaddps xmm0, xmm1, xmm2 (signaling NaN)",
            VADDPS,
            [repeat(1.0f32.to_bits()), repeat(0xFF80_0002)],
            repeat(0xFFC0_0002),
        ),
        (
            "vrcp28ss xmm0, xmm1, xmm2 (denormal)",
            VRCP28SS,
            [0, 0x0040_0000],
            0x7F80_0000,
        ),
        (
            "vrcp28ss xmm0, xmm1, xmm2 (denormal result)",
            VRCP28SS,
            [0, 0xFF00_0000],
            0x8000_0000,
        ),
    ] {
        let mut h = harness(&bytes);
        h.vcpu.set_xeon_phi_avx512_enabled(true);
        h.vcpu.regs.xmm[1] = [first; 2];
        h.vcpu.regs.xmm[2] = [second; 2];
        step(&mut h);
        assert_eq!(h.vcpu.regs.xmm[0][0], expected, "{name}");
    }
}

/// Every element is a sum that contains all NaNs. Intel SDM Vol. 2A, DPPS,
/// leaves open which of them remains; the KVM comparison expects the choice of
/// Intel processors, which differs between the two halves of the result.
#[test]
fn dot_products_place_nans_as_intel_processors_do() {
    const ONES: [u64; 2] = [0x3F80_0000_3F80_0000; 2];
    const DOUBLE_ONES: [u64; 2] = [0x3FF0_0000_0000_0000; 2];
    // A quiet NaN with its own payload in every element.
    let singles = |first: u64| {
        let nan = |payload: u64| 0x7FC0_0000 | payload;
        [
            nan(first) | nan(first + 1) << 32,
            nan(first + 2) | nan(first + 3) << 32,
        ]
    };
    let both = |payload: u64| (0x7FC0_0000 | payload) * 0x1_0000_0001;
    let doubles = [0x7FF8_0000_0000_0001, 0x7FF8_0000_0000_0002];
    for (name, bytes, first, second, expected) in [
        (
            "dpps xmm1, xmm2, 0xFF",
            &[0x66, 0x0F, 0x3A, 0x40, 0xCA, 0xFF][..],
            [singles(1), singles(5)],
            ONES,
            [[both(1), both(3)], singles(5)],
        ),
        (
            "vdpps ymm1, ymm1, ymm2, 0xFF",
            &[0xC4, 0xE3, 0x75, 0x40, 0xCA, 0xFF],
            [singles(1), singles(5)],
            ONES,
            [[both(1), both(3)], [both(5), both(7)]],
        ),
        (
            "vdpps xmm1, xmm1, xmm2, 0xC5",
            &[0xC4, 0xE3, 0x71, 0x40, 0xCA, 0xC5],
            [singles(1), singles(5)],
            ONES,
            [[0x7FC0_0003, 0x7FC0_0003], [0; 2]],
        ),
        (
            "dppd xmm1, xmm2, 0x33",
            &[0x66, 0x0F, 0x3A, 0x41, 0xCA, 0x33],
            [doubles, singles(5)],
            DOUBLE_ONES,
            [doubles, singles(5)],
        ),
        (
            "vdppd xmm1, xmm1, xmm2, 0x33",
            &[0xC4, 0xE3, 0x71, 0x41, 0xCA, 0x33],
            [doubles, singles(5)],
            DOUBLE_ONES,
            [doubles, [0; 2]],
        ),
    ] {
        let mut h = harness(bytes);
        [h.vcpu.regs.xmm[1], h.vcpu.regs.ymm_high[1]] = first;
        [h.vcpu.regs.xmm[2], h.vcpu.regs.ymm_high[2]] = [second; 2];
        step(&mut h);
        let result = [h.vcpu.regs.xmm[1], h.vcpu.regs.ymm_high[1]];
        assert_eq!(result, expected, "{name}");
    }
}

/// The same rule applies to the horizontal and the alternating instructions.
#[test]
fn horizontal_arithmetic_returns_x86_nans() {
    const INFINITY: u32 = 0x7F80_0000;
    const QUIET: u32 = 0x7FC0_0001;
    const SIGNALING: u32 = 0xFFA0_0002;
    const INDEFINITE: u32 = 0xFFC0_0000;
    let single = |low: u32, high: u32| u64::from(low) | u64::from(high) << 32;
    // Both lanes of a pair for the horizontal forms, and one lane of each
    // operand for the alternating ones.
    for opcode in [0x7C, 0x7D, 0xD0] {
        let is_horizontal = opcode != 0xD0;
        // The first lane of ADDSUBPS subtracts.
        let opposite = if opcode == 0x7C {
            INFINITY | 1 << 31
        } else {
            INFINITY
        };
        for (first, second, expected) in [
            (INFINITY, opposite, INDEFINITE),
            (QUIET, SIGNALING, QUIET),
            (SIGNALING, QUIET, SIGNALING | 1 << 22),
        ] {
            let (one, two) = if is_horizontal {
                (single(first, second), 0)
            } else {
                (single(first, 0), single(second, 0))
            };
            let legacy = [0xF2, 0x0F, opcode, 0xC2];
            let vex = [0xC5, 0xFB, opcode, 0xC2];
            for bytes in [legacy, vex] {
                let mut h = harness(&bytes);
                h.vcpu.regs.xmm[0] = [one, 0];
                h.vcpu.regs.xmm[2] = [two, 0];
                step(&mut h);
                let result = h.vcpu.regs.xmm[0][0] as u32;
                assert_eq!(result, expected, "{bytes:02x?} {first:#x} {second:#x}");
            }

            // The same operands as binary64.
            let double = |bits: u32| {
                let sign = u64::from(bits >> 31) << 63;
                sign | 0x7FF0_0000_0000_0000 | u64::from(bits & 0x007F_FFFF) << 29
            };
            let (one, two) = if is_horizontal {
                ([double(first), double(second)], [0; 2])
            } else {
                ([double(first), 0], [double(second), 0])
            };
            let legacy = [0x66, 0x0F, opcode, 0xC2];
            let vex = [0xC5, 0xF9, opcode, 0xC2];
            for bytes in [legacy, vex] {
                let mut h = harness(&bytes);
                h.vcpu.regs.xmm[0] = one;
                h.vcpu.regs.xmm[2] = two;
                step(&mut h);
                let result = h.vcpu.regs.xmm[0][0];
                assert_eq!(
                    result,
                    double(expected),
                    "{bytes:02x?} {first:#x} {second:#x}"
                );
            }
        }
    }
}

/// VMASKMOVDQU XMM1, XMM2 stores the bytes of XMM1 whose mask bytes in XMM2
/// have their highest bit set to [RDI].
#[test]
fn vex_masked_store_writes_the_selected_bytes() {
    let mut h = harness(&[0xC5, 0xF9, 0xF7, 0xCA]);
    h.mem
        .write_slice(&[0xAA; 20], GuestAddress(0x1000))
        .unwrap();
    h.vcpu.regs.rdi = DATA + 1;
    h.vcpu.regs.xmm[1] = [0x0706_0504_0302_0100, 0x0F0E_0D0C_0B0A_0908];
    h.vcpu.regs.xmm[2] = [0x8000_7F00_0000_00FF, 0x8000_0000_0000_0080];
    step(&mut h);
    let mut stored = [0; 20];
    h.mem.read_slice(&mut stored, GuestAddress(0x1000)).unwrap();
    let mut expected = [0xAA; 20];
    (expected[1], expected[8], expected[9], expected[16]) = (0, 7, 8, 15);
    assert_eq!(stored, expected);
}

/// F2 selects among the forms of 0F 7C, 7D and D0, also with a 66 prefix.
#[test]
fn a_repeat_prefix_has_priority_over_the_operand_size_prefix() {
    for opcode in [0x7C, 0x7D, 0xD0] {
        let run_one = |bytes: &[u8]| {
            let mut h = harness(bytes);
            let single =
                |low: f32, high: f32| u64::from(low.to_bits()) | (u64::from(high.to_bits()) << 32);
            h.vcpu.regs.xmm[1] = [single(1.0, 2.0), single(4.0, 8.0)];
            h.vcpu.regs.xmm[2] = [single(16.0, 32.0), single(64.0, 128.0)];
            step(&mut h);
            h.vcpu.regs.xmm[1]
        };
        let single = run_one(&[0xF2, 0x0F, opcode, 0xCA]);
        assert_eq!(run_one(&[0x66, 0xF2, 0x0F, opcode, 0xCA]), single);
        assert_ne!(run_one(&[0x66, 0x0F, opcode, 0xCA]), single);
    }
}

/// Registers after `code`, which has access to APX. RIP counts from the end of
/// the instruction.
fn registers_after(code: &[u8]) -> String {
    let mut h = harness(code);
    h.vcpu.set_apx_enabled(true);
    h.vcpu.xcr0 |= 1 << 19;
    let regs = &mut h.vcpu.regs;
    (regs.rax, regs.rbx, regs.rcx, regs.r8) = (0x1010, 0x2121, 0x3232, 0x8383);
    // R16 to R31 differ from the registers that EVEX.X = 0 leaves selected.
    (regs.r16, regs.r17, regs.r24) = (0x1616_1616, 0x1717_1717, 0x2424_2424);
    for (index, value) in regs.xmm.iter_mut().enumerate() {
        *value = [0x4000_0000_3F80_0000 + index as u64, 0x4080_0000_4040_0000];
    }
    for (index, value) in regs.zmm_ext.iter_mut().enumerate() {
        *value = [0x40A0_0000_40C0_0000 + index as u64; 8];
    }
    step(&mut h);
    assert_eq!(h.vcpu.regs.rip, CODE + code.len() as u64, "{code:02X?}");
    h.vcpu.regs.rip = 0;
    format!("{:?}", h.vcpu.regs)
}

/// EVEX.X does not take part in the number of a general register in ModRM.rm
/// (Intel SDM Vol. 2A, Table 2-41), and F2 or F3 selects the instruction next
/// to a 66 prefix. The lifter accepts the same encodings.
#[test]
fn a_prefix_bit_without_effect_does_not_change_the_result() {
    for (prefixed, plain) in [
        // VPEXTRD R8D, XMM17, 3
        (
            &[0x62, 0x83, 0x7D, 0x08, 0x16, 0xC8, 0x03][..],
            &[0x62, 0xC3, 0x7D, 0x08, 0x16, 0xC8, 0x03][..],
        ),
        // VPINSRD XMM17, XMM18, R8D, 3
        (
            &[0x62, 0x83, 0x6D, 0x00, 0x22, 0xC8, 0x03],
            &[0x62, 0xC3, 0x6D, 0x00, 0x22, 0xC8, 0x03],
        ),
        // VPINSRW XMM17, XMM18, R8D, 7
        (
            &[0x62, 0x81, 0x6D, 0x00, 0xC4, 0xC8, 0x07],
            &[0x62, 0xC1, 0x6D, 0x00, 0xC4, 0xC8, 0x07],
        ),
        // VMOVD XMM0, ECX
        (
            &[0x62, 0xB1, 0x7D, 0x08, 0x6E, 0xC1],
            &[0x62, 0xF1, 0x7D, 0x08, 0x6E, 0xC1],
        ),
        // VMOVW XMM0, ECX
        (
            &[0x62, 0xB5, 0x7D, 0x08, 0x6E, 0xC1],
            &[0x62, 0xF5, 0x7D, 0x08, 0x6E, 0xC1],
        ),
        // VCVTUSI2SS XMM1, XMM2, EAX
        (
            &[0x62, 0xB1, 0x6E, 0x08, 0x7B, 0xC8],
            &[0x62, 0xF1, 0x6E, 0x08, 0x7B, 0xC8],
        ),
        // VCVTUSI2SH XMM1, XMM2, EAX
        (
            &[0x62, 0xB5, 0x6E, 0x08, 0x7B, 0xC8],
            &[0x62, 0xF5, 0x6E, 0x08, 0x7B, 0xC8],
        ),
        // MOVQ, MOVSLDUP and PSHUFHW
        (&[0x66, 0xF3, 0x0F, 0x7E, 0xC1], &[0xF3, 0x0F, 0x7E, 0xC1]),
        (&[0xF3, 0x66, 0x0F, 0x12, 0xCA], &[0xF3, 0x0F, 0x12, 0xCA]),
        (
            &[0xF3, 0x66, 0x0F, 0x70, 0xCA, 0x1B],
            &[0xF3, 0x0F, 0x70, 0xCA, 0x1B],
        ),
    ] {
        assert_eq!(
            registers_after(prefixed),
            registers_after(plain),
            "{prefixed:02X?}"
        );
    }
}

/// EVEX.R' selects R16 to R31 for a general register in ModRM.reg if the
/// processor has APX (Intel APX specification, Table 3.3), and gives #UD
/// without it (Intel SDM Vol. 2A, Table 2-41).
#[test]
fn evex_r4_needs_apx_and_selects_the_upper_registers() {
    for (code, name) in [
        // VCVTSS2SI and VCVTSH2SI R16D, XMM3
        (&[0x62, 0xE1, 0x7E, 0x08, 0x2D, 0xC3][..], "r16"),
        (&[0x62, 0xE5, 0x7E, 0x08, 0x2D, 0xC3], "r16"),
        // VPEXTRW R24D, XMM17, 7
        (&[0x62, 0x21, 0x7D, 0x08, 0xC5, 0xC1, 0x07], "r24"),
    ] {
        let after = registers_after(code);
        assert!(
            !after.contains(&format!("{name}: {}", 0x1616_1616))
                && !after.contains(&format!("{name}: {}", 0x2424_2424)),
            "{code:02X?}: {after}"
        );
        assert_eq!(run_event(&mut harness(code)).vector, 6, "{code:02X?}");
    }
}
