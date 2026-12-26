//! Results and flags of x87 exceptions at the boundaries of SDM Vol. 1,
//! sections 4.8.3.5, 4.9.1.5 and 8.5.

use super::*;

const IE: u16 = 0x0001;
const DE: u16 = 0x0002;
const UE: u16 = 0x0010;
const PE: u16 = 0x0020;
const EXCEPTIONS: u16 = 0x003F;
const C1: u16 = 0x0200;
/// Error summary and busy bit of the status word.
const PENDING: u16 = 0x8080;
/// Control words with all exceptions masked.
const PRECISION_24: u16 = 0x007F;
const PRECISION_53: u16 = 0x027F;
const PRECISION_64: u16 = 0x037F;

const FADD: [u8; 2] = [0xD8, 0xC1];
const FMUL: [u8; 2] = [0xD8, 0xC9];
const FSUB: [u8; 2] = [0xD8, 0xE1];
const FDIV: [u8; 2] = [0xD8, 0xF1];
const FSCALE: [u8; 2] = [0xD9, 0xFD];
const FPREM: [u8; 2] = [0xD9, 0xF8];
const FST_M32: [u8; 2] = [0xD9, 0x10];
const FISTP_M64: [u8; 2] = [0xDF, 0x38];

const ADDRESS: u64 = 0x100;

fn raw(significand: u64, exponent_sign: u16) -> [u8; 10] {
    SmirInterpreter::x86_x87_from_raw_parts(significand, exponent_sign)
}

/// Status word, ST(0) and the first eight bytes of memory after `code`.
fn run(
    code: &[u8],
    control: u16,
    st0: [u8; 10],
    st1: [u8; 10],
    operand: u64,
) -> (u16, [u8; 10], u64) {
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x200);
    memory.write(ADDRESS, &operand.to_le_bytes()).unwrap();
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), ADDRESS);
    let ArchRegState::X86_64(x86) = &mut ctx.arch_regs else {
        unreachable!();
    };
    x86.x87.control_word = control;
    x86.x87.set_logical_raw(1, st1);
    x86.x87.set_logical_raw(0, st0);
    execute_lifted_x86(code, &mut ctx, &mut memory);

    let mut stored = [0; 8];
    memory.read(ADDRESS, &mut stored).unwrap();
    let ArchRegState::X86_64(x86) = &ctx.arch_regs else {
        unreachable!();
    };
    (
        x86.x87.status_word,
        x86.x87.regs[x86.x87.physical_index(0)],
        u64::from_le_bytes(stored),
    )
}

#[test]
fn x87_nan_selection_prefers_quiet_and_then_large_significands() {
    let quiet = raw(0xC000_0000_0000_0010, 0x7FFF);
    let large_quiet = raw(0xC000_0000_0000_0020, 0xFFFF);
    let signaling = raw(0x8000_0000_0000_0030, 0x7FFF);
    let large_signaling = raw(0xA000_0000_0000_0000, 0xFFFF);
    let converted = raw(0xC000_0000_0000_0030, 0x7FFF);
    let large_converted = raw(0xE000_0000_0000_0000, 0xFFFF);
    let negative = raw(0xC000_0000_0000_0010, 0xFFFF);
    for code in [FADD, FMUL, FSUB, FDIV, FSCALE, FPREM] {
        for (first, second, expected, flags) in [
            (quiet, large_quiet, large_quiet, 0),
            (quiet, signaling, quiet, IE),
            (quiet, large_signaling, quiet, IE),
            (signaling, large_signaling, large_converted, IE),
            (signaling, raw(1 << 63, 0x3FFF), converted, IE),
            (quiet, negative, quiet, 0),
        ] {
            for (st0, st1) in [(first, second), (second, first)] {
                let (status, result, _) = run(&code, PRECISION_64, st0, st1, 0);
                let what = format!("{code:02X?} {st0:02X?} {st1:02X?}");
                assert_eq!(result, expected, "{what}");
                assert_eq!(status & EXCEPTIONS, flags, "{what}");
            }
        }
    }
}

/// Rounding with an unbounded exponent decides whether a result is tiny.
#[test]
fn x87_underflow_depends_on_the_rounded_result() {
    let smallest_normal = raw(1 << 63, 0x0001);
    let below_one = raw(u64::MAX, 0x3FFE);
    let above_one = raw((1 << 63) + 1, 0x3FFF);
    let smallest_denormal = raw(1, 0x8000);
    let below_normal = raw((1 << 63) - 1, 0);
    let rounded_up = (PE | C1, smallest_normal);
    for (code, st0, st1, control, expected) in [
        (FMUL, smallest_normal, below_one, PRECISION_24, rounded_up),
        (FMUL, smallest_normal, below_one, PRECISION_53, rounded_up),
        (
            FMUL,
            smallest_normal,
            below_one,
            PRECISION_64,
            (UE | PE | C1, smallest_normal),
        ),
        (FDIV, smallest_normal, above_one, PRECISION_53, rounded_up),
        // 2^-16382 * (1 - 2^-63 + ...) has 64 significant bits.
        (
            FDIV,
            smallest_normal,
            above_one,
            PRECISION_64,
            (UE | PE, below_normal),
        ),
        (
            FADD,
            smallest_normal,
            smallest_denormal,
            PRECISION_24,
            (DE | PE | C1, smallest_normal),
        ),
        (
            FADD,
            smallest_normal,
            smallest_denormal,
            PRECISION_64,
            (DE, below_normal),
        ),
    ] {
        let (status, result, _) = run(&code, control, st0, st1, 0);
        let what = format!("{code:02X?} {control:04X}");
        assert_eq!((status & (EXCEPTIONS | C1), result), expected, "{what}");
    }

    // 2^-126 * (1 - 2^-25) and 2^-126 * (1 - 2^-24)
    for (significand, flags) in [
        (0xFFFF_FF80_0000_0000, PE | C1),
        (0xFFFF_FF00_0000_0000, UE | PE | C1),
    ] {
        let source = raw(significand, 0x3F80);
        let (status, _, stored) = run(&FST_M32, PRECISION_64, source, source, 0);
        assert_eq!(stored, 0x0080_0000);
        assert_eq!(status & (EXCEPTIONS | C1), flags, "{significand:X}");
    }
}

/// An unmasked underflow exception reports a tiny result that is exact.
#[test]
fn unmasked_x87_underflow_reports_exact_results() {
    let control = PRECISION_64 & !UE;
    let half = raw(1 << 63, 0x3FFE);
    let smallest_normal = raw(1 << 63, 0x0001);
    for (code, st1) in [
        (FMUL, half),
        (FDIV, raw(1 << 63, 0x4000)),
        (FADD, raw(1 << 62, 0x8000)),
        (FSCALE, raw(1 << 63, 0xBFFF)),
    ] {
        let (status, result, _) = run(&code, control, smallest_normal, st1, 0);
        assert_eq!(status & (UE | PE | PENDING), UE | PENDING, "{code:02X?}");
        // The exponent is larger by 24576.
        assert_eq!(result, raw(1 << 63, 0x6000), "{code:02X?}");

        let (status, result, _) = run(&code, PRECISION_64, smallest_normal, st1, 0);
        assert_eq!(status & (UE | PE | PENDING), 0, "{code:02X?}");
        assert_eq!(result, raw(1 << 62, 0), "{code:02X?}");
    }

    let source = raw(1 << 63, 0x3F80); // 2^-127
    let (status, _, stored) = run(&FST_M32, control, source, source, 0x5555);
    assert_eq!(status & (UE | PE | PENDING), UE | PENDING);
    assert_eq!(stored, 0x5555);
    let (status, _, stored) = run(&FST_M32, PRECISION_64, source, source, 0x5555);
    assert_eq!(status & EXCEPTIONS, 0);
    assert_eq!(stored, 0x0040_0000);
}

/// ES and B depend on the flags and their masks alone (SDM Vol. 1, section
/// 8.1.3.3), whatever a loaded status word contains.
#[test]
fn x87_error_summary_follows_the_masks() {
    const FLDCW: [u8; 2] = [0xD9, 0x28];
    const FLDENV: [u8; 2] = [0xD9, 0x20];
    const FNSTENV: [u8; 2] = [0xD9, 0x30];
    const OTHER_BITS: u16 = 0x7F00;

    let environment = |code: &[u8], control: u16, status: u16, image: [u16; 3]| {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(0x200);
        for (index, word) in image.into_iter().enumerate() {
            let address = ADDRESS + 4 * index as u64;
            memory.write(address, &word.to_le_bytes()).unwrap();
        }
        ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), ADDRESS);
        let ArchRegState::X86_64(x86) = &mut ctx.arch_regs else {
            unreachable!();
        };
        (x86.x87.control_word, x86.x87.status_word) = (control, status);
        execute_lifted_x86(code, &mut ctx, &mut memory);
        let mut saved = [0; 2];
        memory.read(ADDRESS + 4, &mut saved).unwrap();
        let ArchRegState::X86_64(x86) = &ctx.arch_regs else {
            unreachable!();
        };
        let x87 = &x86.x87;
        (x87.control_word, x87.status_word, u16::from_le_bytes(saved))
    };

    for flags in 0..=0x7F {
        let flags = flags | OTHER_BITS;
        for unmasked in [0, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, EXCEPTIONS] {
            let control = PRECISION_64 & !unmasked;
            let is_pending = flags & unmasked != 0;
            let expected = flags | if is_pending { PENDING } else { 0 };
            let what = format!("FSW={flags:X} FCW={control:X}");

            let loaded = environment(&FLDCW, PRECISION_64, flags, [control, 0, 0]);
            assert_eq!((loaded.0, loaded.1), (control, expected), "FLDCW {what}");
            for summary in [0, PENDING] {
                let image = [control, flags | summary, 0xFFFF];
                let loaded = environment(&FLDENV, PRECISION_64, 0, image);
                assert_eq!((loaded.0, loaded.1), (control, expected), "FLDENV {what}");
            }
            // The image has the old word, and every exception is masked then.
            let stored = environment(&FNSTENV, control, expected, [0; 3]);
            let masked = (PRECISION_64, flags, expected);
            assert_eq!(stored, masked, "FNSTENV {what}");
        }
    }
}

#[test]
fn x87_integers_outside_the_format_are_indefinite() {
    for exponent in [63, 64, 126, 127, 128, 129, 190, 191, 192, 255, 16_383] {
        for sign in [0, 0x8000] {
            let source = raw(1 << 63, sign | (exponent + 0x3FFF));
            let (status, _, stored) = run(&FISTP_M64, PRECISION_64, source, source, 0);
            let is_valid = exponent == 63 && sign != 0;
            let flags = if is_valid { 0 } else { IE };
            assert_eq!(status & EXCEPTIONS, flags, "2^{exponent} {sign:X}");
            assert_eq!(stored, 1 << 63, "2^{exponent} {sign:X}");
        }
    }
}

#[test]
fn x87_comparisons_report_denormal_operands() {
    let one = raw(1 << 63, 0x3FFF);
    let denormal = raw(1, 0);
    let quiet = raw(3 << 62, 0x7FFF);
    for (code, st1, operand) in [
        ([0xD8, 0xD1], denormal, 0),                // fcom st(1)
        ([0xDD, 0xE1], denormal, 0),                // fucom st(1)
        ([0xDB, 0xF1], denormal, 0),                // fcomi st, st(1)
        ([0xDB, 0xE9], denormal, 0),                // fucomi st, st(1)
        ([0xD8, 0x10], one, 1),                     // fcom dword [rax]
        ([0xDC, 0x10], one, 0x000F_FFFF_FFFF_FFFF), // fcom qword [rax]
    ] {
        let (status, _, _) = run(&code, PRECISION_64, one, st1, operand);
        assert_eq!(status & (EXCEPTIONS | PENDING), DE, "{code:02X?}");
        let (status, _, _) = run(&code, PRECISION_64 & !DE, one, st1, operand);
        assert_eq!(status & (EXCEPTIONS | PENDING), DE | PENDING, "{code:02X?}");
        // A NaN has priority over the denormal operand.
        let (status, _, _) = run(&code, PRECISION_64, quiet, st1, operand);
        assert_eq!(status & DE, 0, "{code:02X?}");
    }
}
