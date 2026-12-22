use super::*;

#[test]
fn vfpv2_input_subnormal_enable_matches_raw_operands() {
    use crate::aarch32::cpu::FlatMemory;
    use crate::aarch32::execute::instructions::Executor;
    use rax_core::guest::Aarch32Isa;
    use rax_model_arm::decoder::{Aarch32Decoder, ThumbDecoder};

    const FZ: u32 = 1 << 24;
    const IDE: u32 = 1 << 15;
    const IDC: u32 = 1 << 7;
    const NZCV: u32 = 0x5000_0000;
    const PRIOR: u32 = 1; // IOC is sticky across successful and trapped operations.
    let mut failures = Vec::new();
    for thumb in [false, true] {
        for fz in [0, FZ] {
            for (word, double) in [
                (0xee21_0a02, false), // VMUL.F32 s0, s2, s4
                (0xee21_0b02, true),  // VMUL.F64 d0, d1, d2
                (0xeeb5_1a40, false), // VCMP.F32 s2, #0
                (0xeeb4_1b42, true),  // VCMP.F64 d1, d2
                (0xeebd_0ac1, false), // VCVT.S32.F32 s0, s2
                (0xeebd_0bc1, true),  // VCVT.S32.F64 s0, d1
                (0xeeb7_0ac1, false), // VCVT.F64.F32 d0, s2
                (0xeeb7_0bc1, true),  // VCVT.F32.F64 s0, d1
                (0xee01_0a02, false), // VMLA.F32 s0, s2, s4
                (0xee01_0b02, true),  // VMLA.F64 d0, d1, d2
            ] {
                let mut cpu = Armv7Cpu::new();
                cpu.configure_fp_profile(if thumb {
                    Aarch32Isa::V6T2
                } else {
                    Aarch32Isa::V6K
                });
                cpu.cpsr.t = thumb;
                cpu.cp15.cpacr.enable_vfp();
                cpu.vfp.fpexc = 1 << 30;
                cpu.vfp.fpscr = Fpscr::from_bits(NZCV | IDE | fz | PRIOR);
                cpu.vfp.write_d_bits(0, 0x3ff0_0000_4120_0000);
                if double {
                    cpu.vfp.write_d_bits(1, 0x8000_0000_0000_0001);
                    cpu.vfp.write_d(2, 1.0);
                } else {
                    cpu.vfp.write_s_bits(2, 0x8000_0001);
                    cpu.vfp.write_s(4, 1.0);
                }
                let saved = cpu.vfp.dregs;
                let initial_fpscr = cpu.vfp.fpscr.bits();
                let instruction = if thumb {
                    ThumbDecoder::decode_32bit(word)
                } else {
                    Aarch32Decoder::decode(word)
                }
                .unwrap();
                let mut mem = FlatMemory::new(0x10000, 0);
                let result = Executor::new(&mut cpu, &mut mem).execute(&instruction);
                if !matches!(
                    result,
                    ExecResult::Exception(ExceptionType::FloatingPoint(0x80))
                ) || cpu.vfp.dregs != saved
                    || cpu.vfp.fpscr.bits() != initial_fpscr
                    || cpu.vfp.read_fpexc() & 0x2000_0080 != 0x2000_0080
                {
                    failures.push((thumb, fz, word, format!("{result:?}"), cpu.vfp.fpscr.bits()));
                }
            }
        }
    }
    // An exact tiny intermediate is a product, and the encoded operands are normal.
    // The second operation in VMLA must not classify that product as an input.
    for double in [false, true] {
        let mut cpu = Armv7Cpu::new();
        cpu.configure_fp_profile(Aarch32Isa::V6K);
        cpu.cp15.cpacr.enable_vfp();
        cpu.vfp.fpexc = 1 << 30;
        cpu.vfp.fpscr = Fpscr::from_bits(IDE | PRIOR);
        let word = if double {
            cpu.vfp.write_d(1, f64::MIN_POSITIVE);
            cpu.vfp.write_d(2, 0.5);
            0xee01_0b02
        } else {
            cpu.vfp.write_s(2, f32::MIN_POSITIVE);
            cpu.vfp.write_s(4, 0.5);
            0xee01_0a02
        };
        let insn = Aarch32Decoder::decode(word).unwrap();
        let mut mem = FlatMemory::new(0x10000, 0);
        assert!(matches!(
            Executor::new(&mut cpu, &mut mem).execute(&insn),
            ExecResult::Continue
        ));
        assert_eq!(
            cpu.vfp.read_d_bits(0),
            if double {
                0x0008_0000_0000_0000
            } else {
                0x0040_0000
            }
        );
        assert_eq!(cpu.vfp.fpscr.bits() & IDC, 0);
    }
    for (word, fpscr, input, result_bits, result_status) in [
        (0xee21_0a02, 0, 0x8000_0001, 0x8000_0001, 0),
        (0xee21_0a02, FZ, 0x8000_0001, 0, IDC),
        (0xee21_0a02, IDE | FZ, 0x8000_0000, 0x8000_0000, 0),
        (0x0e21_0a02, IDE, 0x8000_0001, 0xdead_beef, 0), // EQ fails.
        (0xeeb0_0ac1, IDE, 0x8000_0001, 1, 0),           // VABS copies the magnitude bits.
    ] {
        let mut cpu = Armv7Cpu::new();
        cpu.configure_fp_profile(Aarch32Isa::V6K);
        cpu.cp15.cpacr.enable_vfp();
        cpu.vfp.fpexc = 1 << 30;
        cpu.vfp.fpscr = Fpscr::from_bits(fpscr | PRIOR);
        cpu.vfp.write_s_bits(0, 0xdead_beef);
        cpu.vfp.write_s_bits(2, input);
        cpu.vfp.write_s(4, 1.0);
        let instruction = Aarch32Decoder::decode(word).unwrap();
        let mut mem = FlatMemory::new(0x10000, 0);
        assert!(matches!(
            Executor::new(&mut cpu, &mut mem).execute(&instruction),
            ExecResult::Continue
        ));
        assert_eq!(cpu.vfp.read_s_bits(0), result_bits);
        assert_eq!(cpu.vfp.fpscr.bits(), fpscr | PRIOR | result_status);
    }
    assert!(failures.is_empty(), "{failures:x?}");
}

#[test]
fn vfpv2_underflow_observes_tininess_after_rounding_without_fz() {
    use crate::aarch32::cpu::FlatMemory;
    use crate::aarch32::execute::instructions::Executor;
    use rax_core::guest::Aarch32Isa;
    use rax_model_arm::decoder::{Aarch32Decoder, ThumbDecoder};

    const UFC: u32 = 1 << 3;
    const IXC: u32 = 1 << 4;
    const UFE: u32 = 1 << 11;
    const FZ: u32 = 1 << 24;
    const STICKY: u32 = 1; // Prior IOC must survive each operation.
    const DEST: u64 = 0x4049_1234_7654_3210;

    let mut problems = Vec::new();
    for thumb in [false, true] {
        for (op, word, min, sign) in [
            ("mul-f32", 0xee21_0a02, 0x0080_0000, 1u64 << 31),
            ("mul-f64", 0xee21_0b02, 0x0010_0000_0000_0000, 1u64 << 63),
            ("cvt-f32", 0xeeb7_0bc1, 0x0080_0000, 1u64 << 31),
        ] {
            for negative in [false, true] {
                let sign = if negative { sign } else { 0 };
                for mode in 0..4 {
                    let rounds_to_normal = mode == 0 || mode == if negative { 2 } else { 1 };
                    for (control, expected) in [
                        (
                            0,
                            (
                                false,
                                sign | (min - u64::from(!rounds_to_normal)),
                                IXC | if rounds_to_normal { 0 } else { UFC },
                            ),
                        ),
                        (UFE, (!rounds_to_normal, sign | min, IXC)),
                        (FZ | UFE, (false, 0, UFC)),
                    ] {
                        let mut cpu = Armv7Cpu::new();
                        cpu.configure_fp_profile(if thumb {
                            Aarch32Isa::V6T2
                        } else {
                            Aarch32Isa::V6K
                        });
                        cpu.cpsr.t = thumb;
                        cpu.cp15.cpacr.enable_vfp();
                        cpu.vfp.fpexc = 1 << 30;
                        let initial = control | (mode << 22) | STICKY;
                        cpu.vfp.fpscr = Fpscr::from_bits(initial);
                        cpu.vfp.write_d_bits(0, DEST);
                        match op {
                            "mul-f32" => {
                                cpu.vfp.write_s_bits(2, (sign | min) as u32);
                                cpu.vfp.write_s_bits(4, 1.0f32.to_bits() - 1);
                            }
                            "mul-f64" => {
                                cpu.vfp.write_d_bits(1, sign | min);
                                cpu.vfp.write_d_bits(2, 1.0f64.to_bits() - 1);
                            }
                            "cvt-f32" => {
                                let halfway = f64::from(f32::MIN_POSITIVE)
                                    - f64::from(f32::from_bits(1)) / 2.0;
                                cpu.vfp
                                    .write_d(1, if negative { -halfway } else { halfway });
                            }
                            _ => unreachable!(),
                        }
                        let decoded = if thumb {
                            ThumbDecoder::decode_32bit(word)
                        } else {
                            Aarch32Decoder::decode(word)
                        }
                        .unwrap();
                        let mut mem = FlatMemory::new(0x1000, 0);
                        let result = Executor::new(&mut cpu, &mut mem).execute(&decoded);
                        let output = cpu.vfp.read_d_bits(0);
                        let actual_status = cpu.vfp.fpscr.bits();
                        let (trap, bits, status) = expected;
                        let wanted = if trap {
                            DEST
                        } else if op == "mul-f64" {
                            bits
                        } else {
                            (DEST & !0xffff_ffff) | bits
                        };
                        let exit_matches = if trap {
                            matches!(
                                result,
                                ExecResult::Exception(ExceptionType::FloatingPoint(8))
                            )
                        } else {
                            matches!(result, ExecResult::Continue)
                        };
                        if !exit_matches || output != wanted || actual_status != initial | status {
                            problems.push((
                                thumb,
                                op,
                                negative,
                                mode,
                                control,
                                format!("{result:?}"),
                                output,
                                wanted,
                                actual_status,
                                initial | status,
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(
        problems.is_empty(),
        "VFPv2 underflow boundary mismatches: {problems:x?}"
    );
}
