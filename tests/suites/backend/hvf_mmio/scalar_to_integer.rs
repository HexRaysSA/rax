use super::*;

const MXCSR: u32 = 0x1f80;
const ORIGINAL: u64 = 0x0123_4567_89ab_cdef;
const DATA_CAUSES: u64 = 0x1002;

fn encoding(double: bool, qword: bool, truncate: bool, vex: bool) -> Vec<u8> {
    let opcode = if truncate { 0x2c } else { 0x2d };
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
    code.extend([opcode, 0x07]);
    code
}

#[test]
fn scalar_fp_to_integer_plans_fp_source_width_independently_of_gpr_width() {
    for double in [false, true] {
        for qword in [false, true] {
            for truncate in [false, true] {
                for vex in [false, true] {
                    let code = encoding(double, qword, truncate, vex);
                    let (context, mut ram, record) = fixture(&code);
                    let plan = prepare(&context, &mut ram, record).unwrap_or_else(|error| {
                        panic!("scalar FP-to-integer {code:02x?}: {error}")
                    });
                    assert_eq!(
                        plan.action.data_access(),
                        (if double { 8 } else { 4 }, false)
                    );
                    assert_eq!(plan.length, code.len() as u64);
                }
            }
        }
    }
}

#[derive(Default)]
struct Host {
    status: Option<u32>,
    result: Option<(usize, u64)>,
    fault: Option<u8>,
    debug: u64,
    retirement: Option<u64>,
    fail_gpr: bool,
}

impl mmio::CompletionAccess for Host {
    type Error = &'static str;

    fn write_gpr(&mut self, index: usize, value: u64) -> Result<(), Self::Error> {
        assert!(self.status.is_some() && self.fault.is_none());
        if self.fail_gpr {
            return Err("cannot write GPR");
        }
        assert!(self.result.replace((index, value)).is_none());
        Ok(())
    }

    fn write_rflags(&mut self, _: u64) -> Result<(), Self::Error> {
        panic!("scalar FP-to-integer changes no flags")
    }

    fn write_simd_fp(
        &mut self,
        vector: Option<mmio::SimdFpWrite>,
        status: u32,
    ) -> Result<(), String> {
        assert!(vector.is_none() && self.result.is_none());
        assert!(self.status.replace(status).is_none());
        Ok(())
    }

    fn inject_simd_fp_fault(&mut self, vector: u8) -> Result<(), String> {
        assert!(self.status.is_some() && self.result.is_none() && self.debug == 0);
        assert!(self.fault.replace(vector).is_none());
        Ok(())
    }

    fn publish_data_breakpoints(&mut self, causes: u64) -> Result<(), String> {
        assert!(self.result.is_some() && self.fault.is_none() && self.retirement.is_none());
        self.debug = causes;
        Ok(())
    }

    fn finish_instruction(&mut self, length: u64) -> Result<(), Self::Error> {
        assert_eq!(self.debug, DATA_CAUSES);
        assert!(self.retirement.replace(length).is_none());
        Ok(())
    }
}

fn checkpoint(state: &mmio::InputState) -> mmio::InputState {
    let bytes = rax::codec::serialize(state).unwrap();
    let restored: mmio::InputState = rax::codec::deserialize_strict(&bytes).unwrap();
    restored.validate_checkpoint().unwrap();
    restored
}

fn begin(
    code: &[u8],
    mxcsr: u32,
    osxmmexcpt: bool,
    mode: u32,
    destination: usize,
) -> mmio::InputState {
    let (mut context, mut ram, mut exit) = fixture(code);
    context.code_bits = mode;
    if mode == 16 {
        context.registers[7] = 0xab00;
        exit.linear = 0xab00;
        exit.physical = exit.linear;
    }
    context.registers[destination] = ORIGINAL;
    let plan = prepare(&context, &mut ram, exit).unwrap();
    let Action::FpToInteger(target) = plan.action else {
        panic!("wrong action")
    };
    let mut state = mmio::InputState::default();
    state
        .begin_fp_to_integer(mmio::scalar_to_integer::Input {
            target,
            mxcsr,
            osxmmexcpt,
            length: plan.length,
            data_causes: DATA_CAUSES,
        })
        .unwrap();
    let state = checkpoint(&state);
    let (input, reply) = state.captured_fp_to_integer().unwrap();
    assert!(reply.is_none());
    let cr4 = u64::from(osxmmexcpt) << 10;
    assert!(input.matches_cpu(mode, mxcsr, cr4, &context.registers, None));
    assert!(!input.matches_cpu(mode, mxcsr ^ 1, cr4, &context.registers, None));
    assert!(!input.matches_cpu(mode, mxcsr, cr4 ^ (1 << 10), &context.registers, None));
    let mut wrong = context.registers;
    wrong[destination] ^= 1;
    assert!(!input.matches_cpu(mode, mxcsr, cr4, &wrong, None));
    state
}

fn check_result(
    code: &[u8],
    mode: u32,
    destination: usize,
    data: &[u8],
    mxcsr: u32,
    result: u64,
    flags: u32,
) {
    let mut state = begin(code, mxcsr, true, mode, destination);
    let mut host = Host::default();
    state.complete(&mut host, data);
    state.ready().unwrap();
    assert_eq!(host.status, Some(mxcsr | flags));
    assert_eq!(host.result, Some((destination, result)));
    assert_eq!(host.fault, None);
    assert_eq!(host.retirement, Some(code.len() as u64));
}

#[test]
fn scalar_fp_to_integer_rounding_and_truncation_are_independent_of_encoding() {
    for double in [false, true] {
        for qword in [false, true] {
            for vex in [false, true] {
                for truncate in [false, true] {
                    let code = encoding(double, qword, truncate, vex);
                    for (value, expected) in [(1.5f64, [2i64, 1, 2, 1]), (-1.5, [-2, -2, -1, -1])] {
                        let bytes = if double {
                            value.to_le_bytes().to_vec()
                        } else {
                            (value as f32).to_le_bytes().to_vec()
                        };
                        for (mode, rounded) in expected.into_iter().enumerate() {
                            let rounded = if truncate { expected[3] } else { rounded };
                            let result = if qword {
                                rounded as u64
                            } else {
                                u64::from(rounded as u32)
                            };
                            check_result(
                                &code,
                                64,
                                0,
                                &bytes,
                                MXCSR | (mode as u32) << 13 | 4,
                                result,
                                0x20,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn scalar_fp_to_integer_respects_compatibility_gpr_width_and_extended_destinations() {
    check_result(
        &[0xc4, 0xe1, 0xfb, 0x2d, 0x07],
        32,
        0,
        &(-1f64).to_le_bytes(),
        MXCSR,
        u32::MAX.into(),
        0,
    );
    check_result(
        &[0xf2, 0x0f, 0x2d, 0x05],
        16,
        0,
        &(-1f64).to_le_bytes(),
        MXCSR,
        u32::MAX.into(),
        0,
    );
    check_result(
        &[0xc4, 0x61, 0xfb, 0x2c, 0x3f],
        64,
        15,
        &(-1f64).to_le_bytes(),
        MXCSR,
        u64::MAX,
        0,
    );
}

#[test]
fn scalar_fp_to_integer_range_checks_use_the_rounded_signed_value() {
    let dword = encoding(true, false, false, false);
    let qword = encoding(true, true, false, true);
    let edge = 2_147_483_647.5f64.to_le_bytes();
    check_result(&dword, 64, 0, &edge, MXCSR, 1 << 31, 1);
    check_result(&dword, 64, 0, &edge, MXCSR | 3 << 13, 0x7fff_ffff, 0x20);
    let endpoint = 9_223_372_036_854_775_808.0f64;
    check_result(&qword, 64, 0, &endpoint.to_le_bytes(), MXCSR, 1 << 63, 1);
    check_result(&qword, 64, 0, &(-endpoint).to_le_bytes(), MXCSR, 1 << 63, 0);
    check_result(
        &qword,
        64,
        0,
        &f64::INFINITY.to_le_bytes(),
        MXCSR,
        1 << 63,
        1,
    );
    check_result(&qword, 64, 0, &f64::NAN.to_le_bytes(), MXCSR, 1 << 63, 1);
}

#[test]
fn scalar_fp_to_integer_daz_and_exception_ordering() {
    let code = encoding(false, false, false, true);
    let subnormal = 1u32.to_le_bytes();
    check_result(&code, 64, 0, &subnormal, MXCSR | 2 << 13, 1, 0x20);
    check_result(&code, 64, 0, &subnormal, MXCSR | 2 << 13 | 0x40, 0, 0);
    for (data, flag) in [(subnormal, 0x20), (0x7f80_0001u32.to_le_bytes(), 1)] {
        let mxcsr = MXCSR & !(flag << 7);
        for (enabled, vector) in [(true, 19), (false, 6)] {
            let mut state = begin(&code, mxcsr, enabled, 64, 0);
            let mut host = Host::default();
            state.complete(&mut host, &data);
            state.ready().unwrap();
            assert_eq!(host.status, Some(mxcsr | flag));
            assert_eq!(host.result, None);
            assert_eq!(host.fault, Some(vector));
            assert_eq!(host.debug, 0);
            assert_eq!(host.retirement, None);
        }
    }
}

#[test]
fn scalar_fp_to_integer_failed_host_write_binds_reply_and_partial_state() {
    let code = encoding(false, true, false, true);
    let mut state = begin(&code, MXCSR, true, 64, 0);
    let data = (-1.5f32).to_le_bytes();
    let mut host = Host {
        fail_gpr: true,
        ..Host::default()
    };
    state.complete(&mut host, &data);
    assert!(state.failure().unwrap().contains("cannot write GPR"));
    assert_eq!(host.status, Some(MXCSR | 0x20));
    assert_eq!(host.result, None);
    let restored = checkpoint(&state);
    let (input, reply) = restored.captured_fp_to_integer().unwrap();
    assert_eq!(reply, Some(data.as_slice()));
    let mut registers = [0; 16];
    registers[0] = ORIGINAL;
    let cr4 = 1 << 10;
    assert!(input.matches_cpu(64, MXCSR | 0x20, cr4, &registers, reply));
    assert!(!input.matches_cpu(32, MXCSR | 0x20, cr4, &registers, reply));
    registers[0] = (-2i64) as u64;
    assert!(input.matches_cpu(64, MXCSR | 0x20, cr4, &registers, reply));
    assert!(!input.matches_cpu(64, MXCSR, cr4, &registers, reply));
    assert!(!input.matches_cpu(64, MXCSR | 0x20, cr4, &registers, None));
    registers[0] ^= 1;
    assert!(!input.matches_cpu(64, MXCSR | 0x20, cr4, &registers, reply));
}

#[test]
fn scalar_fp_to_integer_rejects_register_forms_invalid_prefixes_and_wrong_replies() {
    for code in [
        &[0xf3, 0x0f, 0x2d, 0xc7][..],
        &[0xc5, 0xfb, 0x2c, 0xc7],
        &[0xf0, 0xf3, 0x0f, 0x2d, 0x07],
        &[0x66, 0xf3, 0x0f, 0x2c, 0x07],
        &[0xc5, 0xf2, 0x2d, 0x07],
        &[0xc5, 0xfe, 0x2d, 0x07],
        &[0x62, 0xf1, 0x7e, 0x08, 0x2d, 0x07],
    ] {
        let (context, mut ram, record) = fixture(code);
        assert!(prepare(&context, &mut ram, record).is_err(), "{code:02x?}");
    }
    let mut state = begin(&encoding(false, false, false, false), MXCSR, true, 64, 0);
    let mut host = Host::default();
    state.complete(&mut host, &[0; 8]);
    assert!(state.failure().is_some());
    assert_eq!(host.status, None);
    assert_eq!(host.retirement, None);
}
