use super::*;
use mmio::vector_logic::Encoding;

const CVT: &[(Encoding, &[u8], &[u8])] = &[
    (
        Encoding::Legacy,
        &[0x66, 0x0f, 0x5b, 0x07],
        &[0xf3, 0x0f, 0x5b, 0x07],
    ),
    (
        Encoding::Vex128,
        &[0xc5, 0xf9, 0x5b, 0x07],
        &[0xc5, 0xfa, 0x5b, 0x07],
    ),
    (
        Encoding::Vex256,
        &[0xc5, 0xfd, 0x5b, 0x07],
        &[0xc5, 0xfe, 0x5b, 0x07],
    ),
];

const CVT_DOUBLE: &[(Encoding, u8, &[u8], &[u8])] = &[
    (
        Encoding::Legacy,
        16,
        &[0xf2, 0x0f, 0xe6, 0x07],
        &[0x66, 0x0f, 0xe6, 0x07],
    ),
    (
        Encoding::Vex128,
        16,
        &[0xc5, 0xfb, 0xe6, 0x07],
        &[0xc5, 0xf9, 0xe6, 0x07],
    ),
    (
        Encoding::Vex128,
        32,
        &[0xc5, 0xff, 0xe6, 0x07],
        &[0xc5, 0xfd, 0xe6, 0x07],
    ),
];

const WIDENING: &[(Encoding, u8, &[u8])] = &[
    (Encoding::Legacy, 8, &[0x0f, 0x5a, 0x07]),
    (Encoding::Vex128, 8, &[0xc5, 0xf8, 0x5a, 0x07]),
    (Encoding::Vex256, 16, &[0xc5, 0xfc, 0x5a, 0x07]),
];

const NARROWING: &[(Encoding, u8, &[u8])] = &[
    (Encoding::Legacy, 16, &[0x66, 0x0f, 0x5a, 0x07]),
    (Encoding::Vex128, 16, &[0xc5, 0xf9, 0x5a, 0x07]),
    (Encoding::Vex128, 32, &[0xc5, 0xfd, 0x5a, 0x07]),
];

const I32_TO_SINGLE: &[(Encoding, u8, &[u8])] = &[
    (Encoding::Legacy, 16, &[0x0f, 0x5b, 0x07]),
    (Encoding::Vex128, 16, &[0xc5, 0xf8, 0x5b, 0x07]),
    (Encoding::Vex256, 32, &[0xc5, 0xfc, 0x5b, 0x07]),
];

const I32_TO_DOUBLE: &[(Encoding, u8, &[u8])] = &[
    (Encoding::Legacy, 8, &[0xf3, 0x0f, 0xe6, 0x07]),
    (Encoding::Vex128, 8, &[0xc5, 0xfa, 0xe6, 0x07]),
    (Encoding::Vex256, 16, &[0xc5, 0xfe, 0xe6, 0x07]),
];

#[test]
fn packed_i32_to_fp_plans_exact_device_operand_widths() {
    let extended = [
        (Encoding::Legacy, 16, &[0x44, 0x0f, 0x5b, 0x3f][..]), // XMM15.
        (Encoding::Vex256, 16, &[0xc4, 0x61, 0xfe, 0xe6, 0x3f][..]), // YMM15, WIG.
    ];
    for &(encoding, size, code) in I32_TO_SINGLE.iter().chain(I32_TO_DOUBLE).chain(&extended) {
        let (mut context, mut ram, mut exit) = fixture(code);
        let unaligned = encoding != Encoding::Legacy || size == 8;
        let offset = u64::from(unaligned);
        context.registers[7] += offset;
        exit.linear += offset;
        exit.physical += offset;
        let plan = prepare(&context, &mut ram, exit)
            .unwrap_or_else(|error| panic!("{code:02x?}: {error}"));
        assert_eq!(plan.action.data_access(), (size, false));
        assert_eq!(plan.length, code.len() as u64);
        assert_eq!((plan.linear, plan.physical), (exit.linear, exit.physical));
        if !unaligned {
            context.registers[7] += 1;
            exit.linear += 1;
            exit.physical += 1;
            assert!(
                prepare(&context, &mut ram, exit)
                    .unwrap_err()
                    .contains("misaligned")
            );
        }
    }
}

#[test]
fn planner_reads_the_packed_memory_operand() {
    for (bytes, size, offset) in [
        (&[0x66, 0x0f, 0x5b, 0x07][..], 16, 0),
        (&[0xf3, 0x44, 0x0f, 0x5b, 0x3f], 16, 0),
        (&[0xc5, 0xf9, 0x5b, 0x07], 16, 1),
        (&[0xc5, 0xfa, 0x5b, 0x07], 16, 1),
        (&[0xc5, 0xfd, 0x5b, 0x07], 32, 1),
        (&[0xc4, 0xe1, 0xfe, 0x5b, 0x07], 32, 1), // VEX.W is ignored.
        (&[0xf2, 0x44, 0x0f, 0xe6, 0x3f], 16, 0),
        (&[0xc5, 0xfb, 0xe6, 0x07], 16, 1),
        (&[0xc4, 0xe1, 0xfd, 0xe6, 0x07], 32, 1), // VEX.W is ignored.
    ] {
        let (mut context, mut ram, mut exit) = fixture(bytes);
        context.registers[7] += offset;
        exit.linear += offset;
        exit.physical += offset;
        let plan = prepare(&context, &mut ram, exit)
            .unwrap_or_else(|error| panic!("{bytes:02x?}: {error}"));
        assert_eq!(plan.action.data_access(), (size, false));
        assert_eq!(plan.length, bytes.len() as u64);
        assert_eq!((plan.linear, plan.physical), (exit.linear, exit.physical));
        exit.qualification ^= 3;
        assert!(prepare(&context, &mut ram, exit).is_err());
    }
}

#[test]
fn precision_conversion_reads_the_encoded_memory_width() {
    for (code, size, offset) in [
        (&[0x0f, 0x5a, 0x07][..], 8, 1),
        (&[0x66, 0x0f, 0x5a, 0x07], 16, 0),
        (&[0xc5, 0xf8, 0x5a, 0x07], 8, 1),
        (&[0xc5, 0xfc, 0x5a, 0x07], 16, 1),
        (&[0xc5, 0xf9, 0x5a, 0x07], 16, 1),
        (&[0xc5, 0xfd, 0x5a, 0x07], 32, 1),
        (&[0xc4, 0xe1, 0xfc, 0x5a, 0x07], 16, 1), // VEX.W is ignored.
        (&[0xc4, 0xe1, 0xfd, 0x5a, 0x07], 32, 1),
    ] {
        let (mut context, mut ram, mut exit) = fixture(code);
        context.registers[7] += offset;
        exit.linear += offset;
        exit.physical += offset;
        let plan = prepare(&context, &mut ram, exit)
            .unwrap_or_else(|error| panic!("{code:02x?}: {error}"));
        assert_eq!(plan.action.data_access(), (size, false));
        assert_eq!(plan.length, code.len() as u64);
    }
}

#[test]
fn precision_conversion_rejects_reserved_or_non_mmio_encodings() {
    for code in [
        &[0x0f, 0x5a, 0xc7][..],
        &[0xc5, 0xfd, 0x5a, 0xc7], // Register source.
        &[0xc5, 0xf0, 0x5a, 0x07], // Reserved VEX.vvvv.
        &[0xc5, 0xf5, 0x5a, 0x07],
        &[0xf0, 0x0f, 0x5a, 0x07],             // LOCK.
        &[0x66, 0xc5, 0xf8, 0x5a, 0x07],       // Mandatory prefix before VEX.
        &[0x62, 0xf1, 0xfd, 0x09, 0x5a, 0x07], // Masked EVEX.
        &[0x62, 0xf1, 0xfc, 0x08, 0x5a, 0x07], // EVEX with reserved W.
    ] {
        let (context, mut ram, exit) = fixture(code);
        assert!(prepare(&context, &mut ram, exit).is_err(), "{code:02x?}");
    }
    let (mut context, mut ram, mut exit) = fixture(NARROWING[0].2);
    context.registers[7] += 1;
    exit.linear += 1;
    exit.physical += 1;
    assert!(
        prepare(&context, &mut ram, exit)
            .unwrap_err()
            .contains("misaligned")
    );
}

#[test]
fn planner_rejects_wrong_access_forms() {
    for bytes in [
        &[0x66, 0x0f, 0x5b, 0xc7][..],         // Register source.
        &[0x0f, 0x5b, 0xc7],                   // CVTDQ2PS with a register source.
        &[0xf2, 0x0f, 0x5b, 0x07],             // Unallocated prefix.
        &[0xf0, 0x66, 0x0f, 0x5b, 0x07],       // LOCK.
        &[0xc5, 0xf1, 0x5b, 0x07],             // Reserved VEX.vvvv.
        &[0x66, 0xc5, 0xf9, 0x5b, 0x07],       // Legacy prefix before VEX.
        &[0x62, 0xf1, 0x7d, 0x08, 0x5b, 0x07], // EVEX has a separate profile.
        &[0xc5, 0xfd, 0xe6, 0xc7],             // Register source.
        &[0xc5, 0xf7, 0xe6, 0x07],             // Reserved VEX.vvvv.
        &[0xc5, 0xf6, 0xe6, 0x07],             // VCVTDQ2PD with a reserved vvvv value.
        &[0xc5, 0xf4, 0x5b, 0x07],             // VCVTDQ2PS with a reserved vvvv value.
        &[0x62, 0xf1, 0x7c, 0x28, 0x5b, 0x07], // Unmasked EVEX VCVTDQ2PS.
        &[0x62, 0xf1, 0x7e, 0x28, 0xe6, 0x07], // Unmasked EVEX VCVTDQ2PD.
        &[0x62, 0xf1, 0xff, 0x28, 0xe6, 0x07], // EVEX has a separate profile.
    ] {
        let (context, mut ram, exit) = fixture(bytes);
        assert!(prepare(&context, &mut ram, exit).is_err(), "{bytes:02x?}");
    }
    let (mut context, mut ram, mut exit) = fixture(CVT[0].1);
    context.registers[7] += 1;
    exit.linear += 1;
    exit.physical += 1;
    let failure = prepare(&context, &mut ram, exit).unwrap_err();
    assert!(failure.contains("misaligned legacy"));
}

#[test]
fn original_packed_single_target_wire_encoding_is_preserved() {
    // The original target serialized as { index: u8, encoding: Encoding, truncate: bool }.
    for &(encoding, cvt, truncate) in CVT {
        for (code, truncates) in [(cvt, false), (truncate, true)] {
            let (context, mut ram, exit) = fixture(code);
            let Action::PackedConvert(target) = prepare(&context, &mut ram, exit).unwrap().action
            else {
                panic!("wrong action")
            };
            let old = rax::codec::serialize(&(0u8, encoding, truncates)).unwrap();
            assert_eq!(rax::codec::serialize(&target).unwrap(), old);
            let historical: mmio::packed_convert::Target =
                rax::codec::deserialize_strict(&old).unwrap();
            assert_eq!(historical.memory_size(), encoding.size());
            assert_eq!(historical.encoding(), encoding);
        }
    }
}

#[derive(Default)]
struct Host {
    update: Option<(Option<mmio::SimdFpWrite>, u32)>,
    fault: Option<u8>,
    breakpoint_causes: u64,
    retired: Option<u64>,
    block_fault: bool,
}

impl mmio::CompletionAccess for Host {
    type Error = &'static str;

    fn write_gpr(&mut self, _: usize, _: u64) -> Result<(), Self::Error> {
        panic!("packed conversion cannot alter a GPR")
    }

    fn write_rflags(&mut self, _: u64) -> Result<(), Self::Error> {
        panic!("packed conversion cannot alter RFLAGS")
    }

    fn finish_instruction(&mut self, length: u64) -> Result<(), Self::Error> {
        assert!(
            self.update
                .as_ref()
                .is_some_and(|(vector, _)| vector.is_some())
        );
        assert!(self.retired.replace(length).is_none());
        Ok(())
    }

    fn write_simd_fp(&mut self, vector: Option<mmio::SimdFpWrite>, csr: u32) -> Result<(), String> {
        assert!(self.update.replace((vector, csr)).is_none());
        Ok(())
    }

    fn inject_simd_fp_fault(&mut self, vector: u8) -> Result<(), String> {
        assert!(
            self.update
                .as_ref()
                .is_some_and(|(vector, _)| vector.is_none())
        );
        assert!(self.fault.replace(vector).is_none());
        if self.block_fault {
            Err("entry slot occupied".into())
        } else {
            Ok(())
        }
    }

    fn publish_data_breakpoints(&mut self, causes: u64) -> Result<(), String> {
        assert!(self.update.is_some() && self.fault.is_none() && self.retired.is_none());
        self.breakpoint_causes = causes;
        Ok(())
    }
}

const DEBUG_CAUSES: u64 = 0x1002;

fn pending(code: &[u8], mxcsr: u32, osxmmexcpt: bool) -> mmio::InputState {
    let (context, mut ram, exit) = fixture(code);
    let plan = prepare(&context, &mut ram, exit).unwrap();
    let Action::PackedConvert(target) = plan.action else {
        panic!("wrong action")
    };
    let mut state = mmio::InputState::default();
    state
        .begin_packed_convert(mmio::packed_convert::Input {
            target,
            length: plan.length,
            mxcsr,
            osxmmexcpt,
            data_causes: DEBUG_CAUSES,
        })
        .unwrap();
    state
}

fn restore(input: &mmio::InputState) -> mmio::InputState {
    let record = rax::codec::serialize(input).unwrap();
    let decoded: mmio::InputState = rax::codec::deserialize_strict(&record).unwrap();
    decoded.validate_checkpoint().unwrap();
    decoded
}

#[test]
fn packed_i32_to_fp_resumes_with_the_issuing_rounding_and_precision_mask() {
    let lanes = [16_777_217i32, -16_777_217, i32::MIN, i32::MAX, 3, -9, 0, -1];
    let data = lanes.map(i32::to_le_bytes).concat();
    const PRECISION: u32 = 1 << 5;
    for &(encoding, size, code) in I32_TO_SINGLE.iter().chain(I32_TO_DOUBLE) {
        let single = code[code.len() - 2] == 0x5b;
        for round in 0..4 {
            for (masked, osxmmexcpt) in [(true, true), (false, true), (false, false)] {
                // DAZ, FTZ and the existing divide-by-zero status survive the read.
                let controls = 0x8fc4 | (round << 13) | (u32::from(masked) << 12);
                let mut state = restore(&pending(code, controls, osxmmexcpt));
                assert_eq!(state.descriptor(), Some((size, None)));
                let mut host = Host::default();
                state.complete(&mut host, &data[..usize::from(size)]);
                state.ready().unwrap();
                let (write, csr) = host.update.unwrap();
                assert_eq!(csr, controls | (u32::from(single) * PRECISION));
                if single && !masked {
                    assert!(write.is_none());
                    assert_eq!(host.fault, Some(if osxmmexcpt { 19 } else { 6 }));
                    assert_eq!(host.retired, None);
                    assert_eq!(host.breakpoint_causes, 0);
                    continue;
                }
                let vector = write.unwrap();
                let mut expected = [0; 32];
                if single {
                    let bits = [
                        0x4b80_0000 | u32::from(round == 2),
                        0xcb80_0000 | u32::from(round == 1),
                        0xcf00_0000,
                        if matches!(round, 0 | 2) {
                            0x4f00_0000
                        } else {
                            0x4eff_ffff
                        },
                        3.0f32.to_bits(),
                        (-9.0f32).to_bits(),
                        0,
                        (-1.0f32).to_bits(),
                    ];
                    expected[..usize::from(size)]
                        .copy_from_slice(&bits.map(u32::to_le_bytes).concat()[..usize::from(size)]);
                } else {
                    for (lane, output) in lanes[..usize::from(size) / 4]
                        .iter()
                        .zip(expected.chunks_exact_mut(8))
                    {
                        output.copy_from_slice(&f64::from(*lane).to_bits().to_le_bytes());
                    }
                }
                assert_eq!(vector.value, expected, "{code:02x?}, MXCSR={controls:04x}");
                assert_eq!(vector.encoding, encoding);
                assert_eq!(host.retired, Some(code.len() as u64));
                assert_eq!(host.breakpoint_causes, DEBUG_CAUSES);
                assert_eq!(host.fault, None);
            }
        }
    }
}

#[test]
fn resumed_widening_maps_sign_and_nan_payload_and_checks_daz() {
    let data = [0x8000_0001u32, 0x7f81_2345, 0x8000_0000, 0x7f80_0000]
        .map(u32::to_le_bytes)
        .concat();
    for &(encoding, size, code) in WIDENING {
        for daz in [false, true] {
            let controls = 0x1f84 | (u32::from(daz) << 6);
            let mut state = restore(&pending(code, controls, true));
            assert_eq!(state.descriptor(), Some((size, None)));
            let mut host = Host::default();
            state.complete(&mut host, &data[..usize::from(size)]);
            state.ready().unwrap();
            let (vector, csr) = host.update.unwrap();
            let vector = vector.unwrap();
            let mut output = [
                if daz {
                    1u64 << 63
                } else {
                    (-2.0f64.powi(-149)).to_bits()
                },
                0x7ff8_0000_0000_0000 | (0x1_2345 << 29),
                1u64 << 63,
                f64::INFINITY.to_bits(),
            ];
            output[usize::from(size) / 4..].fill(0);
            assert_eq!(
                vector.value.as_slice(),
                output.map(u64::to_le_bytes).concat()
            );
            assert_eq!(vector.encoding, encoding);
            assert_eq!(csr, controls | if daz { 1 } else { 3 });
            assert_eq!(host.retired, Some(code.len() as u64));
            assert_eq!(host.breakpoint_causes, DEBUG_CAUSES);
        }
    }
}

#[test]
fn resumed_narrowing_rounds_ties_and_zeros_unused_xmm_lanes() {
    let tie = 1.0f64 + 2.0f64.powi(-24);
    let data = [
        tie.to_bits(),
        (-tie).to_bits(),
        0xfff0_abcd_e000_0000,
        1 << 63,
    ]
    .map(u64::to_le_bytes)
    .concat();
    for &(encoding, size, code) in NARROWING {
        for (round, positive, negative) in [(0, 0, 0), (1, 0, 1), (2, 1, 0), (3, 0, 0)] {
            let controls = 0x1f84 | (round << 13);
            let mut state = restore(&pending(code, controls, true));
            let mut host = Host::default();
            state.complete(&mut host, &data[..usize::from(size)]);
            state.ready().unwrap();
            let (vector, csr) = host.update.unwrap();
            let vector = vector.unwrap();
            let mut output = [
                0x3f80_0000u32 | positive,
                0xbf80_0000 | negative,
                0xffc0_0000 | ((0x0_abcd_e000_0000_u64 >> 29) as u32),
                0x8000_0000,
                0,
                0,
                0,
                0,
            ];
            output[usize::from(size) / 8..].fill(0);
            assert_eq!(
                vector.value.as_slice(),
                output.map(u32::to_le_bytes).concat()
            );
            assert_eq!(vector.encoding, encoding);
            assert_eq!(csr, controls | if size == 32 { 0x21 } else { 0x20 });
        }
    }
}

#[test]
fn narrowing_prioritizes_operand_faults_and_applies_range_exception_masks() {
    let code = NARROWING[2].2;
    let snan = 0x7ff0_0000_0000_0001;
    let overflow = (2.0f64.powi(128)).to_bits();
    let subnormal = (2.0f64.powi(-149)).to_bits();
    for (controls, data, status, result) in [
        (0x1f80, [subnormal, 0, 0, 0], 0, Some(1)),
        (0x9f80, [subnormal, 0, 0, 0], 0x30, Some(0)),
        (0x1780, [subnormal - 1, 0, 0, 0], 0x30, None),
        (0x1780, [subnormal, 0, 0, 0], 0x10, None),
        (0x1b80, [overflow, 0, 0, 0], 0x08, None),
        (0x1b80, [overflow + 1, 0, 0, 0], 0x28, None),
        (0x1e00, [snan, 1, overflow, subnormal - 1], 0x03, None),
        (0x0f80, [snan, 0, overflow, subnormal - 1], 0x39, None),
    ] {
        let bytes = data.map(u64::to_le_bytes).concat();
        for (osxmmexcpt, vector) in [(true, 19), (false, 6)] {
            let mut state = restore(&pending(code, controls, osxmmexcpt));
            let mut host = Host::default();
            state.complete(&mut host, &bytes);
            state.ready().unwrap();
            let (write, csr) = host.update.unwrap();
            assert_eq!(csr, controls | status);
            if let Some(expected) = result {
                let value = write.unwrap().value;
                assert_eq!(u32::from_le_bytes(value[..4].try_into().unwrap()), expected);
                assert_eq!(host.retired, Some(code.len() as u64));
            } else {
                assert!(write.is_none());
                assert_eq!(host.fault, Some(vector));
                assert_eq!(host.retired, None);
                assert_eq!(host.breakpoint_causes, 0);
            }
        }
    }
}

#[test]
fn resumed_conversions_observe_rounding_daz_boundaries_and_sticky_status() {
    let input = [
        0x3fc0_0000u32,
        0xbfc0_0000,
        0x4020_0000,
        0xc020_0000,
        0x4eff_ffff,
        0xcf00_0000,
        0x7f80_0001,
        0x0000_0001,
    ];
    let bytes: Vec<u8> = input.into_iter().flat_map(u32::to_le_bytes).collect();
    let first = [
        [2i32, -2, 2, -2],
        [1, -2, 2, -3],
        [2, -1, 3, -2],
        [1, -1, 2, -2],
    ];
    for &(encoding, cvt, truncate) in CVT {
        let size = usize::from(encoding.size());
        for (code, truncates) in [(cvt, false), (truncate, true)] {
            for mode in 0..4 {
                for daz in [false, true] {
                    let base = 0x1f84 | ((mode as u32) << 13) | (u32::from(daz) << 6);
                    let state = pending(code, base, true);
                    let mut state = restore(&state);
                    assert_eq!(state.descriptor(), Some((encoding.size(), None)));
                    let mut host = Host::default();
                    state.complete(&mut host, &bytes[..size]);
                    state.ready().unwrap();
                    assert!(state.descriptor().is_none());
                    assert_eq!(host.retired, Some(code.len() as u64));
                    assert_eq!(host.fault, None);
                    assert_eq!(host.breakpoint_causes, DEBUG_CAUSES);
                    let (vector, csr) = host.update.unwrap();
                    let vector = vector.unwrap();
                    let round = if truncates { 3 } else { mode };
                    let mut expected = [0i32; 8];
                    expected[..4].copy_from_slice(&first[round]);
                    if size == 32 {
                        expected[4..].copy_from_slice(&[
                            2_147_483_520,
                            i32::MIN,
                            i32::MIN,
                            i32::from(!daz && round == 2),
                        ]);
                    }
                    assert_eq!(
                        vector.value.as_slice(),
                        expected.map(i32::to_le_bytes).concat()
                    );
                    assert_eq!(vector.encoding, encoding);
                    assert_eq!(vector.index, 0);
                    assert_eq!(csr, base | if size == 32 { 0x21 } else { 0x20 });
                }
            }
        }
    }
}

#[test]
fn resumed_double_conversions_round_before_range_check_and_target_xmm() {
    let limit = 2_147_483_648.0f64;
    let near_limit = [limit - 0.5, -limit - 0.5, 3.5, -4.5];
    let expected = [
        [i32::MIN, i32::MIN, 4, -4],
        [i32::MAX, i32::MIN, 3, -5],
        [i32::MIN, i32::MIN, 4, -4],
        [i32::MAX, i32::MIN, 3, -4],
    ];
    let bytes = near_limit.map(f64::to_le_bytes).concat();
    for &(encoding, width, cvt, truncate) in CVT_DOUBLE {
        for (code, truncates) in [(cvt, false), (truncate, true)] {
            for round in 0..4 {
                let controls = 0x1f84 | ((round as u32) << 13);
                let mut state = restore(&pending(code, controls, true));
                assert_eq!(state.descriptor(), Some((width, None)));
                let mut host = Host::default();
                state.complete(&mut host, &bytes[..usize::from(width)]);
                state.ready().unwrap();
                let mode = if truncates { 3 } else { round };
                let (vector, csr) = host.update.unwrap();
                let vector = vector.unwrap();
                let lanes = usize::from(width) / 8;
                let mut result = [0i32; 8];
                result[..lanes].copy_from_slice(&expected[mode][..lanes]);
                assert_eq!(
                    vector.value.as_slice(),
                    result.map(i32::to_le_bytes).concat()
                );
                assert_eq!(vector.encoding, encoding);
                assert_eq!(vector.index, 0);
                assert_eq!(csr, controls | if mode == 3 { 0x20 } else { 0x21 });
                assert_eq!(host.retired, Some(code.len() as u64));
                assert_eq!(host.breakpoint_causes, DEBUG_CAUSES);
                assert_eq!(host.fault, None);
            }
        }
    }
}

#[test]
fn tiny_double_lanes_obey_daz_without_raising_denormal_status() {
    let bytes = [1u64, (1 << 63) | 1].map(u64::to_le_bytes).concat();
    for (mode, expected) in [(1, [0i32, -1]), (2, [1, 0])] {
        for daz in [false, true] {
            let controls = 0x1f80 | (mode << 13) | (u32::from(daz) << 6);
            let mut state = restore(&pending(CVT_DOUBLE[0].2, controls, true));
            let mut host = Host::default();
            state.complete(&mut host, &bytes);
            state.ready().unwrap();
            let (vector, csr) = host.update.unwrap();
            let output = if daz { [0, 0] } else { expected };
            assert_eq!(
                &vector.unwrap().value[..8],
                output.map(i32::to_le_bytes).concat()
            );
            assert_eq!(csr, controls | (u32::from(!daz) << 5));
        }
    }
}

#[test]
fn unmasked_fault_stops_retirement_and_survives_terminal_completion_failure() {
    let data = [0x3fc0_0000u32, 0x7fc0_0000, 0, 0]
        .map(u32::to_le_bytes)
        .concat();
    for (controls, raised) in [(0x0f00, 1), (0x1f00, 1), (0x0f80, 0x21)] {
        for (osxmmexcpt, vector) in [(false, 6), (true, 19)] {
            let mut state = restore(&pending(CVT[0].1, controls, osxmmexcpt));
            let mut host = Host {
                block_fault: true,
                ..Host::default()
            };
            state.complete(&mut host, &data);
            assert_eq!(host.fault, Some(vector));
            assert_eq!(host.update, Some((None, controls | raised)));
            assert_eq!(host.breakpoint_causes, 0);
            assert_eq!(host.retired, None);
            assert!(state.ready().unwrap_err().contains("entry slot"));
            let mut restored = restore(&state);
            let (input, reply) = restored.captured_packed_convert().unwrap();
            assert_eq!(reply, Some(data.as_slice()));
            let cr4 = u64::from(osxmmexcpt) << 10;
            assert!(input.matches_cpu(64, controls, cr4, reply));
            assert!(input.matches_cpu(64, controls | raised, cr4, reply));
            assert!(!input.matches_cpu(64, controls | 2, cr4, reply));
            assert!(!input.matches_cpu(64, controls | raised, cr4, None));
            assert!(!input.matches_cpu(64, controls, cr4 ^ (1 << 10), reply));
            let mut fresh_host = Host::default();
            restored.complete(&mut fresh_host, &data);
            assert_eq!(fresh_host.update, None);
            assert_eq!(fresh_host.fault, None);
            assert!(restored.ready().is_err());
        }
    }
}
