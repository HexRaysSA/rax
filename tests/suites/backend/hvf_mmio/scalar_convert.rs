use super::*;

#[test]
fn scalar_vector_conversion_admits_exact_memory_width_in_each_encoding() {
    let forms: &[(&[u8], u8)] = &[
        (&[0xf3, 0x0f, 0x2a, 0x07], 4),
        (&[0xf3, 0x48, 0x0f, 0x2a, 0x07], 8),
        (&[0xf2, 0x0f, 0x2a, 0x07], 4),
        (&[0xf2, 0x48, 0x0f, 0x2a, 0x07], 8),
        (&[0xc5, 0xf2, 0x2a, 0x07], 4),
        (&[0xc4, 0xe1, 0xf2, 0x2a, 0x07], 8),
        (&[0xc5, 0xf3, 0x2a, 0x07], 4),
        (&[0xc4, 0xe1, 0xf3, 0x2a, 0x07], 8),
        (&[0xf3, 0x0f, 0x5a, 0x07], 4),
        (&[0xf2, 0x0f, 0x5a, 0x07], 8),
        (&[0xc5, 0xf2, 0x5a, 0x07], 4),
        (&[0xc5, 0xf3, 0x5a, 0x07], 8),
    ];
    for &(code, size) in forms {
        let (context, mut ram, record) = fixture(code);
        let plan = prepare(&context, &mut ram, record)
            .unwrap_or_else(|error| panic!("scalar conversion {code:02x?}: {error}"));
        assert_eq!(plan.action.data_access(), (size, false));
        assert_eq!(plan.length, code.len() as u64);
    }
}

#[test]
fn scalar_conversion_uses_compatibility_width_and_extended_xmm_fields() {
    let (mut context, mut ram, exit) = fixture(&[0xc4, 0xe1, 0xf2, 0x2a, 0x07]);
    context.code_bits = 32;
    let plan = prepare(&context, &mut ram, exit).unwrap();
    assert_eq!(plan.action.data_access(), (4, false));

    let (mut context, mut ram, mut exit) = fixture(&[0xf2, 0x0f, 0x5a, 0x05]);
    context.code_bits = 16;
    context.registers[7] = 0xab00;
    exit.linear = 0xab00;
    exit.physical = exit.linear;
    let plan = prepare(&context, &mut ram, exit).unwrap();
    assert_eq!(plan.action.data_access(), (8, false));

    let (context, mut ram, exit) = fixture(&[0xc4, 0x61, 0x22, 0x5a, 0x3f]);
    let plan = prepare(&context, &mut ram, exit).unwrap();
    let Action::ScalarConvert(target) = plan.action else {
        panic!("wrong action")
    };
    assert_eq!(target.source_register(), 11);
    let mut state = mmio::InputState::default();
    state
        .begin_scalar_convert(mmio::scalar_convert::Input {
            target,
            length: plan.length,
            mxcsr: INITIAL_CSR,
            osxmmexcpt: true,
            data_causes: 0,
            merge_value: MERGE,
        })
        .unwrap();
    let mut host = Host::default();
    state.complete(&mut host, &1.0f32.to_bits().to_le_bytes());
    state.ready().unwrap();
    let (vector, status) = host.result.unwrap();
    let vector = vector.unwrap();
    assert_eq!(vector.index, 15);
    assert_eq!(vector.value[..8], 1.0f64.to_bits().to_le_bytes());
    assert_eq!(vector.value[8..16], MERGE[8..]);
    assert_eq!(status, INITIAL_CSR);
}

const INITIAL_CSR: u32 = 0x1f80;
const MERGE: [u8; 16] = *b"unused!!preserve";
const QWORD_OVER_MIDPOINT: i64 = (1 << 62) + (1 << 38) + 1;

#[derive(Default)]
struct Host {
    result: Option<(Option<mmio::SimdFpWrite>, u32)>,
    fault: Option<u8>,
    retirement: Option<u64>,
    debug_causes: u64,
}

impl mmio::CompletionAccess for Host {
    type Error = &'static str;

    fn write_gpr(&mut self, _: usize, _: u64) -> Result<(), Self::Error> {
        panic!("scalar-to-vector conversion cannot write a GPR")
    }

    fn write_rflags(&mut self, _: u64) -> Result<(), Self::Error> {
        panic!("scalar-to-vector conversion cannot write RFLAGS")
    }

    fn write_simd_fp(&mut self, vector: Option<mmio::SimdFpWrite>, csr: u32) -> Result<(), String> {
        assert!(self.result.replace((vector, csr)).is_none());
        Ok(())
    }

    fn inject_simd_fp_fault(&mut self, vector: u8) -> Result<(), String> {
        assert!(
            self.result
                .as_ref()
                .is_some_and(|(result, _)| result.is_none())
        );
        assert!(self.fault.replace(vector).is_none());
        Ok(())
    }

    fn publish_data_breakpoints(&mut self, causes: u64) -> Result<(), String> {
        assert!(self.result.is_some() && self.fault.is_none() && self.retirement.is_none());
        self.debug_causes = causes;
        Ok(())
    }

    fn finish_instruction(&mut self, length: u64) -> Result<(), Self::Error> {
        assert!(
            self.result
                .as_ref()
                .is_some_and(|(result, _)| result.is_some())
        );
        assert!(self.retirement.replace(length).is_none());
        Ok(())
    }
}

fn round_trip(code: &[u8], mxcsr: u32, osxmmexcpt: bool) -> mmio::InputState {
    let (context, mut ram, exit) = fixture(code);
    let plan = prepare(&context, &mut ram, exit).unwrap();
    let Action::ScalarConvert(target) = plan.action else {
        panic!("wrong action")
    };
    assert_eq!(target.source_register(), u8::from(target.vex()));
    let mut state = mmio::InputState::default();
    state
        .begin_scalar_convert(mmio::scalar_convert::Input {
            target,
            length: plan.length,
            mxcsr,
            osxmmexcpt,
            data_causes: 0x1002,
            merge_value: MERGE,
        })
        .unwrap();
    let encoded = rax::codec::serialize(&state).unwrap();
    let decoded: mmio::InputState = rax::codec::deserialize_strict(&encoded).unwrap();
    decoded.validate_checkpoint().unwrap();
    let (input, reply) = decoded.captured_scalar_convert().unwrap();
    let cr4 = u64::from(osxmmexcpt) << 10;
    assert!(input.matches_cpu(64, mxcsr, cr4, &MERGE, reply));
    assert!(!input.matches_cpu(64, mxcsr ^ 1, cr4, &MERGE, reply));
    assert!(!input.matches_cpu(64, mxcsr, cr4 ^ (1 << 10), &MERGE, reply));
    let mut wrong = MERGE;
    wrong[15] ^= 1;
    assert!(!input.matches_cpu(64, mxcsr, cr4, &wrong, reply));
    if target.memory_size() == 8 && code.contains(&0x2a) {
        assert!(!input.matches_cpu(32, mxcsr, cr4, &MERGE, reply));
    }
    decoded
}

#[test]
fn scalar_integer_qword_rounds_once_and_retires_after_status_and_merge_commit() {
    use mmio::vector_logic::Encoding;
    for (code, encoding) in [
        (&[0xf3, 0x48, 0x0f, 0x2a, 0x07][..], Encoding::Legacy),
        (&[0xc4, 0xe1, 0xf2, 0x2a, 0x07], Encoding::Vex128),
    ] {
        for (source, nearest, down, up, zero) in [
            (
                QWORD_OVER_MIDPOINT,
                0x5e80_0001u32,
                0x5e80_0000,
                0x5e80_0001,
                0x5e80_0000,
            ),
            (
                -QWORD_OVER_MIDPOINT,
                0xde80_0001,
                0xde80_0001,
                0xde80_0000,
                0xde80_0000,
            ),
        ] {
            for (mode, expected) in [nearest, down, up, zero].into_iter().enumerate() {
                let mxcsr = INITIAL_CSR | (mode as u32) << 13 | 4;
                let mut state = round_trip(code, mxcsr, true);
                let mut host = Host::default();
                state.complete(&mut host, &source.to_le_bytes());
                state.ready().unwrap();
                let (write, status) = host.result.unwrap();
                let write = write.unwrap();
                assert_eq!(write.index, 0);
                assert_eq!(write.encoding, encoding);
                assert_eq!(write.value[..4], expected.to_le_bytes());
                assert_eq!(write.value[4..16], MERGE[4..]);
                assert_eq!(status, mxcsr | 0x20);
                assert_eq!(host.retirement, Some(code.len() as u64));
                assert_eq!(host.debug_causes, 0x1002);
            }
        }
    }
}

#[test]
fn scalar_conversion_faults_suppress_destination_debug_and_retirement() {
    for (code, bytes, status) in [
        (
            &[0xf3, 0x48, 0x0f, 0x2a, 0x07][..],
            QWORD_OVER_MIDPOINT.to_le_bytes().to_vec(),
            0x20,
        ),
        (
            &[0xc5, 0xf2, 0x5a, 0x07],
            0x7f80_0001u32.to_le_bytes().to_vec(),
            1,
        ),
        (&[0xf2, 0x0f, 0x5a, 0x07], 1u64.to_le_bytes().to_vec(), 2),
    ] {
        for (enabled, vector) in [(true, 19), (false, 6)] {
            let mxcsr = INITIAL_CSR & !(status << 7);
            let mut state = round_trip(code, mxcsr, enabled);
            let mut host = Host::default();
            state.complete(&mut host, &bytes);
            state.ready().unwrap();
            assert_eq!(host.result, Some((None, mxcsr | status)));
            assert_eq!(host.fault, Some(vector));
            assert_eq!(host.retirement, None);
            assert_eq!(host.debug_causes, 0);
        }
    }
}

#[test]
fn scalar_vector_conversion_rejects_register_replies_and_invalid_prefixes() {
    for code in [
        &[0xf3, 0x0f, 0x2a, 0xc7][..],
        &[0xc5, 0xf3, 0x5a, 0xc7],
        &[0xf0, 0xf3, 0x0f, 0x2a, 0x07],
        &[0x66, 0xf3, 0x0f, 0x5a, 0x07],
        &[0xc5, 0xf6, 0x2a, 0x07],
        &[0x62, 0xf1, 0x76, 0x08, 0x2a, 0x07],
    ] {
        let (context, mut ram, record) = fixture(code);
        assert!(prepare(&context, &mut ram, record).is_err(), "{code:02x?}");
    }
    let mut state = round_trip(&[0xc5, 0xf2, 0x2a, 0x07], INITIAL_CSR, true);
    let mut host = Host::default();
    state.complete(&mut host, &[0; 8]);
    assert!(state.failure().is_some());
    assert_eq!(host.result, None);
    assert_eq!(host.retirement, None);
}
