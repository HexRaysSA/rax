//! SSE3 and AVX duplicate moves with a device memory source.
use super::*;

const MOVES: [(&str, u8, u8, [usize; 8]); 3] = [
    ("movddup", 3, 0x12, [0, 1, 0, 1, 4, 5, 4, 5]),
    ("movsldup", 2, 0x12, [0, 0, 2, 2, 4, 4, 6, 6]),
    ("movshdup", 2, 0x16, [1, 1, 3, 3, 5, 5, 7, 7]),
];

#[test]
fn duplicate_moves_preserve_the_device_width_and_publish_once() {
    let words: [u32; 8] = [
        0x7f80_0001,
        0x8000_0000,
        0x0000_0001,
        0xffc0_0123,
        0x7fc0_1234,
        0x7f80_0000,
        0x0123_4567,
        0x89ab_cdef,
    ];
    let reply: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let mut rejected = Vec::new();
    for (mnemonic, prefix, opcode, order) in MOVES {
        let expected: Vec<_> = order
            .map(|index| words[index])
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let legacy_prefix = if prefix == 2 { 0xf3 } else { 0xf2 };
        let vex_cases = [Encoding::Vex128, Encoding::Vex256]
            .into_iter()
            .flat_map(|encoding| {
                let flags = 0x78 | prefix | if encoding == Encoding::Vex256 { 4 } else { 0 };
                [
                    (encoding, vec![0xc5, flags, opcode, 0x3f]),
                    (encoding, vec![0xc4, 0x61, flags, opcode, 0x3f]),
                    (encoding, vec![0xc4, 0x61, flags | 0x80, opcode, 0x3f]),
                ]
            });
        let legacy = (
            Encoding::Legacy,
            vec![legacy_prefix, 0x44, 0x0f, opcode, 0x3f],
        );
        for (encoding, code) in std::iter::once(legacy).chain(vex_cases) {
            let (mut context, mut ram, mut exit) = fixture(&code);
            let size = if prefix == 3 && encoding != Encoding::Vex256 {
                8
            } else {
                encoding.size()
            };
            if encoding != Encoding::Legacy || size == 8 {
                context.registers[7] += 3;
                exit.linear += 3;
                exit.physical += 3;
            }
            let actual = match instruction_metadata::decode(64, context.rip, &code) {
                Ok(actual) => actual,
                Err(error) => {
                    rejected.push((mnemonic, code, error));
                    continue;
                }
            };
            let expected_name = if encoding == Encoding::Legacy {
                mnemonic.to_owned()
            } else {
                format!("v{mnemonic}")
            };
            assert_eq!(actual.mnemonic, expected_name);
            assert!(actual.operands_complete);
            let [dst, src] = actual.operands.as_slice() else {
                panic!("{actual:?}")
            };
            assert_eq!(
                dst.reg,
                if encoding == Encoding::Vex256 {
                    "ymm15"
                } else {
                    "xmm15"
                }
            );
            assert_eq!(dst.width_bits, u32::from(encoding.size()) * 8);
            assert!(dst.write && !dst.read);
            assert_eq!(
                (src.kind, src.width_bits),
                (OperandKind::Memory, u32::from(size) * 8)
            );
            assert!(src.read && !src.write);

            // The byte immediately after MOVDDUP m64 belongs to ordinary RAM.
            // A spurious 16 B transaction therefore fails address admission.
            if size == 8 {
                ram.bytes(exit.physical + 8, &[0xff]);
            }
            let plan = prepare(&context, &mut ram, exit).unwrap();
            assert_eq!(
                (plan.physical, plan.linear, plan.length),
                (exit.physical, exit.linear, code.len() as u64)
            );
            assert!(
                ram.reads
                    .iter()
                    .all(|&(address, _)| address != exit.physical)
            );
            assert_eq!(plan.action.data_access(), (size, false));
            let Action::UnaryVector(input) = plan.action else {
                panic!("{plan:?}")
            };
            assert_eq!(input.encoding, encoding);
            let mut pending = mmio::InputState::default();
            pending.begin_unary_vector(input).unwrap();
            let bytes = rax::codec::serialize(&pending).unwrap();
            let mut restored: mmio::InputState = rax::codec::deserialize_strict(&bytes).unwrap();
            restored.validate_checkpoint().unwrap();
            assert_eq!(restored.descriptor(), Some((size, None)));
            let mut host = Host::default();
            let size = usize::from(size);
            pending.complete(&mut host, &reply[..size - 1]);
            assert!(host.0.is_empty());
            restored.complete(&mut host, &reply[..size]);
            restored.complete(&mut host, &reply[..size]);
            let update = if encoding == Encoding::Vex256 {
                Write::Ymm(15, expected.as_slice().try_into().unwrap())
            } else {
                Write::Xmm(
                    15,
                    expected[..16].try_into().unwrap(),
                    encoding == Encoding::Vex128,
                )
            };
            assert_eq!(host.0, [update, Write::Retire(code.len() as u64)]);
        }
    }
    assert!(
        rejected.is_empty(),
        "rejected duplicate moves: {rejected:02x?}"
    );
}

#[test]
fn duplicate_move_admission_rejects_wrong_direction_register_sources_and_bad_prefixes() {
    for (_, prefix, opcode, _) in MOVES {
        let flags = 0x78 | prefix;
        for lead in [0xc4, 0xc5] {
            let mut reserved = if lead == 0xc4 {
                vec![lead, 0x61, flags, opcode, 0x3f]
            } else {
                vec![lead, flags, opcode, 0x3f]
            };
            reserved[usize::from(lead == 0xc4) + 1] &= !8;
            assert_eq!(
                instruction_metadata::decode(64, 0x1000, &reserved).unwrap_err(),
                instruction_metadata::DecodeFailure::Invalid,
            );
        }
        let legacy_prefix = if prefix == 2 { 0xf3 } else { 0xf2 };
        let legal = [legacy_prefix, 0x0f, opcode, 0x07];
        for invalid in [
            [0xf0, legacy_prefix, 0x0f, opcode, 0x07],
            [0x66, legacy_prefix, 0x0f, opcode, 0x07],
        ] {
            assert!(instruction_metadata::decode(64, 0x1000, &invalid).is_err());
        }
        let (context, mut ram, mut exit) = fixture(&legal);
        exit.qualification = 0x182;
        assert!(prepare(&context, &mut ram, exit).is_err());
        if prefix == 2 {
            let (mut context, mut ram, mut exit) = fixture(&legal);
            context.registers[7] += 1;
            exit.linear += 1;
            exit.physical += 1;
            assert!(
                prepare(&context, &mut ram, exit)
                    .unwrap_err()
                    .contains("misaligned")
            );
        }
        let (context, mut ram, exit) = fixture(&[legacy_prefix, 0x0f, opcode, 0xc7]);
        let register =
            instruction_metadata::decode(64, 0x1000, &[legacy_prefix, 0x0f, opcode, 0xc7]).unwrap();
        assert_eq!(
            (register.operands[1].kind, register.operands[1].width_bits),
            (OperandKind::Register, 128)
        );
        assert!(prepare(&context, &mut ram, exit).is_err());
    }
}
