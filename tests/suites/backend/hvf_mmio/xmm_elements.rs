//! Exact-width memory forms of XMM insertion and extraction.
use super::vector_logic_tests::{Host, Write};
use super::*;
use mmio::vector_logic::Encoding;
use rax::isa::x86_64::instruction_metadata::{self, OperandKind};

const CASES: [(&str, &[u8], u8, bool); 20] = [
    (
        "pinsrb",
        &[0x66, 0x44, 0x0f, 0x3a, 0x20, 0x3f, 0xff],
        1,
        true,
    ),
    ("pinsrw", &[0x66, 0x44, 0x0f, 0xc4, 0x3f, 0xff], 2, true),
    (
        "pinsrd",
        &[0x66, 0x44, 0x0f, 0x3a, 0x22, 0x3f, 0xff],
        4,
        true,
    ),
    (
        "pinsrq",
        &[0x66, 0x4c, 0x0f, 0x3a, 0x22, 0x3f, 0xff],
        8,
        true,
    ),
    (
        "insertps",
        &[0x66, 0x44, 0x0f, 0x3a, 0x21, 0x3f, 0xd3],
        4,
        true,
    ),
    ("vpinsrb", &[0xc4, 0x63, 0x11, 0x20, 0x3f, 0xff], 1, true),
    ("vpinsrw", &[0xc5, 0x11, 0xc4, 0x3f, 0xff], 2, true),
    ("vpinsrd", &[0xc4, 0x63, 0x11, 0x22, 0x3f, 0xff], 4, true),
    ("vpinsrq", &[0xc4, 0x63, 0x91, 0x22, 0x3f, 0xff], 8, true),
    ("vinsertps", &[0xc4, 0x63, 0x11, 0x21, 0x3f, 0xd3], 4, true),
    (
        "pextrb",
        &[0x66, 0x44, 0x0f, 0x3a, 0x14, 0x3f, 0xff],
        1,
        false,
    ),
    (
        "pextrw",
        &[0x66, 0x44, 0x0f, 0x3a, 0x15, 0x3f, 0xff],
        2,
        false,
    ),
    (
        "pextrd",
        &[0x66, 0x44, 0x0f, 0x3a, 0x16, 0x3f, 0xff],
        4,
        false,
    ),
    (
        "pextrq",
        &[0x66, 0x4c, 0x0f, 0x3a, 0x16, 0x3f, 0xff],
        8,
        false,
    ),
    (
        "extractps",
        &[0x66, 0x44, 0x0f, 0x3a, 0x17, 0x3f, 0xff],
        4,
        false,
    ),
    ("vpextrb", &[0xc4, 0x63, 0x79, 0x14, 0x3f, 0xff], 1, false),
    ("vpextrw", &[0xc4, 0x63, 0x79, 0x15, 0x3f, 0xff], 2, false),
    ("vpextrd", &[0xc4, 0x63, 0x79, 0x16, 0x3f, 0xff], 4, false),
    ("vpextrq", &[0xc4, 0x63, 0xf9, 0x16, 0x3f, 0xff], 8, false),
    (
        "vextractps",
        &[0xc4, 0x63, 0x79, 0x17, 0x3f, 0xff],
        4,
        false,
    ),
];

#[test]
fn xmm_element_access_round_trips_at_unaligned_and_page_end_addresses() {
    let input_data = [0xa1, 0x29, 0xf3, 0x41, 0x52, 0xc6, 0xa7, 0x38];
    let legacy_left = std::array::from_fn(|index| index as u8 + 0x10);
    let vex_left = std::array::from_fn(|index| index as u8 + 0x60);
    for (mnemonic, binary, width, read) in CASES {
        let vex = mnemonic.starts_with('v');
        let single = matches!(mnemonic, "insertps" | "vinsertps");
        let size = usize::from(width);
        for control in [0, 0xff, 0xd3, 0xe3, 0x23] {
            let mut code = binary.to_vec();
            *code.last_mut().unwrap() = control;
            for offset in [3, 4096 - u64::from(width)] {
                let (mut context, mut ram, mut exit) = fixture(&code);
                context.registers[7] += offset;
                exit.linear += offset;
                exit.physical += offset;
                exit.qualification = if read { 0x181 } else { 0x182 };
                ram.bytes(exit.physical + u64::from(width), &[0xff]);
                let plan = prepare(&context, &mut ram, exit).unwrap_or_else(|error| {
                    panic!("{mnemonic} {code:02x?} at offset {offset} rejected: {error}")
                });
                assert_eq!(
                    (plan.linear, plan.physical, plan.length),
                    (exit.linear, exit.physical, code.len() as u64)
                );
                assert!(
                    ram.reads
                        .iter()
                        .all(|&(address, _)| address != exit.physical)
                );
                assert_eq!(plan.action.data_access(), (width, !read));
                let meta = instruction_metadata::decode(64, context.rip, &code).unwrap();
                assert_eq!(meta.mnemonic, mnemonic);
                assert!(meta.operands_complete);
                let memory = &meta.operands[if read { 1 + usize::from(vex) } else { 0 }];
                assert_eq!(memory.kind, OperandKind::Memory);
                assert_eq!(
                    (memory.width_bits, memory.read, memory.write),
                    (8 * u32::from(width), read, !read)
                );
                assert_eq!(meta.operands.last().unwrap().value, u64::from(control));
                let lane = if single {
                    usize::from((control >> 4) & 3)
                } else {
                    usize::from(control) % (16 / size)
                };
                let start = lane * size;
                match plan.action {
                    Action::VectorLogic { input, source } if read => {
                        assert_eq!(source, if vex { 13 } else { 15 });
                        assert_eq!(input.index, 15);
                        assert_eq!(
                            input.encoding,
                            if vex {
                                Encoding::Vex128
                            } else {
                                Encoding::Legacy
                            }
                        );
                        let left = if vex { vex_left } else { legacy_left };
                        let mut expected: [u8; 16] = left[..16].try_into().unwrap();
                        expected[start..start + size].copy_from_slice(&input_data[..size]);
                        if single {
                            for lane in 0..4 {
                                if control & (1 << lane) != 0 {
                                    expected[lane * 4..lane * 4 + 4].fill(0);
                                }
                            }
                        }
                        let mut pending = mmio::InputState::default();
                        pending.begin_vector_logic(input, left).unwrap();
                        let saved = rax::codec::serialize(&pending).unwrap();
                        let mut restored: mmio::InputState =
                            rax::codec::deserialize_strict(&saved).unwrap();
                        restored.validate_checkpoint().unwrap();
                        assert_eq!(restored.descriptor(), Some((width, None)));
                        let mut host = Host::default();
                        pending.complete(&mut host, &input_data[..size - 1]);
                        assert!(host.0.is_empty());
                        restored.complete(&mut host, &input_data[..size]);
                        restored.complete(&mut host, &input_data[..size]);
                        assert_eq!(
                            host.0,
                            [
                                Write::Xmm(15, expected, vex),
                                Write::Retire(code.len() as u64)
                            ]
                        );
                    }
                    Action::XmmElementWrite {
                        source,
                        offset,
                        size,
                        vex: encoded,
                    } if !read => {
                        assert_eq!(
                            (source, usize::from(offset), size, encoded),
                            (15, start, width, vex)
                        );
                    }
                    other => panic!("{mnemonic}: {other:?}"),
                }
                exit.qualification ^= 3;
                assert!(prepare(&context, &mut ram, exit).is_err(), "{mnemonic}");
            }
        }
    }
}

#[test]
fn xmm_element_device_forms_reject_registers_and_invalid_vex_fields() {
    for (mnemonic, binary, _, read) in CASES {
        let mut code = binary.to_vec();
        let modrm = code.len() - 2;
        code[modrm] |= 0xc0;
        let (context, mut ram, mut exit) = fixture(&code);
        exit.qualification = if read { 0x181 } else { 0x182 };
        assert!(prepare(&context, &mut ram, exit).is_err(), "{mnemonic}");
        if !mnemonic.starts_with('v') {
            continue;
        }
        let flags = if binary[0] == 0xc4 { 2 } else { 1 };
        for mask in [4, 8] {
            if mask == 8 && read {
                continue;
            }
            code.copy_from_slice(binary);
            code[flags] ^= mask;
            let error = instruction_metadata::decode(64, 0x1000, &code).unwrap_err();
            assert_eq!(
                error,
                instruction_metadata::DecodeFailure::Invalid,
                "{mnemonic}"
            );
        }
    }
}
